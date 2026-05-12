from __future__ import annotations

import argparse
import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from shell.green_direct.alliance_config import (
    AllianceUnitConfig,
    default_config_path,
    load_green_direct_config,
)
from shell.green_direct.industry_load_model import IndustryLoadOptimizerAdapter
from shell.green_direct.matching import (
    calibrate_re_capacity_scale,
    compute_matching_metrics,
    estimate_storage_need,
)
from shell.green_direct.renewable_profile import generate_re_profile
from shell.market.scenario_generator import CarbonElectricityScenarioGenerator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESOURCE_OUTPUT = PROJECT_ROOT / "data" / "green_direct_alliance_resources.csv"
DEFAULT_CARBON_ELECTRICITY_CONFIG = PROJECT_ROOT / "shell" / "configs" / "multi_agent_carbon_electricity.yaml"
DEFAULT_MATCHING_OUTPUT = PROJECT_ROOT / "Analysis" / "GreenDirect" / "resource_matching_report.csv"
GREEN_DIRECT_ANALYSIS_DIR = PROJECT_ROOT / "Analysis" / "GreenDirect"
MATCHING_BEFORE_OUTPUT = GREEN_DIRECT_ANALYSIS_DIR / "resource_matching_report_before.csv"
MATCHING_AFTER_OUTPUT = GREEN_DIRECT_ANALYSIS_DIR / "resource_matching_report_after.csv"
CALIBRATION_OUTPUT = GREEN_DIRECT_ANALYSIS_DIR / "resource_calibration_recommendations.csv"
STORAGE_OUTPUT = GREEN_DIRECT_ANALYSIS_DIR / "storage_sizing_recommendations.csv"

RESOURCE_COLUMNS = [
    "datetime",
    "trade_date",
    "slot_96",
    "alliance_id",
    "agent_id",
    "re_forecast_mw",
    "re_actual_mw",
    "industrial_load_forecast_mw",
    "industrial_load_actual_mw",
    "product_output_forecast_ton",
    "product_output_actual_ton",
    "baseline_grid_purchase_mw",
    "line_capacity_mw",
    "storage_enabled",
    "storage_soc_init_mwh",
    "storage_power_mw",
    "storage_energy_mwh",
    "direct_price_yuan_mwh",
    "export_product_price_yuan_per_ton",
    "product_output_ton_per_mwh",
    "product_base_emission_tco2_per_ton",
    "product_green_emission_tco2_per_ton",
    "cbam_certificate_price_yuan_per_tco2",
    "green_premium_yuan_per_ton",
    "curtail_penalty_yuan_mwh",
    "da_cleared_quantity",
    "process_state",
    "inventory_state",
    "operation_mode",
    "industry_backend",
    "solver_status",
    "objective_value",
]


def _stable_seed(*parts: object) -> int:
    text = "|".join(str(part) for part in parts)
    return zlib.crc32(text.encode("utf-8")) % (2**32 - 1)


def _normalize_trade_date(value) -> pd.Timestamp:
    return pd.Timestamp(value).normalize()


def build_industry_price_curve_for_day(
    state_df: pd.DataFrame,
    trade_date,
    mode: str,
    direct_price_yuan_mwh: float,
) -> np.ndarray:
    trade_date = _normalize_trade_date(trade_date)
    df = state_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.normalize()
    day = df.loc[df["trade_date"] == trade_date].sort_values("slot_96")
    if len(day) != 96:
        raise ValueError(f"trade_date={trade_date.date()} must have 96 rows, got {len(day)}.")

    if mode == "lagged_market_price":
        col = "da_price_lag_7d_mean_same_slot"
        if col not in day.columns:
            raise ValueError(f"Missing lagged price column for industry signal: {col}")
        curve = pd.to_numeric(day[col], errors="coerce").to_numpy(dtype=float)
    elif mode == "prev_day_price":
        col = "da_price_lag_1d_same_slot"
        if col not in day.columns:
            raise ValueError(f"Missing lagged price column for industry signal: {col}")
        curve = pd.to_numeric(day[col], errors="coerce").to_numpy(dtype=float)
    elif mode == "flat_direct_price":
        curve = np.full(96, float(direct_price_yuan_mwh), dtype=float)
    else:
        raise ValueError(f"Unsupported industry price signal mode: {mode!r}")

    if curve.size != 96:
        raise ValueError(f"Industry price curve must have 96 values, got {curve.size}.")
    if not np.isfinite(curve).all():
        raise ValueError(f"Industry price curve for {trade_date.date()} contains non-finite values.")
    return curve


def _adapter_key(config: AllianceUnitConfig) -> tuple[str, str, str]:
    return (config.industry_model_name, config.industry_model_path, config.industry_backend)


def _capacity_scale(config: AllianceUnitConfig, calibration_scale: float = 1.0) -> float:
    n_re = max(1, len(config.re_ids))
    base = float(config.line_capacity_mw) / (5.0 * n_re)
    return max(0.1, base * float(config.re_capacity_scale) * float(calibration_scale))


def _rescale_if_needed(
    alliance_df: pd.DataFrame,
    config: AllianceUnitConfig,
    *,
    allow_rescale: bool,
) -> tuple[pd.DataFrame, float]:
    out = alliance_df.copy()
    threshold = out["da_cleared_quantity"].astype(float) * float(config.max_baseline_load_share)
    load = out["industrial_load_actual_mw"].astype(float)
    exceeds = load > threshold + 1e-9
    if not bool(exceeds.any()):
        out["baseline_grid_purchase_mw"] = out["industrial_load_actual_mw"]
        return out, 1.0

    ratios = threshold.loc[load > 1e-12] / load.loc[load > 1e-12]
    scale = float(np.clip(ratios.min(), 0.0, 1.0))
    if not allow_rescale:
        max_excess = float((load - threshold).max())
        raise ValueError(
            f"{config.alliance_id} industrial_load_actual_mw exceeds "
            f"max_baseline_load_share * da_cleared_quantity by up to {max_excess:.4f} MW."
        )

    print(
        f"[Warning] {config.alliance_id} industrial load exceeded max_baseline_load_share; "
        f"rescaling load and product outputs by {scale:.6f}."
    )
    scale_cols = [
        "industrial_load_forecast_mw",
        "industrial_load_actual_mw",
        "product_output_forecast_ton",
        "product_output_actual_ton",
    ]
    out[scale_cols] = out[scale_cols] * scale
    out["baseline_grid_purchase_mw"] = out["industrial_load_actual_mw"]
    return out, scale


def _enforce_baseline_replacement_columns(alliance_df: pd.DataFrame) -> pd.DataFrame:
    out = alliance_df.copy()
    for col in [
        "industrial_load_forecast_mw",
        "industrial_load_actual_mw",
        "product_output_forecast_ton",
        "product_output_actual_ton",
        "baseline_grid_purchase_mw",
    ]:
        if col not in out.columns:
            raise ValueError(f"Alliance resource data missing required scaled column: {col}")
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    out["baseline_grid_purchase_mw"] = out["industrial_load_actual_mw"]
    return out


def _build_one_alliance_resources(
    shanxi_state_df: pd.DataFrame,
    config: AllianceUnitConfig,
    adapter: IndustryLoadOptimizerAdapter,
    *,
    allow_rescale: bool,
    re_capacity_multiplier: float = 1.0,
) -> tuple[pd.DataFrame, float]:
    rows: list[pd.DataFrame] = []
    state_df = shanxi_state_df.copy()
    state_df["trade_date"] = pd.to_datetime(state_df["trade_date"]).dt.normalize()
    state_df["datetime"] = pd.to_datetime(state_df["datetime"])

    for trade_date, day in state_df.groupby("trade_date", sort=True):
        day = day.sort_values("slot_96").reset_index(drop=True)
        day["slot_96"] = day["slot_96"].astype("int64")
        day["trade_date"] = pd.to_datetime(day["trade_date"]).dt.normalize()
        if len(day) != 96:
            raise ValueError(f"{trade_date.date()} has {len(day)} rows; expected 96.")

        re_profile = generate_re_profile(
            day["datetime"],
            re_ids=config.re_ids,
            seed=_stable_seed(config.alliance_id, trade_date.date()),
            capacity_scale=_capacity_scale(config, re_capacity_multiplier),
        )
        price_curve = build_industry_price_curve_for_day(
            state_df,
            trade_date,
            config.industry_price_signal_mode,
            config.direct_price_yuan_mwh,
        )
        industry = adapter.solve_day(
            trade_date=trade_date,
            price_curve_yuan_mwh=price_curve,
            alliance_config=config,
            context={"q_direct_forecast_mw": re_profile["re_forecast_mw"].to_numpy(dtype=float)},
        ).sort_values("slot_96")
        industry["slot_96"] = industry["slot_96"].astype("int64")
        industry["trade_date"] = pd.to_datetime(industry["trade_date"]).dt.normalize()

        merged = day[["datetime", "trade_date", "slot_96", "da_cleared_quantity"]].merge(
            industry,
            on=["trade_date", "slot_96"],
            how="left",
        )
        merged = merged.merge(re_profile, on="datetime", how="left")
        merged["alliance_id"] = config.alliance_id
        merged["agent_id"] = config.agent_id
        merged["baseline_grid_purchase_mw"] = merged["industrial_load_actual_mw"]
        merged["line_capacity_mw"] = float(config.line_capacity_mw)
        merged["storage_enabled"] = bool(config.storage_enabled)
        merged["storage_soc_init_mwh"] = float(config.storage_soc_init_mwh)
        merged["storage_power_mw"] = float(config.storage_power_mw)
        merged["storage_energy_mwh"] = float(config.storage_energy_mwh)
        merged["direct_price_yuan_mwh"] = float(config.direct_price_yuan_mwh)
        merged["export_product_price_yuan_per_ton"] = float(config.export_product_price_yuan_per_ton)
        merged["product_output_ton_per_mwh"] = float(config.product_output_ton_per_mwh)
        merged["product_base_emission_tco2_per_ton"] = float(config.product_base_emission_tco2_per_ton)
        merged["product_green_emission_tco2_per_ton"] = float(config.product_green_emission_tco2_per_ton)
        merged["cbam_certificate_price_yuan_per_tco2"] = float(config.cbam_certificate_price_yuan_per_tco2)
        merged["green_premium_yuan_per_ton"] = float(config.green_premium_yuan_per_ton)
        merged["curtail_penalty_yuan_mwh"] = float(config.curtail_penalty_yuan_mwh)
        for optional_col in ("process_state", "inventory_state", "operation_mode"):
            if optional_col not in merged.columns:
                merged[optional_col] = pd.NA
        for optional_col in ("industry_backend", "solver_status", "objective_value"):
            if optional_col not in merged.columns:
                merged[optional_col] = getattr(adapter, "last_backend", pd.NA)
        rows.append(merged)

    alliance_df = pd.concat(rows, ignore_index=True)
    alliance_df, scale = _rescale_if_needed(alliance_df, config, allow_rescale=allow_rescale)
    alliance_df = _enforce_baseline_replacement_columns(alliance_df)
    missing = [col for col in RESOURCE_COLUMNS if col not in alliance_df.columns]
    if missing:
        raise ValueError(f"Internal resource generation missing columns: {missing}")
    return alliance_df[RESOURCE_COLUMNS], scale


def load_or_generate_alliance_resources(
    shanxi_state_df: pd.DataFrame,
    alliance_configs: list[AllianceUnitConfig],
    output_path: str | None = None,
    allow_rescale: bool = True,
    apply_calibration: bool = True,
    calibration_mode: str = "scale_re",
    storage_sizing_enabled: bool = True,
) -> pd.DataFrame:
    if calibration_mode != "scale_re":
        raise ValueError("Only calibration_mode='scale_re' is supported in the current resource layer.")

    resource_df, _rescale = _generate_resource_df(
        shanxi_state_df,
        alliance_configs,
        allow_rescale=allow_rescale,
        re_capacity_multipliers=None,
    )

    before_report = compute_matching_metrics(resource_df)
    calibration = calibrate_re_capacity_scale(resource_df, target_ratio=1.0)

    if apply_calibration:
        multipliers = dict(
            zip(
                calibration["alliance_id"],
                calibration["recommended_re_capacity_scale"].astype(float),
            )
        )
        resource_df, _rescale = _generate_resource_df(
            shanxi_state_df,
            alliance_configs,
            allow_rescale=allow_rescale,
            re_capacity_multipliers=multipliers,
        )
    else:
        multipliers = {cfg.alliance_id: 1.0 for cfg in alliance_configs}

    after_report = compute_matching_metrics(resource_df)
    storage = estimate_storage_need(resource_df) if storage_sizing_enabled else pd.DataFrame()

    _export_reports(
        before_report=before_report,
        after_report=after_report,
        calibration=calibration,
        storage=storage,
    )

    if output_path is not None:
        output = Path(output_path)
        if not output.is_absolute():
            output = PROJECT_ROOT / output
        output.parent.mkdir(parents=True, exist_ok=True)
        resource_df.to_csv(output, index=False)
        print(f"Saved green direct resources -> {output}")
        print(f"Saved resource matching report before -> {MATCHING_BEFORE_OUTPUT}")
        print(f"Saved resource matching report after -> {MATCHING_AFTER_OUTPUT}")
        print(f"Saved resource calibration recommendations -> {CALIBRATION_OUTPUT}")
        if storage_sizing_enabled:
            print(f"Saved storage sizing recommendations -> {STORAGE_OUTPUT}")

    return resource_df


def _generate_resource_df(
    shanxi_state_df: pd.DataFrame,
    alliance_configs: list[AllianceUnitConfig],
    *,
    allow_rescale: bool,
    re_capacity_multipliers: dict[str, float] | None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    adapters: dict[tuple[str, str], IndustryLoadOptimizerAdapter] = {}
    frames: list[pd.DataFrame] = []
    rescale_ratios: dict[str, float] = {}

    for config in alliance_configs:
        key = _adapter_key(config)
        if key not in adapters:
            adapters[key] = IndustryLoadOptimizerAdapter(
                model_path=config.industry_model_path,
                model_name=config.industry_model_name,
                backend=config.industry_backend,
            )
        multiplier = 1.0 if re_capacity_multipliers is None else float(
            re_capacity_multipliers.get(config.alliance_id, 1.0)
        )
        alliance_df, scale = _build_one_alliance_resources(
            shanxi_state_df,
            config,
            adapters[key],
            allow_rescale=allow_rescale,
            re_capacity_multiplier=multiplier,
        )
        alliance_df["rescale_ratio"] = scale
        alliance_df["re_capacity_multiplier"] = multiplier
        rescale_ratios[config.alliance_id] = scale
        frames.append(alliance_df)

    resource_df = pd.concat(frames, ignore_index=True).sort_values(["datetime", "alliance_id"]).reset_index(drop=True)

    if not np.allclose(
        resource_df["baseline_grid_purchase_mw"].astype(float),
        resource_df["industrial_load_actual_mw"].astype(float),
    ):
        raise ValueError("baseline_grid_purchase_mw must equal industrial_load_actual_mw in baseline_replacement mode.")
    return resource_df, rescale_ratios


def _export_reports(
    *,
    before_report: pd.DataFrame,
    after_report: pd.DataFrame,
    calibration: pd.DataFrame,
    storage: pd.DataFrame,
) -> None:
    GREEN_DIRECT_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    before_report.to_csv(MATCHING_BEFORE_OUTPUT, index=False)
    after_report.to_csv(MATCHING_AFTER_OUTPUT, index=False)
    after_report.to_csv(DEFAULT_MATCHING_OUTPUT, index=False)
    calibration.to_csv(CALIBRATION_OUTPUT, index=False)
    if not storage.empty:
        storage.to_csv(STORAGE_OUTPUT, index=False)


def _validate_smoke_outputs(resource_df: pd.DataFrame, configs: list[AllianceUnitConfig]) -> None:
    required = set(RESOURCE_COLUMNS) | {"rescale_ratio"}
    missing = required - set(resource_df.columns)
    if missing:
        raise ValueError(f"resource_df missing required columns: {sorted(missing)}")

    if not np.allclose(resource_df["baseline_grid_purchase_mw"], resource_df["industrial_load_actual_mw"]):
        raise ValueError("baseline_grid_purchase_mw != industrial_load_actual_mw.")

    for config in configs:
        group = resource_df.loc[resource_df["alliance_id"] == config.alliance_id]
        threshold = group["da_cleared_quantity"] * float(config.max_baseline_load_share)
        if bool((group["industrial_load_actual_mw"] > threshold + 1e-9).any()):
            raise ValueError(f"{config.alliance_id} still exceeds max_baseline_load_share after generation.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate green direct alliance resource data.")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--config", type=str, default=str(default_config_path()))
    parser.add_argument("--output_path", type=str, default=str(DEFAULT_RESOURCE_OUTPUT))
    parser.add_argument("--no_rescale", action="store_true")
    parser.add_argument("--apply_calibration", type=str, default="true")
    parser.add_argument("--calibration_mode", type=str, default="scale_re")
    parser.add_argument("--storage_sizing_enabled", type=str, default="true")
    return parser


def _str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"true", "1", "yes", "y", "on"}:
        return True
    if value in {"false", "0", "no", "n", "off"}:
        return False
    raise ValueError(f"Expected boolean string, got {value!r}.")


def _synthetic_seed_state_df(config_path: Path = DEFAULT_CARBON_ELECTRICITY_CONFIG) -> pd.DataFrame:
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            carbon_config = yaml.safe_load(f) or {}
    else:
        carbon_config = {}
    scenario_df = CarbonElectricityScenarioGenerator.from_config(carbon_config).generate()
    seed_state = scenario_df.copy()
    scenario_cfg = dict(carbon_config.get("scenario", {}) or {})
    steps_per_day = int(scenario_cfg.get("steps_per_day", 96))
    dt_hours = float(scenario_cfg.get("dt_hours", 0.25))
    start = pd.Timestamp(scenario_cfg.get("start_date", "2025-01-01")).normalize()
    idx = np.arange(len(seed_state), dtype=int)
    day_idx = idx // max(1, steps_per_day)
    slot = idx % max(1, steps_per_day)
    seed_state["slot_96"] = slot
    seed_state["trade_date"] = start + pd.to_timedelta(day_idx, unit="D")
    seed_state["datetime"] = seed_state["trade_date"] + pd.to_timedelta(slot * dt_hours, unit="h")
    seed_state["da_cleared_quantity"] = 1e6
    seed_state["da_price_lag_1d_same_slot"] = seed_state["previous_clearing_price"].replace(0.0, 300.0)
    seed_state["da_price_lag_7d_mean_same_slot"] = seed_state["da_price_lag_1d_same_slot"]
    seed_state["da_price_lag_7d_std_same_slot"] = 0.0
    return seed_state


def _run_smoke_test(args: argparse.Namespace) -> None:
    environment, configs = load_green_direct_config(args.config)
    if environment["market_coupling_mode"] != "baseline_replacement":
        raise ValueError("Green direct resources require market_coupling_mode=baseline_replacement.")

    shanxi_state_df = _synthetic_seed_state_df()
    resource_df = load_or_generate_alliance_resources(
        shanxi_state_df,
        configs,
        output_path=args.output_path,
        allow_rescale=not bool(args.no_rescale),
        apply_calibration=_str_to_bool(args.apply_calibration),
        calibration_mode=args.calibration_mode,
        storage_sizing_enabled=_str_to_bool(args.storage_sizing_enabled),
    )
    _validate_smoke_outputs(resource_df, configs)
    before_report = pd.read_csv(MATCHING_BEFORE_OUTPUT)
    report = pd.read_csv(MATCHING_AFTER_OUTPUT)
    calibration = pd.read_csv(CALIBRATION_OUTPUT)
    storage = pd.read_csv(STORAGE_OUTPUT) if STORAGE_OUTPUT.exists() else pd.DataFrame()

    print(f"resource_shape: {resource_df.shape}")
    print("resource_columns:", list(resource_df.columns))
    print("forecast_actual_columns_present:", {"re_forecast_mw", "re_actual_mw"}.issubset(resource_df.columns))
    print("baseline_grid_purchase_equals_industrial_load: True")
    print("baseline_load_share_check: passed")
    print("industry_adapter_status:")
    for config in configs:
        backend_values = sorted(resource_df.loc[resource_df["alliance_id"] == config.alliance_id, "industry_backend"].dropna().unique().tolist())
        solver_values = sorted(resource_df.loc[resource_df["alliance_id"] == config.alliance_id, "solver_status"].dropna().astype(str).unique().tolist())[:3]
        print(f"  {config.alliance_id}: backend={backend_values}, solver_status_sample={solver_values}")
    print("matching_metrics_before:")
    print(
        before_report[
            [
                "alliance_id",
                "total_re_mwh",
                "total_load_mwh",
                "energy_match_ratio",
                "profile_correlation",
            ]
        ].to_string(index=False)
    )
    print("re_capacity_calibration:")
    print(calibration.to_string(index=False))
    print("matching_metrics_after:")
    print(
        report[
            [
                "alliance_id",
                "total_re_mwh",
                "total_load_mwh",
                "energy_match_ratio",
                "profile_correlation",
            ]
        ].to_string(index=False)
    )
    if not storage.empty:
        print("storage_sizing:")
        print(storage.to_string(index=False))


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.smoke_test:
        _run_smoke_test(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
