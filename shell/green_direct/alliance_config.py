from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORAGE_RECOMMENDATION_PATH = PROJECT_ROOT / "Analysis" / "GreenDirect" / "storage_sizing_recommendations.csv"
DEFAULT_CALIBRATED_CONFIG_PATH = PROJECT_ROOT / "shell" / "configs" / "multi_agent_green_direct_calibrated.yaml"


@dataclass(frozen=True)
class AllianceUnitConfig:
    alliance_id: str
    agent_id: str

    re_ids: list[int]
    load_ids: list[int]
    pairs: list[tuple[int, int]]

    node_ids: list[int]
    re_node_ids: list[int]
    load_node_ids: list[int]

    line_capacity_mw: float = 10.0
    direct_price_yuan_mwh: float = 300.0

    export_product_price_yuan_per_ton: float = 5000.0
    product_output_ton_per_mwh: float = 0.2
    product_base_emission_tco2_per_ton: float = 2.0
    product_green_emission_tco2_per_ton: float = 0.5
    cbam_certificate_price_yuan_per_tco2: float = 700.0
    green_premium_yuan_per_ton: float = 0.0

    curtail_penalty_yuan_mwh: float = 30.0
    market_purchase_markup: float = 1.0

    storage_enabled: bool = False
    storage_power_mw: float = 0.0
    storage_energy_mwh: float = 0.0
    storage_soc_init_mwh: float = 0.0

    # True means this unit is a low-carbon retrofit of existing industrial load.
    # The historical da_cleared_quantity already includes its baseline grid demand.
    baseline_replacement: bool = True
    baseline_grid_purchase_mode: str = "full_load"
    max_baseline_load_share: float = 0.05

    industry_model_name: str = "data_indus"
    industry_model_path: str = "data_indus"
    industry_price_signal_mode: str = "lagged_market_price"
    industry_type: str = "powder"
    industry_backend: str = "auto"
    load_scale: float = 1.0
    energy_scale: float = 1.0
    production_scale: float = 1.0
    re_capacity_scale: float = 1.0
    stn_use_milp: bool = False

    # Green-direct policy constraints.
    min_self_consumption_ratio: float = 0.60
    min_green_power_share: float = 0.30
    min_green_power_share_2030: float = 0.35
    green_power_share_target_year: int = 2030
    max_grid_export_ratio: float = 0.20


def default_config_path() -> Path:
    return Path(__file__).resolve().parents[1] / "configs" / "multi_agent_green_direct.yaml"


def default_calibrated_config_path() -> Path:
    return DEFAULT_CALIBRATED_CONFIG_PATH


def _as_int_list(value: Any, field_name: str) -> list[int]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise TypeError(f"{field_name} must be a list, got {type(value).__name__}.")
    return [int(v) for v in value]


def _as_pairs(value: Any) -> list[tuple[int, int]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise TypeError(f"pairs must be a list, got {type(value).__name__}.")

    pairs: list[tuple[int, int]] = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"Each pair must be [re_id, load_id], got {item!r}.")
        pairs.append((int(item[0]), int(item[1])))
    return pairs


def _as_float(data: dict[str, Any], key: str) -> float:
    return float(data[key])


def _as_bool(data: dict[str, Any], key: str) -> bool:
    value = data[key]
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        value_lower = value.strip().lower()
        if value_lower in {"true", "1", "yes", "y"}:
            return True
        if value_lower in {"false", "0", "no", "n"}:
            return False
    raise TypeError(f"{key} must be a boolean, got {value!r}.")


def _build_alliance_config(defaults: dict[str, Any], raw: dict[str, Any]) -> AllianceUnitConfig:
    data = {**defaults, **raw}
    alliance_id = str(data["alliance_id"])
    agent_id = str(data.get("agent_id") or alliance_id)

    re_ids = _as_int_list(data.get("re_ids"), "re_ids")
    load_ids = _as_int_list(data.get("load_ids"), "load_ids")
    pairs = _as_pairs(data.get("pairs"))
    node_ids = _as_int_list(data.get("node_ids"), "node_ids")
    re_node_ids = _as_int_list(data.get("re_node_ids"), "re_node_ids")
    load_node_ids = _as_int_list(data.get("load_node_ids"), "load_node_ids")

    pair_re_ids = {re_id for re_id, _ in pairs}
    pair_load_ids = {load_id for _, load_id in pairs}
    if pair_re_ids and not pair_re_ids.issubset(set(re_ids)):
        raise ValueError(f"{alliance_id} pairs contain re_id not listed in re_ids: {sorted(pair_re_ids - set(re_ids))}")
    if pair_load_ids and not pair_load_ids.issubset(set(load_ids)):
        raise ValueError(
            f"{alliance_id} pairs contain load_id not listed in load_ids: {sorted(pair_load_ids - set(load_ids))}"
        )

    return AllianceUnitConfig(
        alliance_id=alliance_id,
        agent_id=agent_id,
        re_ids=re_ids,
        load_ids=load_ids,
        pairs=pairs,
        node_ids=node_ids,
        re_node_ids=re_node_ids,
        load_node_ids=load_node_ids,
        line_capacity_mw=_as_float(data, "line_capacity_mw"),
        direct_price_yuan_mwh=_as_float(data, "direct_price_yuan_mwh"),
        export_product_price_yuan_per_ton=_as_float(data, "export_product_price_yuan_per_ton"),
        product_output_ton_per_mwh=_as_float(data, "product_output_ton_per_mwh"),
        product_base_emission_tco2_per_ton=_as_float(data, "product_base_emission_tco2_per_ton"),
        product_green_emission_tco2_per_ton=_as_float(data, "product_green_emission_tco2_per_ton"),
        cbam_certificate_price_yuan_per_tco2=_as_float(data, "cbam_certificate_price_yuan_per_tco2"),
        green_premium_yuan_per_ton=_as_float(data, "green_premium_yuan_per_ton"),
        curtail_penalty_yuan_mwh=_as_float(data, "curtail_penalty_yuan_mwh"),
        market_purchase_markup=_as_float(data, "market_purchase_markup"),
        storage_enabled=_as_bool(data, "storage_enabled"),
        storage_power_mw=_as_float(data, "storage_power_mw"),
        storage_energy_mwh=_as_float(data, "storage_energy_mwh"),
        storage_soc_init_mwh=_as_float(data, "storage_soc_init_mwh"),
        baseline_replacement=_as_bool(data, "baseline_replacement"),
        baseline_grid_purchase_mode=str(data["baseline_grid_purchase_mode"]),
        max_baseline_load_share=_as_float(data, "max_baseline_load_share"),
        industry_model_name=str(data["industry_model_name"]),
        industry_model_path=str(data["industry_model_path"]),
        industry_price_signal_mode=str(data["industry_price_signal_mode"]),
        industry_type=str(data["industry_type"]),
        industry_backend=str(data["industry_backend"]),
        load_scale=_as_float(data, "load_scale"),
        energy_scale=_as_float(data, "energy_scale"),
        production_scale=_as_float(data, "production_scale"),
        re_capacity_scale=_as_float(data, "re_capacity_scale"),
        stn_use_milp=_as_bool(data, "stn_use_milp"),
        min_self_consumption_ratio=_as_float(data, "min_self_consumption_ratio"),
        min_green_power_share=_as_float(data, "min_green_power_share"),
        min_green_power_share_2030=_as_float(data, "min_green_power_share_2030"),
        green_power_share_target_year=int(data["green_power_share_target_year"]),
        max_grid_export_ratio=_as_float(data, "max_grid_export_ratio"),
    )


def _find_duplicates(configs: list[AllianceUnitConfig], attr_name: str) -> dict[int, list[str]]:
    owners: dict[int, list[str]] = {}
    for cfg in configs:
        for resource_id in getattr(cfg, attr_name):
            owners.setdefault(int(resource_id), []).append(cfg.alliance_id)
    return {resource_id: ids for resource_id, ids in owners.items() if len(ids) > 1}


def validate_alliance_configs(configs: list[AllianceUnitConfig]) -> None:
    if not configs:
        raise ValueError("At least one alliance must be configured.")

    duplicate_re = _find_duplicates(configs, "re_ids")
    if duplicate_re:
        raise ValueError(
            "Duplicate re_id across alliances is not allowed in the current version: "
            f"{duplicate_re}. If one renewable unit serves multiple users, merge the "
            "connected bipartite component into one alliance first."
        )

    duplicate_load = _find_duplicates(configs, "load_ids")
    if duplicate_load:
        raise ValueError(
            "Duplicate load_id across alliances is not allowed in the current version: "
            f"{duplicate_load}. If one load belongs to multiple renewable pairings, merge the "
            "connected bipartite component into one alliance first."
        )

    for cfg in configs:
        if not cfg.baseline_replacement:
            raise ValueError(f"{cfg.alliance_id} must use baseline_replacement=True.")
        if cfg.baseline_grid_purchase_mode != "full_load":
            raise ValueError(
                f"{cfg.alliance_id} baseline_grid_purchase_mode must be 'full_load' in the current version."
            )
        if cfg.max_baseline_load_share <= 0:
            raise ValueError(f"{cfg.alliance_id} max_baseline_load_share must be positive.")
        if cfg.industry_price_signal_mode not in {
            "lagged_market_price",
            "prev_day_price",
            "flat_direct_price",
        }:
            raise ValueError(
                f"{cfg.alliance_id} uses unsupported industry_price_signal_mode="
                f"{cfg.industry_price_signal_mode!r}."
            )
        if cfg.industry_backend not in {
            "auto",
            "python_stn",
            "python_callable",
            "matlab_engine",
            "csv_template",
            "fallback_synthetic",
        }:
            raise ValueError(f"{cfg.alliance_id} uses unsupported industry_backend={cfg.industry_backend!r}.")
        if cfg.load_scale <= 0 or cfg.energy_scale <= 0 or cfg.production_scale <= 0:
            raise ValueError(f"{cfg.alliance_id} industry scale values must be positive.")
        if cfg.re_capacity_scale <= 0:
            raise ValueError(f"{cfg.alliance_id} re_capacity_scale must be positive.")
        if not 0.0 <= cfg.min_self_consumption_ratio <= 1.0:
            raise ValueError(f"{cfg.alliance_id} min_self_consumption_ratio must be in [0, 1].")
        if not 0.0 <= cfg.min_green_power_share <= 1.0:
            raise ValueError(f"{cfg.alliance_id} min_green_power_share must be in [0, 1].")
        if not 0.0 <= cfg.min_green_power_share_2030 <= 1.0:
            raise ValueError(f"{cfg.alliance_id} min_green_power_share_2030 must be in [0, 1].")
        if cfg.green_power_share_target_year < 2020:
            raise ValueError(f"{cfg.alliance_id} green_power_share_target_year looks invalid.")
        if not 0.0 <= cfg.max_grid_export_ratio <= 1.0:
            raise ValueError(f"{cfg.alliance_id} max_grid_export_ratio must be in [0, 1].")


def load_raw_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Config root must be a mapping, got {type(data).__name__}.")
    return data


def load_environment_config(path: str | Path) -> dict[str, Any]:
    data = load_raw_config(path)
    environment = data.get("environment")
    if not isinstance(environment, dict):
        raise ValueError("Config must contain an environment mapping.")
    if environment.get("market_coupling_mode") != "baseline_replacement":
        raise ValueError("environment.market_coupling_mode must be baseline_replacement.")
    return dict(environment)


def load_alliance_configs(path: str | Path) -> list[AllianceUnitConfig]:
    data = load_raw_config(path)
    defaults = data.get("defaults", {})
    if defaults is None:
        defaults = {}
    if not isinstance(defaults, dict):
        raise TypeError("defaults must be a mapping.")

    raw_alliances = data.get("alliances")
    if not isinstance(raw_alliances, list):
        raise ValueError("Config must contain alliances as a list.")

    configs = [_build_alliance_config(defaults, raw) for raw in raw_alliances]
    validate_alliance_configs(configs)
    return configs


def load_green_direct_config(path: str | Path) -> tuple[dict[str, Any], list[AllianceUnitConfig]]:
    environment = load_environment_config(path)
    alliances = load_alliance_configs(path)
    if int(environment.get("n_agents", -1)) != len(alliances):
        raise ValueError(
            f"environment.n_agents={environment.get('n_agents')} must equal alliance count={len(alliances)}."
        )
    return environment, alliances


def apply_storage_recommendations_to_config(
    config_path: str | Path,
    storage_recommendation_path: str | Path,
    output_path: str | Path,
    enable_storage: bool = True,
    sizing_ratio: float = 1.0,
) -> dict[str, dict[str, float | bool]]:
    config_path = Path(config_path)
    storage_recommendation_path = Path(storage_recommendation_path)
    output_path = Path(output_path)

    data = load_raw_config(config_path)
    environment = data.get("environment", {})
    if environment.get("market_coupling_mode") != "baseline_replacement":
        raise ValueError("market_coupling_mode must remain baseline_replacement.")

    storage_df = pd.read_csv(storage_recommendation_path)
    required = {"alliance_id", "required_storage_energy_mwh", "required_storage_power_mw"}
    missing = required - set(storage_df.columns)
    if missing:
        raise ValueError(f"Storage recommendation file missing columns: {sorted(missing)}")

    recommendations = {
        str(row["alliance_id"]): {
            "storage_enabled": bool(enable_storage),
            "storage_energy_mwh": float(row["required_storage_energy_mwh"]) * float(sizing_ratio),
            "storage_power_mw": float(row["required_storage_power_mw"]) * float(sizing_ratio),
        }
        for _, row in storage_df.iterrows()
    }

    updated: dict[str, dict[str, float | bool]] = {}
    for alliance in data.get("alliances", []):
        alliance_id = str(alliance["alliance_id"])
        if alliance_id not in recommendations:
            raise ValueError(f"Missing storage recommendation for {alliance_id}.")
        rec = recommendations[alliance_id]
        energy = float(rec["storage_energy_mwh"])
        power = float(rec["storage_power_mw"])
        alliance["storage_enabled"] = bool(rec["storage_enabled"])
        alliance["storage_energy_mwh"] = energy
        alliance["storage_power_mw"] = power
        alliance["storage_soc_init_mwh"] = 0.5 * energy
        alliance["baseline_replacement"] = True
        alliance["baseline_grid_purchase_mode"] = "full_load"
        updated[alliance_id] = {
            "storage_enabled": alliance["storage_enabled"],
            "storage_energy_mwh": energy,
            "storage_power_mw": power,
            "storage_soc_init_mwh": alliance["storage_soc_init_mwh"],
        }

    data["environment"]["market_coupling_mode"] = "baseline_replacement"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)

    return updated


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Load and validate green direct alliance configs.")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--apply_storage_recommendations", action="store_true")
    parser.add_argument("--config", type=str, default=str(default_config_path()))
    parser.add_argument("--storage_recommendation_path", type=str, default=str(DEFAULT_STORAGE_RECOMMENDATION_PATH))
    parser.add_argument("--output_path", type=str, default=str(DEFAULT_CALIBRATED_CONFIG_PATH))
    parser.add_argument("--disable_storage", action="store_true")
    parser.add_argument("--sizing_ratio", type=float, default=1.0)
    return parser


def _run_smoke_test(config_path: str | Path) -> None:
    environment, alliances = load_green_direct_config(config_path)
    print(f"alliance_count: {len(alliances)}")
    print(f"market_coupling_mode: {environment['market_coupling_mode']}")
    print(f"environment_n_agents: {environment['n_agents']}")
    print("duplicate_resource_check: passed")
    for cfg in alliances:
        print(
            f"{cfg.alliance_id}: agent_id={cfg.agent_id}, "
            f"re_ids={cfg.re_ids}, load_ids={cfg.load_ids}, pairs={cfg.pairs}, "
            f"node_ids={cfg.node_ids}, baseline_replacement={cfg.baseline_replacement}"
        )
    print(f"n_agents_equals_alliance_count: {int(environment['n_agents']) == len(alliances)}")


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.smoke_test:
        _run_smoke_test(args.config)
    elif args.apply_storage_recommendations:
        updated = apply_storage_recommendations_to_config(
            config_path=args.config,
            storage_recommendation_path=args.storage_recommendation_path,
            output_path=args.output_path,
            enable_storage=not bool(args.disable_storage),
            sizing_ratio=float(args.sizing_ratio),
        )
        print(f"calibrated_config_path: {args.output_path}")
        for alliance_id, values in updated.items():
            print(
                f"{alliance_id}: storage_enabled={values['storage_enabled']}, "
                f"storage_energy_mwh={values['storage_energy_mwh']:.6f}, "
                f"storage_power_mw={values['storage_power_mw']:.6f}, "
                f"storage_soc_init_mwh={values['storage_soc_init_mwh']:.6f}"
            )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
