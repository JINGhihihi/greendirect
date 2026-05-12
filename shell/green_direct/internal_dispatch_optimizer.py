from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shell.green_direct.alliance_config import (
    AllianceUnitConfig,
    default_calibrated_config_path,
    load_alliance_configs,
)
from shell.green_direct.industry_load_model import IndustryLoadOptimizerAdapter
from shell.green_direct.network_model import NetworkConfig, compute_network_limits, load_network_config_from_alliances
from shell.green_direct.reward import RewardParams, compute_export_net_profit_from_dispatch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESOURCE_PATH = PROJECT_ROOT / "data" / "green_direct_alliance_resources.csv"
GREEN_DIRECT_ANALYSIS_DIR = PROJECT_ROOT / "Analysis" / "GreenDirect"
SMOKE_OUTPUT = GREEN_DIRECT_ANALYSIS_DIR / "internal_dispatch_optimizer_smoke.csv"


def _get(mapping: pd.Series | dict | None, key: str, default: Any = 0.0) -> Any:
    if mapping is None:
        return default
    value = mapping.get(key, default) if isinstance(mapping, (pd.Series, dict)) else default
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except TypeError:
        pass
    return value


def _as_float(mapping: pd.Series | dict | None, key: str, default: float = 0.0) -> float:
    return float(_get(mapping, key, default))


def _to_dataframe(resource_row_or_day: pd.Series | dict | pd.DataFrame) -> pd.DataFrame:
    if isinstance(resource_row_or_day, pd.DataFrame):
        return resource_row_or_day.copy()
    if isinstance(resource_row_or_day, pd.Series):
        return pd.DataFrame([resource_row_or_day.to_dict()])
    return pd.DataFrame([dict(resource_row_or_day)])


class GreenDirectInternalDispatchOptimizer:
    """Internal optimizer for a green-direct alliance behind one market agent.

    The market agent only submits external supply and demand bids. This optimizer
    settles the alliance's behind-the-meter dispatch after market clearing:
    industrial STN/RTN load scheduling, direct green supply, storage, grid
    purchase, emergency purchase, curtailment, CBAM cost, and soft policy
    penalties.
    """

    def __init__(
        self,
        *,
        network_config: NetworkConfig | None = None,
        industry_backend: str = "auto",
    ) -> None:
        self.network_config = network_config
        self.industry_backend = industry_backend
        self._industry_adapters: dict[str, IndustryLoadOptimizerAdapter] = {}
        self._schedule_cache: dict[tuple, pd.DataFrame] = {}

    def _adapter(self, cfg: AllianceUnitConfig) -> IndustryLoadOptimizerAdapter:
        if cfg.alliance_id not in self._industry_adapters:
            self._industry_adapters[cfg.alliance_id] = IndustryLoadOptimizerAdapter(
                model_path=cfg.industry_model_path,
                model_name=cfg.industry_model_name,
                backend=cfg.industry_backend or self.industry_backend,
            )
        return self._industry_adapters[cfg.alliance_id]

    def _effective_price_curve(
        self,
        *,
        alliance_config: AllianceUnitConfig,
        resource_day: pd.DataFrame,
        market_info: dict,
        reward_params: RewardParams,
        baseline: bool,
    ) -> np.ndarray:
        n = len(resource_day)
        settlement_price = float(market_info.get("settlement_price", market_info.get("market_purchase_price", 0.0)))
        market_intensity = max(0.0, float(market_info.get("market_carbon_intensity_tco2_per_mwh", 0.0)))
        carbon_gap = max(
            float(reward_params.eu_carbon_price_yuan_per_tco2) - float(reward_params.cn_carbon_price_yuan_per_tco2),
            0.0,
        )
        expected_market_purchase_price = np.full(n, settlement_price, dtype=float)
        if "expected_market_purchase_price_yuan_mwh" in resource_day:
            expected_market_purchase_price = pd.to_numeric(
                resource_day["expected_market_purchase_price_yuan_mwh"],
                errors="coerce",
            ).fillna(settlement_price).to_numpy(dtype=float)
        expected_cbam_cost_per_mwh = carbon_gap * float(reward_params.lambda_cbam) * market_intensity
        direct_green_value = 0.0
        if not baseline:
            direct_green_value = max(settlement_price + expected_cbam_cost_per_mwh - alliance_config.direct_price_yuan_mwh, 0.0)
        return np.maximum(expected_market_purchase_price + expected_cbam_cost_per_mwh - direct_green_value, 0.0)

    @staticmethod
    def _q_direct_forecast(resource_day: pd.DataFrame, cfg: AllianceUnitConfig, baseline: bool) -> np.ndarray:
        if baseline:
            return np.zeros(len(resource_day), dtype=float)
        re_forecast = pd.to_numeric(resource_day.get("re_forecast_mw", 0.0), errors="coerce").fillna(0.0)
        load_forecast = pd.to_numeric(resource_day.get("industrial_load_forecast_mw", 0.0), errors="coerce").fillna(0.0)
        line_capacity = pd.to_numeric(resource_day.get("line_capacity_mw", cfg.line_capacity_mw), errors="coerce").fillna(
            cfg.line_capacity_mw
        )
        return np.minimum(np.minimum(re_forecast.to_numpy(dtype=float), load_forecast.to_numpy(dtype=float)), line_capacity.to_numpy(dtype=float))

    def _industry_schedule(
        self,
        *,
        alliance_config: AllianceUnitConfig,
        resource_day: pd.DataFrame,
        market_info: dict,
        reward_params: RewardParams,
        baseline: bool,
        dt_hours: float,
    ) -> pd.DataFrame:
        resource_day = resource_day.sort_values("slot_96").copy()
        if len(resource_day) == 1:
            resource_day = pd.concat([resource_day] * 96, ignore_index=True)
            resource_day["slot_96"] = np.arange(96, dtype=int)

        trade_date = pd.Timestamp(resource_day["trade_date"].iloc[0] if "trade_date" in resource_day else resource_day["datetime"].iloc[0]).normalize()
        price_curve = self._effective_price_curve(
            alliance_config=alliance_config,
            resource_day=resource_day,
            market_info=market_info,
            reward_params=reward_params,
            baseline=baseline,
        )
        q_direct = self._q_direct_forecast(resource_day, alliance_config, baseline=baseline)
        cache_key = (
            alliance_config.alliance_id,
            str(trade_date.date()),
            "baseline" if baseline else "green_direct",
            round(float(np.mean(price_curve)), 3),
            round(float(np.mean(q_direct)), 3),
            float(dt_hours),
        )
        cached = self._schedule_cache.get(cache_key)
        if cached is not None:
            return cached.copy()

        adapter = self._adapter(alliance_config)
        schedule = adapter.solve_day(
            trade_date=trade_date,
            price_curve_yuan_mwh=np.resize(price_curve, 96),
            alliance_config=alliance_config,
            context={"q_direct_forecast_mw": np.resize(q_direct, 96)},
        )
        self._schedule_cache[cache_key] = schedule.copy()
        return schedule

    @staticmethod
    def _slot_row(schedule: pd.DataFrame, slot_96: int) -> pd.Series:
        match = schedule.loc[schedule["slot_96"].astype(int) == int(slot_96)]
        if match.empty:
            return schedule.iloc[int(slot_96) % len(schedule)]
        return match.iloc[0]

    def _network_limits(self, cfg: AllianceUnitConfig, requested_direct_mw: float, requested_spot_mw: float) -> dict:
        if self.network_config is None:
            return {
                "network_available_direct_mw": min(max(requested_direct_mw, 0.0), cfg.line_capacity_mw),
                "network_available_spot_mw": min(max(requested_spot_mw, 0.0), max(cfg.line_capacity_mw - requested_direct_mw, 0.0)),
                "line_loss_mw": 0.0,
                "network_congestion_penalty": 0.0,
                "network_feasible": True,
                "binding_line_id": "",
            }
        return compute_network_limits(
            cfg.alliance_id,
            requested_direct_mw=requested_direct_mw,
            requested_spot_mw=requested_spot_mw,
            network_state={"network_config": self.network_config},
        )

    def solve(
        self,
        alliance_config: AllianceUnitConfig,
        resource_row_or_day: pd.Series | dict | pd.DataFrame,
        market_info: dict,
        policy_params: dict | None,
        reward_params: RewardParams,
        dt_hours: float = 0.25,
    ) -> dict:
        resource_day = _to_dataframe(resource_row_or_day)
        if "datetime" in resource_day:
            resource_day["datetime"] = pd.to_datetime(resource_day["datetime"])
        if "trade_date" not in resource_day and "datetime" in resource_day:
            resource_day["trade_date"] = resource_day["datetime"].dt.normalize()
        if "slot_96" not in resource_day:
            resource_day["slot_96"] = 0

        slot_96 = int(market_info.get("slot_96", resource_day["slot_96"].iloc[0]))
        resource_row = self._slot_row(resource_day, slot_96)
        storage_state = dict(market_info.get("storage_state", {}) or {})

        schedule = self._industry_schedule(
            alliance_config=alliance_config,
            resource_day=resource_day,
            market_info=market_info,
            reward_params=reward_params,
            baseline=False,
            dt_hours=dt_hours,
        )
        baseline_schedule = self._industry_schedule(
            alliance_config=alliance_config,
            resource_day=resource_day,
            market_info=market_info,
            reward_params=reward_params,
            baseline=True,
            dt_hours=dt_hours,
        )
        slot_schedule = self._slot_row(schedule, slot_96)
        baseline_slot_schedule = self._slot_row(baseline_schedule, slot_96)

        industrial_load_mw = max(0.0, float(slot_schedule["industrial_load_actual_mw"]))
        product_output_ton = max(0.0, float(slot_schedule["product_output_actual_ton"]))
        baseline_load_mw = max(0.0, float(baseline_slot_schedule["industrial_load_actual_mw"]))
        baseline_product_output_ton = max(0.0, float(baseline_slot_schedule["product_output_actual_ton"]))

        re_actual_mw = max(0.0, _as_float(resource_row, "re_actual_mw", 0.0))
        storage_enabled = bool(alliance_config.storage_enabled)
        storage_power_mw = float(alliance_config.storage_power_mw) if storage_enabled else 0.0
        storage_energy_mwh = float(alliance_config.storage_energy_mwh) if storage_enabled else 0.0
        charge_eff = float(reward_params.storage_charge_efficiency)
        discharge_eff = float(reward_params.storage_discharge_efficiency)
        soc_mwh = min(max(float(storage_state.get("storage_soc_mwh", alliance_config.storage_soc_init_mwh)), 0.0), storage_energy_mwh)
        green_soc_mwh = min(max(float(storage_state.get("storage_green_mwh", soc_mwh)), 0.0), soc_mwh)
        grid_soc_mwh = min(max(float(storage_state.get("storage_grid_mwh", soc_mwh - green_soc_mwh)), 0.0), soc_mwh - green_soc_mwh)

        direct_requested_mw = min(industrial_load_mw, re_actual_mw, float(alliance_config.line_capacity_mw))
        direct_limits = self._network_limits(alliance_config, direct_requested_mw, 0.0)
        direct_supply_mw = min(direct_requested_mw, float(direct_limits["network_available_direct_mw"]))
        remaining_load_mw = max(industrial_load_mw - direct_supply_mw, 0.0)

        max_discharge_by_soc_mw = soc_mwh * discharge_eff / max(dt_hours, 1e-9)
        storage_discharge_mw = min(remaining_load_mw, storage_power_mw, max_discharge_by_soc_mw)
        storage_discharge_mwh = storage_discharge_mw * dt_hours
        discharge_input_mwh = storage_discharge_mwh / max(discharge_eff, 1e-9)
        green_discharge_input_mwh = min(green_soc_mwh, discharge_input_mwh)
        grid_discharge_input_mwh = min(grid_soc_mwh, max(discharge_input_mwh - green_discharge_input_mwh, 0.0))
        storage_discharge_green_to_load_mwh = green_discharge_input_mwh * discharge_eff
        storage_discharge_grid_to_load_mwh = grid_discharge_input_mwh * discharge_eff

        market_purchase_need_mw = max(industrial_load_mw - direct_supply_mw - storage_discharge_mw, 0.0)
        cleared_purchase_mw = max(
            0.0,
            float(market_info.get("cleared_purchase_mw", market_info.get("cleared_market_purchase_mw", 0.0))),
        )
        purchase_bid_quantity_mw = max(
            0.0,
            float(market_info.get("purchase_bid_quantity_mw", market_info.get("buy_bid_quantity_mw", 0.0))),
        )
        uncleared_market_purchase_mw = max(purchase_bid_quantity_mw - cleared_purchase_mw, 0.0)
        purchase_bid_cleared_ratio = cleared_purchase_mw / max(purchase_bid_quantity_mw, 1e-9)
        day_ahead_purchase_mw = cleared_purchase_mw
        unused_day_ahead_purchase_mw = max(day_ahead_purchase_mw - market_purchase_need_mw, 0.0)
        emergency_purchase_mw = max(market_purchase_need_mw - day_ahead_purchase_mw, 0.0)
        total_grid_purchase_mw = day_ahead_purchase_mw + emergency_purchase_mw

        market_cleared_spot_mw = max(0.0, float(market_info.get("cleared_spot_mw", 0.0)))
        remaining_re_after_load_mw = max(re_actual_mw - direct_supply_mw, 0.0)
        spot_requested_mw = min(market_cleared_spot_mw, remaining_re_after_load_mw, float(alliance_config.line_capacity_mw))
        final_limits = self._network_limits(alliance_config, direct_supply_mw, spot_requested_mw)
        safe_spot_sell_mw = min(spot_requested_mw, float(final_limits["network_available_spot_mw"]))

        surplus_after_spot_mw = max(re_actual_mw - direct_supply_mw - safe_spot_sell_mw, 0.0)
        available_storage_mwh = max(storage_energy_mwh - soc_mwh + discharge_input_mwh, 0.0)
        max_charge_by_capacity_mw = available_storage_mwh / max(charge_eff * dt_hours, 1e-9)
        storage_charge_mw = min(surplus_after_spot_mw, storage_power_mw, max_charge_by_capacity_mw)
        storage_charge_mwh = storage_charge_mw * dt_hours
        storage_charge_green_mwh = storage_charge_mwh
        storage_charge_grid_mwh = 0.0
        curtailment_mw = max(surplus_after_spot_mw - storage_charge_mw, 0.0)

        green_soc_next = max(green_soc_mwh - green_discharge_input_mwh, 0.0) + storage_charge_green_mwh * charge_eff
        grid_soc_next = max(grid_soc_mwh - grid_discharge_input_mwh, 0.0) + storage_charge_grid_mwh * charge_eff
        soc_next = min(green_soc_next + grid_soc_next, storage_energy_mwh)
        if green_soc_next + grid_soc_next > storage_energy_mwh + 1e-9:
            scale = storage_energy_mwh / max(green_soc_next + grid_soc_next, 1e-9)
            green_soc_next *= scale
            grid_soc_next *= scale

        result = {
            "alliance_id": alliance_config.alliance_id,
            "timestamp": _get(resource_row, "datetime", pd.NaT),
            "slot_96": int(slot_96),
            "industrial_load_actual_mw": float(industrial_load_mw),
            "industrial_load_schedule_mw": float(industrial_load_mw),
            "product_output_actual_ton": float(product_output_ton),
            "baseline_industrial_load_mw": float(baseline_load_mw),
            "baseline_product_output_ton": float(baseline_product_output_ton),
            "direct_supply_mw": float(direct_supply_mw),
            "storage_charge_mw": float(storage_charge_mw),
            "storage_discharge_mw": float(storage_discharge_mw),
            "storage_soc_next_mwh": float(soc_next),
            "storage_green_mwh_next": float(green_soc_next),
            "storage_grid_mwh_next": float(grid_soc_next),
            "market_purchase_need_mw": float(market_purchase_need_mw),
            "market_purchase_mw": float(total_grid_purchase_mw),
            "purchase_bid_quantity_mw": float(purchase_bid_quantity_mw),
            "uncleared_market_purchase_mw": float(uncleared_market_purchase_mw),
            "purchase_bid_cleared_ratio": float(purchase_bid_cleared_ratio),
            "unused_day_ahead_purchase_mw": float(unused_day_ahead_purchase_mw),
            "day_ahead_purchase_mw": float(day_ahead_purchase_mw),
            "emergency_purchase_mw": float(emergency_purchase_mw),
            "total_grid_purchase_mw": float(total_grid_purchase_mw),
            "safe_spot_sell_mw": float(safe_spot_sell_mw),
            "cleared_spot_mw": float(safe_spot_sell_mw),
            "market_cleared_spot_mw": float(market_cleared_spot_mw),
            "cleared_purchase_mw": float(cleared_purchase_mw),
            "cleared_market_purchase_mw": float(day_ahead_purchase_mw),
            "curtailment_mw": float(curtailment_mw),
            "sell_bid_quantity_mw": float(market_info.get("sell_bid_quantity_mw", 0.0)),
            "buy_bid_quantity_mw": float(market_info.get("buy_bid_quantity_mw", 0.0)),
            "sell_price_yuan_mwh": float(market_info.get("sell_price_yuan_mwh", 0.0)),
            "buy_price_yuan_mwh": float(market_info.get("buy_price_yuan_mwh", 0.0)),
            "settlement_price": float(market_info.get("settlement_price", 0.0)),
            "market_purchase_price": float(market_info.get("market_purchase_price", market_info.get("settlement_price", 0.0))),
            "market_carbon_intensity_tco2_per_mwh": float(max(0.0, market_info.get("market_carbon_intensity_tco2_per_mwh", 0.0))),
            "re_actual_mw": float(re_actual_mw),
            "line_loss_mw": float(final_limits.get("line_loss_mw", 0.0)),
            "network_congestion_penalty": float(final_limits.get("network_congestion_penalty", 0.0)),
            "network_feasible": bool(final_limits.get("network_feasible", True)),
            "binding_line_id": str(final_limits.get("binding_line_id", "")),
            "storage_discharge_green_to_load_mwh": float(storage_discharge_green_to_load_mwh),
            "storage_discharge_grid_to_load_mwh": float(storage_discharge_grid_to_load_mwh),
            "storage_charge_green_mwh": float(storage_charge_green_mwh),
            "storage_charge_grid_mwh": float(storage_charge_grid_mwh),
            "storage_origin_assumption": "green-first storage origin tracking",
            "industry_backend": str(slot_schedule.get("industry_backend", "")),
            "industry_solver_status": str(slot_schedule.get("solver_status", "")),
            "surplus_offer_bound_mode": str(market_info.get("surplus_offer_bound_mode", "")),
            "purchase_bound_mode": str(market_info.get("purchase_bound_mode", "")),
        }
        reward, reward_info = compute_export_net_profit_from_dispatch(
            alliance_config=alliance_config,
            dispatch_result=result,
            market_info=market_info,
            reward_params=reward_params,
            dt_hours=dt_hours,
        )
        result["reward"] = float(reward)
        result["reward_info"] = reward_info
        result.update(reward_info)
        return result


def _default_config_for_smoke() -> Path:
    return default_calibrated_config_path()


def _run_smoke_test(config_path: str | Path, resource_path: str | Path) -> None:
    alliances = load_alliance_configs(config_path)
    resource_df = pd.read_csv(resource_path)
    resource_df["datetime"] = pd.to_datetime(resource_df["datetime"])
    network = load_network_config_from_alliances(alliances)
    optimizer = GreenDirectInternalDispatchOptimizer(network_config=network)
    params = RewardParams()

    rows: list[dict] = []
    for cfg in alliances:
        group = resource_df.loc[
            (resource_df["alliance_id"] == cfg.alliance_id)
            & (pd.to_numeric(resource_df["industrial_load_forecast_mw"], errors="coerce") > 0.0)
        ].copy()
        if group.empty:
            group = resource_df.loc[resource_df["alliance_id"] == cfg.alliance_id].copy()
        day = group.loc[group["trade_date"] == group["trade_date"].iloc[len(group) // 2]].copy()
        slot_row = day.iloc[len(day) // 2]
        market_info = {
            "slot_96": int(slot_row["slot_96"]),
            "settlement_price": 300.0,
            "market_purchase_price": 300.0,
            "market_carbon_intensity_tco2_per_mwh": 0.65,
            "cleared_spot_mw": min(float(slot_row["re_actual_mw"]), cfg.line_capacity_mw) * 0.25,
            "cleared_purchase_mw": max(float(slot_row["industrial_load_forecast_mw"]) - float(slot_row["re_forecast_mw"]), 0.0),
            "sell_bid_quantity_mw": min(float(slot_row["re_forecast_mw"]), cfg.line_capacity_mw),
            "buy_bid_quantity_mw": max(float(slot_row["industrial_load_forecast_mw"]) - float(slot_row["re_forecast_mw"]), 0.0),
            "sell_price_yuan_mwh": 300.0,
            "buy_price_yuan_mwh": 300.0,
            "storage_state": {"storage_soc_mwh": cfg.storage_soc_init_mwh, "storage_green_mwh": cfg.storage_soc_init_mwh},
        }
        result = optimizer.solve(cfg, day, market_info, {}, params)
        rows.append(result)
        print(
            f"{cfg.alliance_id}: reward={result['reward']:.2f}, "
            f"raw_profit={result['raw_export_net_profit']:.2f}, "
            f"incremental={result['incremental_export_net_profit']:.2f}, "
            f"load={result['industrial_load_actual_mw']:.2f}, "
            f"direct={result['direct_supply_mw']:.2f}, "
            f"grid={result['total_grid_purchase_mw']:.2f}, "
            f"cbam={result['actual_cbam_cost']:.2f}"
        )

    GREEN_DIRECT_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(SMOKE_OUTPUT, index=False)
    print(f"Saved internal dispatch optimizer smoke test -> {SMOKE_OUTPUT}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Smoke test green-direct internal dispatch optimizer.")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--config", type=str, default=str(_default_config_for_smoke()))
    parser.add_argument("--resource_path", type=str, default=str(DEFAULT_RESOURCE_PATH))
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.smoke_test:
        _run_smoke_test(args.config, args.resource_path)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
