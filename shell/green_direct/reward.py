from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from shell.green_direct.alliance_config import (
    AllianceUnitConfig,
    default_calibrated_config_path,
    default_config_path,
    load_green_direct_config,
)
from shell.green_direct.policy_constraints import compute_green_direct_policy_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GREEN_DIRECT_ANALYSIS_DIR = PROJECT_ROOT / "Analysis" / "GreenDirect"
DEFAULT_RESOURCE_PATH = PROJECT_ROOT / "data" / "green_direct_alliance_resources.csv"
DEFAULT_FEASIBILITY_PATH = GREEN_DIRECT_ANALYSIS_DIR / "feasibility_smoke_test.csv"
REWARD_SMOKE_OUTPUT = GREEN_DIRECT_ANALYSIS_DIR / "reward_smoke_test.csv"
CBAM_SENSITIVITY_OUTPUT = GREEN_DIRECT_ANALYSIS_DIR / "cbam_sensitivity_test.csv"
STORAGE_CARBON_OUTPUT = GREEN_DIRECT_ANALYSIS_DIR / "storage_carbon_origin_test.csv"


@dataclass(frozen=True)
class RewardParams:
    # Carbon prices and CBAM.
    eu_carbon_price_yuan_per_tco2: float = 700.0
    cn_carbon_price_yuan_per_tco2: float = 60.0
    lambda_cbam: float = 1.0

    # Thermal carbon quota and fallback grid emission.
    carbon_quota_omega_tco2_per_mwh: float = 0.728
    default_grid_carbon_intensity_tco2_per_mwh: float = 0.65

    # Electricity costs.
    direct_power_cost_yuan_mwh: float = 0.0
    res_purchase_price_yuan_mwh: float | None = None
    thermal_purchase_price_yuan_mwh: float | None = None
    market_purchase_markup: float = 1.0
    emergency_purchase_markup: float = 1.2
    emergency_purchase_premium_yuan_mwh: float = 100.0
    allow_load_shedding: bool = False

    # Storage costs.
    storage_cycle_cost_yuan_mwh: float = 100.0
    storage_charge_efficiency: float = 0.95
    storage_discharge_efficiency: float = 0.95
    load_adjustment_cost_yuan_mwh: float = 100.0

    # Line and deviation costs.
    line_cost_yuan_mwh: float = 10.0
    deviation_penalty_yuan_mwh: float = 0.0

    # Curtailment cost.
    curtail_penalty_yuan_mwh: float = 30.0

    # Green premium.
    green_premium_yuan_per_ton: float = 0.0

    # Switches.
    cbam_enabled: bool = True
    export_revenue_enabled: bool = True
    spot_revenue_enabled: bool = True
    market_purchase_enabled: bool = True
    use_generator_level_emissions: bool = False
    track_storage_carbon_origin: bool = True
    policy_constraint_penalty_enabled: bool = True
    reward_mode: str = "incremental_export_net_profit"

    # Green-direct policy constraint penalties.
    self_consumption_shortfall_penalty_yuan_mwh: float = 1000.0
    green_power_share_shortfall_penalty_yuan_mwh: float = 1000.0
    grid_export_excess_penalty_yuan_mwh: float = 1000.0
    self_use_ratio_min: float = 0.60
    green_power_share_min: float = 0.30
    export_ratio_max: float = 0.20
    policy_penalty_self_use_yuan: float = 1e5
    policy_penalty_green_share_yuan: float = 1e5
    policy_penalty_export_ratio_yuan: float = 1e5


REWARD_INFO_FIELDS = [
    "export_revenue",
    "green_premium",
    "spot_revenue",
    "market_purchase_cost",
    "direct_power_cost",
    "actual_cbam_cost",
    "curtailment_cost",
    "storage_cost",
    "load_adjustment_cost",
    "line_cost",
    "network_congestion_penalty",
    "deviation_penalty",
    "policy_constraint_penalty",
    "curtailment_flag",
    "policy_violation_flag",
    "cbam_cost_normalized",
    "export_net_profit",
    "baseline_cbam_cost",
    "cbam_cost_saving_vs_baseline",
    "carbon_price_gap",
    "lambda_cbam",
    "indirect_emission_tco2",
    "baseline_indirect_emission_tco2",
    "actual_indirect_emission_tco2",
    "direct_supply_mwh",
    "market_purchase_mwh",
    "re_generation_mwh",
    "self_consumed_green_mwh",
    "green_electricity_consumed_mwh",
    "enterprise_total_electricity_mwh",
    "thermal_purchase_mwh",
    "res_purchase_mwh",
    "grid_mix_purchase_mwh",
    "storage_discharge_green_mwh",
    "storage_discharge_grid_mwh",
    "spot_sell_mwh",
    "curtailment_mwh",
    "product_output_ton",
    "green_power_share",
    "policy_green_power_share",
    "self_consumption_ratio",
    "self_consumption_ratio_min",
    "self_consumption_shortfall_mwh",
    "green_power_share_min",
    "green_power_share_shortfall_mwh",
    "grid_export_ratio",
    "grid_export_ratio_max",
    "grid_export_excess_mwh",
    "policy_constraints_satisfied",
    "effective_emission_tco2_per_ton",
    "base_emission_tco2",
    "actual_emission_tco2",
    "storage_charge_mwh",
    "storage_discharge_mwh",
    "storage_charge_green_mwh",
    "storage_charge_grid_mwh",
    "storage_origin_assumption",
]

MAX_EXPORT_REVENUE_PER_STEP = 1e8
MAX_NET_PROFIT_PER_STEP = 5e8


def _get(mapping: pd.Series | dict | None, key: str, default: Any = 0.0) -> Any:
    if mapping is None:
        return default
    if isinstance(mapping, pd.Series):
        value = mapping.get(key, default)
    else:
        value = mapping.get(key, default)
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


def compute_thermal_generation_cost(q_mwh: float, a: float, b: float, d: float = 0.0) -> float:
    q = float(q_mwh)
    return float(0.5 * float(a) * q * q + float(b) * q + float(d))


def compute_thermal_emission(q_mwh: float, alpha: float, beta: float, delta: float = 0.0) -> float:
    q = float(q_mwh)
    return float(float(alpha) * q * q + float(beta) * q + float(delta))


def compute_thermal_carbon_cost(
    q_mwh: float,
    carbon_price_cn: float,
    omega: float,
    alpha: float,
    beta: float,
    delta: float,
) -> float:
    q = float(q_mwh)
    quota = float(omega) * q
    emission = compute_thermal_emission(q, alpha, beta, delta)
    return float(float(carbon_price_cn) * (emission - quota))


def compute_res_generation_cost(q_mwh: float, a: float, b: float, d: float = 0.0) -> float:
    q = float(q_mwh)
    return float(0.5 * float(a) * q * q + float(b) * q + float(d))


def compute_storage_operation_cost(
    charge_mwh: float,
    discharge_mwh: float,
    cycle_cost_yuan_mwh: float,
    degradation_a: float = 0.0,
    degradation_b: float = 0.0,
) -> float:
    charge = max(0.0, float(charge_mwh))
    discharge = max(0.0, float(discharge_mwh))
    return float(
        float(cycle_cost_yuan_mwh) * (charge + discharge)
        + 0.5 * float(degradation_a) * discharge * discharge
        + float(degradation_b) * discharge
    )


def compute_cbam_cost(
    indirect_emission_tco2: float,
    eu_carbon_price_yuan_per_tco2: float,
    cn_carbon_price_yuan_per_tco2: float,
    lambda_cbam: float,
) -> float:
    carbon_price_gap = max(
        float(eu_carbon_price_yuan_per_tco2) - float(cn_carbon_price_yuan_per_tco2),
        0.0,
    )
    return float(carbon_price_gap * float(lambda_cbam) * max(0.0, float(indirect_emission_tco2)))


def _carbon_price_gap(params: RewardParams) -> float:
    return max(params.eu_carbon_price_yuan_per_tco2 - params.cn_carbon_price_yuan_per_tco2, 0.0)


def decompose_market_purchase(
    market_purchase_mwh: float,
    market_info: dict | None,
    reward_params: RewardParams,
) -> dict[str, float]:
    market_info = dict(market_info or {})
    market_purchase = max(0.0, float(market_purchase_mwh))

    if "thermal_purchase_mwh" in market_info or "res_purchase_mwh" in market_info:
        thermal_mwh = max(0.0, float(market_info.get("thermal_purchase_mwh", 0.0)))
        res_mwh = max(0.0, float(market_info.get("res_purchase_mwh", 0.0)))
        grid_mix_mwh = max(0.0, market_purchase - thermal_mwh - res_mwh)

        thermal_price = float(
            market_info.get(
                "thermal_price",
                reward_params.thermal_purchase_price_yuan_mwh
                if reward_params.thermal_purchase_price_yuan_mwh is not None
                else market_info.get("market_purchase_price", market_info.get("settlement_price", 0.0)),
            )
        )
        res_price = float(
            market_info.get(
                "res_price",
                reward_params.res_purchase_price_yuan_mwh
                if reward_params.res_purchase_price_yuan_mwh is not None
                else market_info.get("market_purchase_price", market_info.get("settlement_price", 0.0)),
            )
        )
        grid_price = float(market_info.get("market_purchase_price", market_info.get("settlement_price", thermal_price)))

        params = market_info.get("thermal_emission_params", {}) or {}
        if reward_params.use_generator_level_emissions and params:
            alpha = float(params.get("alpha", 0.0))
            beta = float(params.get("beta", reward_params.default_grid_carbon_intensity_tco2_per_mwh))
            delta = float(params.get("delta", 0.0))
            thermal_emission = compute_thermal_emission(thermal_mwh, alpha, beta, delta)
        else:
            thermal_emission = thermal_mwh * reward_params.default_grid_carbon_intensity_tco2_per_mwh
        grid_emission_factor = float(
            market_info.get(
                "market_purchase_emission_factor",
                market_info.get(
                    "market_carbon_intensity_tco2_per_mwh",
                    reward_params.default_grid_carbon_intensity_tco2_per_mwh,
                ),
            )
        )
        grid_emission = grid_mix_mwh * grid_emission_factor

        return {
            "thermal_purchase_mwh": thermal_mwh,
            "res_purchase_mwh": res_mwh,
            "grid_mix_purchase_mwh": grid_mix_mwh,
            "thermal_purchase_cost": thermal_price * thermal_mwh,
            "res_purchase_cost": res_price * res_mwh,
            "grid_mix_purchase_cost": grid_price * grid_mix_mwh,
            "thermal_purchase_indirect_emission_tco2": thermal_emission,
            "grid_mix_purchase_indirect_emission_tco2": grid_emission,
            "grid_indirect_emission_tco2": thermal_emission + grid_emission,
        }

    market_purchase_price = float(market_info.get("market_purchase_price", market_info.get("settlement_price", 0.0)))
    grid_emission_factor = float(
        market_info.get(
            "market_purchase_emission_factor",
            market_info.get(
                "market_carbon_intensity_tco2_per_mwh",
                reward_params.default_grid_carbon_intensity_tco2_per_mwh,
            ),
        )
    )
    grid_emission = grid_emission_factor * market_purchase
    return {
        "thermal_purchase_mwh": 0.0,
        "res_purchase_mwh": 0.0,
        "grid_mix_purchase_mwh": market_purchase,
        "thermal_purchase_cost": 0.0,
        "res_purchase_cost": 0.0,
        "grid_mix_purchase_cost": market_purchase_price * market_purchase,
        "thermal_purchase_indirect_emission_tco2": 0.0,
        "grid_mix_purchase_indirect_emission_tco2": grid_emission,
        "grid_indirect_emission_tco2": grid_emission,
    }


def _infer_storage_origin(
    resource_row: pd.Series | dict | None,
    feasibility_info: dict,
    dt_hours: float,
    params: RewardParams,
) -> dict[str, float | str]:
    charge_mwh = max(0.0, _as_float(feasibility_info, "storage_charge_mw") * dt_hours)
    discharge_mwh = max(0.0, _as_float(feasibility_info, "storage_discharge_mw") * dt_hours)

    explicit_keys = {
        "storage_charge_green_mwh",
        "storage_charge_grid_mwh",
        "storage_discharge_green_mwh",
        "storage_discharge_grid_mwh",
    }
    if explicit_keys.issubset(feasibility_info):
        return {
            "storage_charge_mwh": charge_mwh,
            "storage_discharge_mwh": discharge_mwh,
            "storage_charge_green_mwh": max(0.0, float(feasibility_info["storage_charge_green_mwh"])),
            "storage_charge_grid_mwh": max(0.0, float(feasibility_info["storage_charge_grid_mwh"])),
            "storage_discharge_green_mwh": max(0.0, float(feasibility_info["storage_discharge_green_mwh"])),
            "storage_discharge_grid_mwh": max(0.0, float(feasibility_info["storage_discharge_grid_mwh"])),
            "storage_origin_assumption": "explicit",
        }

    if not params.track_storage_carbon_origin:
        return {
            "storage_charge_mwh": charge_mwh,
            "storage_discharge_mwh": discharge_mwh,
            "storage_charge_green_mwh": 0.0,
            "storage_charge_grid_mwh": charge_mwh,
            "storage_discharge_green_mwh": 0.0,
            "storage_discharge_grid_mwh": discharge_mwh,
            "storage_origin_assumption": "tracking_disabled_grid_default",
        }

    re_mwh = _as_float(resource_row, "re_actual_mw") * dt_hours
    direct_mwh = _as_float(feasibility_info, "direct_supply_mw") * dt_hours
    spot_mwh = _as_float(feasibility_info, "safe_spot_sell_mw") * dt_hours
    curtail_mwh = _as_float(feasibility_info, "curtailment_mw") * dt_hours
    surplus_green_for_charge = max(re_mwh - direct_mwh - spot_mwh - curtail_mwh, 0.0)
    charge_green = min(charge_mwh, surplus_green_for_charge)
    charge_grid = max(charge_mwh - charge_green, 0.0)

    # Without full historical SOC color, infer green-first. Current-step grid
    # charge is treated as the first grid-origin share available for discharge.
    discharge_grid = min(discharge_mwh, charge_grid)
    discharge_green = max(discharge_mwh - discharge_grid, 0.0)

    return {
        "storage_charge_mwh": charge_mwh,
        "storage_discharge_mwh": discharge_mwh,
        "storage_charge_green_mwh": charge_green,
        "storage_charge_grid_mwh": charge_grid,
        "storage_discharge_green_mwh": discharge_green,
        "storage_discharge_grid_mwh": discharge_grid,
        "storage_origin_assumption": "inferred_green_first",
    }


def _params_from_config(config_path: str | Path | None) -> RewardParams:
    if config_path is None:
        return RewardParams()
    path = Path(config_path)
    if not path.exists():
        return RewardParams()
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    reward_cfg = data.get("reward", {}) or {}
    allowed = set(RewardParams.__dataclass_fields__)
    return RewardParams(**{k: v for k, v in reward_cfg.items() if k in allowed})


def compute_export_net_profit_from_dispatch(
    alliance_config: AllianceUnitConfig,
    dispatch_result: dict,
    market_info: dict | None,
    reward_params: RewardParams | None = None,
    dt_hours: float = 0.25,
) -> tuple[float, dict]:
    """Compute green-direct reward from internal dispatch outputs.

    CBAM is treated only as a cost term in export net profit. The diagnostic
    CBAM saving versus baseline is reported but never added back into reward.
    """

    params = reward_params or RewardParams()
    market_info = dict(market_info or {})
    dispatch = dict(dispatch_result or {})
    dt = float(dt_hours)

    settlement_price = float(
        dispatch.get(
            "settlement_price",
            market_info.get("settlement_price", market_info.get("market_purchase_price", 0.0)),
        )
    )
    market_purchase_price = float(
        dispatch.get("market_purchase_price", market_info.get("market_purchase_price", settlement_price))
    )
    market_carbon_intensity = max(0.0, float(
        dispatch.get(
            "market_carbon_intensity_tco2_per_mwh",
            market_info.get("market_carbon_intensity_tco2_per_mwh", params.default_grid_carbon_intensity_tco2_per_mwh),
        )
    ))
    carbon_gap = _carbon_price_gap(params)

    industrial_load_mw = max(0.0, _as_float(dispatch, "industrial_load_actual_mw", 0.0))
    product_output_ton = max(0.0, _as_float(dispatch, "product_output_actual_ton", 0.0))
    direct_supply_mw = max(0.0, _as_float(dispatch, "direct_supply_mw", 0.0))
    day_ahead_purchase_mw = max(0.0, _as_float(dispatch, "day_ahead_purchase_mw", 0.0))
    emergency_purchase_mw = max(0.0, _as_float(dispatch, "emergency_purchase_mw", 0.0))
    spot_sell_mw = max(0.0, _as_float(dispatch, "safe_spot_sell_mw", _as_float(dispatch, "cleared_spot_mw", 0.0)))
    curtailment_mw = max(0.0, _as_float(dispatch, "curtailment_mw", 0.0))
    re_actual_mw = max(0.0, _as_float(dispatch, "re_actual_mw", 0.0))
    storage_charge_mw = max(0.0, _as_float(dispatch, "storage_charge_mw", 0.0))
    storage_discharge_mw = max(0.0, _as_float(dispatch, "storage_discharge_mw", 0.0))

    direct_supply_mwh = direct_supply_mw * dt
    day_ahead_purchase_mwh = day_ahead_purchase_mw * dt
    emergency_purchase_mwh = emergency_purchase_mw * dt
    grid_purchase_mwh = day_ahead_purchase_mwh + emergency_purchase_mwh
    spot_sell_mwh = spot_sell_mw * dt
    curtailment_mwh = curtailment_mw * dt
    available_re_generation_mwh = re_actual_mw * dt
    total_industrial_load_mwh = industrial_load_mw * dt
    storage_charge_mwh = storage_charge_mw * dt
    storage_discharge_mwh = storage_discharge_mw * dt

    storage_charge_green_mwh = max(0.0, _as_float(dispatch, "storage_charge_green_mwh", storage_charge_mwh))
    storage_charge_grid_mwh = max(0.0, _as_float(dispatch, "storage_charge_grid_mwh", 0.0))
    storage_discharge_green_to_load_mwh = max(
        0.0,
        _as_float(dispatch, "storage_discharge_green_to_load_mwh", _as_float(dispatch, "storage_discharge_green_mwh", 0.0)),
    )
    storage_discharge_grid_to_load_mwh = max(
        0.0,
        _as_float(dispatch, "storage_discharge_grid_to_load_mwh", _as_float(dispatch, "storage_discharge_grid_mwh", 0.0)),
    )

    day_ahead_purchase_cost = market_purchase_price * day_ahead_purchase_mwh * float(params.market_purchase_markup)
    emergency_purchase_price = (
        market_purchase_price * float(params.emergency_purchase_markup)
        + float(params.emergency_purchase_premium_yuan_mwh)
    )
    emergency_purchase_cost = emergency_purchase_price * emergency_purchase_mwh
    market_purchase_cost = day_ahead_purchase_cost + emergency_purchase_cost
    if not params.market_purchase_enabled:
        market_purchase_cost = 0.0

    grid_indirect_emission_tco2 = (
        grid_purchase_mwh + storage_discharge_grid_to_load_mwh
    ) * market_carbon_intensity
    actual_cbam_cost = (
        compute_cbam_cost(
            grid_indirect_emission_tco2,
            params.eu_carbon_price_yuan_per_tco2,
            params.cn_carbon_price_yuan_per_tco2,
            params.lambda_cbam,
        )
        if params.cbam_enabled
        else 0.0
    )

    export_revenue = (
        float(alliance_config.export_product_price_yuan_per_ton) * product_output_ton
        if params.export_revenue_enabled
        else 0.0
    )
    export_revenue = min(float(export_revenue), MAX_EXPORT_REVENUE_PER_STEP)
    spot_revenue = settlement_price * spot_sell_mwh if params.spot_revenue_enabled else 0.0
    green_energy_used_by_load_mwh = direct_supply_mwh + storage_discharge_green_to_load_mwh
    green_power_share = green_energy_used_by_load_mwh / max(total_industrial_load_mwh, 1e-9)
    green_power_share = min(max(green_power_share, 0.0), 1.0)
    green_premium_rate = float(alliance_config.green_premium_yuan_per_ton or params.green_premium_yuan_per_ton)
    green_premium = green_premium_rate * product_output_ton * green_power_share

    direct_power_cost = float(params.direct_power_cost_yuan_mwh) * direct_supply_mwh
    storage_cost = compute_storage_operation_cost(
        storage_charge_mwh,
        storage_discharge_mwh,
        params.storage_cycle_cost_yuan_mwh,
    )
    line_cost = float(params.line_cost_yuan_mwh) * (direct_supply_mwh + spot_sell_mwh)
    curtailment_cost = float(alliance_config.curtail_penalty_yuan_mwh or params.curtail_penalty_yuan_mwh) * curtailment_mwh
    sell_bid_quantity_mw = max(0.0, _as_float(dispatch, "sell_bid_quantity_mw", spot_sell_mw))
    deviation_penalty = float(params.deviation_penalty_yuan_mwh) * abs(sell_bid_quantity_mw - spot_sell_mw) * dt

    baseline_load_mw = max(0.0, _as_float(dispatch, "baseline_industrial_load_mw", industrial_load_mw))
    load_adjustment_mwh = abs(industrial_load_mw - baseline_load_mw) * dt
    load_adjustment_cost = float(params.load_adjustment_cost_yuan_mwh) * load_adjustment_mwh

    self_use_mwh = direct_supply_mwh + storage_charge_green_mwh
    self_use_ratio = self_use_mwh / max(available_re_generation_mwh, 1e-9)
    if available_re_generation_mwh <= 1e-9:
        self_use_ratio = 1.0
    export_ratio = spot_sell_mwh / max(available_re_generation_mwh, 1e-9)
    if available_re_generation_mwh <= 1e-9:
        export_ratio = 0.0
    self_use_ratio_min = float(params.self_use_ratio_min if params.self_use_ratio_min is not None else alliance_config.min_self_consumption_ratio)
    green_power_share_min = float(params.green_power_share_min if params.green_power_share_min is not None else alliance_config.min_green_power_share)
    export_ratio_max = float(params.export_ratio_max if params.export_ratio_max is not None else alliance_config.max_grid_export_ratio)
    self_use_penalty = float(params.policy_penalty_self_use_yuan) * max(0.0, self_use_ratio_min - self_use_ratio) ** 2
    green_share_penalty = float(params.policy_penalty_green_share_yuan) * max(0.0, green_power_share_min - green_power_share) ** 2
    export_ratio_penalty = float(params.policy_penalty_export_ratio_yuan) * max(0.0, export_ratio - export_ratio_max) ** 2
    policy_violation_penalty = self_use_penalty + green_share_penalty + export_ratio_penalty
    if not params.policy_constraint_penalty_enabled:
        policy_violation_penalty = 0.0
        self_use_penalty = 0.0
        green_share_penalty = 0.0
        export_ratio_penalty = 0.0

    raw_export_net_profit = (
        export_revenue
        + spot_revenue
        + green_premium
        - market_purchase_cost
        - actual_cbam_cost
        - direct_power_cost
        - storage_cost
        - load_adjustment_cost
        - line_cost
        - curtailment_cost
        - policy_violation_penalty
        - deviation_penalty
    )
    raw_export_net_profit = max(
        min(float(raw_export_net_profit), MAX_NET_PROFIT_PER_STEP),
        -MAX_NET_PROFIT_PER_STEP,
    )

    baseline_product_output_ton = max(0.0, _as_float(dispatch, "baseline_product_output_ton", product_output_ton))
    baseline_grid_purchase_mwh = baseline_load_mw * dt
    baseline_export_revenue = (
        float(alliance_config.export_product_price_yuan_per_ton) * baseline_product_output_ton
        if params.export_revenue_enabled
        else 0.0
    )
    baseline_market_purchase_cost = market_purchase_price * baseline_grid_purchase_mwh * float(params.market_purchase_markup)
    baseline_indirect_emission_tco2 = baseline_grid_purchase_mwh * market_carbon_intensity
    baseline_cbam_cost = (
        compute_cbam_cost(
            baseline_indirect_emission_tco2,
            params.eu_carbon_price_yuan_per_tco2,
            params.cn_carbon_price_yuan_per_tco2,
            params.lambda_cbam,
        )
        if params.cbam_enabled
        else 0.0
    )
    baseline_export_net_profit = baseline_export_revenue - baseline_market_purchase_cost - baseline_cbam_cost
    incremental_export_net_profit = raw_export_net_profit - baseline_export_net_profit
    market_policy_reward = (
        spot_revenue
        - market_purchase_cost
        - storage_cost
        - load_adjustment_cost
        - curtailment_cost
        - policy_violation_penalty
    )
    reward_mode = str(params.reward_mode or "incremental_export_net_profit")
    if reward_mode == "raw_export_net_profit":
        reward = raw_export_net_profit
    elif reward_mode == "incremental_export_net_profit":
        reward = incremental_export_net_profit
    elif reward_mode in {"market_policy", "stage1_market_policy"}:
        reward = market_policy_reward
    else:
        raise ValueError(f"Unsupported reward_mode: {reward_mode!r}")

    cbam_cost_saving_vs_baseline = baseline_cbam_cost - actual_cbam_cost
    policy_constraints_satisfied = bool(
        self_use_ratio >= self_use_ratio_min - 1e-9
        and green_power_share >= green_power_share_min - 1e-9
        and export_ratio <= export_ratio_max + 1e-9
    )
    actual_emission = product_output_ton * float(alliance_config.product_green_emission_tco2_per_ton) + grid_indirect_emission_tco2
    base_emission = product_output_ton * float(alliance_config.product_base_emission_tco2_per_ton)
    effective_emission_per_ton = actual_emission / max(product_output_ton, 1e-9)

    info = {
        "reward_mode": reward_mode,
        "export_revenue": float(export_revenue),
        "spot_revenue": float(spot_revenue),
        "green_premium": float(green_premium),
        "market_purchase_cost": float(market_purchase_cost),
        "day_ahead_purchase_cost": float(day_ahead_purchase_cost),
        "emergency_purchase_cost": float(emergency_purchase_cost),
        "emergency_purchase_price": float(emergency_purchase_price),
        "actual_cbam_cost": float(actual_cbam_cost),
        "direct_power_cost": float(direct_power_cost),
        "storage_cost": float(storage_cost),
        "load_adjustment_mwh": float(load_adjustment_mwh),
        "load_adjustment_cost": float(load_adjustment_cost),
        "line_cost": float(line_cost),
        "curtailment_cost": float(curtailment_cost),
        "deviation_penalty": float(deviation_penalty),
        "policy_violation_penalty": float(policy_violation_penalty),
        "policy_constraint_penalty": float(policy_violation_penalty),
        "self_use_penalty": float(self_use_penalty),
        "green_share_penalty": float(green_share_penalty),
        "export_ratio_penalty": float(export_ratio_penalty),
        "raw_export_net_profit": float(raw_export_net_profit),
        "export_net_profit": float(raw_export_net_profit),
        "baseline_export_revenue": float(baseline_export_revenue),
        "baseline_market_purchase_cost": float(baseline_market_purchase_cost),
        "baseline_cbam_cost": float(baseline_cbam_cost),
        "baseline_export_net_profit": float(baseline_export_net_profit),
        "incremental_export_net_profit": float(incremental_export_net_profit),
        "market_policy_reward": float(market_policy_reward),
        "cbam_cost_saving_vs_baseline": float(cbam_cost_saving_vs_baseline),
        "carbon_price_gap": float(carbon_gap),
        "lambda_cbam": float(params.lambda_cbam),
        "grid_indirect_emission_tco2": float(grid_indirect_emission_tco2),
        "indirect_emission_tco2": float(grid_indirect_emission_tco2),
        "baseline_indirect_emission_tco2": float(baseline_indirect_emission_tco2),
        "actual_indirect_emission_tco2": float(grid_indirect_emission_tco2),
        "direct_supply_mwh": float(direct_supply_mwh),
        "day_ahead_purchase_mwh": float(day_ahead_purchase_mwh),
        "emergency_purchase_mwh": float(emergency_purchase_mwh),
        "market_purchase_mwh": float(grid_purchase_mwh),
        "total_grid_purchase_mwh": float(grid_purchase_mwh),
        "re_generation_mwh": float(available_re_generation_mwh),
        "self_use_mwh": float(self_use_mwh),
        "self_consumed_green_mwh": float(self_use_mwh),
        "green_energy_used_by_load_mwh": float(green_energy_used_by_load_mwh),
        "green_electricity_consumed_mwh": float(green_energy_used_by_load_mwh),
        "enterprise_total_electricity_mwh": float(total_industrial_load_mwh),
        "spot_sell_mwh": float(spot_sell_mwh),
        "curtailment_mwh": float(curtailment_mwh),
        "product_output_ton": float(product_output_ton),
        "green_power_share": float(green_power_share),
        "policy_green_power_share": float(green_power_share),
        "self_use_ratio": float(self_use_ratio),
        "self_consumption_ratio": float(self_use_ratio),
        "self_consumption_ratio_min": float(self_use_ratio_min),
        "self_consumption_shortfall_mwh": float(max(0.0, self_use_ratio_min - self_use_ratio) * available_re_generation_mwh),
        "green_power_share_min": float(green_power_share_min),
        "green_power_share_shortfall_mwh": float(max(0.0, green_power_share_min - green_power_share) * total_industrial_load_mwh),
        "export_ratio": float(export_ratio),
        "grid_export_ratio": float(export_ratio),
        "grid_export_ratio_max": float(export_ratio_max),
        "grid_export_excess_mwh": float(max(0.0, export_ratio - export_ratio_max) * available_re_generation_mwh),
        "policy_constraints_satisfied": policy_constraints_satisfied,
        "effective_emission_tco2_per_ton": float(effective_emission_per_ton),
        "base_emission_tco2": float(base_emission),
        "actual_emission_tco2": float(actual_emission),
        "storage_charge_mwh": float(storage_charge_mwh),
        "storage_discharge_mwh": float(storage_discharge_mwh),
        "storage_charge_green_mwh": float(storage_charge_green_mwh),
        "storage_charge_grid_mwh": float(storage_charge_grid_mwh),
        "storage_discharge_green_mwh": float(storage_discharge_green_to_load_mwh),
        "storage_discharge_grid_mwh": float(storage_discharge_grid_to_load_mwh),
        "storage_origin_assumption": str(dispatch.get("storage_origin_assumption", "green-first storage origin tracking")),
    }
    return float(reward), info


def compute_export_net_profit_reward(
    alliance_config: AllianceUnitConfig,
    resource_row: pd.Series | dict,
    feasibility_info: dict,
    market_info: dict | None,
    reward_params: RewardParams | None = None,
    dt_hours: float = 0.25,
) -> tuple[float, dict]:
    params = reward_params or RewardParams()
    market_info = dict(market_info or {})

    direct_supply_mwh = max(0.0, _as_float(feasibility_info, "direct_supply_mw") * dt_hours)
    market_purchase_mwh = max(0.0, _as_float(feasibility_info, "market_purchase_mw") * dt_hours)
    spot_sell_mwh = max(0.0, _as_float(feasibility_info, "safe_spot_sell_mw") * dt_hours)
    curtailment_mwh = max(0.0, _as_float(feasibility_info, "curtailment_mw") * dt_hours)
    delivered_green_mwh = max(0.0, _as_float(feasibility_info, "delivered_green_mw") * dt_hours)
    baseline_grid_purchase_mwh = max(0.0, _as_float(feasibility_info, "baseline_grid_purchase_mw") * dt_hours)

    storage_origin = _infer_storage_origin(resource_row, feasibility_info, dt_hours, params)
    storage_charge_mwh = float(storage_origin["storage_charge_mwh"])
    storage_discharge_mwh = float(storage_origin["storage_discharge_mwh"])
    storage_discharge_green_mwh = float(storage_origin["storage_discharge_green_mwh"])
    storage_discharge_grid_mwh = float(storage_origin["storage_discharge_grid_mwh"])

    market_decomp = decompose_market_purchase(market_purchase_mwh, market_info, params)
    market_purchase_cost = (
        market_decomp["thermal_purchase_cost"]
        + market_decomp["res_purchase_cost"]
        + market_decomp["grid_mix_purchase_cost"]
    )
    if not params.market_purchase_enabled:
        market_purchase_cost = 0.0

    settlement_price = float(
        market_info.get(
            "settlement_price",
            market_info.get("actual_price", _as_float(feasibility_info, "bid_price", 0.0)),
        )
    )
    cleared_spot_mw = max(0.0, float(market_info.get("cleared_spot_mw", _as_float(feasibility_info, "safe_spot_sell_mw"))))
    cleared_spot_mwh = cleared_spot_mw * dt_hours
    spot_revenue = settlement_price * cleared_spot_mwh if params.spot_revenue_enabled else 0.0

    product_output_ton = _as_float(resource_row, "product_output_actual_ton", np.nan)
    if not np.isfinite(product_output_ton):
        industrial_load_served_mwh = direct_supply_mwh + market_purchase_mwh + storage_discharge_mwh
        product_output_ton = float(alliance_config.product_output_ton_per_mwh) * industrial_load_served_mwh
    product_output_ton = max(0.0, product_output_ton)

    export_revenue = (
        float(alliance_config.export_product_price_yuan_per_ton) * product_output_ton
        if params.export_revenue_enabled
        else 0.0
    )

    green_energy_used_mwh = direct_supply_mwh + storage_discharge_green_mwh
    industrial_load_served_mwh = max(direct_supply_mwh + market_purchase_mwh, 0.0)
    if industrial_load_served_mwh <= 1e-9 and product_output_ton > 0:
        industrial_load_served_mwh = product_output_ton / max(float(alliance_config.product_output_ton_per_mwh), 1e-9)
    green_power_share = min(max(green_energy_used_mwh / max(industrial_load_served_mwh, 1e-9), 0.0), 1.0)
    green_premium_rate = float(alliance_config.green_premium_yuan_per_ton or params.green_premium_yuan_per_ton)
    green_premium = green_premium_rate * product_output_ton * green_power_share

    baseline_indirect_emission = baseline_grid_purchase_mwh * params.default_grid_carbon_intensity_tco2_per_mwh
    baseline_cbam_cost = (
        compute_cbam_cost(
            baseline_indirect_emission,
            params.eu_carbon_price_yuan_per_tco2,
            params.cn_carbon_price_yuan_per_tco2,
            params.lambda_cbam,
        )
        if params.cbam_enabled
        else 0.0
    )

    storage_discharge_grid_emission = storage_discharge_grid_mwh * params.default_grid_carbon_intensity_tco2_per_mwh
    actual_indirect_emission = market_decomp["grid_indirect_emission_tco2"] + storage_discharge_grid_emission
    actual_cbam_cost = (
        compute_cbam_cost(
            actual_indirect_emission,
            params.eu_carbon_price_yuan_per_tco2,
            params.cn_carbon_price_yuan_per_tco2,
            params.lambda_cbam,
        )
        if params.cbam_enabled
        else 0.0
    )
    cbam_saving = baseline_cbam_cost - actual_cbam_cost

    direct_power_cost = params.direct_power_cost_yuan_mwh * direct_supply_mwh
    curtailment_cost = float(alliance_config.curtail_penalty_yuan_mwh or params.curtail_penalty_yuan_mwh) * curtailment_mwh
    storage_cost = compute_storage_operation_cost(
        storage_charge_mwh,
        storage_discharge_mwh,
        params.storage_cycle_cost_yuan_mwh,
    )
    baseline_load_mwh = max(0.0, _as_float(feasibility_info, "baseline_grid_purchase_mw", industrial_load_served_mwh / max(dt_hours, 1e-9))) * dt_hours
    load_adjustment_mwh = abs(industrial_load_served_mwh - baseline_load_mwh)
    load_adjustment_cost = float(params.load_adjustment_cost_yuan_mwh) * load_adjustment_mwh
    line_cost = params.line_cost_yuan_mwh * delivered_green_mwh
    network_congestion_penalty = _as_float(feasibility_info, "network_congestion_penalty")
    requested_spot_mw = _as_float(feasibility_info, "requested_spot_sell_mw")
    deviation_penalty = params.deviation_penalty_yuan_mwh * abs(requested_spot_mw - cleared_spot_mw) * dt_hours
    policy_metrics = compute_green_direct_policy_metrics(
        resource_row=resource_row,
        feasibility_info=feasibility_info,
        alliance_config=alliance_config,
        dt_hours=dt_hours,
    )
    policy_constraint_penalty = 0.0
    if params.policy_constraint_penalty_enabled:
        policy_constraint_penalty = (
            params.self_consumption_shortfall_penalty_yuan_mwh
            * float(policy_metrics["self_consumption_shortfall_mwh"])
            + params.green_power_share_shortfall_penalty_yuan_mwh
            * float(policy_metrics["green_power_share_shortfall_mwh"])
            + params.grid_export_excess_penalty_yuan_mwh
            * float(policy_metrics["grid_export_excess_mwh"])
        )

    export_net_profit = (
        export_revenue
        + green_premium
        + spot_revenue
        - market_purchase_cost
        - direct_power_cost
        - actual_cbam_cost
        - curtailment_cost
        - storage_cost
        - load_adjustment_cost
        - line_cost
        - network_congestion_penalty
        - deviation_penalty
        - policy_constraint_penalty
    )
    market_policy_reward = (
        spot_revenue
        - market_purchase_cost
        - storage_cost
        - load_adjustment_cost
        - curtailment_cost
        - policy_constraint_penalty
    )
    reward_mode = str(params.reward_mode or "incremental_export_net_profit")
    reward = market_policy_reward if reward_mode in {"market_policy", "stage1_market_policy"} else export_net_profit
    export_net_profit = max(
        min(float(export_net_profit), MAX_NET_PROFIT_PER_STEP),
        -MAX_NET_PROFIT_PER_STEP,
    )

    base_emission = product_output_ton * float(alliance_config.product_base_emission_tco2_per_ton)
    actual_process_emission = product_output_ton * float(alliance_config.product_green_emission_tco2_per_ton)
    actual_emission = actual_process_emission + actual_indirect_emission
    effective_emission_per_ton = actual_emission / max(product_output_ton, 1e-9)
    max_possible_cbam_cost = max(float(baseline_cbam_cost), float(actual_cbam_cost), 1e-9)
    curtailment_flag = -1.0 if curtailment_mwh > 1e-9 else 0.0
    policy_violation_flag = -1.0 if not bool(policy_metrics["policy_constraints_satisfied"]) else 0.0
    cbam_cost_normalized = float(actual_cbam_cost) / max_possible_cbam_cost

    info = {
        "export_revenue": float(export_revenue),
        "green_premium": float(green_premium),
        "spot_revenue": float(spot_revenue),
        "market_purchase_cost": float(market_purchase_cost),
        "direct_power_cost": float(direct_power_cost),
        "actual_cbam_cost": float(actual_cbam_cost),
        "curtailment_cost": float(curtailment_cost),
        "storage_cost": float(storage_cost),
        "load_adjustment_mwh": float(load_adjustment_mwh),
        "load_adjustment_cost": float(load_adjustment_cost),
        "line_cost": float(line_cost),
        "network_congestion_penalty": float(network_congestion_penalty),
        "deviation_penalty": float(deviation_penalty),
        "policy_constraint_penalty": float(policy_constraint_penalty),
        "curtailment_flag": float(curtailment_flag),
        "policy_violation_flag": float(policy_violation_flag),
        "cbam_cost_normalized": float(cbam_cost_normalized),
        "export_net_profit": float(export_net_profit),
        "market_policy_reward": float(market_policy_reward),
        "reward_mode": reward_mode,
        "baseline_cbam_cost": float(baseline_cbam_cost),
        "cbam_cost_saving_vs_baseline": float(cbam_saving),
        "carbon_price_gap": float(_carbon_price_gap(params)),
        "lambda_cbam": float(params.lambda_cbam),
        "indirect_emission_tco2": float(actual_indirect_emission),
        "baseline_indirect_emission_tco2": float(baseline_indirect_emission),
        "actual_indirect_emission_tco2": float(actual_indirect_emission),
        "direct_supply_mwh": float(direct_supply_mwh),
        "market_purchase_mwh": float(market_purchase_mwh),
        "re_generation_mwh": float(policy_metrics["re_generation_mwh"]),
        "self_consumed_green_mwh": float(policy_metrics["self_consumed_green_mwh"]),
        "green_electricity_consumed_mwh": float(policy_metrics["green_electricity_consumed_mwh"]),
        "enterprise_total_electricity_mwh": float(policy_metrics["enterprise_total_electricity_mwh"]),
        "thermal_purchase_mwh": float(market_decomp["thermal_purchase_mwh"]),
        "res_purchase_mwh": float(market_decomp["res_purchase_mwh"]),
        "grid_mix_purchase_mwh": float(market_decomp["grid_mix_purchase_mwh"]),
        "storage_discharge_green_mwh": float(storage_discharge_green_mwh),
        "storage_discharge_grid_mwh": float(storage_discharge_grid_mwh),
        "spot_sell_mwh": float(spot_sell_mwh),
        "curtailment_mwh": float(curtailment_mwh),
        "product_output_ton": float(product_output_ton),
        "green_power_share": float(green_power_share),
        "policy_green_power_share": float(policy_metrics["policy_green_power_share"]),
        "self_consumption_ratio": float(policy_metrics["self_consumption_ratio"]),
        "self_consumption_ratio_min": float(policy_metrics["self_consumption_ratio_min"]),
        "self_consumption_shortfall_mwh": float(policy_metrics["self_consumption_shortfall_mwh"]),
        "green_power_share_min": float(policy_metrics["green_power_share_min"]),
        "green_power_share_shortfall_mwh": float(policy_metrics["green_power_share_shortfall_mwh"]),
        "grid_export_ratio": float(policy_metrics["grid_export_ratio"]),
        "grid_export_ratio_max": float(policy_metrics["grid_export_ratio_max"]),
        "grid_export_excess_mwh": float(policy_metrics["grid_export_excess_mwh"]),
        "policy_constraints_satisfied": bool(policy_metrics["policy_constraints_satisfied"]),
        "effective_emission_tco2_per_ton": float(effective_emission_per_ton),
        "base_emission_tco2": float(base_emission),
        "actual_emission_tco2": float(actual_emission),
        "storage_charge_mwh": float(storage_charge_mwh),
        "storage_discharge_mwh": float(storage_discharge_mwh),
        "storage_charge_green_mwh": float(storage_origin["storage_charge_green_mwh"]),
        "storage_charge_grid_mwh": float(storage_origin["storage_charge_grid_mwh"]),
        "storage_origin_assumption": str(storage_origin["storage_origin_assumption"]),
    }
    missing = set(REWARD_INFO_FIELDS) - set(info)
    if missing:
        raise RuntimeError(f"reward_info missing fields: {sorted(missing)}")
    return float(reward), info


def _default_config_for_smoke() -> Path:
    calibrated = default_calibrated_config_path()
    return calibrated if calibrated.exists() else default_config_path()


def _load_smoke_inputs(config_path: Path) -> tuple[dict, list[AllianceUnitConfig], pd.DataFrame, pd.DataFrame, RewardParams]:
    environment, alliances = load_green_direct_config(config_path)
    resources = pd.read_csv(DEFAULT_RESOURCE_PATH) if DEFAULT_RESOURCE_PATH.exists() else pd.DataFrame()
    feasibility = pd.read_csv(DEFAULT_FEASIBILITY_PATH) if DEFAULT_FEASIBILITY_PATH.exists() else pd.DataFrame()
    params = _params_from_config(config_path)
    return environment, alliances, resources, feasibility, params


def _sample_resource(resources: pd.DataFrame, alliance_id: str) -> pd.Series | dict:
    if resources.empty:
        return {
            "alliance_id": alliance_id,
            "product_output_actual_ton": 0.18,
            "product_output_ton_per_mwh": 0.2,
            "export_product_price_yuan_per_ton": 5000.0,
            "product_base_emission_tco2_per_ton": 2.0,
            "product_green_emission_tco2_per_ton": 0.5,
            "curtail_penalty_yuan_mwh": 30.0,
            "re_actual_mw": 5.0,
        }
    group = resources.loc[resources["alliance_id"] == alliance_id]
    if group.empty:
        return resources.iloc[0]
    active = group.loc[group["industrial_load_actual_mw"].astype(float) > 0]
    if not active.empty:
        return active.iloc[len(active) // 2]
    return group.iloc[len(group) // 2]


def _sample_feasibility(feasibility: pd.DataFrame, alliance_id: str) -> dict:
    if feasibility.empty or alliance_id not in set(feasibility.get("alliance_id", [])):
        return {
            "bid_price": 300.0,
            "requested_spot_sell_mw": 2.0,
            "direct_supply_mw": 4.0,
            "safe_spot_sell_mw": 1.0,
            "market_purchase_mw": 2.0,
            "curtailment_mw": 0.0,
            "delivered_green_mw": 5.0,
            "line_loss_mw": 0.05,
            "storage_charge_mw": 0.0,
            "storage_discharge_mw": 1.0,
            "network_congestion_penalty": 0.0,
            "baseline_grid_purchase_mw": 6.0,
        }
    return feasibility.loc[feasibility["alliance_id"] == alliance_id].iloc[0].to_dict()


def _sensitivity_tests(
    alliance_config: AllianceUnitConfig,
    resource_row: pd.Series | dict,
    base_feasibility: dict,
    params: RewardParams,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cbam_rows: list[dict] = []
    load_mw = max(_as_float(base_feasibility, "baseline_grid_purchase_mw", 6.0), 6.0)
    for share in [0.0, 0.25, 0.5, 0.75, 1.0]:
        feas = dict(base_feasibility)
        feas["direct_supply_mw"] = load_mw * share
        feas["market_purchase_mw"] = load_mw * (1.0 - share)
        feas["baseline_grid_purchase_mw"] = load_mw
        feas["safe_spot_sell_mw"] = 0.0
        feas["storage_discharge_mw"] = 0.0
        reward, info = compute_export_net_profit_reward(
            alliance_config,
            resource_row,
            feas,
            {"market_purchase_price": 300.0, "settlement_price": 300.0},
            params,
        )
        cbam_rows.append({"test": "green_power_share", "input": share, "reward": reward, **info})

    for thermal_mwh in [0.0, 0.25, 0.5, 1.0]:
        feas = dict(base_feasibility)
        feas["direct_supply_mw"] = 0.0
        feas["market_purchase_mw"] = thermal_mwh / 0.25
        feas["baseline_grid_purchase_mw"] = thermal_mwh / 0.25
        _, info = compute_export_net_profit_reward(
            alliance_config,
            resource_row,
            feas,
            {
                "thermal_purchase_mwh": thermal_mwh,
                "res_purchase_mwh": 0.0,
                "thermal_price": 300.0,
                "settlement_price": 300.0,
            },
            params,
        )
        cbam_rows.append({"test": "thermal_purchase_mwh", "input": thermal_mwh, **info})

    for res_mwh in [0.0, 0.25, 0.5, 1.0]:
        feas = dict(base_feasibility)
        feas["direct_supply_mw"] = 0.0
        feas["market_purchase_mw"] = res_mwh / 0.25
        feas["baseline_grid_purchase_mw"] = res_mwh / 0.25
        _, info = compute_export_net_profit_reward(
            alliance_config,
            resource_row,
            feas,
            {
                "thermal_purchase_mwh": 0.0,
                "res_purchase_mwh": res_mwh,
                "res_price": 300.0,
                "settlement_price": 300.0,
            },
            params,
        )
        cbam_rows.append({"test": "res_purchase_mwh", "input": res_mwh, **info})

    storage_rows: list[dict] = []
    for grid_discharge_mwh in [0.0, 0.25, 0.5, 1.0]:
        feas = dict(base_feasibility)
        feas["market_purchase_mw"] = 0.0
        feas["baseline_grid_purchase_mw"] = max(load_mw, grid_discharge_mwh / 0.25)
        feas["storage_discharge_mw"] = grid_discharge_mwh / 0.25
        feas["storage_charge_mw"] = 0.0
        feas["storage_charge_green_mwh"] = 0.0
        feas["storage_charge_grid_mwh"] = grid_discharge_mwh
        feas["storage_discharge_green_mwh"] = 0.0
        feas["storage_discharge_grid_mwh"] = grid_discharge_mwh
        _, info = compute_export_net_profit_reward(
            alliance_config,
            resource_row,
            feas,
            {"market_purchase_price": 300.0, "settlement_price": 300.0},
            params,
        )
        storage_rows.append({"test": "storage_discharge_grid_mwh", "input": grid_discharge_mwh, **info})

    curtail_base = None
    for curtail_mw in [0.0, 2.0, 4.0]:
        feas = dict(base_feasibility)
        feas["curtailment_mw"] = curtail_mw
        reward, info = compute_export_net_profit_reward(
            alliance_config,
            resource_row,
            feas,
            {"market_purchase_price": 300.0, "settlement_price": 300.0},
            params,
        )
        if curtail_base is None:
            curtail_base = reward
        storage_rows.append({"test": "curtailment_mw", "input": curtail_mw, "reward_delta": reward - curtail_base, **info})

    return pd.DataFrame(cbam_rows), pd.DataFrame(storage_rows)


def _assert_smoke_properties(cbam_df: pd.DataFrame, storage_df: pd.DataFrame, reward_df: pd.DataFrame) -> dict[str, bool]:
    def by_input_mean(frame: pd.DataFrame, test_name: str) -> pd.DataFrame:
        subset = frame.loc[frame["test"] == test_name]
        return subset.groupby("input", as_index=False).mean(numeric_only=True).sort_values("input")

    green = by_input_mean(cbam_df, "green_power_share")
    thermal = by_input_mean(cbam_df, "thermal_purchase_mwh")
    res = by_input_mean(cbam_df, "res_purchase_mwh")
    storage = by_input_mean(storage_df, "storage_discharge_grid_mwh")
    curtail = by_input_mean(storage_df, "curtailment_mw")

    checks = {
        "green_share_cbam_decreases": bool(green["actual_cbam_cost"].iloc[-1] < green["actual_cbam_cost"].iloc[0]),
        "green_share_saving_increases": bool(
            green["cbam_cost_saving_vs_baseline"].iloc[-1] > green["cbam_cost_saving_vs_baseline"].iloc[0]
        ),
        "green_share_effective_emission_decreases": bool(
            green["effective_emission_tco2_per_ton"].iloc[-1] < green["effective_emission_tco2_per_ton"].iloc[0]
        ),
        "thermal_purchase_cbam_increases": bool(thermal["actual_cbam_cost"].iloc[-1] > thermal["actual_cbam_cost"].iloc[0]),
        "res_purchase_cbam_not_increases": bool(res["actual_cbam_cost"].iloc[-1] <= res["actual_cbam_cost"].iloc[0] + 1e-9),
        "storage_grid_discharge_cbam_increases": bool(
            storage["actual_cbam_cost"].iloc[-1] > storage["actual_cbam_cost"].iloc[0]
        ),
        "curtailment_profit_decreases": bool(curtail["export_net_profit"].iloc[-1] < curtail["export_net_profit"].iloc[0]),
        "reward_info_fields_complete": bool(set(REWARD_INFO_FIELDS).issubset(reward_df.columns)),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise AssertionError(f"Reward smoke checks failed: {failed}")
    return checks


def _run_smoke_test(config_path: Path) -> None:
    _environment, alliances, resources, feasibility, params = _load_smoke_inputs(config_path)
    alliance_by_id = {cfg.alliance_id: cfg for cfg in alliances}

    reward_rows: list[dict] = []
    cbam_frames: list[pd.DataFrame] = []
    storage_frames: list[pd.DataFrame] = []
    for alliance_id, cfg in alliance_by_id.items():
        resource_row = _sample_resource(resources, alliance_id)
        feasibility_info = _sample_feasibility(feasibility, alliance_id)
        reward, info = compute_export_net_profit_reward(
            cfg,
            resource_row,
            feasibility_info,
            {
                "market_purchase_price": 300.0,
                "settlement_price": 300.0,
                "cleared_spot_mw": _as_float(feasibility_info, "safe_spot_sell_mw"),
            },
            params,
        )
        reward_rows.append({"alliance_id": alliance_id, "reward": reward, **info})
        cbam_df, storage_df = _sensitivity_tests(cfg, resource_row, feasibility_info, params)
        cbam_df.insert(0, "alliance_id", alliance_id)
        storage_df.insert(0, "alliance_id", alliance_id)
        cbam_frames.append(cbam_df)
        storage_frames.append(storage_df)

    reward_df = pd.DataFrame(reward_rows)
    cbam_df = pd.concat(cbam_frames, ignore_index=True)
    storage_df = pd.concat(storage_frames, ignore_index=True)
    checks = _assert_smoke_properties(cbam_df, storage_df, reward_df)

    GREEN_DIRECT_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    reward_df.to_csv(REWARD_SMOKE_OUTPUT, index=False)
    cbam_df.to_csv(CBAM_SENSITIVITY_OUTPUT, index=False)
    storage_df.to_csv(STORAGE_CARBON_OUTPUT, index=False)

    print("reward_smoke_summary:")
    print(
        reward_df[
            [
                "alliance_id",
                "export_net_profit",
                "export_revenue",
                "spot_revenue",
                "actual_cbam_cost",
                "cbam_cost_saving_vs_baseline",
                "green_power_share",
            ]
        ].to_string(index=False)
    )
    print("smoke_checks:")
    for name, ok in checks.items():
        print(f"  {name}: {ok}")
    print(f"Saved reward smoke test -> {REWARD_SMOKE_OUTPUT}")
    print(f"Saved CBAM sensitivity test -> {CBAM_SENSITIVITY_OUTPUT}")
    print(f"Saved storage carbon origin test -> {STORAGE_CARBON_OUTPUT}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Smoke test green direct CBAM export net profit reward.")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--config", type=str, default=str(_default_config_for_smoke()))
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.smoke_test:
        _run_smoke_test(Path(args.config))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
