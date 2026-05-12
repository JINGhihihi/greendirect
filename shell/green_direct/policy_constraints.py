from __future__ import annotations

from typing import Any

import pandas as pd

from shell.green_direct.alliance_config import AllianceUnitConfig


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


def _trade_year(resource_row: pd.Series | dict | None) -> int | None:
    raw = _get(resource_row, "trade_date", None)
    if raw is None:
        raw = _get(resource_row, "datetime", None)
    if raw is None:
        return None
    try:
        return int(pd.to_datetime(raw).year)
    except (TypeError, ValueError):
        return None


def green_power_share_min_for_row(resource_row: pd.Series | dict | None, config: AllianceUnitConfig) -> float:
    year = _trade_year(resource_row)
    if year is not None and year >= int(config.green_power_share_target_year):
        return float(config.min_green_power_share_2030)
    return float(config.min_green_power_share)


def compute_green_direct_policy_metrics(
    resource_row: pd.Series | dict | None,
    feasibility_info: dict,
    alliance_config: AllianceUnitConfig,
    dt_hours: float = 0.25,
) -> dict[str, float | bool]:
    """Compute green-direct policy compliance metrics for one alliance and one interval.

    The self-consumed renewable energy is defined as renewable generation retained
    behind the direct-line boundary: renewable generation minus grid export minus
    curtailment. This includes renewable energy charged into the alliance storage.
    """

    dt = float(dt_hours)
    re_generation_mwh = max(0.0, _as_float(resource_row, "re_actual_mw") * dt)
    direct_supply_mwh = max(0.0, _as_float(feasibility_info, "direct_supply_mw") * dt)
    market_purchase_mwh = max(0.0, _as_float(feasibility_info, "market_purchase_mw") * dt)
    spot_sell_mwh = max(0.0, _as_float(feasibility_info, "safe_spot_sell_mw") * dt)
    curtailment_mwh = max(0.0, _as_float(feasibility_info, "curtailment_mw") * dt)

    self_consumed_green_mwh = max(0.0, re_generation_mwh - spot_sell_mwh - curtailment_mwh)
    self_consumed_green_mwh = min(self_consumed_green_mwh, re_generation_mwh)
    if re_generation_mwh > 1e-9:
        self_consumption_ratio = self_consumed_green_mwh / re_generation_mwh
        grid_export_ratio = spot_sell_mwh / re_generation_mwh
    else:
        self_consumption_ratio = 1.0
        grid_export_ratio = 0.0

    planned_enterprise_load_mwh = max(0.0, _as_float(resource_row, "industrial_load_actual_mw") * dt)
    enterprise_total_electricity_mwh = planned_enterprise_load_mwh
    if enterprise_total_electricity_mwh <= 1e-9:
        enterprise_total_electricity_mwh = direct_supply_mwh + market_purchase_mwh
    green_electricity_consumed_mwh = min(direct_supply_mwh, enterprise_total_electricity_mwh)
    if enterprise_total_electricity_mwh > 1e-9:
        policy_green_power_share = green_electricity_consumed_mwh / enterprise_total_electricity_mwh
    else:
        policy_green_power_share = 1.0

    self_consumption_min = float(alliance_config.min_self_consumption_ratio)
    green_power_share_min = green_power_share_min_for_row(resource_row, alliance_config)
    grid_export_ratio_max = float(alliance_config.max_grid_export_ratio)

    self_consumption_shortfall_ratio = max(self_consumption_min - self_consumption_ratio, 0.0)
    green_power_share_shortfall_ratio = max(green_power_share_min - policy_green_power_share, 0.0)
    grid_export_excess_ratio = max(grid_export_ratio - grid_export_ratio_max, 0.0)

    return {
        "re_generation_mwh": float(re_generation_mwh),
        "self_consumed_green_mwh": float(self_consumed_green_mwh),
        "self_consumption_ratio": float(self_consumption_ratio),
        "self_consumption_ratio_min": float(self_consumption_min),
        "self_consumption_shortfall_ratio": float(self_consumption_shortfall_ratio),
        "self_consumption_shortfall_mwh": float(self_consumption_shortfall_ratio * re_generation_mwh),
        "policy_green_power_share": float(policy_green_power_share),
        "green_electricity_consumed_mwh": float(green_electricity_consumed_mwh),
        "enterprise_total_electricity_mwh": float(enterprise_total_electricity_mwh),
        "green_power_share_min": float(green_power_share_min),
        "green_power_share_shortfall_ratio": float(green_power_share_shortfall_ratio),
        "green_power_share_shortfall_mwh": float(
            green_power_share_shortfall_ratio * enterprise_total_electricity_mwh
        ),
        "grid_export_ratio": float(grid_export_ratio),
        "grid_export_ratio_max": float(grid_export_ratio_max),
        "grid_export_excess_ratio": float(grid_export_excess_ratio),
        "grid_export_excess_mwh": float(grid_export_excess_ratio * re_generation_mwh),
        "policy_constraints_satisfied": bool(
            self_consumption_shortfall_ratio <= 1e-9
            and green_power_share_shortfall_ratio <= 1e-9
            and grid_export_excess_ratio <= 1e-9
        ),
    }


def max_grid_export_mw_for_row(resource_row: pd.Series | dict | None, config: AllianceUnitConfig) -> float:
    return max(0.0, _as_float(resource_row, "re_actual_mw") * float(config.max_grid_export_ratio))
