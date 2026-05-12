from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from shell.green_direct.alliance_config import (
    AllianceUnitConfig,
    default_calibrated_config_path,
    default_config_path,
    load_green_direct_config,
)
from shell.green_direct.network_model import (
    NetworkConfig,
    compute_network_limits,
    load_network_config_from_alliances,
)
from shell.green_direct.policy_constraints import (
    compute_green_direct_policy_metrics,
    max_grid_export_mw_for_row,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESOURCE_PATH = PROJECT_ROOT / "data" / "green_direct_alliance_resources.csv"
GREEN_DIRECT_ANALYSIS_DIR = PROJECT_ROOT / "Analysis" / "GreenDirect"
FEASIBILITY_SMOKE_OUTPUT = GREEN_DIRECT_ANALYSIS_DIR / "feasibility_smoke_test.csv"


def _row_get(row: pd.Series | dict, key: str, default=None):
    if isinstance(row, pd.Series):
        return row.get(key, default)
    return row.get(key, default)


def _initial_soc(row: pd.Series | dict, config: AllianceUnitConfig, storage_state: dict | None) -> float:
    if storage_state and "storage_soc_mwh" in storage_state:
        return float(storage_state["storage_soc_mwh"])
    if storage_state and "soc_mwh" in storage_state:
        return float(storage_state["soc_mwh"])
    if config.storage_soc_init_mwh > 0:
        return float(config.storage_soc_init_mwh)
    return float(_row_get(row, "storage_soc_init_mwh", 0.0) or 0.0)


def _storage_values(row: pd.Series | dict, config: AllianceUnitConfig) -> tuple[bool, float, float]:
    enabled = bool(config.storage_enabled)
    power = float(config.storage_power_mw)
    energy = float(config.storage_energy_mwh)
    if power <= 0 and energy <= 0:
        enabled = bool(_row_get(row, "storage_enabled", enabled))
        power = float(_row_get(row, "storage_power_mw", power) or 0.0)
        energy = float(_row_get(row, "storage_energy_mwh", energy) or 0.0)
    return enabled, power, energy


def project_alliance_action(
    bid_price: float,
    requested_spot_sell_mw: float,
    alliance_resource_row: pd.Series | dict,
    alliance_config: AllianceUnitConfig,
    network_config: NetworkConfig,
    storage_state: dict | None = None,
    dt_hours: float = 0.25,
) -> dict:
    re_actual_mw = max(0.0, float(_row_get(alliance_resource_row, "re_actual_mw", 0.0)))
    industrial_load_actual_mw = max(0.0, float(_row_get(alliance_resource_row, "industrial_load_actual_mw", 0.0)))
    baseline_grid_purchase_mw = float(_row_get(alliance_resource_row, "baseline_grid_purchase_mw", industrial_load_actual_mw))
    line_capacity_mw = max(0.0, float(_row_get(alliance_resource_row, "line_capacity_mw", alliance_config.line_capacity_mw)))
    requested_spot_sell_mw = max(0.0, float(requested_spot_sell_mw))

    storage_enabled, storage_power_mw, storage_energy_mwh = _storage_values(alliance_resource_row, alliance_config)
    soc_mwh = _initial_soc(alliance_resource_row, alliance_config, storage_state)
    charge_efficiency = 0.95
    discharge_efficiency = 0.95

    storage_charge_mw = 0.0
    storage_discharge_mw = 0.0
    projection_reasons: list[str] = []

    direct_from_re_mw = min(industrial_load_actual_mw, re_actual_mw)
    load_gap_after_re_mw = max(industrial_load_actual_mw - direct_from_re_mw, 0.0)

    if storage_enabled and load_gap_after_re_mw > 0.0 and storage_power_mw > 0.0 and soc_mwh > 0.0:
        max_discharge_by_soc = soc_mwh * discharge_efficiency / float(dt_hours)
        storage_discharge_mw = min(load_gap_after_re_mw, storage_power_mw, max_discharge_by_soc)

    raw_available_for_direct_mw = re_actual_mw + storage_discharge_mw
    requested_direct_mw = min(industrial_load_actual_mw, raw_available_for_direct_mw)
    network_for_direct = compute_network_limits(
        alliance_config.alliance_id,
        requested_direct_mw=requested_direct_mw,
        requested_spot_mw=0.0,
        network_state={"network_config": network_config},
    )
    network_available_direct_mw = float(network_for_direct["network_available_direct_mw"])
    direct_supply_mw = min(industrial_load_actual_mw, raw_available_for_direct_mw, network_available_direct_mw)

    market_purchase_mw = max(industrial_load_actual_mw - direct_supply_mw, 0.0)
    raw_surplus_mw = max(re_actual_mw + storage_discharge_mw - direct_supply_mw, 0.0)

    max_grid_export_mw = max_grid_export_mw_for_row(alliance_resource_row, alliance_config)
    pre_storage_spot_request_mw = min(requested_spot_sell_mw, raw_surplus_mw, line_capacity_mw, max_grid_export_mw)
    network_after_direct = compute_network_limits(
        alliance_config.alliance_id,
        requested_direct_mw=direct_supply_mw,
        requested_spot_mw=pre_storage_spot_request_mw,
        network_state={"network_config": network_config},
    )
    network_available_spot_mw = float(network_after_direct["network_available_spot_mw"])
    safe_spot_sell_mw = min(pre_storage_spot_request_mw, network_available_spot_mw)
    remaining_surplus_mw = max(raw_surplus_mw - safe_spot_sell_mw, 0.0)

    if storage_enabled and remaining_surplus_mw > 0.0 and storage_power_mw > 0.0 and storage_energy_mwh > 0.0:
        available_energy_capacity_mwh = max(storage_energy_mwh - soc_mwh, 0.0)
        max_charge_by_capacity_mw = available_energy_capacity_mwh / (charge_efficiency * float(dt_hours))
        storage_charge_mw = min(remaining_surplus_mw, storage_power_mw, max_charge_by_capacity_mw)

    curtailment_mw = max(raw_surplus_mw - safe_spot_sell_mw - storage_charge_mw, 0.0)

    soc_next_mwh = soc_mwh
    if storage_enabled:
        soc_next_mwh = soc_mwh
        soc_next_mwh -= storage_discharge_mw * float(dt_hours) / discharge_efficiency
        soc_next_mwh += storage_charge_mw * float(dt_hours) * charge_efficiency
        soc_next_mwh = min(max(soc_next_mwh, 0.0), storage_energy_mwh)

    delivered_green_mw = direct_supply_mw + safe_spot_sell_mw
    # Recompute network loss for final accepted direct + spot.
    final_network = compute_network_limits(
        alliance_config.alliance_id,
        requested_direct_mw=direct_supply_mw,
        requested_spot_mw=safe_spot_sell_mw,
        network_state={"network_config": network_config},
    )
    line_loss_mw = float(final_network["line_loss_mw"])
    network_congestion_penalty = float(network_after_direct["network_congestion_penalty"])
    network_feasible = bool(network_after_direct["network_feasible"])

    if requested_spot_sell_mw - safe_spot_sell_mw > 1e-9:
        projection_reasons.append("spot_sell_projected_to_surplus_or_network_limit")
    if requested_spot_sell_mw - max_grid_export_mw > 1e-9 and raw_surplus_mw > max_grid_export_mw + 1e-9:
        projection_reasons.append("spot_sell_projected_to_max_grid_export_ratio")
    if requested_direct_mw - direct_supply_mw > 1e-9:
        projection_reasons.append("direct_supply_projected_to_network_limit")
    if storage_discharge_mw > 0:
        projection_reasons.append("storage_discharged_for_load")
    if storage_charge_mw > 0:
        projection_reasons.append("storage_charged_from_surplus")
    if curtailment_mw > 1e-9:
        projection_reasons.append("surplus_curtailed")

    market_demand_reduction_mw = baseline_grid_purchase_mw - market_purchase_mw
    net_market_position_mw = safe_spot_sell_mw + market_demand_reduction_mw

    result = {
        "bid_price": float(bid_price),
        "requested_spot_sell_mw": float(requested_spot_sell_mw),
        "direct_supply_mw": float(direct_supply_mw),
        "safe_spot_sell_mw": float(safe_spot_sell_mw),
        "market_purchase_mw": float(market_purchase_mw),
        "curtailment_mw": float(curtailment_mw),
        "delivered_green_mw": float(delivered_green_mw),
        "line_loss_mw": float(line_loss_mw),
        "storage_charge_mw": float(storage_charge_mw),
        "storage_discharge_mw": float(storage_discharge_mw),
        "storage_soc_next_mwh": float(soc_next_mwh),
        "network_congestion_penalty": float(network_congestion_penalty),
        "network_feasible": network_feasible,
        "used_projection": bool(projection_reasons),
        "projection_reason": ";".join(projection_reasons),
        "baseline_grid_purchase_mw": float(baseline_grid_purchase_mw),
        "market_demand_reduction_mw": float(market_demand_reduction_mw),
        "net_market_position_mw": float(net_market_position_mw),
        "binding_line_id": network_after_direct["binding_line_id"],
    }
    result.update(
        compute_green_direct_policy_metrics(
            resource_row=alliance_resource_row,
            feasibility_info=result,
            alliance_config=alliance_config,
            dt_hours=dt_hours,
        )
    )
    return result


def _default_config_for_smoke() -> Path:
    calibrated = default_calibrated_config_path()
    return calibrated if calibrated.exists() else default_config_path()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Smoke test green direct action feasibility projection.")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--config", type=str, default=str(_default_config_for_smoke()))
    parser.add_argument("--resource_path", type=str, default=str(DEFAULT_RESOURCE_PATH))
    parser.add_argument("--seed", type=int, default=0)
    return parser


def _run_smoke_test(args: argparse.Namespace) -> None:
    _environment, alliances = load_green_direct_config(args.config)
    alliance_by_id = {cfg.alliance_id: cfg for cfg in alliances}
    network = load_network_config_from_alliances(alliances)
    resource_df = pd.read_csv(args.resource_path)
    rng = np.random.default_rng(int(args.seed))

    rows: list[dict] = []
    for alliance_id, cfg in alliance_by_id.items():
        group = resource_df.loc[
            (resource_df["alliance_id"] == alliance_id)
            & (resource_df["re_actual_mw"].astype(float) > 0.0)
        ]
        if group.empty:
            group = resource_df.loc[resource_df["alliance_id"] == alliance_id]
        row = group.iloc[len(group) // 2]
        requested_spot_sell_mw = float(rng.uniform(0.0, max(cfg.line_capacity_mw * 1.5, 1.0)))
        result = project_alliance_action(
            bid_price=300.0,
            requested_spot_sell_mw=requested_spot_sell_mw,
            alliance_resource_row=row,
            alliance_config=cfg,
            network_config=network,
            storage_state={"storage_soc_mwh": cfg.storage_soc_init_mwh},
            dt_hours=0.25,
        )
        out = {
            "datetime": row["datetime"],
            "alliance_id": alliance_id,
            "re_actual_mw": float(row["re_actual_mw"]),
            "industrial_load_actual_mw": float(row["industrial_load_actual_mw"]),
            "storage_enabled": bool(cfg.storage_enabled),
            "storage_energy_mwh": float(cfg.storage_energy_mwh),
            "storage_power_mw": float(cfg.storage_power_mw),
            **result,
        }
        rows.append(out)
        print(
            f"{alliance_id}: direct_supply_mw={result['direct_supply_mw']:.4f}, "
            f"safe_spot_sell_mw={result['safe_spot_sell_mw']:.4f}, "
            f"market_purchase_mw={result['market_purchase_mw']:.4f}, "
            f"curtailment_mw={result['curtailment_mw']:.4f}, "
            f"storage_soc_next_mwh={result['storage_soc_next_mwh']:.4f}, "
            f"delivered_green_mw={result['delivered_green_mw']:.4f}, "
            f"line_loss_mw={result['line_loss_mw']:.4f}, "
            f"network_feasible={result['network_feasible']}, "
            f"used_projection={result['used_projection']}, "
            f"market_demand_reduction_mw={result['market_demand_reduction_mw']:.4f}, "
            f"net_market_position_mw={result['net_market_position_mw']:.4f}, "
            f"self_consumption_ratio={result['self_consumption_ratio']:.4f}, "
            f"policy_green_power_share={result['policy_green_power_share']:.4f}, "
            f"grid_export_ratio={result['grid_export_ratio']:.4f}, "
            f"policy_constraints_satisfied={result['policy_constraints_satisfied']}"
        )

    GREEN_DIRECT_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(FEASIBILITY_SMOKE_OUTPUT, index=False)
    print(f"Saved feasibility smoke test -> {FEASIBILITY_SMOKE_OUTPUT}")


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.smoke_test:
        _run_smoke_test(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
