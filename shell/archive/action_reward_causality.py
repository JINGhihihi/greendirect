from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shell.envs.multi_agent_carbon_electricity_env import MultiAgentCarbonElectricityEnv
from shell.market_model import (
    BidSegment,
    build_alliance_purchase_bid,
    build_alliance_spot_bid,
    build_thermal_bid_from_params,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "shell" / "configs" / "multi_agent_carbon_electricity.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "Analysis" / "GreenDirect" / "ActionRewardCausality"


def _as_float(mapping: pd.Series | dict | None, key: str, default: float = 0.0) -> float:
    if mapping is None:
        return float(default)
    value = mapping.get(key, default) if isinstance(mapping, (pd.Series, dict)) else default
    if value is None:
        return float(default)
    try:
        if pd.isna(value):
            return float(default)
    except TypeError:
        pass
    return float(value)


def _resolve_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _price_from_norm(norm_value: float, price_min: float, price_max: float) -> float:
    return float(price_min + (float(norm_value) + 1.0) / 2.0 * (price_max - price_min))


def _ratio_from_norm(norm_value: float) -> float:
    return float((float(norm_value) + 1.0) / 2.0)


def _decode_alliance_market_action(
    *,
    sell_price_norm: float,
    sell_quantity_norm: float,
    buy_price_norm: float,
    buy_quantity_norm: float,
    resource_row: pd.Series | dict,
    line_capacity_mw: float,
    price_min: float,
    price_max: float,
    min_bound_mw: float,
) -> dict[str, float | str]:
    line_capacity = max(0.0, _as_float(resource_row, "line_capacity_mw", line_capacity_mw))
    re_forecast = max(0.0, _as_float(resource_row, "re_forecast_mw", 0.0))
    load_forecast = max(0.0, _as_float(resource_row, "industrial_load_forecast_mw", 0.0))

    max_surplus_offer_forecast = min(line_capacity, max(re_forecast - load_forecast, 0.0))
    surplus_offer_bound_mode = "forecast_surplus"
    if max_surplus_offer_forecast <= min_bound_mw:
        max_surplus_offer_forecast = line_capacity
        surplus_offer_bound_mode = "line_capacity_fallback"

    max_purchase_need_forecast = min(load_forecast, max(load_forecast - re_forecast, 0.0))
    purchase_bound_mode = "forecast_shortfall"
    if max_purchase_need_forecast <= min_bound_mw:
        max_purchase_need_forecast = load_forecast
        purchase_bound_mode = "industrial_load_fallback"

    sell_quantity_ratio = _ratio_from_norm(sell_quantity_norm)
    buy_quantity_ratio = _ratio_from_norm(buy_quantity_norm)
    return {
        "sell_price_norm": float(sell_price_norm),
        "sell_quantity_norm": float(sell_quantity_norm),
        "buy_price_norm": float(buy_price_norm),
        "buy_quantity_norm": float(buy_quantity_norm),
        "sell_price_yuan_mwh": _price_from_norm(sell_price_norm, price_min, price_max),
        "sell_quantity_ratio": sell_quantity_ratio,
        "sell_quantity_mw": float(sell_quantity_ratio * max_surplus_offer_forecast),
        "buy_price_yuan_mwh": _price_from_norm(buy_price_norm, price_min, price_max),
        "buy_quantity_ratio": buy_quantity_ratio,
        "buy_quantity_mw": float(buy_quantity_ratio * max_purchase_need_forecast),
        "max_surplus_offer_forecast": float(max_surplus_offer_forecast),
        "max_purchase_need_forecast": float(max_purchase_need_forecast),
        "surplus_offer_bound_mode": surplus_offer_bound_mode,
        "purchase_bound_mode": purchase_bound_mode,
    }


def _baseline_direct_first_action(
    *,
    resource_row: pd.Series | dict,
    line_capacity_mw: float,
    price_min: float,
    price_max: float,
    min_bound_mw: float,
) -> dict[str, float | str]:
    """Fixed other-alliance policy: keep surplus behind the fence, bid shortage at the cap."""

    action = _decode_alliance_market_action(
        sell_price_norm=1.0,
        sell_quantity_norm=-1.0,
        buy_price_norm=1.0,
        buy_quantity_norm=1.0,
        resource_row=resource_row,
        line_capacity_mw=line_capacity_mw,
        price_min=price_min,
        price_max=price_max,
        min_bound_mw=min_bound_mw,
    )
    action["fixed_other_alliance_policy"] = "baseline_direct_first"
    return action


def _thermal_marginal_cost_full_offer_bids(env: MultiAgentCarbonElectricityEnv) -> list[BidSegment]:
    bids: list[BidSegment] = []
    for cfg in env.thermal_configs:
        bids.append(
            build_thermal_bid_from_params(
                cfg.to_market_params(),
                quantity_mw=cfg.q_max_mw,
                markup_yuan_mwh=0.0,
            )
        )
    return bids


def _baseline_grid_purchase(resource_row: pd.Series | dict) -> float:
    return max(
        0.0,
        _as_float(
            resource_row,
            "baseline_grid_purchase_mw",
            _as_float(resource_row, "industrial_load_forecast_mw", 0.0),
        ),
    )


def _forecast_market_purchase_need(resource_row: pd.Series | dict, line_capacity_mw: float) -> float:
    re_forecast = max(0.0, _as_float(resource_row, "re_forecast_mw", 0.0))
    load_forecast = max(0.0, _as_float(resource_row, "industrial_load_forecast_mw", 0.0))
    direct_supply_forecast = min(load_forecast, re_forecast, max(0.0, float(line_capacity_mw)))
    return float(max(load_forecast - direct_supply_forecast, 0.0))


def _build_alliance_bids_and_infos(
    env: MultiAgentCarbonElectricityEnv,
    *,
    target_alliance_id: str,
    target_action: dict[str, float | str],
    timestamp: pd.Timestamp,
    price_min: float,
    price_max: float,
    min_bound_mw: float,
) -> tuple[list[BidSegment], list[BidSegment], dict[str, dict], dict[str, dict]]:
    supply_bids: list[BidSegment] = []
    demand_bids: list[BidSegment] = []
    feasibility_infos: dict[str, dict] = {}
    action_infos: dict[str, dict] = {}

    for cfg in env.alliance_configs:
        resource_row = env._resource_row(cfg.alliance_id)
        if cfg.alliance_id == target_alliance_id:
            action = dict(target_action)
        else:
            action = _baseline_direct_first_action(
                resource_row=resource_row,
                line_capacity_mw=cfg.line_capacity_mw,
                price_min=price_min,
                price_max=price_max,
                min_bound_mw=min_bound_mw,
            )

        sell_quantity_mw = float(action["sell_quantity_mw"])
        buy_quantity_mw = float(action["buy_quantity_mw"])
        market_purchase_need_mw = _forecast_market_purchase_need(resource_row, cfg.line_capacity_mw)
        purchase_bid_quantity_mw = min(buy_quantity_mw, market_purchase_need_mw)
        baseline_purchase_mw = _baseline_grid_purchase(resource_row)
        market_baseline_for_clearing = 0.0 if env.market_scope_mode == "self_contained_agent_market" else baseline_purchase_mw
        feasibility_infos[cfg.alliance_id] = {
            "baseline_grid_purchase_mw": market_baseline_for_clearing,
            "market_purchase_mw": purchase_bid_quantity_mw,
            "market_demand_reduction_mw": 0.0
            if env.market_scope_mode == "self_contained_agent_market"
            else baseline_purchase_mw - purchase_bid_quantity_mw,
            "safe_spot_sell_mw": sell_quantity_mw,
        }
        action_infos[cfg.alliance_id] = {
            **action,
            "baseline_grid_purchase_mw": baseline_purchase_mw,
            "market_purchase_need_mw": float(market_purchase_need_mw),
            "purchase_bid_quantity_mw": float(purchase_bid_quantity_mw),
        }
        if sell_quantity_mw > 1e-9:
            supply_bids.append(
                build_alliance_spot_bid(
                    cfg.alliance_id,
                    bid_price_yuan_mwh=float(action["sell_price_yuan_mwh"]),
                    safe_spot_sell_mw=sell_quantity_mw,
                    metadata={"timestamp": str(timestamp), "agent_role": "causality_spot_sell"},
                )
            )
        if purchase_bid_quantity_mw > 1e-9:
            demand_bids.append(
                build_alliance_purchase_bid(
                    cfg.alliance_id,
                    max_purchase_price_yuan_mwh=float(action["buy_price_yuan_mwh"]),
                    market_purchase_mw=purchase_bid_quantity_mw,
                    metadata={"timestamp": str(timestamp), "agent_role": "causality_market_purchase"},
                )
            )
    return supply_bids, demand_bids, feasibility_infos, action_infos


def _run_one_sample(
    env: MultiAgentCarbonElectricityEnv,
    *,
    target_alliance_id: str,
    target_action: dict[str, float | str],
    start_index: int,
    price_min: float,
    price_max: float,
    min_bound_mw: float,
) -> dict[str, Any]:
    env.step_index = int(start_index)
    timestamp = env._current_time()
    public_row = env._public_row()
    base_demand_mw = (
        float(env.external_background_demand_mw)
        if bool(env.use_external_background_demand)
        else 0.0
    )

    thermal_bids = _thermal_marginal_cost_full_offer_bids(env)
    alliance_supply_bids, demand_bids, feasibility_infos, action_infos = _build_alliance_bids_and_infos(
        env,
        target_alliance_id=target_alliance_id,
        target_action=target_action,
        timestamp=timestamp,
        price_min=price_min,
        price_max=price_max,
        min_bound_mw=min_bound_mw,
    )
    market_result = env.market_model.clear_market_by_bid_curve(
        supply_bids=[*thermal_bids, *alliance_supply_bids],
        demand_bids=demand_bids,
        base_demand_mw=base_demand_mw,
        alliance_feasibility_infos=feasibility_infos,
        thermal_params=env.thermal_params,
    )

    cfg = env.alliance_by_id[target_alliance_id]
    alliance_market_info = dict(market_result.info["alliance_market_info"].get(target_alliance_id, {}))
    action_info = action_infos[target_alliance_id]
    dispatch_market_info = {
        **alliance_market_info,
        "slot_96": int(_as_float(public_row, "slot_96", 0.0)),
        "settlement_price": float(alliance_market_info.get("settlement_price", market_result.clearing_price_yuan_mwh)),
        "market_purchase_price": float(
            alliance_market_info.get("market_purchase_price", market_result.clearing_price_yuan_mwh)
        ),
        "market_carbon_intensity_tco2_per_mwh": float(market_result.market_carbon_intensity_tco2_per_mwh),
        "cleared_spot_mw": float(alliance_market_info.get("cleared_spot_mw", 0.0)),
        "cleared_purchase_mw": float(alliance_market_info.get("cleared_market_purchase_mw", 0.0)),
        "sell_bid_quantity_mw": float(action_info["sell_quantity_mw"]),
        "buy_bid_quantity_mw": float(action_info["buy_quantity_mw"]),
        "purchase_bid_quantity_mw": float(action_info["purchase_bid_quantity_mw"]),
        "market_purchase_need_bid_mw": float(action_info["market_purchase_need_mw"]),
        "sell_price_yuan_mwh": float(action_info["sell_price_yuan_mwh"]),
        "buy_price_yuan_mwh": float(action_info["buy_price_yuan_mwh"]),
        "surplus_offer_bound_mode": str(action_info["surplus_offer_bound_mode"]),
        "purchase_bound_mode": str(action_info["purchase_bound_mode"]),
        "storage_state": {
            "storage_soc_mwh": cfg.storage_soc_init_mwh,
            "storage_green_mwh": cfg.storage_soc_init_mwh,
            "storage_grid_mwh": 0.0,
        },
    }
    dispatch_result = env.internal_dispatch_optimizer.solve(
        alliance_config=cfg,
        resource_row_or_day=env._resource_day(target_alliance_id, timestamp),
        market_info=dispatch_market_info,
        policy_params={},
        reward_params=env.reward_params,
        dt_hours=env.dt_hours,
    )

    return {
        "timestamp": timestamp,
        "slot_96": int(_as_float(public_row, "slot_96", 0.0)),
        "alliance_id": target_alliance_id,
        "sell_price": float(action_info["sell_price_yuan_mwh"]),
        "sell_quantity": float(action_info["sell_quantity_mw"]),
        "buy_price": float(action_info["buy_price_yuan_mwh"]),
        "buy_quantity": float(action_info["buy_quantity_mw"]),
        "purchase_bid_quantity_mw": float(action_info["purchase_bid_quantity_mw"]),
        "market_purchase_need_bid_mw": float(action_info["market_purchase_need_mw"]),
        "sell_price_norm": float(action_info["sell_price_norm"]),
        "sell_quantity_norm": float(action_info["sell_quantity_norm"]),
        "buy_price_norm": float(action_info["buy_price_norm"]),
        "buy_quantity_norm": float(action_info["buy_quantity_norm"]),
        "max_surplus_offer_forecast": float(action_info["max_surplus_offer_forecast"]),
        "max_purchase_need_forecast": float(action_info["max_purchase_need_forecast"]),
        "surplus_offer_bound_mode": str(action_info["surplus_offer_bound_mode"]),
        "purchase_bound_mode": str(action_info["purchase_bound_mode"]),
        "cleared_spot_mw": float(dispatch_result.get("cleared_spot_mw", 0.0)),
        "market_cleared_spot_mw": float(dispatch_result.get("market_cleared_spot_mw", 0.0)),
        "cleared_market_purchase_mw": float(dispatch_result.get("day_ahead_purchase_mw", 0.0)),
        "market_cleared_purchase_mw": float(dispatch_result.get("cleared_purchase_mw", 0.0)),
        "uncleared_market_purchase_mw": float(dispatch_result.get("uncleared_market_purchase_mw", 0.0)),
        "purchase_bid_cleared_ratio": float(dispatch_result.get("purchase_bid_cleared_ratio", 0.0)),
        "market_purchase_need_mw": float(dispatch_result.get("market_purchase_need_mw", 0.0)),
        "unused_day_ahead_purchase_mw": float(dispatch_result.get("unused_day_ahead_purchase_mw", 0.0)),
        "emergency_purchase_mw": float(dispatch_result.get("emergency_purchase_mw", 0.0)),
        "emergency_purchase_cost": float(dispatch_result.get("emergency_purchase_cost", 0.0)),
        "total_grid_purchase_mw": float(dispatch_result.get("total_grid_purchase_mw", 0.0)),
        "settlement_price": float(dispatch_result.get("settlement_price", 0.0)),
        "market_purchase_cost": float(dispatch_result.get("market_purchase_cost", 0.0)),
        "actual_cbam_cost": float(dispatch_result.get("actual_cbam_cost", 0.0)),
        "export_net_profit": float(dispatch_result.get("raw_export_net_profit", dispatch_result.get("export_net_profit", 0.0))),
        "incremental_export_net_profit": float(dispatch_result.get("incremental_export_net_profit", 0.0)),
        "self_use_ratio": float(dispatch_result.get("self_use_ratio", dispatch_result.get("self_consumption_ratio", 0.0))),
        "green_power_share": float(dispatch_result.get("green_power_share", 0.0)),
        "export_ratio": float(dispatch_result.get("export_ratio", dispatch_result.get("grid_export_ratio", 0.0))),
        "policy_violation_penalty": float(dispatch_result.get("policy_violation_penalty", 0.0)),
        "price_cap_hit": bool(market_result.clearing_price_yuan_mwh >= market_result.price_cap_yuan_mwh - 1e-9),
        "unserved_energy_mw": float(market_result.unserved_energy_mw),
        "supply_demand_ratio": float(market_result.total_bid_supply_mw / max(market_result.adjusted_demand_mw, 1e-9)),
    }


def _safe_corr(group: pd.DataFrame, x: str, y: str) -> float:
    xs = pd.to_numeric(group.get(x), errors="coerce")
    ys = pd.to_numeric(group.get(y), errors="coerce")
    valid = xs.notna() & ys.notna()
    if valid.sum() < 2 or xs[valid].nunique() <= 1 or ys[valid].nunique() <= 1:
        return float("nan")
    return float(xs[valid].corr(ys[valid]))


def _report_rows(samples: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for alliance_id, group in samples.groupby("alliance_id"):
        action_reward_corrs = [
            _safe_corr(group, "sell_price", "incremental_export_net_profit"),
            _safe_corr(group, "sell_quantity", "incremental_export_net_profit"),
            _safe_corr(group, "buy_price", "incremental_export_net_profit"),
            _safe_corr(group, "buy_quantity", "incremental_export_net_profit"),
        ]
        finite = [abs(x) for x in action_reward_corrs if np.isfinite(x)]
        score = float(np.mean(finite)) if finite else float("nan")
        warning = ""
        if np.isfinite(score) and score < 0.05:
            warning = "Alliance market action has weak influence on reward; DQN/MADDPG may not learn meaningful bidding strategy."
        rows.append(
            {
                "alliance_id": alliance_id,
                "corr_sell_price_cleared_spot_mw": _safe_corr(group, "sell_price", "cleared_spot_mw"),
                "corr_sell_quantity_cleared_spot_mw": _safe_corr(group, "sell_quantity", "cleared_spot_mw"),
                "corr_buy_price_cleared_market_purchase_mw": _safe_corr(
                    group, "buy_price", "cleared_market_purchase_mw"
                ),
                "corr_buy_quantity_cleared_market_purchase_mw": _safe_corr(
                    group, "buy_quantity", "cleared_market_purchase_mw"
                ),
                "corr_buy_price_emergency_purchase_mw": _safe_corr(
                    group, "buy_price", "emergency_purchase_mw"
                ),
                "corr_buy_quantity_emergency_purchase_mw": _safe_corr(
                    group, "buy_quantity", "emergency_purchase_mw"
                ),
                "corr_cleared_spot_mw_incremental_export_net_profit": _safe_corr(
                    group, "cleared_spot_mw", "incremental_export_net_profit"
                ),
                "corr_cleared_market_purchase_mw_incremental_export_net_profit": _safe_corr(
                    group, "cleared_market_purchase_mw", "incremental_export_net_profit"
                ),
                "corr_emergency_purchase_mw_incremental_export_net_profit": _safe_corr(
                    group, "emergency_purchase_mw", "incremental_export_net_profit"
                ),
                "corr_sell_price_incremental_export_net_profit": action_reward_corrs[0],
                "corr_sell_quantity_incremental_export_net_profit": action_reward_corrs[1],
                "corr_buy_price_incremental_export_net_profit": action_reward_corrs[2],
                "corr_buy_quantity_incremental_export_net_profit": action_reward_corrs[3],
                "mean_incremental_export_net_profit": float(group["incremental_export_net_profit"].mean()),
                "std_incremental_export_net_profit": float(group["incremental_export_net_profit"].std(ddof=0)),
                "action_reward_sensitivity_score": score,
                "warning": warning,
            }
        )
    return pd.DataFrame(rows)


def _boundary_rows(samples: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    eps = 1e-9
    for alliance_id, group in samples.groupby("alliance_id"):
        sell_max = pd.to_numeric(group["max_surplus_offer_forecast"], errors="coerce").fillna(0.0)
        buy_max = pd.to_numeric(group["max_purchase_need_forecast"], errors="coerce").fillna(0.0)
        sell_q = pd.to_numeric(group["sell_quantity"], errors="coerce").fillna(0.0)
        buy_q = pd.to_numeric(group["buy_quantity"], errors="coerce").fillna(0.0)
        purchase_bid_q = pd.to_numeric(group["purchase_bid_quantity_mw"], errors="coerce").fillna(0.0)
        sell_ratio = pd.to_numeric(group["cleared_spot_mw"], errors="coerce").fillna(0.0) / np.maximum(sell_q, eps)
        buy_ratio = pd.to_numeric(group["cleared_market_purchase_mw"], errors="coerce").fillna(0.0) / np.maximum(buy_q, eps)
        purchase_bid_ratio = pd.to_numeric(group["cleared_market_purchase_mw"], errors="coerce").fillna(0.0) / np.maximum(purchase_bid_q, eps)
        rows.append(
            {
                "alliance_id": alliance_id,
                "fraction_sell_quantity_zero": float((sell_q <= eps).mean()),
                "fraction_buy_quantity_zero": float((buy_q <= eps).mean()),
                "fraction_sell_quantity_at_max": float((sell_q >= sell_max - eps).mean()),
                "fraction_buy_quantity_at_max": float((buy_q >= buy_max - eps).mean()),
                "mean_cleared_spot_to_sell_bid_ratio": float(sell_ratio.replace([np.inf, -np.inf], np.nan).mean()),
                "mean_cleared_purchase_to_buy_bid_ratio": float(buy_ratio.replace([np.inf, -np.inf], np.nan).mean()),
                "mean_cleared_purchase_to_purchase_bid_ratio": float(
                    purchase_bid_ratio.replace([np.inf, -np.inf], np.nan).mean()
                ),
                "fraction_policy_penalty_nonzero": float((group["policy_violation_penalty"] > eps).mean()),
                "mean_policy_violation_penalty": float(group["policy_violation_penalty"].mean()),
            }
        )
    return pd.DataFrame(rows)


def _scatter(group: pd.DataFrame, x: str, y: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.scatter(group[x], group[y], s=14, alpha=0.55, edgecolors="none")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _write_scatter_plots(samples: pd.DataFrame, output_dir: Path) -> None:
    plot_specs = [
        ("sell_price", "cleared_spot_mw", "scatter_sell_price_vs_cleared_spot.png"),
        ("sell_quantity", "cleared_spot_mw", "scatter_sell_quantity_vs_cleared_spot.png"),
        ("buy_price", "cleared_market_purchase_mw", "scatter_buy_price_vs_cleared_purchase.png"),
        ("buy_quantity", "cleared_market_purchase_mw", "scatter_buy_quantity_vs_cleared_purchase.png"),
        ("cleared_spot_mw", "incremental_export_net_profit", "scatter_incremental_reward_vs_cleared_spot.png"),
        (
            "cleared_market_purchase_mw",
            "incremental_export_net_profit",
            "scatter_incremental_reward_vs_cleared_purchase.png",
        ),
    ]
    for alliance_id, group in samples.groupby("alliance_id"):
        alliance_dir = output_dir / str(alliance_id)
        for x, y, filename in plot_specs:
            _scatter(group, x, y, alliance_dir / filename)


def run_alliance_action_sensitivity_analysis(
    env_config_path,
    n_samples_per_alliance: int = 500,
    fixed_thermal_policy: str = "marginal_cost_full_offer",
    fixed_other_alliance_policy: str = "baseline_direct_first",
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, str]:
    if fixed_thermal_policy != "marginal_cost_full_offer":
        raise ValueError("Only fixed_thermal_policy='marginal_cost_full_offer' is implemented.")
    if fixed_other_alliance_policy != "baseline_direct_first":
        raise ValueError("Only fixed_other_alliance_policy='baseline_direct_first' is implemented.")

    output_path = _resolve_path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    env = MultiAgentCarbonElectricityEnv(config_path=env_config_path, seed=2026)
    env.configure_episode_splits(episode_length=96)
    rng = np.random.default_rng(2026)

    price_min = float(env.alliance_action_space.price_min_yuan_mwh)
    price_max = float(env.alliance_action_space.price_max_yuan_mwh)
    min_bound_mw = float(env.alliance_action_space.min_bound_mw)
    norm_grid = np.asarray(env.alliance_action_space.norm_grid, dtype=float)
    start_candidates = np.asarray(env.train_start_indices or list(range(max(1, len(env.timeline) - 1))), dtype=int)
    if start_candidates.size == 0:
        start_candidates = np.arange(max(1, len(env.timeline) - 1), dtype=int)

    rows: list[dict[str, Any]] = []
    for cfg in env.alliance_configs:
        for sample_idx in range(int(n_samples_per_alliance)):
            start_index = int(rng.choice(start_candidates))
            env.step_index = start_index
            resource_row = env._resource_row(cfg.alliance_id)
            norms = rng.choice(norm_grid, size=4, replace=True)
            action = _decode_alliance_market_action(
                sell_price_norm=float(norms[0]),
                sell_quantity_norm=float(norms[1]),
                buy_price_norm=float(norms[2]),
                buy_quantity_norm=float(norms[3]),
                resource_row=resource_row,
                line_capacity_mw=cfg.line_capacity_mw,
                price_min=price_min,
                price_max=price_max,
                min_bound_mw=min_bound_mw,
            )
            row = _run_one_sample(
                env,
                target_alliance_id=cfg.alliance_id,
                target_action=action,
                start_index=start_index,
                price_min=price_min,
                price_max=price_max,
                min_bound_mw=min_bound_mw,
            )
            row["sample_idx"] = sample_idx
            row["fixed_thermal_policy"] = fixed_thermal_policy
            row["fixed_other_alliance_policy"] = fixed_other_alliance_policy
            rows.append(row)

    sample_df = pd.DataFrame(rows)
    report_df = _report_rows(sample_df)
    boundary_df = _boundary_rows(sample_df)
    _write_scatter_plots(sample_df, output_path)

    sample_path = output_path / "action_reward_causality_samples.csv"
    report_path = output_path / "action_reward_causality_report.csv"
    boundary_path = output_path / "action_boundary_diagnostics.csv"
    metadata_path = output_path / "metadata.json"
    sample_df.to_csv(sample_path, index=False)
    report_df.to_csv(report_path, index=False)
    boundary_df.to_csv(boundary_path, index=False)
    metadata = {
        "env_config_path": str(_resolve_path(env_config_path)),
        "n_samples_per_alliance": int(n_samples_per_alliance),
        "fixed_thermal_policy": fixed_thermal_policy,
        "fixed_other_alliance_policy": fixed_other_alliance_policy,
        "alliance_ids": [cfg.alliance_id for cfg in env.alliance_configs],
        "price_min_yuan_mwh": price_min,
        "price_max_yuan_mwh": price_max,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print("action_reward_causality_report:")
    print(
        report_df[
            [
                "alliance_id",
                "action_reward_sensitivity_score",
                "mean_incremental_export_net_profit",
                "std_incremental_export_net_profit",
                "warning",
            ]
        ].to_string(index=False)
    )
    for warning in report_df["warning"].dropna():
        if str(warning).strip():
            print(f"WARNING: {warning}")
    print(f"Saved samples -> {sample_path}")
    print(f"Saved report -> {report_path}")
    print(f"Saved boundary diagnostics -> {boundary_path}")

    return {
        "samples": str(sample_path),
        "report": str(report_path),
        "boundary_diagnostics": str(boundary_path),
        "metadata": str(metadata_path),
        "output_dir": str(output_path),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Alliance market action-reward causality diagnostics.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--n_samples_per_alliance", type=int, default=500)
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    outputs = run_alliance_action_sensitivity_analysis(
        env_config_path=args.config,
        n_samples_per_alliance=int(args.n_samples_per_alliance),
        output_dir=args.output_dir,
    )
    print("outputs:")
    for key, value in outputs.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
