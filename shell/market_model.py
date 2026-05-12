from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GREEN_DIRECT_ANALYSIS_DIR = PROJECT_ROOT / "Analysis" / "GreenDirect"
SMOKE_SEGMENT_OUTPUT = GREEN_DIRECT_ANALYSIS_DIR / "market_clearing_smoke_test.csv"
SMOKE_AGENT_OUTPUT = GREEN_DIRECT_ANALYSIS_DIR / "market_clearing_agent_results.csv"
SMOKE_SUMMARY_OUTPUT = GREEN_DIRECT_ANALYSIS_DIR / "market_clearing_summary.json"


@dataclass(frozen=True)
class BidSegment:
    bid_id: str
    agent_id: str
    agent_type: str  # "thermal" or "green_direct_alliance"
    segment_id: int
    price_yuan_mwh: float
    quantity_mw: float
    side: str = "supply"  # "supply" sell offer or "demand" purchase bid.
    marginal_cost_yuan_mwh: float | None = None
    metadata: dict | None = None


@dataclass(frozen=True)
class ThermalAgentParams:
    agent_id: str
    a: float
    b: float
    d: float
    alpha: float
    beta: float
    delta: float
    q_min_mw: float
    q_max_mw: float
    carbon_quota_omega_tco2_per_mwh: float
    cn_carbon_price_yuan_per_tco2: float


@dataclass(frozen=True)
class MarketClearingResult:
    clearing_price_yuan_mwh: float
    base_demand_mw: float
    adjusted_demand_mw: float
    total_bid_supply_mw: float
    total_cleared_mw: float
    unserved_energy_mw: float
    cleared_by_agent: dict[str, float]
    cleared_by_type: dict[str, float]
    cleared_segments: list[dict]
    thermal_profit_by_agent: dict[str, float]
    thermal_carbon_cost_by_agent: dict[str, float]
    market_carbon_intensity_tco2_per_mwh: float
    settlement_mode: str
    price_cap_yuan_mwh: float
    info: dict


def _clip(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


def _to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_builtin(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


def compute_thermal_generation_cost(q_mwh: float, params: ThermalAgentParams) -> float:
    q = max(0.0, float(q_mwh))
    return float(0.5 * params.a * q * q + params.b * q + params.d)


def compute_thermal_emission(q_mwh: float, params: ThermalAgentParams) -> float:
    q = max(0.0, float(q_mwh))
    return float(params.alpha * q * q + params.beta * q + params.delta)


def compute_thermal_carbon_cost(q_mwh: float, params: ThermalAgentParams) -> float:
    q = max(0.0, float(q_mwh))
    emission = compute_thermal_emission(q, params)
    quota = params.carbon_quota_omega_tco2_per_mwh * q
    return float(params.cn_carbon_price_yuan_per_tco2 * (emission - quota))


def compute_thermal_profit(
    q_mwh: float,
    clearing_price_yuan_mwh: float,
    params: ThermalAgentParams,
) -> float:
    q = max(0.0, float(q_mwh))
    revenue = float(clearing_price_yuan_mwh) * q
    generation_cost = compute_thermal_generation_cost(q, params)
    carbon_cost = compute_thermal_carbon_cost(q, params)
    return float(revenue - generation_cost - carbon_cost)


def build_thermal_bid_from_params(
    params: ThermalAgentParams,
    quantity_mw: float | None = None,
    markup_yuan_mwh: float = 0.0,
    segment_id: int = 0,
) -> BidSegment:
    q = params.q_max_mw if quantity_mw is None else float(quantity_mw)
    q = _clip(q, 0.0, params.q_max_mw)
    q_rep = max(params.q_min_mw, q if q > 0 else params.q_max_mw)

    marginal_generation_cost = params.a * q_rep + params.b
    marginal_carbon_cost = params.cn_carbon_price_yuan_per_tco2 * (
        2.0 * params.alpha * q_rep + params.beta - params.carbon_quota_omega_tco2_per_mwh
    )
    marginal_cost = float(marginal_generation_cost + marginal_carbon_cost)
    bid_price = float(marginal_cost + markup_yuan_mwh)

    return BidSegment(
        bid_id=f"{params.agent_id}_seg_{segment_id}",
        agent_id=params.agent_id,
        agent_type="thermal",
        segment_id=int(segment_id),
        price_yuan_mwh=bid_price,
        quantity_mw=q,
        side="supply",
        marginal_cost_yuan_mwh=marginal_cost,
        metadata={
            "markup_yuan_mwh": float(markup_yuan_mwh),
            "q_rep_mw": float(q_rep),
            "marginal_generation_cost": float(marginal_generation_cost),
            "marginal_carbon_cost": float(marginal_carbon_cost),
        },
    )


def build_alliance_spot_bid(
    alliance_id: str,
    bid_price_yuan_mwh: float,
    safe_spot_sell_mw: float,
    metadata: dict | None = None,
) -> BidSegment:
    return BidSegment(
        bid_id=f"{alliance_id}_spot_0",
        agent_id=str(alliance_id),
        agent_type="green_direct_alliance",
        segment_id=0,
        price_yuan_mwh=float(bid_price_yuan_mwh),
        quantity_mw=max(0.0, float(safe_spot_sell_mw)),
        side="supply",
        marginal_cost_yuan_mwh=None,
        metadata=dict(metadata or {}),
    )


def build_alliance_purchase_bid(
    alliance_id: str,
    max_purchase_price_yuan_mwh: float,
    market_purchase_mw: float,
    metadata: dict | None = None,
) -> BidSegment:
    """Build a demand-side purchase bid for a green direct alliance power shortage."""
    return BidSegment(
        bid_id=f"{alliance_id}_purchase_0",
        agent_id=str(alliance_id),
        agent_type="green_direct_alliance",
        segment_id=0,
        price_yuan_mwh=float(max_purchase_price_yuan_mwh),
        quantity_mw=max(0.0, float(market_purchase_mw)),
        side="demand",
        marginal_cost_yuan_mwh=None,
        metadata=dict(metadata or {}),
    )


def compute_adjusted_market_demand(
    base_demand_mw: float,
    alliance_feasibility_infos: dict[str, dict],
) -> tuple[float, dict]:
    base_demand = max(0.0, float(base_demand_mw))
    reductions: dict[str, float] = {}

    for alliance_id, info in (alliance_feasibility_infos or {}).items():
        if "market_demand_reduction_mw" in info:
            reduction = float(info.get("market_demand_reduction_mw", 0.0))
        else:
            baseline_grid_purchase = float(info.get("baseline_grid_purchase_mw", 0.0))
            market_purchase = max(0.0, float(info.get("market_purchase_mw", 0.0)))
            reduction = baseline_grid_purchase - market_purchase
        reductions[str(alliance_id)] = float(reduction)

    total_reduction = sum(reductions.values())
    adjusted_demand = max(base_demand - total_reduction, 0.0)
    diagnostics = {
        "base_demand_mw": base_demand,
        "alliance_demand_reductions_mw": reductions,
        "total_market_demand_reduction_mw": float(total_reduction),
        "adjusted_demand_mw": float(adjusted_demand),
        "baseline_replacement_applied": True,
    }
    return float(adjusted_demand), diagnostics


def compute_base_non_alliance_demand(
    base_demand_mw: float,
    alliance_feasibility_infos: dict[str, dict],
) -> tuple[float, dict]:
    base_demand = max(0.0, float(base_demand_mw))
    baseline_purchases: dict[str, float] = {}
    market_purchases: dict[str, float] = {}
    for alliance_id, info in (alliance_feasibility_infos or {}).items():
        baseline = float(info.get("baseline_grid_purchase_mw", 0.0))
        purchase = max(0.0, float(info.get("market_purchase_mw", 0.0)))
        baseline_purchases[str(alliance_id)] = max(0.0, baseline)
        market_purchases[str(alliance_id)] = purchase

    total_baseline_purchase = sum(baseline_purchases.values())
    base_non_alliance_demand = max(base_demand - total_baseline_purchase, 0.0)
    diagnostics = {
        "base_demand_mw": base_demand,
        "alliance_baseline_grid_purchase_mw": baseline_purchases,
        "alliance_market_purchase_mw": market_purchases,
        "total_alliance_baseline_grid_purchase_mw": float(total_baseline_purchase),
        "total_alliance_market_purchase_mw": float(sum(market_purchases.values())),
        "base_non_alliance_demand_mw": float(base_non_alliance_demand),
        "baseline_replacement_applied": True,
    }
    return float(base_non_alliance_demand), diagnostics


def _sanitized_bid(bid: BidSegment, price_cap_yuan_mwh: float) -> dict:
    clipped_price = _clip(float(bid.price_yuan_mwh), 0.0, float(price_cap_yuan_mwh))
    side = str(getattr(bid, "side", "supply")).strip().lower()
    if side not in {"supply", "demand"}:
        raise ValueError(f"BidSegment.side must be 'supply' or 'demand', got {bid.side!r}")
    return {
        "bid": bid,
        "bid_id": str(bid.bid_id),
        "agent_id": str(bid.agent_id),
        "agent_type": str(bid.agent_type),
        "segment_id": int(bid.segment_id),
        "side": side,
        "original_price_yuan_mwh": float(bid.price_yuan_mwh),
        "price_yuan_mwh": clipped_price,
        "quantity_mw": max(0.0, float(bid.quantity_mw)),
        "marginal_cost_yuan_mwh": bid.marginal_cost_yuan_mwh,
        "metadata": dict(bid.metadata or {}),
    }


def _clear_sorted_bids(
    bids: list[dict],
    adjusted_demand_mw: float,
    settlement_mode: str,
    price_cap_yuan_mwh: float,
    tie_break: str,
) -> tuple[float, float, float, list[dict], bool]:
    if settlement_mode != "uniform_price":
        raise ValueError("Only settlement_mode='uniform_price' is supported.")
    if tie_break not in {"pro_rata", "sequential"}:
        raise ValueError("tie_break must be 'pro_rata' or 'sequential'.")

    demand = max(0.0, float(adjusted_demand_mw))
    if demand <= 0.0:
        return 0.0, 0.0, 0.0, [], False

    if not bids:
        return float(price_cap_yuan_mwh), 0.0, demand, [], True

    cleared_segments: list[dict] = []
    remaining = demand
    clearing_price = 0.0

    sorted_bids = sorted(bids, key=lambda row: (row["price_yuan_mwh"], row["agent_id"], row["segment_id"]))
    i = 0
    while i < len(sorted_bids) and remaining > 1e-12:
        price = sorted_bids[i]["price_yuan_mwh"]
        same_price: list[dict] = []
        while i < len(sorted_bids) and abs(sorted_bids[i]["price_yuan_mwh"] - price) <= 1e-9:
            same_price.append(sorted_bids[i])
            i += 1

        group_quantity = sum(row["quantity_mw"] for row in same_price)
        if group_quantity <= 0.0:
            continue

        clearing_price = float(price)
        if group_quantity <= remaining + 1e-12:
            for row in same_price:
                cleared_segments.append({**row, "cleared_mw": float(row["quantity_mw"]), "is_marginal": False})
            remaining -= group_quantity
            continue

        if tie_break == "pro_rata":
            fraction = remaining / group_quantity
            for row in same_price:
                cleared_segments.append({**row, "cleared_mw": float(row["quantity_mw"] * fraction), "is_marginal": True})
        else:
            group_remaining = remaining
            for row in same_price:
                take = min(row["quantity_mw"], group_remaining)
                cleared_segments.append({**row, "cleared_mw": float(take), "is_marginal": take > 0.0})
                group_remaining -= take
                if group_remaining <= 1e-12:
                    break
        remaining = 0.0
        break

    total_cleared = sum(row["cleared_mw"] for row in cleared_segments)
    unserved = max(demand - total_cleared, 0.0)
    shortage = unserved > 1e-9
    if shortage:
        clearing_price = float(price_cap_yuan_mwh)
    return float(clearing_price), float(total_cleared), float(unserved), cleared_segments, shortage


def _find_price_with_explicit_demand_curve(
    supply_bids: list[dict],
    demand_bids: list[dict],
    base_non_alliance_demand_mw: float,
    price_cap_yuan_mwh: float,
) -> tuple[float, float, bool]:
    if not supply_bids:
        return float(price_cap_yuan_mwh), max(0.0, float(base_non_alliance_demand_mw)), True

    candidate_prices = {
        0.0,
        float(price_cap_yuan_mwh),
        *[float(row["price_yuan_mwh"]) for row in supply_bids],
        *[float(row["price_yuan_mwh"]) for row in demand_bids],
    }
    base = max(0.0, float(base_non_alliance_demand_mw))
    for price in sorted(candidate_prices):
        supply_available = sum(row["quantity_mw"] for row in supply_bids if row["price_yuan_mwh"] <= price + 1e-9)
        demand_at_price = base + sum(row["quantity_mw"] for row in demand_bids if row["price_yuan_mwh"] + 1e-9 >= price)
        if supply_available + 1e-9 >= demand_at_price:
            return float(price), float(demand_at_price), False

    demand_at_cap = base + sum(row["quantity_mw"] for row in demand_bids if row["price_yuan_mwh"] + 1e-9 >= price_cap_yuan_mwh)
    return float(price_cap_yuan_mwh), float(demand_at_cap), True


def _allocate_demand_bids(
    demand_bids: list[dict],
    clearing_price_yuan_mwh: float,
    cleared_market_purchase_mw: float,
    tie_break: str,
) -> tuple[dict[str, float], list[dict]]:
    if tie_break not in {"pro_rata", "sequential"}:
        raise ValueError("tie_break must be 'pro_rata' or 'sequential'.")

    remaining = max(0.0, float(cleared_market_purchase_mw))
    if remaining <= 1e-12:
        return {}, []

    purchased_by_agent: dict[str, float] = defaultdict(float)
    cleared_demand_segments: list[dict] = []
    eligible = [
        row for row in demand_bids
        if row["quantity_mw"] > 0.0 and row["price_yuan_mwh"] + 1e-9 >= clearing_price_yuan_mwh
    ]
    eligible.sort(key=lambda row: (-row["price_yuan_mwh"], row["agent_id"], row["segment_id"]))

    i = 0
    while i < len(eligible) and remaining > 1e-12:
        price = eligible[i]["price_yuan_mwh"]
        same_price: list[dict] = []
        while i < len(eligible) and abs(eligible[i]["price_yuan_mwh"] - price) <= 1e-9:
            same_price.append(eligible[i])
            i += 1

        group_quantity = sum(row["quantity_mw"] for row in same_price)
        if group_quantity <= 0.0:
            continue
        if group_quantity <= remaining + 1e-12:
            for row in same_price:
                purchase = float(row["quantity_mw"])
                purchased_by_agent[row["agent_id"]] += purchase
                cleared_demand_segments.append({**row, "cleared_mw": purchase, "is_marginal": False})
            remaining -= group_quantity
            continue

        if tie_break == "pro_rata":
            fraction = remaining / group_quantity
            for row in same_price:
                purchase = float(row["quantity_mw"] * fraction)
                purchased_by_agent[row["agent_id"]] += purchase
                cleared_demand_segments.append({**row, "cleared_mw": purchase, "is_marginal": True})
        else:
            group_remaining = remaining
            for row in same_price:
                purchase = min(float(row["quantity_mw"]), group_remaining)
                purchased_by_agent[row["agent_id"]] += purchase
                cleared_demand_segments.append({**row, "cleared_mw": purchase, "is_marginal": purchase > 0.0})
                group_remaining -= purchase
                if group_remaining <= 1e-12:
                    break
        remaining = 0.0

    return {k: float(v) for k, v in purchased_by_agent.items()}, cleared_demand_segments


def _explicit_demand_purchase_pool(
    demand_bids: list[dict],
    clearing_price_yuan_mwh: float,
    total_cleared_supply_mw: float,
    base_non_alliance_demand_mw: float,
) -> float:
    """Amount of cleared supply available to eligible alliance demand bids.

    The non-alliance base demand remains inelastic, but explicit alliance buy bids
    are no longer forced to wait for a residual after all base demand is served.
    If the market is short at the clearing price, eligible explicit demand shares
    the cleared supply pro-rata with the inelastic base demand at that price.
    """

    eligible_demand = sum(
        row["quantity_mw"]
        for row in demand_bids
        if row["quantity_mw"] > 0.0 and row["price_yuan_mwh"] + 1e-9 >= clearing_price_yuan_mwh
    )
    if eligible_demand <= 1e-12:
        return 0.0

    total_required_at_price = max(0.0, float(base_non_alliance_demand_mw)) + eligible_demand
    if total_required_at_price <= 1e-12:
        return 0.0
    if total_cleared_supply_mw + 1e-9 >= total_required_at_price:
        return float(eligible_demand)

    served_fraction = max(0.0, float(total_cleared_supply_mw)) / total_required_at_price
    return float(min(eligible_demand, eligible_demand * served_fraction))


def _strip_internal_bid(segment: dict) -> dict:
    cleaned = {k: v for k, v in segment.items() if k != "bid"}
    return _to_builtin(cleaned)


def _aggregate_clearing_outputs(
    cleared_segments: list[dict],
    clearing_price_yuan_mwh: float,
    thermal_params: dict[str, ThermalAgentParams],
    dt_hours: float,
) -> tuple[dict[str, float], dict[str, float], dict[str, dict], dict[str, float], dict[str, float], float]:
    cleared_by_agent: dict[str, float] = defaultdict(float)
    cleared_by_type: dict[str, float] = defaultdict(float)
    weighted_bid_price_by_agent: dict[str, float] = defaultdict(float)
    thermal_profit_by_agent: dict[str, float] = {}
    thermal_carbon_cost_by_agent: dict[str, float] = {}
    thermal_agent_info: dict[str, dict] = {}
    total_thermal_emission = 0.0

    for seg in cleared_segments:
        agent_id = seg["agent_id"]
        agent_type = seg["agent_type"]
        cleared_mw = float(seg.get("cleared_mw", 0.0))
        cleared_by_agent[agent_id] += cleared_mw
        cleared_by_type[agent_type] += cleared_mw
        weighted_bid_price_by_agent[agent_id] += cleared_mw * float(seg["price_yuan_mwh"])

    for agent_id, cleared_mw in list(cleared_by_agent.items()):
        params = thermal_params.get(agent_id)
        if params is None:
            continue
        q_mwh = cleared_mw * dt_hours
        generation_cost = compute_thermal_generation_cost(q_mwh, params)
        emission = compute_thermal_emission(q_mwh, params)
        quota = params.carbon_quota_omega_tco2_per_mwh * q_mwh
        carbon_cost = compute_thermal_carbon_cost(q_mwh, params)
        revenue = clearing_price_yuan_mwh * q_mwh
        profit = revenue - generation_cost - carbon_cost
        bid_price = weighted_bid_price_by_agent[agent_id] / max(cleared_mw, 1e-9)

        thermal_profit_by_agent[agent_id] = float(profit)
        thermal_carbon_cost_by_agent[agent_id] = float(carbon_cost)
        total_thermal_emission += emission
        thermal_agent_info[agent_id] = {
            "cleared_mw": float(cleared_mw),
            "cleared_mwh": float(q_mwh),
            "generation_cost": float(generation_cost),
            "carbon_emission_tco2": float(emission),
            "carbon_quota_tco2": float(quota),
            "carbon_cost": float(carbon_cost),
            "profit": float(profit),
            "bid_price": float(bid_price),
            "revenue": float(revenue),
        }

    return (
        dict(cleared_by_agent),
        dict(cleared_by_type),
        thermal_agent_info,
        thermal_profit_by_agent,
        thermal_carbon_cost_by_agent,
        float(total_thermal_emission),
    )


def _build_alliance_market_info(
    bids: list[dict],
    demand_bids: list[dict],
    alliance_feasibility_infos: dict[str, dict],
    cleared_by_agent: dict[str, float],
    purchased_by_agent: dict[str, float],
    clearing_price_yuan_mwh: float,
    market_carbon_intensity_tco2_per_mwh: float,
    clearing_price_source: str,
    dt_hours: float,
) -> dict[str, dict]:
    alliance_ids = {
        row["agent_id"]
        for row in bids
        if row["agent_type"] == "green_direct_alliance"
    }
    alliance_ids.update(
        row["agent_id"]
        for row in demand_bids
        if row["agent_type"] == "green_direct_alliance"
    )
    alliance_ids.update(str(k) for k in (alliance_feasibility_infos or {}).keys())

    alliance_market_info: dict[str, dict] = {}
    for alliance_id in sorted(alliance_ids):
        cleared_spot_mw = float(cleared_by_agent.get(alliance_id, 0.0))
        cleared_purchase_mw = float(purchased_by_agent.get(alliance_id, 0.0))
        settlement_price = float(clearing_price_yuan_mwh)
        feasibility = alliance_feasibility_infos.get(alliance_id, {})
        own_purchase_bids = [row for row in demand_bids if row["agent_id"] == alliance_id]
        purchase_bid_quantity_mw = float(sum(row["quantity_mw"] for row in own_purchase_bids))
        buy_price_yuan_mwh = 0.0
        if own_purchase_bids:
            buy_price_yuan_mwh = float(
                max(row["price_yuan_mwh"] for row in own_purchase_bids)
            )
        uncleared_market_purchase_mw = max(purchase_bid_quantity_mw - cleared_purchase_mw, 0.0)
        purchase_bid_cleared_ratio = cleared_purchase_mw / max(purchase_bid_quantity_mw, 1e-9)
        market_demand_reduction_mw = float(feasibility.get("market_demand_reduction_mw", 0.0))
        net_market_demand_impact_mw = cleared_spot_mw + market_demand_reduction_mw
        alliance_market_info[alliance_id] = {
            "settlement_price": settlement_price,
            "clearing_price_yuan_mwh": settlement_price,
            "cleared_spot_mw": cleared_spot_mw,
            "cleared_spot_mwh": float(cleared_spot_mw * dt_hours),
            "purchase_bid_quantity_mw": purchase_bid_quantity_mw,
            "buy_price_yuan_mwh": buy_price_yuan_mwh,
            "cleared_market_purchase_mw": cleared_purchase_mw,
            "cleared_market_purchase_mwh": float(cleared_purchase_mw * dt_hours),
            "uncleared_market_purchase_mw": float(uncleared_market_purchase_mw),
            "emergency_purchase_mw": float(uncleared_market_purchase_mw),
            "purchase_bid_cleared_ratio": float(purchase_bid_cleared_ratio),
            "market_purchase_price": settlement_price,
            "market_carbon_intensity_tco2_per_mwh": float(market_carbon_intensity_tco2_per_mwh),
            "cleared_spot_revenue": float(settlement_price * cleared_spot_mw * dt_hours),
            "cleared_market_purchase_cost": float(settlement_price * cleared_purchase_mw * dt_hours),
            "market_purchase_emission_factor": float(market_carbon_intensity_tco2_per_mwh),
            "market_demand_reduction_mw": market_demand_reduction_mw,
            "net_market_trade_mw": float(cleared_spot_mw - cleared_purchase_mw),
            "net_market_demand_impact_mw": float(net_market_demand_impact_mw),
            "clearing_price_source": clearing_price_source,
        }
    return alliance_market_info


def clear_market_by_bid_curve(
    supply_bids: list[BidSegment],
    base_demand_mw: float,
    alliance_feasibility_infos: dict[str, dict] | None = None,
    demand_bids: list[BidSegment] | None = None,
    thermal_params: dict[str, ThermalAgentParams] | None = None,
    price_cap_yuan_mwh: float = 1500.0,
    settlement_mode: str = "uniform_price",
    tie_break: str = "pro_rata",
    dt_hours: float = 0.25,
) -> MarketClearingResult:
    alliance_feasibility_infos = dict(alliance_feasibility_infos or {})
    thermal_params = dict(thermal_params or {})
    price_cap = max(0.0, float(price_cap_yuan_mwh))

    sanitized_supply = [_sanitized_bid(bid, price_cap) for bid in supply_bids]
    sanitized_demand = [_sanitized_bid(bid, price_cap) for bid in (demand_bids or [])]
    active_supply_bids = [bid for bid in sanitized_supply if bid["side"] == "supply" and bid["quantity_mw"] > 0.0]
    inline_demand_bids = [bid for bid in sanitized_supply if bid["side"] == "demand" and bid["quantity_mw"] > 0.0]
    active_demand_bids = [
        bid for bid in [*inline_demand_bids, *sanitized_demand]
        if bid["side"] == "demand" and bid["quantity_mw"] > 0.0
    ]
    total_bid_supply = sum(row["quantity_mw"] for row in active_supply_bids)
    total_bid_demand = sum(row["quantity_mw"] for row in active_demand_bids)

    purchased_by_agent: dict[str, float] = {}
    cleared_demand_segments_raw: list[dict] = []
    if active_demand_bids:
        base_non_alliance_demand, demand_diagnostics = compute_base_non_alliance_demand(
            base_demand_mw,
            alliance_feasibility_infos,
        )
        clearing_price_candidate, demand_at_price, demand_curve_shortage = _find_price_with_explicit_demand_curve(
            active_supply_bids,
            active_demand_bids,
            base_non_alliance_demand,
            price_cap,
        )
        clearing_price, total_cleared, unserved, cleared_segments_raw, shortage = _clear_sorted_bids(
            active_supply_bids,
            demand_at_price,
            settlement_mode,
            price_cap,
            tie_break,
        )
        clearing_price = max(float(clearing_price), float(clearing_price_candidate))
        if abs(clearing_price - price_cap) < 1e-9 and demand_curve_shortage:
            shortage = True
        cleared_market_purchase_total = _explicit_demand_purchase_pool(
            active_demand_bids,
            clearing_price,
            total_cleared,
            base_non_alliance_demand,
        )
        purchased_by_agent, cleared_demand_segments_raw = _allocate_demand_bids(
            active_demand_bids,
            clearing_price,
            cleared_market_purchase_total,
            tie_break,
        )
        demand_diagnostics.update(
            {
                "explicit_alliance_demand_bids": True,
                "total_explicit_demand_bid_mw": float(total_bid_demand),
                "demand_at_clearing_price_mw": float(demand_at_price),
                "cleared_market_purchase_mw": float(sum(purchased_by_agent.values())),
                "explicit_demand_purchase_pool_mw": float(cleared_market_purchase_total),
                "unserved_demand_mw": float(unserved),
            }
        )
    else:
        adjusted_demand, demand_diagnostics = compute_adjusted_market_demand(base_demand_mw, alliance_feasibility_infos)
        clearing_price, total_cleared, unserved, cleared_segments_raw, shortage = _clear_sorted_bids(
            active_supply_bids,
            adjusted_demand,
            settlement_mode,
            price_cap,
            tie_break,
        )
        demand_diagnostics.update(
            {
                "explicit_alliance_demand_bids": False,
                "total_explicit_demand_bid_mw": 0.0,
                "cleared_market_purchase_mw": float(
                    sum(max(0.0, float(info.get("market_purchase_mw", 0.0))) for info in alliance_feasibility_infos.values())
                ),
            }
        )

    adjusted_demand = float(demand_diagnostics.get("adjusted_demand_mw", demand_diagnostics.get("demand_at_clearing_price_mw", total_cleared + unserved)))
    cleared_segments = [_strip_internal_bid(row) for row in cleared_segments_raw if row.get("cleared_mw", 0.0) > 1e-12]
    cleared_demand_segments = [
        _strip_internal_bid(row) for row in cleared_demand_segments_raw if row.get("cleared_mw", 0.0) > 1e-12
    ]

    (
        cleared_by_agent,
        cleared_by_type,
        thermal_agent_info,
        thermal_profit_by_agent,
        thermal_carbon_cost_by_agent,
        total_thermal_emission,
    ) = _aggregate_clearing_outputs(cleared_segments_raw, clearing_price, thermal_params, dt_hours)

    total_cleared_mwh = total_cleared * dt_hours
    market_carbon_intensity = total_thermal_emission / max(total_cleared_mwh, 1e-9)
    clearing_price_source = "price_cap_unserved" if shortage else "bid_curve_uniform_price"
    alliance_market_info = _build_alliance_market_info(
        active_supply_bids,
        active_demand_bids,
        alliance_feasibility_infos,
        cleared_by_agent,
        purchased_by_agent,
        clearing_price,
        market_carbon_intensity,
        clearing_price_source,
        dt_hours,
    )
    cleared_by_bid_id = {row["bid_id"]: float(row.get("cleared_mw", 0.0)) for row in cleared_segments}
    marginal_bid_ids = {row["bid_id"] for row in cleared_segments if row.get("is_marginal")}
    bid_curve = [
        _strip_internal_bid(
            {
                **row,
                "cleared_mw": float(cleared_by_bid_id.get(row["bid_id"], 0.0)),
                "is_marginal": row["bid_id"] in marginal_bid_ids,
            }
        )
        for row in sorted(active_supply_bids, key=lambda item: (item["price_yuan_mwh"], item["agent_id"], item["segment_id"]))
    ]
    purchased_by_bid_id = {row["bid_id"]: float(row.get("cleared_mw", 0.0)) for row in cleared_demand_segments}
    demand_curve = [
        _strip_internal_bid(
            {
                **row,
                "cleared_mw": float(purchased_by_bid_id.get(row["bid_id"], 0.0)),
                "is_marginal": bool(purchased_by_bid_id.get(row["bid_id"], 0.0) > 0.0 and row["price_yuan_mwh"] <= clearing_price + 1e-9),
            }
        )
        for row in sorted(active_demand_bids, key=lambda item: (-item["price_yuan_mwh"], item["agent_id"], item["segment_id"]))
    ]

    info = {
        "demand_adjustment": demand_diagnostics,
        "alliance_market_info": alliance_market_info,
        "thermal_agent_info": thermal_agent_info,
        "bid_curve": bid_curve,
        "demand_curve": demand_curve,
        "purchased_by_agent": purchased_by_agent,
        "clearing_price_source": clearing_price_source,
        "tie_break": tie_break,
        "dt_hours": float(dt_hours),
        "total_thermal_emission_tco2": float(total_thermal_emission),
        "active_bid_count": len(active_supply_bids),
        "active_demand_bid_count": len(active_demand_bids),
        "shortage": bool(shortage),
    }

    return MarketClearingResult(
        clearing_price_yuan_mwh=float(clearing_price),
        base_demand_mw=float(max(0.0, base_demand_mw)),
        adjusted_demand_mw=float(adjusted_demand),
        total_bid_supply_mw=float(total_bid_supply),
        total_cleared_mw=float(total_cleared),
        unserved_energy_mw=float(unserved),
        cleared_by_agent={k: float(v) for k, v in cleared_by_agent.items()},
        cleared_by_type={k: float(v) for k, v in cleared_by_type.items()},
        cleared_segments=cleared_segments,
        thermal_profit_by_agent={k: float(v) for k, v in thermal_profit_by_agent.items()},
        thermal_carbon_cost_by_agent={k: float(v) for k, v in thermal_carbon_cost_by_agent.items()},
        market_carbon_intensity_tco2_per_mwh=float(market_carbon_intensity),
        settlement_mode=settlement_mode,
        price_cap_yuan_mwh=float(price_cap),
        info=_to_builtin(info),
    )


class MarketModel:
    """Unified bid-curve day-ahead market clearing model."""

    def __init__(
        self,
        price_cap_yuan_mwh: float = 1500.0,
        settlement_mode: str = "uniform_price",
        tie_break: str = "pro_rata",
        dt_hours: float = 0.25,
    ) -> None:
        self.price_cap_yuan_mwh = float(price_cap_yuan_mwh)
        self.settlement_mode = settlement_mode
        self.tie_break = tie_break
        self.dt_hours = float(dt_hours)

    def clear_market_by_bid_curve(
        self,
        supply_bids: list[BidSegment],
        base_demand_mw: float,
        alliance_feasibility_infos: dict[str, dict] | None = None,
        demand_bids: list[BidSegment] | None = None,
        thermal_params: dict[str, ThermalAgentParams] | None = None,
    ) -> MarketClearingResult:
        return clear_market_by_bid_curve(
            supply_bids=supply_bids,
            base_demand_mw=base_demand_mw,
            alliance_feasibility_infos=alliance_feasibility_infos,
            demand_bids=demand_bids,
            thermal_params=thermal_params,
            price_cap_yuan_mwh=self.price_cap_yuan_mwh,
            settlement_mode=self.settlement_mode,
            tie_break=self.tie_break,
            dt_hours=self.dt_hours,
        )


def _smoke_thermal_params() -> dict[str, ThermalAgentParams]:
    return {
        "thermal_0": ThermalAgentParams(
            agent_id="thermal_0",
            a=0.061,
            b=25.265,
            d=0.0,
            alpha=0.0031,
            beta=-0.32,
            delta=42.0,
            q_min_mw=0.0,
            q_max_mw=100.0,
            carbon_quota_omega_tco2_per_mwh=0.728,
            cn_carbon_price_yuan_per_tco2=60.0,
        ),
        "thermal_1": ThermalAgentParams(
            agent_id="thermal_1",
            a=0.086,
            b=29.588,
            d=0.0,
            alpha=0.0051,
            beta=-0.22,
            delta=53.0,
            q_min_mw=0.0,
            q_max_mw=100.0,
            carbon_quota_omega_tco2_per_mwh=0.728,
            cn_carbon_price_yuan_per_tco2=60.0,
        ),
    }


def _smoke_alliance_feasibility() -> dict[str, dict]:
    return {
        "alliance_0": {
            "baseline_grid_purchase_mw": 10.0,
            "market_purchase_mw": 7.0,
            "market_demand_reduction_mw": 3.0,
            "safe_spot_sell_mw": 5.0,
        },
        "alliance_1": {
            "baseline_grid_purchase_mw": 10.0,
            "market_purchase_mw": 5.0,
            "market_demand_reduction_mw": 5.0,
            "safe_spot_sell_mw": 4.0,
        },
        "alliance_2": {
            "baseline_grid_purchase_mw": 10.0,
            "market_purchase_mw": 9.0,
            "market_demand_reduction_mw": 1.0,
            "safe_spot_sell_mw": 2.0,
        },
    }


def _run_smoke_test() -> None:
    thermal_params = _smoke_thermal_params()
    alliance_infos = _smoke_alliance_feasibility()
    thermal_bids = [
        build_thermal_bid_from_params(params, quantity_mw=params.q_max_mw)
        for params in thermal_params.values()
    ]
    alliance_bids = [
        build_alliance_spot_bid("alliance_0", 100.0, 5.0, {"source": "smoke_test"}),
        build_alliance_spot_bid("alliance_1", 120.0, 4.0, {"source": "smoke_test"}),
        build_alliance_spot_bid("alliance_2", 150.0, 2.0, {"source": "smoke_test"}),
    ]
    alliance_demand_bids = [
        build_alliance_purchase_bid(
            alliance_id,
            max_purchase_price_yuan_mwh=300.0,
            market_purchase_mw=info["market_purchase_mw"],
            metadata={"source": "smoke_test", "reason": "green_shortage_market_purchase"},
        )
        for alliance_id, info in alliance_infos.items()
    ]
    result = clear_market_by_bid_curve(
        supply_bids=thermal_bids + alliance_bids,
        demand_bids=alliance_demand_bids,
        base_demand_mw=120.0,
        alliance_feasibility_infos=alliance_infos,
        thermal_params=thermal_params,
        price_cap_yuan_mwh=1500.0,
        settlement_mode="uniform_price",
        tie_break="pro_rata",
        dt_hours=0.25,
    )

    GREEN_DIRECT_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result.info["bid_curve"]).to_csv(SMOKE_SEGMENT_OUTPUT, index=False)

    agent_rows: list[dict] = []
    all_agent_ids = sorted(set(result.cleared_by_agent) | set(result.info["alliance_market_info"]) | set(thermal_params))
    for agent_id in all_agent_ids:
        row = {
            "agent_id": agent_id,
            "cleared_mw": result.cleared_by_agent.get(agent_id, 0.0),
            "agent_type": "thermal" if agent_id in thermal_params else "green_direct_alliance",
        }
        if agent_id in result.info["thermal_agent_info"]:
            row.update(result.info["thermal_agent_info"][agent_id])
        if agent_id in result.info["alliance_market_info"]:
            row.update(result.info["alliance_market_info"][agent_id])
        agent_rows.append(row)
    pd.DataFrame(agent_rows).to_csv(SMOKE_AGENT_OUTPUT, index=False)

    summary = asdict(result)
    summary["cleared_segments"] = result.cleared_segments
    with SMOKE_SUMMARY_OUTPUT.open("w", encoding="utf-8") as f:
        json.dump(_to_builtin(summary), f, indent=2, ensure_ascii=False)

    print("market_clearing_smoke_summary:")
    print(f"  clearing_price_yuan_mwh: {result.clearing_price_yuan_mwh:.6f}")
    print(f"  base_demand_mw: {result.base_demand_mw:.6f}")
    print(f"  adjusted_demand_mw: {result.adjusted_demand_mw:.6f}")
    print(f"  total_bid_supply_mw: {result.total_bid_supply_mw:.6f}")
    print(f"  total_cleared_mw: {result.total_cleared_mw:.6f}")
    print(f"  unserved_energy_mw: {result.unserved_energy_mw:.6f}")
    print(f"  cleared_by_agent: {result.cleared_by_agent}")
    print(f"  purchased_by_agent: {result.info['purchased_by_agent']}")
    print(f"  cleared_by_type: {result.cleared_by_type}")
    print(f"  thermal_profit_by_agent: {result.thermal_profit_by_agent}")
    print(f"  thermal_carbon_cost_by_agent: {result.thermal_carbon_cost_by_agent}")
    print(f"  market_carbon_intensity_tco2_per_mwh: {result.market_carbon_intensity_tco2_per_mwh:.6f}")
    print("  alliance_market_info:")
    for alliance_id, info in result.info["alliance_market_info"].items():
        print(f"    {alliance_id}: {info}")
    print(f"Saved market clearing segment results -> {SMOKE_SEGMENT_OUTPUT}")
    print(f"Saved market clearing agent results -> {SMOKE_AGENT_OUTPUT}")
    print(f"Saved market clearing summary -> {SMOKE_SUMMARY_OUTPUT}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified bid-curve market clearing model.")
    parser.add_argument("--smoke_test", action="store_true", help="Run a deterministic market clearing smoke test.")
    args = parser.parse_args()
    if args.smoke_test:
        _run_smoke_test()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
