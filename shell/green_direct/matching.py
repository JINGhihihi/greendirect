from __future__ import annotations

import numpy as np
import pandas as pd


INTERVAL_HOURS = 0.25


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if abs(denominator) > 1e-12 else 0.0


def _profile_correlation(re_values: pd.Series, load_values: pd.Series) -> float:
    if len(re_values) < 2:
        return 0.0
    if float(re_values.std()) <= 1e-12 or float(load_values.std()) <= 1e-12:
        return 0.0
    corr = re_values.corr(load_values)
    return float(corr) if pd.notna(corr) else 0.0


def compute_matching_metrics(resource_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    required = {"alliance_id", "re_actual_mw", "industrial_load_actual_mw", "baseline_grid_purchase_mw"}
    missing = required - set(resource_df.columns)
    if missing:
        raise ValueError(f"resource_df missing columns for matching metrics: {sorted(missing)}")

    for alliance_id, group in resource_df.groupby("alliance_id", sort=False):
        re = group["re_actual_mw"].astype(float)
        load = group["industrial_load_actual_mw"].astype(float)
        matched = np.minimum(re, load)
        surplus = np.maximum(re - load, 0.0)
        shortage = np.maximum(load - re, 0.0)
        net_mwh = (load.to_numpy() - re.to_numpy()) * INTERVAL_HOURS
        cumulative_net = np.cumsum(net_mwh)

        total_re_mwh = float(re.sum() * INTERVAL_HOURS)
        total_load_mwh = float(load.sum() * INTERVAL_HOURS)
        re_surplus_mwh = float(surplus.sum() * INTERVAL_HOURS)
        load_shortage_mwh = float(shortage.sum() * INTERVAL_HOURS)
        baseline_grid_purchase_mwh = float(group["baseline_grid_purchase_mw"].astype(float).sum() * INTERVAL_HOURS)

        rows.append(
            {
                "alliance_id": alliance_id,
                "total_re_mwh": total_re_mwh,
                "total_load_mwh": total_load_mwh,
                "energy_match_ratio": _safe_ratio(total_re_mwh, total_load_mwh),
                "profile_correlation": _profile_correlation(re, load),
                "re_surplus_mwh": re_surplus_mwh,
                "load_shortage_mwh": load_shortage_mwh,
                "curtailment_without_storage_mwh": re_surplus_mwh,
                "required_storage_proxy_mwh": float(cumulative_net.max() - cumulative_net.min())
                if cumulative_net.size
                else 0.0,
                "direct_load_coverage_upper_bound": _safe_ratio(float(matched.sum() * INTERVAL_HOURS), total_load_mwh),
                "green_utilization_upper_bound": _safe_ratio(float(matched.sum() * INTERVAL_HOURS), total_re_mwh),
                "baseline_grid_purchase_mwh": baseline_grid_purchase_mwh,
            }
        )

    return pd.DataFrame(rows)


def calibrate_re_capacity_scale(
    resource_df: pd.DataFrame,
    target_ratio: float = 1.0,
    min_scale: float = 0.2,
    max_scale: float = 5.0,
) -> pd.DataFrame:
    metrics = compute_matching_metrics(resource_df)
    rows: list[dict] = []
    for _, row in metrics.iterrows():
        ratio = float(row["energy_match_ratio"])
        if ratio <= 1e-12:
            raw_scale = float(max_scale)
            warning = "No renewable energy; using max scale."
        else:
            raw_scale = float(target_ratio) / ratio
            warning = ""
        recommended = float(np.clip(raw_scale, float(min_scale), float(max_scale)))
        if raw_scale > max_scale:
            warning = "Recommended scale clipped at max_scale; renewable deficit may remain."
        elif raw_scale < min_scale:
            warning = "Recommended scale clipped at min_scale; renewable surplus may remain."
        rows.append(
            {
                "alliance_id": row["alliance_id"],
                "energy_match_ratio_before": ratio,
                "recommended_re_capacity_scale": recommended,
                "warning": warning,
            }
        )
    return pd.DataFrame(rows)


def estimate_storage_need(resource_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    metrics = compute_matching_metrics(resource_df).set_index("alliance_id")
    for alliance_id, group in resource_df.groupby("alliance_id", sort=False):
        re = group["re_actual_mw"].astype(float).to_numpy()
        load = group["industrial_load_actual_mw"].astype(float).to_numpy()
        diff_mw = re - load
        surplus_mwh = np.maximum(diff_mw, 0.0).sum() * INTERVAL_HOURS
        shortage_mwh = np.maximum(-diff_mw, 0.0).sum() * INTERVAL_HOURS
        cumulative = np.cumsum(diff_mw * INTERVAL_HOURS)
        required_energy = float(cumulative.max() - cumulative.min()) if cumulative.size else 0.0
        required_power = float(np.quantile(np.abs(diff_mw), 0.95)) if diff_mw.size else 0.0
        shifted_energy = float(min(surplus_mwh, shortage_mwh))
        residual_shortage = float(max(shortage_mwh - surplus_mwh, 0.0))
        residual_surplus = float(max(surplus_mwh - shortage_mwh, 0.0))
        ratio = float(metrics.loc[alliance_id, "energy_match_ratio"]) if alliance_id in metrics.index else 0.0
        warning = ""
        if ratio < 0.8:
            warning = "Storage cannot solve daily energy deficit; increase renewable capacity or reduce load."
        elif ratio > 1.2:
            warning = "Storage can shift surplus, but renewable capacity may be oversized."

        rows.append(
            {
                "alliance_id": alliance_id,
                "required_storage_energy_mwh": required_energy,
                "required_storage_power_mw": required_power,
                "shifted_energy_mwh": shifted_energy,
                "residual_shortage_mwh": residual_shortage,
                "residual_surplus_mwh": residual_surplus,
                "warning": warning,
            }
        )
    return pd.DataFrame(rows)
