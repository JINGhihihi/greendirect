from __future__ import annotations

import os


NUM_DISCRETIZER_BINS = 8
MAX_BID_QUANTITY_MW = 50
SHANXI_AGENT_MARGINAL_COST = 280.0
BASELINE_RUN_DIR = os.path.join("Analysis", "BaselineRun")

SHANXI_REQUIRED_COLUMNS = {
    "da_price",
    "da_cleared_quantity",
    "load_da_max",
    "slot_96",
}

SHANXI_COMMON_FEATURE_COLUMNS = [
    "da_cleared_quantity",
    "load_da_max",
    "load_da_min",
    "load_rt_max",
    "load_rt_min",
    "export_da_max",
    "export_da_min",
    "cap_coal_share",
    "cap_pv_share",
    "cap_wind_share",
    "gen_coal_share",
    "gen_pv_share",
    "gen_wind_share",
    "slot_96",
]

SHANXI_LAGGED_PRICE_FEATURE_COLUMNS = [
    "da_price_lag_1d_same_slot",
    "da_price_lag_2d_same_slot",
    "da_price_lag_3d_same_slot",
    "da_price_lag_7d_mean_same_slot",
    "da_price_lag_7d_std_same_slot",
    "da_price_lag_7d_min_same_slot",
    "da_price_lag_7d_max_same_slot",
    "prev_day_mean_price",
    "prev_day_peak_price",
    "prev_day_valley_price",
    "prev_day_peak_valley_spread",
]

SHANXI_ACTUAL_FEATURE_COLUMNS = [
    "da_price",
    *SHANXI_COMMON_FEATURE_COLUMNS,
]

SHANXI_LAGGED_FEATURE_COLUMNS = [
    *SHANXI_COMMON_FEATURE_COLUMNS,
    *SHANXI_LAGGED_PRICE_FEATURE_COLUMNS,
]

# Backward-compatible name for the historical replay feature set.
SHANXI_FEATURE_COLUMNS = SHANXI_ACTUAL_FEATURE_COLUMNS

# 可在第二阶段加入更多月度发电结构特征
SECOND_STAGE_FEATURE_COLUMNS = [
    "export_rt_max",
    "export_rt_min",
    "cap_total",
    "cap_pumped_share",
    "cap_gas_share",
    "cap_hydro_share",
    "cap_cbm_share",
    "cap_bfg_share",
    "gen_total",
    "gen_pumped_share",
    "gen_gas_share",
    "gen_hydro_share",
    "gen_cbm_share",
    "gen_bfg_share",
]
