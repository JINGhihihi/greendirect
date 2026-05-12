from __future__ import annotations

import argparse
import json
import os
from typing import Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from shell.action_space import ActionSpace
from shell.configs.default import (
    BASELINE_RUN_DIR,
    MAX_BID_QUANTITY_MW,
    NUM_DISCRETIZER_BINS,
    SHANXI_AGENT_MARGINAL_COST,
)
from shell.linear_approximator import FORECAST_LOAD_COL, HIST_LOAD_COL, PRICE_COL
from shell.market_model import MarketModel
from shell.multi_agent_metrics import MetricsTracker
from shell.state_space import State

ENV_NAME = "ShanxiDayAheadOrdinaryBidding-v0"


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else str(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def export_baseline_run_outputs(
    *,
    metrics: MetricsTracker,
    episode_logs: list[dict],
    args: argparse.Namespace,
    state: State,
    action_space: ActionSpace,
    market_model: MarketModel,
    algo: str,
    out_dir: str = BASELINE_RUN_DIR,
) -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)

    run_log = metrics.step_df()
    if "training_step" not in run_log.columns:
        run_log.insert(0, "training_step", np.arange(len(run_log), dtype=int))
    if "global_step" not in run_log.columns:
        run_log.insert(1, "global_step", run_log["training_step"].astype(int))

    reward_cols = [
        col for col in run_log.columns
        if col.startswith("agent_") and col.endswith("_reward")
    ]
    if reward_cols:
        run_log["total_step_reward"] = run_log[reward_cols].sum(axis=1)
    else:
        run_log["total_step_reward"] = 0.0
    run_log["reward"] = run_log["total_step_reward"]
    run_log["price_state_mode"] = getattr(args, "price_state_mode", "actual")
    run_log["n_agents"] = int(getattr(args, "n_agents", metrics.n_agents))
    for name in metrics.agent_names:
        action_col = f"agent_{name}_action_idx"
        if action_col in run_log.columns:
            decoded = run_log[action_col].dropna().astype(int).apply(action_space.decode_to_values)
            run_log.loc[decoded.index, f"agent_{name}_bid_price"] = decoded.apply(lambda x: x[0])
            run_log.loc[decoded.index, f"agent_{name}_bid_quantity"] = decoded.apply(lambda x: x[1])

    run_log_path = os.path.join(out_dir, "run_log.csv")
    run_log.to_csv(run_log_path, index=False)

    curve_df = run_log[["training_step", "episode", "step", "total_step_reward"]].copy()
    if len(reward_cols) == 1:
        curve_df["agent_0_reward"] = run_log[reward_cols[0]]
    training_curve_csv_path = os.path.join(out_dir, "training_reward_curve.csv")
    curve_df.to_csv(training_curve_csv_path, index=False)

    training_curve_png_path = os.path.join(out_dir, "training_reward_curve.png")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(curve_df["training_step"], curve_df["total_step_reward"], linewidth=0.9)
    ax.set_title("Training Reward Curve")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Reward")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(training_curve_png_path, dpi=150)
    plt.close(fig)
    print(f"Saved training reward curve -> {training_curve_png_path}")

    episode_rewards = pd.DataFrame(episode_logs)
    episode_summary = metrics.episode_summary_df().reset_index()
    if not episode_summary.empty and not episode_rewards.empty:
        episode_rewards = episode_rewards.merge(episode_summary, on="episode", how="left")
    episode_rewards_path = os.path.join(out_dir, "episode_rewards.csv")
    episode_rewards.to_csv(episode_rewards_path, index=False)

    state_vars = list(state.state_vars or [])
    feature_cols = list(getattr(state, "feature_cols", state_vars))
    has_da_price_in_state = PRICE_COL in state_vars
    if isinstance(state.raw_state_data, pd.DataFrame) and not state.raw_state_data.empty:
        data_start = state.raw_state_data.index.min()
        data_end = state.raw_state_data.index.max()
    else:
        data_start = None
        data_end = None

    config_snapshot = {
        "run_type": "shanxi_day_ahead_baseline",
        "env_name": ENV_NAME,
        "market": "Shanxi day-ahead spot market",
        "algo": algo,
        "algorithm": algo,
        "price_state_mode": getattr(args, "price_state_mode", "actual"),
        "n_agents": int(getattr(args, "n_agents", metrics.n_agents)),
        "reward": "(actual_da_price - fixed_marginal_cost) * cleared_quantity",
        "price_col": PRICE_COL,
        "quantity_col": HIST_LOAD_COL,
        "forecast_col": FORECAST_LOAD_COL,
        "feature_cols": feature_cols,
        "state_vars": state_vars,
        "has_da_price_in_state": has_da_price_in_state,
        "data_start": data_start,
        "data_end": data_end,
        "train_data_start": data_start,
        "train_data_end": data_end,
        "output_dir": out_dir,
        "num_discretizer_bins": NUM_DISCRETIZER_BINS,
        "max_bid_quantity_mw": MAX_BID_QUANTITY_MW,
        "marginal_cost": market_model.params.marginal_cost,
        "marginal_cost_yuan_per_mwh": SHANXI_AGENT_MARGINAL_COST,
        "price_noise_std": market_model.params.price_noise_std,
        "price_min": market_model.params.min_price,
        "price_max": market_model.params.max_price,
        "state_window_days": state.window_days,
        "steps_per_day": getattr(state, "steps_per_day", None),
        "window_size": state.window_size,
        "episode_step_shift": state.step_hours,
        "n_actions": action_space.n_actions,
        "n_price_bins": action_space.n_price_bins,
        "n_quantity_bins": action_space.n_quantity_bins,
        "args": vars(args),
    }

    config_snapshot_path = os.path.join(out_dir, "config_snapshot.json")
    with open(config_snapshot_path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(config_snapshot), f, ensure_ascii=False, indent=2)

    return {
        "run_log": run_log_path,
        "episode_rewards": episode_rewards_path,
        "config_snapshot": config_snapshot_path,
        "training_reward_curve_csv": training_curve_csv_path,
        "training_reward_curve_png": training_curve_png_path,
    }
