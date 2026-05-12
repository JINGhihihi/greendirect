from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "Analysis" / "GreenDirect" / "heterogeneous_env_smoke_step_log.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "Analysis" / "GreenDirect" / "agent_reward_curves.png"
DEFAULT_CURVE_CSV_PATH = PROJECT_ROOT / "Analysis" / "GreenDirect" / "agent_reward_curves.csv"


def _resolve_col(df: pd.DataFrame, candidates: list[str], required_name: str) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"Could not find {required_name} column. Tried: {candidates}")


def prepare_agent_reward_curve_data(
    log_df: pd.DataFrame,
    *,
    step_col: str | None = None,
    agent_col: str | None = None,
    reward_col: str | None = None,
    smoothing_window: int = 50,
    reward_scale: float = 1000.0,
) -> pd.DataFrame:
    if log_df.empty:
        raise ValueError("Reward log is empty.")

    step_col = step_col or _resolve_col(log_df, ["training_step", "global_step", "iteration", "step"], "step")
    agent_col = agent_col or _resolve_col(log_df, ["agent_id", "agent", "policy_name"], "agent")
    reward_col = reward_col or _resolve_col(log_df, ["reward", "total_reward", "episode_reward"], "reward")

    data = log_df[[step_col, agent_col, reward_col]].copy()
    data = data.rename(columns={step_col: "iteration", agent_col: "agent_id", reward_col: "reward"})
    data["iteration"] = pd.to_numeric(data["iteration"], errors="coerce")
    data["reward"] = pd.to_numeric(data["reward"], errors="coerce")
    data = data.dropna(subset=["iteration", "agent_id", "reward"])
    data["iteration"] = data["iteration"].astype(int)
    data["agent_id"] = data["agent_id"].astype(str)

    frames: list[pd.DataFrame] = []
    window = max(1, int(smoothing_window))
    scale = float(reward_scale) if abs(float(reward_scale)) > 1e-12 else 1.0
    for agent_id, group in data.sort_values(["agent_id", "iteration"]).groupby("agent_id", sort=True):
        group = group.copy()
        group["reward_scaled"] = group["reward"] / scale
        group["reward_smooth"] = group["reward_scaled"].rolling(window, min_periods=1).mean()
        group["reward_std"] = group["reward_scaled"].rolling(window, min_periods=2).std().fillna(0.0)
        group["reward_band_low"] = group["reward_smooth"] - group["reward_std"]
        group["reward_band_high"] = group["reward_smooth"] + group["reward_std"]
        frames.append(group)

    if not frames:
        raise ValueError("No valid reward rows after cleaning.")
    return pd.concat(frames, ignore_index=True)


def plot_agent_reward_curves(
    log_df: pd.DataFrame,
    *,
    output_path: str | Path,
    curve_csv_path: str | Path | None = None,
    step_col: str | None = None,
    agent_col: str | None = None,
    reward_col: str | None = None,
    smoothing_window: int = 50,
    reward_scale: float = 1000.0,
    title: str = "Per-Agent Reward Curves",
    xlabel: str = "Iterations (Trading Periods)",
    ylabel: str | None = None,
    show_raw: bool = True,
    show_band: bool = True,
) -> tuple[Path, Path | None]:
    curve_df = prepare_agent_reward_curve_data(
        log_df,
        step_col=step_col,
        agent_col=agent_col,
        reward_col=reward_col,
        smoothing_window=smoothing_window,
        reward_scale=reward_scale,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = Path(curve_csv_path) if curve_csv_path is not None else None
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        curve_df.to_csv(csv_path, index=False)

    agent_ids = list(curve_df["agent_id"].drop_duplicates())
    colors = plt.get_cmap("tab10")(np.linspace(0, 1, max(len(agent_ids), 2)))
    fig, ax = plt.subplots(figsize=(9.2, 6.0))

    for idx, agent_id in enumerate(agent_ids):
        group = curve_df.loc[curve_df["agent_id"] == agent_id].sort_values("iteration")
        color = colors[idx % len(colors)]
        if show_raw:
            ax.plot(
                group["iteration"],
                group["reward_scaled"],
                linewidth=0.6,
                color=color,
                alpha=0.16,
            )
        ax.plot(
            group["iteration"],
            group["reward_smooth"],
            linewidth=1.8,
            color=color,
            label=agent_id,
        )
        if show_band:
            ax.fill_between(
                group["iteration"].to_numpy(dtype=float),
                group["reward_band_low"].to_numpy(dtype=float),
                group["reward_band_high"].to_numpy(dtype=float),
                color=color,
                alpha=0.12,
                linewidth=0,
            )

    if ylabel is None:
        ylabel = f"Reward (10^{int(np.log10(reward_scale))})" if reward_scale in {1000.0, 10000.0} else f"Reward / {reward_scale:g}"
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8, ncol=2 if len(agent_ids) > 6 else 1)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    print(f"Saved per-agent reward curves -> {output_path}")
    if csv_path is not None:
        print(f"Saved per-agent reward curve data -> {csv_path}")
    return output_path, csv_path


def plot_agent_reward_curves_from_csv(
    input_path: str | Path,
    *,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    curve_csv_path: str | Path | None = DEFAULT_CURVE_CSV_PATH,
    smoothing_window: int = 50,
    reward_scale: float = 1000.0,
) -> tuple[Path, Path | None]:
    input_path = Path(input_path)
    log_df = pd.read_csv(input_path)
    return plot_agent_reward_curves(
        log_df,
        output_path=output_path,
        curve_csv_path=curve_csv_path,
        smoothing_window=smoothing_window,
        reward_scale=reward_scale,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot per-agent reward curves from a multi-agent training log.")
    parser.add_argument("--input", type=str, default=str(DEFAULT_INPUT_PATH))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--curve_csv", type=str, default=str(DEFAULT_CURVE_CSV_PATH))
    parser.add_argument("--smoothing_window", type=int, default=50)
    parser.add_argument("--reward_scale", type=float, default=1000.0)
    args = parser.parse_args()
    plot_agent_reward_curves_from_csv(
        args.input,
        output_path=args.output,
        curve_csv_path=args.curve_csv,
        smoothing_window=args.smoothing_window,
        reward_scale=args.reward_scale,
    )


if __name__ == "__main__":
    main()
