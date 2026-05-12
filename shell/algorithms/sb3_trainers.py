from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

try:
    from stable_baselines3 import DQN
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
except ImportError:  # pragma: no cover - exercised only when optional deps are absent.
    DQN = None
    Monitor = None

    class BaseCallback:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            raise ImportError(
                "Stable-Baselines3 is required for sb3_dqn. "
                "Install with: pip install stable-baselines3 gymnasium"
            )

from shell.agents.baseline_policies import (
    CostPlusPolicy,
    HistoricalQuantilePolicy,
    MarginalCostPolicy,
    NoBidPolicy,
    RandomPolicy,
    SB3PolicyWrapper,
)
from shell.configs.default import MAX_BID_QUANTITY_MW, SHANXI_AGENT_MARGINAL_COST
from shell.envs.shanxi_day_ahead import ENV_NAME, ShanxiDayAheadEnv, load_shanxi_market_data
from shell.experiments.evaluator import evaluate_policies
from shell.linear_approximator import PRICE_COL


class DQNTrainingLoggerCallback(BaseCallback):
    """Minimal CSV and PNG logger for SB3 DQN training progress."""

    def __init__(self, output_dir: str, log_freq: int = 1000, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self.output_dir = output_dir
        self.log_freq = max(1, int(log_freq))
        self.records: list[dict[str, float]] = []
        self.recent_episode_rewards: list[float] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            episode_info = info.get("episode") if isinstance(info, dict) else None
            if episode_info:
                self.recent_episode_rewards.append(float(episode_info.get("r", 0.0)))

        if self.num_timesteps % self.log_freq == 0:
            self._record_step()
        return True

    def _on_training_end(self) -> None:
        if not self.records:
            self._record_step()
        os.makedirs(self.output_dir, exist_ok=True)
        log_path = os.path.join(self.output_dir, "dqn_training_log.csv")
        curve_path = os.path.join(self.output_dir, "dqn_training_reward_curve.png")

        log_df = pd.DataFrame(self.records)
        log_df.to_csv(log_path, index=False)

        fig, ax = plt.subplots(figsize=(10, 5))
        if not log_df.empty:
            ax.plot(
                log_df["num_timesteps"],
                log_df["mean_recent_reward"],
                linewidth=1.2,
                marker="o",
            )
        ax.set_title("DQN Training Reward Curve")
        ax.set_xlabel("Training Timestep")
        ax.set_ylabel("Recent Mean Episode Reward")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(curve_path, dpi=150)
        plt.close(fig)
        print(f"Saved DQN training reward curve -> {curve_path}")

    def _record_step(self) -> None:
        recent = self.recent_episode_rewards[-20:]
        mean_recent_reward = float(np.mean(recent)) if recent else float("nan")
        exploration_rate = float(getattr(self.model, "exploration_rate", np.nan))

        learning_rate = float("nan")
        try:
            learning_rate = float(self.model.lr_schedule(self.model._current_progress_remaining))
        except Exception:
            try:
                learning_rate = float(self.model.learning_rate)
            except Exception:
                pass

        self.records.append(
            {
                "num_timesteps": int(self.num_timesteps),
                "mean_recent_reward": mean_recent_reward,
                "exploration_rate": exploration_rate,
                "learning_rate": learning_rate,
            }
        )


@dataclass
class SB3DQNTrainer:
    """Stable-Baselines3 DQN trainer for ordinary Shanxi day-ahead bidding."""

    config: dict[str, Any]

    def train(self) -> dict[str, Any]:
        if DQN is None or Monitor is None:
            raise ImportError(
                "Stable-Baselines3 and Gymnasium are required for sb3_dqn. "
                "Install with: pip install stable-baselines3 gymnasium"
            )

        experiment_cfg = dict(self.config.get("experiment", {}))
        env_cfg = dict(self.config.get("env", {}))
        algo_cfg = dict(self.config.get("algo", {}))

        output_dir = str(experiment_cfg.get("output_dir", os.path.join("Analysis", "Algorithms", "DQN_Shanxi")))
        seed = experiment_cfg.get("seed", 0)
        price_state_mode = str(env_cfg.get("price_state_mode", "lagged"))
        n_eval_episodes = int(env_cfg.get("n_eval_episodes", 5))
        os.makedirs(output_dir, exist_ok=True)

        state_df, price_df = load_shanxi_market_data(verbose=bool(env_cfg.get("verbose", False)))
        base_env = ShanxiDayAheadEnv(
            state_df=state_df,
            price_df=price_df,
            price_state_mode=price_state_mode,
            verbose=bool(env_cfg.get("verbose", False)),
        )
        obs, info = base_env.reset(seed=seed)
        if price_state_mode == "lagged" and bool(info.get("has_da_price_in_state")):
            raise ValueError("price_state_mode='lagged' leaked da_price into DQN state.")

        action_space = base_env.market_action_space
        monitored_env = Monitor(base_env, filename=os.path.join(output_dir, "monitor.csv"))

        model = DQN(
            policy=str(algo_cfg.get("policy", "MlpPolicy")),
            env=monitored_env,
            learning_rate=float(algo_cfg.get("learning_rate", 1e-4)),
            buffer_size=int(algo_cfg.get("buffer_size", 100000)),
            learning_starts=int(algo_cfg.get("learning_starts", 1000)),
            batch_size=int(algo_cfg.get("batch_size", 256)),
            gamma=float(algo_cfg.get("gamma", 0.99)),
            target_update_interval=int(algo_cfg.get("target_update_interval", 500)),
            exploration_fraction=float(algo_cfg.get("exploration_fraction", 0.2)),
            exploration_final_eps=float(algo_cfg.get("exploration_final_eps", 0.05)),
            train_freq=int(algo_cfg.get("train_freq", 4)),
            gradient_steps=int(algo_cfg.get("gradient_steps", 1)),
            verbose=int(algo_cfg.get("verbose", 1)),
            seed=int(seed) if seed is not None else None,
        )

        callback = DQNTrainingLoggerCallback(
            output_dir=output_dir,
            log_freq=int(algo_cfg.get("log_freq", 1000)),
            verbose=0,
        )
        total_timesteps = int(algo_cfg.get("total_timesteps", 200000))
        model.learn(total_timesteps=total_timesteps, callback=callback)

        model_path = os.path.join(output_dir, "model")
        model.save(model_path)

        config_snapshot = self._build_config_snapshot(
            state_df=state_df,
            price_df=price_df,
            base_env=base_env,
            output_dir=output_dir,
            total_timesteps=total_timesteps,
            initial_obs=obs,
            reset_info=info,
        )
        snapshot_yaml_path = os.path.join(output_dir, "config_snapshot.yaml")
        snapshot_json_path = os.path.join(output_dir, "config_snapshot.json")
        with open(snapshot_yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(config_snapshot, f, sort_keys=False, allow_unicode=True)
        with open(snapshot_json_path, "w", encoding="utf-8") as f:
            json.dump(config_snapshot, f, indent=2, ensure_ascii=False)

        policies = [
            SB3PolicyWrapper(model=model, policy_name="dqn", deterministic=True),
            NoBidPolicy(action_space=action_space),
            RandomPolicy(action_space=action_space, seed=seed if seed is not None else 2026),
            MarginalCostPolicy(
                action_space=action_space,
                marginal_cost=SHANXI_AGENT_MARGINAL_COST,
                quantity_mw=MAX_BID_QUANTITY_MW,
            ),
            CostPlusPolicy(
                action_space=action_space,
                marginal_cost=SHANXI_AGENT_MARGINAL_COST,
                markup=float(algo_cfg.get("baseline_markup", 10.0)),
                quantity_mw=MAX_BID_QUANTITY_MW,
            ),
            HistoricalQuantilePolicy(
                action_space=action_space,
                historical_prices=price_df[PRICE_COL],
                quantile=float(algo_cfg.get("historical_quantile", 0.7)),
                quantity_mw=MAX_BID_QUANTITY_MW,
            ),
        ]

        self._print_baseline_action_mappings(policies[3:], action_space)
        eval_outputs = evaluate_policies(
            policies,
            env_config={
                "state_df": state_df,
                "price_df": price_df,
                "price_state_mode": "lagged",
                "verbose": False,
            },
            n_eval_episodes=n_eval_episodes,
            output_dir=output_dir,
        )

        return {
            "model": model,
            "model_path": f"{model_path}.zip",
            "output_dir": output_dir,
            "config_snapshot": snapshot_yaml_path,
            **eval_outputs,
        }

    def _build_config_snapshot(
        self,
        *,
        state_df: pd.DataFrame,
        price_df: pd.DataFrame,
        base_env: ShanxiDayAheadEnv,
        output_dir: str,
        total_timesteps: int,
        initial_obs: np.ndarray,
        reset_info: dict,
    ) -> dict[str, Any]:
        return {
            "experiment": self.config.get("experiment", {}),
            "env": self.config.get("env", {}),
            "algo": self.config.get("algo", {}),
            "algo_name": "sb3_dqn",
            "env_name": ENV_NAME,
            "output_dir": output_dir,
            "total_timesteps": int(total_timesteps),
            "price_state_mode": base_env.price_state_mode,
            "n_agents": int(self.config.get("env", {}).get("n_agents", 1)),
            "n_actions": int(base_env.action_space.n),
            "observation_space_shape": list(base_env.observation_space.shape),
            "state_vars": list(base_env.state.state_vars or []),
            "has_da_price_in_state": bool(reset_info.get("has_da_price_in_state")),
            "marginal_cost": float(SHANXI_AGENT_MARGINAL_COST),
            "train_data_start": str(pd.to_datetime(state_df["datetime"]).min()),
            "train_data_end": str(pd.to_datetime(state_df["datetime"]).max()),
            "price_data_start": str(pd.to_datetime(price_df["datetime"]).min()),
            "price_data_end": str(pd.to_datetime(price_df["datetime"]).max()),
            "initial_obs_shape": list(np.asarray(initial_obs).shape),
        }

    @staticmethod
    def _print_baseline_action_mappings(policies: list[object], action_space) -> None:
        action_indices: list[int] = []
        for policy in policies:
            action_index = int(policy.act({}))
            action_indices.append(action_index)
            bid_price, bid_quantity = action_space.decode_to_values(action_index)
            print(
                f"{policy.policy_name} action_index={action_index}, "
                f"bid_price={bid_price:.4f}, bid_quantity={bid_quantity:.4f}"
            )
        if len(action_indices) >= 2 and action_indices[0] == action_indices[1]:
            print("marginal_cost and cost_plus map to the same action because price bins are coarse.")
