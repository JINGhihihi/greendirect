from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from shell.envs.multi_agent_carbon_electricity_env import MultiAgentCarbonElectricityEnv, validate_observation_privacy
from shell.market_model import build_thermal_bid_from_params
from shell.metrics.multi_agent_reward_plotter import plot_agent_reward_curves


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "shell" / "configs" / "independent_dqn_carbon_electricity.yaml"
GREEN_DIRECT_ANALYSIS_DIR = PROJECT_ROOT / "Analysis" / "GreenDirect"
MINIMAL_REWARD_PNGS = {
    "reward_curve_all_agents.png",
    "reward_curve_thermal_agents.png",
    "reward_curve_alliance_agents.png",
    "eval_reward_curve_all_agents.png",
    "eval_reward_curve_thermal_agents.png",
    "eval_reward_curve_alliance_agents.png",
}


def _resolve_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else str(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    path = _resolve_path(path)
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    if not isinstance(config, dict):
        raise TypeError(f"Config root must be a mapping, got {type(config).__name__}.")
    return config


class RunningMeanStd:
    """Per-agent running statistics for z-score observation normalization."""

    def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)

    def update(self, batch: np.ndarray) -> None:
        batch = np.asarray(batch, dtype=np.float64)
        if batch.ndim == 1:
            batch = batch[None, :]
        batch_mean = batch.mean(axis=0)
        batch_var = batch.var(axis=0)
        batch_count = float(batch.shape[0])
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = m_a + m_b + np.square(delta) * self.count * batch_count / total_count
        self.mean = new_mean
        self.var = np.maximum(m_2 / total_count, 1e-12)
        self.count = total_count

    def normalize(self, values: np.ndarray) -> np.ndarray:
        return ((np.asarray(values, dtype=np.float64) - self.mean) / np.sqrt(self.var + 1e-8)).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "count": self.count}


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes: list[int] | tuple[int, ...] = (256, 256)) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(int(obs_dim))
        layers: list[nn.Module] = []
        last_dim = int(obs_dim)
        for hidden in hidden_sizes:
            layers.append(nn.Linear(last_dim, int(hidden)))
            layers.append(nn.ReLU())
            last_dim = int(hidden)
        self.encoder = nn.Sequential(*layers)
        self.value_head = nn.Sequential(
            nn.Linear(last_dim, last_dim),
            nn.ReLU(),
            nn.Linear(last_dim, 1),
        )
        self.advantage_head = nn.Sequential(
            nn.Linear(last_dim, last_dim),
            nn.ReLU(),
            nn.Linear(last_dim, int(n_actions)),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(self.input_norm(obs))
        value = self.value_head(encoded)
        advantage = self.advantage_head(encoded)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class SumTree:
    def __init__(self, capacity: int) -> None:
        self.capacity = int(capacity)
        self.tree = np.zeros(2 * self.capacity - 1, dtype=np.float64)

    @property
    def total(self) -> float:
        return float(self.tree[0])

    def update(self, data_idx: int, priority: float) -> None:
        tree_idx = int(data_idx) + self.capacity - 1
        change = float(priority) - self.tree[tree_idx]
        self.tree[tree_idx] = float(priority)
        while tree_idx != 0:
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] += change

    def get(self, value: float) -> tuple[int, float]:
        parent = 0
        while True:
            left = 2 * parent + 1
            right = left + 1
            if left >= len(self.tree):
                data_idx = parent - self.capacity + 1
                return int(data_idx), float(self.tree[parent])
            if value <= self.tree[left]:
                parent = left
            else:
                value -= self.tree[left]
                parent = right


class PrioritizedReplayBuffer:
    def __init__(self, obs_dim: int, capacity: int, seed: int | None = None) -> None:
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.sum_tree = SumTree(self.capacity)
        self.ptr = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)
        self.max_priority = 1.0
        self.eps = 1e-6

    def push(self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, done: bool) -> None:
        idx = self.ptr
        self.obs[idx] = obs
        self.next_obs[idx] = next_obs
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.dones[idx] = float(done)
        self.sum_tree.update(idx, self.max_priority)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, beta: float, device: torch.device) -> tuple[torch.Tensor, ...]:
        if self.size < batch_size:
            raise ValueError("Not enough samples in replay buffer.")
        total_priority = self.sum_tree.total
        if total_priority <= 0:
            idx = self.rng.integers(0, self.size, size=int(batch_size))
            priorities = np.ones(int(batch_size), dtype=np.float64)
        else:
            idxs: list[int] = []
            priorities: list[float] = []
            segment = total_priority / int(batch_size)
            for i in range(int(batch_size)):
                mass = self.rng.uniform(segment * i, segment * (i + 1))
                data_idx, priority = self.sum_tree.get(mass)
                data_idx = min(max(data_idx, 0), self.size - 1)
                idxs.append(data_idx)
                priorities.append(max(priority, self.eps))
            idx = np.asarray(idxs, dtype=np.int64)
            priorities = np.asarray(priorities, dtype=np.float64)
        probs = priorities / max(total_priority, self.eps)
        weights = np.power(self.size * probs, -float(beta))
        weights = weights / max(weights.max(), self.eps)
        return (
            torch.as_tensor(self.obs[idx], device=device),
            torch.as_tensor(self.actions[idx], device=device),
            torch.as_tensor(self.rewards[idx], device=device),
            torch.as_tensor(self.next_obs[idx], device=device),
            torch.as_tensor(self.dones[idx], device=device),
            torch.as_tensor(weights, dtype=torch.float32, device=device),
            np.asarray(idx, dtype=np.int64),
        )

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray, alpha: float) -> None:
        clipped = np.clip(np.asarray(td_errors, dtype=np.float64), -1.0, 1.0)
        priorities = np.power(np.abs(clipped) + self.eps, float(alpha))
        for idx, priority in zip(indices, priorities):
            priority = float(priority)
            self.sum_tree.update(int(idx), priority)
            self.max_priority = max(self.max_priority, priority)


class DQNAgent:
    def __init__(
        self,
        *,
        agent_id: str,
        obs_dim: int,
        n_actions: int,
        learning_rate: float,
        gamma: float,
        batch_size: int,
        buffer_size: int,
        hidden_sizes: list[int],
        grad_clip_norm: float,
        per_alpha: float,
        per_beta_start: float,
        per_beta_end: float,
        per_beta_steps: int,
        seed: int | None,
        device: torch.device,
    ) -> None:
        self.agent_id = agent_id
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.grad_clip_norm = float(grad_clip_norm)
        self.per_alpha = float(per_alpha)
        self.per_beta_start = float(per_beta_start)
        self.per_beta_end = float(per_beta_end)
        self.per_beta_steps = max(1, int(per_beta_steps))
        self.device = device
        self.q_net = QNetwork(obs_dim, n_actions, hidden_sizes).to(device)
        self.target_net = QNetwork(obs_dim, n_actions, hidden_sizes).to(device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=float(learning_rate))
        self.replay_buffer = PrioritizedReplayBuffer(obs_dim, int(buffer_size), seed=seed)
        self.rng = np.random.default_rng(seed)
        self.last_loss = math.nan
        self.last_td_error_mean = math.nan
        self.last_td_error_std = math.nan
        self.last_q_mean = math.nan
        self.last_q_max = math.nan
        self.last_q_min = math.nan
        self.last_beta = self.per_beta_start

    def beta(self, global_step: int) -> float:
        frac = min(1.0, max(0.0, float(global_step) / self.per_beta_steps))
        return float(self.per_beta_start + frac * (self.per_beta_end - self.per_beta_start))

    def act(
        self,
        obs: np.ndarray,
        epsilon: float = 0.0,
        *,
        strategy: str = "epsilon_greedy",
        temperature: float = 1.0,
    ) -> int:
        if strategy == "epsilon_greedy" and self.rng.random() < float(epsilon):
            return int(self.rng.integers(0, self.n_actions))
        with torch.no_grad():
            obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=self.device)
            q_values = self.q_net(obs_t)
            self.last_q_mean = float(q_values.mean().item())
            self.last_q_max = float(q_values.max().item())
            self.last_q_min = float(q_values.min().item())
            if strategy == "boltzmann":
                q_np = q_values.squeeze(0).detach().cpu().numpy()
                q_np = q_np - np.max(q_np)
                temp = max(float(temperature), 1e-3)
                probs = np.exp(q_np / temp)
                probs = probs / max(probs.sum(), 1e-12)
                return int(self.rng.choice(self.n_actions, p=probs))
            return int(torch.argmax(q_values, dim=1).item())

    def update(self, *, global_step: int, gradient_steps: int = 1) -> dict[str, float]:
        if self.replay_buffer.size < self.batch_size:
            return {
                "loss": math.nan,
                "td_error_mean": self.last_td_error_mean,
                "td_error_std": self.last_td_error_std,
                "q_mean": self.last_q_mean,
                "q_max": self.last_q_max,
                "q_min": self.last_q_min,
                "per_beta": self.last_beta,
            }

        beta = self.beta(global_step)
        self.last_beta = beta
        losses: list[float] = []
        td_means: list[float] = []
        td_stds: list[float] = []
        q_means: list[float] = []
        q_maxes: list[float] = []
        q_mins: list[float] = []
        for _ in range(int(gradient_steps)):
            obs, actions, rewards, next_obs, dones, weights, indices = self.replay_buffer.sample(
                self.batch_size,
                beta,
                self.device,
            )
            q_values = self.q_net(obs)
            q_selected = q_values.gather(1, actions.long().unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                next_actions = self.q_net(next_obs).argmax(dim=1)
                next_q = self.target_net(next_obs).gather(1, next_actions.unsqueeze(1)).squeeze(1)
                target = rewards + self.gamma * (1.0 - dones) * next_q
            td_error = target - q_selected
            per_sample_loss = F.smooth_l1_loss(q_selected, target, reduction="none")
            loss = (weights * per_sample_loss).mean()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(self.q_net.parameters(), self.grad_clip_norm)
            self.optimizer.step()
            self.replay_buffer.update_priorities(indices, td_error.detach().cpu().numpy(), self.per_alpha)
            losses.append(float(loss.item()))
            td_np = td_error.detach().cpu().numpy()
            td_means.append(float(np.mean(td_np)))
            td_stds.append(float(np.std(td_np)))
            q_means.append(float(q_values.mean().item()))
            q_maxes.append(float(q_values.max().item()))
            q_mins.append(float(q_values.min().item()))

        self.last_loss = float(np.mean(losses))
        self.last_td_error_mean = float(np.mean(td_means))
        self.last_td_error_std = float(np.mean(td_stds))
        self.last_q_mean = float(np.mean(q_means))
        self.last_q_max = float(np.mean(q_maxes))
        self.last_q_min = float(np.mean(q_mins))
        return {
            "loss": self.last_loss,
            "td_error_mean": self.last_td_error_mean,
            "td_error_std": self.last_td_error_std,
            "q_mean": self.last_q_mean,
            "q_max": self.last_q_max,
            "q_min": self.last_q_min,
            "per_beta": self.last_beta,
        }

    def update_target(self) -> None:
        self.target_net.load_state_dict(self.q_net.state_dict())

    def save(self, path: str | Path, *, schema: list[str]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "agent_id": self.agent_id,
                "obs_dim": self.obs_dim,
                "n_actions": self.n_actions,
                "schema": schema,
                "q_net": self.q_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            path,
        )


class IndependentDQNTrainer:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        exp_cfg = dict(config.get("experiment", {}))
        self.output_dir = _resolve_path(exp_cfg.get("output_dir", "Analysis/GreenDirect/IndependentDQN"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.deleted_outputs = self._clean_output_dir()
        self.seed = int(exp_cfg.get("seed", 0))
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        env_cfg = dict(config.get("env", {}))
        self.max_episode_steps = int(env_cfg.get("max_episode_steps", 1344))
        self.env_config_path = env_cfg.get("config_path")
        self.env = MultiAgentCarbonElectricityEnv(config_path=self.env_config_path, seed=self.seed)
        self.eval_env = MultiAgentCarbonElectricityEnv(config_path=self.env_config_path, seed=self.seed + 10000)
        self.env.configure_episode_splits(self.max_episode_steps)
        self.eval_env.configure_episode_splits(self.max_episode_steps)
        self.capacity_scaling_summary = self._apply_capacity_scaling()

        self.algo_cfg = dict(config.get("algo", {}))
        self.log_cfg = dict(config.get("logging", {}))
        self.evaluation_cfg = dict(config.get("evaluation", {}))
        self.reward_scaling_cfg = dict(config.get("reward_scaling", {}))
        self.agents: dict[str, DQNAgent] = {}
        self.observation_schema: dict[str, list[str]] = {}
        self.obs_rms: dict[str, RunningMeanStd] = {}
        self.agent_types: dict[str, str] = {
            agent_id: "thermal" if agent_id.startswith("thermal_") else "green_direct_alliance"
            for agent_id in self.env.agents
        }
        self.eval_step_rows: list[dict] = []
        self.eval_episode_rows: list[dict] = []
        self.diagnostic_rows: list[dict] = []
        self.eval_index = 0

    def _clean_output_dir(self) -> list[str]:
        deleted: list[str] = []
        for path in self.output_dir.iterdir():
            if not path.is_file():
                continue
            if path.name in MINIMAL_REWARD_PNGS:
                path.unlink()
                deleted.append(path.name)
                continue
            if path.suffix.lower() in {".csv", ".json", ".md", ".yaml", ".yml", ".pt", ".png"}:
                path.unlink()
                deleted.append(path.name)
        if deleted:
            print("Deleted extra outputs:")
            for name in deleted:
                print(f"  {name}")
        return deleted

    def _apply_capacity_scaling(self) -> dict[str, float | bool | str]:
        scaling_cfg = dict(self.config.get("market_scaling", {}))
        scaling_cfg.update(dict(self.config.get("capacity_scaling", {})))
        enabled = bool(scaling_cfg.get("use_scaled_thermal_capacity", False))
        original_configs = list(self.env.thermal_configs)
        current_total = float(sum(cfg.q_max_mw for cfg in original_configs))
        demand_quantile = float(scaling_cfg.get("demand_reference_quantile", 0.95))
        resource_load = (
            self.env.resource_df.groupby("datetime")["industrial_load_forecast_mw"]
            .sum()
            .astype(float)
        )
        expected_alliance_purchase_demand = float(resource_load.quantile(demand_quantile)) if not resource_load.empty else 0.0
        expected_external_background_demand = (
            float(self.env.external_background_demand_mw)
            if bool(self.env.use_external_background_demand)
            else 0.0
        )
        demand_ref = expected_alliance_purchase_demand + expected_external_background_demand
        target_reserve_margin = float(scaling_cfg.get("target_reserve_margin", 1.5))
        scaling_method = str(
            scaling_cfg.get("scaling_method", scaling_cfg.get("capacity_scaling_mode", "preserve_marginal_cost_by_load_ratio"))
        )
        scale = 1.0
        if enabled:
            scale = target_reserve_margin * demand_ref / max(current_total, 1e-9)
        self._apply_capacity_scale_to_env(self.env, scale if enabled else 1.0, scaling_method)
        self._apply_capacity_scale_to_env(self.eval_env, scale if enabled else 1.0, scaling_method)

        summary = {
            "enabled": enabled,
            "scaling_method": scaling_method,
            "capacity_scaling_mode": scaling_method,
            "market_scope_mode": str(self.env.market_scope_mode),
            "use_shanxi_da_cleared_quantity": False,
            "use_shanxi_da_price": False,
            "demand_reference_quantile": demand_quantile,
            "expected_alliance_purchase_demand": expected_alliance_purchase_demand,
            "external_background_demand_mw": expected_external_background_demand,
            "demand_ref": demand_ref,
            "current_total_qmax": current_total,
            "target_reserve_margin": target_reserve_margin,
            "thermal_capacity_scale": float(scale),
            "scaled_total_qmax": float(sum(cfg.q_max_mw for cfg in self.env.thermal_configs)),
            "note": (
                "Self-contained market scale calibration only. q_max and q_min are scaled to alliance "
                "market size, while a and alpha are divided by the same scale so marginal cost at a "
                "given load ratio stays comparable."
            ),
        }
        return summary

    @staticmethod
    def _apply_capacity_scale_to_env(
        env: MultiAgentCarbonElectricityEnv,
        scale: float,
        scaling_method: str,
    ) -> None:
        scaled_configs = []
        preserve_mc = scaling_method == "preserve_marginal_cost_by_load_ratio"
        for cfg in env.thermal_configs:
            scaled_configs.append(
                replace(
                    cfg,
                    q_min_mw=float(cfg.q_min_mw * scale),
                    q_max_mw=float(cfg.q_max_mw * scale),
                    a=float(cfg.a / scale) if preserve_mc and scale > 0 else float(cfg.a),
                    alpha=float(cfg.alpha / scale) if preserve_mc and scale > 0 else float(cfg.alpha),
                    q_min_mw_original=float(cfg.q_min_mw),
                    q_max_mw_original=float(cfg.q_max_mw),
                    a_original=float(cfg.a),
                    alpha_original=float(cfg.alpha),
                    capacity_scale=float(scale),
                )
            )
        env.thermal_configs = scaled_configs
        env.thermal_by_id = {cfg.agent_id: cfg for cfg in env.thermal_configs}
        env.thermal_params = {cfg.agent_id: cfg.to_market_params() for cfg in env.thermal_configs}

    @staticmethod
    def _thermal_marginal_cost(cfg, quantity_mw: float) -> float:
        bid = build_thermal_bid_from_params(cfg.to_market_params(), quantity_mw=quantity_mw, markup_yuan_mwh=0.0)
        return float(bid.marginal_cost_yuan_mwh or 0.0)

    def _export_thermal_marginal_cost_check(self, original_configs: list, scaled_configs: list, scale: float) -> None:
        rows: list[dict] = []
        scaled_by_id = {cfg.agent_id: cfg for cfg in scaled_configs}
        for original in original_configs:
            scaled = scaled_by_id[original.agent_id]
            for ratio in [0.25, 0.5, 0.75, 1.0]:
                q_original = float(original.q_max_mw * ratio)
                q_scaled = float(scaled.q_max_mw * ratio)
                mc_original = self._thermal_marginal_cost(original, q_original)
                mc_scaled = self._thermal_marginal_cost(scaled, q_scaled)
                abs_diff = mc_scaled - mc_original
                rel_diff = abs(abs_diff) / max(abs(mc_original), 1e-9)
                if rel_diff > 0.10:
                    print(
                        f"[Warning] {original.agent_id} marginal-cost check differs by {rel_diff:.2%} "
                        f"at load_ratio={ratio:.2f}."
                    )
                rows.append(
                    {
                        "thermal_id": original.agent_id,
                        "capacity_scale": float(scale),
                        "load_ratio": float(ratio),
                        "q_original_at_ratio": q_original,
                        "q_scaled_at_ratio": q_scaled,
                        "mc_original": mc_original,
                        "mc_scaled": mc_scaled,
                        "mc_abs_diff": abs_diff,
                        "mc_rel_diff": rel_diff,
                    }
                )
        pd.DataFrame(rows).to_csv(self.output_dir / "thermal_marginal_cost_check.csv", index=False)

    def _flatten_obs(self, agent_id: str, obs: dict[str, float], *, update_rms: bool = False) -> np.ndarray:
        if agent_id not in self.observation_schema:
            self.observation_schema[agent_id] = list(obs.keys())
        schema = self.observation_schema[agent_id]
        raw = np.asarray([float(obs.get(key, 0.0)) for key in schema], dtype=np.float32)
        if agent_id not in self.obs_rms:
            self.obs_rms[agent_id] = RunningMeanStd(shape=raw.shape)
        if update_rms:
            self.obs_rms[agent_id].update(raw)
        return self.obs_rms[agent_id].normalize(raw)

    def _epsilon(self, global_step: int) -> float:
        start = float(self.algo_cfg.get("epsilon_start", 1.0))
        end = float(self.algo_cfg.get("epsilon_end", 0.05))
        decay_steps = max(1, int(self.algo_cfg.get("epsilon_decay_steps", 100000)))
        frac = min(1.0, max(0.0, global_step / decay_steps))
        return float(start + frac * (end - start))

    def _reward_transform(self, agent_id: str, reward_raw: float) -> dict[str, float]:
        if not bool(self.reward_scaling_cfg.get("enabled", False)):
            scaled = float(reward_raw)
        elif agent_id.startswith("thermal_"):
            scale = float(self.reward_scaling_cfg.get("thermal_reward_scale", 1_000_000.0))
            scaled = float(reward_raw) / max(scale, 1e-9)
        else:
            scale = float(self.reward_scaling_cfg.get("alliance_reward_scale", 1_000.0))
            scaled = float(reward_raw) / max(scale, 1e-9)
        if agent_id.startswith("thermal_"):
            low = float(self.reward_scaling_cfg.get("thermal_clip_low", -50.0))
            high = float(self.reward_scaling_cfg.get("thermal_clip_high", 50.0))
        else:
            low = float(self.reward_scaling_cfg.get("alliance_clip_low", -20.0))
            high = float(self.reward_scaling_cfg.get("alliance_clip_high", 20.0))
        clipped = float(np.clip(scaled, low, high))
        stored = float(np.tanh(clipped))
        return {
            "reward_scaled": float(scaled),
            "reward_clipped": clipped,
            "reward_stored": stored,
        }

    def _scale_reward(self, agent_id: str, reward_raw: float) -> float:
        return self._reward_transform(agent_id, reward_raw)["reward_scaled"]

    def _temperature(self, global_step: int, total_steps: int) -> float:
        exploration_cfg = dict(self.config.get("exploration", {}))
        start = float(exploration_cfg.get("thermal_temperature_start", 1.0))
        end = float(exploration_cfg.get("thermal_temperature_end", 0.1))
        frac_den = max(1.0, float(total_steps) * float(exploration_cfg.get("boltzmann_fraction", 0.20)))
        frac = min(1.0, max(0.0, float(global_step) / frac_den))
        return float(start + frac * (end - start))

    def _alliance_price_noise_sigma(self, global_step: int, total_steps: int) -> float:
        exploration_cfg = dict(self.config.get("exploration", {}))
        sigma = float(exploration_cfg.get("alliance_sell_price_noise_sigma", 0.1))
        frac = min(1.0, max(0.0, float(global_step) / max(float(total_steps) * 0.20, 1.0)))
        return float(sigma * (1.0 - 0.5 * frac))

    def _alliance_action_with_price_noise(self, action: int, sigma: float) -> int:
        if sigma <= 0:
            return int(action)
        space = self.env.alliance_action_space
        sell_price_norm, sell_quantity_norm, buy_price_norm, buy_quantity_norm = space.index_to_norms(action)
        noisy_sell_price = float(np.clip(sell_price_norm + np.random.normal(0.0, sigma), -1.0, 1.0))
        norms = [noisy_sell_price, sell_quantity_norm, buy_price_norm, buy_quantity_norm]
        idxs = [int(np.argmin(np.abs(space.norm_grid - value))) for value in norms]
        n_bins = int(space.n_bins)
        return int(idxs[0] + n_bins * idxs[1] + (n_bins**2) * idxs[2] + (n_bins**3) * idxs[3])

    def _select_action(
        self,
        agent_id: str,
        obs: np.ndarray,
        *,
        global_step: int,
        total_steps: int,
        epsilon: float,
        deterministic: bool = False,
    ) -> int:
        agent = self.agents[agent_id]
        if deterministic:
            return agent.act(obs, epsilon=0.0, strategy="greedy")
        if agent_id.startswith("thermal_") and global_step < int(0.20 * total_steps):
            return agent.act(obs, epsilon=0.0, strategy="boltzmann", temperature=self._temperature(global_step, total_steps))
        action = agent.act(obs, epsilon=epsilon, strategy="epsilon_greedy")
        if agent_id.startswith("alliance_"):
            action = self._alliance_action_with_price_noise(
                action,
                self._alliance_price_noise_sigma(global_step, total_steps),
            )
        return int(action)

    def _reset_train_env(self, episode: int, seed: int | None = None) -> tuple[dict[str, dict[str, float]], dict]:
        return self.env.reset(
            seed=seed,
            options={"mode": "train", "start_mode": "random_train", "episode_index": int(episode)},
        )

    def _reset_eval_env(self, eval_episode: int, start_mode: str) -> tuple[dict[str, dict[str, float]], dict]:
        return self.eval_env.reset(
            seed=self.seed + 100000 + int(eval_episode),
            options={"mode": "eval", "start_mode": start_mode, "episode_index": int(eval_episode)},
        )

    def _build_agents(self, observations: dict[str, dict[str, float]]) -> None:
        hidden_sizes = [int(x) for x in self.algo_cfg.get("hidden_sizes", [256, 256])]
        for idx, agent_id in enumerate(self.env.agents):
            obs_arr = self._flatten_obs(agent_id, observations[agent_id], update_rms=True)
            n_actions = (
                self.env.thermal_action_space.n_actions
                if agent_id.startswith("thermal_")
                else self.env.alliance_action_space.n_actions
            )
            if agent_id.startswith("alliance_"):
                learning_rate = float(self.algo_cfg.get("alliance_learning_rate", self.algo_cfg.get("learning_rate", 5e-5)))
            else:
                learning_rate = float(self.algo_cfg.get("thermal_learning_rate", self.algo_cfg.get("learning_rate", 1e-4)))
            self.agents[agent_id] = DQNAgent(
                agent_id=agent_id,
                obs_dim=len(obs_arr),
                n_actions=n_actions,
                learning_rate=learning_rate,
                gamma=float(self.algo_cfg.get("gamma", 0.99)),
                batch_size=int(self.algo_cfg.get("batch_size", 256)),
                buffer_size=int(self.algo_cfg.get("buffer_size", 100000)),
                hidden_sizes=hidden_sizes,
                grad_clip_norm=float(self.algo_cfg.get("grad_clip_norm", 10.0)),
                per_alpha=float(self.algo_cfg.get("per_alpha", 0.6)),
                per_beta_start=float(self.algo_cfg.get("per_beta_start", 0.4)),
                per_beta_end=float(self.algo_cfg.get("per_beta_end", 1.0)),
                per_beta_steps=int(self.algo_cfg.get("per_beta_steps", self.algo_cfg.get("total_steps", 200000))),
                seed=self.seed + idx + 1,
                device=self.device,
            )

    @staticmethod
    def _alliance_log_fields(info: dict) -> dict[str, Any]:
        float_fields = [
            "sell_price_yuan_mwh",
            "sell_quantity_mw",
            "buy_price_yuan_mwh",
            "buy_quantity_mw",
            "sell_price_norm",
            "sell_quantity_norm",
            "buy_price_norm",
            "buy_quantity_norm",
            "purchase_bid_quantity_mw",
            "market_purchase_need_mw",
            "market_purchase_need_bid_mw",
            "cleared_spot_mw",
            "cleared_purchase_mw",
            "cleared_market_purchase_mw",
            "uncleared_market_purchase_mw",
            "purchase_bid_cleared_ratio",
            "unused_day_ahead_purchase_mw",
            "settlement_price",
            "industrial_load_actual_mw",
            "industrial_load_schedule_mw",
            "product_output_actual_ton",
            "direct_supply_mw",
            "storage_charge_mw",
            "storage_discharge_mw",
            "storage_soc_next_mwh",
            "day_ahead_purchase_mw",
            "emergency_purchase_mw",
            "total_grid_purchase_mw",
            "curtailment_mw",
            "self_use_ratio",
            "green_power_share",
            "policy_green_power_share",
            "export_ratio",
            "grid_export_ratio",
            "policy_violation_penalty",
            "policy_constraint_penalty",
            "curtailment_flag",
            "policy_violation_flag",
            "cbam_cost_normalized",
            "self_use_penalty",
            "green_share_penalty",
            "export_ratio_penalty",
            "export_revenue",
            "spot_revenue",
            "market_purchase_cost",
            "direct_power_cost",
            "actual_cbam_cost",
            "storage_cost",
            "line_cost",
            "network_congestion_penalty",
            "deviation_penalty",
            "curtailment_cost",
            "raw_export_net_profit",
            "export_net_profit",
            "baseline_export_net_profit",
            "incremental_export_net_profit",
            "cbam_cost_saving_vs_baseline",
            "re_generation_mwh",
            "self_consumed_green_mwh",
            "green_electricity_consumed_mwh",
            "enterprise_total_electricity_mwh",
            "green_power_share_min",
            "green_power_share_shortfall_mwh",
            "self_consumption_ratio",
            "self_consumption_ratio_min",
            "self_consumption_shortfall_mwh",
            "grid_export_ratio_max",
            "grid_export_excess_mwh",
            "day_ahead_purchase_cost",
            "emergency_purchase_cost",
            "baseline_market_purchase_cost",
            "baseline_cbam_cost",
            "market_cleared_spot_mw",
            "market_cleared_purchase_mw",
            "safe_spot_sell_mw",
            "market_purchase_mw",
        ]
        out = {field: float(info.get(field, 0.0)) for field in float_fields}
        out["policy_constraints_satisfied"] = bool(info.get("policy_constraints_satisfied", True))
        out["surplus_offer_bound_mode"] = str(info.get("surplus_offer_bound_mode", ""))
        out["purchase_bound_mode"] = str(info.get("purchase_bound_mode", ""))
        out["storage_origin_assumption"] = str(info.get("storage_origin_assumption", ""))
        out["industry_backend"] = str(info.get("industry_backend", ""))
        out["industry_solver_status"] = str(info.get("industry_solver_status", ""))
        return out

    @staticmethod
    def _thermal_log_fields(info: dict) -> dict[str, float]:
        return {
            "thermal_profit": float(info.get("profit", 0.0)),
            "cleared_mw": float(info.get("cleared_mw", 0.0)),
            "carbon_cost": float(info.get("carbon_cost", 0.0)),
            "carbon_emission_tco2": float(info.get("carbon_emission_tco2", 0.0)),
            "bid_price": float(info.get("bid_price", 0.0)),
            "offered_quantity_mw": float(info.get("offered_quantity_mw", 0.0)),
            "markup_yuan_mwh": float(info.get("markup_yuan_mwh", 0.0)),
            "markup_norm": float(info.get("markup_norm", 0.0)),
            "quantity_ratio_norm": float(info.get("quantity_ratio_norm", 0.0)),
            "quantity_ratio": float(info.get("quantity_ratio", 0.0)),
        }

    def train(self) -> dict[str, str]:
        total_steps = int(self.algo_cfg.get("total_steps", 200000))
        learning_starts = int(self.algo_cfg.get("learning_starts", 2000))
        train_freq = max(1, int(self.algo_cfg.get("train_freq", 4)))
        gradient_steps = max(1, int(self.algo_cfg.get("gradient_steps", 1)))
        target_update_freq = max(1, int(self.algo_cfg.get("target_update_freq", 1000)))
        log_freq = max(1, int(self.log_cfg.get("log_freq", 100)))

        eval_enabled = bool(self.evaluation_cfg.get("enabled", True))
        eval_freq = max(1, int(self.evaluation_cfg.get("eval_freq", 10000)))
        eval_episodes = max(1, int(self.evaluation_cfg.get("eval_episodes", 5)))
        eval_start_mode = str(self.evaluation_cfg.get("eval_start_mode", "fixed_last_period"))
        eval_deterministic = bool(self.evaluation_cfg.get("deterministic", True))
        last_eval_training_step: int | None = None

        observations, _infos = self._reset_train_env(episode=0, seed=self.seed)
        validate_observation_privacy(observations)
        self._build_agents(observations)
        obs_arrays = {
            agent_id: self._flatten_obs(agent_id, observations[agent_id], update_rms=True)
            for agent_id in self.env.agents
        }

        training_rows: list[dict] = []
        episode_rows: list[dict] = []
        current_episode_rows: list[dict] = []
        episode = 0
        step_in_episode = 0

        for global_step in range(total_steps):
            epsilon = self._epsilon(global_step)
            actions = {
                agent_id: self._select_action(
                    agent_id,
                    obs_arrays[agent_id],
                    global_step=global_step,
                    total_steps=total_steps,
                    epsilon=epsilon,
                    deterministic=False,
                )
                for agent_id in self.env.agents
            }

            next_observations, rewards, terminations, truncations, infos = self.env.step(actions)
            validate_observation_privacy(next_observations)
            env_done = all(terminations.values()) or all(truncations.values())
            max_step_done = step_in_episode + 1 >= self.max_episode_steps
            done = bool(env_done or max_step_done)
            next_obs_arrays = {
                agent_id: self._flatten_obs(agent_id, next_observations[agent_id], update_rms=True)
                for agent_id in self.env.agents
            }

            global_info = infos["__global__"]
            for agent_id in self.env.agents:
                agent = self.agents[agent_id]
                reward_raw = float(rewards[agent_id])
                reward_stats = self._reward_transform(agent_id, reward_raw)
                agent.replay_buffer.push(
                    obs_arrays[agent_id],
                    int(actions[agent_id]),
                    reward_stats["reward_stored"],
                    next_obs_arrays[agent_id],
                    done,
                )
                update_stats = {
                    "loss": agent.last_loss,
                    "td_error_mean": agent.last_td_error_mean,
                    "td_error_std": agent.last_td_error_std,
                    "q_mean": agent.last_q_mean,
                    "q_max": agent.last_q_max,
                    "q_min": agent.last_q_min,
                    "per_beta": agent.last_beta,
                }
                if global_step >= learning_starts and global_step % train_freq == 0:
                    update_stats = agent.update(global_step=global_step, gradient_steps=gradient_steps)
                if global_step > 0 and global_step % target_update_freq == 0:
                    agent.update_target()

                info = infos[agent_id]
                row = {
                    "training_step": global_step,
                    "episode": episode,
                    "step_in_episode": step_in_episode,
                    "timestamp": global_info.get("timestamp"),
                    "agent_id": agent_id,
                    "agent_type": info.get("agent_type", self.agent_types[agent_id]),
                    "reward": reward_raw,
                    "reward_raw": reward_raw,
                    "reward_scaled": reward_stats["reward_scaled"],
                    "reward_clipped": reward_stats["reward_clipped"],
                    "reward_stored": reward_stats["reward_stored"],
                    "action": int(actions[agent_id]),
                    "epsilon": epsilon,
                    "loss": update_stats["loss"],
                    "td_error_mean": update_stats["td_error_mean"],
                    "td_error_std": update_stats["td_error_std"],
                    "q_mean": update_stats["q_mean"],
                    "q_max": update_stats["q_max"],
                    "q_min": update_stats["q_min"],
                    "per_beta": update_stats["per_beta"],
                    "market_scope_mode": str(global_info.get("market_scope_mode", "")),
                    "use_shanxi_data_for_clearing": bool(global_info.get("use_shanxi_data_for_clearing", False)),
                    "base_demand_mw": float(global_info.get("base_demand_mw", 0.0)),
                    "total_demand_bid_mw": float(global_info.get("total_demand_bid_mw", 0.0)),
                    "clearing_price": float(global_info.get("clearing_price", 0.0)),
                    "price_cap_hit": bool(global_info.get("price_cap_hit", False)),
                    "unserved_energy_mw": float(global_info.get("unserved_energy_mw", 0.0)),
                    "total_bid_supply_mw": float(global_info.get("total_bid_supply_mw", 0.0)),
                    "total_supply_bid_mw": float(global_info.get("total_supply_bid_mw", 0.0)),
                    "total_cleared_mw": float(global_info.get("total_cleared_mw", 0.0)),
                    "adjusted_demand_mw": float(global_info.get("adjusted_demand_mw", 0.0)),
                    "supply_demand_ratio": float(global_info.get("supply_demand_ratio", 0.0)),
                    "clearing_price_source": str(global_info.get("clearing_price_source", "")),
                    "market_carbon_intensity": float(global_info.get("market_carbon_intensity", 0.0)),
                    "market_carbon_intensity_tco2_per_mwh": float(
                        global_info.get("market_carbon_intensity_tco2_per_mwh", 0.0)
                    ),
                }
                if row["agent_type"] == "green_direct_alliance":
                    row.update(self._alliance_log_fields(info))
                else:
                    row.update(self._thermal_log_fields(info))
                training_rows.append(row)
                current_episode_rows.append(row)

            obs_arrays = next_obs_arrays
            step_in_episode += 1

            if (global_step + 1) % log_freq == 0:
                recent = pd.DataFrame(training_rows[-log_freq * len(self.env.agents):])
                print(
                    f"[IndependentDQN] step={global_step + 1}/{total_steps} "
                    f"episode={episode} epsilon={epsilon:.4f} "
                    f"mean_reward={recent['reward'].mean():.4f}"
                )

            if eval_enabled and (global_step + 1) % eval_freq == 0:
                self._append_convergence_diagnostics(training_rows, training_step=global_step + 1, window=eval_freq)
                self.evaluate_policy(
                    eval_episodes=eval_episodes,
                    eval_start_mode=eval_start_mode,
                    deterministic=eval_deterministic,
                    training_step=global_step + 1,
                )
                last_eval_training_step = global_step + 1

            if done:
                episode_rows.append(self._episode_summary(episode, current_episode_rows))
                episode += 1
                step_in_episode = 0
                current_episode_rows = []
                observations, _infos = self._reset_train_env(episode=episode, seed=self.seed + episode)
                validate_observation_privacy(observations)
                obs_arrays = {
                    agent_id: self._flatten_obs(agent_id, observations[agent_id], update_rms=True)
                    for agent_id in self.env.agents
                }

        if current_episode_rows:
            episode_rows.append(self._episode_summary(episode, current_episode_rows))
        if eval_enabled and last_eval_training_step != total_steps:
            self._append_convergence_diagnostics(training_rows, training_step=total_steps, window=eval_freq)
            self.evaluate_policy(
                eval_episodes=eval_episodes,
                eval_start_mode=eval_start_mode,
                deterministic=eval_deterministic,
                training_step=total_steps,
            )

        return self._export_outputs(training_rows, episode_rows)

    def evaluate_policy(
        self,
        *,
        eval_episodes: int,
        eval_start_mode: str,
        deterministic: bool = True,
        training_step: int,
    ) -> None:
        epsilon = 0.0 if deterministic else float(self.algo_cfg.get("epsilon_end", 0.05))
        eval_index = self.eval_index
        self.eval_index += 1

        for eval_episode in range(int(eval_episodes)):
            observations, _infos = self._reset_eval_env(eval_episode=eval_episode, start_mode=eval_start_mode)
            validate_observation_privacy(observations)
            obs_arrays = {
                agent_id: self._flatten_obs(agent_id, observations[agent_id], update_rms=False)
                for agent_id in self.eval_env.agents
            }
            episode_rows: list[dict] = []
            for step_in_episode in range(self.max_episode_steps):
                actions = {
                    agent_id: self._select_action(
                        agent_id,
                        obs_arrays[agent_id],
                        global_step=training_step,
                        total_steps=max(training_step, 1),
                        epsilon=epsilon,
                        deterministic=deterministic,
                    )
                    for agent_id in self.eval_env.agents
                }
                next_observations, rewards, terminations, truncations, infos = self.eval_env.step(actions)
                validate_observation_privacy(next_observations)
                next_obs_arrays = {
                    agent_id: self._flatten_obs(agent_id, next_observations[agent_id], update_rms=False)
                    for agent_id in self.eval_env.agents
                }
                global_info = infos["__global__"]

                for agent_id in self.eval_env.agents:
                    info = infos[agent_id]
                    reward_raw = float(rewards[agent_id])
                    reward_stats = self._reward_transform(agent_id, reward_raw)
                    row = {
                        "eval_index": eval_index,
                        "training_step": int(training_step),
                        "eval_episode": int(eval_episode),
                        "episode": int(eval_episode),
                        "step_in_episode": int(step_in_episode),
                        "timestamp": global_info.get("timestamp"),
                        "agent_id": agent_id,
                        "agent_type": info.get("agent_type", self.agent_types[agent_id]),
                        "reward": reward_raw,
                        "reward_raw": reward_raw,
                        "reward_scaled": reward_stats["reward_scaled"],
                        "reward_clipped": reward_stats["reward_clipped"],
                        "reward_stored": reward_stats["reward_stored"],
                        "action": int(actions[agent_id]),
                        "epsilon": epsilon,
                        "loss": math.nan,
                        "td_error_mean": self.agents[agent_id].last_td_error_mean,
                        "td_error_std": self.agents[agent_id].last_td_error_std,
                        "q_mean": self.agents[agent_id].last_q_mean,
                        "q_max": self.agents[agent_id].last_q_max,
                        "q_min": self.agents[agent_id].last_q_min,
                        "per_beta": self.agents[agent_id].last_beta,
                        "market_scope_mode": str(global_info.get("market_scope_mode", "")),
                        "use_shanxi_data_for_clearing": bool(global_info.get("use_shanxi_data_for_clearing", False)),
                        "base_demand_mw": float(global_info.get("base_demand_mw", 0.0)),
                        "total_demand_bid_mw": float(global_info.get("total_demand_bid_mw", 0.0)),
                        "clearing_price": float(global_info.get("clearing_price", 0.0)),
                        "price_cap_hit": bool(global_info.get("price_cap_hit", False)),
                        "unserved_energy_mw": float(global_info.get("unserved_energy_mw", 0.0)),
                        "total_bid_supply_mw": float(global_info.get("total_bid_supply_mw", 0.0)),
                        "total_supply_bid_mw": float(global_info.get("total_supply_bid_mw", 0.0)),
                        "total_cleared_mw": float(global_info.get("total_cleared_mw", 0.0)),
                        "adjusted_demand_mw": float(global_info.get("adjusted_demand_mw", 0.0)),
                        "supply_demand_ratio": float(global_info.get("supply_demand_ratio", 0.0)),
                        "clearing_price_source": str(global_info.get("clearing_price_source", "")),
                        "market_carbon_intensity": float(global_info.get("market_carbon_intensity", 0.0)),
                        "market_carbon_intensity_tco2_per_mwh": float(
                            global_info.get("market_carbon_intensity_tco2_per_mwh", 0.0)
                        ),
                    }
                    if row["agent_type"] == "green_direct_alliance":
                        row.update(self._alliance_log_fields(info))
                    else:
                        row.update(self._thermal_log_fields(info))
                    self.eval_step_rows.append(row)
                    episode_rows.append(row)

                obs_arrays = next_obs_arrays
                if all(terminations.values()) or all(truncations.values()):
                    break

            summary = self._episode_summary(eval_episode, episode_rows)
            summary["eval_index"] = int(eval_index)
            summary["training_step"] = int(training_step)
            summary["eval_episode"] = int(eval_episode)
            self.eval_episode_rows.append(summary)

        print(
            f"[IndependentDQN][eval] index={eval_index} training_step={training_step} "
            f"episodes={eval_episodes} deterministic={deterministic}"
        )

    def _episode_summary(self, episode: int, rows: list[dict]) -> dict:
        df = pd.DataFrame(rows)
        summary: dict[str, Any] = {
            "episode": int(episode),
            "n_steps": int(df["step_in_episode"].nunique()),
            "system_total_reward": float(df["reward"].sum()),
            "price_cap_hit_rate": float(df.get("price_cap_hit", pd.Series(False, index=df.index)).astype(float).mean()),
            "mean_unserved_energy_mw": float(df.get("unserved_energy_mw", pd.Series(0.0, index=df.index)).mean()),
            "mean_supply_demand_ratio": float(df.get("supply_demand_ratio", pd.Series(0.0, index=df.index)).mean()),
            "mean_clearing_price": float(df["clearing_price"].mean()),
            "max_clearing_price": float(df["clearing_price"].max()),
            "mean_market_carbon_intensity": float(df["market_carbon_intensity_tco2_per_mwh"].mean()),
        }
        for agent_id, group in df.groupby("agent_id"):
            summary[f"total_reward_{agent_id}"] = float(group["reward"].sum())
            summary[f"mean_reward_{agent_id}"] = float(group["reward"].mean())
            counts = group["action"].value_counts(normalize=True)
            summary[f"action_entropy_{agent_id}"] = float(-(counts * np.log(counts + 1e-12)).sum())
        return summary

    def _agent_kpis(self, training_df: pd.DataFrame, episode_df: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict] = []
        for agent_id, group in training_df.groupby("agent_id"):
            agent_type = str(group["agent_type"].iloc[0])
            episode_total_col = f"total_reward_{agent_id}"
            reward_by_ep = episode_df[episode_total_col] if episode_total_col in episode_df.columns else pd.Series(dtype=float)
            counts = group["action"].value_counts(normalize=True)
            row = {
                "agent_id": agent_id,
                "agent_type": agent_type,
                "total_reward": float(group["reward"].sum()),
                "mean_episode_reward": float(reward_by_ep.mean()) if not reward_by_ep.empty else 0.0,
                "reward_std": float(reward_by_ep.std(ddof=0)) if len(reward_by_ep) else 0.0,
                "action_entropy": float(-(counts * np.log(counts + 1e-12)).sum()),
                "final_epsilon": float(group["epsilon"].iloc[-1]),
            }
            if agent_type == "green_direct_alliance":
                total_re_generation_mwh = float(
                    group.get("re_generation_mwh", pd.Series(0.0, index=group.index)).sum()
                )
                total_self_consumed_green_mwh = float(
                    group.get("self_consumed_green_mwh", pd.Series(0.0, index=group.index)).sum()
                )
                total_green_electricity_consumed_mwh = float(
                    group.get("green_electricity_consumed_mwh", pd.Series(0.0, index=group.index)).sum()
                )
                total_enterprise_electricity_mwh = float(
                    group.get("enterprise_total_electricity_mwh", pd.Series(0.0, index=group.index)).sum()
                )
                total_spot_sell_mwh = float(
                    group.get("cleared_spot_mw", pd.Series(0.0, index=group.index)).sum() * self.env.dt_hours
                )
                aggregate_self_consumption_ratio = (
                    total_self_consumed_green_mwh / max(total_re_generation_mwh, 1e-9)
                )
                aggregate_green_power_share = (
                    total_green_electricity_consumed_mwh / max(total_enterprise_electricity_mwh, 1e-9)
                )
                aggregate_grid_export_ratio = total_spot_sell_mwh / max(total_re_generation_mwh, 1e-9)
                self_consumption_min = float(
                    group.get("self_consumption_ratio_min", pd.Series(0.60, index=group.index)).max()
                )
                green_power_share_min = float(
                    group.get("green_power_share_min", pd.Series(0.30, index=group.index)).max()
                )
                grid_export_ratio_max = float(
                    group.get("grid_export_ratio_max", pd.Series(0.20, index=group.index)).min()
                )
                row.update(
                    {
                        "total_export_net_profit": float(group.get("export_net_profit", pd.Series(0.0, index=group.index)).sum()),
                        "total_cbam_cost_saving": float(
                            group.get("cbam_cost_saving_vs_baseline", pd.Series(0.0, index=group.index)).sum()
                        ),
                        "mean_green_power_share": float(group.get("green_power_share", pd.Series(0.0, index=group.index)).mean()),
                        "total_re_generation_mwh": total_re_generation_mwh,
                        "total_self_consumed_green_mwh": total_self_consumed_green_mwh,
                        "aggregate_self_consumption_ratio": float(aggregate_self_consumption_ratio),
                        "total_green_electricity_consumed_mwh": total_green_electricity_consumed_mwh,
                        "total_enterprise_electricity_mwh": total_enterprise_electricity_mwh,
                        "aggregate_green_power_share": float(aggregate_green_power_share),
                        "aggregate_grid_export_ratio": float(aggregate_grid_export_ratio),
                        "aggregate_policy_constraints_satisfied": bool(
                            aggregate_self_consumption_ratio >= self_consumption_min - 1e-9
                            and aggregate_green_power_share >= green_power_share_min - 1e-9
                            and aggregate_grid_export_ratio <= grid_export_ratio_max + 1e-9
                        ),
                        "total_direct_supply_mwh": float(group.get("direct_supply_mw", pd.Series(0.0, index=group.index)).sum() * self.env.dt_hours),
                        "total_spot_sell_mwh": total_spot_sell_mwh,
                        "total_market_purchase_mwh": float(
                            group.get("cleared_market_purchase_mw", pd.Series(0.0, index=group.index)).sum() * self.env.dt_hours
                        ),
                        "total_curtailment_mwh": float(group.get("curtailment_mw", pd.Series(0.0, index=group.index)).sum() * self.env.dt_hours),
                        "mean_self_consumption_ratio": float(
                            group.get("self_consumption_ratio", pd.Series(0.0, index=group.index)).mean()
                        ),
                        "mean_policy_green_power_share": float(
                            group.get("policy_green_power_share", pd.Series(0.0, index=group.index)).mean()
                        ),
                        "mean_grid_export_ratio": float(
                            group.get("grid_export_ratio", pd.Series(0.0, index=group.index)).mean()
                        ),
                        "total_policy_constraint_penalty": float(
                            group.get("policy_constraint_penalty", pd.Series(0.0, index=group.index)).sum()
                        ),
                        "policy_constraint_satisfaction_rate": float(
                            group.get("policy_constraints_satisfied", pd.Series(True, index=group.index)).astype(float).mean()
                        ),
                    }
                )
            else:
                row.update(
                    {
                        "total_profit": float(group.get("thermal_profit", pd.Series(0.0, index=group.index)).sum()),
                        "total_generation_mwh": float(group.get("cleared_mw", pd.Series(0.0, index=group.index)).sum() * self.env.dt_hours),
                        "total_carbon_cost": float(group.get("carbon_cost", pd.Series(0.0, index=group.index)).sum()),
                        "total_emission_tco2": float(group.get("carbon_emission_tco2", pd.Series(0.0, index=group.index)).sum()),
                        "mean_bid_price": float(group.get("bid_price", pd.Series(0.0, index=group.index)).mean()),
                    }
                )
            rows.append(row)
        return pd.DataFrame(rows)

    def _append_convergence_diagnostics(self, training_rows: list[dict], *, training_step: int, window: int) -> None:
        if not training_rows:
            return
        df = pd.DataFrame(training_rows)
        recent = df.loc[df["training_step"] >= max(0, int(training_step) - int(window))].copy()
        if recent.empty:
            return
        market = recent.drop_duplicates("training_step")
        base = {
            "training_step": int(training_step),
            "window": int(window),
            "clearing_price_mean": float(pd.to_numeric(market.get("clearing_price", 0.0), errors="coerce").mean()),
            "clearing_price_std": float(pd.to_numeric(market.get("clearing_price", 0.0), errors="coerce").std(ddof=0)),
            "price_cap_hit_rate": float(pd.to_numeric(market.get("price_cap_hit", 0.0), errors="coerce").fillna(0.0).mean()),
        }
        for agent_id, group in recent.groupby("agent_id"):
            row = dict(base)
            row["agent_id"] = agent_id
            row["agent_type"] = str(group["agent_type"].iloc[0])
            for col in ["loss", "td_error_mean", "q_mean", "q_max", "q_min", "reward_scaled", "reward_stored"]:
                values = pd.to_numeric(group.get(col, pd.Series(dtype=float)), errors="coerce")
                row[f"{col}_mean"] = float(values.mean()) if values.notna().any() else math.nan
                row[f"{col}_std"] = float(values.std(ddof=0)) if values.notna().any() else math.nan
            if row["agent_type"] == "green_direct_alliance":
                for col in [
                    "spot_revenue",
                    "market_purchase_cost",
                    "actual_cbam_cost",
                    "curtailment_cost",
                    "storage_cost",
                    "policy_constraint_penalty",
                    "export_net_profit",
                    "curtailment_flag",
                    "policy_violation_flag",
                    "cbam_cost_normalized",
                ]:
                    values = pd.to_numeric(group.get(col, pd.Series(dtype=float)), errors="coerce")
                    row[f"{col}_mean"] = float(values.mean()) if values.notna().any() else math.nan
            self.diagnostic_rows.append(row)

    def _hyperparameter_checklist(self) -> pd.DataFrame:
        current_lr = float(self.algo_cfg.get("learning_rate", 1e-4))
        rows = [
            {
                "parameter": "learning_rate_thermal",
                "current_value": float(self.algo_cfg.get("thermal_learning_rate", current_lr)),
                "recommended_value": 1e-4,
                "note": "thermal agents use lower reward variance after scaling",
            },
            {
                "parameter": "learning_rate_alliance",
                "current_value": float(self.algo_cfg.get("alliance_learning_rate", current_lr)),
                "recommended_value": 5e-5,
                "note": "alliance rewards have larger component variance",
            },
            {
                "parameter": "batch_size",
                "current_value": int(self.algo_cfg.get("batch_size", 256)),
                "recommended_value": 256,
                "note": "",
            },
            {
                "parameter": "target_update_freq",
                "current_value": int(self.algo_cfg.get("target_update_freq", 1000)),
                "recommended_value": 500,
                "note": "if Q targets lag too much, reduce toward 500",
            },
            {
                "parameter": "replay_buffer_size",
                "current_value": int(self.algo_cfg.get("buffer_size", 100000)),
                "recommended_value": 100000,
                "note": "should cover enough market clearing scenarios",
            },
            {
                "parameter": "train_freq",
                "current_value": int(self.algo_cfg.get("train_freq", 4)),
                "recommended_value": 4,
                "note": "",
            },
        ]
        return pd.DataFrame(rows)

    def _export_outputs(self, training_rows: list[dict], episode_rows: list[dict]) -> dict[str, str]:
        training_df = pd.DataFrame(training_rows)
        episode_df = pd.DataFrame(episode_rows)
        eval_step_df = pd.DataFrame(self.eval_step_rows)
        eval_episode_df = pd.DataFrame(self.eval_episode_rows)
        self._export_plots(training_df, episode_df)
        if not eval_step_df.empty and not eval_episode_df.empty:
            self._export_eval_plots(eval_step_df, eval_episode_df)
        outputs = {name.removesuffix(".png"): str(self.output_dir / name) for name in sorted(MINIMAL_REWARD_PNGS)}
        print("Final kept reward figures:")
        for path in outputs.values():
            print(f"  {path}")
        return outputs

    def _internal_dispatch_diagnostics(self, training_df: pd.DataFrame) -> pd.DataFrame:
        alliance_df = training_df.loc[training_df.get("agent_type") == "green_direct_alliance"].copy()
        if alliance_df.empty:
            return pd.DataFrame()

        rows: list[dict] = []
        for agent_id, group in alliance_df.groupby("agent_id"):
            self_use = pd.to_numeric(group.get("self_use_ratio", 0.0), errors="coerce").fillna(0.0)
            green_share = pd.to_numeric(group.get("green_power_share", 0.0), errors="coerce").fillna(0.0)
            export_ratio = pd.to_numeric(group.get("export_ratio", group.get("grid_export_ratio", 0.0)), errors="coerce").fillna(0.0)
            self_use_min = pd.to_numeric(group.get("self_consumption_ratio_min", 0.60), errors="coerce").fillna(0.60)
            green_min = pd.to_numeric(group.get("green_power_share_min", 0.30), errors="coerce").fillna(0.30)
            export_max = pd.to_numeric(group.get("grid_export_ratio_max", 0.20), errors="coerce").fillna(0.20)
            rows.append(
                {
                    "agent_id": agent_id,
                    "mean_self_use_ratio": float(self_use.mean()),
                    "mean_green_power_share": float(green_share.mean()),
                    "mean_export_ratio": float(export_ratio.mean()),
                    "self_use_satisfaction_rate": float((self_use >= self_use_min - 1e-9).mean()),
                    "green_share_satisfaction_rate": float((green_share >= green_min - 1e-9).mean()),
                    "export_ratio_satisfaction_rate": float((export_ratio <= export_max + 1e-9).mean()),
                    "total_policy_violation_penalty": float(
                        pd.to_numeric(group.get("policy_violation_penalty", 0.0), errors="coerce").fillna(0.0).sum()
                    ),
                    "total_market_purchase_mwh": float(
                        pd.to_numeric(group.get("day_ahead_purchase_mw", 0.0), errors="coerce").fillna(0.0).sum()
                        * self.env.dt_hours
                    ),
                    "total_emergency_purchase_mwh": float(
                        pd.to_numeric(group.get("emergency_purchase_mw", 0.0), errors="coerce").fillna(0.0).sum()
                        * self.env.dt_hours
                    ),
                    "total_spot_sell_mwh": float(
                        pd.to_numeric(group.get("cleared_spot_mw", 0.0), errors="coerce").fillna(0.0).sum()
                        * self.env.dt_hours
                    ),
                    "total_curtailment_mwh": float(
                        pd.to_numeric(group.get("curtailment_mw", 0.0), errors="coerce").fillna(0.0).sum()
                        * self.env.dt_hours
                    ),
                    "total_cbam_cost": float(
                        pd.to_numeric(group.get("actual_cbam_cost", 0.0), errors="coerce").fillna(0.0).sum()
                    ),
                    "total_export_net_profit": float(
                        pd.to_numeric(group.get("raw_export_net_profit", group.get("export_net_profit", 0.0)), errors="coerce")
                        .fillna(0.0)
                        .sum()
                    ),
                    "total_incremental_export_net_profit": float(
                        pd.to_numeric(group.get("incremental_export_net_profit", 0.0), errors="coerce").fillna(0.0).sum()
                    ),
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def _corr(group: pd.DataFrame, x: str, y: str) -> float:
        if x not in group or y not in group:
            return float("nan")
        xs = pd.to_numeric(group[x], errors="coerce")
        ys = pd.to_numeric(group[y], errors="coerce")
        valid = xs.notna() & ys.notna()
        if valid.sum() < 2 or xs[valid].nunique() <= 1 or ys[valid].nunique() <= 1:
            return float("nan")
        return float(xs[valid].corr(ys[valid]))

    def _action_reward_causality_report(self, training_df: pd.DataFrame) -> pd.DataFrame:
        alliance_df = training_df.loc[training_df.get("agent_type") == "green_direct_alliance"].copy()
        if alliance_df.empty:
            return pd.DataFrame()
        rows: list[dict] = []
        for agent_id, group in alliance_df.groupby("agent_id"):
            rows.append(
                {
                    "agent_id": agent_id,
                    "corr_sell_price_cleared_spot_mw": self._corr(group, "sell_price_yuan_mwh", "cleared_spot_mw"),
                    "corr_sell_quantity_cleared_spot_mw": self._corr(group, "sell_quantity_mw", "cleared_spot_mw"),
                    "corr_buy_price_cleared_purchase_mw": self._corr(group, "buy_price_yuan_mwh", "cleared_purchase_mw"),
                    "corr_buy_quantity_total_grid_purchase_mw": self._corr(
                        group, "buy_quantity_mw", "total_grid_purchase_mw"
                    ),
                    "corr_incremental_export_net_profit_sell_price": self._corr(
                        group, "incremental_export_net_profit", "sell_price_yuan_mwh"
                    ),
                    "corr_incremental_export_net_profit_sell_quantity": self._corr(
                        group, "incremental_export_net_profit", "sell_quantity_mw"
                    ),
                    "corr_incremental_export_net_profit_buy_price": self._corr(
                        group, "incremental_export_net_profit", "buy_price_yuan_mwh"
                    ),
                    "corr_incremental_export_net_profit_buy_quantity": self._corr(
                        group, "incremental_export_net_profit", "buy_quantity_mw"
                    ),
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def _thermal_bid_price_distribution(training_df: pd.DataFrame) -> pd.DataFrame:
        if "agent_type" not in training_df.columns:
            return pd.DataFrame()
        thermal_df = training_df.loc[training_df["agent_type"] == "thermal"].copy()
        if thermal_df.empty or "bid_price" not in thermal_df:
            return pd.DataFrame()
        rows: list[dict] = []
        for agent_id, group in thermal_df.groupby("agent_id"):
            prices = pd.to_numeric(group["bid_price"], errors="coerce").dropna()
            if prices.empty:
                continue
            rows.append(
                {
                    "agent_id": agent_id,
                    "count": int(prices.count()),
                    "mean": float(prices.mean()),
                    "std": float(prices.std(ddof=0)),
                    "min": float(prices.min()),
                    "p05": float(prices.quantile(0.05)),
                    "p25": float(prices.quantile(0.25)),
                    "p50": float(prices.quantile(0.50)),
                    "p75": float(prices.quantile(0.75)),
                    "p95": float(prices.quantile(0.95)),
                    "max": float(prices.max()),
                }
            )
        return pd.DataFrame(rows)

    def _export_plots(self, training_df: pd.DataFrame, episode_df: pd.DataFrame) -> None:
        smoothing_window = int(self.log_cfg.get("smoothing_window", 500))
        reward_scale = float(self.log_cfg.get("reward_scale", 1000.0))
        reward_label = str(self.log_cfg.get("reward_unit_label", "Reward (10^3 yuan)"))

        plot_agent_reward_curves(
            training_df,
            output_path=self.output_dir / "reward_curve_all_agents.png",
            smoothing_window=smoothing_window,
            reward_scale=reward_scale,
            ylabel=reward_label,
            title="Independent DQN Reward Curves: All Agents",
            show_raw=False,
            show_band=False,
        )
        plot_agent_reward_curves(
            training_df.loc[training_df["agent_type"] == "thermal"],
            output_path=self.output_dir / "reward_curve_thermal_agents.png",
            smoothing_window=smoothing_window,
            reward_scale=reward_scale,
            ylabel=reward_label,
            title="Independent DQN Reward Curves: Thermal Agents",
            show_raw=False,
            show_band=False,
        )
        plot_agent_reward_curves(
            training_df.loc[training_df["agent_type"] == "green_direct_alliance"],
            output_path=self.output_dir / "reward_curve_alliance_agents.png",
            smoothing_window=smoothing_window,
            reward_scale=reward_scale,
            ylabel=reward_label,
            title="Independent DQN Reward Curves: Green Direct Alliances",
            show_raw=False,
            show_band=False,
        )

    def _export_eval_plots(self, eval_step_df: pd.DataFrame, eval_episode_df: pd.DataFrame) -> None:
        self._plot_eval_agent_rewards(
            eval_episode_df,
            output_path=self.output_dir / "eval_reward_curve_all_agents.png",
            title="Deterministic Evaluation Reward: All Agents",
        )
        self._plot_eval_agent_rewards(
            eval_episode_df,
            output_path=self.output_dir / "eval_reward_curve_thermal_agents.png",
            title="Deterministic Evaluation Reward: Thermal Agents",
            agent_type="thermal",
        )
        self._plot_eval_agent_rewards(
            eval_episode_df,
            output_path=self.output_dir / "eval_reward_curve_alliance_agents.png",
            title="Deterministic Evaluation Reward: Green Direct Alliances",
            agent_type="green_direct_alliance",
        )

    def _plot_eval_agent_rewards(
        self,
        eval_episode_df: pd.DataFrame,
        *,
        output_path: Path,
        title: str,
        agent_type: str | None = None,
    ) -> None:
        if eval_episode_df.empty:
            return
        fig, ax = plt.subplots(figsize=(9.2, 5.4))
        for agent_id in self.env.agents:
            if agent_type is not None and self.agent_types[agent_id] != agent_type:
                continue
            col = f"total_reward_{agent_id}"
            if col not in eval_episode_df.columns:
                continue
            series = eval_episode_df.groupby("training_step", as_index=False)[col].mean()
            ax.plot(series["training_step"], series[col], linewidth=1.6, marker="o", markersize=3, label=agent_id)
        ax.set_title(title)
        ax.set_xlabel("Training Step")
        ax.set_ylabel("Mean Deterministic Eval Episode Reward")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8, ncol=2 if len(self.env.agents) > 6 else 1)
        fig.tight_layout()
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def _plot_episode_rewards(self, episode_df: pd.DataFrame, output_path: Path) -> None:
        fig, ax = plt.subplots(figsize=(9.2, 5.4))
        for agent_id in self.env.agents:
            col = f"total_reward_{agent_id}"
            if col in episode_df.columns:
                ax.plot(episode_df["episode"], episode_df[col], linewidth=1.5, label=agent_id)
        ax.set_title("Episode Total Reward by Agent")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Episode Total Reward")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8, ncol=2 if len(self.env.agents) > 6 else 1)
        fig.tight_layout()
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    @staticmethod
    def _plot_simple_series(
        df: pd.DataFrame,
        *,
        x: str,
        y: str,
        output_path: Path,
        title: str,
        xlabel: str,
        ylabel: str,
    ) -> None:
        if df.empty or x not in df.columns or y not in df.columns:
            return
        fig, ax = plt.subplots(figsize=(9.2, 4.8))
        ax.plot(df[x], df[y], linewidth=1.2)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_path, dpi=180)
        plt.close(fig)


def _apply_smoke_overrides(config: dict[str, Any]) -> dict[str, Any]:
    config = dict(config)
    config["env"] = dict(config.get("env", {}))
    config["algo"] = dict(config.get("algo", {}))
    config["logging"] = dict(config.get("logging", {}))
    config["evaluation"] = dict(config.get("evaluation", {}))
    config["env"]["max_episode_steps"] = min(int(config["env"].get("max_episode_steps", 1344)), 96)
    config["algo"]["total_steps"] = 300
    config["algo"]["learning_starts"] = 50
    config["algo"]["batch_size"] = min(int(config["algo"].get("batch_size", 256)), 128)
    config["logging"]["log_freq"] = 100
    config["logging"]["smoothing_window"] = 50
    config["evaluation"]["enabled"] = True
    config["evaluation"]["eval_freq"] = 150
    config["evaluation"]["eval_episodes"] = 1
    config["evaluation"]["deterministic"] = True
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent DQN trainer for heterogeneous carbon-electricity agents.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--smoke_train", action="store_true")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    if args.smoke_train:
        config = _apply_smoke_overrides(config)
    trainer = IndependentDQNTrainer(config)
    outputs = trainer.train()
    print("Independent DQN outputs:")
    for key, value in outputs.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
