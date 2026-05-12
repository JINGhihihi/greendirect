from __future__ import annotations

import argparse
import math
import random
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

from shell.algorithms.independent_dqn_carbon_electricity import (
    IndependentDQNTrainer,
    RunningMeanStd,
    load_yaml_config,
)
from shell.envs.multi_agent_carbon_electricity_env import MultiAgentCarbonElectricityEnv, validate_observation_privacy
from shell.metrics.multi_agent_reward_plotter import plot_agent_reward_curves


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "shell" / "configs" / "independent_ddpg_carbon_electricity.yaml"
DDPG_REWARD_PNGS = {
    "reward_curve_all_agents.png",
    "reward_curve_thermal_agents.png",
    "reward_curve_alliance_agents.png",
}


class ContinuousReplayBuffer:
    def __init__(self, obs_dim: int, action_dim: int, capacity: int, seed: int | None = None) -> None:
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, int(obs_dim)), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, int(obs_dim)), dtype=np.float32)
        self.actions = np.zeros((self.capacity, int(action_dim)), dtype=np.float32)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def push(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        idx = self.ptr
        self.obs[idx] = np.asarray(obs, dtype=np.float32)
        self.actions[idx] = np.asarray(action, dtype=np.float32)
        self.rewards[idx] = float(reward)
        self.next_obs[idx] = np.asarray(next_obs, dtype=np.float32)
        self.dones[idx] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        if self.size < int(batch_size):
            raise ValueError("Not enough samples in replay buffer.")
        idx = self.rng.integers(0, self.size, size=int(batch_size))
        return (
            torch.as_tensor(self.obs[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.actions[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.rewards[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.next_obs[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.dones[idx], dtype=torch.float32, device=device),
        )


class ActorNetwork(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: list[int] | tuple[int, ...]) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(int(obs_dim))
        layers: list[nn.Module] = []
        last_dim = int(obs_dim)
        for hidden in hidden_sizes:
            layers.append(nn.Linear(last_dim, int(hidden)))
            layers.append(nn.ReLU())
            last_dim = int(hidden)
        layers.append(nn.Linear(last_dim, int(action_dim)))
        layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(self.input_norm(obs))


class CriticNetwork(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: list[int] | tuple[int, ...]) -> None:
        super().__init__()
        input_dim = int(obs_dim) + int(action_dim)
        self.input_norm = nn.LayerNorm(input_dim)
        layers: list[nn.Module] = []
        last_dim = input_dim
        for hidden in hidden_sizes:
            layers.append(nn.Linear(last_dim, int(hidden)))
            layers.append(nn.ReLU())
            last_dim = int(hidden)
        layers.append(nn.Linear(last_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(self.input_norm(torch.cat([obs, action], dim=1))).squeeze(1)


class DDPGAgent:
    def __init__(
        self,
        *,
        agent_id: str,
        obs_dim: int,
        action_dim: int,
        actor_lr: float,
        critic_lr: float,
        gamma: float,
        tau: float,
        batch_size: int,
        buffer_size: int,
        hidden_sizes: list[int],
        grad_clip_norm: float,
        seed: int | None,
        device: torch.device,
    ) -> None:
        self.agent_id = agent_id
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.batch_size = int(batch_size)
        self.grad_clip_norm = float(grad_clip_norm)
        self.device = device
        self.actor = ActorNetwork(obs_dim, action_dim, hidden_sizes).to(device)
        self.critic = CriticNetwork(obs_dim, action_dim, hidden_sizes).to(device)
        self.target_actor = ActorNetwork(obs_dim, action_dim, hidden_sizes).to(device)
        self.target_critic = CriticNetwork(obs_dim, action_dim, hidden_sizes).to(device)
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=float(actor_lr))
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=float(critic_lr))
        self.replay_buffer = ContinuousReplayBuffer(obs_dim, action_dim, int(buffer_size), seed=seed)
        self.rng = np.random.default_rng(seed)
        self.last_actor_loss = math.nan
        self.last_critic_loss = math.nan
        self.last_q_mean = math.nan
        self.last_q_max = math.nan
        self.last_q_min = math.nan
        self.last_target_q_mean = math.nan
        self.last_action_abs_mean = math.nan

    def act(self, obs: np.ndarray, *, noise_sigma: float = 0.0, deterministic: bool = False) -> np.ndarray:
        self.actor.eval()
        with torch.no_grad():
            obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=self.device)
            action = self.actor(obs_t).squeeze(0).detach().cpu().numpy()
        self.actor.train()
        if not deterministic and float(noise_sigma) > 0.0:
            action = action + self.rng.normal(0.0, float(noise_sigma), size=self.action_dim)
        action = np.clip(action, -1.0, 1.0).astype(np.float32)
        self.last_action_abs_mean = float(np.mean(np.abs(action)))
        return action

    def update(self, *, gradient_steps: int = 1) -> dict[str, float]:
        if self.replay_buffer.size < self.batch_size:
            return self._last_update_stats()

        actor_losses: list[float] = []
        critic_losses: list[float] = []
        q_means: list[float] = []
        q_maxes: list[float] = []
        q_mins: list[float] = []
        target_q_means: list[float] = []
        for _ in range(int(gradient_steps)):
            obs, actions, rewards, next_obs, dones = self.replay_buffer.sample(self.batch_size, self.device)
            with torch.no_grad():
                next_actions = self.target_actor(next_obs)
                next_q = self.target_critic(next_obs, next_actions)
                target_q = rewards + self.gamma * (1.0 - dones) * next_q

            current_q = self.critic(obs, actions)
            critic_loss = F.mse_loss(current_q, target_q)
            self.critic_optimizer.zero_grad(set_to_none=True)
            critic_loss.backward()
            if self.grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip_norm)
            self.critic_optimizer.step()

            actor_actions = self.actor(obs)
            actor_loss = -self.critic(obs, actor_actions).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            if self.grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip_norm)
            self.actor_optimizer.step()

            self._soft_update(self.actor, self.target_actor)
            self._soft_update(self.critic, self.target_critic)

            q_np = current_q.detach().cpu().numpy()
            actor_losses.append(float(actor_loss.item()))
            critic_losses.append(float(critic_loss.item()))
            q_means.append(float(np.mean(q_np)))
            q_maxes.append(float(np.max(q_np)))
            q_mins.append(float(np.min(q_np)))
            target_q_means.append(float(target_q.detach().mean().item()))

        self.last_actor_loss = float(np.mean(actor_losses))
        self.last_critic_loss = float(np.mean(critic_losses))
        self.last_q_mean = float(np.mean(q_means))
        self.last_q_max = float(np.mean(q_maxes))
        self.last_q_min = float(np.mean(q_mins))
        self.last_target_q_mean = float(np.mean(target_q_means))
        return self._last_update_stats()

    def _last_update_stats(self) -> dict[str, float]:
        return {
            "actor_loss": self.last_actor_loss,
            "critic_loss": self.last_critic_loss,
            "loss": self.last_critic_loss,
            "q_mean": self.last_q_mean,
            "q_max": self.last_q_max,
            "q_min": self.last_q_min,
            "target_q_mean": self.last_target_q_mean,
            "action_abs_mean": self.last_action_abs_mean,
        }

    def _soft_update(self, source: nn.Module, target: nn.Module) -> None:
        for source_param, target_param in zip(source.parameters(), target.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - self.tau) + source_param.data * self.tau)

    def save(self, path: str | Path, *, schema: list[str]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "agent_id": self.agent_id,
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
                "schema": schema,
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "target_actor": self.target_actor.state_dict(),
                "target_critic": self.target_critic.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
            },
            path,
        )


class IndependentDDPGTrainer(IndependentDQNTrainer):
    """Independent multi-agent DDPG trainer for continuous carbon-electricity bidding."""

    def _clean_output_dir(self) -> list[str]:
        for path in self.output_dir.iterdir():
            if not path.is_file():
                continue
            is_extra_png = path.suffix.lower() == ".png" and path.name not in DDPG_REWARD_PNGS
            is_document = path.suffix.lower() in {".csv", ".json", ".yaml", ".yml", ".md"}
            if is_extra_png or is_document:
                path.unlink()
        return []

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        for key in list(self.capacity_scaling_summary):
            if key.startswith("use_") and key.endswith(("_da_cleared_quantity", "_da_price")):
                self.capacity_scaling_summary.pop(key, None)
        self.agents: dict[str, DDPGAgent] = {}
        self.obs_rms: dict[str, RunningMeanStd] = {}

    def _action_dim(self, agent_id: str) -> int:
        if agent_id.startswith("thermal_"):
            return int(self.env.thermal_action_space.action_dim)
        return int(self.env.alliance_action_space.action_dim)

    def _build_agents(self, observations: dict[str, dict[str, float]]) -> None:
        hidden_sizes = [int(x) for x in self.algo_cfg.get("hidden_sizes", [256, 256])]
        for idx, agent_id in enumerate(self.env.agents):
            obs_arr = self._flatten_obs(agent_id, observations[agent_id], update_rms=True)
            if agent_id.startswith("alliance_"):
                actor_lr = float(self.algo_cfg.get("alliance_actor_learning_rate", self.algo_cfg.get("actor_learning_rate", 5e-5)))
                critic_lr = float(self.algo_cfg.get("alliance_critic_learning_rate", self.algo_cfg.get("critic_learning_rate", 1e-4)))
            else:
                actor_lr = float(self.algo_cfg.get("thermal_actor_learning_rate", self.algo_cfg.get("actor_learning_rate", 1e-4)))
                critic_lr = float(self.algo_cfg.get("thermal_critic_learning_rate", self.algo_cfg.get("critic_learning_rate", 1e-4)))
            self.agents[agent_id] = DDPGAgent(
                agent_id=agent_id,
                obs_dim=len(obs_arr),
                action_dim=self._action_dim(agent_id),
                actor_lr=actor_lr,
                critic_lr=critic_lr,
                gamma=float(self.algo_cfg.get("gamma", 0.99)),
                tau=float(self.algo_cfg.get("tau", 0.005)),
                batch_size=int(self.algo_cfg.get("batch_size", 256)),
                buffer_size=int(self.algo_cfg.get("buffer_size", 100000)),
                hidden_sizes=hidden_sizes,
                grad_clip_norm=float(self.algo_cfg.get("grad_clip_norm", 10.0)),
                seed=self.seed + idx + 101,
                device=self.device,
            )

    def _noise_sigma(self, agent_id: str, global_step: int, total_steps: int) -> float:
        exploration_cfg = dict(self.config.get("exploration", {}))
        prefix = "alliance" if agent_id.startswith("alliance_") else "thermal"
        start = float(
            exploration_cfg.get(
                f"{prefix}_noise_sigma_start",
                self.algo_cfg.get("noise_sigma_start", 0.25),
            )
        )
        end = float(
            exploration_cfg.get(
                f"{prefix}_noise_sigma_end",
                self.algo_cfg.get("noise_sigma_end", 0.05),
            )
        )
        decay_steps = max(1, int(exploration_cfg.get("noise_decay_steps", self.algo_cfg.get("noise_decay_steps", total_steps))))
        frac = min(1.0, max(0.0, float(global_step) / float(decay_steps)))
        return float(start + frac * (end - start))

    def _select_action(
        self,
        agent_id: str,
        obs: np.ndarray,
        *,
        global_step: int,
        total_steps: int,
        deterministic: bool = False,
    ) -> np.ndarray:
        sigma = 0.0 if deterministic else self._noise_sigma(agent_id, global_step, total_steps)
        return self.agents[agent_id].act(obs, noise_sigma=sigma, deterministic=deterministic)

    @staticmethod
    def _continuous_action_log(action: np.ndarray) -> dict[str, float]:
        values = np.asarray(action, dtype=float).reshape(-1)
        row = {
            "action": -1,
            "action_dim": int(values.size),
            "action_l2": float(np.linalg.norm(values)),
            "action_abs_mean": float(np.mean(np.abs(values))) if values.size else 0.0,
        }
        for idx, value in enumerate(values):
            row[f"action_norm_{idx}"] = float(value)
        return row

    def train(self) -> dict[str, str]:
        total_steps = int(self.algo_cfg.get("total_steps", 200000))
        learning_starts = int(self.algo_cfg.get("learning_starts", 2000))
        train_freq = max(1, int(self.algo_cfg.get("train_freq", 1)))
        gradient_steps = max(1, int(self.algo_cfg.get("gradient_steps", 1)))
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
            actions = {
                agent_id: self._select_action(
                    agent_id,
                    obs_arrays[agent_id],
                    global_step=global_step,
                    total_steps=total_steps,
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
                    actions[agent_id],
                    reward_stats["reward_stored"],
                    next_obs_arrays[agent_id],
                    done,
                )
                update_stats = agent._last_update_stats()
                if global_step >= learning_starts and global_step % train_freq == 0:
                    update_stats = agent.update(gradient_steps=gradient_steps)

                info = infos[agent_id]
                noise_sigma = self._noise_sigma(agent_id, global_step, total_steps)
                row = {
                    "training_step": global_step,
                    "episode": episode,
                    "step_in_episode": step_in_episode,
                    "timestamp": global_info.get("timestamp"),
                    "agent_id": agent_id,
                    "agent_type": info.get("agent_type", self.agent_types[agent_id]),
                    "action_mode": "continuous",
                    "noise_sigma": noise_sigma,
                    "reward": reward_raw,
                    "reward_raw": reward_raw,
                    "reward_scaled": reward_stats["reward_scaled"],
                    "reward_clipped": reward_stats["reward_clipped"],
                    "reward_stored": reward_stats["reward_stored"],
                    "actor_loss": update_stats["actor_loss"],
                    "critic_loss": update_stats["critic_loss"],
                    "loss": update_stats["loss"],
                    "q_mean": update_stats["q_mean"],
                    "q_max": update_stats["q_max"],
                    "q_min": update_stats["q_min"],
                    "target_q_mean": update_stats["target_q_mean"],
                    "market_scope_mode": str(global_info.get("market_scope_mode", "")),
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
                row.update(self._continuous_action_log(actions[agent_id]))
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
                    f"[IndependentDDPG] step={global_step + 1}/{total_steps} "
                    f"episode={episode} mean_reward={recent['reward'].mean():.4f} "
                    f"mean_noise={recent['noise_sigma'].mean():.4f}"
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
                        "action_mode": "continuous",
                        "noise_sigma": 0.0 if deterministic else self._noise_sigma(agent_id, training_step, max(training_step, 1)),
                        "reward": reward_raw,
                        "reward_raw": reward_raw,
                        "reward_scaled": reward_stats["reward_scaled"],
                        "reward_clipped": reward_stats["reward_clipped"],
                        "reward_stored": reward_stats["reward_stored"],
                        "actor_loss": self.agents[agent_id].last_actor_loss,
                        "critic_loss": self.agents[agent_id].last_critic_loss,
                        "loss": self.agents[agent_id].last_critic_loss,
                        "q_mean": self.agents[agent_id].last_q_mean,
                        "q_max": self.agents[agent_id].last_q_max,
                        "q_min": self.agents[agent_id].last_q_min,
                        "target_q_mean": self.agents[agent_id].last_target_q_mean,
                        "market_scope_mode": str(global_info.get("market_scope_mode", "")),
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
                    row.update(self._continuous_action_log(actions[agent_id]))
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
            f"[IndependentDDPG][eval] index={eval_index} training_step={training_step} "
            f"episodes={eval_episodes} deterministic={deterministic}"
        )

    def _episode_summary(self, episode: int, rows: list[dict]) -> dict:
        df = pd.DataFrame(rows)
        summary: dict[str, Any] = {
            "episode": int(episode),
            "n_steps": int(df["step_in_episode"].nunique()) if "step_in_episode" in df else 0,
            "system_total_reward": float(df["reward"].sum()) if "reward" in df else 0.0,
            "price_cap_hit_rate": float(df.get("price_cap_hit", pd.Series(False, index=df.index)).astype(float).mean()),
            "mean_unserved_energy_mw": float(df.get("unserved_energy_mw", pd.Series(0.0, index=df.index)).mean()),
            "mean_supply_demand_ratio": float(df.get("supply_demand_ratio", pd.Series(0.0, index=df.index)).mean()),
            "mean_clearing_price": float(df["clearing_price"].mean()) if "clearing_price" in df else 0.0,
            "max_clearing_price": float(df["clearing_price"].max()) if "clearing_price" in df else 0.0,
            "mean_market_carbon_intensity": float(df["market_carbon_intensity_tco2_per_mwh"].mean())
            if "market_carbon_intensity_tco2_per_mwh" in df
            else 0.0,
        }
        for agent_id, group in df.groupby("agent_id"):
            summary[f"total_reward_{agent_id}"] = float(group["reward"].sum())
            summary[f"mean_reward_{agent_id}"] = float(group["reward"].mean())
            action_cols = [col for col in group.columns if col.startswith("action_norm_")]
            for col in action_cols:
                values = pd.to_numeric(group[col], errors="coerce")
                summary[f"{col}_mean_{agent_id}"] = float(values.mean())
                summary[f"{col}_std_{agent_id}"] = float(values.std(ddof=0))
        return summary

    def _agent_kpis(self, training_df: pd.DataFrame, episode_df: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict] = []
        for agent_id, group in training_df.groupby("agent_id"):
            agent_type = str(group["agent_type"].iloc[0])
            episode_total_col = f"total_reward_{agent_id}"
            reward_by_ep = episode_df[episode_total_col] if episode_total_col in episode_df.columns else pd.Series(dtype=float)
            row: dict[str, Any] = {
                "agent_id": agent_id,
                "agent_type": agent_type,
                "total_reward": float(group["reward"].sum()),
                "mean_episode_reward": float(reward_by_ep.mean()) if not reward_by_ep.empty else 0.0,
                "reward_std": float(reward_by_ep.std(ddof=0)) if len(reward_by_ep) else 0.0,
                "mean_action_l2": float(pd.to_numeric(group.get("action_l2", 0.0), errors="coerce").mean()),
                "final_noise_sigma": float(pd.to_numeric(group.get("noise_sigma", 0.0), errors="coerce").iloc[-1]),
            }
            if agent_type == "green_direct_alliance":
                row.update(
                    {
                        "total_export_net_profit": float(group.get("export_net_profit", pd.Series(0.0, index=group.index)).sum()),
                        "total_cbam_cost_saving": float(
                            group.get("cbam_cost_saving_vs_baseline", pd.Series(0.0, index=group.index)).sum()
                        ),
                        "mean_green_power_share": float(group.get("green_power_share", pd.Series(0.0, index=group.index)).mean()),
                        "mean_policy_green_power_share": float(
                            group.get("policy_green_power_share", pd.Series(0.0, index=group.index)).mean()
                        ),
                        "policy_constraint_satisfaction_rate": float(
                            group.get("policy_constraints_satisfied", pd.Series(True, index=group.index)).astype(float).mean()
                        ),
                        "total_direct_supply_mwh": float(
                            group.get("direct_supply_mw", pd.Series(0.0, index=group.index)).sum() * self.env.dt_hours
                        ),
                        "total_spot_sell_mwh": float(
                            group.get("cleared_spot_mw", pd.Series(0.0, index=group.index)).sum() * self.env.dt_hours
                        ),
                        "total_market_purchase_mwh": float(
                            group.get("cleared_market_purchase_mw", pd.Series(0.0, index=group.index)).sum() * self.env.dt_hours
                        ),
                    }
                )
            else:
                row.update(
                    {
                        "total_profit": float(group.get("thermal_profit", pd.Series(0.0, index=group.index)).sum()),
                        "total_generation_mwh": float(group.get("cleared_mw", pd.Series(0.0, index=group.index)).sum() * self.env.dt_hours),
                        "total_carbon_cost": float(group.get("carbon_cost", pd.Series(0.0, index=group.index)).sum()),
                        "mean_bid_price": float(group.get("bid_price", pd.Series(0.0, index=group.index)).mean()),
                    }
                )
            rows.append(row)
        return pd.DataFrame(rows)

    def _hyperparameter_checklist(self) -> pd.DataFrame:
        rows = [
            {
                "parameter": "actor_learning_rate",
                "current_value": float(self.algo_cfg.get("actor_learning_rate", 1e-4)),
                "recommended_value": 1e-4,
                "note": "normalized continuous action output is clipped to [-1, 1]",
            },
            {
                "parameter": "critic_learning_rate",
                "current_value": float(self.algo_cfg.get("critic_learning_rate", 1e-4)),
                "recommended_value": 1e-4,
                "note": "critic receives concatenated observation and action",
            },
            {
                "parameter": "tau",
                "current_value": float(self.algo_cfg.get("tau", 0.005)),
                "recommended_value": 0.005,
                "note": "soft target-network update coefficient",
            },
            {
                "parameter": "noise_sigma_start",
                "current_value": float(self.algo_cfg.get("noise_sigma_start", 0.25)),
                "recommended_value": 0.25,
                "note": "Gaussian exploration noise in normalized action units",
            },
            {
                "parameter": "batch_size",
                "current_value": int(self.algo_cfg.get("batch_size", 256)),
                "recommended_value": 256,
                "note": "",
            },
        ]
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
            title="Independent DDPG Reward Curves: All Agents",
            show_raw=False,
            show_band=False,
        )
        plot_agent_reward_curves(
            training_df.loc[training_df["agent_type"] == "thermal"],
            output_path=self.output_dir / "reward_curve_thermal_agents.png",
            smoothing_window=smoothing_window,
            reward_scale=reward_scale,
            ylabel=reward_label,
            title="Independent DDPG Reward Curves: Thermal Agents",
            show_raw=False,
            show_band=False,
        )
        plot_agent_reward_curves(
            training_df.loc[training_df["agent_type"] == "green_direct_alliance"],
            output_path=self.output_dir / "reward_curve_alliance_agents.png",
            smoothing_window=smoothing_window,
            reward_scale=reward_scale,
            ylabel=reward_label,
            title="Independent DDPG Reward Curves: Green Direct Alliances",
            show_raw=False,
            show_band=False,
        )

    def _export_outputs(self, training_rows: list[dict], episode_rows: list[dict]) -> dict[str, str]:
        training_df = pd.DataFrame(training_rows)

        self._export_plots(training_df, pd.DataFrame(episode_rows))

        paths: dict[str, str] = {}

        for agent_id, agent in self.agents.items():
            model_path = self.output_dir / f"ddpg_{agent_id}.pt"
            agent.save(model_path, schema=self.observation_schema.get(agent_id, []))
            paths[f"model_{agent_id}"] = str(model_path)

        for name in sorted(DDPG_REWARD_PNGS):
            path = self.output_dir / name
            if path.exists():
                paths[name.removesuffix(".png")] = str(path)

        print("Independent DDPG outputs:")
        for key, value in paths.items():
            print(f"  {key}: {value}")
        return paths


def _apply_smoke_overrides(config: dict[str, Any]) -> dict[str, Any]:
    config = dict(config)
    config["env"] = dict(config.get("env", {}))
    config["algo"] = dict(config.get("algo", {}))
    config["logging"] = dict(config.get("logging", {}))
    config["evaluation"] = dict(config.get("evaluation", {}))
    config["exploration"] = dict(config.get("exploration", {}))
    config["env"]["max_episode_steps"] = min(int(config["env"].get("max_episode_steps", 1344)), 96)
    config["algo"]["total_steps"] = 300
    config["algo"]["learning_starts"] = 50
    config["algo"]["batch_size"] = min(int(config["algo"].get("batch_size", 256)), 128)
    config["algo"]["buffer_size"] = min(int(config["algo"].get("buffer_size", 100000)), 5000)
    config["logging"]["log_freq"] = 100
    config["logging"]["smoothing_window"] = 50
    config["evaluation"]["enabled"] = True
    config["evaluation"]["eval_freq"] = 150
    config["evaluation"]["eval_episodes"] = 1
    config["evaluation"]["deterministic"] = True
    config["exploration"]["noise_decay_steps"] = 300
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent DDPG trainer for continuous carbon-electricity bidding.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--smoke_train", action="store_true")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    if args.smoke_train:
        config = _apply_smoke_overrides(config)
    random.seed(int(config.get("experiment", {}).get("seed", 0)))
    np.random.seed(int(config.get("experiment", {}).get("seed", 0)))
    torch.manual_seed(int(config.get("experiment", {}).get("seed", 0)))
    trainer = IndependentDDPGTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
