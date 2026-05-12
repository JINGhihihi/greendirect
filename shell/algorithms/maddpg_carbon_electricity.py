from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from shell.algorithms.independent_dqn_carbon_electricity import RunningMeanStd, load_yaml_config
from shell.envs.multi_agent_carbon_electricity_env import MultiAgentCarbonElectricityEnv, validate_observation_privacy
from shell.metrics.multi_agent_reward_plotter import plot_agent_reward_curves


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "shell" / "configs" / "maddpg_carbon_electricity.yaml"
REWARD_FIGURES = {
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


class ActorNetwork(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: list[int]) -> None:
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


class CentralizedCritic(nn.Module):
    def __init__(self, global_dim: int, total_action_dim: int, hidden_sizes: list[int]) -> None:
        super().__init__()
        input_dim = int(global_dim) + int(total_action_dim)
        self.input_norm = nn.LayerNorm(input_dim)
        layers: list[nn.Module] = []
        last_dim = input_dim
        for hidden in hidden_sizes:
            layers.append(nn.Linear(last_dim, int(hidden)))
            layers.append(nn.ReLU())
            last_dim = int(hidden)
        layers.append(nn.Linear(last_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, global_state: torch.Tensor, all_actions: torch.Tensor) -> torch.Tensor:
        x = torch.cat([global_state, all_actions], dim=1)
        return self.net(self.input_norm(x)).squeeze(1)


class RunningRewardNorm:
    def __init__(self, clip: float = 10.0, epsilon: float = 1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = float(epsilon)
        self.clip = float(clip)

    def update_and_normalize(self, reward: float) -> float:
        self.count += 1
        delta = reward - self.mean
        self.mean += delta / self.count
        delta2 = reward - self.mean
        self.var = self.var + (delta * delta2 - self.var) / self.count
        std = max(float(self.var ** 0.5), 1e-8)
        normalized = (reward - self.mean) / std
        return float(max(min(normalized, self.clip), -self.clip))


class MADDPGAgent:
    def __init__(
        self,
        *,
        agent_id: str,
        obs_dim: int,
        action_dim: int,
        global_dim: int,
        total_action_dim: int,
        actor_lr: float,
        critic_lr: float,
        hidden_sizes: list[int],
        device: torch.device,
    ) -> None:
        self.agent_id = agent_id
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.actor = ActorNetwork(obs_dim, action_dim, hidden_sizes).to(device)
        self.target_actor = ActorNetwork(obs_dim, action_dim, hidden_sizes).to(device)
        self.critic = CentralizedCritic(global_dim, total_action_dim, hidden_sizes).to(device)
        self.target_critic = CentralizedCritic(global_dim, total_action_dim, hidden_sizes).to(device)
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=float(actor_lr))
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=float(critic_lr))


class MADDPGReplayBuffer:
    def __init__(
        self,
        *,
        agent_ids: list[str],
        obs_dims: dict[str, int],
        action_dims: dict[str, int],
        global_dim: int,
        capacity: int,
        seed: int | None = None,
    ) -> None:
        self.agent_ids = list(agent_ids)
        self.capacity = int(capacity)
        self.global_states = np.zeros((self.capacity, int(global_dim)), dtype=np.float32)
        self.next_global_states = np.zeros((self.capacity, int(global_dim)), dtype=np.float32)
        self.obs = {
            agent_id: np.zeros((self.capacity, int(obs_dims[agent_id])), dtype=np.float32)
            for agent_id in self.agent_ids
        }
        self.next_obs = {
            agent_id: np.zeros((self.capacity, int(obs_dims[agent_id])), dtype=np.float32)
            for agent_id in self.agent_ids
        }
        self.actions = {
            agent_id: np.zeros((self.capacity, int(action_dims[agent_id])), dtype=np.float32)
            for agent_id in self.agent_ids
        }
        self.rewards = {agent_id: np.zeros(self.capacity, dtype=np.float32) for agent_id in self.agent_ids}
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def push(
        self,
        *,
        obs: dict[str, np.ndarray],
        global_state: np.ndarray,
        actions: dict[str, np.ndarray],
        rewards: dict[str, float],
        next_obs: dict[str, np.ndarray],
        next_global_state: np.ndarray,
        done: bool,
    ) -> None:
        idx = self.ptr
        self.global_states[idx] = np.asarray(global_state, dtype=np.float32)
        self.next_global_states[idx] = np.asarray(next_global_state, dtype=np.float32)
        self.dones[idx] = float(done)
        for agent_id in self.agent_ids:
            self.obs[agent_id][idx] = np.asarray(obs[agent_id], dtype=np.float32)
            self.next_obs[agent_id][idx] = np.asarray(next_obs[agent_id], dtype=np.float32)
            self.actions[agent_id][idx] = np.asarray(actions[agent_id], dtype=np.float32)
            self.rewards[agent_id][idx] = float(rewards[agent_id])
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> dict[str, Any]:
        if self.size < int(batch_size):
            raise ValueError("Not enough samples in MADDPG replay buffer.")
        idx = self.rng.integers(0, self.size, size=int(batch_size))
        return {
            "global_state": torch.as_tensor(self.global_states[idx], dtype=torch.float32, device=device),
            "next_global_state": torch.as_tensor(self.next_global_states[idx], dtype=torch.float32, device=device),
            "obs": {
                agent_id: torch.as_tensor(self.obs[agent_id][idx], dtype=torch.float32, device=device)
                for agent_id in self.agent_ids
            },
            "next_obs": {
                agent_id: torch.as_tensor(self.next_obs[agent_id][idx], dtype=torch.float32, device=device)
                for agent_id in self.agent_ids
            },
            "actions": {
                agent_id: torch.as_tensor(self.actions[agent_id][idx], dtype=torch.float32, device=device)
                for agent_id in self.agent_ids
            },
            "rewards": {
                agent_id: torch.as_tensor(self.rewards[agent_id][idx], dtype=torch.float32, device=device)
                for agent_id in self.agent_ids
            },
            "done": torch.as_tensor(self.dones[idx], dtype=torch.float32, device=device),
        }


class MADDPGTrainer:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        exp_cfg = dict(config.get("experiment", {}))
        self.output_dir = _resolve_path(exp_cfg.get("output_dir", "Analysis/GreenDirect/MADDPG"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._clean_output_dir()
        self.seed = int(exp_cfg.get("seed", 0))
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        env_cfg = dict(config.get("env", {}))
        self.max_episode_steps = int(env_cfg.get("max_episode_steps", 288))
        self.env = MultiAgentCarbonElectricityEnv(config_path=env_cfg.get("config_path"), seed=self.seed)
        self.eval_env = MultiAgentCarbonElectricityEnv(config_path=env_cfg.get("config_path"), seed=self.seed + 10000)
        self.env.configure_episode_splits(self.max_episode_steps)
        self.eval_env.configure_episode_splits(self.max_episode_steps)

        self.algo_cfg = dict(config.get("algo", {}))
        self.exploration_cfg = dict(config.get("exploration", {}))
        self.evaluation_cfg = dict(config.get("evaluation", {}))
        self.reward_norm_cfg = dict(config.get("reward_normalization", {}))
        self.logging_cfg = dict(config.get("logging", {}))

        self.agent_ids = list(self.env.agents)
        self.agent_types = {
            agent_id: "thermal" if agent_id.startswith("thermal_") else "green_direct_alliance"
            for agent_id in self.agent_ids
        }
        self.action_dims = {agent_id: self._action_dim(agent_id) for agent_id in self.agent_ids}
        self.total_action_dim = int(sum(self.action_dims.values()))
        self.obs_schema: dict[str, list[str]] = {}
        self.obs_rms: dict[str, RunningMeanStd] = {}
        self.thermal_global_rms: RunningMeanStd | None = None
        self.alliance_global_rms: RunningMeanStd | None = None
        self.system_global_rms: RunningMeanStd | None = None
        reward_clip = float(self.reward_norm_cfg.get("clip", 10.0))
        self.thermal_reward_norm = RunningRewardNorm(clip=reward_clip)
        self.alliance_reward_norm = RunningRewardNorm(clip=reward_clip)
        self.agents: dict[str, MADDPGAgent] = {}
        self.replay_buffer: MADDPGReplayBuffer | None = None
        self.training_reward_rows: list[dict[str, float | int | str]] = []
        self.eval_reward_rows: list[dict[str, float | int | str]] = []

    def _clean_output_dir(self) -> None:
        for path in self.output_dir.iterdir():
            if path.is_file():
                path.unlink()

    def _action_dim(self, agent_id: str) -> int:
        if agent_id.startswith("thermal_"):
            return int(self.env.thermal_action_space.action_dim)
        return int(self.env.alliance_action_space.action_dim)

    def _flatten_obs(self, agent_id: str, obs: dict[str, float], *, update_rms: bool) -> np.ndarray:
        if agent_id not in self.obs_schema:
            self.obs_schema[agent_id] = list(obs.keys())
        schema = self.obs_schema[agent_id]
        raw = np.asarray([float(obs.get(key, 0.0)) for key in schema], dtype=np.float32)
        if agent_id not in self.obs_rms:
            self.obs_rms[agent_id] = RunningMeanStd(shape=raw.shape)
        if update_rms:
            self.obs_rms[agent_id].update(raw)
        return self.obs_rms[agent_id].normalize(raw)

    def _normalize_global_state(self, global_state: np.ndarray, *, update_rms: bool) -> np.ndarray:
        raw = np.asarray(global_state, dtype=np.float32)
        thermal_dim = sum(
            len(self.obs_schema[agent_id])
            for agent_id in self.agent_ids
            if agent_id.startswith("thermal_") and agent_id in self.obs_schema
        )
        alliance_dim = sum(
            len(self.obs_schema[agent_id])
            for agent_id in self.agent_ids
            if not agent_id.startswith("thermal_") and agent_id in self.obs_schema
        )
        if thermal_dim + alliance_dim > raw.shape[0]:
            raise ValueError(
                "Global state is shorter than the concatenated local observations; "
                f"got global_dim={raw.shape[0]}, thermal_dim={thermal_dim}, alliance_dim={alliance_dim}."
            )
        thermal_slice = raw[:thermal_dim]
        alliance_slice = raw[thermal_dim : thermal_dim + alliance_dim]
        system_slice = raw[thermal_dim + alliance_dim :]

        if self.thermal_global_rms is None:
            self.thermal_global_rms = RunningMeanStd(shape=thermal_slice.shape)
        if self.alliance_global_rms is None:
            self.alliance_global_rms = RunningMeanStd(shape=alliance_slice.shape)
        if self.system_global_rms is None:
            self.system_global_rms = RunningMeanStd(shape=system_slice.shape)
        if update_rms:
            self.thermal_global_rms.update(thermal_slice)
            self.alliance_global_rms.update(alliance_slice)
            self.system_global_rms.update(system_slice)
        return np.concatenate(
            [
                self.thermal_global_rms.normalize(thermal_slice),
                self.alliance_global_rms.normalize(alliance_slice),
                self.system_global_rms.normalize(system_slice),
            ]
        ).astype(np.float32)

    def _build_agents_and_buffer(self, observations: dict[str, dict[str, float]], global_state: np.ndarray) -> None:
        hidden_sizes = [int(x) for x in self.algo_cfg.get("hidden_sizes", [256, 256])]
        obs_arrays = {
            agent_id: self._flatten_obs(agent_id, observations[agent_id], update_rms=True)
            for agent_id in self.agent_ids
        }
        global_array = self._normalize_global_state(global_state, update_rms=True)
        obs_dims = {agent_id: int(obs_arrays[agent_id].shape[0]) for agent_id in self.agent_ids}
        global_dim = int(global_array.shape[0])
        for agent_id in self.agent_ids:
            self.agents[agent_id] = MADDPGAgent(
                agent_id=agent_id,
                obs_dim=obs_dims[agent_id],
                action_dim=self.action_dims[agent_id],
                global_dim=global_dim,
                total_action_dim=self.total_action_dim,
                actor_lr=float(self.algo_cfg.get("actor_lr", 3e-5)),
                critic_lr=float(self.algo_cfg.get("critic_lr", 1e-4)),
                hidden_sizes=hidden_sizes,
                device=self.device,
            )
        self.replay_buffer = MADDPGReplayBuffer(
            agent_ids=self.agent_ids,
            obs_dims=obs_dims,
            action_dims=self.action_dims,
            global_dim=global_dim,
            capacity=int(self.algo_cfg.get("buffer_size", 200000)),
            seed=self.seed,
        )

    def _concat_actions(self, actions: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([actions[agent_id] for agent_id in self.agent_ids], dim=1)

    def _noise_sigma(self, step: int) -> float:
        start = float(self.exploration_cfg.get("noise_start", 0.15))
        end = float(self.exploration_cfg.get("noise_end", 0.03))
        decay_steps = max(1, int(self.exploration_cfg.get("noise_decay_steps", 100000)))
        frac = min(1.0, max(0.0, float(step) / float(decay_steps)))
        return float(start + frac * (end - start))

    def _select_actions(
        self,
        obs_arrays: dict[str, np.ndarray],
        *,
        step: int,
        deterministic: bool,
    ) -> dict[str, np.ndarray]:
        sigma = 0.0 if deterministic else self._noise_sigma(step)
        actions: dict[str, np.ndarray] = {}
        for agent_id in self.agent_ids:
            actor = self.agents[agent_id].actor
            actor.eval()
            with torch.no_grad():
                obs_t = torch.as_tensor(obs_arrays[agent_id][None, :], dtype=torch.float32, device=self.device)
                action = actor(obs_t).squeeze(0).detach().cpu().numpy()
            actor.train()
            if not deterministic and sigma > 0.0:
                action = action + np.random.normal(0.0, sigma, size=self.action_dims[agent_id])
            actions[agent_id] = np.clip(action, -1.0, 1.0).astype(np.float32)
        return actions

    def _reward_for_learning(self, agent_id: str, reward_raw: float) -> float:
        if agent_id.startswith("thermal_"):
            return self.thermal_reward_norm.update_and_normalize(float(reward_raw))
        return self.alliance_reward_norm.update_and_normalize(float(reward_raw))

    def _update(self, global_step: int) -> None:
        if self.replay_buffer is None or self.replay_buffer.size < int(self.algo_cfg.get("batch_size", 256)):
            return
        batch_size = int(self.algo_cfg.get("batch_size", 256))
        gamma = float(self.algo_cfg.get("gamma", 0.95))
        tau = float(self.algo_cfg.get("tau", 0.002))
        grad_clip = float(self.algo_cfg.get("grad_clip_norm", 10.0))
        gradient_steps = max(1, int(self.algo_cfg.get("gradient_steps", 1)))

        for _ in range(gradient_steps):
            batch = self.replay_buffer.sample(batch_size, self.device)
            with torch.no_grad():
                next_actions = {
                    agent_id: self.agents[agent_id].target_actor(batch["next_obs"][agent_id])
                    for agent_id in self.agent_ids
                }
                next_actions_all = self._concat_actions(next_actions)

            actions_all = self._concat_actions(batch["actions"])
            for agent_id in self.agent_ids:
                agent = self.agents[agent_id]
                with torch.no_grad():
                    target_q = agent.target_critic(batch["next_global_state"], next_actions_all)
                    y = batch["rewards"][agent_id] + gamma * (1.0 - batch["done"]) * target_q
                q = agent.critic(batch["global_state"], actions_all)
                critic_loss = F.mse_loss(q, y)
                agent.critic_optimizer.zero_grad(set_to_none=True)
                critic_loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(agent.critic.parameters(), grad_clip)
                agent.critic_optimizer.step()

                for param in agent.critic.parameters():
                    param.requires_grad_(False)
                actor_actions = {}
                for other_id in self.agent_ids:
                    current_action = self.agents[other_id].actor(batch["obs"][other_id])
                    actor_actions[other_id] = current_action if other_id == agent_id else current_action.detach()
                actor_loss = -agent.critic(batch["global_state"], self._concat_actions(actor_actions)).mean()
                agent.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(agent.actor.parameters(), grad_clip)
                agent.actor_optimizer.step()
                for param in agent.critic.parameters():
                    param.requires_grad_(True)

                self._soft_update(agent.actor, agent.target_actor, tau)
                self._soft_update(agent.critic, agent.target_critic, tau)

    @staticmethod
    def _soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
        for source_param, target_param in zip(source.parameters(), target.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - tau) + source_param.data * tau)

    def _reset_train_env(self, episode: int, seed: int | None = None) -> tuple[dict[str, dict[str, float]], np.ndarray]:
        observations, _infos = self.env.reset(
            seed=seed,
            options={"mode": "train", "start_mode": "random_train", "episode_index": int(episode)},
        )
        validate_observation_privacy(observations)
        return observations, self.env.get_global_state()

    def _reset_eval_env(self, eval_episode: int) -> tuple[dict[str, dict[str, float]], np.ndarray]:
        observations, _infos = self.eval_env.reset(
            seed=self.seed + 100000 + int(eval_episode),
            options={"mode": "eval", "start_mode": "fixed_last_period", "episode_index": int(eval_episode)},
        )
        validate_observation_privacy(observations)
        return observations, self.eval_env.get_global_state()

    def train(self) -> dict[str, str]:
        total_steps = int(self.algo_cfg.get("total_steps", 200000))
        learning_starts = int(self.algo_cfg.get("learning_starts", 5000))
        train_freq = max(1, int(self.algo_cfg.get("train_freq", 1)))
        eval_enabled = bool(self.evaluation_cfg.get("enabled", True))
        eval_freq = max(1, int(self.evaluation_cfg.get("eval_freq", 10000)))
        eval_episodes = max(1, int(self.evaluation_cfg.get("eval_episodes", 5)))

        observations, global_state = self._reset_train_env(episode=0, seed=self.seed)
        self._build_agents_and_buffer(observations, global_state)
        obs_arrays = {
            agent_id: self._flatten_obs(agent_id, observations[agent_id], update_rms=True)
            for agent_id in self.agent_ids
        }
        global_array = self._normalize_global_state(global_state, update_rms=True)

        episode = 0
        step_in_episode = 0
        for global_step in range(total_steps):
            actions = self._select_actions(obs_arrays, step=global_step, deterministic=False)
            next_observations, rewards_raw, terminations, truncations, infos = self.env.step(actions)
            validate_observation_privacy(next_observations)
            next_global_state = self.env.get_global_state()
            next_obs_arrays = {
                agent_id: self._flatten_obs(agent_id, next_observations[agent_id], update_rms=True)
                for agent_id in self.agent_ids
            }
            next_global_array = self._normalize_global_state(next_global_state, update_rms=True)
            done = bool(all(terminations.values()) or all(truncations.values()) or step_in_episode + 1 >= self.max_episode_steps)
            rewards_scaled = {
                agent_id: self._reward_for_learning(agent_id, float(rewards_raw[agent_id]))
                for agent_id in self.agent_ids
            }
            assert self.replay_buffer is not None
            self.replay_buffer.push(
                obs=obs_arrays,
                global_state=global_array,
                actions=actions,
                rewards=rewards_scaled,
                next_obs=next_obs_arrays,
                next_global_state=next_global_array,
                done=done,
            )
            for agent_id in self.agent_ids:
                self.training_reward_rows.append(
                    {
                        "training_step": int(global_step),
                        "agent_id": agent_id,
                        "agent_type": self.agent_types[agent_id],
                        "reward": float(rewards_raw[agent_id]),
                    }
                )

            if global_step >= learning_starts and global_step % train_freq == 0:
                self._update(global_step)

            obs_arrays = next_obs_arrays
            global_array = next_global_array
            step_in_episode += 1

            if (global_step + 1) % 100 == 0:
                recent = pd.DataFrame(self.training_reward_rows[-100 * len(self.agent_ids):])
                print(
                    f"[MADDPG] step={global_step + 1}/{total_steps} "
                    f"episode={episode} mean_reward={recent['reward'].mean():.4f}"
                )

            if eval_enabled and (global_step + 1) % eval_freq == 0:
                self.evaluate(training_step=global_step + 1, eval_episodes=eval_episodes)

            if done:
                episode += 1
                step_in_episode = 0
                observations, global_state = self._reset_train_env(episode=episode, seed=self.seed + episode)
                obs_arrays = {
                    agent_id: self._flatten_obs(agent_id, observations[agent_id], update_rms=True)
                    for agent_id in self.agent_ids
                }
                global_array = self._normalize_global_state(global_state, update_rms=True)

        if eval_enabled and not any(row["training_step"] == total_steps for row in self.eval_reward_rows):
            self.evaluate(training_step=total_steps, eval_episodes=eval_episodes)
        return self._export_outputs()

    def evaluate(self, *, training_step: int, eval_episodes: int) -> None:
        totals_by_agent = {agent_id: [] for agent_id in self.agent_ids}
        for eval_episode in range(int(eval_episodes)):
            observations, global_state = self._reset_eval_env(eval_episode)
            obs_arrays = {
                agent_id: self._flatten_obs(agent_id, observations[agent_id], update_rms=False)
                for agent_id in self.agent_ids
            }
            episode_totals = {agent_id: 0.0 for agent_id in self.agent_ids}
            for _step in range(self.max_episode_steps):
                actions = self._select_actions(obs_arrays, step=training_step, deterministic=True)
                next_observations, rewards_raw, terminations, truncations, _infos = self.eval_env.step(actions)
                validate_observation_privacy(next_observations)
                obs_arrays = {
                    agent_id: self._flatten_obs(agent_id, next_observations[agent_id], update_rms=False)
                    for agent_id in self.agent_ids
                }
                for agent_id in self.agent_ids:
                    episode_totals[agent_id] += float(rewards_raw[agent_id])
                if all(terminations.values()) or all(truncations.values()):
                    break
            for agent_id in self.agent_ids:
                totals_by_agent[agent_id].append(episode_totals[agent_id])

        for agent_id in self.agent_ids:
            self.eval_reward_rows.append(
                {
                    "training_step": int(training_step),
                    "agent_id": agent_id,
                    "agent_type": self.agent_types[agent_id],
                    "reward": float(np.mean(totals_by_agent[agent_id])),
                }
            )
        print(f"[MADDPG][eval] training_step={training_step} episodes={eval_episodes}")

    def _plot_group(self, rows: list[dict], *, output_name: str, title: str, agent_type: str | None = None) -> None:
        df = pd.DataFrame(rows)
        if agent_type is not None:
            df = df.loc[df["agent_type"] == agent_type].copy()
        plot_agent_reward_curves(
            df,
            output_path=self.output_dir / output_name,
            smoothing_window=int(self.logging_cfg.get("smoothing_window", 500)),
            reward_scale=float(self.logging_cfg.get("reward_scale", 1000.0)),
            title=title,
            ylabel="Reward (10^3 yuan)",
            show_raw=False,
            show_band=False,
        )

    def _export_outputs(self) -> dict[str, str]:
        self._plot_group(
            self.training_reward_rows,
            output_name="reward_curve_all_agents.png",
            title="MADDPG Reward Curves: All Agents",
        )
        self._plot_group(
            self.training_reward_rows,
            output_name="reward_curve_thermal_agents.png",
            title="MADDPG Reward Curves: Thermal Agents",
            agent_type="thermal",
        )
        self._plot_group(
            self.training_reward_rows,
            output_name="reward_curve_alliance_agents.png",
            title="MADDPG Reward Curves: Green Direct Alliances",
            agent_type="green_direct_alliance",
        )
        self._plot_group(
            self.eval_reward_rows,
            output_name="eval_reward_curve_all_agents.png",
            title="MADDPG Evaluation Reward: All Agents",
        )
        self._plot_group(
            self.eval_reward_rows,
            output_name="eval_reward_curve_thermal_agents.png",
            title="MADDPG Evaluation Reward: Thermal Agents",
            agent_type="thermal",
        )
        self._plot_group(
            self.eval_reward_rows,
            output_name="eval_reward_curve_alliance_agents.png",
            title="MADDPG Evaluation Reward: Green Direct Alliances",
            agent_type="green_direct_alliance",
        )
        return {name.removesuffix(".png"): str(self.output_dir / name) for name in sorted(REWARD_FIGURES)}


def _apply_smoke_overrides(config: dict[str, Any]) -> dict[str, Any]:
    config = dict(config)
    config["algo"] = dict(config.get("algo", {}))
    config["evaluation"] = dict(config.get("evaluation", {}))
    config["algo"]["total_steps"] = 5000
    config["algo"]["learning_starts"] = 500
    config["evaluation"]["eval_freq"] = 1000
    config["evaluation"]["eval_episodes"] = 2
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="MADDPG trainer for heterogeneous carbon-electricity agents.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--smoke_train", action="store_true")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    if args.smoke_train:
        config = _apply_smoke_overrides(config)
    trainer = MADDPGTrainer(config)
    outputs = trainer.train()
    print("MADDPG reward figures:")
    for key, value in outputs.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
