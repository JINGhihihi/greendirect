#!/usr/bin/env python3
"""Smoke tests for green-direct multi-agent continuous bidding."""

from __future__ import annotations

import numpy as np

from shell.envs.multi_agent_carbon_electricity_env import (
    MultiAgentCarbonElectricityEnv,
    validate_observation_privacy,
)


def test_green_direct_continuous_actions_step() -> None:
    env = MultiAgentCarbonElectricityEnv(seed=0)
    observations, _infos = env.reset(seed=0, options={"start_index": 0})
    validate_observation_privacy(observations)

    actions = env.sample_continuous_actions()
    next_observations, rewards, terminations, truncations, infos = env.step(actions)
    validate_observation_privacy(next_observations)

    assert set(rewards) == set(env.agents)
    assert set(terminations) == set(env.agents)
    assert set(truncations) == set(env.agents)
    assert "__global__" in infos
    for cfg in env.thermal_configs:
        assert np.asarray(actions[cfg.agent_id]).shape == (2,)
        assert infos[cfg.agent_id]["action_mode"] == "continuous"
    for cfg in env.alliance_configs:
        assert np.asarray(actions[cfg.alliance_id]).shape == (4,)
        assert infos[cfg.alliance_id]["action_mode"] == "continuous"
