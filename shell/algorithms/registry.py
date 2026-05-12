from __future__ import annotations

from importlib import import_module
from typing import Any

from shell.algorithms.maddpg_carbon_electricity import MADDPGTrainer


class LazyTrainer:
    def __init__(self, module_name: str, class_name: str) -> None:
        self.module_name = module_name
        self.class_name = class_name

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        module = import_module(self.module_name)
        trainer_cls = getattr(module, self.class_name)
        return trainer_cls(*args, **kwargs)


# Central registry for experiment runners/trainers.
#
# Future algorithm integrations should expose a trainer/runner with the same
# high-level responsibility as TabularTrainer, then register it here without
# changing the call sites that dispatch configured experiments.
ALGO_REGISTRY = {
    # "tabular": TabularTrainer,
    # "sb3_dqn": LazyTrainer("shell.algorithms.sb3_trainers", "SB3DQNTrainer"),
    # "independent_dqn_carbon_electricity": IndependentDQNTrainer,
    # "independent_ddpg_carbon_electricity": IndependentDDPGTrainer,
    "maddpg_carbon_electricity": MADDPGTrainer,
}
