from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from shell.market_model import build_thermal_bid_from_params
from shell.thermal.thermal_agent_config import ThermalAgentConfig


@dataclass(frozen=True)
class ThermalActionSpace:
    markup_min: float = -20.0
    markup_max: float = 300.0
    markup_norm_grid: list[float] = field(default_factory=lambda: [-1.0, -0.5, 0.0, 0.5, 1.0])
    quantity_ratio_norm_grid: list[float] = field(default_factory=lambda: [-1.0, -0.5, 0.0, 0.5, 1.0])

    def __post_init__(self) -> None:
        if not self.markup_norm_grid:
            raise ValueError("markup_norm_grid must not be empty.")
        if not self.quantity_ratio_norm_grid:
            raise ValueError("quantity_ratio_norm_grid must not be empty.")
        for value in [*self.markup_norm_grid, *self.quantity_ratio_norm_grid]:
            if value < -1.0 or value > 1.0:
                raise ValueError("normalized thermal action grid values must be within [-1, 1].")
        if self.markup_max < self.markup_min:
            raise ValueError("markup_max must be >= markup_min.")

    @property
    def n_actions(self) -> int:
        return len(self.markup_norm_grid) * len(self.quantity_ratio_norm_grid)

    @property
    def markup_grid(self) -> list[float]:
        return [self._map_markup(norm) for norm in self.markup_norm_grid]

    @property
    def quantity_ratio_grid(self) -> list[float]:
        return [self._map_quantity_ratio(norm) for norm in self.quantity_ratio_norm_grid]

    def _map_markup(self, markup_norm: float) -> float:
        frac = (float(markup_norm) + 1.0) / 2.0
        return float(self.markup_min + frac * (self.markup_max - self.markup_min))

    @staticmethod
    def _map_quantity_ratio(quantity_ratio_norm: float) -> float:
        return float((float(quantity_ratio_norm) + 1.0) / 2.0)

    def contains(self, action_index: int) -> bool:
        return 0 <= int(action_index) < self.n_actions

    def sample(self, rng=None) -> int:
        if rng is None:
            import numpy as np

            rng = np.random.default_rng()
        return int(rng.integers(0, self.n_actions))

    @property
    def action_dim(self) -> int:
        return 2

    def sample_continuous(self, rng=None) -> list[float]:
        if rng is None:
            import numpy as np

            rng = np.random.default_rng()
        return [float(v) for v in rng.uniform(-1.0, 1.0, size=self.action_dim)]

    def index_to_pair(self, action_index: int) -> tuple[int, int]:
        action_index = int(action_index)
        if not self.contains(action_index):
            raise IndexError(f"thermal action_index {action_index} out of range [0, {self.n_actions - 1}].")
        markup_idx, quantity_idx = divmod(action_index, len(self.quantity_ratio_norm_grid))
        return int(markup_idx), int(quantity_idx)

    def decode(
        self,
        action_index: int,
        thermal_config: ThermalAgentConfig,
    ) -> tuple[float, float, float]:
        info = self.decode_with_info(action_index, thermal_config)
        return float(info["bid_price_yuan_mwh"]), float(info["offered_quantity_mw"]), float(info["markup_yuan_mwh"])

    def decode_with_info(
        self,
        action_index: int,
        thermal_config: ThermalAgentConfig,
    ) -> dict[str, float]:
        markup_idx, quantity_idx = self.index_to_pair(action_index)
        markup_norm = float(self.markup_norm_grid[markup_idx])
        quantity_ratio_norm = float(self.quantity_ratio_norm_grid[quantity_idx])
        markup = self._map_markup(markup_norm)
        quantity_ratio = self._map_quantity_ratio(quantity_ratio_norm)
        offered_quantity_mw = float(thermal_config.q_max_mw * quantity_ratio)
        bid = build_thermal_bid_from_params(
            thermal_config.to_market_params(),
            quantity_mw=offered_quantity_mw,
            markup_yuan_mwh=markup,
        )
        return {
            "markup_norm": markup_norm,
            "quantity_ratio_norm": quantity_ratio_norm,
            "quantity_ratio": float(quantity_ratio),
            "markup_yuan_mwh": float(markup),
            "offered_quantity_mw": float(offered_quantity_mw),
            "bid_price_yuan_mwh": float(bid.price_yuan_mwh),
            "marginal_cost_yuan_mwh": float(bid.marginal_cost_yuan_mwh or 0.0),
        }

    def decode_continuous_with_info(
        self,
        action: Sequence[float],
        thermal_config: ThermalAgentConfig,
    ) -> dict[str, float | str]:
        import numpy as np

        values = np.asarray(action, dtype=float).reshape(-1)
        if values.size != self.action_dim:
            raise ValueError(f"thermal continuous action must have shape ({self.action_dim},), got {values.shape}.")
        markup_norm = float(np.clip(values[0], -1.0, 1.0))
        quantity_ratio_norm = float(np.clip(values[1], -1.0, 1.0))
        markup = self._map_markup(markup_norm)
        quantity_ratio = self._map_quantity_ratio(quantity_ratio_norm)
        offered_quantity_mw = float(thermal_config.q_max_mw * quantity_ratio)
        bid = build_thermal_bid_from_params(
            thermal_config.to_market_params(),
            quantity_mw=offered_quantity_mw,
            markup_yuan_mwh=markup,
        )
        return {
            "action_index": -1,
            "action_mode": "continuous",
            "markup_norm": markup_norm,
            "quantity_ratio_norm": quantity_ratio_norm,
            "quantity_ratio": float(quantity_ratio),
            "markup_yuan_mwh": float(markup),
            "offered_quantity_mw": float(offered_quantity_mw),
            "bid_price_yuan_mwh": float(bid.price_yuan_mwh),
            "marginal_cost_yuan_mwh": float(bid.marginal_cost_yuan_mwh or 0.0),
        }

    def decode_action_with_info(
        self,
        action: int | Sequence[float],
        thermal_config: ThermalAgentConfig,
    ) -> dict[str, float | str]:
        import numpy as np

        arr = np.asarray(action)
        if arr.ndim > 0 and arr.size > 1:
            return self.decode_continuous_with_info(arr.astype(float), thermal_config)
        info = self.decode_with_info(int(action), thermal_config)
        info["action_index"] = int(action)
        info["action_mode"] = "discrete"
        return info
