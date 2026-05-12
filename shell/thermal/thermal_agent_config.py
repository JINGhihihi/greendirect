from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from shell.market_model import ThermalAgentParams


@dataclass(frozen=True)
class ThermalAgentConfig:
    agent_id: str
    a: float
    b: float
    d: float
    alpha: float
    beta: float
    delta: float
    q_min_mw: float
    q_max_mw: float
    carbon_quota_omega_tco2_per_mwh: float
    cn_carbon_price_yuan_per_tco2: float
    initial_markup_yuan_mwh: float = 0.0
    q_min_mw_original: float | None = None
    q_max_mw_original: float | None = None
    a_original: float | None = None
    alpha_original: float | None = None
    capacity_scale: float = 1.0

    def to_market_params(self) -> ThermalAgentParams:
        return ThermalAgentParams(
            agent_id=self.agent_id,
            a=self.a,
            b=self.b,
            d=self.d,
            alpha=self.alpha,
            beta=self.beta,
            delta=self.delta,
            q_min_mw=self.q_min_mw,
            q_max_mw=self.q_max_mw,
            carbon_quota_omega_tco2_per_mwh=self.carbon_quota_omega_tco2_per_mwh,
            cn_carbon_price_yuan_per_tco2=self.cn_carbon_price_yuan_per_tco2,
        )


def _as_float(raw: dict[str, Any], key: str) -> float:
    return float(raw[key])


def _build_thermal_config(raw: dict[str, Any]) -> ThermalAgentConfig:
    return ThermalAgentConfig(
        agent_id=str(raw["agent_id"]),
        a=_as_float(raw, "a"),
        b=_as_float(raw, "b"),
        d=_as_float(raw, "d"),
        alpha=_as_float(raw, "alpha"),
        beta=_as_float(raw, "beta"),
        delta=_as_float(raw, "delta"),
        q_min_mw=_as_float(raw, "q_min_mw"),
        q_max_mw=_as_float(raw, "q_max_mw"),
        carbon_quota_omega_tco2_per_mwh=_as_float(raw, "carbon_quota_omega_tco2_per_mwh"),
        cn_carbon_price_yuan_per_tco2=_as_float(raw, "cn_carbon_price_yuan_per_tco2"),
        initial_markup_yuan_mwh=float(raw.get("initial_markup_yuan_mwh", 0.0)),
    )


def load_thermal_agent_configs(path: str | Path) -> list[ThermalAgentConfig]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Config root must be a mapping, got {type(data).__name__}.")

    raw_agents = data.get("thermal_agents", [])
    if not isinstance(raw_agents, list) or not raw_agents:
        raise ValueError("Config must contain a non-empty thermal_agents list.")

    configs = [_build_thermal_config(raw) for raw in raw_agents]
    agent_ids = [cfg.agent_id for cfg in configs]
    duplicates = sorted({agent_id for agent_id in agent_ids if agent_ids.count(agent_id) > 1})
    if duplicates:
        raise ValueError(f"Duplicate thermal agent_id values: {duplicates}")
    for cfg in configs:
        if cfg.q_max_mw < cfg.q_min_mw:
            raise ValueError(f"{cfg.agent_id} q_max_mw must be >= q_min_mw.")
    return configs
