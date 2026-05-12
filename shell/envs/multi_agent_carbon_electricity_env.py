from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from shell.green_direct.alliance_config import (
    AllianceUnitConfig,
    load_alliance_configs,
    load_raw_config,
)
from shell.green_direct.internal_dispatch_optimizer import GreenDirectInternalDispatchOptimizer
from shell.green_direct.alliance_resource_loader import load_or_generate_alliance_resources
from shell.green_direct.network_model import load_network_config_from_alliances
from shell.green_direct.reward import RewardParams
from shell.market_model import (
    BidSegment,
    MarketModel,
    ThermalAgentParams,
    build_alliance_purchase_bid,
    build_alliance_spot_bid,
    build_thermal_bid_from_params,
)
from shell.market.scenario_generator import CarbonElectricityScenarioGenerator
from shell.metrics.multi_agent_reward_plotter import plot_agent_reward_curves
from shell.thermal.thermal_action_space import ThermalActionSpace
from shell.thermal.thermal_agent_config import ThermalAgentConfig, load_thermal_agent_configs


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "shell" / "configs" / "multi_agent_carbon_electricity.yaml"
GREEN_DIRECT_ANALYSIS_DIR = PROJECT_ROOT / "Analysis" / "GreenDirect"
SMOKE_STEP_LOG_PATH = GREEN_DIRECT_ANALYSIS_DIR / "heterogeneous_env_smoke_step_log.csv"
SMOKE_EPISODE_SUMMARY_PATH = GREEN_DIRECT_ANALYSIS_DIR / "heterogeneous_env_episode_summary.csv"
SMOKE_SCHEMA_PATH = GREEN_DIRECT_ANALYSIS_DIR / "heterogeneous_env_observation_schema.json"
SMOKE_REWARD_CURVE_PATH = GREEN_DIRECT_ANALYSIS_DIR / "heterogeneous_env_agent_reward_curves.png"
SMOKE_REWARD_CURVE_CSV_PATH = GREEN_DIRECT_ANALYSIS_DIR / "heterogeneous_env_agent_reward_curves.csv"

SELF_CONTAINED_PUBLIC_OBSERVATION_COLUMNS = [
    "slot_96",
    "time_of_day",
    "eu_carbon_price_yuan_per_tco2",
    "cn_carbon_price_yuan_per_tco2",
    "lambda_cbam",
    "public_total_demand_forecast_mw",
    "public_renewable_availability_index",
    "public_carbon_intensity_forecast",
    "previous_clearing_price",
    "previous_market_carbon_intensity",
    "previous_price_cap_hit",
]

SHANXI_PUBLIC_FEATURE_COLUMNS = [
    "da_cleared_quantity",
    "load_da_max",
    "load_da_min",
    "export_da_max",
    "export_da_min",
    "gen_coal_share",
    "gen_wind_share",
    "gen_pv_share",
    "da_price_lag_1d_same_slot",
    "da_price_lag_7d_mean_same_slot",
    "da_price_lag_7d_std_same_slot",
]

ALLIANCE_OBSERVATION_COLUMNS = [
    *SELF_CONTAINED_PUBLIC_OBSERVATION_COLUMNS,
    "re_forecast_mw",
    "industrial_load_forecast_mw",
    "line_capacity_mw",
    "storage_soc_mwh",
    "prev_sell_price",
    "prev_sell_quantity",
    "prev_buy_price",
    "prev_buy_quantity",
    "prev_cleared_spot_mw",
    "prev_cleared_purchase_mw",
    "prev_settlement_price",
    "prev_export_net_profit",
    "prev_actual_cbam_cost",
    "prev_green_power_share",
    "prev_policy_violation_penalty",
    "prev_reward",
]

THERMAL_OBSERVATION_COLUMNS = [
    *SELF_CONTAINED_PUBLIC_OBSERVATION_COLUMNS,
    "q_max_scaled",
    "q_min_scaled",
    "own_marginal_cost_estimate",
    "own_carbon_marginal_cost_estimate",
    "prev_bid_price",
    "prev_offered_quantity",
    "prev_cleared_quantity",
    "prev_profit",
    "prev_carbon_cost",
    "prev_reward",
]

ALLIANCE_FORBIDDEN_OBSERVATION_FIELDS = {
    "da_price",
    "da_cleared_quantity",
    "re_actual_mw",
    "industrial_load_actual_mw",
    "thermal_params",
    "thermal_bid",
    "other_alliance_action",
    "other_alliance_private_state",
    "bid_curve",
    "network_topology",
}

THERMAL_FORBIDDEN_OBSERVATION_FIELDS = {
    "da_price",
    "da_cleared_quantity",
    "other_thermal_params",
    "alliance_private_state",
    "alliance_action",
    "bid_curve",
    "network_topology",
}


def _resolve_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _load_yaml(path: str | Path) -> dict[str, Any]:
    path = _resolve_path(path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Config root must be a mapping, got {type(data).__name__}.")
    return data


def _as_float(row: pd.Series | dict, key: str, default: float = 0.0) -> float:
    value = row.get(key, default) if isinstance(row, pd.Series) else row.get(key, default)
    value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(value):
        return float(default)
    return float(value)


def _reward_params_from_green_config(config_path: str | Path, override: dict | None = None) -> RewardParams:
    raw = load_raw_config(config_path)
    reward_raw = raw.get("reward", {}) or {}
    reward_raw = {**reward_raw, **dict(override or {})}
    allowed = set(RewardParams.__dataclass_fields__)
    filtered = {key: value for key, value in reward_raw.items() if key in allowed}
    return RewardParams(**filtered)


class AllianceMarketActionSpace:
    """Discrete lattice over the normalized continuous alliance market action."""

    def __init__(
        self,
        *,
        price_min_yuan_mwh: float,
        price_max_yuan_mwh: float,
        n_bins: int = 5,
        min_bound_mw: float = 1e-6,
    ) -> None:
        self.price_min_yuan_mwh = float(price_min_yuan_mwh)
        self.price_max_yuan_mwh = float(price_max_yuan_mwh)
        self.n_bins = max(2, int(n_bins))
        self.min_bound_mw = max(0.0, float(min_bound_mw))
        self.norm_grid = np.linspace(-1.0, 1.0, self.n_bins)
        self.n_actions = int(self.n_bins**4)

    @property
    def action_dim(self) -> int:
        return 4

    def contains(self, action_index: int) -> bool:
        return 0 <= int(action_index) < self.n_actions

    def sample(self, rng=None) -> int:
        if rng is None:
            rng = np.random.default_rng()
        return int(rng.integers(0, self.n_actions))

    def sample_continuous(self, rng=None) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()
        return np.asarray(rng.uniform(-1.0, 1.0, size=self.action_dim), dtype=np.float32)

    def index_to_norms(self, action_index: int) -> tuple[float, float, float, float]:
        action_index = int(action_index)
        if not self.contains(action_index):
            raise IndexError(f"alliance action_index {action_index} out of range [0, {self.n_actions - 1}].")
        idxs: list[int] = []
        value = action_index
        for _ in range(4):
            value, rem = divmod(value, self.n_bins)
            idxs.append(int(rem))
        sell_price_idx, sell_quantity_idx, buy_price_idx, buy_quantity_idx = idxs
        return (
            float(self.norm_grid[sell_price_idx]),
            float(self.norm_grid[sell_quantity_idx]),
            float(self.norm_grid[buy_price_idx]),
            float(self.norm_grid[buy_quantity_idx]),
        )

    def _price_from_norm(self, norm_value: float) -> float:
        frac = (float(norm_value) + 1.0) / 2.0
        return float(self.price_min_yuan_mwh + frac * (self.price_max_yuan_mwh - self.price_min_yuan_mwh))

    @staticmethod
    def _ratio_from_norm(norm_value: float) -> float:
        return float((float(norm_value) + 1.0) / 2.0)

    def decode_norms(
        self,
        norms: list[float] | tuple[float, float, float, float] | np.ndarray,
        resource_row: pd.Series | dict,
        fallback_line_capacity_mw: float,
    ) -> dict[str, float | str]:
        values = np.asarray(norms, dtype=float).reshape(-1)
        if values.size != self.action_dim:
            raise ValueError(f"alliance continuous action must have shape ({self.action_dim},), got {values.shape}.")
        sell_price_norm, sell_quantity_norm, buy_price_norm, buy_quantity_norm = [
            float(np.clip(value, -1.0, 1.0)) for value in values
        ]
        line_capacity = max(0.0, _as_float(resource_row, "line_capacity_mw", fallback_line_capacity_mw))
        re_forecast = max(0.0, _as_float(resource_row, "re_forecast_mw", 0.0))
        load_forecast = max(0.0, _as_float(resource_row, "industrial_load_forecast_mw", 0.0))

        max_surplus_offer_forecast = min(line_capacity, max(re_forecast - load_forecast, 0.0))
        surplus_offer_bound_mode = "forecast_surplus"
        if max_surplus_offer_forecast <= self.min_bound_mw:
            max_surplus_offer_forecast = line_capacity
            surplus_offer_bound_mode = "line_capacity_fallback"

        max_purchase_need_forecast = min(load_forecast, max(load_forecast - re_forecast, 0.0))
        purchase_bound_mode = "forecast_shortfall"
        if max_purchase_need_forecast <= self.min_bound_mw:
            max_purchase_need_forecast = load_forecast
            purchase_bound_mode = "industrial_load_fallback"

        sell_quantity_ratio = self._ratio_from_norm(sell_quantity_norm)
        buy_quantity_ratio = self._ratio_from_norm(buy_quantity_norm)
        return {
            "sell_price_norm": float(sell_price_norm),
            "sell_quantity_norm": float(sell_quantity_norm),
            "buy_price_norm": float(buy_price_norm),
            "buy_quantity_norm": float(buy_quantity_norm),
            "sell_price_yuan_mwh": self._price_from_norm(sell_price_norm),
            "sell_quantity_ratio": float(sell_quantity_ratio),
            "sell_quantity_mw": float(sell_quantity_ratio * max_surplus_offer_forecast),
            "buy_price_yuan_mwh": self._price_from_norm(buy_price_norm),
            "buy_quantity_ratio": float(buy_quantity_ratio),
            "buy_quantity_mw": float(buy_quantity_ratio * max_purchase_need_forecast),
            "max_surplus_offer_forecast": float(max_surplus_offer_forecast),
            "max_purchase_need_forecast": float(max_purchase_need_forecast),
            "surplus_offer_bound_mode": surplus_offer_bound_mode,
            "purchase_bound_mode": purchase_bound_mode,
        }

    def decode(self, action_index: int, resource_row: pd.Series | dict, fallback_line_capacity_mw: float) -> dict[str, float | str]:
        info = self.decode_norms(self.index_to_norms(action_index), resource_row, fallback_line_capacity_mw)
        info["action_index"] = int(action_index)
        info["action_mode"] = "discrete"
        return info

    def decode_continuous(
        self,
        action: list[float] | tuple[float, float, float, float] | np.ndarray,
        resource_row: pd.Series | dict,
        fallback_line_capacity_mw: float,
    ) -> dict[str, float | str]:
        info = self.decode_norms(action, resource_row, fallback_line_capacity_mw)
        info["action_index"] = -1
        info["action_mode"] = "continuous"
        return info

    def decode_action(
        self,
        action: int | list[float] | tuple[float, float, float, float] | np.ndarray,
        resource_row: pd.Series | dict,
        fallback_line_capacity_mw: float,
    ) -> dict[str, float | str]:
        arr = np.asarray(action)
        if arr.ndim > 0 and arr.size > 1:
            return self.decode_continuous(arr.astype(float), resource_row, fallback_line_capacity_mw)
        return self.decode(int(action), resource_row, fallback_line_capacity_mw)


def validate_observation_privacy(observations: dict[str, dict[str, float]]) -> None:
    for agent_id, obs in observations.items():
        fields = set(obs)
        if agent_id.startswith("alliance_"):
            forbidden = fields & ALLIANCE_FORBIDDEN_OBSERVATION_FIELDS
            if forbidden:
                raise ValueError(f"{agent_id} observation contains forbidden fields: {sorted(forbidden)}")
        elif agent_id.startswith("thermal_"):
            forbidden = fields & THERMAL_FORBIDDEN_OBSERVATION_FIELDS
            if forbidden:
                raise ValueError(f"{agent_id} observation contains forbidden fields: {sorted(forbidden)}")


class MultiAgentCarbonElectricityEnv:
    """Parallel-style heterogeneous carbon-electricity market environment."""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG_PATH, seed: int | None = None) -> None:
        self.config_path = _resolve_path(config_path)
        self.config = _load_yaml(self.config_path)
        self.environment_config = dict(self.config.get("environment", {}))
        self.action_mode = str(self.environment_config.get("action_mode", "discrete")).lower()
        self.market_scope_config = dict(self.config.get("market_scope", {}))
        self.market_scope_mode = str(
            self.market_scope_config.get("mode", "self_contained_agent_market")
        )
        self.use_shanxi_da_price = bool(self.market_scope_config.get("use_shanxi_da_price", False))
        self.use_shanxi_da_cleared_quantity = bool(
            self.market_scope_config.get("use_shanxi_da_cleared_quantity", False)
        )
        self.use_external_background_demand = bool(
            self.market_scope_config.get("use_external_background_demand", False)
        )
        self.external_background_demand_mw = float(
            self.market_scope_config.get("external_background_demand_mw", 0.0)
        )
        self.use_shanxi_features = bool(self.market_scope_config.get("use_shanxi_features", False))
        if self.environment_config.get("market_coupling_mode") != "baseline_replacement":
            raise ValueError("MultiAgentCarbonElectricityEnv requires market_coupling_mode=baseline_replacement.")
        if self.market_scope_mode != "self_contained_agent_market":
            raise ValueError("Only market_scope.mode='self_contained_agent_market' is supported by this env.")
        if self.use_shanxi_da_price or self.use_shanxi_da_cleared_quantity:
            raise ValueError("Default self-contained market must not use Shanxi da_price or da_cleared_quantity.")

        green_cfg = self.config.get("green_direct_alliances", {})
        self.green_config_path = _resolve_path(green_cfg.get("config_path", "shell/configs/multi_agent_green_direct_calibrated.yaml"))
        self.resource_path = _resolve_path(green_cfg.get("resource_path", "data/green_direct_alliance_resources.csv"))
        self.alliance_configs = load_alliance_configs(self.green_config_path)
        self.alliance_by_id = {cfg.alliance_id: cfg for cfg in self.alliance_configs}

        self.thermal_configs = load_thermal_agent_configs(self.config_path)
        self.thermal_by_id = {cfg.agent_id: cfg for cfg in self.thermal_configs}
        self.thermal_params = {cfg.agent_id: cfg.to_market_params() for cfg in self.thermal_configs}

        n_green = int(self.environment_config.get("n_green_direct_agents", len(self.alliance_configs)))
        n_thermal = int(self.environment_config.get("n_thermal_agents", len(self.thermal_configs)))
        if n_green != len(self.alliance_configs):
            raise ValueError(f"n_green_direct_agents={n_green} must equal alliance count={len(self.alliance_configs)}.")
        if n_thermal != len(self.thermal_configs):
            raise ValueError(f"n_thermal_agents={n_thermal} must equal thermal agent count={len(self.thermal_configs)}.")

        market_cfg = dict(self.config.get("market", {}))
        self.dt_hours = float(market_cfg.get("dt_hours", 0.25))
        self.market_model = MarketModel(
            price_cap_yuan_mwh=float(market_cfg.get("price_cap_yuan_mwh", 1500.0)),
            settlement_mode=str(market_cfg.get("settlement_mode", "uniform_price")),
            tie_break=str(market_cfg.get("tie_break", "pro_rata")),
            dt_hours=self.dt_hours,
        )

        self.reward_params = _reward_params_from_green_config(self.green_config_path, self.config.get("reward", {}))
        self.network_config = load_network_config_from_alliances(self.alliance_configs)
        self.internal_dispatch_optimizer = GreenDirectInternalDispatchOptimizer(network_config=self.network_config)
        self.rng = np.random.default_rng(seed)

        if not self.resource_path.exists():
            self._generate_missing_resource_file()
        raw_resource_df = pd.read_csv(self.resource_path)
        raw_resource_df["datetime"] = pd.to_datetime(raw_resource_df["datetime"])
        self.scenario_generator = CarbonElectricityScenarioGenerator.from_config(self.config)
        self.state_df = self.scenario_generator.generate(raw_resource_df)
        self.price_df = pd.DataFrame()
        self.resource_df = self._remap_resources_to_scenario(raw_resource_df, self.state_df)
        self.resource_df["datetime"] = pd.to_datetime(self.resource_df["datetime"])
        self.resource_index = self.resource_df.set_index(["datetime", "alliance_id"]).sort_index()
        self.state_df["datetime"] = pd.to_datetime(self.state_df["datetime"])
        self.state_by_datetime = self.state_df.set_index("datetime").sort_index()
        self.timeline = self._build_timeline()
        self.public_observation_columns = list(SELF_CONTAINED_PUBLIC_OBSERVATION_COLUMNS)
        if self.use_shanxi_features:
            self.public_observation_columns.extend(SHANXI_PUBLIC_FEATURE_COLUMNS)

        action_cfg = dict(self.config.get("action_space", {}))
        self.alliance_action_space = AllianceMarketActionSpace(
            price_min_yuan_mwh=float(action_cfg.get("alliance_price_min_yuan_mwh", market_cfg.get("price_min_yuan_mwh", 0.0))),
            price_max_yuan_mwh=float(action_cfg.get("alliance_price_max_yuan_mwh", market_cfg.get("price_cap_yuan_mwh", 1500.0))),
            n_bins=int(action_cfg.get("alliance_norm_bins", 5)),
            min_bound_mw=float(action_cfg.get("alliance_min_bound_mw", 1e-6)),
        )
        self.thermal_action_space = ThermalActionSpace(
            markup_min=float(action_cfg.get("thermal_markup_min_yuan_mwh", -20.0)),
            markup_max=float(action_cfg.get("thermal_markup_max_yuan_mwh", 300.0)),
            markup_norm_grid=list(action_cfg.get("thermal_markup_norm_grid", [-1.0, -0.5, 0.0, 0.5, 1.0])),
            quantity_ratio_norm_grid=list(action_cfg.get("thermal_quantity_ratio_norm_grid", [-1.0, -0.5, 0.0, 0.5, 1.0])),
        )
        self.action_spaces = {
            **{cfg.agent_id: self.thermal_action_space for cfg in self.thermal_configs},
            **{cfg.alliance_id: self.alliance_action_space for cfg in self.alliance_configs},
        }
        self.agents = [cfg.agent_id for cfg in self.thermal_configs] + [cfg.alliance_id for cfg in self.alliance_configs]

        self.step_index = 0
        self.mode = "train"
        self.episode_length = 1
        self.train_start_indices: list[int] = [0]
        self.eval_start_indices: list[int] = [0]
        self.storage_state = {
            cfg.alliance_id: {
                "storage_soc_mwh": cfg.storage_soc_init_mwh,
                "storage_green_mwh": cfg.storage_soc_init_mwh,
                "storage_grid_mwh": 0.0,
            }
            for cfg in self.alliance_configs
        }
        self.prev_alliance = {cfg.alliance_id: self._blank_alliance_prev() for cfg in self.alliance_configs}
        self.prev_thermal = {cfg.agent_id: self._blank_thermal_prev() for cfg in self.thermal_configs}
        self.prev_market = self._blank_market_prev()
        self.prev_global_market = self._blank_global_market_prev()
        self.prev_system_summary = self._blank_system_summary_prev()

    def configure_episode_splits(self, episode_length: int, eval_fraction: float = 0.2) -> None:
        """Prepare random train starts and fixed evaluation starts on disjoint time ranges."""
        episode_length = max(1, int(episode_length))
        self.episode_length = episode_length
        max_start = max(0, len(self.timeline) - episode_length - 1)
        split_time_index = int(len(self.timeline) * (1.0 - float(eval_fraction)))
        train_max_start = max(0, min(max_start, split_time_index - episode_length))
        eval_min_start = max(0, min(max_start, split_time_index))
        self.train_start_indices = list(range(0, train_max_start + 1)) or [0]
        self.eval_start_indices = list(range(eval_min_start, max_start + 1)) or [max_start]

    def _choose_start_index(self, mode: str, start_mode: str, episode_index: int = 0) -> int:
        if mode == "eval":
            starts = self.eval_start_indices or [0]
            if start_mode == "fixed_last_period":
                offset = int(episode_index) * max(1, int(self.episode_length))
                return int(starts[max(0, len(starts) - 1 - offset)])
            if start_mode == "fixed_cycle":
                return int(starts[int(episode_index) % len(starts)])
            if start_mode == "random":
                return int(self.rng.choice(starts))
            return int(starts[0])

        starts = self.train_start_indices or [0]
        if start_mode in {"random", "random_train"}:
            return int(self.rng.choice(starts))
        if start_mode == "fixed_cycle":
            return int(starts[int(episode_index) % len(starts)])
        return int(starts[0])

    def _generate_missing_resource_file(self) -> None:
        seed_state = CarbonElectricityScenarioGenerator.from_config(self.config).generate()
        seed_state = seed_state.copy()
        seed_state["da_cleared_quantity"] = 1e6
        seed_state["da_price_lag_1d_same_slot"] = 300.0
        seed_state["da_price_lag_7d_mean_same_slot"] = 300.0
        seed_state["da_price_lag_7d_std_same_slot"] = 0.0
        self.resource_path.parent.mkdir(parents=True, exist_ok=True)
        load_or_generate_alliance_resources(
            seed_state,
            self.alliance_configs,
            output_path=str(self.resource_path),
            allow_rescale=True,
            apply_calibration=True,
            calibration_mode="scale_re",
            storage_sizing_enabled=True,
        )

    def _remap_resources_to_scenario(self, resource_df: pd.DataFrame, scenario_df: pd.DataFrame) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        scenario = scenario_df[["datetime", "trade_date", "slot_96"]].reset_index(drop=True)
        n_steps = len(scenario)
        for cfg in self.alliance_configs:
            group = resource_df.loc[resource_df["alliance_id"] == cfg.alliance_id].sort_values(
                ["datetime", "slot_96"]
            )
            if group.empty:
                raise ValueError(f"No resource rows found for {cfg.alliance_id}.")
            repeats = int(np.ceil(n_steps / max(1, len(group))))
            tiled = pd.concat([group] * repeats, ignore_index=True).iloc[:n_steps].copy()
            tiled["datetime"] = scenario["datetime"].to_numpy()
            tiled["trade_date"] = scenario["trade_date"].to_numpy()
            tiled["slot_96"] = scenario["slot_96"].to_numpy(dtype=int)
            tiled["alliance_id"] = cfg.alliance_id
            tiled["agent_id"] = cfg.agent_id
            frames.append(tiled)
        return pd.concat(frames, ignore_index=True).sort_values(["datetime", "alliance_id"]).reset_index(drop=True)

    def _build_timeline(self) -> list[pd.Timestamp]:
        resource_counts = self.resource_df.groupby("datetime")["alliance_id"].nunique()
        complete_resource_times = set(resource_counts[resource_counts == len(self.alliance_configs)].index)
        state_times = set(self.state_by_datetime.index)
        timeline = sorted(state_times & complete_resource_times)
        if len(timeline) < 2:
            raise ValueError("Need at least two aligned market/resource timesteps for the environment.")
        return [pd.Timestamp(ts) for ts in timeline]

    @staticmethod
    def _blank_alliance_prev() -> dict[str, float]:
        return {
            "prev_sell_price": 0.0,
            "prev_sell_quantity": 0.0,
            "prev_buy_price": 0.0,
            "prev_buy_quantity": 0.0,
            "prev_cleared_spot_mw": 0.0,
            "prev_cleared_purchase_mw": 0.0,
            "prev_settlement_price": 0.0,
            "prev_export_net_profit": 0.0,
            "prev_actual_cbam_cost": 0.0,
            "prev_green_power_share": 0.0,
            "prev_policy_violation_penalty": 0.0,
            "prev_reward": 0.0,
        }

    @staticmethod
    def _blank_thermal_prev() -> dict[str, float]:
        return {
            "prev_bid_price": 0.0,
            "prev_offered_quantity": 0.0,
            "prev_cleared_quantity": 0.0,
            "prev_profit": 0.0,
            "prev_carbon_cost": 0.0,
            "prev_reward": 0.0,
        }

    @staticmethod
    def _blank_market_prev() -> dict[str, float]:
        return {
            "previous_clearing_price": 0.0,
            "previous_market_carbon_intensity": 0.0,
            "previous_price_cap_hit": 0.0,
        }

    @staticmethod
    def _blank_global_market_prev() -> dict[str, float]:
        return {
            "clearing_price": 0.0,
            "total_cleared_mw": 0.0,
            "total_supply_bid_mw": 0.0,
            "total_demand_bid_mw": 0.0,
            "market_carbon_intensity": 0.0,
            "price_cap_hit": 0.0,
            "supply_demand_ratio": 0.0,
        }

    @staticmethod
    def _blank_system_summary_prev() -> dict[str, float]:
        return {
            "total_thermal_generation": 0.0,
            "total_thermal_profit": 0.0,
            "total_alliance_spot_sell": 0.0,
            "total_alliance_purchase": 0.0,
            "total_cbam_cost": 0.0,
            "total_export_net_profit": 0.0,
            "total_policy_violation_penalty": 0.0,
        }

    def _current_time(self) -> pd.Timestamp:
        return self.timeline[min(self.step_index, len(self.timeline) - 1)]

    def _public_row(self) -> pd.Series:
        return self.state_by_datetime.loc[self._current_time()]

    def _resource_row(self, alliance_id: str) -> pd.Series:
        return self.resource_index.loc[(self._current_time(), alliance_id)]

    def _resource_day(self, alliance_id: str, timestamp: pd.Timestamp) -> pd.DataFrame:
        trade_date = pd.Timestamp(timestamp).normalize()
        group = self.resource_df.loc[
            (self.resource_df["alliance_id"] == alliance_id)
            & (self.resource_df["datetime"].dt.normalize() == trade_date)
        ].copy()
        if group.empty:
            return pd.DataFrame([self._resource_row(alliance_id).to_dict()])
        return group.sort_values("slot_96")

    def _public_observation(self, row: pd.Series) -> dict[str, float]:
        obs: dict[str, float] = {}
        for col in self.public_observation_columns:
            obs[col] = _as_float(row, col, 0.0)
        obs.update({key: float(value) for key, value in self.prev_market.items()})
        return obs

    def _thermal_marginal_cost_estimate(self, cfg: ThermalAgentConfig) -> float:
        bid = build_thermal_bid_from_params(cfg.to_market_params(), quantity_mw=cfg.q_max_mw, markup_yuan_mwh=0.0)
        return float(bid.marginal_cost_yuan_mwh or 0.0)

    def _thermal_carbon_marginal_cost_estimate(self, cfg: ThermalAgentConfig) -> float:
        params = cfg.to_market_params()
        quantity_mwh = max(float(cfg.q_max_mw) * self.dt_hours, 1e-9)
        emission_rate = (2.0 * params.alpha * quantity_mwh + params.beta) / max(self.dt_hours, 1e-9)
        excess_rate = max(emission_rate - params.carbon_quota_omega_tco2_per_mwh, 0.0)
        return float(excess_rate * params.cn_carbon_price_yuan_per_tco2)

    def _build_observations(self) -> dict[str, dict[str, float]]:
        public = self._public_observation(self._public_row())
        observations: dict[str, dict[str, float]] = {}

        for cfg in self.thermal_configs:
            prev = self.prev_thermal[cfg.agent_id]
            observations[cfg.agent_id] = {
                **public,
                "q_max_scaled": float(cfg.q_max_mw),
                "q_min_scaled": float(cfg.q_min_mw),
                "own_marginal_cost_estimate": self._thermal_marginal_cost_estimate(cfg),
                "own_carbon_marginal_cost_estimate": self._thermal_carbon_marginal_cost_estimate(cfg),
                **{key: float(value) for key, value in prev.items()},
            }

        for cfg in self.alliance_configs:
            resource = self._resource_row(cfg.alliance_id)
            prev = self.prev_alliance[cfg.alliance_id]
            observations[cfg.alliance_id] = {
                **public,
                "re_forecast_mw": _as_float(resource, "re_forecast_mw", 0.0),
                "industrial_load_forecast_mw": _as_float(resource, "industrial_load_forecast_mw", 0.0),
                "line_capacity_mw": _as_float(resource, "line_capacity_mw", cfg.line_capacity_mw),
                "storage_soc_mwh": float(self.storage_state[cfg.alliance_id]["storage_soc_mwh"]),
                **{key: float(value) for key, value in prev.items()},
            }

        validate_observation_privacy(observations)
        return observations

    def get_global_state(self) -> np.ndarray:
        observations = self._build_observations()
        values: list[float] = []
        for agent_id in self.agents:
            obs = observations[agent_id]
            values.extend(float(obs[key]) for key in obs)
        values.extend(float(self.prev_global_market[key]) for key in self._blank_global_market_prev())
        values.extend(float(self.prev_system_summary[key]) for key in self._blank_system_summary_prev())
        return np.asarray(values, dtype=np.float32)

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[dict[str, dict[str, float]], dict[str, dict]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        self.mode = str(options.get("mode", self.mode))
        if "start_index" in options:
            self.step_index = int(options["start_index"])
        else:
            self.step_index = self._choose_start_index(
                self.mode,
                str(options.get("start_mode", "random_train" if self.mode == "train" else "fixed_last_period")),
                int(options.get("episode_index", 0)),
            )
        self.step_index = max(0, min(self.step_index, len(self.timeline) - 2))
        storage_soc_fraction = options.get("storage_soc_fraction")
        if storage_soc_fraction is None:
            self.storage_state = {
                cfg.alliance_id: {
                    "storage_soc_mwh": cfg.storage_soc_init_mwh,
                    "storage_green_mwh": cfg.storage_soc_init_mwh,
                    "storage_grid_mwh": 0.0,
                }
                for cfg in self.alliance_configs
            }
        else:
            fraction = max(0.0, min(1.0, float(storage_soc_fraction)))
            self.storage_state = {
                cfg.alliance_id: {
                    "storage_soc_mwh": cfg.storage_energy_mwh * fraction,
                    "storage_green_mwh": cfg.storage_energy_mwh * fraction,
                    "storage_grid_mwh": 0.0,
                }
                for cfg in self.alliance_configs
            }
        self.prev_alliance = {cfg.alliance_id: self._blank_alliance_prev() for cfg in self.alliance_configs}
        self.prev_thermal = {cfg.agent_id: self._blank_thermal_prev() for cfg in self.thermal_configs}
        self.prev_market = self._blank_market_prev()
        self.prev_global_market = self._blank_global_market_prev()
        self.prev_system_summary = self._blank_system_summary_prev()
        observations = self._build_observations()
        infos = {
            agent_id: {
                "agent_id": agent_id,
                "agent_type": "thermal" if agent_id.startswith("thermal_") else "green_direct_alliance",
                "timestamp": self._current_time(),
            }
            for agent_id in self.agents
        }
        return observations, infos

    def sample_actions(self) -> dict[str, int]:
        actions: dict[str, int] = {}
        for cfg in self.thermal_configs:
            actions[cfg.agent_id] = self.thermal_action_space.sample(self.rng)
        for cfg in self.alliance_configs:
            actions[cfg.alliance_id] = int(self.rng.integers(0, self.alliance_action_space.n_actions))
        return actions

    def sample_continuous_actions(self) -> dict[str, np.ndarray]:
        actions: dict[str, np.ndarray] = {}
        for cfg in self.thermal_configs:
            actions[cfg.agent_id] = np.asarray(self.thermal_action_space.sample_continuous(self.rng), dtype=np.float32)
        for cfg in self.alliance_configs:
            actions[cfg.alliance_id] = self.alliance_action_space.sample_continuous(self.rng)
        return actions

    @staticmethod
    def _is_vector_action(action: Any) -> bool:
        arr = np.asarray(action)
        return bool(arr.ndim > 0 and arr.size > 1)

    @staticmethod
    def _validate_continuous_action(action: Any, *, expected_dim: int, agent_id: str) -> None:
        arr = np.asarray(action, dtype=float).reshape(-1)
        if arr.size != int(expected_dim):
            raise ValueError(f"{agent_id} continuous action must have length {expected_dim}, got {arr.size}.")
        if not np.isfinite(arr).all():
            raise ValueError(f"{agent_id} continuous action contains non-finite values: {arr}.")

    def _validate_actions(self, actions: dict[str, Any]) -> None:
        missing = set(self.agents) - set(actions)
        if missing:
            raise ValueError(f"Missing actions for agents: {sorted(missing)}")
        for cfg in self.thermal_configs:
            action = actions[cfg.agent_id]
            if self._is_vector_action(action):
                self._validate_continuous_action(
                    action,
                    expected_dim=self.thermal_action_space.action_dim,
                    agent_id=cfg.agent_id,
                )
            elif not self.thermal_action_space.contains(int(action)):
                raise ValueError(f"{cfg.agent_id} action out of range: {action}")
        for cfg in self.alliance_configs:
            action = actions[cfg.alliance_id]
            if self._is_vector_action(action):
                self._validate_continuous_action(
                    action,
                    expected_dim=self.alliance_action_space.action_dim,
                    agent_id=cfg.alliance_id,
                )
            elif not (0 <= int(action) < self.alliance_action_space.n_actions):
                raise ValueError(f"{cfg.alliance_id} action out of range: {action}")

    def step(
        self,
        actions: dict[str, Any],
    ) -> tuple[dict[str, dict[str, float]], dict[str, float], dict[str, bool], dict[str, bool], dict[str, dict]]:
        self._validate_actions(actions)
        timestamp = self._current_time()
        public_row = self._public_row()
        base_demand_mw = (
            float(self.external_background_demand_mw)
            if self.use_external_background_demand
            else 0.0
        )

        supply_bids: list[BidSegment] = []
        demand_bids: list[BidSegment] = []
        feasibility_infos: dict[str, dict] = {}
        alliance_action_info: dict[str, dict] = {}
        thermal_action_info: dict[str, dict] = {}

        for cfg in self.alliance_configs:
            raw_action = actions[cfg.alliance_id]
            resource_row = self._resource_row(cfg.alliance_id)
            action_info = self.alliance_action_space.decode_action(raw_action, resource_row, cfg.line_capacity_mw)
            baseline_grid_purchase_mw = max(
                0.0,
                _as_float(
                    resource_row,
                    "baseline_grid_purchase_mw",
                    _as_float(resource_row, "industrial_load_forecast_mw", 0.0),
                ),
            )
            buy_quantity_mw = float(action_info["buy_quantity_mw"])
            sell_quantity_mw = float(action_info["sell_quantity_mw"])
            re_forecast_mw = max(0.0, _as_float(resource_row, "re_forecast_mw", 0.0))
            load_forecast_mw = max(0.0, _as_float(resource_row, "industrial_load_forecast_mw", 0.0))
            forecast_direct_supply_mw = min(load_forecast_mw, re_forecast_mw, float(cfg.line_capacity_mw))
            market_purchase_need_mw = max(load_forecast_mw - forecast_direct_supply_mw, 0.0)
            purchase_bid_quantity_mw = min(buy_quantity_mw, market_purchase_need_mw)
            market_baseline_for_clearing = 0.0 if self.market_scope_mode == "self_contained_agent_market" else baseline_grid_purchase_mw
            feasibility_infos[cfg.alliance_id] = {
                "baseline_grid_purchase_mw": float(market_baseline_for_clearing),
                "market_purchase_mw": float(purchase_bid_quantity_mw),
                "market_demand_reduction_mw": float(0.0 if self.market_scope_mode == "self_contained_agent_market" else baseline_grid_purchase_mw - purchase_bid_quantity_mw),
                "safe_spot_sell_mw": float(sell_quantity_mw),
            }
            alliance_action_info[cfg.alliance_id] = {
                **action_info,
                "baseline_grid_purchase_mw": float(baseline_grid_purchase_mw),
                "market_purchase_need_mw": float(market_purchase_need_mw),
                "purchase_bid_quantity_mw": float(purchase_bid_quantity_mw),
            }
            if sell_quantity_mw > 1e-9:
                supply_bids.append(
                    build_alliance_spot_bid(
                        cfg.alliance_id,
                        bid_price_yuan_mwh=float(action_info["sell_price_yuan_mwh"]),
                        safe_spot_sell_mw=sell_quantity_mw,
                        metadata={"timestamp": str(timestamp), "agent_role": "green_direct_spot_sell"},
                    )
                )
            if purchase_bid_quantity_mw > 1e-9:
                demand_bids.append(
                    build_alliance_purchase_bid(
                        cfg.alliance_id,
                        max_purchase_price_yuan_mwh=float(action_info["buy_price_yuan_mwh"]),
                        market_purchase_mw=purchase_bid_quantity_mw,
                        metadata={"timestamp": str(timestamp), "agent_role": "green_direct_market_purchase"},
                    )
                )

        for cfg in self.thermal_configs:
            raw_action = actions[cfg.agent_id]
            decoded = self.thermal_action_space.decode_action_with_info(raw_action, cfg)
            bid_price = float(decoded["bid_price_yuan_mwh"])
            offered_quantity_mw = float(decoded["offered_quantity_mw"])
            markup = float(decoded["markup_yuan_mwh"])
            thermal_action_info[cfg.agent_id] = {
                "action_index": int(decoded.get("action_index", -1)),
                "action_mode": str(decoded.get("action_mode", "discrete")),
                "bid_price": float(bid_price),
                "offered_quantity_mw": float(offered_quantity_mw),
                "markup_yuan_mwh": float(markup),
                "markup_norm": float(decoded["markup_norm"]),
                "quantity_ratio_norm": float(decoded["quantity_ratio_norm"]),
                "quantity_ratio": float(decoded["quantity_ratio"]),
            }
            if offered_quantity_mw > 1e-9:
                supply_bids.append(
                    build_thermal_bid_from_params(
                        cfg.to_market_params(),
                        quantity_mw=offered_quantity_mw,
                        markup_yuan_mwh=markup,
                    )
                )

        market_result = self.market_model.clear_market_by_bid_curve(
            supply_bids=supply_bids,
            demand_bids=demand_bids,
            base_demand_mw=base_demand_mw,
            alliance_feasibility_infos=feasibility_infos,
            thermal_params=self.thermal_params,
        )

        rewards: dict[str, float] = {}
        infos: dict[str, dict] = {}

        for cfg in self.thermal_configs:
            agent_id = cfg.agent_id
            market_info = market_result.info["thermal_agent_info"].get(agent_id, {})
            reward = float(market_info.get("profit", 0.0))
            rewards[agent_id] = reward
            action_info = thermal_action_info[agent_id]
            infos[agent_id] = {
                "agent_id": agent_id,
                "agent_type": "thermal",
                "timestamp": timestamp,
                **action_info,
                "cleared_mw": float(market_info.get("cleared_mw", 0.0)),
                "revenue": float(market_info.get("revenue", 0.0)),
                "generation_cost": float(market_info.get("generation_cost", 0.0)),
                "carbon_cost": float(market_info.get("carbon_cost", 0.0)),
                "carbon_emission_tco2": float(market_info.get("carbon_emission_tco2", 0.0)),
                "carbon_quota_tco2": float(market_info.get("carbon_quota_tco2", 0.0)),
                "profit": reward,
                "reward": reward,
            }
            self.prev_thermal[agent_id] = {
                "prev_bid_price": action_info["bid_price"],
                "prev_offered_quantity": action_info["offered_quantity_mw"],
                "prev_cleared_quantity": infos[agent_id]["cleared_mw"],
                "prev_profit": reward,
                "prev_carbon_cost": infos[agent_id]["carbon_cost"],
                "prev_reward": reward,
            }

        for cfg in self.alliance_configs:
            agent_id = cfg.alliance_id
            alliance_market_info = dict(market_result.info["alliance_market_info"].get(agent_id, {}))
            action_info = alliance_action_info[agent_id]
            cleared_spot_mw_market = float(alliance_market_info.get("cleared_spot_mw", 0.0))
            cleared_purchase_mw_market = float(alliance_market_info.get("cleared_market_purchase_mw", 0.0))
            dispatch_market_info = {
                **alliance_market_info,
                "slot_96": int(_as_float(public_row, "slot_96", 0.0)),
                "settlement_price": float(alliance_market_info.get("settlement_price", market_result.clearing_price_yuan_mwh)),
                "market_purchase_price": float(
                    alliance_market_info.get("market_purchase_price", market_result.clearing_price_yuan_mwh)
                ),
                "market_carbon_intensity_tco2_per_mwh": float(market_result.market_carbon_intensity_tco2_per_mwh),
                "cleared_spot_mw": cleared_spot_mw_market,
                "cleared_purchase_mw": cleared_purchase_mw_market,
                "sell_bid_quantity_mw": float(action_info["sell_quantity_mw"]),
                "buy_bid_quantity_mw": float(action_info["buy_quantity_mw"]),
                "purchase_bid_quantity_mw": float(action_info["purchase_bid_quantity_mw"]),
                "market_purchase_need_bid_mw": float(action_info["market_purchase_need_mw"]),
                "sell_price_yuan_mwh": float(action_info["sell_price_yuan_mwh"]),
                "buy_price_yuan_mwh": float(action_info["buy_price_yuan_mwh"]),
                "surplus_offer_bound_mode": str(action_info["surplus_offer_bound_mode"]),
                "purchase_bound_mode": str(action_info["purchase_bound_mode"]),
                "storage_state": self.storage_state[agent_id],
            }
            dispatch_result = self.internal_dispatch_optimizer.solve(
                alliance_config=cfg,
                resource_row_or_day=self._resource_day(agent_id, timestamp),
                market_info=dispatch_market_info,
                policy_params={},
                reward_params=self.reward_params,
                dt_hours=self.dt_hours,
            )
            reward_info = dict(dispatch_result.get("reward_info", {}))
            reward = float(dispatch_result["reward"])
            rewards[agent_id] = reward
            infos[agent_id] = {
                "agent_id": agent_id,
                "agent_type": "green_direct_alliance",
                "timestamp": timestamp,
                **action_info,
                "bid_price": float(action_info["sell_price_yuan_mwh"]),
                "requested_spot_sell_mw": float(action_info["sell_quantity_mw"]),
                "market_purchase_mw": float(action_info["purchase_bid_quantity_mw"]),
                "purchase_bid_quantity_mw": float(action_info["purchase_bid_quantity_mw"]),
                "market_purchase_need_bid_mw": float(action_info["market_purchase_need_mw"]),
                "cleared_market_purchase_mw": float(dispatch_result["day_ahead_purchase_mw"]),
                "market_cleared_spot_mw": cleared_spot_mw_market,
                "market_cleared_purchase_mw": cleared_purchase_mw_market,
                "settlement_price": float(alliance_market_info.get("settlement_price", 0.0)),
                "market_carbon_intensity_tco2_per_mwh": float(
                    alliance_market_info.get("market_carbon_intensity_tco2_per_mwh", 0.0)
                ),
                "reward": float(reward),
                "used_projection": bool(not dispatch_result.get("network_feasible", True)),
                "projection_reason": str(dispatch_result.get("binding_line_id", "")),
                **{
                    key: value
                    for key, value in dispatch_result.items()
                    if key not in {"reward_info", "reward", "timestamp"}
                },
                **reward_info,
            }
            self.storage_state[agent_id] = {
                "storage_soc_mwh": float(dispatch_result["storage_soc_next_mwh"]),
                "storage_green_mwh": float(dispatch_result.get("storage_green_mwh_next", 0.0)),
                "storage_grid_mwh": float(dispatch_result.get("storage_grid_mwh_next", 0.0)),
            }
            self.prev_alliance[agent_id] = {
                "prev_sell_price": float(action_info["sell_price_yuan_mwh"]),
                "prev_sell_quantity": float(action_info["sell_quantity_mw"]),
                "prev_buy_price": float(action_info["buy_price_yuan_mwh"]),
                "prev_buy_quantity": float(action_info["purchase_bid_quantity_mw"]),
                "prev_cleared_spot_mw": float(dispatch_result["cleared_spot_mw"]),
                "prev_cleared_purchase_mw": float(dispatch_result["day_ahead_purchase_mw"]),
                "prev_settlement_price": float(alliance_market_info.get("settlement_price", 0.0)),
                "prev_export_net_profit": float(reward_info["raw_export_net_profit"]),
                "prev_actual_cbam_cost": float(reward_info["actual_cbam_cost"]),
                "prev_green_power_share": float(reward_info["green_power_share"]),
                "prev_policy_violation_penalty": float(reward_info["policy_violation_penalty"]),
                "prev_reward": float(reward),
            }

        global_info = {
            "timestamp": timestamp,
            "market_scope_mode": self.market_scope_mode,
            "use_shanxi_data_for_clearing": False,
            "clearing_price": market_result.clearing_price_yuan_mwh,
            "adjusted_demand_mw": market_result.adjusted_demand_mw,
            "base_demand_mw": market_result.base_demand_mw,
            "total_demand_bid_mw": float(
                market_result.info.get("demand_adjustment", {}).get("total_explicit_demand_bid_mw", 0.0)
            ),
            "total_bid_supply_mw": market_result.total_bid_supply_mw,
            "total_supply_bid_mw": market_result.total_bid_supply_mw,
            "total_cleared_mw": market_result.total_cleared_mw,
            "unserved_energy_mw": market_result.unserved_energy_mw,
            "supply_demand_ratio": float(
                market_result.total_bid_supply_mw / max(market_result.adjusted_demand_mw, 1e-9)
            ),
            "price_cap_hit": bool(
                market_result.clearing_price_yuan_mwh >= market_result.price_cap_yuan_mwh - 1e-9
            ),
            "clearing_price_source": str(market_result.info.get("clearing_price_source", "")),
            "market_carbon_intensity_tco2_per_mwh": market_result.market_carbon_intensity_tco2_per_mwh,
            "market_carbon_intensity": market_result.market_carbon_intensity_tco2_per_mwh,
            "cleared_by_type": market_result.cleared_by_type,
        }
        infos["__global__"] = global_info
        self.prev_global_market = {
            "clearing_price": float(global_info["clearing_price"]),
            "total_cleared_mw": float(global_info["total_cleared_mw"]),
            "total_supply_bid_mw": float(global_info["total_supply_bid_mw"]),
            "total_demand_bid_mw": float(global_info["total_demand_bid_mw"]),
            "market_carbon_intensity": float(global_info["market_carbon_intensity"]),
            "price_cap_hit": 1.0 if bool(global_info["price_cap_hit"]) else 0.0,
            "supply_demand_ratio": float(global_info["supply_demand_ratio"]),
        }
        self.prev_system_summary = {
            "total_thermal_generation": float(
                sum(infos[cfg.agent_id].get("cleared_mw", 0.0) for cfg in self.thermal_configs)
            ),
            "total_thermal_profit": float(
                sum(infos[cfg.agent_id].get("profit", 0.0) for cfg in self.thermal_configs)
            ),
            "total_alliance_spot_sell": float(
                sum(infos[cfg.alliance_id].get("cleared_spot_mw", 0.0) for cfg in self.alliance_configs)
            ),
            "total_alliance_purchase": float(
                sum(infos[cfg.alliance_id].get("cleared_market_purchase_mw", 0.0) for cfg in self.alliance_configs)
            ),
            "total_cbam_cost": float(
                sum(infos[cfg.alliance_id].get("actual_cbam_cost", 0.0) for cfg in self.alliance_configs)
            ),
            "total_export_net_profit": float(
                sum(infos[cfg.alliance_id].get("export_net_profit", 0.0) for cfg in self.alliance_configs)
            ),
            "total_policy_violation_penalty": float(
                sum(infos[cfg.alliance_id].get("policy_violation_penalty", 0.0) for cfg in self.alliance_configs)
            ),
        }
        self.prev_market = {
            "previous_clearing_price": float(market_result.clearing_price_yuan_mwh),
            "previous_market_carbon_intensity": float(market_result.market_carbon_intensity_tco2_per_mwh),
            "previous_price_cap_hit": 1.0 if global_info["price_cap_hit"] else 0.0,
        }

        self.step_index += 1
        done = self.step_index >= len(self.timeline) - 1
        observations = self._build_observations()
        terminations = {agent_id: done for agent_id in self.agents}
        truncations = {agent_id: False for agent_id in self.agents}
        return observations, rewards, terminations, truncations, infos


def _run_smoke_test(config_path: str | Path, seed: int) -> None:
    env = MultiAgentCarbonElectricityEnv(config_path=config_path, seed=seed)
    start_index = 0
    resource_by_time = env.resource_df.groupby("datetime").agg(
        industrial_load_actual_mw=("industrial_load_actual_mw", "sum"),
        re_actual_mw=("re_actual_mw", "sum"),
    )
    for idx, timestamp in enumerate(env.timeline[:-10]):
        if timestamp in resource_by_time.index:
            row = resource_by_time.loc[timestamp]
            if float(row["industrial_load_actual_mw"]) > 0.0 and float(row["re_actual_mw"]) <= 1e-9:
                start_index = idx
                break
    observations, _infos = env.reset(seed=seed, options={"start_index": start_index, "storage_soc_fraction": 0.0})
    print("agent_ids:", env.agents)
    print("thermal_agents:", [cfg.agent_id for cfg in env.thermal_configs])
    print("alliance_agents:", [cfg.alliance_id for cfg in env.alliance_configs])
    print("thermal_observation_keys:", list(observations[env.thermal_configs[0].agent_id].keys()))
    print("alliance_observation_keys:", list(observations[env.alliance_configs[0].alliance_id].keys()))
    validate_observation_privacy(observations)

    step_rows: list[dict] = []
    episode_rewards = {agent_id: 0.0 for agent_id in env.agents}
    last_global: dict[str, Any] = {}

    for step in range(10):
        actions = env.sample_actions()
        observations, rewards, terminations, _truncations, infos = env.step(actions)
        validate_observation_privacy(observations)
        last_global = infos["__global__"]
        print(
            f"step={step} clearing_price={last_global['clearing_price']:.4f} "
            f"adjusted_demand={last_global['adjusted_demand_mw']:.4f} "
            f"carbon_intensity={last_global['market_carbon_intensity_tco2_per_mwh']:.4f}"
        )

        for agent_id in env.agents:
            episode_rewards[agent_id] += float(rewards[agent_id])
            info = infos[agent_id]
            row = {
                "step": step,
                "timestamp": last_global["timestamp"],
                "agent_id": agent_id,
                "agent_type": info["agent_type"],
                "reward": float(rewards[agent_id]),
                "clearing_price": last_global["clearing_price"],
                "adjusted_demand_mw": last_global["adjusted_demand_mw"],
                "market_carbon_intensity_tco2_per_mwh": last_global["market_carbon_intensity_tco2_per_mwh"],
            }
            if info["agent_type"] == "thermal":
                print(
                    f"  {agent_id}: reward={info['reward']:.4f}, profit={info['profit']:.4f}, "
                    f"cleared_mw={info['cleared_mw']:.4f}"
                )
                row.update(
                    {
                        "bid_price": info["bid_price"],
                        "offered_quantity_mw": info["offered_quantity_mw"],
                        "cleared_mw": info["cleared_mw"],
                        "profit": info["profit"],
                        "carbon_cost": info["carbon_cost"],
                        "carbon_emission_tco2": info["carbon_emission_tco2"],
                    }
                )
            else:
                print(
                    f"  {agent_id}: reward={info['reward']:.4f}, export_net_profit={info['export_net_profit']:.4f}, "
                    f"direct={info['direct_supply_mw']:.4f}, spot={info['cleared_spot_mw']:.4f}, "
                    f"purchase_bid={info['market_purchase_mw']:.4f}, "
                    f"cleared_purchase={info['cleared_market_purchase_mw']:.4f}, "
                    f"self_use={info['self_consumption_ratio']:.4f}, "
                    f"green_share={info['policy_green_power_share']:.4f}, "
                    f"export_ratio={info['grid_export_ratio']:.4f}"
                )
                row.update(
                    {
                        "bid_price": info["bid_price"],
                        "requested_spot_sell_mw": info["requested_spot_sell_mw"],
                        "safe_spot_sell_mw": info["safe_spot_sell_mw"],
                        "cleared_spot_mw": info["cleared_spot_mw"],
                        "market_purchase_mw": info["market_purchase_mw"],
                        "cleared_market_purchase_mw": info["cleared_market_purchase_mw"],
                        "direct_supply_mw": info["direct_supply_mw"],
                        "curtailment_mw": info["curtailment_mw"],
                        "actual_cbam_cost": info["actual_cbam_cost"],
                        "green_power_share": info["green_power_share"],
                        "policy_green_power_share": info["policy_green_power_share"],
                        "re_generation_mwh": info["re_generation_mwh"],
                        "self_consumed_green_mwh": info["self_consumed_green_mwh"],
                        "green_electricity_consumed_mwh": info["green_electricity_consumed_mwh"],
                        "enterprise_total_electricity_mwh": info["enterprise_total_electricity_mwh"],
                        "green_power_share_min": info["green_power_share_min"],
                        "green_power_share_shortfall_mwh": info["green_power_share_shortfall_mwh"],
                        "self_consumption_ratio": info["self_consumption_ratio"],
                        "self_consumption_ratio_min": info["self_consumption_ratio_min"],
                        "self_consumption_shortfall_mwh": info["self_consumption_shortfall_mwh"],
                        "grid_export_ratio": info["grid_export_ratio"],
                        "grid_export_ratio_max": info["grid_export_ratio_max"],
                        "grid_export_excess_mwh": info["grid_export_excess_mwh"],
                        "policy_constraint_penalty": info["policy_constraint_penalty"],
                        "policy_constraints_satisfied": info["policy_constraints_satisfied"],
                        "export_net_profit": info["export_net_profit"],
                    }
                )
            step_rows.append(row)
        if all(terminations.values()):
            break

    schema = {
        "thermal_agents": [cfg.agent_id for cfg in env.thermal_configs],
        "green_direct_alliance_agents": [cfg.alliance_id for cfg in env.alliance_configs],
        "thermal_observation_keys": list(observations[env.thermal_configs[0].agent_id].keys()),
        "alliance_observation_keys": list(observations[env.alliance_configs[0].alliance_id].keys()),
        "thermal_n_actions": env.thermal_action_space.n_actions,
        "alliance_n_actions": env.alliance_action_space.n_actions,
        "privacy_check_passed": True,
    }
    summary_rows = [
        {
            "agent_id": agent_id,
            "agent_type": "thermal" if agent_id.startswith("thermal_") else "green_direct_alliance",
            "episode_reward": reward,
        }
        for agent_id, reward in episode_rewards.items()
    ]

    GREEN_DIRECT_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(step_rows).to_csv(SMOKE_STEP_LOG_PATH, index=False)
    pd.DataFrame(summary_rows).to_csv(SMOKE_EPISODE_SUMMARY_PATH, index=False)
    with SMOKE_SCHEMA_PATH.open("w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2, ensure_ascii=False)
    plot_agent_reward_curves(
        pd.DataFrame(step_rows),
        output_path=SMOKE_REWARD_CURVE_PATH,
        curve_csv_path=SMOKE_REWARD_CURVE_CSV_PATH,
        smoothing_window=3,
        reward_scale=1000.0,
        title="Heterogeneous Agent Reward Curves",
    )

    print(f"Saved heterogeneous env smoke step log -> {SMOKE_STEP_LOG_PATH}")
    print(f"Saved heterogeneous env episode summary -> {SMOKE_EPISODE_SUMMARY_PATH}")
    print(f"Saved heterogeneous env observation schema -> {SMOKE_SCHEMA_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Heterogeneous carbon-electricity multi-agent environment.")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.smoke_test:
        _run_smoke_test(args.config, int(args.seed))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
