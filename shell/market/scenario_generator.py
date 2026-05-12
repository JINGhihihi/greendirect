from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CarbonElectricityScenarioGenerator:
    """Generate public state for the self-contained electricity-CBAM market.

    The generated public demand field is a forecast signal only. Market clearing
    demand is supplied separately by agents' demand bids plus optional external
    background demand.
    """

    n_days: int = 30
    steps_per_day: int = 96
    dt_hours: float = 0.25
    start_date: str = "2025-01-01"
    eu_carbon_price_yuan_per_tco2: float = 700.0
    cn_carbon_price_yuan_per_tco2: float = 60.0
    lambda_cbam: float = 1.0
    default_carbon_intensity_forecast: float = 0.75

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "CarbonElectricityScenarioGenerator":
        scenario = dict(config.get("scenario", {}) or {})
        carbon_market = dict(config.get("carbon_market", {}) or {})
        return cls(
            n_days=int(scenario.get("n_days", 30)),
            steps_per_day=int(scenario.get("steps_per_day", 96)),
            dt_hours=float(scenario.get("dt_hours", 0.25)),
            start_date=str(scenario.get("start_date", "2025-01-01")),
            eu_carbon_price_yuan_per_tco2=float(carbon_market.get("eu_carbon_price_yuan_per_tco2", 700.0)),
            cn_carbon_price_yuan_per_tco2=float(carbon_market.get("cn_carbon_price_yuan_per_tco2", 60.0)),
            lambda_cbam=float(carbon_market.get("lambda_cbam", 1.0)),
            default_carbon_intensity_forecast=float(
                carbon_market.get("default_carbon_intensity_forecast", 0.75)
            ),
        )

    @property
    def n_steps(self) -> int:
        return max(1, int(self.n_days) * max(1, int(self.steps_per_day)))

    def _timeline(self) -> pd.DataFrame:
        start = pd.Timestamp(self.start_date).normalize()
        rows: list[dict[str, Any]] = []
        for idx in range(self.n_steps):
            day_idx, slot = divmod(idx, int(self.steps_per_day))
            timestamp = start + pd.Timedelta(days=int(day_idx)) + pd.Timedelta(
                hours=float(slot + 1) * float(self.dt_hours)
            )
            rows.append(
                {
                    "datetime": timestamp,
                    "trade_date": timestamp.normalize(),
                    "slot_96": int(slot),
                    "time_of_day": float(slot) / max(1.0, float(self.steps_per_day)),
                }
            )
        return pd.DataFrame(rows)

    def _resource_public_forecasts(self, resource_df: pd.DataFrame | None) -> pd.DataFrame:
        if resource_df is None or resource_df.empty:
            return pd.DataFrame(
                {
                    "public_total_demand_forecast_mw": np.zeros(self.n_steps, dtype=float),
                    "public_renewable_availability_index": np.ones(self.n_steps, dtype=float),
                    "public_carbon_intensity_forecast": np.full(
                        self.n_steps, float(self.default_carbon_intensity_forecast), dtype=float
                    ),
                }
            )

        df = resource_df.copy()
        df["datetime"] = pd.to_datetime(df["datetime"])
        grouped = (
            df.sort_values(["datetime", "alliance_id"])
            .groupby("datetime", sort=True)
            .agg(
                public_total_demand_forecast_mw=("industrial_load_forecast_mw", "sum"),
                total_re_forecast_mw=("re_forecast_mw", "sum"),
            )
            .reset_index(drop=True)
        )
        if grouped.empty:
            return self._resource_public_forecasts(None)

        idx = np.arange(self.n_steps) % len(grouped)
        load = grouped["public_total_demand_forecast_mw"].to_numpy(dtype=float)[idx]
        re_forecast = grouped["total_re_forecast_mw"].to_numpy(dtype=float)[idx]
        renewable_index = re_forecast / np.maximum(load, 1e-6)
        renewable_index = np.clip(renewable_index, 0.0, 2.0)
        carbon_intensity = self.default_carbon_intensity_forecast * (1.0 - 0.35 * np.clip(renewable_index, 0.0, 1.0))
        return pd.DataFrame(
            {
                "public_total_demand_forecast_mw": load,
                "public_renewable_availability_index": renewable_index,
                "public_carbon_intensity_forecast": carbon_intensity,
            }
        )

    def generate(self, resource_df: pd.DataFrame | None = None) -> pd.DataFrame:
        timeline = self._timeline().reset_index(drop=True)
        forecasts = self._resource_public_forecasts(resource_df).reset_index(drop=True)
        out = pd.concat([timeline, forecasts], axis=1)
        out["eu_carbon_price_yuan_per_tco2"] = float(self.eu_carbon_price_yuan_per_tco2)
        out["cn_carbon_price_yuan_per_tco2"] = float(self.cn_carbon_price_yuan_per_tco2)
        out["lambda_cbam"] = float(self.lambda_cbam)
        out["previous_clearing_price"] = 0.0
        out["previous_market_carbon_intensity"] = out["public_carbon_intensity_forecast"].astype(float)
        out["previous_price_cap_hit"] = 0.0
        return out

