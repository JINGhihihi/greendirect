from __future__ import annotations

import zlib

import numpy as np
import pandas as pd


PV_RE_IDS = {1, 5, 7}
WIND_RE_IDS = {2, 4, 6}


def _stable_seed(seed: int | None, re_id: int) -> int:
    base = 0 if seed is None else int(seed)
    return (base + zlib.crc32(str(re_id).encode("utf-8"))) % (2**32 - 1)


def _pv_profile(slots: np.ndarray, capacity_mw: float) -> np.ndarray:
    hour = (slots + 0.5) / 4.0
    daylight = np.clip(np.sin((hour - 6.0) / 12.0 * np.pi), 0.0, None)
    return capacity_mw * daylight**1.7


def _wind_profile(slots: np.ndarray, capacity_mw: float, rng: np.random.Generator) -> np.ndarray:
    phase = rng.uniform(0.0, 2.0 * np.pi)
    slow = 0.55 + 0.20 * np.sin(2.0 * np.pi * slots / 96.0 + phase)
    fast = 0.10 * np.sin(2.0 * np.pi * slots / 24.0 + phase / 2.0)
    noise = rng.normal(0.0, 0.04, size=len(slots))
    return capacity_mw * np.clip(slow + fast + noise, 0.05, 0.95)


def generate_re_profile(
    datetime_index,
    re_ids: list[int],
    seed: int | None,
    capacity_scale: float = 1.0,
) -> pd.DataFrame:
    datetimes = pd.to_datetime(pd.Index(datetime_index))
    slots = np.arange(len(datetimes), dtype=float) % 96
    actual = np.zeros(len(datetimes), dtype=float)

    for re_id in re_ids:
        rng = np.random.default_rng(_stable_seed(seed, int(re_id)))
        capacity_mw = 5.0 * float(capacity_scale)
        if int(re_id) in WIND_RE_IDS or (int(re_id) % 2 == 0 and int(re_id) not in PV_RE_IDS):
            actual += _wind_profile(slots, capacity_mw, rng)
        else:
            actual += _pv_profile(slots, capacity_mw)

    forecast_rng = np.random.default_rng(_stable_seed(seed, sum(int(v) for v in re_ids) + 999))
    forecast_error = forecast_rng.normal(0.0, 0.05, size=len(datetimes))
    forecast = np.clip(actual * (1.0 + forecast_error), 0.0, None)

    return pd.DataFrame(
        {
            "datetime": datetimes,
            "re_forecast_mw": forecast,
            "re_actual_mw": actual,
        }
    )
