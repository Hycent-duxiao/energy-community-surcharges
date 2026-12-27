"""Exogenous traces (15-minute resolution, one year) and household device parameters.

Only data is reused from the earlier testbed: weather, commercial base load, and
for each of the 25 homes its base load, occupancy, thermostat target, laundry
demand, and device parameters (yaml).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

from .week import SIMPLE as SIMPLE_WEEK, Week

SLOTS_PER_DAY = 96
DT = 0.25
WRAP_SLOTS = 2 * SLOTS_PER_DAY  # the year is extended by wrapping its first two days


def load_event_caps(path: str | Path) -> dict[int, float]:
    """Calibrated event caps ``{day: kW}`` (yaml)."""
    return {int(day): float(cap) for day, cap in yaml.safe_load(Path(path).read_text(encoding="utf-8")).items()}


def _wrap(series: np.ndarray) -> np.ndarray:
    """Append the first ``WRAP_SLOTS`` slots so day 364 can look ahead past Dec 31."""
    series = np.asarray(series, dtype=float)
    return np.concatenate([series, series[:WRAP_SLOTS]])


def _seasonal_deviation(outdoor: np.ndarray, window_days: int = 31) -> np.ndarray:
    """Per-slot seasonal anomaly: circular running mean of daily means minus the annual mean."""
    days = len(outdoor) // SLOTS_PER_DAY
    daily = outdoor[: days * SLOTS_PER_DAY].reshape(days, SLOTS_PER_DAY).mean(axis=1)
    half = window_days // 2
    padded = np.concatenate([daily[-half:], daily, daily[:half]])
    smooth = np.convolve(padded, np.ones(window_days) / window_days, mode="valid")
    anomaly = np.repeat(smooth - daily.mean(), SLOTS_PER_DAY)
    return np.concatenate([anomaly, np.full(len(outdoor) - len(anomaly), anomaly[-1])])


@dataclass(frozen=True)
class SharedTraces:
    outdoor: np.ndarray          # degC
    solar: np.ndarray            # W/m2
    commercial_base: np.ndarray  # kW (lighting, plug loads of the office)
    price: np.ndarray | None = None   # $/kWh per slot when the tariff comes from a file (data.source: shared)
    week: Week = SIMPLE_WEEK          # day-of-week rule of the world (week.py)

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray], commercial: np.ndarray) -> "SharedTraces":
        """From the cache of ``shared_data`` (no weather adjustment: the data are recorded as is)."""
        return cls(_wrap(arrays["outdoor"]), _wrap(arrays["solar"]), _wrap(commercial), _wrap(arrays["price"]))

    @classmethod
    def load(cls, root: Path, weather: Mapping | None = None) -> "SharedTraces":
        """Load the year; ``weather`` = {clock_shift_slots, season_stretch, outdoor_shift_c}.

        * ``clock_shift_slots``: the raw weather runs about 2.25 h behind the tariff clock
          (solar noon near 14:35 all year), so temperature and irradiance are rolled
          together by this many slots (negative = earlier). Loads and occupancy stay put.
        * ``season_stretch``: scales the seasonal swing of temperature (31-day running mean
          around the annual mean), keeping daily and weather-driven variation as recorded.
        * ``outdoor_shift_c``: moves the whole temperature trace (climate scenario).
        """
        weather = dict(weather or {})
        with np.load(Path(root) / "data" / "shared_2016.npz", allow_pickle=False) as d:
            outdoor, solar = d["outdoor"].astype(float), d["solar"].astype(float)
            commercial = d["commercial_base"].astype(float)
        shift = int(weather.get("clock_shift_slots", 0))
        outdoor, solar = np.roll(outdoor, shift), np.roll(solar, shift)
        outdoor = outdoor + (float(weather.get("season_stretch", 1.0)) - 1.0) * _seasonal_deviation(outdoor)
        outdoor = outdoor + float(weather.get("outdoor_shift_c", 0.0))
        return cls(_wrap(outdoor), _wrap(solar), _wrap(commercial))

    def window(self, name: str, start: int, length: int) -> np.ndarray:
        series = getattr(self, name)
        index = np.clip(np.arange(int(start), int(start) + int(length)), 0, len(series) - 1)
        return series[index]


@dataclass(frozen=True)
class HomeTraces:
    base_load: np.ndarray        # kW; the trace files add the (inflexible) washing machine, ResStock already holds it
    occupancy: np.ndarray        # 0/1
    target: np.ndarray           # degC thermostat target

    def window(self, name: str, start: int, length: int) -> np.ndarray:
        series = getattr(self, name)
        index = np.clip(np.arange(int(start), int(start) + int(length)), 0, len(series) - 1)
        return series[index]


def washer_profile(demand: np.ndarray, power_kw: float, cycle_slots: int) -> np.ndarray:
    """Inflexible washer: each requested job runs as soon as the machine is free."""
    profile = np.zeros(len(demand))
    free_at = 0
    for slot in np.flatnonzero(demand > 0):
        for _ in range(int(demand[slot])):
            start = max(int(slot), free_at)
            profile[start : start + cycle_slots] += power_kw
            free_at = start + cycle_slots
    return profile


def load_home(root: Path, home_id: str, shared: Mapping[str, np.ndarray] | None = None) -> tuple[HomeTraces, Mapping]:
    """Device parameters from ``root/home_configs``; traces from ``root/data/home_<id>.npz`` or, with
    ``shared`` (the cache of ``shared_data``), from the data library."""
    root = Path(root)
    with (root / "home_configs" / f"{home_id}.yaml").open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    washer = params["WM_ATTRIBUTES"]
    cycle = int(round(float(washer["cycle_duration_minutes"]) / 15.0))
    if shared is not None:
        base, occupancy, target, demand = (shared[f"{k}_{home_id}"] for k in ("base", "occupancy", "target", "laundry"))
    else:
        with np.load(root / "data" / f"home_{home_id}.npz", allow_pickle=False) as d:
            base, occupancy, target, demand = d["base_load"], d["occupancy"], d["target_temperature"], d["laundry_demand"]
    # ResStock ``Equipment Electric Power`` (data library) already contains the clothes washer and dryer: the washer
    # profile of the behaviour data is added only to the trace files' base load
    laundry = (0.0 if shared is not None
               else washer_profile(np.asarray(demand).astype(int), float(washer["nominal_power"]), cycle))
    traces = HomeTraces(
        base_load=_wrap(np.asarray(base, dtype=float) + laundry),
        occupancy=_wrap(occupancy),
        target=_wrap(target),
    )
    return traces, params
