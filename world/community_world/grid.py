"""Tariff, announced surcharge schedule, DSO capacity events, feeder."""

from __future__ import annotations

import datetime as dt
from typing import Mapping

import numpy as np

SLOTS_PER_DAY = 96


def tou_price(step: int, tariff) -> float:
    """``tariff``: three levels {off_peak, mid_peak, peak} on fixed hours, or a price per slot (array)."""
    if isinstance(tariff, np.ndarray):
        return float(tariff[min(int(step), len(tariff) - 1)])
    hour = (int(step) % SLOTS_PER_DAY) * 0.25
    if 16.0 <= hour < 19.0:
        return float(tariff["peak"])
    if 7.0 <= hour < 16.0 or 19.0 <= hour < 22.0:
        return float(tariff["mid_peak"])
    return float(tariff["off_peak"])


def tou_vector(start: int, length: int, tariff) -> np.ndarray:
    if isinstance(tariff, np.ndarray):
        return tariff[np.clip(np.arange(int(start), int(start) + int(length)), 0, len(tariff) - 1)].astype(float)
    return np.array([tou_price(start + k, tariff) for k in range(int(length))], dtype=float)


def summer_slots(year: int) -> tuple[int, int]:
    """First slot and end of the tariff's summer season, 1 June to 30 September (PG&E E-TOU-B, all three years)."""
    first = dt.date(int(year), 1, 1)
    return tuple(SLOTS_PER_DAY * (dt.date(int(year), month, 1) - first).days for month in (6, 10))


def seasonal(value, summer: bool) -> float:
    """A price-like setting: one number for the whole year, or {summer: x, winter: y}."""
    if isinstance(value, Mapping):
        return float(value["summer" if summer else "winter"])
    return float(value)


class SurchargeSchedule:
    """Surcharges announced by the coordinator, keyed by absolute slot (unannounced = 0)."""

    def __init__(self) -> None:
        self._values: dict[int, float] = {}

    def clear(self) -> None:
        self._values.clear()

    def announce(self, start: int, surcharges) -> None:
        """Replace everything from ``start`` on with ``surcharges``."""
        start = int(start)
        for step in [s for s in self._values if s >= start]:
            del self._values[step]
        for k, value in enumerate(np.asarray(surcharges, dtype=float).reshape(-1)):
            if value < 0:
                raise ValueError("surcharges must be nonnegative")
            if value > 0:
                self._values[start + k] = float(value)

    def at(self, step: int) -> float:
        return self._values.get(int(step), 0.0)

    def vector(self, start: int, length: int) -> np.ndarray:
        return np.array([self.at(start + k) for k in range(int(length))], dtype=float)


def hottest_days(outdoor: np.ndarray, first: int, past: int, k: int) -> list[int]:
    """The ``k`` days of [first, past) with the highest daily maximum of the (public, deterministic) outdoor
    temperature trace, ties to the earlier day; sorted by day."""
    days = np.arange(int(first), int(past))
    peak = np.array([float(np.max(outdoor[d * SLOTS_PER_DAY : (d + 1) * SLOTS_PER_DAY])) for d in days])
    order = np.lexsort((days, -peak))
    return sorted(int(d) for d in days[order[: int(k)]])


class EventCalendar:
    """One capacity event per day: start ~ U[start_h) h, duration ~ U[dur_h], cap ~ U[depth] kW.

    Events are a pure function of (seed, day). They become known ``notice_h`` hours
    before they start; until then the planner assumes the normal cap. ``caps`` ({day: kW})
    replaces the drawn cap on the days it lists (start and duration stay as drawn).
    ``event_days`` (default None = every day): only these days have an event; on the others the drawn event
    is dropped (cap = s_max, zero length). ``fixed_cap`` (default None): one cap for every event, replacing the
    drawn and tabled caps. The random draws are the same either way, so an event keeps its start and duration.
    ``within_day`` (default False = the draws above, events may run past midnight): the duration is drawn first and
    the start from U[start_h[0], min(start_h[1], 24 h - duration)], so every event ends by midnight.
    """

    def __init__(self, seed: int, s_max: float, depth: tuple[float, float], dur_h: tuple[float, float], notice_h: float,
                 start_h: tuple[float, float] = (0.0, 24.0), caps: Mapping[int, float] | None = None,
                 event_days=None, fixed_cap: float | None = None, within_day: bool = False):
        self.seed, self.s_max = int(seed), float(s_max)
        self.start_slots = (int(round(start_h[0] * 4)), int(round(start_h[1] * 4)))
        self.depth, self.dur_h, self.notice_h = tuple(depth), tuple(dur_h), float(notice_h)
        self.caps = {int(day): float(cap) for day, cap in (caps or {}).items()}
        self.event_days = None if event_days is None else frozenset(int(d) for d in event_days)
        self.fixed_cap = None if fixed_cap is None else float(fixed_cap)
        self.within_day = bool(within_day)
        self._cache: dict[int, tuple[int, int, float]] = {}

    def event(self, day: int) -> tuple[int, int, float]:
        day = int(day)
        if day not in self._cache:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, day]))
            if self.within_day:     # duration first, then the start, so the event ends by midnight
                length = int(round(rng.uniform(*self.dur_h) * 4))
                latest = min(self.start_slots[1], SLOTS_PER_DAY - length + 1)
                if latest <= self.start_slots[0]:
                    raise ValueError(f"no start in {self.start_slots} lets a {length}-slot event end by midnight")
                start = day * SLOTS_PER_DAY + int(rng.integers(self.start_slots[0], latest))
            else:
                start = day * SLOTS_PER_DAY + int(rng.integers(*self.start_slots))
                length = int(round(rng.uniform(*self.dur_h) * 4))
            drawn = float(rng.uniform(*self.depth))
            cap = self.caps.get(day, drawn) if self.fixed_cap is None else self.fixed_cap
            if self.event_days is not None and day not in self.event_days:
                self._cache[day] = (start, start, self.s_max)        # no event that day
            else:
                self._cache[day] = (start, start + length, cap)
        return self._cache[day]

    def _caps(self, t: int, visible_from: int | None):
        t = int(t)
        caps = []
        for day in (t // SLOTS_PER_DAY, t // SLOTS_PER_DAY - 1):
            if day < 0:  # nothing spills over into day 0
                continue
            start, end, cap = self.event(day)
            if start <= t < end and (visible_from is None or start <= visible_from):
                caps.append(cap)
        return min([self.s_max] + caps)

    def true_cap(self, t: int) -> float:
        return self._caps(t, None)

    def known_cap(self, t: int, now: int) -> float:
        return self._caps(t, int(now) + int(round(self.notice_h * 4)))
