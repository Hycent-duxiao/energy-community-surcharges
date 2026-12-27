"""Continuous runs: the days of a run are not restarted at midnight but simulated in segments of about a week.

A segment is days 1-7, 8-14, 15-21 or 22-end of one month (never across a month end, where models and margins are
updated). Inside it every state runs on: air and mass of the homes, home batteries, shared storage, cars in the
station, the coordinator's feedback and error history. Before its first day one warm-up day is simulated with no
surcharge and an idle storage; it is not scored, not logged, and the same for every method. After it the shared
storage is set to its initial charge and the members' accounts start at zero. The settlement of stored energy is made
once, at the segment's end.

``mode: daily`` (configs/timeline.yaml ``episodes``) restarts every day at 00:00."""
from __future__ import annotations

import datetime as _dt
from typing import Iterable, Mapping, Sequence

import numpy as np

SLOTS = 96
FIRST_DAYS = (1, 8, 15, 22)


def block(date: _dt.date) -> tuple[int, int, int]:
    """(year, month, 0-3): the segment of the calendar a date belongs to."""
    return date.year, date.month, sum(date.day >= d for d in FIRST_DAYS) - 1


def block_of(year: int, doy: int) -> tuple[int, int, int]:
    """``block`` of the world's day index (0 = 1 January)."""
    return block(_dt.date(int(year), 1, 1) + _dt.timedelta(days=int(doy)))


def split(year: int, days: Iterable[int]) -> list[list[int]]:
    """Consecutive day indices of one calendar segment each; a gap in ``days`` starts a new segment. 1 January of the
    first data year has no day before it: a list that starts with day 0 gives it up as the warm-up day."""
    out: list[list[int]] = []
    for d in sorted({int(d) for d in days} - {0}):
        if out and out[-1][-1] == d - 1 and block_of(year, d) == block_of(year, d - 1):
            out[-1].append(d)
        else:
            out.append([d])
    return out


def settings(timeline_raw: Mapping) -> tuple[bool, int]:
    """(continuous?, warm-up days) of configs/timeline.yaml ``episodes`` (absent: daily)."""
    spec = timeline_raw.get("episodes") or {"mode": "daily"}
    mode = spec.get("mode", "daily")
    if mode not in ("segments", "daily"):
        raise ValueError(f"timeline episodes.mode {mode!r}: segments | daily")
    return mode == "segments", int(spec.get("warmup_days", 1)) if mode == "segments" else 0


def warm_start(world, day: int, warmup_days: int = 1, announce=None) -> None:
    """Put ``world`` at 00:00 of ``day`` after ``warmup_days`` days without a coordinator. ``announce(t)``: the surcharge
    vector of slot t in those days (history price trials); default none."""
    n = int(warmup_days) * SLOTS
    first = int(day) * SLOTS
    if n > first:
        raise ValueError(f"day {day}: no {warmup_days} day(s) of data before it to warm up on")
    world.reset(first - n)
    if not n:
        return
    none = np.zeros(world.L)
    for t in range(first - n, first):
        world.step(none if announce is None else announce(t), 0.0)
    world.storage.reset()
    world.ledgers = {k: type(v)() for k, v in world.ledgers.items()}


def day_books(before: Mapping, now: Mapping) -> dict:
    """The members' accounts of one day: the running accounts at its end less those at its start."""
    import dataclasses  # noqa: PLC0415
    return {k: type(v)(**{f.name: getattr(v, f.name) - getattr(before[k], f.name) for f in dataclasses.fields(v)})
            for k, v in now.items()}


def copy_books(ledgers: Mapping) -> dict:
    import copy  # noqa: PLC0415
    return {k: copy.copy(v) for k, v in ledgers.items()}


def clusters(keys: Sequence[tuple]) -> dict[tuple, list[tuple]]:
    """{segment: keys} of (seed, year, day) keys: the units that are independent when days run on from one another."""
    out: dict[tuple, list[tuple]] = {}
    for k in keys:
        out.setdefault(block_of(k[1], k[2]), []).append(k)
    return out
