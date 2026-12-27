"""When the members are asked: the first probed slot of each day, for every collection (history year, held-out test days,
month ends). With a fixed start at 00:00, a question every 1 or 2 hours would only ever see full hours.

``every`` stays what it was; only the start moves. Along the sorted list of days, each run of ``every`` days gets each start
0 .. every - 1 once, in an order drawn from a fixed stream, so all 96 quarters of the day are asked, and the start says
nothing about weekday, weather, season or price trials."""
from __future__ import annotations

from typing import Iterable

import numpy as np

STREAM = 20161224


def first_slots(days: Iterable[int], every: int, *key: int, shift: int = 0) -> dict[int, int]:
    """{day: first probed slot of that day, 0 .. every - 1}. ``key``: what tells collections apart (year, world seed);
    ``shift``: a second collection on the same days asks ``shift`` slots later (modulo ``every``)."""
    every = int(every)
    days = sorted({int(d) for d in days})
    rng = np.random.default_rng([STREAM, every, *map(int, key)])
    order = np.concatenate([rng.permutation(every) for _ in range(len(days) // every + 1)])
    return {d: int((order[i] + shift) % every) for i, d in enumerate(days)}


def first_slots_by_seed(days: Iterable[int], every: int, seeds: Iterable[int], *key: int, shift: int = 0) -> dict[tuple[int, int], int]:
    """{(seed, day): first slot} when all ``seeds`` probe the same days: on each day the seeds take different starts."""
    seeds, every = list(seeds), int(every)
    if len(seeds) > every:
        raise ValueError("more seeds than starts")
    rng = np.random.default_rng([STREAM, every, 1, *map(int, key)])
    return {(s, d): int((o + shift) % every) for d in sorted({int(x) for x in days}) for s, o in zip(seeds, rng.permutation(every))}


def question_slots(year: int, day: int, n: int = 12) -> list[int]:
    """The ``n`` quarters of a day at which all members are asked: one drawn at random from each of ``n``
    equal parts of the day (12: every 2 h), from a stream of (year, day), so the same for every model and training seed."""
    part = 96 // int(n)
    return (part * np.arange(int(n)) + np.random.default_rng([STREAM, 2, int(year), int(day)]).integers(0, part, int(n))).tolist()
