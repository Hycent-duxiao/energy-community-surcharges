"""Exogenous data sources per calendar year, for the data-split audit: does a curve of the evaluation season appear
in the data of an earlier year (history probes, run-year records)?

Every source file of a year world (configs/years/traj_shared_<year>.yaml ``data``: weather, tariff, behaviour, household
base loads, office base load) is expanded to (file, source day) pairs of the days the world reads. Base loads are read at
source day (d + offset_days) mod 365 (shared_data.realign); the year-specific files (weather, tariff, behaviour) at day d.
``overlap(eval_year, earlier_years)`` lists the eval-season pairs that an earlier year also reads (any day of that year).
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from ..config import load_config
from ..timeline import Timeline, days_in_year

ROOT = Path(__file__).resolve().parents[3]
DAYS_SOURCE = 365          # the AMY2018 base-load sources hold 365 days


def year_config(year: int, timeline: Timeline | None = None):
    return load_config(ROOT / (timeline.world_config(year) if timeline is not None
                               else f"configs/years/traj_shared_{year}.yaml"))


def source_days(year: int, days=None, timeline: Timeline | None = None) -> dict[str, set[int]]:
    """{source file: source days} read by the ``year`` world on ``days`` (doy list; default the whole year)."""
    data = year_config(year, timeline).raw["data"]
    days = range(days_in_year(year)) if days is None else list(days)
    off = int(data["base_load"].get("offset_days", 0))
    out: dict[str, set[int]] = defaultdict(set)
    for key in ("weather", "tariff"):
        out[str(data[key][0])].update(days)
    for _, (f, _h) in data["behavior"].items():
        out[str(f)].update(days)
    shifted = {(d + off) % DAYS_SOURCE for d in days}
    for _, (f, _h) in data["base_load"]["files"].items():
        out[str(f)].update(shifted)
    if "commercial" in data:
        out[str(data["commercial"][0])].update(shifted)
    return out


def overlap(timeline: Timeline) -> dict[str, dict[str, int]]:
    """{earlier year: {source file: number of eval-season source days it also reads}} (empty = none)."""
    ev = timeline.year("eval")
    season = [d.doy for d in timeline.season(ev)]
    mine = source_days(ev, season, timeline)
    out = {}
    for role in ("history", "run"):
        y = timeline.year(role)
        theirs = source_days(y, timeline=timeline)
        hits = {f: len(mine[f] & theirs[f]) for f in mine if f in theirs and mine[f] & theirs[f]}
        out[str(y)] = hits
    return out


def kind_of(path: str) -> str:
    for k in ("resstock", "comstock", "behavior", "weather", "tariff"):
        if k in path:
            return k
    return "other"


def summary(timeline: Timeline) -> dict[str, dict[str, int]]:
    """{earlier year: {source kind: number of overlapping files}}."""
    return {y: dict(sorted({k: sum(1 for f in hits if kind_of(f) == k) for k in {kind_of(f) for f in hits}}.items()))
            for y, hits in overlap(timeline).items()}
