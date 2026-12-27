"""The data split as one object, read from ``configs/timeline.yaml``.

Days are calendar dates. ``Day(year, doy)`` uses the world's day index: ``doy`` = slot // 96 of that year's
world, 0 = 1 January (so 1 June is doy 152 in 2016, a leap year, and 151 in 2017 and 2018).

The schedule: version 0 of the model is fitted on the history year only and is in force for the
first period of the run season; version k (k >= 1) is fitted after period k-1 has ended, on data up to and
including its last day, and is in force for period k. Periods run through the run season and then the eval
season, so the eval season starts with the version fitted after the last run-season period.

The causal rule that ``provenance.check_causal`` enforces: an artifact in force on day E holds no data of
day E or later.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "configs" / "timeline.yaml"
ROLES = ("history", "run", "eval")
PERIODS = ("month", "two_weeks")
MODES = ("full", "none")


@dataclass(frozen=True, order=True)
class Day:
    year: int
    doy: int

    @property
    def date(self) -> _dt.date:
        return _dt.date(self.year, 1, 1) + _dt.timedelta(days=self.doy)

    @classmethod
    def of(cls, date: _dt.date) -> "Day":
        return cls(date.year, (date - _dt.date(date.year, 1, 1)).days)

    def __str__(self) -> str:
        return self.date.isoformat()


def days_in_year(year: int) -> int:
    return (_dt.date(year + 1, 1, 1) - _dt.date(year, 1, 1)).days


@dataclass(frozen=True)
class Period:
    index: int          # 0, 1, ... over the run season then the eval season
    role: str           # run | eval
    first: Day
    last: Day           # inclusive

    @property
    def days(self) -> list[Day]:
        return [Day(self.first.year, d) for d in range(self.first.doy, self.last.doy + 1)]


@dataclass(frozen=True)
class Version:
    """A model version: fitted on data strictly before ``cutoff`` (exclusive bound), in force on ``period``."""
    index: int
    cutoff: Day         # first day whose data it may NOT hold
    period: Period


class Timeline:
    def __init__(self, raw: Mapping):
        self.raw = dict(raw)
        years = raw["years"]
        self.years = {r: int(years[r]) for r in ROLES}
        if not self.years["history"] < self.years["run"] < self.years["eval"]:
            raise ValueError(f"years must be increasing history < run < eval, got {self.years}")
        self.season_md = (str(raw["season"]["start"]), str(raw["season"]["end"]))
        run = raw.get("run_season")                    # history and run year; absent: the same season as the eval year
        self.run_season_md = (str(run["start"]), str(run["end"])) if run else self.season_md
        upd = raw.get("update", {})
        self.eval_fixed = {"fixed": True, "updates": False}[str(upd.get("eval", "updates"))]   # fixed: nothing is learned in the eval year
        self.eval_version = upd.get("eval_version")    # the version a fixed eval year runs with (None: the last one)
        self.period_kind = str(upd.get("period", "month"))
        self.mode = str(upd.get("mode", "full"))
        self.retrain = str(upd.get("retrain", "warm"))
        if self.period_kind not in PERIODS or self.mode not in MODES or self.retrain not in ("scratch", "warm"):
            raise ValueError(f"update section invalid: {upd}")
        rep = raw.get("replicates", {})
        self.replicates = [int(s) for s in rep.get("seeds", [1, 2, 3])]
        self.replicate_training = str(rep.get("training", "independent"))
        if self.replicate_training not in ("independent", "pooled"):
            raise ValueError(f"replicates.training: {self.replicate_training}")
        self.probes = dict(raw.get("probes", {}))

    @classmethod
    def load(cls, path: str | Path = DEFAULT, **override) -> "Timeline":
        raw = yaml.safe_load(Path(path).read_text())
        for dotted, value in override.items():       # e.g. update__mode="none"
            node = raw
            *head, leaf = dotted.split("__")
            for k in head:
                node = node.setdefault(k, {})
            node[leaf] = value
        return cls(raw)

    # ------------------------------------------------------------------ days
    def year(self, role: str) -> int:
        return self.years[role]

    def world_config(self, year: int) -> str:
        """The year's world config, relative to the repository root: ``world_configs`` of the timeline (a template with {year};
        default configs/years/traj_shared_{year}.yaml). Another community = another set of year configs (and its own
        tag and history probes)."""
        return str(self.raw.get("world_configs", "configs/years/traj_shared_{year}.yaml")).format(year=int(year))

    def all_days(self, year: int) -> list[Day]:
        return [Day(year, d) for d in range(days_in_year(year))]

    def season(self, year: int) -> list[Day]:
        """The coordinated season of ``year`` (inclusive dates from the config): ``season`` in the eval year, ``run_season``
        (default: the same) in the others."""
        start, end = self.season_of(year)
        first = _dt.date.fromisoformat(f"{year}-{start}")
        last = _dt.date.fromisoformat(f"{year}-{end}")
        return [Day.of(first + _dt.timedelta(days=k)) for k in range((last - first).days + 1)]

    def season_of(self, year: int) -> tuple[str, str]:
        return self.season_md if int(year) == self.years["eval"] else self.run_season_md

    def eval_days(self) -> list[Day]:
        return self.season(self.years["eval"])

    def history_days(self) -> list[Day]:
        return self.all_days(self.years["history"])

    # --------------------------------------------------------------- periods
    def _split(self, days: list[Day]) -> list[list[Day]]:
        if self.period_kind == "month":
            out: dict[int, list[Day]] = {}
            for d in days:
                out.setdefault(d.date.month, []).append(d)
            return list(out.values())
        return [days[k:k + 14] for k in range(0, len(days), 14)]

    def periods(self) -> list[Period]:
        out: list[Period] = []
        for role in ("run", "eval"):
            for block in self._split(self.season(self.years[role])):
                out.append(Period(len(out), role, block[0], block[-1]))
        return out

    def versions(self) -> list[Version]:
        """One version per period. Version 0 is fitted on the history year (cutoff = 1 Jan of the run year). A fixed eval
        year ends the list with the version fitted after the last run period."""
        periods = self.periods()
        if self.eval_fixed:
            periods = periods[:self.last_version + 1]
        out = [Version(0, Day(self.years["run"], 0), periods[0])]
        for k in range(1, len(periods)):
            last = periods[k - 1].last
            out.append(Version(k, Day.of(last.date + _dt.timedelta(days=1)), periods[k]))
        return out

    @property
    def last_version(self) -> int:
        """Highest version that may be fitted: with a fixed eval year, the one after the last run period."""
        periods = self.periods()
        return sum(p.role == "run" for p in periods) if self.eval_fixed else len(periods) - 1

    def assert_may_learn(self, k: int, what: str) -> None:
        """Refuse any model or data that would be learned in a fixed eval year."""
        last = self.last_version - (what == "probes")       # probes of period k feed version k + 1
        if self.eval_fixed and int(k) > last:
            raise RuntimeError(f"{what} {k}: the evaluation year {self.years['eval']} is fixed, nothing is trained, refitted or "
                               f"collected in it (configs/timeline.yaml update.eval; last allowed: {last})")

    def version_in_force(self, day: Day) -> int:
        """Version index of the model used on ``day`` under the update mode."""
        if self.eval_fixed and day.year == self.years["eval"]:
            if day not in self.eval_days():
                raise ValueError(f"{day} is in no coordinated period")
            k = self.last_version if self.eval_version is None else int(self.eval_version)
            if not 0 <= k <= self.last_version:
                raise ValueError(f"update.eval_version {k}: 0 .. {self.last_version}")
            return 0 if self.mode == "none" else k
        for v in self.versions():
            if v.period.first <= day <= v.period.last:
                if self.mode == "none":
                    return 0
                return v.index
        raise ValueError(f"{day} is in no coordinated period")

    def describe(self) -> str:
        lines = [f"years {self.years}, period {self.period_kind}, mode {self.mode}, retrain {self.retrain}, "
                 f"replicates {self.replicates} ({self.replicate_training})"]
        for v in self.versions():
            lines.append(f"  v{v.index}: data < {v.cutoff}, in force {v.period.first}..{v.period.last} ({v.period.role})")
        if self.eval_fixed:
            lines.append(f"  {self.years['eval']}: fixed, version {self.version_in_force(self.eval_days()[0])} on every day "
                         f"{self.eval_days()[0]}..{self.eval_days()[-1]}")
        return "\n".join(lines)


def load(path: str | Path = DEFAULT, **override) -> Timeline:
    return Timeline.load(path, **override)


def as_days(pairs: Iterable[tuple[int, int]]) -> list[Day]:
    return [Day(int(y), int(d)) for y, d in pairs]
