"""Day of the week of a world slot.

The world counts slots from 00:00 on day 0 (1 January of its year). Two rules:

  * ``SIMPLE``: day 0 is a Thursday for the working days (office hours, plant production) and phase 0 for the
    day-of-week descriptor features, whatever the year.
  * ``calendar(year)``: the true calendar of ``year`` for both (weekday 0 = Monday).
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass

import numpy as np

SLOTS_PER_DAY = 96


@dataclass(frozen=True)
class Week:
    workday_day0: int = 3      # weekday (0 = Monday) given to day 0 for working days
    feature_day0: int = 0      # phase given to day 0 in the day-of-week features
    name: str = "simple"

    def weekday(self, t):
        """Weekday (0 = Monday) of slot(s) ``t`` under the working-day rule."""
        return (np.asarray(t) // SLOTS_PER_DAY + self.workday_day0) % 7

    def is_workday(self, t):
        return self.weekday(t) < 5

    def feature_day(self, t: int) -> int:
        return (int(t) // SLOTS_PER_DAY + self.feature_day0) % 7


SIMPLE = Week()


def calendar(year: int) -> Week:
    wd = _dt.date(int(year), 1, 1).weekday()
    return Week(wd, wd, f"calendar{int(year)}")


def from_config(community) -> Week:
    """``community.week``: ``simple`` (default) or ``calendar`` (needs ``community.year``)."""
    rule = str(community.get("week", "simple"))
    if rule == "simple":
        return SIMPLE
    if rule == "calendar":
        if "year" not in community:
            raise ValueError("community.week: calendar needs community.year")
        return calendar(int(community["year"]))
    raise ValueError(f"community.week: {rule}")
