"""A community behind one grid connection: 25 homes, an EV station, an office, a workshop, a data centre and a shared
battery, whose members answer an announced surcharge with controllers and preferences of their own.

    world = make_world(2016, seed=1)
    world.reset(day_start(2016, "07-20"))
    result = world.step(surcharges, storage_kw)

A coordinator works through ``world.coordinator()``; everything else on ``World`` is for evaluation (view.py).
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Mapping

from .config import Config, YEARS, load_world
from .settlement import settle, snapshot
from .version import VERSION, fingerprint, require
from .view import CoordinatorView
from .world import KINDS, Observation, StepResult, World

SLOTS_PER_DAY = 96


def day_start(year: int, month_day: str) -> int:
    """Slot of midnight of ``month_day`` (MM-DD) of ``year``."""
    return SLOTS_PER_DAY * (dt.date.fromisoformat(f"{int(year)}-{month_day}") - dt.date(int(year), 1, 1)).days


def make_world(year: int, seed: int = 1, *, policies: Mapping[str, Any] | str | None = None,
               homes: int | None = None, devices: Mapping[str, int] | None = None, events: Mapping[str, Any] | None = None,
               overlay: Mapping[str, Any] | None = None) -> World:
    """The community of ``year``. ``seed`` draws the EV arrivals (the members' initial states do not depend on it).

    policies     controllers of the members: one name for all ("mpc", "rule"), or per class
                 {residential, ev, commercial, industrial}: a name or shares {mpc: a, rule: b}
    homes        number of homes (the first ``homes`` of the 25)
    devices      homes with {pv_battery, pv_only, battery_only, none}; the counts add up to the number of homes
    events       settings of ``community.event`` (calendar and cap rule); without it there are no events
    overlay      any further settings, merged last; its paths must be absolute
    """
    layers: list[Mapping[str, Any]] = []
    if homes is not None:
        layers.append({"community": {"n_residential": int(homes)}})
    if devices is not None:
        layers.append({"members": {"residential": {"der_mix": {"pv_battery": 0, "pv_only": 0, "battery_only": 0, "none": 0, **devices}}}})
    if events is not None:
        layers.append({"community": {"event": dict(events)}})
    if isinstance(policies, Mapping):
        layers.append({"policies": {"seed": 0, **policies}})
    if overlay is not None:
        layers.append(overlay)
    return World(load_world(year, *layers), seed, policy=policies if isinstance(policies, str) else None)


__all__ = ["Config", "CoordinatorView", "KINDS", "Observation", "SLOTS_PER_DAY", "StepResult", "VERSION", "World", "YEARS",
           "day_start", "fingerprint", "load_world", "make_world", "require", "settle", "snapshot"]
