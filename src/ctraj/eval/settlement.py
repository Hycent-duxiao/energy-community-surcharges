"""End-of-day settlement of the closed-loop evaluation: the package's (``community_world.settlement``), with stored
energy priced at ``planner.terminal_value_per_kwh``, the value the coordinator plans with.

Enabled by ``evaluation.end_of_day_settlement`` (default off). ``social_cost`` itself is unchanged; the settled cost is
``social_cost_settled = social_cost + settle_total``.
"""
from __future__ import annotations

from typing import Mapping

from .. import world as _world      # noqa: F401  (puts the package on the path)
from community_world import settlement as _package
from community_world.settlement import _indoor, ev_cost, snapshot

__all__ = ["_indoor", "enabled", "ev_cost", "settle", "settled", "snapshot"]


def enabled(config) -> bool:
    raw = getattr(config, "raw", None)               # test doubles of the world carry no raw config: off
    return isinstance(raw, Mapping) and bool((raw.get("evaluation") or {}).get("end_of_day_settlement", False))


def settle(world, start: Mapping, end: Mapping) -> dict:
    return _package.settle(world, start, end, world.config.section("planner")["terminal_value_per_kwh"])


def settled(summary: Mapping) -> dict:
    return {"social_cost_settled": float(summary["social_cost"] + summary["settle_total"])}
