"""Private member preferences (never visible to the coordinator) and the member's stage cost.

Heterogeneous, reproducible draws keyed by member id (md5 seed), so a member keeps its
preferences across seeds and episodes:

* comfort weight ($ per degC^2-hour): thermal members pay  w (T - T_target)^2  per hour,
  with a smaller ``idle_weight`` when nobody is there (quadratic discomfort, as is common
  in the HVAC demand-response literature; strictly convex, so responses are continuous);
* inconvenience coefficient s ($/kWh): members with a *preferred plan* (EV drivers want
  to charge as soon as they plug in; the plant wants to produce at an even rate through
  the shift) pay  (s / range) / 2 * (p - p_preferred)^2  per hour for deviating from it,
  i.e. moving the device across its full range away from the plan takes a price gap of
  about s. It is a behavioural preference tied to a stated plan, not a smoothing device.

Power-dependent physical losses (battery converter, EV charger) are not preferences: they
live in the plants and show up in metered power, hence in the energy bill.

``stage_cost`` is the single definition of a member's private cost per slot. The world's
welfare ledger uses it with the tariff price; the MPC controllers
minimise the same terms over their horizon.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


def _rng(member_id: str, tag: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.md5(f"{tag}-{member_id}".encode()).hexdigest()[:8], 16))


def lognormal_draw(member_id: str, tag: str, median: float, sigma: float, low: float, high: float) -> float:
    value = float(median * np.exp(sigma * _rng(member_id, tag).standard_normal()))
    return float(np.clip(value, low, high))


@dataclass(frozen=True)
class Preferences:
    comfort_weight: float = 0.0       # $/(degC^2 h), occupied
    idle_weight: float = 0.0          # $/(degC^2 h), unoccupied
    inconvenience_coef: float = 1.0   # $/kWh to move the device across its full range away from its plan
    flex_range_kw: float = 1.0        # that full range
    forward_looking: bool = True      # sees announced surcharges beyond the current slot

    @property
    def curvature(self) -> float:
        """$/kWh per kW of deviation from the preferred plan."""
        return self.inconvenience_coef / max(self.flex_range_kw, 1e-9)

    def inconvenience(self, power_kw: float, preferred_kw: float, dt: float) -> float:
        return dt * 0.5 * self.curvature * (power_kw - preferred_kw) ** 2

    def comfort_weights(self, occupied) -> np.ndarray:
        occupied = np.asarray(occupied, dtype=float)
        return occupied * self.comfort_weight + (1.0 - occupied) * self.idle_weight

    def discomfort(self, indoor: float, target: float, occupied: float, dt: float) -> float:
        return dt * float(self.comfort_weights(occupied)) * (indoor - target) ** 2


def stage_cost(prefs: Preferences, *, grid_kw: float, price: float, feed_in: float, dt: float,
               indoor: float | None = None, target: float | None = None, occupied: float = 0.0,
               parts: Sequence[float] = (), preferred: Sequence[float] = ()) -> dict:
    """A member's private cost of one slot, by component ($)."""
    energy = dt * (price * max(grid_kw, 0.0) - feed_in * max(-grid_kw, 0.0))
    discomfort = prefs.discomfort(indoor, target, occupied, dt) if indoor is not None and target is not None else 0.0
    inconvenience = sum(prefs.inconvenience(p, r, dt) for p, r in zip(parts, preferred))
    return {"energy": energy, "discomfort": discomfort, "inconvenience": inconvenience}


def draw(member_id: str, kind: str, flex_range_kw: float, section: Mapping, forward_looking: bool) -> Preferences:
    s = section["inconvenience"]
    inconvenience = lognormal_draw(member_id, "smooth",  # rng tag kept so draws are unchanged
                                   float(s["median"]), float(s["sigma"]), float(s["low"]), float(s["high"]))
    if kind == "residential":
        c = section["residential_comfort"]
        weight = lognormal_draw(member_id, "comfort", float(c["median"]), float(c["sigma"]), float(c["low"]), float(c["high"]))
        return Preferences(weight, float(c["idle_weight"]), 0.0, flex_range_kw, forward_looking)
    if kind == "commercial":
        c = section["office_comfort"]
        return Preferences(float(c["weight"]), float(c["idle_weight"]), 0.0, flex_range_kw, forward_looking)
    return Preferences(0.0, 0.0, inconvenience, flex_range_kw, forward_looking)
