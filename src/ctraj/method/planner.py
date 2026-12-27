"""Coordinator planners: choose (surcharge schedule u, storage schedule b) each slot.

All planners see only what the coordinator may see: member descriptors, the
tariff, known caps (events visible after notice), its own storage, and a
community response model ``predict(U) -> (B, L)`` built from the interface.

* ``NoSurcharge``      storage LP only, u = 0.
* ``SlotwisePlanner``  storage LP, then the naive per-slot floor (old method generalised).
* ``FloorPlanner``     storage LP, then the least feasible surcharge vector,
                       optionally above a proposal from a pluggable ``proposer`` (e.g. a learned
                       policy later); alternates LP and floor ``refine_rounds`` times.

The executed surcharge in every case satisfies the predicted caps whenever that
is possible below u_bar; FloorPlanner's vector is the least such vector.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Callable, Mapping, Protocol

import numpy as np

from .floor import FloorResult, least_feasible, slotwise_floor
from .storage_lp import StorageModel, schedule

Predict = Callable[[np.ndarray], np.ndarray]


def summer_slots(year: int) -> tuple[int, int]:
    """First slot and end of the tariff's summer season, 1 June to 30 September (published tariff, PG&E E-TOU-B)."""
    return tuple(96 * (dt.date(int(year), month, 1) - dt.date(int(year), 1, 1)).days for month in (6, 10))


@dataclass
class Situation:
    """What the coordinator knows at the start of a slot."""

    t: int
    tou: np.ndarray            # (L,)
    known_caps: np.ndarray     # (L,)
    s_max: float
    predict: Predict           # community response model, U (B, L) -> (B, L) kW
    welfare: Callable[[np.ndarray], np.ndarray] | None = None
    predict_upper: Predict | None = None   # upper-quantile community response (planner option ``upper``)


@dataclass
class Plan:
    surcharge: np.ndarray      # (L,) announced from now on
    storage: np.ndarray        # (L,) planned storage power, element 0 is executed
    predicted: np.ndarray      # (L,) predicted member load under the plan
    info: dict = field(default_factory=dict)


class Planner(Protocol):
    name: str

    def plan(self, situation: Situation, storage: StorageModel) -> Plan:  # pragma: no cover
        ...


@dataclass
class _Base:
    window: int
    u_bar: float
    dt: float
    wear: float = 0.01
    violation_cost: float = 2.0
    terminal_value: float | Mapping = 0.15            # $/kWh of stored energy, or {summer: x, winter: y}
    margin_kw: float = 0.0
    feed_in: float = 0.0
    charge_margin_kw: float = 0.0
    violation_discount: float = 1.0
    tol: float = 0.05
    upper: bool = False        # caps are checked on the upper-quantile response instead of the median
    # Risk split (default off): the storage LP plans on the median against the TRUE known caps (no
    # margin_kw, no upper - median band); the tail risk is priced by the floor only, on the bound the closed loop
    # builds (median + m_1 on the committed slot when it is an event slot, the median elsewhere).
    risk_split: bool = False
    summer: tuple[int, int] | None = None      # summer season of the tariff in slots [first, end) (seasonal terminal_value)

    def __post_init__(self):
        if self.risk_split and float(self.margin_kw) != 0.0:
            raise ValueError("planner.risk_split needs margin_kw = 0 (the floor's bound carries the margin)")

    def _stored(self, t: int) -> float:
        if not isinstance(self.terminal_value, Mapping):
            return float(self.terminal_value)
        if self.summer is None:
            raise ValueError("a seasonal terminal_value needs the year's summer slots")
        return float(self.terminal_value["summer" if self.summer[0] <= int(t) < self.summer[1] else "winter"])

    def _mask(self, situation: Situation) -> np.ndarray:
        mask = np.zeros(len(situation.tou), dtype=bool)
        mask[: self.window] = True
        return mask

    def _caps(self, situation: Situation) -> np.ndarray:
        return situation.known_caps - self.margin_kw

    def _response(self, situation: Situation) -> Predict:
        """The response the caps are checked on: the median, or the upper quantile with ``upper``."""
        if not self.upper:
            return situation.predict
        if situation.predict_upper is None:
            raise ValueError("planner option upper needs an upper-quantile response (interface without quantile output?)")
        return situation.predict_upper

    def _band(self, situation: Situation, u: np.ndarray, load: np.ndarray) -> np.ndarray | None:
        """Per-slot margin upper(u) - median(u) at the vector being planned (None without ``upper``)."""
        if not self.upper or self.risk_split:
            return None
        return self._response(situation)(u[None])[0] - load

    def _storage(self, storage: StorageModel, load: np.ndarray, situation: Situation,
                 band: np.ndarray | None = None, failures: list | None = None) -> np.ndarray:
        # The storage LP prices energy on the median load; its cap constraint (soft violation) sees the upper
        # load through the per-slot margin, as the fixed margin did before. risk_split: median vs the true known
        # caps (charge_margin_kw then keeps only its own meaning: charging stays this far below the true cap).
        if self.risk_split:
            caps = np.asarray(situation.known_caps, dtype=float)
        else:
            caps = self._caps(situation) if band is None else self._caps(situation) - band
        return schedule(
            storage, load, situation.tou, caps, self.dt,
            self.wear, self.violation_cost, self._stored(situation.t), self.feed_in,
            self.charge_margin_kw, self.violation_discount, failures=failures,
        )


@dataclass
class NoSurcharge(_Base):
    name: str = "no_surcharge"

    def plan(self, situation: Situation, storage: StorageModel) -> Plan:
        L = len(situation.tou)
        u = np.zeros(L)
        load = situation.predict(u[None])[0]
        b = self._storage(storage, load, situation, self._band(situation, u, load), failed := [])
        return Plan(u, b, load, {"storage_failed": len(failed)})


@dataclass
class NoCoordination(_Base):
    """Baseline: no surcharge and an idle shared storage. The prediction is only logged."""
    name: str = "idle"

    def plan(self, situation: Situation, storage: StorageModel) -> Plan:
        u = np.zeros(len(situation.tou))
        return Plan(u, np.zeros(len(u)), situation.predict(u[None])[0], {"storage_failed": 0})


@dataclass
class FixedEventPrice(_Base):
    """Baseline: the largest surcharge on every announced event slot of the window (a critical-peak adder), none elsewhere;
    the shared storage is scheduled by the same LP as everywhere, on the load predicted under that surcharge."""
    name: str = "fixed"

    def plan(self, situation: Situation, storage: StorageModel) -> Plan:
        event = np.asarray(situation.known_caps, dtype=float) < float(situation.s_max) - 1e-9
        u = np.where(event & self._mask(situation), self.u_bar, 0.0)
        load = situation.predict(u[None])[0]
        b = self._storage(storage, load, situation, self._band(situation, u, load), failed := [])
        return Plan(u, b, load, {"storage_failed": len(failed)})


@dataclass
class SlotwisePlanner(_Base):
    name: str = "slotwise"

    def plan(self, situation: Situation, storage: StorageModel) -> Plan:
        L = len(situation.tou)
        zero = np.zeros(L)
        load = situation.predict(zero[None])[0]
        b = self._storage(storage, load, situation, self._band(situation, zero, load), failed := [])
        u = slotwise_floor(self._response(situation), self._caps(situation), self._mask(situation), zero, self.u_bar, cess=b, tol=self.tol)
        return Plan(u, b, situation.predict(u[None])[0], {"storage_failed": len(failed)})


@dataclass
class FloorPlanner(_Base):
    name: str = "floor"
    refine_rounds: int = 1
    proposer: Callable[[Situation, StorageModel], np.ndarray] | None = None
    floor_options: dict = field(default_factory=dict)   # extra least_feasible keywords (config floor: algorithm, ...)

    def plan(self, situation: Situation, storage: StorageModel) -> Plan:
        L = len(situation.tou)
        proposal = np.zeros(L) if self.proposer is None else np.clip(self.proposer(situation, storage), 0.0, self.u_bar)
        proposal[self.window :] = 0.0
        u = proposal.copy()
        result: FloorResult | None = None
        failed: list = []
        for _ in range(1 + max(int(self.refine_rounds), 0)):
            load = situation.predict(u[None])[0]
            b = self._storage(storage, load, situation, self._band(situation, u, load), failed)
            result = least_feasible(
                self._response(situation), self._caps(situation), self._mask(situation), proposal, self.u_bar,
                cess=b, tol=self.tol, **self.floor_options,
            )
            if np.allclose(result.surcharge, u, atol=1e-6):
                break
            u = result.surcharge
        u = result.surcharge
        return Plan(u, b, situation.predict(u[None])[0],
                    {"feasible": result.feasible, "sweeps": result.sweeps, "saturated": int(result.saturated.sum()),
                     "storage_failed": len(failed)})


def make_planner(kind: str, config, **overrides) -> Planner:
    section: Mapping = config.section("planner")
    common = dict(
        window=config.window,
        u_bar=float(config.section("interface")["surcharge_cap"]),
        dt=config.dt,
        wear=float(section["wear_cost_per_kwh"]),
        violation_cost=float(section["violation_cost_per_kwh"]),
        terminal_value=section["terminal_value_per_kwh"],
        summer=summer_slots(int(year)) if (year := config.section("community").get("year")) else None,
        margin_kw=float(section["margin_kw"]),
        charge_margin_kw=float(section.get("charge_margin_kw", 0.0)),
        violation_discount=float(section.get("violation_discount", 1.0)),
        feed_in=float(config.section("community")["feed_in_tariff"]),
        tol=float(config.section("floor")["tol_kw"]),
        upper=str(section.get("upper", "none")) != "none",
    )
    if section.get("risk_split", False):     # key absent / false: bit-identical old behaviour
        common["risk_split"] = True
    common.update(overrides)
    if kind == "none":
        return NoSurcharge(**common)
    if kind == "idle":
        return NoCoordination(**common)
    if kind == "fixed":
        return FixedEventPrice(**common)
    if kind == "slotwise":
        return SlotwisePlanner(**common)
    if kind == "floor":
        floor = config.section("floor")
        options = {k: floor[k] for k in ("algorithm", "target_fraction", "newton_margin") if k in floor}
        # floor.oracle_bisection_iters (default absent = the floor's own 30): resolution of the bisection; only the
        # true-response oracle sets it (eval/oracle.py), where every bisection step is a batch of member rollouts
        if "oracle_bisection_iters" in floor:
            options["bisection_iters"] = int(floor["oracle_bisection_iters"])
        return FloorPlanner(refine_rounds=int(section["refine_rounds"]), floor_options=options, **common)
    raise ValueError(f"unknown planner {kind!r}")
