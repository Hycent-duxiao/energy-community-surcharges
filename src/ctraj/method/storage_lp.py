"""The coordinator's storage model and scheduling LP (method side; the physical storage is in the world)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class StorageModel:
    capacity_kwh: float
    power_kw: float
    efficiency: float
    self_discharge_per_hour: float
    energy: float                     # kWh stored now

    @classmethod
    def from_spec(cls, spec: Mapping[str, float], soc: float) -> "StorageModel":
        return cls(float(spec["capacity_kwh"]), float(spec["power_kw"]), float(spec["efficiency"]),
                   float(spec["self_discharge_per_hour"]), float(soc) * float(spec["capacity_kwh"]))


def schedule(
    storage: StorageModel,
    load: np.ndarray,
    price: np.ndarray,
    cap: np.ndarray,
    dt: float,
    wear: float,
    violation_cost: float,
    terminal_value: float,
    feed_in: float = 0.0,
    charge_margin_kw: float = 0.0,
    violation_discount: float = 1.0,
    failures: list | None = None,
) -> np.ndarray:
    """Storage power (kW, + = charge) minimising energy cost + wear + soft cap violation
    for a fixed predicted member load. Variables per slot: ch, dis, imp, exp, viol.

    ``charge_margin_kw``: charging is optional, so it may only use the room up to this far
    below the cap (forecast errors then do not turn charging into a violation).
    ``violation_discount`` (per slot, <= 1): when the stored energy cannot cover every
    predicted violation, any discharge time removes the same energy and the LP would wait
    for the tariff peak; a discount makes it serve the near (better known) violations first.
    A failed solve returns zero power; its message is appended to ``failures`` when a list is given."""
    n = len(load)
    nv = 5 * n
    ch, dis, imp, exp_, viol = (np.arange(n) + k * n for k in range(5))
    c = np.zeros(nv)
    c[imp] = price * dt
    c[exp_] = -feed_in * dt
    c[ch] = wear * dt
    c[dis] = wear * dt
    c[viol] = violation_cost * dt * violation_discount ** np.arange(n)
    # terminal value on the final energy (linear in ch/dis)
    c[ch] -= terminal_value * storage.efficiency * dt
    c[dis] += terminal_value * dt / storage.efficiency

    # balance: imp - exp - ch + dis = load
    A_eq = np.zeros((n, nv)); b_eq = np.asarray(load, dtype=float).copy()
    A_eq[np.arange(n), imp] = 1.0
    A_eq[np.arange(n), exp_] = -1.0
    A_eq[np.arange(n), ch] = -1.0
    A_eq[np.arange(n), dis] = 1.0

    rows, rhs = [], []
    # cap: imp - viol <= cap
    for s in range(n):
        r = np.zeros(nv); r[imp[s]] = 1.0; r[viol[s]] = -1.0
        rows.append(r); rhs.append(cap[s])
    # energy bounds: E0*decay^k + sum_{j<=k} (eta ch_j - dis_j/eta) dt * decay^(k-j) in [0, C]
    decay = 1.0 - storage.self_discharge_per_hour * dt
    for k in range(n):
        r = np.zeros(nv)
        for j in range(k + 1):
            f = decay ** (k - j) * dt
            r[ch[j]] = storage.efficiency * f
            r[dis[j]] = -f / storage.efficiency
        e0 = storage.energy * decay ** (k + 1)
        rows.append(r); rhs.append(storage.capacity_kwh - e0)
        rows.append(-r); rhs.append(e0)
    room = np.full(n, storage.power_kw)
    if charge_margin_kw > 0.0:
        room = np.clip(np.asarray(cap, dtype=float) - charge_margin_kw - np.asarray(load, dtype=float), 0.0, storage.power_kw)
    bounds = [(0, float(r)) for r in room] + [(0, storage.power_kw)] * n + [(0, None)] * (3 * n)
    result = linprog(c, A_ub=np.asarray(rows), b_ub=np.asarray(rhs), A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not result.success:
        if failures is not None:
            failures.append(str(result.message))
        return np.zeros(n)
    x = result.x
    return x[ch] - x[dis]
