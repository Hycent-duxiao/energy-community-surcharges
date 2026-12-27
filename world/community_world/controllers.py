"""Member controllers: decisions only. Each sees its own plant's view, its private
preferences, and a price forecast; it never touches plant internals.

    controller.horizon(view) -> number of price slots it wants
    controller.act(view, prices) -> plant command

``prices[0]`` is the posted price of the current slot (tariff + surcharge);
``prices[1:]`` is the member's forecast. Whether the forecast contains announced
surcharges (forward-looking member) or only the tariff (reactive member) is
decided by the world, not by the controller.

All controllers minimise the member's own stage cost (preferences.stage_cost) at the
posted prices over their horizon (receding horizon, first action executed): bill, plus
quadratic discomfort for thermal members, plus quadratic deviation from the preferred plan
for EV and industrial members; power-dependent converter losses are priced in the bill.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .grid import seasonal
from .plants import EVView, HomeView, IndustrialView, OfficeView
from .preferences import Preferences
from .qp import solve_qp, water_fill
from .thermal import DT, linear_model


def _deviation_rows(Mh, Mc, c, target, n, heat, cool, dev):
    """Equality rows  D_k - Mh h - Mc c = c_k - target_k:  D is the predicted temperature
    deviation from the target, which carries the quadratic comfort cost."""
    K = len(target)
    rows = np.zeros((K, n)); rows[:, heat] = -Mh; rows[:, cool] = -Mc; rows[:, dev] = np.eye(K)
    return rows, c - target


@dataclass
class HomeMPC:
    prefs: Preferences
    horizon_slots: int = 32
    terminal_value: float | Mapping = 0.15     # $/kWh left in the battery at the horizon end, or {summer:, winter:}
    feed_in: float = 0.0

    def horizon(self, view) -> int:
        return self.horizon_slots

    def act(self, view: HomeView, prices: np.ndarray, export: np.ndarray | None = None) -> dict:
        """``prices`` $/kWh of import, ``export`` of export (default: the feed-in tariff) over the horizon."""
        K = len(prices)
        free = view.zone.free_heat_kw(view.solar[:K])
        zone2 = getattr(view, "zone2", None)                      # two-node homes (house2.py)
        c, Mh, Mc = (linear_model(view.zone, view.pump, view.indoor_c, view.outdoor[:K], free, view.target[:K])
                     if zone2 is None else zone2.linear(view.pump, view.target[:K]))
        weight = self.prefs.comfort_weights(view.occupancy[:K])
        b = view.battery
        n = 7 * K
        HEAT, COOL, CH, DIS, IMP, EXP, DEV = (slice(i * K, (i + 1) * K) for i in range(7))
        cost = np.zeros(n)
        cost[IMP] = DT * prices
        cost[EXP] = -DT * (self.feed_in if export is None else np.asarray(export, float))
        kept = seasonal(self.terminal_value, view.summer)         # value of stored energy
        cost[CH] = -kept * b.eta_charge * DT
        cost[DIS] = kept * DT / b.eta_discharge
        hessian = np.zeros(n)
        hessian[DEV] = 2.0 * DT * weight                          # DT w D^2
        # converter loss loss*p^2/p_rated, priced at the slot's import price (exact while importing; while exporting the
        # lost energy is worth only the export price, so the plan overstates the loss a little)
        if b.charge_kw > 0:
            hessian[CH] = 2.0 * DT * prices * b.loss / b.charge_kw
        if b.discharge_kw > 0:
            hessian[DIS] = 2.0 * DT * prices * b.loss / b.discharge_kw
        both = np.zeros((K, n)); both[:, HEAT] = np.eye(K); both[:, COOL] = np.eye(K)
        rows, rhs = [both], [np.full(K, view.pump.p_max_kw)]
        tri = np.tril(np.ones((K, K)))
        energy = np.zeros((K, n)); energy[:, CH] = DT * b.eta_charge * tri; energy[:, DIS] = -DT / b.eta_discharge * tri
        rows += [energy, -energy]
        rhs += [np.full(K, b.capacity_kwh - view.battery_kwh), np.full(K, view.battery_kwh)]
        balance = np.zeros((K, n))
        balance[:, IMP] = np.eye(K); balance[:, EXP] = -np.eye(K)
        balance[:, HEAT] = -np.eye(K); balance[:, COOL] = -np.eye(K)
        balance[:, CH] = -np.eye(K); balance[:, DIS] = np.eye(K)
        deviation, offset = _deviation_rows(Mh, Mc, c, view.target[:K], n, HEAT, COOL, DEV)
        cool = [(0.0, view.pump.p_max_kw)] * K if zone2 is None else [(0.0, float(v)) for v in view.cool_limit[:K]]
        bounds = ([(0.0, view.pump.p_max_kw)] * K + cool + [(0.0, b.charge_kw)] * K + [(0.0, b.discharge_kw)] * K
                  + [(0.0, None)] * (2 * K) + [(None, None)] * K)
        x = solve_qp(cost, hessian, np.vstack(rows), np.concatenate(rhs), np.vstack([balance, deviation]),
                     np.concatenate([view.base_kw[:K] - view.pv_kw[:K], offset]), bounds)
        return {"heat_kw": float(x[HEAT][0]), "cool_kw": float(x[COOL][0]), "battery_kw": float(x[CH][0] - x[DIS][0])}


@dataclass
class OfficeMPC:
    prefs: Preferences
    horizon_slots: int = 32
    setpoint: float = 24.0

    def horizon(self, view) -> int:
        return self.horizon_slots

    def act(self, view: OfficeView, prices: np.ndarray) -> dict:
        K = len(prices)
        target = np.full(K, self.setpoint)
        c, Mh, Mc = linear_model(view.zone, view.pump, view.indoor_c, view.outdoor[:K], view.free_heat_kw[:K], target)
        n = 3 * K
        HEAT, COOL, DEV = (slice(i * K, (i + 1) * K) for i in range(3))
        cost = np.zeros(n)
        cost[HEAT] = cost[COOL] = DT * prices
        hessian = np.zeros(n)
        hessian[DEV] = 2.0 * DT * self.prefs.comfort_weights(view.occupied_next[:K])
        both = np.zeros((K, n)); both[:, HEAT] = np.eye(K); both[:, COOL] = np.eye(K)
        deviation, offset = _deviation_rows(Mh, Mc, c, target, n, HEAT, COOL, DEV)
        bounds = [(0.0, view.pump.p_max_kw)] * (2 * K) + [(None, None)] * K
        x = solve_qp(cost, hessian, both, np.full(K, view.pump.p_max_kw), deviation, offset, bounds)
        return {"heat_kw": float(x[HEAT][0]), "cool_kw": float(x[COOL][0])}


@dataclass
class EVScheduler:
    """Each session plans its energy over its dwell (deadline-safe water filling) against
    price, charger loss and deviation from its as-soon-as-possible plan:
        min sum_k dt [ price_k (p + loss p^2/p_max) + c/2 (p - r_k)^2 ]."""

    prefs: Preferences

    def horizon(self, view: EVView) -> int:
        return max([left for _, left in view.sessions] or [1])

    def act(self, view: EVView, prices: np.ndarray) -> list[float]:
        c = self.prefs.curvature
        commands = []
        for (energy, left), preferred in zip(view.sessions, view.preferred):
            k = max(left, 1)
            price = prices[:k]
            linear = price - c * preferred[:k]
            quad = c + 2.0 * view.loss * price / view.p_max_kw
            commands.append(float(water_fill(energy, linear, view.p_max_kw, quad, DT)[0]))
        return commands


@dataclass
class IndustrialScheduler:
    """Spreads the remaining daily quota over the open shift slots before the deadline,
    against price and deviation from the flat production rate:
        min sum_k dt [ price_k p + c/2 (p - r_k)^2 ]."""

    prefs: Preferences

    def horizon(self, view: IndustrialView) -> int:
        return max(view.slots_left, 1)

    def act(self, view: IndustrialView, prices: np.ndarray) -> float:
        if view.slots_left <= 0 or view.remaining_kwh <= 1e-9 or view.opens_in >= view.slots_left:
            return 0.0
        caps = np.full(view.slots_left, view.p_max_kw)
        caps[: view.opens_in] = 0.0                     # nothing runs before the shift starts
        c = self.prefs.curvature
        linear = prices[: view.slots_left] - c * view.preferred[: view.slots_left]
        return float(water_fill(view.remaining_kwh, linear, caps, c, DT)[0])
