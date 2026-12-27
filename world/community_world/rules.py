"""Rule-based member controllers: the settings a household, an office manager, a charging
operator or a plant engineer would actually program. Same interface as the optimisers
(``horizon(view)``, ``act(view, prices)``) and the same plants; the member's private cost
(preferences.stage_cost) is still what the world books, the rule just does not minimise it.

Rules react to the posted price of the current slot only (``prices[0]``), never to the
announced surcharges further ahead: no pre-cooling for tomorrow's event, no planned shift.
Two price tiers per member (``RuleSettings``): at ``threshold`` the member takes a moderate
action, at ``threshold + tier_gap`` a strong one. All rules are stateless functions of the
view and the current price, so a probe (a non-executed rollout) sees the same rule.

* homes      deadband thermostat around the target (tight when somebody is home or will be
             within the pre-conditioning time, wide otherwise); per price tier the band moves
             ``setback_c`` in the energy-saving direction. Battery: PV surplus first; below
             ``battery_cheap_price`` it charges from the grid up to a set state of charge;
             above it, it covers the home's own load. It exports only at a price
             of ``battery_export_floor`` or more that the home also calls high.
* office     deadband thermostat around the setpoint from ``office_precondition_hours`` before
             opening until closing, wide band otherwise; per price tier a setback while open.
* ev station each car charges at full power on arrival; tier 1 halves it, tier 2 drops it to
             the minimum that still meets the car's departure (the plant enforces that floor).
* industrial even rate over what is left of the shift; tier 1 halves it, tier 2 drops it to
             the minimum that still meets the quota (enforced by the plant).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .grid import seasonal
from .plants import EVView, HomeView, IndustrialView, OfficeView, SLOTS_PER_DAY, OPEN, CLOSE
from .preferences import lognormal_draw
from .thermal import DT, HeatPump, Zone


@dataclass(frozen=True)
class RuleSettings:
    threshold: float = 0.6            # $/kWh posted price that triggers tier 1
    tier_gap: float = 0.3             # tier 2 starts at threshold + tier_gap
    setback_c: float = 1.0            # thermostat setback per tier
    band_c: float = 0.5               # half-width of the comfort deadband
    idle_band_c: float = 3.0          # half-width when nobody is (or will soon be) there
    precondition_slots: int = 4       # tight band this many slots before occupancy
    cheap_price: float | Mapping = 0.2          # battery: grid charging below, self-supply above; or {summer:, winter:}
    grid_soc: float = 1.0             # battery: grid-charge up to this state of charge
    export_reserve_soc: float = 0.2   # battery: sell only what is above this state of charge
    export_floor: float | Mapping = 0.0         # battery: ... and only when an exported kWh earns at least this

    def tier(self, price: float) -> int:
        return int(price >= self.threshold) + int(price >= self.threshold + self.tier_gap)


def draw_rule_settings(member_id: str, kind: str, section: Mapping, has_pv: bool = False) -> RuleSettings:
    """Per-member rule settings, reproducible by member id (like preferences). Homes draw their
    price threshold; the single office, station and plant use the median."""
    t = section["threshold"]
    if kind == "residential":       # many households: heterogeneous settings
        threshold = lognormal_draw(member_id, "rule-threshold", float(t["median"]), float(t["sigma"]), float(t["low"]), float(t["high"]))
    else:                           # one operator for the whole class: the typical setting, not one random draw
        threshold = float(t["median"])
    common = dict(threshold=threshold, tier_gap=float(section["tier_gap"]))
    if kind == "commercial":
        return RuleSettings(**common, setback_c=float(section["office_setback_c"]), band_c=float(section["office_band_c"]),
                            idle_band_c=float(section["office_idle_band_c"]),
                            precondition_slots=int(round(4 * float(section["office_precondition_hours"]))))
    if kind == "residential":
        return RuleSettings(**common, setback_c=float(section["home_setback_c"]), band_c=float(section["home_band_c"]),
                            idle_band_c=float(section["home_idle_band_c"]),
                            precondition_slots=int(round(4 * float(section["home_precondition_hours"]))),
                            cheap_price=section["battery_cheap_price"], export_floor=section.get("battery_export_floor", 0.0),
                            grid_soc=float(section["pv_home_grid_soc"] if has_pv else 1.0),
                            export_reserve_soc=float(section.get("battery_export_reserve_soc", 0.2)))
    return RuleSettings(**common)


def deadband(zone: Zone, pump: HeatPump, indoor: float, outdoor: float, free_heat_kw: float,
             low: float, high: float, reference: float) -> dict:
    """Least heat-pump input that lands the next temperature inside [low, high] (a modulating
    unit with an ideal deadband thermostat). COP at ``reference``, as in the plants."""
    drift = zone.step(indoor, outdoor, free_heat_kw, 0.0)
    gain = DT / zone.capacity_kwh_per_k
    heat_kw = cool_kw = 0.0
    if drift < low:
        heat_kw = (low - drift) / (gain * float(pump.cop(reference, outdoor, 1)))
    elif drift > high:
        cool_kw = (drift - high) / (gain * float(pump.cop(reference, outdoor, -1)))
    return {"heat_kw": float(min(heat_kw, pump.p_max_kw)), "cool_kw": float(min(cool_kw, pump.p_max_kw))}


def _converter_for_ac(ac_kw: float, rated_kw: float, loss: float, sign: int) -> float:
    """Converter power whose grid-side power is ``ac_kw``: charging draws p + loss p^2/rated,
    discharging delivers p - loss p^2/rated (``sign`` +1 / -1, see plants.Battery)."""
    if rated_kw <= 0 or ac_kw <= 0:
        return 0.0
    if loss <= 0:
        return float(ac_kw)
    a = loss / rated_kw
    if sign > 0:
        return float((-1.0 + np.sqrt(1.0 + 4.0 * a * ac_kw)) / (2.0 * a))
    disc = 1.0 - 4.0 * a * ac_kw
    return float((1.0 - np.sqrt(disc)) / (2.0 * a)) if disc >= 0 else float(rated_kw)


def _band(target: float, half: float, setback: float, mode: int) -> tuple[float, float]:
    """Deadband around ``target``; ``setback`` widens it on the side the unit is working against
    (``mode`` +1 heating season side, -1 cooling side, 0 both)."""
    low, high = target - half, target + half
    if mode >= 0:
        low -= setback
    if mode <= 0:
        high += setback
    return low, high


def deadband_two_node(zone2, pump, limit_kw: float, low: float, high: float, reference: float) -> dict:
    """``deadband`` for a two-node home (house2.py); ``limit_kw``: most cooling input of this slot."""
    c, heat, cool = zone2.linear(pump, np.array([reference]))
    drift = float(c[0])
    heat_kw = (low - drift) / float(heat[0, 0]) if drift < low else 0.0
    cool_kw = (high - drift) / float(cool[0, 0]) if drift > high else 0.0
    return {"heat_kw": float(min(heat_kw, pump.p_max_kw)), "cool_kw": float(min(cool_kw, limit_kw))}


@dataclass
class HomeRule:
    settings: RuleSettings

    def horizon(self, view) -> int:
        return max(self.settings.precondition_slots, 1)

    def act(self, view: HomeView, prices: np.ndarray, export: np.ndarray | None = None) -> dict:
        s = self.settings
        price = float(prices[0])
        target = float(view.target[0])
        soon = float(np.max(view.occupancy[: max(s.precondition_slots, 1)]))
        half = s.band_c if soon > 0.5 else s.idle_band_c
        band = _band(target, half, s.setback_c * s.tier(price), 0)
        zone2 = getattr(view, "zone2", None)
        if zone2 is not None:
            hvac = deadband_two_node(zone2, view.pump, float(view.cool_limit[0]), *band, target)
        else:
            free = float(view.zone.free_heat_kw(view.solar[0]))
            hvac = deadband(view.zone, view.pump, view.indoor_c, float(view.outdoor[0]), free, *band, target)
        hvac_kw = hvac["heat_kw"] + hvac["cool_kw"]
        b = view.battery
        battery_kw = 0.0
        if b.capacity_kwh > 0:
            net = float(view.base_kw[0]) + hvac_kw - float(view.pv_kw[0])
            room = (b.capacity_kwh - view.battery_kwh) / (b.eta_charge * DT)
            if net < 0:                                   # PV surplus (converter loss included)
                battery_kw = min(_converter_for_ac(-net, b.charge_kw, b.loss, +1), b.charge_kw, max(room, 0.0))
            elif price < seasonal(s.cheap_price, view.summer):      # cheap grid energy: fill up to the set level
                headroom = (s.grid_soc * b.capacity_kwh - view.battery_kwh) / (b.eta_charge * DT)
                battery_kw = min(b.charge_kw, max(headroom, 0.0))
            else:                                         # cover the home's own load
                available = view.battery_kwh * b.eta_discharge / DT
                battery_kw = -min(_converter_for_ac(net, b.discharge_kw, b.loss, -1), b.discharge_kw, max(available, 0.0))
            # sell when an export pays what this home calls a high price, and at least what the energy saves at the tariff peak
            if (export is not None and s.tier(float(export[0])) >= 1
                    and float(export[0]) >= seasonal(s.export_floor, view.summer)):
                above = max(view.battery_kwh - s.export_reserve_soc * b.capacity_kwh, 0.0) * b.eta_discharge / DT
                battery_kw = min(min(battery_kw, 0.0), -min(b.discharge_kw, above))
        return {**hvac, "battery_kw": float(battery_kw)}


@dataclass
class OfficeRule:
    settings: RuleSettings
    setpoint: float = 24.0

    def horizon(self, view) -> int:
        return max(self.settings.precondition_slots, 1)

    def act(self, view: OfficeView, prices: np.ndarray) -> dict:
        s = self.settings
        open_soon = float(np.max(view.occupied_next[: max(s.precondition_slots, 1)]))
        occupied = float(view.occupied_next[0])
        half = s.band_c if open_soon > 0.5 else s.idle_band_c
        setback = s.setback_c * s.tier(float(prices[0])) if occupied > 0.5 else 0.0
        return deadband(view.zone, view.pump, view.indoor_c, float(view.outdoor[0]), float(view.free_heat_kw[0]),
                        *_band(self.setpoint, half, setback, 0), self.setpoint)


@dataclass
class EVRule:
    settings: RuleSettings

    def horizon(self, view: EVView) -> int:
        return 1

    def act(self, view: EVView, prices: np.ndarray) -> list[float]:
        factor = (1.0, 0.5, 0.0)[self.settings.tier(float(prices[0]))]
        return [factor * view.p_max_kw for _ in view.sessions]     # the plant lifts 0 to the deadline floor


@dataclass
class IndustrialRule:
    settings: RuleSettings

    def horizon(self, view: IndustrialView) -> int:
        return 1

    def act(self, view: IndustrialView, prices: np.ndarray) -> float:
        if view.slots_left <= 0 or view.remaining_kwh <= 1e-9 or view.opens_in > 0:
            return 0.0
        even = view.remaining_kwh / (view.slots_left * DT)
        factor = (1.0, 0.5, 0.0)[self.settings.tier(float(prices[0]))]
        return float(factor * even)                                 # the plant lifts it to the quota floor
