"""Member plants: physical state, constraints, and dynamics only (no decisions, no preferences).

Every plant has
    reset(t0, rng)        start at absolute slot t0
    view(horizon)         what the member's own controller may know (state, own parameters,
                          own exogenous forecasts); a frozen dataclass
    step(command)         clip the command to physical limits, advance one slot, return Outcome
    descriptor()          the public descriptor the member discloses to the coordinator
The slot index ``t`` is the slot about to be executed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

from .week import SIMPLE as SIMPLE_WEEK, Week

import numpy as np

from .data import HomeTraces, SharedTraces
from .thermal import DT, HeatPump, Zone, cooling_rated, heating_rated, size_for_cooling

SLOTS_PER_DAY = 96


@dataclass(frozen=True)
class Outcome:
    power_kw: float                  # metered net power (import > 0), losses included
    indoor_c: float = float("nan")   # zone temperature after the step (thermal members)
    unserved_kwh: float = 0.0        # energy missed at a deadline (should stay 0)
    flex_parts: tuple = ()           # executed power of each device that has a preferred plan
    preferred_parts: tuple = ()      # that device's preferred power in this slot (same order)


def _heat_pump(pump: HeatPump, command: Mapping[str, float], indoor_ref: float, outdoor: float) -> tuple[float, float]:
    """Electric input (kW) and heat delivered (kW, + heating) for a heat/cool command.

    The COP depends on the outdoor temperature and is evaluated at the zone's comfort target
    ``indoor_ref``, not at the momentary indoor temperature: within the comfort range the real
    indoor dependence is a few percent per kelvin, whereas the Carnot-fraction formula would
    swing it by tens of percent and make the member's problem non-convex (a planner that lets
    the room drift would be rewarded by a model artefact). With this choice the controllers'
    linear model is exact, so their planning cost equals the cost the world books.

    A real unit runs in one mode at a time. Controllers plan heating and cooling as two
    variables (a convex relaxation; running both only wastes energy, so an optimiser never
    does it on purpose); if a command still holds both, the plant runs only the net mode."""
    heat_kw = max(float(command.get("heat_kw", 0.0)), 0.0)
    cool_kw = max(float(command.get("cool_kw", 0.0)), 0.0)
    cop_heat, cop_cool = float(pump.cop(indoor_ref, outdoor, 1)), float(pump.cop(indoor_ref, outdoor, -1))
    if heat_kw > 0.0 and cool_kw > 0.0:
        net = heat_kw * cop_heat - cool_kw * cop_cool
        heat_kw, cool_kw = (net / cop_heat, 0.0) if net >= 0.0 else (0.0, -net / cop_cool)
    total = heat_kw + cool_kw
    if total > pump.p_max_kw:
        heat_kw, cool_kw = heat_kw * pump.p_max_kw / total, cool_kw * pump.p_max_kw / total
    heat = heat_kw * cop_heat - cool_kw * cop_cool
    return heat_kw + cool_kw, heat


def is_workday(t, week: Week = SIMPLE_WEEK):
    """Monday to Friday under the world's day-of-week rule (week.py).
    Vectorised over slots."""
    return week.is_workday(t)


def _time_features(t: int, week: Week = SIMPLE_WEEK) -> list[float]:
    hour = (t % SLOTS_PER_DAY) * DT
    day = week.feature_day(t)
    return [math.sin(2 * math.pi * hour / 24), math.cos(2 * math.pi * hour / 24),
            math.sin(2 * math.pi * day / 7), math.cos(2 * math.pi * day / 7)]


# ---------------------------------------------------------------- homes
def disclosure_factors(home_id: str, sigma: float, seed: int) -> tuple[float, float]:
    """Multiplicative errors (heat capacity, conductance) of a home's published thermal estimate: lognormal(``sigma``),
    one fixed pair per home, from ``seed`` and the home's number only (not the world seed, not the day)."""
    z = np.random.default_rng([int(seed), int(home_id)]).standard_normal(2)
    return float(np.exp(sigma * z[0])), float(np.exp(sigma * z[1]))


@dataclass(frozen=True)
class Battery:
    """Converter power ``ch`` / ``dis`` (kW) moves eta_charge*ch / dis/eta_discharge into / out of
    the cells; on the AC side, charging draws  ch + loss*ch^2/charge_kw  and discharging delivers
    dis - loss*dis^2/discharge_kw  (resistive converter loss, ``loss`` of the power at full rating)."""

    capacity_kwh: float
    charge_kw: float
    discharge_kw: float
    eta_charge: float
    eta_discharge: float
    loss: float = 0.0

    def ac_kw(self, charge: float, discharge: float) -> float:
        """Grid-side power (+ = draw) of converter powers ``charge`` / ``discharge``."""
        draw = charge + (self.loss * charge ** 2 / self.charge_kw if self.charge_kw > 0 else 0.0)
        give = discharge - (self.loss * discharge ** 2 / self.discharge_kw if self.discharge_kw > 0 else 0.0)
        return draw - give


@dataclass(frozen=True)
class HomeView:
    t: int
    indoor_c: float
    battery_kwh: float
    zone: Zone
    pump: HeatPump
    battery: Battery
    outdoor: np.ndarray
    solar: np.ndarray
    target: np.ndarray           # targets for slots t+1 .. t+K (comfort is checked after each step)
    occupancy: np.ndarray        # same alignment as target
    base_kw: np.ndarray
    pv_kw: np.ndarray
    summer: bool = True          # season of the tariff now


@dataclass
class Home:
    home_id: str
    traces: HomeTraces
    shared: SharedTraces
    zone: Zone
    pump: HeatPump
    battery: Battery
    pv_area_eff_m2: float        # panel area x module efficiency
    pv_min_w_m2: float
    pv_performance_ratio: float = 1.0    # AC output over rated power x irradiance (inverter, warm modules, soiling, wiring)
    initial_soc: float = 0.5
    kind: str = "residential"
    t: int = 0
    indoor_c: float = 0.0
    battery_kwh: float = 0.0
    # realistic disclosure (config members.residential.disclosure, default off): the zone heat capacity
    # and conductance the home publishes (an audit / nameplate estimate instead of the simulator truth) and whether it
    # also publishes its thermostat setpoint (descriptor entry 16)
    disclosed_zone: tuple[float, float] | None = None
    disclose_setpoint: bool = False
    summer_slots: tuple[int, int] | None = None      # summer season of the tariff [first, end); None: always summer

    def disclose(self, sigma: float, seed: int) -> None:
        """Switch to the realistic descriptor: C and UA become truth x lognormal(``sigma``) factors fixed per home
        (drawn from ``seed`` and the home id only, so independent of the world seed and the day), and the current
        thermostat setpoint is appended."""
        f_cap, f_ua = disclosure_factors(self.home_id, sigma, seed)
        self.disclosed_zone = (float(self.zone.capacity_kwh_per_k * f_cap), float(self.zone.conductance_kw_per_k * f_ua))
        self.disclose_setpoint = True

    @classmethod
    def from_params(cls, home_id: str, traces: HomeTraces, shared: SharedTraces, params: Mapping,
                    design: Mapping | None = None, has_pv: bool = True, has_battery: bool = True,
                    battery_loss: float = 0.0, cooling: Mapping | None = None) -> "Home":
        """``design`` = {indoor_c, outdoor_c, margin, min_heat_carnot_fraction}: fit the pump for heating.
        ``cooling`` (optional, config ``members.residential.cooling_design``) = {rated_cop, rated_indoor_c,
        rated_outdoor_c, indoor_c, outdoor_c, solar_w_m2, margin}: the cooling Carnot fraction from a rated COP and the
        pump sized for the cooling design load, applied before the heating fit.
        ``has_pv`` / ``has_battery``: whether this home owns the rooftop PV / battery in its parameters.
        ``battery_loss``: converter loss at full power (see ``Battery``)."""
        air, ac, bess, pv = (params[k] for k in ("AIR_HEAT_DYNAMICS_ATTRIBUTES", "AC_ATTRIBUTES", "BESS_ATTRIBUTES", "PV_ATTRIBUTES"))
        capacity = float(air["C_air"]) * float(air["p_air"]) * float(air["V"]) / 1000.0
        conductance = (float(air["U"]) * float(air["A_suf"])
                       + float(air["ventilation_heat_capacity_wh_per_m3k"]) * float(air["V"]) * float(air["ACH"])) / 1000.0
        pump = HeatPump(float(ac["nominal_power"]), float(ac["efficiency"]), float(ac["max_cop"]))
        zone = Zone(capacity, conductance, float(air["A_fen"]) * float(air["SHGC"]))
        if cooling:
            pump = cooling_rated(pump, float(cooling["rated_cop"]), float(cooling["rated_indoor_c"]), float(cooling["rated_outdoor_c"]),
                                 float(cooling.get("approach_k", 0.0)))
            pump = size_for_cooling(pump, zone, float(cooling["indoor_c"]), float(cooling["outdoor_c"]),
                                    float(cooling["solar_w_m2"]), float(cooling["margin"]))
        if design:
            rated = design.get("rated")              # heating rating (AHRI H1) + approach: replaces the minimum fraction
            if rated:
                pump = heating_rated(pump, float(rated["rated_cop"]), float(rated["rated_indoor_c"]),
                                     float(rated["rated_outdoor_c"]), float(rated["approach_k"]))
            pump = pump.for_heating(conductance, float(design["indoor_c"]), float(design["outdoor_c"]), float(design["margin"]),
                                    0.0 if rated else float(design["min_heat_carnot_fraction"]))
        return cls(
            home_id=home_id, traces=traces, shared=shared,
            zone=zone,
            pump=pump,
            battery=(Battery(float(bess["capacity"]), float(bess["charge_nominal_power"]), float(bess["discharge_nominal_power"]),
                             float(bess["charge_efficiency"]), float(bess["discharge_efficiency"]), float(battery_loss))
                     if has_battery else Battery(0.0, 0.0, 0.0, 1.0, 1.0)),
            pv_area_eff_m2=float(pv["panel_area"]) * float(pv["module_efficiency"]) if has_pv else 0.0,
            pv_min_w_m2=float(pv["min_solar_radiation"]),
        )

    def pv_kw(self, solar: np.ndarray) -> np.ndarray:
        return np.where(solar < self.pv_min_w_m2, 0.0, solar * self.pv_area_eff_m2 / 1000.0) * self.pv_performance_ratio

    def reset(self, t0: int, rng: np.random.Generator) -> None:
        self.t = int(t0)
        self.indoor_c = float(self.traces.target[self.t])
        self.battery_kwh = self.initial_soc * self.battery.capacity_kwh

    def view(self, horizon: int) -> HomeView:
        t, K = self.t, int(horizon)
        solar = self.shared.window("solar", t, K)
        return HomeView(
            t=t, indoor_c=self.indoor_c, battery_kwh=self.battery_kwh,
            zone=self.zone, pump=self.pump, battery=self.battery,
            outdoor=self.shared.window("outdoor", t, K), solar=solar,
            target=self.traces.window("target", t + 1, K), occupancy=self.traces.window("occupancy", t + 1, K),
            base_kw=self.traces.window("base_load", t, K), pv_kw=self.pv_kw(solar),
            summer=self.summer_slots is None or self.summer_slots[0] <= t < self.summer_slots[1],
        )

    def step(self, command: Mapping[str, float]) -> Outcome:
        t = self.t
        outdoor = float(self.shared.outdoor[t])
        solar = float(self.shared.solar[t])
        hvac, heat = _heat_pump(self.pump, command, float(self.traces.target[t + 1]), outdoor)
        self.indoor_c = self.zone.step(self.indoor_c, outdoor, float(self.zone.free_heat_kw(solar)), heat)

        b = self.battery
        request = float(command.get("battery_kw", 0.0))      # converter power, + = charge
        charge = discharge = 0.0
        if request >= 0:
            room = (b.capacity_kwh - self.battery_kwh) / (b.eta_charge * DT)
            charge = min(request, b.charge_kw, max(room, 0.0))
            self.battery_kwh += b.eta_charge * charge * DT
        else:
            available = self.battery_kwh * b.eta_discharge / DT
            discharge = min(-request, b.discharge_kw, max(available, 0.0))
            self.battery_kwh -= discharge * DT / b.eta_discharge
        self.battery_kwh = float(np.clip(self.battery_kwh, 0.0, b.capacity_kwh))
        net = float(self.traces.base_load[t]) + hvac + b.ac_kw(charge, discharge) - float(self.pv_kw(np.asarray(solar)))
        self.t += 1
        return Outcome(power_kw=net, indoor_c=self.indoor_c)

    def descriptor(self) -> np.ndarray:
        t = self.t
        capacity, conductance = (self.disclosed_zone if self.disclosed_zone is not None
                                 else (self.zone.capacity_kwh_per_k, self.zone.conductance_kw_per_k))
        return np.array([
            self.battery_kwh / self.battery.capacity_kwh if self.battery.capacity_kwh > 0 else 0.0,
            self.indoor_c - float(self.traces.target[t]),
            float(self.traces.occupancy[t]),
            float(self.traces.base_load[t]),
            float(self.pv_kw(np.asarray(self.shared.solar[t]))),
            self.battery.capacity_kwh, self.battery.charge_kw, self.pump.p_max_kw,
            capacity, conductance,
            float(self.shared.outdoor[t]), float(np.mean(self.shared.window("outdoor", t, 32))),
            *_time_features(t, self.shared.week),
            *((float(self.traces.target[t]),) if self.disclose_setpoint else ()),
        ], dtype=np.float32)


# ---------------------------------------------------------------- office
OPEN, CLOSE = 32, 72      # 08:00 - 18:00


def office_occupied(steps, week: Week = SIMPLE_WEEK) -> np.ndarray:
    steps = np.asarray(steps)
    slot = steps % SLOTS_PER_DAY
    return (slot >= OPEN) & (slot < CLOSE) & is_workday(steps, week)


@dataclass(frozen=True)
class OfficeView:
    t: int
    indoor_c: float
    zone: Zone
    pump: HeatPump
    outdoor: np.ndarray
    free_heat_kw: np.ndarray       # solar + internal gains, slots t .. t+K-1
    occupied_next: np.ndarray      # occupancy of slots t+1 .. t+K


@dataclass
class Office:
    shared: SharedTraces
    zone: Zone
    pump: HeatPump
    internal_gain_kw: float            # when open: all gains, or with ``metered_gains`` the people alone
    unoccupied_gain_kw: float
    metered_gains: bool = False        # lighting and equipment heat the zone with the power they draw
    setpoint: float = 24.0
    kind: str = "commercial"
    t: int = 0
    indoor_c: float = 24.0

    def gains(self, start: int, length: int) -> np.ndarray:
        occupied = office_occupied(int(start) + np.arange(int(length)), self.shared.week)
        gains = np.where(occupied, self.internal_gain_kw, self.unoccupied_gain_kw)
        return gains + self.shared.window("commercial_base", int(start), int(length)) if self.metered_gains else gains

    def reset(self, t0: int, rng: np.random.Generator) -> None:
        self.t, self.indoor_c = int(t0), self.setpoint

    def view(self, horizon: int) -> OfficeView:
        t, K = self.t, int(horizon)
        free = self.zone.free_heat_kw(self.shared.window("solar", t, K), self.gains(t, K))
        return OfficeView(t, self.indoor_c, self.zone, self.pump, self.shared.window("outdoor", t, K), free,
                          office_occupied(t + 1 + np.arange(K), self.shared.week).astype(float))

    def step(self, command: Mapping[str, float]) -> Outcome:
        t = self.t
        outdoor = float(self.shared.outdoor[t])
        hvac, heat = _heat_pump(self.pump, command, self.setpoint, outdoor)
        free = float(self.zone.free_heat_kw(self.shared.solar[t], self.gains(t, 1)[0]))
        self.indoor_c = self.zone.step(self.indoor_c, outdoor, free, heat)
        net = float(self.shared.commercial_base[t]) + hvac
        self.t += 1
        return Outcome(power_kw=net, indoor_c=self.indoor_c)

    def descriptor(self) -> np.ndarray:
        t = self.t
        return np.array([
            self.indoor_c, float(office_occupied(t, self.shared.week)), float(self.shared.commercial_base[t]),
            float(self.shared.outdoor[t]), float(self.shared.solar[t]) / 1000.0,
            float(np.mean(self.shared.window("outdoor", t, 32))), *_time_features(t, self.shared.week),
        ], dtype=np.float32)


# ---------------------------------------------------------------- EV station
@dataclass(frozen=True)
class EVView:
    t: int
    sessions: tuple[tuple[float, int], ...]   # (energy still needed kWh, slots left incl. this one)
    preferred: tuple[np.ndarray, ...]         # each session's preferred power over its slots left
    p_max_kw: float
    loss: float                               # charger loss at full power


@dataclass
class EVStation:
    """Public workplace / residential charging. A session (energy needed, dwell) is exogenous;
    the driver's preferred plan is "as soon as possible": full power from plug-in until the
    car is full. Power ``p`` (kW into the car) draws  p + loss*p^2/p_max  from the grid."""

    ports: int
    p_max_kw: float
    arrival_prob: float
    arrival_hours: tuple[float, float]
    energy_kwh: tuple[float, float]
    dwell_slots: tuple[int, int]
    loss: float = 0.0
    envelope_slots: int = 0       # publish the charging envelope over this many slots (0 = do not publish)
    week: Week = SIMPLE_WEEK      # day-of-week rule (descriptor features only)
    kind: str = "ev"
    t: int = 0
    sessions: list = field(default_factory=list)
    rng: np.random.Generator | None = None

    def reset(self, t0: int, rng: np.random.Generator) -> None:
        self.t, self.sessions, self.rng = int(t0), [], rng
        self._arrivals()

    def _arrivals(self) -> None:
        """Arrivals are exogenous: every slot draws the same amount of randomness for every
        port, and a car keeps its port until it leaves (not until it is full), so occupancy
        and the random stream never depend on how the station charged. A probe or welfare
        audit therefore compares two charging plans for the same cars."""
        hour = (self.t % SLOTS_PER_DAY) * DT
        if not (self.arrival_hours[0] <= hour < self.arrival_hours[1]):
            return
        come = self.rng.random(self.ports) < self.arrival_prob
        energy = self.rng.uniform(*self.energy_kwh, size=self.ports)
        dwell = self.rng.integers(*self.dwell_slots, size=self.ports)
        for k in range(self.ports - len(self.sessions)):
            if come[k]:
                self.sessions.append([float(energy[k]), int(dwell[k]), float(energy[k]), 0])   # need, left, need at plug-in, age

    def preferred_kw(self, session, length: int) -> np.ndarray:
        """ASAP plan from plug-in, for the session's next ``length`` slots."""
        _, _, need0, age = session
        ahead = age + np.arange(int(length))
        return np.clip((need0 - ahead * self.p_max_kw * DT) / DT, 0.0, self.p_max_kw)

    def grid_kw(self, power: float) -> float:
        return power + self.loss * power ** 2 / self.p_max_kw

    def view(self, horizon: int = 0) -> EVView:
        return EVView(self.t, tuple((s[0], s[1]) for s in self.sessions),
                      tuple(self.preferred_kw(s, max(s[1], 1)) for s in self.sessions), self.p_max_kw, self.loss)

    @staticmethod
    def bounds(energy: float, slots_left: int, p_max: float) -> tuple[float, float]:
        top = min(p_max, max(energy, 0.0) / DT)
        floor = max(0.0, energy - (max(slots_left, 1) - 1) * p_max * DT) / DT
        return min(floor, top), top

    def step(self, command) -> Outcome:
        commands = list(command)
        if len(commands) != len(self.sessions):
            raise ValueError("one command per session")
        total, unserved, keep, parts, preferred = 0.0, 0.0, [], [], []
        for value, session in zip(commands, self.sessions):
            energy, left, need0, age = session
            lo, hi = self.bounds(energy, left, self.p_max_kw)
            power = float(np.clip(value, lo, hi))
            total += self.grid_kw(power)
            parts.append(power)
            preferred.append(float(self.preferred_kw(session, 1)[0]))
            energy -= power * DT
            left -= 1
            if left <= 0:
                unserved += max(energy, 0.0)
            else:                      # a full car stays plugged in until it leaves
                keep.append([max(energy, 0.0), left, need0, age + 1])
        self.sessions = keep
        self.t += 1
        self._arrivals()          # new cars plug in at the start of the next slot
        return Outcome(power_kw=total, unserved_kwh=unserved, flex_parts=tuple(parts), preferred_parts=tuple(preferred))

    def envelope(self, length: int) -> np.ndarray:
        """(2, length) cumulative energy (kWh into the cars, all plugged-in cars together) by the end
        of each coming slot: the earliest possible (full power until full) and the latest allowed (the
        least that still lets every car leave with its energy). Cars that have not arrived are not in it."""
        out = np.zeros((2, int(length)))
        ahead = np.arange(1, int(length) + 1)
        full = self.p_max_kw * DT
        for energy, left, _, _ in self.sessions:
            left = max(left, 1)
            earliest = np.minimum(energy, np.minimum(ahead, left) * full)
            out[0] += earliest
            out[1] += np.minimum(np.clip(energy - np.maximum(left - ahead, 0) * full, 0.0, None), earliest)
        return out

    def descriptor(self) -> np.ndarray:
        energies = [s[0] for s in self.sessions]
        lefts = [s[1] for s in self.sessions]
        forced = sum(self.bounds(s[0], s[1], self.p_max_kw)[0] for s in self.sessions)
        return np.array([
            len(self.sessions), sum(energies), float(np.mean(lefts)) if lefts else 0.0,
            float(min(lefts)) if lefts else 0.0, forced, self.ports * self.p_max_kw, *_time_features(self.t, self.week),
            *self.envelope(self.envelope_slots).ravel(),
        ], dtype=np.float32)


# ---------------------------------------------------------------- industrial line
@dataclass(frozen=True)
class IndustrialView:
    t: int
    remaining_kwh: float
    slots_left: int               # until today's deadline (0 = past it or no production today)
    opens_in: int                 # slots until the production window opens (0 = open now)
    p_max_kw: float
    preferred: np.ndarray         # preferred production power over the slots left (flat through the shift)


@dataclass
class IndustrialLine:
    """Two-shift plant. On workdays the shiftable production (a daily quota of energy) runs
    inside the shift window, continuously in [0, p_max]; shift auxiliaries (compressed air,
    lighting, ventilation) draw ``aux_kw`` throughout the window and ``standby_kw`` otherwise.
    Weekends: standby only. The preferred plan is an even rate through the shift (staffing,
    material flow); deviating from it costs the plant (overtime, buffers, idle crews), modelled
    as a quadratic in the deviation. Ramp limits and minimum run times are left out on purpose:
    they make the response non-convex (or complementary across slots), which the floor theory
    excludes."""

    daily_kwh: float              # shiftable production energy per workday
    p_max_kw: float
    start_slot: int               # shift window opens (slot of the day)
    deadline_slot: int            # quota must be done by this slot (window closes)
    aux_kw: float = 0.0
    standby_kw: float = 0.0
    workdays_only: bool = True
    week: Week = SIMPLE_WEEK      # day-of-week rule (production days, descriptor features)
    kind: str = "industrial"
    t: int = 0
    done_kwh: float = 0.0

    def _producing_day(self, t: int) -> bool:
        return (not self.workdays_only) or bool(is_workday(t, self.week))

    def _quota(self) -> float:
        return self.daily_kwh if self._producing_day(self.t) else 0.0

    def _slots_left(self) -> int:
        return max(self.deadline_slot - self.t % SLOTS_PER_DAY, 0) if self._quota() > 0 else 0

    def _opens_in(self) -> int:
        return max(self.start_slot - self.t % SLOTS_PER_DAY, 0)

    def _in_window(self) -> bool:
        return self._quota() > 0 and self.start_slot <= self.t % SLOTS_PER_DAY < self.deadline_slot

    def reset(self, t0: int, rng: np.random.Generator) -> None:
        self.t = int(t0)
        into = self.t % SLOTS_PER_DAY        # assume on-schedule progress when starting mid-shift
        share = min(max(into - self.start_slot, 0) / max(self.deadline_slot - self.start_slot, 1), 1.0)
        self.done_kwh = self._quota() * share

    def flat_kw(self) -> float:
        return self.daily_kwh / (max(self.deadline_slot - self.start_slot, 1) * DT)

    def preferred_kw(self, length: int) -> np.ndarray:
        slots = (self.t + np.arange(int(length))) % SLOTS_PER_DAY
        inside = (slots >= self.start_slot) & (slots < self.deadline_slot) & (self._quota() > 0)
        return np.where(inside, self.flat_kw(), 0.0)

    def view(self, horizon: int = 0) -> IndustrialView:
        left = self._slots_left()
        return IndustrialView(self.t, max(self._quota() - self.done_kwh, 0.0), left, self._opens_in(), self.p_max_kw,
                              self.preferred_kw(left))

    def background_kw(self) -> float:
        return self.aux_kw if self._in_window() else self.standby_kw

    def step(self, command) -> Outcome:
        remaining = max(self._quota() - self.done_kwh, 0.0)
        preferred = float(self.preferred_kw(1)[0])
        if self._in_window():
            lo, hi = EVStation.bounds(remaining, self._slots_left(), self.p_max_kw)
            power = float(np.clip(float(command), lo, hi))
        else:
            power = 0.0
        background = self.background_kw()
        self.done_kwh += power * DT
        last = self._in_window() and self._slots_left() == 1
        unserved = max(self._quota() - self.done_kwh, 0.0) if last else 0.0
        self.t += 1
        if self.t % SLOTS_PER_DAY == 0:
            self.done_kwh = 0.0
        return Outcome(power_kw=power + background, unserved_kwh=unserved, flex_parts=(power,), preferred_parts=(preferred,))

    def descriptor(self) -> np.ndarray:
        v = self.view()
        span = max(self.deadline_slot - self.start_slot, 1)
        on_schedule = self._quota() * min(max(self.t % SLOTS_PER_DAY - self.start_slot, 0) / span, 1.0)
        return np.array([v.remaining_kwh, v.slots_left, on_schedule - self.done_kwh, float(self._producing_day(self.t)),
                         *_time_features(self.t, self.week)], dtype=np.float32)


# ---------------------------------------------------------------- data center (rigid)
@dataclass
class DataCenter:
    shared: SharedTraces
    it_kw: float
    pue_base: float
    cooling_k: float
    t_ref: float
    pue_max: float
    workload_amp: float
    trough_h: float
    kind: str = "data_center"
    t: int = 0

    def reset(self, t0: int, rng: np.random.Generator) -> None:
        self.t = int(t0)

    def load_kw(self, t: int) -> float:
        temp = float(self.shared.outdoor[t])
        pue = min(self.pue_base + self.cooling_k * max(temp - self.t_ref, 0.0), self.pue_max)
        hour = (t % SLOTS_PER_DAY) * DT
        use = 1.0 - self.workload_amp + self.workload_amp * 0.5 * (1.0 - math.cos(2 * math.pi * (hour - self.trough_h) / 24.0))
        return self.it_kw * use * pue

    def view(self, horizon: int = 0):
        return None

    def step(self, command=None) -> Outcome:
        power = self.load_kw(self.t)
        self.t += 1
        return Outcome(power_kw=power)

    def descriptor(self) -> np.ndarray:
        return np.array([self.load_kw(self.t), float(self.shared.outdoor[self.t]), *_time_features(self.t, self.shared.week)], dtype=np.float32)


# ---------------------------------------------------------------- community storage (coordinator's asset)
@dataclass
class Storage:
    capacity_kwh: float
    power_kw: float
    efficiency: float
    self_discharge_per_hour: float
    initial_soc: float
    soc: float = 0.0

    def reset(self) -> None:
        self.soc = self.initial_soc

    @property
    def energy_kwh(self) -> float:
        return self.soc * self.capacity_kwh

    def step(self, power_kw: float) -> float:
        """Execute (clipped) power, + = charge. Returns the executed power."""
        keep = self.energy_kwh * (1.0 - self.self_discharge_per_hour * DT)
        power = float(np.clip(power_kw, -self.power_kw, self.power_kw))
        if power >= 0:
            power = min(power, max((self.capacity_kwh - keep) / (self.efficiency * DT), 0.0))
            energy = keep + self.efficiency * power * DT
        else:
            power = max(power, -max(keep * self.efficiency / DT, 0.0))
            energy = keep + power * DT / self.efficiency
        self.soc = float(np.clip(energy / self.capacity_kwh, 0.0, 1.0))
        return power
