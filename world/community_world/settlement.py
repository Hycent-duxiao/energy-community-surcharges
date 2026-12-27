"""End-of-day settlement: what the state left at the end of a day is worth against the state it began with.

Every day of an evaluation starts from the same reset state (world.World.reset), and a day's running cost does not price
what is left at its end. A method could therefore look cheaper by emptying the shared storage, or by pushing EV
charging past midnight. The settlement prices the difference between the end state and the day's own
initial state with the same algorithm for every method:

* shared storage: the off-peak price of the season x (initial - end) kWh in the cells; the value is that of energy in
  the cells, best the one the coordinator plans with (the charging loss is in the efficiency of the transfer, not here);
* home batteries: the same social value as the shared storage;
* EV: the energy still owed to the cars plugged in at the end, priced at the cheapest schedule over the slots left
  before each car leaves (tariff of those slots, full power at most, charger loss included); energy that cannot be
  delivered any more before departure is reported in kWh (``settle_ev_infeasible_kwh``; no penalty exists for it in
  the social cost, and with the hard deadline floor it stays 0);
* indoor temperature, two-node homes: extra heat in air and mass, C_a dT_a and C_m dT_m, priced by what it does to the heat
  pump afterwards (``_heat_value``). With the air held at the target, extra heat in the mass leaves it exponentially: the
  share K_am / (K_am + K_mo + K_mg) into the rooms, the rest outdoors. Each kWh reaching the rooms costs cooling
  electricity in the slots in which the home cools and saves heating electricity in those in which it heats, with the
  weather, tariff and COP of the day just ended repeated.
  It stays an approximation: against the homes' simulated cost of the next two days, +1 K of mass in all homes is worth
  -20.9 $ (real -23.1) on 20 January, 16.4 (17.0) on 18 May, 10.5 (16.2) on 20 July, but -12.9 (-4.2) on 13 April and
  -2.6 (8.9) on 12 October. Report ``settle_indoor`` separately when it decides a comparison;
* indoor temperature, office (one node): C dT moved by the heat pump in the day's direction: cooling if the free-running
  temperature (day means of outdoor temperature plus solar and internal gains over the envelope conductance) is above
  the initial temperature, else heating; COP at the day's mean outdoor temperature, tariff of the end slot. The day is
  always the whole calendar day.

Not settled: a production quota still open when a window ends before the factory's deadline. Use whole days.

Add ``settle_total`` to the day's cost; a positive settlement = the day left less than it found.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np

from .grid import tou_price

DT = 0.25


def snapshot(world) -> dict:
    """Storable state of the world now: shared storage, home batteries, indoor temperatures, EV sessions."""
    out = {"t": int(world.t), "storage_kwh": float(world.storage.energy_kwh), "home_battery_kwh": {}, "indoor_c": {}, "mass_c": {},
           "ev_sessions": []}
    for m in world.members:
        p = m.plant
        if m.kind == "residential":
            out["home_battery_kwh"][m.member_id] = float(p.battery_kwh)
            out["indoor_c"][m.member_id] = float(p.indoor_c)
            if hasattr(p, "house"):
                out["mass_c"][m.member_id] = float(p.mass_c)
        elif m.kind == "commercial":
            out["indoor_c"][m.member_id] = float(p.indoor_c)
        elif m.kind == "ev":
            out["ev_sessions"] = [[float(s[0]), int(s[1])] for s in p.sessions]
    return out


def ev_cost(sessions, t_end: int, tariff, p_max: float, loss: float) -> tuple[float, float, float]:
    """(cost, kWh owed, kWh undeliverable) of the energy owed to ``sessions`` [(energy, slots left)] at ``t_end``:
    each car on its own cheapest slots among the ones left (full power at most)."""
    cost = owed = infeasible = 0.0
    full = p_max * DT
    for energy, left in sessions:
        energy, left = max(float(energy), 0.0), max(int(left), 0)
        owed += energy
        slots = sorted(range(left), key=lambda k: (tou_price(t_end + k, tariff), k))
        rest = energy
        for k in slots:
            if rest <= 1e-12:
                break
            e = min(rest, full)
            p = e / DT
            cost += tou_price(t_end + k, tariff) * (p + loss * p * p / p_max) * DT
            rest -= e
        infeasible += max(rest, 0.0)
    return cost, owed, infeasible


def _heat_value(world, m, t_end: int) -> tuple[float, float]:
    """$ per kWh of extra heat in the (air, mass) of a two-node home at ``t_end`` (module docstring); positive when the
    home has to cool it away."""
    p, h = m.plant, m.plant.house
    day = (int(t_end) - 1) // 96 * 96
    slots = np.arange(day, day + 96)
    outdoor, target = np.asarray(world.shared.outdoor)[slots], np.asarray(p.traces.target)[slots]
    q_air, q_mass = p.free_heat(day, 96)
    total = h.k_am + h.k_mo + h.k_mg
    keep = np.exp(-total * DT / h.c_m)
    toward = (h.k_am * target + h.k_mo * outdoor + q_mass) / total
    mass, trace = float(np.mean(toward)), np.empty(96)
    for _ in range(6):                                  # the day repeated until the mass is periodic (its time constant is < 1 day)
        for k in range(96):
            trace[k] = mass
            mass = keep * mass + (1.0 - keep) * toward[k]
    need = h.k_ao * (target - outdoor) + h.k_am * (target - trace) - q_air        # heat pump that holds the target; < 0 cools
    mode = np.where(need < 0, -1, 1)
    price = np.array([tou_price(t, world.tariff) for t in slots])
    value = np.where(need < 0, 1.0, -1.0) * price / np.asarray(p.pump.cop(target, outdoor, mode))
    left = keep ** np.arange(96) * (1.0 - keep) / (1.0 - keep ** 96)               # release per slot of the repeated day
    reaching_air = float(left @ value)
    return reaching_air, reaching_air * h.k_am / total


def _indoor(world, m, t0_target: float, end_c: float, t_start: int, t_end: int, mass_rise: float = 0.0) -> float:
    """Cost of moving zone ``m`` from ``end_c`` back to ``t0_target`` (negative: a saving). ``mass_rise``: how much warmer
    the mass of a two-node home is than at the start."""
    p = m.plant
    if hasattr(p, "house"):
        air, mass = _heat_value(world, m, t_end)
        return p.house.c_a * (end_c - t0_target) * air + p.house.c_m * mass_rise * mass
    first = int(t_start) // 96 * 96
    n = max(-(-int(t_end) // 96) * 96 - first, 96)
    outdoor = float(np.mean(world.shared.outdoor[first:first + n]))
    gains = p.gains(first, n) if hasattr(p, "gains") else 0.0
    free = float(np.mean(p.zone.free_heat_kw(world.shared.solar[first:first + n], gains)))
    drift_c = outdoor + free / p.zone.conductance_kw_per_k   # where the zone floats without the pump, day mean
    mode = -1 if drift_c > t0_target else 1            # the day's direction: cooling (-1) or heating (+1)
    heat = -mode * p.zone.capacity_kwh_per_k * (end_c - t0_target)                 # kWh_th the pump must move
    return heat / float(p.pump.cop(t0_target, outdoor, mode)) * tou_price(t_end, world.tariff)


def settle(world, start: Mapping, end: Mapping, storage_value: float | Mapping | None = None) -> dict:
    """Settlement fields of a day that started in ``start`` and ended in ``end`` (snapshots). ``storage_value``: $/kWh
    of energy in the cells (default: ``evaluation.storage_value_per_kwh`` of the world's configuration)."""
    res = world.config.section("members")["residential"]
    last = int(end["t"]) - 1                            # the season of the day that ended
    v_storage = world.season_value(world.config.section("evaluation")["storage_value_per_kwh"] if storage_value is None else storage_value, last)
    v_home = v_storage                                  # social value of cell energy (module docstring)
    v_home_private = world.season_value(res["terminal_value"], last)
    t_end = int(end["t"])
    storage = v_storage * (start["storage_kwh"] - end["storage_kwh"])
    home_kwh = sum(start["home_battery_kwh"][k] - end["home_battery_kwh"][k] for k in end["home_battery_kwh"])
    home = v_home * home_kwh
    ev_plant = next((m.plant for m in world.members if m.kind == "ev"), None)
    ev = owed = infeasible = 0.0
    if ev_plant is not None:
        ev, owed, infeasible = ev_cost(end["ev_sessions"], t_end, world.tariff, ev_plant.p_max_kw, ev_plant.loss)
        start_ev, _, _ = ev_cost(start["ev_sessions"], int(start["t"]), world.tariff, ev_plant.p_max_kw, ev_plant.loss)
        ev -= start_ev                                  # zero after a reset (no car plugged in at the start)
    indoor = 0.0
    for m in world.members:
        if m.member_id in end["indoor_c"]:
            rise = end["mass_c"][m.member_id] - start["mass_c"][m.member_id] if m.member_id in end["mass_c"] else 0.0
            indoor += _indoor(world, m, start["indoor_c"][m.member_id], end["indoor_c"][m.member_id], int(start["t"]), t_end, rise)
    total = storage + home + ev + indoor
    return {
        "settle_storage": storage, "settle_home_battery": home, "settle_ev": ev, "settle_indoor": indoor,
        "settle_total": total, "settle_home_battery_private": v_home_private * home_kwh, "settle_ev_owed_kwh": owed, "settle_ev_infeasible_kwh": infeasible,
        "eod_storage_kwh": end["storage_kwh"], "sod_storage_kwh": start["storage_kwh"],
        "eod_home_battery_kwh": float(sum(end["home_battery_kwh"].values())),
        "sod_home_battery_kwh": float(sum(start["home_battery_kwh"].values())),
        "eod_indoor_c": dict(end["indoor_c"]), "sod_indoor_c": dict(start["indoor_c"]),
        "eod_mass_c": dict(end["mass_c"]), "sod_mass_c": dict(start["mass_c"]),
        "eod_ev_sessions": list(end["ev_sessions"]),
    }
