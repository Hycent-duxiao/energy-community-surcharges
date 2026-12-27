"""Checks of every simulated slot. They read the numbers of the slot and change none; a failed one stops the run.

A run must not go on after a broken balance: its later numbers look normal. What is checked is recomputed here from the
meters and states, not taken from the code that produced them.
"""

from __future__ import annotations

import math

DT = 0.25
KWH = 1e-6              # tolerance of energies (kWh) and money ($)


class SelfCheckError(RuntimeError):
    pass


def require(condition: bool, slot: int, what: str) -> None:
    if not condition:
        raise SelfCheckError(f"slot {slot}: {what}")


def heat_balance(house, slot: int, before, after, outdoor: float, q_air: float, q_mass: float) -> None:
    """Stored heat = heat in - heat out of a two-node home, with the mean temperature of the slot from its two ends (the
    step itself is exact, so the two differ a little)."""
    air, mass = 0.5 * (before[0] + after[0]), 0.5 * (before[1] + after[1])
    stored = house.c_a * (after[0] - before[0]) + house.c_m * (after[1] - before[1])
    flows = (house.k_ao * (outdoor - air), house.k_mo * (outdoor - mass), -house.k_mg * mass, q_air, q_mass)
    size = DT * sum(abs(f) for f in flows)
    require(math.isfinite(stored) and abs(stored - DT * sum(flows)) <= 0.02 + 0.05 * size, slot, "heat balance of a home")


def before_slot(world) -> dict:
    return {"storage": world.storage.energy_kwh,
            "battery": [m.plant.battery_kwh for m in world.members if m.kind == "residential"],
            "money": _money(world)}


def _money(world) -> tuple[float, float]:
    ledgers = world.ledgers.values()
    return sum(l.energy_cost for l in ledgers), sum(l.surcharge_paid - l.surcharge_received for l in ledgers)


def after_slot(world, start: dict, result) -> None:
    t, meters = result.t, result.meters
    require(set(meters) == set(world.member_ids) and all(math.isfinite(p) for p in meters.values()), t, "a meter is missing or not finite")
    # the connection carries the members and the shared storage, nothing else
    require(abs(result.pcc_kw - (math.fsum(meters.values()) + result.storage_kw)) < 1e-6, t, "connection = members + storage")
    require(result.violation_kw == max(0.0, result.pcc_kw - result.cap_kw), t, "violation of the cap")
    # money: the energy at the tariff (exports at the feed-in price), and the surcharge on what it applies to
    bought = math.fsum(max(p, 0.0) for p in meters.values())
    sold = math.fsum(max(-p, 0.0) for p in meters.values())
    energy, surcharge = (b - a for a, b in zip(start["money"], _money(world)))
    require(abs(energy - DT * (result.tou * bought - world.feed_in * sold)) < KWH, t, "energy bills = tariff x purchases - feed-in x exports")
    charged = bought - sold if world.surcharge_on == "net" else bought
    require(abs(surcharge - DT * result.surcharge * charged) < KWH, t, "surcharge paid - received = surcharge x consumption")
    # stores: inside their limits, and moved only by the power that was metered
    s = world.storage
    keep = start["storage"] * (1.0 - s.self_discharge_per_hour * DT)
    moved = result.storage_kw * DT * (s.efficiency if result.storage_kw >= 0 else 1.0 / s.efficiency)
    require(-KWH <= s.energy_kwh <= s.capacity_kwh + KWH and abs(result.storage_kw) <= s.power_kw + 1e-9, t, "limits of the shared storage")
    require(abs(s.energy_kwh - (keep + moved)) < KWH, t, "energy balance of the shared storage")
    homes = [m for m in world.members if m.kind == "residential"]
    for m, had in zip(homes, start["battery"]):
        b, now = m.plant.battery, m.plant.battery_kwh
        require(-KWH <= now <= b.capacity_kwh + KWH, t, f"limits of the battery of {m.member_id}")
        require(-b.discharge_kw * DT / b.eta_discharge - KWH <= now - had <= b.charge_kw * b.eta_charge * DT + KWH, t,
                f"power of the battery of {m.member_id}")
    for m in world.members:
        if m.kind == "ev":
            require(all(e >= -KWH and left >= 0 for e, left, *_ in m.plant.sessions), t, "energy owed to a car")
        if m.kind != "residential":
            require(meters[m.member_id] >= -1e-9, t, f"{m.member_id} cannot export")
