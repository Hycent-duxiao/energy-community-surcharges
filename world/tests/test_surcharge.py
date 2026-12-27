"""The surcharge applies to net consumption: an exported kWh earns feed-in + surcharge, and it stays a transfer."""

import numpy as np
import pytest

from community_world import controllers, day_start, make_world
from community_world.grid import tou_price

U = 0.71


def evening(world, on: bool):
    """20 July from 15:00 to 24:00 with the highest surcharge from 16:00 to 20:00."""
    t0 = day_start(2016, "07-20") + 60
    world.reset(t0)
    slots = []
    for t in range(t0, t0 + 36):
        idx = np.arange(world.L) + t
        u = np.where((idx >= t0 + 4) & (idx < t0 + 20), U, 0.0) if on else np.zeros(world.L)
        slots.append((t, float(u[0]), world.step(u).meters))
    return slots


def exported(slots):
    return sum(max(-p, 0.0) for _, u, meters in slots[4:20] for m, p in meters.items() if m.startswith("res")) / 4


@pytest.fixture(scope="module")
def net():
    return make_world(2016, seed=1)


def test_batteries_supply_the_neighbours_only_when_exports_earn_the_surcharge(net):
    assert net.surcharge_on == "net"
    assert exported(evening(net, on=False)) < 5
    imports_only = make_world(2016, seed=1, overlay={"community": {"surcharge_on": "import"}})
    assert exported(evening(imports_only, on=True)) < 5
    assert exported(evening(net, on=True)) > 20


def test_ledgers_keep_the_surcharge_apart_from_the_bill(net):
    slots = evening(net, on=True)
    u = np.array([s[1] for s in slots])
    tariff = np.array([tou_price(t, net.tariff) for t, _, _ in slots])
    for member, ledger in net.ledgers.items():
        power = np.array([meters[member] for _, _, meters in slots])
        buy, sell = np.clip(power, 0, None), np.clip(-power, 0, None)
        assert ledger.surcharge_paid == pytest.approx(float(u @ buy) / 4)
        assert ledger.surcharge_received == pytest.approx(float(u @ sell) / 4)
        assert ledger.energy_cost == pytest.approx(float(tariff @ buy - net.feed_in * sell.sum()) / 4)
    assert sum(l.surcharge_paid for l in net.ledgers.values()) > sum(l.surcharge_received for l in net.ledgers.values()) > 0


def test_no_plan_buys_and_sells_or_charges_and_discharges_at_once(net, monkeypatch):
    plans, solve = [], controllers.solve_qp

    def record(cost, *args, **kwargs):
        x = solve(cost, *args, **kwargs)
        if len(cost) == 7 * 32:           # a home: heat, cool, charge, discharge, import, export, comfort deviation
            plans.append(x.reshape(7, 32))
        return x

    monkeypatch.setattr(controllers, "solve_qp", record)
    evening(net, on=True)
    x = np.array(plans)
    assert len(x) > 500 and x[:, 5].max() > 1.0
    for a, b in ((0, 1), (2, 3), (4, 5)):
        assert np.minimum(x[:, a], x[:, b]).max() < 1e-6


def test_rule_homes_sell_down_to_their_reserve():
    world = make_world(2016, seed=1, policies="rule")
    slots = evening(world, on=True)
    assert exported(slots) > 10
    reserve = world.config.section("rules")["battery_export_reserve_soc"]
    for m in world.members:
        if getattr(m.plant, "battery", None) is not None:
            assert m.plant.battery_kwh >= reserve * m.plant.battery.capacity_kwh - 1e-6


def test_a_feed_in_tariff_above_the_tariff_is_refused():
    with pytest.raises(ValueError, match="feed-in"):
        make_world(2016, seed=1, overlay={"community": {"feed_in_tariff": 0.5}})
