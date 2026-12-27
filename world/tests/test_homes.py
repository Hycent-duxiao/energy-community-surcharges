"""The two-node homes: same equations as the shared household model, exact member predictions, settlement of the mass."""

import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from community_world import day_start, load_world, make_world, settle, snapshot
from community_world.house2 import SITE, Home2
from community_world.rules import deadband_two_node

HEM = Path(__file__).resolve().parents[3] / "household_model"


@pytest.fixture(scope="module")
def world():
    return make_world(2016, seed=1)


def homes(world):
    return [m for m in world.members if m.kind == "residential"]


def test_every_home_is_a_different_two_node_home(world):
    number = load_world(2016).section("members")["residential"]["houses"]["household"]
    assert all(isinstance(m.plant, Home2) for m in homes(world)) and len(homes(world)) == 25
    assert len(set(number.values())) == 25
    with (Path(__file__).resolve().parents[1] / "validation/home_matches.csv").open(encoding="utf-8") as f:
        assert {r["Home"]: r["Household of the Shared Model"] for r in csv.DictReader(f)} == {h: f"s{n}" for h, n in number.items()}


def test_heating_shares_are_the_validated_ones_and_leave_cooling_alone(world):
    houses = load_world(2016).section("members")["residential"]["houses"]
    share, number = houses["heating_share"], houses["household"]
    with (Path(__file__).resolve().parents[1] / "validation/heating_share.csv").open(encoding="utf-8") as f:
        assert {int(r["ResStock Home"][1:]): float(r["Share"]) for r in csv.DictReader(f)} == share
    assert all(0.0 < v <= 1.0 for v in share.values())
    before = make_world(2016, seed=1, overlay={"members": {"residential": {"houses": {"heating_share": None}}}})
    for new, old in zip(homes(world), homes(before)):
        assert new.plant.pump.share_heat == share[number[new.member_id[-4:]]]
        assert replace(new.plant.pump, share_heat=old.plant.pump.share_heat) == old.plant.pump


def test_a_changed_table_is_refused():
    bad = {"members": {"residential": {"houses": {"homes": ["public/data/households_1000/homes.csv", "0" * 64]}}}}
    with pytest.raises(ValueError, match="SHA-256"):
        make_world(2016, seed=1, overlay=bad)


@pytest.mark.skipif(not HEM.exists(), reason="the shared household model is not here")
def test_same_as_the_shared_household_model(world):
    sys.path.insert(0, str(HEM))
    pd = pytest.importorskip("pandas")
    from hem_world import load_household, solar
    from hem_world.building import Building
    from hem_world.devices import HeatPump
    houses = load_world(2016).section("members")["residential"]["houses"]
    number, heating_share = houses["household"], houses["heating_share"]
    n, t0 = 96 * 160, 96 * 150
    clock = pd.date_range("2016-01-01", periods=n, freq="15min") + pd.Timedelta(minutes=7.5)
    elevation, azimuth = solar.sun_position(clock, **SITE)
    beam, diffuse = solar.beam_and_diffuse(world.shared.solar[:n], elevation, np.asarray(solar.extraterrestrial_irradiance(clock.dayofyear)))
    for m in homes(world):
        p, cfg = m.plant, load_household(f"s{number[m.member_id[-4:]]}")
        b = Building(minutes_per_time_step=15, **cfg["BUILDING_ATTRIBUTES"])
        window = solar.window_irradiance(beam, diffuse, world.shared.solar[:n], elevation, azimuth, cfg["BUILDING_ATTRIBUTES"]["front_azimuth"])
        np.testing.assert_allclose(p.window_w[:n], window, atol=1e-6)
        ground, x = b.ground_temperature(np.arange(n) // 96 + 1), np.array([24.0, 25.0])
        b.reset(*x)
        for t in range(t0, t0 + 96 * 3):
            heat = -3.0 if t % 96 > 40 else 0.0
            b.update(world.shared.outdoor[t], world.shared.solar[t], b.internal_gain_kw(p.traces.base_load[t], p.traces.occupancy[t]),
                     heat, window[t], ground[t])
            q_air, q_mass = p.free_heat(t, 1)
            x = p.house.step(x, world.shared.outdoor[t], q_air[0] + heat, q_mass[0])
        assert abs(x[0] - b.indoor_temperature) < 0.05 and abs(x[1] - b.mass_temperature) < 0.05
        unit = HeatPump.from_config(cfg["AC_ATTRIBUTES"], 15)
        for outdoor in (0.0, 20.0, 35.0, 40.0):
            for mode in (-1, 1):
                share = heating_share[number[m.member_id[-4:]]] if mode > 0 else unit.delivered_share(mode)
                assert float(p.pump.cop(24, outdoor, mode)) == pytest.approx(unit.coefficient_of_performance(mode, 24, outdoor) * share, rel=1e-3)   # its settings are rounded to 4 decimals
        assert p.pump.p_max_kw == pytest.approx(unit.nominal_power, rel=2.5e-3, abs=0.0051)      # its settings are rounded, then the power to 0.01 kW


def test_the_members_prediction_is_exact(world):
    world.reset(day_start(2016, "06-29"))
    p = homes(world)[3].plant
    view = p.view(32)
    free, _, cool = view.zone2.linear(p.pump, view.target)
    u = np.linspace(0.0, 0.8, 32) * view.cool_limit
    reached = [p.step({"cool_kw": k}).indoor_c for k in u]
    np.testing.assert_allclose(reached, free + cool @ u, atol=1e-8)


def test_the_rule_thermostat_lands_on_the_edge_of_its_band(world):
    world.reset(day_start(2016, "07-20") + 60)
    hit = 0
    for m in homes(world):
        view = m.plant.view(1)
        power = deadband_two_node(view.zone2, view.pump, float(view.cool_limit[0]), 5.0, 22.0, float(view.target[0]))
        after = m.plant.step(power).indoor_c
        if 0 < power["cool_kw"] < min(view.pump.p_max_kw, float(view.cool_limit[0])) - 1e-9:
            hit += 1
            assert after == pytest.approx(22.0, abs=1e-6)
    assert hit > 5


def test_warmer_mass_costs_more_on_a_cooling_day(world):
    t = day_start(2016, "07-20")
    world.reset(t)
    start = snapshot(world)
    world.advance(np.zeros(96))
    end = snapshot(world)
    assert set(end["mass_c"]) == {m.member_id for m in homes(world)}
    warmer = {**end, "mass_c": {k: v + 1.0 for k, v in end["mass_c"].items()}}
    more = settle(world, start, warmer)["settle_indoor"] - settle(world, start, end)["settle_indoor"]
    heat = sum(m.plant.house.c_m for m in homes(world))           # kWh_th
    assert heat / 6 * 0.2 < more < heat / 2 * 0.4
