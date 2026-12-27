"""The public interface: building a world, stepping, probing, saving a state, and what a coordinator can reach."""

import numpy as np
import pytest

from community_world import CoordinatorView, day_start, load_world, make_world, settle, snapshot
from community_world import guard

U = 0.71


@pytest.fixture(scope="module")
def world():
    return make_world(2016, seed=1)


def _window(world, level=U):
    u = np.zeros(world.L)
    u[4:20] = level
    return u


def test_members_and_day_start(world):
    assert day_start(2016, "01-01") == 0 and day_start(2016, "07-20") == 96 * 201 and day_start(2017, "07-20") == 96 * 200
    assert len(world.member_ids) == 29
    assert set(world.kinds.values()) == {"residential", "ev", "commercial", "industrial", "data_center"}


def test_probe_is_what_the_member_does_when_the_announcement_is_held(world):
    world.reset(day_start(2016, "07-20") + 48)
    u = _window(world)
    before = world.save_state()
    expected = {m: world.probe(m, u) for m in world.member_ids}
    results = world.advance(u)
    for m in world.member_ids:
        assert np.array_equal(expected[m], [r.meters[m] for r in results]), m
    world.load_state(before)
    assert world.t == day_start(2016, "07-20") + 48
    again = world.advance(u)
    assert [r.pcc_kw for r in again] == [r.pcc_kw for r in results]


def test_the_coordinators_probe_does_not_know_cars_still_to_arrive(world):
    world.reset(day_start(2016, "07-20") + 28)
    public, u = world.coordinator(), np.zeros(world.L)
    seen, exact = public.probe("ev", u), world.probe("ev", u)
    assert exact.sum() > seen.sum() + 100.0                   # morning arrivals
    assert seen.sum() / 4 == pytest.approx(world.observe().descriptors["ev"][-1], rel=1e-5)        # = the station's published plan
    for m in ("res_0001", "office", "industrial"):
        assert np.array_equal(public.probe(m, u), world.probe(m, u))


def test_the_coordinator_must_keep_to_the_announcement_rules(world):
    world.reset(day_start(2016, "07-20"))
    public, good = world.coordinator(), _window(world)
    tail, high, nan = good.copy(), good.copy(), good.copy()
    tail[-1], high[0], nan[0] = 0.1, 50.0, np.nan
    for bad in (good[:4], np.zeros(96), tail, high, nan, good - 1.0):
        with pytest.raises(ValueError):
            public.step(bad)
        with pytest.raises(ValueError):
            public.probe("office", bad)
    assert world.t == day_start(2016, "07-20")
    public.step(good)


def test_stored_energy_is_worth_the_seasons_off_peak_price(world):
    """Filling the shared storage overnight must not look like a gain in any season."""
    for day in ("01-20", "04-13", "07-20", "10-12"):
        world.reset(day_start(2016, day))
        start = snapshot(world)
        flows = [world.step(np.zeros(world.L), 60.0 if k < 12 else 0.0).storage_kw for k in range(96)]
        paid = sum(0.25 * f * world.tariff[start["t"] + k] for k, f in enumerate(flows))
        assert 0.0 < paid + settle(world, start, snapshot(world))["settle_storage"] < 0.25 * paid


def test_batteries_are_not_filled_for_nothing_in_winter(world):
    for day, grows in (("01-20", False), ("07-20", True)):
        world.reset(day_start(2016, day))
        before = sum(snapshot(world)["home_battery_kwh"].values())
        world.advance(np.zeros(24))
        after = sum(snapshot(world)["home_battery_kwh"].values())
        assert (after > before + 20.0) == grows, (day, before, after)


def test_save_and_load_continue_exactly(world):
    """A run continued from a saved state equals the uninterrupted run: EV arrivals, storage, ledgers and all."""
    world.reset(day_start(2016, "07-21") + 40)
    world.advance(np.zeros(6), np.full(6, 20.0))
    state = world.save_state()

    def go_on():
        out = [world.step(_window(world), -15.0) for _ in range(12)]
        return [r.pcc_kw for r in out], {k: vars(v).copy() for k, v in world.ledgers.items()}, world.storage.energy_kwh
    first = go_on()
    world.load_state(state)
    assert go_on() == first
    world.load_state(state)                      # a state can be loaded any number of times
    assert go_on() == first


def test_coordinator_reaches_only_public_quantities(world):
    world.reset(day_start(2016, "07-20"))
    view = world.coordinator()
    assert isinstance(view, CoordinatorView)
    public = {n for n in dir(view) if not n.startswith("_")}
    assert public == {"t", "L", "member_ids", "kinds", "storage_spec", "import_limit_kw", "observe", "probe", "step"}
    assert view.observe().t == world.t and view.import_limit_kw == 360.0
    result = view.step(np.zeros(view.L), 5.0)
    assert result.pcc_kw == pytest.approx(result.load_kw + result.storage_kw)
    assert result.load_kw == pytest.approx(sum(result.meters.values()))


def test_composition(world):
    small = make_world(2016, homes=4, devices={"pv_battery": 1, "none": 3}, policies={"residential": {"rule": 0.5, "mpc": 0.5}, "ev": "rule"})
    assert len(small.member_ids) == 8
    policies = small.audit_policies()
    assert policies["ev"] == "rule" and policies["office"] == "mpc" and policies["data_center"] == "none"
    assert sorted(policies[m] for m in small.member_ids if m.startswith("res_")) == ["mpc", "mpc", "rule", "rule"]


def test_events_are_announced_with_notice():
    events = {"calendar": "relative", "calendar_seed": 2016, "days": "season", "season": ["07-01", "07-31"], "within_day": True,
              "cap_rule": "reference", "p_ref_kw": 250.0, "rho": {"draw": "uniform", "range": [0.2, 0.35]}}
    w = make_world(2016, homes=1, devices={"none": 1}, events=events)
    start, end, cap = w.calendar.event(200)[:3]
    assert 0.65 * 250 <= cap <= 0.8 * 250 and 16 <= end - start <= 32
    w.reset(start - 17)
    assert (w.observe().known_caps == 360.0).all()                    # 4.25 h ahead: not announced yet
    w.reset(start - 16)
    assert w.observe().known_caps[16] == cap


def test_settlement_of_an_unchanged_state_is_zero(world):
    world.reset(day_start(2016, "07-20"))
    start = snapshot(world)
    assert settle(world, start, start)["settle_total"] == pytest.approx(0.0)
    world.storage.step(20.0)
    end = snapshot(world)
    v = world.config.section("evaluation")["storage_value_per_kwh"]["summer"]
    assert settle(world, start, end)["settle_storage"] == pytest.approx(v * (start["storage_kwh"] - end["storage_kwh"]))
    assert settle(world, start, end, storage_value=1.0)["settle_storage"] == pytest.approx(start["storage_kwh"] - end["storage_kwh"])


def test_a_closed_year_can_be_built_but_not_simulated(monkeypatch, tmp_path):
    closed = tmp_path / "closed.yaml"
    closed.write_text('2017: "not yet"\n')
    monkeypatch.setattr(guard, "CLOSED_YEARS", closed)
    w = make_world(2017, homes=1, devices={"none": 1})
    w.reset(0)
    with pytest.raises(RuntimeError, match="not yet"):
        w.step(np.zeros(w.L))
    with pytest.raises(RuntimeError, match="not yet"):
        w.probe("office", np.zeros(w.L))


def test_a_study_can_add_checks(monkeypatch):
    monkeypatch.setattr(guard, "CHECKS", [lambda raw, source: "W9"])
    assert make_world(2016, homes=1, devices={"none": 1}).world_version == "W9"

    def refuse(raw, source):
        raise RuntimeError("another world")
    monkeypatch.setattr(guard, "CHECKS", [refuse])
    with pytest.raises(RuntimeError, match="another world"):
        make_world(2016, homes=1, devices={"none": 1})


def test_years_share_the_community():
    a, b = load_world(2016).raw, load_world(2018).raw
    for section in ("members", "preferences", "rules", "storage"):
        assert a[section] == b[section]
