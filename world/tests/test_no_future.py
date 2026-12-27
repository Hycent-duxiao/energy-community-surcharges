"""What the coordinator can see must not depend on what it cannot know yet.

At random slots of all four seasons, everything unknown at that moment is replaced: the cars still to arrive (random
stream of the station) and the capacity events not announced yet. All a coordinator may use must stay bit for bit. The
exact probe of the evaluation is the positive control: it knows the arrivals, so it has to change. Weather, tariff and the
homes' own base load and occupancy are known in advance by assumption (README), so they are not replaced.
"""

import numpy as np
import pytest

from community_world import day_start, make_world

RULE = {"calendar": "relative", "calendar_seed": 2016, "days": "season", "season": ["01-01", "12-31"], "within_day": True,
        "p_ref_kw": 250.0, "rho": {"draw": "uniform", "range": [0.20, 0.35]}}
KINDS = ("res_0001", "res_0004", "res_0015", "ev", "office", "industrial", "data_center")


@pytest.fixture(scope="module", params=[None, RULE], ids=["no events", "events"])
def world(request):
    return make_world(2016, seed=1, events=request.param)


def seen(world, u):
    view = world.coordinator()
    obs = view.observe()
    out = {"tou": obs.tou, "caps": obs.known_caps, "soc": obs.storage_soc, "plan": view.import_limit_kw}
    out |= {f"descriptor {k}": v for k, v in obs.descriptors.items()} | {f"meter {k}": v for k, v in obs.last_meters.items()}
    out |= {f"probe {k}": view.probe(k, u) for k in KINDS}
    return {k: np.array(v) for k, v in out.items()}


def replace_the_future(world, rng):
    """Other arrivals from now on, and other events wherever none is announced yet."""
    station = next(m.plant for m in world.members if m.kind == "ev")
    station.rng = np.random.default_rng(int(rng.integers(2 ** 31)))
    calendar, t = world.calendar, world.t
    if not hasattr(calendar, "event"):
        return
    known = t + int(round(4 * calendar.notice_h))
    original = calendar.event

    def event(day):
        start, end, cap = original(day)
        if start <= known or end <= start:
            return start, end, cap
        later = max(known + 1, start + int(rng.integers(-8, 9)))
        return later, later + int(rng.integers(8, 33)), float(cap * rng.uniform(0.3, 0.9))
    draws = {}
    calendar.event = lambda day: draws.setdefault(day, event(day))


@pytest.mark.parametrize("month", ["01", "04", "07", "10"])
def test_nothing_the_coordinator_sees_depends_on_the_unknown_future(world, month):
    rng, exact_changed = np.random.default_rng(int(month)), 0
    for _ in range(3):
        day = day_start(2016, f"{month}-{int(rng.integers(2, 28)):02d}")
        hour = int(rng.integers(24, 84))
        world.reset(day)
        u = np.zeros(world.L)
        u[4:16] = 0.3
        world.advance(np.zeros(hour), np.full(hour, 5.0))
        now = seen(world, u)
        exact = world.probe("ev", u)
        try:
            replace_the_future(world, rng)
            other = seen(world, u)
            exact_changed += not np.array_equal(exact, world.probe("ev", u))
        finally:
            world.calendar.__dict__.pop("event", None)
        assert now.keys() == other.keys()
        for name in now:
            assert np.array_equal(now[name], other[name]), (name, day // 96, hour)
    assert exact_changed > 0          # the replacement does reach what knows the future
