"""The office's internal gains are the power its lighting and equipment draw, plus people while it is open."""

import numpy as np

from community_world import day_start, make_world


def test_gains_follow_the_base_load():
    world = make_world(2016, seed=1)
    office = next(m.plant for m in world.members if m.kind == "commercial")
    for day, open_ in (("07-20", True), ("07-23", False)):               # a Wednesday, a Saturday
        t = day_start(2016, day)
        base = world.shared.commercial_base[t : t + 96]
        people = np.zeros(96)
        if open_:
            people[32:72] = 7.0
        np.testing.assert_allclose(office.gains(t, 96), base + people)
    # the unit still holds 24 C on the design day with the largest gain
    assert office.pump.p_max_kw == 45.0
