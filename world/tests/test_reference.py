"""Stored results: the loads of three days (08:00-20:00) by class. Whoever changes a number of the world sees it here.

Meant to change? Rebuild with ``python tests/test_reference.py --write``, and say in the change log what moved and why."""

import csv
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from community_world import day_start, make_world

FILE = Path(__file__).with_name("reference_loads.csv")
DAYS = ((2016, "01-20"), (2016, "07-20"), (2017, "10-12"))
KINDS = ("residential", "ev", "commercial", "industrial", "data_center")


def simulate():
    rows = []
    for year, md in DAYS:
        world = make_world(year, seed=1)
        world.reset(day_start(year, md) + 32)
        for k in range(48):
            u = np.zeros(world.L)
            u[: max(0, min(24, 44 - k))] = 0.4 * (28 <= k < 44)          # a surcharge from 15:00 to 19:00
            r = world.step(u, 0.0)
            rows.append([year, md, r.t % 96] + [sum(p for m, p in r.meters.items() if world.kinds[m] == kind) for kind in KINDS])
    return rows


def test_loads_are_the_stored_ones():
    with open(FILE, newline="", encoding="utf-8") as f:
        stored = list(csv.reader(f))[1:]
    now = simulate()
    assert [row[:3] for row in stored] == [[str(v) for v in row[:3]] for row in now]
    gap = np.abs(np.array([row[3:] for row in stored], float) - np.array([row[3:] for row in now], float))
    assert gap.max() < 0.01, dict(zip(KINDS, gap.max(0)))                # kW; machines differ by about 1e-7


if __name__ == "__main__" and "--write" in sys.argv:
    with open(FILE, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["year", "day", "slot", *KINDS])
        out.writerows([[*row[:3], *(f"{v:.4f}" for v in row[3:])] for row in simulate()])
