"""The standing guards: every slot checks itself, seasonal values follow the date, prices and seasons are written once."""

import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from community_world import day_start, grid, make_world
from community_world.selfcheck import SelfCheckError

CODE = Path(__file__).resolve().parents[1] / "community_world"


@pytest.fixture(scope="module")
def world():
    return make_world(2016, seed=1)


@pytest.fixture()
def ready(world):
    world.reset(day_start(2016, "07-20") + 60)
    return world


# ---------------------------------------------------------------- every slot checks itself
def _broken_storage(w, monkeypatch):
    step = type(w.storage).step
    monkeypatch.setattr(type(w.storage), "step", lambda self, p: step(self, p) + 1.0)


def _broken_bill(w, monkeypatch):
    book = w._book
    def wrong(m, ledger, *a, **k):
        book(m, ledger, *a, **k)
        ledger.energy_cost += 0.01
    monkeypatch.setattr(w, "_book", wrong)


def _broken_surcharge(w, monkeypatch):
    book = w._book
    def wrong(m, ledger, *a, **k):
        book(m, ledger, *a, **k)
        ledger.surcharge_received += 0.01
    monkeypatch.setattr(w, "_book", wrong)


def _broken_battery(w, monkeypatch):
    home = next(m.plant for m in w.members if m.kind == "residential" and m.plant.battery.capacity_kwh > 0)
    run = w._run
    def wrong(m, plant, schedule):
        out = run(m, plant, schedule)
        if plant is home:
            home.battery_kwh += 50.0
        return out
    monkeypatch.setattr(w, "_run", wrong)


@pytest.mark.parametrize("spoil, says", [(_broken_storage, "shared storage"), (_broken_bill, "energy bills"),
                                         (_broken_surcharge, "surcharge paid"), (_broken_battery, "battery")])
def test_a_broken_balance_stops_the_run(ready, monkeypatch, spoil, says):
    ready.step(np.full(ready.L, 0.0), 5.0)          # sound before
    spoil(ready, monkeypatch)
    with pytest.raises(SelfCheckError, match=says):
        ready.step(np.zeros(ready.L), 5.0)


def test_a_home_that_makes_heat_from_nothing_stops_the_run(ready, monkeypatch):
    home = next(m.plant for m in ready.members if m.kind == "residential")
    step = type(home.house).step
    monkeypatch.setattr(type(home.house), "step", lambda self, x, *a: step(self, x, *a) + np.array([0.5, 0.5]))
    with pytest.raises(SelfCheckError, match="heat balance"):
        ready.step(np.zeros(ready.L), 0.0)


# ---------------------------------------------------------------- seasons follow the date
@pytest.mark.parametrize("year", [2016, 2017])
def test_tariff_and_stored_energy_change_with_the_season(world, year):
    w = world if year == 2016 else make_world(year, seed=1)
    value = w.config.section("evaluation")["storage_value_per_kwh"]
    assert w.season_value(value, day_start(year, "10-01") - 1) == value["summer"]
    for md, summer in (("01-20", False), ("05-31", False), ("06-01", True), ("09-29", True), ("10-03", False)):
        t = day_start(year, md)
        assert w.season_value(value, t) == value["summer" if summer else "winter"], md
        prices = grid.tou_vector(t, 96, w.tariff)
        assert (prices.max() > 0.3) == summer, md
        # stored energy is worth about the season's cheapest price: never enough to fill a store for its own sake
        assert 0.9 * prices.min() < w.season_value(value, t) <= prices.min() + 0.002, md


# ---------------------------------------------------------------- each thing written once
def _code(path):
    text = re.sub(r'"""[\s\S]*?"""', "", path.read_text(encoding="utf-8"))
    return "\n".join(line.split("#")[0] for line in text.splitlines())


def test_no_prices_or_limits_written_in_the_code():
    bad = re.compile(r"(?<![\w.])(0\.253\d*|0\.356\d*|0\.354|0\.199\d*|0\.218\d*|0\.08|0\.71|1\.42|360\.0|300\.0)(?![\w.])")
    found = [f"{p.name}: {line.strip()}" for p in CODE.glob("*.py") for line in _code(p).splitlines() if bad.search(line)]
    assert not found, found


@pytest.mark.parametrize("formula, where", [
    (r"def tou_price\(", {"grid.py"}), (r"def tou_vector\(", {"grid.py"}), (r"def summer_slots\(", {"grid.py"}),
    (r"def seasonal\(", {"grid.py"}), (r"surcharge_paid \+=", {"world.py"}), (r"energy_cost \+=", {"world.py"}),
    (r"def settle\(", {"settlement.py"}), (r"def _heat_value\(", {"settlement.py"}),
    (r"def cooling_rated\(", {"thermal.py"}), (r"def heating_rated\(", {"thermal.py"})])
def test_one_implementation(formula, where):
    assert {p.name for p in CODE.glob("*.py") if re.search(formula, _code(p))} == where
