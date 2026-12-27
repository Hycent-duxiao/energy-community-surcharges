"""scripts/build_year_data.py: the rules by which another year's files are chosen."""

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_year_data as build      # noqa: E402

from community_world import load_world      # noqa: E402


def test_matching_keeps_each_homes_scale():
    members = {1: 1000.0, 2: 5000.0, 3: 9000.0}
    candidates = {10: 8800.0, 11: 1100.0, 12: 4900.0, 13: 20000.0}
    assert build.match(members, candidates) == [11, 12, 10]           # nearest in log ratio, one each, in member order


def test_no_building_serves_two_years():
    listed = yaml.safe_load((ROOT / "configs/base_load_sources.yaml").read_text())
    used = {y: [build.bldg_of(rel) for _, (rel, _) in sorted(load_world(y).raw["data"]["base_load"]["files"].items())] for y in (2016, 2017, 2018)}
    assert all(used[y] == listed[y] and len(set(used[y])) == 25 for y in used)
    assert not (set(used[2016]) & set(used[2017]) or set(used[2016]) & set(used[2018]) or set(used[2017]) & set(used[2018]))


def test_weekdays_stay_aligned():
    assert [build.base_load_offset(y) for y in (2016, 2017, 2018)] == [4, 6, 0]
