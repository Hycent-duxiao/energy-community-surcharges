"""The content lock: every file that affects results is in the manifest, and the caches name the sources they come from."""

import json

import numpy as np
import pytest

from community_world import YEARS, load_world, shared_data, version


def test_files_match_the_manifest():
    assert version.digests() == json.loads(version.MANIFEST.read_text())
    version.require(version.fingerprint())
    with pytest.raises(RuntimeError, match="was set up with"):
        version.require("0" * 64)


def test_what_the_manifest_covers():
    names = set(version.digests())
    assert {"VERSION", "community_world/world.py", "configs/base.yaml", "data/shared_cache_2018.npz", "data/home_configs/0025.yaml"} <= names
    assert "configs/closed_years.yaml" not in names


@pytest.mark.parametrize("year", YEARS)
def test_cache_names_its_sources(year):
    data = load_world(year).section("data")
    arrays = shared_data.load_cache(data, data["cache"])
    days = 366 if year == 2016 else 365
    assert all(len(v) == 96 * days and np.isfinite(v).all() for v in arrays.values())
    other = dict(data, weather=[data["weather"][0], "0" * 64])
    with pytest.raises(ValueError, match="other source files"):
        shared_data.load_cache(other, data["cache"])
