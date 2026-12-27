"""Exogenous traces from the public data library (folder ``world/data/library``) (config section ``data``).

The library holds 1-minute CSV files in one format (time columns, unit in every column name). This
module reads the files the config names, checks each against its SHA-256 in the config, reduces
them to the 15-minute slots of the world, and stores the result in one cache file together with the
hashes it was built from. ``World`` reads only the cache, and refuses it when the hashes recorded in
the cache differ from the config, so a changed source is noticed without re-hashing 1.8 GB on every
world construction.

Reduction to 15 minutes:
  * temperature, irradiance, electric power: mean of the 15 minutes;
  * tariff, occupancy, thermostat target: value at the start of the slot (constant within a slot
    for the tariff; the sampling the earlier testbed used for behaviour);
  * laundry: number of task starts (0 -> 1) in the slot.

Base load of the homes: ResStock ``Equipment Electric Power`` (everything except heating, cooling,
EV and PV; our thermal model computes the heat pump from the 2016 weather). ResStock runs on 2018
weather; 2016-01-01 is a Friday and 2018-01-05 the first Friday of 2018, so 2016 day d takes 2018
day d + offset, keeping weekdays aligned; days past the end of the source move back by 364 days (52 whole weeks), so the
last days of 2016 take early January 2018 with their own weekday.
The office base load (ComStock, interior lighting + equipment, also 2018) is aligned the same way.
Other years (scripts/build_year_data.py): offset = days from 1 January 2018 to the first 2018 date with
the weekday of 1 January of that year (2017: 6, 2018: 0). Holidays of the source year are not moved.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

import numpy as np

SLOT_MINUTES = 15


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sources(section: Mapping) -> dict[str, tuple[str, str]]:
    """Every source file of the ``data`` section: {key: (path relative to the library, sha256)}."""
    out = {"weather": tuple(section["weather"]), "tariff": tuple(section["tariff"])}
    for home, entry in section["behavior"].items():
        out[f"behavior/{home}"] = tuple(entry)
    for home, entry in section["base_load"]["files"].items():
        out[f"base_load/{home}"] = tuple(entry)
    if isinstance(section.get("commercial"), (list, tuple)):
        out["commercial"] = tuple(section["commercial"])
    return out


def _read(path: Path, columns: list[str]):
    import pandas as pd

    frame = pd.read_csv(path, usecols=["local_time", *columns])
    if len(frame) % SLOT_MINUTES:
        raise ValueError(f"{path}: {len(frame)} rows is not a whole number of slots")
    return frame


def _slots(values: np.ndarray, how: str) -> np.ndarray:
    blocks = np.asarray(values, dtype=float).reshape(-1, SLOT_MINUTES)
    if how == "mean":
        return blocks.mean(axis=1)
    if how == "first":
        return blocks[:, 0].copy()
    raise ValueError(how)


def _starts(flag: np.ndarray) -> np.ndarray:
    flag = np.asarray(flag, dtype=int)
    rising = np.concatenate([[flag[0] > 0], np.diff(flag) > 0]).astype(int)
    return rising.reshape(-1, SLOT_MINUTES).sum(axis=1)


def locate(rel: str, roots) -> Path:
    """``rel`` under the first root that holds it (the library, then ``data.library_extra``: files built here for
    other years, outside the shared library)."""
    for root in roots:
        if (Path(root) / rel).exists():
            return Path(root) / rel
    raise FileNotFoundError(f"{rel} under none of {[str(r) for r in roots]}")


def build_cache(section: Mapping, library: Path, out: Path, verify: bool = True, extra=()) -> Path:
    """Read the sources, check their SHA-256, reduce to 15-minute slots and write ``out`` (npz).
    ``extra``: further roots searched after ``library`` (``data.library_extra``)."""
    roots = [Path(library), *map(Path, extra)]
    files = sources(section)
    if verify:
        for key, (rel, expected) in files.items():
            found = sha256(locate(rel, roots))
            if found != expected:
                raise ValueError(f"SHA-256 of {rel} is {found}, config says {expected}")
    arrays: dict[str, np.ndarray] = {}
    w = _read(locate(files["weather"][0], roots), ["Outdoor Drybulb Temperature [C]", "Downwelling Global Solar [W/m2]"])
    arrays["outdoor"] = _slots(w["Outdoor Drybulb Temperature [C]"].to_numpy(), "mean")
    arrays["solar"] = _slots(w["Downwelling Global Solar [W/m2]"].to_numpy(), "mean")
    slots = len(arrays["outdoor"])
    t = _read(locate(files["tariff"][0], roots), ["Electricity Pricing [$/kWh]"])
    arrays["price"] = _slots(t["Electricity Pricing [$/kWh]"].to_numpy(), "first")
    offset = int(section["base_load"].get("offset_days", 0))
    for home in section["behavior"]:
        b = _read(locate(files[f"behavior/{home}"][0], roots), ["Occupancy [-]", "Target Temperature [C]", "Laundry Demand [-]"])
        arrays[f"occupancy_{home}"] = _slots(b["Occupancy [-]"].to_numpy(), "first")
        arrays[f"target_{home}"] = _slots(b["Target Temperature [C]"].to_numpy(), "first")
        arrays[f"laundry_{home}"] = _starts(b["Laundry Demand [-]"].to_numpy()).astype(float)
    per_day = 24 * 60 // SLOT_MINUTES

    def realign(year: np.ndarray) -> np.ndarray:      # source day d + offset for world day d; past the source's end,
        days = len(year) // per_day                     # moved back by whole weeks (364 days), so it keeps its weekday
        if days < 1 or offset < 0:
            raise ValueError(f"base-load source of {days} days with offset {offset}: needs a day and offset >= 0")
        weeks = 7 * (days // 7) if days >= 7 else days   # a source shorter than a week (tests): plain wrap, no weekday
        src = np.arange(slots // per_day) + offset
        while (src >= days).any():
            src = np.where(src >= days, src - weeks, src)
        index = src[:, None] * per_day + np.arange(per_day)[None, :]
        return year[index.reshape(-1)]

    for home in section["base_load"]["files"]:
        r = _read(locate(files[f"base_load/{home}"][0], roots), ["Equipment Electric Power [kW]"])
        arrays[f"base_{home}"] = realign(_slots(r["Equipment Electric Power [kW]"].to_numpy(), "mean"))
    if "commercial" in files:                       # ComStock office, also 2018: same weekday alignment
        column = str(section.get("commercial_column", "Base Load Electric Power [kW]"))
        c = _read(locate(files["commercial"][0], roots), [column])
        arrays["commercial_base"] = realign(_slots(c[column].to_numpy(), "mean"))
    for key, value in arrays.items():
        if len(value) != slots:
            raise ValueError(f"{key}: {len(value)} slots, weather has {slots}")
    hashes = np.array([f"{key}={files[key][0]}={files[key][1]}" for key in sorted(files)])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, _sources=hashes, _settings=np.array(_settings(section)), **arrays)
    return out


def _settings(section: Mapping) -> list[str]:
    """Read settings besides the files that change the cache content (checked when the cache records them)."""
    return [f"offset_days={int(section['base_load'].get('offset_days', 0))}", "wrap=whole_weeks",
            f"commercial_column={section.get('commercial_column', 'Base Load Electric Power [kW]')}"]


def load_cache(section: Mapping, path: Path) -> dict[str, np.ndarray]:
    """The cache written by ``build_cache``; refused if it was built from other files than the config names."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run scripts/build_shared_cache.py")
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    expected = {f"{key}={rel}={digest}" for key, (rel, digest) in sources(section).items()}
    if set(arrays.pop("_sources").tolist()) != expected:
        raise ValueError(f"{path} was built from other source files than the config names: rebuild it")
    settings = arrays.pop("_settings", None)     # older caches do not record them: refused
    if settings is None or settings.tolist() != _settings(section):
        raise ValueError(f"{path} was built with other settings {None if settings is None else settings.tolist()} than the config's {_settings(section)}: rebuild it")
    return arrays
