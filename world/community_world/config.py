"""World configurations: yaml files with ``extends``, and the settings a study puts on top.

A configuration holds the sections ``community`` (tariff, connection limit, events), ``members``, ``preferences``,
``policies``, ``rules``, ``storage``, ``data``, ``paths`` and ``interface`` (length of an announcement and its ceiling).
Sections of a study's own method may sit beside them; the world does not read them.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
YEARS = (2016, 2017, 2018)
# sections of a year file that define the world; ``policies`` and the events are the study's to choose
WORLD_SECTIONS = ("community", "members", "preferences", "rules", "storage", "data", "paths")
# keys that hold paths: made absolute against the file that defines them
PATH_KEYS = (("paths", "*"), ("data", "library"), ("data", "cache"), ("data", "library_extra", "[]"),
             ("community", "event", "cap_table"), ("community", "event", "baseline_table"))


@dataclass(frozen=True)
class Config:
    source: Path
    raw: Mapping[str, Any]

    def section(self, name: str) -> Mapping[str, Any]:
        value = self.raw.get(name)
        if not isinstance(value, Mapping):
            raise KeyError(f"missing config section: {name}")
        return value

    def path(self, name: str) -> Path:
        return (self.source.parent / str(self.section("paths")[name])).resolve()

    @property
    def window(self) -> int:
        """Slots of an announcement that may carry a surcharge."""
        return int(self.section("interface")["window_slots"])

    @property
    def horizon(self) -> int:
        """L = window + tail: length of an announcement and of every response trajectory."""
        section = self.section("interface")
        return int(section["window_slots"]) + int(section["tail_slots"])


def merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict:
    """``override`` over ``base``, section by section; ``policies`` is replaced as a whole."""
    out = dict(base)
    for key, value in override.items():
        both = isinstance(value, Mapping) and isinstance(out.get(key), Mapping) and key != "policies"
        out[key] = merge(out[key], value) if both else value
    return out


def _absolute(value, base: Path):
    if value is None:
        return None
    path = Path(str(value))
    return str(path if path.is_absolute() else (base / path).resolve())


def _apply(node: Any, keys: tuple, base: Path) -> None:
    if not isinstance(node, dict) or not keys:
        return
    head, *rest = keys
    if head == "*":
        for key in list(node):
            node[key] = _absolute(node[key], base)
    elif head in node:
        if not rest:
            node[head] = _absolute(node[head], base)
        elif rest == ["[]"]:
            node[head] = None if node[head] is None else [_absolute(v, base) for v in node[head]]
        else:
            _apply(node[head], tuple(rest), base)


def read(path: str | Path) -> dict:
    """The sections of a yaml file after ``extends``, every path absolute."""
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    own = {k: deepcopy(v) for k, v in raw.items() if k != "extends"}
    for keys in PATH_KEYS:
        _apply(own, keys, path.parent)
    return merge(read(path.parent / str(raw["extends"])), own) if "extends" in raw else own


def world_file(year: int) -> Path:
    path = CONFIGS / f"world_{int(year)}.yaml"
    if not path.exists():
        raise ValueError(f"no world of year {year}; there are {YEARS}")
    return path


def load_world(year: int, *overlays: Mapping[str, Any]) -> Config:
    """Configuration of the world of ``year`` with ``overlays`` merged over it in order (their paths absolute)."""
    raw = read(world_file(year))
    for overlay in overlays:
        raw = merge(raw, deepcopy(dict(overlay)))
    return Config(source=world_file(year), raw=raw)
