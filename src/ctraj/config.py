"""Configuration loading for the trajectory experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "traj.yaml"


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
    def dt(self) -> float:
        return float(self.section("community")["dt_hours"])

    @property
    def tariff(self) -> Mapping[str, float]:
        return self.section("community")["tou"]

    @property
    def window(self) -> int:
        return int(self.section("interface")["window_slots"])

    @property
    def horizon(self) -> int:
        """L = window + tail: length of every response trajectory."""
        section = self.section("interface")
        return int(section["window_slots"]) + int(section["tail_slots"])


def _merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict:
    out = dict(base)
    for key, value in override.items():
        out[key] = _merge(out[key], value) if isinstance(value, Mapping) and isinstance(out.get(key), Mapping) and key != "policies" else value
    return out


def world_sections_of(year: int) -> dict:
    """The world-defining sections of the package's world of ``year`` (every path absolute)."""
    from . import world as _world  # noqa: F401, PLC0415  (puts the package on the path)
    from community_world.config import WORLD_SECTIONS, load_world  # noqa: PLC0415
    raw = load_world(int(year)).raw
    return {k: raw[k] for k in (*WORLD_SECTIONS, "policies")}


def on_world(base: Mapping[str, Any], own: Mapping[str, Any]) -> dict:
    """``base`` with its world sections replaced by those of the package's world ``own["world"]``, then ``own`` over it."""
    base = {**base, **world_sections_of(own["world"])} if "world" in own else base
    return _merge(base, {k: v for k, v in own.items() if k not in ("extends", "world")})


def load_config(path: str | Path | None = None) -> Config:
    """``extends: other.yaml`` (relative to this file) loads that file first and merges this one
    over it section by section; the ``policies`` section is replaced as a whole. ``world: <year>`` takes every section
    that defines the world from the package community_world, in place of the extended file's. Relative paths
    in the result are resolved against the file that was asked for, so keep scenario files next
    to the base file."""
    source = Path(path) if path is not None else DEFAULT_CONFIG
    source = source.resolve()
    with source.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, Mapping):
        raise TypeError("config must be a YAML mapping")
    if "extends" in raw or "world" in raw:
        base = load_config(source.parent / str(raw["extends"])).raw if "extends" in raw else {}
        raw = on_world(base, raw)
    return Config(source=source, raw=raw)
