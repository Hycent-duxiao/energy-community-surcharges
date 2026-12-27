"""Frozen world model: a version and the SHA-256 of everything that defines the simulated world.

``configs/world_freeze.json`` (written by ``scripts/world_freeze.py write``) records
  * ``world_model``: version and fingerprint of the package community_world (its manifest covers the world's code, base
    configuration, home parameters and 15-minute caches);
  * ``files``: this study's own world setting, the cap rule (configs/years/event_rule.yaml);
  * ``worlds``: per year, the digest of the world-defining sections of the year config, after ``extends`` and with
    every path made relative to the code root (the library files themselves are bound by the SHA-256 the ``data``
    section lists and the cache checks).

A config with ``world_freeze: <path relative to the code root>`` (the year configs, and every config composed from
them) is checked when a World is built: any difference refuses the world. Keys a run may set on top of the year
world (events, member policies, the realistic-descriptor disclosure) are not part of the digest (OVERLAYS); anything
else that changes the world needs a new frozen version. ``world_freeze: null`` turns the check off (tests of
world variants only; the timeline pipeline refuses a composed config without it).
"""
from __future__ import annotations

import hashlib
import json
import os
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
SECTIONS = ("community", "members", "preferences", "rules", "storage", "data", "paths")
# set by a run on top of the year world: (section, key, ...) removed from the digest
OVERLAYS = (("community", "event"), ("members", "residential", "disclosure"), ("paths", "runs"))
PATH_KEYS = (("data", "library"), ("data", "cache"), ("data", "library_extra"), ("paths", "member_assets"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def world_model() -> dict:
    """Version and fingerprint of the world model package; raises when its files differ from its own manifest."""
    from . import world as _world   # noqa: F401, PLC0415  (puts the package on the path)
    from community_world import version   # noqa: PLC0415
    return {"version": version.VERSION, "fingerprint": version.fingerprint()}


def study_files() -> list[Path]:
    return [ROOT / "configs" / "years" / "event_rule.yaml"]


def _rel(p: str) -> str:
    return os.path.relpath(Path(p).resolve(), ROOT)


def world_sections(raw: Mapping, source: Path) -> dict:
    """The world-defining part of a config (``load_config`` semantics: relative paths against ``source``)."""
    from .pipeline.compose import absolutize   # noqa: PLC0415
    out = absolutize({k: deepcopy(raw[k]) for k in SECTIONS if k in raw}, source)
    for keys in OVERLAYS:
        node = out
        for k in keys[:-1]:
            node = node.get(k, {}) if isinstance(node, dict) else {}
        if isinstance(node, dict):
            node.pop(keys[-1], None)
    for sec, key in PATH_KEYS:
        v = out.get(sec, {}).get(key)
        if v is not None:
            out[sec][key] = [_rel(x) for x in v] if isinstance(v, list) else _rel(v)
    return out


def digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def snapshot(version: str, year_configs: Mapping[int, Path]) -> dict:
    from .config import load_config   # noqa: PLC0415
    worlds = {}
    for year, path in year_configs.items():
        c = load_config(path)
        worlds[str(year)] = digest(world_sections(c.raw, c.source))
    return {"version": version,
            "world_model": world_model(),
            "files": {_rel(p): sha256(p) for p in study_files()},
            "worlds": worlds}


@lru_cache(maxsize=None)
def _verified_files(manifest_path: str, mtime: float) -> str:
    m = json.loads(Path(manifest_path).read_text())
    for rel, want in m["files"].items():
        p = ROOT / rel
        if not p.exists() or sha256(p) != want:
            raise RuntimeError(f"world model {m['version']} is frozen: {rel} differs from {manifest_path} "
                               "(a changed world setting needs a new version)")
    now = world_model()
    if now != m["world_model"]:
        raise RuntimeError(f"world model {m['version']} is frozen on {m['world_model']}, found {now}")
    return m["version"]


def check(raw: Mapping, source: Path) -> str | None:
    """Version of the frozen world ``raw`` runs on, or None when the config does not ask for the check.
    Raises when anything differs."""
    rel = raw.get("world_freeze")
    if rel is None:
        return None
    path = (ROOT / str(rel)).resolve()
    if not path.exists():
        raise RuntimeError(f"{path} missing: the config asks for the frozen world model")
    version = _verified_files(str(path), path.stat().st_mtime)
    m = json.loads(path.read_text())
    year = str(raw.get("community", {}).get("year"))
    if year not in m["worlds"]:
        raise RuntimeError(f"world model {version} has no frozen world of year {year}")
    if digest(world_sections(raw, Path(source))) != m["worlds"][year]:
        raise RuntimeError(f"world model {version}: the config's world sections differ from the frozen {year} world "
                           "(only events, member policies and the disclosure may be set on top)")
    _check_event_rule(raw, version)
    return version


RULE_KEYS = ("cap_rule", "p_ref_kw", "p_ref_profile_kw", "p_ref_seasonal_kw", "rho")


def _check_event_rule(raw: Mapping, version: str) -> None:
    """Events are set on top of the year world, but their cap rule must be the frozen one (configs/years/event_rule.yaml,
    whose SHA-256 the manifest binds): a relative calendar may not carry other rule constants."""
    import yaml  # noqa: PLC0415
    event = (raw.get("community") or {}).get("event") or {}
    if event.get("calendar") != "relative":
        return
    rule = yaml.safe_load((ROOT / "configs" / "years" / "event_rule.yaml").read_text())
    for k in RULE_KEYS:
        if json.dumps(event.get(k), sort_keys=True) != json.dumps(rule.get(k), sort_keys=True):
            raise RuntimeError(f"world model {version}: community.event.{k} differs from the frozen event rule "
                               "(configs/years/event_rule.yaml)")
