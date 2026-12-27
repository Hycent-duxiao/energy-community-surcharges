"""Provenance manifests: which (year, day, replicate seed) went into an artifact, and the causal check.

Every step writes ``<artifact>.manifest.json`` next to its output:

    {"kind": "probes" | "closed_loop" | "model" | "eval" | "world_setting",
     "artifact": "<path>",
     "data": [[year, doy, seed, n_rows], ...],      # raw data this step consumed directly
     "parents": ["<manifest path>", ...],            # artifacts this step consumed (their data counts too)
     "in_force": [[year, doy], ...],                 # model: the days it is used on (optional)
     "note": "..."}

``days_used(m)`` is the union of the data of ``m`` and of all its parents, recursively. ``check_causal`` refuses an
artifact used on a day E when that union holds a day >= E (the data of a day may be used only after it has ended).
An evaluation calls it for every model it loads, with the day it evaluates.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .timeline import Day

KINDS = ("probes", "closed_loop", "model", "eval", "world_setting")
METHOD_KINDS = ("probes", "closed_loop", "model", "eval")
SUFFIX = ".manifest.json"


class LeakError(RuntimeError):
    """An artifact holds data of a day on or after a day it is used on."""


@dataclass
class Manifest:
    kind: str
    artifact: str
    data: list[tuple[int, int, int, int]] = field(default_factory=list)
    parents: list[str] = field(default_factory=list)
    in_force: list[tuple[int, int]] = field(default_factory=list)
    note: str = ""
    sha256: str = ""          # of the artifact file once it exists ("" = not bound; check_bound refuses it)
    parent_sha: dict = field(default_factory=dict)   # {parent manifest: sha256 of its artifact when this was made}
    held_out: list[int] = field(default_factory=list)   # model v0: the history days (doy) left out of its training

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind {self.kind} not in {KINDS}")

    def to_json(self) -> dict:
        return {"kind": self.kind, "artifact": self.artifact, "data": [list(map(int, r)) for r in self.data],
                "parents": list(self.parents), "in_force": [list(map(int, r)) for r in self.in_force], "note": self.note,
                **({"sha256": self.sha256} if self.sha256 else {}),
                **({"parent_sha": dict(self.parent_sha)} if self.parent_sha else {}),
                **({"held_out": [int(d) for d in self.held_out]} if self.held_out else {})}

    @classmethod
    def from_json(cls, obj: dict) -> "Manifest":
        return cls(obj["kind"], obj["artifact"], [tuple(r) for r in obj.get("data", [])], list(obj.get("parents", [])),
                   [tuple(r) for r in obj.get("in_force", [])], obj.get("note", ""), obj.get("sha256", ""),
                   dict(obj.get("parent_sha", {})), [int(d) for d in obj.get("held_out", [])])


def path_for(artifact: str | Path) -> Path:
    return Path(str(artifact) + SUFFIX)


def write(manifest: Manifest, path: str | Path | None = None) -> Path:
    path = Path(path) if path else path_for(manifest.artifact)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_json(), indent=1))
    return path


def read(path: str | Path) -> Manifest:
    path = Path(path)
    if not path.name.endswith(SUFFIX):
        path = path_for(path)
    if not path.exists():
        raise FileNotFoundError(f"no provenance manifest {path}: artifacts without one are refused")
    return Manifest.from_json(json.loads(path.read_text()))


def rows_from_slots(year: int, t: Sequence[int], seed: Sequence[int], slots_per_day: int = 96,
                    horizon: int = 1) -> list[tuple[int, int, int, int]]:
    """Data records from per-row slot indices and seeds (probe files, slot-error sidecars). A row at slot t whose
    targets cover t .. t + horizon - 1 (a probe: the realised response over the horizon) uses every day those slots
    touch; a day past the end of ``year`` is counted as a day of the next year."""
    t = np.asarray(t, dtype=np.int64)
    seed = np.broadcast_to(np.asarray(seed, dtype=np.int64), t.shape)
    first, last = t // slots_per_day, (t + max(int(horizon), 1) - 1) // slots_per_day
    spans = [np.stack([first + k, seed], axis=1)[first + k <= last] for k in range(int((last - first).max(initial=0)) + 1)]
    keys, counts = np.unique(np.concatenate(spans) if spans else np.zeros((0, 2), np.int64), axis=0, return_counts=True)
    out = []
    for (d, s), n in zip(keys, counts):
        y, d = int(year), int(d)
        while d >= days_in_year(y):
            d -= days_in_year(y)
            y += 1
        out.append((y, d, int(s), int(n)))
    return out


def days_in_year(year: int) -> int:
    import calendar as _cal  # noqa: PLC0415
    return 366 if _cal.isleap(int(year)) else 365


def days_used(manifest: Manifest | str | Path, _seen: set | None = None) -> dict[tuple[int, int], set[str]]:
    """{(year, doy): {artifact names that brought it in}} over the manifest and all its parents."""
    m = manifest if isinstance(manifest, Manifest) else read(manifest)
    seen = _seen if _seen is not None else set()
    if m.artifact in seen:
        return {}
    seen.add(m.artifact)
    out: dict[tuple[int, int], set[str]] = {}
    for y, d, *_ in m.data:
        out.setdefault((int(y), int(d)), set()).add(m.artifact)
    for p in m.parents:
        for key, names in days_used(p, seen).items():
            out.setdefault(key, set()).update(names)
    return out


def ancestors(manifest: Manifest | str | Path, _seen: set | None = None) -> list[Manifest]:
    """The manifest and all its parents, recursively (each once)."""
    m = manifest if isinstance(manifest, Manifest) else read(manifest)
    seen = _seen if _seen is not None else set()
    if m.artifact in seen:
        return []
    seen.add(m.artifact)
    out = [m]
    for p in m.parents:
        out += ancestors(p, seen)
    return out


def violations(manifest: Manifest | str | Path, used_on: Iterable[Day]) -> list[tuple[Day, Day, list[str]]]:
    """(day used on, offending data day, sources) for every data day >= a day the artifact is used on."""
    used = days_used(manifest)
    data_days = sorted(Day(y, d) for y, d in used)
    out = []
    for e in sorted(set(used_on)):
        for dd in data_days:
            if dd >= e:
                out.append((e, dd, sorted(used[(dd.year, dd.doy)])))
    return out


def file_sha256(path: str | Path) -> str:
    import hashlib  # noqa: PLC0415
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bind(path: str | Path) -> Manifest:
    """Record the artifact's sha256 in its manifest (after the artifact is written). A manifest already bound to other
    contents is refused: the artifact was rebuilt after its users may have read it, so its
    manifest must be rewritten by the step that rebuilt it, not silently rebound."""
    m = read(path)
    digest = file_sha256(m.artifact)
    if m.sha256 and m.sha256 != digest:
        raise LeakError(f"{m.artifact}: changed since its manifest was bound (rebuilt?): move it aside and rebuild its users")
    m.sha256 = digest
    write(m)
    return m


def parent_digests(parents: Iterable[str | Path]) -> dict:
    """{parent manifest: sha256 of its artifact now}: recorded in a manifest so that an artifact is reused only when its
    parents still hold the same contents (same paths are not enough)."""
    out = {}
    for p in parents:
        art = read(p).artifact
        if not Path(art).exists():
            raise FileNotFoundError(f"{art}: parent artifact missing")
        out[str(p)] = file_sha256(art)
    return out


def check_bound(manifest: Manifest | str | Path) -> None:
    """The manifest describes the artifact file as it is now (sha256 recorded and equal)."""
    m = manifest if isinstance(manifest, Manifest) else read(manifest)
    if not m.sha256:
        raise LeakError(f"{m.artifact}: manifest not bound to the file (finalize after the artifact is written)")
    if not Path(m.artifact).exists() or file_sha256(m.artifact) != m.sha256:
        raise LeakError(f"{m.artifact}: file missing or changed since its manifest was bound")


def check_causal(manifest: Manifest | str | Path, used_on: Iterable[Day]) -> None:
    """Refuse a method artifact (model, probes, closed loop) holding data of a day it is used on or later, or
    built from a world setting (the event baseline B_d: the method may see caps only through the announcements)."""
    settings = [a.artifact for a in ancestors(manifest) if a.kind == "world_setting"]
    if settings:
        raise LeakError(f"method artifact built from world settings {settings}")
    bad = violations(manifest, used_on)
    if bad:
        used = sorted({e for e, _, _ in bad})
        data = sorted({d for _, d, _ in bad})
        src = sorted({s for *_, ss in bad for s in ss})
        raise LeakError(f"{len(bad)} (use day, data day) pairs violate the causal rule: used on {len(used)} days "
                        f"({used[0]}..{used[-1]}) while holding data of {len(data)} days on or after them "
                        f"({data[0]}..{data[-1]}); sources: {src[:5]}{' ...' if len(src) > 5 else ''}")
