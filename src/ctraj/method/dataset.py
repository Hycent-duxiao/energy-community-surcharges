"""Probe datasets: storage, splitting, normalisation (collection lives in ctraj.eval.collect).

One record = (member, slot t): the published descriptor z_t^i, the tariff over
the next L slots, a set of announced probes U (n, L) and the member's
trajectory responses P (n, L) in kW. Records are grouped by member class
because descriptor lengths differ between classes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np


CLASS_SCALE_KW = {"residential": 5.0, "ev": 180.0, "commercial": 50.0, "industrial": 60.0, "data_center": 100.0}


@dataclass
class ClassBuffer:
    member: list[str] = field(default_factory=list)
    t: list[int] = field(default_factory=list)
    seed: list[int] = field(default_factory=list)
    desc: list[np.ndarray] = field(default_factory=list)
    tou: list[np.ndarray] = field(default_factory=list)
    U: list[np.ndarray] = field(default_factory=list)
    P: list[np.ndarray] = field(default_factory=list)

    def add(self, member: str, t: int, seed: int, desc, tou, U, P) -> None:
        self.member.append(member)
        self.t.append(int(t))
        self.seed.append(int(seed))
        self.desc.append(np.asarray(desc, dtype=np.float32))
        self.tou.append(np.asarray(tou, dtype=np.float32))
        self.U.append(np.asarray(U, dtype=np.float32))
        self.P.append(np.asarray(P, dtype=np.float32))

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "member": np.asarray(self.member),
            "t": np.asarray(self.t, dtype=np.int64),
            "seed": np.asarray(self.seed, dtype=np.int64),
            "desc": np.stack(self.desc),
            "tou": np.stack(self.tou),
            "U": np.stack(self.U),
            "P": np.stack(self.P),
        }


def save(path: str | Path, buffers: dict[str, ClassBuffer], meta: dict[str, Any]) -> None:
    flat: dict[str, np.ndarray] = {}
    for cls, buffer in buffers.items():
        if not buffer.member:
            continue
        for key, value in buffer.arrays().items():
            flat[f"{cls}/{key}"] = value
    for key, value in meta.items():
        flat[f"meta/{key}"] = np.asarray(value)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **flat)


def load(paths: str | Path | Iterable[str | Path]) -> dict[str, dict[str, np.ndarray]]:
    """Load and concatenate one or more probe files: ``{class: {key: array}}``."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    merged: dict[str, dict[str, list[np.ndarray]]] = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            for name in data.files:
                cls, key = name.split("/", 1)
                if cls == "meta":
                    continue
                merged.setdefault(cls, {}).setdefault(key, []).append(data[name])
    return {cls: {k: np.concatenate(v) for k, v in parts.items()} for cls, parts in merged.items()}


def descriptor_stats(data: dict[str, dict[str, np.ndarray]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    stats = {}
    for cls, arrays in data.items():
        desc = arrays["desc"].astype(np.float64)
        stats[cls] = (desc.mean(0).astype(np.float32), (desc.std(0) + 1e-3).astype(np.float32))
    return stats


def merge(into: dict[str, ClassBuffer], other: dict[str, ClassBuffer]) -> None:
    for cls, buffer in other.items():
        target = into.setdefault(cls, ClassBuffer())
        for name in ("member", "t", "seed", "desc", "tou", "U", "P"):
            getattr(target, name).extend(getattr(buffer, name))
