"""The safety margin of the caps (a constant per slot ahead, read from a file) and the coverage of the bounds it gives."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def load_margin_table(path, length: int | None = None) -> np.ndarray:
    """(length,) kW per slot ahead from a json file: ``{"margin_kw": {"1": m_1, ...}}``
    (keys = slots ahead h = 1..L, the slot being executed is h = 1); length None = every key."""
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    table = json.loads(Path(path).read_text())["margin_kw"]
    length = len(table) if length is None else length
    missing = [h for h in range(1, int(length) + 1) if str(h) not in table]
    if missing:
        raise ValueError(f"margin table {path} has no entry for slots ahead {missing}")
    out = np.array([float(table[str(h)]) for h in range(1, int(length) + 1)])
    if np.any(out < 0) or not np.all(np.isfinite(out)):
        raise ValueError(f"margin table {path} must be finite and >= 0")
    return out


@dataclass
class CoverageLog:
    """Realised coverage by slots ahead (logging only, ``planner.log_coverage``): every forecast of a
    constrained slot made h slots before (h < window) is one event, covered when the metered member load is at
    most the bound the planner checked then (upper response + margin_kw, or median + margin_kw without upper)."""
    length: int
    hits: np.ndarray = None
    counts: np.ndarray = None
    _pending: list = field(default_factory=list)      # (target slot, h, bound)

    def __post_init__(self):
        self.hits = np.zeros(int(self.length), int)
        self.counts = np.zeros(int(self.length), int)

    def record(self, t: int, bound: np.ndarray, constrained: np.ndarray, window: int) -> None:
        for h in np.flatnonzero(np.asarray(constrained[:window], dtype=bool)):
            self._pending.append((int(t) + int(h), int(h), float(bound[h])))

    def observe(self, t: int, actual_kw: float) -> None:
        for target, h, bound in self._pending:
            if target == t:
                self.counts[h] += 1
                self.hits[h] += int(float(actual_kw) <= bound)
        self._pending = [x for x in self._pending if x[0] > t]

    def summary(self) -> dict:
        """Per h (index 0 = h 1): events and covered events; totals."""
        n, k = int(self.counts.sum()), int(self.hits.sum())
        return {"coverage_events_by_h": self.counts.tolist(), "coverage_hits_by_h": self.hits.tolist(),
                "coverage_events": n, "coverage_rate": (k / n) if n else None}
