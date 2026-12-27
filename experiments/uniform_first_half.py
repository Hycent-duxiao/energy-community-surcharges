"""Uniform surcharge, 2018, world 1.0.0: share of the member load above the event cap (storage not counted) that falls into the first half of the event.
Read-only.   python experiments/uniform_first_half.py   reads runs/baselines/runs/<rep>/fixed/cl/*_slot_errors.npz; also used by paper/check_numbers.py."""
import re
from pathlib import Path
import numpy as np

RUNS = Path(__file__).resolve().parents[1] / "runs/baselines/runs"


def quarters(rep: str, scheme: str = "fixed") -> np.ndarray:
    """kWh above the cap in each quarter of the events, summed over the year."""
    q, files = np.zeros(4), [f for f in sorted((RUNS / rep / scheme / "cl").glob("*_slot_errors.npz")) if re.search(r"_\d{3}_slot_errors", f.name)]
    assert len(files) == 363, (rep, len(files))
    for f in files:
        with np.load(f) as z:
            i = np.flatnonzero(z["event"])
            np.add.at(q, 4 * np.arange(len(i)) // max(len(i), 1), 0.25 * np.maximum(z["load_kw"][i] - z["cap_kw"][i], 0))
    return q


def first_half(reps=("r1", "r2", "r3")) -> list[float]:
    return [100 * (q := quarters(r))[:2].sum() / q.sum() for r in reps]


if __name__ == "__main__":
    for r, s in zip(("r1", "r2", "r3"), first_half()):
        print(r, f"{s:.1f} %", (100 * (q := quarters(r)) / q.sum()).round(1))
