"""Results of the closed loop, day by day, and the statistics of the paper: replications and segments (weeks) are drawn with replacement,
both models together, 10 000 draws, seed 0 (as in scripts/compare_eval.py, the program fixed before the evaluation year was simulated)."""
import datetime as dt
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import compare_eval as ce  # noqa: E402
from ctraj.segments import block_of  # noqa: E402

RUNS = ROOT / "runs"
E18, E17 = RUNS / "eval2018/results", RUNS / "timeline_results"
MODELS = ("main", "free")            # main: proposed, free: unstructured
CELLS = {("Adapted", 5): "v12_m5", ("Adapted", 10): "v12_m10", ("Adapted", 15): "v12_m15", ("Pretrained", 10): "v00_m10"}
ADAPTED = [("Adapted", m) for m in (5, 10, 15)]
DAYS = 363

def files(root, rep, m, folder):
    return sorted(f for f in (root / rep / "year2017" / m / "daily/full_month_warm_m10" / rep).glob(f"{folder}/cl/s*.json") if re.search(r"_\d{3}\.json$", f.name))


def read(fs, year):
    out = {}
    for f in fs:
        d, = json.loads(f.read_text())["per_day"]
        assert f"_d{year}_" in f.name and int(d["day"]) not in out and d["storage_failed_plans"] == 0, f
        out[int(d["day"])] = dict(total=d["violation_kwh"], event=d["violation_event_kwh"], cost=d["social_cost_settled"] - d["social_violation"],
                                  paid=d["member_surcharge_paid"], worst=d["max_violation_kw"])
    return out


def month(day, year):
    return (dt.date(year, 1, 1) + dt.timedelta(day)).month


class Year2018:
    def __init__(self, reps):
        self.reps, self.fs, self.d = reps, {}, {}
        for r in reps:
            for m in MODELS:
                for c, folder in CELLS.items():
                    self.fs[r, m, c] = files(E18, r, m, f"p*_{folder}")
                    self.d[r, m, c] = read(self.fs[r, m, c], 2018)
                    assert len(self.d[r, m, c]) == DAYS, (r, m, c, len(self.d[r, m, c]))
        self.days = sorted(self.d[reps[0], "main", ("Adapted", 10)])
        assert all(sorted(v) == self.days for v in self.d.values())
        blocks = [block_of(2018, d) for d in self.days]
        self.blocks = sorted(set(blocks))
        self.where = np.array([self.blocks.index(b) for b in blocks])
        rng = np.random.default_rng(0)
        n = len(self.blocks)
        self.pick, self.runs = rng.integers(0, n, size=(ce.DRAWS, n)), rng.integers(0, len(reps), size=(ce.DRAWS, len(reps)))

    def seg(self, m, cells, q):
        """(replications, segments): sums of the days, averaged over the cells."""
        x = np.array([[[self.d[r, m, c][d][q] for d in self.days] for r in self.reps] for c in cells]).mean(0)
        return np.array([np.bincount(self.where, row, len(self.blocks)) for row in x])

    def diff(self, a, b, q):
        """a - b per day; a, b = (model, cells)."""
        A, B = self.seg(*a, q), self.seg(*b, q)
        draw = lambda X: X[self.runs[:, :, None], self.pick[:, None, :]].mean(1).sum(1)        # noqa: E731
        da, db = draw(A), draw(B)
        ci = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]                       # noqa: E731
        return {"a": float(A.sum(1).mean()) / DAYS, "b": float(B.sum(1).mean()) / DAYS, "diff": float((A - B).sum(1).mean()) / DAYS,
                "ci": [v / DAYS for v in ci(da - db)], "percent": 100 * float((A - B).sum() / B.sum()), "percent_ci": ci(100 * (da / db - 1)),
                "percent_by_rep": [100 * float(x) for x in (A.sum(1) / B.sum(1) - 1)]}

    def worst(self, m, cells):
        return max(x["worst"] for r in self.reps for c in cells for x in self.d[r, m, c].values())


