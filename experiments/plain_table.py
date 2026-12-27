"""Updates on states that surcharges had shaped (main line) against updates on states without surcharges, 2018, m = 10 kW.

    python experiments/plain_table.py r2 [r1 r3]      -> runs/plain_update/table_<reps>.json and a printed summary

Same days, same resampling (weeks and repetitions, 10 000 draws, seed 0) as the main result (paper/evaluation.py)."""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "paper")]
import compare_eval as ce  # noqa: E402
import evaluation as rs  # noqa: E402
from ctraj.segments import block_of  # noqa: E402

reps, OUT = sys.argv[1:], ROOT / "runs/plain_update"
QS = ("total", "event", "cost", "paid")


def errors(rows):
    """Next-slot prediction error (kW) right after a charged slot and otherwise, over the whole year; rows: (slot, surcharge, load - prediction)."""
    rows = rows[np.argsort(rows[:, 0])]
    assert len(rows) == 363 * 96 and len(np.unique(rows[:, 0])) == len(rows)
    prev = np.r_[False, (rows[:-1, 1] > 1e-6) & (np.diff(rows[:, 0]) == 1)]
    one = lambda e: [len(e), float(np.sqrt((e ** 2).mean())), float(e.mean())]      # noqa: E731
    return {"after a charged slot": one(rows[prev, 2]), "other slots": one(rows[~prev, 2])}


def slots(r, m, k):
    if k == "surcharged":
        x = np.load(rs.E18 / f"slots_{r}.npz")[f"{m}_v12_m10"]          # slot, surcharge, load, raw prediction, prediction, ...
        return np.c_[x[:, 0], x[:, 1], x[:, 2] - x[:, 4]]
    fs = sorted((OUT / r / m / "cl").glob("s*_d2018_*_slot_errors.npz"))
    return np.concatenate([np.c_[z["t"], z["u0"], z["load_kw"] - z["pred_kw"]] for z in map(np.load, fs)])


D, err = {}, {}
for r in reps:
    for m in ("main", "free"):
        fs = {"surcharged": rs.files(rs.E18, r, m, "p*_v12_m10"), "plain": sorted(f for f in (OUT / r / m / "cl").glob("s*_d2018_*.json") if re.search(r"_\d{3}\.json$", f.name))}
        for k, v in fs.items():
            D[r, m, k] = rs.read(v, 2018)
            assert len(D[r, m, k]) == 363, (r, m, k, len(D[r, m, k]))
            err[f"{r} {m} {k}"] = errors(slots(r, m, k))
        a, b = (json.loads(fs[k][0].read_text()) for k in ("surcharged", "plain"))
        strip = lambda p: re.sub(r".*/year2017/", "", p)      # noqa: E731
        assert strip(a["config"]) == strip(b["config"]) and a["config_sha256"] == b["config_sha256"] and a["model_sha256"] != b["model_sha256"], (a["config"], b["config"])
days = sorted(D[reps[0], "main", "plain"])
assert all(sorted(v) == days for v in D.values())
blocks = [block_of(2018, d) for d in days]; ids = sorted(set(blocks)); where = np.array([ids.index(b) for b in blocks])
rng = np.random.default_rng(0)
pick, runs = rng.integers(0, len(ids), size=(ce.DRAWS, len(ids))), rng.integers(0, len(reps), size=(ce.DRAWS, len(reps)))
seg = lambda m, k, q: np.array([np.bincount(where, [D[r, m, k][d][q] for d in days], len(ids)) for r in reps])      # noqa: E731
draw = lambda X: X[runs[:, :, None], pick[:, None, :]].mean(1).sum(1)      # noqa: E731
ci = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]      # noqa: E731
table = {}
for m in ("main", "free"):
    for q in QS:
        A, B = seg(m, "surcharged", q), seg(m, "plain", q)
        table[f"{m} {q}"] = {"surcharged, sum of the year": [float(x) for x in A.sum(1)], "plain, sum of the year": [float(x) for x in B.sum(1)],
                             "per day": [float(X.sum(1).mean() / len(days)) for X in (A, B)], "difference %": 100 * float((A - B).sum() / B.sum()),
                             "ci %": ci(100 * (draw(A) / draw(B) - 1)), "by repetition %": [100 * float(x) for x in A.sum(1) / B.sum(1) - 1]}
pair = lambda A, B: {"difference %": 100 * float((A - B).sum() / B.sum()), "ci %": ci(100 * (draw(A) / draw(B) - 1)), "by repetition %": [100 * float(x) for x in A.sum(1) / B.sum(1) - 1]}      # noqa: E731
between = {k: pair(seg("main", k, "total"), seg("free", k, "total")) for k in ("surcharged", "plain")}      # proposed against unstructured, the same resampling
pooled = {f"{m} {k}": {w: float(np.sqrt(sum(err[f"{r} {m} {k}"][w][0] * err[f"{r} {m} {k}"][w][1] ** 2 for r in reps) / sum(err[f"{r} {m} {k}"][w][0] for r in reps))) for w in ("after a charged slot", "other slots")}
          for m in ("main", "free") for k in ("surcharged", "plain")}      # rmse over all slots of the repetitions
gap = {k: 100 * float(seg("main", k, "total").sum() / seg("free", k, "total").sum() - 1) for k in ("surcharged", "plain")}
out = {"repetitions": reps, "days": len(days), "weeks": len(ids), "table": table, "main against free, violation %": gap, "main against free, with interval": between, "rmse kW, repetitions pooled": pooled, "prediction error: number, rmse kW, mean kW": err}
(OUT / f"table_{'_'.join(reps)}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))
