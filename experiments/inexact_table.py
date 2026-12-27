"""Both models pretrained on inexact answers (error of 10 % or 20 % per member), 2018, m = 10 kW, against the pretrained models without error.
    python experiments/inexact_table.py r2 [r1 r3]      -> runs/inexact/table_<reps>.json; days, segments and resampling as in the main result (paper/evaluation.py)"""
import json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "paper")]
import compare_eval as ce      # noqa: E402
import evaluation as rs           # noqa: E402
from ctraj.segments import block_of      # noqa: E402

def read(fs):
    """As rs.read, but a run may contain failed storage solves up to the 1 % of runs/eval2018/; they are counted and printed."""
    rows, out = [json.loads(f.read_text())["per_day"][0] for f in fs], {}
    failed, steps = sum(int(d["storage_failed_plans"]) for d in rows), sum(int(d["steps"]) for d in rows); assert failed <= 0.01 * steps, (fs[0], failed, steps)
    if failed:
        print(f"{fs[0].parent.relative_to(ROOT)}: {failed} of {steps} decisions with a failed storage solve, on days {[int(d['day']) for d in rows if d['storage_failed_plans']]}")
    for f, d in zip(fs, rows):
        assert "_d2018_" in f.name and int(d["day"]) not in out, f
        out[int(d["day"])] = dict(total=d["violation_kwh"], event=d["violation_event_kwh"], cost=d["social_cost_settled"] - d["social_violation"], paid=d["member_surcharge_paid"], worst=d["max_violation_kw"])
    return out


reps, OUT, QS = sys.argv[1:], ROOT / "runs/inexact", ("total", "event", "cost", "paid"); D, ref = {}, {}
for r in reps:
    for m in ("main", "free"):
        for e in (0, 10, 20):
            fs = rs.files(rs.E18, r, m, "p*_v00_m10") if e == 0 else sorted(f for f in (OUT / r / f"e{e}" / m / "cl").glob("*.json") if re.search(r"_\d{3}\.json$", f.name))
            D[r, m, e] = read(fs); j = json.loads(fs[0].read_text()); assert len(D[r, m, e]) == 363 and j["config"].endswith("coord_2018_m10.yaml") and j["seed"] == int(r[1:]), (r, m, e)
            ref[r, m, e] = (j["config_sha256"], j["model_sha256"])
        assert len({ref[r, m, e][1] for e in (0, 10, 20)}) == 3 and len({ref[r, m, e][0] for e in (0, 10, 20)}) == 1, (r, m)
days = sorted(D[reps[0], "main", 0]); assert all(sorted(v) == days for v in D.values())
blocks = [block_of(2018, d) for d in days]; ids = sorted(set(blocks)); where = np.array([ids.index(b) for b in blocks]); rng = np.random.default_rng(0)
pick, runs = rng.integers(0, len(ids), size=(ce.DRAWS, len(ids))), rng.integers(0, len(reps), size=(ce.DRAWS, len(reps)))
seg = lambda m, e, q: np.array([np.bincount(where, [D[r, m, e][d][q] for d in days], len(ids)) for r in reps])      # noqa: E731
draw = lambda X: X[runs[:, :, None], pick[:, None, :]].mean(1).sum(1)      # noqa: E731
def pair(A, B):
    return {"per day": [float(X.sum(1).mean() / 363) for X in (A, B)], "year by repetition": [[float(x) for x in X.sum(1)] for X in (A, B)], "difference %": 100 * float((A - B).sum() / B.sum()),
            "ci %": [float(v) for v in np.percentile(100 * (draw(A) / draw(B) - 1), [2.5, 97.5])], "by repetition %": [100 * float(x) for x in A.sum(1) / B.sum(1) - 1]}
out = {"repetitions": reps, "proposed against unstructured": {f"error {e} %": {q: pair(seg("main", e, q), seg("free", e, q)) for q in QS} for e in (0, 10, 20)},
       "with error against without": {f"{m}, {e} %": {q: pair(seg(m, e, q), seg(m, 0, q)) for q in QS} for m in ("main", "free") for e in (10, 20)}}
(OUT / f"table_{'_'.join(reps)}.json").write_text(json.dumps(out, indent=1))
for a in ("proposed against unstructured", "with error against without"):
    for k, v in out[a].items():
        for q in QS: print(f"{k:14s} {q:6s} {np.round(v[q]['per day'], 3)}  {v[q]['difference %']:+.3f} % {np.round(v[q]['ci %'], 3)}  by rep {np.round(v[q]['by repetition %'], 3)}")
