"""12 of the 25 homes and the office follow rules; both models pretrained on that community, 2018, m = 10 kW.
    python experiments/mixed_table.py r1 r2 r3      -> runs/mixed/table.json; days, segments and resampling as in the main result, same draws as experiments/inexact_table.py"""
import json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "paper")]
import compare_eval as ce      # noqa: E402
import evaluation as rs           # noqa: E402
from ctraj.segments import block_of      # noqa: E402
reps, OUT, QS, D = sys.argv[1:], ROOT / "runs/mixed", ("total", "event", "cost", "paid"), {}
for r in reps:
    sha = set()
    for m in ("main", "free", "idle"):
        for w in ("mixed", "optimising"):
            if w == "optimising" and m == "idle": continue
            fs = sorted(f for f in (OUT / r / m / "cl").glob("*.json") if re.search(r"_d2018_\d{3}\.json$", f.name)) if w == "mixed" else rs.files(rs.E18, r, m, "p*_v00_m10")
            X, failed, steps = {}, 0, 0
            for f in fs:
                j = json.loads(f.read_text()); d, = j["per_day"]; failed += int(d["storage_failed_plans"]); steps += int(d["steps"]); assert j["seed"] == int(r[1:]) and j["config"].endswith("coord_2018_m10.yaml") and int(d["day"]) not in X, f
                if w == "mixed": sha.add(j["config_sha256"])
                X[int(d["day"])] = dict(total=d["violation_kwh"], event=d["violation_event_kwh"], cost=d["social_cost_settled"] - d["social_violation"], paid=d["member_surcharge_paid"])
            assert failed <= .01 * steps and len(X) >= 363, (r, m, w, failed, steps, len(X)); D[r, m, w] = X; print(r, m, w, len(X), "days; failed storage solves", failed, "of", steps)
    assert len(sha) == 1, sha
days = sorted(D[reps[0], "main", "optimising"]); assert len(days) == 363 and all(set(days) <= set(v) for v in D.values())
blocks = [block_of(2018, d) for d in days]; ids = sorted(set(blocks)); where = np.array([ids.index(b) for b in blocks]); rng = np.random.default_rng(0)
pick, runs = rng.integers(0, len(ids), size=(ce.DRAWS, len(ids))), rng.integers(0, len(reps), size=(ce.DRAWS, len(reps)))
seg = lambda m, w, q: np.array([np.bincount(where, [D[r, m, w][d][q] for d in days], len(ids)) for r in reps])      # noqa: E731
draw = lambda X: X[runs[:, :, None], pick[:, None, :]].mean(1).sum(1)      # noqa: E731
def pair(A, B):
    a, b = draw(A), draw(B); ci = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]      # noqa: E731
    return {"per day": [float(X.sum(1).mean() / 363) for X in (A, B)], "difference per day": float((A - B).sum(1).mean() / 363), "difference ci": ci((a - b) / 363), "difference %": 100 * float((A - B).sum() / B.sum()), "ci %": ci(100 * (a / b - 1)),
            "by repetition %": [100 * float(x) for x in A.sum(1) / B.sum(1) - 1], "by repetition per day": [[float(x) / 363 for x in X.sum(1)] for X in (A, B)]}
C = {"proposed / unstructured, rule followers": (("main", "mixed"), ("free", "mixed")), "proposed / unstructured, all optimise": (("main", "optimising"), ("free", "optimising")), "proposed / no coordination, rule followers": (("main", "mixed"), ("idle", "mixed"))}
out = {"repetitions": reps, "pairs": {k: {q: pair(seg(*a, q), seg(*b, q)) for q in QS} for k, (a, b) in C.items()}}
(OUT / "table.json").write_text(json.dumps(out, indent=1))
for k, v in out["pairs"].items():
    for q in QS: print(f"{k:44s}{q:6s}{np.round(v[q]['per day'], 3)} {v[q]['difference %']:+.2f} % {np.round(v[q]['ci %'], 2)} by rep {np.round(v[q]['by repetition %'], 2)}")
