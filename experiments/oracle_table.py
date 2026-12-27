"""The planner sees the members' true responses against the adapted models, repetition 1, on the same 98 days (12 drawn segments).
    python experiments/oracle_table.py      -> runs/baselines/table_oracle.json and a printed summary; resampling of the 12 segments (10 000 draws, seed 0)"""
import json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "paper")]
import compare_eval as ce      # noqa: E402
import evaluation as rs           # noqa: E402
from ctraj.segments import block_of      # noqa: E402
B = ROOT / "runs/baselines"; day = lambda fs: sorted(f for f in fs if re.search(r"_\d{3}\.json$", f.name))      # noqa: E731
D = {"oracle": rs.read(day((B / "runs/r1/oracle/cl").glob("*.json")), 2018)}
days = sorted(D["oracle"]); assert len(days) == 98, len(days)
for m in ("main", "free"):
    for k in ("v00_m10", "v12_m5", "v12_m10", "v12_m15"): D[f"{m} {k}"] = rs.read(rs.files(rs.E18, "r1", m, f"p*_{k}"), 2018)
for s in ("linear", "idle", "none"): D[s] = rs.read(day((B / "runs/r1" / s / "cl").glob("*.json")), 2018)
ids = sorted({block_of(2018, d) for d in days}); where = np.array([ids.index(block_of(2018, d)) for d in days]); assert len(ids) == 12, ids
assert all(d in days for b in ids for d in range(363) if block_of(2018, d) == b and d in D["idle"])      # whole segments
pick = np.random.default_rng(0).integers(0, 12, size=(ce.DRAWS, 12)); out = {"days": 98, "segments": 12}
seg = lambda k, q: np.bincount(where, [D[k][d][q] for d in days], 12)      # noqa: E731
for k in D:
    o = out[k] = {"worst kW": max(D[k][d]["worst"] for d in days)}
    for q in ("total", "event", "cost", "paid"):
        A, O = seg(k, q), seg("oracle", q); x = (A[pick] - O[pick]).sum(1) / 98
        o[q] = {"per day": A.sum() / 98, "minus oracle": (A - O).sum() / 98, "ci": [float(v) for v in np.percentile(x, [2.5, 97.5])]}
    print(f"{k:14s}", "  ".join(f"{q} {o[q]['per day']:.3f} ({o[q]['minus oracle']:+.3f} [{o[q]['ci'][0]:+.3f}, {o[q]['ci'][1]:+.3f}])" for q in ("total", "event", "cost", "paid")), f"worst {o['worst kW']:.1f}")
out["pairs"] = {}
for a, b in (("main v12_m10", "free v12_m10"), ("main v12_m10", "linear"), ("free v12_m10", "linear"), ("main v00_m10", "free v00_m10")):
    for q in ("total", "cost", "paid"):
        A, O = seg(a, q), seg(b, q); x = (A[pick] - O[pick]).sum(1) / 98; y = 100 * (A[pick].sum(1) / O[pick].sum(1) - 1)
        w = out["pairs"][f"{a} - {b}, {q}"] = {"per day": (A - O).sum() / 98, "ci": np.percentile(x, [2.5, 97.5]).tolist(), "%": 100 * (A.sum() / O.sum() - 1), "% ci": np.percentile(y, [2.5, 97.5]).tolist()}; print(a, "-", b, q, {k: np.round(v, 2).tolist() for k, v in w.items()})
R = [json.loads(x) for f in sorted((B / "runs/r1/oracle/cl").glob("*_decisions.jsonl")) for x in f.read_text().splitlines()]
S = [r for r in R if r["t"] // 96 in days]; it = np.array([r["oracle_iters"] for r in S]); act = it > 1
out["decisions"] = {"all": len(S), "with a surcharge to find": int(act.sum()), "not converged": sum(r["oracle_converged"] < 1 for r in S), "cap cannot be met": sum(r["feasible"] < 1 for r in S),
                    "iterations, median / max where more than one": [float(np.median(it[act])), float(it.max())]}
bad = {n: {r["t"] // 96 for r in S if f(r)} for n, f in (("cap cannot be met", lambda r: r["feasible"] < 1), ("not converged", lambda r: r["oracle_converged"] < 1))}      # days with such a decision
v = {d: D["oracle"][d]["total"] for d in days}; out["violation kWh by day"] = {"all": sum(v.values()), "days with violation > 0.01": sum(x > 0.01 for x in v.values()),
    **{n: [len(b), sum(v[d] for d in b)] for n, b in bad.items()}, "either": [len(bad["cap cannot be met"] | bad["not converged"]), sum(v[d] for d in bad["cap cannot be met"] | bad["not converged"])], "largest five": sorted(((round(x, 2), d) for d, x in v.items()), reverse=True)[:5]}
print(out["violation kWh by day"]); print(out["decisions"]); (B / "table_oracle.json").write_text(json.dumps(out, indent=1))
