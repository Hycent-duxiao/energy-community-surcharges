"""Data of Figs. 4 to 9 from the stored results of the closed loop.

    python paper/figure_data.py            (from the repository root; writes paper/data/*.json, about a minute)
"""
import datetime as dt
import json
import re
import sys
from pathlib import Path

import numpy as np

import evaluation as R

OUT = Path(__file__).resolve().parent / "data"
REPS, RUNS, B = ("r1", "r2", "r3"), R.RUNS, R.RUNS / "baselines"
NAME = {"main": "proposed", "free": "unstructured"}


def num(x, k):
    return None if x is None or not np.isfinite(x) else round(float(x), k)


def arr(a, k):
    return [arr(b, k) for b in a] if np.ndim(a) > 1 else [num(v, k) for v in a]


def write(name, obj):
    (OUT / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print("written", name)


def dayfiles(folder):
    return sorted(f for f in folder.glob("*.json") if re.search(r"_d2018_\d{3}\.json$", f.name))


def scheme(rep, name):
    """Days of a reference scheme: idle (no coordination), none (storage only), fixed (uniform surcharge), free_own (own-slot
    response), linear (fixed linear response), softgs_w1 (penalty)."""
    out, failed = {}, 0
    for f in dayfiles(B / "runs" / rep / name / "cl"):
        d, = json.loads(f.read_text())["per_day"]
        failed += d["storage_failed_plans"]
        out[int(d["day"])] = dict(total=d["violation_kwh"], cost=d["social_cost_settled"] - d["social_violation"], paid=d["member_surcharge_paid"], worst=d["max_violation_kw"])
    assert len(out) == R.DAYS and failed <= (name == "free_own" and rep == "r1")      # one failed storage solve in 34 848 decisions
    return out


def slot_logs(folder):
    """Arrays (days, 96) of a run whose slots were logged in full."""
    Z = [np.load(f) for f in sorted(folder.glob("s*_d2018_*_slot_errors.npz"))]
    assert len(Z) == R.DAYS
    return {k: np.array([z[k] for z in Z]) for k in ("load_kw", "cap_kw", "event", "day", "t", "u0", "pred_raw_kw")}


def slots(rep, m):
    """Adapted model, m = 10 kW, (days, 96, 8): slot, surcharge, member load, forecast without and with the meter correction, cap, event, correction."""
    a = np.load(R.E18 / f"slots_{rep}.npz")[f"{m}_v12_m10"]
    a = a[np.argsort(a[:, 0])]
    assert len(a) == R.DAYS * 96 and (np.diff(a[:, 0]) == 1).all() and a[0, 0] == 96
    return a.reshape(R.DAYS, 96, -1)


def plans(rep, m):
    """Days run again with full records."""
    return {int(re.search(r"_plans_d(\d+)_", f.name)[1]): f for f in (R.E18 / rep / f"year2017/{m}/daily/full_month_warm_m10" / rep).glob("p*_v12_m10/cl/*_floor.npz")}


def schemes():
    rows = []

    def add(name, stage, states, margin, rep, days):
        mean = lambda q: float(np.mean([x[q] for x in days.values()]))      # noqa: E731
        rows.append(dict(scheme=name, stage=stage, states=states, margin=margin, rep=int(rep[1]), viol_kWh_d=num(mean("total"), 4),
                         largest_kW=num(max(x["worst"] for x in days.values()), 3), social_usd_d=num(mean("cost"), 3), paid_usd_d=num(mean("paid"), 3)))
    for r in REPS:
        for s, n in (("idle", "none"), ("none", "storage"), ("fixed", "uniform")):
            add(n, None, None, None, r, scheme(r, s))
        for s, n in (("free_own", "own_slot"), ("linear", "fixed_linear"), ("softgs_w1", "penalty")):
            add(n, "pre", None, 10, r, scheme(r, s))
        for m in R.MODELS:
            add(NAME[m], "pre", None, 10, r, R.read(R.files(R.E18, r, m, "p*_v00_m10"), 2018))
            for k in (5, 10, 15):
                add(NAME[m], "adapted", "induced", k, r, R.read(R.files(R.E18, r, m, f"p*_v12_m{k}"), 2018))
            add(NAME[m], "adapted", "no_surcharge", 10, r, R.read(dayfiles(RUNS / f"plain_update/{r}/{m}/cl"), 2018))
    write("schemes", dict(note="363 days, daily means; social cost net of the penalty term", rows=rows))


def year():
    r = "r1"; I = slot_logs(B / f"runs/{r}/idle/cl"); A = slots(r, "main")
    assert np.allclose(A[:, :, 5], I["cap_kw"])
    viol = lambda days: arr(np.array([days[d]["total"] for d in range(1, R.DAYS + 1)]), 3)      # noqa: E731
    write("year", dict(note="replication 1, adapted models, m = 10 kW; without coordination the storage is idle, so the import is the member load", first_day="2018-01-02",
                       pcc_none=arr(I["load_kw"], 1), cap=arr(I["cap_kw"], 1), event=I["event"].astype(int).tolist(), load_prop=arr(A[:, :, 2], 1), sur_prop=arr(A[:, :, 1], 4),
                       viol_none=viol(scheme(r, "idle")), viol_storage=viol(scheme(r, "none")),
                       viol_unst=viol(R.read(R.files(R.E18, r, "free", "p*_v12_m10"), 2018)), viol_prop=viol(R.read(R.files(R.E18, r, "main", "p*_v12_m10"), 2018))))


def days():
    r = "r1"; I = slot_logs(B / f"runs/{r}/idle/cl"); P = plans(r, "main"); kwh = np.maximum(I["load_kw"] - I["cap_kw"], 0).sum(1) / 4; out = {}
    for tag, q in (("median", 50), ("p90", 90)):
        ref = np.percentile(kwh, q); d = min(P, key=lambda k: (abs(kwh[k - 1] - ref), k)); z = np.load(P[d]); on = np.flatnonzero(I["event"][d - 1])
        out[tag] = dict(date=str(dt.date(2018, 1, 1) + dt.timedelta(d)), viol_none=num(kwh[d - 1], 2), viol_reference=num(ref, 2), event_first_slot=int(on[0]), event_last_slot=int(on[-1]),
                        pcc_none=arr(I["load_kw"][d - 1], 1), pcc_prop=arr(z["pcc_kw"], 1), cap=arr(z["cap_kw"], 1), cess_prop=arr(z["storage_kw"], 1), soc_prop_kWh=arr(z["plan_soc_kwh"], 1),
                        sur_prop=arr(z["surcharge"], 4))
    write("days", dict(note="replication 1, proposed: adapted, m = 10 kW; the days with full records whose violation without coordination is closest to the median and to the 90th percentile of the year", **out))


def difference():
    y = R.Year2018(list(REPS)); rng = np.random.default_rng(0); n = len(y.blocks); rows = []
    P, K = rng.integers(0, n, (10000, n)), rng.integers(0, 3, (10000, 3))
    val = lambda m, cells: np.array([[[y.d[r, m, c][d]["total"] for d in y.days] for r in REPS] for c in cells]).mean(0)          # noqa: E731

    def add(group, label, cells=R.ADAPTED, w=None, **extra):
        w = np.ones(R.DAYS) if w is None else w.astype(float); nd = int(w.sum())
        s = {m: np.array([np.bincount(y.where, v * w, n) for v in val(m, cells)]) for m in R.MODELS}
        a, b = (float(s[m].mean(0).sum()) for m in R.MODELS); da, db = (s[m][K[:, :, None], P[:, None, :]].mean(1).sum(1) for m in R.MODELS); ok = db > 0
        lo, hi = np.percentile(100 * (da[ok] / db[ok] - 1), [2.5, 97.5])
        rows.append(dict(group=group, label=str(label), prop=num(a / nd, 4), unst=num(b / nd, 4), pct=num(100 * (a / b - 1), 2), pct_lo=num(lo, 2), pct_hi=num(hi, 2), n_days=nd, **extra))
    add("overall", "mean of margins")
    for m in (5, 10, 15):
        add("margin", m, [("Adapted", m)])
    add("stage", "pretrained, m = 10", [("Pretrained", 10)])
    from community_world import world as W
    from ctraj.config import load_config
    cfg = load_config(R.ROOT / "configs/coordinator_2018.yaml"); outdoor = np.asarray(W.exogenous_traces(cfg)[0].outdoor); ev = cfg.section("community")["event"]
    T = np.array([W.daily_max_temperature(outdoor, d) for d in y.days])
    ratio = np.array([W.curtailment_ratio(ev["rho"], int(ev["calendar_seed"]), 2018, d, t) for d, t in zip(y.days, T)])
    start = np.array([np.flatnonzero(e)[0] / 4 for e in slot_logs(B / "runs/r1/idle/cl")["event"]])
    for g, x, u in (("curtail", 100 * ratio, "%"), ("temp", T, "C"), ("start", start, "h")):
        z = np.quantile(x, [0, 1 / 3, 2 / 3, 1])
        for i in range(3):
            add(g, ("low", "medium", "high")[i], w=(x >= z[i]) & ((x < z[i + 1]) | (i == 2)), range=[num(z[i], 2), num(z[i + 1], 2)], unit=u)
    for e in (10, 20):
        t = json.loads((RUNS / "inexact/table_r1_r2_r3.json").read_text())["proposed against unstructured"][f"error {e} %"]["total"]
        rows.append(dict(group="answers", label=f"Error {e} %", prop=t["per day"][0], unst=t["per day"][1], pct=t["difference %"], pct_lo=t["ci %"][0], pct_hi=t["ci %"][1], n_days=R.DAYS))
    t = json.loads((RUNS / "mixed/table.json").read_text())["pairs"]["proposed / unstructured, rule followers"]["total"]
    rows.append(dict(group="answers", label="Rule followers", prop=t["per day"][0], unst=t["per day"][1], pct=t["difference %"], pct_lo=t["ci %"][0], pct_hi=t["ci %"][1], n_days=R.DAYS))
    write("difference", dict(note="violation energy, kWh/d over the days of the group; pct: proposed relative to unstructured with its 95 % interval (10 000 draws of replications and weeks, both models together); "
                                  "adapted models, mean of m = 5, 10, 15 kW unless stated; answers: pretrained models, m = 10 kW; curtail, temp and start: descriptive terciles", rows=rows))


def response():
    Z = [np.load(RUNS / f"response_models/{r}.npz") for r in REPS]; C = {k: np.concatenate([z[k] for z in Z]) for k in ("mask", "true", "main", "free", "softgs")}
    one = C["mask"].sum(1) == 1; j = C["mask"][one].argmax(1); out = {}
    for k, n in (("true", "members"), ("main", "proposed_pre"), ("free", "unstructured_pre"), ("softgs", "penalty_pre")):
        X = C[k][one]
        out[n] = dict(mat=arr(np.array([X[j == s].mean(0) for s in range(24)]), 4), total=arr(X.sum(1) / 4, 3))
    write("response", dict(note="raise of 0.10 $/kWh from zero in one slot, change of the community load; mat: mean change (kW), rows raised slot, columns slot; total: change of the energy over the window (kWh) by raise", **out))


def errors():
    H, V, L = {}, {}, []
    for h in (1, 2, 3):
        H |= json.loads((RUNS / f"violation_origin/h_{h}.json").read_text())
    for r in REPS:
        V |= json.loads((RUNS / f"violation_origin/{r}.json").read_text())
    for r in REPS:
        for m in R.MODELS:
            for k in (5, 10, 15):
                h, v = H[f"{r} {m} {k}"], V[f"{r} {m} v12_m{k}"]
                assert h["n"] == v["slots_priced"] and np.isclose(h["viol"], v["priced"]) and np.isclose(h["viol"] + h["rest"], v["total"])
                L.append(dict(model=NAME[m], margin=k, rep=int(r[1]), n_slots=h["n"], n_error_above_margin=h["n_over"], viol_kWh_d=num(h["viol"], 4), viol_other_slots_kWh_d=num(h["rest"], 4),
                              below=h["below"], hist=h["hist"], above=h["above"]))
    write("errors", dict(note="adapted models; slots with 0 < surcharge < 0.60 $/kWh; error = member load - corrected forecast of the current slot (kW), histogram from -60 to 60 kW in steps of 0.5 kW", rows=L))


def by_state(t, u, e):
    """RMS error in slots right after a charged slot, and more than six hours after the last one."""
    o = np.argsort(t); t, u, e = t[o], u[o], e[o]; since, last = np.full(len(t), 10 ** 6), -10 ** 6
    assert len(t) == R.DAYS * 96 and len(np.unique(t)) == len(t)
    for i in range(len(t)):
        since[i] = t[i] - last
        if u[i] > 1e-3:
            last = t[i]
    return [float(np.sqrt((e[s] ** 2).mean())) for s in (since == 1, since > 24)]


def states():
    known, rows = json.loads((B / "slot_errors_by_state.json").read_text()), []      # pretrained models: experiments/slot_tables.py
    for r in REPS:
        for m in R.MODELS:
            P = slot_logs(RUNS / f"plain_update/{r}/{m}/cl"); A = slots(r, m).reshape(R.DAYS * 96, -1)
            E = {"pretrained": [known[f"{m}_v00"][r][i] for i in (0, 2)], "adapted_no_surcharge": by_state(P["t"].ravel(), P["u0"].ravel(), (P["load_kw"] - P["pred_raw_kw"]).ravel()),
                 "adapted_induced": by_state(A[:, 0], A[:, 1], A[:, 2] - A[:, 3])}
            V = {"pretrained": R.read(R.files(R.E18, r, m, "p*_v00_m10"), 2018), "adapted_no_surcharge": R.read(dayfiles(RUNS / f"plain_update/{r}/{m}/cl"), 2018),
                 "adapted_induced": R.read(R.files(R.E18, r, m, "p*_v12_m10"), 2018)}
            rows += [dict(training=s, model=NAME[m], rep=int(r[1]), viol_kWh_d=num(sum(x["total"] for x in V[s].values()) / R.DAYS, 4), err_after_surcharge_kW=num(E[s][0], 3), err_none_6h_kW=num(E[s][1], 3)) for s in E]
    write("states", dict(note="m = 10 kW; rms error of the current-slot forecast before the meter correction; after_surcharge: the slot before was charged; none_6h: no surcharge for more than six hours", rows=rows))


def work():
    Q = {k: np.concatenate([np.load(RUNS / f"jumps/count/r{r}_{i}.npz")[k] for r in (1, 2, 3) for i in range(20)]) for k in ("sweeps_j", "eval_j", "eval_n")}; stuck = Q["sweeps_j"] >= 200
    write("work", dict(note="600 decisions, proposed adapted models, m = 10 kW: batched model evaluations; null = sweeps without jumps not finished within 200",
                       evals_plain=[None if s else int(v) for v, s in zip(Q["eval_j"], stuck)], evals_jump=Q["eval_n"].tolist()))


ALL = dict(schemes=schemes, year=year, days=days, difference=difference, response=response, errors=errors, states=states, work=work)
if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name in sys.argv[1:] or ALL:
        ALL[name]()
