"""Every number that the paper reports from its results, computed again from the stored results and compared with the printed value.

    python paper/check_numbers.py            (from the repository root, after paper/figure_data.py; about a minute; writes paper/NUMBERS.md)

Each line: where the number stands, what it is, the printed value, the value computed here, and the results it comes from.
Exit status 1 when a computed value does not round to the printed one."""
import json
import sys
from pathlib import Path

import numpy as np

import evaluation as R
import figure_data as F

sys.path.insert(0, str(R.ROOT / "experiments"))
from uniform_first_half import first_half  # noqa: E402

REPS, RUNS, B = F.REPS, F.RUNS, F.B
LINES, BAD = [], 0


def say(where, what, printed, value, source, k=None):
    """``printed``: the number as printed; the computed ``value`` is rounded to its decimals (or to ``k`` decimals)."""
    global BAD
    p = str(printed); k = len(p.partition(".")[2]) if k is None else k
    ok = f"{float(value):.{k}f}" == f"{float(p):.{k}f}"; BAD += not ok
    LINES.append((where, what, p, f"{float(value):.{k + 2}f}", source, ok))
    if not ok:
        print("DIFFERS", where, what, p, value)


def claim(where, what, holds, source):
    global BAD
    BAD += not holds; LINES.append((where, what, "yes", "yes" if holds else "NO", source, bool(holds)))
    if not holds:
        print("DOES NOT HOLD", where, what)


data = lambda name: json.loads((F.OUT / f"{name}.json").read_text())      # noqa: E731
y = R.Year2018(list(REPS)); ref = {(r, s): F.scheme(r, s) for r in REPS for s in ("idle", "none", "fixed", "free_own", "linear", "softgs_w1")}
DAYS5 = {}
A10, PRE = [("Adapted", 10)], [("Pretrained", 10)]
mean = lambda s, q: float(np.mean([[x[q] for x in ref[r, s].values()] for r in REPS]))      # noqa: E731
own = lambda m, c, q: float(np.mean([[x[q] for x in y.d[r, m, c].values()] for r in REPS]))      # noqa: E731
main10, pre10 = (lambda q: own("main", A10[0], q)), (lambda q: own("main", PRE[0], q))

# ------------------------------------------------------------------ V-B
w, E, S_ = "V-B", "runs/eval2018", "runs/baselines"
say(w, "import above the cap without coordination (kWh/d)", 157, mean("idle", "total"), S_)
say(w, "violation removed by storage and surcharge (%)", 98, 100 * (1 - main10("total") / mean("idle", "total")), f"{E}, {S_}")
say(w, "social cost against no coordination (+ %)", "0.9", 100 * (main10("cost") / mean("idle", "cost") - 1), f"{E}, {S_}")
met = lambda D: 100 * np.mean([[x["total"] < 0.01 for x in d.values()] for d in D])      # noqa: E731
say(w, "days without any violation, no coordination (%)", 2, met([ref[r, "idle"] for r in REPS]), S_)
say(w, "days without any violation, proposed (%)", 52, met([y.d[r, "main", A10[0]] for r in REPS]), E)
I = {r: F.slot_logs(B / f"runs/{r}/idle/cl") for r in REPS}; A = {r: F.slots(r, "main") for r in REPS}
ev = I["r1"]["event"].astype(bool).ravel(); first = np.flatnonzero(ev & ~np.r_[False, ev[:-1]]); last = np.flatnonzero(ev & ~np.r_[ev[1:], False])
assert len(first) == R.DAYS
def around(r):
    """kWh per event: change of the member load during the event, in the four hours before it and in the four hours after it; mean surcharge of each event."""
    d, u = (A[r][:, :, 2] - I[r]["load_kw"]).ravel() / 4, A[r][:, :, 1].ravel(); n = len(d)
    return (np.mean([d[a:b + 1].sum() for a, b in zip(first, last)]), np.mean([d[max(a - 16, 0):a].sum() for a in first]), np.mean([d[b + 1:min(b + 17, n)].sum() for b in last])), [u[a:b + 1].mean() for a, b in zip(first, last)]
X = {r: around(r) for r in REPS}; hard = {r: np.array([ref[r, "idle"][d]["total"] for d in y.days]) for r in REPS}

# Fig. 4 and the sentences beside it: replication 1
u1, h1 = np.array(X["r1"][1]), hard["r1"]; order = np.argsort(h1, kind="stable")
say(w, "mean surcharge of an event, least congested third of the days ($/kWh)", "0.02", u1[order[:121]].mean(), f"{E}, {S_}")
say(w, "mean surcharge of an event, most congested third ($/kWh)", "0.20", u1[order[-121:]].mean(), f"{E}, {S_}")
shift = np.array(X["r1"][0])
say(w, "consumption during the event, less by (kWh)", 82, -shift[0], f"{E}, {S_}")
say(w, "consumption in the four hours before the event, more by (kWh)", 11, shift[1], f"{E}, {S_}")
say(w, "consumption in the four hours after the event, more by (kWh)", 42, shift[2], f"{E}, {S_}")
v1 = np.sort([x["total"] for x in y.d["r1", "main", A10[0]].values()])
say(w, "share of the ten worst days in the remaining violation (%)", 45, 100 * v1[-10:].sum() / v1.sum(), E)
D5 = data("days")
for tag, part, peak in (("median", 2 / 3, "0.12"), ("p90", 1 / 2, "0.32")):
    d = D5[tag]; a, b = d["event_first_slot"], d["event_last_slot"] + 1; g = lambda k: np.array(d[k], float)[a:b]      # noqa: E731
    imp, new, st = g("pcc_none"), g("pcc_prop"), g("cess_prop"); cut = (imp - new).sum()
    s = -st.sum() / cut
    DAYS5[tag] = s, 1 - s
    say(w, f"Fig. 5, day near the {tag}: highest surcharge ($/kWh)", peak, max(d["sur_prop"]), E)
claim(w, "Fig. 5, median day: the storage supplies two thirds of the reduction", 0.60 < DAYS5["median"][0] < 0.72, E)
claim(w, "Fig. 5, day near the 90th percentile: the members supply half of the reduction", 0.45 < DAYS5["p90"][1] < 0.56, E)
say(w, "storage with perfect foresight of the year leaves (kWh/d)", 35, np.mean([json.loads((B / "storage_bound.json").read_text())[r]["bound"] for r in REPS]), f"{S_}/storage_bound.json")
claim(w, "the storage alone removes two thirds of the violation", 0.64 < 1 - mean("none", "total") / mean("idle", "total") < 0.69, S_)
say(w, "uniform surcharge: share of the excess in the first half of the event (%)", 82, np.mean(first_half()), f"{S_}/runs/*/fixed")
red = [100 * (1 - np.mean([x["total"] for x in y.d[r, "main", A10[0]].values()]) / np.mean([x["total"] for x in ref[r, "fixed"].values()])) for r in REPS]
say(w, "less violation than the uniform surcharge, lowest replication (%)", 54, min(red), f"{E}, {S_}")
say(w, "less violation than the uniform surcharge, highest replication (%)", 66, max(red), f"{E}, {S_}")
say(w, "payments relative to the uniform surcharge (%)", 19, 100 * main10("paid") / mean("fixed", "paid"), f"{E}, {S_}")
claim(w, "the own-slot response leaves more violation than the uniform surcharge", mean("free_own", "total") > mean("fixed", "total"), S_)
claim(w, "the fixed linear response leaves less than a fifth of the own-slot response", mean("linear", "total") < mean("free_own", "total") / 5, S_)
say(w, "fixed linear response against the proposed model, both pretrained (+ %)", 66, 100 * (mean("linear", "total") / pre10("total") - 1), f"{E}, {S_}")
O = json.loads((B / "table_oracle.json").read_text()); o = lambda k, q: O[k][q]["per day"]      # noqa: E731
src = f"{S_}/table_oracle.json (experiments/oracle_table.py)"
say(w, "days with the true responses", 98, O["days"], src)
claim(w, "these days are more congested than the average day", o("idle", "total") > np.mean([x["total"] for x in ref["r1", "idle"].values()]), src)
say(w, "true responses: violation removed of what the storage leaves (%)", 97, 100 * (1 - o("oracle", "total") / o("none", "total")), src)
say(w, "true responses: payments ($/d)", 73, o("oracle", "paid"), src)
say(w, "proposed on the same days: violation removed (%)", 94, 100 * (1 - o("main v12_m10", "total") / o("none", "total")), src)
say(w, "proposed on the same days: payments ($/d)", 148, o("main v12_m10", "paid"), src)

# ------------------------------------------------------------------ V-C
w = "V-C"; q = y.diff(("main", R.ADAPTED), ("free", R.ADAPTED), "total")
say(w, "violation, unstructured, mean of the margins (kWh/d)", "3.69", q["b"], E); say(w, "violation, proposed (kWh/d)", "2.78", q["a"], E)
say(w, "reduction (%)", 25, -q["percent"], E); say(w, "95 % interval, low (%)", 16, -q["percent_ci"][1], E); say(w, "95 % interval, high (%)", 37, -q["percent_ci"][0], E)
for i, p in enumerate((19, 35, 19)):
    say(w, f"reduction, replication {i + 1} (%)", p, -q["percent_by_rep"][i], E)
say(w, "social cost, difference (%)", "-0.09", y.diff(("main", R.ADAPTED), ("free", R.ADAPTED), "cost")["percent"], E)
dif = data("difference")["rows"]; f = lambda *g: [x for x in dif if x["group"] in g]      # noqa: E731
claim(w, "lower at every margin and in every tercile", len(f("margin")) == 3 and len(f("curtail", "temp", "start")) == 9 and all(x["pct"] < 0 for x in f("margin", "curtail", "temp", "start")), E)
mon = np.array([R.month(d, 2018) for d in y.days]); val = lambda r, m: np.mean([[y.d[r, m, c][d]["total"] for d in y.days] for c in R.ADAPTED], 0)      # noqa: E731
say(w, "pairs of month and replication with less violation, of 36", 34, sum((val(r, "main") - val(r, "free"))[mon == k].sum() < 0 for r in REPS for k in range(1, 13)), E)
say(w, "largest exceedance, proposed, m = 10 kW (kW)", 79, y.worst("main", A10), E); say(w, "largest exceedance, unstructured, m = 10 kW (kW)", 74, y.worst("free", A10), E)
top = {(r, m): max(y.d[r, m, A10[0]], key=lambda d: y.d[r, m, A10[0]][d]["worst"]) for r in REPS for m in R.MODELS}
claim(w, "it occurs on the same day under both models in each replication", all(top[r, "main"] == top[r, "free"] for r in REPS), E)
def infeasible(r, m):
    """Share of the event decisions of that day at which no surcharge up to the limit meets the cap."""
    f, = [f for f in R.files(R.E18, r, m, "p*_v12_m10") if f.name.endswith(f"_{top[r, m]:03d}.json")]
    p, = json.loads(f.read_text())["per_day"]
    return p["floor_infeasible_plans"] / p["event_slots"]
claim(w, "on that day, for most decisions of the event, no surcharge up to the limit meets the cap", all(infeasible(r, m) > 0.5 for r in REPS for m in R.MODELS), E)

COL, H, SPAN, prof, sg = ("true", "free", "softgs", "main"), 24, np.arange(-8, 13), {}, {}
for r in REPS:
    z = np.load(RUNS / f"response_models/{r}.npz"); k = z["mask"]; one = k.sum(1) == 1; raised = np.zeros(z["true"].shape, bool); raised[:, :H] = k; j = k[one].argmax(1)
    for m in COL:
        for shape, s in (("one", one), ("many", ~one)):
            Z_, T, Q = z[m][s], z["true"][s], raised[s]
            sg.setdefault((shape, m), []).append((100 * (Z_[~Q] < -0.01).mean(), 100 * (Z_.sum(1) / 4 > 0.10).mean(), Z_[Q].sum() / T[Q].sum(), Z_[~Q].sum() / T[~Q].sum()))
        Z_ = z[m][one]; prof.setdefault(m, []).append([Z_[g, (j + d)[g]].mean() for d in SPAN for g in [(j + d >= 0) & (j + d < Z_.shape[1])]])
sg = {k: np.mean(v, 0) for k, v in sg.items()}; prof = {k: np.mean(v, 0) for k, v in prof.items()}; src = "runs/response_models"
say(w, "members: other slots in which consumption falls (%)", "0.06", sg["one", "true"][0], src); say(w, "members: raises after which the total rises (%)", "0.7", sg["one", "true"][1], src)
say(w, "unstructured: other slots in which consumption falls (%)", "5.5", sg["one", "free"][0], src); say(w, "unstructured: raises after which the total rises (%)", 78, sg["one", "free"][1], src)
say(w, "unstructured: energy moved to the other slots, too much by (%)", 65, 100 * (sg["one", "free"][3] - 1), src)
say(w, "unstructured, stretches: raises after which the total rises (%)", 8, sg["many", "free"][1], src)
G = json.loads((RUNS / "gs_audit/truth.json").read_text())
say(w, "unstructured, adapted, single slots: raises after which the total rises (%)", 82, 100 * G["single slot, from zero, both: free"]["predicted rises"]["share"], "runs/gs_audit/truth.json")
near = lambda m: prof[m][SPAN == -1][0] + prof[m][SPAN == 1][0]      # noqa: E731
say(w, "penalty: energy moved to the two neighboring slots (%)", 33, 100 * near("softgs") / near("true"), src); say(w, "proposed: energy moved to the two neighboring slots (%)", 65, 100 * near("main") / near("true"), src)
FIG8, KEY = data("response"), {"main": "proposed_pre", "softgs": "penalty_pre", "free": "unstructured_pre"}
for m, p, n in (("main", "0.43", "proposed"), ("softgs", "0.67", "penalty"), ("free", "0.79", "unstructured")):
    say(w, f"Fig. 8(a), mean absolute error over the other slots, {n} (kW)", p, np.abs(np.array(FIG8[KEY[m]]["mat"]) - np.array(FIG8["members"]["mat"]))[~np.eye(24, 32, dtype=bool)].mean(), "paper/data/response.json")
claim(w, "the penalty leaves more violation than no penalty", mean("softgs_w1", "total") > own("free", PRE[0], "total"), f"{E}, {S_}")
claim(w, "the proposed model has the lowest violation, social cost and payments of the three", all(pre10(k) < min(mean("softgs_w1", k), own("free", PRE[0], k)) for k in ("total", "cost", "paid")), f"{E}, {S_}")
er = data("errors")["rows"]; m3 = lambda m, k: np.mean([x[k] for x in er if x["model"] == m]); src = "runs/violation_origin"      # noqa: E731
say(w, "violation in the slots that a surcharge has to keep, proposed (kWh/d)", "1.44", m3("proposed", "viol_kWh_d"), src); say(w, "the same, unstructured (kWh/d)", "2.39", m3("unstructured", "viol_kWh_d"), src)
say(w, "remaining violation, proposed (kWh/d)", "1.34", m3("proposed", "viol_other_slots_kWh_d"), src); say(w, "remaining violation, unstructured (kWh/d)", "1.31", m3("unstructured", "viol_other_slots_kWh_d"), src)
over = lambda m, k: sum(x["n_error_above_margin"] for x in er if x["model"] == m and x["margin"] == k) / sum(x["n_slots"] for x in er if x["model"] == m and x["margin"] == k)      # noqa: E731
claim(w, "errors above the margin are rarer under the proposed model at every margin", all(over("proposed", k) < over("unstructured", k) for k in (5, 10, 15)), src)

# ------------------------------------------------------------------ V-D
w, src = "V-D", "runs/least"; PART = {1: 2, 2: 2, 3: 1}
L = {(m, r): {k: np.concatenate([np.load(RUNS / f"least/out_{PART[r]}/{m}_r{r}_{i}.npz")[k] for i in range(20)]) for k in ("least", "bad", "pairs", "exmax", "ok")} for m in R.MODELS for r in (1, 2, 3)}
J = {m: {k: np.concatenate([L[m, r][k] for r in (1, 2, 3)]) for k in L[m, 1]} for m in R.MODELS}; miss = lambda d: 100 * (d["least"] == 0).sum() / (d["least"] >= 0).sum()      # noqa: E731
say(w, "decisions per model", 600, len(J["main"]["ok"]), src)
say(w, "decisions whose caps can be met, proposed", 584, (J["main"]["least"] >= 0).sum(), src); say(w, "decisions whose caps can be met, unstructured", 585, (J["free"]["least"] >= 0).sum(), src)
claim(w, "proposed: the least feasible surcharge is found at every one of them; no two trajectories have a minimum that violates a cap", (J["main"]["least"] != 0).all() and (J["main"]["bad"] == 0).all(), src)
say(w, "unstructured: least feasible surcharge missing (%)", "5.0", miss(J["free"]), src); m3_ = [miss(L["free", r]) for r in (1, 2, 3)]
say(w, "lowest replication (%)", "0.5", min(m3_), src); say(w, "highest replication (%)", "9.3", max(m3_), src)
bad = J["free"]["bad"] > 0
say(w, "unstructured: decisions with two trajectories whose minimum violates a cap (%)", 95, 100 * bad.sum() / (J["free"]["pairs"] > 0).sum(), src); say(w, "median largest excess (kW)", "3.3", np.median(J["free"]["exmax"][bad]), src)
src = "runs/jumps/count"; C = {k: np.concatenate([np.load(RUNS / f"jumps/count/r{r}_{i}.npz")[k] for r in (1, 2, 3) for i in range(20)]) for k in ("sweeps_j", "sweeps_n", "eval_j", "eval_n", "diff")}; stuck = C["sweeps_j"] >= 200
for n, k, a, b in (("sweeps", "sweeps", 46, 4), ("batched model evaluations", "eval", 1473, 137)):
    say(w, f"median number of {n}, without jumps", a, np.median(C[k + "_j"]), src); say(w, f"median number of {n}, with jumps", b, np.median(C[k + "_n"]), src)
say(w, "decisions not finished within 200 sweeps, without jumps", 14, stuck.sum(), src); claim(w, "with jumps all are finished", (C["sweeps_n"] < 200).all(), src)
claim(w, "where both finish, the surcharges differ by at most 0.0003 $/kWh", C["diff"][~stuck].max() <= 0.0003, src)
src = "runs/jumps/time"; Q = {k: np.concatenate([np.load(RUNS / f"jumps/time/r{r}_0.npz")[k] for r in (1, 2, 3)]) for k in ("sec_n", "sec_j")}
say(w, "timed decisions", 150, len(Q["sec_n"]), src); say(w, "time with jumps, median (s)", "1.1", np.median(Q["sec_n"]), src); say(w, "time with jumps, longest (s)", "4.7", Q["sec_n"].max(), src)
say(w, "time without jumps, median (s)", "11.9", np.median(Q["sec_j"]), src); say(w, "time without jumps, longest (s)", "93.2", Q["sec_j"].max(), src)

# ------------------------------------------------------------------ V-E
w = "V-E"
for m, n, a in (("main", "proposed", (47, 33, 59)), ("free", "unstructured", (41, 34, 50))):
    q = y.diff((m, A10), (m, PRE), "total")
    say(w, f"adaptation, {n}: reduction (%)", a[0], -q["percent"], E); say(w, "95 % interval, low (%)", a[1], -q["percent_ci"][1], E); say(w, "95 % interval, high (%)", a[2], -q["percent_ci"][0], E)
st = data("states")["rows"]; e = lambda t, m, k="err_after_surcharge_kW": np.mean([x[k] for x in st if x["training"] == t and x["model"] == m]); src = "paper/data/states.json"      # noqa: E731
for m, a in (("proposed", ("11.7", "7.6", "11.1")), ("unstructured", ("12.4", "9.8", "11.8"))):
    for t, p in zip(("pretrained", "adapted_induced", "adapted_no_surcharge"), a):
        say(w, f"forecast error after a surcharge, {m}, {t} (kW)", p, e(t, m), src)
claim(w, "before adaptation this error is about twice that after six hours without a surcharge", all(1.7 < e("pretrained", m) / e("pretrained", m, "err_none_6h_kW") < 2.4 for m in ("proposed", "unstructured")), src)
T = json.loads((RUNS / "plain_update/table_r1_r2_r3.json").read_text())["table"]; src = "runs/plain_update (experiments/plain_table.py)"
for m, n, a, b in (("main", "proposed", 9, (42, 30, 54)), ("free", "unstructured", 11, (34, 22, 45))):
    say(w, f"adapted without surcharge-induced states, {n}: below pretrained (%)", a, 100 * (1 - T[f"{m} total"]["per day"][1] / own(m, PRE[0], "total")), src)
    say(w, f"induced states against this control, {n}: reduction (%)", b[0], -T[f"{m} total"]["difference %"], src)
    say(w, "95 % interval, low (%)", b[1], -T[f"{m} total"]["ci %"][1], src); say(w, "95 % interval, high (%)", b[2], -T[f"{m} total"]["ci %"][0], src)
s17 = {m: sum(x["total"] for r in REPS for x in R.read(R.files(R.E17, r, m, "p*"), 2017).values()) for m in R.MODELS}
say(w, "adaptation year: violation of the proposed below the unstructured model (%)", 24, 100 * (1 - s17["main"] / s17["free"]), "runs/timeline_results")

# ------------------------------------------------------------------ V-F
w = "V-F"; M5, M15 = ("Adapted", 5), ("Adapted", 15)
say(w, "violation at m = 5 kW (kWh/d)", "3.6", own("main", M5, "total"), E); say(w, "violation at m = 15 kW (kWh/d)", "2.1", own("main", M15, "total"), E)
say(w, "payments at m = 5 kW ($/d)", 85, own("main", M5, "paid"), E); say(w, "payments at m = 15 kW ($/d)", 138, own("main", M15, "paid"), E)
say(w, "social cost from m = 5 to 15 kW (+ %)", "0.6", 100 * (own("main", M15, "cost") / own("main", M5, "cost") - 1), E)
T = json.loads((RUNS / "inexact/table_r1_r2_r3.json").read_text())["proposed against unstructured"]; src = "runs/inexact (experiments/inexact_table.py)"
for k, a in ((0, ("4.9", "5.8")), (10, ("5.0", "6.2", -20, -31, -9)), (20, ("5.9", "6.3", -6, -19, 5))):
    x = T[f"error {k} %"]["total"]
    say(w, f"answer error {k} %: violation, proposed (kWh/d)", a[0], x["per day"][0], src); say(w, f"answer error {k} %: violation, unstructured (kWh/d)", a[1], x["per day"][1], src)
    if k:
        say(w, "difference (%)", a[2], x["difference %"], src); say(w, "95 % interval, low (%)", a[3], x["ci %"][0], src); say(w, "95 % interval, high (%)", a[4], x["ci %"][1], src)
T = json.loads((RUNS / "mixed/table.json").read_text())["pairs"]; src = "runs/mixed (experiments/mixed_table.py)"; a, b = T["proposed / no coordination, rule followers"], T["proposed / unstructured, rule followers"]
say(w, "rule followers: violation without coordination (kWh/d)", 148, a["total"]["per day"][1], src); say(w, "removed by the proposed method (%)", 97, -a["total"]["difference %"], src)
say(w, "rule followers: violation, proposed (kWh/d)", "3.9", b["total"]["per day"][0], src); say(w, "rule followers: violation, unstructured (kWh/d)", "4.0", b["total"]["per day"][1], src)
for n, p, v in (("difference (%)", -2, b["total"]["difference %"]), ("95 % interval, low (%)", -12, b["total"]["ci %"][0]), ("95 % interval, high (%)", 9, b["total"]["ci %"][1]), ("payments (%)", -8, b["paid"]["difference %"]), ("social cost (%)", "-0.2", b["cost"]["difference %"])):
    say(w, n, p, v, src)
claim(w, "both intervals of payments and social cost exclude zero", b["paid"]["ci %"][1] < 0 and b["cost"]["ci %"][1] < 0, src)

# ------------------------------------------------------------------ V-A: Table I and the setup
import re  # noqa: E402

import yaml  # noqa: E402
w, src = "V-A, Table I", "configs/coordinator_2018.yaml"; c = yaml.safe_load((R.ROOT / src).read_text()); com, sto, pl = c["community"], c["storage"], c["planner"]
for n, p, v in (("slot (min)", 15, 60 * com["dt_hours"]), ("priced slots H", 24, c["interface"]["window_slots"]), ("window L", 32, c["interface"]["window_slots"] + c["interface"]["tail_slots"]), ("nominal cap (kW)", 360, com["import_cap_kw"]),
                ("storage, energy (kWh)", 200, sto["capacity_kwh"]), ("storage, power (kW)", 60, sto["power_kw"]), ("storage, efficiency", "0.95", sto["efficiency"]), ("maximum surcharge ($/kWh)", "0.60", c["interface"]["surcharge_cap"]),
                ("violation penalty ($/kWh)", "1.42", pl["violation_cost_per_kwh"]), ("feed-in tariff ($/kWh)", "0.08", com["feed_in_tariff"]), ("residual decay", "0.5", pl["feedback"]["decay"]), ("discount of a planned violation", "0.97", pl["violation_discount"]),
                ("storage wear ($/kWh)", "0.01", pl["wear_cost_per_kwh"]), ("charging margin (kW)", 15, pl["charge_margin_kw"]), ("iteration tolerance (kW, Sec. IV)", "0.05", c["floor"]["tol_kw"]),
                ("households", 25, com["n_residential"]), ("event, shortest (h)", 4, com["event"]["duration_hours"][0]), ("event, longest (h)", 8, com["event"]["duration_hours"][1]), ("notice (h)", 4, com["event"]["notice_hours"]),
                ("curtailment ratio, low (%)", 20, 100 * com["event"]["rho"]["range"][0]), ("curtailment ratio, high (%)", 35, 100 * com["event"]["rho"]["range"][1])):
    say(w, n, p, v, src)
start = np.array([np.flatnonzero(e)[0] / 4 for e in I["r1"]["event"]])
claim(w, "every event starts between 12:00 and 20:00, one on every day", start.min() >= 12 and start.max() <= 20 and len(start) == R.DAYS, S_)
import torch  # noqa: E402
par = {m: torch.load(R.ROOT / f"models/{m}_2016_r1.pt", map_location="cpu", weights_only=False) for m in R.MODELS}; k = par["main"]["config"]; src = "models"
for n, p, v in (("encoder layers", 2, k["layers"]), ("encoder width", 128, k["hidden"]), ("energy pools G", 12, k["pools"]), ("curtailment steps", 2, k["cliffs"])):
    say(w, n, p, v, src)
for m in R.MODELS:
    say(w, f"parameters, {F.NAME[m]} (million)", "0.4", sum(x.numel() for x in par[m]["state"].values() if x.is_floating_point()) / 1e6, src)
ep = yaml.safe_load((R.ROOT / "configs/methods.yaml").read_text())["common"]["epochs"]
say(w, "epochs, pretraining", 200, ep["scratch"], "configs/methods.yaml"); say(w, "epochs, each month", 50, ep["warm"], "configs/methods.yaml")
say(w, "weight of the change in the loss", 4, re.search(r'"--diff-weight".*?default=([0-9.]+)', (R.ROOT / "scripts/train_interface.py").read_text())[1], "scripts/train_interface.py")

# ------------------------------------------------------------------ abstract, introduction, conclusion
w = "Abstract"; q = y.diff(("main", R.ADAPTED), ("free", R.ADAPTED), "total"); T = json.loads((RUNS / "plain_update/table_r1_r2_r3.json").read_text())["table"]
say(w, "energy imported above the cap, removed (%)", 98, 100 * (1 - main10("total") / mean("idle", "total")), f"{E}, {S_}")
claim(w, "social cost less than 1 % higher", 0 < main10("cost") / mean("idle", "cost") - 1 < 0.01, f"{E}, {S_}")
claim("Abstract, I", "the structure reduces the remaining violations by about a quarter", 22 < -q["percent"] < 28, E)
say("I", "learning at surcharge-induced states against other states: about (%)", 40, round(-T["main total"]["difference %"], -1), "runs/plain_update")
claim("VI", "surcharge-induced states reduce the violations by more than 40 %", all(y.diff((m, A10), (m, PRE), "total")["percent"] < -40 for m in R.MODELS), E)
say("VI", "other states: about (%)", 10, np.mean([100 * (1 - T[f"{m} total"]["per day"][1] / own(m, PRE[0], "total")) for m in R.MODELS]), "runs/plain_update")
claim("VI", "the whole difference stems from the slots that a surcharge has to keep", m3("unstructured", "viol_kWh_d") - m3("proposed", "viol_kWh_d") >= q["b"] - q["a"], "runs/violation_origin")

if __name__ == "__main__":
    head = f"# Numbers of the paper\n\nWritten by `paper/check_numbers.py`: {len(LINES)} values and statements, {BAD} that differ from the paper.\n\n| Section | Quantity | Paper | Computed | Results |\n|---|---|---|---|---|\n"
    Path(__file__).with_name("NUMBERS.md").write_text(head + "".join(f"| {a} | {b} | {c} | {d}{'' if ok else ' **differs**'} | {s} |\n" for a, b, c, d, s, ok in LINES), encoding="utf-8")
    print(f"{len(LINES)} values and statements checked, {BAD} differ"); sys.exit(BAD > 0)
