"""Lower bound on the violation energy that the shared storage alone can leave in the evaluation year.

    python experiments/storage_bound.py        # reads the runs without coordination, writes runs/baselines/storage_bound.json
One linear program per replication over the 363 consecutive days: member load at zero surcharge known in advance, storage full
at the start, then operated with the capacity, power, efficiency and self-discharge of the world; least total import above
the cap in force. No operating rule (charging margin, terminal value, prices), because a bound is wanted. The solution is run
through the storage equations of the world again and the violation is counted from the import that results."""
import json
import re
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import bmat, diags, identity

RUNS = Path(__file__).resolve().parents[1] / "runs/baselines"
CAP, POWER, ETA, LOSS, DT, DAYS = 200.0, 60.0, 0.95, 0.005, 0.25, 363          # configs/base.yaml of the world package 1.0.0


def year(rep, scheme):
    files = sorted(f for f in (RUNS / f"runs/{rep}/{scheme}/cl").glob("s*_d2018_*.json") if re.search(r"_\d{3}\.json$", f.name))
    z = [np.load(f.with_name(f.stem + "_slot_errors.npz")) for f in files]
    t, load, cap = (np.concatenate([x[k] for x in z]) for k in ("t", "load_kw", "cap_kw"))
    kwh = sum(json.loads(f.read_text())["per_day"][0]["violation_kwh"] for f in files)
    assert len(files) == DAYS and (np.diff(t) == 1).all()
    return load, cap, kwh


def solve(load, cap):
    n, keep = len(load), 1 - LOSS * DT
    I = identity(n, format="csc"); D = diags([np.ones(n), np.full(n - 1, -keep)], [0, -1], format="csc")
    # charge, discharge, stored energy at the end of the slot, violation
    A_eq = bmat([[-ETA * DT * I, DT / ETA * I, D, 0 * I]], format="csc"); b_eq = np.zeros(n); b_eq[0] = keep * CAP
    A_ub = bmat([[I, -I, 0 * I, -I]], format="csc")
    r = linprog(np.r_[np.zeros(3 * n), np.full(n, DT)], A_ub=A_ub, b_ub=cap - load, A_eq=A_eq, b_eq=b_eq,
                bounds=np.r_[np.tile([0, POWER], (2 * n, 1)), np.tile([0, CAP], (n, 1)), np.tile([0, np.inf], (n, 1))], method="highs", options=dict(time_limit=90))
    assert r.status == 0, r.message
    b, e, out, worst = r.x[:n] - r.x[n:2 * n], CAP, 0.0, [np.inf, -np.inf, 0.0]
    for i in range(n):                                              # the equations of community_world.plants.Storage.step
        kept = e * keep; p = float(np.clip(b[i], -POWER, POWER))
        p = min(p, (CAP - kept) / (ETA * DT)) if p >= 0 else max(p, -kept * ETA / DT)
        e = kept + (ETA * p if p >= 0 else p / ETA) * DT
        out += max(load[i] + p - cap[i], 0) * DT
        worst = [min(worst[0], e), max(worst[1], e), max(worst[2], abs(p))]
    assert worst[0] > -1e-6 and worst[1] < CAP + 1e-6 and worst[2] < POWER + 1e-6, worst
    return r.fun, out


def main():
    res = {}
    for rep in ("r1", "r2", "r3"):
        t0 = time.time(); load, cap, idle = year(rep, "idle"); same, _, none = year(rep, "none")
        assert np.array_equal(load, same) and abs(np.maximum(load - cap, 0).sum() * DT - idle) < 1e-3
        lp, again = solve(load, cap); once = 0.0
        for x, c in zip(np.maximum(load - cap, 0).reshape(DAYS, 96), cap.reshape(DAYS, 96)):
            e = CAP                                                 # full when the event starts, no recharging in it: an operation that the program can match or beat
            for i in range(int(np.argmax(c < 359)), 96):
                e *= 1 - LOSS * DT; p = min(x[i], POWER, e * ETA / DT); e -= p * DT / ETA; once += (x[i] - p) * DT
        print(rep, "bound", lp / DAYS, "replayed", again / DAYS, "full once per event, with self-discharge", once / DAYS)
        assert abs(lp - again) < 0.05 and 0 <= lp <= once + 1e-6 and lp <= none, (lp, again, once, none)
        res[rep] = {k: v / DAYS for k, v in dict(bound=lp, bound_replayed=again, full_once_per_event=once, storage_only=none, no_coordination=idle).items()}
        print(rep, {k: round(v, 3) for k, v in res[rep].items()}, f"{time.time() - t0:.0f} s", flush=True)
    res["mean"] = {k: float(np.mean([res[r][k] for r in ("r1", "r2", "r3")])) for k in res["r1"]}; print("mean", {k: round(v, 3) for k, v in res["mean"].items()})
    (RUNS / "storage_bound.json").write_text(json.dumps({"unit": "kWh per day", "days": DAYS, **res}, indent=1) + "\n")


if __name__ == "__main__":
    main()
