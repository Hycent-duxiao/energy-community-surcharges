"""Rerun days of the evaluation year with the published models and compare them with the stored results.

    python experiments/rerun_2018.py main 1 163          # METHOD (main: proposed, free: unstructured) REPLICATION DAY
    python experiments/rerun_2018.py main 1 163 --plans  # also stores the plans of every step (used by Sec. V-C and the example day)

A day starts from the state the days before left, so the program runs the segment of DAY from its start (the 1st, 8th, 15th or 22nd of
the month, after one warm-up day) up to DAY, with the adapted model and a margin of 10 kW. For every day it compares the community load
and the surcharge of all 96 slots and the violation energy with the stored ones and stops when one differs by more than --tol. Two to ten minutes a day."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "scripts"), str(ROOT / "src")]
os.chdir(ROOT)
import fast_loop  # noqa: E402,F401  (the capped pools in C, same numbers)
import closed_loop_batch as C  # noqa: E402

load_config = C.load_config


def with_plans(path):
    """The settings of the evaluation; the plans of every step are kept as well (records only, the decisions stay the same)."""
    config = load_config(path)
    config.raw["planner"]["log_plans"] = True
    return config


C.load_config = with_plans


def main():
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=("main", "free")); p.add_argument("rep", type=int, choices=(1, 2, 3)); p.add_argument("day", type=int)
    p.add_argument("--root", default="runs/eval2018/results"); p.add_argument("--out", default="runs/rerun")
    p.add_argument("--plans", action="store_true"); p.add_argument("--tol", type=float, default=0.05, help="kW, kWh")
    a = p.parse_args()
    root = (ROOT / a.root).resolve(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    line = root / f"r{a.rep}/year2017/{a.method}/daily/full_month_warm_m10/r{a.rep}"
    f, = line.glob(f"p*_v12_m10/cl/s{a.rep}_d2018_{a.day:03d}.json")
    seg = json.loads(f.read_text())["per_day"][0]["segment"]
    first = int(seg["first"])
    t = time.time()
    got = C._run((str(ROOT / "configs/coordinator_2018.yaml"), str(ROOT / f"models/{a.method}_2017-12_r{a.rep}.pt"), a.rep,
                  (first, a.day, int(seg["warmup_days"])), "floor", 96, None, False))
    ref = np.load(root / f"slots_r{a.rep}.npz")[f"{a.method}_v12_m10"]
    worst = 0.0
    for r in got:
        d, plans = int(r["day"]), r["_plan_log"]
        old = json.loads(f.with_name(f"s{a.rep}_d2018_{d:03d}.json").read_text())["per_day"][0]
        rec = ref[(ref[:, 0] >= d * 96) & (ref[:, 0] < d * 96 + 96)]; rec = rec[np.argsort(rec[:, 0])]
        gap = max(np.abs(plans["load_kw"] - rec[:, 2]).max(), np.abs(plans["surcharge"] - rec[:, 1]).max(), abs(r["violation_kwh"] - old["violation_kwh"]))
        worst = max(worst, float(gap))
        print(f"day {d}: violation {r['violation_kwh']:.4f} kWh, stored {old['violation_kwh']:.4f}; largest difference of a slot or of the day {gap:.1e}", flush=True)
        if gap > a.tol:                  # another processor rounds the single precision of the network differently
            raise SystemExit(f"NOT THE SAME: {a.method} replication {a.rep} day {d}: {gap}")
        if a.plans:
            np.savez_compressed(out / f"{a.method}_r{a.rep}_d{d:03d}_plans.npz", **plans)
    print(f"same: {a.method} replication {a.rep} days {first}-{a.day}, largest difference {worst:.1e}, {(time.time() - t) / len(got):.0f} s a day")


if __name__ == "__main__":
    main()
