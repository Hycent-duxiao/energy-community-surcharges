"""Closed-loop comparison of planners over many days (one world seed), in parallel.

    python scripts/closed_loop_batch.py --model runs/interface/model.pt --seed 4 --days 152 244 \
        --planners none slotwise floor --workers 4 --out runs/closed_loop/s4_summer.json

Each (day, planner) runs one day from midnight (96 slots) on a fresh world. The output keeps
every per-day summary and, per planner, totals and means over the days (violation energy,
social cost and its parts, member costs, surcharge, one-step prediction error), plus the
same totals over "event days that need members" (days where the no-surcharge run violates).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ctraj.config import load_config  # noqa: E402
from ctraj.eval.closed_loop import interface_models, run_episode  # noqa: E402
from ctraj.eval.oracle import make_oracle_planner, oracle_models  # noqa: E402
from ctraj.method.interface import load_interface  # noqa: E402
from ctraj.method.planner import make_planner  # noqa: E402
from ctraj.world import World  # noqa: E402

KEYS = ("violation_kwh", "max_violation_kw", "violation_slots", "social_cost", "social_pcc_bill", "social_member_non_bill",
        "social_storage_wear", "social_violation", "member_private_cost", "member_surcharge_paid", "member_discomfort",
        "member_unserved_kwh", "mean_surcharge_in_event", "one_step_prediction_rmse_kw")


def select_days(first: int, past: int, mod: int = 0, rem: int = 0) -> list[int]:
    """Days in [first, past), only those with day % mod == rem when ``mod`` is set."""
    return [d for d in range(first, past) if not mod or d % mod == rem]


def _segment_files(out: Path, days: list[int]) -> dict[int, Path]:
    """The result file of every day of a segment: ``out`` is the last day's (s<seed>_d<year>_<doy>.json)."""
    m = re.fullmatch(r"(s\d+_d20\d\d_)(\d{3})\.json", out.name)
    if not m or int(m.group(2)) != days[-1]:
        raise SystemExit(f"--segment: --out must be s<seed>_d<year>_{days[-1]:03d}.json, the segment's last day, got {out.name}")
    return {d: out.with_name(f"{m.group(1)}{d:03d}.json") for d in days}


def _run(task):
    """One day from a restart at 00:00, or (``day`` = (first, last, warm-up days)) one segment that runs on: a list of
    per-day results."""
    config_path, model_path, seed, day, planner_kind, steps, *rest = task
    margin = rest[:1]
    oracle = bool(rest[1]) if len(rest) > 1 else False
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch  # noqa: PLC0415
    torch.set_num_threads(1)
    config = load_config(config_path)
    world = World(config, seed=seed)
    if oracle:      # baseline: the planner sees the TRUE member responses (eval/oracle.py), no interface
        planner_cfg = config.section("planner")
        if float((planner_cfg.get("feedback") or {}).get("gain", 0.0)) != 0.0 or str(planner_cfg.get("upper", "none")) != "none":
            raise ValueError("--oracle needs planner.feedback.gain 0 and planner.upper none (configs/*_oracle.yaml)")
        # the interface (optional, --model) only steers the oracle's fixed-point iteration (oracle.jacobian interface)
        slope = interface_models(load_interface(model_path), world.kinds, config.dt) if model_path else None
        build = oracle_models(world, slope)
    else:
        build = interface_models(load_interface(model_path), world.kinds, config.dt)
    started = time.time()
    overrides = {"margin_kw": margin[0]} if margin and margin[0] is not None else {}
    planner = make_oracle_planner(planner_kind, config, **overrides) if oracle else make_planner(planner_kind, config, **overrides)
    if isinstance(day, tuple):
        first, last, warmup = day
        whole = run_episode(world, planner, build, first * 96, (last - first + 1) * 96, warmup_days=warmup, by_day=True)
        spent = (time.time() - started) / (last - first + 1)
        facts = {"first": first, "last": last, "warmup_days": warmup, "social_cost": whole["social_cost"],
                 **{k: whole[k] for k in ("settle_total", "social_cost_settled") if k in whole}}
        return [_day_result(world, first + i, planner_kind, part, spent, config, build, oracle) | {"segment": facts}
                for i, part in enumerate(whole["by_day"])]
    return _day_result(world, day, planner_kind, run_episode(world, planner, build, day * 96, steps), time.time() - started,
                       config, build, oracle)


def _day_result(world, day, planner_kind, summary, spent, config, build, oracle):
    rows = summary.pop("rows")
    s, e, depth = world.calendar.event(day)
    return {"day": day, "planner": planner_kind, "event": {"start_h": (s % 96) / 4, "hours": (e - s) / 4, "cap_kw": depth},
            "elapsed_s": round(spent, 1), **{k: summary[k] for k in summary},
            "surcharge_profile": [round(r["surcharge"], 4) for r in rows], **_split(rows, world, day, s, config.dt),
            **({"_slot_errors": slot_errors(rows, world.s_max)} if rows and "slot_pred_kw" in rows[0] else {}),
            **({"oracle_stats": {k: round(float(v), 1) for k, v in build.stats.items()}} if oracle else {}),
            **({"_plan_log": plan_log(rows, world)} if rows and "plan_surcharge" in rows[0] else {})}


def plan_log(rows, world):
    """planner.log_plans: one row per step (arrays), members in ``world.member_ids`` order; descriptors per member."""
    ids = list(world.member_ids)
    out = {k: np.stack([np.asarray(r[k], dtype=float) for r in rows]) for k in
           ("plan_surcharge", "plan_surcharge_nomargin", "plan_storage", "plan_predicted", "plan_pred_med", "plan_pred_raw",
            "plan_pred_raw_u0", "plan_pred_upper", "plan_known_caps")}
    for k in ("t", "load_kw", "pcc_kw", "storage_kw", "cap_kw", "surcharge", "plan_soc_kwh", "plan_fb_offset"):
        out[k] = np.asarray([r[k] for r in rows], dtype=float)
    out["meters"] = np.asarray([[r["plan_meters"][m] for m in ids] for r in rows], dtype=float)
    for m in ids:
        out[f"desc__{m}"] = np.stack([r["plan_descriptors"][m] for r in rows])
    out["member_ids"] = np.asarray(ids)
    out["member_kinds"] = np.asarray([world.kinds[m] for m in ids])
    return out


SLOT_FIELDS = ("t", "u0", "pred_kw", "pred_raw_kw", "load_kw", "err_kw", "err_raw_kw", "event", "known_cap_kw", "cap_kw",
               "outdoor_c", "fb_offset")
AUDIT_FIELDS = ("true_u0_kw", "true_posted_kw", "pred_u0_kw", "pred_u0_raw_kw")    # evaluation.response_audit


def slot_errors(rows, s_max):
    """Committed-slot forecast error per step (planner.log_slot_errors): pred = the feedback-corrected median at the
    posted surcharge (what the slot-0 bound adds its margin to), pred_raw = the same without the feedback offset,
    err = realised load - pred; event = true cap below the normal cap."""
    load = np.array([r["load_kw"] for r in rows])
    pred = np.array([r["slot_pred_kw"] for r in rows])
    raw = np.array([r["slot_pred_raw_kw"] for r in rows])
    return {"t": np.array([r["t"] for r in rows]), "u0": np.array([r["slot_u0"] for r in rows]), "pred_kw": pred,
            "pred_raw_kw": raw, "load_kw": load, "err_kw": load - pred, "err_raw_kw": load - raw,
            "event": np.array([r["cap_kw"] < s_max for r in rows]), "known_cap_kw": np.array([r["known_cap_kw"] for r in rows]),
            "cap_kw": np.array([r["cap_kw"] for r in rows]), "outdoor_c": np.array([r["slot_outdoor_c"] for r in rows]),
            "fb_offset": np.array([r["slot_fb_offset"] for r in rows], dtype=np.float64),
            **({k: np.array([r["slot_" + k] for r in rows]) for k in AUDIT_FIELDS} if "slot_true_u0_kw" in rows[0] else {})}


def write_slot_errors(path, results, meta):
    """Pops ``_slot_errors`` from every result (so the json stays as before) and stacks them, one row per step, into
    ``path`` with day and planner per row; nothing written when no result carries them."""
    parts = [(r["day"], r["planner"], r.pop("_slot_errors")) for r in results if "_slot_errors" in r]
    if not parts:
        return None
    parts.sort(key=lambda p: (p[0], p[1]))
    out = {k: np.concatenate([p[2][k] for p in parts]) for k in SLOT_FIELDS + AUDIT_FIELDS if k in parts[0][2]}
    out["day"] = np.concatenate([np.full(len(p[2]["t"]), p[0]) for p in parts])
    out["planner"] = np.concatenate([np.full(len(p[2]["t"]), p[1]) for p in parts]).astype(str)
    np.savez(path, **out, **{f"meta_{k}": np.asarray(v) for k, v in meta.items()})
    return path


def _split(rows, world, day, s, dt):
    """Violation in event slots (true cap below the normal cap) vs other slots, and the state of charge at the
    first event slot of the day (logging only)."""
    ev = np.array([r["cap_kw"] < world.s_max for r in rows])
    v = np.array([r["violation_kw"] for r in rows]) * dt
    i = s - day * 96
    soc = float(rows[i]["soc_kwh"]) if 0 <= i < len(rows) and "soc_kwh" in rows[i] else None
    return {"violation_event_kwh": float(v[ev].sum()), "violation_nonevent_kwh": float(v[~ev].sum()),
            "soc_event_start_kwh": soc}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "traj.yaml"))
    parser.add_argument("--model", default=None,
                        help="interface model (with --oracle: only the slope model of the oracle's fixed-point iteration)")
    parser.add_argument("--oracle", action="store_true",
                        help="baseline: plan on the TRUE member responses (eval/oracle.py) instead of an interface")
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--days", type=int, nargs=2, default=[152, 244], help="first and one-past-last day")
    parser.add_argument("--day-mod", type=int, default=0,
                        help="keep only days with day %% mod == rem (5 and 2: the days held out in train_interface.py); 0 = all")
    parser.add_argument("--day-rem", type=int, default=2)
    parser.add_argument("--margin-kw", type=float, default=None, help="capacity margin of the planners (default: config)")
    parser.add_argument("--planners", nargs="+", default=["none", "slotwise", "floor"])
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--segment", action="store_true",
                        help="run the days of --days on from one another (ctraj.segments) after --warmup-days days without "
                             "a coordinator; writes one result file per day, --out being the last day's")
    parser.add_argument("--warmup-days", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    def _sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path and Path(path).is_file() else None
    inputs_sha = {"model_sha256": _sha(args.model)}   # as read at the start
    if args.model is None and not args.oracle:
        parser.error("--model is required (unless --oracle)")

    days = select_days(*args.days, args.day_mod, args.day_rem)
    tasks = [(args.config, args.model, args.seed, d, p, args.steps, args.margin_kw, *((True,) if args.oracle else ()))
             for d in days for p in args.planners]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.segment:
        if args.day_mod or args.steps != 96 or len(args.planners) != 1:
            parser.error("--segment runs whole consecutive days with one planner")
        task = (args.config, args.model, args.seed, (days[0], days[-1], args.warmup_days), args.planners[0], 96, args.margin_kw,
                *((True,) if args.oracle else ()))
        files = _segment_files(out, days)
        for row in _run(task):                          # the last day's file is written last: it marks the job as done
            _write(args, files[row["day"]], [row], [row["day"], row["day"] + 1], inputs_sha)
        return
    results, slot_rows = [], []
    from contextlib import nullcontext  # noqa: PLC0415
    # --workers 0: run the tasks in this process (no pool; one python process), same results
    with (Pool(args.workers) if args.workers > 0 else nullcontext()) as pool:
        for k, row in enumerate(pool.imap_unordered(_run, tasks) if pool is not None else map(_run, tasks), 1):
            results.append(row)
            _write_plans(out, row)
            if "_slot_errors" in row:                   # kept out of the json (sidecar npz, below)
                slot_rows.append(row)
                row = {k: v for k, v in row.items() if k != "_slot_errors"}
                results[-1] = row
            print(f"{k}/{len(tasks)} day {row['day']} {row['planner']}: viol {row['violation_kwh']:.1f} kWh "
                  f"social {row['social_cost']:.1f} ({row['elapsed_s']}s)", flush=True)
            if k % 20 == 0:
                out.write_text(json.dumps({"partial": True, "days": results}, default=float))
    _write(args, out, results, args.days, inputs_sha, slot_rows)


def _write_plans(out, row):
    if "_plan_log" in row:                      # planner.log_plans: one npz per day and planner, kept out of the json
        np.savez_compressed(out.with_name(f"{out.stem}_plans_d{row['day']}_{row['planner']}.npz"), **row.pop("_plan_log"))


def _write(args, out, results, days, inputs_sha, slot_rows=None):
    """The result file ``out`` of ``results`` with its sidecars (plans, slot errors)."""
    if slot_rows is None:
        for row in results:
            _write_plans(out, row)
        slot_rows = [row for row in results if "_slot_errors" in row]
        results = [{k: v for k, v in row.items() if k != "_slot_errors"} for row in results]
    sidecar = write_slot_errors(out.with_name(out.stem + "_slot_errors.npz"), slot_rows,
                                {"seed": args.seed, "model": args.model, "config": args.config})
    if sidecar is not None:
        print(f"slot errors -> {sidecar}", flush=True)
    needs = {r["day"] for r in results if r["planner"] == "none" and r["violation_kwh"] > 1e-6}

    def table(rows):
        return {k: {"total": float(np.sum([r[k] for r in rows])), "mean": float(np.mean([r[k] for r in rows]))} for k in KEYS} | {
            "days": len(rows), "days_with_violation": int(sum(r["violation_kwh"] > 1e-6 for r in rows))}

    summary = {}
    for p in args.planners:
        rows = [r for r in results if r["planner"] == p]
        summary[p] = {"all_days": table(rows)}
        if needs:                                       # known only when the no-surcharge planner was run
            summary[p]["days_needing_members"] = table([r for r in rows if r["day"] in needs])
    out.write_text(json.dumps({"seed": args.seed, "days": list(days), "day_mod": args.day_mod, "day_rem": args.day_rem,
                               "margin_kw": args.margin_kw, "model": args.model, **({"oracle": True} if args.oracle else {}),
                               "config": args.config, "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
                               **inputs_sha,
                               "summary": summary,
                               "per_day": sorted(results, key=lambda r: (r["day"], r["planner"]))}, indent=1, default=float))
    print(json.dumps({p: {k: round(v["all_days"][k]["total"], 2) for k in ("violation_kwh", "social_cost", "member_private_cost")}
                      for p, v in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
