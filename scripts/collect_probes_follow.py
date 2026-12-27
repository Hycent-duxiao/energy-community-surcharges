"""Collect trajectory probes from the simulated community.

Example (one seed, a short summer run):
    python scripts/collect_probes_follow.py --seed 1 --days 200 201 --steps 96 --probe-every 8 --probes 8 \
        --out runs/probes/seed1.npz
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ctraj import segments  # noqa: E402
from ctraj.config import load_config  # noqa: E402
from ctraj.eval.collect import collect_episode  # noqa: E402
from ctraj.method.dataset import ClassBuffer, merge, save  # noqa: E402
from ctraj.method.probes import RealisedSampler  # noqa: E402
from ctraj.method.schedule import question_slots  # noqa: E402
from ctraj.world import World  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "traj.yaml"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--days", type=int, nargs="+", required=True, help="day-of-year indices to start episodes on")
    parser.add_argument("--start-hour", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--probe-every", type=int, default=8)
    parser.add_argument("--probe-offset", type=int, default=0, help="--follow-window all_day: first probed slot of the day (method/schedule.py)")
    parser.add_argument("--probes", type=int, default=8)
    parser.add_argument("--probe-design", choices=["templates", "endpoints", "covering", "questions"], default="templates",
                        help="endpoints / covering: method/probes.py; questions: the times (schedule.question_slots) and prices "
                             "(probes.question_set) the same for every model and world seed")
    parser.add_argument("--explore-prob", type=float, default=0.1)
    parser.add_argument("--members", nargs="*", default=None, help="member ids to probe (default: all)")
    parser.add_argument("--probe-stream", type=int, default=None,
                        help="independent probe/exploration random stream for parallel runs of one seed (scenario unchanged)")
    parser.add_argument("--realised-from", nargs="*", default=None, metavar="RESULT_JSON",
                        help="closed-loop result files: draw probe prices near their realised floor surcharge paths")
    parser.add_argument("--realised-share", type=float, default=0.5,
                        help="with --realised-from: share of the non-baseline probes drawn from the realised paths")
    parser.add_argument("--realised-planners", nargs="*", default=["floor"])
    parser.add_argument("--realised-shift", type=int, default=2)
    parser.add_argument("--realised-scale-sigma", type=float, default=0.25)
    parser.add_argument("--realised-noise", type=float, default=0.05)
    parser.add_argument("--follow-from", nargs="*", default=None, metavar="RESULT_JSON",
                        help="closed-loop result files of this seed: per listed day, a fresh world is reset at the day's start and "
                             "operated to the end of the day's capacity event; probes are taken every --probe-every slots from "
                             "--follow-lead-hours before the event start to its end (default behaviour unchanged without it)")
    parser.add_argument("--follow-announce", choices=["executed", "explore", "posted"], default="executed",
                        help="with --follow-from: 'executed' announces the day's executed floor surcharge path, shifted left each slot "
                             "(the posted vectors were not logged, so the members see the executed path as the announcement); "
                             "'explore' ignores the path and operates the world as without --follow-from (random exploration, "
                             "--explore-prob), keeping only the probe schedule: the free-run comparison on the same slots")
    parser.add_argument("--follow-lead-hours", type=float, default=2.0)
    # 'posted' (option only): replays, step by step, the whole vector the closed loop posted at that step, read from the
    # planner.log_plans file next to each --follow-from json (<stem>_plans_d<day>_<planner>.npz); exact replay of the
    # coordination the members saw, including announced-but-later-revised prices (the 'executed' path misses those).
    parser.add_argument("--follow-planner", default="floor")
    parser.add_argument("--follow-no-spill", action="store_true",
                        help="with --follow-from: probe only at slots whose horizon ends by the day's midnight (the last "
                             "day of a timeline period: its probes must not hold the next period's realised load)")
    parser.add_argument("--follow-only-spill", action="store_true",
                        help="the questions --follow-no-spill leaves out: they belong to the next period (its first hours are in them)")
    parser.add_argument("--follow-window", choices=list(WINDOWS), default="event",
                        help="with --follow-from: 'event' (default, as before) probes from --follow-lead-hours before the day's "
                             "event to its end and needs an event; 'all_day' operates and probes the whole logged day "
                             "(every --probe-every slots from midnight), with or without an event; 'notice' probes from the "
                             "event's notice (the calendar's notice_hours before its start) to its end, and nothing on a day "
                             "without an event (empty file); 'active' = 'notice' plus every all-day grid slot at which the "
                             "closed loop posted a nonzero surcharge vector (needs --follow-announce posted)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.follow_from:
        follow_main(args)
        return

    config = load_config(args.config)
    u_bar = float(config.section("interface")["surcharge_cap"])
    world = World(config, seed=args.seed)
    stream = args.probe_stream
    rng = np.random.default_rng(10_000 + args.seed if stream is None else [10_000 + args.seed, stream])
    realised = None
    if args.realised_from:
        realised = RealisedSampler.from_results(args.realised_from, config.window, config.horizon, u_bar,
                                                planners=tuple(args.realised_planners), shift=args.realised_shift,
                                                scale_sigma=args.realised_scale_sigma, noise=args.realised_noise)
    buffers: dict[str, ClassBuffer] = {}
    started = time.time()
    for day in args.days:
        t0 = int(day) * 96 + int(round(args.start_hour * 4))
        print(f"seed {args.seed} day {day} (t0={t0})", flush=True)
        episode = collect_episode(
            world, t0, args.steps, args.probe_every, args.probes, rng, u_bar,
            explore_prob=args.explore_prob, members=args.members,
            log=lambda msg: print(msg, flush=True),
            **({"realised": realised, "realised_share": args.realised_share} if realised is not None else {}),
        )
        merge(buffers, episode)
        save(args.out, buffers, {"seed": args.seed, "days": args.days, "probes": args.probes, "length": config.horizon,
                                 **({"year": int(config.raw["community"]["year"])} if config.raw["community"].get("year") else {})})
    counts = {cls: len(b.member) for cls, b in buffers.items()}
    print(f"saved {args.out}: {counts} in {time.time() - started:.0f}s")


WINDOWS = ("event", "all_day", "notice", "active")


def probe_times(window: str, t0: int, n_slots: int, start: int, stop: int, every: int, lead_slots: int,
                posted=None, offset: int = 0) -> tuple[list[int], int]:
    """Probe slots of one day and the slot (exclusive) up to which the day must be operated. ``start, stop``: the
    day's event (stop <= start: none); ``n_slots``: slots the closed loop logged; ``lead_slots``: probe lead before
    the start ('event': --follow-lead-hours; 'notice': the calendar's notice); ``posted``: per logged slot, the posted
    surcharge vector ('active')."""
    end = t0 + n_slots
    has_event = stop > start
    if window == "all_day":
        return list(range(t0 + offset, end, every)), end
    if offset:
        raise SystemExit("--probe-offset needs --follow-window all_day")
    if window == "event" and not has_event:
        raise SystemExit(f"day {t0 // 96}: no capacity event")
    times: set[int] = set()
    last = t0
    if has_event:
        stop = min(stop, end)
        times = set(range(max(t0, start - lead_slots), stop, every))
        last = stop
    if window == "active":
        if posted is None:
            raise SystemExit("--follow-window active needs --follow-announce posted")
        busy = {t0 + i for i in range(0, n_slots, every) if np.any(np.asarray(posted[i]) != 0.0)}
        times |= busy
        last = max([last] + [t + 1 for t in busy])
    return sorted(times), last


def _replayed(res, row: dict, step: int) -> None:
    """The replay is the closed loop's own day: same member load in every slot."""
    if abs(res.load_kw - float(row["_load"][step])) > 1e-6:
        raise SystemExit(f"replay of day {row['day']} slot {step}: load {res.load_kw} kW, the closed loop had {row['_load'][step]}")


def follow_main(args) -> None:
    """--follow-from: probes on the states a closed loop reached (see the option's help). Also writes OUT_trace.npz:
    per operated slot t, the announced surcharge's first entry, the community load and the members' meters, to check the
    replay against the closed loop's own record."""
    import json  # noqa: PLC0415

    from ctraj.method import probes as probe_lib  # noqa: PLC0415
    from ctraj.method.dataset import ClassBuffer  # noqa: PLC0415

    if args.follow_no_spill and args.follow_only_spill:
        raise SystemExit("--follow-no-spill or --follow-only-spill, not both")
    if args.probe_design == "questions" and (int(args.probes) != 8 or args.follow_window != "all_day"):
        raise SystemExit("--probe-design questions has 8 prices and needs --follow-window all_day")
    config = load_config(args.config)
    u_bar = float(config.section("interface")["surcharge_cap"])
    days = {}
    for path in args.follow_from:
        res = json.load(open(path))
        if int(res["seed"]) != int(args.seed):
            raise SystemExit(f"{path}: seed {res['seed']} != --seed {args.seed}")
        for r in res["per_day"]:
            if r["planner"] == args.follow_planner:
                days[int(r["day"])] = r
                if args.follow_announce == "posted":
                    pf = path[:-len(".json")] + f"_plans_d{int(r['day'])}_{args.follow_planner}.npz"
                    with np.load(pf) as z:
                        r["_posted"], r["_load"] = z["plan_surcharge"], z["load_kw"]
    replayed = {}                          # probe day -> the days operated to reach it (its segment up to it)
    for d in args.days:
        seg = days.get(d, {}).get("segment")
        replayed[d] = [d] if seg is None else list(range(int(seg["first"]), d + 1))
        if seg is not None and (args.follow_announce != "posted" or args.follow_window != "all_day"):
            raise SystemExit("a day of a segment is replayed with --follow-announce posted --follow-window all_day")
    missing = [d for d in sorted({x for v in replayed.values() for x in v}) if d not in days]
    if missing:
        raise SystemExit(f"days {missing} not in the --follow-from files")
    rng = np.random.default_rng(10_000 + args.seed if args.probe_stream is None else [10_000 + args.seed, args.probe_stream])
    buffers: dict[str, ClassBuffer] = {}
    trace = {"day": [], "t": [], "u_exec": [], "load_kw": [], "probed": []}
    meters = []
    started = time.time()
    for day in args.days:
        r = days[day]
        world = World(config, seed=args.seed)          # fresh per day, as closed_loop_batch
        start, stop, _ = world.calendar.event(day)
        t0, L, window = day * 96, world.L, config.window
        lead = world.calendar.notice_h if args.follow_window in ("notice", "active") else args.follow_lead_hours
        times, stop = probe_times(args.follow_window, t0, len(r["surcharge_profile"]), start, stop,
                                  int(args.probe_every), int(round(lead * 4)), r.get("_posted"), int(args.probe_offset))
        profile = np.asarray(r["surcharge_profile"], dtype=float)
        asked = [t0 + q for q in question_slots(int(config.raw["community"]["year"]), day)] if args.probe_design == "questions" else times
        probe_at = set(asked)
        if args.follow_no_spill:
            probe_at = {t for t in probe_at if t + L <= t0 + 96}
        if args.follow_only_spill:
            probe_at = {t for t in probe_at if t + L > t0 + 96}
        print(f"seed {args.seed} day {day}: event {start - t0}-{stop - t0}, {len(probe_at)} probe times, "
              f"announce {args.follow_announce}", flush=True)
        run_on = replayed[day]
        segments.warm_start(world, run_on[0], int(r["segment"]["warmup_days"]) if r.get("segment") else 0)
        for d in run_on[:-1]:              # the earlier days of the segment, as the closed loop posted them
            for k in range(96):
                _replayed(world.step(np.asarray(days[d]["_posted"][k], dtype=float)), days[d], k)
        announced = np.zeros(L)
        for step in range(stop - t0):
            obs = world.observe()
            if obs.t in probe_at:
                U = (probe_lib.question_set(int(config.raw["community"]["year"]), day, asked.index(obs.t), window, L, u_bar)
                     if args.probe_design == "questions" else probe_lib.DESIGNS[args.probe_design](rng, args.probes, window, L, u_bar))
                for member_id in world.member_ids:
                    P = np.stack([world.probe(member_id, u) for u in U])
                    buffers.setdefault(world.kinds[member_id], ClassBuffer()).add(
                        member_id, obs.t, world.seed, obs.descriptors[member_id], obs.tou, U, P)
                print(f"  t={obs.t} probed ({time.time() - started:.0f}s)", flush=True)
            if args.follow_announce == "executed":
                announced = np.zeros(L)
                seg = profile[step:step + window]      # a posted vector is nonzero on the window only
                announced[:len(seg)] = seg
            elif args.follow_announce == "posted":
                announced = np.asarray(r["_posted"][step], dtype=float).copy()
            elif rng.random() < args.explore_prob:
                announced = probe_lib.probe_set(rng, 2, window, L, u_bar)[1]
            res = world.step(announced)
            if args.follow_announce == "posted":
                _replayed(res, r, step)
            if args.follow_announce == "explore":
                announced = np.append(announced[1:], 0.0)
            trace["day"].append(day); trace["t"].append(res.t); trace["u_exec"].append(float(res.surcharge))
            trace["load_kw"].append(res.load_kw); trace["probed"].append(res.t in probe_at)
            meters.append([res.meters[m] for m in world.member_ids])
        save(args.out, buffers, {"seed": args.seed, "days": args.days, "probes": args.probes, "length": config.horizon,
                                 **({"year": int(config.raw["community"]["year"])} if config.raw["community"].get("year") else {})})
        np.savez(str(args.out).replace(".npz", "_trace.npz"), **{k: np.asarray(v) for k, v in trace.items()},
                 meters=np.asarray(meters), member_ids=np.asarray(world.member_ids),
                 follow_from=np.asarray([str(p) for p in args.follow_from]), announce=np.asarray(args.follow_announce))
    counts = {cls: len(b.member) for cls, b in buffers.items()}
    print(f"saved {args.out}: {counts} in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
