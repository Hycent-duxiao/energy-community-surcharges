"""Command line of the timeline main chain (src/ctraj/pipeline/period.py). Job files run with scripts/queue/queue.sh.

    python scripts/timeline.py describe | sources                        # schedule | exogenous-source overlap audit
    python scripts/timeline.py history                                   # prepare the history probes
    python scripts/timeline.py jobs train      --method main --k 0       # v0 (shared by all worlds/variants/reps)
    python scripts/timeline.py finalize model  --method main --k 0       # after training: bind the manifest to the file
    python scripts/timeline.py jobs period     --method main --world daily --rep r1 --k 0
    python scripts/timeline.py finalize cl     --method main --world daily --rep r1 --k 0
    python scripts/timeline.py jobs probes     --method main --world daily --rep r1 --k 0
    python scripts/timeline.py finalize probes --method main --world daily --rep r1 --k 0
    python scripts/timeline.py jobs train      --method main --world daily --rep r1 --k 1   (then finalize model, period 1, ...)
    python scripts/timeline.py report --method main --world daily --rep r1 [--ref-set update__mode=none]
    python scripts/timeline.py jobs eval | finalize eval --method main --rep r1     # evaluation year: every group
    bash scripts/queue/queue.sh runs/timeline/<tag>/jobs/<file>.txt N PY
Common options: --tag (default main), --timeline (default configs/timeline.yaml), --set key__sub=value (timeline override,
e.g. update__mode=none, update__period=two_weeks, replicates__seeds=[1]).
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ctraj import timeline as tl              # noqa: E402
from ctraj.pipeline import period as pp       # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["describe", "sources", "history", "jobs", "finalize", "check", "report"])
    ap.add_argument("stage", nargs="?")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--timeline", default=str(tl.DEFAULT))
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--method", default="main")
    ap.add_argument("--world", default="daily")
    ap.add_argument("--rep", default="r1")
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ref-tag", help="report: the reference line's tag (default: the same tag)")
    ap.add_argument("--ref-set", nargs="*", default=None,
                    help="report: timeline overrides of the reference line (same method/world/rep), e.g. update__mode=none")
    ap.add_argument("--classes", nargs="*", default=None,
                    help="report: scripts/calibrate.py events runs of the world (one per year) for the needs-members days")
    args = ap.parse_args()
    over = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in args.set)}
    t = tl.load(args.timeline, **over)
    line = pp.Line(args.tag, args.method, args.world, args.rep, t)
    if args.cmd == "describe":
        print(t.describe())
        return
    if args.cmd == "history":
        pp.history_jobs(line)
        print("prepared", len(glob.glob(str(line.history_dir() / "*.npz"))), "files ->", line.history_dir())
        return
    if args.cmd == "sources":
        import json  # noqa: PLC0415
        from ctraj.pipeline import sources  # noqa: PLC0415
        print(json.dumps({"summary": sources.summary(t), "files": sources.overlap(t)}, indent=1))
        return
    if args.cmd == "report":
        import json  # noqa: PLC0415
        from ctraj.pipeline import stats as st  # noqa: PLC0415

        def runs(ln):
            return st.load([str(ln.period_dir(p.index) / "cl" / pp.RESULT) for p in ln.timeline.periods()], year=None)
        rows = runs(line)
        cov = st.event_coverage(sorted(f for p in t.periods() for f in glob.glob(str(line.period_dir(p.index) / "cl" / "*_slot_errors.npz"))),
                                line.fixed_margin(t.year("run")), year=None)
        ref = None
        if args.ref_set is not None or args.ref_tag:
            rt = tl.load(args.timeline, **over, **{k: yaml.safe_load(v) for k, v in (x.split("=", 1) for x in (args.ref_set or []))})
            ref = runs(pp.Line(args.ref_tag or args.tag, args.method, args.world, args.rep, rt))
        out = {"all_days": st.monthly(rows, t.periods(), cov, ref)}
        if args.classes:          # pre-specified: the "needs members" days, from world simulations only
            keys = set().union(*(st.event_classes(f, episodes=t.raw.get("episodes") or {}) for f in args.classes))
            out["needs_members_days"] = st.monthly(st.restrict(rows, keys), t.periods(), st.restrict(cov, keys),
                                                   st.restrict(ref, keys))
        print(json.dumps(out, indent=1))
        return
    if args.cmd == "check":
        pp.check_period(line, args.k)
        print(f"period {args.k}: model causal on every day")
        return
    if args.cmd == "jobs":
        jobs = {"train": lambda: [pp.train_job(line, args.k, args.device)], "period": lambda: pp.period_jobs(line, args.k), "probes": lambda: pp.probe_jobs(line, args.k),
                "eval": lambda: pp.eval_jobs(line)}[args.stage]()
        out = line.base / "jobs" / f"{args.stage}_{args.method}_{args.world}_{line.variant}_{args.rep}_k{args.k}.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(jobs) + "\n")
        print(f"{len(jobs)} jobs -> {out}")
        return
    if args.cmd == "finalize":
        k = args.k
        if args.stage == "model":
            pp.finalize_model(line, k)
            print("bound", line.model(k))
            return
        if args.stage == "cl":
            files = pp.results(line.period_dir(k) / "cl")
            pp.finalize_closed_loops(files, line.fixed_margin, line.model_in_force, episodes=line.timeline.raw.get("episodes"))
        elif args.stage == "eval":
            files = []
            for _, _, ln in pp.eval_groups(line):
                for j in pp.eval_periods(ln):
                    got = pp.results(ln.period_dir(j) / "cl")
                    if len(got) != len(ln.timeline.periods()[j].days) * len(ln.seeds):
                        raise SystemExit(f"{ln.period_dir(j)}: {len(got)} results")
                    pp.finalize_closed_loops(got, ln.fixed_margin, ln.model_in_force, episodes=ln.timeline.raw.get("episodes"))
                    files += got
        elif args.stage == "probes":
            files = pp.probe_files(line.period_dir(k) / "probes")
            pp.finalize_probes(files)
        else:
            raise SystemExit(f"finalize {args.stage}?")
        print(f"manifests for {len(files)} files")

if __name__ == "__main__":
    main()
