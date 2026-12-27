"""The comparison of the two methods (rules, sections 5 and 6), fixed before the evaluation year is opened.

    python scripts/compare_eval.py --tag year2017 --reps r1 r2 r3 --out runs/timeline/year2017/report        # the eval year
    python scripts/compare_eval.py --arms arms.json --out DIR                                                 # any other set of runs

violation   kWh above the limit in force (daily limit or 360 kW), summed over the evaluated days
cost        social cost incl. end-of-segment settlement, less the violation penalty
main result violation averaged over the margins (first version of the first group); "better" = lower with a 95 % interval
            below 0 AND the average cost not higher (point estimate <= 0). The table of differences (trainings x segments, margins averaged) is
            resampled in both directions: trainings and whole segments drawn with replacement (10 000 draws, seed 0), both
            methods together. A segment runs on without a restart, so it is the smallest independent piece.
The whole year decides; its four seasons are listed without a test. Every margin and every training is listed beside the average. The same-cost reading of the curves is for the figure only."""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ctraj import segments  # noqa: E402
from ctraj.world.world import SEASON_OF_MONTH  # noqa: E402

A, B = "main", "free"
DRAWS = 10_000


def arm(files: list[str]) -> dict:
    """{segment: totals} of the per-day result files of one (method, version, margin, seed)."""
    out: dict[tuple, dict] = {}
    for f in files:
        res = json.loads(Path(f).read_text())
        row, = res["per_day"]
        year = int(Path(f).name.split("_d")[1][:4])
        s = out.setdefault(segments.block_of(year, row["day"]), {"days": [], "seed": int(res["seed"]), "year": year, "violation": 0.0, "cost": 0.0,
                                                                "surcharge": 0.0, "worst_kw": 0.0, "worst_event_kwh": 0.0, "unserved": 0.0, "ev_short": 0.0, "storage_failed": 0})
        s["days"].append(row["day"])
        s["violation"] += row["violation_kwh"]
        s["cost"] += row["social_cost_settled"] - row["social_violation"]
        s["surcharge"] += row["member_surcharge_paid"] - row["member_surcharge_received"]
        s["worst_kw"] = max(s["worst_kw"], row["max_violation_kw"])
        s["worst_event_kwh"] = max(s["worst_event_kwh"], row["violation_event_kwh"])
        s["unserved"] += row.get("member_unserved_kwh", 0.0)
        s["ev_short"] += row.get("settle_ev_infeasible_kwh", 0.0)
        s["storage_failed"] += row.get("storage_failed_plans", 0)
    for s in out.values():
        days = sorted(s["days"])
        if days != list(range(days[0], days[-1] + 1)):
            raise SystemExit(f"{s['year']} days {days}: days missing in between")
    return out


def compare(arms: list[dict], draws: int = DRAWS) -> dict:
    """``arms``: {method, version, margin_kw, seed, data: arm()}. The first version listed is the main result's."""
    data = {(x["method"], x["version"], x["margin_kw"], x["seed"]): x["data"] for x in arms}
    main = arms[0]["version"]
    margins, seeds = sorted({k[2] for k in data if k[1] == main}), sorted({k[3] for k in data})
    blocks = sorted(next(iter(data.values())))
    groups = sorted({k[1:3] for k in data})
    if set(data) != {(m, v, kw, s) for m in (A, B) for v, kw in groups for s in seeds} or any(sorted(d) != blocks for d in data.values()):
        raise SystemExit("the runs of the two methods, margins and trainings do not cover the same segments")
    if any(data[k][b]["days"] and sorted(data[k][b]["days"]) != sorted(data[next(iter(data))][b]["days"]) for k in data for b in blocks):
        raise SystemExit("different days in a segment")
    get = lambda m, v, kw, what: np.array([[data[m, v, kw, s][b][what] for b in blocks] for s in seeds])      # noqa: E731  (seeds, segments)
    rng = np.random.default_rng(0)
    pick, runs = rng.integers(0, len(blocks), size=(draws, len(blocks))), rng.integers(0, len(seeds), size=(draws, len(seeds)))

    def versus(cells: list[tuple]) -> dict:
        """Season totals averaged over ``cells`` (version, margin) and trainings, and main - free with its interval."""
        out = {}
        for what in ("violation", "cost", "surcharge"):
            a, b = (np.mean([get(m, *c, what) for c in cells], axis=0) for m in (A, B))        # (seeds, segments)
            d = (a - b).mean(0)
            boot = (a - b)[runs[:, :, None], pick[:, None, :]].mean(1).sum(1)
            out[what] = {A: float(a.sum(1).mean()), B: float(b.sum(1).mean()), "diff": float(d.sum()), "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
                         "by_training": {str(s): float(x) for s, x in zip(seeds, (a - b).sum(1))}, "segments_lower": int((d < 0).sum())}
        for what in ("worst_kw", "worst_event_kwh"):
            out[what] = {m: float(max(get(m, *c, what).max() for c in cells)) for m in (A, B)}
        for what in ("unserved", "ev_short", "storage_failed"):
            out[what] = {m: float(sum(get(m, *c, what).sum() for c in cells)) for m in (A, B)}
        return out

    top = versus([(main, kw) for kw in margins])
    v, c = top["violation"], top["cost"]
    verdict = ("better" if v["ci95"][1] < 0 and c["diff"] <= 0 else "lower violation, not certain" if v["diff"] < 0 and c["diff"] <= 0 else
               "a trade-off: lower violation at a higher cost" if v["diff"] < 0 else "not better")
    season = np.array([SEASON_OF_MONTH[b[1]] for b in blocks])
    seasons = {}                                        # described only: the verdict is the whole year's
    for name in ("winter", "spring", "summer", "autumn"):
        if (season == name).any():
            seasons[name] = {"segments": int((season == name).sum())} | {
                what: {m: float(np.mean([get(m, main, kw, what)[:, season == name].sum(1).mean() for kw in margins])) for m in (A, B)}
                for what in ("violation", "cost", "surcharge")}
    return {"segments": [list(b) for b in blocks], "days": sum(len(data[next(iter(data))][b]["days"]) for b in blocks), "trainings": seeds, "margins_kw": margins,
            "main_version": main, "verdict": verdict, "average": top, "cells": {f"v{g[0]} {g[1]:g} kW": versus([g]) for g in groups}, "by_season": seasons,
            "by_segment": {w: {m: np.mean([get(m, main, kw, w) for kw in margins], axis=(0, 1)).tolist() for m in (A, B)} for w in ("violation", "cost")}}


def text(r: dict) -> str:
    row = lambda n, x: (f"| {n} | {x['violation'][A]:.1f} | {x['violation'][B]:.1f} | {x['violation']['diff']:+.1f} [{x['violation']['ci95'][0]:+.1f}, "      # noqa: E731
                        f"{x['violation']['ci95'][1]:+.1f}] | {x['cost'][A]:.1f} | {x['cost'][B]:.1f} | {x['cost']['diff']:+.1f} [{x['cost']['ci95'][0]:+.1f}, "
                        f"{x['cost']['ci95'][1]:+.1f}] | {x['surcharge'][A]:.0f} | {x['surcharge'][B]:.0f} | {x['worst_kw'][A]:.1f} / {x['worst_kw'][B]:.1f} | "
                        f"{x['worst_event_kwh'][A]:.1f} / {x['worst_event_kwh'][B]:.1f} |")
    top = r["average"]
    lines = [f"{r['days']} days, {len(r['segments'])} segments, trainings {r['trainings']}, main version v{r['main_version']}, margins {r['margins_kw']} kW", "",
             f"**{r['verdict']}**", "",
             "| | violation main kWh | free | main - free [95 %] | cost main $ | free | main - free [95 %] | net surcharge main $ | free | worst kW | worst event kWh |",
             "|" + "---|" * 11, row("average of the margins", top), *[row(n, x) for n, x in r["cells"].items()], "",
             "main - free by training: " + "; ".join(f"{s}: {top['violation']['by_training'][s]:+.1f} kWh, {top['cost']['by_training'][s]:+.1f} $" for s in top["violation"]["by_training"]),
             f"undelivered EV energy {top['ev_short'][A]:.2f} / {top['ev_short'][B]:.2f} kWh, unserved load {top['unserved'][A]:.2f} / {top['unserved'][B]:.2f} kWh, "
             f"plans with a failed storage solve {top['storage_failed'][A]:.0f} / {top['storage_failed'][B]:.0f}"]
    lines += ["", "By season (described, no test; average of the margins and trainings):", "",
              "| season | segments | violation main kWh | free | main - free | cost main $ | free | main - free |", "|" + "---|" * 8]
    lines += [f"| {n} | {x['segments']} | {x['violation'][A]:.1f} | {x['violation'][B]:.1f} | {x['violation'][A] - x['violation'][B]:+.1f} | "
              f"{x['cost'][A]:.1f} | {x['cost'][B]:.1f} | {x['cost'][A] - x['cost'][B]:+.1f} |" for n, x in r["by_season"].items()]
    return "\n".join(lines) + "\n"


def figure(r: dict, path: Path) -> None:
    try:
        import matplotlib  # noqa: PLC0415
    except ImportError:
        print("no matplotlib here: draw the figure elsewhere with --figure-from comparison.json")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for m, label, style in ((A, "structured", "o-"), (B, "unstructured", "s--")):
        pts = [(kw, r["cells"][f"v{r['main_version']} {kw:g} kW"]) for kw in r["margins_kw"]]
        ax.plot([x["cost"][m] for _, x in pts], [x["violation"][m] for _, x in pts], style, label=label)
        for kw, x in pts:
            ax.annotate(f"{kw:g} kW", (x["cost"][m], x["violation"][m]), textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.set_xlabel("Social cost without the violation penalty ($)")
    ax.set_ylabel("Limit violation (kWh)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def from_timeline(tag: str, reps: list[str], timeline: str | None) -> list[dict]:
    from ctraj import timeline as tl  # noqa: PLC0415
    from ctraj.pipeline import period as pp  # noqa: PLC0415
    t, out = tl.load(*([timeline] if timeline else [])), []
    for m in (A, B):
        for rep in reps:
            for v, kw, ln in pp.eval_groups(pp.Line(tag, m, "daily", rep, t)):
                files = [f for k in pp.eval_periods(ln) for f in pp.results(ln.period_dir(k) / "cl")]
                for f in files:
                    pp.pv.check_bound(pp.pv.path_for(f))
                out.append({"method": m, "version": v, "margin_kw": kw, "seed": ln.seeds[0], "files": files})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--reps", nargs="+", default=["r1"])
    ap.add_argument("--timeline", default=None)
    ap.add_argument("--arms", help="json list of {method, version, margin_kw, seed, files: [...] or a glob}")
    ap.add_argument("--figure-from", help="comparison.json of an earlier run: draw its figure only")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.figure_from:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        figure(json.loads(Path(a.figure_from).read_text()), Path(a.out) / "tradeoff.png")
        return
    if a.arms:
        arms = json.loads(Path(a.arms).read_text())
        for x in arms:
            x["files"] = x["files"] if isinstance(x["files"], list) else [f for f in glob.glob(x["files"]) if ".manifest" not in f]
    else:
        arms = from_timeline(a.tag, a.reps, a.timeline)
    r = compare([{**x, "data": arm(sorted(x["files"]))} for x in arms])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(r, indent=1))
    (out / "comparison.md").write_text(text(r))
    print(text(r))
    figure(r, out / "tradeoff.png")


if __name__ == "__main__":
    main()
