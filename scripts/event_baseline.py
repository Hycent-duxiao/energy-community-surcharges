"""Event baseline B_d of a year (world setting of the relative cap rule, world.relative_calendar) and the class mix of
the rule for several rho, from a ``scripts/calibrate.py events`` result on the year's drawn-event world
(configs/years/traj_shared_<year>_drawn.yaml).

B_d = mean over the replicate seeds (configs/timeline.yaml replicates.seeds; the events run must hold exactly these)
of the peak of the uncoordinated community load (no surcharge, storage idle) in the day's event window. It reads the
uncoordinated world only (no model, margin or run of any method) and is registered as a world setting: a method
artifact that lists it as a parent is refused by provenance.check_causal.

    python scripts/event_baseline.py table  --events E.json --year 2017 --out configs/years/event_baseline_2017.yaml
    python scripts/event_baseline.py report --events E.json --year 2016 --rho 0.25 0.30 0.35 0.40 [--hottest 12]

The adopted rule: cap = P_ref (1 - rho_e), P_ref a fixed
kW of the history year, rho_e ~ U[lo, hi] per event from (calendar seed, year, day). ``reference`` chooses both on the
history year only and reports any other year with the same constants; ``rule`` writes them as a world setting:

    python scripts/event_baseline.py reference --events E2016.json --year 2016 [--p-ref-q 0.9] [--check E2017.json 2017]
(--check only reports the other year under the constants already chosen on the history year: the choice never reads it.)
    python scripts/event_baseline.py rule --events E2016.json --year 2016 --p-ref-q 0.9 --range LO HI --out configs/years/event_rule.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ctraj import provenance as pv          # noqa: E402
from ctraj import timeline as tl            # noqa: E402

CLASSES = ("storage_alone", "needs_members", "beyond_flexibility")


def load_rows(path: Path, seeds: list[int], year: int | None = None) -> list[dict]:
    blob = json.loads(Path(path).read_text())
    rows = blob["rows"]
    if year is not None and blob.get("year") is not None and int(blob["year"]) != int(year):
        raise ValueError(f"{path} is an events run of {blob['year']}, not {year}")
    if year is not None and blob.get("year") is None and int(year) != 2016:
        raise ValueError(f"{path} records no year: only usable as 2016")
    found = sorted({int(r["seed"]) for r in rows})
    if found != sorted(seeds):
        raise ValueError(f"events run has seeds {found}, the baseline needs exactly the replicate seeds {sorted(seeds)}")
    return rows


def baseline(rows: list[dict]) -> dict[int, float]:
    days = sorted({int(r["day"]) for r in rows})
    return {d: float(np.mean([r["peak_load_kw"] for r in rows if int(r["day"]) == d])) for d in days}


def classify(row: dict, cap: float) -> str:
    return CLASSES[0] if cap >= row["storage_alone_cap_kw"] else CLASSES[1] if cap >= row["achievable_cap_kw"] else CLASSES[2]


def mix(rows: list[dict], b: dict[int, float], rho: float, days=None) -> dict[str, int]:
    out = dict.fromkeys(CLASSES, 0)
    for r in rows:
        if days is None or int(r["day"]) in days:
            out[classify(r, (1.0 - rho) * b[int(r["day"])])] += 1
    return out


def choose_rho(rows, b, grid=np.round(np.arange(0.05, 0.6001, 0.01), 2), limit=0.05) -> float:
    """Largest rho on the grid whose beyond-flexibility share of (day, seed) is <= ``limit`` (history year only)."""
    ok = [r for r in grid if mix(rows, b, r)["beyond_flexibility"] <= limit * len(rows)]
    return float(max(ok))


def hottest(year: int, k: int) -> list[int]:
    from ctraj.config import load_config  # noqa: PLC0415
    from ctraj.world.world import event_days_of, exogenous_traces  # noqa: PLC0415
    cfg = load_config(ROOT / f"configs/years/traj_shared_{year}.yaml")
    t = tl.load()
    ev = {"season": list(t.season_md), "days": "hottest_k", "hottest_k": k}
    return event_days_of(ev, year, exogenous_traces(cfg)[0].outdoor)


# ------------------------------------------------------------------ reference rule
def p_ref(rows: list[dict], q: float, kind: str = "constant", year: int | None = None):
    """History year only. ``constant``: the q-quantile over (season day, replicate) of the uncoordinated daily peak.
    ``profile``: per slot of day h, the q-quantile over (season day, replicate) of the uncoordinated load at h (96
    values); an event's P_ref is its maximum over the event's slots (world.reference_kw)."""
    if kind == "constant":
        return float(np.quantile([r["day_peak_load_kw"] for r in rows], q))
    if kind == "profile":
        return np.quantile(np.array([r["load_profile_kw"] for r in rows], dtype=float), q, axis=0)
    if kind == "seasonal":         # the profile rule per meteorological season of the rows' days (summer = "profile")
        from ctraj.world.world import season_of  # noqa: PLC0415
        if year is None:
            raise ValueError("seasonal P_ref needs the year of the rows")
        out = {}
        for season in ("winter", "spring", "summer", "autumn"):
            part = [r for r in rows if season_of(year, int(r["day"])) == season]
            if part:
                out[season] = p_ref(part, q, "profile")
        return out
    raise ValueError(kind)


def event_of(ref) -> dict:
    """The community.event entries of a P_ref: constant, summer profile, or seasonal ({season: profile})."""
    if isinstance(ref, dict):
        return {"p_ref_profile_kw": list(ref["summer"]),
                "p_ref_seasonal_kw": {k: list(v) for k, v in ref.items() if k != "summer"}}
    return {"p_ref_kw": float(ref)} if np.ndim(ref) == 0 else {"p_ref_profile_kw": list(ref)}


def window_ref(ref, rows, year: int | None = None) -> dict[int, float]:
    """{day: P_ref} for the event windows of ``rows`` (the same window for every seed of a day). With ``year`` the
    seasonal rule applies (world.reference_kw: summer profile in June-August, the season's own profile otherwise)."""
    from ctraj.world.world import reference_kw  # noqa: PLC0415
    event = event_of(ref)
    out = {}
    for r in rows:
        start = int(r["day"]) * 96 + int(round(r["start_h"] * 4))
        out[int(r["day"])] = reference_kw(event, start, start + int(round(r["hours"] * 4)), year=year)
    return out


def calendar_seed(year: int) -> int:
    from ctraj.config import load_config  # noqa: PLC0415
    return int(load_config(ROOT / f"configs/years/traj_shared_{year}.yaml").raw["community"]["event"]["calendar_seed"])


def ref_caps(year: int, days, pref: dict, rho_spec) -> dict[int, float]:
    from ctraj.world.world import curtailment_ratio  # noqa: PLC0415
    seed = calendar_seed(year)
    return {int(d): pref[int(d)] * (1.0 - curtailment_ratio(rho_spec, seed, year, int(d))) for d in days}


def ref_mix(rows, caps, days=None) -> dict:
    out = dict.fromkeys(CLASSES, 0) | {"not_binding": 0, "n": 0}
    for r in rows:
        if days is None or int(r["day"]) in days:
            cap = caps[int(r["day"])]
            out[classify(r, cap)] += 1
            out["not_binding"] += int(cap >= r["peak_load_kw"])     # the cap is above the event-window peak
            out["n"] += 1
    return out


def choose_range(rows, year, pref, step=0.05, limit=0.05, min_width=0.1):
    """Uniform range [lo, hi] on a ``step`` grid (width >= ``min_width``): beyond-flexibility share <= ``limit``, then the
    largest needs-members share, then the fewest non-binding, then the widest range. History year only."""
    days = sorted({int(r["day"]) for r in rows})
    grid = np.round(np.arange(0.0, 0.7001, step), 3)
    best, table = None, []
    for lo in grid:
        for hi in grid:
            if hi - lo < min_width - 1e-9:
                continue
            m = ref_mix(rows, ref_caps(year, days, pref, {"draw": "uniform", "range": [float(lo), float(hi)]}))
            table.append(((float(lo), float(hi)), m))
            if m["beyond_flexibility"] > limit * m["n"]:
                continue
            key = (m["needs_members"], -m["not_binding"], hi - lo)
            if best is None or key > best[0]:
                best = (key, (float(lo), float(hi)), m)
    return best, table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "report", "reference", "rule"])
    ap.add_argument("--p-ref-q", type=float, nargs="*", default=[0.5, 0.75, 0.9, 1.0])
    ap.add_argument("--p-ref-kind", choices=["constant", "profile", "seasonal"], default="constant")
    ap.add_argument("--range", type=float, nargs=2)
    ap.add_argument("--check", nargs=2, metavar=("EVENTS", "YEAR"))
    ap.add_argument("--events", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--out")
    ap.add_argument("--rho", type=float, nargs="*", default=[0.25, 0.30, 0.35, 0.40])
    ap.add_argument("--hottest", type=int, default=12)
    args = ap.parse_args()
    seeds = tl.load().replicates
    rows = load_rows(Path(args.events), seeds, args.year)
    b = baseline(rows)
    if args.cmd in ("reference", "rule"):
        if args.year != tl.load().year("history"):
            raise SystemExit("P_ref and the rho range are chosen on the history year only")
        days = sorted({int(r["day"]) for r in rows})
        if args.cmd == "rule":
            if args.range is None or len(args.p_ref_q) != 1 or not any(a.startswith("--p-ref-q") for a in sys.argv):
                raise SystemExit("rule needs one explicit --p-ref-q and --range LO HI")
            ref = p_ref(rows, args.p_ref_q[0], args.p_ref_kind, args.year)
            lo, hi = args.range
            out = Path(args.out)

            def vec(v):
                return "[" + ", ".join(f"{x:.3f}" for x in v) + "]"
            if args.p_ref_kind == "constant":
                line = f"p_ref_kw: {round(float(ref), 3)}"
            elif args.p_ref_kind == "profile":
                line = "p_ref_profile_kw: " + vec(ref)
            else:
                if set(ref) != {"winter", "spring", "summer", "autumn"}:
                    raise SystemExit(f"seasonal P_ref needs history days of all four seasons, have {sorted(ref)}")
                line = ("# summer (June-August) profile; the other seasons' events use their own (world.reference_kw)\n"
                        "p_ref_profile_kw: " + vec(ref["summer"]) + "\np_ref_seasonal_kw:\n"
                        + "\n".join(f"  {k}: {vec(ref[k])}" for k in ("winter", "spring", "autumn")))
            out.write_text(f"# Cap rule constants (world setting), chosen on {args.year} only by scripts/event_baseline.py from "
                           f"{args.events}:\n# P_ref ({args.p_ref_kind}) = the {args.p_ref_q[0]} quantile of the uncoordinated "
                           f"{'daily peak' if args.p_ref_kind == 'constant' else 'load by slot of day'} over ({'meteorological season' if args.p_ref_kind == 'seasonal' else 'season'} day, "
                           f"replicate seeds {seeds}); rho_e ~ U[lo, hi] per event.\n"
                           f"cap_rule: reference\n{line}\nrho: {{draw: uniform, range: [{lo}, {hi}]}}\n")
            pv.write(pv.Manifest("world_setting", str(out), [(args.year, d, s, 1) for d in days for s in seeds],
                                 note="uncoordinated history world only; never a parent of a method artifact"))
            pref = ref
            print("wrote", out, args.p_ref_kind, "range", lo, hi)
            return
        hot = set(hottest(args.year, args.hottest))
        if args.check:
            check_year = int(args.check[1])
            check_rows = load_rows(Path(args.check[0]), seeds, check_year)
            check_days = sorted({int(r["day"]) for r in check_rows})
            check_hot = set(hottest(check_year, args.hottest))
        report = {"year": args.year, "n": len(rows), "by_p_ref": {}}
        for q in args.p_ref_q:
            ref = p_ref(rows, q, args.p_ref_kind, args.year)
            pref = window_ref(ref, rows, args.year if args.p_ref_kind == "seasonal" else None)
            (key, rng, m), _ = choose_range(rows, args.year, pref)
            spec = {"draw": "uniform", "range": list(rng)}
            entry = {"kind": args.p_ref_kind, "p_ref_kw": (round(float(ref), 2) if args.p_ref_kind == "constant" else
                                                           {k: [round(float(np.min(v)), 1), round(float(np.max(v)), 1)] for k, v in ref.items()}
                                                           if isinstance(ref, dict) else
                                                           [round(float(np.min(ref)), 1), round(float(np.max(ref)), 1)]),
                     "chosen_range": rng, "all": m,
                     f"hottest{args.hottest}": ref_mix(rows, ref_caps(args.year, days, pref, spec), hot)}
            for lo, hi in ((0.1, 0.3), (0.15, 0.35), (0.2, 0.4), (0.25, 0.35)):
                entry[f"range_{lo}_{hi}"] = ref_mix(rows, ref_caps(args.year, days, pref, {"draw": "uniform", "range": [lo, hi]}))
            if args.check:
                cpref = window_ref(ref, check_rows, check_year if args.p_ref_kind == "seasonal" else None)
                cc = ref_caps(check_year, check_days, cpref, spec)
                entry[f"check_{check_year}"] = {"all": ref_mix(check_rows, cc), f"hottest{args.hottest}": ref_mix(check_rows, cc, check_hot)}
            report["by_p_ref"][str(q)] = entry
        print(json.dumps(report, indent=1))
        return
    if args.cmd == "table":
        out = Path(args.out)
        lines = [f"# Event baseline B_d (kW) of {args.year}: peak of the uncoordinated community load in the day's event window,",
                 f"# mean over replicate seeds {seeds}; scripts/event_baseline.py from {args.events}. World setting (not training data).",
                 "# Cap on an event day = (1 - community.event.rho) x B_d (world.relative_calendar)."]
        out.write_text("\n".join(lines + [f"{d}: {round(v, 3)}" for d, v in b.items()]) + "\n")
        pv.write(pv.Manifest("world_setting", str(out), [(args.year, d, s, 1) for d in b for s in seeds],
                             note="uncoordinated world only; never a parent of a method artifact"))
        print("wrote", out, len(b), "days")
        return
    hot = set(hottest(args.year, args.hottest))
    report = {"year": args.year, "seeds": seeds, "n": len(rows), "hottest_days": sorted(hot),
              "by_rho": {str(r): {"all": mix(rows, b, r), f"hottest{args.hottest}": mix(rows, b, r, hot)} for r in args.rho}}
    if args.year == tl.load().year("history"):
        report["chosen_rho_beyond_le_5pct"] = choose_rho(rows, b)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
