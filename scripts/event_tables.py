"""Whole-year event tables of the timeline worlds (world setting, no simulation): for each year, every day's event of
the daily world with the season widened to the whole year (start, end, P_ref, rho, cap), as the coordinated worlds
compute them (world.relative_calendar with configs/years/event_rule.yaml and the year's calendar seed).

    python scripts/event_tables.py --years 2016 2017 2018 --out runs/event_tables

Writes <out>/events_<year>.csv and <out>/summary.json. The run months are chosen by timeline.yaml season (default
June-August); outside it the table shows what the rule would give."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ctraj import timeline as tl                       # noqa: E402
from ctraj.config import load_config                   # noqa: E402
from ctraj.pipeline import compose                     # noqa: E402
from ctraj.pipeline import period as pp                # noqa: E402
from ctraj.world.world import (World, curtailment_ratio, reference_kw, season_of)  # noqa: E402


def table(year: int) -> list[dict]:
    t = tl.load()
    over = pp.world_overlay(t, "daily", year)
    over["community"]["event"]["season"] = ["01-01", "12-31"]
    raw = compose.compose(ROOT / t.world_config(year), {"community": over["community"]})
    with tempfile.TemporaryDirectory() as d:
        path = compose.write(raw, Path(d) / "c.yaml", header="event table")
        cfg = load_config(path)
        w = World(cfg, 1)
    event = cfg.raw["community"]["event"]
    seed = int(event["calendar_seed"])
    n = (dt.date(year + 1, 1, 1) - dt.date(year, 1, 1)).days
    rows = []
    for day in range(n):
        start, end, cap = w.calendar.event(day)
        pref = reference_kw(event, start, end, year=year)
        rho = curtailment_ratio(event["rho"], seed, year, day)
        if abs(pref * (1.0 - rho) - cap) > 1e-3:
            raise AssertionError(f"{year} day {day}: cap {cap} != P_ref (1 - rho) {pref * (1 - rho)}")
        rows.append({"day": day, "date": str(dt.date(year, 1, 1) + dt.timedelta(days=day)), "season": season_of(year, day),
                     "start": f"{(start % 96) // 4:02d}:{15 * (start % 4):02d}", "hours": (end - start) / 4,
                     "p_ref_kw": round(pref, 3), "rho": round(rho, 4), "cap_kw": round(cap, 3),
                     "normal_limit_kw": w.s_max})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=[2016, 2017, 2018])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for y in a.years:
        rows = table(y)
        keys = list(rows[0])
        (out / f"events_{y}.csv").write_text("\n".join([",".join(keys)] + [",".join(str(r[k]) for k in keys) for r in rows]) + "\n")
        summary[y] = {}
        for s in ("winter", "spring", "summer", "autumn"):
            c = np.array([r["cap_kw"] for r in rows if r["season"] == s])
            p = np.array([r["p_ref_kw"] for r in rows if r["season"] == s])
            summary[y][s] = {"days": int(len(c)), "cap_min/p50/max": [round(float(c.min()), 1), round(float(np.median(c)), 1), round(float(c.max()), 1)],
                             "p_ref_min/max": [round(float(p.min()), 1), round(float(p.max()), 1)]}
        print(y, json.dumps(summary[y]))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
