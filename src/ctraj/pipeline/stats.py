"""Statistics of the experiments, cluster bootstrap and paired comparisons.

* Rows are keyed (seed, year, day); closed-loop files of the old layout (no year) take ``year``.
* Differences are paired on the common keys. The days of a segment run on from one another (ctraj.segments), so the
  independent unit is the segment: the MAIN 90 % interval is mean +- t(G - 1) x the cluster-robust standard error over
  the G segments (every seed and day of a segment together; 48 a year, 12 a season, too few for a percentile bootstrap).
  Reported beside it, never instead of it: ``block``, a moving-block bootstrap of the daily differences (blocks of 7
  consecutive days, within a year, seeds together, 4000 draws, rng seed 0). ``day``: the day-cluster bootstrap used
  while every day was a run of its own.
* Equivalence (TOST at the 5 % level each side): the 90 % interval lies inside [-delta, +delta] (default 0.5 kWh/day).
* Event-slot coverage: committed slots in event windows, covered = post-feedback error <= the margin the run used.
* ``monthly``: per period of the timeline, violation energy, event-slot coverage, and the paired gain against a
  reference line (e.g. the "no update" line): ref - arm, so a positive gain = the arm is lower (better).
* Pre-specified reporting: every result is given on all evaluation days AND separately on the
  "needs members" days (``event_classes``): the (seed, year, day) whose event cap lies between what storage alone
  holds and what the members hold at the full surcharge. The class comes only from the two world simulations of
  scripts/calibrate.py events (uncoordinated; full surcharge on the event window) with the world's own cap: no
  method's result enters it.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from .. import segments

NB = 4000
LEVEL = 0.90
DELTA_KWH = 0.5
KEYS = ("violation_kwh", "violation_event_kwh", "violation_nonevent_kwh", "social_cost", "member_surcharge_paid")


def year_of(path: str | Path, default: int | None) -> int | None:
    """Year of a timeline file name (s<seed>_d<year>_<doy>...), else ``default``."""
    import re  # noqa: PLC0415
    m = re.match(r"^s\d+_d(20\d\d)_\d{3}(?:[._]|$)", Path(path).name)
    return int(m.group(1)) if m else default


def load(patterns: str | Iterable[str], year: int | None = 2016, exclude: Iterable[int] = (),
         planners: tuple = ("floor", "none")) -> dict[tuple, dict]:
    """{(seed, year, day): per-day row} of closed-loop result files; ``exclude`` = days (doy) left out."""
    if isinstance(patterns, str):
        patterns = [patterns]
    out, skip = {}, set(int(d) for d in exclude)
    for p in patterns:
        for f in sorted(glob.glob(p)):
            if f.endswith(".manifest.json"):
                continue
            j = json.loads(Path(f).read_text())
            y = year_of(f, year)
            for r in j["per_day"]:
                if r["planner"] in planners and int(r["day"]) not in skip:
                    key = (int(j["seed"]), y, int(r["day"]))
                    if key in out:      # two planners, or two files, for one day: never keep whichever came last
                        raise ValueError(f"{f}: second row for {key} ({out[key]['planner']}, {r['planner']}): "
                                         f"pass planners= one of them")
                    out[key] = r
    return out


def _day(key: tuple) -> tuple:
    return key[1:] if len(key) == 3 else (key[1],)


def segment_ci(diff_by_key: Mapping[tuple, float], level: float = LEVEL):
    """Mean and the main interval of ``{(seed, year, day): d}``: segments as clusters, t with G - 1 degrees of freedom."""
    from scipy.stats import t as student  # noqa: PLC0415
    groups = segments.clusters(sorted(diff_by_key))
    mean, n, G = float(np.mean(list(diff_by_key.values()))), len(diff_by_key), len(groups)
    if G < 2:
        return mean, np.array([-np.inf, np.inf])
    e = np.array([sum(diff_by_key[k] - mean for k in ks) for ks in groups.values()])
    se = float(np.sqrt(G / (G - 1) * np.sum(e ** 2)) / n)
    half = float(student.ppf(1 - (1 - level) / 2, G - 1)) * se
    return mean, np.array([mean - half, mean + half])


def block_ci(diff_by_key: Mapping[tuple, float], level: float = LEVEL, nb: int = NB, seed: int = 0, length: int = 7):
    """Mean and the moving-block bootstrap interval of the daily differences (blocks of ``length`` consecutive days)."""
    days = sorted({_day(k) for k in diff_by_key})
    sums = {d: sum(v for k, v in diff_by_key.items() if _day(k) == d) for d in days}
    cnts = {d: sum(1 for k in diff_by_key if _day(k) == d) for d in days}
    blocks = [days[i:i + length] for i in range(len(days) - length + 1)
              if days[i][0] == days[i + length - 1][0] and days[i + length - 1][-1] - days[i][-1] == length - 1]     # calendar-consecutive
    if len(blocks) < 2 * length:            # too few to resample
        return float(np.mean(list(diff_by_key.values()))), np.array([-np.inf, np.inf])
    a, b = (np.array([sum(x[d] for d in part) for part in blocks], dtype=float) for x in (sums, cnts))
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(blocks), size=(nb, max(-(-len(days) // length), 1)))
    boot = a[idx].sum(1) / b[idx].sum(1)
    q = (1 - level) / 2
    return float(np.mean(list(diff_by_key.values()))), np.percentile(boot, [100 * q, 100 * (1 - q)])


def cluster_ci(diff_by_key: Mapping[tuple, float], level: float = LEVEL, nb: int = NB, seed: int = 0):
    """Mean and the day-cluster bootstrap interval of ``{key: d}`` (key (seed, day) or (seed, year, day))."""
    days = sorted({_day(k) for k in diff_by_key})
    by_day = {d: [v for k, v in diff_by_key.items() if _day(k) == d] for d in days}
    sums = np.array([np.sum(by_day[d]) for d in days])
    cnts = np.array([len(by_day[d]) for d in days])
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(days), size=(nb, len(days)))
    boot = sums[idx].sum(1) / cnts[idx].sum(1)
    a = (1 - level) / 2
    return float(np.mean(list(diff_by_key.values()))), np.percentile(boot, [100 * a, 100 * (1 - a)])


def pair(a: Mapping, b: Mapping, keys: Iterable[str] = KEYS, seeds=None) -> dict[str, dict]:
    """a - b on the common keys: {column: {a, b, diff, lo, hi, n, days}}. The rows' ``segment`` field (written by continuous
    runs) decides the unit: segments, or calendar days for runs restarted every day; the two cannot be mixed."""
    common = sorted(set(a) & set(b))
    if seeds:
        common = [k for k in common if k[0] in seeds]
    continuous = {"segment" in x[k] for k in common for x in (a, b)}
    if len(continuous) > 1:
        raise ValueError("some of the paired runs ran on over midnight and some were restarted every day")
    by_segment = continuous == {True}
    res = {}
    for c in keys:
        d = {k: a[k][c] - b[k][c] for k in common}
        m, (lo, hi) = segment_ci(d) if by_segment else cluster_ci(d)
        b_lo, b_hi = block_ci(d)[1] if by_segment else (lo, hi)
        res[c] = {"a": float(np.mean([a[k][c] for k in common])), "b": float(np.mean([b[k][c] for k in common])),
                  "diff": m, "lo": float(lo), "hi": float(hi), "lo_block": float(b_lo), "hi_block": float(b_hi),
                  "units": len(segments.clusters(common)) if by_segment else len({_day(k) for k in common}), "n": len(common), "days": len({_day(k) for k in common})}
    return res


def equivalent(entry: Mapping, delta: float = DELTA_KWH) -> bool:
    return -delta < entry["lo"] and entry["hi"] < delta


def event_coverage(slot_files: Iterable[str | Path], margin_kw: float, year: int | None = 2016,
                   exclude: Iterable[int] = ()) -> dict[tuple, tuple[int, int]]:
    """{(seed, year, day): (covered, n)} over committed event slots; ``margin_kw``: the constant margin of these runs."""
    out, skip = {}, set(int(d) for d in exclude)
    for f in slot_files:
        with np.load(f, allow_pickle=False) as z:
            s = int(z["meta_seed"]) if "meta_seed" in z.files else None
            y = year_of(f, year)
            err, ev, day, planner = z["err_kw"], z["event"].astype(bool), z["day"], z["planner"]
        for d in np.unique(day):
            k = (day == d) & ev & (planner == "floor")
            if int(d) in skip or not k.sum():
                continue
            out[(s, y, int(d))] = (int((err[k] <= margin_kw).sum()), int(k.sum()))
    return out


def coverage_rate(cov: Mapping[tuple, tuple[int, int]]) -> tuple[float, int]:
    n = sum(v[1] for v in cov.values())
    return (sum(v[0] for v in cov.values()) / n if n else float("nan")), n


def _whole_segments(rows: Mapping[tuple, dict], keys: Iterable[tuple]) -> bool:
    """Every segment touched by ``keys`` is there with all its days (always true for runs restarted every day)."""
    have = set(keys)
    return all((k[0], k[1], d) in have for k in have if "segment" in rows[k]
               for d in range(rows[k]["segment"]["first"], rows[k]["segment"]["last"] + 1))


def monthly(rows: Mapping[tuple, dict], periods, cov: Mapping | None = None, ref: Mapping | None = None) -> list[dict]:
    """One entry per timeline period (``periods``: timeline.Period list): days, violation per day (all / event), event-
    slot coverage, and with ``ref`` the paired gains ref - arm of violation and social cost with their intervals (``pair``)."""
    out = []
    for p in periods:
        days = {(d.year, d.doy) for d in p.days}
        keys = [k for k in rows if (k[1], k[2]) in days]
        e = {"period": p.index, "first": str(p.first), "last": str(p.last), "n": len(keys)}
        if keys:
            e["violation_kwh"] = float(np.mean([rows[k]["violation_kwh"] for k in keys]))
            e["violation_event_kwh"] = float(np.mean([rows[k]["violation_event_kwh"] for k in keys]))
            e["social_cost"] = float(np.mean([rows[k]["social_cost"] for k in keys]))
            if all("social_cost_settled" in rows[k] for k in keys) and _whole_segments(rows, keys):
                # end-of-run settlement (both reported); it is booked on a segment's last day, so it means nothing on a
                # choice of days
                e["social_cost_settled"] = float(np.mean([rows[k]["social_cost_settled"] for k in keys]))
                e["settle_total"] = float(np.mean([rows[k]["settle_total"] for k in keys]))
        if cov is not None:
            e["coverage"], e["coverage_slots"] = coverage_rate({k: v for k, v in cov.items() if (k[1], k[2]) in days})
        if ref is not None and keys:
            sub_a = {k: rows[k] for k in keys}
            cols = ("violation_kwh", "social_cost") + (("social_cost_settled",) if "social_cost_settled" in e else ())
            r = pair({k: ref[k] for k in keys if k in ref}, sub_a, cols)
            e["gain"] = {c: {x: v[x] for x in ("diff", "lo", "hi", "lo_block", "hi_block", "units", "n")} for c, v in r.items()}
        out.append(e)
    return out


def event_classes(path: str | Path, cls: str = "needs_members", episodes: Mapping | None = None) -> set[tuple]:
    """(seed, year, day) of class ``cls`` in an events run classed with a timeline world's caps (scripts/cap_table.py
    --classes; a run of scripts/calibrate.py alone holds the classes of its own drawn caps and is refused). ``episodes``:
    the timeline's setting; a run restarted every day does not describe days that run on."""
    blob = json.loads(Path(path).read_text())
    if "reclassed" not in blob:
        raise ValueError(f"{path}: classes of the run's own drawn caps, not of the world: scripts/cap_table.py --classes first")
    if episodes is not None and (blob.get("episodes") or {"mode": "daily"})["mode"] != episodes.get("mode", "daily"):
        raise ValueError(f"{path}: simulated {blob.get('episodes')}, the timeline runs {episodes}")
    year = blob.get("year")
    if year is None:
        raise ValueError(f"{path}: events run without a year : rerun it on the year world")
    return {(int(r["seed"]), int(year), int(r["day"])) for r in blob["rows"] if r["class"] == cls}


def restrict(rows: Mapping[tuple, object] | None, keys: set[tuple]):
    return None if rows is None else {k: v for k, v in rows.items() if k in keys}


# ------------------------------------------------------------------ mechanism endpoints ( v3)
NEED_MIN_KWH = 5.0


def uncoordinated_profiles(events_path: str | Path) -> dict[tuple[int, int, int], np.ndarray]:
    """{(seed, year, day): uncoordinated load of the day's 96 slots} from a ``calibrate.py events`` run (world only)."""
    blob = json.loads(Path(events_path).read_text())
    if blob.get("year") is None:
        raise ValueError(f"{events_path}: no year")
    y = int(blob["year"])
    return {(int(r["seed"]), y, int(r["day"])): np.asarray(r["load_profile_kw"], dtype=float) for r in blob["rows"]}


def mechanism(slot_files: Iterable[str | Path], profiles: Mapping[tuple[int, int], np.ndarray],
              year: int | None = None, dt: float = 0.25) -> dict[tuple, dict]:
    """Per (seed, year, day) of the closed loops (sidecars with the response audit): the criteria's M1 and M2.

    M1: posted slots (executed surcharge > 0, event or not); per slot the true reduction r = true u=0 - realised and
    the predicted one r_hat = predicted u=0 - predicted at the posted vector; e = sum |r - r_hat| dt / N (no
    cancellation between slots), N = sum over the day of max(uncoordinated - true cap, 0) dt (the same for every arm),
    None when N < NEED_MIN_KWH (every arm alike). A day without a posted slot has e = 0: the number of posted slots
    and R_hat are reported beside it. ``e_signed`` = (R - R_hat) / N. M2: mean of (realised -
    corrected prediction) over the event slots."""
    out = {}
    for f in slot_files:
        with np.load(f, allow_pickle=False) as z:
            if "true_u0_kw" not in z.files:
                raise ValueError(f"{f}: no response audit (evaluation.response_audit)")
            s = int(z["meta_seed"])
            y = year_of(f, year)
            keep = z["planner"] == "floor"
            cols = {k: z[k][keep] for k in ("day", "t", "u0", "load_kw", "pred_kw", "pred_raw_kw", "err_kw", "event",
                                            "cap_kw", "true_u0_kw", "pred_u0_raw_kw")}
        for d in np.unique(cols["day"]):
            k = cols["day"] == d
            t = cols["t"][k] - int(d) * 96
            if len(t) != 96 or not np.array_equal(np.sort(t), np.arange(96)):
                raise ValueError(f"{f}: day {d} has {len(t)} committed slots, not the 96 of the day")
            order = np.argsort(t)
            c = {name: v[k][order] for name, v in cols.items()}
            prof = profiles.get((s, y, int(d)))
            if prof is None:
                raise KeyError(f"no uncoordinated profile for seed {s} year {y} day {d}")
            need = float(np.maximum(prof - c["cap_kw"], 0.0).sum() * dt)
            posted = c["u0"] > 1e-12
            r_slot = (c["true_u0_kw"] - c["load_kw"])[posted]
            r_hat_slot = (c["pred_u0_raw_kw"] - c["pred_raw_kw"])[posted]
            r, r_hat = float(r_slot.sum() * dt), float(r_hat_slot.sum() * dt)
            abs_err = float(np.abs(r_slot - r_hat_slot).sum() * dt)
            ev = c["event"].astype(bool)
            out[(s, y, int(d))] = {
                "need_kwh": need, "reduction_kwh": r, "reduction_pred_kwh": r_hat, "posted_slots": int(posted.sum()),
                "e": abs_err / need if need >= NEED_MIN_KWH else None,
                "e_signed": (r - r_hat) / need if need >= NEED_MIN_KWH else None,
                "ln_gain": float(np.log(r / r_hat)) if r > 0 and r_hat > 0 else None,
                "bias_kw": float(c["err_kw"][ev].mean()) if ev.any() else None,
            }
    return out
