"""Build the 1-minute weather, tariff and behaviour files of another year with the shared library's own builders
(``world/data/library/public/code/build``, imported unchanged, year passed in), into ``data/years/`` (a ``data.library_extra``
root), and write the year's configuration ``configs/world_<year>.yaml``. The shared library is read only.

  weather    NOAA USCRN Merced 23 WSW, the year's file and the next one (local year end runs 8 h into the next UTC
             year). No download: if the next year's raw file is not local, the missing tail (at most the last 8 h of
             31 December) is filled from the same minutes one day earlier and flagged 2 (profile fill).
  tariff     PG&E E-TOU-B rate levels of 2016 (the five revisions, on the same month-day) on the year's calendar:
             its weekdays and holidays. Flag 2 = 2016 rates moved to this year.
  behaviour  build_behavior.py with the household's config; seed = id + 1000 (year - 2016) (2016: seed = id, the
             published files).
  base load  the library's 2018 ResStock / ComStock curves (no new files); offset_days aligns weekdays to the year.

``--check-2016`` rebuilds the 2016 files to a scratch folder and compares them byte for byte with the library.

    python scripts/build_year_data.py --year 2017 [--year 2018] [--check-2016 --scratch DIR]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "data/library"
BUILD = LIBRARY / "public/code/build"
OUT = ROOT / "data/years"
HOMES = range(101, 126)
# SHA-256 of the local raw USCRN files. 2016/2017: the values pinned in build_weather.py;
# 2015/2018: hashed from the local copies (not cross-checked against NOAA).
RAW_SHA256 = {
    2015: "8e252da56b818b28ede7b48dbc9addd1938f0e345ca3ecf698da5f2ac26c22a3",
    2016: "e5b99f56b601b9b90036f6816bd646ca8fde67b996076c0798ea553f454969eb",
    2017: "ee4579b4195491f6d553d5722ac8b33519adf55ce93757bfa3ea2cf94e500883",
    2018: "d9dfb0761a461a515b96b685d4d60d151c5c42138303a9e76466b40ca0e28a51",
}
TARIFF_FLAG_MOVED = 2


def _modules():
    sys.path.insert(0, str(BUILD))
    return (importlib.import_module("build_weather"), importlib.import_module("build_tariff"),
            importlib.import_module("build_behavior"), importlib.import_module("model_human_behavior"),
            importlib.import_module("timebase"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(kind: str, year: int, home: int | None = None) -> str:
    return {"weather": f"public/data/weather/weather_merced_{year}_1min.csv",
            "tariff": f"public/data/tariff/tariff_pge_etou_b_{year}_1min.csv",
            "behavior": f"public/data/behavior/behavior_{home}_{year}_1min.csv"}[kind]


def raw_file(bw, year: int) -> Path | None:
    path = LIBRARY / "public/raw/noaa_uscrn" / bw.file_name(year)
    if not path.exists():
        return None
    if sha256(path) != RAW_SHA256[year]:
        raise ValueError(f"{path}: SHA-256 differs from the pinned value")
    return path


def build_weather(year: int, out: Path) -> dict:
    import pandas as pd
    bw, *_ = _modules()
    this, nxt = raw_file(bw, year), raw_file(bw, year + 1)
    if this is None:
        raise FileNotFoundError(f"raw USCRN file of {year} is not local (no download)")
    records, clipped = bw.read_uscrn([p for p in (this, nxt) if p is not None])
    tail_filled = 0
    if nxt is None:            # local year end = 08:00 UTC of 1 January next year: copy the same minutes a day earlier
        need_end = pd.Timestamp(f"{year + 1}-01-01 08:00") + bw.RECORD
        extra = pd.date_range(records.index[-1] + bw.RECORD, need_end, freq=bw.RECORD)
        fill = records.reindex(extra - pd.Timedelta(days=1))
        fill.index = extra
        records = pd.concat([records, fill])
        clipped = pd.concat([clipped, pd.Series(False, index=extra)])
        tail_filled = len(extra)
    flags = pd.DataFrame(index=records.index)
    for column in (bw.TEMPERATURE, bw.IRRADIANCE):
        records[column], flags[column] = bw.fill_gaps(records[column])
    if tail_filled:
        flags.iloc[-tail_filled:] = bw.PROFILE
    flags.loc[clipped & (flags[bw.IRRADIANCE] == bw.MEASURED), bw.IRRADIANCE] = bw.CLIPPED
    frame = bw.to_local_minutes(records, flags, year)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    return {"tail_records_filled": tail_filled}


def build_tariff(year: int, out: Path) -> None:
    _, bt, _, _, tb = _modules()
    moved = tuple((f"{year}{start[4:]}", *rest) for start, *rest in bt.RATE_REVISIONS) if year != 2016 else bt.RATE_REVISIONS
    saved = bt.RATE_REVISIONS
    bt.RATE_REVISIONS = moved
    try:
        index = tb.clock(year)
        frame = tb.time_columns(index)
        frame[bt.PRICE] = bt.price_series(index).to_numpy()
        frame[bt.FLAG] = (index < bt.OPENED).astype(int) if year == 2016 else TARIFF_FLAG_MOVED
    finally:
        bt.RATE_REVISIONS = saved
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)


def behavior_seed(home: int, year: int) -> int:
    return int(home) + 1000 * (int(year) - 2016)


def build_behavior(year: int, home: int, out: Path) -> None:
    import numpy as np
    import yaml
    _, _, bb, m, tb = _modules()
    np.random.seed(behavior_seed(home, year))
    cfg = yaml.safe_load(open(LIBRARY / f"public/data/behavior/configs/{home}.yaml", encoding="utf-8"))
    oc, tc, lc = cfg["OCCUPANCY"], cfg["TARGET_TEMPERATURE"], cfg["LAUNDRY"]
    occ = m.model_occupancy(m.create_calendar(year), work_days=oc["work_days"],
                            work_leave_time_mean_std=(oc["work_leave_time"]["mean"], oc["work_leave_time"]["std"]),
                            work_back_time_mean_std=(oc["work_back_time"]["mean"], oc["work_back_time"]["std"]),
                            rest_leave_time_mean_std=(oc["rest_leave_time"]["mean"], oc["rest_leave_time"]["std"]),
                            rest_back_time_mean_std=(oc["rest_back_time"]["mean"], oc["rest_back_time"]["std"]),
                            work_prob=oc["work_prob"])
    tt = m.model_target_temperature(occ, target_temp_config=tc)
    la = m.model_laundry_demand(tt, dow_prob=lc["dow_prob"], valid_hour=(lc["valid_hour"]["start"], lc["valid_hour"]["end"]),
                                allowed_waiting_time_mean_std=(lc["allowed_waiting_time"]["mean"], lc["allowed_waiting_time"]["std"]))
    frame = tb.time_columns(tb.clock(year))
    for c in ["Year", "Month", "Day", "Hour", "Minute", "Day Type"]:
        if not (frame[c].to_numpy() == la[c].to_numpy()).all():
            raise ValueError(f"calendar mismatch in {c}")
    frame["Occupancy [-]"] = la["Occupancy"].astype(int).to_numpy()
    frame["Target Temperature [C]"] = la["Target Temperature"].to_numpy()
    frame["Laundry Demand [-]"] = la["Laundry Demand"].astype(int).to_numpy()
    frame["Laundry Allowed Waiting Time [min]"] = la["Laundry Allowed Waiting Time"].astype(int).to_numpy()
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)


# ------------------------------------------------------------------ household base loads per year
# Same 25 members every year (physics, preferences, devices unchanged); each year's non-controllable household curve
# comes from other ResStock sample buildings (Merced County, Single-Family Detached, AMY2018), by a fixed rule:
#   2016: the 25 buildings of configs/world_2016.yaml;
#   2018, then 2017: member matching. Candidates = the county pool
#         (Merced, Single-Family Detached) without the buildings already used (2016; for 2017 also 2018) and without
#         buildings with EV charging in their curve (the EV is a member of its own). Each home gets the candidate
#         whose annual base load (ResStock total - heating - cooling, the "Equipment" column the world reads) is
#         closest to that of its 2016 building in log ratio; one building per home, the assignment minimising the
#         summed |log ratio| (linear_sum_assignment). Only the day-to-day shape changes; each member keeps its scale.
#         The evaluation year is matched first. Nothing of any method's results enters.
#   rule "id" (the earlier rule, kept as an option): 2018 = the other 25 of the library's 50-building sample in
#         bldg_id order; 2017 = the first 25 pool buildings by bldg_id outside that sample.
# Curves not in the library are built into data/years with the library's own converter (needs pyarrow).
# Home k (0001..0025) takes the k-th building of the list. The office curve (ComStock 39588) is the same every year:
# the only other local ComStock building (39559) was rejected by the library (Lake Tahoe weather, 05:45 opening).
# The assignment is written to configs/base_load_sources.yaml, for a study's data-split audit.
RES_DIR = "public/data/base_load/resstock_merced"
SOURCES = ROOT / "configs/base_load_sources.yaml"
RELEASE = LIBRARY / "public/raw/nrel_resstock/2025_amy2018_release_1"


def res_rel(bldg: int) -> str:
    return f"{RES_DIR}/base_load_resstock_{int(bldg)}_2018_1min.csv"


def bldg_of(rel_path: str) -> int:
    return int(Path(rel_path).name.split("_")[3])


def library_sample() -> list[int]:
    import csv  # noqa: PLC0415
    with open(LIBRARY / RES_DIR / "buildings.csv") as f:
        return sorted(int(r["bldg_id"]) for r in csv.DictReader(f))


def used_2016() -> list[int]:
    import yaml  # noqa: PLC0415
    raw = yaml.safe_load((ROOT / "configs/world_2016.yaml").read_text())
    files = raw["data"]["base_load"]["files"]
    return [bldg_of(files[k][0]) for k in sorted(files)]


def county_pool() -> list[int]:
    _modules()
    res = importlib.import_module("build_base_load_resstock")
    meta = res.read_metadata(str(RELEASE))
    pool = meta[(meta["in.county"] == res.COUNTY) & (meta["in.geometry_building_type_recs"] == "Single-Family Detached")]
    return sorted(int(b) for b in pool.bldg_id)


def annual_base_kwh(buildings) -> dict[int, dict[str, float]]:
    """Annual kWh of each building's base load (total - heating - cooling, as the converter's Equipment column)
    and of its EV charging, from the raw release."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    def col(k):
        return f"out.electricity.{k}.energy_consumption..kwh"
    cool, heat = ["cooling", "cooling_fans_pumps"], ["heating", "heating_fans_pumps", "heating_hp_bkup", "heating_hp_bkup_fa"]
    out = {}
    for b in buildings:
        t = pq.read_table(RELEASE / "timeseries_upgrade0" / f"{int(b)}-0.parquet",
                          columns=[col(k) for k in ["total", "ev_charging"] + cool + heat]).to_pandas().sum()
        out[int(b)] = {"base": float(t[col("total")] - sum(t[col(k)] for k in cool + heat)),
                       "ev": float(t[col("ev_charging")])}
    return out


def match(members: dict[int, float], candidates: dict[int, float]) -> list[int]:
    """One candidate per member (in member order) minimising the summed |log(candidate / member)| of annual kWh."""
    import numpy as np  # noqa: PLC0415
    from scipy.optimize import linear_sum_assignment  # noqa: PLC0415
    m, c = list(members), sorted(candidates)
    cost = np.abs(np.log(np.array([[candidates[j] for j in c] for _ in m]) / np.array([[members[i]] for i in m])))
    rows, cols = linear_sum_assignment(cost)
    return [c[j] for _, j in sorted(zip(rows, cols))]


def base_load_buildings(year: int, pool: list[int] | None = None, rule: str = "match",
                        kwh: dict | None = None) -> list[int]:
    first = used_2016()
    if year == 2016:
        return first
    if rule == "match":
        pool = pool if pool is not None else county_pool()
        kwh = kwh if kwh is not None else annual_base_kwh(pool)
        taken = set(first) | (set(base_load_buildings(2018, pool, rule, kwh)) if year == 2017 else set())
        cand = {b: kwh[b]["base"] for b in pool if b not in taken and kwh[b]["ev"] <= 0 and kwh[b]["base"] > 0}
        return match({b: kwh[b]["base"] for b in first}, cand)
    sample = library_sample()
    if year == 2018:
        out = [b for b in sample if b not in set(first)]
    elif year == 2017:
        out = [b for b in (pool if pool is not None else county_pool()) if b not in set(sample)][: len(first)]
    else:
        raise ValueError(year)
    if len(out) != len(first):
        raise ValueError(f"{year}: {len(out)} buildings, need {len(first)}")
    return out


def build_base_load(year: int, buildings: list[int], root: Path = OUT) -> list[str]:
    """Write the curves of ``buildings`` that are not in the library (library converter, unchanged)."""
    _modules()
    res = importlib.import_module("build_base_load_resstock")
    made = []
    for b in buildings:
        r = res_rel(b)
        if (LIBRARY / r).exists() or (root / r).exists():
            continue
        (root / r).parent.mkdir(parents=True, exist_ok=True)
        res.convert(str(RELEASE / "timeseries_upgrade0" / f"{b}-0.parquet")).to_csv(root / r, index=False)
        made.append(r)
    return made


def write_sources(assign: dict[int, list[int]], rule: str = "match") -> Path:
    lines = [f"# Household base-load source buildings per calendar year (scripts/build_year_data.py, rule {rule!r});",
             "# home k takes the k-th building. Record only: a source audit should read the",
             "# year configs themselves (evaluation-year curves must not appear in earlier years' data). Office: ComStock 39588 in every year (no other usable local building)."]
    for y in sorted(assign):
        lines.append(f"{y}: [{', '.join(str(b) for b in assign[y])}]")
    lines.append("office: {2016: 39588, 2017: 39588, 2018: 39588}")
    SOURCES.write_text("\n".join(lines) + "\n")
    return SOURCES


def base_load_offset(year: int) -> int:
    """Days from 1 January 2018 (the source year) to the first 2018 date with the weekday of 1 January ``year``."""
    return (dt.date(year, 1, 1).weekday() - dt.date(2018, 1, 1).weekday()) % 7


def write_config(year: int, root: Path, homes=HOMES, buildings: list[int] | None = None) -> Path:
    import yaml  # noqa: PLC0415
    office = yaml.safe_load((ROOT / "configs/world_2016.yaml").read_text())["data"]
    lines = [f"# The community in {year}: Merced weather, PG&E E-TOU-B tariff, behaviour of 25 synthetic households, 25 ResStock base",
             "# loads and a ComStock office, each file with its SHA-256; the 15-minute cache holds what the world reads",
             f"# (scripts/build_year_data.py built the {year} files outside the shared library). 2016 E-TOU-B rate levels on the {year}",
             "# calendar; household base loads from this year's own sample buildings (base_load_sources.yaml), aligned to the",
             "# weekdays of the year. True-calendar working days. No capacity events: a study sets them.",
             "extends: base.yaml", "community:", f"  year: {year}", "  week: calendar",
             f"  rng_year: {year}      # keys the EV arrivals to the year (2016 keeps its original stream)",
             f"  event: {{calendar: none, calendar_seed: {year}}}", "data:", "  source: shared", "  library: ../data/library",
             "  library_extra: [../data/years]   # files built for this year; only needed to rebuild the cache",
             f"  cache: ../data/shared_cache_{year}.npz"]
    for kind in ("weather", "tariff"):
        r = rel(kind, year)
        lines.append(f"  {kind}: [{r}, {sha256(locate(r, root))}]")
    lines += [f"  commercial: [{', '.join(office['commercial'])}]", f'  commercial_column: "{office["commercial_column"]}"']
    lines.append("  behavior:")
    for k, home in enumerate(homes, 1):
        r = rel("behavior", year, home)
        lines.append(f'    "{k:04d}": [{r}, {sha256(locate(r, root))}]')
    lines += ["  base_load:", f"    offset_days: {base_load_offset(year)}"]
    if buildings is not None:      # base_load_sources.yaml
        lines.append("    files:")
        for k, b in enumerate(buildings, 1):
            r = res_rel(b)
            lines.append(f'      "{k:04d}": [{r}, {sha256(locate(r, root))}]')
    path = ROOT / f"configs/world_{year}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def locate(r: str, root: Path) -> Path:
    for base in (LIBRARY, root):
        if (base / r).exists():
            return base / r
    raise FileNotFoundError(r)


def check_2016(scratch: Path) -> dict:
    """Rebuild every 2016 file with the year-parameterised path and compare with the library, byte for byte."""
    out = {}
    build_weather(2016, scratch / rel("weather", 2016))
    build_tariff(2016, scratch / rel("tariff", 2016))
    for home in HOMES:
        build_behavior(2016, home, scratch / rel("behavior", 2016, home))
    for r in [rel("weather", 2016), rel("tariff", 2016)] + [rel("behavior", 2016, h) for h in HOMES]:
        out[r] = sha256(scratch / r) == sha256(LIBRARY / r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, action="append", default=[])
    ap.add_argument("--check-2016", action="store_true")
    ap.add_argument("--scratch", type=Path, default=None)
    ap.add_argument("--config-only", action="store_true", help="only (re)write configs/world_<year>.yaml")
    ap.add_argument("--rule", choices=["match", "id"], default="match", help="per_year assignment rule (comments above)")
    ap.add_argument("--base-load", choices=["shared", "per_year"], default="per_year",
                    help="household base loads: per_year (default, rule above) or shared (the 2016 curves every year)")
    args = ap.parse_args()
    assign = None
    if args.base_load == "per_year" and args.year:
        pool = county_pool()
        kwh = annual_base_kwh(pool)
        assign = {y: base_load_buildings(y, pool, args.rule, kwh) for y in (2016, 2017, 2018)}
        for y in (2017, 2018):
            r = [kwh[c]["base"] / kwh[m]["base"] for m, c in zip(assign[2016], assign[y])]
            print(f"{y} ({args.rule}): annual base load / member's 2016, min {min(r):.3f} max {max(r):.3f}")
        for y in (2016, 2017, 2018):
            if assign[y] is not None:
                assert not set(assign[y]) & set().union(*(set(assign[x] or ()) for x in assign if x != y)), "overlap"
        print("sources", write_sources(assign, args.rule))
    if args.check_2016:
        res = check_2016(args.scratch or (ROOT / "data/years_check2016"))
        bad = [k for k, ok in res.items() if not ok]
        print(f"2016 rebuild: {len(res) - len(bad)}/{len(res)} files identical to the library" + (f"; DIFFER: {bad}" if bad else ""))
    for year in args.year:
        if year == 2016:
            raise SystemExit("2016 is the library itself: use --check-2016")
        if not args.config_only:
            info = build_weather(year, OUT / rel("weather", year))
            build_tariff(year, OUT / rel("tariff", year))
            for home in HOMES:
                build_behavior(year, home, OUT / rel("behavior", year, home))
            print(f"{year}: weather {info}, tariff, behaviour x{len(HOMES)} -> {OUT}")
        if assign is not None and assign[year] is not None:
            made = build_base_load(year, assign[year])
            print(f"{year}: base load curves built {len(made)}")
        print("config", write_config(year, OUT, buildings=None if assign is None else assign[year]))


if __name__ == "__main__":
    main()
