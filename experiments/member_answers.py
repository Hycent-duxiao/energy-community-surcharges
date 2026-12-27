"""The members' own responses: how the consumption of every member changes when the surcharge of one slot, or of a stretch of slots, is raised.

    python experiments/member_answers.py --rep 1 --day 45 --method main --shapes single stretch --out runs/gs_audit/main/r1_d045.npz

Replays the closed loop of the evaluation year to the day (every load must equal the record) and asks, at four slots of the day, every
responsive member for its response to a base surcharge and to the base with some slots raised by DELTA. Two bases: zero, and the surcharge
announced at that slot (skipped where it is zero). Nothing is executed. Saves the power of every member: P[base][member][1 + raises, L];
``mask`` (raises, H) = slots raised: "single" one slot, "stretch" the priced part, its halves and its thirds."""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from collect_probes_follow import _replayed  # noqa: E402
from ctraj import segments  # noqa: E402
from ctraj.config import load_config  # noqa: E402
from ctraj.world import World  # noqa: E402

DELTA = 0.10          # $/kWh


def folder(year):
    return "p*/cl" if year == 2017 else "p*_v12_m10/cl"


def masks(H, shapes=("single",)):
    """(raises, H) booleans: the slots raised together."""
    rows = list(np.eye(H, dtype=bool)) if "single" in shapes else []
    if "stretch" in shapes:
        rows += [np.isin(np.arange(H), np.arange(H * i // n, H * (i + 1) // n)) for n in (1, 2, 3) for i in range(n)]
    return np.array(rows)


def raise_by(base, mask, u_bar):
    """base, then base with the slots of each row of ``mask`` raised by DELTA (never above u_bar)."""
    U = np.repeat(base[None], len(mask) + 1, 0)
    H = mask.shape[1]
    U[1:, :H] = np.where(mask, np.minimum(base[:H] + DELTA, u_bar), base[:H])
    return U


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rep", type=int, required=True)
    p.add_argument("--day", type=int, required=True)
    p.add_argument("--root", default="runs/eval2018/results")
    p.add_argument("--config", default="configs/coordinator_2018.yaml")
    p.add_argument("--limit", type=int, default=None, help="only so many slots (timing)")
    p.add_argument("--method", choices=("main", "free"), default="main", help="the states are those of this method's own run")
    p.add_argument("--shapes", nargs="+", choices=("single", "stretch"), default=["single"])
    p.add_argument("--year", type=int, default=2018)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if Path(a.out).exists():
        return
    config = load_config(a.config)
    assert int(config.raw["community"]["year"]) == a.year
    u_bar = float(config.section("interface")["surcharge_cap"])
    days = {}
    for f in Path(a.root, f"r{a.rep}", f"year2017/{a.method}/daily/full_month_warm_m10", f"r{a.rep}").glob(f"{folder(a.year)}/*.json"):
        if f.name.endswith("manifest.json") or not re.search(r"_\d{3}\.json$", f.name):
            continue
        for r in json.loads(f.read_text())["per_day"]:
            if abs(int(r["day"]) - a.day) < 9 and f.with_name(f"{f.stem}_plans_d{int(r['day'])}_floor.npz").exists():
                with np.load(f.with_name(f"{f.stem}_plans_d{int(r['day'])}_floor.npz")) as z:
                    r["_posted"], r["_load"] = z["plan_surcharge"], z["load_kw"]
                days[int(r["day"])] = r
    seg = days[a.day]["segment"]
    world = World(config, seed=a.rep)
    H, L, t0 = config.window, world.L, a.day * 96
    started = time.time()
    segments.warm_start(world, int(seg["first"]), int(seg["warmup_days"]))
    for d in range(int(seg["first"]), a.day):
        for k in range(96):
            _replayed(world.step(np.asarray(days[d]["_posted"][k], dtype=float)), days[d], k)
    print(f"replayed ({time.time() - started:.0f}s)", flush=True)
    first = (a.day * 7) % 24                         # four slots six hours apart, shifted from day to day
    ask = [first + 24 * j for j in range(4)][:a.limit]
    members = [m for m in world.member_ids if world.kinds[m] != "data_center"]
    mask = masks(H, a.shapes)
    out = {"slot": [], "base": [], "posted": [], "P": []}
    for k in range(ask[-1] + 1):
        world.observe()
        posted = np.asarray(days[a.day]["_posted"][k], dtype=float)
        if k in ask:
            for name, base in (("zero", np.zeros(L)), ("posted", posted)):
                if name == "posted" and not base.any():
                    continue
                U = raise_by(base, mask, u_bar)
                out["slot"].append(k); out["base"].append(name); out["posted"].append(base)
                out["P"].append(np.stack([np.stack([world.probe(m, u) for u in U]) for m in members]))
                print(f"slot {k} {name} ({time.time() - started:.0f}s)", flush=True)
        _replayed(world.step(posted), days[a.day], k)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **{k: np.asarray(v) for k, v in out.items()}, members=np.asarray(members), kinds=np.asarray([world.kinds[m] for m in members]),
                        mask=mask, method=a.method, rep=a.rep, day=a.day, delta=DELTA, u_bar=u_bar)
    print(f"done ({time.time() - started:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
