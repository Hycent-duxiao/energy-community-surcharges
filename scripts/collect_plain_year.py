"""Questions of the pre-training year: the community runs on at the
plain tariff, with no surcharge and no capacity event; on every day all members are asked at the same slots what they would
draw over the next 8 h under 8 announced surcharges. Asking changes nothing.

    python scripts/collect_plain_year.py --config configs/years/traj_shared_2016.yaml --seed 1 --segment 182 188 \\
        --days 182 183 --out-dir runs/probes_2016

One file per day: OUT/probes/main_d<day>.npz; when: plan_plain_year.questions. Checked while it runs: no surcharge and no event
in any slot; the answer at no surcharge equals the metered load wherever the run covers the whole window."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ctraj import segments  # noqa: E402
from ctraj.config import load_config  # noqa: E402
from ctraj.method.dataset import ClassBuffer, save  # noqa: E402
from ctraj.method.probes import question_set  # noqa: E402
from ctraj.world import World  # noqa: E402
from plan_plain_year import questions  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--segment", type=int, nargs=2, required=True)
    ap.add_argument("--days", type=int, nargs="+", required=True)
    ap.add_argument("--members", nargs="+", default=None, help="tests only")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    config = load_config(a.config)
    year, (first, last) = int(config.raw["community"]["year"]), a.segment
    if segments.split(year, range(first, last + 1)) != [list(range(first, last + 1))]:
        raise SystemExit(f"{first}-{last} is not one segment of {year}")
    if not set(a.days) <= set(range(first, last + 1)) or sorted(set(a.days)) != a.days:
        raise SystemExit("--days: rising days of the segment")
    world = World(config, seed=a.seed)
    u_bar, L = float(config.section("interface")["surcharge_cap"]), world.L
    members, none = a.members or world.member_ids, np.zeros(world.L)
    asked = questions(year)
    ask = {t: (d, k) for d in a.days for k, t in enumerate(asked[d])}
    buffers = {d: {} for d in a.days}
    answers, meters, started = [], {}, time.time()
    segments.warm_start(world, first, 1)
    for t in range(first * 96, (a.days[-1] + 1) * 96):
        obs = world.observe()
        if np.any(np.asarray(obs.known_caps) != world.s_max):
            raise SystemExit(f"slot {t}: a capacity event in the pre-training year")
        if t in ask:
            day, question = ask[t]
            U = question_set(year, day, question, config.window, L, u_bar)
            for m in members:
                P = np.stack([world.probe(m, u) for u in U])
                buffers[day].setdefault(world.kinds[m], ClassBuffer()).add(m, t, world.seed, obs.descriptors[m], obs.tou, U, P)
                answers.append((t, m, P[0]))
        res = world.step(none)
        if res.surcharge != 0.0 or res.cap_kw != world.s_max:
            raise SystemExit(f"slot {t}: surcharge {res.surcharge}, cap {res.cap_kw}")
        meters[t] = dict(res.meters)
    checked = 0
    for t, m, plain in answers:
        if t + L - 1 in meters:
            if not np.array_equal(plain, [meters[t + k][m] for k in range(L)]):
                raise SystemExit(f"slot {t} {m}: the answer at no surcharge is not what the member then did")
            checked += 1
    out = Path(a.out_dir)
    for d in a.days:
        name = out / "probes" / f"main_d{d:03d}.npz"
        name.parent.mkdir(parents=True, exist_ok=True)
        save(name, buffers[d], {"seed": a.seed, "days": [d], "probes": 8, "length": L, "year": year, "segment": [first, last],
                                "design": "question_set"})
    print(f"saved days {a.days}: {len(ask)} questions, {checked} of {len(answers)} plain answers met by the run, "
          f"{len(meters)} slots run, {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
