"""Job list of the pre-training year's questions (scripts/collect_plain_year.py), and the counts the rules promise.

    python scripts/plan_plain_year.py --out runs/probes_2016 [--days-per-job 2]"""
from __future__ import annotations

import argparse
import calendar
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ctraj import segments  # noqa: E402
from ctraj.method.schedule import question_slots  # noqa: E402

HORIZON = 32


def questions(year: int, per_day: int = 12) -> dict[int, list[int]]:
    """{day: its question slots, counted over the year}: every day but 1 January (the warm-up day). A window may cross midnight
    and month ends, but not the end of the year: the hours after it belong to the run year, which starts under the model
    trained on these questions."""
    n = 365 + int(calendar.isleap(year))
    return {d: [d * 96 + q for q in question_slots(year, d, per_day) if d * 96 + q + HORIZON <= n * 96] for d in range(1, n)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2016)
    ap.add_argument("--days-per-job", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only-days", type=int, nargs="+", default=None, help="small samples: these days instead of the whole year")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    asked, jobs = questions(a.year), []
    for part in segments.split(a.year, asked):
        todo = [d for d in part if a.only_days is None or d in a.only_days]
        for i in range(0, len(todo), a.days_per_job):
            days = todo[i:i + a.days_per_job]
            jobs.append((days[-1] - part[0], f"plain_d{days[0]:03d}_{days[-1]:03d}|scripts/collect_plain_year.py --config configs/years/"
                         f"traj_shared_{a.year}.yaml --seed {a.seed} --segment {part[0]} {part[-1]} --days {' '.join(map(str, days))} "
                         f"--out-dir {a.out}|{a.out}/probes/main_d{days[-1]:03d}.npz"))
    jobs.sort(key=lambda x: -x[0])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out, "jobs.txt").write_text("\n".join(j for _, j in jobs) + "\n")
    print(f"{len(jobs)} jobs; the whole year: {len(asked)} days, {sum(map(len, asked.values()))} questions")


if __name__ == "__main__":
    main()
