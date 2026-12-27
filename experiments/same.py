"""Two results of the same work, bit for bit. Exit 1 at any difference.

    python experiments/same.py days NEW OLD [DAY ...]     closed-loop days in folder NEW against folder OLD (all of NEW, or these days)
    python experiments/same.py questions NEW OLD          question files in NEW against OLD
    python experiments/same.py model NEW OLD NEWLOG OLDLOG   weights, every validation error printed, epoch kept

Not compared: seconds a day took; for days the end of the segment (a run may stop earlier). Model: the offset head and
comm_sigma are reported apart; the original program does not reproduce them itself (sums on the GPU in no fixed order) and
nothing reads them with a constant margin (planner.upper: table)."""
import json
import re
import sys
from pathlib import Path

import numpy as np


def count(x) -> int:
    return sum(map(count, x.values() if isinstance(x, dict) else x)) if isinstance(x, (dict, list)) else 1


def arrays(new, old, skip=()):
    x, y = np.load(new, allow_pickle=True), np.load(old, allow_pickle=True)
    n, diff = 0, sorted(set(x.files) ^ set(y.files))
    for k in y.files:
        if k in skip or k not in x.files:
            continue
        a, b = x[k], y[k]
        n += b.size
        if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b, equal_nan=b.dtype.kind == "f"):
            diff.append(k)
    return n, diff


def one_day(path):
    d = json.loads(Path(path).read_text())
    r = d["per_day"][0]
    r.pop("elapsed_s", None)
    r.get("segment", {}).pop("last", None)
    return {k: r[k] for k in r}


def days(new, old, only):
    files = sorted(f for f in Path(new).glob("s*_d*.json") if re.search(r"_\d{3}\.json$", f.name))
    files = [f for f in files if not only or int(f.stem[-3:]) in only]
    if not files or (only and len(files) != len(only)):
        raise SystemExit(f"{len(files)} days in {new}")
    n = bad = 0
    for f in files:
        a, b = one_day(f), one_day(Path(old) / f.name)
        n += count(b)
        diff = [k for k in sorted(set(a) | set(b)) if json.dumps(a.get(k)) != json.dumps(b.get(k))]
        for g in sorted(Path(old).glob(f.stem + "_*.npz")):
            m, d = arrays(Path(new) / g.name, g, skip=("meta_model", "meta_config"))
            n, diff = n + m, diff + d
        if diff:
            bad += 1
            print("differs", f.name, diff[:10])
    print(f"days {len(files)}, numbers compared {n}, days that differ {bad}")
    return bad


def questions(new, old):
    files, n, bad = sorted(f for f in Path(new).glob("s*.npz") if not f.stem.endswith("_trace")), 0, 0
    if not files:
        raise SystemExit(f"no questions in {new}")
    for f in files:
        for g, skip in ((f, ()), (f.with_name(f.stem + "_trace.npz"), ("follow_from",))):
            m, d = arrays(g, Path(old) / g.name, skip)
            n += m
            if d:
                bad += 1
                print("differs", g.name, d)
    print(f"question days {len(files)}, numbers compared {n}, files that differ {bad}")
    return bad


def model(new, old, newlog, oldlog):
    import torch  # noqa: PLC0415
    a, b = (torch.load(p, map_location="cpu", weights_only=False)["state"] for p in (new, old))
    apart = lambda k: k.startswith("quant_slot") or k == "comm_sigma"  # noqa: E731
    diff = {k: float((a[k].double() - b[k].double()).abs().max()) for k in b if k in a and not torch.equal(a[k], b[k])}
    forecast = [k for k in b if not apart(k)]
    wrong = [k for k in diff if not apart(k)] + sorted(set(a) ^ set(b))
    logs = [Path(p).read_text() for p in (newlog, oldlog)]
    errors, kept = ([re.findall(p, t) for t in logs] for p in (r"validation after (epoch \d+: community rmse [^\n]+)", r"kept (epoch \d+ of \d+)"))
    print(f"tensors that decide the forecast {len(forecast)} ({sum(b[k].numel() for k in forecast)} numbers), that differ {wrong}")
    print(f"validation errors printed {len(errors[1])}, equal {errors[0] == errors[1]}; {kept[0]} against {kept[1]}")
    print("apart, largest difference:", {k: v for k, v in diff.items() if apart(k)})
    return bool(wrong) or errors[0] != errors[1] or kept[0] != kept[1] or len(kept[1]) != 1


if __name__ == "__main__":
    what, *a = sys.argv[1:]
    bad = days(a[0], a[1], set(map(int, a[2:]))) if what == "days" else {"questions": questions, "model": model}[what](*a)
    print("SAME" if not bad else "NOT THE SAME")
    sys.exit(bool(bad))
