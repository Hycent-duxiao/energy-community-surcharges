"""Two tables from the slot series of the evaluation year (surcharge and forecast of the current slot, member load; every slot of all 363 days):
    python experiments/slot_tables.py [--write]
  runs/baselines/slot_errors_by_state.json   RMS error (kW) of the current-slot forecast before the meter correction, margin 10 kW, by state:
                                             a surcharge in the slot before / ended within six hours / none for more than six hours   (Fig. 9(b))
  runs/violation_origin/h_<rep>.json         adapted models, margins 5, 10, 15 kW: histogram of the error of the corrected forecast in the slots with
                                             0 < surcharge < 0.60 $/kWh, and the violation energy (kWh/d) of these slots and of all others (Fig. 8(b))
Without --write the tables are recomputed and compared with the stored ones. Input: runs/slot_series/r<rep>.npz; an own closed loop logs the same
quantities by slot in cl/*_slot_errors.npz."""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS, U_MAX, DAYS, STEP, EDGE = ROOT / "runs", 0.60, 363, 0.5, 60.0


def by_state(t, u, e, on=1e-3):
    """RMS of ``e`` by the time since the last slot with a surcharge."""
    since, last = np.empty(len(t), int), -10 ** 6
    for i in range(len(t)):
        since[i] = t[i] - last
        if u[i] > on:
            last = t[i]
    return [round(float(np.sqrt((e[s] ** 2).mean())), 2) for s in (since == 1, (since > 1) & (since <= 24), since > 24)]


def violation(rep, model, margin):
    """kWh of the year, from the records of the days."""
    base = RUNS / f"eval2018/results/{rep}/year2017/{model}/daily/full_month_warm_m10/{rep}"
    files = [f for f in base.glob(f"p*_v12_m{margin}/cl/*.json") if re.search(r"_d2018_\d{3}\.json$", f.name)]
    assert len(files) == DAYS, (rep, model, margin, len(files))
    return sum(json.loads(f.read_text())["per_day"][0]["violation_kwh"] for f in files)


def histogram(z, rep, model, margin):
    u, e = z[f"{model}_v12_m{margin}__u0"], z[f"{model}_v12_m{margin}__err_kw"]
    x = e[(u > 1e-6) & (u < U_MAX - 1e-4)]                      # priced: the predicted import equals the cap less the margin
    viol = 0.25 * np.maximum(x - margin, 0).sum() / DAYS
    return dict(n=int(x.size), n_over=int((x > margin).sum()), viol=float(viol), rest=float(violation(rep, model, margin) / DAYS - viol), below=int((x < -EDGE).sum()),
                hist=np.histogram(x, np.arange(-EDGE, EDGE + STEP / 2, STEP))[0].tolist(), above=int((x > EDGE).sum()),
                rmse=float(np.sqrt((x ** 2).mean())), mean=float(x.mean()))


def main():
    note = ("RMS error (kW) of the current-slot forecast without feedback, 2018, 10 kW, each model on its own run; "
            "[surcharge in the slot before, ended within 6 h, none for 6 h]")
    state, hist = {"note": note}, {}
    for rep in ("r1", "r2", "r3"):
        with np.load(RUNS / f"slot_series/{rep}.npz") as f:
            z = {k: f[k] for k in f.files}
        for v in ("v00", "v12"):
            for m in ("main", "free"):
                g = lambda k: z[f"{m}_{v}_m10__{k}"]            # noqa: E731,B023
                assert len(g("t")) == DAYS * 96 and (np.diff(g("t")) == 1).all()
                state.setdefault(f"{m}_{v}", {})[rep] = by_state(g("t"), g("u0"), g("load_kw") - g("pred_raw_kw"))
        hist[rep[1]] = {f"{rep} {m} {k}": histogram(z, rep, m, k) for m in ("main", "free") for k in (5, 10, 15)}
    bad = 0
    for path, new in [(RUNS / "baselines/slot_errors_by_state.json", state)] + [(RUNS / f"violation_origin/h_{r}.json", h) for r, h in hist.items()]:
        if "--write" in sys.argv:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(new))
            print("written", path.relative_to(ROOT))
            continue
        old = json.loads(path.read_text())
        for key in sorted(set(old) | set(new)):
            if key == "note":
                continue
            for q in sorted(set(old[key]) | set(new[key])):
                a, b = np.atleast_1d(old[key][q]).astype(float), np.atleast_1d(new[key][q]).astype(float)
                if a.shape != b.shape or np.abs(a - b).max() > 1e-6:
                    bad += 1
                    print("DIFFERS", path.name, key, q, a[:6], b[:6])
        print(path.name, "compared,", len(set(old) - {"note"}), "entries")
    print("differences:", bad)


if __name__ == "__main__":
    main()
