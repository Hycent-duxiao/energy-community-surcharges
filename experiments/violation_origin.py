"""Where the violation energy of the evaluation year comes from (read-only, slot logs of the closed loop).
    python experiments/violation_origin.py OUT.json        in a code folder that holds runs/timeline/year2017/<model>/daily/full_month_warm_m10/<rep>/p*_v*_m*/cl
Pricing ends with predicted import of the current slot <= cap - m unless the surcharge of the slot is pinned at the largest value. Hence, by slot:
  pinned   u_t0 = u_bar: the model finds no surcharge that meets the cap less the margin in the current slot
  priced   0 < u_t0 < u_bar: predicted import = cap - m (complementary slackness), so the excess is (forecast error - m)+
  free     u_t0 = 0: predicted import <= cap - m, so the excess is at most (forecast error - m)+
The import is not logged by slot; the day totals are. priced is exact up to the tolerance of the search (0.05 kW); pinned + free = day total - priced,
and free lies between 0 and its bound (days without a pinned slot give it exactly).
after = a surcharge was charged in the slot before; quiet = none within the six hours before."""
import json, re, sys
from pathlib import Path
import numpy as np

U, TOL = 0.60, 1e-6
out = {}
for m in ("main", "free"):
    for d in sorted(Path("runs/timeline/year2017", m, "daily/full_month_warm_m10").glob("r[123]")):
        for tag in ("v00_m10", "v12_m5", "v12_m10", "v12_m15"):
            fs = sorted(f for f in d.glob(f"p*_{tag}/cl/*_d2018_*_slot_errors.npz") if re.search(r"_d2018_\d{3}_slot_errors", f.name))
            if not fs:
                continue
            assert len(fs) == 363, (d, tag, len(fs))
            g = float(tag.split("_m")[1]); Z = {k: [] for k in ("t", "u0", "err_kw", "day")}; tot = {}
            for f in fs:
                with np.load(f) as z:
                    for k in Z:
                        Z[k].append(z[k])
                    day = int(z["day"][0])
                x, = json.loads(f.with_name(f.name.replace("_slot_errors.npz", ".json")).read_text())["per_day"]
                assert day == x["day"] and day not in tot
                tot[day] = x["violation_kwh"]
            Z = {k: np.concatenate(v) for k, v in Z.items()}; o = np.argsort(Z["t"]); t, u, e, day = (Z[k][o] for k in ("t", "u0", "err_kw", "day"))
            assert len(np.unique(t)) == len(t)
            U_all = dict(zip(t.tolist(), u.tolist())); before = np.array([[U_all.get(int(s) - j, 0.0) for j in range(1, 25)] for s in t])
            after, quiet = before[:, 0] > TOL, before.max(1) <= TOL
            pin, pri = u >= U - 1e-4, (u > TOL) & (u < U - 1e-4); fre = u <= TOL
            x = 0.25 * np.maximum(e - g, 0)                                       # kWh, where the prediction meets cap - m
            days = np.array(sorted(tot)); T = np.array([tot[k] for k in days]); at = lambda w: np.array([w[day == k].sum() for k in days])   # noqa: E731
            pr, bound, has = at(x * pri), at(x * fre), at(pin.astype(float)) > 0
            rest = T - pr; n = len(days)
            lo_pin = np.where(has, np.maximum(rest - bound, 0), 0); hi_pin = np.where(has, np.maximum(rest, 0), 0)
            rms = lambda w: float(np.sqrt((e[w] ** 2).mean()))                      # noqa: E731
            out[f"{d.name} {m} {tag}"] = dict(
                total=T.sum() / n, priced=pr.sum() / n, priced_after=(x * pri * after).sum() / n, priced_not_after=(x * pri * ~after).sum() / n, priced_quiet=(x * pri * quiet).sum() / n,
                pinned_low=lo_pin.sum() / n, pinned_high=hi_pin.sum() / n, free_exact_days=rest[~has].sum() / n, free_bound=bound.sum() / n, worst_negative_rest=float(rest.min()),
                slots_pinned=int(pin.sum()), slots_priced=int(pri.sum()), slots_priced_over=int((pri & (e > g)).sum()), slots_priced_after=int((pri & after).sum()),
                share_over=float((e[pri] > g).mean()), mean_over_kw=float((e[pri & (e > g)] - g).mean()), rms_priced=rms(pri), rms_priced_after=rms(pri & after), mean_priced=float(e[pri].mean()))
Path(sys.argv[1]).write_text(json.dumps(out, indent=1)) if sys.argv[1] != "-" else print(json.dumps(out))
