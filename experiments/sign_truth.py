"""Signs of the two models against the members' true response, same state and same raise.
    python experiments/sign_truth.py --out OUT.json DIR [DIR ...]      DIR = outputs of experiments/member_answers.py
Reported apart: whose run the states come from (main, free, both halves together), how the price was raised (single slot, stretch) and
the base (zero, posted). Both models are evaluated on all states, each with its own version of that month."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
from ctraj.config import load_config  # noqa: E402
from ctraj.eval.closed_loop import interface_models  # noqa: E402
from ctraj.method.interface import load_interface  # noqa: E402
from ctraj.world import World  # noqa: E402
from community_world.grid import tou_vector  # noqa: E402
from member_answers import folder, raise_by  # noqa: E402
from packaged import model_file  # noqa: E402

RISE_KWH, FALL_KW = 0.10, 0.01


def table(true, pred, mask, dt):
    """true, pred: change by slot (n, L), kW; mask (n, H): slots raised."""
    raised = np.zeros(true.shape, bool); raised[:, :mask.shape[1]] = mask
    T, Q = true.sum(-1) * dt, pred.sum(-1) * dt
    moved_t, moved_q = np.abs(true).sum(-1) * dt, np.abs(pred).sum(-1) * dt
    rt, rq = T > RISE_KWH, Q > RISE_KWH
    part = lambda x, w, m: dict(share=float(m.mean()), kwh_mean=float(x[m].mean()) if m.any() else 0.0, kwh_max=float(x[m].max()) if m.any() else 0.0,  # noqa: E731
                                of_moved=float(x[m].sum() / w[m].sum()) if m.any() else 0.0)
    ft, fq = true[~raised] < -FALL_KW, pred[~raised] < -FALL_KW
    return {"raises": int(T.size), "true change of the total, kWh mean": float(T.mean()), "true rises": part(T, moved_t, rt), "predicted rises": part(Q, moved_q, rq),
            "predicted rises, true does not (error)": part(Q, moved_q, rq & ~rt), "both rise": part(Q, moved_q, rq & rt),
            "true rises, not predicted": part(T, moved_t, rt & ~rq), "error of the total, kWh rms": float(np.sqrt(((Q - T) ** 2).mean())),
            "error by slot, kW rms": float(np.sqrt(((pred - true) ** 2).mean())),
            "pairs that fall: true": float(ft.mean()), "pairs that fall: predicted": float(fq.mean()),
            "pairs that fall: predicted, not true (error)": float((fq & ~ft).mean()), "pairs that fall: true, not predicted": float((ft & ~fq).mean())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+"); p.add_argument("--out", required=True); p.add_argument("--config", default="configs/coordinator_2018.yaml"); p.add_argument("--root", default="runs/eval2018/results"); p.add_argument("--year", type=int, default=2018)
    p.add_argument("--version", type=int, help="evaluate this version of the models (0 = pretrained) on the same states; default: the version that ran")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    config = load_config(a.config)
    assert int(config.raw["community"]["year"]) == a.year
    worlds, models, got = {}, {}, {}
    u_bar, H, dt = float(config.section("interface")["surcharge_cap"]), config.window, config.dt
    for f in sorted(x for d in a.dirs for x in Path(d).glob("*r*_d*.npz")):
        z = np.load(f)
        r, day, own = int(z["rep"]), int(z["day"]), str(z["method"]) if "method" in z.files else "main"
        mask = z["mask"] if "mask" in z.files else np.eye(H, dtype=bool)
        world = worlds.setdefault(r, None) or World(config, seed=r)
        worlds[r] = world
        at = lambda m: Path(a.root, f"r{r}", "year2017", m)                                # noqa: E731
        plan, = at(own).glob(f"daily/full_month_warm_m10/r{r}/{folder(a.year)}/*_plans_d{day}_floor.npz")
        k, rec = 12 if a.year == 2018 else int(plan.parts[-3][1:]), np.load(plan)
        ids = [str(i) for i in rec["member_ids"]]
        for n, (s, b) in enumerate(zip(z["slot"], z["base"])):
            t, true = day * 96 + int(s), z["P"][n].sum(0)
            obs = SimpleNamespace(t=t, tou=tou_vector(t, world.L, world.tariff), descriptors={i: rec[f"desc__{i}"][s] for i in ids},
                                  forecast={q: world.shared.window(q, t, world.L) for q in ("outdoor", "solar")})
            for m in ("main", "free"):
                k_m = k if a.version is None else a.version
                file = model_file(m, r, k_m, a.root)
                if not file.exists():
                    print("no model", file); continue
                if (m, r, k_m) not in models:
                    models[m, r, k_m] = load_interface(file).eval()
                with torch.no_grad():
                    pred = np.asarray(interface_models(models[m, r, k_m], world.kinds, dt)(obs)[0](raise_by(z["posted"][n], mask, u_bar)), dtype=float)
                if m == own and k_m == k:
                    keep = np.abs(np.asarray(pred[0]) - rec["plan_pred_raw_u0" if b == "zero" else "plan_pred_raw"][s]).max()
                    assert keep < 5e-3, (f, s, b, keep)
                for shape, use in (("single slot", mask.sum(1) == 1), ("stretch", mask.sum(1) > 1)):
                    if use.any():
                        got.setdefault((own, shape, str(b), m), []).append((true[1:][use] - true[0], pred[1:][use] - pred[0], mask[use]))
    join = lambda rows: table(*(np.concatenate(x) for x in zip(*rows)), dt)                 # noqa: E731
    out = {}
    for shape, b, m in sorted({k[1:] for k in got}):
        for own in ("main", "free"):
            if (own, shape, b, m) in got:
                out[f"{shape}, from {b}, states of {own}: {m}"] = join(got[own, shape, b, m])
        if all((own, shape, b, m) in got for own in ("main", "free")):
            out[f"{shape}, from {b}, both: {m}"] = join(got["main", shape, b, m] + got["free", shape, b, m])
    Path(a.out).write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        e, l = v["predicted rises, true does not (error)"], v["true rises, not predicted"]
        print(f"{k:52s} n {v['raises']:5d} true rises {100 * v['true rises']['share']:5.2f} % | wrong rise {100 * e['share']:5.1f} % mean {e['kwh_mean']:5.2f} kWh, {100 * e['of_moved']:4.1f} % of moved"
              f" | missed {100 * l['share']:5.2f} % mean {l['kwh_mean']:4.2f} | wrong falls {100 * v['pairs that fall: predicted, not true (error)']:5.2f} % | rms total {v['error of the total, kWh rms']:5.2f} kWh, slot {v['error by slot, kW rms']:5.2f} kW")


if __name__ == "__main__":
    main()
