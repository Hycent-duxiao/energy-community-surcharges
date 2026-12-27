"""Certified jumps against plain sweeps on the decisions of experiments/least_exists.py.
    python experiments/jump_gain.py --rep N --out OUT.npz [--n 200] [--config CFG]"""
import argparse, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
from packaged import model_file                                         # noqa: E402
from ctraj.config import load_config                                    # noqa: E402
from ctraj.eval.closed_loop import interface_models, load_margin_table  # noqa: E402
from ctraj.method.floor import least_feasible                           # noqa: E402
from ctraj.method.interface import load_interface                       # noqa: E402
from ctraj.world import World                                           # noqa: E402
from community_world.grid import tou_vector                             # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--out", required=True); p.add_argument("--root", default="runs/eval2018/results"); p.add_argument("--margin", default="configs/margins/m10.json")
p.add_argument("--rep", type=int, required=True); p.add_argument("--n", type=int, default=200); p.add_argument("--config"); p.add_argument("--part", default="0/1", help="i/k: every k-th decision from the i-th"); p.add_argument("--repeat", type=int, default=3)
a = p.parse_args()
torch.set_num_threads(1); torch.backends.mha.set_fastpath_enabled(False)
base = Path(a.root, f"r{a.rep}", "year2017", "main", "daily", "full_month_warm_m10", f"r{a.rep}")
config = load_config(a.config or ROOT / "configs/coordinator_2018.yaml")
world = World(config, seed=a.rep); build = interface_models(load_interface(model_file("main", a.rep)).eval(), world.kinds, config.dt)
H, L, m0, UB = config.window, world.L, float(load_margin_table(a.margin)[0]), float(config.section("interface")["surcharge_cap"])
fl = config.section("floor"); opt = {w: fl[w] for w in ("target_fraction", "newton_margin") if w in fl}; tol = float(fl["tol_kw"])
files = sorted(base.glob("p*_v12_m10/cl/*_plans_d*_floor.npz")); recs = {f: np.load(f) for f in files}
pool = [(f, s) for f in files for s in np.flatnonzero(recs[f]["plan_surcharge"].max(1) > 1e-6)]
pick = np.sort(np.random.default_rng([20261225, a.rep]).choice(len(pool), min(a.n, len(pool)), replace=False))
i, k = map(int, a.part.split("/")); pick = pick[i::k]
rows = []
for n, q in enumerate(np.r_[pick[:1], pick]):                                   # the first one only warms up
    f, s = pool[q]; z = recs[f]; t = int(f.name.split("_d")[-1].split("_")[0]) * 96 + int(s)
    obs = SimpleNamespace(t=t, tou=tou_vector(t, L, world.tariff), descriptors={str(j): z[f"desc__{j}"][s] for j in z["member_ids"]},
                          forecast={w: world.shared.window(w, t, L) for w in ("outdoor", "solar")})
    with torch.no_grad():
        raw = build(obs)[0]
    shift = z["plan_pred_med"][s] - z["plan_pred_raw"][s]; shift[0] += m0
    cap, b = z["plan_known_caps"][s], z["plan_storage"][s]
    resp = lambda U, *_: np.asarray(raw(np.atleast_2d(U)), dtype=float) + shift   # noqa: E731
    got, sec = {}, {"newton": [], "jacobi": []}
    for c_ in range(a.repeat):
        for w in (("newton", "jacobi") if (n + c_) % 2 else ("jacobi", "newton")):
            c = time.perf_counter()
            got[w] = least_feasible(resp, cap, np.arange(L) < H, np.zeros(L), UB, cess=b, tol=tol, algorithm=w, **opt)
            sec[w].append(time.perf_counter() - c)
    if n == 0: continue
    N, J = got["newton"], got["jacobi"]
    ex = lambda u: resp(u)[0] + b - cap                                          # noqa: E731
    open_ = lambda r: ~((r.surcharge >= UB - 1e-9) & (np.arange(L) < H)) & (np.arange(L) < H)   # noqa: E731    slots not held at the largest surcharge
    rows.append(dict(sweeps_n=N.sweeps, sweeps_j=J.sweeps, eval_n=N.evaluations, eval_j=J.evaluations, sec_n=min(sec["newton"]), sec_j=min(sec["jacobi"]),
                     jumps=N.jumps, feas_n=bool(N.feasible), feas_j=bool(J.feasible), diff=float(np.abs(N.surcharge - J.surcharge).max()),
                     above=float((N.surcharge - J.surcharge).max()), d0=float(N.surcharge[0] - J.surcharge[0]),
                     ex_n=float(np.where(open_(N), ex(N.surcharge), -9).max()), ex_j=float(np.where(open_(J), ex(J.surcharge), -9).max()),
                     gap=float(np.abs(N.surcharge - z["plan_surcharge"][s]).max())))
D = {k: np.array([r[k] for r in rows]) for k in rows[0]}; np.savez(a.out, **D)
q = lambda x: "%.4g / %.4g / %.4g" % (np.median(x), np.percentile(x, 95), x.max())   # noqa: E731
stuck = D["sweeps_j"] >= 200
print(f"rep {a.rep} part {a.part}, {len(rows)} decisions, same as posted {D['gap'].max():.1e}, jacobi at 200 sweeps {stuck.sum()}, newton {(D['sweeps_n'] >= 200).sum()}; feasible {D['feas_n'].sum()} {D['feas_j'].sum()}")
for k, w in (("sweeps", "sweeps"), ("eval", "evaluations"), ("sec", "seconds")):
    print(f"  {w}: newton {q(D[k + '_n'])} | jacobi {q(D[k + '_j'])}  (median / 95 % / max)")
print(f"  largest difference {D['diff'][~stuck].max(initial=0):.4g} $/kWh, newton above jacobi {D['above'][~stuck].max(initial=0):.4g}, slot 0 {np.abs(D['d0'][~stuck]).max(initial=0):.4g}; excess newton {D['ex_n'].max():.3f} jacobi {D['ex_j'][~stuck].max():.3f} kW")
