"""Does the learned model have a least feasible surcharge?
    python experiments/least_exists.py --method main|free --rep N --out OUT.npz [--n 200] [--part i/k]"""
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
UB, TOL, TAU, LOOSE = 0.60, 0.05, 0.04, 0.1


def raise_slot(F, U, rows, slots, top):
    """Smallest own surcharge in [U, top] meeting the cap (bisection); top if none."""
    lo, hi, X = U[rows, slots].copy(), top[slots].copy(), U[rows].copy()
    n = np.arange(len(rows))
    X[n, slots] = hi
    e = F(X)[n, slots]
    goal, pinned = np.where(e <= TAU, TAU, TOL), e > TOL
    for _ in range(16):
        mid = .5 * (lo + hi); X[n, slots] = mid
        ok = F(X)[n, slots] <= goal
        hi, lo = np.where(ok, mid, hi), np.where(ok, lo, mid)
    U[rows, slots] = np.maximum(U[rows, slots], np.where(pinned, top[slots], hi))


def ascend(F, U, H, top, orders=None, sweeps=300):
    """Rows of U rise to feasibility; orders[row] = permutation of the slots, None = all violated slots at once."""
    U = U.copy()
    for _ in range(sweeps):
        E = F(U)[:, :H]
        bad = (E > TOL) & (U[:, :H] < top[:H] - 1e-12)
        if not bad.any():
            break
        if orders is None:
            old, new = U.copy(), U.copy()
            r, s = np.nonzero(bad)
            X = old[r].copy(); raise_slot(F, X, np.arange(len(r)), s, top)
            new[r, s] = X[np.arange(len(r)), s]; U = new
        else:
            live = np.flatnonzero(bad.any(1))
            for j in range(H):
                s = orders[live, j]
                e = F(U[live])[np.arange(len(live)), s]
                go = (e > TOL) & (U[live, s] < top[s] - 1e-12)
                if go.any():
                    raise_slot(F, U, live[go], s[go], top)
    return U, (F(U)[:, :H].max(1) <= TOL + 1e-9)


def main():
    p = argparse.ArgumentParser()
    for a in ("--method", "--out"): p.add_argument(a, required=True)
    p.add_argument("--root", default="runs/eval2018/results"); p.add_argument("--margin", default="configs/margins/m10.json")
    p.add_argument("--rep", type=int, required=True); p.add_argument("--n", type=int, default=200); p.add_argument("--part", default="0/1"); p.add_argument("--config")
    a = p.parse_args()
    torch.set_num_threads(1); torch.backends.mha.set_fastpath_enabled(False)
    base = Path(a.root, f"r{a.rep}", "year2017", a.method, "daily", "full_month_warm_m10", f"r{a.rep}")
    config = load_config(a.config or ROOT / "configs/coordinator_2018.yaml")
    world = World(config, seed=a.rep); model = load_interface(model_file(a.method, a.rep)).eval()
    build = interface_models(model, world.kinds, config.dt)
    H, L, m0 = config.window, world.L, float(load_margin_table(a.margin)[0])
    files = sorted(base.glob("p*_v12_m10/cl/*_plans_d*_floor.npz"))
    recs = {f: np.load(f) for f in files}
    pool = [(f, s) for f in files for s in np.flatnonzero(recs[f]["plan_surcharge"].max(1) > 1e-6)]
    pick = np.sort(np.random.default_rng([20261225, a.rep]).choice(len(pool), min(a.n, len(pool)), replace=False))
    i, k = map(int, a.part.split("/"))
    out, start = [], time.time()
    for q in pick[i::k]:
        f, s = pool[q]; z = recs[f]; day = int(f.name.split("_d")[-1].split("_")[0]); t = day * 96 + int(s)
        obs = SimpleNamespace(t=t, tou=tou_vector(t, L, world.tariff), descriptors={str(j): z[f"desc__{j}"][s] for j in z["member_ids"]},
                              forecast={w: world.shared.window(w, t, L) for w in ("outdoor", "solar")})
        with torch.no_grad():
            raw = build(obs)[0]
        shift = z["plan_pred_med"][s] - z["plan_pred_raw"][s]                 # meter correction, does not depend on u
        shift[0] += m0
        cap, b = z["plan_known_caps"][s], z["plan_storage"][s]
        resp = lambda U: np.asarray(raw(np.atleast_2d(U)), dtype=float) + shift   # noqa: E731
        F = lambda U: resp(U) + b - cap                                       # noqa: E731
        zero, top = np.zeros(L), np.r_[np.full(H, UB), np.zeros(L - H)]
        mask = np.arange(L) < H
        fl = config.section("floor")
        again = least_feasible(resp, cap, mask, zero, UB, cess=b, tol=float(fl["tol_kw"]), algorithm=fl["algorithm"],
                               **{w: fl[w] for w in ("target_fraction", "newton_margin") if w in fl}).surcharge
        gap = float(np.abs(again - z["plan_surcharge"][s]).max())
        rng = np.random.default_rng([20261225, a.rep, int(q)])
        orders = np.array([np.arange(H), np.arange(H)[::-1]] + [rng.permutation(H) for _ in range(5)])
        A, okA = ascend(F, np.zeros((7, L)), H, top, orders)
        J, okJ = ascend(F, np.zeros((1, L)), H, top)
        A, okA = np.r_[A, J], np.r_[okA, okJ]
        X = np.empty((0, L)); tried = 0
        while len(X) < 20 and tried < 60 and okA.any():
            S = np.zeros((20, L)); S[:, :H] = UB * rng.random((20, 1)) * rng.random((20, H))
            Y, ok = ascend(F, S, H, top); X = np.r_[X, Y[ok]][:20]; tried += 20
        pairs = np.array([(u, v) for u in range(len(X)) for v in range(u)], int).reshape(-1, 2)
        ex = F(np.minimum(X[pairs[:, 0]], X[pairs[:, 1]]))[:, :H].max(1) if len(pairs) else np.empty(0)
        G = np.r_[A[okA], X]
        least, over = 1, 0.0
        if len(G):
            m = G.min(0); over = float(F(m[None])[0, :H].max())
            if over > LOOSE:
                S = np.r_[np.zeros((1, L)), rng.random((20, L)) * m]
                Y, _ = ascend(F, S, H, m); least = int(F(Y)[:, :H].max(1).min() <= LOOSE)
        else:
            least = -1                                                         # no cap-meeting trajectory found
        out.append(dict(day=day, slot=int(s), gap=gap, ok=int(okA.sum()), d0=float(np.ptp(A[:, 0])), dsum=float(np.ptp(A.sum(1))), sum=float(A.sum(1).mean()),
                        dmax=float(np.ptp(A, axis=0).max()), found=len(X), pairs=len(ex), bad=int((ex > LOOSE).sum()), exmax=float(ex.max()) if len(ex) else 0.,
                        exmean=float(ex[ex > LOOSE].mean()) if (ex > LOOSE).any() else 0., over=over, least=least))
        if gap > 1e-4: print("NOT THE SAME", day, s, gap, flush=True)
    D = {w: np.array([o[w] for o in out]) for w in out[0]}
    np.savez(a.out, **D)
    g = D["ok"] == 8
    print(a.method, a.rep, a.part, f"n {len(out)} sec/state {(time.time() - start) / len(out):.1f} worst gap {D['gap'].max():.1e} | all orders feasible {g.mean():.3f}"
          f" | order: slot0 max {D['d0'][g].max(initial=0):.4f}, sum max {D['dsum'][g].max(initial=0):.4f} | bad pairs {D['bad'].sum()}/{D['pairs'].sum()}, decisions {(D['bad'] > 0).mean():.3f}, excess max {D['exmax'].max():.2f}"
          f" | least: yes {(D['least'] == 1).mean():.3f} none found {(D['least'] == 0).mean():.3f} infeasible {(D['least'] == -1).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
