"""Summary of experiments/least_exists.py over all parts. python experiments/least_table.py"""
import glob, numpy as np
R = "runs/least/out_"; W = {1: 2, 2: 2, 3: 1}
def load(m, r):
    F = [np.load(f) for f in sorted(glob.glob(f"{R}{W[r]}/{m}_r{r}_*.npz"))]; assert len(F) == 20
    return {k: np.concatenate([f[k] for f in F]) for k in F[0].files}
def line(n, D):
    ok, bad, ex, L = D["ok"], D["bad"], D["exmax"], D["least"]; g = ok == 8; has = L >= 0; b = bad > 0; no = L == 0
    print(f"{n}: decisions {len(ok)} | gap {D['gap'].max():.1e} | all 8 orders feasible {g.sum()}, none {(ok == 0).sum()}, some {((ok > 0) & (ok < 8)).sum()}"
          f" | order: slot0 {D['d0'][g].max():.4f}, sum {D['dsum'][g].max():.4f}, any slot {D['dmax'][g].max():.4f}"
          f" | minimum violates: pairs {bad.sum()}/{D['pairs'].sum()} = {bad.sum() / D['pairs'].sum():.4f}, decisions {b.sum()}/{(D['pairs'] > 0).sum()}"
          f", excess median {np.median(ex[b]) if b.any() else 0:.2f} max {ex.max():.2f}"
          f" | least: yes {(L == 1).sum()} none {no.sum()} of {has.sum()} = {no.sum() / has.sum():.4f}; excess at the smallest values, median where none {np.median(D['over'][no]) if no.any() else 0:.2f}, max {D['over'].max():.2f} | infeasible {(~has).sum()}")
for m in ("main", "free"):
    P = [load(m, r) for r in (1, 2, 3)]
    for r, D in enumerate(P, 1): line(f"{m} {r}", D)
    line(f"{m} all", {k: np.concatenate([D[k] for D in P]) for k in P[0]})
