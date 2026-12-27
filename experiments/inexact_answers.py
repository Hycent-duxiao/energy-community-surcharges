"""Error in the members' answers: one fixed factor per member on the change that a surcharge causes.
    python experiments/inexact_answers.py --rep N --level 0.10 --out DIR FILE.npz [FILE.npz ...]"""
import argparse
from pathlib import Path
import numpy as np


def factors(ids, rep):
    out = {}
    for n, i in enumerate(sorted(ids)):
        rng = np.random.default_rng([20261225, rep, n]); z = rng.standard_normal()
        while abs(z) > 3:
            z = rng.standard_normal()
        out[i] = z
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("files", nargs="+"); p.add_argument("--rep", type=int, required=True)
    p.add_argument("--level", type=float, required=True); p.add_argument("--out", required=True); a = p.parse_args()
    with np.load(a.files[0]) as z:
        ids = sorted({str(m) for k in z.files if k.endswith("/member") for m in z[k]})
    assert len(ids) == 29, ids
    e = {i: a.level * v for i, v in factors(ids, a.rep).items()}
    print("level", a.level, "rep", a.rep, " ".join(f"{i}:{100 * v:+.1f}%" for i, v in e.items()))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for f in a.files:
        with np.load(f, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        for k in [k for k in d if k.endswith("/P")]:
            c = k[:-2]; P, U = d[k], d[c + "/U"]
            assert not U[:, 0].any(), (f, c)                                     # the first price of every question is no surcharge
            g = np.array([e[str(m)] for m in d[c + "/member"]], dtype=P.dtype)[:, None, None]
            Q = P + g * (P - P[:, :1]); Q[:, 0] = P[:, 0]; d[k] = Q.astype(P.dtype)
        np.savez_compressed(Path(a.out) / Path(f).name, **d)
    print(len(a.files), "files")
