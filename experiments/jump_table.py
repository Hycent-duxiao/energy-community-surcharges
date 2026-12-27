"""Summary of experiments/jump_gain.py:  python experiments/jump_table.py FOLDER [--time] [--same OTHER_FOLDER]"""
import argparse, json
from pathlib import Path
import numpy as np
p = argparse.ArgumentParser(); p.add_argument("folder", type=Path); p.add_argument("--time", action="store_true"); p.add_argument("--same", type=Path)
a = p.parse_args()
load = lambda f: {k: v for k, v in np.load(f).items()}                                        # noqa: E731
part = lambda f: tuple(map(int, f.stem[1:].split("_")))                                       # noqa: E731
fs = sorted(a.folder.glob("r*_*.npz"), key=part); D = {}
for r in (1, 2, 3):
    x = [load(f) for f in fs if part(f)[0] == r]; D[r] = {k: np.concatenate([y[k] for y in x]) for k in x[0]}
D["all"] = {k: np.concatenate([D[r][k] for r in (1, 2, 3)]) for k in D[1]}
if a.same:
    for f in sorted(a.same.glob("*.npz")):
        x, y = load(f), load(a.folder / f.name)
        print("same as", f.name, {k: float(np.abs(x[k].astype(float) - y[k]).max()) for k in x if not k.startswith("sec")})
q = lambda x: [float(v) for v in (np.median(x), np.percentile(x, 95), x.max())]               # noqa: E731
out = {}
for r, d in D.items():
    ok = (d["sweeps_j"] < 200) & (d["sweeps_n"] < 200)
    o = {"decisions": len(ok), "plain not done in 200 sweeps": int((d["sweeps_j"] >= 200).sum()), "jumps not done in 200 sweeps": int((d["sweeps_n"] >= 200).sum()),
         "cap cannot be met": [int((~d["feas_n"]).sum()), int((~d["feas_j"]).sum())], "both done": int(ok.sum()),
         "same as posted, largest gap": float(d["gap"].max()), "with an accepted jump": int((d["jumps"] > 0).sum()),
         "largest difference": float(d["diff"][ok].max()), "jumps above plain": float(d["above"][ok].max()), "slot 0": float(np.abs(d["d0"][ok]).max()),
         "excess kW, jumps": float(d["ex_n"][ok].max()), "excess kW, plain": float(d["ex_j"][ok].max())}
    for k in ("sweeps", "eval", *(["sec"] if a.time else [])):
        o[k] = {"plain": q(d[k + "_j"]), "jumps": q(d[k + "_n"]), "median ratio": float(np.median(d[k + "_j"] / d[k + "_n"])), "ratio of sums": float(d[k + "_j"].sum() / d[k + "_n"].sum())}
    out[r] = o; print(r); [print("  ", k, v) for k, v in o.items()]
(a.folder.parent / f"table_{a.folder.name}.json").write_text(json.dumps(out, indent=1))
