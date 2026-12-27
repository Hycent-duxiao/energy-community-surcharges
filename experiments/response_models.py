"""Predicted against true change of the community load for a raise of 0.10 $/kWh from zero, pretrained models, 2018 states (same states and raises
for every model; true answers: outputs of experiments/member_answers.py). Read-only.
    python experiments/response_models.py --rep N --out OUT.npz NAME=model.pt ...
Writes, by raise: mask (n, H), day, state_of (whose run the state comes from), slot, true (n, L) and one (n, L) array per model, kW."""
import argparse, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
from ctraj.config import load_config                 # noqa: E402
from ctraj.eval.closed_loop import interface_models  # noqa: E402
from ctraj.method.interface import load_interface    # noqa: E402
from ctraj.world import World                        # noqa: E402
from community_world.grid import tou_vector          # noqa: E402
from member_answers import folder, raise_by  # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("models", nargs="+"); p.add_argument("--rep", type=int, required=True); p.add_argument("--out", required=True)
p.add_argument("--config", default="configs/coordinator_2018.yaml"); p.add_argument("--root", default="runs/eval2018/results"); p.add_argument("--signs", default="runs/gs_audit"); a = p.parse_args()
torch.set_num_threads(1); torch.backends.mha.set_fastpath_enabled(False)
config = load_config(a.config); world = World(config, seed=a.rep); H, u_bar, r = config.window, float(config.section("interface")["surcharge_cap"]), a.rep
models = {m.split("=")[0]: interface_models(load_interface(m.split("=")[1]).eval(), world.kinds, config.dt) for m in a.models}
out = {k: [] for k in ("mask", "day", "slot", "state_of", "true", *models)}
for f in sorted(x for m in ("main", "free") for x in Path(a.signs, m).glob(f"r{r}_d*.npz")):
    z = np.load(f); day, own, mask = int(z["day"]), str(z["method"]) if "method" in z.files else f.parent.name, z["mask"] if "mask" in z.files else np.eye(H, dtype=bool)
    plan, = Path(a.root, f"r{r}", "year2017", own).glob(f"daily/full_month_warm_m10/r{r}/{folder(2018)}/*_plans_d{day}_floor.npz"); rec = np.load(plan)
    for n, (s, b) in enumerate(zip(z["slot"], z["base"])):
        if str(b) != "zero":
            continue
        t = day * 96 + int(s); true = z["P"][n].sum(0); true = true[1:] - true[0]
        obs = SimpleNamespace(t=t, tou=tou_vector(t, world.L, world.tariff), descriptors={str(i): rec[f"desc__{i}"][s] for i in rec["member_ids"]},
                              forecast={q: world.shared.window(q, t, world.L) for q in ("outdoor", "solar")})
        U = raise_by(z["posted"][n], mask, u_bar)
        with torch.no_grad():
            for m, g in models.items():
                P = np.asarray(g(obs)[0](U), dtype=float); out[m].append(P[1:] - P[0])
        out["true"].append(true); out["mask"].append(mask); k = len(true)
        out["day"].append(np.full(k, day)); out["slot"].append(np.full(k, int(s))); out["state_of"].append(np.full(k, own))
np.savez_compressed(a.out, **{k: np.concatenate(v) for k, v in out.items()})
print(r, {k: np.concatenate(v).shape for k, v in out.items()})
