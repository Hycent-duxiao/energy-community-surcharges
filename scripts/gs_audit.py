"""Gross-substitutes (GS) audit of trained response interfaces, and of the floor's Jacobi iteration.

GS: raising the surcharge in slot t does not raise the member's power in t (own change <= 0) and
does not lower it in any other slot s != t (cross change >= 0).  The ``pools`` and ``logit`` heads
are GS by construction (sanity check); ``free`` is an unstructured decoder with no guarantee.

Part 1 (per head, member class, base-vector family, finite-difference step):
    contexts from held-out records (seeds in --test-seeds, or day % mod == rem);
    base vectors u in [0, u_bar] on the window (tail zero):
      in_dist      the training probe templates (ctraj.method.probes.sample)
      spike        1-3 isolated slots at 0.9-1.0 u_bar, rest zero
      multi_high   6-16 scattered slots at 0.8-1.0 u_bar at once
      full         u_bar on every window slot
      dense        i.i.d. uniform [0, u_bar] on every window slot
    one-sided differences per window slot t (forward, or backward where u_t + h > u_bar),
    expressed as the change of the member's power trajectory for a +h step;
    violations: own change > +tol, cross change < -tol, tol = tol_rel * class scale (kW).

Part 2 (Jacobi iteration of ``least_feasible`` on the community sum):
    communities = all members at one (seed, slot) of --floor-seed in summer (--floor-days),
    caps = (1 - d) * true zero-surcharge community load on a random block inside the window;
    per sweep: max masked excess, active set; afterwards: is the result least (can any raised
    slot be lowered while staying feasible?).

    python scripts/gs_audit.py --root <repo> --models runs/head_*/model.pt \
        --data 'runs/probes_server/*.npz' 'runs/probes_ev3/*.npz' --out runs/gs_audit_old
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

FAMILIES = ("in_dist", "spike", "multi_high", "full", "dense")


# ------------------------------------------------------------------ setup
def import_root(root: Path):
    sys.path.insert(0, str(root / "src"))
    spec = importlib.util.spec_from_file_location("_train_interface", root / "scripts" / "train_interface.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_records(patterns: list[str], dims: dict[str, int], dataset) -> dict[str, dict[str, np.ndarray]]:
    """Per class, records whose descriptor length matches the interface (several collections of
    one class with different descriptors may sit side by side); duplicates (seed, t, member) dropped."""
    files = sorted({f for p in patterns for f in glob.glob(p)})
    if not files:
        raise SystemExit(f"no data files match {patterns}")
    parts: dict[str, list[dict]] = {}
    for f in files:
        for cls, arrays in dataset.load(f).items():
            if cls in dims and arrays["desc"].shape[1] == dims[cls]:
                parts.setdefault(cls, []).append(arrays)
    out = {}
    for cls, chunks in parts.items():
        merged = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        key = np.array([f"{s}|{t}|{m}" for s, t, m in zip(merged["seed"], merged["t"], merged["member"])])
        _, first = np.unique(key, return_index=True)
        first = np.sort(first)
        out[cls] = {k: v[first] for k, v in merged.items()}
    return out


def subset(arrays, idx):
    return {k: v[idx] for k, v in arrays.items()}


# ------------------------------------------------------------------ base vectors
def base_vectors(rng, family, n, H, L, u_bar, probes):
    out = np.zeros((n, L))
    for i in range(n):
        if family == "in_dist":
            names = ("block", "two_block", "ramp", "pulse", "random")
            p = np.array([0.3, 0.15, 0.15, 0.15, 0.25])
            out[i] = probes.sample(rng, names[int(rng.choice(5, p=p))], H, L, u_bar)
        elif family == "spike":
            k = int(rng.integers(1, 4))
            slots = rng.choice(H, size=k, replace=False)
            out[i, slots] = rng.uniform(0.9, 1.0, k) * u_bar
        elif family == "multi_high":
            k = int(rng.integers(6, 17))
            slots = rng.choice(H, size=k, replace=False)
            out[i, slots] = rng.uniform(0.8, 1.0, k) * u_bar
        elif family == "full":
            out[i, :H] = u_bar
        elif family == "dense":
            out[i, :H] = rng.uniform(0.0, 1.0, H) * u_bar
        else:
            raise ValueError(family)
    out[:, H:] = 0.0
    return np.clip(out, 0.0, u_bar)


def fd_rows(base, steps, H, u_bar):
    """Rows [u, u +- h e_t for h in steps, t < H] and the sign that turns each difference into a +h step."""
    rows, signs = [base], []
    for h in steps:
        for t in range(H):
            d = 1.0 if base[t] + h <= u_bar + 1e-12 else -1.0
            r = base.copy()
            r[t] += d * h
            rows.append(r)
            signs.append(d)
    return np.stack(rows), np.asarray(signs)


# ------------------------------------------------------------------ model evaluation
@torch.no_grad()
def member_power(model, cls, ctx, U, dtype, max_rows=3000):
    """ctx tensors (B, ...); U (B, n, L) numpy -> (B, n, L) numpy (kW)."""
    B, n, L = U.shape
    per = max(1, max_rows // n)
    out = []
    for lo in range(0, B, per):
        sl = slice(lo, lo + per)
        u = torch.as_tensor(U[sl], dtype=dtype)
        out.append(model(cls, ctx["desc"][sl], ctx["tou"][sl], u, ctx["exo"][sl]).cpu().numpy())
    return np.concatenate(out)


def to_ctx(arrays, dtype):
    return {k: torch.as_tensor(np.asarray(arrays[k], dtype=np.float64), dtype=dtype) for k in ("desc", "tou", "exo")}


def summarize(own, cross, cross_tail_mask, scale, h, tols_rel, tol_rel):
    """own (N, H) and cross (N, H, L) changes (kW) for a +h step; cross entries on t's own slot are NaN."""
    tol = tol_rel * scale
    own_f = own.ravel()
    cross_f = cross[~np.isnan(cross)]
    ov = own_f[own_f > tol]
    cv = -cross_f[cross_f < -tol]

    def mag(v):
        if v.size == 0:
            return {"mean_kw": 0.0, "p95_kw": 0.0, "max_kw": 0.0, "mean_rel": 0.0, "p95_rel": 0.0, "max_rel": 0.0}
        m = {"mean_kw": float(v.mean()), "p95_kw": float(np.percentile(v, 95)), "max_kw": float(v.max())}
        return m | {k.replace("_kw", "_rel"): x / scale for k, x in list(m.items())}

    tail = cross[:, :, cross_tail_mask]
    win = cross[:, :, ~cross_tail_mask]
    any_base = (np.where(np.isnan(cross), -np.inf, -cross).reshape(len(own), -1).max(-1) > tol) | (own.max(-1) > tol)
    return {
        "n_own": int(own_f.size), "n_cross": int(cross_f.size), "tol_kw": tol,
        "own_violation_share": float(np.mean(own_f > tol)),
        "cross_violation_share": float(np.mean(cross_f < -tol)),
        "cross_violation_share_window": float(np.nanmean(np.where(np.isnan(win), np.nan, win < -tol))),
        "cross_violation_share_tail": float(np.mean(tail < -tol)),
        "base_any_violation_share": float(np.mean(any_base)),
        "own_violation": mag(ov), "cross_violation": mag(cv),
        "own_mean_abs_kw": float(np.mean(np.abs(own_f))),          # typical genuine own effect for this step
        "own_slope_violation_max_kw_per_unit": float(ov.max() / h) if ov.size else 0.0,
        "share_by_tol_rel": {str(r): {"own": float(np.mean(own_f > r * scale)), "cross": float(np.mean(cross_f < -r * scale))}
                             for r in tols_rel},
    }


def audit_class(model, cls, arrays, args, probes, dtype, rng):
    H, L, u_bar = args.window, model.length, model.u_bar
    scale = model.scale(cls)
    ctx = to_ctx(arrays, dtype)
    B = len(arrays["desc"])
    fams = list(FAMILIES)
    nb = {f: (1 if f == "full" else args.bases) for f in fams}
    rows, signs, fam_of = [], None, []
    bases_per_ctx = []
    for i in range(B):
        bs = []
        for f in fams:
            bs.append(base_vectors(rng, f, nb[f], H, L, u_bar, probes))
            fam_of += [f] * nb[f] if i == 0 else []
        bases_per_ctx.append(np.concatenate(bs))
    nbase = len(fam_of)
    U, S = [], []
    for i in range(B):
        for b in bases_per_ctx[i]:
            r, s = fd_rows(b, args.steps, H, u_bar)
            U.append(r)
            S.append(s)
    per_base = U[0].shape[0]
    U = np.stack(U).reshape(B, nbase * per_base, L)
    S = np.stack(S).reshape(B, nbase, len(args.steps), H)
    P = member_power(model, cls, ctx, U, dtype).reshape(B, nbase, per_base, L)
    base_p = P[:, :, :1]
    D = (P[:, :, 1:] - base_p).reshape(B, nbase, len(args.steps), H, L) * S[..., None]     # change for +h
    eye = np.eye(H, L, dtype=bool)
    tail_mask = np.arange(L) >= H
    result = {}
    fam_arr = np.asarray(fam_of)
    for si, h in enumerate(args.steps):
        d = D[:, :, si]                                     # (B, nbase, H, L)
        own = d[..., eye].reshape(B, nbase, H)
        cross = np.where(eye, np.nan, d)
        for f in fams + ["all"]:
            sel = np.ones(nbase, bool) if f == "all" else fam_arr == f
            o = own[:, sel].reshape(-1, H)
            c = cross[:, sel].reshape(-1, H, L)
            result.setdefault(f, {})[str(h)] = summarize(o, c, tail_mask, scale, h, args.tol_rels, args.tol_rel)
    return result


# ------------------------------------------------------------------ floor / Jacobi
def memoize_params(model):
    """The encoder output depends on the context only: cache it per (class, context tensor), so the
    floor's many response calls on one community do not rerun the transformer."""
    original, cache = model.params, {}

    def params(member_class, desc, tou, exo=None, member=None, **kw):
        key = (member_class, id(desc))
        if key not in cache:
            cache[key] = (desc, original(member_class, desc, tou, exo, member, **kw))     # keep desc alive: ids stay unique
        return cache[key][1]

    model.params = params
    return lambda: (cache.clear(), delattr(model, "params"))


def community_fn(model, members, dtype):
    """members: list of (cls, ctx tensors with leading batch M_c) -> numpy U (B, L) -> (B, L) summed kW."""

    @torch.no_grad()
    def fn(U):
        U = torch.as_tensor(np.atleast_2d(U), dtype=dtype)
        total = torch.zeros(U.shape, dtype=dtype)
        for cls, ctx in members:
            M = ctx["desc"].shape[0]
            total += model(cls, ctx["desc"], ctx["tou"], U.expand(M, *U.shape), ctx["exo"]).sum(0)
        return total.numpy()

    return fn


def traced_least_feasible(response, cap, mask, proposal, u_bar, tol, bisection_iters=30, max_sweeps=200):
    """Same algorithm as ctraj.method.floor.least_feasible, recording each sweep."""
    u = np.clip(np.asarray(proposal, float).copy(), 0.0, u_bar)
    L = u.size
    saturated = np.zeros(L, bool)
    trace = []
    for sweep in range(1, max_sweeps + 1):
        power = response(u[None, :])[0]
        excess = np.where(mask, power - cap, -np.inf)
        active = np.flatnonzero((excess > tol) & ~saturated)
        trace.append({"u": u.copy(), "max_excess": float(excess[mask].max()), "active": active.tolist(),
                      "violated": np.flatnonzero(excess > tol).tolist()})
        if active.size == 0:
            return u, bool(np.all(excess <= tol)), saturated, trace
        lo = u[active].copy()
        hi = np.full(active.size, float(u_bar))
        batch = np.repeat(u[None, :], active.size, axis=0)
        batch[np.arange(active.size), active] = hi
        top = response(batch)[np.arange(active.size), active]
        pinned = top - cap[active] > tol
        for _ in range(bisection_iters):
            mid = 0.5 * (lo + hi)
            batch[np.arange(active.size), active] = mid
            value = response(batch)[np.arange(active.size), active]
            ok = value - cap[active] <= tol
            hi = np.where(ok, mid, hi)
            lo = np.where(ok, lo, mid)
        u[active] = np.maximum(u[active], np.where(pinned, u_bar, hi))
        saturated[active[pinned]] = True
    power = response(u[None, :])[0]
    excess = np.where(mask, power - cap, -np.inf)
    trace.append({"u": u.copy(), "max_excess": float(excess[mask].max()), "active": [], "violated": np.flatnonzero(excess > tol).tolist()})
    return u, bool(np.all(excess <= tol)), saturated, trace


def least_check(response, u, cap, mask, proposal, tol, iters=25):
    """For every raised slot: the lowest own surcharge (others fixed) at which no masked slot is worse
    than in the result (excess <= max(its excess at u, tol)); when the result is feasible this is
    "still feasible". Under GS a raised slot is binding, so the reduction is ~0."""
    raised = np.flatnonzero(u > proposal + 1e-9)
    if raised.size == 0:
        return np.zeros(0)
    limit = np.where(mask, np.maximum(response(u[None])[0] - cap, tol), np.inf) + 1e-9
    lo, hi = proposal[raised].copy(), u[raised].copy()
    batch = np.repeat(u[None, :], raised.size, axis=0)
    batch[np.arange(raised.size), raised] = lo
    feas_lo = np.all(np.where(mask, response(batch) - cap, -np.inf) <= limit, -1)
    hi = np.where(feas_lo, lo, hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        batch[np.arange(raised.size), raised] = mid
        ok = np.all(np.where(mask, response(batch) - cap, -np.inf) <= limit, -1)
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    return u[raised] - hi


def floor_study(models, data, args, floor_mod, dtype, cfg_tol):
    H, L = args.window, next(iter(models.values())).length
    u_bar = next(iter(models.values())).u_bar
    rng = np.random.default_rng(args.seed + 7)
    res = data.get("residential")
    if res is None:
        return {}
    day = res["t"] // 96
    ok = (res["seed"] == args.floor_seed) & (day >= args.floor_days[0]) & (day < args.floor_days[1])
    slots = np.unique(res["t"][ok])
    pick = np.sort(rng.choice(slots, size=min(args.floor_contexts, len(slots)), replace=False))
    out = {h: [] for h in models}
    regimes = {"A": (args.block_slots, args.cap_depth), "B": (args.block_slots_b, args.cap_depth_b)}
    for i, t in enumerate(pick):
        regime = "A" if i % 2 == 0 or args.block_slots_b is None else "B"
        block_slots, cap_depth = regimes[regime]
        members, true0 = [], np.zeros(L)
        for cls, arrays in data.items():
            idx = np.flatnonzero((arrays["seed"] == args.floor_seed) & (arrays["t"] == t))
            if idx.size == 0:
                continue
            sub = subset(arrays, idx)
            zero_row = np.all(sub["U"] == 0.0, -1)
            true0 += np.stack([p[z][0] for p, z in zip(sub["P"], zero_row)]).sum(0)
            members.append((cls, sub))
        n_block = int(rng.integers(block_slots[0], min(block_slots[1], H) + 1))
        start = int(rng.integers(0, H - n_block + 1))
        depth = float(rng.uniform(*cap_depth))
        mask = np.zeros(L, bool)
        mask[start:start + n_block] = True
        cap = np.where(mask, true0 - depth * np.abs(true0), np.inf)
        proposal = np.zeros(L)
        for head, model in models.items():
            restore = memoize_params(model)
            fn = community_fn(model, [(c, to_ctx(a, dtype)) for c, a in members], dtype)
            p0 = fn(proposal[None])[0]
            u, feas, sat, trace = traced_least_feasible(fn, cap, mask, proposal, u_bar, cfg_tol)
            ref = floor_mod.least_feasible(fn, cap, mask, proposal, u_bar, tol=cfg_tol) if i < args.library_check else None
            mx = np.array([s["max_excess"] for s in trace])
            inc = np.diff(mx)
            active_sets = [set(s["active"]) for s in trace]
            reentries, osc_slots = 0, set()
            for s in range(L):
                seq = [s in a for a in active_sets]
                left = False
                for k in range(1, len(seq)):
                    if seq[k - 1] and not seq[k]:
                        left = True
                    elif left and seq[k]:
                        reentries += 1
                        osc_slots.add(s)
                        left = False
            final_power = fn(u[None])[0]
            excess = np.where(mask, final_power - cap, np.nan)
            raised_free = (u > 1e-9) & ~sat
            slack = raised_free & (excess < -args.slack_kw)
            reduction = least_check(fn, u, cap, mask, proposal, cfg_tol)
            out[head].append({
                "t": int(t), "members": int(sum(len(a["desc"]) for _, a in members)), "block": [start, start + n_block],
                "depth": depth, "initial_max_excess_kw": float(np.max(np.where(mask, p0 - cap, -np.inf))),
                "sweeps": len(trace) - 1, "feasible": feas, "saturated": int(sat.sum()),
                "regime": regime, "hit_max_sweeps": len(trace) - 1 >= 200,
                "matches_library": None if ref is None else bool(np.allclose(u, ref.surcharge, atol=1e-9) and ref.feasible == feas),
                "max_excess_by_sweep": mx.tolist(),
                "max_excess_nonincreasing": bool(np.all(inc <= 1e-6)),
                "max_excess_increases": int(np.sum(inc > 1e-6)), "largest_increase_kw": float(max(inc.max(initial=0.0), 0.0)),
                "active_reentries": reentries, "oscillating_slots": len(osc_slots),
                "raised_slots": int((u > 1e-9).sum()), "slack_raised_slots": int(slack.sum()),
                "slack_kw_total": float(-np.nansum(np.where(slack, excess, 0.0))),
                "lowerable_slots": int(np.sum(reduction > args.lower_eps)),
                "max_lowerable_surcharge": float(reduction.max(initial=0.0)),
                "sum_lowerable_surcharge": float(reduction.sum()),
                "surcharge_sum": float(u.sum()), "surcharge": u.tolist(),
            })
            restore()
        print(f"  floor t={t} done", flush=True)
    summary = {}
    groups = {f"{h}|{g}": [r for r in rows if g == "all" or r["regime"] == g] for h, rows in out.items() for g in ("all", "A", "B")}
    for head, rows in groups.items():
        if not rows:
            continue
        def frac(k):
            return float(np.mean([r[k] for r in rows]))
        summary[head] = {
            "contexts": len(rows),
            "feasible_share": frac("feasible"),
            "matches_library": [r["matches_library"] for r in rows if r["matches_library"] is not None],
            "hit_max_sweeps": int(sum(r["hit_max_sweeps"] for r in rows)),
            "sweeps_mean": frac("sweeps"), "sweeps_max": int(max(r["sweeps"] for r in rows)),
            "saturated_slots_mean": frac("saturated"),
            "max_excess_nonincreasing_share": frac("max_excess_nonincreasing"),
            "contexts_with_excess_increase": int(sum(r["max_excess_increases"] > 0 for r in rows)),
            "largest_increase_kw_max": float(max(r["largest_increase_kw"] for r in rows)),
            "contexts_with_reentry": int(sum(r["active_reentries"] > 0 for r in rows)),
            "reentries_total": int(sum(r["active_reentries"] for r in rows)),
            "contexts_with_slack_raised_slot": int(sum(r["slack_raised_slots"] > 0 for r in rows)),
            "contexts_with_lowerable_slot": int(sum(r["lowerable_slots"] > 0 for r in rows)),
            "lowerable_slots_total": int(sum(r["lowerable_slots"] for r in rows)),
            "max_lowerable_surcharge": float(max(r["max_lowerable_surcharge"] for r in rows)),
            "mean_sum_lowerable_over_sum_u": float(np.mean([r["sum_lowerable_surcharge"] / max(r["surcharge_sum"], 1e-9) for r in rows])),
            "surcharge_sum_mean": frac("surcharge_sum"),
        }
    return {"summary": summary, "contexts": out}


# ------------------------------------------------------------------ report
def markdown(report) -> str:
    a = report["args"]
    lines = [f"# GS audit ({a['config']})", "",
             f"u_bar = {report['u_bar']}, window H = {a['window']} of L = {report['length']}; contexts per class <= {a['contexts']} "
             f"(held out: seeds {a['test_seeds']} or day % {a['test_day_mod']} == {a['test_day_rem']}); "
             f"base vectors per family per context: {a['bases']} (full: 1); steps {a['steps']}; "
             f"tol = {a['tol_rel']} x class scale on the change for one step; dtype {a['dtype']}.", "",
             "Shares are over (base vector, slot t) for own and (base, t, s != t) for cross; magnitudes are the violating changes (kW) for one step.", ""]
    h_ref = str(a["steps"][len(a["steps"]) // 2])
    for head, classes in report["audit"].items():
        lines += [f"## {head}  (step {h_ref})", "",
                  "| class | family | own viol % | cross viol % | base w/ any viol % | own viol mean / p95 / max kW | cross viol mean / p95 / max kW | cross max / scale | mean abs own kW |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for cls, fams in classes.items():
            for f, by in fams.items():
                s = by[h_ref]
                ov, cv = s["own_violation"], s["cross_violation"]
                lines.append(f"| {cls} | {f} | {100 * s['own_violation_share']:.2f} | {100 * s['cross_violation_share']:.2f} | "
                             f"{100 * s['base_any_violation_share']:.1f} | {ov['mean_kw']:.3g} / {ov['p95_kw']:.3g} / {ov['max_kw']:.3g} | "
                             f"{cv['mean_kw']:.3g} / {cv['p95_kw']:.3g} / {cv['max_kw']:.3g} | {cv['max_rel']:.3g} | {s['own_mean_abs_kw']:.3g} |")
        lines += ["", f"Step sensitivity ({head}, family all): own / cross violation %", "",
                  "| class | " + " | ".join(f"h={h}" for h in a["steps"]) + " |", "|---|" + "---|" * len(a["steps"])]
        for cls, fams in classes.items():
            cells = [f"{100 * fams['all'][str(h)]['own_violation_share']:.2f} / {100 * fams['all'][str(h)]['cross_violation_share']:.2f}"
                     for h in a["steps"]]
            lines.append(f"| {cls} | " + " | ".join(cells) + " |")
        lines.append("")
    if report.get("floor"):
        lines += ["## Jacobi floor iteration on the community sum", "",
                  f"{a['floor_contexts']} contexts, seed {a['floor_seed']}, days {a['floor_days']}; cap = (1 - d) x true zero-surcharge community load, "
                  f"regime A (even contexts): d in {a['cap_depth']}, block of {a['block_slots']} slots; regime B (odd): d in {a['cap_depth_b']}, "
                  f"block of {a['block_slots_b']} slots; blocks inside the window; tol {report['floor_tol']} kW. "
                  "'lowerable': a raised slot whose own surcharge can be cut by > "
                  f"{a['lower_eps']} with no masked slot getting worse than max(its final excess, tol) (non-least result; impossible under GS).", "",
                  "| head / regime | n | feasible % | hit max sweeps | sweeps mean / max | max-excess nonincreasing % | ctx w/ excess increase | ctx w/ active-set re-entry (total) | "
                  "ctx w/ lowerable raised slot (slots) | max lowerable u | mean lowerable share of sum u |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for head, s in report["floor"]["summary"].items():
            lines.append(f"| {head} | {s['contexts']} | {100 * s['feasible_share']:.0f} | {s['hit_max_sweeps']} | {s['sweeps_mean']:.1f} / {s['sweeps_max']} | "
                         f"{100 * s['max_excess_nonincreasing_share']:.0f} | {s['contexts_with_excess_increase']} | "
                         f"{s['contexts_with_reentry']} ({s['reentries_total']}) | {s['contexts_with_lowerable_slot']} ({s['lowerable_slots_total']}) | "
                         f"{s['max_lowerable_surcharge']:.3f} | {s['mean_sum_lowerable_over_sum_u']:.3f} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="repo whose src/ctraj and scripts/train_interface.py are used")
    p.add_argument("--config", default=None, help="default: <root>/configs/traj.yaml")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--data", nargs="+", required=True, help="probe file globs (quote them)")
    p.add_argument("--out", required=True)
    p.add_argument("--contexts", type=int, default=300)
    p.add_argument("--bases", type=int, default=2)
    p.add_argument("--steps", type=float, nargs="+", default=[0.01, 0.02, 0.05])
    p.add_argument("--tol-rel", type=float, default=1e-3)
    p.add_argument("--tol-rels", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2])
    p.add_argument("--test-seeds", type=int, nargs="*", default=[4])
    p.add_argument("--test-day-mod", type=int, default=5)
    p.add_argument("--test-day-rem", type=int, default=2)
    p.add_argument("--floor-contexts", type=int, default=50)
    p.add_argument("--floor-seed", type=int, default=4)
    p.add_argument("--floor-days", type=int, nargs=2, default=[152, 244])
    p.add_argument("--block-slots", type=int, nargs=2, default=[16, 24])
    p.add_argument("--cap-depth", type=float, nargs=2, default=[0.10, 0.30])
    p.add_argument("--block-slots-b", type=int, nargs=2, default=[8, 16], help="second (milder) cap regime, every other context")
    p.add_argument("--cap-depth-b", type=float, nargs=2, default=[0.05, 0.15])
    p.add_argument("--library-check", type=int, default=4, help="contexts on which the traced iteration is compared with floor.least_feasible")
    p.add_argument("--floor-heads", nargs="*", default=["free", "pools"])
    p.add_argument("--slack-kw", type=float, default=1.0)
    p.add_argument("--lower-eps", type=float, default=0.01, help="$/kWh: a raised slot lowerable by more than this is not least")
    p.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    root = Path(args.root).resolve()
    ti = import_root(root)
    from ctraj.config import load_config  # noqa: PLC0415
    from ctraj.method import dataset, floor, probes  # noqa: PLC0415
    from ctraj.method.interface import load_interface  # noqa: PLC0415

    args.config = str(Path(args.config).resolve() if args.config else root / "configs" / "traj.yaml")
    config = load_config(args.config)
    args.window = config.window
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    models = {}
    for path in args.models:
        m = load_interface(path).to(dtype)
        name = m.response_head
        models[name if name not in models else f"{name}_{len(models)}"] = m
    first = next(iter(models.values()))
    cfg_ubar = float(config.section("interface")["surcharge_cap"])
    if abs(first.u_bar - cfg_ubar) > 1e-9:
        print(f"warning: model u_bar {first.u_bar} != config surcharge_cap {cfg_ubar}; using the model's", flush=True)
    assert config.horizon == first.length

    data = load_records(args.data, first.descriptor_dims, dataset)
    started = time.time()
    rng = np.random.default_rng(args.seed)
    held = {}
    for cls, arrays in data.items():
        mask = np.isin(arrays["seed"], args.test_seeds)
        if args.test_day_mod:
            mask |= (arrays["t"] // 96) % args.test_day_mod == args.test_day_rem
        idx = np.flatnonzero(mask)
        idx = np.sort(rng.choice(idx, size=min(args.contexts, idx.size), replace=False))
        held[cls] = subset(arrays, idx)
    ti.add_exogenous(held, config)
    print({c: len(a["desc"]) for c, a in held.items()}, flush=True)

    report = {"args": vars(args), "u_bar": first.u_bar, "length": first.length,
              "class_scale_kw": {c: first.scale(c) for c in held}, "held_out_counts": {c: len(a["desc"]) for c, a in held.items()},
              "audit": {}}
    for head, model in models.items():
        report["audit"][head] = {}
        for cls, arrays in held.items():
            rng_c = np.random.default_rng(args.seed + 1000 + sum(map(ord, cls)))   # same base vectors for every head
            report["audit"][head][cls] = audit_class(model, cls, arrays, args, probes, dtype, rng_c)
            s = report["audit"][head][cls]["all"][str(args.steps[0])]
            print(f"{head:6s} {cls:12s} own {100 * s['own_violation_share']:.2f}% cross {100 * s['cross_violation_share']:.2f}% "
                  f"({time.time() - started:.0f}s)", flush=True)

    floor_models = {h: m for h, m in models.items() if h in args.floor_heads}
    if floor_models and args.floor_contexts > 0:
        fdata = {}
        for cls, arrays in data.items():
            day = arrays["t"] // 96
            sel = (arrays["seed"] == args.floor_seed) & (day >= args.floor_days[0]) & (day < args.floor_days[1])
            fdata[cls] = subset(arrays, np.flatnonzero(sel))
        fdata = {c: a for c, a in fdata.items() if len(a["desc"])}
        ti.add_exogenous(fdata, config)
        cfg_tol = float(config.section("floor")["tol_kw"])
        report["floor_tol"] = cfg_tol
        report["floor"] = floor_study(floor_models, fdata, args, floor, dtype, cfg_tol)
    report["seconds"] = time.time() - started

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gs_audit.json").write_text(json.dumps(report, indent=1, default=float))
    (out / "summary.md").write_text(markdown(report))
    print(f"wrote {out} ({report['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
