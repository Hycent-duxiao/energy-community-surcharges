"""Structured trajectory response, for numpy or torch arrays; welfare from the response alone.

Given member parameters (produced by the learned interface) and an announced
surcharge vector ``u`` of length L, the member's power trajectory is

    P_s(u) = G_s(u_s) + c_s(u_{<=s}) / dt + F * pi_s(u) / dt

* give-up   G_s: baseline minus K sigmoid cliffs in the own-slot surcharge;
* deferral  c_s: a causal chain; deferred energy is carried to later slots;
* logit     pi_s: anticipatory reallocation of F kWh across slots and an
  outside option (consumption beyond the horizon at zero surcharge).

Parameters with ``pool_*`` entries replace the logit by G capped energy pools (mixture of
behaviours): pool g places a fixed energy E_g into the slots,

    p_gs(u) = clip(slope_g (lam_g + ref_gs - u_s), 0, cap_gs),   lam_g: sum_s p_gs dt = E_g,

i.e. it water-fills toward cheap slots under per-slot power caps. One budget and separable slots
make it gross-substitutes also where caps bind.

Parameters with ``corr_*`` entries add the EV corridor pool: the plugged-in
cars' energy moved around the published plan inside the cumulative corridor lo <= sum_{s<=k} p_s dt <= hi
and per-slot caps (``corridor_solve``: exact; gross substitutes because the constraint family is laminar).
Optional ``pool_gain`` (...,G) / ``corr_gain`` (...) >= 0 scale the price a pool sees (online calibration).

Each part has nonpositive own-price and nonnegative cross-price derivatives, so
the sum satisfies gross substitutes by construction.

Parameter shapes (leading batch dims ``...`` broadcast with ``u``'s):
  r (...,L)  a, tau, w (...,L,K)  m, delta, kappa, omega (...,L)
  F, theta0, beta (...,)  theta (...,L)
  pool_cap, pool_ref (...,G,L)  pool_slope, pool_energy (...,G)
  corr_plan, corr_lo, corr_hi, corr_cap, corr_slope (...,L)  corr_out_slope (...,)
  carry_cap (...,L) >= 0 (optional): bound on the energy the deferral chain carries out of each slot
All are expected to already satisfy their domains (a, w, m, omega, F, beta > 0;
delta in [0, 1]); the interface network enforces that.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

POOL_NAMES = ("pool_cap", "pool_ref", "pool_slope", "pool_energy")
PARAM_NAMES = ("r", "a", "tau", "w", "m", "delta", "kappa", "omega", "F", "theta0", "theta", "beta")


class _NumpyOps:
    @staticmethod
    def sigmoid(x):
        return 0.5 * (1.0 + np.tanh(0.5 * x))

    @staticmethod
    def softplus(x):
        return np.logaddexp(0.0, x)

    @staticmethod
    def logsumexp(x, axis):
        peak = np.max(x, axis=axis, keepdims=True)
        return np.squeeze(peak, axis=axis) + np.log(np.sum(np.exp(x - peak), axis=axis))

    @staticmethod
    def stack(items, axis):
        return np.stack(items, axis=axis)

    @staticmethod
    def concat(items, axis):
        return np.concatenate(items, axis=axis)

    @staticmethod
    def zeros_like(x):
        return np.zeros_like(x)

    @staticmethod
    def minimum(x, y):
        return np.minimum(x, y)

    @staticmethod
    def broadcast_to(x, shape):
        return np.broadcast_to(np.asarray(x, dtype=float), shape)


class _TorchOps:
    def __init__(self):
        import torch
        import torch.nn.functional as functional

        self.torch = torch
        self.functional = functional

    def sigmoid(self, x):
        return self.torch.sigmoid(x)

    def softplus(self, x):
        return self.functional.softplus(x)

    def logsumexp(self, x, axis):
        return self.torch.logsumexp(x, dim=axis)

    def stack(self, items, axis):
        return self.torch.stack(items, dim=axis)

    def concat(self, items, axis):
        return self.torch.cat(items, dim=axis)

    def zeros_like(self, x):
        return self.torch.zeros_like(x)

    def minimum(self, x, y):
        return self.torch.minimum(x, y)

    def broadcast_to(self, x, shape):
        return self.torch.as_tensor(x).expand(shape)


_TORCH_OPS: _TorchOps | None = None


def ops_for(x: Any):
    global _TORCH_OPS
    if type(x).__module__.startswith("torch"):
        if _TORCH_OPS is None:
            _TORCH_OPS = _TorchOps()
        return _TORCH_OPS
    return _NumpyOps


_TRAILING = {"r": 1, "a": 2, "tau": 2, "w": 2, "m": 1, "delta": 1, "kappa": 1, "omega": 1,
             "F": 0, "theta0": 0, "theta": 1, "beta": 0,
             "pool_cap": 2, "pool_ref": 2, "pool_slope": 1, "pool_energy": 1, "pool_gain": 1,
             "pool_tilt": 2, "pool_out_cap": 1, "pool_out_ref": 1,
             "corr_plan": 1, "corr_lo": 1, "corr_hi": 1, "corr_cap": 1, "corr_slope": 1, "corr_out_slope": 0,
             "corr_gain": 0, "carry_cap": 1}
CORRIDOR_NAMES = ("corr_plan", "corr_lo", "corr_hi", "corr_cap", "corr_slope", "corr_out_slope")


def _broadcast(ops, params: Mapping[str, Any], u: Any):
    """Broadcast every parameter and ``u`` to one common leading batch shape."""
    shapes = [tuple(u.shape[:-1])]
    present = {name: k for name, k in _TRAILING.items() if name in params}
    for name, k in present.items():
        shape = tuple(params[name].shape)
        shapes.append(shape[: len(shape) - k])
    batch = tuple(np.broadcast_shapes(*shapes))
    out = {}
    for name, k in present.items():
        x = params[name]
        shape = tuple(x.shape)
        out[name] = ops.broadcast_to(x, batch + shape[len(shape) - k:])
    return out, ops.broadcast_to(u, batch + tuple(u.shape[-1:]))



def _deferral_fraction(ops, u, delta, kappa, omega):
    s0 = ops.sigmoid(-kappa / omega)
    return delta * (ops.sigmoid((u - kappa) / omega) - s0) / (1.0 - s0)


def _deferral_chain(torch, m, d):
    """available_s = m_s + carried_{s-1}, carried_s = available_s d_s along the window; also the energy carried out of it."""
    global _CHAIN
    if _CHAIN is None:
        class Chain(torch.autograd.Function):
            @staticmethod
            def forward(ctx, m, d):
                m_s, d_s, out, carried = m.unbind(-1), d.unbind(-1), [], None
                for s in range(len(m_s)):
                    out.append(m_s[s] if carried is None else m_s[s] + carried)
                    carried = out[-1] * d_s[s]
                out = torch.stack(out, -1)
                ctx.save_for_backward(out, d)
                return out, carried

            @staticmethod
            def backward(ctx, g_out, g_carried):
                out, d = ctx.saved_tensors
                g_s, d_s, grad, back = g_out.unbind(-1), d.unbind(-1), [], g_carried
                carry = []                                    # gradient of what is carried out of slot s
                for s in range(len(g_s) - 1, -1, -1):
                    carry.append(back)
                    back = torch.addcmul(g_s[s], back, d_s[s])
                    grad.append(back)
                return torch.stack(grad[::-1], -1), torch.stack(carry[::-1], -1) * out
        _CHAIN = Chain
    return _CHAIN.apply(m, d)


_CHAIN = None


def response(params: Mapping[str, Any], u: Any, dt: float = 0.25) -> dict[str, Any]:
    """Power trajectory (kW) and its parts for surcharge vector(s) ``u`` (..., L)."""
    ops = ops_for(u)
    params, u = _broadcast(ops, params, u)
    r, a, tau, w = params["r"], params["a"], params["tau"], params["w"]
    cliff = ops.sigmoid((u[..., None] - tau) / w)                 # (..., L, K)
    giveup_kw = (a * (cliff - ops.sigmoid(-tau / w))).sum(-1)       # curtailed vs u=0
    level = r + (a * (1.0 - cliff)).sum(-1)                         # G_s(u_s)

    m, delta, kappa, omega = params["m"], params["delta"], params["kappa"], params["omega"]
    d = _deferral_fraction(ops, u, delta, kappa, omega)            # (..., L)
    carried = None
    consumed, available = [], []
    carry_cap = params.get("carry_cap")      # optional bound on the energy carried out of each slot (kWh)
    if carry_cap is None and ops is not _NumpyOps:             # torch: the same recursion with its gradient written out
        available, carried = _deferral_chain(ops.torch, m, d)
        consumed = available * (1.0 - d)
    else:
        for s in range(u.shape[-1]):
            avail = m[..., s] if carried is None else m[..., s] + carried
            available.append(avail)
            if carry_cap is None:
                consumed.append(avail * (1.0 - d[..., s]))
                carried = avail * d[..., s]
            else:                                 # c_s = A_s - min(A_s d_s, cap_s): still GS and ALD
                carried = ops.minimum(avail * d[..., s], carry_cap[..., s])
                consumed.append(avail - carried)
        consumed = ops.stack(consumed, -1)
        available = ops.stack(available, -1)

    if "pool_cap" in params:
        u_pool = u if "pool_gain" not in params else u[..., None, :] * params["pool_gain"][..., None]
        if "pool_tilt" in params or "pool_out_cap" in params:
            pool_kw = _pool_power_general(ops, params, u_pool if "pool_gain" in params else u_pool[..., None, :], dt)
        else:
            pool_kw = _pool_power(u_pool, params["pool_cap"], params["pool_ref"], params["pool_slope"], params["pool_energy"] / dt,
                                  gained="pool_gain" in params)
        moved = {"pool_kw": pool_kw}
        moved_kw = pool_kw.sum(-2)
    else:
        F, theta0, theta, beta = params["F"], params["theta0"], params["theta"], params["beta"]
        logits = theta - beta[..., None] * u
        joint = ops.concat([theta0[..., None], logits], -1)
        share = _softmax_tail(ops, joint)
        moved_kw = F[..., None] * share / dt
        moved = {"logit_kw": moved_kw, "logit_share": share}
    if "corr_plan" in params:
        u_corr = u if "corr_gain" not in params else u * params["corr_gain"][..., None]
        corridor_kw = corridor_power(u_corr, *(params[k] for k in CORRIDOR_NAMES), dt=dt)
        moved["corridor_kw"] = corridor_kw
        moved_kw = moved_kw + corridor_kw

    total = level + consumed / dt + moved_kw
    return {
        "power": total,
        "level": level,
        "giveup_kw": giveup_kw,
        "deferral_kw": consumed / dt,
        "available_kwh": available,
        "deferral_fraction": d,
        "carry_out_kwh": carried,
        **moved,
    }


def _pool_power(u, cap, ref, slope, budget, iterations: int = 30, gained: bool = False):
    """(..., G, L) power of the capped pools; ``budget`` (..., G) is each pool's energy / dt, in
    (0, sum of its caps). Bisection brackets the pool's water level; one Newton step then makes it
    exact (the sum is piecewise linear in the level) and, in torch, carries the implicit gradient.
    ``gained``: ``u`` is already per pool (..., G, L) (online calibration scales each pool's price)."""
    gap = ref - (u if gained else u[..., None, :])
    slope = slope[..., None]
    if type(u).__module__.startswith("torch"):
        import torch

        with torch.no_grad():
            # a pool whose gate weight underflowed has slope = cap = 0 (no power at any level): keep its
            # bracket finite instead of 0/0 = NaN (float32 softmax underflow)
            lo = (-gap).amin(-1, keepdim=True)
            hi = torch.where(slope > 0, cap / slope - gap, -gap).amax(-1, keepdim=True)
            for _ in range(iterations):
                mid = 0.5 * (lo + hi)
                low = torch.minimum((slope * (mid + gap)).clamp_min(0.0), cap).sum(-1, keepdim=True) < budget[..., None]
                lo, hi = torch.where(low, mid, lo), torch.where(low, hi, mid)
            level = 0.5 * (lo + hi)
            x = slope * (level + gap)
            rate = (slope * ((x > 0) & (x < cap))).sum(-1, keepdim=True)
            step = torch.where(rate > 0, 1.0 / rate.clamp_min(1e-12), torch.zeros_like(rate))
        power = torch.minimum((slope * (level + gap)).clamp_min(0.0), cap)
        level = level + (budget[..., None] - power.sum(-1, keepdim=True)) * step
        return torch.minimum((slope * (level + gap)).clamp_min(0.0), cap)
    # numpy: safeguarded Newton on the pools not yet solved (a few steps: the sum is piecewise linear)
    cap, slope, gap = np.broadcast_arrays(cap, slope, gap)
    shape = gap.shape
    cap, slope, gap = (x.reshape(-1, shape[-1]) for x in (cap, slope, gap))
    budget = np.broadcast_to(budget, shape[:-1]).reshape(-1)
    slope = slope[:, :1]
    lo = np.min(-gap, -1)
    hi = np.max(np.divide(cap, slope, out=np.zeros_like(cap), where=slope > 0) - gap, -1)
    level, todo = 0.5 * (lo + hi), np.arange(len(budget))
    out = np.empty(gap.shape)
    c, k, g, b, a, z, x = cap, slope, gap, budget, lo, hi, level
    for step in range(60):
        raw = k * (x[:, None] + g)
        power = np.minimum(np.maximum(raw, 0.0), c)
        miss = b - power.sum(-1)
        rate = k[:, 0] * np.count_nonzero((raw > 0) & (raw < c), axis=-1)
        done = np.abs(miss) <= 1e-12 * (1.0 + b)
        if step == 59:
            done[:] = True
        if done.any():
            out[todo[done]] = power[done]
            if done.all():
                break
            on = ~done
            todo, c, k, g, b, a, z, x, miss, rate = (v[on] for v in (todo, c, k, g, b, a, z, x, miss, rate))
        a, z = np.where(miss > 0, x, a), np.where(miss > 0, z, x)
        newton = x + miss / np.maximum(rate, 1e-12)
        x = np.where((rate > 0) & (newton > a) & (newton < z), newton, 0.5 * (a + z))
    return out.reshape(shape)


# ------------------------------------------------------------------ corridor (anchored) pool
def _pool_power_general(ops, params: Mapping[str, Any], u, dt: float, iterations: int = 40):
    """Pools with two relaxations, each optional. ``pool_tilt`` (..., G, L): a pool's slope differs between slots.
    ``pool_out_cap`` / ``pool_out_ref`` (..., G): part of the pool's energy may leave the window, into a place that never
    carries a surcharge, so its total falls as prices rise. Both keep every sign rule: this is still one water level per pool
    over increasing functions of (level - price), here with one more, unpriced slot whose power is dropped. ``u`` (..., G or 1, L)."""
    cap, ref = params["pool_cap"], params["pool_ref"]
    slope = params["pool_slope"][..., None] * (params["pool_tilt"] if "pool_tilt" in params else ops.zeros_like(cap) + 1.0)
    gap = ref - u
    if "pool_out_cap" in params:
        cap = ops.concat([cap, params["pool_out_cap"][..., None]], -1)
        gap = ops.concat([gap, params["pool_out_ref"][..., None]], -1)
        slope = ops.concat([slope, params["pool_slope"][..., None]], -1)
    budget = params["pool_energy"][..., None] / dt
    is_torch = type(u).__module__.startswith("torch")
    if is_torch:
        import torch
        with torch.no_grad():
            level = _level_by_sorting(torch, cap, slope, gap, budget)
            x = slope * (level + gap)
            rate = (slope * ((x > 0) & (x < cap))).sum(-1, keepdim=True)
            step = torch.where(rate > 0, 1.0 / rate.clamp_min(1e-12), torch.zeros_like(rate))
        power = torch.minimum((slope * (level + gap)).clamp_min(0.0), cap)          # one Newton step: exact, and the implicit gradient
        level = level + (budget - power.sum(-1, keepdim=True)) * step
        power = torch.minimum((slope * (level + gap)).clamp_min(0.0), cap)
    else:
        cap, slope, gap = np.broadcast_arrays(cap, slope, gap)
        shape = gap.shape
        power = _newton_pools(*(x.reshape(-1, shape[-1]) for x in (cap, slope, gap)),
                              np.broadcast_to(budget[..., 0], shape[:-1]).reshape(-1)).reshape(shape)
    return power[..., : u.shape[-1]]


def _newton_pools(cap, slope, gap, budget):
    """(N, L) power of N pools with a slope per slot: safeguarded Newton on the pools not yet solved, as in ``_pool_power``."""
    lo = np.min(-gap, -1)
    hi = np.max(np.divide(cap, slope, out=np.zeros_like(cap), where=slope > 0) - gap, -1)
    out, todo = np.empty(gap.shape), np.arange(len(budget))
    c, k, g, b, a, z, x = cap, slope, gap, budget, lo, hi, 0.5 * (lo + hi)
    for step in range(80):
        raw = k * (x[:, None] + g)
        power = np.minimum(np.maximum(raw, 0.0), c)
        miss = b - power.sum(-1)
        rate = (k * ((raw > 0) & (raw < c))).sum(-1)
        done = np.abs(miss) <= 1e-12 * (1.0 + b)
        if step == 79:
            done[:] = True
        if done.any():
            out[todo[done]] = power[done]
            if done.all():
                break
            on = ~done
            todo, c, k, g, b, a, z, x, miss, rate = (v[on] for v in (todo, c, k, g, b, a, z, x, miss, rate))
        a, z = np.where(miss > 0, x, a), np.where(miss > 0, z, x)
        newton = x + miss / np.maximum(rate, 1e-12)
        x = np.where((rate > 0) & (newton > a) & (newton < z), newton, 0.5 * (a + z))
    return out


def _level_by_sorting(torch, cap, slope, gap, budget):
    """The level ``_water_level`` closes in on, in one go: the power held is piecewise linear in the level, so its bends are
    sorted, the power at each bend added up, and the level read off between the two bends around ``budget`` (float64)."""
    cap, slope, gap = torch.broadcast_tensors(cap.double(), slope.double(), gap.double())
    start, on = -gap, slope > 0
    end = torch.where(on, cap / torch.where(on, slope, 1.0), 0.0) + start
    at, order = torch.sort(torch.cat([start, end], -1), -1)
    rate = torch.cumsum(torch.cat([slope, -slope], -1).gather(-1, order), -1)[..., :-1].clamp_min(0.0)
    held = torch.cumsum(rate * torch.diff(at, dim=-1), -1)                    # at bends 1, 2, ..; 0 at bend 0
    k = (held < budget).sum(-1, keepdim=True).clamp_max(held.shape[-1] - 1)      # the bend before the level
    before = torch.where(k > 0, held.gather(-1, (k - 1).clamp_min(0)), 0.0)
    left, right, r = at.gather(-1, k), at.gather(-1, k + 1), rate.gather(-1, k)
    level = left + torch.where(r > 0, (budget - before) / torch.where(r > 0, r, 1.0), 0.0)
    return torch.minimum(torch.maximum(level, left), right).to(torch.get_default_dtype() if budget.dtype != torch.float64 else torch.float64)


def _water_level(xp, cap, slope, gap, budget, iterations: int):
    """Bracket of the level where the capped pool holds ``budget``, halved ``iterations`` times (numpy or torch)."""
    keep = {"keepdim": True} if xp is not np else {"keepdims": True}
    lo = xp.amin(-gap, -1, **keep)
    full = xp.where(slope > 0, cap / xp.where(slope > 0, slope, xp.ones_like(slope)) - gap, -gap)
    hi = xp.amax(full, -1, **keep)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        x = slope * (mid + gap)
        low = xp.minimum(xp.where(x > 0, x, xp.zeros_like(x)) if xp is np else x.clamp_min(0.0), cap).sum(-1, **keep) < budget
        lo, hi = xp.where(low, mid, lo), xp.where(low, hi, mid)
    return 0.5 * (lo + hi)


def corridor_solve(u, plan, lo, hi, cap, slope, out_slope, dt: float) -> dict[str, np.ndarray]:
    """Exact minimiser of the corridor pool (numpy, float64, rows (N, L)):

        min_e  sum_s [ u_s e_s + (e_s - e0_s)^2 / (2 kappa_s) ]          e_s = p_s dt (kWh), e0 = plan dt
        s.t.   0 <= e_s <= cap_s dt,   lo_k <= sum_{s<=k} e_s <= hi_k,   sum_s e_s + e_out = E0 = sum_s e0_s,
               0 <= e_out <= E0 - lo_{L-1}    (outside leaf: energy left for after the window, price 0)

    with kappa = slope dt. The constraint family (prefixes, singletons) is laminar: a caterpillar network
    (node k holds the energy not yet charged, R_k; leaf k takes e_k; the arc to node k+1 is bounded by the
    corridor). Its demand at water level ``lam`` is computed backward, D_k(lam) = leaf_k(lam) +
    clip(D_{k+1}(lam), corridor), on every breakpoint (all piecewise linear, so interpolation is exact),
    then the levels forward: the level stays the same along the chain until a corridor arc binds.
    The plan is always made feasible (corridor widened to contain it, caps raised to it), so u = 0 gives
    e = e0 exactly. Returns ``energy`` (N, L+1; last = outside), ``level`` (N, L+1), ``cut`` (N, L: arc
    after slot k binds), ``capacity`` (N, L+1) and ``kappa`` (N, L+1)."""
    u, plan, lo, hi, cap, slope = (np.asarray(x, dtype=float) for x in (u, plan, lo, hi, cap, slope))
    out_slope = np.asarray(out_slope, dtype=float)
    N, L = u.shape
    e0 = np.concatenate([plan * dt, np.zeros((N, 1))], 1)
    cum0 = np.cumsum(e0[:, :L], 1)
    total = cum0[:, -1]
    hi, lo = np.maximum(hi, cum0), np.minimum(lo, cum0)
    r_lo = np.maximum(total[:, None] - hi, 0.0)              # bounds of the energy still to charge after slot k
    r_hi = total[:, None] - lo
    cap_e = np.concatenate([np.maximum(cap * dt, e0[:, :L]), r_hi[:, -1:]], 1)
    kappa = np.concatenate([slope, out_slope[:, None]], 1) * dt
    price = np.concatenate([u, np.zeros((N, 1))], 1)

    def leaf(k, lam):
        lam = lam if lam.ndim == 2 else lam[:, None]
        out = np.clip(e0[:, k, None] + kappa[:, k, None] * (lam - price[:, k, None]), 0.0, cap_e[:, k, None])
        return out if out.shape[1] > 1 else out[:, 0]

    rows = np.arange(N)

    def evaluate(grid, value, lam):
        """D(lam) of a piecewise-linear nondecreasing D known on ``grid`` (all its breakpoints)."""
        left = grid <= lam[:, None]
        a = np.argmax(np.where(left, grid, -np.inf), 1)
        b = np.argmin(np.where(left, np.inf, grid), 1)
        ga, gb, va, vb = grid[rows, a], grid[rows, b], value[rows, a], value[rows, b]
        width = gb - ga
        mid = va + (vb - va) * np.divide(lam - ga, width, out=np.zeros(N), where=width > 0)
        return np.where(~left.any(1), vb, np.where(left.all(1), va, mid))

    def invert(grid, value, target):
        """A level with D(level) = target (the nearest end of the grid when out of range)."""
        below = value < target[:, None]
        a = np.argmax(np.where(below, grid, -np.inf), 1)
        b = np.argmin(np.where(below, np.inf, grid), 1)
        ga, gb, va, vb = grid[rows, a], grid[rows, b], value[rows, a], value[rows, b]
        rise = vb - va
        mid = ga + (gb - ga) * np.divide(target - va, rise, out=np.zeros(N), where=rise > 0)
        return np.where(~below.any(1), gb, np.where(below.all(1), ga, mid))

    with np.errstate(divide="ignore", invalid="ignore"):
        grid = np.concatenate([price - e0 / kappa, price + (cap_e - e0) / kappa], 1)
    grid = np.nan_to_num(grid, nan=0.0, posinf=1e9, neginf=-1e9)
    value = leaf(L, grid)                                    # D_L on the grid
    stored = [None] * (L + 1)
    binds = np.zeros(L, dtype=bool)                          # can the corridor arc after slot k bind in any row?
    for k in range(L - 1, -1, -1):                           # D_k from D_{k+1}
        bottom, top = value.min(1), value.max(1)
        binds[k] = np.any((r_lo[:, k] > bottom) | (r_hi[:, k] < top))
        bounds = [b for b in (r_lo[:, k], r_hi[:, k]) if np.any((b > bottom) & (b < top))]
        if bounds:                                           # its breakpoints join the grid (D there = the bound)
            new = np.stack([invert(grid, value, b) for b in bounds], 1)
            new_value = np.stack([np.clip(b, bottom, top) for b in bounds], 1)
            grid, value = np.concatenate([grid, new], 1), np.concatenate([value, new_value], 1)
        stored[k + 1] = (grid, value)
        value = leaf(k, grid) + (np.clip(value, r_lo[:, k, None], r_hi[:, k, None]) if binds[k] else value)
    stored[0] = (grid, value)

    level = np.empty((N, L + 1))
    cut = np.zeros((N, L), dtype=bool)
    lam = invert(grid, value, total)
    for k in range(L):
        level[:, k] = lam
        if not binds[k]:
            continue
        want = evaluate(*stored[k + 1], lam)
        flow = np.clip(want, r_lo[:, k], r_hi[:, k])
        cut[:, k] = flow != want
        if cut[:, k].any():
            lam = np.where(cut[:, k], invert(*stored[k + 1], flow), lam)
    level[:, L] = lam
    energy = np.clip(e0 + kappa * (level - price), 0.0, cap_e)
    return {"energy": energy, "level": level, "cut": cut, "capacity": cap_e, "kappa": kappa, "plan": e0}


def corridor_power(u, plan, lo, hi, cap, slope, out_slope, dt: float = 0.25):
    """(..., L) power (kW) of the corridor pool for numpy or torch inputs (broadcast already).

    numpy: the exact solver. torch: the solver on detached float64 copies fixes which slots are free,
    at zero or at their cap and where the corridor binds; each stretch between binding points is then a
    plain capped pool with known energy, whose level is written out in closed form, so gradients reach
    the slopes and caps (and u) exactly (implicit differentiation of the active set)."""
    shape = u.shape
    L = shape[-1]
    if not type(u).__module__.startswith("torch"):
        flat = [np.asarray(x, dtype=float).reshape(-1, L) for x in (u, plan, lo, hi, cap, slope)]
        sol = corridor_solve(*flat, np.asarray(out_slope, dtype=float).reshape(-1), dt)
        return (sol["energy"][:, :L] / dt).reshape(shape)
    import torch

    flat = [x.reshape(-1, L) for x in (u, plan, lo, hi, cap, slope)]
    out_flat = out_slope.reshape(-1)
    if u.device.type == "cuda":                              # training: the same solver on the GPU
        from .corridor_torch import solve      # noqa: PLC0415
        sol = solve(*flat, out_flat, dt)
        cut = sol["cut"].long()
    else:
        sol = corridor_solve(*(x.detach().cpu().double().numpy() for x in flat), out_flat.detach().cpu().double().numpy(), dt)
        cut = torch.as_tensor(sol["cut"].astype(np.int64), device=u.device)
    like = dict(dtype=u.dtype, device=u.device)
    energy = torch.as_tensor(sol["energy"], **like)
    cap_e = torch.as_tensor(sol["capacity"], **like)
    tol = 1e-9 * (1.0 + cap_e)
    free = (energy > tol) & (energy < cap_e - tol)
    full = ~free & (energy >= cap_e - tol) & (cap_e > tol)
    seg = torch.cat([torch.zeros_like(cut[:, :1]), torch.cumsum(cut, 1)], 1)
    onehot = (seg[..., None] == torch.arange(L + 1, device=u.device)).to(u.dtype)        # (N, L+1 leaves, L+1 segments)
    zero = torch.zeros_like(out_flat[:, None])
    u_x = torch.cat([flat[0], zero], 1)
    e0 = torch.cat([flat[1] * dt, zero], 1)
    kappa = torch.cat([flat[5], out_flat[:, None]], 1) * dt
    cap_x = torch.cat([torch.maximum(flat[4] * dt, flat[1] * dt), cap_e[:, -1:]], 1)
    seg_energy = torch.einsum("nsj,ns->nj", onehot, energy)                             # fixed by the corridor
    seg_full = torch.einsum("nsj,ns->nj", onehot, torch.where(full, cap_x, torch.zeros_like(cap_x)))
    seg_k = torch.einsum("nsj,ns->nj", onehot, torch.where(free, kappa, torch.zeros_like(kappa)))
    seg_base = torch.einsum("nsj,ns->nj", onehot, torch.where(free, e0 - kappa * u_x, torch.zeros_like(kappa)))
    held = torch.as_tensor(sol["level"], **like)
    has = seg_k > 0
    seg_level = (seg_energy - seg_full - seg_base) / torch.where(has, seg_k, torch.ones_like(seg_k))
    lam = torch.where(torch.einsum("nsj,nj->ns", onehot, has.to(u.dtype)) > 0,
                      torch.einsum("nsj,nj->ns", onehot, torch.where(has, seg_level, torch.zeros_like(seg_level))), held)
    e = torch.where(free, e0 + kappa * (lam - u_x), torch.where(full, cap_x, torch.zeros_like(cap_x)))
    return (e[:, :L] / dt).reshape(shape)


def _softmax_tail(ops, joint):
    """Softmax over the last axis, returning all entries except the outside option."""
    log_norm = ops.logsumexp(joint, -1)
    if ops is _NumpyOps:
        return np.exp(joint[..., 1:] - log_norm[..., None])
    return ops.torch.exp(joint[..., 1:] - log_norm[..., None])


def response_welfare(predict, U: Any, tou: Any, dt: float = 0.25, nodes: int = 8) -> np.ndarray:
    """Welfare loss ($) of announcing ``U`` (B, L) vs zero, from a response model alone (numpy).

    Members are price takers that minimise their own cost at the posted prices. By the
    envelope theorem the change of a member's private cost (bill at the tariff + comfort +
    inconvenience, surcharge payments excluded) along the ray s -> sU is

        E(U) = dt * [ int_0^1 U . P(sU) ds  -  U . P(U) ]   >= 0,   E(U) <= dt * U . (P(0) - P(U)),

    with P the metered power (Gauss-Legendre in s). It needs no interpretation of the response
    and holds for any member whose plan is the minimiser of a fixed convex cost (checked against
    the world's audit in tests/test_world.py). The window's bill change already appears in the
    planner's PCC cost, so the returned loss is  E(U) - dt * tou . (P(U) - P(0)):  the non-bill
    loss plus bills moved beyond the window. ``predict`` maps (B, L) -> (B, L) kW."""
    U = np.atleast_2d(np.asarray(U, dtype=float))
    x, w = np.polynomial.legendre.leggauss(int(nodes))
    s, w = 0.5 * (x + 1.0), 0.5 * w
    area = sum(wk * np.sum(U * predict(sk * U), -1) for sk, wk in zip(s, w))
    at_u, at_0 = predict(U), predict(np.zeros_like(U))
    envelope = dt * (area - np.sum(U * at_u, -1))
    return envelope - dt * np.sum(np.asarray(tou, dtype=float) * (at_u - at_0), -1)


def random_pool_params(rng: np.random.Generator, L: int, G: int = 4, K: int = 2, batch: tuple[int, ...] = (),
                       scale: float = 1.0) -> dict:
    """``random_params`` with G capped pools in place of the logit."""
    shape = tuple(batch)
    params = {k: v for k, v in random_params(rng, L, K, batch, scale).items() if k not in ("F", "theta0", "theta", "beta")}
    cap = rng.uniform(0.0, 1.0, shape + (G, L)) * (rng.random(shape + (G, L)) < 0.8) * scale + 1e-3 * scale
    return params | {
        "pool_cap": cap,
        "pool_ref": rng.normal(0.0, 0.4, shape + (G, L)),
        "pool_slope": np.exp(rng.uniform(-1.0, 3.0, shape + (G,))) * scale,
        "pool_energy": rng.uniform(0.03, 0.97, shape + (G,)) * cap.sum(-1) * 0.25,
    }


def random_params(rng: np.random.Generator, L: int, K: int = 2, batch: tuple[int, ...] = (), scale: float = 1.0) -> dict:
    """Valid random parameters (numpy) for tests and synthetic studies."""
    shape = tuple(batch)
    return {
        "r": rng.normal(0.0, 0.5, shape + (L,)) * scale,
        "a": rng.uniform(0.0, 1.0, shape + (L, K)) * scale,
        "tau": rng.uniform(0.0, 1.0, shape + (L, K)),
        "w": rng.uniform(0.02, 0.3, shape + (L, K)),
        "m": rng.uniform(0.0, 0.5, shape + (L,)) * scale,
        "delta": rng.uniform(0.0, 1.0, shape + (L,)),
        "kappa": rng.uniform(0.0, 1.0, shape + (L,)),
        "omega": rng.uniform(0.02, 0.3, shape + (L,)),
        "F": rng.uniform(0.0, 3.0, shape) * scale,
        "theta0": rng.normal(0.0, 1.0, shape),
        "theta": rng.normal(0.0, 1.0, shape + (L,)),
        "beta": rng.uniform(0.5, 8.0, shape),
    }


def random_corridor_params(rng: np.random.Generator, L: int, batch: tuple[int, ...] = (), dt: float = 0.25,
                           ports: int = 8, p_max: float = 22.0, generic: float = 0.3) -> dict:
    """Random corridor-pool parameters for tests and audits. Mostly a random fleet (energy, departure)
    with its earliest / latest cumulative curves and a random plan between them (a convex mix of each
    car's ASAP and latest-possible plans); a share ``generic`` is an arbitrary corridor whose plan may
    leave it (the solver must widen it). Caps lie between the plan and the station limit, sometimes at the plan."""
    n = int(np.prod(batch)) if batch else 1
    out = {k: np.empty((n, L)) for k in ("corr_plan", "corr_lo", "corr_hi", "corr_cap", "corr_slope")}
    out["corr_out_slope"] = np.exp(rng.uniform(np.log(5.0), np.log(2000.0), n))
    full = p_max * dt
    ahead = np.arange(1, L + 1)
    for i in range(n):
        if rng.random() < generic:
            a = np.cumsum(rng.uniform(0, 1, L) * (rng.random(L) < 0.7)) * full * rng.uniform(0.5, 4)
            b = np.cumsum(rng.uniform(0, 1, L) * (rng.random(L) < 0.7)) * full * rng.uniform(0.5, 4)
            hi, lo = np.maximum(a, b), np.minimum(a, b)
            plan_cum = np.cumsum(rng.uniform(0, 1, L) * (rng.random(L) < 0.6)) * full * rng.uniform(0.5, 4)
        else:
            hi, lo, plan_cum = np.zeros(L), np.zeros(L), np.zeros(L)
            for _ in range(rng.integers(0, ports + 1)):
                left = int(rng.integers(1, 2 * L))
                energy = min(rng.uniform(1.0, 60.0), left * full)
                early = np.minimum(energy, np.minimum(ahead, left) * full)
                late = np.minimum(np.clip(energy - np.maximum(left - ahead, 0) * full, 0.0, None), early)
                w = rng.uniform() if rng.random() < 0.8 else float(rng.random() < 0.5)
                hi, lo, plan_cum = hi + early, lo + late, plan_cum + w * early + (1 - w) * late
        plan = np.diff(plan_cum, prepend=0.0) / dt
        top = max(ports * p_max, float(plan.max()))
        tight = rng.uniform(0, 1, L) * (rng.random(L) < 0.8)
        out["corr_plan"][i], out["corr_lo"][i], out["corr_hi"][i] = plan, lo, hi
        out["corr_cap"][i] = plan + tight * (top - plan)
        out["corr_slope"][i] = np.exp(rng.uniform(np.log(5.0), np.log(2000.0), L))
    shape = tuple(batch)
    return {k: v.reshape(shape + v.shape[1:]) for k, v in out.items()}


# ------------------------------------------------------------------ structured upper quantile
QUANTILE_SHIFTS = ("q_r", "q_a", "q_m", "q_cap", "q_fill", "q_F")


def upper_params(params: Mapping[str, Any], dt: float = 0.25) -> dict:
    """Parameters of the structured upper-quantile response: the median
    parameters plus *dominance shifts* only, each context-only and of a type that raises the response
    in every slot for every u while keeping the formula (hence gross substitutes):

      q_r   (...,L)    >= 0   baseline  r' = r + q_r
      q_a   (...,L,K)  >= 0   give-up depth  a' = a + q_a   (level = r + sum a (1 - cliff), cliff fixed)
      q_m   (...,L)    >= 0   deferrable energy  m' = m + q_m  (the chain is linear in m, coefficients >= 0)
      q_cap (...,G,L)  >= 0   pool caps  c' = c + q_cap  TOGETHER WITH the energy below
      q_fill (...,G) in [0,1) pool energy  E' = E + dt sum_s q_cap + q_fill (dt sum_s c - E)
      q_F   (...)      >= 0   logit energy  F' = F + q_F

    E' >= E + dt sum q_cap makes the water level rise (Prop. U), and E' < dt sum c' keeps
    the pool in its domain. Slopes, slot preferences, thresholds, deferral fractions, the gate shares,
    the corridor pool and any online-calibration gains are shared with the median, so the same price
    gain acts on both. Keys absent from ``params`` mean "no shift"."""
    out = {k: v for k, v in params.items() if not k.startswith("q_")}
    if "q_r" in params:
        out["r"] = params["r"] + params["q_r"]
    if "q_a" in params:
        out["a"] = params["a"] + params["q_a"]
    if "q_m" in params:
        out["m"] = params["m"] + params["q_m"]
    if "q_F" in params and "F" in params:
        out["F"] = params["F"] + params["q_F"]
    if "pool_cap" in params and ("q_cap" in params or "q_fill" in params):
        cap, energy = params["pool_cap"], params["pool_energy"]
        extra = params["q_cap"] if "q_cap" in params else 0.0 * cap
        fill = params["q_fill"] if "q_fill" in params else 0.0 * energy
        headroom = dt * cap.sum(-1) - energy
        out["pool_cap"] = cap + extra
        out["pool_energy"] = energy + dt * extra.sum(-1) + fill * headroom
    return out


def random_upper_shifts(rng: np.random.Generator, params: Mapping[str, np.ndarray], scale: float = 1.0) -> dict:
    """Random valid dominance shifts for ``params`` (numpy), for tests and audits; some exactly zero."""
    def nonneg(shape):
        return rng.uniform(0.0, 1.0, shape) * (rng.random(shape) < 0.7) * scale

    out = {"q_r": nonneg(params["r"].shape), "q_a": nonneg(params["a"].shape),
           "q_m": 0.25 * nonneg(params["m"].shape)}
    if "pool_cap" in params:
        out["q_cap"] = nonneg(params["pool_cap"].shape)
        out["q_fill"] = rng.uniform(0.0, 0.999, params["pool_energy"].shape) * (rng.random(params["pool_energy"].shape) < 0.7)
    if "F" in params:
        out["q_F"] = nonneg(np.shape(params["F"]))
    return out
