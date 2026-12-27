"""``structure.corridor_solve`` on the GPU (float64): the same steps on whole tensors, for training only. Closed loops and
planning use the numpy solver. ``tests/test_corridor_torch.py`` compares the two."""
from __future__ import annotations

import torch

INF = float("inf")


def solve(u, plan, lo, hi, cap, slope, out_slope, dt: float) -> dict[str, torch.Tensor]:
    u, plan, lo, hi, cap, slope, out_slope = (x.detach().double() for x in (u, plan, lo, hi, cap, slope, out_slope))
    N, L = u.shape
    zero = torch.zeros_like(u[:, :1])
    e0 = torch.cat([plan * dt, zero], 1)
    cum0 = torch.cumsum(e0[:, :L], 1)
    total = cum0[:, -1]
    hi, lo = torch.maximum(hi, cum0), torch.minimum(lo, cum0)
    r_lo = (total[:, None] - hi).clamp_min(0.0)
    r_hi = total[:, None] - lo
    cap_e = torch.cat([torch.maximum(cap * dt, e0[:, :L]), r_hi[:, -1:]], 1)
    kappa = torch.cat([slope, out_slope[:, None]], 1) * dt
    price = torch.cat([u, zero], 1)
    r_lo_k, r_hi_k = r_lo.unsqueeze(-1).unbind(1), r_hi.unsqueeze(-1).unbind(1)
    e0_k, kappa_k, price_k, cap_k = (x.unsqueeze(-1).unbind(1) for x in (e0, kappa, price, cap_e))

    def leaf(k, lam):
        return torch.minimum((e0_k[k] + kappa_k[k] * (lam - price_k[k])).clamp_min(0.0), cap_k[k])

    def between(key, other, target, keep):
        """The neighbours of ``target`` among ``key`` (N, M): largest below, smallest not below, with their ``other``."""
        a = torch.where(keep, key, -INF).argmax(1, keepdim=True)
        b = torch.where(keep, INF, key).argmin(1, keepdim=True)
        return key.gather(1, a), key.gather(1, b), other.gather(1, a), other.gather(1, b)

    def evaluate(grid, value, lam):                       # lam (N, 1)
        left = grid <= lam
        ga, gb, va, vb = between(grid, value, lam, left)
        width = gb - ga
        mid = va + (vb - va) * torch.where(width > 0, (lam - ga) / torch.where(width > 0, width, 1.0), 0.0)
        return torch.where(~left.any(1, keepdim=True), vb, torch.where(left.all(1, keepdim=True), va, mid))

    def invert(grid, value, target):                      # target (N, 1)
        below = value < target
        a = torch.where(below, grid, -INF).argmax(1, keepdim=True)
        b = torch.where(below, INF, grid).argmin(1, keepdim=True)
        ga, gb, va, vb = grid.gather(1, a), grid.gather(1, b), value.gather(1, a), value.gather(1, b)
        rise = vb - va
        mid = ga + (gb - ga) * torch.where(rise > 0, (target - va) / torch.where(rise > 0, rise, 1.0), 0.0)
        return torch.where(~below.any(1, keepdim=True), gb, torch.where(below.all(1, keepdim=True), ga, mid))

    grid = torch.nan_to_num(torch.cat([price - e0 / kappa, price + (cap_e - e0) / kappa], 1), nan=0.0, posinf=1e9, neginf=-1e9)
    value = leaf(L, grid)
    stored, binds = [None] * (L + 1), []
    for k in range(L - 1, -1, -1):
        bottom, top = value.amin(1, keepdim=True), value.amax(1, keepdim=True)
        binds.append(((r_lo_k[k] > bottom) | (r_hi_k[k] < top)).any())
        bounds = [r_lo_k[k], r_hi_k[k]]                    # always both: outside (bottom, top) the point repeats an end of the grid
        new = [invert(grid, value, b) for b in bounds]
        grid = torch.cat([grid, *new], 1)
        value = torch.cat([value, *(torch.minimum(torch.maximum(b, bottom), top) for b in bounds)], 1)
        stored[k + 1] = (grid, value)
        value = leaf(k, grid) + torch.minimum(torch.maximum(value, r_lo_k[k]), r_hi_k[k])
    binds = torch.stack(binds).tolist()[::-1]              # the only wait for the GPU
    level, cut = [], []
    lam = invert(grid, value, total[:, None])
    never = torch.zeros_like(lam, dtype=torch.bool)
    for k in range(L):
        level.append(lam)
        if not binds[k]:
            cut.append(never)
            continue
        want = evaluate(*stored[k + 1], lam)
        flow = torch.minimum(torch.maximum(want, r_lo_k[k]), r_hi_k[k])
        cut.append(flow != want)
        lam = torch.where(cut[-1], invert(*stored[k + 1], flow), lam)
    level = torch.cat(level + [lam], 1)
    energy = torch.minimum((e0 + kappa * (level - price)).clamp_min(0.0), cap_e)
    return {"energy": energy, "level": level, "cut": torch.cat(cut, 1), "capacity": cap_e}
