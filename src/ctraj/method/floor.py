"""Least feasible surcharge vector under gross substitutes.

``response`` maps a batch of surcharge vectors U (B, L) to predicted community
power (B, L) in kW, excluding the storage command, which is passed separately.
Constraints apply on slots where ``mask`` is True:  P(u)_s + cess_s <= cap_s.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

Response = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class FloorResult:
    surcharge: np.ndarray        # least feasible vector >= proposal (L,)
    feasible: bool               # all masked constraints met (within tol)
    saturated: np.ndarray        # slots pinned at u_bar without becoming feasible
    sweeps: int                  # Jacobi sweeps used
    evaluations: int             # batched response evaluations
    jumps: int = 0               # accepted certified Newton jumps (algorithm "newton")


def _violation(power: np.ndarray, cess: np.ndarray, cap: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask, power + cess - cap, -np.inf)


def _call(response: Response, batch: np.ndarray, upto=None) -> np.ndarray:
    """``response(batch)``. A response with ``accepts_upto = True`` (the true-response oracle, eval/oracle.py) is
    told how many leading slots of each row the caller reads (``upto``, per row or one int); it may leave the rest
    undefined (NaN) and skip the work. Every other response (the learned interface) is called exactly as before."""
    if upto is None or not getattr(response, "accepts_upto", False):
        return response(batch)
    return response(batch, upto=np.broadcast_to(np.asarray(upto, dtype=int), (len(batch),)))


def least_feasible(
    response: Response,
    cap: np.ndarray,
    mask: np.ndarray,
    proposal: np.ndarray,
    u_bar: float,
    cess: np.ndarray | None = None,
    tol: float = 0.05,
    bisection_iters: int = 30,
    max_sweeps: int = 200,
    algorithm: str = "jacobi",
    target_fraction: float = 0.8,
    newton_margin: float = 0.2,
) -> FloorResult:
    """Least feasible surcharge vector >= proposal.

    ``algorithm="jacobi"`` (the original): Jacobi monotone iteration; every violated slot is raised,
    given the others, to its smallest feasible own surcharge (bisection is valid by own-price
    monotonicity). Under gross substitutes the iterates increase to the least feasible vector.
    ``algorithm="newton"``: the same monotone iteration with a certified Newton jump between sweeps
    and a split tolerance; see ``_least_feasible_newton``."""
    if algorithm == "newton":
        return _least_feasible_newton(response, cap, mask, proposal, u_bar, cess, tol, bisection_iters, max_sweeps,
                                      target_fraction, newton_margin)
    if algorithm != "jacobi":
        raise ValueError(f"unknown floor algorithm {algorithm!r}")
    u = np.clip(np.asarray(proposal, dtype=float).copy(), 0.0, u_bar)
    L = u.size
    cap = np.asarray(cap, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    cess = np.zeros(L) if cess is None else np.asarray(cess, dtype=float)
    saturated = np.zeros(L, dtype=bool)
    evaluations = 0
    for sweep in range(1, max_sweeps + 1):
        power = response(u[None, :])[0]
        evaluations += 1
        excess = _violation(power, cess, cap, mask)
        active = np.flatnonzero((excess > tol) & ~saturated)
        if active.size == 0:
            ok = bool(np.all(excess <= tol))
            return FloorResult(u, ok, saturated, sweep - 1, evaluations)
        lo = u[active].copy()
        hi = np.full(active.size, float(u_bar))
        # infeasible even at u_bar?
        batch = np.repeat(u[None, :], active.size, axis=0)
        batch[np.arange(active.size), active] = hi
        top = response(batch)[np.arange(active.size), active]
        evaluations += 1
        pinned = top + cess[active] - cap[active] > tol
        for _ in range(bisection_iters):
            mid = 0.5 * (lo + hi)
            batch[np.arange(active.size), active] = mid
            value = response(batch)[np.arange(active.size), active]
            evaluations += 1
            ok = value + cess[active] - cap[active] <= tol
            hi = np.where(ok, mid, hi)
            lo = np.where(ok, lo, mid)
        new = np.where(pinned, u_bar, hi)
        u[active] = np.maximum(u[active], new)
        saturated[active[pinned]] = True
    power = response(u[None, :])[0]
    excess = _violation(power, cess, cap, mask)
    return FloorResult(u, bool(np.all(excess <= tol)), saturated, max_sweeps, evaluations + 1)


def _least_feasible_newton(response, cap, mask, proposal, u_bar, cess, tol, bisection_iters, max_sweeps,
                           target_fraction, newton_margin) -> FloorResult:
    """Monotone iteration with a certified Newton jump between Jacobi sweeps.

    Why the plain Jacobi iteration stalls: it approaches the least vector from below, so after every
    sweep the raised slots, bisected to excess <= tol, are pushed back above tol by the others' rise.
    It stops only when that push falls below the bisection's resolution (about 1e-9 of u), which takes
    hundreds of sweeps when the cross effects are strong (contraction factor near 1).

    Two changes, both keep every iterate below the least feasible vector:

    1. Split tolerance. Slots are bisected to excess <= tau = target_fraction * tol but the stopping
       test stays excess <= tol. The iterates are then below u*_tau (the least vector of the tighter
       set) and the result is in the tol-feasible set, so it lies between u*_tol (what the Jacobi
       iteration converges to) and u*_tau, and the iteration stops after finitely many sweeps.
    2. Certified jump. Between sweeps a Newton step on the raised-or-violated slots (finite-difference
       Jacobian, one batched call) aims at excess = tau + newton_margin * (tol - tau); backtracking
       picks the longest step whose moved slots are all still strictly violated (excess > tau).
       Lemma: if l <= u*_tau, v >= l, and every slot with v_s > l_s has excess_s(v) > tau, then
       v <= u*_tau, provided the response is gross substitutes (cross-price >= 0) and obeys the
       aggregate law of demand (raising any one surcharge does not raise total power; holds for the
       structured heads: pools conserve energy, give-up only cuts, deferral carries at most what it
       defers). Proof: let S = {s: v_s > u*_s} (a subset of the moved slots) and J the Jacobian averaged
       on the segment u* -> v. For s in S, 0 < G_s(v) - G_s(u*) = sum_r J_sr w_r <= sum_{r in S} J_sr w_r
       (w = v - u*, J_sr >= 0 off the diagonal, w_r <= 0 off S). Summing over s in S gives
       0 < sum_{r in S} w_r sum_{s in S} J_sr <= 0 (column sums are <= 0), a contradiction; so S is
       empty. The jump never raises a slot past the least vector; a failed certificate only costs
       the one batched evaluation of the candidates.
    """
    u = np.clip(np.asarray(proposal, dtype=float).copy(), 0.0, u_bar)
    base = u.copy()
    L = u.size
    cap = np.asarray(cap, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    cess = np.zeros(L) if cess is None else np.asarray(cess, dtype=float)
    tau = float(target_fraction) * tol
    aim = tau + float(newton_margin) * (tol - tau)
    saturated = np.zeros(L, dtype=bool)
    need = int(np.flatnonzero(mask).max()) + 1 if mask.any() else 0      # leading slots the caps are read on
    power = _call(response, u[None, :], need)[0]
    evaluations, jumps = 1, 0
    for sweep in range(1, max_sweeps + 1):
        excess = _violation(power, cess, cap, mask)
        active = np.flatnonzero((excess > tol) & ~saturated)
        if active.size == 0:
            return FloorResult(u, bool(np.all(excess <= tol)), saturated, sweep - 1, evaluations, jumps)
        if sweep > 1:
            u, power, used, jumped = _certified_jump(response, u, power, excess, base, saturated, mask, cess, cap,
                                                     tau, aim, u_bar, need=need)
            evaluations += used
            jumps += int(jumped)
            if jumped:
                excess = _violation(power, cess, cap, mask)
                active = np.flatnonzero((excess > tol) & ~saturated)
                if active.size == 0:
                    return FloorResult(u, bool(np.all(excess <= tol)), saturated, sweep - 1, evaluations, jumps)
        rows = np.arange(active.size)
        lo = u[active].copy()
        hi = np.full(active.size, float(u_bar))
        batch = np.repeat(u[None, :], active.size, axis=0)
        batch[rows, active] = hi
        top = _call(response, batch, active + 1)[rows, active] + cess[active] - cap[active]
        evaluations += 1
        pinned = top > tol
        # bisection target tau; a slot that meets tol but not tau even at u_bar gets its least tol-value
        target = np.where(top <= tau, tau, tol)
        for _ in range(bisection_iters):
            mid = 0.5 * (lo + hi)
            batch[rows, active] = mid
            value = _call(response, batch, active + 1)[rows, active]
            evaluations += 1
            ok = value + cess[active] - cap[active] <= target
            hi = np.where(ok, mid, hi)
            lo = np.where(ok, lo, mid)
        new = np.where(pinned, u_bar, hi)
        u[active] = np.maximum(u[active], new)
        saturated[active[pinned]] = True
        power = _call(response, u[None, :], need)[0]
        evaluations += 1
    excess = _violation(power, cess, cap, mask)
    return FloorResult(u, bool(np.all(excess <= tol)), saturated, max_sweeps, evaluations, jumps)


def _certified_jump(response, u, power, excess, base, saturated, mask, cess, cap, tau, aim, u_bar,
                    fd_step: float = 1e-4, halvings: int = 6, need: int | None = None):
    """Newton proposal on the raised-or-violated free slots, backtracked to the longest step that the
    lemma in ``_least_feasible_newton`` certifies. Returns (u, power, evaluations, jumped)."""
    free = mask & ~saturated & (u < u_bar)
    T = np.flatnonzero(free & ((u > base) | (excess > tau)))
    if T.size == 0:
        return u, power, 0, False
    h = fd_step * u_bar
    batch = np.repeat(u[None, :], T.size, axis=0)
    batch[np.arange(T.size), T] += h
    jac = ((_call(response, batch, None if need is None else int(T.max()) + 1)[:, T] - power[T][None, :]) / h).T         # jac[s, r] = dP_s / du_r on T
    rhs = aim - excess[T]
    try:
        step = np.linalg.solve(jac, rhs)
    except np.linalg.LinAlgError:
        step = np.linalg.lstsq(jac, rhs, rcond=None)[0]
    step = np.clip(np.nan_to_num(step, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    if not np.any(step > 1e-12):
        return u, power, 1, False
    etas = 0.5 ** np.arange(halvings)
    cand = np.repeat(u[None, :], etas.size, axis=0)
    cand[:, T] = np.minimum(u[T][None, :] + etas[:, None] * step[None, :], u_bar)
    cpow = _call(response, cand, need)
    cexc = cpow + cess[None, :] - cap[None, :]
    for k in range(etas.size):
        moved = cand[k] > u
        if moved.any() and np.all(cexc[k, moved] > tau + 1e-9):
            return cand[k], cpow[k], 2, True
    return u, power, 2, False


def slotwise_floor(
    response: Response,
    cap: np.ndarray,
    mask: np.ndarray,
    proposal: np.ndarray,
    u_bar: float,
    cess: np.ndarray | None = None,
    tol: float = 0.05,
    bisection_iters: int = 30,
) -> np.ndarray:
    """The old per-slot floor generalised naively: each slot is solved with the other
    slots at the proposal, then max(proposal, floor). Not feasible in general under GS."""
    u0 = np.clip(np.asarray(proposal, dtype=float), 0.0, u_bar)
    L = u0.size
    cess = np.zeros(L) if cess is None else np.asarray(cess, dtype=float)
    out = u0.copy()
    power = response(u0[None, :])[0]
    for s in np.flatnonzero(np.asarray(mask) & (power + cess - cap > tol)):
        lo, hi = u0[s], float(u_bar)
        for _ in range(bisection_iters):
            mid = 0.5 * (lo + hi)
            trial = u0.copy(); trial[s] = mid
            if response(trial[None, :])[0, s] + cess[s] - cap[s] <= tol:
                hi = mid
            else:
                lo = mid
        out[s] = hi
    return out


def gross_substitutes_audit(response: Response, u: np.ndarray, step: float = 0.02, tol: float = 1e-3) -> dict:
    """Finite-difference check of own-price <= 0 and cross-price >= 0 at ``u``, and of the aggregate
    law of demand (total power does not rise with any one surcharge; the Newton jump needs it)."""
    u = np.asarray(u, dtype=float)
    L = u.size
    batch = np.repeat(u[None, :], L + 1, axis=0)
    batch[np.arange(1, L + 1), np.arange(L)] += step
    power = response(batch)
    jac = (power[1:] - power[0][None, :]) / step           # jac[r, s] = dP_s / du_r
    own = np.diag(jac)
    cross = jac[~np.eye(L, dtype=bool)]
    return {
        "own_positive_fraction": float(np.mean(own > tol)),
        "cross_negative_fraction": float(np.mean(cross < -tol)),
        "aggregate_increase_fraction": float(np.mean(jac.sum(1) > tol)),
        "jacobian": jac,
    }
