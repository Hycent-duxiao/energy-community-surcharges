"""Small convex QPs and water filling for the member controllers (Clarabel interior point).

Each member's planning problem is strictly convex in the quantities it moves: quadratic
discomfort (thermal members), quadratic deviation from a preferred plan (EV, industrial),
and power-dependent converter losses (batteries, chargers). Strict convexity makes the
response a continuous function of prices (a pure LP jumps whole blocks of load on
arbitrarily small price differences), which the floor iteration and the learned interface
need; every quadratic term stands for a stated physical or behavioural cost.
"""

from __future__ import annotations

import clarabel
import numpy as np
from scipy import sparse


def solve_qp(c, hessian_diag, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None) -> np.ndarray:
    """min c x + 1/2 x' diag(h) x  s.t.  A_ub x <= b_ub,  A_eq x = b_eq,  lo <= x <= hi  (Clarabel, interior point)."""
    c = np.asarray(c, dtype=float)
    n = c.size
    eq_rows, eq_rhs, ineq_rows, ineq_rhs = [], [], [], []
    if A_eq is not None and len(b_eq):
        eq_rows.append(sparse.csc_matrix(A_eq)); eq_rhs.append(np.asarray(b_eq, float))
    if A_ub is not None and len(b_ub):
        ineq_rows.append(sparse.csc_matrix(A_ub)); ineq_rhs.append(np.asarray(b_ub, float))
    bounds = bounds or [(None, None)] * n
    lo = np.array([-np.inf if b[0] is None else b[0] for b in bounds], dtype=float)
    hi = np.array([np.inf if b[1] is None else b[1] for b in bounds], dtype=float)
    eye = sparse.identity(n, format="csc")
    up, dn = np.isfinite(hi), np.isfinite(lo)
    if up.any():
        ineq_rows.append(eye[up]); ineq_rhs.append(hi[up])
    if dn.any():
        ineq_rows.append(-eye[dn]); ineq_rhs.append(-lo[dn])
    blocks = eq_rows + ineq_rows
    A = sparse.vstack(blocks, format="csc")
    b = np.concatenate(eq_rhs + ineq_rhs)
    n_eq = sum(len(r) for r in eq_rhs)
    cones = ([clarabel.ZeroConeT(n_eq)] if n_eq else []) + [clarabel.NonnegativeConeT(len(b) - n_eq)]
    P = sparse.triu(sparse.diags(np.asarray(hessian_diag, dtype=float)), format="csc")
    # Tight tolerances first (planning cost must match the booked cost). A rare instance stalls
    # with Clarabel's default equilibration (seen once in ~10^6 home MPC solves); it then solves
    # in a few iterations without it, to the same tolerance. Last resort: 1e-7.
    for tol, max_iter, equilibrate in ((1e-9, 200, True), (1e-9, 500, False), (1e-7, 1000, False)):
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_iter = max_iter
        settings.equilibrate_enable = equilibrate
        settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = tol
        solution = clarabel.DefaultSolver(P, c, A, b, cones, settings).solve()
        status = str(solution.status)
        if "Solved" in status:              # Solved or AlmostSolved
            return np.clip(np.asarray(solution.x), lo, hi)
    raise RuntimeError(f"QP failed: {status}")


def water_fill(energy_kwh: float, linear: np.ndarray, p_max, quad, dt: float) -> np.ndarray:
    """min sum_s dt (a_s x_s + q_s/2 x_s^2)  s.t.  sum x_s dt = E, 0 <= x_s <= p_max_s.

    ``linear`` a, ``quad`` q > 0 and ``p_max`` are scalars or per-slot arrays. Closed form
    x_s = clip((nu - a_s)/q_s, 0, p_max_s); nu by bisection. Continuous in (a, q); raising a
    slot's a or q lowers that slot and raises the others (gross substitutes)."""
    linear = np.asarray(linear, dtype=float)
    p_max = np.broadcast_to(np.asarray(p_max, dtype=float), linear.shape)
    quad = np.maximum(np.broadcast_to(np.asarray(quad, dtype=float), linear.shape), 1e-9)
    energy = max(float(energy_kwh), 0.0)
    if energy <= 1e-12 or linear.size == 0:
        return np.zeros(linear.size)
    if energy >= p_max.sum() * dt - 1e-12:
        return p_max.copy()
    lo, hi = (linear - quad * p_max).min(), (linear + quad * p_max).max()
    for _ in range(100):
        nu = 0.5 * (lo + hi)
        x = np.clip((nu - linear) / quad, 0.0, p_max)
        if x.sum() * dt < energy:
            lo = nu
        else:
            hi = nu
    x = np.clip((hi - linear) / quad, 0.0, p_max)
    return np.minimum(x * (energy / max(x.sum() * dt, 1e-12)), p_max)
