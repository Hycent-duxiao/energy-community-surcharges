"""The members' QPs, handed to the solver faster. Same problems, same solver, same result to the last bit.

``community_world.qp.solve_qp`` (world package, locked, untouched) builds its sparse matrices anew for every solve; that is
about a third of the time of a question. Their pattern never changes for a given controller, only the numbers do. Here the
pattern is derived once, by the package's own construction on a matrix of position marks, and later solves only fill in the
numbers. ``tests/test_fast_qp.py`` compares the arrays given to the solver and whole rollouts byte by byte.
``CTRAJ_FAST_QP=0`` switches it off."""
from __future__ import annotations

import os

import clarabel
import numpy as np
from scipy import sparse

_patterns: dict[tuple, tuple] = {}


def _assemble(hessian, A_ub, A_eq, up, dn):
    """The matrices as qp.solve_qp builds them."""
    eye = sparse.identity(len(hessian), format="csc")
    rows = [sparse.csc_matrix(A_eq), sparse.csc_matrix(A_ub)] + ([eye[up]] if up.any() else []) + ([-eye[dn]] if dn.any() else [])
    return sparse.vstack(rows, format="csc"), sparse.triu(sparse.diags(hessian), format="csc")


def matrices(hessian, A_ub, A_eq, up, dn):
    """(A, P) equal to ``_assemble``'s, from the stored pattern: values taken from [A_eq, A_ub, 1, -1] and the Hessian."""
    key = (A_ub.shape, A_eq.shape, (A_ub != 0).tobytes(), (A_eq != 0).tobytes(), (hessian != 0).tobytes(), up.tobytes(), dn.tobytes())
    if key not in _patterns:
        n_eq, n_ub = A_eq.size, A_ub.size                       # position marks 1. in place of the numbers; +-1 of the bounds apart
        marks_eq = np.where(A_eq != 0, np.arange(2, n_eq + 2, dtype=float).reshape(A_eq.shape), 0.0)
        marks_ub = np.where(A_ub != 0, np.arange(n_eq + 2, n_eq + n_ub + 2, dtype=float).reshape(A_ub.shape), 0.0)
        A, P = _assemble(np.where(hessian != 0, np.arange(1, len(hessian) + 1, dtype=float), 0.0), marks_ub, marks_eq, up, dn)
        take = np.where(A.data == 1.0, n_eq + n_ub, np.where(A.data == -1.0, n_eq + n_ub + 1, A.data - 2)).astype(np.int64)
        _patterns[key] = (A, take, P, np.where(P.data == 0.0, -1, P.data - 1).astype(np.int64))
    A, take, P, where = _patterns[key]
    A = sparse.csc_matrix((np.concatenate([A_eq.ravel(), A_ub.ravel(), (1.0, -1.0)])[take], A.indices, A.indptr), shape=A.shape, copy=False)
    data = np.where(where < 0, 0.0, hessian[where])
    return A, sparse.csc_matrix((data, P.indices, P.indptr), shape=P.shape, copy=False)


def wrap(original):
    def solve_qp(c, hessian_diag, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None):
        if A_ub is None or A_eq is None or bounds is None:
            return original(c, hessian_diag, A_ub, b_ub, A_eq, b_eq, bounds)
        c, hessian = np.asarray(c, dtype=float), np.asarray(hessian_diag, dtype=float)
        lim = np.array(bounds, dtype=float)                     # None -> nan
        lo, hi = np.where(np.isnan(lim[:, 0]), -np.inf, lim[:, 0]), np.where(np.isnan(lim[:, 1]), np.inf, lim[:, 1])
        up, dn = np.isfinite(hi), np.isfinite(lo)
        A, P = matrices(hessian, A_ub, A_eq, up, dn)
        b = np.concatenate([b_eq, b_ub, hi[up], -lo[dn]])
        settings = clarabel.DefaultSettings()
        settings.verbose, settings.max_iter = False, 200
        settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-9
        solution = clarabel.DefaultSolver(P, c, A, b, [clarabel.ZeroConeT(len(b_eq)), clarabel.NonnegativeConeT(len(b) - len(b_eq))],
                                          settings).solve()
        if "Solved" in str(solution.status):
            return np.clip(np.asarray(solution.x), lo, hi)
        return original(c, hessian_diag, A_ub, b_ub, A_eq, b_eq, bounds)      # the package's own second and third attempts
    return solve_qp


def install() -> None:
    from community_world import controllers, qp
    controllers.solve_qp = qp.solve_qp if os.environ.get("CTRAJ_FAST_QP", "1") == "0" else wrap(qp.solve_qp)
