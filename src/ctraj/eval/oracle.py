"""True-response oracle for the closed loop (evaluation only; a baseline, not a method).

The planner (same storage LP, same newton floor, same refine rounds) is handed the TRUE community response
instead of the learned interface: at each decision the world is cloned at its current state and every member's
own controller is rolled out under the candidate surcharge vector (``World.audit_true_response``, the same
machinery as ``probe`` / ``collect_probes``). Random EV arrivals use common random numbers with reality: the
clone copies the station's random stream, and arrivals draw the same randomness whatever the station charged
(``EVStation._arrivals``), so the oracle sees exactly the cars that will really arrive. All controllers are
deterministic, so the response of the committed slot to the posted vector equals the metered load exactly
(one-step error 0; checked by ``one_step_prediction_rmse_kw``). Later slots differ from reality only because the
coordinator re-plans (the oracle answers "if this vector were held").

Two modes (``oracle.mode`` in the config, read by ``make_oracle_planner``):

* ``exact``: the floor itself calls the true response. Exact, but the newton floor makes ~1,700 batched rows per
  decision (day 180: 1.86 M simulated slots at 30 bisection steps, 0.87 M at 12; ~2.8 s per 32-slot community
  rollout), i.e. ~20-45 CPU-hours per day. Kept for spot checks only.
* ``linearized`` (the arms): anchored fixed-point iteration. At anchor a (first a = 0) the UNCHANGED planner
  (storage LP + newton floor + refine rounds) runs on a model that equals the true response at a,
  f_a(u) = P(a) + D_a(u), D_a(a) = 0; the planned u becomes the next anchor until max|u - a| <= ``u_tol`` or
  ``max_iters`` anchors. ``oracle.jacobian`` picks D_a: ``interface`` (default; the change the learned interface
  predicts, S(u) - S(a); no rollout), ``chord`` / ``newton`` (forward-difference columns of the true response,
  ~24 rollouts per Jacobian; measured ~80 columns and ~240 s per event decision with ``newton``).
  Why the fixed point does not depend on D: at u = a the model IS the truth, so (i) u is truly feasible and (ii)
  every raised slot was bisected by the floor to its own constraint, i.e. is truly binding (excess ~ tau). Under GS
  + ALD of the true response the newton-jump lemma (floor.py) then gives u <= u*_tau, and feasibility gives
  u >= u*_tol: u is the least feasible vector of the TRUE response, to the floor's tolerance. D only decides how
  fast (and whether) the iteration gets there; non-converged decisions are counted (``info_oracle_converged``) and
  the posted vector's true excess on its unsaturated slots is logged (``info_oracle_true_excess_free``). Where the true response is not GS (MPC
  members are, up to solver noise) the fixed point is still truly feasible with binding raised slots.

Cost control (both modes, exact):
* ``upto``: the floor tells the response how many leading slots of each row it reads (floor.py ``_call``):
  a bisection row of slot s is rolled out for s + 1 slots only; slot k of a truncated rollout equals the full one.
* rigid members (no controller) are simulated once per decision;
* every row is cached by its surcharge vector within the decision (repeated vectors cost nothing).
The only inexact knob is the floor's bisection resolution (``floor.oracle_bisection_iters``).
"""

from __future__ import annotations

import time

import numpy as np

from ..world import World


class TrueCommunityResponse:
    """U (B, L) -> (B, L) kW: the members' true metered load under each row announced now (storage excluded).
    ``upto`` (per row): only the first ``upto[b]`` slots are simulated, the rest is NaN."""

    accepts_upto = True

    def __init__(self, world: World, length: int, stats: dict | None = None):
        self.world, self.t, self.L = world, int(world.t), int(length)
        self.responsive = [m.member_id for m in world.members if m.controller is not None]
        rigid = [m.member_id for m in world.members if m.controller is None]
        zero = np.zeros(self.L)
        self.rigid = (np.sum([world.audit_true_response(i, zero) for i in rigid], axis=0) if rigid else zero.copy())
        self.cache: dict[bytes, np.ndarray] = {}
        self.slope = None           # optional slope model for the anchored planner (oracle_models(world, slope_build))
        self.stats = stats if stats is not None else {}
        for k in ("calls", "rows", "rollouts", "slots_simulated", "cache_hits", "seconds"):
            self.stats.setdefault(k, 0)

    def __call__(self, U: np.ndarray, upto=None) -> np.ndarray:
        U = np.atleast_2d(np.asarray(U, dtype=float))
        B, L = U.shape
        if L != self.L:
            raise ValueError(f"oracle built for L = {self.L}, got {L}")
        n = np.full(B, L) if upto is None else np.clip(np.asarray(upto, dtype=int).reshape(-1), 0, L)
        out = np.full((B, L), np.nan)
        started = time.time()
        self.stats["calls"] += 1
        self.stats["rows"] += B
        for b in range(B):
            nb = int(n[b])
            if nb == 0:
                continue
            key = U[b].tobytes()
            hit = self.cache.get(key)
            if hit is None or len(hit) < nb:
                if self.world.t != self.t:      # cached answers stay valid (the closed loop reads one after the step)
                    raise RuntimeError("stale oracle: the world has moved past the decision it was built for")
                power = self.rigid[:nb].copy()
                for i in self.responsive:
                    power += self.world.audit_true_response(i, U[b], nb)
                self.cache[key] = hit = power
                self.stats["rollouts"] += 1
                self.stats["slots_simulated"] += nb
            else:
                self.stats["cache_hits"] += 1
            out[b, :nb] = hit[:nb]
        self.stats["seconds"] += time.time() - started
        return out


def oracle_models(world: World, slope_build=None):
    """A ``build(obs) -> (predict, welfare)`` for ``run_episode`` that answers with the true response. Use it with
    ``planner.upper: none`` and ``planner.feedback.gain: 0`` (the oracle's one-step error is 0; the feedback wrapper
    would also hide ``accepts_upto``). ``build.stats`` accumulates the rollout counts over the episode."""

    def build(obs):
        if obs.t != world.t:
            raise RuntimeError("oracle build must be called right after observe()")
        true = TrueCommunityResponse(world, len(obs.tou), build.stats)
        true.slope = None if slope_build is None else slope_build(obs)[0]     # the interface's predict for this state
        return true, None

    build.model = None
    build.stats = {}
    build.oracle = True
    return build


class LinearizedResponse:
    """f(u) = P(a) + J_a (u - a); column r of J_a = (P(a + h e_r) - P(a)) / h of the true response, computed when a
    row first moves slot r away from the anchor."""

    def __init__(self, true: TrueCommunityResponse, anchor: np.ndarray, step: float,
                 cols: dict[int, np.ndarray] | None = None):
        """``cols``: columns to reuse (chord method: the Jacobian of an earlier anchor of the same decision; new
        columns are then computed at that earlier anchor, ``col_anchor``)."""
        self.true, self.a, self.h = true, np.asarray(anchor, dtype=float).copy(), float(step)
        self.P = true(self.a[None])[0]
        self.cols: dict[int, np.ndarray] = {} if cols is None else cols
        self.col_anchor, self.col_P = (self.a, self.P) if cols is None else (None, None)
        self.new_columns = 0

    def column(self, r: int) -> np.ndarray:
        if r not in self.cols:
            a, P = (self.a, self.P) if self.col_anchor is None else (self.col_anchor, self.col_P)
            v = a.copy()
            v[r] += self.h
            self.cols[r] = (self.true(v[None])[0] - P) / self.h
            self.new_columns += 1
        return self.cols[r]

    def __call__(self, U: np.ndarray) -> np.ndarray:
        U = np.atleast_2d(np.asarray(U, dtype=float))
        D = U - self.a[None, :]
        out = np.repeat(self.P[None, :], len(U), axis=0)
        for r in np.flatnonzero(np.any(np.abs(D) > 0.0, axis=0)):
            out += D[:, r : r + 1] * self.column(int(r))[None, :]
        return out


class LevelAnchored:
    """f(u) = P(a) + S(u) - S(a): the true response at the anchor a plus the change a slope model S (the learned
    interface of the build, ``TrueCommunityResponse.slope``) predicts from a to u. Exact at u = a."""

    def __init__(self, true: TrueCommunityResponse, anchor: np.ndarray, slope):
        self.a = np.asarray(anchor, dtype=float).copy()
        self.P = true(self.a[None])[0]
        self.slope = slope
        self.S = slope(self.a[None])[0]
        self.new_columns = 0

    def __call__(self, U: np.ndarray) -> np.ndarray:
        U = np.atleast_2d(np.asarray(U, dtype=float))
        return self.P[None, :] + self.slope(U) - self.S[None, :]


class OraclePlanner:
    """Wraps a planner (FloorPlanner / NoSurcharge / SlotwisePlanner) for the ``linearized`` oracle; the situation's
    ``predict`` must be a ``TrueCommunityResponse``. Attributes of the wrapped planner (name, margin_kw, risk_split,
    ...) are passed through, so ``run_episode`` treats it as that planner."""

    def __init__(self, inner, step: float = 0.02, u_tol: float = 0.005, max_iters: int = 12, jacobian: str = "interface"):
        """``jacobian``: how the anchored model moves away from the anchor (the fixed point does not depend on it,
        see ``plan``): ``interface`` (default) = the change the learned interface predicts (no rollout; needs a
        build with a model); ``chord`` = forward-difference columns of the true response at the first anchor (u = 0),
        kept for the later anchors; ``newton`` = fresh columns at every anchor (~24 rollouts per anchor)."""
        if jacobian not in ("interface", "chord", "newton"):
            raise ValueError(f"unknown oracle.jacobian {jacobian!r}")
        self.inner, self.step, self.u_tol, self.max_iters = inner, float(step), float(u_tol), int(max_iters)
        self.jacobian = jacobian

    def __getattr__(self, name):
        if name == "inner" or name.startswith("__"):          # a copy being built has no ``inner`` yet
            raise AttributeError(name)
        return getattr(self.inner, name)

    def plan(self, situation, storage):
        from dataclasses import replace  # noqa: PLC0415

        true = situation.predict
        if not isinstance(true, TrueCommunityResponse):
            raise TypeError("OraclePlanner needs the true response (oracle_models)")
        anchor = np.zeros(len(situation.tou))
        # per-slot relaxation: next anchor = a + beta (u - a); a slot whose step changes sign (the iteration
        # overshoots: the true response is steeper than the model's) has its beta halved. The fixed point u = a is
        # the same for any beta > 0.
        beta, last_step = np.ones(len(anchor)), np.zeros(len(anchor))
        columns, first = 0, None
        if self.jacobian == "interface" and getattr(true, "slope", None) is None:
            raise ValueError("oracle.jacobian interface needs an interface model (closed_loop_batch.py --oracle --model ...)")
        for it in range(1, self.max_iters + 1):
            if self.jacobian == "interface":
                lin = LevelAnchored(true, anchor, true.slope)
            elif first is None or self.jacobian == "newton":
                lin = first = LinearizedResponse(true, anchor, self.step)
            else:       # chord: the first anchor's columns (and new ones taken there)
                lin = LinearizedResponse(true, anchor, self.step, cols=first.cols)
                lin.col_anchor, lin.col_P = first.a, first.P
            plan = self.inner.plan(replace(situation, predict=lin, predict_upper=None, welfare=None), storage)
            columns += lin.new_columns
            step = plan.surcharge - anchor
            moved = float(np.max(np.abs(step), initial=0.0))
            if moved <= self.u_tol:
                break
            beta = np.where(step * last_step < 0.0, 0.5 * beta, beta)
            last_step = step
            anchor = np.clip(anchor + beta * step, 0.0, None)
        u = plan.surcharge
        power = true(u[None])[0]
        caps = self.inner._caps(situation)
        mask = self.inner._mask(situation)
        free = mask & (u < float(self.inner.u_bar) - 1e-9)      # slots at u_bar may be infeasible at any price
        excess = float(np.max(np.where(free, power + plan.storage - caps, -np.inf), initial=-np.inf))
        info = dict(plan.info) | {"oracle_iters": it, "oracle_converged": int(moved <= self.u_tol),
                                  "oracle_moved": moved, "oracle_columns": columns, "oracle_true_excess_free": excess}
        return type(plan)(u, plan.storage, power, info)


def make_oracle_planner(kind: str, config, **overrides):
    """``make_planner(kind, config, **overrides)`` for the oracle: ``oracle.mode`` linearized (default; wrapped in
    ``OraclePlanner`` with ``oracle.fd_step``, ``oracle.u_tol``, ``oracle.max_iters``) or exact (the plain planner,
    whose floor then calls the true response itself)."""
    from ..method.planner import make_planner  # noqa: PLC0415

    section = dict(config.raw.get("oracle") or {})
    mode = str(section.get("mode", "linearized"))
    planner = make_planner(kind, config, **overrides)
    if mode == "exact":
        return planner
    if mode != "linearized":
        raise ValueError(f"unknown oracle.mode {mode!r}")
    return OraclePlanner(planner, float(section.get("fd_step", 0.02)), float(section.get("u_tol", 0.005)),
                         int(section.get("max_iters", 12)), str(section.get("jacobian", "interface")))
