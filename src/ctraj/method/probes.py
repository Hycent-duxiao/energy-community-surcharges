"""Probe templates: surcharge vectors the coordinator announces in non-executed rollouts.

Every probe has length L = H + tail. Only the first H slots (the window) may be
nonzero; the tail is zero so that rebound after the window is observed. Values
lie in [0, u_bar]. The zero probe (baseline) is always included, because the
interface is fitted on differences from it as much as on levels.

Templates and what they identify:
  block      own-price give-up and deferral inside a contiguous event;
  two_block  interaction between two events (cross-price terms between blocks);
  ramp       curvature of the cliffs (graded surcharges);
  pulse      a single slot: cross-derivatives of that slot on all others;
  random     dense coverage, piecewise-constant with random breakpoints.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

TEMPLATES = ("block", "two_block", "ramp", "pulse", "random")


def zero(length: int) -> np.ndarray:
    return np.zeros(int(length))


def block(length: int, start: int, stop: int, level: float) -> np.ndarray:
    u = np.zeros(int(length))
    u[int(start) : int(stop)] = float(level)
    return u


def two_block(length: int, first: tuple[int, int, float], second: tuple[int, int, float]) -> np.ndarray:
    return np.maximum(block(length, *first), block(length, *second))


def ramp(length: int, start: int, stop: int, low: float, high: float) -> np.ndarray:
    u = np.zeros(int(length))
    n = int(stop) - int(start)
    if n > 0:
        u[int(start) : int(stop)] = np.linspace(float(low), float(high), n)
    return u


def pulse(length: int, slot: int, level: float) -> np.ndarray:
    return block(length, slot, slot + 1, level)


def piecewise(length: int, window: int, rng: np.random.Generator, u_bar: float, pieces: int) -> np.ndarray:
    cuts = np.sort(rng.choice(np.arange(1, window), size=max(pieces - 1, 0), replace=False)) if window > 1 else []
    edges = np.concatenate([[0], cuts, [window]]).astype(int)
    u = np.zeros(int(length))
    for lo, hi in zip(edges[:-1], edges[1:]):
        u[lo:hi] = rng.uniform(0.05, 1.0) * u_bar if rng.random() < 0.6 else 0.0
    if not np.any(u[:window] > 0.0):   # never return a second baseline
        lo, hi = edges[int(rng.integers(0, len(edges) - 1))], None
        hi = edges[int(np.searchsorted(edges, lo, side="right"))]
        u[lo:hi] = rng.uniform(0.05, 1.0) * u_bar
    return u


def _span(rng: np.random.Generator, window: int, min_len: int = 2) -> tuple[int, int]:
    length = int(rng.integers(min_len, max(min_len + 1, window + 1)))
    length = min(length, window)
    start = int(rng.integers(0, window - length + 1))
    return start, start + length


def sample(rng: np.random.Generator, template: str, window: int, length: int, u_bar: float) -> np.ndarray:
    """One random probe from ``template``; nonzero only on the first ``window`` slots."""
    level = lambda: float(rng.uniform(0.1, 1.0) * u_bar)  # noqa: E731
    if template == "block":
        u = block(length, *_span(rng, window), level())
    elif template == "two_block":
        u = two_block(length, (*_span(rng, window), level()), (*_span(rng, window), level()))
    elif template == "ramp":
        lo, hi = sorted([level(), level()])
        if rng.random() < 0.5:
            lo, hi = hi, lo
        u = ramp(length, *_span(rng, window, 3), lo, hi)
    elif template == "pulse":
        u = pulse(length, int(rng.integers(0, window)), level())
    elif template == "plateau":                       # 4-6 h at 80-100 % of the largest surcharge
        n = int(rng.integers(min(16, window), window + 1))
        start = int(rng.integers(0, window - n + 1))
        u = block(length, start, start + n, float(rng.uniform(0.8, 1.0) * u_bar))
    elif template == "random":
        u = piecewise(length, window, rng, u_bar, int(rng.integers(2, 6)))
    else:
        raise ValueError(f"unknown probe template {template!r}")
    u[window:] = 0.0
    return np.clip(u, 0.0, u_bar)


def probe_set(
    rng: np.random.Generator,
    n: int,
    window: int,
    length: int,
    u_bar: float,
    weights: dict[str, float] | None = None,
    realised: "RealisedSampler | None" = None,
    realised_share: float = 0.0,
) -> np.ndarray:
    """``(n, length)`` probes; row 0 is always the zero baseline. With ``realised`` each further row is,
    with probability ``realised_share``, a perturbed window of a realised floor surcharge path instead of
    a template (without it the random stream and the probes are exactly as before)."""
    weights = weights or {"block": 0.3, "two_block": 0.15, "ramp": 0.15, "pulse": 0.15, "random": 0.25}
    names = list(weights)
    p = np.asarray([weights[k] for k in names], dtype=float)
    p = p / p.sum()
    rows = [zero(length)]
    for _ in range(max(int(n) - 1, 0)):
        if realised is not None and rng.random() < realised_share:
            rows.append(realised.sample(rng))
            continue
        rows.append(sample(rng, names[int(rng.choice(len(names), p=p))], window, length, u_bar))
    return np.stack(rows)


ENDPOINT_WEIGHTS = {"plateau": 0.25, "block": 0.2, "two_block": 0.1, "ramp": 0.12, "pulse": 0.1, "random": 0.23}


def endpoint_set(rng: np.random.Generator, n: int, window: int, length: int, u_bar: float) -> np.ndarray:
    """``(n, length)`` probes that always hold both ends of the price range -- no surcharge (row 0) and the largest
    surcharge on the whole window (row 1) -- and ``n - 2`` random shapes with more long plateaus near the top. The
    planner posts there when a cap binds; in ``probe_set`` 3.5 % of the probes did."""
    if n < 2:
        raise ValueError("endpoint_set needs at least the two ends")
    names = list(ENDPOINT_WEIGHTS)
    p = np.asarray(list(ENDPOINT_WEIGHTS.values()))
    rows = [zero(length), block(length, 0, window, u_bar)]
    rows += [sample(rng, names[int(rng.choice(len(names), p=p / p.sum()))], window, length, u_bar) for _ in range(int(n) - 2)]
    return np.stack(rows)


POSTED_LOW = 0.0005             # lowest level of ``posted_like``, share of the largest surcharge


def posted_like(rng: np.random.Generator, window: int, length: int, u_bar: float) -> np.ndarray:
    """A surcharge vector of the kind a planner posts: any level from 0.05 % to 100 % (even in the logarithm), a different one
    in every slot, most often from now on and fading, sometimes with a second, separate stretch."""
    u = np.zeros(int(length))
    for part in range(1 + (rng.random() < 0.35)):
        start = 0 if part == 0 and rng.random() < 0.5 else int(rng.integers(0, window))
        n = int(np.clip(round(np.exp(rng.uniform(0.0, np.log(window + 0.49)))), 1, window - start))
        k = np.arange(n)
        shape = [np.exp(-k / rng.uniform(1.0, 12.0)), np.ones(n), np.linspace(rng.uniform(0.1, 1.0), 1.0, n)][
            int(rng.choice(3, p=[0.5, 0.3, 0.2]))]
        level = float(np.exp(rng.uniform(np.log(POSTED_LOW), 0.0)))
        piece = np.zeros(int(length))
        piece[start:start + n] = level * shape * np.exp(rng.normal(0.0, 0.3, n))
        u = np.maximum(u, piece)
    u[window:] = 0.0
    return np.clip(u, 0.0, 1.0) * float(u_bar)


def covering_set(rng: np.random.Generator, n: int, window: int, length: int, u_bar: float) -> np.ndarray:
    """``endpoint_set`` with half of its random shapes replaced by ``posted_like`` ones. In June 2017 80 % of the posted
    slots lay below 10 % of the largest surcharge, where ``endpoint_set`` has almost nothing."""
    rows = endpoint_set(rng, n, window, length, u_bar)
    for i in range(int(n) - (int(n) - 2) // 2, int(n)):
        rows[i] = posted_like(rng, window, length, u_bar)
    return rows


QUESTION_STREAM = 20161225
NO_PRICE = 1 / 3                # chance that a stretch of a random price carries no surcharge
LOW = 1 / 600                   # lowest level of a random price, share of the largest surcharge: 0.001 of 0.60 $/kWh


def random_price(rng: np.random.Generator, window: int, length: int, u_bar: float) -> np.ndarray:
    """The one generator of the rules: the window cut at random into 1 to 4 stretches; each has no surcharge
    (chance ``NO_PRICE``) or one level between ``LOW`` and 1 times the largest, even in the logarithm. Never all zero."""
    while True:
        edges = [0, *np.sort(rng.choice(np.arange(1, window), size=int(rng.integers(0, 4)), replace=False)), window]
        u = np.zeros(int(length))
        for a, b in zip(edges[:-1], edges[1:]):
            u[a:b] = 0.0 if rng.random() < NO_PRICE else float(u_bar) * np.exp(rng.uniform(np.log(LOW), 0.0))
        if u.any():
            return u


def question_set(year: int, day: int, question: int, window: int, length: int, u_bar: float) -> np.ndarray:
    """The 8 prices of the ``question``-th question of a day: no surcharge, the largest one on the whole window, 6 random ones
    -- each from its own stream (year, day, question, row), so they are the same whatever model, world seed or job asks."""
    return np.stack([zero(length), block(length, 0, window, u_bar),
                     *(random_price(np.random.default_rng([QUESTION_STREAM, int(year), int(day), int(question), i]), window, length, u_bar)
                       for i in range(2, 8))])


DESIGNS = {"templates": probe_set, "endpoints": endpoint_set, "covering": covering_set}


class RealisedSampler:
    """Probe prices near the realised pricing distribution (decision-focused probes).

    Source: the per-slot executed surcharges of closed-loop days (``surcharge_profile`` in the per-day
    records of ``scripts/closed_loop_batch.py`` results). Under rolling planning the vector posted at slot
    t is, up to re-planning, the executed path from t on, so a window of a realised path is a sample of
    the vectors the floor actually posts. A draw: a random day, a random start whose window carries a
    surcharge, the window (tail zero), then a perturbation that keeps it near that distribution but not
    on it (the interface must also know the response slightly off the realised path, where the floor
    iterates): a shift of up to ``shift`` slots, a common log-normal scale (``scale_sigma``) and
    independent per-slot noise (``noise`` x u_bar) on the priced slots, clipped to [0, u_bar]."""

    def __init__(self, profiles, window: int, length: int, u_bar: float, shift: int = 2,
                 scale_sigma: float = 0.25, noise: float = 0.05):
        self.window, self.length, self.u_bar = int(window), int(length), float(u_bar)
        self.shift, self.scale_sigma, self.noise = int(shift), float(scale_sigma), float(noise)
        padded = [np.concatenate([np.asarray(x, dtype=float), np.zeros(self.window)]) for x in profiles]
        self.starts = [(k, t) for k, x in enumerate(padded) for t in range(len(x) - self.window)
                       if np.any(x[t:t + self.window] > 0.0)]
        if not self.starts:
            raise ValueError("no realised surcharge in the given profiles")
        self.profiles = padded

    @classmethod
    def from_results(cls, paths, window: int, length: int, u_bar: float, planners=("floor",), **kw) -> "RealisedSampler":
        """Profiles of the given planners from closed-loop result files (JSON with ``per_day``)."""
        import json  # noqa: PLC0415
        from pathlib import Path  # noqa: PLC0415

        profiles = []
        for path in [paths] if isinstance(paths, (str, Path)) else paths:
            for row in json.loads(Path(path).read_text()).get("per_day", []):
                if (not planners or row.get("planner") in planners) and row.get("surcharge_profile"):
                    profiles.append(row["surcharge_profile"])
        return cls(profiles, window, length, u_bar, **kw)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        for _ in range(100):
            k, t = self.starts[int(rng.integers(len(self.starts)))]
            x = self.profiles[k]
            t = int(np.clip(t + rng.integers(-self.shift, self.shift + 1), 0, len(x) - self.window))
            u = np.zeros(self.length)
            u[: self.window] = x[t:t + self.window]
            on = u > 0.0
            u[on] = u[on] * np.exp(rng.normal(0.0, self.scale_sigma)) + rng.normal(0.0, self.noise * self.u_bar, int(on.sum()))
            u = np.clip(u, 0.0, self.u_bar)
            u[self.window:] = 0.0
            if np.any(u > 0.0):
                return u
        return sample(rng, "block", self.window, self.length, self.u_bar)    # never a second baseline


ProbeFn = Callable[[np.ndarray], np.ndarray]
