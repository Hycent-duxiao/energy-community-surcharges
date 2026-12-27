"""Probe collection: operate the world and probe members (public world API only).

The live world is operated with occasional *exploration* surcharge schedules (the
probe templates, announced for real), so the states seen in the data include the
after-effects of earlier surcharges.
"""

from __future__ import annotations

import time
from typing import Iterable

import numpy as np

from ..method import probes as probe_lib
from ..method.dataset import ClassBuffer
from ..world import World


def collect_episode(
    world: World,
    t0: int,
    steps: int,
    probe_every: int,
    n_probes: int,
    rng: np.random.Generator,
    u_bar: float,
    explore_prob: float = 0.1,
    members: Iterable[str] | None = None,
    log=print,
    realised: "probe_lib.RealisedSampler | None" = None,
    realised_share: float = 0.0,
) -> dict[str, ClassBuffer]:
    window, length = world.config.window, world.L
    chosen = list(members) if members is not None else world.member_ids
    kinds = world.kinds
    buffers: dict[str, ClassBuffer] = {}
    world.reset(t0)
    announced = np.zeros(length)
    started = time.time()
    for step in range(int(steps)):
        obs = world.observe()
        if step % int(probe_every) == 0:
            U = probe_lib.probe_set(rng, n_probes, window, length, u_bar, realised=realised, realised_share=realised_share)
            for member_id in chosen:
                P = np.stack([world.probe(member_id, u) for u in U])
                buffers.setdefault(kinds[member_id], ClassBuffer()).add(
                    member_id, obs.t, world.seed, obs.descriptors[member_id], obs.tou, U, P)
            log(f"  t={obs.t} step {step + 1}/{steps} probed {len(chosen)} members ({time.time() - started:.0f}s)")
        if rng.random() < explore_prob:
            announced = probe_lib.probe_set(rng, 2, window, length, u_bar)[1]
        world.step(announced)
        announced = np.append(announced[1:], 0.0)     # keep the announcement, shifted to the next slot
    return buffers
