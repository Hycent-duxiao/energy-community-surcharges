"""What a coordinator may use: published facts, observations, metered results and non-executed probes.

``World`` itself also holds what only an evaluation may read: the members' parameters, private preferences, controllers
and ledgers (``members``, ``ledgers``, ``shared``, every ``audit_*`` method, ``save_state``) and events not announced yet
(``calendar``). Hand a method ``world.coordinator()`` and it can reach none of these through its interface.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np


class CoordinatorView:
    __slots__ = ("_world",)

    def __init__(self, world):
        self._world = world

    @property
    def t(self) -> int:
        """Current slot, counted in 15-minute steps from 1 January 00:00."""
        return self._world.t

    @property
    def L(self) -> int:
        """Slots of an announcement and of a probe."""
        return self._world.L

    @property
    def member_ids(self) -> list[str]:
        return self._world.member_ids

    @property
    def kinds(self) -> dict[str, str]:
        return self._world.kinds

    @property
    def storage_spec(self) -> Mapping[str, float]:
        return dict(self._world.storage_spec)

    @property
    def import_limit_kw(self) -> float:
        """Import limit outside events."""
        return self._world.s_max

    def observe(self):
        return self._world.observe()

    def probe(self, member_id: str, surcharges: np.ndarray) -> np.ndarray:
        """The member's own forecast of its power if ``surcharges`` were announced now; not executed. The station knows only
        the cars plugged in (cars still to arrive are missing); homes forecast their own base load and occupancy exactly."""
        world = self._world
        return world._rollout(world._index[member_id], self._announcement(surcharges), arrivals=False)[0]

    def step(self, surcharges: np.ndarray, storage_kw: float = 0.0):
        storage_kw = float(storage_kw)
        if not np.isfinite(storage_kw):
            raise ValueError("storage_kw is not finite")
        return self._world.step(self._announcement(surcharges), storage_kw)

    def _announcement(self, surcharges) -> np.ndarray:
        """The rules of an announcement: L slots, 0 <= u <= ceiling, nothing in the tail."""
        world, u = self._world, np.asarray(surcharges, dtype=float)
        interface = world.config.section("interface")
        tail, ceiling = int(interface["tail_slots"]), float(interface["surcharge_cap"])
        if u.shape != (world.L,):
            raise ValueError(f"an announcement has {world.L} slots, not {u.shape}")
        if not np.isfinite(u).all() or u.min() < 0 or u.max() > ceiling + 1e-9:
            raise ValueError(f"surcharges must be finite and within 0 and {ceiling} $/kWh")
        if tail and np.any(u[-tail:] != 0):
            raise ValueError(f"the last {tail} slots of an announcement must be 0")
        return u
