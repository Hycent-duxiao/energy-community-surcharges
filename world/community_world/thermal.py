"""One-node (1R1C) thermal zone with a heat pump.

    T_{k+1} = T_k + dt / C * [ G (T_out - T_k) + Q_solar + Q_internal + mode * COP * P ]

C in kWh/K, G in kW/K, heat flows in kW, P = electric heat-pump input (kW).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

DT = 0.25


@dataclass(frozen=True)
class Zone:
    capacity_kwh_per_k: float      # C
    conductance_kw_per_k: float    # G: envelope + ventilation
    solar_aperture_m2: float       # window area x SHGC

    def free_heat_kw(self, solar_w_m2, internal_kw=0.0):
        return np.asarray(solar_w_m2, dtype=float) * self.solar_aperture_m2 / 1000.0 + internal_kw

    def step(self, indoor: float, outdoor: float, free_heat_kw: float, hvac_heat_kw: float) -> float:
        flow = self.conductance_kw_per_k * (outdoor - indoor) + free_heat_kw + hvac_heat_kw
        return indoor + DT * flow / self.capacity_kwh_per_k


@dataclass(frozen=True)
class HeatPump:
    p_max_kw: float
    efficiency: float              # fraction of the Carnot COP (cooling; heating too unless ``heat_efficiency``)
    max_cop: float
    min_cop: float = 1.0           # never worse than resistive heating / a plain fan coil
    heat_efficiency: float | None = None   # Carnot fraction when heating (default: ``efficiency``)
    cool_approach_k: float = 0.0   # refrigerant evaporates this far below the indoor air and condenses this far above the
    heat_approach_k: float = 0.0   # outdoor air (heating: the reverse); 0 = Carnot fraction of the plain indoor-outdoor lift

    def cop(self, indoor, outdoor, mode):
        """Vectorised COP; ``mode`` -1 cooling, +1 heating. A function of the two temperatures only (the plants and
        controllers evaluate it at the comfort target, so the member problems stay convex)."""
        indoor, outdoor, mode = np.broadcast_arrays(np.asarray(indoor, float), np.asarray(outdoor, float), np.asarray(mode))
        lift = np.where(mode > 0, indoor - outdoor, outdoor - indoor)
        heat_eff = self.efficiency if self.heat_efficiency is None else self.heat_efficiency
        carnot = np.where(mode > 0, heat_eff, self.efficiency) * (indoor + 273.15) / np.maximum(lift, 1e-6)
        out = np.where(lift <= 0, self.max_cop, np.clip(carnot, self.min_cop, self.max_cop))
        # approach models: no asset ceiling; a lift <= 0 gives the model's own COP at zero lift (at this indoor temperature)
        if self.cool_approach_k > 0:
            a = self.cool_approach_k
            cool = self.efficiency * (indoor - a + 273.15) / (np.maximum(lift, 0.0) + 2.0 * a)
            out = np.where(mode > 0, out, np.maximum(cool, self.min_cop))
        if self.heat_approach_k > 0:
            a = self.heat_approach_k
            heat = heat_eff * (indoor + a + 273.15) / (np.maximum(lift, 0.0) + 2.0 * a)
            out = np.where(mode > 0, np.maximum(heat, self.min_cop), out)
        return out

    def for_heating(self, conductance_kw_per_k: float, indoor_c: float, outdoor_c: float, margin: float,
                    min_heat_efficiency: float) -> "HeatPump":
        """Make a cooling-rated pump fit a heating-dominated climate.

        The device parameters in the assets were made for cooling: with their Carnot
        fractions the heating COP at an 18 K lift can fall below 1. Heating uses at least
        ``min_heat_efficiency`` (0 with a heating rating, ``heating_rated``), and ``p_max_kw`` is raised so the pump
        holds ``indoor_c`` at ``outdoor_c`` with ``margin`` spare. Larger nominal powers are kept."""
        pump = replace(self, heat_efficiency=max(self.efficiency if self.heat_efficiency is None else self.heat_efficiency,
                                                 float(min_heat_efficiency)))
        need_kw = margin * conductance_kw_per_k * max(indoor_c - outdoor_c, 0.0) / float(pump.cop(indoor_c, outdoor_c, 1))
        return replace(pump, p_max_kw=max(self.p_max_kw, need_kw))


def cooling_rated(pump: HeatPump, rated_cop: float, rated_indoor_c: float, rated_outdoor_c: float,
                  approach_k: float = 0.0) -> HeatPump:
    """The cooling efficiency that gives ``rated_cop`` at the rating point (AHRI 210/240 A test: 35 C outdoor, 26.7 C
    indoor), the same for every home: replaces the drawn fraction of the asset files. With ``approach_k`` the COP falls with the outdoor temperature like a real unit's (fitted
    to the NREL single-stage curve, see configs/base.yaml) and is bounded by the model's own COP at zero
    lift; without it, by the asset ``max_cop`` (drawn 2.5-5.5, no source), raised to ``rated_cop`` where lower.
    Heating keeps its own fraction (``heating_rated`` / ``for_heating``)."""
    a = float(approach_k)
    if a < 0:
        raise ValueError("approach_k must be >= 0")
    efficiency = float(rated_cop) * (rated_outdoor_c - rated_indoor_c + 2.0 * a) / (rated_indoor_c - a + 273.15)
    # with an approach the COP needs no asset ceiling (``HeatPump.cop``); max_cop then only bounds a plain heating model
    ceiling = max(pump.max_cop, float(rated_cop))
    return replace(pump, efficiency=efficiency, max_cop=ceiling, cool_approach_k=a,
                   heat_efficiency=pump.efficiency if pump.heat_efficiency is None else pump.heat_efficiency)


def heating_rated(pump: HeatPump, rated_cop: float, rated_indoor_c: float, rated_outdoor_c: float,
                  approach_k: float) -> HeatPump:
    """Heating efficiency from a rated COP (AHRI H1 test: 8.33 C outdoor, 21.1 C indoor) with approach ``approach_k``
    (> 0); the heating COP is then bounded by its own value at zero lift (``HeatPump.cop``)."""
    a = float(approach_k)
    if a <= 0:
        raise ValueError("heating_rated needs approach_k > 0 (without it use the minimum Carnot fraction of for_heating)")
    eff = float(rated_cop) * (rated_indoor_c - rated_outdoor_c + 2.0 * a) / (rated_indoor_c + a + 273.15)
    return replace(pump, heat_efficiency=eff, heat_approach_k=a)


def size_for_cooling(pump: HeatPump, zone: "Zone", indoor_c: float, outdoor_c: float, solar_w_m2: float,
                     margin: float, internal_kw: float = 0.0) -> HeatPump:
    """``p_max_kw`` raised so the pump removes ``margin`` x the design sensible load (envelope and ventilation at
    ``outdoor_c``, solar through the windows at ``solar_w_m2``, internal gains ``internal_kw``) at ``indoor_c``; larger
    nominal powers are kept (as ``for_heating``)."""
    load_kw = zone.conductance_kw_per_k * max(outdoor_c - indoor_c, 0.0) + float(zone.free_heat_kw(solar_w_m2, internal_kw))
    need_kw = margin * load_kw / float(pump.cop(indoor_c, outdoor_c, -1))
    return replace(pump, p_max_kw=max(pump.p_max_kw, need_kw))


def linear_model(zone: Zone, pump: HeatPump, indoor0: float, outdoor, free_heat_kw, reference):
    """Affine prediction over K steps: T_{k+1} = c[k] + Mh[k] @ P_heat + Mc[k] @ P_cool.

    ``c`` is the free-floating trajectory. Heating and cooling are separate nonnegative
    inputs; COPs are evaluated at ``reference`` (the comfort target, as in the plants), so
    the prediction is exact. The controller never has to pick a mode: the model stays
    convex and the member's response stays continuous in prices."""
    outdoor = np.asarray(outdoor, float)
    free_heat_kw = np.asarray(free_heat_kw, float)
    reference = np.asarray(reference, float)
    gain = DT / zone.capacity_kwh_per_k
    a = 1.0 - gain * zone.conductance_kw_per_k
    b = gain * (zone.conductance_kw_per_k * outdoor + free_heat_kw)
    K = len(outdoor)
    c = np.empty(K)
    temperature = float(indoor0)
    for k in range(K):
        temperature = a * temperature + b[k]
        c[k] = temperature
    g_heat = gain * pump.cop(reference, outdoor, np.ones(K))
    g_cool = -gain * pump.cop(reference, outdoor, -np.ones(K))
    decay = np.tril(a ** np.subtract.outer(np.arange(K), np.arange(K)).clip(min=0))
    return c, decay * g_heat[None, :], decay * g_cool[None, :]
