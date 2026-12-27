"""Two-node (2R2C) homes from the shared household model (the household model 1.0.0, ResStock homes identified against EnergyPlus).

    C_a dT_a/dt = K_ao (T_o - T_a) + K_am (T_m - T_a) + Q_a
    C_m dT_m/dt = K_mo (T_o - T_m) + K_mg (T_g - T_m) + K_am (T_a - T_m) + Q_m

advanced with the exact zero-order-hold step for DT = 15 min. Same equations, constants and tables as ``hem_world``
(building.py, resstock.py, devices/heat_pump.py); two differences, both so that the members' problems stay convex and
their prediction exact, as for the one-node homes (plants._heat_pump):

* the COP is taken at the comfort target instead of the momentary indoor temperature;
* the unit modulates continuously (as in ``hem_world``), and its standby power (10 W) is left out.

The home keeps its private state (mass temperature) to itself: the published descriptor has the same entries as before,
with C = C_a + C_m and UA = the steady indoor-outdoor conductance.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Mapping

import numpy as np
from scipy.linalg import expm

from .selfcheck import heat_balance
from .plants import DT, Home, HomeView, Outcome
from .thermal import Zone

AIR_WH_PER_M3K = 1.2 * 1006.0 / 3600.0
H_MS = 9.1                      # W/(m2 K), ISO 13790
R_SE = 0.04                     # m2 K/W, ISO 6946
OPAQUE_ABSORPTANCE = 0.6
PERSON_GAIN_KW = 0.2 / 3.0
GROUND_MEAN, GROUND_AMPLITUDE, GROUND_COLDEST_DAY = 16.2, 4.4, 60.0
FRONT = {"North": 0, "Northeast": 45, "East": 90, "Southeast": 135, "South": 180, "Southwest": 225, "West": 270, "Northwest": 315}
SITE = {"latitude": 37.24, "longitude": -120.88, "timezone": "America/Los_Angeles"}
SPIN_UP_DAYS = 7
LOWEST_SUN = np.sin(np.radians(3.0))


@dataclass(frozen=True)
class CoilPump:
    """Heat pump with separate indoor / outdoor coil approaches and a delivered share per mode (hem_world HeatPump).
    ``cop`` is the DELIVERED sensible heat per kWh of electricity at the comfort target."""

    p_max_kw: float
    eta_cool: float
    eta_heat: float
    d_in: float
    d_out: float
    share_cool: float
    share_heat: float
    capacity_kw: float            # most heat the unit removes when cooling (at the coil)
    max_cop: float = 6.0

    def unit_cop(self, indoor, outdoor, mode):
        indoor, outdoor, mode = np.broadcast_arrays(np.asarray(indoor, float), np.asarray(outdoor, float), np.asarray(mode))
        lift = np.where(mode > 0, indoor - outdoor, outdoor - indoor) + self.d_in + self.d_out
        useful = np.where(mode > 0, indoor + self.d_in, indoor - self.d_in) + 273.15
        eta = np.where(mode > 0, self.eta_heat, self.eta_cool)
        return np.where(lift <= 0, self.max_cop, np.minimum(eta * useful / np.maximum(lift, 1e-6), self.max_cop))

    def cop(self, indoor, outdoor, mode):
        return self.unit_cop(indoor, outdoor, mode) * np.where(np.asarray(mode) > 0, self.share_heat, self.share_cool)

    def cool_limit_kw(self, indoor, outdoor):
        return np.minimum(self.p_max_kw, self.capacity_kw / self.unit_cop(indoor, outdoor, -1))


@dataclass(frozen=True)
class House:
    """Exact 15-minute step x' = A x + B [T_out, Q_air, Q_mass] with x = [T_air, T_mass], heat in kW."""

    A: np.ndarray
    B: np.ndarray
    k_ao: float
    k_am: float
    k_mo: float
    k_mg: float
    c_a: float                    # kWh/K
    c_m: float
    window_m2: float              # window area x SHGC x identified factor
    opaque_m2: float
    to_air: float
    occupant_kw: float
    appliance_share: float

    @classmethod
    def build(cls, home: Mapping, dyn: Mapping) -> "House":
        air = AIR_WH_PER_M3K * home["Volume [m3]"] / 1000.0
        floor, windows, top = home["Floor Area [m2]"], home["Window Area [m2]"], home["Top Area [m2]"]
        walls = home["Wall Area [m2]"] - windows
        opaque = dyn["Opaque U-value Factor [-]"] * (walls * home["Wall U-value [W/m2K]"] + top * home["Top U-value [W/m2K]"]) / 1000.0
        c_a = dyn["Air Capacity over Air Alone [-]"] * air
        c_m = dyn["Mass Capacity [kJ/m2K]"] * floor / 3600.0
        k_ao = air * dyn["Air Change Factor [-]"] * home["Air Change Rate [1/h]"] + home["Window U-value [W/m2K]"] * windows / 1000.0
        k_am = H_MS * dyn["Mass Area over Floor Area [-]"] * floor / 1000.0
        k_mg = dyn["Ground Conductance [W/m2K]"] * floor / 1000.0
        a = np.array([[-(k_ao + k_am) / c_a, k_am / c_a], [k_am / c_m, -(k_am + opaque + k_mg) / c_m]])
        b = np.array([[k_ao / c_a, 1.0 / c_a, 0.0], [opaque / c_m, 0.0, 1.0 / c_m]])
        block = np.zeros((5, 5)); block[:2, :2], block[:2, 2:] = a, b
        phi = expm(block * DT)
        return cls(phi[:2, :2], phi[:2, 2:], k_ao, k_am, opaque, k_mg, c_a, c_m,
                   windows * home["Window SHGC [-]"] * dyn["Window Solar Factor [-]"],
                   OPAQUE_ABSORPTANCE * R_SE * opaque * 1000.0 * dyn["Opaque Solar Factor [-]"],
                   dyn["Window Gain to Air [-]"], home["Occupants [-]"] * PERSON_GAIN_KW, dyn["Indoor Share of Base Load [-]"])

    def total_ua(self) -> float:
        return self.k_ao + self.k_am * self.k_mo / (self.k_am + self.k_mo)

    def free(self, window_w, solar_w, ground_c, internal_kw):
        """(Q_air, Q_mass) in kW without the heat pump."""
        win = self.window_m2 * np.asarray(window_w) / 1000.0
        return (self.to_air * win + internal_kw,
                (1.0 - self.to_air) * win + self.opaque_m2 * np.asarray(solar_w) / 1000.0 + self.k_mg * np.asarray(ground_c))

    def step(self, x, outdoor, q_air, q_mass):
        return self.A @ x + self.B @ np.array([outdoor, q_air, q_mass])

    def free_floating(self, outdoor, q_air, q_mass) -> float:
        """Indoor temperature the house settles at under constant conditions without the heat pump."""
        return float(np.linalg.solve(np.eye(2) - self.A, self.B @ np.array([outdoor, q_air, q_mass]))[0])


@dataclass(frozen=True)
class ZoneView2:
    """What the planner needs: ``x`` now, the house, and its free heat over the window."""

    house: House
    x: np.ndarray
    outdoor: np.ndarray
    q_air: np.ndarray
    q_mass: np.ndarray

    def linear(self, pump: CoilPump, reference):
        """c, Mh, Mc as ``thermal.linear_model``: T_air[k+1] = c[k] + Mh[k] @ P_heat + Mc[k] @ P_cool."""
        h, K = self.house, len(reference)
        c = np.empty(K); x = np.asarray(self.x, float)
        for k in range(K):
            x = h.step(x, self.outdoor[k], self.q_air[k], self.q_mass[k])
            c[k] = x[0]
        response = np.empty(K); v = h.B[:, 1].copy()
        for k in range(K):
            response[k] = v[0]; v = h.A @ v
        lag = np.subtract.outer(np.arange(K), np.arange(K))
        M = np.where(lag >= 0, response[lag.clip(min=0)], 0.0)
        outdoor = self.outdoor[:K]
        return c, M * pump.cop(reference, outdoor, np.ones(K))[None, :], -M * pump.cop(reference, outdoor, -np.ones(K))[None, :]


@dataclass(frozen=True)
class HomeView2(HomeView):
    zone2: ZoneView2 | None = None
    cool_limit: np.ndarray | None = None


@dataclass
class Home2(Home):
    house: House | None = None
    window_w: np.ndarray | None = None     # irradiance behind the windows, year + wrap
    ground_c: np.ndarray | None = None
    mass_c: float = 0.0

    def internal_kw(self, base, occupancy):
        return self.house.appliance_share * np.asarray(base, float) + self.house.occupant_kw * np.asarray(occupancy, float)

    def free_heat(self, t: int, K: int):
        idx = np.clip(np.arange(t, t + K), 0, len(self.window_w) - 1)
        return self.house.free(self.window_w[idx], self.shared.window("solar", t, K), self.ground_c[idx],
                               self.internal_kw(self.traces.window("base_load", t, K), self.traces.window("occupancy", t, K)))

    def reset(self, t0, rng) -> None:
        super().reset(t0, rng)
        self.mass_c = self.settled_mass()

    def settled_mass(self) -> float:
        """Mass temperature at ``t`` after SPIN_UP_DAYS days with the indoor air at the comfort target (weather, sun and
        ground of those days; internal gains reach only the air; before 1 January the first day repeats)."""
        idx = np.arange(self.t - 96 * SPIN_UP_DAYS, self.t)
        idx = np.where(idx < 0, idx % 96, idx)
        h = self.house
        air, outdoor = np.asarray(self.traces.target)[idx], np.asarray(self.shared.outdoor)[idx]
        _, q_mass = h.free(self.window_w[idx], np.asarray(self.shared.solar)[idx], self.ground_c[idx], 0.0)
        k = h.k_am + h.k_mo + h.k_mg
        toward = (h.k_am * air + h.k_mo * outdoor + q_mass) / k           # what the mass tends to in each slot
        keep = np.exp(-k * DT / h.c_m)
        mass = float(np.mean(toward[:96]))
        for value in toward:
            mass = keep * mass + (1.0 - keep) * float(value)
        return float(mass)

    def view(self, horizon: int) -> HomeView2:
        base = super().view(horizon)
        q_air, q_mass = self.free_heat(self.t, int(horizon))
        zone2 = ZoneView2(self.house, np.array([self.indoor_c, self.mass_c]), base.outdoor, q_air, q_mass)
        return HomeView2(**{k: getattr(base, k) for k in HomeView.__dataclass_fields__}, zone2=zone2,
                         cool_limit=self.pump.cool_limit_kw(base.target, base.outdoor))

    def step(self, command: Mapping[str, float]) -> Outcome:
        t = self.t
        outdoor, target = float(self.shared.outdoor[t]), float(self.traces.target[t + 1])
        q_air, q_mass = self.free_heat(t, 1)
        x = np.array([self.indoor_c, self.mass_c])
        limited = dict(command)
        limited["cool_kw"] = min(float(command.get("cool_kw", 0.0)), float(self.pump.cool_limit_kw(target, outdoor)))
        before = self.zone
        outcome = super().step(limited)                      # battery, PV, base load and metering; its one-node air step is replaced
        from .plants import _heat_pump                       # noqa: PLC0415
        _, heat = _heat_pump(self.pump, limited, target, outdoor)
        after = self.house.step(x, outdoor, float(q_air[0]) + heat, float(q_mass[0]))
        heat_balance(self.house, t, x, after, outdoor, float(q_air[0]) + heat, float(q_mass[0]))
        self.indoor_c, self.mass_c = (float(v) for v in after)
        assert self.zone is before
        return Outcome(power_kw=outcome.power_kw, indoor_c=self.indoor_c)


def solar_geometry(year: int, n: int):
    """Sun elevation / azimuth and extraterrestrial irradiance for ``n`` 15-minute slots of the local clock (Spencer 1971),
    as hem_world.solar.sun_position at the middle of each slot."""
    import pandas as pd  # noqa: PLC0415
    clock = pd.date_range(f"{year}-01-01", periods=n, freq="15min") + pd.Timedelta(minutes=7.5)
    utc = clock.tz_localize(SITE["timezone"], ambiguous=np.ones(n, dtype=bool), nonexistent=pd.Timedelta(hours=1)).tz_convert("UTC")
    hours = utc.hour.to_numpy() + utc.minute.to_numpy() / 60.0
    y = 2 * np.pi * (utc.dayofyear.to_numpy() - 1 + (hours - 12) / 24) / 365.0
    dec = (0.006918 - 0.399912 * np.cos(y) + 0.070257 * np.sin(y) - 0.006758 * np.cos(2 * y) + 0.000907 * np.sin(2 * y)
           - 0.002697 * np.cos(3 * y) + 0.00148 * np.sin(3 * y))
    eot = 229.18 / 60 * (0.000075 + 0.001868 * np.cos(y) - 0.032077 * np.sin(y) - 0.014615 * np.cos(2 * y) - 0.040849 * np.sin(2 * y))
    ha = np.radians(15 * (hours + SITE["longitude"] / 15 + eot - 12))
    phi = np.radians(SITE["latitude"])
    sine = np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(ha)
    az = np.arctan2(np.sin(ha), np.cos(ha) * np.sin(phi) - np.tan(dec) * np.cos(phi))
    extra = 1361.0 * (1 + 0.033 * np.cos(2 * np.pi * clock.dayofyear.to_numpy() / 365.0))
    return np.degrees(np.arcsin(np.clip(sine, -1, 1))), (np.degrees(az) + 180) % 360, extra


def window_irradiance(horizontal, elevation, azimuth, extra, front: float):
    """Mean irradiance on windows of equal area on four facades (hem_world.solar: Erbs split, isotropic sky, albedo 0.2)."""
    ghi = np.maximum(np.asarray(horizontal, float), 0.0)
    sine = np.sin(np.radians(elevation)); up = sine > LOWEST_SUN
    kt = np.where(up, ghi / (extra * np.maximum(sine, LOWEST_SUN)), 0.0)
    share = np.where(kt <= 0.22, 1 - 0.09 * kt,
                     np.where(kt <= 0.80, 0.9511 - 0.1604 * kt + 4.388 * kt ** 2 - 16.638 * kt ** 3 + 12.336 * kt ** 4, 0.165))
    diffuse = ghi * np.where(up, share, 1.0)
    beam = np.minimum((ghi - diffuse) / np.maximum(sine, LOWEST_SUN), extra)
    direct = 0.0
    for side in (0.0, 90.0, 180.0, 270.0):
        cos = np.maximum(np.cos(np.radians(elevation)) * np.cos(np.radians(azimuth - front - side)), 0.0)
        direct = direct + cos * np.clip(1 - 0.1 * (1 / np.maximum(cos, 0.05) - 1), 0, 1) / 4
    return np.where(up, beam * direct, 0.0) + diffuse / 2 + 0.2 * ghi / 2


@lru_cache(maxsize=4)
def load_tables(homes: str, homes_sha256: str, dynamics: str, dynamics_sha256: str) -> tuple:
    """Rows of the 1000 homes of the shared household model: (homes.csv, dynamics.csv), each checked against its SHA-256."""
    import csv  # noqa: PLC0415
    out = []
    for path, expected in ((homes, homes_sha256), (dynamics, dynamics_sha256)):
        data = Path(path).read_bytes()
        found = hashlib.sha256(data).hexdigest()
        if found != expected:
            raise ValueError(f"SHA-256 of {path} is {found}, the configuration says {expected}")
        rows = {}
        for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
            rows[int(row["Household [-]"])] = {k: _number(v) for k, v in row.items()}
        out.append(rows)
    return tuple(out)


def _number(text: str):
    try:
        return float(text)
    except ValueError:
        return text


def two_node(home: Home, record: Mapping, dynamics: Mapping, year: int) -> Home2:
    """``home`` with the envelope, internal gains and heat pump of a home of the shared household model; base load, battery,
    PV, behaviour and preferences stay."""
    h, d = record, dynamics
    house = House.build(h, d)
    pump = CoilPump(0.0, d["Carnot Efficiency [-]"], d["Heating Carnot Efficiency [-]"], d["Indoor Coil Approach [K]"],
                    d["Outdoor Coil Approach [K]"], d["Cooling Distribution Efficiency [-]"], d["Heating Distribution Efficiency [-]"],
                    h["Cooling Capacity [kW]"])
    pump = replace(pump, p_max_kw=float(h["Cooling Capacity [kW]"] / pump.unit_cop(26.7, 35.0, -1)))
    n = len(home.shared.solar)
    el, az, extra = solar_geometry(year, n)
    day = np.arange(n) // 96 + 1
    fields = {k: getattr(home, k) for k in Home.__dataclass_fields__}
    fields.update(pump=pump, zone=Zone(house.c_a + house.c_m, house.total_ua(), house.window_m2))
    return Home2(**fields, house=house, window_w=window_irradiance(home.shared.solar, el, az, extra, FRONT[d["Front [-]"]]),
                 ground_c=GROUND_MEAN - GROUND_AMPLITUDE * np.cos(2 * np.pi * (day - GROUND_COLDEST_DAY) / 365.0))
