"""The community as seen from outside: the only door between the world and any method.

Public (coordinator) side
    member_ids, kinds, storage_spec          static public facts
    reset(t0)                                start an episode at absolute slot t0
    observe() -> Observation                 tariff, known caps, storage state, member descriptors
    step(surcharges, storage_kw) -> StepResult
                                             announce surcharges from now on, run one slot
    probe(member_id, surcharges) -> (L,) kW  non-executed trajectory probe (Assumption 1')

Evaluation side (``audit_*``): private costs and counterfactual welfare. Methods must not call them.
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field, replace
from typing import Any, Mapping

import numpy as np

from .config import Config
from . import guard
from . import data as data_lib
from . import shared_data
from . import week as week_lib
from .controllers import EVScheduler, HomeMPC, IndustrialScheduler, OfficeMPC
from .house2 import load_tables, two_node
from . import selfcheck
from .grid import EventCalendar, SurchargeSchedule, hottest_days, tou_price, tou_vector, seasonal, summer_slots
from .plants import DataCenter, EVStation, Home, IndustrialLine, Office, Outcome, Storage, office_occupied
from .preferences import Preferences, _rng, draw, stage_cost
from .rules import EVRule, HomeRule, IndustrialRule, OfficeRule, draw_rule_settings
from .view import CoordinatorView
from .thermal import DT, HeatPump, Zone, cooling_rated, heating_rated, size_for_cooling

KINDS = ("residential", "ev", "commercial", "industrial", "data_center")


@dataclass
class Member:
    member_id: str
    kind: str
    plant: Any
    controller: Any            # None for rigid members
    prefs: Preferences
    policy: str = "mpc"        # mpc (optimiser) | rule | none (rigid)


POLICIES = ("mpc", "rule")


def _policy_assignment(spec, member_ids: list[str], seed, kind: str) -> list[str]:
    """Policy of each member of one class. ``spec`` is a policy name, or shares
    per policy {mpc: a, rule: b}; shares become counts (largest remainder) assigned by a seeded
    shuffle. ``seed`` is the policy seed, or (policy seed, world seed) when the assignment
    changes with the world seed."""
    if spec is None:
        return ["mpc"] * len(member_ids)
    if isinstance(spec, str):
        if spec not in POLICIES:
            raise ValueError(f"unknown policy {spec!r}")
        return [spec] * len(member_ids)
    shares = {k: float(v) for k, v in spec.items() if float(v) > 0}
    if not shares or any(k not in POLICIES for k in shares):
        raise ValueError(f"bad policy shares {spec!r}")
    n, total = len(member_ids), sum(shares.values())
    exact = {k: n * v / total for k, v in shares.items()}
    counts = {k: int(np.floor(v)) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - counts[k], reverse=True)[: n - sum(counts.values())]:
        counts[k] += 1
    pool = [k for k in POLICIES if k in counts for _ in range(counts[k])]
    order = np.random.default_rng([*np.atleast_1d(seed).tolist(), _stable_id(kind)]).permutation(n)
    return [pool[i] for i in order]


def _device_assignment(n_homes: int, mix: Mapping | None, seed: int) -> list[tuple[bool, bool]]:
    """(has_pv, has_battery) per home. ``mix`` counts homes per class
    {pv_battery, pv_only, battery_only, none}; homes are assigned by a seeded shuffle.
    Without a mix every home keeps both, as in the device parameters."""
    if not mix:
        return [(True, True)] * n_homes
    kinds = {"pv_battery": (True, True), "pv_only": (True, False), "battery_only": (False, True), "none": (False, False)}
    pool = [kinds[k] for k, n in mix.items() for _ in range(int(n))]
    if len(pool) != n_homes:
        raise ValueError(f"der_mix counts {len(pool)} homes, community has {n_homes}")
    order = np.random.default_rng(seed).permutation(n_homes)
    return [pool[i] for i in order]


@dataclass
class Ledger:
    energy_cost: float = 0.0       # at the tariff
    surcharge_paid: float = 0.0        # on imports: a transfer to the community
    surcharge_received: float = 0.0    # on exports (community.surcharge_on: net): a transfer from the community
    discomfort: float = 0.0
    inconvenience: float = 0.0
    unserved_kwh: float = 0.0
    export_value: float = 0.0          # exports at the tariff less what they are paid: what they save the community

    def private_cost(self) -> float:
        """Cost that is not a transfer inside the community."""
        return self.energy_cost + self.discomfort + self.inconvenience


@dataclass(frozen=True)
class Observation:
    t: int
    tou: np.ndarray                    # (L,) tariff for slots t .. t+L-1
    known_caps: np.ndarray             # (L,) import caps known at t
    storage_soc: float
    descriptors: Mapping[str, np.ndarray]
    last_meters: Mapping[str, float]
    forecast: Mapping[str, np.ndarray] = field(default_factory=dict)   # public weather forecast over the L slots


@dataclass(frozen=True)
class StepResult:
    t: int
    meters: Mapping[str, float]
    load_kw: float
    storage_kw: float
    pcc_kw: float
    cap_kw: float
    violation_kw: float
    surcharge: float
    tou: float



def exogenous_traces(config: Config):
    """(SharedTraces, library cache or None) of the world ``config`` describes: the trace files, or the
    public data library with ``data.source: shared`` (shared_data.py). The one place that decides
    which weather, solar, office and tariff traces a world and everything trained for it sees."""
    community = config.section("community")
    data_cfg = config.raw.get("data") or {}
    if data_cfg.get("source", "files") != "shared":
        if week_lib.from_config(community) != week_lib.SIMPLE:
            raise ValueError("community.week: calendar needs data.source: shared")
        return data_lib.SharedTraces.load(config.path("member_assets"), community.get("weather")), None
    library = shared_data.load_cache(data_cfg, (config.source.parent / str(data_cfg["cache"])).resolve())
    commercial = library.get("commercial_base")
    if commercial is None:                           # until the office trace is in the library (trace files)
        traces = data_lib.SharedTraces.load(config.path("member_assets"), community.get("weather"))
        commercial = np.resize(traces.commercial_base[: -data_lib.WRAP_SLOTS], len(library["outdoor"]))
    traces = data_lib.SharedTraces.from_arrays(library, commercial)
    week = week_lib.from_config(community)
    return (traces if week == week_lib.SIMPLE else replace(traces, week=week)), library

def make_calendar(config: Config, outdoor: np.ndarray) -> EventCalendar:
    """The capacity-event calendar of ``config``. ``community.event.calendar`` (default ``daily`` = one event a day,
    caps from ``cap_table``): ``hottest_k`` keeps only the ``hottest.k`` days of ``hottest.days`` [first, past) with
    the highest daily maximum outdoor temperature (the world's public weather trace ``outdoor``), every one at the
    single cap ``hottest.cap_kw``; start and duration as the daily calendar draws them, no event on other days.
    ``none``: no event on any day."""
    community = config.section("community")
    event = community["event"]
    args = (int(event["calendar_seed"]), float(community["import_cap_kw"]), tuple(event["depth_kw"]),
            tuple(event["duration_hours"]), float(event["notice_hours"]), tuple(event.get("start_hours", (0.0, 24.0))),
            data_lib.load_event_caps(config.source.parent / event["cap_table"]) if event.get("cap_table") else None)
    within = {"within_day": True} if event.get("within_day", False) else {}
    kind = str(event.get("calendar", "daily"))
    if kind == "daily":
        return EventCalendar(*args, **within)
    if kind == "none":                                 # no capacity event on any day
        return EventCalendar(*args, event_days=())
    if kind == "relative":
        return relative_calendar(config, outdoor, args, **within)
    if kind == "hottest_k":
        spec = event["hottest"]
        days = hottest_days(np.asarray(outdoor, dtype=float), *spec["days"], int(spec["k"]))
        return EventCalendar(*args, event_days=days, fixed_cap=float(spec["cap_kw"]), **within)
    raise ValueError(f"unknown community.event.calendar {kind!r}")


def event_days_of(event: Mapping, year: int, outdoor: np.ndarray) -> list[int]:
    """Event days of ``community.event.days``: ``season`` = every day of the season (``event.season``: [MM-DD, MM-DD],
    inclusive, of ``community.year``); ``tmax_threshold`` = the season days whose daily maximum of the public outdoor
    temperature (standing for the day-ahead forecast) reaches ``event.t_threshold_c``, a constant fixed on the history
    year; ``hottest_k`` (earlier rule,
    kept as an option; needs the whole season, i.e. hindsight) = the ``event.hottest_k`` season days with the highest
    daily maximum (ties: earlier day)."""
    import datetime as _dt  # noqa: PLC0415
    first = _dt.date.fromisoformat(f"{year}-{event['season'][0]}")
    last = _dt.date.fromisoformat(f"{year}-{event['season'][1]}")
    d0 = (first - _dt.date(year, 1, 1)).days
    d1 = (last - _dt.date(year, 1, 1)).days + 1
    rule = str(event.get("days", "season"))
    if rule == "season":
        return list(range(d0, d1))
    if rule == "hottest_k":
        return hottest_days(np.asarray(outdoor, dtype=float), d0, d1, int(event["hottest_k"]))
    if rule == "tmax_threshold":
        t = float(event["t_threshold_c"])
        return [d for d in range(d0, d1) if daily_max_temperature(outdoor, d) >= t]
    raise ValueError(f"community.event.days {rule!r}")


RHO_STREAM = 0x5250          # own stream of the curtailment ratio: start and duration draws stay as they were


def daily_max_temperature(outdoor: np.ndarray, day: int) -> float:
    return float(np.max(np.asarray(outdoor, dtype=float)[day * 96 : (day + 1) * 96]))


def curtailment_ratio(spec, calendar_seed: int, year: int, day: int, tmax: float | None = None) -> float:
    """rho_e of the event of ``day``: the upstream node's curtailment ratio, a function of (calendar_seed, year, day)
    and, for ``draw: temperature``, the day's public maximum outdoor temperature only -- never of the community's load.
    ``spec``: a number (constant), or {draw: uniform, range: [lo, hi]} | {draw: constant, value: x} |
    {draw: temperature, range: [lo, hi], weight: w, t_range: [T_lo, T_hi]}: rho = lo + (hi - lo) (w z + (1 - w) u),
    z = clip((T_max - T_lo) / (T_hi - T_lo), 0, 1), u ~ U[0, 1] from the day's stream."""
    if isinstance(spec, (int, float)):
        return float(spec)
    kind = str(spec.get("draw", "uniform"))
    if kind == "constant":
        return float(spec["value"])
    lo, hi = (float(v) for v in spec["range"])
    u = float(np.random.default_rng(np.random.SeedSequence([int(calendar_seed), int(year), int(day), RHO_STREAM])).random())
    if kind == "uniform":
        return lo + (hi - lo) * u
    if kind == "temperature":
        w = float(spec.get("weight", 0.5))
        t_lo, t_hi = (float(v) for v in spec["t_range"])
        z = min(max((float(tmax) - t_lo) / (t_hi - t_lo), 0.0), 1.0)
        return lo + (hi - lo) * (w * z + (1.0 - w) * u)
    raise ValueError(f"community.event.rho.draw {kind!r}")


SEASON_OF_MONTH = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                   6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}


def season_of(year: int, day: int) -> str:
    """Meteorological season of day-of-year ``day`` (0 = 1 January) of ``year`` (December belongs to that year's winter)."""
    import datetime as _dt  # noqa: PLC0415
    return SEASON_OF_MONTH[(_dt.date(int(year), 1, 1) + _dt.timedelta(days=int(day))).month]


def reference_kw(event: Mapping, start: int, end: int, year: int | None = None) -> float:
    """P_ref of an event on slots [start, end): ``event.p_ref_kw`` (one constant), or with ``event.p_ref_profile_kw``
    (96 values: a reference load profile by slot of day, fixed on the history year) its maximum over the event's slots
    of day -- the upstream node's reference loading of the connection point in that window.

    The profile is the summer one (June-August). Events in other seasons take the season's own profile from ``event.p_ref_seasonal_kw`` ({winter, spring, autumn}: 96 values each,
    the same rule on the history year's days of that season); with ``year`` given, an event outside summer without it is
    refused rather than read against the summer profile."""
    profile = event.get("p_ref_profile_kw")
    if profile is None:
        return float(event["p_ref_kw"])
    if year is not None:
        season = season_of(year, int(start) // 96)
        if season != "summer":
            seasonal = event.get("p_ref_seasonal_kw") or {}
            if season not in seasonal:
                raise ValueError(f"event on day {int(start) // 96} of {year} ({season}): no p_ref_seasonal_kw.{season}")
            profile = seasonal[season]
    prof = np.asarray(profile, dtype=float)
    if prof.shape != (96,):
        raise ValueError("community.event.p_ref_profile_kw needs 96 values (slots of the day)")
    return float(prof[np.arange(start, max(end, start + 1)) % 96].max())


def relative_calendar(config: Config, outdoor: np.ndarray, args: tuple, within_day: bool = False) -> EventCalendar:
    """``community.event.calendar: relative``: on the event days
    (``event.days``), cap = P_ref (1 - rho_e) with ``event.cap_rule: reference`` (default): P_ref = reference_kw (a
    constant ``event.p_ref_kw`` or the maximum of a by-slot reference profile over the event window), fixed once on
    the history year; rho_e = the upstream node's
    curtailment ratio (``event.rho``, curtailment_ratio), independent of the community's load that day. Start,
    duration and notice as the calendar draws them. ``cap_rule: baseline`` (comparison only): cap = (1 - rho_e) B_d,
    B_d from ``event.baseline_table`` (the uncoordinated event-window peak, scripts/event_baseline.py). Both are world
    settings: they read the year, the calendar seed, public weather and constants fixed on the history year."""
    community = config.section("community")
    event = community["event"]
    year, seed = int(community["year"]), int(event["calendar_seed"])
    days = event_days_of(event, year, outdoor)
    rho = {d: curtailment_ratio(event["rho"], seed, year, d, daily_max_temperature(outdoor, d)) for d in days}
    bad = {d: r for d, r in rho.items() if not 0.0 <= r < 1.0}
    if bad:
        raise ValueError(f"curtailment ratio outside [0, 1): {list(bad.items())[:3]}")
    rule = str(event.get("cap_rule", "reference"))
    if rule == "reference":
        cal = EventCalendar(*args[:6], event_days=days, within_day=within_day)
        caps = {d: round(reference_kw(event, *cal.event(d)[:2], year=year) * (1.0 - rho[d]), 3) for d in days}
    elif rule == "baseline":
        table = data_lib.load_event_caps(config.source.parent / str(event["baseline_table"]))
        missing = [d for d in days if d not in table]
        if missing:
            raise ValueError(f"baseline table has no B_d for event days {missing[:5]}...")
        caps = {d: round((1.0 - rho[d]) * float(table[d]), 3) for d in days}
    else:
        raise ValueError(f"community.event.cap_rule {rule!r}")
    return EventCalendar(*args[:6], caps, event_days=days, within_day=within_day)


class World:
    def __init__(self, config: Config, seed: int, forward_share: float | None = None, policy: str | None = None):
        """``policy`` overrides the ``policies`` config section for every responsive member
        (a pure-policy scenario: "mpc" or "rule")."""
        self.config = config
        self.seed = int(seed)
        self.world_version = guard.checked(config.raw, config.source)   # a study's checks; refuses a world it was not set up with
        self._closed = guard.closed_reason(config.raw)                  # a year that may not be simulated yet
        community = config.section("community")
        members = config.section("members")
        prefs_cfg = config.section("preferences")
        share = float(prefs_cfg["forward_share"] if forward_share is None else forward_share)
        self.horizon_slots = int(members["horizon_slots"])
        self.tariff = dict(community["tou"])
        self.feed_in = float(community["feed_in_tariff"])
        # what the surcharge applies to: ``import`` = purchases only; ``net`` = net consumption, so an exported kWh earns
        # feed-in + surcharge: it relieves the connection exactly as a kWh not bought
        self.surcharge_on = str(community.get("surcharge_on", "import"))
        if self.surcharge_on not in ("import", "net"):
            raise ValueError(f"community.surcharge_on {self.surcharge_on!r}")
        self.L = config.horizon
        assets = config.path("member_assets")
        self.shared, library = exogenous_traces(config)
        # a world of another year draws other EV arrivals for the same (seed, slot): community.rng_year enters the
        # reset streams
        self._rng_year = [int(community["rng_year"])] if community.get("rng_year") is not None else []
        if self.shared.price is not None:
            self.tariff = self.shared.price
        lowest = float(np.min(self.tariff)) if isinstance(self.tariff, np.ndarray) else min(self.tariff.values())
        if self.feed_in >= lowest:        # the members' problems are convex only while buying costs more than selling earns
            raise ValueError(f"feed-in tariff {self.feed_in} is not below the lowest tariff {lowest}")
        self.summer = summer_slots(int(community["year"])) if community.get("year") else None      # tariff season
        self.schedule = SurchargeSchedule()
        self.members: list[Member] = []

        def forward(member_id: str) -> bool:
            return bool(_rng(member_id, "forward").random() < share)

        policies = config.raw.get("policies") or {}
        rules_cfg = config.raw.get("rules")
        policy_seed = int(policies.get("seed", 0)) if isinstance(policies, Mapping) else 0
        if isinstance(policies, Mapping) and policies.get("per_world_seed", False):
            policy_seed = (policy_seed, self.seed)       # a new draw of the mix in every world seed
        def assign(kind: str, ids: list[str]) -> list[str]:
            chosen = _policy_assignment(policy if policy is not None else policies.get(kind), ids, policy_seed, kind)
            if "rule" in chosen and rules_cfg is None:
                raise KeyError("rule policies need a 'rules' config section")
            return chosen

        res = members["residential"]
        n_homes = int(community["n_residential"])
        devices = _device_assignment(n_homes, res.get("der_mix"), int(res.get("der_seed", 0)))
        home_policies = assign("residential", [f"res_{i:04d}" for i in range(1, n_homes + 1)])
        disclosure = dict(res.get("disclosure") or {})       # realistic residential descriptor
        for index in range(1, n_homes + 1):
            hid = f"{index:04d}"
            traces, params = data_lib.load_home(assets, hid, library)
            has_pv, has_battery = devices[index - 1]
            plant = Home.from_params(hid, traces, self.shared, params, res.get("heat_pump_design"), has_pv, has_battery,
                                     float(res.get("battery_loss", 0.0)), res.get("cooling_design"))
            if res.get("houses"):                # homes of the shared household model (house2.py)
                spec, base = res["houses"], config.source.parent / str(config.section("data")["library"])
                homes, dynamics = load_tables(str(base / spec["homes"][0]), spec["homes"][1],
                                              str(base / spec["dynamics"][0]), spec["dynamics"][1])
                number = int(spec["household"][hid])
                identified = dict(dynamics[number])
                if spec.get("heating_share"):    # winter correction of the heat reaching the rooms, by home of the shared model
                    identified["Heating Distribution Efficiency [-]"] = float(spec["heating_share"][number])
                plant = two_node(plant, homes[number], identified, int(community["year"]))
            plant.pv_performance_ratio = float(res.get("pv_performance_ratio", 1.0))
            plant.summer_slots = self.summer
            if disclosure.get("enabled", False):
                plant.disclose(float(disclosure.get("sigma", 0.3)), int(disclosure.get("seed", 20261220)))
            mid = f"res_{hid}"
            prefs = draw(mid, "residential", plant.pump.p_max_kw + plant.battery.charge_kw, prefs_cfg, forward(mid))
            kind_policy = home_policies[index - 1]
            if kind_policy == "rule":
                controller = HomeRule(draw_rule_settings(mid, "residential", rules_cfg, has_pv))
            else:
                controller = HomeMPC(prefs, self.horizon_slots, res["terminal_value"], self.feed_in)
            self.members.append(Member(mid, "residential", plant, controller, prefs, kind_policy))

        ev = members["ev_station"]
        plant = EVStation(int(ev["ports"]), float(ev["p_max_kw"]), float(ev["arrival_prob"]), tuple(ev["arrival_hours"]),
                          tuple(ev["energy_kwh"]), tuple(int(v) for v in ev["dwell_slots"]), float(ev.get("charger_loss", 0.0)),
                          self.L if ev.get("publish_envelope", False) else 0, week=self.shared.week)
        self.publish_ev_plan = bool(ev.get("publish_plan", False))
        # the drivers' inconvenience is per kW of deviation as stated for the charger range ``preference_range_kw``
        # (default: the charger power); with the 11.5 kW chargers the year worlds keep the 22 kW
        # range, so a kW of deviation costs the drivers what it did before (their preference is not the charger's)
        prefs = draw("ev", "ev", float(ev.get("preference_range_kw") or plant.p_max_kw), prefs_cfg, forward("ev"))
        (p,) = assign("ev", ["ev"])
        controller = {"rule": lambda: EVRule(draw_rule_settings("ev", "ev", rules_cfg)),
                      "mpc": lambda: EVScheduler(prefs)}[p]()
        self.members.append(Member("ev", "ev", plant, controller, prefs, p))

        office = members["office"]
        zone = Zone(float(office["capacity_kwh_per_k"]), float(office["conductance_kw_per_k"]), float(office["solar_aperture_m2"]))
        pump = HeatPump(float(office["hvac_kw"]), float(office["efficiency"]), float(office["max_cop"]))
        # gains: people when open plus the metered lighting and equipment, or (without people_gain_kw) two fixed levels
        metered = office.get("people_gain_kw") is not None
        gain_open, gain_closed = ((float(office["people_gain_kw"]), 0.0) if metered
                                  else (float(office["internal_gain_kw"]), float(office["unoccupied_gain_kw"])))
        design_gain = gain_open + (float(np.max(self.shared.commercial_base)) if metered else 0.0)
        if office.get("cooling_design"):                     # rated like the homes (config members.office.*_design)
            d = office["cooling_design"]
            pump = cooling_rated(pump, float(d["rated_cop"]), float(d["rated_indoor_c"]), float(d["rated_outdoor_c"]),
                                 float(d["approach_k"]))
            pump = size_for_cooling(pump, zone, float(d["indoor_c"]), float(d["outdoor_c"]), float(d["solar_w_m2"]),
                                    float(d["margin"]), design_gain)
        if office.get("heat_pump_design"):
            d = office["heat_pump_design"]
            r = d["rated"]
            pump = heating_rated(pump, float(r["rated_cop"]), float(r["rated_indoor_c"]), float(r["rated_outdoor_c"]),
                                 float(r["approach_k"]))
            pump = pump.for_heating(zone.conductance_kw_per_k, float(d["indoor_c"]), float(d["outdoor_c"]),
                                    float(d["margin"]), 0.0)
        plant = Office(self.shared, zone, pump, gain_open, gain_closed, metered)
        prefs = draw("office", "commercial", pump.p_max_kw, prefs_cfg, forward("office"))
        (p,) = assign("commercial", ["office"])
        controller = {"rule": lambda: OfficeRule(draw_rule_settings("office", "commercial", rules_cfg), plant.setpoint),
                      "mpc": lambda: OfficeMPC(prefs, self.horizon_slots, plant.setpoint)}[p]()
        self.members.append(Member("office", "commercial", plant, controller, prefs, p))

        ind = members["industrial"]
        plant = IndustrialLine(float(ind["daily_kwh"]), float(ind["p_max_kw"]),
                               int(round(4 * float(ind["shift_hours"][0]))), int(round(4 * float(ind["shift_hours"][1]))),
                               float(ind["aux_kw"]), float(ind["standby_kw"]), bool(ind.get("workdays_only", True)),
                               week=self.shared.week)
        prefs = draw("industrial", "industrial", plant.p_max_kw, prefs_cfg, forward("industrial"))
        (p,) = assign("industrial", ["industrial"])
        controller = {"rule": lambda: IndustrialRule(draw_rule_settings("industrial", "industrial", rules_cfg)),
                      "mpc": lambda: IndustrialScheduler(prefs)}[p]()
        self.members.append(Member("industrial", "industrial", plant, controller, prefs, p))

        dc = members["data_center"]
        plant = DataCenter(self.shared, **{k: float(v) for k, v in dc.items()})
        self.members.append(Member("data_center", "data_center", plant, None, Preferences(forward_looking=False), "none"))

        self.calendar = make_calendar(config, self.shared.outdoor)
        self.s_max = float(community["import_cap_kw"])
        st = config.section("storage")
        self.storage = Storage(float(st["capacity_kwh"]), float(st["power_kw"]), float(st["efficiency"]),
                               float(st["self_discharge_per_hour"]), float(st["initial_soc"]))
        self.storage_spec = {k: float(v) for k, v in st.items()}
        self._index = {m.member_id: m for m in self.members}
        self.ledgers: dict[str, Ledger] = {}
        self.t = 0
        self._last: dict[str, float] = {}

    # ------------------------------------------------------------ public facts
    @property
    def member_ids(self) -> list[str]:
        return [m.member_id for m in self.members]

    @property
    def kinds(self) -> dict[str, str]:
        return {m.member_id: m.kind for m in self.members}

    def audit_policies(self) -> dict[str, str]:
        """Each member's control policy (private; evaluation only)."""
        return {m.member_id: m.policy for m in self.members}

    # ------------------------------------------------------------- operation
    def reset(self, t0: int) -> None:
        self.t = int(t0)
        self.schedule.clear()
        self.storage.reset()
        for m in self.members:
            m.plant.reset(self.t, np.random.default_rng([self.seed, self.t, _stable_id(m.member_id), *self._rng_year]))
        self.ledgers = {m.member_id: Ledger() for m in self.members}
        self._last = {m.member_id: 0.0 for m in self.members}

    def observe(self) -> Observation:
        t = self.t
        caps = np.array([self.calendar.known_cap(t + k, t) for k in range(self.L)])
        return Observation(t, tou_vector(t, self.L, self.tariff), caps, self.storage.soc,
                           {m.member_id: self._descriptor(m) for m in self.members}, dict(self._last),
                           {"outdoor": self.shared.window("outdoor", t, self.L), "solar": self.shared.window("solar", t, self.L)})

    def save_state(self) -> dict:
        """The complete state now: ``load_state`` continues from it exactly (plants with their random streams, shared
        storage, announced surcharges, ledgers). Holds private member states; for replays and evaluation only."""
        return {"t": self.t, "plants": {m.member_id: _clone(m.plant) for m in self.members},
                "storage": copy.copy(self.storage), "schedule": copy.deepcopy(self.schedule),
                "ledgers": copy.deepcopy(self.ledgers), "last": dict(self._last)}

    def load_state(self, state: Mapping) -> None:
        self.t = int(state["t"])
        for m in self.members:
            m.plant = _clone(state["plants"][m.member_id])
        self.storage, self.schedule = copy.copy(state["storage"]), copy.deepcopy(state["schedule"])
        self.ledgers, self._last = copy.deepcopy(state["ledgers"]), dict(state["last"])

    def step(self, surcharges: np.ndarray, storage_kw: float = 0.0) -> StepResult:
        if self._closed:
            raise RuntimeError(self._closed)
        t = self.t
        start = selfcheck.before_slot(self)
        self.schedule.announce(t, np.asarray(surcharges, dtype=float))
        meters = {}
        for m in self.members:
            outcome = self._run(m, m.plant, self.schedule)
            self._book(m, self.ledgers[m.member_id], outcome, t, self.schedule.at(t))
            meters[m.member_id] = outcome.power_kw
        storage = self.storage.step(storage_kw)
        load = float(sum(meters.values()))
        cap = self.calendar.true_cap(t)
        pcc = load + storage
        self._last = meters
        self.t += 1
        result = StepResult(t, meters, load, storage, pcc, cap, max(0.0, pcc - cap), self.schedule.at(t), tou_price(t, self.tariff))
        selfcheck.after_slot(self, start, result)          # stops the run if a balance is broken; changes nothing
        return result

    def advance(self, surcharges: np.ndarray, storage_kw: np.ndarray | None = None) -> list[StepResult]:
        """Announce ``surcharges`` once and run all its slots (96 for a day), with ``storage_kw`` per slot."""
        u = np.asarray(surcharges, dtype=float)
        s = np.zeros(len(u)) if storage_kw is None else np.asarray(storage_kw, dtype=float)
        if s.shape != u.shape:
            raise ValueError(f"storage_kw of shape {s.shape} for surcharges of shape {u.shape}")
        return [self.step(u[k:], float(s[k])) for k in range(len(u))]

    def coordinator(self) -> CoordinatorView:
        """This world as a coordinator may use it (view.py)."""
        return CoordinatorView(self)

    def probe(self, member_id: str, surcharges: np.ndarray) -> np.ndarray:
        """Metered power over len(surcharges) slots if ``surcharges`` were announced now. Not executed. This is the exact
        future of the simulated member, cars still to arrive included: for offline training data and evaluation. A
        coordinator uses ``coordinator().probe`` (view.py)."""
        return self._rollout(self._index[member_id], np.asarray(surcharges, dtype=float))[0]

    # ----------------------------------------------------------- evaluation
    def audit_probe(self, member_id: str, surcharges: np.ndarray) -> tuple[np.ndarray, Ledger]:
        """Probe plus the member's private costs over the rollout (evaluation only)."""
        return self._rollout(self._index[member_id], np.asarray(surcharges, dtype=float))

    def audit_welfare_loss(self, member_id: str, surcharges: np.ndarray, settle_slots: int = 64) -> float:
        """True welfare loss ($) of announcing ``surcharges`` vs nothing: private cost difference, surcharge payments
        excluded and exports valued at the tariff, which is what they save the community (evaluation only). Both rollouts continue ``settle_slots``
        slots past the announcement with no surcharge, so energy moved beyond the horizon
        (deferred charging, battery and building state) is paid for inside the comparison."""
        u = np.concatenate([np.asarray(surcharges, dtype=float), np.zeros(int(settle_slots))])
        priced, free = self.audit_probe(member_id, u)[1], self.audit_probe(member_id, np.zeros_like(u))[1]
        return (priced.private_cost() - priced.export_value) - (free.private_cost() - free.export_value)

    def season_value(self, value, t: int | None = None) -> float:
        """A setting {summer: x, winter: y} (or one number) at slot ``t`` (default: now)."""
        t = self.t if t is None else int(t)
        return seasonal(value, self.summer is None or self.summer[0] <= t < self.summer[1])

    def audit_true_response(self, member_id: str, surcharges: np.ndarray, steps: int | None = None) -> np.ndarray:
        """Evaluation only (the true-response oracle, eval/oracle.py): the probe of ``surcharges`` (the whole vector
        is announced, as in ``probe``) run for its first ``steps`` slots only (default: all). Slot k of the result
        equals ``probe(member_id, surcharges)[k]`` exactly; slots past ``steps`` are simply not simulated."""
        return self._rollout(self._index[member_id], np.asarray(surcharges, dtype=float), steps=steps)[0]

    def audit_preferences(self, member_id: str) -> Preferences:
        return self._index[member_id].prefs

    # -------------------------------------------------------------- internals
    def _descriptor(self, m: Member) -> np.ndarray:
        """What member ``m`` publishes: its plant descriptor; the EV station adds its charging plan."""
        desc = m.plant.descriptor()
        if m.kind == "ev" and self.publish_ev_plan:
            desc = np.concatenate([desc, self._ev_plan(m)]).astype(np.float32)
        return desc

    def _ev_plan(self, m: Member) -> np.ndarray:
        """(L,) cumulative energy (kWh, metered, whole station) the plugged-in cars would draw over the
        window with no surcharge at all. The station knows this itself: its own controller run on its
        present cars, without future arrivals."""
        if not m.plant.sessions:
            return np.zeros(self.L)
        return DT * np.cumsum(self._rollout(m, np.zeros(self.L), arrivals=False)[0])

    def _prices(self, m: Member, schedule: SurchargeSchedule, t: int, length: int) -> np.ndarray:
        prices = tou_vector(t, length, self.tariff)
        if m.prefs.forward_looking:
            return prices + schedule.vector(t, length)
        prices[0] += schedule.at(t)
        return prices

    def _export_prices(self, m: Member, schedule: SurchargeSchedule, t: int, length: int) -> np.ndarray:
        """What an exported kWh earns, as member ``m`` foresees it."""
        prices = np.full(int(length), self.feed_in)
        if self.surcharge_on == "net":
            if m.prefs.forward_looking:
                return prices + schedule.vector(t, length)
            prices[0] += schedule.at(t)
        return prices

    def act(self, m: Member, controller, view, schedule: SurchargeSchedule, t: int):
        """Command of ``controller`` at slot ``t`` under the tariff and the announced surcharges."""
        length = controller.horizon(view)
        prices = self._prices(m, schedule, t, length)
        if m.kind != "residential":                        # only homes can export
            return controller.act(view, prices)
        return controller.act(view, prices, self._export_prices(m, schedule, t, length))

    def _run(self, m: Member, plant, schedule: SurchargeSchedule) -> Outcome:
        if m.controller is None:
            return plant.step(None)
        view = plant.view(self.horizon_slots)
        return plant.step(self.act(m, m.controller, view, schedule, plant.t))

    def _book(self, m: Member, ledger: Ledger, outcome: Outcome, t: int, surcharge: float) -> None:
        """Private cost at the tariff (preferences.stage_cost) plus the surcharge as a separate transfer."""
        cost = self.stage(m, outcome, t, tou_price(t, self.tariff))
        ledger.energy_cost += cost["energy"]
        ledger.discomfort += cost["discomfort"]
        ledger.inconvenience += cost["inconvenience"]
        ledger.surcharge_paid += DT * surcharge * max(outcome.power_kw, 0.0)
        if self.surcharge_on == "net":
            ledger.surcharge_received += DT * surcharge * max(-outcome.power_kw, 0.0)
        ledger.unserved_kwh += outcome.unserved_kwh
        ledger.export_value += DT * (tou_price(t, self.tariff) - self.feed_in) * max(-outcome.power_kw, 0.0)

    def stage(self, m: Member, outcome: Outcome, t: int, price: float, surcharge: float = 0.0) -> dict:
        """``stage_cost`` of member ``m`` for the slot ``t`` it just executed, at ``price``
        (the tariff for the welfare ledger, the posted price for a learning member's reward, which also names the
        ``surcharge`` in it: with ``surcharge_on: net`` exports earn it)."""
        indoor = target = None
        occupied = 0.0
        if m.kind == "residential":
            traces = m.plant.traces
            indoor, target, occupied = outcome.indoor_c, float(traces.target[t + 1]), float(traces.occupancy[t + 1])
        elif m.kind == "commercial":
            indoor, target, occupied = outcome.indoor_c, m.plant.setpoint, float(office_occupied(t + 1, self.shared.week))
        return stage_cost(m.prefs, grid_kw=outcome.power_kw, price=price, dt=DT,
                          feed_in=self.feed_in + (surcharge if self.surcharge_on == "net" else 0.0),
                          indoor=indoor, target=target, occupied=occupied,
                          parts=outcome.flex_parts, preferred=outcome.preferred_parts)

    def _rollout(self, m: Member, surcharges: np.ndarray, arrivals: bool = True,
                 steps: int | None = None) -> tuple[np.ndarray, Ledger]:
        """``steps``: simulate only the first ``steps`` slots (default all); every slot still sees the whole
        announced vector, so the leading slots are the same as in the full rollout."""
        if self._closed:
            raise RuntimeError(self._closed)
        plant = _clone(m.plant)
        if not arrivals:
            plant.arrival_prob = 0.0      # EV station: only the cars already plugged in
        schedule = SurchargeSchedule()
        ledger = Ledger()
        power = np.empty(len(surcharges) if steps is None else min(int(steps), len(surcharges)))
        for k in range(len(power)):
            t = self.t + k
            schedule.announce(t, surcharges[k:])
            outcome = self._run(m, plant, schedule)
            self._book(m, ledger, outcome, t, schedule.at(t))
            power[k] = outcome.power_kw
        return power, ledger


def _stable_id(text: str) -> int:
    return int(hashlib.md5(text.encode()).hexdigest()[:8], 16)


def _clone(plant):
    clone = copy.copy(plant)       # traces and parameters are shared read-only
    if isinstance(plant, EVStation):
        clone.sessions = [list(s) for s in plant.sessions]
        clone.rng = copy.deepcopy(plant.rng)
    return clone
