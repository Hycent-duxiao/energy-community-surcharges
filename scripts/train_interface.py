"""Fit the trajectory interface to probe data.

    python scripts/train_interface.py --data runs/probes/seed*.npz --test-seeds 3 --out runs/interface/model.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ctraj.method import dataset  # noqa: E402
from ctraj.config import load_config  # noqa: E402
from ctraj.method.interface import (  # noqa: E402
    CORRIDOR_HEADS, HEADS, PLAN_CURVE, RES_HIDDEN, RES_SETPOINT, SLOT_CURVES, THERMAL, THERMAL_PHYSICAL, TrajectoryInterface,
    exogenous, save_interface,
)


DEVICE = torch.device("cpu")


def to_tensors(arrays: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    keys = ("desc", "tou", "U", "P") + (("exo",) if "exo" in arrays else ()) + (("w",) if "w" in arrays else ())
    out = {k: torch.as_tensor(arrays[k], dtype=torch.float32, device=DEVICE) for k in keys}
    if "home" in arrays:        # thermal head: per-home parameter index (absent otherwise)
        out["home"] = torch.as_tensor(arrays["home"], dtype=torch.long, device=DEVICE)
    return out


def member_kw(t: dict, idx=None) -> dict:
    """``member=`` keyword for the model call when the records carry home indices (thermal head), else nothing."""
    out = {}
    if "home" in t:
        out["member"] = t["home"] if idx is None else t["home"][idx]
    return out


def add_home_index(data, homes: list[str]) -> None:
    """Residential records: index of the member id in ``homes`` (the thermal head's per-home parameters)."""
    where = {h: i for i, h in enumerate(homes)}
    if "residential" in data:
        data["residential"]["home"] = np.array([where.get(str(m), -1) for m in data["residential"]["member"]], dtype=np.int64)


def home_truth(config, homes: list[str]) -> dict[str, list[float]]:
    """Simulator values of the thermal head's physical parameters per home (script side only: the ``prior`` and
    ``oracle`` modes). Internal gains are 0 in the world (Home.step passes none)."""
    from ctraj.world.world import World  # noqa: PLC0415

    world = World(config, 1)
    plants = {m.member_id: m.plant for m in world.members if m.kind == "residential"}
    out = {k: [] for k in THERMAL_PHYSICAL}
    for h in homes:
        p = plants[h]
        values = {"conductance": p.zone.conductance_kw_per_k, "capacity": p.zone.capacity_kwh_per_k,
                  "aperture": p.zone.solar_aperture_m2, "internal": 0.0, "eta_cool": p.pump.efficiency,
                  "eta_heat": p.pump.heat_efficiency if p.pump.heat_efficiency is not None else p.pump.efficiency,
                  "cop_max": p.pump.max_cop, "pv_area": p.pv_area_eff_m2}
        for k in out:
            out[k].append(float(values[k]))
    return out


def thermal_spec(args, config, data) -> dict:
    """``thermal=`` of the interface for the thermal head: homes, mode and (prior / oracle) initial values. The prior
    is the truth times a fixed-seed lognormal factor (sigma ``--thermal-noise``), clipped into the soft bounds."""
    homes = sorted({str(m) for m in data.get("residential", {}).get("member", [])})
    spec = {"mode": args.thermal_mode, "homes": homes, "pools": 2, "cliffs": 2,
            "adaptive": "adaptive" in args.thermal_options, "bottleneck": "bottleneck" in args.thermal_options,
            "setpoint": "setpoint" in args.thermal_options}
    if args.thermal_mode != "learned":
        truth = home_truth(config, homes)
        if args.thermal_mode == "prior":
            rng = np.random.default_rng(args.thermal_noise_seed)
            truth = {k: [float(x * np.exp(args.thermal_noise * rng.standard_normal())) for x in v] for k, v in truth.items()}
            res = data["residential"]
            if res["desc"].shape[1] > RES_SETPOINT:     # realistic descriptor: C / UA start from the home's own disclosure
                for name, entry in (("capacity", RES_HIDDEN[0]), ("conductance", RES_HIDDEN[1])):
                    truth[name] = [float(np.median(res["desc"][np.asarray(res["member"]).astype(str) == h, entry])) for h in homes]
        spec["init"] = truth
    return spec


def add_exogenous(data, config) -> None:
    """Public per-slot window inputs for every record (seq encoder), rebuilt from the slot index:
    the weather traces are deterministic, so stored probe files need no new field. Records of another
    calendar year (``year`` array, from the files' meta/year; timeline runs) take that year's traces
    (configs/years/traj_shared_<year>.yaml); records without a year take the traces of ``config``."""
    from ctraj.world.world import exogenous_traces  # noqa: PLC0415 (script side only)

    own = config_year(config)
    traces = {}

    def shared_of(year):
        if year not in traces:
            cfg = config if year in (-1, own) else load_config(ROOT / f"configs/years/traj_shared_{year}.yaml")
            traces[year] = exogenous_traces(cfg)[0]     # the same traces the world of that year runs on
        return traces[year]

    L = config.horizon
    for arrays in data.values():
        t = arrays["t"]
        years = arrays["year"] if "year" in arrays else np.full(len(t), -1)
        outdoor = np.stack([shared_of(int(y)).window("outdoor", int(s), L) for s, y in zip(t, years)])
        solar = np.stack([shared_of(int(y)).window("solar", int(s), L) for s, y in zip(t, years)])
        arrays["exo"] = exogenous(t, arrays["tou"], outdoor, solar)


def config_year(config) -> int:
    return int(config.raw.get("community", {}).get("year") or -1)


def load_years(paths, config) -> dict:
    """``dataset.load`` plus a per-record ``year`` (the file's meta/year; -1 = none, the config's own year). When any
    file carries a year (timeline runs), the record seed becomes year * 1000 + world seed, so the (seed, slot) groups
    of different years (the slot index restarts every year) never merge; world seeds stay < 1000. Files without a year
    (every pre-timeline collection) load exactly as before."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    parts = []
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            year = int(z["meta/year"]) if "meta/year" in z.files else -1
        d = dataset.load(path)
        for a in d.values():
            a["year"] = np.full(len(a["t"]), year, dtype=np.int64)
        parts.append(d)
    out = {}
    for d in parts:
        for cls, a in d.items():
            out.setdefault(cls, []).append(a)
    data = {cls: {k: np.concatenate([a[k] for a in arrs]) for k in arrs[0]} for cls, arrs in out.items()}
    own = config_year(config)
    years = {int(y) if y != -1 else own for a in data.values() for y in np.unique(a["year"])}
    if any((a["year"] != -1).any() for a in data.values()):
        for a in data.values():
            y = np.where(a["year"] == -1, own, a["year"])
            if (a["seed"] >= 1000).any():
                raise ValueError("world seeds >= 1000 cannot be combined with calendar years")
            a["seed"] = y * 1000 + a["seed"]
        print(f"records of years {sorted(years)}: seed = year * 1000 + world seed", flush=True)
    return data


def loss_terms(model, cls, batch, diff_weight):
    pred = model(cls, batch["desc"], batch["tou"], batch["U"], batch.get("exo"), **member_kw(batch))
    scale = model.scale(cls)
    level = ((pred - batch["P"]) / scale).pow(2).mean()
    # row 0 of every probe set is the zero baseline: also fit the change caused by u
    d_pred = pred[:, 1:] - pred[:, :1]
    d_true = batch["P"][:, 1:] - batch["P"][:, :1]
    diff = ((d_pred - d_true) / scale).pow(2).mean()
    return level + diff_weight * diff, level, diff


# ----------------------------------------------------------------- decision-focused and quantile options
# (all off by default, then training is exactly the plain level + change loss above)
def pinball(residual: torch.Tensor, q: float) -> torch.Tensor:
    """Pinball (check) loss of ``residual = target - prediction`` at level q (elementwise)."""
    return torch.maximum(q * residual, (q - 1.0) * residual)


def wmean(x: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
    """Mean of ``x (B, n, L)``, weighted by ``w (B, L)`` (broadcast over the probes) when given."""
    if w is None:
        return x.mean()
    w = w.unsqueeze(-2).expand_as(x)
    return (w * x).sum() / w.sum()


def event_mask(config, t: np.ndarray, length: int, seeds=None) -> np.ndarray:
    """(N, L) True where slot t + k carries a capacity event already announced at t (known cap below the
    normal import cap): the slots where the floor's constraint can bind. From the config's event
    calendar, which is public (announced) and the same for every world seed."""
    from ctraj.world import data as data_lib  # noqa: PLC0415 (script side only)
    from ctraj.world.grid import EventCalendar  # noqa: PLC0415

    community = config.section("community")
    event = community["event"]
    calendar = EventCalendar(int(event["calendar_seed"]), float(community["import_cap_kw"]), tuple(event["depth_kw"]),
                             tuple(event["duration_hours"]), float(event["notice_hours"]),
                             tuple(event.get("start_hours", (0.0, 24.0))),
                             data_lib.load_event_caps(config.source.parent / event["cap_table"]) if event.get("cap_table") else None)
    s_max = float(community["import_cap_kw"])
    t = np.asarray(t, dtype=np.int64)
    mask = np.array([[calendar.known_cap(int(s) + k, int(s)) < s_max for k in range(length)] for s in t], dtype=bool)
    if seeds is not None:       # records of other calendar years (seed = year * 1000 + world seed): no mask from this
        own = config_year(config)  # config's calendar (community event metrics then cover the config's year only)
        mask[(np.asarray(seeds) >= 1000) & (np.asarray(seeds) // 1000 != own)] = False
    return mask


def slot_weights(event: np.ndarray, cap_weight: float, horizon_weight: float, halflife: float) -> np.ndarray:
    """Decision weights (N, L) from context and the announced cap only (never from realised power, which
    would bias the median):  w_k = (1 + cap_weight 1[event at k]) (1 + horizon_weight 2^(-k / halflife))."""
    k = np.arange(event.shape[-1])
    near = 1.0 + float(horizon_weight) * 2.0 ** (-k / max(float(halflife), 1e-9))
    return ((1.0 + float(cap_weight) * event) * near).astype(np.float32)


def sensitivity_loss(pred: torch.Tensor, target: torch.Tensor, U: torch.Tensor, scale: float, u_bar: float,
                     bandwidth: float | None = None, w: torch.Tensor | None = None) -> torch.Tensor:
    """Error of the predicted change between every pair of probes of the same state (j < j'):
    (P̂_j - P̂_j') - (P_j - P_j') = e_j - e_j', in class units. ``bandwidth`` (in mean |du| / u_bar) weights
    a pair by exp(-d_jj' / bandwidth), so close price vectors (local slopes) count more; None = all pairs
    alike (then it is the spread of the error across the probes of one state: it ignores the state's common
    level error, which the meter feedback corrects online, and targets the response)."""
    e = (pred - target) / scale                                          # (B, n, L)
    n = e.shape[-2]
    j, k = torch.triu_indices(n, n, 1, device=e.device)
    gap = (e[:, j] - e[:, k]).pow(2)                                     # (B, pairs, L)
    pair = torch.ones(gap.shape[:2], dtype=e.dtype, device=e.device)
    if bandwidth is not None:
        d = (U[:, j] - U[:, k]).abs().mean(-1) / u_bar
        pair = torch.exp(-d / float(bandwidth))
    weight = pair[..., None] * (1.0 if w is None else w.unsqueeze(-2))
    return (weight * gap).sum() / weight.expand_as(gap).sum()


def loss_terms_ext(model, cls, batch, opts) -> tuple[torch.Tensor, dict]:
    """``loss_terms`` with the decision-focused weights (``batch["w"]``), the sensitivity loss and the
    member-level pinball loss of the structured upper quantile. ``opts``: diff_weight, sens_weight,
    sens_bandwidth, member_quantile (bool)."""
    w = batch.get("w")
    member_q = opts.get("member_quantile", False)
    if member_q:
        out = model.quantile_forward(cls, batch["desc"], batch["tou"], batch["U"], batch.get("exo"), **member_kw(batch))
        pred = out["median"]
    else:
        pred = model(cls, batch["desc"], batch["tou"], batch["U"], batch.get("exo"), **member_kw(batch))
    scale = model.scale(cls)
    level = wmean(((pred - batch["P"]) / scale).pow(2), w)
    diff = wmean((((pred[:, 1:] - pred[:, :1]) - (batch["P"][:, 1:] - batch["P"][:, :1])) / scale).pow(2), w)
    loss = level + opts.get("diff_weight", 4.0) * diff
    parts = {"level": level, "diff": diff}
    if opts.get("sens_weight", 0.0) > 0.0:
        parts["sens"] = sensitivity_loss(pred, batch["P"], batch["U"], scale, model.u_bar, opts.get("sens_bandwidth"), w)
        loss = loss + opts["sens_weight"] * parts["sens"]
    if member_q:
        parts["pinball"] = wmean(pinball((batch["P"] - out["upper"]) / scale, model.quantile["q"]), w)
        loss = loss + parts["pinball"]                 # trains the quantile heads only (median detached there)
    return loss, parts


def gs_penalty(model, cls, batch, step: float, window: int, gen: torch.Generator) -> tuple[torch.Tensor, dict]:
    """Soft gross-substitutes penalty (``--gs-penalty W``, default 0 = off): finite differences of the predicted
    trajectory under a small surcharge bump on the training contexts. Per record: one of its probe vectors u (picked
    at random), one window slot r (at random); lo = u with u_r clipped to <= u_bar - h, hi = lo + h e_r, h = step u_bar.
    d = (P(hi) - P(lo)) / (class scale x step): the change per u_bar, in class units (the level loss's unit).
    Hinges: own  relu(d_r)            (own-price increase > 0),
            cross sum_{s != r} relu(-d_s)  (cross-price decrease < 0),
            total relu(sum_s d_s)    (total energy increase > 0; the aggregate law of demand the newton floor uses).
    Returns (mean over records of own + cross + total, parts)."""
    U = batch["U"]
    B, n, _ = U.shape
    rows = torch.arange(B, device=U.device)
    pick = torch.randint(n, (B,), generator=gen, device=U.device)
    slot = torch.randint(int(window), (B,), generator=gen, device=U.device)
    h = float(step) * float(model.u_bar)
    lo = U[rows, pick].clone()
    lo[rows, slot] = lo[rows, slot].clamp(max=float(model.u_bar) - h)
    hi = lo.clone()
    hi[rows, slot] = hi[rows, slot] + h
    pred = model(cls, batch["desc"], batch["tou"], torch.stack([lo, hi], 1), batch.get("exo"), **member_kw(batch))
    d = (pred[:, 1] - pred[:, 0]) / (model.scale(cls) * float(step))
    own = torch.relu(d[rows, slot])
    cross_mask = torch.ones_like(d)
    cross_mask[rows, slot] = 0.0
    cross = (torch.relu(-d) * cross_mask).sum(-1)
    total = torch.relu(d.sum(-1))
    parts = {"own": own.mean(), "cross": cross.mean(), "total": total.mean()}
    return (own + cross + total).mean(), parts


def excluded_days(t: np.ndarray, days, horizon: int = 1) -> np.ndarray:
    """Records (or community groups) with a slot of t .. t + horizon - 1 on one of ``days``; all False when empty. A probe
    started the evening before a held-out day has that day's first hours among its targets: it is left out as well."""
    if not len(days):
        return np.zeros(len(t), bool)
    t, days = np.asarray(t, dtype=np.int64), np.asarray(list(days), dtype=np.int64)
    return np.any([np.isin(d, days) for d in range_of_days(t, horizon)], axis=0)


def month_days(seed: np.ndarray, t: np.ndarray, days, year: int) -> np.ndarray:
    """Records (or community groups) asked on one of these days of a month. Year: seed // 1000 (``load_years``), else ``year``."""
    seed, day = np.asarray(seed, dtype=np.int64), np.asarray(t, dtype=np.int64) // 96          # 0 = 1 January (timeline.Day)
    if not len(days):
        return np.zeros(len(day), bool)
    years = np.where(seed >= 1000, seed // 1000, year)
    date = (years - 1970).astype("datetime64[Y]").astype("datetime64[D]") + day
    return np.isin((date - date.astype("datetime64[M]")).astype(int) + 1, list(days))


@torch.no_grad()
def validation_error(model, comm, tensors) -> tuple[float, dict]:
    """Community load: root mean square of answer minus median forecast, over the questions, the 8 prices and the window (kW);
    also per year of the questions."""
    chunks = [community_forward(model, comm, tensors, np.arange(i, min(i + 64, len(comm["key"]))))["median"].double().cpu().numpy()
              for i in range(0, len(comm["key"]), 64)]
    square, year = ((comm["total"] - np.concatenate(chunks)) ** 2).mean((1, 2)), comm["key"][:, 0] // 1000
    return float(np.sqrt(square.mean())), {str(y): float(np.sqrt(square[year == y].mean())) for y in np.unique(year)}


def range_of_days(t: np.ndarray, horizon: int):
    first, last = t // 96, (t + max(int(horizon), 1) - 1) // 96
    return [np.minimum(first + k, last) for k in range(int((last - first).max(initial=0)) + 1)]


def community_groups(data: dict[str, dict[str, np.ndarray]]) -> dict:
    """Aligned community probes: the (seed, t) whose records cover every member of that seed with one
    probe set U. The same (seed, t) may be probed again with other prices (files of some classes only): those records are
    another set and do not spoil the complete one. Returns per class the record indices and their group number, the groups' (seed, t) and U,
    and the true community total (G, n, L); records outside complete groups are dropped."""
    members, keys = {}, {}
    for cls, a in data.items():
        for i, (sd, t, m) in enumerate(zip(a["seed"], a["t"], a["member"])):
            members.setdefault(int(sd), set()).add(str(m))
            keys.setdefault((int(sd), int(t), a["U"][i].tobytes()), []).append((cls, i))
    complete = []
    for key, recs in sorted(keys.items()):
        if len(recs) == len(members[key[0]]) == len({str(data[c]["member"][i]) for c, i in recs}):
            complete.append(key)
    number = {key: g for g, key in enumerate(complete)}
    out = {"key": np.asarray([k[:2] for k in complete], dtype=np.int64).reshape(-1, 2), "classes": {}}
    total = None
    for cls, a in data.items():
        own = [(int(s), int(t), u.tobytes()) for s, t, u in zip(a["seed"], a["t"], a["U"])]
        idx = [i for i, k in enumerate(own) if k in number]
        if not idx:
            continue
        idx = np.asarray(idx)
        group = np.array([number[own[i]] for i in idx])
        out["classes"][cls] = {"index": idx, "group": group}
        if total is None:
            total = np.zeros((len(complete),) + a["P"].shape[1:], dtype=np.float64)
        np.add.at(total, group, a["P"][idx].astype(np.float64))
    out["total"] = total if total is not None else np.zeros((0, 1, 1))
    return out


def community_forward(model, comm, tensors, groups: np.ndarray) -> dict[str, torch.Tensor]:
    """Community sums over the members of ``groups`` (positions in ``comm``): median (G, n, L), the members'
    upper quantiles (if any) and the community offset (G, L)."""
    pos = {int(g): k for k, g in enumerate(groups)}
    sums = {}
    for cls, part in comm["classes"].items():
        sel = np.isin(part["group"], groups)
        if not sel.any():
            continue
        idx = torch.as_tensor(part["index"][sel], device=DEVICE)
        where = torch.as_tensor([pos[int(g)] for g in part["group"][sel]], device=DEVICE)
        t = tensors[cls]
        out = model.quantile_forward(cls, t["desc"][idx], t["tou"][idx], t["U"][idx], None if "exo" not in t else t["exo"][idx],
                                     **member_kw(t, idx))
        for name, value in out.items():
            if value is None:
                continue
            if name == "median":
                value = value.detach()
            acc = sums.setdefault(name, torch.zeros((len(groups),) + tuple(value.shape[1:]), dtype=value.dtype, device=DEVICE))
            sums[name] = acc.index_add(0, where, value)
    return sums


def offset_only(model) -> bool:
    """The community part of training moves nothing but the offset head, whose input is the encoder's output."""
    return dict(model._quant_sizes) == {"q_off": 1} and not getattr(model, "_quant_window", None)


@torch.no_grad()
def frozen_community(model, comm, tensors, batches: list[np.ndarray], rows: int = 2048) -> list[dict]:
    """What stays the same while only the offset head learns, for several community batches in one pass: per batch the summed
    medians (G, n, L) and per class the offset head's input with each row's group. Same numbers as ``community_forward`` up to
    rounding: there every batch ran the whole model anew."""
    groups = np.concatenate(batches)
    pos = np.full(len(comm["key"]), -1, np.int64)
    pos[groups] = np.arange(len(groups))
    first = np.concatenate([[0], np.cumsum([len(b) for b in batches])])
    median, parts, seen = None, [{"rows": {}} for _ in batches], []
    hook = model.quant_slot.register_forward_hook(lambda _m, x, _y: seen.append(x[0]))
    try:
        for cls, part in comm["classes"].items():
            at = pos[part["group"]]
            on = np.flatnonzero(at >= 0)
            on = on[np.argsort(at[on], kind="stable")]               # batch after batch
            if not len(on):
                continue
            seen.clear()
            t, where = tensors[cls], torch.as_tensor(at[on], device=DEVICE)
            for lo in range(0, len(on), rows):
                idx = torch.as_tensor(part["index"][on[lo:lo + rows]], device=DEVICE)
                out = model.quantile_forward(cls, t["desc"][idx], t["tou"][idx], t["U"][idx], None if "exo" not in t else t["exo"][idx],
                                             **member_kw(t, idx))["median"]
                if median is None:
                    median = torch.zeros((len(groups),) + tuple(out.shape[1:]), dtype=out.dtype, device=DEVICE)
                median.index_add_(0, where[lo:lo + rows], out)
            h = torch.cat(seen)
            cut = np.searchsorted(at[on], first)
            for k, p in enumerate(parts):
                if cut[k + 1] > cut[k]:
                    p["rows"][cls] = (h[cut[k]:cut[k + 1]], where[cut[k]:cut[k + 1]] - int(first[k]))
    finally:
        hook.remove()
    for k, p in enumerate(parts):
        p["median"] = median[first[k]:first[k + 1]]
    return parts


def frozen_offset(model, piece: dict) -> torch.Tensor:
    """(G, L) community offset of one batch of ``frozen_community``, with its gradient."""
    total = torch.zeros((piece["median"].shape[0], piece["median"].shape[-1]), device=DEVICE)
    for cls, (h, where) in piece["rows"].items():
        total = total.index_add(0, where, model.scale(cls) * model.quant_slot(h)[..., 0])
    return total


def community_scale(model, comm) -> float:
    """Sum of the class scales over one group's members (kW): the community loss's unit."""
    return float(sum(model.scale(c) * len(p["index"]) for c, p in comm["classes"].items()) / max(len(comm["key"]), 1))


HORIZONS = {"1": (0, 1), "4": (3, 4), "8": (7, 8), "16": (15, 16), "24-32": (23, 32)}   # slots ahead -> index range


def by_horizon(error: torch.Tensor) -> dict[str, float]:
    """RMSE of ``error (..., L)`` by slots ahead (online correction only repairs the first few)."""
    return {name: float(error[..., lo:hi].pow(2).mean().sqrt()) for name, (lo, hi) in HORIZONS.items()}


@torch.no_grad()
def evaluate(model, data) -> dict[str, dict[str, float]]:
    out = {}
    for cls, arrays in data.items():
        if len(arrays["desc"]) == 0:
            continue
        t = to_tensors(arrays)
        # in chunks: the free head's decoder holds (n, L, L) per record, too much for one batch on a shared GPU
        pred = torch.cat([model(cls, t["desc"][i:i + 512], t["tou"][i:i + 512], t["U"][i:i + 512],
                                None if t.get("exo") is None else t["exo"][i:i + 512], **member_kw(t, slice(i, i + 512)))
                          for i in range(0, len(t["desc"]), 512)])
        scale = model.scale(cls)
        d_pred = pred[:, 1:] - pred[:, :1]
        d_true = t["P"][:, 1:] - t["P"][:, :1]
        out[cls] = {
            "n": int(len(t["desc"])),
            "nrmse_level": float(((pred - t["P"]) / scale).pow(2).mean().sqrt()),
            "nrmse_change": float(((d_pred - d_true) / scale).pow(2).mean().sqrt()),
            "rmse_kw": float((pred - t["P"]).pow(2).mean().sqrt()),
            "rmse_kw_by_horizon": by_horizon(pred - t["P"]),
            "rmse_change_kw_by_horizon": by_horizon(d_pred - d_true),
        }
        response_power = d_true.pow(2).mean()
        if float(response_power.sqrt()) > 1e-3 * float(scale):  # undefined for members that do not respond
            # share of the surcharge-induced change explained (0 = "members do not respond")
            out[cls]["r2_change"] = float(1.0 - (d_pred - d_true).pow(2).mean() / response_power)
        quantile = getattr(model, "quantile", None)
        if quantile and quantile["member"]:
            upper = torch.cat([model.quantile_forward(cls, t["desc"][i:i + 512], t["tou"][i:i + 512], t["U"][i:i + 512],
                                                      None if t.get("exo") is None else t["exo"][i:i + 512],
                                                      **member_kw(t, slice(i, i + 512)))["upper"]
                               for i in range(0, len(t["desc"]), 512)])
            out[cls] |= {
                "upper_coverage": float((t["P"] <= upper).float().mean()),          # target: q
                "upper_width_kw": float((upper - pred).mean()),                    # sharpness
                "upper_below_median": float((upper < pred - 1e-4).float().mean()),  # 0 by construction (structured)
                "upper_pinball": float(pinball((t["P"] - upper) / scale, quantile["q"]).mean()),
            }
    return out


@torch.no_grad()
def evaluate_community(model, comm, tensors, window: int, event: np.ndarray | None = None) -> dict:
    """Coverage and sharpness of the community upper bounds on aligned groups (entries = group x probe x
    priced slot; "event" = slots with an announced cap; "days" =
    share of (seed, day) whose event slots are all covered, for information). Options: ``member`` (sum of the
    members' upper quantiles), ``offset`` (sum of medians + community offset), and for reference ``fixed_margin_q``: the one constant margin on the median reaching level q here."""
    G = len(comm["key"])
    if G == 0:
        return {}
    q = model.quantile["q"]
    chunks = [community_forward(model, comm, tensors, np.arange(i, min(i + 64, G))) for i in range(0, G, 64)]
    sums = {k: torch.cat([c[k] for c in chunks]).cpu().double().numpy() for k in chunks[0]}
    total, median = comm["total"], sums["median"]
    resid = (total - median)[..., :window]
    ev = np.ones((G, window), bool) if event is None else event[:, :window]
    ev3 = np.broadcast_to(ev[:, None, :], resid.shape)
    day = comm["key"][:, 0] * 1000 + comm["key"][:, 1] // 96
    bounds = {}
    if "upper" in sums:
        bounds["member"] = sums["upper"][..., :window] - median[..., :window]
    if "offset" in sums:
        off = np.broadcast_to(sums["offset"][:, None, :window], resid.shape)
        bounds["offset"] = off
    out = {"groups": int(G), "median_rmse_kw": float(np.sqrt(np.mean(resid ** 2)))}
    margin = float(np.quantile(resid, q))
    bounds["fixed_margin_q"] = np.full(resid.shape, margin)
    out["fixed_margin_q_kw"] = margin
    for name, band in bounds.items():
        hit = resid <= band
        days = [bool(np.all(hit[day == d][ev3[day == d]])) for d in np.unique(day) if ev[day == d].any()]
        out[name] = {
            "coverage": float(hit.mean()),
            "coverage_event": float(hit[ev3].mean()) if ev3.any() else None,
            "day_joint_coverage_event": float(np.mean(days)) if days else None,
            "width_kw": float(band.mean()),
            "width_event_kw": float(band[ev3].mean()) if ev3.any() else None,
            "pinball_kw": float(np.mean(np.maximum(q * (resid - band), (q - 1) * (resid - band)))),
        }
    return out


def input_digests(args) -> dict:
    """sha256 of every input file of the run (config, data, class data, community data, initial model): a checkpoint
    is resumed only on the same contents, not just the same paths."""
    import hashlib  # noqa: PLC0415

    def sha(path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    files = [args.config, *args.data, *[f for group in args.class_data for f in group[1:]],
             *(args.community_data or []), *([args.init_from] if args.init_from else [])]
    return {str(f): sha(f) for f in files if f and Path(f).is_file()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "traj.yaml"))
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--class-data", nargs="+", action="append", default=[], metavar=("CLASS", "FILE"),
                        help="take this class from these files instead of --data (e.g. a later re-collection)")
    parser.add_argument("--plan-baseline", action="store_true",
                        help="take the published plan (EV station) as the baseline; learn arrivals and the change only")
    parser.add_argument("--test-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--test-day-mod", type=int, default=0,
                        help="hold out days with day %% mod == rem as well (unseen-day test); 0 = off")
    parser.add_argument("--test-day-rem", type=int, default=2)
    parser.add_argument("--exclude-days", type=int, nargs="*", default=[],
                        help="days of year left out of training (every class and file; cross-fitting fold); default none")
    parser.add_argument("--val-month-days", type=int, nargs="*", default=[], metavar="DAY",
                        help="validation days: these days of every month, in every year of the data. Their questions stay out of the "
                             "training and of every statistic; the parameters kept are those of the epoch with the lowest error "
                             "on them (community load, all prices, whole window). Default none: the last epoch, as before")
    parser.add_argument("--val-every", type=int, default=10, help="validate every so many epochs")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--encoder", choices=["mlp", "seq", "patch"], default="mlp",
                        help="patch: PatchTST-style temporal encoder in place of seq (--patch-len, --patch-stride)")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--patch-len", type=int, default=8, help="patch encoder: slots per patch")
    parser.add_argument("--patch-stride", type=int, default=4, help="patch encoder: slots between patch starts")
    parser.add_argument("--head", choices=list(HEADS), default=None,
                        help=f"default: interface.head in the config; {' / '.join(CORRIDOR_HEADS)} imply --plan-baseline")
    parser.add_argument("--cliff-starts", choices=["same", "spread"], default="same",
                        help="same: every give-up step starts at half the largest surcharge and the steps never separate "
                             "; spread: evenly spaced starts")
    parser.add_argument("--forms", nargs="*", default=[], choices=["tilt", "out", "own", "linear", "clock"],
                        help="tilt / out: relax the pools (structure.py, _pool_power_general); own: the free head sees only the slot's own price")
    parser.add_argument("--pools", type=int, default=None, help="number of pools; default: the config's")
    parser.add_argument("--cliffs", type=int, default=None, help="number of give-up steps; default: the config's")
    parser.add_argument("--diff-weight", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="keep this share of the training (seed, day) groups, whole days only; the test sets are unchanged")
    parser.add_argument("--fraction-unit", choices=["seed-day", "day"], default="seed-day",
                        help="what --train-fraction draws: (seed, day) groups, or calendar days with every seed's records of "
                             "them (a day repeated with other seeds has the same weather and homes: no new information on it)")
    parser.add_argument("--subset-seed", type=int, default=0,
                        help="order in which (seed, day) groups are kept: the same for every head, and nested across fractions")
    parser.add_argument("--clip", type=float, default=1.0,
                        help="clip the global gradient norm to this (0 = off); 1.0 since the f0.25 pools seed-0 divergence")
    parser.add_argument("--device", default="auto", help="cuda, cpu, or auto (cuda when available)")
    # upper quantile (7.1) and decision-focused training; all off by default
    parser.add_argument("--quantile", type=float, default=None, help="upper quantile level q (e.g. 0.9); off when not given")
    parser.add_argument("--quantile-modes", nargs="+", choices=["member", "offset"], default=["member"],
                        help="member: structured upper quantile per member (free: second decoder); "
                             "offset: community offset trained on aligned community probes")
    parser.add_argument("--community-data", nargs="*", default=None,
                        help="probe files with aligned community probes (all members, one U per (seed, t)); default --data")
    parser.add_argument("--community-batch", type=int, default=32, help="community groups per offset step")
    parser.add_argument("--cap-weight", type=float, default=0.0, help="extra loss weight on slots with an announced cap")
    parser.add_argument("--horizon-weight", type=float, default=0.0, help="extra loss weight on near slots, halving every --horizon-halflife")
    parser.add_argument("--horizon-halflife", type=float, default=4.0)
    parser.add_argument("--sens-weight", type=float, default=0.0, help="weight of the pairwise sensitivity loss (median)")
    parser.add_argument("--sens-bandwidth", type=float, default=None, help="pair kernel width in mean |du| / u_bar; none = all pairs")
    parser.add_argument("--thermal-mode", choices=["learned", "prior", "oracle"], default="learned",
                        help=f"{THERMAL} head: per-home thermal parameters learned from typical values, initialised from a "
                             "noisy copy of the simulator values (prior), or fixed at them (oracle upper bound)")
    parser.add_argument("--thermal-options", nargs="*", choices=["adaptive", "bottleneck", "setpoint"], default=[],
                        help="setpoint: T_set = the thermostat setpoint the home discloses (realistic descriptor, entry 16); "
                             "adaptive: setpoint follows the window-mean outdoor (shared learned slope); bottleneck: the "
                             "residential encoder gets no weather (outdoor / solar tokens, PV and outdoor descriptor entries "
                             "masked), so weather enters only through the physical model")
    parser.add_argument("--thermal-noise", type=float, default=0.3, help="prior mode: lognormal sigma of the noise")
    parser.add_argument("--thermal-noise-seed", type=int, default=0)
    parser.add_argument("--gs-penalty", type=float, default=0.0, metavar="W",
                        help="weight of the soft gross-substitutes penalty (finite differences, gs_penalty()); 0 = off")
    parser.add_argument("--gs-step", type=float, default=0.02, help="GS penalty bump, as a fraction of u_bar")
    parser.add_argument("--init-from", default=None, metavar="MODEL_PT",
                        help="warm start (timeline updates): start from this model's weights, including its descriptor "
                             "normalisation (state dict, strict); default none = fresh initialisation as before")
    parser.add_argument("--checkpoint", default=None, metavar="PATH",
                        help="resumable training: at every --checkpoint-every epochs, save model, optimizer, scheduler, "
                             "epoch and every random stream here (atomically); if PATH exists at start, training resumes "
                             "from it and ends exactly as an uninterrupted run (the other arguments must be the same). "
                             "Default none: as before")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--stop-after", type=int, default=None, help=argparse.SUPPRESS)   # tests: simulate a kill
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    global DEVICE
    DEVICE = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    print(f"device {DEVICE}", flush=True)
    # torch's inference shortcut for attention layers uses an approximate GELU on the graphics card; training and pricing use the exact one
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(args.seed)
    config = load_config(args.config)
    section = config.section("interface")
    data = load_years(args.data, config)
    for cls, *files in args.class_data:
        data[cls] = load_years(files, config)[cls]
    if args.encoder != "mlp":
        add_exogenous(data, config)
    head = args.head or str(section.get("head", "pools"))
    thermal = thermal_spec(args, config, data) if head == THERMAL and "residential" in data else None
    if thermal is not None:
        add_home_index(data, thermal["homes"])
        print(f"thermal head: mode {thermal['mode']}, {len(thermal['homes'])} homes", flush=True)
    def subset(arrays, mask):
        return {k: v[mask] for k, v in arrays.items()}

    held_seed = {c: np.isin(a["seed"], args.test_seeds) for c, a in data.items()}
    held_day = {c: (a["t"] // 96) % args.test_day_mod == args.test_day_rem if args.test_day_mod else np.zeros(len(a["t"]), bool)
                for c, a in data.items()}
    if args.val_month_days and (args.test_seeds or args.test_day_mod or args.exclude_days or args.train_fraction < 1.0):
        raise SystemExit("--val-month-days: not together with other splits")
    held_val = {c: month_days(a["seed"], a["t"], args.val_month_days, config_year(config)) for c, a in data.items()}
    train = {c: subset(a, ~held_seed[c] & ~held_day[c] & ~held_val[c]) for c, a in data.items()}
    if args.exclude_days:       # cross-fitting fold: out of training only (the test splits are unchanged)
        print(f"excluded days {sorted(args.exclude_days)}: " + ", ".join(
            f"{c} {int(excluded_days(a['t'], args.exclude_days, a['U'].shape[-1]).sum())}/{len(a['t'])}" for c, a in train.items()), flush=True)
        train = {c: subset(a, ~excluded_days(a["t"], args.exclude_days, a["U"].shape[-1])) for c, a in train.items()}
    tests = {
        "test": {c: subset(a, held_seed[c] & ~held_day[c]) for c, a in data.items()},          # unseen members, seen days
        "test_days": {c: subset(a, ~held_seed[c] & held_day[c]) for c, a in data.items()},     # seen members, unseen days
        "test_both": {c: subset(a, held_seed[c] & held_day[c]) for c, a in data.items()},      # unseen members and days
        **({"val": {c: subset(a, held_val[c]) for c, a in data.items()}} if args.val_month_days else {}),
    }
    if args.train_fraction < 1.0:
        groups = sorted({(int(sd), int(d)) for a in train.values() for sd, d in zip(a["seed"], a["t"] // 96)})
        unit = sorted({d for _, d in groups}) if args.fraction_unit == "day" else groups
        order = np.random.default_rng(args.subset_seed).permutation(len(unit))
        kept = {unit[i] for i in order[: max(1, int(round(args.train_fraction * len(unit))))]}
        keep = {g for g in groups if (g[1] if args.fraction_unit == "day" else g) in kept}
        train = {c: subset(a, np.array([(int(sd), int(d)) in keep for sd, d in zip(a["seed"], a["t"] // 96)], dtype=bool))
                 for c, a in train.items()}
        print(f"train fraction {args.train_fraction} by {args.fraction_unit}: {len(kept)} of {len(unit)}, "
              + ", ".join(f"{c} {len(a['desc'])}" for c, a in train.items()), flush=True)
    train = {c: a for c, a in train.items() if len(a["desc"])}
    dims = {c: a["desc"].shape[1] for c, a in data.items()}
    model = TrajectoryInterface(
        dims, config.horizon, float(section["surcharge_cap"]), config.dt,
        cliffs=args.cliffs or int(section["giveup_cliffs"]), hidden=args.hidden, stats=dataset.descriptor_stats(train),
        encoder=args.encoder, layers=args.layers,
        curves={c: n for c, n in SLOT_CURVES.items() if dims.get(c, 0) > n * config.horizon},
        plan_curve=PLAN_CURVE if args.plan_baseline or head in CORRIDOR_HEADS else None,
        head=head, forms=args.forms, pools=args.pools or int(section.get("pools", 4)), charger_loss=float(section.get("ev_charger_loss", 0.05)),
        quantile=None if args.quantile is None else {"q": args.quantile, "member": "member" in args.quantile_modes,
                                                     "offset": "offset" in args.quantile_modes},
        **({"thermal": thermal} if thermal is not None else {}),
        **({"patch": {"len": args.patch_len, "stride": args.patch_stride}} if args.encoder == "patch" else {}),
    )
    if args.cliff_starts == "spread" and head != "free":
        model.spread_cliffs()
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location="cpu", weights_only=False)["state"])
        print(f"warm start from {args.init_from}", flush=True)
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    weighted = args.cap_weight > 0.0 or args.horizon_weight > 0.0
    member_q = bool(model.quantile and model.quantile["member"])
    offset_q = bool(model.quantile and model.quantile["offset"])
    extended = weighted or member_q or args.sens_weight > 0.0
    opts = {"diff_weight": args.diff_weight, "sens_weight": args.sens_weight, "sens_bandwidth": args.sens_bandwidth,
            "member_quantile": member_q}
    if weighted:
        if any((a["seed"] >= 1000).any() for a in train.values()):
            raise SystemExit("--cap-weight / --horizon-weight need the event calendar of one year; not with multi-year data")
        for a in train.values():
            a["w"] = slot_weights(event_mask(config, a["t"], config.horizon), args.cap_weight, args.horizon_weight,
                                  args.horizon_halflife)
    comm_parts = {}
    if model.quantile:   # aligned community probes: offset loss, coverage, validation
        comm_data = load_years(args.community_data or args.data, config)
        if args.encoder != "mlp":
            add_exogenous(comm_data, config)
        if thermal is not None:
            add_home_index(comm_data, thermal["homes"])
        comm_all = community_groups(comm_data)
        key = comm_all["key"]
        g_seed = np.isin(key[:, 0], args.test_seeds)
        g_day = (key[:, 1] // 96) % args.test_day_mod == args.test_day_rem if args.test_day_mod else np.zeros(len(key), bool)
        g_val = month_days(key[:, 0], key[:, 1], args.val_month_days, config_year(config))
        g_train = ~g_seed & ~g_day & ~g_val & ~excluded_days(key[:, 1], args.exclude_days, config.horizon)
        if args.train_fraction < 1.0:
            g_train &= np.array([(int(a), int(b) // 96) in keep for a, b in key], dtype=bool)

        def comm_subset(sel):
            number = -np.ones(len(key), np.int64)
            number[sel] = np.arange(int(sel.sum()))
            classes = {}
            for c, part in comm_all["classes"].items():
                on = sel[part["group"]]
                classes[c] = {"index": part["index"][on], "group": number[part["group"][on]]}
            return {"key": key[sel], "total": comm_all["total"][sel], "classes": classes}

        comm_parts = {"train": comm_subset(g_train), "test": comm_subset(g_seed & ~g_day),
                      "test_days": comm_subset(~g_seed & g_day), "test_both": comm_subset(g_seed & g_day),
                      **({"val": comm_subset(g_val)} if args.val_month_days else {})}
        comm_tensors = {c: to_tensors(a) for c, a in comm_data.items()}
        comm_event = {n: event_mask(config, part["key"][:, 1], config.horizon, part["key"][:, 0]) for n, part in comm_parts.items()}
        comm_w = (torch.as_tensor(slot_weights(comm_event["train"], args.cap_weight, args.horizon_weight, args.horizon_halflife),
                                  device=DEVICE) if weighted else None)
        cscale = community_scale(model, comm_parts["train"])
        print("community groups " + ", ".join(f"{n} {len(p['key'])}" for n, p in comm_parts.items()) + f", scale {cscale:.0f} kW",
              flush=True)
    comm_rng = np.random.default_rng(args.seed + 7919)     # its own stream: the member batches stay as without it
    tensors = {c: to_tensors(a) for c, a in train.items()}
    rng = np.random.default_rng(args.seed)
    gs_gen = None
    if args.gs_penalty > 0.0:   # its own torch stream: batches and every other draw stay as without the penalty
        gs_gen = torch.Generator(device=DEVICE)
        gs_gen.manual_seed(args.seed + 104729)
        print(f"soft GS penalty: weight {args.gs_penalty}, step {args.gs_step} u_bar, window {config.window}", flush=True)
    started = time.time()
    first_epoch = 1
    val = {"errors": {}, "by_year": {}, "best_epoch": None, "best_state": None}       # kept in the checkpoint
    if args.val_month_days and not (comm_parts and len(comm_parts["val"]["key"])):
        raise SystemExit("--val-month-days: no question of the whole community on these days")

    def validate(epoch: int) -> None:
        model.eval()
        val["errors"][epoch], val["by_year"][epoch] = validation_error(model, comm_parts["val"], comm_tensors)
        if epoch > 0 and (val["best_epoch"] is None or val["errors"][epoch] < val["errors"][val["best_epoch"]]):
            val["best_epoch"], val["best_state"] = epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"validation after epoch {epoch}: community rmse {val['errors'][epoch]:.4f} kW"
              + "".join(f", {y} {x:.4f}" for y, x in val["by_year"][epoch].items()), flush=True)
    run_args = {k: v for k, v in vars(args).items() if k not in ("checkpoint", "checkpoint_every", "stop_after")}
    inputs = input_digests(args) if args.checkpoint else {}
    if args.checkpoint and Path(args.checkpoint).exists():
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if ck["args"] != run_args:
            raise SystemExit(f"{args.checkpoint}: made with other arguments; move it aside to start afresh")
        if ck.get("inputs") != inputs:    # same paths, other contents
            raise SystemExit(f"{args.checkpoint}: made from other input files; move it aside to start afresh")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        rng.bit_generator.state = ck["rng"]
        comm_rng.bit_generator.state = ck["comm_rng"]
        torch.set_rng_state(ck["torch"])
        if ck.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ck["cuda"])
        if gs_gen is not None:
            gs_gen.set_state(ck["gs_gen"])
        first_epoch = int(ck["epoch"]) + 1
        val.update(ck.get("val") or {})
        print(f"resumed from {args.checkpoint} after epoch {ck['epoch']}", flush=True)
    if args.val_month_days and first_epoch == 1:
        validate(0)                                       # before any step: for the record, never chosen
    for epoch in range(first_epoch, args.epochs + 1):
        model.train()
        total = 0.0
        gs_total, gs_count = 0.0, 0
        for cls, t in tensors.items():
            order = rng.permutation(len(t["desc"]))
            for lo in range(0, len(order), args.batch):
                idx = torch.as_tensor(order[lo : lo + args.batch], device=DEVICE)
                batch = {k: v[idx] for k, v in t.items()}
                if extended:
                    loss, _ = loss_terms_ext(model, cls, batch, opts)
                else:
                    loss, _, _ = loss_terms(model, cls, batch, args.diff_weight)
                if gs_gen is not None:
                    gs, _ = gs_penalty(model, cls, batch, args.gs_step, config.window, gs_gen)
                    loss = loss + args.gs_penalty * gs
                    gs_total += gs.item() * len(idx)
                    gs_count += len(idx)
                optimizer.zero_grad()
                loss.backward()
                if args.clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                optimizer.step()
                total += loss.item() * len(idx)
        if offset_q:            # community pinball: only the offset head gets a gradient (medians detached)
            part = comm_parts["train"]
            order = comm_rng.permutation(len(part["key"]))
            comm_total = 0.0
            batches = [order[lo:lo + args.community_batch] for lo in range(0, len(order), args.community_batch)]
            ahead = 16 if offset_only(model) else 0          # the rest of the model stands still here
            for k, groups in enumerate(batches):
                if ahead:
                    if k % ahead == 0:
                        pieces = frozen_community(model, part, comm_tensors, batches[k:k + ahead])
                    piece = pieces[k % ahead]
                    sums = {"median": piece["median"], "offset": frozen_offset(model, piece)}
                else:
                    sums = community_forward(model, part, comm_tensors, groups)
                target = torch.as_tensor(part["total"][groups], dtype=torch.float32, device=DEVICE)
                resid = (target - sums["median"] - sums["offset"].unsqueeze(-2)) / cscale
                loss = wmean(pinball(resid, model.quantile["q"]), None if comm_w is None else comm_w[groups])
                optimizer.zero_grad()
                loss.backward()
                if args.clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                optimizer.step()
                comm_total += loss.item() * len(groups)
        scheduler.step()
        if epoch == 1 or epoch % max(args.epochs // 10, 1) == 0:
            print(f"epoch {epoch} loss {total / sum(len(t['desc']) for t in tensors.values()):.4f} ({time.time() - started:.0f}s)"
                  + (f" community pinball {comm_total / max(len(comm_parts['train']['key']), 1):.5f}" if offset_q else "")
                  + (f" gs {gs_total / max(gs_count, 1):.5f}" if gs_gen is not None else ""), flush=True)
        if args.val_month_days and (epoch % args.val_every == 0 or epoch == args.epochs):
            validate(epoch)
        if args.checkpoint and (epoch % max(args.checkpoint_every, 1) == 0 or epoch == args.stop_after):
            ck = {"args": run_args, "inputs": inputs, "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                  "scheduler": scheduler.state_dict(), "rng": rng.bit_generator.state,
                  "comm_rng": comm_rng.bit_generator.state, "torch": torch.get_rng_state(),
                  "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                  "gs_gen": gs_gen.get_state() if gs_gen is not None else None, "val": val}
            tmp = Path(str(args.checkpoint) + ".tmp")
            tmp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(ck, tmp)
            tmp.replace(args.checkpoint)                 # atomic: a kill never leaves a half-written checkpoint
        if args.stop_after is not None and epoch >= args.stop_after:
            raise SystemExit(f"stopped after epoch {epoch} (--stop-after)")

    model.eval()
    if args.val_month_days:                               # the parameters of the best validated epoch, not of the last
        model.load_state_dict(val["best_state"])
        best = val["best_epoch"]
        again, _ = validation_error(model, comm_parts["val"], comm_tensors)
        if not np.isclose(again, val["errors"][best], rtol=1e-5, atol=0.0):          # the GPU adds in no fixed order
            raise SystemExit(f"the parameters kept give {again} on the validation days, epoch {best} gave {val['errors'][best]}")
        print(f"kept epoch {best} of {args.epochs}: validation {val['errors'][best]:.4f} kW, before training {val['errors'][0]:.4f} kW", flush=True)
    metrics = {"train": evaluate(model, train), **{name: evaluate(model, part) for name, part in tests.items()}}
    if args.val_month_days:
        metrics["validation"] = {"month_days": args.val_month_days, "questions": len(comm_parts["val"]["key"]), "rmse_kw": val["errors"],
                                 "rmse_kw_by_year": val["by_year"],
                                 "best_epoch": val["best_epoch"], "last_epoch": args.epochs}
    if gs_gen is not None:
        metrics["gs_penalty"] = {"weight": args.gs_penalty, "step": args.gs_step, "window": config.window}
    if comm_parts:
        metrics["community"] = {n: evaluate_community(model, part, comm_tensors, config.window, comm_event[n])
                                for n, part in comm_parts.items()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_interface(model.cpu(), out)
    out.with_suffix(".json").write_text(json.dumps(metrics, indent=2))
    if args.checkpoint and Path(args.checkpoint).exists():   # finished: a rerun must not resume from it (moved, kept)
        Path(args.checkpoint).replace(f"{args.checkpoint}.finished.{int(time.time())}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
