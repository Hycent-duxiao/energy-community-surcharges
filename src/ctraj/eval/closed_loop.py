"""Closed-loop episodes: a planner operates the world through its public API.

Each slot: observe -> build the community response from the learned interface ->
plan (surcharges, storage) -> step. Evaluation then reads true caps, violations
and (optionally) audited private costs.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Mapping
from typing import Callable

import numpy as np

from ..method.feedback import ResidualFeedback
from ..method.interface import community_welfare, exogenous
from ..method.margin import CoverageLog, load_margin_table
from ..method.planner import Planner, Situation
from ..method.storage_lp import StorageModel
from ..world import World
from .. import segments
from . import settlement


def interface_models(model, kinds: dict[str, str], dt: float):
    """(observation) -> (predict, welfare) built from the learned interface."""

    def build(obs):
        ids = list(obs.descriptors)
        exo = (exogenous(obs.t, obs.tou, obs.forecast["outdoor"], obs.forecast["solar"])
               if getattr(model, "encoder", "mlp") != "mlp" else None)
        keyed = getattr(model, "member_keyed", False)      # thermal head: per-home parameters by member id
        parts = [model.numpy_params(kinds[i], obs.descriptors[i], obs.tou, exo, **({"member": i} if keyed else {})) for i in ids]
        predict = model.responder([kinds[i] for i in ids], parts)
        welfare = community_welfare(predict, obs.tou, dt)
        return predict, welfare

    build.model = model
    return build


def run_episode(world: World, planner: Planner, build: Callable, t0: int, steps: int, log=None,
                warmup_days: int = 0, by_day: bool = False) -> dict:
    """``warmup_days``: days simulated before ``t0`` without a coordinator, not reported (ctraj.segments). ``by_day``: the
    run goes on over midnight and the summary gets ``by_day``, one summary per day; the end-of-run settlement is
    made once and belongs to the last day (its ``settle_total``; the other days have 0)."""
    if by_day and (t0 % 96 or steps % 96):
        raise ValueError("a run reported by day starts at midnight and holds whole days")
    if warmup_days:
        segments.warm_start(world, t0 // 96, warmup_days)
    else:
        world.reset(t0)
    settle_start = settlement.snapshot(world) if settlement.enabled(world.config) else None
    planner_cfg = world.config.section("planner")
    feedback = ResidualFeedback(**(planner_cfg.get("feedback") or {}))
    upper_mode = str(planner_cfg.get("upper", "none"))
    risk_split = bool(getattr(planner, "risk_split", False))
    # risk_split_guard: "event" (default) guards the committed slot only when it is an event slot; "all" guards
    # the committed slot under every cap, the normal one included (storage still plans on the median)
    guard_all = str(planner_cfg.get("risk_split_guard", "event")) == "all"
    if upper_mode not in ("none", "table"):
        raise ValueError(f"planner.upper: none or table, got {upper_mode!r}")
    if risk_split and upper_mode != "table":
        # the split needs an additive margin on the median that does not depend on the surcharge
        raise ValueError("planner.risk_split needs planner.upper table")
    table = None
    if upper_mode == "table":           # median (feedback-corrected) + margin of the table, any head
        if float(getattr(planner, "margin_kw", 0.0)) != 0.0:
            raise ValueError("planner.upper: table needs margin_kw = 0 (the table is the margin)")
        table = load_margin_table(planner_cfg["margin_table"])
    coverage = CoverageLog(world.config.window) if planner_cfg.get("log_coverage", False) else None
    log_slot = bool(planner_cfg.get("log_slot_errors", False))
    # evaluation.response_audit (default off; logging only, decisions unchanged; needs log_slot_errors): per committed
    # slot, the members' true load at it under u = 0 announced from now and under the posted vector (one-slot rollouts
    # of cloned plants), and the interface's forecast at u = 0: realised reduction = true_u0 - load, predicted
    # reduction = pred_u0 - pred, on the same counterfactual ("no surcharge from now on")
    raw_cfg = getattr(world.config, "raw", None)
    audit = isinstance(raw_cfg, Mapping) and bool((raw_cfg.get("evaluation") or {}).get("response_audit", False))
    if audit and not log_slot:
        raise ValueError("evaluation.response_audit needs planner.log_slot_errors")
    # planner.log_plans (default off; logging only, decisions unchanged): per step the posted vector and planned storage,
    # the community forecasts behind the plan, the floor re-solved without the committed-slot margin (on a copy of the
    # planner), and the members' meters and descriptors
    log_plans = bool(planner_cfg.get("log_plans", False))
    rows, books = [], [segments.copy_books(world.ledgers)] if by_day else []
    started = time.time()
    for step in range(int(steps)):
        obs = world.observe()
        predict, welfare = build(obs)
        situation = Situation(obs.t, obs.tou, obs.known_caps, world.s_max, feedback.correct(predict), welfare)
        if table is not None:
            margin = table[:len(obs.tou)].copy()
            if risk_split:              # the margin on the committed slot only (event: only if it is an event slot)
                margin = np.zeros(len(obs.tou))
                if guard_all or obs.known_caps[0] < world.s_max:
                    margin[0] = table[0]
            situation.predict_upper = lambda U, f=situation.predict, m=margin: f(U) + m
        storage = StorageModel.from_spec(world.storage_spec, obs.storage_soc)
        if log_plans:                   # copy before planning: the counterfactual starts from the same planner state
            planner_copy = copy.deepcopy(planner)
        plan = planner.plan(situation, storage)
        if log_plans:
            L_ = len(obs.tou)
            plog = {"plan_surcharge": np.asarray(plan.surcharge, dtype=float).copy(),
                    "plan_storage": np.asarray(plan.storage, dtype=float).copy(),
                    "plan_predicted": np.asarray(plan.predicted, dtype=float).copy(),
                    "plan_pred_med": np.asarray(situation.predict(plan.surcharge[None])[0], dtype=float),
                    "plan_pred_raw": np.asarray(predict(plan.surcharge[None])[0], dtype=float),
                    "plan_pred_raw_u0": np.asarray(predict(np.zeros((1, L_)))[0], dtype=float),
                    "plan_pred_upper": (np.asarray(situation.predict_upper(plan.surcharge[None])[0], dtype=float)
                                        if situation.predict_upper is not None else np.full(L_, np.nan)),
                    "plan_known_caps": np.asarray(obs.known_caps, dtype=float).copy(),
                    "plan_soc_kwh": float(obs.storage_soc), "plan_fb_offset": float(feedback.error * feedback.decay)}
            if situation.predict_upper is not None and planner_cfg.get("log_plans_nomargin", True):   # the same decision with
                                                        # no margin on the committed slot (a second plan per slot)
                bare = copy.copy(situation)
                bare.predict_upper = situation.predict
                alt = planner_copy.plan(bare, StorageModel.from_spec(world.storage_spec, obs.storage_soc))
                plog["plan_surcharge_nomargin"] = np.asarray(alt.surcharge, dtype=float).copy()
            else:
                plog["plan_surcharge_nomargin"] = plog["plan_surcharge"].copy()
            plog["plan_descriptors"] = {k: np.asarray(v, dtype=float).copy() for k, v in obs.descriptors.items()}
        if log_slot:                    # logging only: the committed slot's median at the posted u, as the bound uses it
            slot = {"slot_pred_kw": float(situation.predict(plan.surcharge[None])[0, 0]),
                    "slot_pred_raw_kw": float(predict(plan.surcharge[None])[0, 0]),
                    "slot_u0": float(plan.surcharge[0]), "slot_outdoor_c": float(np.asarray(obs.forecast.get("outdoor", [np.nan]))[0]),
                    "slot_fb_offset": feedback.error * feedback.decay if feedback.gain != 0.0 else 0.0}
            if audit:
                zero = np.zeros(len(obs.tou))
                true_u0 = sum(float(world.audit_true_response(m, zero, steps=1)[0]) for m in world.kinds)
                posted = np.asarray(plan.surcharge, dtype=float)
                slot |= {"slot_true_u0_kw": true_u0,
                         "slot_true_posted_kw": (true_u0 if not posted.any() else
                                                 sum(float(world.audit_true_response(m, posted, steps=1)[0])
                                                     for m in world.kinds)),
                         "slot_pred_u0_kw": float(situation.predict(zero[None])[0, 0]),
                         "slot_pred_u0_raw_kw": float(predict(zero[None])[0, 0])}
        result = world.step(plan.surcharge, float(plan.storage[0]))
        if log_plans:
            plog["plan_meters"] = dict(result.meters)
        if coverage is not None:        # logging only: the bound the caps were checked on, plus the global margin
            bound_fn = situation.predict_upper if situation.predict_upper is not None else situation.predict
            coverage.record(obs.t, bound_fn(plan.surcharge[None])[0] + float(getattr(planner, "margin_kw", 0.0)),
                            obs.known_caps < world.s_max, world.config.window)
            coverage.observe(result.t, result.load_kw)
        feedback.update(result.load_kw, float(predict(plan.surcharge[None])[0, 0]))
        rows.append({
            "t": result.t, "load_kw": result.load_kw, "predicted_kw": float(plan.predicted[0]),
            "storage_kw": result.storage_kw, "pcc_kw": result.pcc_kw, "cap_kw": result.cap_kw,
            "known_cap_kw": float(obs.known_caps[0]), "violation_kw": result.violation_kw,
            "soc_kwh": float(obs.storage_soc),    # state of charge before this step (logging only)
            "surcharge": result.surcharge, "tou": result.tou,
            **{f"info_{k}": v for k, v in plan.info.items()},
            **(slot if log_slot else {}),
            **(plog if log_plans else {}),
        })
        if by_day and step % 96 == 95:
            books.append(segments.copy_books(world.ledgers))
        if log and (step % 8 == 0 or step == steps - 1):
            r = rows[-1]
            log(f"  {planner.name} t={r['t']} load={r['load_kw']:.0f} pred={r['predicted_kw']:.0f} b={r['storage_kw']:.0f} "
                f"cap={r['cap_kw']:.0f} viol={r['violation_kw']:.1f} u={r['surcharge']:.2f} ({time.time() - started:.0f}s)")
    extra = {}
    if coverage is not None:
        extra |= coverage.summary()
    settled = {}
    if settle_start is not None:       # evaluation.end_of_day_settlement: extra fields only, social_cost unchanged
        settled = settlement.settle(world, settle_start, settlement.snapshot(world))
    out = report(rows, world.ledgers, world, planner_cfg, extra, settled)
    if by_day:
        days = []
        for i in range(len(books) - 1):
            last = i == len(books) - 2
            mine = settled if last else {"settle_total": 0.0} if settled else {}
            days.append(report(rows[96 * i:96 * (i + 1)], segments.day_books(books[i], books[i + 1]), world, planner_cfg, {}, mine))
        out["by_day"] = days
    return out


def report(rows: list[dict], ledgers: Mapping, world, planner_cfg: Mapping, extra: Mapping, settled: Mapping) -> dict:
    """Summary of ``rows`` with the members' accounts of the same slots; ``settled``: the settlement fields, if any."""
    summary = summarize(rows, world.config.dt, world.feed_in) | dict(extra)
    private = float(sum(l.private_cost() for l in ledgers.values()))
    non_bill = float(sum(l.discomfort + l.inconvenience for l in ledgers.values()))
    summary = summary | social_cost(non_bill, summary, float(planner_cfg["wear_cost_per_kwh"]),
                                    float(planner_cfg["violation_cost_per_kwh"]))
    if settled:
        summary = summary | dict(settled)
        summary = summary | settlement.settled(summary)
    return summary | {
        "member_private_cost": private,
        "member_surcharge_paid": float(sum(l.surcharge_paid for l in ledgers.values())),
        "member_surcharge_received": float(sum(l.surcharge_received for l in ledgers.values())),
        # $ per member over the episode, for returning the community's net income afterwards (not part of any cost)
        "surcharge_by_member": {i: {"paid": float(l.surcharge_paid), "received": float(l.surcharge_received)} for i, l in ledgers.items()},
        "member_discomfort": float(sum(l.discomfort for l in ledgers.values())),
        "member_unserved_kwh": float(sum(l.unserved_kwh for l in ledgers.values())),
        **floor_summary(rows),
        # plans with a failed storage solve (the shared storage then stands still in that solve)
        "storage_failed_plans": sum(r.get("info_storage_failed", 0) > 0 for r in rows),
        "rows": rows,
    }


def floor_summary(rows: list[dict]) -> dict:
    """How the floor iteration behaved over the episode (empty for planners without it): plans that
    needed it, plans whose posted vector still violates the model's own caps, the same without any
    slot pinned at the surcharge cap (impossible under GS), and the sweeps used."""
    if not rows or "info_sweeps" not in rows[0]:
        return {}
    active = [r for r in rows if r["info_sweeps"] > 0]
    failed = [r for r in active if not r["info_feasible"]]
    return {
        "floor_active_plans": len(active),
        "floor_infeasible_plans": len(failed),
        "floor_infeasible_unsaturated": sum(r["info_saturated"] == 0 for r in failed),
        "floor_max_sweeps": int(max((r["info_sweeps"] for r in active), default=0)),
    }


def social_cost(member_non_bill: float, summary: dict, wear_per_kwh: float, violation_per_kwh: float) -> dict:
    """The evaluation metric, the same objective the coordinator plans with:
    the community's bill at the PCC (tariff on import, feed-in on export) + the members'
    non-bill private costs (discomfort + inconvenience) + storage wear + the violation penalty.
    Surcharges are transfers inside the community and do not appear."""
    parts = {
        "social_pcc_bill": summary["pcc_bill"],
        "social_member_non_bill": member_non_bill,
        "social_storage_wear": wear_per_kwh * summary["storage_throughput_kwh"],
        "social_violation": violation_per_kwh * summary["violation_kwh"],
    }
    return parts | {"social_cost": float(sum(parts.values()))}


def summarize(rows: list[dict], dt: float, feed_in: float = 0.0) -> dict:
    arr = {k: np.asarray([r[k] for r in rows])
           for k in ("load_kw", "predicted_kw", "violation_kw", "surcharge", "cap_kw", "pcc_kw", "tou", "storage_kw")}
    event = arr["cap_kw"] < np.max(arr["cap_kw"])
    return {
        "steps": len(rows),
        "violation_kwh": float(arr["violation_kw"].sum() * dt),
        "max_violation_kw": float(arr["violation_kw"].max(initial=0.0)),
        "violation_slots": int((arr["violation_kw"] > 1e-6).sum()),
        "event_slots": int(event.sum()),
        "pcc_energy_cost": float(np.sum(arr["tou"] * np.clip(arr["pcc_kw"], 0, None)) * dt),
        "pcc_bill": float(np.sum(arr["tou"] * np.clip(arr["pcc_kw"], 0, None) - feed_in * np.clip(-arr["pcc_kw"], 0, None)) * dt),
        "storage_throughput_kwh": float(np.abs(arr["storage_kw"]).sum() * dt),
        "mean_surcharge_in_event": float(arr["surcharge"][event].mean()) if event.any() else 0.0,
        "one_step_prediction_rmse_kw": float(np.sqrt(np.mean((arr["load_kw"] - arr["predicted_kw"]) ** 2))),
    }
