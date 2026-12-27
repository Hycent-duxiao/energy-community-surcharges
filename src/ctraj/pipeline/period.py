"""The timeline main chain: one sequence of model versions per (method, world, replicate), every step a function that writes
job lines for scripts/queue/queue.sh and, once they are done, the provenance manifests.

Layout (``runs/timeline/<tag>/``; <variant> = <mode>_<period>_<retrain>_m<margin>, e.g. full_month_warm_m10; <rep> = r<seed>):
  history/probes/*.npz                       the history year's probes, prepared (pipeline/history.py), shared
  <method>/v0_<rep>/model.pt                  version 0: trained on the history probes only
  <method>/<world>/<variant>/<rep>/v<k>/model.pt    versions k >= 1
  <method>/<world>/<variant>/<rep>/p<k>/cl/s<seed>_d<year>_<doy>.json      closed loop of period k, one per (seed, day)
                                                     (+ _slot_errors.npz, _plans_d<doy>_floor.npz, manifest)
  <method>/<world>/<variant>/<rep>/p<k>/probes/s<seed>_d<year>_<doy>.npz   probes on that day's states (posted prices)
  <method>/<world>/<variant>/<rep>/configs/*.yaml composed configs (standalone, absolute paths)
Every artifact has a manifest (``<file>.manifest.json``); a model's manifest is bound to the file's sha256
once the file exists (``finalize``), and only bound manifests pass ``check_period``.

A version-k model is fitted on data strictly before the first day of period k (timeline.Version.cutoff);
before a period runs, ``check_period`` verifies that with the manifests (provenance.check_causal). Update mode
``none`` keeps version 0 throughout (the periods still run and are recorded).
"""
from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .. import segments
from .. import provenance as pv
from .. import timeline as tl
from ..method.schedule import first_slots
from ..timeline import Day
from . import compose, history

ROOT = compose.ROOT
METHODS = ROOT / "configs" / "methods.yaml"


def load_methods(path: Path = METHODS) -> dict:
    return yaml.safe_load(Path(path).read_text())


RESULT = "s*_d20[0-9][0-9]_[0-9][0-9][0-9].json"          # result files only (not their manifests)
PROBES = "s*_d20[0-9][0-9]_[0-9][0-9][0-9].npz"


def results(directory: Path) -> list[str]:
    return sorted(glob.glob(str(Path(directory) / RESULT)))


def probe_files(directory: Path) -> list[str]:
    return sorted(glob.glob(str(Path(directory) / PROBES)))


def day_of_name(path: str | Path) -> tuple[int, int, int]:
    """(seed, year, doy) of s<seed>_d<year>_<doy>.(json|npz)."""
    stem = Path(path).name.split(".")[0]
    s, d, doy = stem.split("_")[:3]
    return int(s[1:]), int(d[1:]), int(doy)


@dataclass
class Line:
    """Timeline coordinates of one model sequence."""
    tag: str
    method: str
    world: str
    rep: str                     # "r<seed>" or "pooled"
    timeline: tl.Timeline

    @property
    def base(self) -> Path:
        return ROOT / "runs" / "timeline" / self.tag

    @property
    def risk(self) -> str:
        """"_m<kW>": the constant margin of the run year."""
        return f"_m{self.fixed_margin(self.timeline.year('run')):g}"

    @property
    def variant(self) -> str:
        t = self.timeline
        return f"{t.mode}_{t.period_kind}_{t.retrain}{self.risk}"

    @property
    def dir(self) -> Path:
        return self.base / self.method / self.world / self.variant / self.rep

    @property
    def seeds(self) -> list[int]:
        return self.timeline.replicates if self.rep == "pooled" else [int(self.rep[1:])]

    def fixed_margin(self, year: int) -> float:
        """The constant capacity margin (kW) of timeline.yaml ``margin.fixed_kw``, on the slot being executed, in every slot;
        ``margin.eval_kw`` replaces it in the eval year."""
        m = self.timeline.raw["margin"]
        return float(m["eval_kw"] if year == self.timeline.year("eval") and m.get("eval_kw") is not None else m["fixed_kw"])

    # ---------------------------------------------------------------- paths
    def history_dir(self) -> Path:
        return self.base / "history" / "probes"

    def model(self, k: int) -> Path:
        if k == 0:                     # replicate r: training seed r and its own version 0
            return self.base / self.method / f"v0_{self.rep}" / "model.pt"
        return self.dir / f"v{k}" / "model.pt"

    def model_in_force(self, day: Day) -> Path:
        return self.model(self.timeline.version_in_force(day))

    def period_dir(self, k: int) -> Path:
        """Results of period k; in a fixed eval year apart for every version evaluated."""
        t = self.timeline
        if t.eval_fixed and t.periods()[k].role == "eval":
            fixed = self.fixed_margin(t.year("eval"))
            return self.dir / (f"p{k}_v{t.version_in_force(t.periods()[k].first):02d}_m{fixed:g}")
        return self.dir / f"p{k}"

    def cl(self, k: int, day: Day, seed: int) -> Path:
        return self.period_dir(k) / "cl" / f"s{seed}_d{day.year}_{day.doy:03d}.json"

    def probes(self, k: int, day: Day, seed: int) -> Path:
        return self.period_dir(k) / "probes" / f"s{seed}_d{day.year}_{day.doy:03d}.npz"

    def config(self, name: str) -> Path:
        return self.dir / "configs" / f"{name}.yaml"


# ------------------------------------------------------------------ configs
def world_overlay(t: tl.Timeline, world: str, year: int) -> dict:
    spec = json.loads(json.dumps(t.raw["worlds"][world]))      # deep copy
    event = dict(spec.pop("event"))
    rule = yaml.safe_load((ROOT / t.raw["event_rule"]).read_text())
    if rule.get("cap_rule", "reference") != "reference":
        raise ValueError("timeline worlds use the reference cap rule only (cap_rule: baseline reads the year's own load)")
    event.update({"season": list(t.season_of(year)), "cap_table": None, **rule,
                  "calendar_seed": year})      # every year's events from its own calendar seed
    return {"community": {"event": event}, **spec}


def _frozen(raw: dict) -> dict:
    """Runs of the timeline use the frozen world only (src/ctraj/freeze.py): a config without the check is refused."""
    if raw.get("world_freeze") is None:
        raise RuntimeError("timeline configs need world_freeze (configs/years/traj_shared_<year>.yaml): the frozen world")
    return raw


def compose_config(line: Line, year: int) -> Path:
    """Standalone config of a closed loop of ``line`` in ``year``: the year's world with the timeline world's events, the
    method overlay and the constant margin."""
    methods = load_methods()
    kw = line.fixed_margin(year)
    overlays = [methods["common"]["overlay"], methods["methods"][line.method].get("overlay", {}),
                world_overlay(line.timeline, line.world, year),
                # the posted vectors are logged where they are replayed (month-end questions): run year only
                {"planner": {"upper": "table", "margin_table": str(_margin_table(line, kw)),
                             "log_plans": year == line.timeline.year("run"), "log_plans_nomargin": False},
                 "evaluation": {"response_audit": False}}]
    raw = _frozen(compose.compose(ROOT / line.timeline.world_config(year), *overlays))
    return compose.write(raw, line.config(f"coord_{year}_m{kw:g}"), header=f"composed by ctraj.pipeline.period for {line.method}/{line.world}/{line.rep}")


def _margin_table(line: Line, kw: float) -> Path:
    """The table file of a constant margin; with planner.risk_split only its first entry (the slot being executed) is used."""
    return compose.write_text(json.dumps({"margin_kw": {str(h): float(kw) for h in range(1, 33)}}), line.base / "margins" / f"m{kw:g}.json")


def train_config(line: Line) -> Path:
    methods = load_methods()
    raw = _frozen(compose.compose(ROOT / line.timeline.world_config(line.timeline.year('history')),
                                  methods["common"]["overlay"]))
    return compose.write(raw, line.base / line.method / "configs" / "train.yaml", header="training config (history world)")


# ------------------------------------------------------------------ jobs
def _job(name: str, script: str, args: list, want: Path) -> str:
    def rel(p):
        q = str(Path(p).resolve().relative_to(ROOT)) if str(p).startswith(str(ROOT)) else str(p)
        if any(c.isspace() for c in q) or "|" in q:
            raise ValueError(f"path not usable in a job line (scripts/queue/job.sh splits on blanks): {q}")
        return q
    return f"{name}|{script} {' '.join(rel(a) if isinstance(a, Path) else str(a) for a in args)}|{rel(want)}"


def history_jobs(line: Line) -> None:
    """Prepare the history probes (in-process, cheap)."""
    spec = dict(line.timeline.probes["history"])
    history.prepare(spec, ROOT / spec["root"], line.history_dir())


def _assert_before(manifests: list[str], cutoff: Day) -> None:
    for m in manifests:
        for (y, d) in pv.days_used(m):
            if Day(y, d) >= cutoff:
                raise pv.LeakError(f"{m} holds {Day(y, d)} >= cutoff {cutoff}")


def train_job(line: Line, k: int, device: str = "cuda") -> str:
    """Train model version k on the history probes + every probe file of this line's periods < k (pooled: its own
    files of every replicate seed). Recipe: --data = the main history files and
    the period probes (community groups), --class-data ev = the EV history files and the period probes."""
    line.timeline.assert_may_learn(k, "model")
    if k > 0 and line.timeline.mode != "full":
        raise ValueError(f"update mode {line.timeline.mode}: no model versions after v0")
    methods = load_methods()
    spec = methods["methods"][line.method]
    common = methods["common"]
    hist = sorted(glob.glob(str(line.history_dir() / "*.npz")))
    if not hist:
        raise FileNotFoundError("history probes not prepared (history_jobs)")
    ev_hist = [f for f in hist if Path(f).name.startswith(("ev_", "evcheap_"))]
    main_hist = [f for f in hist if f not in ev_hist]
    period = []
    for j in range(k):
        files = probe_files(line.period_dir(j) / "probes")
        expect = (len(line.timeline.periods()[j].days) + (j > 0)) * len(line.seeds)   # + the last evening before
        if len(files) != expect:
            raise FileNotFoundError(f"period {j}: {len(files)} probe files of {expect} under {line.period_dir(j)}")
        period += files
    parents = [str(pv.path_for(f)) for f in hist + period]
    cutoff = line.timeline.versions()[k].cutoff
    _assert_before(parents, cutoff)
    warm = k > 0 and line.timeline.retrain == "warm"
    prev = line.model(k - 1)
    if warm:
        pv.check_bound(pv.path_for(prev))
    if len(line.seeds) != 1:
        raise ValueError("one replicate per line")
    recipe = list(common["train"])
    recipe[recipe.index("--seed") + 1] = str(line.seeds[0])
    held_back = line.timeline.raw["update"].get("validation")    # days whose questions only choose the epoch
    args = ["--config", train_config(line), "--head", spec["head"], *recipe, *spec.get("train_extra", []),
            "--epochs", {**common["epochs"], **line.timeline.raw["update"].get("epochs", {})}["warm" if warm else "scratch"], "--device", device,
            *(["--val-month-days", *held_back["month_days"], "--val-every", held_back["every"]["warm" if warm else "scratch"]] if held_back else []),
            *(["--init-from", prev] if warm else []),
            "--data", *map(Path, main_hist + period), *(["--class-data", "ev", *map(Path, ev_hist + period)] if ev_hist else []),
            "--checkpoint", str(line.model(k)) + ".ckpt",      # resumable: a killed job restarts where it stopped
            "--checkpoint-every", "5", "--out", line.model(k)]
    manifest = pv.Manifest("model", str(line.model(k)), parents=parents + ([str(pv.path_for(prev))] if warm else []),
                           note=f"{line.method} v{k}: {'warm from ' + str(prev) if warm else 'from scratch'}; "
                                f"{len(hist)} history + {len(period)} period files; bind after training")
    _register(manifest)
    name = f"train_{line.method}_v0_{line.rep}" if k == 0 else f"train_{line.method}_{line.world}_{line.variant}_{line.rep}_v{k}"
    return _job(name, "scripts/train_interface.py", args, line.model(k))


def _register(manifest: pv.Manifest) -> None:
    """Write the manifest of an artifact about to be made. An artifact that already exists is accepted only if its
    bound manifest has the same parents (the job will then be skipped as done); otherwise it was made from other data
    and must be moved aside first (the queue would skip the job and keep the stale file)."""
    art, mpath = Path(manifest.artifact), pv.path_for(manifest.artifact)
    manifest.parent_sha = pv.parent_digests(manifest.parents)      # contents, not only paths
    if art.exists():
        old = pv.read(mpath) if mpath.exists() else None
        if old is None or not old.sha256 or sorted(old.parents) != sorted(manifest.parents) \
                or old.parent_sha != manifest.parent_sha or sorted(old.held_out) != sorted(manifest.held_out):
            raise FileExistsError(f"{art} exists but was not made from these inputs: move it aside to rebuild it")
        pv.check_bound(mpath)
        return
    if mpath.exists():
        old = pv.read(mpath)
        if old.sha256:     # bound to an artifact that is gone: keep the old manifest beside, never overwrite it
            mpath.replace(f"{mpath}.stale.{int(__import__('time').time())}")
    pv.write(manifest)


def finalize_model(line: Line, k: int) -> None:
    pv.bind(pv.path_for(line.model(k)))


def check_period(line: Line, k: int) -> None:
    """Before period k runs: the model in force exists as registered (bound manifest) and is causal for
    every day of the period."""
    period = line.timeline.periods()[k]
    seen = set()
    for d in period.days:
        art = line.model_in_force(d)
        pv.check_bound(pv.path_for(art))
        pv.check_causal(pv.path_for(art), [d])
        if art in seen:
            continue
        seen.add(art)
        m = pv.read(pv.path_for(art))
        if m.parent_sha and pv.parent_digests(m.parent_sha) != m.parent_sha:   # its inputs rebuilt since
            raise pv.LeakError(f"{art}: made from inputs that have changed since (rebuilt probes or loops)")


def _runs(line: Line, days: list[Day]) -> tuple[list[list[Day]], list]:
    """The days that are simulated in one go (timeline.yaml ``episodes``: segments, or every day alone) and the
    closed-loop options that make them so. All days of a run share the versions in force: segments end at month ends."""
    on, warmup = segments.settings(line.timeline.raw)
    if not on:
        return [[d] for d in days], []
    runs = [[Day(year, x) for x in part] for year in sorted({d.year for d in days})
            for part in segments.split(year, [d.doy for d in days if d.year == year])]
    for part in runs:
        if len({line.model_in_force(d) for d in part}) > 1:
            raise ValueError(f"{part[0]} .. {part[-1]}: the model changes inside a segment")
    return runs, ["--segment", "--warmup-days", warmup]


def period_jobs(line: Line, k: int) -> list[str]:
    """Closed loops of period k, one job per (seed, run of days): one result file per day either way."""
    check_period(line, k)
    period = line.timeline.periods()[k]
    jobs = []
    runs, options = _runs(line, period.days)
    for part in runs:
        d, first = part[-1], part[0]                     # the job is done when its last day's file exists
        cfg = compose_config(line, d.year)
        for s in line.seeds:
            out = line.cl(k, d, s)
            jobs.append(_job(f"cl_{line.method}_{line.world}_{line.variant}_{line.rep}_s{s}_{d.year}_{d.doy}",
                             "scripts/closed_loop_batch.py",
                             ["--config", cfg, "--model", line.model_in_force(d), "--seed", s, "--days", first.doy, d.doy + 1,
                              "--planners", "floor", "--workers", 0, *options, "--out", out], out))
    return jobs


def finalize_closed_loops(files: list[str], margin_kw, model_for, episodes=None) -> None:
    """Manifests of finished closed loops: data = the (seed, day) itself; parent = the model the run loaded (its result's
    ``model``, which must be ``model_for(day)``). ``margin_kw(year)``: the constant margin (kW) the run's config must hold."""
    for f in files:
        res = json.loads(Path(f).read_text())
        seed, y, doy = day_of_name(f)
        if int(res["seed"]) != seed or int(res["per_day"][0]["day"]) != doy:
            raise ValueError(f"{f}: content (seed {res['seed']}, day {res['per_day'][0]['day']}) does not match its name")
        day = Day(y, doy)
        if episodes is not None:           # a result of the other run mode, or of another warm-up, is not this timeline's
            on, warmup = segments.settings({"episodes": episodes})
            ran = res["per_day"][0].get("segment")
            if (ran is not None) != on or (on and int(ran["warmup_days"]) != warmup):
                raise ValueError(f"{f}: ran as {ran or 'a day restarted at 00:00'}, the timeline has {episodes}")
        model = Path(res["model"])
        model = model if model.is_absolute() else ROOT / model
        if "config_sha256" in res and pv.file_sha256(res["config"]) != res["config_sha256"]:
            raise ValueError(f"{f}: its config {res['config']} changed after the run")
        p = yaml.safe_load(Path(res["config"]).read_text())["planner"]
        table = json.loads(Path(p["margin_table"]).read_text())["margin_kw"] if p.get("upper") == "table" else {}
        if set(table.values()) != {margin_kw(y)} or p.get("margin_kw", 0.0) or not p.get("risk_split"):
            raise ValueError(f"{f}: ran with another margin than the constant {margin_kw(y):g} kW")
        if model.resolve() != Path(model_for(day)).resolve():
            raise ValueError(f"{f}: ran model {model}, the timeline has {model_for(day)} in force")
        pv.check_bound(pv.path_for(model))
        if res.get("model_sha256") is not None and res["model_sha256"] != pv.read(pv.path_for(model)).sha256:
            raise ValueError(f"{f}: ran another {model} than the one bound now (rebuilt after the run)")
        pv.check_causal(pv.path_for(model), [day])
        parents = [str(pv.path_for(model))]
        mpath = pv.path_for(f)
        if mpath.exists() and pv.read(mpath).sha256 and pv.read(mpath).sha256 != pv.file_sha256(f):
            raise FileExistsError(f"{f}: rerun after its manifest was bound (its probes may be stale): move "
                                  f"the old manifest and every artifact made from it aside")
        pv.write(pv.Manifest("closed_loop", str(f), [(y, doy, seed, 96)], parents=parents,
                             note=f"config {res.get('config')} sha256 {res.get('config_sha256', '?')}",
                             parent_sha=pv.parent_digests(parents)))
        pv.bind(mpath)


def probe_jobs(line: Line, k: int) -> list[str]:
    """Probes on the states of period k: replay of the posted prices of each closed loop, in the closed loop's own
    config file; probe price draws from a stream of (seed, year, day); on the period's last day no probe whose horizon
    reaches past midnight (its targets would be the next period's realised load)."""
    line.timeline.assert_may_learn(k, "probes")
    if line.timeline.mode != "full":
        return []
    spec = line.timeline.probes["period"]
    period = line.timeline.periods()[k]
    jobs = []
    before = {d: part[: i + 1] for part in _runs(line, period.days)[0] for i, d in enumerate(part)}   # days replayed to reach d
    every = int(spec.get("slots_every", 4))
    starts = {s: first_slots([d.doy for d in period.days], every, period.days[0].year, 4, s, k) if spec.get("spread_starts") else {}
              for s in line.seeds}
    design = ["--probe-design", "questions"]     # times and prices follow from the date alone, the same for every line
    # the evening questions of the last day before: their windows end in this period
    spill = [line.timeline.periods()[k - 1].last] if k > 0 else []
    for d in [*spill, *period.days]:
        owner = k - 1 if d in spill else k
        if d in spill:
            whole = _runs(line, line.timeline.periods()[owner].days)[0]
            before[d] = next(part for part in whole if d in part)
        cfg = line.config(f"coord_{d.year}_m{line.fixed_margin(d.year):g}")
        if not cfg.exists():
            raise FileNotFoundError(f"{cfg}: the closed loop's config (run period_jobs first)")
        for s in line.seeds:
            loops, out = [line.cl(owner, x, s) for x in before[d]], line.probes(k, d, s)
            for cl in loops:
                if not cl.exists():
                    raise FileNotFoundError(f"{cl}: closed loop not run")
            jobs.append(_job(f"pr_{line.method}_{line.world}_{line.variant}_{line.rep}_s{s}_{d.year}_{d.doy}",
                             "scripts/collect_probes_follow.py",
                             ["--config", cfg, "--seed", s, "--days", d.doy, "--follow-from", *loops, "--follow-announce", "posted",
                              "--follow-window", _window(spec),
                              "--probe-every", every, "--probe-offset", starts[s].get(d.doy, 0), "--probes", int(spec.get("trajectories", 8)),
                              "--probe-stream", d.year * 1000 + d.doy, *design,
                              *(["--follow-only-spill"] if d in spill else ["--follow-no-spill"] if d == period.last else []), "--out", out], out))
    return jobs


def _window(spec: dict) -> str:
    """probes.period.window of the timeline: all_day | event (2 h lead) | notice (from the event's notice to its end;
    no probe on a day without an event) | active (notice + the all-day slots at which the loop posted a surcharge)."""
    window = str(spec.get("window", "all_day"))
    if window not in ("all_day", "event", "notice", "active"):
        raise ValueError(f"probes.period.window {window!r}: all_day | event | notice | active")
    return window


# ------------------------------------------------------------------ evaluation year
def eval_groups(line: Line) -> list[tuple[int, float, Line]]:
    """(version, margin kW, line with these settings) of timeline.yaml ``evaluation.groups``: what the eval year compares."""
    import copy  # noqa: PLC0415
    out = []
    for g in line.timeline.raw["evaluation"]["groups"]:
        for v in g["versions"]:
            for kw in g["margins_kw"]:
                raw = copy.deepcopy(line.timeline.raw)
                raw["update"]["eval_version"], raw["margin"]["eval_kw"] = int(v), float(kw)
                out.append((int(v), float(kw), Line(line.tag, line.method, line.world, line.rep, tl.Timeline(raw))))
    if len({x[:2] for x in out}) != len(out):
        raise ValueError("evaluation.groups: a version and margin repeat")
    return out


def eval_periods(line: Line) -> list[int]:
    return [p.index for p in line.timeline.periods() if p.role == "eval"]


def eval_jobs(line: Line) -> list[str]:
    """Closed loops of the eval year for every group; refused while the year is closed (timeline.yaml ``eval_open``)."""
    if not line.timeline.raw.get("eval_open", False):
        raise RuntimeError("the evaluation year is closed (configs/timeline.yaml eval_open)")
    return [j.replace("cl_", f"cl_v{v}_m{kw:g}_", 1) for v, kw, ln in eval_groups(line) for k in eval_periods(ln) for j in period_jobs(ln, k)]


def finalize_probes(files: list[str]) -> None:
    for f in files:
        cl = Path(f).with_suffix(".json")
        cl = cl.parent.parent / "cl" / cl.name
        if not cl.exists() and cl.parent.parent.name[1:].isdigit():      # the last day of the period before (probe_jobs, spill)
            cl = cl.parent.parent.with_name(f"p{int(cl.parent.parent.name[1:]) - 1}") / "cl" / cl.name
        seed, y, doy = day_of_name(f)
        with np.load(f, allow_pickle=False) as z:
            if "meta/year" in z.files and int(z["meta/year"]) != y:
                raise ValueError(f"{f}: meta/year {int(z['meta/year'])} != {y}")
            classes = sorted({k.split("/")[0] for k in z.files if not k.startswith("meta/")})
            rows = [r for c in classes
                    for r in pv.rows_from_slots(y, z[f"{c}/t"], z[f"{c}/seed"], horizon=z[f"{c}/U"].shape[-1])]
        parents = [str(pv.path_for(cl))]
        digests = pv.parent_digests(parents)
        mpath = pv.path_for(f)
        if mpath.exists():                 # probes kept from an earlier closed loop at the same path
            old = pv.read(mpath)
            if old.parent_sha and old.parent_sha != digests:
                raise FileExistsError(f"{f}: made from another closed loop than {cl}: move it aside to collect it again")
            if old.sha256 and old.sha256 != pv.file_sha256(f):
                raise FileExistsError(f"{f}: collected again after its manifest was bound (models may hold the old "
                                      f"one): move the old manifest and every artifact made from it aside")
        pv.write(pv.Manifest("probes", str(f), rows, parents=parents, parent_sha=digests))
        pv.bind(mpath)
