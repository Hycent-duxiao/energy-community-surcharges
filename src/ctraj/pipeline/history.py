"""The history year's probes (configs/timeline.yaml probes.history) prepared for the timeline worlds.

Files main_* / cheap_* / ev_* / evcheap_*, collected in the world of the history year; the day-of-week columns of every
class are checked against the year's calendar. The EV class is taken from the ev_* / evcheap_* files, if any, and the
other classes from main_* / cheap_*. ``extra``: further folders of files of the same kind (no file name may repeat).
Every prepared file gets a provenance manifest (kind probes, year, days, seeds).
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np

from .. import provenance as pv
from ..world import week as week_lib

MAIN_GLOBS = ("main_*.npz", "cheap_*.npz")
EV_GLOBS = ("ev_*.npz", "evcheap_*.npz")


def calendar_day_features(t: np.ndarray, year: int) -> tuple[np.ndarray, np.ndarray]:
    w = week_lib.calendar(year)
    d = np.array([w.feature_day(int(x)) for x in np.asarray(t)])
    return np.sin(2 * np.pi * d / 7), np.cos(2 * np.pi * d / 7)


def prepare(spec: dict, root: Path, out_dir: Path) -> list[Path]:
    """Write the prepared history files to ``out_dir`` (one per source file) with manifests; returns their paths."""
    year = int(spec["year"])
    src = Path(root)
    folders = [src, *(Path(root).parent / x if not Path(x).is_absolute() else Path(x) for x in spec.get("extra", []))]
    main = sorted(f for d in folders for g in MAIN_GLOBS for f in glob.glob(str(d / g)))
    ev = sorted(f for d in folders for g in EV_GLOBS for f in glob.glob(str(d / g)))
    for d in folders:
        if not any(Path(f).parent == d for f in main + ev):
            raise FileNotFoundError(f"history probes missing under {d}")
    if len({Path(f).name for f in main + ev}) != len(main + ev):
        raise ValueError("probes.history: a file name repeats across the folders")
    if not main or not (ev or spec.get("all_members")):
        raise FileNotFoundError(f"history probes missing under {src}")
    written = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in main + ev:
        with np.load(f, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        classes = sorted({k.split("/")[0] for k in arrays if k != "meta" and not k.startswith("meta/")})
        # EV files: the EV class only (its training data, --class-data ev); main files: every class, EV included, so their
        # (seed, slot) groups stay complete for the community total
        keep = [c for c in classes if c == "ev" or f not in ev]
        out: dict[str, np.ndarray] = {k: v for k, v in arrays.items() if k.startswith("meta/")}
        rows = []
        for c in keep:
            t = arrays[f"{c}/t"]
            for key in ("member", "t", "seed", "desc", "tou", "U", "P"):
                out[f"{c}/{key}"] = arrays[f"{c}/{key}"]
            s, co = calendar_day_features(t, year)
            x = arrays[f"{c}/desc"]
            if not any(np.allclose(x[:, k], s, atol=1e-6) and np.allclose(x[:, k + 1], co, atol=1e-6) for k in range(x.shape[1] - 1)):
                raise ValueError(f"{f}: {c} was not collected in the calendar world of {year}")
            rows += pv.rows_from_slots(year, t, arrays[f"{c}/seed"], horizon=arrays[f"{c}/U"].shape[-1])
        dst = out_dir / Path(f).name
        if not keep:
            _set_aside(dst)                  # a file of an earlier preparation that is no longer kept
            continue
        out["meta/year"] = np.asarray(year)
        out["meta/week"] = np.asarray(week_lib.calendar(year).name)
        manifest = pv.Manifest("probes", str(dst), rows, note=f"history {year} from {f}; classes {keep}")
        if not _same(dst, out, manifest):
            # rewritten only when its contents change (a zip rewrite changes the file's sha256, which the models'
            # manifests record); the earlier file is kept beside, and the models made from it refuse to be reused
            _set_aside(dst)
            np.savez_compressed(dst, **out)
            pv.write(manifest)
            pv.bind(pv.path_for(dst))
        written.append(dst)
    return written


def _same(dst: Path, arrays: dict, manifest: pv.Manifest) -> bool:
    mpath = pv.path_for(dst)
    if not dst.exists() or not mpath.exists():
        return False
    old = pv.read(mpath)
    # the note is not compared: it names absolute source paths, which differ between machines
    if not old.sha256 or [tuple(r) for r in old.data] != [tuple(r) for r in manifest.data]:
        return False
    try:
        pv.check_bound(mpath)
    except pv.LeakError:
        return False
    with np.load(dst, allow_pickle=False) as z:
        return set(z.files) == set(arrays) and all(np.array_equal(z[k], arrays[k]) for k in arrays)


def _set_aside(dst: Path) -> None:
    import time  # noqa: PLC0415
    stamp = int(time.time())
    for p in (dst, pv.path_for(dst)):
        if p.exists():
            p.replace(f"{p}.stale.{stamp}")
