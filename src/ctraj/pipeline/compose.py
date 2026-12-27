"""Configs composed at run time instead of one yaml file per (world, method, seed).

``resolved(path)`` loads a config through its ``extends`` chain like ``ctraj.config.load_config``, but first makes
every path-valued key absolute relative to the file that DEFINES it (``load_config`` resolves an inherited relative
path against the child file, which breaks for a child in another directory). Code-root-relative keys (the planner's
margin files, read relative to the repository root) are made absolute against the code root.

``write(raw, out)`` dumps a composed raw dict as a standalone yaml (no ``extends``) that ``load_config`` reads with
the same meaning wherever it lies.
"""
from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import yaml

from ..config import _merge, on_world

ROOT = Path(__file__).resolve().parents[3]
# (section path, how): "file" = relative to the defining yaml, "root" = relative to the code root (working directory)
FILE_KEYS = (("paths", "*"), ("data", "library"), ("data", "cache"), ("data", "library_extra", "[]"),
             ("community", "event", "cap_table"), ("community", "event", "baseline_table"))
ROOT_KEYS = (("planner", "margin_table"),)


def _abs(value, base: Path):
    if value is None or value == "auto":
        return value
    p = Path(str(value))
    return str(p if p.is_absolute() else (base / p).resolve())


def _apply(node: Any, keys: tuple, base: Path) -> None:
    if not isinstance(node, dict) or not keys:
        return
    head, *rest = keys
    if head == "*":
        for k in list(node):
            node[k] = _abs(node[k], base)
        return
    if head not in node:
        return
    if not rest:
        node[head] = _abs(node[head], base)
    elif rest == ["[]"]:
        if node[head] is not None:
            node[head] = [_abs(v, base) for v in node[head]]
    else:
        _apply(node[head], tuple(rest), base)


def absolutize(raw: Mapping, defined_in: Path) -> dict:
    out = deepcopy(dict(raw))
    for keys in FILE_KEYS:
        _apply(out, keys, Path(defined_in).resolve().parent)
    for keys in ROOT_KEYS:
        _apply(out, keys, ROOT)
    return out


def resolved(path: str | Path) -> dict:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    own = absolutize({k: v for k, v in raw.items() if k != "extends"}, path)
    if "extends" in raw or "world" in raw:
        return on_world(resolved(path.parent / str(raw["extends"])) if "extends" in raw else {}, own)
    return own


def compose(base: str | Path, *overlays: Mapping) -> dict:
    """``resolved(base)`` merged with ``overlays`` in order (their paths must already be absolute)."""
    raw = resolved(base)
    for o in overlays:
        raw = _merge(raw, deepcopy(dict(o)))
    return raw


def write_text(text: str, out: str | Path) -> Path:
    """Chains run side by side and write the same shared files: nothing is rewritten without a change or seen half-written."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists() or out.read_text(encoding="utf-8") != text:
        part = out.with_name(f"{out.name}.{os.getpid()}.part")
        part.write_text(text, encoding="utf-8")
        part.replace(out)
    return out


def write(raw: Mapping, out: str | Path, header: str = "") -> Path:
    return write_text("".join(f"# {line}\n" for line in header.splitlines())
                      + yaml.safe_dump(dict(raw), sort_keys=False, allow_unicode=True), out)
