"""What may be simulated, and checks a study adds.

``configs/closed_years.yaml`` lists years no one may simulate yet: a world of such a year can be built and reset
(calendar, input checks, event table), but it refuses to step or to be probed. The file is no part of the version
(opening a year does not change the world).

``CHECKS``: functions ``f(raw, source) -> str | None`` a study registers. Each is called when a world is built; it raises
when the world is not the one the study was set up with, and may return the name of the study's frozen version.
``CLOSED``: functions ``f(raw) -> str | None`` returning a reason to refuse simulation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

import yaml

CLOSED_YEARS = Path(__file__).resolve().parents[1] / "configs" / "closed_years.yaml"
CHECKS: list[Callable[[Mapping[str, Any], Path], str | None]] = []
CLOSED: list[Callable[[Mapping[str, Any]], str | None]] = []


def checked(raw: Mapping[str, Any], source: Path) -> str | None:
    names = [check(raw, source) for check in CHECKS]
    return next((name for name in names if name is not None), None)


def closed_reason(raw: Mapping[str, Any]) -> str | None:
    year = (raw.get("community") or {}).get("year")
    if year is not None and CLOSED_YEARS.exists():
        years = yaml.safe_load(CLOSED_YEARS.read_text(encoding="utf-8")) or {}
        if int(year) in years:
            return str(years[int(year)])
    return next((reason for reason in (rule(raw) for rule in CLOSED) if reason), None)
