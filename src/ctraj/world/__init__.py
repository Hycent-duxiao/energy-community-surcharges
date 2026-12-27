"""The simulated community: a thin forwarding layer over the package ``community_world`` (folder ``world/``).

The world itself -- members, controllers, preferences, grid, data, settlement -- lives in the package, next to this
study's folder (or at ``COMMUNITY_WORLD``). ``ctraj.world.<module>`` is the package's module of the same name. This
study adds two checks to every world it builds: the frozen version (freeze.py) and the closed evaluation year
(configs/timeline.yaml ``eval_open``; the package keeps its own list of closed years as well).

Nothing in ``ctraj.method`` may import from here. The coordinator interacts with the world only through ``World``'s
public methods (observe / step / probe); ``World.audit_*`` methods exist for evaluation only.
"""

import os
import sys
from pathlib import Path

PACKAGE = Path(os.environ.get("COMMUNITY_WORLD") or Path(__file__).resolve().parents[3] / "world").resolve()
if not (PACKAGE / "community_world").is_dir():
    raise ImportError(f"the world model package is not at {PACKAGE}: set COMMUNITY_WORLD")
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))

from community_world import guard as _guard      # noqa: E402
from community_world.world import Observation, StepResult, World      # noqa: E402


def _frozen(raw, source):
    from ..freeze import check      # noqa: PLC0415
    return check(raw, source)


def _evaluation_year_closed(raw):
    year = (raw.get("community") or {}).get("year")
    if year is None:
        return None
    from .. import timeline      # noqa: PLC0415
    line = timeline.load()
    if int(year) != int(line.year("eval")) or line.raw.get("eval_open", False):
        return None
    return ("the evaluation year is closed: no simulation of it (uncoordinated, full-surcharge or any other) before the "
            "method is final (configs/timeline.yaml eval_open)")


from .. import fast_qp as _fast_qp      # noqa: E402
_fast_qp.install()          # same problems and solver, matrices assembled faster (bit for bit the same; CTRAJ_FAST_QP=0: off)
_guard.CHECKS.append(_frozen)
_guard.CLOSED.append(_evaluation_year_closed)

__all__ = ["Observation", "StepResult", "World"]
