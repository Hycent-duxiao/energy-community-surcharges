"""scripts/timeline.py with the provenance manifests kept in memory (read again when a file's time or size changes): the causal check of a
whole year reads the same ~1500 manifests for each of its 363 days. Same checks, same output. Usage: as scripts/timeline.py;
EVAL_VERSIONS="0" keeps only the evaluation groups of these model versions."""
import copy
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from ctraj import provenance as pv  # noqa: E402

plain, kept = pv.read, {}


def read(path):
    p = Path(path)
    p = p if p.name.endswith(pv.SUFFIX) else pv.path_for(p)
    if not p.exists():
        return plain(path)
    s = p.stat()
    key = str(p)
    if key not in kept or kept[key][0] != (s.st_mtime_ns, s.st_size):
        kept[key] = ((s.st_mtime_ns, s.st_size), plain(path))
    return copy.copy(kept[key][1])


pv.read = read
from ctraj.pipeline import period as pp  # noqa: E402

if os.environ.get("EVAL_VERSIONS"):
    groups, versions = pp.eval_groups, {int(v) for v in os.environ["EVAL_VERSIONS"].split()}
    pp.eval_groups = lambda line: [g for g in groups(line) if g[0] in versions]
import timeline  # noqa: E402

if __name__ == "__main__":
    timeline.main()
