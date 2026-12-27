"""Write or check the frozen world model (src/ctraj/freeze.py).
  python scripts/world_freeze.py write --version W1 [--out configs/world_freeze.json]
  python scripts/world_freeze.py check
Writing refuses to overwrite an existing manifest (a new version gets a new file name)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ctraj import freeze  # noqa: E402
from ctraj.config import load_config  # noqa: E402

YEARS = {y: ROOT / f"configs/years/traj_shared_{y}.yaml" for y in (2016, 2017, 2018)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["write", "check"])
    ap.add_argument("--version")
    ap.add_argument("--out", default="configs/world_freeze.json")
    a = ap.parse_args()
    out = ROOT / a.out
    if a.cmd == "write":
        if not a.version:
            raise SystemExit("--version needed")
        if out.exists():
            raise SystemExit(f"{out} exists: a new version gets a new file")
        out.write_text(json.dumps(freeze.snapshot(a.version, YEARS), indent=1, sort_keys=True))
        print("wrote", out)
        return
    for y, path in YEARS.items():
        c = load_config(path)
        print(y, freeze.check(c.raw, c.source))


if __name__ == "__main__":
    main()
