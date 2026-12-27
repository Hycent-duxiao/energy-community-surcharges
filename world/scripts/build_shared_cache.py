"""Rebuild the 15-minute cache of a year from the source files its configuration names (each checked against its SHA-256).

    python scripts/build_shared_cache.py 2017 [--out FILE]      # default: the year's own cache in data/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from community_world import load_world, shared_data      # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("year", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = load_world(args.year).section("data")
    print("wrote", shared_data.build_cache(data, Path(data["library"]), args.out or Path(data["cache"]), extra=data.get("library_extra") or []))


if __name__ == "__main__":
    main()
