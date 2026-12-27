"""Version and content check of this world model.

A released version is frozen: ``MANIFEST.json`` lists the SHA-256 of every file that affects results (code,
configurations, home parameters, 15-minute caches); the source files of the caches are covered by their SHA-256 in the
year configurations. A study records :func:`fingerprint` in its own configuration and calls :func:`require` before a run,
so a changed world model cannot be used unnoticed.

    python -m community_world.version            # check the files and print the fingerprint
    python -m community_world.version --write    # maintainers only: rewrite the manifest
"""

from __future__ import annotations

import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "MANIFEST.json"
PATTERNS = ("VERSION", "community_world/**/*.py", "configs/*.yaml", "data/*.npz", "data/home_configs/*.yaml")
NOT_VERSIONED = ("configs/closed_years.yaml",)          # which years may be simulated is no property of the world
VERSION = (ROOT / "VERSION").read_text().strip()


def digests() -> dict[str, str]:
    paths = sorted(path for pattern in PATTERNS for path in ROOT.glob(pattern))
    names = {path.relative_to(ROOT).as_posix(): path for path in paths}
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in names.items() if name not in NOT_VERSIONED}


@lru_cache(maxsize=1)
def fingerprint() -> str:
    """Check the files against the manifest and return the fingerprint of the version."""
    actual, expected = digests(), json.loads(MANIFEST.read_text())
    changed = sorted(name for name in actual.keys() | expected.keys() if actual.get(name) != expected.get(name))
    if changed:
        raise RuntimeError(f"world model {VERSION} differs from its manifest: {changed}")
    return hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()


def require(expected: str) -> None:
    """Refuse to run with a world model other than the recorded one."""
    actual = fingerprint()
    if actual != expected:
        raise RuntimeError(f"the study was set up with world model {expected[:12]}, found {actual[:12]} ({VERSION})")


if __name__ == "__main__":
    if "--write" in sys.argv[1:]:
        MANIFEST.write_text(json.dumps(digests(), indent=2) + "\n")
    print(VERSION, fingerprint())
