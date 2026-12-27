"""Forwards to ``community_world.grid`` (the package community_world (folder world/))."""
import sys

from community_world import grid

sys.modules[__name__] = grid
