"""Forwards to ``community_world.house2`` (the package community_world (folder world/))."""
import sys

from community_world import house2

sys.modules[__name__] = house2
