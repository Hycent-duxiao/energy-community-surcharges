"""Forwards to ``community_world.world`` (the package community_world (folder world/))."""
import sys

from community_world import world

sys.modules[__name__] = world
