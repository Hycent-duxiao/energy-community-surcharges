"""Forwards to ``community_world.week`` (the package community_world (folder world/))."""
import sys

from community_world import week

sys.modules[__name__] = week
