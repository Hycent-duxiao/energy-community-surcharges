"""Forwards to ``community_world.data`` (the package community_world (folder world/))."""
import sys

from community_world import data

sys.modules[__name__] = data
