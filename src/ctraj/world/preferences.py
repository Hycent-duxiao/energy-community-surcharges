"""Forwards to ``community_world.preferences`` (the package community_world (folder world/))."""
import sys

from community_world import preferences

sys.modules[__name__] = preferences
