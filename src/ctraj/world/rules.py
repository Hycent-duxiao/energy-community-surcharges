"""Forwards to ``community_world.rules`` (the package community_world (folder world/))."""
import sys

from community_world import rules

sys.modules[__name__] = rules
