"""Forwards to ``community_world.thermal`` (the package community_world (folder world/))."""
import sys

from community_world import thermal

sys.modules[__name__] = thermal
