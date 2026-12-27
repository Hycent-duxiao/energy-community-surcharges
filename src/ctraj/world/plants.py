"""Forwards to ``community_world.plants`` (the package community_world (folder world/))."""
import sys

from community_world import plants

sys.modules[__name__] = plants
