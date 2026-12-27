"""Forwards to ``community_world.shared_data`` (the package community_world (folder world/))."""
import sys

from community_world import shared_data

sys.modules[__name__] = shared_data
