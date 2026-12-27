"""Forwards to ``community_world.qp`` (the package community_world (folder world/))."""
import sys

from community_world import qp

sys.modules[__name__] = qp
