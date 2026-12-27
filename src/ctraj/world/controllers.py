"""Forwards to ``community_world.controllers`` (the package community_world (folder world/))."""
import sys

from community_world import controllers

sys.modules[__name__] = controllers
