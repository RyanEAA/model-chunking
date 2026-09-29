"""Residency planning and cache policy experiments."""

from .scheduler import plan_window
from .cache import CacheSimulator, simulate_cache

__all__ = ["plan_window", "CacheSimulator", "simulate_cache"]
