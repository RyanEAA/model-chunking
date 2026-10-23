"""Deterministic cache-policy simulations for repeated execution traces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass
class CacheSimulator:
    capacity_bytes: int
    policy: str = "lru"
    sizes: dict[int, int] | None = None

    def __post_init__(self):
        if self.capacity_bytes < 0:
            raise ValueError("capacity_bytes must be nonnegative")
        if self.policy not in {"fifo", "lru", "belady", "cost_aware"}:
            raise ValueError(f"unsupported cache policy: {self.policy}")
        self.resident: dict[int, int] = {}
        self.order: list[int] = []
        self.bytes_used = 0
        self.hits = self.misses = self.evictions = 0
        self.cold_bytes = self.decompressed_bytes = 0
        self.decompressions = self.promotions = 0
        self.avoided_cold_reads = self.avoided_decompressions = 0
        self.peak_resident_bytes = 0

    def access(self, item: int, size: int, next_uses: dict[int, int] | None = None,
               reload_costs: dict[int, float] | None = None,
               current_position: int = 0) -> bool:
        if item in self.resident:
            self.hits += 1
            if self.policy == "lru":
                self.order.remove(item)
                self.order.append(item)
            return True
        self.misses += 1
        self.cold_bytes += size
        self.decompressed_bytes += size
        self.decompressions += 1
        if size > self.capacity_bytes:
            return False
        while self.bytes_used + size > self.capacity_bytes:
            if self.policy == "belady":
                victim = max(self.resident, key=lambda key: (next_uses or {}).get(key, float("inf")))
            elif self.policy == "cost_aware":
                uses = next_uses or {}
                def retention_score(key):
                    distance = max(1, uses.get(key, float("inf")) - current_position)
                    reload_cost = (reload_costs or {}).get(key, self.resident[key])
                    return reload_cost / (max(1, self.resident[key]) * distance)
                victim = min(self.resident, key=retention_score)
            else:
                victim = self.order[0]
            self.order.remove(victim)
            self.bytes_used -= self.resident.pop(victim)
            self.evictions += 1
        self.resident[item] = size
        self.order.append(item)
        self.bytes_used += size
        self.peak_resident_bytes = max(self.peak_resident_bytes, self.bytes_used)
        self.promotions += 1
        return False


def simulate_cache(trace: Iterable[int], sizes: Sequence[int], capacity_bytes: int,
                   policy: str = "lru", reload_costs: dict[int, float] | None = None
                   ) -> dict[str, int | float | str]:
    accesses = list(trace)
    cache = CacheSimulator(capacity_bytes=capacity_bytes, policy=policy)
    positions: dict[int, list[int]] = {}
    for position, item in enumerate(accesses):
        positions.setdefault(item, []).append(position)
    pointer = {item: 0 for item in positions}
    for position, item in enumerate(accesses):
        item_positions = positions[item]
        pointer[item] += 1
        next_uses = {key: points[pointer[key]] if pointer[key] < len(points) else float("inf")
                     for key, points in positions.items() if key in cache.resident}
        cache.access(item, sizes[item], next_uses, reload_costs, position)
    total = len(accesses)
    return {
        "policy": policy,
        "accesses": total,
        "hits": cache.hits,
        "misses": cache.misses,
        "hit_rate": cache.hits / total if total else 0.0,
        "cold_bytes": cache.cold_bytes,
        "decompressed_bytes": cache.decompressed_bytes,
        "evictions": cache.evictions,
        "promotions": cache.promotions,
        "decompressions": cache.decompressions,
        "peak_resident_bytes": cache.bytes_used,
        "peak_resident_bytes_highwater": cache.peak_resident_bytes,
        "avoided_cold_reads": cache.avoided_cold_reads,
        "avoided_decompressions": cache.avoided_decompressions,
    }
