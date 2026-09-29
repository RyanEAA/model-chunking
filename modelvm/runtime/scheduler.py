"""Budget-filling execution-window planner."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def plan_window(
    next_operation: int,
    available_memory: int,
    chunk_sizes: Sequence[int] | Mapping[int, int],
    future_use: Mapping[int, int | float] | None = None,
) -> list[int]:
    """Plan a sequential, budget-filling window beginning at ``next_operation``.

    The next operation is mandatory. Subsequent chunks are admitted in execution order
    while they fit. ``future_use`` is accepted for a stable interface with later
    replacement planners; sequential model flow takes precedence in this baseline.
    """
    del future_use
    if available_memory < 0:
        raise ValueError("available_memory must be nonnegative")
    if isinstance(chunk_sizes, Mapping):
        sizes = chunk_sizes
        if next_operation not in sizes:
            raise KeyError(next_operation)
        indices = sorted(i for i in sizes if i >= next_operation)
    else:
        sizes = {i: n for i, n in enumerate(chunk_sizes)}
        if next_operation < 0 or next_operation >= len(sizes):
            raise IndexError(next_operation)
        indices = list(range(next_operation, len(sizes)))
    first_size = sizes[next_operation]
    if first_size > available_memory:
        raise MemoryError(f"next chunk requires {first_size} bytes, budget is {available_memory}")
    plan = []
    used = 0
    for index in indices:
        size = sizes[index]
        if size < 0:
            raise ValueError("chunk sizes must be nonnegative")
        if used + size > available_memory:
            break
        used += size
        plan.append(index)
    return plan
