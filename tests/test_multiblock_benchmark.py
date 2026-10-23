from pathlib import Path

import torch

from modelvm.multiblock_benchmark import benchmark_multiblock
from modelvm.transformer_benchmark import EventLog, TensorWarmCache


def test_multiblock_local_streaming_matches_resident(tmp_path: Path):
    result = benchmark_multiblock(
        hidden=512, blocks=2, passes=2, chunk_kb=1024,
        warm_fractions=(0, 1), hot_mb=8, device="cpu",
        output_dir=tmp_path, run_pipeline=False,
    )
    assert result["model_parameter_bytes"] > 16 * 1024 * 1024
    assert result["resident"]["same_output_as_reference"]
    assert result["airllm_style"]["same_output_as_reference"]
    rows = result["warm_fraction_sweep"]
    assert len(rows) == 2
    assert all(row["same_output_as_reference"] for row in rows)
    assert rows[0]["warm_cache_bytes_peak"] == 0
    assert rows[1]["warm_cache_bytes_peak"] <= rows[1]["warm_cache_budget_bytes"]


def test_stable_pin_is_protected_from_warm_cache_eviction():
    cache = TensorWarmCache(16, EventLog(), policy="cyclic", pinned_names={"pin"})
    pinned = torch.zeros(4, dtype=torch.float16)
    first = torch.ones(4, dtype=torch.float16)
    second = torch.full((4,), 2, dtype=torch.float16)
    cache.put("pin", pinned)
    cache.put("first", first)
    cache.put("second", second)
    assert cache.get("pin") is pinned
    assert cache.get("first") is None
    assert cache.get("second") is second
    assert cache.used <= cache.capacity
