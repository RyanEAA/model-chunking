import hashlib
import json

from modelvm.compression.benchmark import TRANSFORMS, benchmark_payload, make_payload
from modelvm.metrics import bytes_moved_per_generated_token, streaming_lower_bounds
from modelvm.runtime.cache import simulate_cache
from modelvm.runtime.scheduler import plan_window
from modelvm.stream_benchmark import run_benchmark


def test_transforms_are_exact():
    data = make_payload(4096)
    for encode, decode in TRANSFORMS.values():
        assert decode(encode(data)) == data


def test_codec_benchmark_verifies_and_ranks_delivery_cost():
    rows = benchmark_payload(make_payload(4096), storage_bandwidth_gbps=2.5, repeats=1)
    assert rows
    assert all(row["verified"] for row in rows)
    assert rows[0]["effective_delivery_GBps"] >= rows[-1]["effective_delivery_GBps"]
    assert all(row["delivery_time_seconds"] >= row["decompression_time_seconds"] for row in rows)


def test_window_planner_fills_budget_in_sequence():
    assert plan_window(0, 10, [3, 3, 4, 4]) == [0, 1, 2]
    assert plan_window(1, 7, [3, 3, 4, 4]) == [1, 2]


def test_window_planner_rejects_oversized_next_chunk():
    try:
        plan_window(0, 2, [3])
    except MemoryError:
        pass
    else:
        raise AssertionError("expected budget violation")


def test_belady_cache_bounds_lru_on_known_trace():
    trace = [1, 2, 3, 1, 4, 2, 5, 1, 2, 3, 4, 5]
    sizes = [0, 1, 1, 1, 1, 1]
    lru = simulate_cache(trace, sizes, 3, "lru")
    optimal = simulate_cache(trace, sizes, 3, "belady")
    assert optimal["misses"] <= lru["misses"]
    assert optimal["peak_resident_bytes_highwater"] <= 3


def test_cost_aware_cache_retains_expensive_near_reuse():
    trace = [1, 2, 3, 1]
    sizes = [0, 1, 1, 1]
    fifo = simulate_cache(trace, sizes, 2, "fifo")
    cost_aware = simulate_cache(trace, sizes, 2, "cost_aware",
                                reload_costs={1: 10.0, 2: 1.0, 3: 1.0})
    assert cost_aware["hits"] > fifo["hits"]


def test_repeated_pass_pipeline_and_warm_cache_metrics(tmp_path):
    rows = run_benchmark(chunks=4, chunk_bytes=4096, passes=3,
                         hot_budget_bytes=8192, warm_budget_bytes=16384,
                         compute_ms=0, output_dir=tmp_path, window_chunks=2)
    assert [row["mode"] for row in rows] == ["serial", "prefetch", "windowed_pipeline"]
    assert all(row["peak_active_model_working_set_bytes"] <= 8192 for row in rows)
    assert all(row["parameter_bytes_touched_per_token"] == 16384 for row in rows)
    for row in rows:
        assert row["cold_storage_bytes_per_token"] >= 0
        assert row["decompressed_bytes_per_token"] >= 0
        assert row["bytes_moved_per_generated_token"] >= row["cold_storage_bytes_per_token"]
    assert json.loads((tmp_path / "stream_results.json").read_text())
    assert json.loads((tmp_path / "cache_policy_results.json").read_text())


def test_lower_bounds_example_and_bytes_per_token():
    bound = streaming_lower_bounds(10_000_000_000, 10_000_000_000, 2.5, 2.5)
    assert bound["minimum_seconds_per_token_from_storage_bandwidth"] == 4.0
    moved = bytes_moved_per_generated_token(10, 20, 30, 2)
    assert moved["bytes_moved_per_generated_token"] == 30
    assert moved["logical_hot_bytes_per_token"] == 15
