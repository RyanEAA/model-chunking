"""Synthetic repeated-pass read/decode/compute benchmark with bounded windows."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import queue
import resource
import sys
import tempfile
import threading
import time
import zlib
from collections import OrderedDict
from pathlib import Path

from .compression.benchmark import make_payload
from .metrics import bytes_moved_per_generated_token
from .runtime.cache import simulate_cache
from .runtime.scheduler import plan_window


class WarmCache:
    """Byte-budgeted decompressed LRU cache shared by pipeline stages."""

    def __init__(self, capacity: int):
        self.capacity = max(0, capacity)
        self.data: OrderedDict[int, bytes] = OrderedDict()
        self.used = 0
        self.lock = threading.Lock()
        self.accesses = self.hits = self.cold_misses = 0
        self.avoided_reads = self.avoided_decompressions = 0
        self.evictions = self.promotions = 0

    def get(self, key: int):
        with self.lock:
            self.accesses += 1
            value = self.data.get(key)
            if value is None:
                self.cold_misses += 1
                return None
            self.data.move_to_end(key)
            self.hits += 1
            self.avoided_reads += 1
            self.avoided_decompressions += 1
            return value

    def put(self, key: int, value: bytes):
        with self.lock:
            if key in self.data or len(value) > self.capacity:
                return
            while self.used + len(value) > self.capacity:
                _, removed = self.data.popitem(last=False)
                self.used -= len(removed)
                self.evictions += 1
            self.data[key] = value
            self.used += len(value)
            self.promotions += 1


def _make_store(root: Path, chunks: int, chunk_bytes: int) -> tuple[list[int], int]:
    sizes, total_compressed = [], 0
    for index in range(chunks):
        raw = make_payload(chunk_bytes, seed=11 + index)
        encoded = zlib.compress(raw, level=1)
        (root / f"{index:06d}.zlib").write_bytes(encoded)
        sizes.append(len(raw))
        total_compressed += len(encoded)
    return sizes, total_compressed


def _windows(sizes: list[int], hot_budget: int, window_chunks: int | None = None) -> list[list[int]]:
    result = []
    start = 0
    while start < len(sizes):
        window = plan_window(start, hot_budget, sizes)
        if window_chunks is not None:
            if window_chunks <= 0:
                raise ValueError("window_chunks must be positive")
            window = window[:window_chunks]
        result.append(window)
        start += len(window)
    return result


def _record_cold_window(window, root, cache, stats):
    """Synchronous disk read and decompression for one execution window."""
    ready = []
    for index in window:
        raw = cache.get(index)
        if raw is None:
            t0 = time.perf_counter()
            encoded = (root / f"{index:06d}.zlib").read_bytes()
            storage_elapsed = time.perf_counter() - t0
            stats["storage_seconds"] += storage_elapsed
            stats["cold_bytes"] += len(encoded)
            t0 = time.perf_counter()
            raw = zlib.decompress(encoded)
            decompress_elapsed = time.perf_counter() - t0
            stats["decompression_seconds"] += decompress_elapsed
            stats["decompressed_bytes"] += len(raw)
            stats["decompressions"] += 1
            cache.put(index, raw)
        ready.append((index, raw))
    return ready


def _compute(ready, compute_seconds, stats):
    for _index, raw in ready:
        stats["logical_hot_bytes"] += len(raw)
        t0 = time.perf_counter()
        hashlib.sha256(raw[:min(4096, len(raw))]).digest()
        if compute_seconds:
            time.sleep(compute_seconds)
        stats["compute_seconds"] += time.perf_counter() - t0


def _new_stats():
    return {"storage_seconds": 0.0, "decompression_seconds": 0.0,
            "compute_seconds": 0.0, "cold_bytes": 0, "decompressed_bytes": 0,
            "logical_hot_bytes": 0, "decompressions": 0, "parameter_wait_seconds": 0.0}


def run_serial(root: Path, windows, passes, cache_bytes, compute_seconds):
    cache, stats = WarmCache(cache_bytes), _new_stats()
    start = time.perf_counter()
    token_latencies, peak_hot = [], 0
    for _token in range(passes):
        token_start = time.perf_counter()
        for window in windows:
            wait_start = time.perf_counter()
            ready = _record_cold_window(window, root, cache, stats)
            stats["parameter_wait_seconds"] += time.perf_counter() - wait_start
            peak_hot = max(peak_hot, sum(len(raw) for _, raw in ready))
            _compute(ready, compute_seconds, stats)
        token_latencies.append(time.perf_counter() - token_start)
    elapsed = time.perf_counter() - start
    return _result("serial", passes, elapsed, token_latencies, stats, cache, peak_hot)


def run_prefetch(root: Path, windows, passes, cache_bytes, compute_seconds):
    """One worker performs the next window's read+decode during current compute."""
    from concurrent.futures import ThreadPoolExecutor

    cache, stats = WarmCache(cache_bytes), _new_stats()
    tasks = [(token, window) for token in range(passes) for window in windows]
    starts, ends = [None] * passes, [None] * passes
    peak_hot = 0
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_record_cold_window, tasks[0][1], root, cache, stats)
        starts[0] = start
        for pos, (token, window) in enumerate(tasks):
            if starts[token] is None:
                starts[token] = time.perf_counter()
            wait_start = time.perf_counter()
            ready = future.result()
            stats["parameter_wait_seconds"] += time.perf_counter() - wait_start
            if pos + 1 < len(tasks):
                _next_token, next_window = tasks[pos + 1]
                future = pool.submit(_record_cold_window, next_window, root, cache, stats)
            peak_hot = max(peak_hot, sum(len(raw) for _, raw in ready))
            _compute(ready, compute_seconds, stats)
            if pos + 1 == len(tasks) or tasks[pos + 1][0] != token:
                ends[token] = time.perf_counter()
    elapsed = time.perf_counter() - start
    latencies = [ends[i] - starts[i] for i in range(passes)]
    return _result("prefetch", passes, elapsed, latencies, stats, cache, peak_hot)


def run_pipeline(root: Path, windows, passes, cache_bytes, compute_seconds, queue_depth=1):
    """Independent storage, decompression, and compute stages with bounded queues."""
    cache, stats = WarmCache(cache_bytes), _new_stats()
    read_q, decode_q = queue.Queue(queue_depth), queue.Queue(queue_depth)
    end = object()
    stats_lock = threading.Lock()
    tasks = [(token, window) for token in range(passes) for window in windows]
    errors = []
    inflight: dict[int, threading.Event] = {}
    inflight_lock = threading.Lock()

    def reader():
        try:
            for token, window in tasks:
                batch = []
                for index in window:
                    with inflight_lock:
                        pending = inflight.get(index)
                    if pending is not None:
                        pending.wait()
                    raw = cache.get(index)
                    if raw is not None:
                        batch.append((index, raw, True))
                    else:
                        with inflight_lock:
                            inflight[index] = threading.Event()
                        t0 = time.perf_counter()
                        encoded = (root / f"{index:06d}.zlib").read_bytes()
                        duration = time.perf_counter() - t0
                        with stats_lock:
                            stats["storage_seconds"] += duration
                            stats["cold_bytes"] += len(encoded)
                        batch.append((index, encoded, False))
                read_q.put((token, batch))
        except BaseException as exc:
            errors.append(exc)
        finally:
            read_q.put(end)

    def decoder():
        try:
            while True:
                item = read_q.get()
                if item is end:
                    decode_q.put(end)
                    return
                token, batch = item
                ready = []
                for index, payload, already_raw in batch:
                    if already_raw:
                        raw = payload
                    else:
                        t0 = time.perf_counter()
                        raw = zlib.decompress(payload)
                        duration = time.perf_counter() - t0
                        with stats_lock:
                            stats["decompression_seconds"] += duration
                            stats["decompressed_bytes"] += len(raw)
                            stats["decompressions"] += 1
                        cache.put(index, raw)
                        with inflight_lock:
                            pending = inflight.pop(index, None)
                            if pending is not None:
                                pending.set()
                    ready.append((index, raw))
                decode_q.put((token, ready))
        except BaseException as exc:
            errors.append(exc)
            decode_q.put(end)

    starts, ends = [None] * passes, [None] * passes
    peak_hot = 0
    start = time.perf_counter()
    starts[0] = start
    reader_thread = threading.Thread(target=reader, name="modelvm-storage", daemon=True)
    decoder_thread = threading.Thread(target=decoder, name="modelvm-decompress", daemon=True)
    reader_thread.start()
    decoder_thread.start()
    while True:
        wait_start = time.perf_counter()
        item = decode_q.get()
        stats["parameter_wait_seconds"] += time.perf_counter() - wait_start
        if item is end:
            break
        token, ready = item
        if starts[token] is None:
            starts[token] = time.perf_counter()
        peak_hot = max(peak_hot, sum(len(raw) for _, raw in ready))
        _compute(ready, compute_seconds, stats)
        if not tasks or (token, ready[-1][0]) == (token, windows[-1][-1]):
            ends[token] = time.perf_counter()
    reader_thread.join()
    decoder_thread.join()
    if errors:
        raise errors[0]
    elapsed = time.perf_counter() - start
    latencies = [(ends[i] - starts[i]) if starts[i] is not None and ends[i] is not None else elapsed / passes
                 for i in range(passes)]
    return _result("windowed_pipeline", passes, elapsed, latencies, stats, cache, peak_hot)


def _result(mode, passes, elapsed, latencies, stats, cache, peak_hot):
    moved = bytes_moved_per_generated_token(
        stats["cold_bytes"], stats["decompressed_bytes"], stats["logical_hot_bytes"], passes)
    return {
        "mode": mode,
        "generated_tokens_simulated": passes,
        "elapsed_seconds": elapsed,
        "tokens_per_second": passes / elapsed if elapsed else float("inf"),
        "time_to_first_token_seconds": latencies[0] if latencies else 0.0,
        "steady_state_seconds_per_token": sum(latencies[1:]) / max(1, passes - 1) if passes > 1 else (latencies[0] if latencies else 0.0),
        "storage_read_seconds": stats["storage_seconds"],
        "decompression_seconds": stats["decompression_seconds"],
        "model_compute_seconds": stats["compute_seconds"],
        "accelerator_stall_time_waiting_for_parameters_seconds": stats["parameter_wait_seconds"],
        "accelerator_compute_utilization": None,
        "scheduler_overhead_seconds_estimate": max(0.0, elapsed - stats["compute_seconds"] - max(stats["storage_seconds"], stats["decompression_seconds"])),
        "cold_bytes_total": stats["cold_bytes"],
        "decompressed_bytes_total": stats["decompressed_bytes"],
        "parameter_bytes_touched_per_token": None,
        "hot_cache_hit_rate": 0.0,
        "warm_cache_hit_rate": cache.hits / cache.accesses if cache.accesses else 0.0,
        "cold_miss_rate": cache.cold_misses / cache.accesses if cache.accesses else 0.0,
        "chunk_promotions": cache.promotions,
        "chunk_evictions": cache.evictions,
        "decompressions": stats["decompressions"],
        "warm_reuse_hits": cache.hits,
        "avoided_cold_reads": cache.avoided_reads,
        "avoided_decompressions": cache.avoided_decompressions,
        "peak_active_model_working_set_bytes": peak_hot,
        "peak_total_process_memory_bytes": _peak_process_rss_bytes(),
        **moved,
    }


def _peak_process_rss_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux and most other Unix systems report KiB.
    return int(peak if sys.platform == "darwin" else peak * 1024)


def run_benchmark(chunks=16, chunk_bytes=1024 * 1024, passes=3,
                  hot_budget_bytes=8 * 1024 * 1024, warm_budget_bytes=0,
                  compute_ms=2, output_dir=Path("results"), window_chunks: int | None = 8,
                  policy_budget_bytes: int | None = None):
    with tempfile.TemporaryDirectory(prefix="modelvm-stream-") as tmp:
        root = Path(tmp)
        sizes, compressed_bytes = _make_store(root, chunks, chunk_bytes)
        windows = _windows(sizes, hot_budget_bytes, window_chunks)
        compute_seconds = compute_ms / 1000
        rows = [
            run_serial(root, windows, passes, warm_budget_bytes, compute_seconds),
            run_prefetch(root, windows, passes, warm_budget_bytes, compute_seconds),
            run_pipeline(root, windows, passes, warm_budget_bytes, compute_seconds),
        ]
        total_model = sum(sizes)
        for row in rows:
            row["total_model_bytes"] = total_model
            row["compressed_backing_bytes"] = compressed_bytes
            row["parameter_bytes_touched_per_token"] = total_model
            row["window_count"] = len(windows)
            row["window_chunks"] = [len(window) for window in windows]
            row["window_chunk_limit"] = window_chunks
            row["max_hot_budget_bytes"] = hot_budget_bytes
            row["warm_cache_budget_bytes"] = warm_budget_bytes
            storage_gbps = 2.5  # replace with a measured storage rate in hardware runs
            decode_gbps = (row["decompressed_bytes_total"] / row["decompression_seconds"] / 1e9
                           if row["decompression_seconds"] else float("inf"))
            row["minimum_seconds_per_token_from_storage_bandwidth"] = row["cold_storage_bytes_per_token"] / (storage_gbps * 1e9)
            row["minimum_seconds_per_token_from_decompression_bandwidth"] = (row["decompressed_bytes_per_token"] / (decode_gbps * 1e9)
                                                                              if decode_gbps != float("inf") else 0.0)
            row["best_case_seconds_per_token_if_stages_overlap"] = max(row["minimum_seconds_per_token_from_storage_bandwidth"], row["minimum_seconds_per_token_from_decompression_bandwidth"])
        trace = list(range(chunks)) * passes
        storage_bps = 2.5e9
        decode_bps = (rows[-1]["decompressed_bytes_total"] /
                      rows[-1]["decompression_seconds"]
                      if rows[-1]["decompression_seconds"] else float("inf"))
        reload_costs = {
            index: (root / f"{index:06d}.zlib").stat().st_size / storage_bps
                  + (sizes[index] / decode_bps if decode_bps != float("inf") else 0.0)
            for index in range(chunks)
        }
        policy_budget = hot_budget_bytes if policy_budget_bytes is None else policy_budget_bytes
        cache_rows = [simulate_cache(trace, sizes, policy_budget, policy, reload_costs)
                      for policy in ("fifo", "lru", "belady", "cost_aware")]
        for policy_row in cache_rows:
            policy_row["capacity_bytes"] = policy_budget
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "stream_results.json").write_text(json.dumps(rows, indent=2) + "\n")
        with (output_dir / "stream_results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (output_dir / "cache_policy_results.json").write_text(json.dumps(cache_rows, indent=2) + "\n")
        with (output_dir / "cache_policy_results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(cache_rows[0]))
            writer.writeheader()
            writer.writerows(cache_rows)
        return rows


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=int, default=16)
    parser.add_argument("--chunk-mb", type=int, default=1)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--hot-budget-mb", type=int, default=8)
    parser.add_argument("--window-chunks", type=int, default=8)
    parser.add_argument("--warm-budget-mb", type=int, default=0)
    parser.add_argument("--compute-ms", type=float, default=2)
    parser.add_argument("--policy-budget-mb", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    rows = run_benchmark(args.chunks, args.chunk_mb * 1024 * 1024, args.passes,
                         args.hot_budget_mb * 1024 * 1024, args.warm_budget_mb * 1024 * 1024,
                         args.compute_ms, args.output_dir, args.window_chunks,
                         args.policy_budget_mb * 1024 * 1024)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
