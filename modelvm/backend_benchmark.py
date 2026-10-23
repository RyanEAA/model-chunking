"""Compare Torch MPS tensor placement with MLX unified-array execution."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import resource
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .backends import MLXBackend, TorchMPSBackend
from .format import PackedModel, pack_state_dict
from .storage import FileColdStore
from .transformer_benchmark import (
    EventLog, PackedTensorStreamer, TransformerBlockRunner, _new_stats,
    _operations,
)
from .multiblock_benchmark import _pinned_names, _reload_costs, _stack


class ArrayLRU:
    """Byte-bounded cache for MLX arrays; warm and hot entries share an allocation."""

    def __init__(self, budget: int, pinned=(), policy="lru", reload_costs=None):
        self.budget = max(0, int(budget))
        self.pinned = set(pinned)
        self.policy = policy
        self.reload_costs = dict(reload_costs or {})
        self.items = OrderedDict()
        self.sizes = {}
        self.used = self.peak = self.hits = self.misses = self.evictions = 0

    def get(self, key):
        value = self.items.get(key)
        if value is None:
            self.misses += 1
            return None
        self.hits += 1
        self.items.move_to_end(key)
        return value

    def put(self, key, value, size):
        if key in self.items or size > self.budget or self.budget == 0:
            return
        while self.used + size > self.budget:
            evictable = [name for name in self.items if name not in self.pinned]
            if self.policy == "cost_aware" and evictable:
                victim = min(evictable, key=lambda name:
                             self.reload_costs.get(name, 0.0) /
                             max(1, self.sizes[name]))
            else:
                victim = evictable[0] if evictable else None
            if victim is None:
                return
            self.items.pop(victim)
            self.used -= self.sizes.pop(victim)
            self.evictions += 1
        self.items[key] = value
        self.sizes[key] = size
        self.used += size
        self.peak = max(self.peak, self.used)


class MLXResidency:
    def __init__(self, warm_budget, hot_budget, pins, policy="lru",
                 reload_costs=None):
        self.warm = ArrayLRU(warm_budget, pins, policy, reload_costs)
        self.hot = ArrayLRU(hot_budget)
        self.pins = set(pins)
        self.sources = {"HOT_HIT": 0, "WARM_HIT": 0, "LOCAL_MISS": 0}
        self.lookup_seconds = 0.0

    def get(self, name):
        began = time.perf_counter()
        value = self.hot.get(name)
        if value is not None:
            self.sources["HOT_HIT"] += 1
        else:
            value = self.warm.get(name)
            self.sources["WARM_HIT"] += int(value is not None)
            self.sources["LOCAL_MISS"] += int(value is None)
            if value is not None:
                self.hot.put(name, value, self.warm.sizes[name])
        self.lookup_seconds += time.perf_counter() - began
        return value

    def insert(self, name, value, size):
        self.warm.put(name, value, size)
        self.hot.put(name, value, size)


def _numpy_bytes(tensor: torch.Tensor) -> bytes:
    return np.ascontiguousarray(tensor.detach().cpu().numpy()).tobytes()


def _select_mlx_pins(policy, names, sizes, budget, reload_costs,
                     reuse_frequency=None):
    """Select a stable, byte-bounded warm subset for the fixed cyclic trace."""
    if policy in {"lru", "cost_aware"}:
        return set()
    total = sum(sizes.values())
    if policy == "pin_first":
        order = list(names)
    elif policy == "pin_last":
        order = list(reversed(names))
    elif policy == "pin_even":
        count = max(1, round(len(names) * budget / max(1, total)))
        indices = sorted({round(i * (len(names) - 1) / max(1, count - 1))
                          for i in range(count)})
        selected = [names[i] for i in indices]
        order = selected + [name for name in names if name not in set(selected)]
    elif policy == "pin_highest_reload_cost":
        order = sorted(names, key=lambda name: reload_costs.get(name, 0.0), reverse=True)
    elif policy in {"cyclic_residency", "reload_cost_residency",
                    "exposed_cost_residency"}:
        # 1 KiB-granularity 0/1 knapsack maximizes the estimated avoided reload
        # time, instead of choosing by ratio and leaving a large unusable tail.
        unit = 1024
        capacity = budget // unit
        values = [float((reuse_frequency or {}).get(name, 1.0) *
                        reload_costs.get(name, 0.0)) for name in names]
        weights = [max(1, (sizes[name] + unit - 1) // unit) for name in names]
        dp = [float("-inf")] * (capacity + 1)
        paths = [0] * (capacity + 1)
        dp[0] = 0.0
        for item, (weight, value) in enumerate(zip(weights, values)):
            for used in range(capacity, weight - 1, -1):
                candidate = dp[used - weight] + value
                if candidate > dp[used]:
                    dp[used] = candidate
                    paths[used] = paths[used - weight] | (1 << item)
        best_capacity = max(range(capacity + 1), key=lambda used: dp[used])
        return {name for index, name in enumerate(names)
                if paths[best_capacity] & (1 << index)}
    else:
        raise ValueError(f"Unknown MLX warm policy: {policy}")
    selected, used = set(), 0
    for name in order:
        if used + sizes[name] <= budget:
            selected.add(name)
            used += sizes[name]
    return selected


def _estimate_mlx_reload_costs(events, manifest, passes):
    """Allocate measured chunk read/decode cost to tensors by their slice bytes."""
    costs = {name: 0.0 for name in manifest["tensors"]}
    chunk_entries = {entry["id"]: entry for entry in manifest["chunks"]}
    chunk_tensors = {}
    for name, spec in manifest["tensors"].items():
        for part in spec["slices"]:
            chunk_tensors.setdefault(part["chunk_id"], []).append((name, part["length"]))
    for event in events:
        stage = event["stage"]
        name = event.get("tensor")
        if stage in {"tensor_reconstruction", "mps_materialization"} and name in costs:
            costs[name] += event["duration_seconds"]
        elif stage in {"storage_read", "decompression"}:
            chunk_id = event.get("chunk_id")
            entry = chunk_entries.get(chunk_id)
            tensors = chunk_tensors.get(chunk_id, ())
            denominator = entry["decompressed_size"] if entry else 0
            if denominator:
                for tensor_name, slice_bytes in tensors:
                    costs[tensor_name] += event["duration_seconds"] * slice_bytes / denominator
    return {name: value / max(1, passes) for name, value in costs.items()}


def _estimate_exposed_reload_costs(reload_costs, operations, events,
                                  prefetch_distance):
    """Subtract measured compute available during the configured lookahead."""
    compute = {}
    for event in events:
        if event["stage"] == "transformer_compute":
            compute.setdefault(event["operation"], []).append(event["duration_seconds"])
    mean_compute = {name: statistics.mean(values) for name, values in compute.items()}
    op_for_tensor, index_for_tensor = {}, {}
    for index, operation in enumerate(operations):
        for name in operation.parameters:
            op_for_tensor[name] = operation.name
            index_for_tensor[name] = index
    count = max(1, len(operations))
    result = {}
    for name, reload_seconds in reload_costs.items():
        index = index_for_tensor.get(name, 0)
        hidden = sum(mean_compute.get(operations[(index - distance) % count].name, 0.0)
                     for distance in range(1, prefetch_distance + 1))
        result[name] = max(0.0, reload_seconds - hidden)
    return result


def _run_torch_vm(root, operations, hidden, passes, reference, warm_budget,
                  hot_budget, pins, reload_costs):
    runner = TransformerBlockRunner(hidden, torch.device("mps"))
    runner.hot_cache.configure(hot_budget)
    backend = TorchMPSBackend(runner)
    events, stats = EventLog(), _new_stats()
    streamer = PackedTensorStreamer(root, warm_budget, events, stats,
                                    cold_store=FileColdStore(root),
                                    warm_policy="cyclic", pinned_names=pins,
                                    reload_costs=reload_costs)
    latencies, wait_by_pass, warm_placement_by_pass = [], [], []
    copy_seconds = sync_seconds = 0.0
    for pass_index in range(passes):
        began_pass = time.perf_counter()
        runner.reset()
        wait_total = warm_placement = 0.0
        for operation in operations:
            hot = runner.hot_cache.get_many(operation.parameters)
            warm_before = set(streamer.warm.items)
            delivery_start = time.perf_counter()
            payload = streamer.read_operation(operation, pass_index,
                                             skip_parameters=hot)
            _, _, cpu_weights = streamer.decode_operation(payload)
            delivery_end = time.perf_counter()
            wait_total += delivery_end - delivery_start
            mps_weights = dict(hot)
            for name, tensor in cpu_weights.items():
                moved, elapsed = backend.materialize_parameter(name, tensor)
                stats["materialize_seconds"] += elapsed
                copy_seconds += backend.last_materialization["copy_seconds"]
                sync_seconds += backend.last_materialization["synchronize_seconds"]
                wait_total += elapsed
                if name in warm_before:
                    warm_placement += elapsed
                mps_weights[name] = moved
                for evicted in runner.hot_cache.put(name, moved):
                    events.add("residency_transition", operation.name,
                               time.perf_counter(), time.perf_counter(), tensor=evicted,
                               pass_index=pass_index, transition="HOT_MPS->evicted")
                events.add("mps_materialization", operation.name,
                           time.perf_counter() - elapsed, time.perf_counter(),
                           tensor=name, pass_index=pass_index,
                           tensor_bytes=tensor.numel() * tensor.element_size(),
                           method="torch_cpu_to_mps")
            backend.execute_operation(operation, mps_weights, pass_index, events, stats)
        output = runner.output()
        torch.testing.assert_close(output, reference, rtol=1e-3, atol=1e-3)
        latencies.append(time.perf_counter() - began_pass)
        wait_by_pass.append(wait_total)
        warm_placement_by_pass.append(warm_placement)
    memory = backend.memory_stats()
    result = {
        "mode": "torch_mps_modelvm", "warm_budget_bytes": warm_budget,
        "hot_budget_bytes": hot_budget, "warm_peak_bytes": streamer.warm.peak,
        "hot_mps_peak_bytes": runner.hot_cache.peak,
        "warm_hits": streamer.warm.hits,
        "warm_hit_rate": streamer.warm.hits / max(1, streamer.warm.accesses),
        "hot_hits": runner.hot_cache.hits,
        "local_compressed_bytes": stats["cold_bytes"],
        "decompressed_bytes": stats["decompressed_bytes"],
        "decompressions": stats["decompressions"],
        "decompression_seconds": stats["decompression_seconds"],
        "compute_seconds": stats["compute_seconds"],
        "materialization_seconds": stats["materialize_seconds"],
        "mps_copy_seconds": copy_seconds,
        "mps_materialization_sync_seconds": sync_seconds,
        "mps_operation_sync_seconds": max(0.0, backend.synchronize_seconds - sync_seconds),
        "warm_to_compute_overhead_ms": sum(warm_placement_by_pass) * 1000,
        "warm_to_compute_overhead_ms_per_pass": statistics.mean(
            warm_placement_by_pass[1:] or warm_placement_by_pass) * 1000,
        "parameter_wait_fraction": sum(wait_by_pass) / max(sum(latencies), 1e-12),
        "pass_parameter_wait_fractions": [w / max(t, 1e-12)
                                           for w, t in zip(wait_by_pass, latencies)],
        "first_ms": latencies[0] * 1000,
        "steady_ms": statistics.mean(latencies[1:] or latencies) * 1000,
        "pass_latencies_ms": [t * 1000 for t in latencies],
        "mps_memory": memory,
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "same_output_as_reference": True,
    }
    return result, events


def _run_mlx_vm(root, operations, hidden, input_tensor, passes, torch_reference,
                warm_budget, hot_budget, pins, policy="lru", reload_costs=None):
    from .backends import MLXBackend
    import mlx.core as mx

    backend = MLXBackend(hidden, input_tensor, seq_len=input_tensor.shape[1])
    residency = MLXResidency(warm_budget, hot_budget, pins, policy, reload_costs)
    # The MLX warm tier itself contains unified arrays; the generic streamer keeps
    # no duplicate CPU decompressed cache for this path.
    events, stats = EventLog(), _new_stats()
    streamer = PackedTensorStreamer(root, 0, events, stats,
                                    cold_store=FileColdStore(root))
    latencies, wait_by_pass, warm_ready_by_pass = [], [], []
    array_build_seconds = evaluation_seconds = materialize_sync_seconds = 0.0
    pass_metrics = []
    for pass_index in range(passes):
        began_pass = time.perf_counter()
        backend.reset()
        before = {"decompressions": stats["decompressions"],
                  "decompressed_bytes": stats["decompressed_bytes"],
                  "cold_bytes": stats["cold_bytes"],
                  "storage_seconds": stats["storage_seconds"],
                  "decompression_seconds": stats["decompression_seconds"],
                  "reconstruction_seconds": stats["tensor_reconstruction_seconds"],
                  "compute_seconds": stats["compute_seconds"],
                  "warm_hits": residency.sources["WARM_HIT"],
                  "hot_hits": residency.sources["HOT_HIT"],
                  "misses": residency.sources["LOCAL_MISS"],
                  "warm_evictions": residency.warm.evictions}
        wait_total = warm_ready = 0.0
        for operation in operations:
            params, missing = {}, []
            warm_start = time.perf_counter()
            for name in operation.parameters:
                value = residency.get(name)
                if value is None:
                    missing.append(name)
                else:
                    params[name] = value
            warm_ready += time.perf_counter() - warm_start
            wait_total += time.perf_counter() - warm_start
            delivery_start = time.perf_counter()
            if missing:
                partial = type(operation)(operation.name, tuple(missing))
                payload = streamer.read_operation(partial, pass_index)
                _, _, cpu_weights = streamer.decode_operation(payload)
                for name, tensor in cpu_weights.items():
                    array, elapsed = backend.materialize_parameter(name, tensor)
                    stats["materialize_seconds"] += elapsed
                    material = backend.last_materialization
                    array_build_seconds += material["array_build_seconds"]
                    evaluation_seconds += material["evaluation_seconds"]
                    materialize_sync_seconds += material["synchronize_seconds"]
                    wait_total += elapsed
                    params[name] = array
                    residency.insert(name, array, tensor.numel() * tensor.element_size())
                    events.add("mps_materialization", operation.name,
                               time.perf_counter() - elapsed, time.perf_counter(),
                               tensor=name, pass_index=pass_index,
                               tensor_bytes=tensor.numel() * tensor.element_size(),
                               method="torch_host_bytes_to_mlx_array")
            delivery_end = time.perf_counter()
            wait_total += delivery_end - delivery_start
            backend.execute_operation(operation, params, pass_index, events, stats)
        output = torch.from_numpy(backend.output().copy())
        torch.testing.assert_close(output, torch_reference, rtol=2e-2, atol=2e-2)
        latencies.append(time.perf_counter() - began_pass)
        wait_by_pass.append(wait_total)
        warm_ready_by_pass.append(warm_ready)
        pass_metrics.append({
            "pass": pass_index + 1,
            "latency_ms": latencies[-1] * 1000,
            "decompressions": stats["decompressions"] - before["decompressions"],
            "decompressed_bytes": stats["decompressed_bytes"] - before["decompressed_bytes"],
            "compressed_read_bytes": stats["cold_bytes"] - before["cold_bytes"],
            "read_wait_ms": (stats["storage_seconds"] - before["storage_seconds"]) * 1000,
            "decompression_wait_ms": (stats["decompression_seconds"] -
                                      before["decompression_seconds"]) * 1000,
            "reconstruction_ms": (stats["tensor_reconstruction_seconds"] -
                                  before["reconstruction_seconds"]) * 1000,
            "compute_ms": (stats["compute_seconds"] - before["compute_seconds"]) * 1000,
            "warm_hits": residency.sources["WARM_HIT"] - before["warm_hits"],
            "hot_hits": residency.sources["HOT_HIT"] - before["hot_hits"],
            "misses": residency.sources["LOCAL_MISS"] - before["misses"],
            "warm_evictions": residency.warm.evictions - before["warm_evictions"],
            "exposed_reload_ms": wait_total * 1000,
        })
    backend.synchronize()
    result = {
        "mode": "mlx_modelvm", "warm_budget_bytes": warm_budget,
        "residency_policy": policy,
        "hot_budget_bytes": hot_budget,
        "warm_peak_bytes": residency.warm.peak,
        "warm_used_bytes": residency.warm.used,
        "warm_evictions": residency.warm.evictions,
        "hot_peak_bytes": residency.hot.peak,
        "warm_hits": residency.sources["WARM_HIT"],
        "hot_hits": residency.sources["HOT_HIT"],
        "source_accesses": dict(residency.sources),
        "local_compressed_bytes": stats["cold_bytes"],
        "decompressed_bytes": stats["decompressed_bytes"],
        "decompressions": stats["decompressions"],
        "decompression_seconds": stats["decompression_seconds"],
        "storage_seconds": stats["storage_seconds"],
        "tensor_reconstruction_seconds": stats["tensor_reconstruction_seconds"],
        "compute_seconds": stats["compute_seconds"],
        "materialization_seconds": stats["materialize_seconds"],
        "mlx_array_build_seconds": array_build_seconds,
        "mlx_evaluation_seconds": evaluation_seconds,
        "mlx_materialization_sync_seconds": materialize_sync_seconds,
        "mlx_operation_sync_seconds": max(0.0, backend.synchronize_seconds -
                                          materialize_sync_seconds),
        "warm_to_compute_overhead_ms": sum(warm_ready_by_pass) * 1000,
        "warm_to_compute_overhead_ms_per_pass": statistics.mean(
            warm_ready_by_pass[1:] or warm_ready_by_pass) * 1000,
        "parameter_wait_fraction": sum(wait_by_pass) / max(sum(latencies), 1e-12),
        "pass_parameter_wait_fractions": [w / max(t, 1e-12)
                                           for w, t in zip(wait_by_pass, latencies)],
        "first_ms": latencies[0] * 1000,
        "steady_ms": statistics.mean(latencies[1:] or latencies) * 1000,
        "pass_latencies_ms": [t * 1000 for t in latencies],
        "pass_metrics": pass_metrics,
        "mlx_memory": backend.memory_stats(),
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "same_output_as_reference": True,
        "cpu_decompressed_warm_copy_bytes": 0,
        "mlx_unified_warm_bytes": residency.warm.peak,
        "warm_promotion_is_logical": True,
    }
    return result, events


def _run_mlx_pipeline(root, operations, hidden, input_tensor, passes,
                      torch_reference, warm_budget, hot_budget, pins,
                      reload_costs, distance, array_prefetch=False):
    """Overlap local file reads and lossless reconstruction with MLX compute."""
    from .backends import MLXBackend
    import mlx.core as mx

    backend = MLXBackend(hidden, input_tensor, seq_len=input_tensor.shape[1])
    residency = MLXResidency(warm_budget, hot_budget, pins,
                             policy="lru", reload_costs=reload_costs)
    events, stats = EventLog(), _new_stats()
    # Only the producer thread touches this streamer; the executor consumes its
    # immutable reconstructed CPU tensors and separately manages MLX residency.
    streamer = PackedTensorStreamer(root, 0, events, stats,
                                    cold_store=FileColdStore(root))
    total_operations = passes * len(operations)
    trace = [(operations[i % len(operations)], i // len(operations))
             for i in range(total_operations)]
    pending = {}
    pass_lats, pass_wait = [], []
    prefetched_bytes = used_bytes = 0
    read_wait_seconds = decode_wait_seconds = reconstruction_seconds = 0.0
    materialize_seconds = warm_ready_seconds = scheduler_seconds = 0.0
    array_prefetch_seconds = 0.0
    compute_seconds = 0.0
    scheduler_acc = [0.0]
    parameter_residency_peak = 0
    parameter_sizes = {name: spec["original_size"]
                       for name, spec in streamer.specs.items()}

    def prepare(global_index):
        operation, pass_index = trace[global_index]
        request_names = tuple(name for name in operation.parameters
                              if name not in pins or name not in residency.warm.items)
        if not request_names:
            return {"weights": {}, "prepared_bytes": 0, "compressed_bytes": 0,
                    "read_seconds": 0.0, "decode_seconds": 0.0,
                    "reconstruction_seconds": 0.0, "array_ready_seconds": 0.0,
                    "weight_bytes": {}, "chunks": 0}
        partial = type(operation)(operation.name, request_names)
        before = {key: stats[key] for key in (
            "cold_bytes", "storage_seconds", "decompression_seconds",
            "tensor_reconstruction_seconds", "decompressions", "decompressed_bytes")}
        payload = streamer.read_operation(partial, pass_index)
        _, _, weights = streamer.decode_operation(payload)
        weight_bytes = {name: tensor.numel() * tensor.element_size()
                        for name, tensor in weights.items()}
        array_ready_seconds = 0.0
        if array_prefetch and weights:
            array_started = time.perf_counter()
            arrays = {name: mx.array(np.ascontiguousarray(tensor.numpy()))
                      for name, tensor in weights.items()}
            mx.eval(*arrays.values())
            mx.synchronize()
            array_ended = time.perf_counter()
            array_ready_seconds = array_ended - array_started
            for name, size in weight_bytes.items():
                events.add("mlx_array_ready", operation.name, array_started,
                           array_ended, tensor=name, pass_index=pass_index,
                           tensor_bytes=size, prepared_on_worker=True)
            weights = arrays
        delta = {key: stats[key] - before[key] for key in before}
        return {"weights": weights,
                "prepared_bytes": sum(weight_bytes.values()),
                "weight_bytes": weight_bytes,
                "compressed_bytes": delta["cold_bytes"],
                "read_seconds": delta["storage_seconds"],
                "decode_seconds": delta["decompression_seconds"],
                "reconstruction_seconds": delta["tensor_reconstruction_seconds"],
                "array_ready_seconds": array_ready_seconds,
                "chunks": delta["decompressions"]}

    def submit(executor, index):
        if index < total_operations and index not in pending:
            began = time.perf_counter()
            pending[index] = executor.submit(prepare, index)
            scheduler_acc[0] += time.perf_counter() - began
            events.add("scheduler_submit", trace[index][0].name, began,
                       time.perf_counter(), pass_index=trace[index][1],
                       target_index=index)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-prefetch") as executor:
        submit(executor, 0)
        for index, (operation, pass_index) in enumerate(trace):
            if index % len(operations) == 0:
                pass_started = time.perf_counter()
                backend.reset()
                current_wait = 0.0
            available, missing = {}, []
            warm_started = time.perf_counter()
            for name in operation.parameters:
                value = residency.get(name)
                if value is None:
                    missing.append(name)
                else:
                    available[name] = value
            warm_ready_seconds += time.perf_counter() - warm_started

            # Queue the configured lookahead before current MPS/Metal work.
            for future_index in range(index + 1, min(total_operations, index + distance + 1)):
                submit(executor, future_index)
            wait_started = time.perf_counter()
            prepared = pending.pop(index).result()
            request_wait = time.perf_counter() - wait_started
            current_wait += request_wait
            read_wait_seconds += prepared["read_seconds"]
            decode_wait_seconds += prepared["decode_seconds"]
            reconstruction_seconds += prepared["reconstruction_seconds"]
            array_prefetch_seconds += prepared["array_ready_seconds"]
            prefetched_bytes += prepared["prepared_bytes"]

            params = dict(available)
            for name, tensor in prepared["weights"].items():
                if name in params:
                    continue
                size = prepared["weight_bytes"][name]
                used_bytes += size
                started = time.perf_counter()
                if array_prefetch:
                    array, elapsed = tensor, 0.0
                else:
                    array, elapsed = backend.materialize_parameter(name, tensor)
                    materialize_seconds += elapsed
                    current_wait += elapsed
                params[name] = array
                if name in pins:
                    residency.warm.put(name, array, size)
                residency.hot.put(name, array, size)
                if not array_prefetch:
                    events.add("mlx_array_ready", operation.name, started,
                               time.perf_counter(), tensor=name, pass_index=pass_index,
                               tensor_bytes=size)
            # A requested array may be hot from a prior operation. It is then a
            # prefetched-but-unused tensor and does not count as useful delivery.
            for name in missing:
                if name not in params:
                    raise RuntimeError(f"prefetch failed to prepare required tensor {name}")
            active_names = set(residency.warm.items) | set(residency.hot.items) | set(params)
            parameter_residency_peak = max(
                parameter_residency_peak,
                sum(parameter_sizes[name] for name in active_names))
            compute_started = time.perf_counter()
            backend.execute_operation(operation, params, pass_index, events, stats)
            compute_seconds += time.perf_counter() - compute_started
            if (index + 1) % len(operations) == 0:
                pass_lats.append(time.perf_counter() - pass_started)
                pass_wait.append(current_wait)
            # Distance zero is a serial load; positive distances launch future
            # preparation while the current operation is executing.
            if distance == 0:
                submit(executor, index + 1)
            else:
                submit(executor, index + distance + 1)

    output = torch.from_numpy(backend.output().copy())
    torch.testing.assert_close(output, torch_reference, rtol=2e-2, atol=2e-2)
    steady_passes = pass_lats[1:] or pass_lats
    steady_waits = pass_wait[1:] or pass_wait
    scheduler_seconds = scheduler_acc[0]
    compute_intervals = [(event["start_seconds"], event["end_seconds"])
                         for event in events.events if event["stage"] == "transformer_compute"]
    preparation_intervals = [(event["start_seconds"], event["end_seconds"])
                             for event in events.events
                             if event["stage"] in {"storage_read", "decompression",
                                                   "tensor_reconstruction",
                                                   "mlx_array_ready"}]
    overlapped = 0.0
    for start, end in preparation_intervals:
        overlapped += sum(max(0.0, min(end, comp_end) - max(start, comp_start))
                          for comp_start, comp_end in compute_intervals)
    result = {
        "residency_policy": "stable_pins_with_transient_hot",
        "warm_budget_bytes": warm_budget,
        "hot_budget_bytes": hot_budget,
        "warm_peak_bytes": residency.warm.peak,
        "warm_used_bytes": residency.warm.used,
        "hot_peak_bytes": residency.hot.peak,
        "unique_parameter_residency_peak_bytes": parameter_residency_peak,
        "warm_evictions": residency.warm.evictions,
        "first_ms": pass_lats[0] * 1000,
        "steady_ms": statistics.mean(steady_passes) * 1000,
        "pass_latencies_ms": [value * 1000 for value in pass_lats],
        "exposed_reload_ms_per_steady_pass": statistics.mean(steady_waits) * 1000,
        "read_wait_seconds": read_wait_seconds,
        "decompression_wait_seconds": decode_wait_seconds,
        "tensor_reconstruction_seconds": reconstruction_seconds,
        "mlx_materialization_seconds": materialize_seconds,
        "mlx_array_prefetch_seconds": array_prefetch_seconds,
        "warm_lookup_seconds": warm_ready_seconds,
        "scheduler_overhead_seconds": scheduler_seconds,
        "compute_seconds": compute_seconds,
        "preparation_compute_overlap_seconds": overlapped,
        "prefetched_bytes": prefetched_bytes,
        "used_prefetched_bytes": used_bytes,
        "prefetch_byte_efficiency": used_bytes / max(1, prefetched_bytes),
        "prefetch_precision": used_bytes / max(1, prefetched_bytes),
        "remote_bytes": 0,
        "local_compressed_bytes": stats["cold_bytes"],
        "decompressed_bytes": stats["decompressed_bytes"],
        "decompressions": stats["decompressions"],
        "source_accesses": dict(residency.sources),
        "mlx_memory": backend.memory_stats(),
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "same_output_as_reference": True,
        "pipeline_distance_operations": distance,
        "pipeline_uses_single_cpu_prefetch_worker": True,
        "pipeline_prepares_mlx_arrays_on_worker": array_prefetch,
    }
    return result, events


def _run_mlx_airllm(root, operations, hidden, input_tensor, passes, torch_reference):
    """Low-residency baseline holding one complete block's arrays at a time."""
    from .backends import MLXBackend
    from .format import PackedModel

    packed = PackedModel(root)
    backend = MLXBackend(hidden, input_tensor, seq_len=input_tensor.shape[1])
    by_block = {}
    for name in packed.tensor_names():
        block = name.split(".", 1)[0]
        by_block.setdefault(block, []).append(name)
    ops_by_block = {}
    for operation in operations:
        block = operation.parameters[0].split(".", 1)[0]
        ops_by_block.setdefault(block, []).append(operation)
    events, stats = EventLog(), _new_stats()
    largest_block_bytes = max(sum(packed.manifest["tensors"][name]["original_size"]
                                  for name in names) for names in by_block.values())
    streamer = PackedTensorStreamer(root, 0, events, stats,
                                    hot_bytes=largest_block_bytes,
                                    cold_store=FileColdStore(root))
    latencies, read_decode_seconds, materialize_seconds = [], 0.0, 0.0
    active_peak = 0
    for pass_index in range(passes):
        backend.reset()
        began_pass = time.perf_counter()
        for block, names in by_block.items():
            arrays, cpu = {}, {}
            started = time.perf_counter()
            for operation in ops_by_block[block]:
                payload = streamer.read_operation(operation, pass_index)
                _, _, tensors = streamer.decode_operation(payload)
                cpu.update(tensors)
            read_decode_seconds += time.perf_counter() - started
            for name, tensor in cpu.items():
                value, elapsed = backend.materialize_parameter(name, tensor)
                arrays[name] = value
                materialize_seconds += elapsed
            block_bytes = sum(t.numel() * t.element_size() for t in cpu.values())
            active_peak = max(active_peak, block_bytes)
            for operation in ops_by_block[block]:
                backend.execute_operation(operation,
                                           {name: arrays[name] for name in operation.parameters},
                                           pass_index, EventLog(), _new_stats())
            del arrays, cpu
        output = torch.from_numpy(backend.output().copy())
        torch.testing.assert_close(output, torch_reference, rtol=2e-2, atol=2e-2)
        latencies.append(time.perf_counter() - began_pass)
    return {
        "mode": "mlx_airllm_style_one_block",
        "steady_ms": statistics.mean(latencies[1:] or latencies) * 1000,
        "first_ms": latencies[0] * 1000,
        "pass_latencies_ms": [value * 1000 for value in latencies],
        "active_block_parameter_peak_bytes": active_peak,
        "read_decompress_reconstruct_seconds": read_decode_seconds,
        "materialization_seconds": materialize_seconds,
        "compressed_bytes_per_pass": stats["cold_bytes"] / max(1, passes),
        "decompressed_bytes_per_pass": stats["decompressed_bytes"] / max(1, passes),
        "decompressions_per_pass": stats["decompressions"] / max(1, passes),
        "mlx_memory": backend.memory_stats(),
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "same_output_as_reference": True,
    }


def _run_mlx_resident(root, operations, hidden, input_tensor, passes, torch_reference):
    import mlx.core as mx

    packed = PackedModel(root)
    cpu = {name: packed.load_tensor(name) for name in packed.tensor_names()}
    backend = MLXBackend(hidden, input_tensor, seq_len=input_tensor.shape[1])
    arrays, source_hashes = {}, {}
    began = time.perf_counter()
    for name, tensor in cpu.items():
        source = _numpy_bytes(tensor)
        array, _ = backend.materialize_parameter(name, tensor)
        if np.ascontiguousarray(np.array(array)).tobytes() != source:
            raise ValueError(f"MLX changed source tensor bytes for {name}")
        arrays[name] = array
        source_hashes[name] = __import__("hashlib").sha256(source).hexdigest()
    load_seconds = time.perf_counter() - began
    del cpu
    latencies = []
    expected = None
    for pass_index in range(passes):
        backend.reset()
        started = time.perf_counter()
        for operation in operations:
            backend.execute_operation(operation,
                                       {name: arrays[name] for name in operation.parameters},
                                       pass_index, EventLog(), _new_stats())
        result = torch.from_numpy(backend.output().copy())
        torch.testing.assert_close(result, torch_reference, rtol=2e-2, atol=2e-2)
        expected = result
        latencies.append(time.perf_counter() - started)
    return {"mode": "mlx_resident", "load_seconds": load_seconds,
            "parameter_bytes": sum(packed.manifest["tensors"][n]["original_size"]
                                   for n in arrays),
            "steady_ms": statistics.mean(latencies[1:] or latencies) * 1000,
            "first_ms": latencies[0] * 1000,
            "pass_latencies_ms": [v * 1000 for v in latencies],
            "mlx_memory": backend.memory_stats(),
            "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "exact_source_tensor_bytes_verified": len(source_hashes),
            "same_output_as_reference": True}


def materialization_sweep(sizes_mb=(1, 4, 8, 16, 32, 64, 128), repeats=5):
    import mlx.core as mx
    mx.set_default_device(mx.gpu)
    rows = []
    for size_mb in sizes_mb:
        nbytes = int(size_mb * 1024**2)
        torch_times, mlx_times = [], []
        # Prime allocator/command-queue paths before recording the per-size samples.
        for _ in range(2):
            host = torch.empty(nbytes, dtype=torch.uint8)
            dest = host.to("mps")
            torch.mps.synchronize()
            np_host = np.empty(nbytes, dtype=np.uint8)
            arr = mx.array(np_host)
            mx.eval(arr); mx.synchronize()
            del dest, host, arr, np_host
        for _ in range(repeats):
            host = torch.empty(nbytes, dtype=torch.uint8)
            started = time.perf_counter()
            dest = host.to("mps")
            torch.mps.synchronize()
            torch_times.append(time.perf_counter() - started)
            del dest, host
            np_host = np.empty(nbytes, dtype=np.uint8)
            started = time.perf_counter()
            arr = mx.array(np_host)
            mx.eval(arr); mx.synchronize()
            mlx_times.append(time.perf_counter() - started)
            del arr, np_host
        gc.collect()
        rows.append({"size_mb": size_mb,
                     "torch_ms": statistics.median(torch_times) * 1000,
                     "mlx_ms": statistics.median(mlx_times) * 1000,
                     "summary": "median after two warm-up placements",
                     "torch_samples_ms": [t * 1000 for t in torch_times],
                     "mlx_samples_ms": [t * 1000 for t in mlx_times]})
    x = np.array([r["size_mb"] * 1024**2 for r in rows], dtype=np.float64)
    for key in ("torch_ms", "mlx_ms"):
        y = np.array([r[key] / 1000 for r in rows])
        slope, intercept = np.polyfit(x, y, 1)
        for row in rows:
            row.setdefault("fit", {})[key] = {
                "fixed_overhead_ms": intercept * 1000,
                "effective_GBps": 1 / slope / 1e9 if slope > 0 else None,
            }
    return rows


def benchmark_backends(*, hidden=512, blocks=4, passes=20, chunk_kb=1024,
                       warm_fractions=(.25, .5, 1.0), hot_mb=8,
                       output_dir=Path("results/backend_compare")):
    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable")
    try:
        import mlx.core as mx  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Install MLX with `pip install mlx` on Apple Silicon") from exc
    output_dir.mkdir(parents=True, exist_ok=True)
    state, operations, model_bytes = _stack(hidden, blocks, chunk_kb * 1024)
    with tempfile.TemporaryDirectory(prefix="modelvm-backend-") as temp:
        root = Path(temp) / "stack.mvm"
        pack_state_dict(state, root, chunk_size_bytes=chunk_kb * 1024,
                        compression_level=1)
        del state
        packed = PackedModel(root)
        compressed_bytes = sum(chunk["compressed_size"] for chunk in packed.manifest["chunks"])
        sizes = {name: spec["original_size"]
                 for name, spec in packed.manifest["tensors"].items()}
        # Resident Torch output is the correctness reference, with warmup excluded.
        runner = TransformerBlockRunner(hidden, torch.device("mps"))
        cpu = {name: packed.load_tensor(name) for name in packed.tensor_names()}
        torch_weights = {name: value.to("mps") for name, value in cpu.items()}
        del cpu
        torch.mps.synchronize()
        runner.hot_cache.configure(0)
        for _ in range(2):
            runner.reset()
            for op in operations:
                runner.execute(op, {}, EventLog(), -1, _new_stats(),
                               preloaded_mps={n: torch_weights[n] for n in op.parameters})
        resident_lats, reference = [], None
        for index in range(passes):
            runner.reset(); began = time.perf_counter()
            for op in operations:
                runner.execute(op, {}, EventLog(), index, _new_stats(),
                               preloaded_mps={n: torch_weights[n] for n in op.parameters})
            output = runner.output()
            resident_lats.append(time.perf_counter() - began)
            if reference is None:
                reference = output
            else:
                torch.testing.assert_close(output, reference, rtol=1e-3, atol=1e-3)
        input_cpu = runner.input_cpu.clone()
        resident_torch = {"mode": "torch_mps_resident",
                          "steady_ms": statistics.mean(resident_lats[1:]) * 1000,
                          "first_ms": resident_lats[0] * 1000,
                          "pass_latencies_ms": [x * 1000 for x in resident_lats],
                          "mps_current_bytes": torch.mps.current_allocated_memory(),
                          "mps_driver_bytes": torch.mps.driver_allocated_memory(),
                          "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          "same_output_as_reference": True}
        del runner, torch_weights
        torch.mps.empty_cache()

        mlx_resident = _run_mlx_resident(root, operations, hidden, input_cpu,
                                         passes, reference)
        mlx_airllm = _run_mlx_airllm(root, operations, hidden, input_cpu,
                                     passes, reference)
        results = {"torch_resident": resident_torch, "mlx_resident": mlx_resident,
                   "mlx_airllm_style": mlx_airllm,
                   "warm_fraction_rows": [], "memory_bytes": {
                       "model_parameters": model_bytes,
                       "compressed_cold": compressed_bytes,
                       "warm_budget_fractions": list(warm_fractions),
                       "hot_budget": hot_mb * 1024**2,
                   }}
        reload_costs = {name: float(size) for name, size in sizes.items()}
        # Use a short uncached MLX traversal to estimate per-tensor reload costs
        # from real local-read, decompression, reconstruction, and array-ready events.
        probe_passes = min(3, max(2, passes))
        _, probe_events = _run_mlx_vm(root, operations, hidden, input_cpu,
                                      probe_passes, reference, 0, 0, set(),
                                      policy="lru")
        reload_costs = _estimate_mlx_reload_costs(
            probe_events.events, packed.manifest, probe_passes)
        reuse_frequency = {name: sum(name in op.parameters for op in operations)
                           for name in sizes}
        policy_names = ["lru", "cost_aware", "pin_first", "pin_last", "pin_even",
                        "pin_highest_reload_cost", "cyclic_residency",
                        "reload_cost_residency"]
        policy_sweep = {}
        best_policy_by_fraction = {}
        for fraction in (.25, .5):
            warm_budget = int(model_bytes * fraction)
            rows = []
            for policy in policy_names:
                pins = _select_mlx_pins(policy, list(sizes), sizes, warm_budget,
                                        reload_costs, reuse_frequency)
                row, _ = _run_mlx_vm(root, operations, hidden, input_cpu, passes,
                                     reference, warm_budget, hot_mb * 1024**2,
                                     pins, policy=policy, reload_costs=reload_costs)
                row["warm_fraction"] = fraction
                row["stable_pinned_bytes"] = sum(sizes[name] for name in pins)
                row["steady_slowdown_vs_resident"] = (
                    row["steady_ms"] / mlx_resident["steady_ms"])
                rows.append(row)
            best = min(rows, key=lambda row: row["steady_ms"])
            stable_rows = [row for row in rows if row["residency_policy"] not in
                           {"lru", "cost_aware"}]
            best_stable = min(stable_rows, key=lambda row: row["steady_ms"])
            best_policy_by_fraction[fraction] = best_stable["residency_policy"]
            policy_sweep[str(fraction)] = {
                "rows": rows,
                "best_policy": best["residency_policy"],
                "best_steady_ms": best["steady_ms"],
                "best_stable_policy": best_stable["residency_policy"],
                "best_stable_steady_ms": best_stable["steady_ms"],
            }
        results["mlx_policy_sweep"] = {
            "measured_reload_costs_seconds": reload_costs,
            "reuse_frequency_per_pass": reuse_frequency,
            "probe_passes": probe_passes,
            "budgets": policy_sweep,
        }

        curve_rows = []
        requested_fractions = (0, .1, .2, .25, .3, .4, .5, .6, .75, 1)
        policy_by_fraction = {"0.0": "lru", "0.1": "reload_cost_residency",
                              "0.2": "reload_cost_residency", "0.3": "reload_cost_residency",
                              "0.4": "reload_cost_residency", "0.6": "reload_cost_residency",
                              "0.75": "reload_cost_residency", "1.0": "reload_cost_residency"}
        for fraction in requested_fractions:
            warm_budget = int(model_bytes * fraction)
            if fraction == 1:
                row = dict(mlx_resident)
                row.update({"residency_policy": "fully_resident", "warm_budget_bytes": warm_budget,
                            "warm_peak_bytes": model_bytes, "warm_used_bytes": model_bytes,
                            "decompressed_bytes_per_steady_pass": 0,
                            "decompressions_per_steady_pass": 0,
                            "exposed_reload_ms_per_steady_pass": 0.0,
                            "warm_hit_rate": 1.0,
                            "steady_slowdown_vs_resident": 1.0})
            elif fraction in best_policy_by_fraction:
                row = next(item for item in policy_sweep[str(fraction)]["rows"]
                           if item["residency_policy"] == best_policy_by_fraction[fraction])
            else:
                policy = policy_by_fraction[str(float(fraction))]
                pins = _select_mlx_pins(policy, list(sizes), sizes, warm_budget,
                                        reload_costs, reuse_frequency)
                row, _ = _run_mlx_vm(root, operations, hidden, input_cpu, passes,
                                     reference, warm_budget, hot_mb * 1024**2,
                                     pins, policy=policy, reload_costs=reload_costs)
                row["stable_pinned_bytes"] = sum(sizes[name] for name in pins)
                row["steady_slowdown_vs_resident"] = row["steady_ms"] / mlx_resident["steady_ms"]
            steady_records = row.get("pass_metrics", [])[1:]
            row["decompressed_bytes_per_steady_pass"] = statistics.mean(
                [record["decompressed_bytes"] for record in steady_records]) if steady_records else 0
            row["decompressions_per_steady_pass"] = statistics.mean(
                [record["decompressions"] for record in steady_records]) if steady_records else 0
            row["exposed_reload_ms_per_steady_pass"] = statistics.mean(
                [record["exposed_reload_ms"] for record in steady_records]) if steady_records else 0
            accesses = sum(row.get("source_accesses", {}).values())
            hits = row.get("source_accesses", {}).get("HOT_HIT", 0) + row.get(
                "source_accesses", {}).get("WARM_HIT", 0)
            row["warm_hit_rate"] = hits / max(1, accesses)
            curve_rows.append({"fraction": fraction, "policy": row.get("residency_policy"),
                               "steady_ms": row["steady_ms"],
                               "slowdown": row["steady_slowdown_vs_resident"],
                               "warm_bytes": row.get("warm_peak_bytes", 0),
                               "decompressed_bytes_per_pass": row["decompressed_bytes_per_steady_pass"],
                               "decompressions_per_pass": row["decompressions_per_steady_pass"],
                               "exposed_reload_ms": row["exposed_reload_ms_per_steady_pass"],
                               "warm_hit_rate": row["warm_hit_rate"],
                               "full_metrics": row})
        results["mlx_warm_fraction_curve"] = curve_rows
        pipeline_sweep = {}
        for fraction in (.25, .5):
            policy = best_policy_by_fraction[fraction]
            warm_budget = int(model_bytes * fraction)
            pins = _select_mlx_pins(policy, list(sizes), sizes, warm_budget,
                                    reload_costs, reuse_frequency)
            rows = []
            for distance in (0, 1, 2, 3, 4, 6, 8):
                row, _ = _run_mlx_pipeline(
                    root, operations, hidden, input_cpu, passes, reference,
                    warm_budget, hot_mb * 1024**2, pins, reload_costs, distance)
                row["warm_fraction"] = fraction
                row["warm_policy"] = policy
                row["steady_slowdown_vs_resident"] = row["steady_ms"] / mlx_resident["steady_ms"]
                delivery = (row["read_wait_seconds"] + row["decompression_wait_seconds"] +
                            row["tensor_reconstruction_seconds"])
                row["delivery_overlap_fraction"] = (
                    row["preparation_compute_overlap_seconds"] / max(delivery, 1e-12))
                row["prefetched_but_unused_bytes"] = max(
                    0, row["prefetched_bytes"] - row["used_prefetched_bytes"])
                rows.append(row)
            best = min(rows, key=lambda row: row["steady_ms"])
            pipeline_sweep[str(fraction)] = {
                "warm_policy": policy,
                "rows": rows,
                "best_distance": best["pipeline_distance_operations"],
                "best_steady_ms": best["steady_ms"],
            }
        results["mlx_pipeline_sweep"] = pipeline_sweep

        pipelined_curve = []
        for fraction in (0, .1, .2, .25, .3, .4, .5, .6, .75, 1):
            warm_budget = int(model_bytes * fraction)
            policy = "reload_cost_residency"
            pins = _select_mlx_pins(policy, list(sizes), sizes, warm_budget,
                                    reload_costs, reuse_frequency)
            if fraction == 1:
                row = {"steady_ms": mlx_resident["steady_ms"],
                       "warm_peak_bytes": model_bytes,
                       "decompressions": 0,
                       "decompressed_bytes": 0,
                       "exposed_reload_ms_per_steady_pass": 0,
                       "source_accesses": {"HOT_HIT": 0, "WARM_HIT": 1, "LOCAL_MISS": 0},
                       "unique_parameter_residency_peak_bytes": model_bytes,
                       "pipeline_distance_operations": 0}
                policy = "fully_resident"
            elif fraction in (.25, .5):
                rows = pipeline_sweep[str(fraction)]["rows"]
                row = min(rows, key=lambda item: item["steady_ms"])
                policy = row["warm_policy"]
            else:
                row, _ = _run_mlx_pipeline(
                    root, operations, hidden, input_cpu, passes, reference,
                    warm_budget, hot_mb * 1024**2, pins, reload_costs, 6)
                row["pipeline_distance_operations"] = 6
            accesses = sum(row.get("source_accesses", {}).values())
            hits = row.get("source_accesses", {}).get("HOT_HIT", 0) + row.get(
                "source_accesses", {}).get("WARM_HIT", 0)
            pipelined_curve.append({
                "fraction": fraction,
                "policy": policy,
                "steady_ms": row["steady_ms"],
                "resident_slowdown": row["steady_ms"] / mlx_resident["steady_ms"],
                "warm_bytes": row["warm_peak_bytes"],
                "unique_parameter_residency_peak_bytes":
                    row.get("unique_parameter_residency_peak_bytes", model_bytes),
                "decompressions_per_pass": row["decompressions"] / max(1, passes),
                "decompressed_bytes_per_pass": row["decompressed_bytes"] / max(1, passes),
                "exposed_reload_ms": row["exposed_reload_ms_per_steady_pass"],
                "warm_hit_rate": hits / max(1, accesses),
                "pipeline_distance_operations": row.get("pipeline_distance_operations", 6),
            })
        results["mlx_pipelined_warm_fraction_curve"] = pipelined_curve
        results["mlx_slowdown_memory_thresholds"] = {
            str(target): next(({
                "warm_fraction": row["fraction"],
                "warm_bytes": row["warm_bytes"],
                "steady_ms": row["steady_ms"],
            } for row in pipelined_curve if row["resident_slowdown"] <= target), None)
            for target in (10, 5, 3, 2, 1.5)
        }

        frontier_rows = []
        warm_for_total = {8: 0, 12: 4, 16: 8, 24: 16, 32: 24}
        for total_mb, warm_mb in warm_for_total.items():
            warm_fraction = (warm_mb * 1024**2) / model_bytes
            warm_budget = warm_mb * 1024**2
            hot_budget = (total_mb - warm_mb) * 1024**2
            policy = "reload_cost_residency"
            pins = _select_mlx_pins(policy, list(sizes), sizes, warm_budget,
                                    reload_costs, reuse_frequency)
            if warm_mb == 8:
                row = min(pipeline_sweep["0.25"]["rows"],
                          key=lambda item: item["steady_ms"])
            elif warm_mb == 16:
                row = min(pipeline_sweep["0.5"]["rows"],
                          key=lambda item: item["steady_ms"])
            elif warm_mb == 24:
                row = next(item for item in pipelined_curve if item["fraction"] == .75)
                row = {**row,
                       "pipeline_distance_operations": row["pipeline_distance_operations"],
                       "decompressions": row["decompressions_per_pass"] * passes,
                       "unique_parameter_residency_peak_bytes": row[
                           "unique_parameter_residency_peak_bytes"]}
            else:
                row, _ = _run_mlx_pipeline(
                    root, operations, hidden, input_cpu, passes, reference,
                    warm_budget, hot_budget, pins, reload_costs, 6)
            frontier_rows.append({
                "total_parameter_budget_mb": total_mb,
                "warm_budget_mb": warm_mb,
                "hot_budget_mb": total_mb - warm_mb,
                "unique_parameter_residency_peak_mb":
                    row["unique_parameter_residency_peak_bytes"] / 1024**2,
                "steady_ms": row["steady_ms"],
                "passes_per_second": 1000 / row["steady_ms"],
                "slowdown_vs_resident": row["steady_ms"] / mlx_resident["steady_ms"],
                "distance_operations": row["pipeline_distance_operations"],
                "decompressions_per_pass": row["decompressions"] / passes,
                "measured_mode": "pipelined_modelvm",
            })
        frontier_rows.append({
            "total_parameter_budget_mb": model_bytes / 1024**2,
            "warm_budget_mb": model_bytes / 1024**2,
            "hot_budget_mb": 0,
            "unique_parameter_residency_peak_mb": model_bytes / 1024**2,
            "steady_ms": mlx_resident["steady_ms"],
            "passes_per_second": 1000 / mlx_resident["steady_ms"],
            "slowdown_vs_resident": 1.0,
            "distance_operations": 0,
            "decompressions_per_pass": 0,
            "measured_mode": "mlx_resident",
        })
        results["mlx_memory_performance_frontier"] = frontier_rows

        for fraction in (0.0, *warm_fractions):
            warm_budget = int(model_bytes * fraction)
            pins = _pinned_names("cyclic", list(sizes), sizes, warm_budget,
                                 reload_costs) if fraction < 1 else set(sizes)
            torch_row, _ = _run_torch_vm(root, operations, hidden, passes, reference,
                                         warm_budget, hot_mb * 1024**2,
                                         pins, reload_costs)
            torch_row["warm_fraction"] = fraction
            torch_row["steady_slowdown_vs_resident"] = (
                torch_row["steady_ms"] / resident_torch["steady_ms"])

            mlx_row, _ = _run_mlx_vm(root, operations, hidden, input_cpu, passes,
                                     reference, warm_budget, hot_mb * 1024**2, pins)
            mlx_row["warm_fraction"] = fraction
            mlx_row["steady_slowdown_vs_resident"] = (
                mlx_row["steady_ms"] / mlx_resident["steady_ms"])
            results["warm_fraction_rows"].append({
                "fraction": fraction, "torch": torch_row, "mlx": mlx_row,
            })

        results["materialization_sweep"] = materialization_sweep()
        path = output_dir / "backend_comparison.json"
        path.write_text(json.dumps(results, indent=2) + "\n")
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--passes", type=int, default=20)
    parser.add_argument("--chunk-kb", type=int, default=1024)
    parser.add_argument("--warm-fractions", type=float, nargs="+", default=[.25, .5, 1])
    parser.add_argument("--hot-mb", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("results/backend_compare"))
    args = parser.parse_args()
    result = benchmark_backends(hidden=args.hidden, blocks=args.blocks,
                                passes=args.passes, chunk_kb=args.chunk_kb,
                                warm_fractions=args.warm_fractions, hot_mb=args.hot_mb,
                                output_dir=args.output_dir)
    print(json.dumps({"torch_resident_ms": result["torch_resident"]["steady_ms"],
                      "mlx_resident_ms": result["mlx_resident"]["steady_ms"],
                      "output_dir": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
