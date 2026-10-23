"""Repeated multi-block transformer benchmark across ModelVM residency modes."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from .format import PackedModel, pack_state_dict
from .storage import CachedRemoteStore, FileColdStore, RemoteHTTPStore
from .hierarchy_benchmark import _serve
from .transformer_benchmark import (
    EventLog, PackedTensorStreamer, TransformerBlockRunner, _base_result,
    _new_stats, _operations, _overlap_summary, _run_pipeline, _run_serial,
    make_block_weights,
)


def _stack(hidden: int, blocks: int, chunk_bytes: int):
    state = {}
    ops = []
    local_ops = _operations()
    for block in range(blocks):
        prefix = f"block{block:03d}."
        weights = make_block_weights(hidden, seed=23 + block * 997)
        state.update({prefix + name: tensor for name, tensor in weights.items()})
        ops.extend(type(op)(op.name, tuple(prefix + key for key in op.parameters))
                   for op in local_ops)
    original_bytes = sum(t.numel() * t.element_size() for t in state.values())
    return state, ops, original_bytes


def _pinned_names(policy: str, names: list[str], sizes: dict[str, int], budget: int,
                  reload_costs: dict[str, float]):
    if policy == "lru" or policy == "cost_aware":
        return set()
    if policy == "pin_first":
        order = names
    elif policy == "pin_last":
        order = list(reversed(names))
    elif policy == "pin_even":
        count = max(1, min(len(names), round(len(names) * budget /
                                             max(1, sum(sizes.values())))))
        indices = [round(i * (len(names) - 1) / max(1, count - 1)) for i in range(count)]
        order = [names[i] for i in indices] + [n for n in names if n not in
                                               {names[i] for i in indices}]
    elif policy in {"pin_reload", "cyclic"}:
        order = sorted(names, key=lambda n: reload_costs.get(n, 0) / max(1, sizes[n]),
                       reverse=True)
    else:
        raise ValueError(f"Unknown residency policy {policy}")
    selected, used = [], 0
    for name in order:
        if used + sizes[name] <= budget:
            selected.append(name)
            used += sizes[name]
    return set(selected)


def _belady_tensor_oracle(operations, sizes, passes, budget):
    trace = [name for _ in range(passes) for op in operations for name in op.parameters]
    uses = {}
    for index, name in enumerate(trace):
        uses.setdefault(name, []).append(index)
    positions = {name: 0 for name in uses}
    resident, used = set(), 0
    hits = misses = 0
    for index, name in enumerate(trace):
        positions[name] += 1
        if name in resident:
            hits += 1
            continue
        misses += 1
        size = sizes[name]
        if size > budget:
            continue
        while used + size > budget:
            def next_use(item):
                pos = positions[item]
                return uses[item][pos] if pos < len(uses[item]) else float("inf")
            victim = max(resident, key=next_use)
            resident.remove(victim)
            used -= sizes[victim]
        resident.add(name)
        used += size
    return {"policy": "belady_next_use_oracle", "budget_bytes": budget,
            "accesses": len(trace), "hits": hits, "misses": misses,
            "hit_rate": hits / max(1, len(trace)),
            "decompressions_per_pass": misses / max(1, passes)}


def _prefetch_prediction(events, measured_rows):
    """Crude delivery/compute distance estimate from measured operation stages."""
    groups = {}
    for event in events:
        key = (event.get("pass_index"), event.get("operation"))
        row = groups.setdefault(key, {"prepare": 0.0, "compute": 0.0, "compute_count": 0})
        if event["stage"] in {"storage_read", "decompression", "tensor_reconstruction"}:
            row["prepare"] += event["duration_seconds"]
        elif event["stage"] == "transformer_compute":
            row["compute"] += event["duration_seconds"]
            row["compute_count"] += 1
    ratios, prep_values, compute_values = [], [], []
    for row in groups.values():
        count = row["compute_count"]
        if count:
            prep = row["prepare"] / count
            compute = row["compute"] / count
            prep_values.append(prep); compute_values.append(compute)
            if compute:
                ratios.append(prep / compute)
    prep = statistics.mean(prep_values) if prep_values else 0.0
    compute = statistics.mean(compute_values) if compute_values else 0.0
    predicted = max(0, int(__import__("math").ceil(prep / compute))) if compute else 0
    positive = [r for r in measured_rows if r["prefetch_distance_operations"] > 0]
    best = min(positive, key=lambda row: row["steady_ms"]) if positive else None
    empirical = None
    smallest_near_optimal = None
    if best:
        minimum = best["steady_ms"]
        empirical = best["prefetch_distance_operations"]
        smallest_near_optimal = min(r["prefetch_distance_operations"] for r in positive
                                    if r["steady_ms"] <= minimum * 1.01)
    return {"mean_prepare_ms_per_operation": prep * 1000,
            "mean_compute_ms_per_operation": compute * 1000,
            "mean_delivery_compute_ratio": statistics.mean(ratios) if ratios else None,
            "predicted_prefetch_distance_operations": predicted,
            "empirical_best_distance_operations": empirical,
            "smallest_distance_within_tolerance_operations": smallest_near_optimal,
            "empirical_latency_tolerance_fraction": .01,
            "prediction_relative_error_fraction": (
                abs(predicted - empirical) / max(1, empirical)
                if empirical is not None else None)}


def _reload_costs(events, manifest):
    cost = {}
    for event in events:
        name = event.get("tensor")
        if name and event["stage"] in {"tensor_reconstruction", "mps_materialization"}:
            cost[name] = cost.get(name, 0.0) + event["duration_seconds"]
    for name, spec in manifest["tensors"].items():
        cost[name] = cost.get(name, 0.0) + sum(
            part["length"] for part in spec["slices"]) / 1e9
    return cost


def _resident_reference(root, operations, hidden, device, passes):
    packed = PackedModel(root)
    cpu = {name: packed.load_tensor(name) for name in packed.tensor_names()}
    runner = TransformerBlockRunner(hidden, device)
    runner.hot_cache.configure(0)
    resident = {name: tensor.to(device) for name, tensor in cpu.items()}
    del cpu

    def one_pass(pass_index):
        log, stats = EventLog(), _new_stats()
        runner.reset()
        for op in operations:
            selected = {name: resident[name] for name in op.parameters}
            runner.execute(op, {}, log, pass_index, stats, preloaded_mps=selected)
        return runner.output(), log, stats

    # Exclude one-time MPS setup/allocator effects from the resident timing.
    for index in range(2):
        one_pass(-2 + index)
    latencies = []
    reference = None
    log_all, stats_all = EventLog(), _new_stats()
    for pass_index in range(passes):
        began = time.perf_counter()
        output, log, stats = one_pass(pass_index)
        latencies.append(time.perf_counter() - began)
        if reference is None:
            reference = output
        else:
            torch.testing.assert_close(output, reference, rtol=1e-3, atol=1e-3)
        log_all.events.extend(log.events)
        for key, value in stats.items():
            if isinstance(value, (int, float)):
                stats_all[key] = stats_all.get(key, 0) + value
    model_bytes = sum(t.numel() * t.element_size() for t in resident.values())
    return runner, resident, reference, latencies, log_all, stats_all, model_bytes


def _airllm_block_stream(root, operations, hidden, device, passes, reference):
    """Load one whole block to MPS, execute it, then release its weights."""
    packed = PackedModel(root)
    log, stats = EventLog(), _new_stats()
    streamer = PackedTensorStreamer(root, 0, log, stats, cold_store=FileColdStore(root))
    runner = TransformerBlockRunner(hidden, device)
    runner.hot_cache.configure(0)
    block_count = len(operations) // len(_operations())
    block_ops = [operations[i * 5:(i + 1) * 5] for i in range(block_count)]
    latencies = []
    mps_peak = 0
    driver_peak = 0
    for pass_index in range(passes):
        began = time.perf_counter()
        runner.reset()
        for group in block_ops:
            cpu_weights = {}
            for op in group:
                payload = streamer.read_operation(op, pass_index)
                _, _, weights = streamer.decode_operation(payload)
                cpu_weights.update(weights)
            mps_weights = {name: value.to(device) for name, value in cpu_weights.items()}
            if device.type == "mps":
                torch.mps.synchronize()
                mps_peak = max(mps_peak, torch.mps.current_allocated_memory())
                driver_peak = max(driver_peak, torch.mps.driver_allocated_memory())
            for op in group:
                selected = {name: mps_weights[name] for name in op.parameters}
                runner.execute(op, {}, log, pass_index, stats, preloaded_mps=selected)
            del mps_weights, cpu_weights
        output = runner.output()
        torch.testing.assert_close(output, reference, rtol=1e-3, atol=1e-3)
        latencies.append(time.perf_counter() - began)
    return {"mode": "airllm_one_block", "latencies": latencies,
            "steady_ms": statistics.mean(latencies[1:] or latencies) * 1000,
            "first_ms": latencies[0] * 1000,
            "cold_bytes_per_pass": stats["cold_bytes"] / passes,
            "decompressions_per_pass": stats["decompressions"] / passes,
            "peak_warm_bytes": streamer.warm.peak,
            "peak_block_parameter_bytes": max(
                sum(packed.manifest["tensors"][n]["original_size"]
                    for op in group for n in op.parameters) for group in block_ops),
            "mps_current_allocated_bytes_peak": mps_peak,
            "mps_driver_allocated_bytes_peak": driver_peak,
            "process_peak_rss_bytes": __import__("resource").getrusage(
                __import__("resource").RUSAGE_SELF).ru_maxrss,
            "remote_bytes_per_pass": 0, "same_output_as_reference": True}


def _heatmap_svg(operations, records, blocks, path):
    passes = sorted({r["pass"] for r in records})
    rank = {"COLD": 0, "LOCAL": 1, "WARM": 2, "HOT": 3}
    hits = {}
    for record in records:
        key = (record["pass"], record["tensor"])
        if rank.get(record["state"], 0) > rank.get(hits.get(key, "COLD"), 0):
            hits[key] = record["state"]
    width, cell_w, row_h, left, top = 680, 44, 22, 115, 32
    height = top + blocks * row_h + 32
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="8" y="18" font-family="sans-serif" font-size="13">Block residency by pass: green HOT, blue WARM, gray reloaded</text>']
    for pidx, p in enumerate(passes):
        out.append(f'<text x="{left+pidx*cell_w+8}" y="{top-7}" font-size="10">{p}</text>')
    for b in range(blocks):
        y = top + b * row_h
        out.append(f'<text x="8" y="{y+14}" font-size="11">block {b}</text>')
        for pidx, p in enumerate(passes):
            states = [state for (pp, name), state in hits.items()
                      if pp == p and name.startswith(f"block{b:03d}.")]
            state = max(states, key=lambda x: rank[x]) if states else "LOCAL"
            color = {"COLD": "#e15759", "LOCAL": "#d9d9d9",
                     "WARM": "#4e79a7", "HOT": "#59a14f"}[state]
            out.append(f'<rect x="{left+pidx*cell_w}" y="{y}" width="38" height="17" fill="{color}"/>')
    out.append('</svg>')
    path.write_text("\n".join(out))


def benchmark_multiblock(*, hidden=512, blocks=4, passes=20, chunk_kb=1024,
                         warm_fractions=(0, .1, .2, .25, .4, .5, .6, .75, 1),
                         hot_mb=8, device="auto", output_dir=Path("results/multiblock"),
                         run_pipeline=True):
    if hidden not in {512, 1024, 2048} or blocks < 1 or passes < 2:
        raise ValueError("hidden must be 512/1024/2048, blocks positive, passes >= 2")
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    output_dir.mkdir(parents=True, exist_ok=True)
    torch_device = torch.device(device)
    with tempfile.TemporaryDirectory(prefix="modelvm-multiblock-") as tmp:
        root = Path(tmp) / "stack.mvm"
        state, operations, model_bytes = _stack(hidden, blocks, chunk_kb * 1024)
        # Budget and temporary-storage estimate before packing: one raw state plus one
        # packed representation. This stays far below the available local disk.
        estimated_peak_temp = model_bytes * 2
        manifest_path = pack_state_dict(state, root, chunk_size_bytes=chunk_kb * 1024,
                                        compression_level=1)
        del state
        packed = PackedModel(root)
        compressed_bytes = sum(c["compressed_size"] for c in packed.manifest["chunks"])
        tensor_sizes = {name: spec["original_size"]
                        for name, spec in packed.manifest["tensors"].items()}
        max_op_bytes = max(sum(tensor_sizes[name] for name in op.parameters)
                           for op in operations)
        hot_bytes = max(hot_mb * 1024 * 1024, max_op_bytes)
        # Active MPS operands are the same tensors held in the hot cache, so count
        # each parameter only once against the hot-tier byte cap.
        hot_retention = hot_bytes

        resident_runner, resident_weights, reference, resident_lats, _, _, _ = (
            _resident_reference(root, operations, hidden, torch_device, passes))
        resident_row = {"mode": "resident", "steady_ms": statistics.mean(resident_lats[1:] or resident_lats) * 1000,
                        "blocks_per_second": blocks / statistics.mean(resident_lats[1:] or resident_lats),
                        "first_ms": resident_lats[0] * 1000,
                        "latencies": resident_lats,
                        "mps_current_bytes": (torch.mps.current_allocated_memory()
                                              if torch_device.type == "mps" else None),
                        "process_peak_rss_bytes": __import__("resource").getrusage(
                            __import__("resource").RUSAGE_SELF).ru_maxrss,
                        "same_output_as_reference": True,
                        "parameter_bytes": model_bytes}
        del resident_runner, resident_weights

        airllm_row = _airllm_block_stream(root, operations, hidden, torch_device,
                                          passes, reference)
        airllm_row["blocks_per_second"] = blocks / max(airllm_row["steady_ms"] / 1000, 1e-12)
        rows = [resident_row, airllm_row]
        heat_records = []
        policy_rows = []
        policy_heat = {"lru_25": [], "cyclic_25": [], "lru_50": [], "cyclic_50": []}
        reload_costs = {name: float(size) for name, size in tensor_sizes.items()}
        sweep_fractions = sorted(set(float(x) for x in warm_fractions))
        for fraction in sweep_fractions:
            warm_budget = int(model_bytes * fraction)
            policy = "lru"
            runner = TransformerBlockRunner(hidden, torch_device)
            runner.hot_cache.configure(hot_retention)
            log, stats = EventLog(), _new_stats()
            streamer = PackedTensorStreamer(root, warm_budget, log, stats,
                                             cold_store=FileColdStore(root),
                                             warm_policy=policy, reload_costs=reload_costs)
            elapsed, latencies, mps, output = _run_serial(
                streamer, runner, operations, passes, log, stats, hot_bytes)
            torch.testing.assert_close(output, reference, rtol=1e-3, atol=1e-3)
            row = _base_result(f"modelvm_lru_warm_{fraction:.2f}", hidden, passes,
                               elapsed, latencies, stats, streamer, runner,
                               model_bytes, compressed_bytes, mps, log.events)
            row.update({"warm_fraction": fraction, "warm_cache_budget_bytes": warm_budget,
                        "hot_budget_bytes": hot_bytes, "hot_retained_budget_bytes": hot_retention,
                        "same_output_as_reference": True,
                        "relative_slowdown_vs_resident": row["steady_state_seconds_per_pass"] /
                            max(resident_row["steady_ms"] / 1000, 1e-12)})
            row["blocks_per_second"] = blocks / max(row["steady_state_seconds_per_pass"], 1e-12)
            rows.append(row)
            if fraction == 0:
                reload_costs = _reload_costs(log.events, packed.manifest)
            for event in log.events:
                if event["stage"] in {"warm_cache_hit", "hot_cache_hit",
                                       "tensor_reconstruction"}:
                    heat_records.append({"pass": event.get("pass_index", 0) + 1,
                                        "tensor": event.get("tensor", ""),
                                        "state": {"warm_cache_hit": "WARM",
                                                  "hot_cache_hit": "HOT",
                                                  "tensor_reconstruction": "LOCAL"}
                                        [event["stage"]]})
            if fraction in {.25, .5}:
                policy_budget = warm_budget
                choices = ["lru", "cost_aware", "pin_first", "pin_last",
                           "pin_even", "pin_reload", "cyclic"]
                for choice in choices:
                    names = list(tensor_sizes)
                    pins = _pinned_names(choice, names, tensor_sizes, policy_budget,
                                         reload_costs)
                    policy_runner = TransformerBlockRunner(hidden, torch_device)
                    policy_runner.hot_cache.configure(hot_retention)
                    policy_log, policy_stats = EventLog(), _new_stats()
                    policy_streamer = PackedTensorStreamer(
                        root, policy_budget, policy_log, policy_stats,
                        cold_store=FileColdStore(root), warm_policy=choice,
                        pinned_names=pins, reload_costs=reload_costs)
                    pen, plats, pmps, pout = _run_serial(
                        policy_streamer, policy_runner, operations, passes,
                        policy_log, policy_stats, hot_bytes)
                    torch.testing.assert_close(pout, reference, rtol=1e-3, atol=1e-3)
                    policy_rows.append({"fraction": fraction, "policy": choice,
                                        "steady_ms": statistics.mean(plats[1:] or plats) * 1000,
                                        "first_ms": plats[0] * 1000,
                                        "warm_hit_rate": policy_streamer.warm.hits /
                                            max(1, policy_streamer.warm.accesses),
                                        "warm_hits": policy_streamer.warm.hits,
                                        "decompressions_per_pass":
                                            policy_stats["decompressions"] / passes,
                                        "compressed_bytes_per_pass":
                                            policy_stats["cold_bytes"] / passes,
                                        "parameter_wait_fraction": policy_stats[
                                            "parameter_wait_time"] / max(pen, 1e-12),
                                        "peak_warm_bytes": policy_streamer.warm.peak,
                                        "pinned_tensor_count": len(pins),
                                        "same_output_as_reference": True})
                    if choice in {"lru", "cyclic"}:
                        key = f"{choice}_{int(fraction * 100)}"
                        if key in policy_heat:
                            for event in policy_log.events:
                                if event["stage"] in {"warm_cache_hit", "hot_cache_hit",
                                                       "tensor_reconstruction"}:
                                    policy_heat[key].append({
                                        "pass": event.get("pass_index", 0) + 1,
                                        "tensor": event.get("tensor", ""),
                                        "state": {"warm_cache_hit": "WARM",
                                                  "hot_cache_hit": "HOT",
                                                  "tensor_reconstruction": "LOCAL"}
                                        [event["stage"]]})
                oracle = _belady_tensor_oracle(operations, tensor_sizes, passes,
                                               policy_budget)
                oracle["fraction"] = fraction
                policy_rows.append(oracle)

        pipeline_rows = []
        distance_two_events = []
        if run_pipeline:
            for distance in (0, 1, 2, 4, 6, 8):
                runner = TransformerBlockRunner(hidden, torch_device)
                runner.hot_cache.configure(hot_retention)
                log, stats = EventLog(), _new_stats()
                streamer = PackedTensorStreamer(root, int(model_bytes * .5), log, stats,
                                                 cold_store=FileColdStore(root))
                pen, plats, pmps, pout = _run_pipeline(
                    streamer, runner, operations, passes, distance,
                    log, stats, hot_bytes)
                torch.testing.assert_close(pout, reference, rtol=1e-3, atol=1e-3)
                pipeline_rows.append({"prefetch_distance_operations": distance,
                                      "steady_ms": statistics.mean(plats[1:] or plats) * 1000,
                                      "first_ms": plats[0] * 1000,
                                      "parameter_wait_fraction": stats["parameter_wait_time"] /
                                          max(pen, 1e-12),
                                      "remote_bytes_per_pass": 0,
                                      "decompressions_per_pass": stats["decompressions"] / passes,
                                      "measured_overlap": _overlap_summary(log.events),
                                      "same_output_as_reference": True})
                if distance == 2:
                    distance_two_events = log.events
                    (output_dir / "multiblock_trace.json").write_text(
                        json.dumps(log.events, indent=2) + "\n")

        # Hot-working-set sweep with no warm cache, isolating MPS retention.
        hot_rows = []
        hot_budgets = sorted(set((max_op_bytes, 8 * 1024**2, 16 * 1024**2,
                                  24 * 1024**2, model_bytes)))
        for budget in hot_budgets:
            budget = max(max_op_bytes, budget)
            runner = TransformerBlockRunner(hidden, torch_device)
            runner.hot_cache.configure(budget)
            log, stats = EventLog(), _new_stats()
            streamer = PackedTensorStreamer(root, 0, log, stats,
                                             cold_store=FileColdStore(root))
            elapsed, latencies, mps, output = _run_serial(
                streamer, runner, operations, passes, log, stats, budget)
            torch.testing.assert_close(output, reference, rtol=1e-3, atol=1e-3)
            hot_rows.append({"hot_budget_bytes": budget,
                             "retained_mps_budget_bytes": budget,
                             "steady_ms": statistics.mean(latencies[1:] or latencies) * 1000,
                             "hot_hits": runner.hot_cache.hits,
                             "mps_cache_peak_bytes": runner.hot_cache.peak,
                             "warm_peak_bytes": streamer.warm.peak,
                             "warm_cache_budget_bytes": 0,
                             "parameter_wait_fraction": stats["parameter_wait_time"] /
                                 max(elapsed, 1e-12),
                             "steady_parameter_wait_fraction": statistics.mean(
                                 r["parameter_wait_fraction"] for r in stats.get(
                                     "pass_records", [])[1:] or stats.get("pass_records", [])
                                 ) if stats.get("pass_records") else None,
                             "same_output_as_reference": True})

        # A small representative Level 0 check after local choices: full compressed
        # L1 avoids repeat downloads; compare LRU vs cyclic pins and pipeline distance 4.
        remote_rows = []
        server, server_thread, manifest_url = _serve(root, 5)
        try:
            warm_budget = int(model_bytes * .25)
            for policy, use_pipeline in (("lru", False), ("cyclic", False),
                                         ("cyclic", True)):
                pins = _pinned_names(policy, list(tensor_sizes), tensor_sizes,
                                     warm_budget, reload_costs)
                runner = TransformerBlockRunner(hidden, torch_device)
                runner.hot_cache.configure(hot_retention)
                log, stats = EventLog(), _new_stats()
                remote = RemoteHTTPStore(manifest_url, timeout=10, retries=1)
                store = CachedRemoteStore(remote, Path(tmp) / f"remote-{policy}-{use_pipeline}",
                                          compressed_bytes, max_concurrent_downloads=4,
                                          max_prefetch_bytes=compressed_bytes)
                streamer = PackedTensorStreamer(
                    root, warm_budget, log, stats, cold_store=store,
                    warm_policy=policy, pinned_names=pins, reload_costs=reload_costs)
                if use_pipeline:
                    elapsed, latencies, mps, output = _run_pipeline(
                        streamer, runner, operations, passes, 4, log, stats, hot_bytes)
                else:
                    elapsed, latencies, mps, output = _run_serial(
                        streamer, runner, operations, passes, log, stats, hot_bytes)
                torch.testing.assert_close(output, reference, rtol=1e-3, atol=1e-3)
                remote_rows.append({"warm_policy": policy,
                                    "pipeline": use_pipeline,
                                    "prefetch_distance_operations": 4 if use_pipeline else 0,
                                    "first_ms": latencies[0] * 1000,
                                    "steady_ms": statistics.mean(latencies[1:] or latencies) * 1000,
                                    "remote_bytes_total": stats["remote_bytes"],
                                    "remote_bytes_per_pass": stats["remote_bytes"] / passes,
                                    "remote_requests": stats["remote_requests"],
                                    "local_cache_hits": store.metrics["local_cache_hits"],
                                    "warm_hit_rate": streamer.warm.hits /
                                        max(1, streamer.warm.accesses),
                                    "parameter_wait_fraction": stats["parameter_wait_time"] /
                                        max(elapsed, 1e-12),
                                    "remote_metrics": dict(remote.metrics),
                                    "local_cache_metrics": dict(store.metrics),
                                    "measured_overlap": (_overlap_summary(log.events)
                                                         if use_pipeline else None),
                                    "same_output_as_reference": True})
                store.close()
        finally:
            server.shutdown(); server_thread.join(); server.server_close()

        # Build residency heatmap from actual warm-hit/reconstruction events.
        _heatmap_svg(operations, heat_records, blocks, output_dir / "residency_heatmap.svg")
        for label, records in policy_heat.items():
            if records:
                _heatmap_svg(operations, records, blocks,
                             output_dir / f"residency_{label}.svg")
        report = {"hidden_size": hidden, "blocks": blocks, "passes": passes,
                  "sequence_length": 32, "dtype": "float16", "device": device,
                  "model_parameter_bytes": model_bytes,
                  "compressed_representation_bytes": compressed_bytes,
                  "estimated_peak_temporary_bytes_before_pack": estimated_peak_temp,
                  "chunk_bytes": chunk_kb * 1024, "hot_budget_bytes": hot_bytes,
                  "hot_retained_budget_bytes": hot_retention,
                  "resident": resident_row, "airllm_style": airllm_row,
                  "warm_fraction_sweep": rows[2:],
                  "policy_comparison": policy_rows,
                  "prefetch_sweep": pipeline_rows,
                  "prefetch_prediction": _prefetch_prediction(distance_two_events,
                                                                 pipeline_rows),
                  "hot_working_set_sweep": hot_rows,
                  "remote_check": remote_rows,
                  "limitations": [
                      "Operation-aligned streaming uses existing per-operation boundaries; it is not a custom fused attention/MLP pipeline.",
                      "Policy reload scores combine first-pass measured reconstruction/materialization with a small size-based term.",
                      "Belady is not included in live execution; retain simulator as an oracle reference.",
                      "Remote comparison is deferred until local warm/policy measurements identify representative settings."]}
        (output_dir / "multiblock.json").write_text(json.dumps(report, indent=2) + "\n")
        flat = []
        for row in rows[2:]:
            flat.append({"mode": row["mode"], "warm_fraction": row["warm_fraction"],
                         "steady_ms": row["steady_state_seconds_per_pass"] * 1000,
                         "compressed_bytes_read_per_pass": row["cold_storage_bytes_per_pass"],
                         "decompressed_bytes_per_pass": row["decompressed_bytes_per_pass"],
                         "warm_hit_rate": row["warm_cache_hit_rate"],
                         "decompressions_per_pass": row["decompressions"] / passes,
                         "parameter_wait_fraction": row["parameter_wait_fraction"],
                         "warm_peak_bytes": row["warm_cache_bytes_peak"]})
        if flat:
            with (output_dir / "warm_fraction.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
                writer.writeheader(); writer.writerows(flat)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--passes", type=int, default=20)
    parser.add_argument("--chunk-kb", type=int, default=1024)
    parser.add_argument("--warm-fractions", type=float, nargs="+",
                        default=[0, .1, .2, .25, .4, .5, .6, .75, 1])
    parser.add_argument("--hot-mb", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("results/multiblock"))
    parser.add_argument("--skip-pipeline", action="store_true")
    args = parser.parse_args()
    result = benchmark_multiblock(hidden=args.hidden, blocks=args.blocks, passes=args.passes,
                                  chunk_kb=args.chunk_kb,
                                  warm_fractions=args.warm_fractions, hot_mb=args.hot_mb,
                                  device=args.device, output_dir=args.output_dir,
                                  run_pipeline=not args.skip_pipeline)
    print(json.dumps({"model_bytes": result["model_parameter_bytes"],
                      "compressed_bytes": result["compressed_representation_bytes"],
                      "resident_steady_ms": result["resident"]["steady_ms"],
                      "airllm_steady_ms": result["airllm_style"]["steady_ms"],
                      "warm_sweep_count": len(result["warm_fraction_sweep"]),
                      "output_dir": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
