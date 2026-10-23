"""End-to-end four-level transformer-block benchmark over local and HTTP stores."""
from __future__ import annotations

import argparse
import json
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from .format import PackedModel, pack_state_dict
from .runtime.cache import simulate_cache
from .storage import CachedRemoteStore, FileColdStore, RemoteHTTPStore
from .transformer_benchmark import (
    EventLog, PackedTensorStreamer, TransformerBlockRunner, _base_result,
    _new_stats, _operations, _overlap_summary, _run_pipeline, _run_resident, _run_serial,
    _write_timeline, make_block_weights,
)


def _serve(root: Path, latency_ms: float):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            rel = Path(self.path.lstrip("/"))
            target = (root / rel).resolve()
            if root.resolve() not in target.parents and target != root.resolve():
                self.send_error(400); return
            if not target.is_file(): self.send_error(404); return
            body = target.read_bytes()
            if latency_ms: time.sleep(latency_ms / 1000)
            self.send_response(200); self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try: self.wfile.write(body)
            except BrokenPipeError: pass
        def log_message(self, *_): pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_port}/manifest.json"


def _event_pass_records(events, passes):
    output = []
    for index in range(passes):
        selected = [e for e in events if e.get("pass_index") == index]
        counts = {k: sum(e["stage"] == stage for e in selected) for k, stage in (
            ("remote_downloads", "remote_download"), ("local_reads", "storage_read"),
            ("decompressions", "decompression"), ("warm_hits", "warm_cache_hit"),
            ("hot_hits", "hot_cache_hit"), ("compute_operations", "transformer_compute"))}
        output.append({"pass": index + 1, **counts,
                       "remote_bytes": sum(e.get("compressed_bytes", 0) for e in selected
                                           if e["stage"] == "remote_download"),
                       "remote_requests": counts["remote_downloads"],
                       "parameter_wait_seconds": sum(e["duration_seconds"] for e in selected
                                                      if e["stage"] in {"parameter_wait", "mps_materialization"})})
    return output


def _cache_policy_analysis(manifest, operations, passes, budget_bytes):
    chunks = manifest["chunks"]
    ids = {entry["id"]: i for i, entry in enumerate(chunks)}
    sizes = [entry["compressed_size"] for entry in chunks]
    raw_sizes = [entry["decompressed_size"] for entry in chunks]
    by_id = {entry["id"]: entry for entry in chunks}
    trace = []
    for _ in range(passes):
        for operation in operations:
            seen = set()
            for name in operation.parameters:
                for part in manifest["tensors"][name]["slices"]:
                    cid = part["chunk_id"]
                    if cid not in seen:
                        trace.append(ids[cid]); seen.add(cid)
    reload_costs = {i: sizes[i] + raw_sizes[i] for i in range(len(chunks))}
    simulated = [simulate_cache(trace, sizes, budget_bytes, policy, reload_costs)
                 for policy in ("fifo", "lru", "belady", "cost_aware")]

    pinned_rows = []
    total = len(chunks)
    strategies = {
        "first": list(range(total)),
        "last": list(reversed(range(total))),
        "evenly_distributed": list(range(0, total, max(1, total // 4))),
        "highest_reload_cost": sorted(range(total), key=lambda i: reload_costs[i], reverse=True),
    }
    for policy, preference in strategies.items():
        pinned, pinned_bytes = [], 0
        for item in preference:
            if pinned_bytes + sizes[item] <= budget_bytes:
                pinned.append(item); pinned_bytes += sizes[item]
        dynamic_budget = max(0, budget_bytes - pinned_bytes)
        resident, order, used = {}, [], 0
        loaded_pins = set()
        misses = hits = evictions = cold_bytes = 0
        for item in trace:
            if item in pinned:
                if item in loaded_pins: hits += 1
                else:
                    misses += 1; cold_bytes += sizes[item]; loaded_pins.add(item)
                continue
            if item in resident:
                hits += 1; order.remove(item); order.append(item); continue
            misses += 1; cold_bytes += sizes[item]
            if sizes[item] <= dynamic_budget:
                while used + sizes[item] > dynamic_budget and order:
                    old = order.pop(0); used -= resident.pop(old); evictions += 1
                resident[item] = sizes[item]; order.append(item); used += sizes[item]
        pinned_rows.append({"policy": f"pinned_{policy}", "accesses": len(trace),
                            "hits": hits, "misses": misses,
                            "hit_rate": hits / max(1, len(trace)),
                            "cold_bytes": cold_bytes, "evictions": evictions,
                            "pinned_items": pinned, "pinned_bytes": pinned_bytes,
                            "peak_resident_bytes": pinned_bytes + used})
    return {"trace_accesses": len(trace), "cache_budget_bytes": budget_bytes,
            "policies": simulated + pinned_rows}


def benchmark_hierarchy(*, hidden=512, passes=5, chunk_bytes=1024 * 1024,
                        warm_bytes=64 * 1024 * 1024,
                        local_cache_bytes=64 * 1024 * 1024,
                        hot_bytes=8 * 1024 * 1024,
                        prefetch_distance=2, remote_latency_ms=10,
                        device="auto", output_dir=Path("results/hierarchy")):
    if device == "auto": device = "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    output_dir.mkdir(parents=True, exist_ok=True)
    torch_device = torch.device(device)
    with tempfile.TemporaryDirectory(prefix="modelvm-hierarchy-") as tmp:
        root = Path(tmp) / "block.mvm"
        weights = make_block_weights(hidden)
        model_bytes = sum(t.numel() * t.element_size() for t in weights.values())
        manifest_path = pack_state_dict(weights, root, chunk_size_bytes=chunk_bytes, compression_level=1)
        del weights
        packed = PackedModel(root)
        compressed_bytes = sum(c["compressed_size"] for c in packed.manifest["chunks"])
        operations = _operations()
        max_operation_bytes = max(sum(packed.manifest["tensors"][name]["original_size"]
                                     for name in op.parameters) for op in operations)
        if hot_bytes < max_operation_bytes:
            raise MemoryError(f"hot active working-set budget {hot_bytes} is below the "
                              f"largest operation requirement {max_operation_bytes}")
        runner = TransformerBlockRunner(hidden, torch_device)
        resident_log, resident_stats = EventLog(), _new_stats()
        resident_streamer, resident_elapsed, resident_latencies, resident_mps, reference, startup = _run_resident(
            root, runner, operations, passes, resident_log, resident_stats,
            model_bytes, compressed_bytes, no_cache_reads=False)
        resident = _base_result("resident", hidden, passes, resident_elapsed,
                                resident_latencies, resident_stats, resident_streamer,
                                runner, model_bytes, compressed_bytes, resident_mps)
        resident.update({"startup_load_seconds": startup, "same_output_as_reference": True,
                         "parameter_accesses_by_level": {k: 0 for k in (
                             "HOT_HIT", "WARM_HIT", "LOCAL_COMPRESSED_HIT", "REMOTE_MISS")},
                         "parameter_bytes_by_level": {k: 0 for k in (
                             "HOT_HIT", "WARM_HIT", "LOCAL_COMPRESSED_HIT", "REMOTE_MISS")},
                         "remote_wait_ms": 0, "local_read_wait_ms": 0,
                         "decompression_wait_ms": 0, "warm_to_hot_wait_ms": 0,
                         "scheduler_wait_ms": 0, "decompression_wait_fraction": 0,
                         "remote_wait_fraction": 0, "total_parameter_wait_fraction": 0})
        rows = [resident]
        del resident_streamer

        runner.hot_cache.configure(max(0, hot_bytes - max_operation_bytes))
        runner.hot_cache.clear()
        local_log, local_stats = EventLog(), _new_stats()
        local_streamer = PackedTensorStreamer(root, warm_bytes, local_log, local_stats,
                                              hot_bytes=0,
                                              cold_store=FileColdStore(root))
        local_elapsed, local_latencies, local_mps, local_output = _run_serial(
            local_streamer, runner, operations, passes, local_log, local_stats,
            hot_bytes)
        torch.testing.assert_close(local_output, reference, rtol=1e-3, atol=1e-3)
        local_row = _base_result("local_modelvm", hidden, passes, local_elapsed,
                                 local_latencies, local_stats, local_streamer,
                                 runner, model_bytes, compressed_bytes, local_mps, local_log.events)
        local_row.update({"warm_cache_budget_bytes": warm_bytes,
                          "hot_budget_bytes": hot_bytes, "local_cache_budget_bytes": 0,
                          "same_output_as_reference": True})
        rows.append(local_row)

        server, server_thread, manifest_url = _serve(root, remote_latency_ms)
        try:
            def run_remote_case(label, l1_bytes, l2_bytes, pipeline=False):
                runner.hot_cache.clear()
                keep_capacity = (max(0, hot_bytes - max_operation_bytes)
                                 if l1_bytes or l2_bytes else 0)
                runner.hot_cache.configure(keep_capacity)
                remote = RemoteHTTPStore(manifest_url, timeout=10, retries=1)
                store = CachedRemoteStore(remote, Path(tmp) / f"cache-{label}", l1_bytes,
                                          max_concurrent_downloads=4,
                                          max_prefetch_bytes=l1_bytes)
                log, stats = EventLog(), _new_stats()
                streamer = PackedTensorStreamer(root, l2_bytes, log, stats,
                                                hot_bytes=0,
                                                cold_store=store)
                if pipeline:
                    elapsed, latencies, mps, output = _run_pipeline(
                        streamer, runner, operations, passes, prefetch_distance,
                        log, stats, hot_bytes)
                else:
                    elapsed, latencies, mps, output = _run_serial(
                        streamer, runner, operations, passes, log, stats,
                        hot_bytes)
                torch.testing.assert_close(output, reference, rtol=1e-3, atol=1e-3)
                row = _base_result(label, hidden, passes, elapsed, latencies, stats,
                                   streamer, runner, model_bytes, compressed_bytes, mps, log.events)
                row.update({"warm_cache_budget_bytes": l2_bytes,
                            "hot_budget_bytes": hot_bytes,
                            "local_cache_budget_bytes": l1_bytes,
                            "prefetch_distance_operations": prefetch_distance if pipeline else 0,
                            "remote_store_metrics": dict(remote.metrics),
                            "local_store_metrics": dict(store.metrics),
                            "same_output_as_reference": True})
                if pipeline:
                    row["measured_pipeline_overlap"] = _overlap_summary(log.events)
                    row["pass_records"] = _event_pass_records(log.events, passes)
                    for record, latency in zip(row["pass_records"], latencies):
                        record["latency_seconds"] = latency
                        record["parameter_wait_fraction"] = (
                            record["parameter_wait_seconds"] / max(latency, 1e-12))
                    _write_timeline(log.events, output_dir / f"hierarchy_h{hidden}.svg")
                    (output_dir / f"hierarchy_h{hidden}_trace.json").write_text(
                        json.dumps(log.events, indent=2) + "\n")
                rows.append(row)
                store.close()
                return row

            # Compare cold, L1-only, L2-only, both serial, and both pipelined.
            run_remote_case("remote_cold", 0, 0)
            run_remote_case("remote_local_cached", local_cache_bytes, 0)
            run_remote_case("remote_warm_only", 0, warm_bytes)
            run_remote_case("remote_half_local_half_warm",
                            local_cache_bytes // 2, warm_bytes // 2)
            run_remote_case("remote_warmed_serial", local_cache_bytes, warm_bytes)
            run_remote_case("remote_warmed_pipeline", local_cache_bytes, warm_bytes, pipeline=True)
        finally:
            server.shutdown(); server_thread.join(); server.server_close()

        cold_row = next(row for row in rows if row["mode"] == "remote_cold")
        cold_steady = sum(x["latency_seconds"] for x in cold_row["pass_records"][1:]) / max(1, passes - 1)
        for row in rows:
            local_mb = row.get("local_cache_budget_bytes", 0) / 1024**2
            warm_mb = row.get("warm_cache_budget_bytes", 0) / 1024**2
            hot_mb = row.get("hot_budget_bytes", 0) / 1024**2
            steady = row.get("steady_state_seconds_per_pass", 0)
            saved = cold_steady - steady
            allocated_mb = local_mb + warm_mb + hot_mb
            row["latency_saved_per_cached_MB"] = saved / allocated_mb if allocated_mb else None
            row["latency_saved_per_local_cache_MB"] = saved / local_mb if local_mb else None
            row["latency_saved_per_warm_MB"] = saved / warm_mb if warm_mb else None
            row["latency_saved_per_hot_MB"] = saved / hot_mb if hot_mb else None
        policies = _cache_policy_analysis(packed.manifest, operations, passes,
                                          min(local_cache_bytes, compressed_bytes // 2))
        (output_dir / f"hierarchy_h{hidden}_cache_policies.json").write_text(
            json.dumps(policies, indent=2) + "\n")
        (output_dir / f"hierarchy_h{hidden}.json").write_text(json.dumps(rows, indent=2) + "\n")
        return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--passes", type=int, default=5)
    p.add_argument("--chunk-kb", type=int, default=1024)
    p.add_argument("--warm-mb", type=int, default=64)
    p.add_argument("--local-cache-mb", type=int, default=64)
    p.add_argument("--hot-mb", type=int, default=8)
    p.add_argument("--prefetch-distance", type=int, default=2)
    p.add_argument("--latency-ms", type=float, default=10)
    p.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    p.add_argument("--output-dir", type=Path, default=Path("results/hierarchy"))
    a = p.parse_args()
    rows = benchmark_hierarchy(hidden=a.hidden, passes=a.passes,
                               chunk_bytes=a.chunk_kb * 1024,
                               warm_bytes=a.warm_mb * 1024**2,
                               local_cache_bytes=a.local_cache_mb * 1024**2,
                               hot_bytes=a.hot_mb * 1024**2,
                               prefetch_distance=a.prefetch_distance,
                               remote_latency_ms=a.latency_ms,
                               device=a.device, output_dir=a.output_dir)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__": main()
