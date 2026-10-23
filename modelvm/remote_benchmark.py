"""Reproducible repeated-pass benchmark for the Level 0 remote tier."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import tempfile
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .storage import CachedRemoteStore, FileColdStore, RemoteHTTPStore


def run_benchmark(archive_mb=8, cache_mb=2, chunk_kb=256, passes=3,
                  latency_ms=0, bandwidth_mbps=0, prefetch_distance=0):
    with tempfile.TemporaryDirectory(prefix="modelvm-remote-") as td:
        root = Path(td) / "archive"; (root / "chunks").mkdir(parents=True)
        rng = random.Random(2026)
        chunk_size = chunk_kb * 1024
        count = max(1, archive_mb * 1024 * 1024 // chunk_size)
        entries = []
        for i in range(count):
            raw = bytes(rng.randrange(256) for _ in range(chunk_size))
            data = zlib.compress(raw, 1); name = f"chunk_{i:06d}.mvmc"
            (root / "chunks" / name).write_bytes(data)
            entries.append({"id": f"chunk_{i:06d}", "file": "chunks/" + name,
                            "compression": "zlib", "compressed_size": len(data),
                            "decompressed_size": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                            "compressed_sha256": hashlib.sha256(data).hexdigest(), "parts": []})
        manifest = {"format": "modelvm", "format_version": 1, "model_id": "synthetic-benchmark",
                    "compression": "zlib", "chunks": entries, "tensors": {}}
        (root / "manifest.json").write_text(json.dumps(manifest))

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                p = root / self.path.lstrip("/")
                if not p.is_file(): self.send_error(404); return
                body = p.read_bytes()
                if latency_ms: time.sleep(latency_ms / 1000)
                if bandwidth_mbps:
                    time.sleep(len(body) * 8 / (bandwidth_mbps * 1_000_000))
                self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers()
                self.wfile.write(body)
            def log_message(self, *_): pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        url = f"http://127.0.0.1:{server.server_port}/manifest.json"
        rows = []
        try:
            local = FileColdStore(root)
            local_pass_times = []
            for _ in range(passes):
                start = time.perf_counter()
                for c in entries: local.get_chunk(c["id"], c)
                local_pass_times.append(time.perf_counter() - start)
            rows.append({"mode": "file_cold_store", "remote_archive_bytes": sum(c["compressed_size"] for c in entries),
                         "local_cache_budget": 0, "passes": passes,
                         "first_pass_seconds": local_pass_times[0], "steady_state_seconds": local_pass_times[-1],
                         "remote_bytes": 0, "remote_requests": 0, "remote_misses": 0, "cache_hits": 0,
                         "cache_evictions": 0, "cache_peak_bytes": 0, "prefetch_hits": 0,
                         "prefetch_precision": 0.0, "prefetch_byte_efficiency": 0.0,
                         "prefetched_unused_bytes": 0, "remote_wait_seconds": 0.0,
                         "throughput_chunks_per_sec": count / local_pass_times[-1]})
            for mode, budget, prefetch in (("remote_uncached", 0, 0),
                                            ("cached", cache_mb * 1024 * 1024, 0),
                                            ("cached_prefetch", cache_mb * 1024 * 1024, prefetch_distance)):
                remote = RemoteHTTPStore(url)
                cache = CachedRemoteStore(remote, Path(td) / mode, budget,
                                          max_concurrent_downloads=4,
                                          max_prefetch_bytes=cache_mb * 1024 * 1024)
                pass_times = []
                for _ in range(passes):
                    start = time.perf_counter()
                    for i, c in enumerate(entries):
                        if prefetch:
                            cache.prefetch([entries[j]["id"] for j in range(i + 1, min(count, i + 1 + prefetch))])
                        cache.get_chunk(c["id"], c)
                    pass_times.append(time.perf_counter() - start)
                m = cache.metrics
                rows.append({"mode": mode, "remote_archive_bytes": sum(c["compressed_size"] for c in entries),
                             "local_cache_budget": budget, "passes": passes,
                             "first_pass_seconds": pass_times[0], "steady_state_seconds": pass_times[-1],
                             "remote_bytes": remote.metrics["remote_bytes_downloaded"],
                             "remote_requests": remote.metrics["remote_requests"],
                             "remote_misses": m["local_cache_misses"], "cache_hits": m["local_cache_hits"],
                             "cache_evictions": m["evictions"], "cache_peak_bytes": m["cache_bytes"],
                             "prefetch_hits": m["prefetch_hits"],
                             "prefetch_precision": (m["prefetch_hits"] / max(1, len(cache._prefetched) + m["prefetch_hits"])),
                             "prefetch_byte_efficiency": (m["prefetched_used_bytes"] / max(1, m["prefetched_bytes"])),
                             "prefetched_unused_bytes": max(0, m["prefetched_bytes"] - m["prefetched_used_bytes"]),
                             "remote_wait_seconds": remote.metrics["remote_duration_seconds"],
                             "throughput_chunks_per_sec": count / pass_times[-1]})
                cache.close()
        finally:
            server.shutdown(); thread.join(); server.server_close()
        return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive-mb", type=int, default=8); p.add_argument("--cache-mb", type=int, default=2)
    p.add_argument("--chunk-kb", type=int, default=256); p.add_argument("--passes", type=int, default=3)
    p.add_argument("--latency-ms", type=float, default=0); p.add_argument("--bandwidth-mbps", type=float, default=0)
    p.add_argument("--prefetch-distance", type=int, default=2)
    p.add_argument("--output", type=Path, default=Path("remote-benchmark"))
    a = p.parse_args()
    rows = run_benchmark(a.archive_mb, a.cache_mb, a.chunk_kb, a.passes,
                         a.latency_ms, a.bandwidth_mbps, a.prefetch_distance)
    a.output.with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n")
    with a.output.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__": main()
