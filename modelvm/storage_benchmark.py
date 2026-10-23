"""Measure sequential and concurrent read behavior of the ModelVM storage volume."""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import statistics
import time
from pathlib import Path

SIZES = [256 * 1024, 1 << 20, 2 << 20, 4 << 20, 8 << 20,
         16 << 20, 32 << 20, 64 << 20, 128 << 20, 256 << 20]
SCRATCH_BYTES = 6 << 30


def _timed_read(fd: int, offset: int, size: int) -> float:
    started = time.perf_counter()
    remaining, position = size, offset
    while remaining:
        data = os.pread(fd, min(8 << 20, remaining), position)
        if not data:
            raise IOError("unexpected EOF during SSD benchmark")
        remaining -= len(data)
        position += len(data)
    return time.perf_counter() - started


def _samples_sequential(path: Path, size: int, repeats: int,
                        first_offset: int) -> list[float]:
    samples = []
    fd = os.open(path, os.O_RDONLY)
    try:
        try:
            import fcntl
            fcntl.fcntl(fd, getattr(fcntl, "F_NOCACHE", 48), 1)
        except (ImportError, OSError):
            pass
        for i in range(repeats):
            # Each observation reads a fresh region to limit filesystem-cache reuse.
            offset = first_offset + i * size
            samples.append(_timed_read(fd, offset, size))
    finally:
        os.close(fd)
    return samples


def _concurrent_sample(path: Path, total_bytes: int, first_offset: int,
                       workers: int = 4) -> float:
    fd = os.open(path, os.O_RDONLY)
    try:
        try:
            import fcntl
            fcntl.fcntl(fd, getattr(fcntl, "F_NOCACHE", 48), 1)
        except (ImportError, OSError):
            pass
        segment = total_bytes // workers
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_timed_read, fd, first_offset + i * segment, segment)
                       for i in range(workers)]
            for future in futures:
                future.result()
        return time.perf_counter() - started
    finally:
        os.close(fd)


def _summary(size: int, samples: list[float]) -> dict:
    mean = statistics.mean(samples)
    return {"bytes": size, "median_latency_seconds": statistics.median(samples),
            "mean_latency_seconds": mean,
            "stddev_latency_seconds": statistics.stdev(samples) if len(samples) > 1 else 0,
            "effective_MBps_median": size / statistics.median(samples) / 1e6,
            "effective_GBps_median": size / statistics.median(samples) / 1e9,
            "samples_seconds": samples}


def run(root: Path, output_dir: Path, repeats: int = 7) -> dict:
    if not root.is_dir() or not os.access(root, os.W_OK):
        raise RuntimeError(f"Storage volume is not mounted and writable: {root}")
    file_path = root / f".modelvm-storage-bench-{os.getpid()}.bin"
    output_dir.mkdir(parents=True, exist_ok=True)
    disk_before = {"total": os.statvfs(root).f_blocks * os.statvfs(root).f_frsize,
                   "available": os.statvfs(root).f_bavail * os.statvfs(root).f_frsize}
    try:
        with file_path.open("wb") as stream:
            try:
                import fcntl
                fcntl.fcntl(stream.fileno(), getattr(fcntl, "F_NOCACHE", 48), 1)
            except (ImportError, OSError):
                pass
            for _ in range(SCRATCH_BYTES // (4 << 20)):
                stream.write(os.urandom(4 << 20))
            stream.flush()
            os.fsync(stream.fileno())
        rows = []
        next_offset = 0
        for size in SIZES:
            samples = _samples_sequential(file_path, size, repeats, next_offset)
            rows.append(_summary(size, samples))
            next_offset += size * repeats
        concurrent = []
        total = 256 << 20
        for i in range(repeats):
            duration = _concurrent_sample(file_path, total, next_offset + i * total)
            concurrent.append({"bytes": total, "workers": 4,
                               "latency_seconds": duration,
                               "effective_MBps": total / duration / 1e6,
                               "effective_GBps": total / duration / 1e9})
        doc = {"volume": str(root), "temporary_payload_bytes": file_path.stat().st_size,
               "cache_control": "F_NOCACHE applied before writing and reading; unique 6 GiB payload and non-repeating read regions",
               "iterations_per_size": repeats, "sequential": rows,
               "concurrent_4way": {"samples": concurrent,
                   "median_effective_MBps": statistics.median(
                       sample["effective_MBps"] for sample in concurrent),
                   "median_effective_GBps": statistics.median(
                       sample["effective_GBps"] for sample in concurrent)},
               "disk_before": disk_before}
        (output_dir / "sandisk_benchmark.json").write_text(json.dumps(doc, indent=2) + "\n")
        with (output_dir / "sandisk_benchmark.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                "bytes", "median_latency_seconds", "mean_latency_seconds",
                "stddev_latency_seconds", "effective_MBps_median",
                "effective_GBps_median"])
            writer.writeheader()
            writer.writerows({key: row[key] for key in writer.fieldnames} for row in rows)
        return doc
    finally:
        try:
            file_path.unlink()
        except FileNotFoundError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/Volumes/SanDISK/modelvm/temp"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/storage"))
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.output_dir, args.repeats), indent=2))


if __name__ == "__main__":
    main()
