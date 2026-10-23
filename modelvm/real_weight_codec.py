"""Lossless codec delivery measurements using initialized transformer weights."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
import zlib
from pathlib import Path

import torch

from .compression.benchmark import _codecs
from .transformer_benchmark import make_block_weights


def run(*, repeats=5, storage_gbps=2.5,
        output=Path("results/real_weight_codecs")):
    state = make_block_weights(512)
    raw = b"".join(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                   for value in state.values())
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, (encode, decode) in _codecs().items():
        encoded = encode(raw)
        if decode(encoded) != raw:
            raise ValueError(f"lossless round trip failed for {name}")
        encode_samples, decode_samples = [], []
        for _ in range(repeats):
            began = time.perf_counter()
            encoded = encode(raw)
            encode_samples.append(time.perf_counter() - began)
        for _ in range(repeats):
            began = time.perf_counter()
            restored = decode(encoded)
            decode_samples.append(time.perf_counter() - began)
            if restored != raw:
                raise ValueError(f"lossless round trip failed for {name}")
        compressed_size = len(encoded)
        decode_median = statistics.median(decode_samples)
        storage_seconds = compressed_size / (storage_gbps * 1e9)
        delivery_seconds = storage_seconds + decode_median
        rows.append({
            "codec": name, "original_bytes": len(raw),
            "compressed_bytes": compressed_size,
            "compression_ratio": len(raw) / compressed_size,
            "compression_GBps_median": len(raw) /
                max(statistics.median(encode_samples), 1e-12) / 1e9,
            "decompression_GBps_median": len(raw) / max(decode_median, 1e-12) / 1e9,
            "storage_GBps_assumed": storage_gbps,
            "storage_time_ms": storage_seconds * 1000,
            "decompression_time_ms": decode_median * 1000,
            "delivery_time_ms": delivery_seconds * 1000,
            "effective_delivery_GBps": len(raw) / max(delivery_seconds, 1e-12) / 1e9,
            "compression_samples_ms": [value * 1000 for value in encode_samples],
            "decompression_samples_ms": [value * 1000 for value in decode_samples],
            "exact_bytes_verified": True,
        })
    rows.sort(key=lambda row: row["effective_delivery_GBps"], reverse=True)
    doc = {"configuration": {"hidden": 512, "blocks": 1, "dtype": "float16",
                              "repeats": repeats, "storage_gbps_assumed": storage_gbps,
                              "transforms": ["raw"]}, "results": rows}
    (output / "real_weight_codecs.json").write_text(json.dumps(doc, indent=2) + "\n")
    with (output / "real_weight_codecs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--storage-gbps", type=float, default=2.5)
    parser.add_argument("--output", type=Path, default=Path("results/real_weight_codecs"))
    args = parser.parse_args()
    document = run(**vars(args))
    print(json.dumps(document["results"], indent=2))


if __name__ == "__main__":
    main()
