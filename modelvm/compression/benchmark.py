"""Codec delivery benchmarks. Optional codecs are skipped if not installed."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
import zlib
from pathlib import Path
from typing import Callable


def _byte_shuffle(data: bytes, word: int = 4) -> bytes:
    if len(data) % word:
        raise ValueError("byte shuffle requires an integral number of words")
    n = len(data) // word
    return b"".join(data[offset::word] for offset in range(word)) if n else b""


def _byte_unshuffle(data: bytes, word: int = 4) -> bytes:
    if len(data) % word:
        raise ValueError("byte unshuffle requires an integral number of words")
    n = len(data) // word
    out = bytearray(len(data))
    for byte_index in range(word):
        out[byte_index::word] = data[byte_index * n:(byte_index + 1) * n]
    return bytes(out)


def _xor_prev(data: bytes, word: int = 4) -> bytes:
    if len(data) % word:
        raise ValueError("xor-prev requires an integral number of words")
    out = bytearray(len(data))
    previous = bytes(word)
    for offset in range(0, len(data), word):
        current = data[offset:offset + word]
        out[offset:offset + word] = bytes(a ^ b for a, b in zip(current, previous))
        previous = current
    return bytes(out)


def _xor_prev_decode(data: bytes, word: int = 4) -> bytes:
    if len(data) % word:
        raise ValueError("xor-prev requires an integral number of words")
    out = bytearray(len(data))
    previous = bytes(word)
    for offset in range(0, len(data), word):
        encoded = data[offset:offset + word]
        current = bytes(a ^ b for a, b in zip(encoded, previous))
        out[offset:offset + word] = current
        previous = current
    return bytes(out)


def _bit_shuffle(data: bytes, word: int = 4) -> bytes:
    import numpy as np
    if len(data) % (word * 8):
        raise ValueError("bit shuffle requires a multiple of eight words")
    n = len(data) // word
    if n == 0:
        return b""
    raw = np.frombuffer(data, dtype=np.uint8).reshape(n, word)
    bits = np.unpackbits(raw, axis=1, bitorder="little")
    return np.packbits(bits.T, axis=1, bitorder="little").tobytes()


def _bit_unshuffle(data: bytes, word: int = 4) -> bytes:
    import numpy as np
    if len(data) % (word * 8):
        raise ValueError("bit unshuffle requires a multiple of eight words")
    n = len(data) // word
    if n == 0:
        return b""
    planes = np.frombuffer(data, dtype=np.uint8).reshape(word * 8, (n + 7) // 8)
    bits = np.unpackbits(planes, axis=1, bitorder="little")[:, :n].T
    return np.packbits(bits, axis=1, bitorder="little").tobytes()


TRANSFORMS: dict[str, tuple[Callable[[bytes], bytes], Callable[[bytes], bytes]]] = {
    "raw": (lambda data: data, lambda data: data),
    "byte_shuffle": (_byte_shuffle, _byte_unshuffle),
    "xor_prev": (_xor_prev, _xor_prev_decode),
    "bit_shuffle": (_bit_shuffle, _bit_unshuffle),
}


def _codecs():
    codecs = {"zlib": (lambda data: zlib.compress(data, 6), zlib.decompress)}
    try:
        import lz4.block
        codecs["lz4"] = (lambda data: lz4.block.compress(data, store_size=True),
                          lambda data: lz4.block.decompress(data))
    except ImportError:
        pass
    try:
        import zstandard
        codecs["zstd-1"] = (lambda data: zstandard.ZstdCompressor(level=1).compress(data),
                            lambda data: zstandard.ZstdDecompressor().decompress(data))
        codecs["zstd-3"] = (lambda data: zstandard.ZstdCompressor(level=3).compress(data),
                            lambda data: zstandard.ZstdDecompressor().decompress(data))
    except ImportError:
        pass
    return codecs


def make_payload(size_bytes: int, seed: int = 7) -> bytes:
    """Make reproducible float-like bytes with moderate local correlation."""
    rng = random.Random(seed)
    words = bytearray(size_bytes - size_bytes % 4)
    state = 0
    for offset in range(0, len(words), 4):
        state = (state + rng.randrange(-20, 21)) & 0xFFFFFFFF
        words[offset:offset + 4] = state.to_bytes(4, "little")
    return bytes(words)


def benchmark_payload(payload: bytes, storage_bandwidth_gbps: float = 2.5,
                      repeats: int = 2) -> list[dict]:
    results = []
    storage_bps = storage_bandwidth_gbps * 1e9
    for transform_name, (encode_transform, decode_transform) in TRANSFORMS.items():
        try:
            transformed = encode_transform(payload)
        except ValueError:
            continue
        except ImportError:
            continue
        for codec_name, (compress, decompress) in _codecs().items():
            t0 = time.perf_counter()
            encoded = None
            for _ in range(repeats):
                encoded = compress(encode_transform(payload))
            comp_elapsed = time.perf_counter() - t0
            assert encoded is not None
            t0 = time.perf_counter()
            decoded = None
            for _ in range(repeats):
                decoded = decode_transform(decompress(encoded))
            decomp_elapsed = time.perf_counter() - t0
            if decoded != payload:
                raise ValueError(f"round-trip failure: {transform_name}+{codec_name}")
            original_size = len(payload)
            comp_size = len(encoded)
            comp_bps = original_size * repeats / comp_elapsed
            decomp_bps = original_size * repeats / decomp_elapsed
            storage_time = comp_size / storage_bps
            decode_time = original_size / decomp_bps
            delivery = storage_time + decode_time
            results.append({
                "transform": transform_name,
                "codec": codec_name,
                "original_bytes": original_size,
                "compressed_bytes": comp_size,
                "compression_ratio": original_size / comp_size,
                "compression_MBps": comp_bps / 1e6,
                "decompression_MBps": decomp_bps / 1e6,
                "storage_bandwidth_GBps_assumed": storage_bandwidth_gbps,
                "storage_time_seconds": storage_time,
                "decompression_time_seconds": decode_time,
                "delivery_time_seconds": delivery,
                "effective_delivery_GBps": original_size / delivery / 1e9,
                "verified": True,
            })
    return sorted(results, key=lambda row: row["effective_delivery_GBps"], reverse=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--size-mb", type=int, default=16)
    parser.add_argument("--storage-gbps", type=float, default=2.5)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    results = benchmark_payload(make_payload(args.size_mb * 1024 * 1024), args.storage_gbps, args.repeats)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "compression_results.json").write_text(json.dumps(results, indent=2) + "\n")
    with (args.output_dir / "compression_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]) if results else [])
        if results:
            writer.writeheader()
            writer.writerows(results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
