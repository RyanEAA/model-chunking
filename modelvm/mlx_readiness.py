"""Measure supported host-buffer to MLX-array readiness paths on real weights."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from .multiblock_benchmark import _stack


def benchmark_readiness(*, repeats=20, output_dir=Path("results/mlx_readiness")):
    import mlx.core as mx

    state, _, _ = _stack(512, 1, 1024 * 1024)
    weight = lambda name: state["block000." + name]
    selected = {
        "qkv_projection": ("q.weight", weight("q.weight")),
        "attention_output": ("o.weight", weight("o.weight")),
        "mlp_gate": ("gate.weight", weight("gate.weight")),
        "mlp_up": ("up.weight", weight("up.weight")),
        "mlp_down": ("down.weight", weight("down.weight")),
        "norm": ("norm1.weight", weight("norm1.weight")),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    def source_view(tensor):
        return tensor.detach().numpy()

    for label, (tensor_name, tensor) in selected.items():
        source = source_view(tensor)
        expected = source.tobytes()
        variants = {
            "numpy_view": lambda reusable: source,
            "contiguous_numpy": lambda reusable: np.ascontiguousarray(source),
            "preallocated_numpy_copy": lambda reusable: (
                np.copyto(reusable, source) or reusable),
            "memoryview_numpy_view": lambda reusable: np.frombuffer(
                memoryview(source).cast("B"), dtype=source.dtype).reshape(source.shape),
        }
        reusable = np.empty_like(source)
        for variant, make_view in variants.items():
            view_samples, build_samples, eval_samples, sync_samples, total_samples = [], [], [], [], []
            array_bytes = []
            for iteration in range(repeats + 2):
                before = time.perf_counter()
                host_view = make_view(reusable)
                view_ready = time.perf_counter()
                arr = mx.array(host_view)
                array_created = time.perf_counter()
                mx.eval(arr)
                evaluated = time.perf_counter()
                mx.synchronize()
                ended = time.perf_counter()
                if iteration >= 2:
                    view_samples.append((view_ready - before) * 1000)
                    build_samples.append((array_created - view_ready) * 1000)
                    eval_samples.append((evaluated - array_created) * 1000)
                    sync_samples.append((ended - evaluated) * 1000)
                    total_samples.append((ended - before) * 1000)
                    array_bytes.append(int(mx.get_active_memory()))
                if np.asarray(arr).tobytes() != expected:
                    raise AssertionError(f"array content mismatch for {tensor_name}/{variant}")
                del arr, host_view
            rows.append({
                "tensor": tensor_name, "operation_group": label,
                "shape": list(tensor.shape), "dtype": str(tensor.dtype),
                "parameter_bytes": tensor.numel() * tensor.element_size(),
                "path": variant, "repeats": repeats,
                "host_view_ms_median": statistics.median(view_samples),
                "array_construction_ms_median": statistics.median(build_samples),
                "evaluation_ms_median": statistics.median(eval_samples),
                "synchronize_ms_median": statistics.median(sync_samples),
                "total_readiness_ms_median": statistics.median(total_samples),
                "total_readiness_ms_mean": statistics.mean(total_samples),
                "total_readiness_ms_stdev": statistics.stdev(total_samples),
                "mlx_active_bytes_after": max(array_bytes),
                "exact_bytes_verified": True,
                "allocation_count": None,
            })

    # Batch construction shows whether fewer Python/API boundaries help.
    batch_tensors = [weight(name).detach().numpy() for name in
                     ("q.weight", "k.weight", "v.weight", "o.weight",
                      "gate.weight", "up.weight", "down.weight")]
    batch_samples = []
    for i in range(repeats + 2):
        started = time.perf_counter()
        arrays = [mx.array(value) for value in batch_tensors]
        built = time.perf_counter()
        mx.eval(*arrays)
        evaluated = time.perf_counter()
        mx.synchronize()
        ended = time.perf_counter()
        if i >= 2:
            batch_samples.append({"construction_ms": (built - started) * 1000,
                                  "evaluation_ms": (evaluated - built) * 1000,
                                  "total_ms": (ended - started) * 1000})
        del arrays
    document = {
        "configuration": {"hidden": 512, "blocks": 1, "dtype": "float16",
                          "warmup_repetitions": 2, "measured_repetitions": repeats},
        "paths": rows,
        "batch_seven_weight_arrays": {
            "samples": batch_samples,
            "construction_ms_median": statistics.median(
                r["construction_ms"] for r in batch_samples),
            "evaluation_ms_median": statistics.median(
                r["evaluation_ms"] for r in batch_samples),
            "total_ms_median": statistics.median(r["total_ms"] for r in batch_samples),
        },
        "limitations": [
            "MLX public mx.array path is used; no private storage APIs or unsafe buffer aliasing.",
            "A NumPy view or memoryview is a host-side view only; mx.array ownership/copy behavior is measured rather than assumed.",
            "MLX does not expose a supported API in this benchmark for replacing an existing array's backing storage.",
            "MLX allocation count is not exposed; active memory is recorded as a proxy.",
        ],
    }
    json_path = output_dir / "readiness.json"
    json_path.write_text(json.dumps(document, indent=2) + "\n")
    csv_path = output_dir / "readiness.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=Path("results/mlx_readiness"))
    args = parser.parse_args()
    document = benchmark_readiness(**vars(args))
    print(json.dumps({row["operation_group"] + "/" + row["path"]:
                      row["total_readiness_ms_median"]
                      for row in document["paths"]}, indent=2))


if __name__ == "__main__":
    main()
