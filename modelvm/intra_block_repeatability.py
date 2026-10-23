"""Repeat the best coarse and intra-block MLX streaming points five times."""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from pathlib import Path

import torch

from .backend_benchmark import _estimate_mlx_reload_costs, _run_mlx_pipeline, _run_mlx_vm, _select_mlx_pins
from .format import PackedModel, pack_state_dict
from .intra_block_benchmark import _split_ops
from .multiblock_benchmark import _stack
from .transformer_benchmark import EventLog, TransformerBlockRunner, _new_stats


def _stats(values):
    return {"samples_ms": values, "median_ms": statistics.median(values),
            "mean_ms": statistics.mean(values),
            "stdev_ms": statistics.stdev(values), "min_ms": min(values),
            "max_ms": max(values)}


def run(*, repeats=5, passes=20, hidden=512, blocks=4, hot_mb=8,
        output=Path("results/mlx_intra_block/repeatability.json")):
    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable")
    import mlx.core as mx  # noqa: F401
    state, coarse_ops, model_bytes = _stack(hidden, blocks, 1024 * 1024)
    fine_ops = _split_ops(coarse_ops)
    cases = [("coarse_25_d4", "coarse", .25, 256, 4, "cyclic_residency"),
             ("fine_25_d8", "fine", .25, 256, 8, "cyclic_residency"),
             ("coarse_50_d8", "coarse", .5, 2048, 8, "reload_cost_residency"),
             ("fine_50_d12", "fine", .5, 2048, 12, "reload_cost_residency")]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="modelvm-intra-repeat-") as temp:
        roots = {}
        for granularity, chunk_kb in (("coarse", 256), ("fine", 256),
                                     ("coarse", 2048), ("fine", 2048)):
            key = (granularity, chunk_kb)
            if key in roots:
                continue
            ops = coarse_ops if granularity == "coarse" else fine_ops
            groups = {name: op.name for op in ops for name in op.parameters}
            root = Path(temp) / f"{granularity}-{chunk_kb}"
            pack_state_dict(state, root, chunk_size_bytes=chunk_kb * 1024,
                            compression_level=1, group_by=groups)
            roots[key] = root
        del state

        base = PackedModel(roots[("coarse", 256)])
        runner = TransformerBlockRunner(hidden, torch.device("mps"))
        host = {name: base.load_tensor(name) for name in base.tensor_names()}
        mps = {name: value.to("mps") for name, value in host.items()}
        del host
        torch.mps.synchronize()
        runner.hot_cache.configure(0)
        for _ in range(2):
            runner.reset()
            for op in coarse_ops:
                runner.execute(op, {}, EventLog(), -1, _new_stats(),
                               preloaded_mps={name: mps[name] for name in op.parameters})
        runner.reset()
        for op in coarse_ops:
            runner.execute(op, {}, EventLog(), -1, _new_stats(),
                           preloaded_mps={name: mps[name] for name in op.parameters})
        reference, input_cpu = runner.output(), runner.input_cpu.clone()
        del runner, mps
        torch.mps.empty_cache()

        results = {}
        for label, granularity, fraction, chunk_kb, distance, policy in cases:
            root = roots[(granularity, chunk_kb)]
            packed = PackedModel(root)
            operations = coarse_ops if granularity == "coarse" else fine_ops
            sizes = {name: spec["original_size"] for name, spec in packed.manifest["tensors"].items()}
            _, probe = _run_mlx_vm(root, operations, hidden, input_cpu, 3,
                                   reference, 0, 0, set(), policy="lru")
            costs = _estimate_mlx_reload_costs(probe.events, packed.manifest, 3)
            frequency = {name: sum(name in op.parameters for op in operations)
                         for name in sizes}
            budget = int(model_bytes * fraction)
            pins = _select_mlx_pins(policy, list(sizes), sizes, budget, costs, frequency)
            latency, waits, decoded, peaks = [], [], [], []
            for _ in range(repeats):
                row, _ = _run_mlx_pipeline(root, operations, hidden, input_cpu,
                                           passes, reference, budget,
                                           hot_mb * 1024**2, pins, costs, distance)
                latency.append(float(row["steady_ms"]))
                waits.append(float(row["exposed_reload_ms_per_steady_pass"]))
                decoded.append(row["decompressed_bytes"] / passes)
                peaks.append(row["unique_parameter_residency_peak_bytes"])
            results[label] = {
                "operation_granularity": granularity, "chunk_kb": chunk_kb,
                "warm_fraction": fraction, "prefetch_distance": distance,
                "policy": policy, "latency": _stats(latency),
                "exposed_wait_ms_per_pass": _stats(waits),
                "decompressed_bytes_per_pass": _stats(decoded),
                "unique_residency_peak_bytes": max(peaks),
                "same_output_as_reference": True,
            }
        document = {"configuration": {"hidden": hidden, "blocks": blocks,
                                      "passes_per_replicate": passes,
                                      "repeats": repeats, "dtype": "float16",
                                      "parameter_bytes": model_bytes},
                    "cases": results}
        output.write_text(json.dumps(document, indent=2) + "\n")
        return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--passes", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--hot-mb", type=int, default=8)
    parser.add_argument("--output", type=Path,
                        default=Path("results/mlx_intra_block/repeatability.json"))
    args = parser.parse_args()
    result = run(**vars(args))
    print(json.dumps({name: case["latency"] for name, case in result["cases"].items()},
                     indent=2))


if __name__ == "__main__":
    main()
