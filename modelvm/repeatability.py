"""Independent repeated-run confidence measurements for the MLX frontier."""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import torch

from .backend_benchmark import (
    _estimate_mlx_reload_costs, _run_mlx_airllm, _run_mlx_pipeline,
    _run_mlx_resident, _run_mlx_vm, _select_mlx_pins,
)
from .format import PackedModel, pack_state_dict
from .multiblock_benchmark import _pinned_names, _stack
from .transformer_benchmark import EventLog, TransformerBlockRunner, _new_stats, _operations


def _summary(samples):
    return {
        "samples_ms": samples,
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "stdev_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def run_repeatability(*, repeats=5, passes=20, hidden=512, blocks=4,
                      chunk_kb=1024, hot_mb=8,
                      output=Path("results/backend_partial_warm/repeatability.json")):
    """Run fresh ModelVM cache/backend instances against one exact packed model."""
    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable")
    import mlx.core as mx
    if mx is None:  # pragma: no cover - importing MLX is the availability check
        raise RuntimeError("MLX is unavailable")

    state, operations, model_bytes = _stack(hidden, blocks, chunk_kb * 1024)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="modelvm-repeatability-") as temp:
        root = Path(temp) / "stack.mvm"
        pack_state_dict(state, root, chunk_size_bytes=chunk_kb * 1024,
                        compression_level=1)
        del state
        packed = PackedModel(root)
        runner = TransformerBlockRunner(hidden, torch.device("mps"))
        cpu = {name: packed.load_tensor(name) for name in packed.tensor_names()}
        mps = {name: value.to("mps") for name, value in cpu.items()}
        del cpu
        torch.mps.synchronize()
        runner.hot_cache.configure(0)
        for _ in range(2):
            runner.reset()
            for operation in operations:
                runner.execute(operation, {}, EventLog(), -1, _new_stats(),
                               preloaded_mps={n: mps[n] for n in operation.parameters})
        runner.reset()
        for operation in operations:
            runner.execute(operation, {}, EventLog(), -1, _new_stats(),
                           preloaded_mps={n: mps[n] for n in operation.parameters})
        torch_reference = runner.output()
        input_cpu = runner.input_cpu.clone()
        del runner, mps
        torch.mps.empty_cache()

        sizes = {name: spec["original_size"]
                 for name, spec in packed.manifest["tensors"].items()}
        probe_passes = min(3, max(2, passes))
        _, probe_events = _run_mlx_vm(root, operations, hidden, input_cpu,
                                      probe_passes, torch_reference, 0, 0, set(),
                                      policy="lru")
        reload_costs = _estimate_mlx_reload_costs(
            probe_events.events, packed.manifest, probe_passes)
        reuse = {name: sum(name in op.parameters for op in operations)
                 for name in sizes}
        cases = [
            ("warm_25_best_pipeline", .25, "cyclic_residency", 4, "pipeline"),
            ("warm_50_best_pipeline", .50, "reload_cost_residency", 8, "pipeline"),
            ("warm_75_pipeline", .75, "reload_cost_residency", 6, "pipeline"),
            ("warm_100_serial", 1.0, "reload_cost_residency", 0, "serial"),
        ]
        results = {}
        for label, fraction, policy, distance, mode in cases:
            budget = int(model_bytes * fraction)
            pins = (_select_mlx_pins(policy, list(sizes), sizes, budget,
                                     reload_costs, reuse)
                    if fraction < 1 else set(sizes))
            steady, first = [], []
            detail = []
            for replicate in range(repeats):
                started = time.perf_counter()
                if mode == "pipeline":
                    row, _ = _run_mlx_pipeline(
                        root, operations, hidden, input_cpu, passes,
                        torch_reference, budget, hot_mb * 1024**2, pins,
                        reload_costs, distance)
                else:
                    row, _ = _run_mlx_vm(
                        root, operations, hidden, input_cpu, passes,
                        torch_reference, budget, hot_mb * 1024**2, pins,
                        policy=policy, reload_costs=reload_costs)
                elapsed = time.perf_counter() - started
                steady.append(float(row["steady_ms"]))
                first.append(float(row["first_ms"]))
                detail.append({"replicate": replicate + 1,
                               "steady_ms": row["steady_ms"],
                               "first_ms": row["first_ms"],
                               "exposed_reload_ms_per_steady_pass": row.get(
                                   "exposed_reload_ms_per_steady_pass"),
                               "parameter_wait_fraction": row.get("parameter_wait_fraction"),
                               "decompressions": row["decompressions"],
                               "warm_peak_bytes": row["warm_peak_bytes"],
                               "wall_seconds": elapsed})
            results[label] = {
                "warm_fraction": fraction, "policy": policy,
                "prefetch_distance": distance, "repeats": repeats,
                "steady": _summary(steady), "first_pass": _summary(first),
                "replicates": detail,
            }

        # Baselines are also recreated independently per replicate. MLX arrays
        # from one result are released before beginning the next run.
        for label, function in (("airllm_style", _run_mlx_airllm),
                                ("resident_mlx", _run_mlx_resident)):
            steady, first, detail = [], [], []
            for replicate in range(repeats):
                row = function(root, operations, hidden, input_cpu, passes,
                               torch_reference)
                steady.append(float(row["steady_ms"]))
                first.append(float(row["first_ms"]))
                detail.append({"replicate": replicate + 1,
                               "steady_ms": row["steady_ms"],
                               "first_ms": row["first_ms"]})
            results[label] = {"repeats": repeats, "steady": _summary(steady),
                              "first_pass": _summary(first), "replicates": detail}

        document = {
            "configuration": {"hidden": hidden, "blocks": blocks,
                              "passes_per_replicate": passes,
                              "independent_repeats": repeats,
                              "dtype": "float16", "model_parameter_bytes": model_bytes,
                              "hot_budget_bytes": hot_mb * 1024**2,
                              "same_packed_parameters_and_input": True},
            "cases": results,
            "note": "Each replicate creates a fresh residency/runtime; MLX process allocator may retain reusable allocations.",
        }
        output.write_text(json.dumps(document, indent=2) + "\n")
        return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--passes", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--chunk-kb", type=int, default=1024)
    parser.add_argument("--hot-mb", type=int, default=8)
    parser.add_argument("--output", type=Path,
                        default=Path("results/backend_partial_warm/repeatability.json"))
    args = parser.parse_args()
    result = run_repeatability(**vars(args))
    print(json.dumps({name: case["steady"] for name, case in result["cases"].items()},
                     indent=2))


if __name__ == "__main__":
    main()
