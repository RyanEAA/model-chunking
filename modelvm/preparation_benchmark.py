"""Compare serial MLX readiness with worker-prepared arrays on four real blocks."""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from pathlib import Path

import torch

from .backend_benchmark import (
    _estimate_mlx_reload_costs, _run_mlx_pipeline, _run_mlx_vm,
    _select_mlx_pins,
)
from .format import PackedModel, pack_state_dict
from .multiblock_benchmark import _stack
from .transformer_benchmark import EventLog, TransformerBlockRunner, _new_stats


def run(*, passes=20, hidden=512, blocks=4, chunk_kb=1024, hot_mb=8,
        distances=(0, 1, 2, 3, 4, 6, 8), output=Path("results/mlx_preparation")):
    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable")
    import mlx.core as mx  # noqa: F401

    state, operations, model_bytes = _stack(hidden, blocks, chunk_kb * 1024)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="modelvm-mlx-prep-") as temp:
        root = Path(temp) / "stack.mvm"
        pack_state_dict(state, root, chunk_size_bytes=chunk_kb * 1024,
                        compression_level=1)
        del state
        packed = PackedModel(root)
        runner = TransformerBlockRunner(hidden, torch.device("mps"))
        host = {name: packed.load_tensor(name) for name in packed.tensor_names()}
        mps = {name: tensor.to("mps") for name, tensor in host.items()}
        del host
        torch.mps.synchronize()
        runner.hot_cache.configure(0)
        for _ in range(2):
            runner.reset()
            for op in operations:
                runner.execute(op, {}, EventLog(), -1, _new_stats(),
                               preloaded_mps={name: mps[name] for name in op.parameters})
        runner.reset()
        for op in operations:
            runner.execute(op, {}, EventLog(), -1, _new_stats(),
                           preloaded_mps={name: mps[name] for name in op.parameters})
        reference = runner.output()
        input_cpu = runner.input_cpu.clone()
        del runner, mps
        torch.mps.empty_cache()

        manifest = packed.manifest
        sizes = {name: spec["original_size"] for name, spec in manifest["tensors"].items()}
        _, events = _run_mlx_vm(root, operations, hidden, input_cpu, 2,
                                reference, 0, 0, set(), policy="lru")
        costs = _estimate_mlx_reload_costs(events.events, manifest, 2)
        results = []
        for fraction in (.25, .5):
            budget = int(model_bytes * fraction)
            reuse = {name: sum(name in op.parameters for op in operations) * passes
                     for name in sizes}
            policy = "cyclic_residency" if fraction == .25 else "reload_cost_residency"
            pins = _select_mlx_pins(policy, list(sizes), sizes, budget, costs, reuse)
            distances_to_run = sorted(set((0, 2, 4, 8, *distances)))
            for distance in distances_to_run:
                for array_worker in (False, True):
                    row, trace = _run_mlx_pipeline(
                        root, operations, hidden, input_cpu, passes, reference,
                        budget, hot_mb * 1024**2, pins, costs, distance,
                        array_prefetch=array_worker)
                    prep_events = [event for event in trace.events
                                   if event["stage"] in {"storage_read", "decompression",
                                                        "tensor_reconstruction",
                                                        "mlx_array_ready"}]
                    compute_events = [event for event in trace.events
                                      if event["stage"] == "transformer_compute"]
                    prep_total = sum(event["duration_seconds"] for event in prep_events)
                    overlap = row["preparation_compute_overlap_seconds"]
                    results.append({
                        "warm_fraction": fraction, "policy": policy,
                        "distance_operations": distance,
                        "array_prepared_on_worker": array_worker,
                        "steady_ms": row["steady_ms"], "first_ms": row["first_ms"],
                        "steady_pass_samples_ms": row["pass_latencies_ms"][1:],
                        "exposed_reload_ms_per_steady_pass": row[
                            "exposed_reload_ms_per_steady_pass"],
                        "parameter_wait_fraction": row[
                            "exposed_reload_ms_per_steady_pass"] /
                            max(1e-9, row["steady_ms"]),
                        "read_seconds": row["read_wait_seconds"],
                        "decompression_seconds": row["decompression_wait_seconds"],
                        "reconstruction_seconds": row["tensor_reconstruction_seconds"],
                        "mlx_array_prepare_seconds": row["mlx_array_prefetch_seconds"],
                        "serial_mlx_materialization_seconds": row[
                            "mlx_materialization_seconds"],
                        "preparation_compute_overlap_seconds": overlap,
                        "preparation_overlap_fraction": overlap / max(1e-12, prep_total),
                        "compute_event_count": len(compute_events),
                        "prepared_array_event_count": sum(
                            event.get("prepared_on_worker", False) for event in trace.events),
                        "prefetch_bytes": row["prefetched_bytes"],
                        "prefetch_byte_efficiency": row["prefetch_byte_efficiency"],
                        "decompressions": row["decompressions"],
                        "warm_peak_bytes": row["warm_peak_bytes"],
                        "unique_parameter_residency_peak_bytes": row[
                            "unique_parameter_residency_peak_bytes"],
                        "output_correct": row["same_output_as_reference"],
                        "pipeline_trace": trace.events,
                    })
        document = {"configuration": {"hidden": hidden, "blocks": blocks,
                                      "passes": passes, "dtype": "float16",
                                      "model_parameter_bytes": model_bytes,
                                      "total_hot_warm_limit_bytes": hot_mb * 1024**2,
                                      "async_mlx_calls_are_experimental_public_api": True},
                    "results": results}
        path = output / "mlx_preparation.json"
        path.write_text(json.dumps(document, indent=2) + "\n")
        return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--chunk-kb", type=int, default=1024)
    parser.add_argument("--hot-mb", type=int, default=8)
    parser.add_argument("--distances", type=int, nargs="+", default=[0, 1, 2, 3, 4, 6, 8])
    parser.add_argument("--output", type=Path, default=Path("results/mlx_preparation"))
    args = parser.parse_args()
    result = run(**vars(args))
    print(json.dumps([{
        "warm": row["warm_fraction"], "distance": row["distance_operations"],
        "async_array": row["array_prepared_on_worker"],
        "steady_ms": row["steady_ms"], "wait_ms": row["exposed_reload_ms_per_steady_pass"],
        "overlap": row["preparation_overlap_fraction"],
    } for row in result["results"]], indent=2))


if __name__ == "__main__":
    main()
