"""Profile per-tensor reload components for the four-block MLX reference path."""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import torch

from .backend_benchmark import _estimate_exposed_reload_costs, _estimate_mlx_reload_costs, _run_mlx_vm
from .format import PackedModel, pack_state_dict
from .multiblock_benchmark import _stack
from .transformer_benchmark import EventLog, TransformerBlockRunner, _new_stats


def run(*, hidden=512, blocks=4, chunk_kb=1024, probe_passes=3,
        prefetch_distance=4, output=Path("results/mlx_reload_profile")):
    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable")
    import mlx.core as mx  # noqa: F401
    state, operations, model_bytes = _stack(hidden, blocks, chunk_kb * 1024)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="modelvm-reload-profile-") as temp:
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
        reference, input_cpu = runner.output(), runner.input_cpu.clone()
        del runner, mps
        torch.mps.empty_cache()

        _, log = _run_mlx_vm(root, operations, hidden, input_cpu, probe_passes,
                             reference, 0, 0, set(), policy="lru")
        reload_costs = _estimate_mlx_reload_costs(
            log.events, packed.manifest, probe_passes)
        exposed = _estimate_exposed_reload_costs(
            reload_costs, operations, log.events, prefetch_distance)
        tensor_specs = packed.manifest["tensors"]
        operation_for = {name: op.name for op in operations for name in op.parameters}
        measured = {}
        for event in log.events:
            name = event.get("tensor")
            if not name:
                continue
            item = measured.setdefault(name, {"reconstruction_seconds": 0.0,
                                              "mlx_array_seconds": 0.0})
            if event["stage"] == "tensor_reconstruction":
                item["reconstruction_seconds"] += event["duration_seconds"]
            elif event["stage"] == "mps_materialization":
                item["mlx_array_seconds"] += event["duration_seconds"]
        compute = {}
        for event in log.events:
            if event["stage"] == "transformer_compute":
                compute.setdefault(event["operation"], []).append(event["duration_seconds"])
        mean_compute = {name: sum(values) / len(values) for name, values in compute.items()}
        rows = []
        for name, cost in reload_costs.items():
            size = tensor_specs[name]["original_size"]
            rows.append({
                "tensor": name, "operation_group": operation_for.get(name),
                "parameter_bytes": size, "reload_cost_ms_per_use": cost * 1000,
                "exposed_cost_ms_estimate": exposed[name] * 1000,
                "reload_cost_ms_per_mib": cost * 1000 / max(size / 1024**2, 1e-9),
                "exposed_cost_ms_per_mib": exposed[name] * 1000 / max(size / 1024**2, 1e-9),
                "reconstruction_ms_total_probe": measured.get(name, {}).get(
                    "reconstruction_seconds", 0.0) * 1000,
                "mlx_array_ms_total_probe": measured.get(name, {}).get(
                    "mlx_array_seconds", 0.0) * 1000,
                "average_operation_compute_ms": mean_compute.get(
                    operation_for.get(name), 0.0) * 1000,
                "next_use_operations": len(operations),
                "probe_passes": probe_passes,
            })
        rows.sort(key=lambda row: row["exposed_cost_ms_per_mib"], reverse=True)
        document = {
            "configuration": {"hidden": hidden, "blocks": blocks,
                              "chunk_kb": chunk_kb, "dtype": "float16",
                              "parameter_bytes": model_bytes,
                              "prefetch_distance_used_for_exposure_estimate": prefetch_distance,
                              "exposure_estimate": "measured reload cost minus compute in the preceding lookahead window; floor at zero"},
            "aggregate_stage_totals_seconds": {
                stage: sum(event["duration_seconds"] for event in log.events
                           if event["stage"] == stage)
                for stage in ("storage_read", "decompression", "tensor_reconstruction",
                              "mps_materialization", "transformer_compute")},
            "top_reload_bottlenecks": rows,
        }
        (output / "reload_profile.json").write_text(json.dumps(document, indent=2) + "\n")
        with (output / "reload_profile.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--chunk-kb", type=int, default=1024)
    parser.add_argument("--probe-passes", type=int, default=3)
    parser.add_argument("--prefetch-distance", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("results/mlx_reload_profile"))
    args = parser.parse_args()
    document = run(**vars(args))
    print(json.dumps({"stages_seconds": document["aggregate_stage_totals_seconds"],
                      "top_tensors": document["top_reload_bottlenecks"][:10]}, indent=2))


if __name__ == "__main__":
    main()
