"""Compare current operation groups with per-projection MLX streaming."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import torch

from .backend_benchmark import (
    _estimate_mlx_reload_costs, _run_mlx_pipeline, _run_mlx_vm,
    _select_mlx_pins,
)
from .format import PackedModel, pack_state_dict
from .multiblock_benchmark import _stack
from .transformer_benchmark import EventLog, Operation, TransformerBlockRunner, _new_stats


def _split_ops(operations):
    result = []
    for operation in operations:
        if operation.name == "qkv":
            for name in ("q.weight", "k.weight", "v.weight"):
                parameter = next(value for value in operation.parameters
                                 if value.endswith(name))
                result.append(Operation(name[0], (parameter,)))
        elif operation.name == "mlp":
            for operation_name, suffix in (("mlp_gate", "gate.weight"),
                                           ("mlp_up", "up.weight"),
                                           ("mlp_down", "down.weight")):
                parameter = next(value for value in operation.parameters
                                 if value.endswith(suffix))
                result.append(Operation(operation_name, (parameter,)))
        else:
            result.append(operation)
    return result


def run(*, passes=20, hidden=512, blocks=4, hot_mb=8,
        output=Path("results/mlx_intra_block")):
    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable")
    import mlx.core as mx  # noqa: F401
    state, coarse_ops, model_bytes = _stack(hidden, blocks, 1024 * 1024)
    fine_ops = _split_ops(coarse_ops)
    layouts = {("coarse", .25): (256, coarse_ops, "cyclic_residency", 4),
               ("fine", .25): (256, fine_ops, "cyclic_residency", 4),
               ("coarse", .5): (2048, coarse_ops, "reload_cost_residency", 8),
               ("fine", .5): (2048, fine_ops, "reload_cost_residency", 8)}
    output.mkdir(parents=True, exist_ok=True)
    results = []
    with tempfile.TemporaryDirectory(prefix="modelvm-intra-block-") as temp:
        roots = {}
        for (granularity, fraction), (chunk_kb, operations, _, _) in layouts.items():
            root = Path(temp) / f"{granularity}-{int(fraction*100)}"
            groups = {name: op.name for op in operations for name in op.parameters}
            pack_state_dict(state, root, chunk_size_bytes=chunk_kb * 1024,
                            compression_level=1, group_by=groups)
            roots[(granularity, fraction)] = root
        del state

        baseline = PackedModel(roots[("coarse", .25)])
        runner = TransformerBlockRunner(hidden, torch.device("mps"))
        host = {name: baseline.load_tensor(name) for name in baseline.tensor_names()}
        mps = {name: tensor.to("mps") for name, tensor in host.items()}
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

        for (granularity, fraction), (chunk_kb, operations, policy, default_distance) in layouts.items():
            root = roots[(granularity, fraction)]
            packed = PackedModel(root)
            sizes = {name: spec["original_size"] for name, spec in packed.manifest["tensors"].items()}
            _, probe = _run_mlx_vm(root, operations, hidden, input_cpu, 3,
                                   reference, 0, 0, set(), policy="lru")
            costs = _estimate_mlx_reload_costs(probe.events, packed.manifest, 3)
            reuse = {name: sum(name in op.parameters for op in operations)
                     for name in sizes}
            budget = int(model_bytes * fraction)
            pins = _select_mlx_pins(policy, list(sizes), sizes, budget, costs, reuse)
            distances = ([4, 8, 12] if granularity == "fine" else [default_distance])
            for distance in distances:
                row, _ = _run_mlx_pipeline(
                    root, operations, hidden, input_cpu, passes, reference,
                    budget, hot_mb * 1024**2, pins, costs, distance)
                results.append({
                    "operation_granularity": granularity,
                    "warm_fraction": fraction, "chunk_kb": chunk_kb,
                    "policy": policy, "prefetch_distance_operations": distance,
                    "operation_count_per_pass": len(operations),
                    "steady_ms": row["steady_ms"], "first_ms": row["first_ms"],
                    "exposed_reload_ms_per_steady_pass": row[
                        "exposed_reload_ms_per_steady_pass"],
                    "decompressed_bytes_per_pass": row["decompressed_bytes"] / passes,
                    "decompressions_per_pass": row["decompressions"] / passes,
                    "read_ms_per_pass": row["read_wait_seconds"] * 1000 / passes,
                    "decompression_ms_per_pass": row["decompression_wait_seconds"] * 1000 / passes,
                    "reconstruction_ms_per_pass": row["tensor_reconstruction_seconds"] * 1000 / passes,
                    "materialization_ms_per_pass": row["mlx_materialization_seconds"] * 1000 / passes,
                    "compute_ms_per_pass": row["compute_seconds"] * 1000 / passes,
                    "overlap_seconds": row["preparation_compute_overlap_seconds"],
                    "warm_peak_bytes": row["warm_peak_bytes"],
                    "unique_residency_peak_bytes": row[
                        "unique_parameter_residency_peak_bytes"],
                    "output_correct": row["same_output_as_reference"],
                })
        doc = {"configuration": {"hidden": hidden, "blocks": blocks,
                                  "passes": passes, "dtype": "float16",
                                  "model_parameter_bytes": model_bytes,
                                  "fine_stages": ["q", "k", "v", "mlp_gate", "mlp_up", "mlp_down"]},
               "results": results}
        (output / "intra_block.json").write_text(json.dumps(doc, indent=2) + "\n")
        return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--hot-mb", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("results/mlx_intra_block"))
    args = parser.parse_args()
    result = run(**vars(args))
    print(json.dumps([{k: row[k] for k in
                       ("operation_granularity", "warm_fraction", "prefetch_distance_operations",
                        "steady_ms", "exposed_reload_ms_per_steady_pass", "output_correct")}
                      for row in result["results"]], indent=2))


if __name__ == "__main__":
    main()
