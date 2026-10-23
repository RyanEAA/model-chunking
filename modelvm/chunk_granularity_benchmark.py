"""Compare generic and operation-aligned lossless chunk layouts on MPS/MLX."""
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
from .transformer_benchmark import EventLog, TransformerBlockRunner, _new_stats


def run(*, passes=20, hidden=512, blocks=4, hot_mb=8,
        chunk_layouts=((1024, False), (256, True), (1024, True),
                       (2048, True), (4096, True)),
        output=Path("results/mlx_chunk_granularity")):
    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable")
    import mlx.core as mx  # noqa: F401

    state, operations, model_bytes = _stack(hidden, blocks, 1024 * 1024)
    groups = {name: operation.name for operation in operations
              for name in operation.parameters}
    output.mkdir(parents=True, exist_ok=True)
    results = []
    with tempfile.TemporaryDirectory(prefix="modelvm-granularity-") as temp:
        temp = Path(temp)
        roots = []
        for chunk_kb, aligned in chunk_layouts:
            root = temp / f"chunks{chunk_kb}-aligned{int(aligned)}.mvm"
            pack_state_dict(state, root, chunk_size_bytes=chunk_kb * 1024,
                            compression_level=1,
                            group_by=groups if aligned else None)
            roots.append((chunk_kb, aligned, root))
        del state
        packed0 = PackedModel(roots[0][2])
        runner = TransformerBlockRunner(hidden, torch.device("mps"))
        host = {name: packed0.load_tensor(name) for name in packed0.tensor_names()}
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

        for chunk_kb, aligned, root in roots:
            packed = PackedModel(root)
            sizes = {name: spec["original_size"]
                     for name, spec in packed.manifest["tensors"].items()}
            _, probe = _run_mlx_vm(root, operations, hidden, input_cpu, 3,
                                   reference, 0, 0, set(), policy="lru")
            costs = _estimate_mlx_reload_costs(probe.events, packed.manifest, 3)
            for fraction, distance, policy in ((.25, 4, "cyclic_residency"),
                                                (.5, 8, "reload_cost_residency")):
                budget = int(model_bytes * fraction)
                frequency = {name: sum(name in op.parameters for op in operations)
                             for name in sizes}
                pins = _select_mlx_pins(policy, list(sizes), sizes, budget,
                                        costs, frequency)
                row, trace = _run_mlx_pipeline(
                    root, operations, hidden, input_cpu, passes, reference,
                    budget, hot_mb * 1024**2, pins, costs, distance)
                steady_records = row["pass_latencies_ms"][1:] or row["pass_latencies_ms"]
                steady_decomp_bytes = row["decompressed_bytes"] / max(1, passes)
                steady_decomp_ms = row["decompression_wait_seconds"] * 1000 / max(1, passes)
                results.append({
                    "chunk_kb": chunk_kb, "operation_aligned": aligned,
                    "warm_fraction": fraction, "prefetch_distance": distance,
                    "policy": policy,
                    "compressed_model_bytes": sum(c["compressed_size"]
                                                   for c in packed.manifest["chunks"]),
                    "steady_ms": row["steady_ms"],
                    "steady_pass_samples_ms": steady_records,
                    "decompressed_bytes_per_pass": steady_decomp_bytes,
                    "decompression_ms_per_pass": steady_decomp_ms,
                    "decompression_GBps": steady_decomp_bytes /
                        max(steady_decomp_ms / 1000, 1e-12) / 1e9,
                    "decompressions_per_pass": row["decompressions"] / max(1, passes),
                    "local_compressed_bytes_per_pass": row["local_compressed_bytes"] /
                        max(1, passes),
                    "reconstruction_ms_total": row["tensor_reconstruction_seconds"] * 1000,
                    "array_materialization_ms_total": row["mlx_materialization_seconds"] * 1000,
                    "exposed_reload_ms_per_steady_pass": row[
                        "exposed_reload_ms_per_steady_pass"],
                    "warm_bytes_peak": row["warm_peak_bytes"],
                    "same_output_as_reference": row["same_output_as_reference"],
                    "trace_events": len(trace.events),
                })
        document = {"configuration": {"hidden": hidden, "blocks": blocks,
                                      "passes": passes, "dtype": "float16",
                                      "model_parameter_bytes": model_bytes},
                    "results": results}
        (output / "chunk_granularity.json").write_text(
            json.dumps(document, indent=2) + "\n")
        return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--hot-mb", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("results/mlx_chunk_granularity"))
    args = parser.parse_args()
    result = run(**vars(args))
    print(json.dumps([{k: row[k] for k in
                       ("chunk_kb", "operation_aligned", "warm_fraction",
                        "steady_ms", "decompressed_bytes_per_pass",
                        "decompressions_per_pass")}
                      for row in result["results"]], indent=2))


if __name__ == "__main__":
    main()
