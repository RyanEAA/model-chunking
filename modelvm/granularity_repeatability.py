"""Repeat the best fine-granularity candidates against the 1 MiB baseline."""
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


def _summary(values):
    return {"samples_ms": values, "median_ms": statistics.median(values),
            "mean_ms": statistics.mean(values),
            "stdev_ms": statistics.stdev(values), "min_ms": min(values),
            "max_ms": max(values)}


def run(*, repeats=5, passes=20, hidden=512, blocks=4, hot_mb=8,
        codecs=("zlib", "lz4"),
        output=Path("results/mlx_chunk_granularity/repeatability.json")):
    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable")
    import mlx.core as mx  # noqa: F401

    state, operations, model_bytes = _stack(hidden, blocks, 1024 * 1024)
    groups = {name: op.name for op in operations for name in op.parameters}
    layouts = [(1024, False), (256, True), (2048, True)]
    output.parent.mkdir(parents=True, exist_ok=True)
    cases = [("aligned_256k_warm25", 256, True, .25, 4, "cyclic_residency"),
             ("aligned_2m_warm50", 2048, True, .5, 8, "reload_cost_residency")]
    with tempfile.TemporaryDirectory(prefix="modelvm-granularity-repeat-") as temp:
        roots = {}
        for codec in codecs:
            for chunk_kb, aligned in layouts:
                root = Path(temp) / f"{codec}-chunk{chunk_kb}-aligned{int(aligned)}"
                pack_state_dict(state, root, chunk_size_bytes=chunk_kb * 1024,
                                compression_level=1,
                                group_by=groups if aligned else None,
                                codec=codec)
                roots[(codec, chunk_kb, aligned)] = root
        del state
        base = PackedModel(roots[(codecs[0], 1024, False)])
        runner = TransformerBlockRunner(hidden, torch.device("mps"))
        host = {name: base.load_tensor(name) for name in base.tensor_names()}
        mps = {name: value.to("mps") for name, value in host.items()}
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

        rows = {}
        for codec in codecs:
            for label, chunk_kb, aligned, fraction, distance, policy in cases:
                root = roots[(codec, chunk_kb, aligned)]
                packed = PackedModel(root)
                sizes = {name: entry["original_size"]
                         for name, entry in packed.manifest["tensors"].items()}
                _, probe = _run_mlx_vm(root, operations, hidden, input_cpu, 3,
                                       reference, 0, 0, set(), policy="lru")
                costs = _estimate_mlx_reload_costs(probe.events, packed.manifest, 3)
                frequency = {name: sum(name in op.parameters for op in operations)
                             for name in sizes}
                budget = int(model_bytes * fraction)
                pins = _select_mlx_pins(policy, list(sizes), sizes, budget, costs, frequency)
                samples, details = [], []
                for replicate in range(repeats):
                    result, _ = _run_mlx_pipeline(
                        root, operations, hidden, input_cpu, passes, reference,
                        budget, hot_mb * 1024**2, pins, costs, distance)
                    samples.append(float(result["steady_ms"]))
                    details.append({"replicate": replicate + 1,
                                    "steady_ms": result["steady_ms"],
                                    "exposed_reload_ms_per_steady_pass": result[
                                        "exposed_reload_ms_per_steady_pass"],
                                    "decompression_ms_per_pass": 1000 * result[
                                        "decompression_wait_seconds"] / passes,
                                    "read_ms_per_pass": 1000 * result[
                                        "read_wait_seconds"] / passes,
                                    "reconstruction_ms_per_pass": 1000 * result[
                                        "tensor_reconstruction_seconds"] / passes,
                                    "compute_ms_per_pass": 1000 * result[
                                        "compute_seconds"] / passes,
                                    "decompressed_bytes_per_pass": result[
                                        "decompressed_bytes"] / passes,
                                    "decompressions_per_pass": result["decompressions"] / passes,
                                    "warm_peak_bytes": result["warm_peak_bytes"]})
                rows[f"{codec}_{label}"] = {
                    "codec": codec, "chunk_kb": chunk_kb,
                    "operation_aligned": aligned, "warm_fraction": fraction,
                    "prefetch_distance": distance, "policy": policy,
                    "summary": _summary(samples), "replicates": details}
        doc = {"configuration": {"hidden": hidden, "blocks": blocks,
                                  "passes_per_replicate": passes,
                                  "repeats": repeats,
                                  "model_parameter_bytes": model_bytes},
               "cases": rows}
        output.write_text(json.dumps(doc, indent=2) + "\n")
        return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--passes", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--hot-mb", type=int, default=8)
    parser.add_argument("--codecs", nargs="+", default=["zlib", "lz4"])
    parser.add_argument("--output", type=Path,
                        default=Path("results/mlx_chunk_granularity/repeatability.json"))
    args = parser.parse_args()
    result = run(**vars(args))
    print(json.dumps({name: value["summary"] for name, value in result["cases"].items()},
                     indent=2))


if __name__ == "__main__":
    main()
