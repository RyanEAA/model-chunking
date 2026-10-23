"""Compare E2B storage codecs and integrity modes at stable layer budgets."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from .gemma_decode_benchmark import layer_sizes
from .gemma_inference import _run_one

MiB = 1024 ** 2


def run(checkpoint: Path, packed_paths: dict[str, Path], inventory: Path,
        output_dir: Path, search_report: Path, generated_tokens: int = 20,
        repeats: int = 1, cases: tuple[str, ...] = ("23", "28", "32", "34", "35"),
        verify_modes: tuple[str, ...] = ("always", "once", "trusted"),
        codecs: tuple[str, ...] = ("lz4", "raw")) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    sizes = layer_sizes(inventory)
    search = json.loads(search_report.read_text())
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    ids = tokenizer("The capital of France is", return_tensors="np",
                    add_special_tokens=True)["input_ids"][0].tolist()
    selected = {}
    for key in cases:
        match = next((point for point in search["points"]
                      if len(point["selected_layers"]) == int(key)), None)
        if match is None:
            if key == "35":
                pins = list(range(35))
            else:
                raise ValueError(f"No saved search point with {key} warm layers")
        else:
            pins = [int(x) for x in match["selected_layers"]]
        selected[key] = pins

    rows = []
    reference_logits = {}
    for codec in codecs:
        packed = packed_paths[codec]
        for point, pins in selected.items():
            budget = sum(sizes[i] for i in pins)
            for verify_mode in verify_modes:
                for repeat in range(1, repeats + 1):
                    label = f"{codec}_{verify_mode}_{point}layers_r{repeat}"
                    print(f"[{label}] warm_bytes={budget} tokens={generated_tokens}",
                          flush=True)
                    raw = _run_one(checkpoint, packed, ids, generated_tokens, budget,
                                   pinned_layers=pins, ple_cache_bytes=16 * MiB,
                                   verify_mode=verify_mode)
                    key = (point, verify_mode, repeat)
                    correctness = None
                    if codec == "lz4":
                        reference_logits[key] = raw["logits"]
                    elif key in reference_logits:
                        reference = reference_logits[key]
                        errors = []
                        tops = []
                        for expected, actual in zip(reference, raw["logits"]):
                            expected_arr = np.asarray(expected, dtype=np.float32)
                            actual_arr = np.asarray(actual, dtype=np.float32)
                            errors.append(np.abs(expected_arr-actual_arr))
                            tops.append(bool(expected_arr.argmax() == actual_arr.argmax()))
                        joined = np.concatenate([x.ravel() for x in errors])
                        correctness = {"max_abs_logit_error":float(joined.max()),
                                       "mean_abs_logit_error":float(joined.mean()),
                                       "top1_all_steps_agree":all(tops)}
                    steady = [step for step in raw["steps"] if step["step"] >= 5]
                    if not steady:
                        steady = raw["steps"][1:]
                    def median(field: str) -> float:
                        return statistics.median(float(step["seconds"].get(field, 0))
                                                 for step in steady)
                    def mean_metric(metric: str) -> float:
                        values = [float((step["packed_metric_delta"] or {}).get(metric, 0))
                                  for step in steady]
                        return statistics.mean(values) if values else 0.0
                    latencies = [float(step["seconds"]["forward_seconds"])
                                 for step in steady]
                    rows.append({
                        "label": label, "codec": codec, "verify_mode": verify_mode,
                        "warm_layers": int(point), "selected_layers": pins,
                        "warm_layer_bytes": budget,
                        "global_parameter_bytes": raw["global_parameter_bytes"],
                        "ple_cache_bytes": raw["ple_cache_bytes"], "repeat": repeat,
                        "steady_tokens": len(steady),
                        "median_ms_per_token": 1000 * statistics.median(latencies),
                        "mean_ms_per_token": 1000 * statistics.mean(latencies),
                        "stddev_ms_per_token": (1000 * statistics.stdev(latencies)
                                                 if len(latencies) > 1 else 0.0),
                        "p95_ms_per_token": 1000 * sorted(latencies)[
                            min(len(latencies) - 1, int(.95 * len(latencies)))],
                        "tokens_per_second": 1 / statistics.mean(latencies),
                        "file_read_ms_per_token": 1000 * median("file_read_seconds"),
                        "codec_decode_ms_per_token": 1000 * median("decompression_seconds"),
                        "compressed_hash_ms_per_token": 1000 * median("compressed_hash_seconds"),
                        "decompressed_hash_ms_per_token": 1000 * median("decompressed_hash_seconds"),
                        "tensor_hash_ms_per_token": 1000 * median("tensor_hash_seconds"),
                        "reconstruction_ms_per_token": 1000 * median("tensor_reconstruction_seconds"),
                        "mlx_array_construction_ms_per_token": 1000 * median(
                            "mlx_array_construction_seconds"),
                        "module_update_ms_per_token": 1000 * median("module_update_seconds"),
                        "compute_ms_per_token": 1000 * median("layer_compute_seconds"),
                        "compressed_bytes_per_token": mean_metric("compressed_bytes_read"),
                        "decompressed_bytes_per_token": mean_metric("decompressed_bytes"),
                        "decompressions_per_token": mean_metric("decompressions"),
                        "chunk_reads_per_token": mean_metric("chunk_reads"),
                        "matches_lz4_logits": correctness,
                        "process_rss_highwater_bytes": raw["peak_process_rss_bytes"],
                        "mlx_active_memory_bytes": raw["mlx_active_memory_bytes"],
                        "mlx_peak_memory_bytes": raw["mlx_peak_memory_bytes"],
                    })
                    del raw
    report = {"model": "google/gemma-4-E2B", "dtype": "source dtype, exact weights",
              "generated_tokens": generated_tokens, "repeats": repeats,
              "warmup_tokens_excluded": 4, "prompt": "The capital of France is",
              "fixed_ple_cache_bytes": 16 * MiB, "rows": rows,
              "limitations": ["Timing is sensitive to macOS filesystem page cache.",
                              "trusted mode is only an integrity-verification ablation for an already verified immutable pack."]}
    (output_dir / "codec_verify_ablation.json").write_text(json.dumps(report, indent=2) + "\n")
    fields = list(rows[0]) if rows else []
    with (output_dir / "codec_verify_ablation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/checkpoints/gemma-4-E2B"))
    parser.add_argument("--inventory", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/results/gemma_e2b_tensor_inventory.json"))
    parser.add_argument("--search-report", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/results/decode_binary_search/binary_search_results.json"))
    parser.add_argument("--lz4-pack", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-lz4"))
    parser.add_argument("--raw-pack", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-raw"))
    parser.add_argument("--hybrid-pack", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-hybrid"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/results/e2b_speed_optimization"))
    parser.add_argument("--generated-tokens", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--points", nargs="+", default=["23", "28", "32", "34", "35"])
    parser.add_argument("--verify-modes", nargs="+", choices=("always", "once", "trusted"),
                        default=["always", "once", "trusted"])
    parser.add_argument("--codecs", nargs="+", choices=("lz4", "raw", "hybrid"),
                        default=["lz4", "raw"])
    args = parser.parse_args()
    run(args.checkpoint, {"lz4": args.lz4_pack, "raw": args.raw_pack,
                          "hybrid": args.hybrid_pack},
        args.inventory, args.output_dir, args.search_report, args.generated_tokens,
        args.repeats, tuple(args.points), tuple(args.verify_modes), tuple(args.codecs))


if __name__ == "__main__":
    main()
