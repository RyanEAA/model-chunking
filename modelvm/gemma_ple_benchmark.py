"""Measure selected Gemma 4 E2B PLE row-band cache sizes on one decode trace."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from transformers import AutoTokenizer

from .gemma_decode_benchmark import layer_sizes
from .gemma_inference import _run_one


def run(checkpoint: Path, packed: Path, inventory: Path, output: Path,
        prompt: str, tokens: int, budgets_mb: list[int]):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    ids = tokenizer(prompt, return_tensors="np", add_special_tokens=True)["input_ids"][0].tolist()
    layer_bytes = sum(layer_sizes(inventory).values())
    cases = []
    for budget_mb in budgets_mb:
        print(f"PLE cache {budget_mb} MiB; {tokens} forwards", flush=True)
        result = _run_one(checkpoint, packed, ids, tokens - 1, layer_bytes,
                          ple_cache_bytes=budget_mb * 1024**2)
        step_rows = []
        previous_ple = 0
        for row in result["steps"]:
            timing = row["seconds"]
            logical = row["ple_logical_bytes"] - previous_ple
            previous_ple = row["ple_logical_bytes"]
            metric = timing["ple_metrics_delta"]
            step_rows.append({"step": row["step"],
                              "stage": "prefill" if row["step"] == 0 else "decode",
                              "latency_seconds": timing["forward_seconds"],
                              "ple_logical_bytes": logical,
                              "ple_compressed_bytes": metric.get("compressed_bytes_read", 0),
                              "ple_decompressed_bytes": metric.get("decompressed_bytes", 0),
                              "ple_read_seconds": metric.get("storage_read_seconds", 0),
                              "ple_decode_seconds": metric.get("decompression_seconds", 0),
                              "ple_cache_bytes": row["ple_cache_bytes"],
                              "ple_hits_total": row["ple_cache_hits"],
                              "ple_misses_total": row["ple_cache_misses"],
                              "ple_evictions_total": row["ple_cache_evictions"],
                              "layer_warm_hits": sum(x["warm_hit"] for x in timing["layer_profile"]),
                              "layer_reloads": sum(not x["warm_hit"] for x in timing["layer_profile"])})
        decode = [r for r in step_rows if r["stage"] == "decode"]
        cases.append({"budget_mb": budget_mb,
                      "budget_bytes": budget_mb * 1024**2,
                      "final_ple_cache_bytes": result["ple_cache_bytes"],
                      "ple_hits": result["ple_cache_hits"],
                      "ple_misses": result["ple_cache_misses"],
                      "ple_evictions": result["ple_cache_evictions"],
                      "ple_logical_bytes": result["ple_logical_bytes"],
                      "compressed_ple_bytes": sum(x["ple_compressed_bytes"] for x in step_rows),
                      "decode_median_seconds": statistics.median(
                          x["latency_seconds"] for x in decode) if decode else None,
                      "decode_mean_seconds": statistics.mean(
                          x["latency_seconds"] for x in decode) if decode else None,
                      "steps": step_rows})
    report = {"model_id": "google/gemma-4-E2B", "input_token_ids": ids,
              "decode_forward_count": tokens,
              "logical_ple_tensor_bytes": 4_725_253_120,
              "ple_row_band_bytes": 2 * 1024**2,
              "layer_warm_bytes": layer_bytes,
              "cases": cases,
              "note": "Same deterministic greedy sequence; all decoder layers are warm so only selected PLE row-band cache capacity changes."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/checkpoints/gemma-4-E2B"))
    parser.add_argument("--packed", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-lz4"))
    parser.add_argument("--inventory", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/results/gemma_e2b_tensor_inventory.json"))
    parser.add_argument("--output", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/results/decode_frontier/gemma_e2b_ple_cache_sweep.json"))
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--budgets-mb", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    args = parser.parse_args()
    result = run(args.checkpoint, args.packed, args.inventory, args.output,
                 args.prompt, args.tokens, args.budgets_mb)
    print(json.dumps({"cases": [{k: v for k, v in case.items() if k != "steps"}
                                 for case in result["cases"]]}, indent=2))


if __name__ == "__main__":
    main()
