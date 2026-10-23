"""Measure stable execution-group residency on Gemma 4 E2B."""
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

GiB = 1024 ** 3
MiB = 1024 ** 2


def _nested_groups(order: list[str], sizes: dict[str, int], budget: int) -> list[str]:
    chosen, used = [], 0
    for group in order:
        size = sizes[group]
        if used + size > budget:
            break
        chosen.append(group)
        used += size
    return chosen


def run(checkpoint: Path, packed: Path, inventory_path: Path, search_path: Path,
        output_dir: Path, budgets_gib: tuple[float, ...], generated_tokens: int = 12):
    output_dir.mkdir(parents=True, exist_ok=True)
    inventory = json.loads(inventory_path.read_text())
    group_sizes: dict[str, int] = {}
    for tensor in inventory["tensors"]:
        name = tensor["name"]
        layer_size = tensor.get("module_layer", "")
        if "language_model.layers." in name:
            layer = int(name.split(".layers.", 1)[1].split(".", 1)[0])
            if layer >= 15 and any(x in name for x in
                                   ("self_attn.k_proj", "self_attn.v_proj", "self_attn.k_norm")):
                continue
        group = tensor["execution_group"]
        if group.startswith("global") or group == "per_layer_embedding_rows":
            continue
        group_sizes[group] = group_sizes.get(group, 0) + int(tensor["bytes"])

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    ids = tokenizer("The capital of France is", return_tensors="np",
                    add_special_tokens=True)["input_ids"][0].tolist()
    print("[group-cost-profile] collecting per-group preparation timings", flush=True)
    profile_run = _run_one(checkpoint, packed, ids, 1, 0, ple_cache_bytes=16 * MiB,
                           verify_mode="once", pinned_groups=[])
    all_layer_sizes = layer_sizes(inventory_path)
    resident_run = _run_one(checkpoint, packed, ids, 1, sum(all_layer_sizes.values()),
                            pinned_layers=list(all_layer_sizes), ple_cache_bytes=16 * MiB,
                            verify_mode="once")
    output_errors = []
    for group_logits, resident_logits in zip(profile_run["logits"], resident_run["logits"]):
        group_arr = np.asarray(group_logits, dtype=np.float32)
        resident_arr = np.asarray(resident_logits, dtype=np.float32)
        output_errors.append({"max_abs": float(np.max(np.abs(group_arr - resident_arr))),
                              "mean_abs": float(np.mean(np.abs(group_arr - resident_arr))),
                              "top1_agreement": bool(group_arr.argmax() == resident_arr.argmax())})
    profile = {}
    for step in profile_run["steps"]:
        if step["step"] != 1:
            continue
        for layer in step["seconds"]["layer_profile"]:
            for item in layer.get("operation_groups", []):
                group = item["group"]
                profile.setdefault(group, []).append(item)
    costs = {}
    for group, records in profile.items():
        cost = statistics.median(sum(float(x.get(field, 0)) for field in (
            "file_read_seconds", "codec_decode_seconds", "compressed_hash_seconds",
            "decompressed_hash_seconds", "tensor_hash_seconds",
            "reconstruction_seconds", "array_construction_seconds")) for x in records)
        size = max((int(x["parameter_bytes"]) for x in records), default=group_sizes.get(group, 0))
        group_sizes[group] = size
        costs[group] = cost
    order = sorted(group_sizes, key=lambda g: costs.get(g, 0) / max(group_sizes[g], 1),
                   reverse=True)

    rows = []
    search = json.loads(search_path.read_text())
    old_points = {int(x["selected_pinned_bytes"]): x for x in search["points"]}
    for gib in budgets_gib:
        budget = int(gib * GiB)
        pins = _nested_groups(order, group_sizes, budget)
        actual = sum(group_sizes[g] for g in pins)
        print(f"[groups_{gib:g}GiB] selected={actual} groups={len(pins)}", flush=True)
        raw = _run_one(checkpoint, packed, ids, generated_tokens, budget,
                       ple_cache_bytes=16 * MiB, verify_mode="once",
                       pinned_groups=pins)
        steady = [x for x in raw["steps"] if x["step"] >= 5]
        latencies = [float(x["seconds"]["forward_seconds"]) for x in steady]
        metric_rows = [x["packed_metric_delta"] or {} for x in steady]
        sizes = layer_sizes(inventory_path)
        nearest = min(old_points, key=lambda value: abs(value - actual))
        old = old_points[nearest]
        rows.append({"requested_warm_budget_bytes": budget,
                     "actual_group_warm_bytes": raw["layer_cache_bytes"],
                     "selected_group_bytes": actual,
                     "selected_group_count": len(pins), "selected_groups": pins,
                     "transient_layer_bytes_estimate": max(sizes.values()),
                     "total_parameter_residency_estimate": raw["global_parameter_bytes"] +
                        raw["layer_cache_bytes"] + max(sizes.values()) + 16 * MiB,
                     "median_ms_per_token": 1000 * statistics.median(latencies),
                     "mean_ms_per_token": 1000 * statistics.mean(latencies),
                     "stddev_ms_per_token": 1000 * (statistics.stdev(latencies)
                        if len(latencies) > 1 else 0),
                     "tokens_per_second": 1 / statistics.mean(latencies),
                     "compressed_bytes_per_token": statistics.mean(
                        x.get("compressed_bytes_read", 0) for x in metric_rows),
                     "decompressed_bytes_per_token": statistics.mean(
                        x.get("decompressed_bytes", 0) for x in metric_rows),
                     "decompressions_per_token": statistics.mean(
                        x.get("decompressions", 0) for x in metric_rows),
                     "group_warm_hit_rate": raw["layer_cache_hits"] /
                        max(1, raw["layer_cache_hits"] + raw["layer_cache_misses"]),
                     "evictions": 0,
                     "old_whole_layer_nearest_actual_bytes": nearest,
                     "old_whole_layer_tps": old["steady_tokens_per_second_median_of_repeats"],
                     "profiled_group_reload_cost_seconds": {
                        g: costs.get(g, 0) for g in pins}})

    report = {"model": "google/gemma-4-E2B", "codec": "lz4", "verify_mode": "once",
              "policy": "nested exposed preparation cost per byte from a cold group profile",
              "fixed_ple_cache_bytes": 16 * MiB, "profile_run": {
                  "steady_forwards": len(profile_run["steps"]),
                  "groups_profiled": len(profile),
                  "ranking": order,
                  "cost_seconds_per_group": costs,
                  "bytes_per_group": group_sizes},
              "group_path_vs_whole_layer_logit_correctness": output_errors,
              "points": rows,
              "limitations": ["Group cache retains selected arrays, while module compute still activates a complete layer.",
                              "The first profile is cold and short; read timings include filesystem cache effects.",
                              "Compute is measured per layer, so operation-level compute slack is not separated here."]}
    (output_dir / "group_residency.json").write_text(json.dumps(report, indent=2) + "\n")
    fields = [k for k in rows[0] if k != "profiled_group_reload_cost_seconds"] if rows else []
    with (output_dir / "group_residency.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("/Volumes/SanDISK/modelvm/checkpoints/gemma-4-E2B"))
    parser.add_argument("--packed", type=Path, default=Path("/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-lz4"))
    parser.add_argument("--inventory", type=Path, default=Path("/Volumes/SanDISK/modelvm/results/gemma_e2b_tensor_inventory.json"))
    parser.add_argument("--search-report", type=Path, default=Path("/Volumes/SanDISK/modelvm/results/decode_binary_search/binary_search_results.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("/Volumes/SanDISK/modelvm/results/e2b_speed_optimization"))
    parser.add_argument("--budgets-gib", type=float, nargs="+", default=[2.5, 3, 3.27, 3.5])
    parser.add_argument("--generated-tokens", type=int, default=12)
    args = parser.parse_args()
    run(args.checkpoint, args.packed, args.inventory, args.search_report,
        args.output_dir, tuple(args.budgets_gib), args.generated_tokens)


if __name__ == "__main__":
    main()
