"""Close the per-token timing budget for the validated E2B group residency set."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer
import numpy as np

from .gemma_inference import _run_one


def run(checkpoint: Path, packed: Path, residency_report: Path, output: Path,
        tokens: int = 8, repeats: int = 1, prefetch_distance: int = 0,
        reuse_clear_slots: bool = False, disable_gc: bool = False,
        raw_mmap: bool = False, compare_logits: Path | None = None,
        prepared_descriptors: bool = True, frontier_point: int = 0):
    output.mkdir(parents=True, exist_ok=True)
    prior = json.loads(residency_report.read_text())
    base = prior["near_full_frontier"][frontier_point]
    selected = base["repeat_rows"][0]["selected_groups"]
    budget = int(base["actual_persistent_warm_bytes"])
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    token_ids = tokenizer("The capital of France is", return_tensors="np",
                          add_special_tokens=True)["input_ids"][0].tolist()

    runs, timeline_rows, closure_rows, steady_rows = [], [], [], []
    reference_logits = np.load(compare_logits)["logits"] if compare_logits else None
    sync_durations: dict[str, list[float]] = defaultdict(list)
    layer_accounting: dict[str, list[float]] = defaultdict(list)
    for repeat in range(1, repeats + 1):
        print(f"[runtime profile repeat {repeat}/{repeats}]", flush=True)
        raw = _run_one(checkpoint, packed, token_ids, tokens, budget,
                       ple_cache_bytes=16 * 1024**2, verify_mode="once",
                       pinned_groups=selected, prefetch_distance=prefetch_distance,
                       reuse_clear_slots=reuse_clear_slots, disable_gc=disable_gc,
                       raw_mmap=raw_mmap, prepared_descriptors=prepared_descriptors)
        current_logits = np.asarray(raw["logits"], dtype=np.float32)
        if reference_logits is None and repeat == 1:
            reference_logits = current_logits.copy()
            np.savez_compressed(output / "run_logits.npz", logits=reference_logits)
        diff = np.abs(reference_logits-current_logits) if reference_logits is not None else None
        correctness = None if diff is None else {
            "max_abs_logit_error": float(diff.max()),
            "mean_abs_logit_error": float(diff.mean()),
            "cosine_similarity": float(np.sum(reference_logits*current_logits)/(
                np.linalg.norm(reference_logits)*np.linalg.norm(current_logits)+1e-20)),
            "top1_agreement": float(np.mean(np.argmax(reference_logits,axis=-1)==
                                             np.argmax(current_logits,axis=-1))),
            "generated_token_ids_agree": [step["predicted_token_id"] for step in raw["steps"]] ==
                [int(x) for x in np.argmax(reference_logits,axis=-1).reshape(-1)]}
        steady_latencies = [float(step["seconds"]["token_wall_seconds"])
                            for step in raw["steps"] if step["step"] >= 5]
        runs.append({**{k: v for k, v in raw.items() if k != "steps" and k != "logits"},
            "steady_median_ms_per_token": 1000*statistics.median(steady_latencies),
            "steady_median_tokens_per_second": 1/statistics.median(steady_latencies),
            "predicted_token_ids": [step["predicted_token_id"] for step in raw["steps"]],
            "correctness_vs_reference": correctness})
        for step in raw["steps"]:
            timing = step["seconds"]
            origin = float(timing["token_start_clock"])
            steady = int(step["step"]) >= 5
            row_base = {"repeat": repeat, "token_index": int(step["step"]),
                        "steady": steady}
            for item in timing.get("timeline", []):
                start, end = float(item["start"]), float(item["end"])
                timeline_rows.append({**row_base, "stage": item["stage"],
                    "layer": item.get("layer"), "group": item.get("group"),
                    "start_ms": (start-origin)*1000, "end_ms": (end-origin)*1000,
                    "duration_ms": max(0.0, end-start)*1000})
            for item in timing.get("sampling_timeline", []):
                start, end = float(item["start"]), float(item["end"])
                timeline_rows.append({**row_base, "stage": item["stage"],
                    "layer": None, "group": None,
                    "start_ms": (start-origin)*1000, "end_ms": (end-origin)*1000,
                    "duration_ms": max(0.0, end-start)*1000})
            if steady:
                for item in timing.get("sync_points", []):
                    sync_durations[str(item["location"])].append(
                        float(item["duration_seconds"])*1000)
                for key in ("input_setup_seconds", "accounting_known_seconds",
                            "accounting_unaccounted_seconds", "forward_seconds",
                            "token_wall_seconds", "token_accounting_unaccounted_seconds",
                            "prefetch_wait_seconds", "layer_compute_seconds",
                            "module_update_seconds", "mlx_array_construction_seconds",
                            "file_read_seconds", "decompression_seconds",
                            "compressed_hash_seconds", "decompressed_hash_seconds",
                            "tensor_hash_seconds", "tensor_reconstruction_seconds",
                            "mlx_array_creation_seconds", "mlx_array_eval_seconds",
                            "scheduler_gap_seconds", "module_clear_seconds",
                            "parameter_tree_traversal_seconds", "clear_slot_creation_seconds",
                            "module_clear_update_seconds", "layer_dispatch_seconds",
                            "layer_output_tree_walk_seconds", "layer_eval_sync_seconds",
                            "final_logits_eval_seconds", "packed_load_internal_residual_seconds"):
                    layer_accounting[key].append(float(timing.get(key, 0))*1000)
                packed_delta = step.get("packed_metric_delta") or {}
                mmap_delta = step.get("mmap_metric_delta") or {}
                steady_rows.append({"repeat": repeat, "token_index": int(step["step"]),
                    "token_wall_ms": float(timing["token_wall_seconds"])*1000,
                    "compressed_file_bytes": int(packed_delta.get("compressed_bytes_read", 0)),
                    "raw_mapped_bytes": int(mmap_delta.get("mapped_bytes_requested", 0)),
                    "mmap_staged_copy_bytes": int(mmap_delta.get("tensor_copy_bytes", 0)),
                    "decompressed_bytes": int(packed_delta.get("decompressed_bytes", 0)),
                    "file_read_ms": float(timing.get("file_read_seconds",0))*1000,
                    "decompression_ms": float(timing.get("decompression_seconds",0))*1000,
                    "compressed_sha_ms": float(timing.get("compressed_hash_seconds",0))*1000,
                    "decompressed_sha_ms": float(timing.get("decompressed_hash_seconds",0))*1000,
                    "tensor_sha_ms": float(timing.get("tensor_hash_seconds",0))*1000,
                    "reconstruction_ms": float(timing.get("tensor_reconstruction_seconds",0))*1000,
                    "mlx_array_creation_ms": float(timing.get("mlx_array_creation_seconds",0))*1000,
                    "mlx_array_eval_ms": float(timing.get("mlx_array_eval_seconds",0))*1000,
                    "module_update_ms": float(timing.get("module_update_seconds",0))*1000,
                    "layer_compute_ms": float(timing.get("layer_compute_seconds",0))*1000,
                    "layer_eval_sync_ms": float(timing.get("layer_eval_sync_seconds",0))*1000,
                    "module_clear_ms": float(timing.get("module_clear_seconds",0))*1000,
                    "packed_load_internal_residual_ms": float(timing.get("packed_load_internal_residual_seconds",0))*1000,
                    "tree_traversal_ms": float(timing.get("parameter_tree_traversal_seconds",0))*1000,
                    "scheduler_gap_ms": float(timing.get("scheduler_gap_seconds",0))*1000,
                    "final_logits_sync_ms": float(timing.get("final_logits_eval_seconds",0))*1000,
                    "unaccounted_ms": float(timing.get("token_accounting_unaccounted_seconds",0))*1000})
                wall_ms = float(timing["token_wall_seconds"])*1000
                known_ms = (float(timing["accounting_known_seconds"])*1000 +
                    sum(float(timing.get(k, 0))*1000 for k in
                        ("sample_vector_eval_seconds", "argmax_dispatch_seconds",
                         "sample_item_sync_seconds")))
                unaccounted_ms = wall_ms-known_ms
                closure_rows.append({"repeat": repeat, "token_index": int(step["step"]),
                    "wall_clock_ms": wall_ms, "sum_known_stage_ms": known_ms,
                    "unaccounted_ms": unaccounted_ms,
                    "unaccounted_percent": 100*unaccounted_ms/max(wall_ms, 1e-12)})

    closure_summary = {"steady_token_count": len(closure_rows),
        "wall_clock_ms_median": statistics.median(x["wall_clock_ms"] for x in closure_rows),
        "sum_known_stage_ms_median": statistics.median(x["sum_known_stage_ms"] for x in closure_rows),
        "unaccounted_ms_median": statistics.median(x["unaccounted_ms"] for x in closure_rows),
        "unaccounted_percent_median": statistics.median(x["unaccounted_percent"] for x in closure_rows),
        "unaccounted_percent_max": max(x["unaccounted_percent"] for x in closure_rows),
        "per_token": closure_rows}

    # Export every actual timestamp interval. Intervals are hierarchical; the
    # accounting closure below uses the non-overlapping top-level partition.
    timeline_path = output / "token_timeline.csv"
    fields = ["repeat", "token_index", "steady", "stage", "layer", "group",
              "start_ms", "end_ms", "duration_ms"]
    with timeline_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(timeline_rows)
    with (output / "steady_token_metrics.csv").open("w", newline="") as handle:
        fields = list(steady_rows[0]) if steady_rows else []
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(steady_rows)

    # Full model run data is summarized instead of persisting logits.
    codec = json.loads((packed/"manifest.json").read_text()).get("compression", "per-chunk")
    summary = {"model": "google/gemma-4-E2B", "codec": "raw-mmap" if raw_mmap else codec,
        "verify_mode": "once", "prompt": "The capital of France is",
        "tokens_requested": tokens, "repeats": repeats,
        "warm_group_bytes": budget, "selected_group_count": len(selected),
        "prefetch_distance": prefetch_distance, "frontier_point": frontier_point,
        "reuse_clear_slots": reuse_clear_slots, "gc_disabled": disable_gc,
        "raw_mmap": raw_mmap,
        "prepared_descriptors": prepared_descriptors,
        "correctness_reference": str(compare_logits) if compare_logits else "first repeat",
        "memory": {"persistent_decoder_warm_bytes": budget,
            "global_text_bytes": runs[-1]["global_parameter_bytes"],
            "ple_cache_bytes": runs[-1]["ple_cache_bytes"],
            "transient_parameter_bytes": base["repeat_rows"][0].get("transient_active_layer_bytes_estimate")},
        "runs": runs,
        "steady_accounting_medians_ms": {key.removesuffix("_seconds") + "_ms": statistics.median(values)
            for key, values in layer_accounting.items() if values},
        "steady_accounting_samples_ms": dict(layer_accounting),
        "steady_token_metrics": steady_rows,
        "sync": {name: {"count": len(values), "total_ms": sum(values),
            "median_ms_per_call": statistics.median(values), "max_ms": max(values)}
            for name, values in sync_durations.items()},
        "closure_definition": "forward wall is partitioned into input setup, per-layer gaps, preparation, compute, clear, and final head; nested stage timers are diagnostic and not added again.",
        "timeline_csv": str(timeline_path),
        "limitation": "macOS filesystem page cache may serve reads; file-read intervals are not guaranteed physical SSD transactions."}
    (output / "runtime_profile.json").write_text(json.dumps(summary, indent=2)+"\n")
    (output / "accounting_closure.json").write_text(json.dumps(closure_summary, indent=2)+"\n")
    (output / "sync_breakdown.json").write_text(json.dumps(summary["sync"], indent=2)+"\n")
    copy_accounting = {"source": "instrumented counts and explicit estimates",
        "raw_mmap": raw_mmap,
        "mmap_bytes_requested_total": sum(x["raw_mapped_bytes"] for x in steady_rows),
        "mmap_staged_cpu_copy_bytes_total": sum(x["mmap_staged_copy_bytes"] for x in steady_rows),
        "compressed_file_bytes_total": sum(x["compressed_file_bytes"] for x in steady_rows),
        "decompressed_bytes_total": sum(x["decompressed_bytes"] for x in steady_rows),
        "mlx_materialized_bytes_estimate": sum(x["raw_mapped_bytes"]+x["decompressed_bytes"]
                                                for x in steady_rows),
        "note": "mx.array materializes arrays for execution; exact physical DMA/copy counts are not exposed by MLX. Mmap bytes are address ranges accessed by NumPy/MLX, not confirmed physical SSD transactions."}
    (output / "copy_accounting.json").write_text(json.dumps(copy_accounting, indent=2)+"\n")
    stages = {key.removesuffix("_ms"): statistics.median(
        [float(x.get(key,0)) for x in steady_rows]) for key in (
            "file_read_ms", "decompression_ms", "compressed_sha_ms", "decompressed_sha_ms",
            "tensor_sha_ms", "reconstruction_ms", "mlx_array_creation_ms", "mlx_array_eval_ms",
            "module_update_ms", "layer_compute_ms", "layer_eval_sync_ms", "module_clear_ms",
            "tree_traversal_ms", "scheduler_gap_ms", "final_logits_sync_ms",
            "packed_load_internal_residual_ms", "unaccounted_ms")}
    (output / "latency_budget.json").write_text(json.dumps({
        "steady_median_stage_ms_per_token": stages,
        "median_token_wall_ms": statistics.median(x["token_wall_ms"] for x in steady_rows),
        "note": "Detailed stages can nest: layer_compute includes explicit MLX eval and module_clear includes tree traversal. Do not sum nested entries twice."}, indent=2)+"\n")
    (output / "python_overhead.json").write_text(json.dumps({
        "steady_medians_ms": {k: statistics.median(v) for k,v in layer_accounting.items()
            if "scheduler" in k or "gap" in k},
        "gc_disabled": disable_gc,
        "note": "Python/cache/loop subintervals are reported in token_timeline.csv; use paired enabled/disabled runs for GC attribution."
    }, indent=2)+"\n")
    (output / "module_update_breakdown.json").write_text(json.dumps({
        "module_update_ms_per_token": summary["steady_accounting_medians_ms"].get("module_update_ms", 0),
        "sync_points": {k:v for k,v in summary["sync"].items() if "parameter-update" in k},
        "note": "module update includes load_weights plus explicit mx.eval of the replacement arrays."
    }, indent=2)+"\n")
    import html
    sample = [r for r in timeline_rows if r["steady"]]
    extent = max((float(r["end_ms"]) for r in sample), default=1.0)
    lanes = sorted({str(r["stage"]) for r in sample})
    width, left, row_h = 1200, 280, 22
    height = 70 + len(lanes)*row_h
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="600" y="24" text-anchor="middle" font-family="sans-serif" font-size="16">E2B measured steady-token timeline</text>']
    palette = {"layer_mx_eval_sync":"#5577aa", "module_clear":"#888", "cold_read_decode_reconstruct":"#c97932",
               "mlx_array_create_and_eval":"#548b55", "module_parameter_update":"#a45c9a"}
    for i, lane in enumerate(lanes):
        y = 48+i*row_h
        svg.append(f'<text x="{left-8}" y="{y+13}" text-anchor="end" font-family="sans-serif" font-size="9">{html.escape(lane)}</text>')
        for row in sample:
            if row["stage"] != lane:
                continue
            x = left+float(row["start_ms"])/max(extent,1e-9)*(width-left-24)
            w = max(1,float(row["duration_ms"])/max(extent,1e-9)*(width-left-24))
            svg.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="12" fill="{palette.get(lane,"#5b9b9b")}"/>')
    svg.append('</svg>')
    (output / "runtime_timeline.svg").write_text("\n".join(svg)+"\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("/Volumes/SanDISK/modelvm/checkpoints/gemma-4-E2B"))
    parser.add_argument("--packed", type=Path, default=Path("/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-lz4"))
    parser.add_argument("--residency-report", type=Path, default=Path("/Volumes/SanDISK/modelvm/results/e2b_group_async/group_repeatability.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("/Volumes/SanDISK/modelvm/results/e2b_runtime_overhead"))
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--prefetch-distance", type=int, default=0)
    parser.add_argument("--reuse-clear-slots", action="store_true")
    parser.add_argument("--disable-gc", action="store_true")
    parser.add_argument("--raw-mmap", action="store_true")
    parser.add_argument("--compare-logits", type=Path)
    parser.add_argument("--no-prepared-descriptors", action="store_true")
    parser.add_argument("--frontier-point", type=int, default=0)
    args = parser.parse_args()
    result = run(args.checkpoint,args.packed,args.residency_report,args.output_dir,
                 args.tokens,args.repeats,args.prefetch_distance,
                 args.reuse_clear_slots,args.disable_gc,args.raw_mmap,args.compare_logits,
                 not args.no_prepared_descriptors,args.frontier_point)
    print(json.dumps(result["steady_accounting_medians_ms"], indent=2))


if __name__ == "__main__":
    main()
