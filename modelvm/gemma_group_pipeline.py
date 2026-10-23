"""Measure actual decode overlap from background operation-group preparation."""
from __future__ import annotations

import argparse
import csv
import json
import numpy as np
import statistics
from pathlib import Path

from transformers import AutoTokenizer

from .gemma_inference import _run_one

MiB = 1024**2


def run(checkpoint: Path, packed: Path, repeatability: Path, output: Path,
        tokens: int = 16, repeats: int = 3, distances=(0, 1, 2, 3, 4)):
    output.mkdir(parents=True, exist_ok=True)
    report = json.loads(repeatability.read_text())
    # Use the best constrained state from the validated near-full curve (the
    # initial state before the six final MLP groups are pinned).
    selected = report["near_full_frontier"][0]["repeat_rows"][0]["selected_groups"]
    budget = int(report["near_full_frontier"][0]["actual_persistent_warm_bytes"])
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    ids = tokenizer("The capital of France is", return_tensors="np",
                    add_special_tokens=True)["input_ids"][0].tolist()
    results = []
    traces = []
    reference_logits = {}
    for distance in distances:
        for repeat in range(1, repeats + 1):
            print(f"[prefetch distance={distance} repeat={repeat}/{repeats}]", flush=True)
            raw = _run_one(checkpoint, packed, ids, tokens, budget,
                           ple_cache_bytes=16*MiB, verify_mode="once",
                           pinned_groups=selected, prefetch_distance=distance)
            if distance == 0:
                reference_logits[repeat] = raw["logits"]
            errors = []
            top_match = []
            if repeat in reference_logits:
                for expected, actual in zip(reference_logits[repeat], raw["logits"]):
                    a = np.asarray(expected, dtype=np.float32)
                    b = np.asarray(actual, dtype=np.float32)
                    errors.append(np.abs(a-b))
                    top_match.append(bool(a.argmax() == b.argmax()))
            steady = [step for step in raw["steps"] if step["step"] >= 5]
            latency = [float(step["seconds"]["forward_seconds"]) for step in steady]
            tps = [1/x for x in latency]
            delivery_work = 0.0
            exposed = 0.0
            overlap = 0.0
            for step in steady:
                timing = step["seconds"]
                groups = [group for layer in timing.get("layer_profile", [])
                          for group in layer.get("operation_groups", []) if not group.get("warm_hit")]
                delivery_work += sum(float(group.get("prepare_wall_seconds", 0)) for group in groups)
                exposed += sum(float(group.get("prepare_wall_seconds", 0)) for group in groups)
                exposed += float(timing.get("module_update_seconds", 0))
                exposed += float(timing.get("prefetch_wait_seconds", 0))
                origin = float(timing.get("forward_start_clock", 0))
                computes = [(float(layer.get("compute_start_seconds", 0)),
                             float(layer.get("compute_end_seconds", 0)))
                            for layer in timing.get("layer_profile", [])]
                for event in timing.get("prefetch_trace", []):
                    for group in event.get("groups", []):
                        start = float(group["start_seconds"]) - origin
                        end = float(group["end_seconds"]) - origin
                        delivery_work += max(0.0, end-start)
                        overlap += sum(max(0.0, min(end, compute_end)-max(start, compute_start))
                                       for compute_start, compute_end in computes)
            hidden = overlap
            result = {"distance": distance, "repeat": repeat,
                "persistent_warm_bytes": int(raw["layer_cache_bytes"]),
                "steady_tokens": len(steady),
                "median_tps": statistics.median(tps),
                "mean_tps": statistics.mean(tps),
                "stddev_tps": statistics.stdev(tps) if len(tps) > 1 else 0,
                "median_ms_per_token": 1000*statistics.median(latency),
                "p95_ms_per_token": 1000*sorted(latency)[max(0, int(.95*len(latency))-1)],
                "exposed_preparation_wait_ms_per_token": 1000*exposed/max(1, len(steady)),
                "future_result_wait_ms_per_token": 1000*sum(
                    float(step["seconds"].get("prefetch_wait_seconds", 0)) for step in steady)/max(1, len(steady)),
                "delivery_work_ms_per_token": 1000*delivery_work/max(1, len(steady)),
                "estimated_hidden_delivery_ms_per_token": 1000*hidden/max(1, len(steady)),
                "overlap_fraction_estimate": overlap/max(delivery_work, 1e-12),
                "prefetched_groups_per_token": statistics.mean(
                    float(step["seconds"].get("prefetched_group_count", 0)) for step in steady),
                "prefetched_bytes_per_token": statistics.mean(
                    float(step["seconds"].get("prefetched_parameter_bytes", 0)) for step in steady),
                "prefetch_staging_peak_bytes": max(
                    int(step["seconds"].get("prefetch_staging_peak_bytes", 0)) for step in steady),
                "compressed_bytes_per_token": statistics.mean(
                    float((step["packed_metric_delta"] or {}).get("compressed_bytes_read", 0)) for step in steady),
                "decompressions_per_token": statistics.mean(
                    float((step["packed_metric_delta"] or {}).get("decompressions", 0)) for step in steady)}
            if errors:
                flattened = np.concatenate([err.ravel() for err in errors])
                result["correctness_vs_serial"] = {"max_abs_logit_error": float(flattened.max()),
                    "mean_abs_logit_error": float(flattened.mean()),
                    "all_top1_agree": all(top_match),
                    "generated_ids_agree": all(top_match)}
            results.append(result)
            # Keep concrete per-forward durations for a representative actual trace.
            if repeat == 1:
                traces.append({"distance": distance, "forwards": [
                    {"step": step["step"], "forward_seconds": step["seconds"]["forward_seconds"],
                     "forward_start_clock": step["seconds"].get("forward_start_clock", 0),
                     "prefetch_wait_seconds": step["seconds"].get("prefetch_wait_seconds", 0),
                     "prefetched_group_count": step["seconds"].get("prefetched_group_count", 0),
                     "prefetch_events": step["seconds"].get("prefetch_trace", []),
                     "layers": [{"layer": layer["layer"],
                         "prepare_wall_seconds": layer.get("prepare_wall_seconds", 0),
                         "compute_start_seconds": layer.get("compute_start_seconds", 0),
                         "compute_end_seconds": layer.get("compute_end_seconds", 0),
                         "compute_seconds": layer.get("compute_seconds", 0),
                         "groups": [{"group": group["group"], "prefetched": group.get("prefetched", False),
                                     "prepare_wall_seconds": group.get("prepare_wall_seconds", 0)}
                                    for group in layer.get("operation_groups", [])]}
                        for layer in step["seconds"].get("layer_profile", [])]}
                    for step in steady]})
    summary = []
    for distance in distances:
        subset = [r for r in results if r["distance"] == distance]
        summary.append({"distance": distance,
            "median_tps": statistics.median(r["median_tps"] for r in subset),
            "mean_tps": statistics.mean(r["mean_tps"] for r in subset),
            "repeat_stddev_tps": statistics.stdev(r["median_tps"] for r in subset) if len(subset)>1 else 0,
            "median_ms_per_token": statistics.median(r["median_ms_per_token"] for r in subset),
            "median_exposed_preparation_wait_ms_per_token": statistics.median(r["exposed_preparation_wait_ms_per_token"] for r in subset),
            "median_future_result_wait_ms_per_token": statistics.median(r["future_result_wait_ms_per_token"] for r in subset),
            "median_delivery_work_ms_per_token": statistics.median(r["delivery_work_ms_per_token"] for r in subset),
            "median_overlap_fraction_estimate": statistics.median(r["overlap_fraction_estimate"] for r in subset),
            "median_prefetch_staging_peak_bytes": statistics.median(r["prefetch_staging_peak_bytes"] for r in subset),
            "median_compressed_bytes_per_token": statistics.median(r["compressed_bytes_per_token"] for r in subset)})
    doc = {"model": "google/gemma-4-E2B", "codec": report["codec"],
        "verify_mode": "once", "prompt": report["prompt"], "tokens": tokens,
        "steady_window": "steps >= 5", "repeats": repeats,
        "warm_group_bytes": budget, "selected_group_count": len(selected),
        "global_text_parameter_bytes": int(report["near_full_frontier"][0]["repeat_rows"][0]["global_text_parameter_bytes"]),
        "ple_cache_bytes": int(report["near_full_frontier"][0]["repeat_rows"][0]["ple_cache_bytes"]),
        "distances": list(distances), "results": results, "summary": summary,
        "trace": traces,
        "limitations": ["File reads may be served by the macOS filesystem page cache.",
            "Preparation worker performs read/decode/tensor reconstruction; MLX array construction and module update remain on the execution thread.",
            "Overlap is calculated as intersection of worker group intervals with measured layer compute intervals; it is an overlap of CPU preparation and synchronous MPS compute, not GPU utilization."]}
    (output / "pipeline_results.json").write_text(json.dumps(doc, indent=2) + "\n")
    with (output / "prefetch_sweep.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    with (output / "transient_slot_sweep.csv").open("w", newline="") as f:
        fields = ["future_layer_slots", "median_steady_tps", "median_peak_completed_cpu_staging_bytes", "status"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in summary:
            if item["distance"] in (1, 2, 3):
                writer.writerow({"future_layer_slots": item["distance"],
                    "median_steady_tps": item["median_tps"],
                    "median_peak_completed_cpu_staging_bytes": item["median_prefetch_staging_peak_bytes"],
                    "status": "MEASURED; staging peak counts completed future payloads and consumed payload, not an OS RSS delta"})
    # Timeline bars use perf_counter timestamps for background group preparation
    # and layer compute. Individual read/decode substage timestamps are not yet
    # exposed by PackedModel.
    (output / "pipeline_timeline.json").write_text(json.dumps(traces, indent=2) + "\n")
    trace = next((item for item in traces if item["distance"] > 0), traces[0])
    forward = trace["forwards"][0]
    origin = float(forward.get("forward_start_clock", 0))
    spans = []
    for event in forward.get("prefetch_events", []):
        for group in event.get("groups", []):
            spans.append(("CPU read/decode", float(group["start_seconds"])-origin,
                          float(group["end_seconds"])-origin, group["group"]))
    for layer in forward.get("layers", []):
        spans.append(("MPS compute", float(layer["compute_start_seconds"]),
                      float(layer["compute_end_seconds"]), f"layer {layer['layer']}"))
    max_t = max((end for _, _, end, _ in spans), default=1.0)
    left, plotw, rowh, top = 170, 780, 14, 45
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="900" viewBox="0 0 1000 900">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="500" y="25" text-anchor="middle" font-family="sans-serif" font-size="18">Measured E2B group preparation / compute trace (prefetch distance {trace["distance"]})</text>',
        '<text x="500" y="880" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#555">perf_counter intervals from one steady forward; read/decode/reconstruction task may overlap MPS compute. File cache may satisfy reads.</text>']
    for second in range(int(max_t)+1):
        x = left + second/max_t*plotw
        svg.extend([f'<line x1="{x:.1f}" y1="38" x2="{x:.1f}" y2="850" stroke="#eee"/>',
                    f'<text x="{x:.1f}" y="865" text-anchor="middle" font-family="sans-serif" font-size="10">{second}s</text>'])
    for index, (lane, start, end, label) in enumerate(spans):
        y = top + index*rowh
        color = "#d17b2f" if lane.startswith("CPU") else "#3973ac"
        x = left + max(0, start)/max_t*plotw
        width = max(1, (end-start)/max_t*plotw)
        svg.append(f'<text x="160" y="{y+10}" text-anchor="end" font-family="sans-serif" font-size="8">{label}</text>')
        svg.append(f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="{rowh-2}" fill="{color}"/>')
    svg.append('</svg>')
    (output / "timeline_trace.svg").write_text("\n".join(svg) + "\n")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("/Volumes/SanDISK/modelvm/checkpoints/gemma-4-E2B"))
    parser.add_argument("--packed", type=Path, default=Path("/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-lz4"))
    parser.add_argument("--repeatability", type=Path, default=Path("/Volumes/SanDISK/modelvm/results/e2b_group_async/group_repeatability.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("/Volumes/SanDISK/modelvm/results/e2b_group_async"))
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--distances", type=int, nargs="+", default=[0,1,2,3,4])
    args=parser.parse_args()
    run(args.checkpoint,args.packed,args.repeatability,args.output_dir,args.tokens,args.repeats,tuple(args.distances))


if __name__ == "__main__":
    main()
