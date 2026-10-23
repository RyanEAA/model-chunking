"""Refresh derived Gemma E2B memory/decode summaries from a recorded trace."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def _percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, math.ceil(p * len(values)) - 1)]


def refresh(path: Path):
    report = json.loads(path.read_text())
    layer_bytes = report["layer_parameter_bytes_after_MLX_Gemma4_shared_KV_sanitization"]
    global_bytes = report["global_parameter_bytes"]
    max_layer = max(report["layer_size_bytes"].values())
    rows_csv = []
    for case in report["cases"]:
        prior_ple = 0
        for step in case["steps"]:
            ple = step.get("ple_logical_bytes_total", 0)
            step["ple_logical_bytes"] = ple - prior_ple
            prior_ple = ple
            step["logical_parameter_bytes"] = layer_bytes + global_bytes + step["ple_logical_bytes"]
            step["ssd_lower_bound_seconds_2mib"] = step.get("compressed_bytes", 0) / 866_000_000
            step["lz4_lower_bound_seconds_12gbps"] = step.get("decompressed_bytes", 0) / 12_100_000_000
            step["ssd_lower_bound_fraction_of_forward"] = (
                step["ssd_lower_bound_seconds_2mib"] / max(step["latency_seconds"], 1e-12))
            step["lz4_lower_bound_fraction_of_forward"] = (
                step["lz4_lower_bound_seconds_12gbps"] / max(step["latency_seconds"], 1e-12))
            rows_csv.append({"case": case["label"], "policy": case["policy"],
                             "warm_budget_bytes": case["warm_budget_bytes"], **step})
        if case["steps"]:
            case["layer_cache_bytes"] = case["steps"][-1]["layer_cache_bytes"]
            case["warm_layer_fraction"] = case["layer_cache_bytes"] / layer_bytes
            transient = 0 if case["layer_cache_bytes"] >= layer_bytes else max_layer
            case["transient_layer_bytes"] = transient
            case["peak_parameter_residency_estimate_bytes"] = (
                global_bytes + case["layer_cache_bytes"] + transient +
                case.get("ple_cache_final_bytes", 0))
        decoded = case["steps"][1:]
        values = [step["latency_seconds"] for step in decoded]
        steady = [step["latency_seconds"] for step in case["steps"]
                  if step["step"] >= 4]
        if values:
            case["decode_mean_seconds_per_token"] = statistics.mean(values)
            case["decode_median_seconds_per_token"] = statistics.median(values)
            case["decode_p95_seconds_per_token"] = _percentile(values, .95)
            case["decode_min_seconds_per_token"] = min(values)
            case["decode_max_seconds_per_token"] = max(values)
            case["decode_tokens_per_second"] = 1 / statistics.mean(values)
            case["mean_ssd_bytes_per_decode_token"] = statistics.mean(
                step["compressed_bytes"] for step in decoded)
            case["mean_decompressed_bytes_per_decode_token"] = statistics.mean(
                step["decompressed_bytes"] for step in decoded)
            if steady:
                case["decode_steady_tokens5_32_mean_seconds"] = statistics.mean(steady)
                case["decode_steady_tokens5_32_median_seconds"] = statistics.median(steady)
                case["decode_steady_tokens5_32_p50_seconds"] = statistics.median(steady)
                case["decode_steady_tokens5_32_p95_seconds"] = _percentile(steady, .95)
                case["decode_steady_tokens5_32_min_seconds"] = min(steady)
                case["decode_steady_tokens5_32_max_seconds"] = max(steady)
            case["token1_prefill_forward_seconds"] = case["steps"][0]["latency_seconds"]
            case["token2_forward_seconds"] = case["steps"][1]["latency_seconds"] if len(case["steps"]) > 1 else None
            case["token3_forward_seconds"] = case["steps"][2]["latency_seconds"] if len(case["steps"]) > 2 else None

    by_label = {case["label"]: case for case in report["cases"]}
    reference = by_label.get("source_max_warm")
    ref_values = ([step["latency_seconds"] for step in reference["steps"] if step["step"] >= 4]
                  if reference else [])
    reference_s = statistics.mean(ref_values) if ref_values else (
        reference["decode_mean_seconds_per_token"] if reference else None)
    pareto = []
    for case in report["cases"]:
        value = case.get("decode_steady_tokens5_32_mean_seconds") or case.get(
            "decode_mean_seconds_per_token")
        if not value:
            continue
        pareto.append({"label": case["label"], "policy": case["policy"],
                       "warm_bytes": case["layer_cache_bytes"],
                       "estimated_total_parameter_residency_bytes":
                           case["peak_parameter_residency_estimate_bytes"],
                       "decode_seconds_per_token": value,
                       "decode_tokens_per_second": 1 / value,
                       "slowdown_vs_source_max_warm": value / max(reference_s or 0, 1e-12),
                       "compressed_bytes_per_token":
                           case.get("mean_ssd_bytes_per_decode_token"),
                       "decompressed_bytes_per_token":
                           case.get("mean_decompressed_bytes_per_decode_token")})
    report["memory_speed_pareto"] = pareto
    report["minimum_warm_bytes_by_tokens_per_second_target"] = {
        str(target): min((row["warm_bytes"] for row in pareto
                          if row["decode_tokens_per_second"] >= target), default=None)
        for target in (.25, .5, 1, 2)}
    report["minimum_warm_bytes_by_slowdown_target"] = {
        str(target): min((row["warm_bytes"] for row in pareto
                          if row["slowdown_vs_source_max_warm"] <= target), default=None)
        for target in (20, 10, 5, 3, 2)}

    csv_path = path.parent / "gemma_e2b_token_trace.csv"
    if rows_csv:
        fields = list(dict.fromkeys(k for row in rows_csv for k in row))
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows_csv)
    _plot(pareto, path.parent / "gemma_e2b_memory_speed.svg")
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def _plot(points, path):
    if not points:
        return
    width, height, left, top, right, bottom = 780, 460, 85, 40, 25, 70
    xmax = max(p["estimated_total_parameter_residency_bytes"] for p in points) / 1024**3
    ymax = max(p["decode_tokens_per_second"] for p in points) * 1.1
    plot_w, plot_h = width-left-right, height-top-bottom
    def xy(p):
        x = left + p["estimated_total_parameter_residency_bytes"] / 1024**3 / max(xmax, 1e-9) * plot_w
        y = top + plot_h - p["decode_tokens_per_second"] / max(ymax, 1e-9) * plot_h
        return x, y
    groups = {"source_max_warm": "#333333", "modelvm_max_warm": "#1b9e77",
              "airllm_one_layer_source": "#7570b3"}
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="black"/>',
             f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="black"/>',
             f'<text x="{left+plot_w/2}" y="{height-15}" text-anchor="middle" font-family="sans-serif" font-size="13">Peak parameter residency estimate (GiB)</text>',
             f'<text transform="translate(18,{top+plot_h/2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="13">Decode tokens/sec</text>']
    for i in range(6):
        value = xmax * i / 5
        x = left + plot_w * i / 5
        parts.append(f'<line x1="{x}" y1="{top}" x2="{x}" y2="{top+plot_h}" stroke="#ddd"/>')
        parts.append(f'<text x="{x}" y="{top+plot_h+20}" text-anchor="middle" font-family="sans-serif" font-size="10">{value:.1f}</text>')
        valy = ymax * i / 5
        y = top + plot_h - plot_h * i / 5
        parts.append(f'<line x1="{left}" y1="{y}" x2="{left+plot_w}" y2="{y}" stroke="#ddd"/>')
        parts.append(f'<text x="{left-8}" y="{y+3}" text-anchor="end" font-family="sans-serif" font-size="10">{valy:.1f}</text>')
    for p in points:
        x, y = xy(p)
        label = p["label"]
        color = groups.get(label, "#d95f02" if label.startswith("pin_") or label.startswith("exposed_") or label.startswith("cyclic_") else "#1f78b4")
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}"><title>{label}: {p["decode_tokens_per_second"]:.3f} tok/s at {p["estimated_total_parameter_residency_bytes"]/1024**3:.2f} GiB</title></circle>')
    parts.append('</svg>')
    path.write_text("\n".join(parts) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path,
                        nargs="?", default=Path("/Volumes/SanDISK/modelvm/results/decode_frontier/gemma_e2b_decode_benchmark.json"))
    args = parser.parse_args()
    result = refresh(args.report)
    print(json.dumps({"cases": len(result["cases"]),
                      "pareto_points": len(result["memory_speed_pareto"]),
                      "chart": str(args.report.parent / "gemma_e2b_memory_speed.svg")}, indent=2))


if __name__ == "__main__":
    main()
