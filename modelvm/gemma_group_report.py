"""Create analysis artifacts from the E2B operation-group repeatability run.

This deliberately does not synthesize async measurements. Pipeline CSVs are
marked NOT_MEASURED until the runtime has an asynchronous execution path.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def _median(rows, key):
    return statistics.median(float(row[key]) for row in rows)


def _write_svg(path: Path, title: str, series: list[tuple[str, list[tuple[float, float]]]],
               x_label: str, y_label: str) -> None:
    width, height = 960, 560
    left, right, top, bottom = 100, 30, 72, 80
    points = [p for _, data in series for p in data]
    xmin, xmax = min(x for x, _ in points), max(x for x, _ in points)
    ymin, ymax = min(y for _, y in points), max(y for _, y in points)
    yrange = max(1e-9, ymax - ymin)
    ypad = yrange * 0.12
    ymin -= ypad
    ymax += ypad

    def xy(x, y):
        px = left + (x - xmin) / max(1e-9, xmax - xmin) * (width-left-right)
        py = top + (ymax-y) / max(1e-9, ymax-ymin) * (height-top-bottom)
        return px, py

    colors = ["#2455a4", "#d16a24", "#29875a", "#8b4aa3"]
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{width/2}" y="32" text-anchor="middle" font-family="sans-serif" font-size="21">{title}</text>',
             f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#333"/>',
             f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333"/>',
             f'<text x="{width/2}" y="{height-22}" text-anchor="middle" font-family="sans-serif" font-size="14">{x_label}</text>',
             f'<text x="22" y="{height/2}" transform="rotate(-90 22 {height/2})" text-anchor="middle" font-family="sans-serif" font-size="14">{y_label}</text>']
    for tick in range(5):
        x = xmin + (xmax-xmin)*tick/4
        px, _ = xy(x, ymin)
        lines.extend([f'<line x1="{px:.1f}" y1="{top}" x2="{px:.1f}" y2="{height-bottom}" stroke="#e5e5e5"/>',
                      f'<text x="{px:.1f}" y="{height-bottom+22}" text-anchor="middle" font-family="sans-serif" font-size="11">{x/1e9:.2f}</text>'])
    for tick in range(5):
        y = ymin + (ymax-ymin)*tick/4
        _, py = xy(xmin, y)
        lines.extend([f'<line x1="{left}" y1="{py:.1f}" x2="{width-right}" y2="{py:.1f}" stroke="#e5e5e5"/>',
                      f'<text x="{left-10}" y="{py+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11">{y:.2f}</text>'])
    for index, (name, data) in enumerate(series):
        color = colors[index % len(colors)]
        coords = [xy(x, y) for x, y in data]
        lines.append('<polyline fill="none" stroke="%s" stroke-width="2.5" points="%s"/>' %
                     (color, " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)))
        for x, y in coords:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
        lx, ly = left + 15 + index*180, top-22
        lines.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+24}" y2="{ly}" stroke="{color}" stroke-width="3"/>')
        lines.append(f'<text x="{lx+30}" y="{ly+4}" font-family="sans-serif" font-size="12">{name}</text>')
    lines.extend(['<text x="100" y="545" font-family="sans-serif" font-size="10" fill="#555">X values are exact persistent decoder bytes; OS page cache may satisfy streamed reads.</text>', '</svg>'])
    path.write_text("\n".join(lines) + "\n")


def generate(source: Path, output: Path) -> None:
    data = json.loads(source.read_text())
    output.mkdir(parents=True, exist_ok=True)
    matched = data["matched_memory_runs"]
    near = data["near_full_frontier"]

    latency = {"note": "Per-token stage counters from actual synchronous execution; scheduler residual includes uninstrumented control/MLX work.", "points": []}
    traffic = {"note": "Streamed file requests may be served from macOS page cache and are not guaranteed physical SSD traffic.", "points": []}
    for point in near:
        rows = point["repeat_rows"]
        latency["points"].append({"persistent_warm_bytes": point["actual_persistent_warm_bytes"],
            **{key: _median(rows, key) for key in ("file_read_ms_per_token", "hash_ms_per_token",
                "decompression_ms_per_token", "reconstruction_ms_per_token",
                "mlx_readiness_and_update_ms_per_token", "compute_ms_per_token",
                "scheduler_residual_ms_per_token", "exposed_delivery_wait_ms_per_token")}})
        traffic["points"].append({"persistent_warm_bytes": point["actual_persistent_warm_bytes"],
            "median_tokens_per_second": point["median_tps"],
            "compressed_bytes_per_token": point["compressed_bytes_per_token"],
            "decompressed_bytes_per_token": _median(rows, "decompressed_bytes_per_token"),
            "decompressions_per_token": _median(rows, "decompressions_per_token"),
            "warm_group_count": point["selected_group_count"]})
    (output / "latency_breakdown.json").write_text(json.dumps(latency, indent=2) + "\n")
    (output / "traffic_breakdown.json").write_text(json.dumps(traffic, indent=2) + "\n")

    # The current execution loop is serial. Keep requested pipeline artifacts,
    # but explicitly state that no prefetch overlap or slot sweep was measured.
    for name, fields in (("transient_slot_sweep.csv", ["slots", "status", "note"]),
                         ("prefetch_sweep.csv", ["distance", "status", "note"]),
                         ("deadline_prefetch.csv", ["scheduler", "status", "note"])):
        with (output / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            if name == "transient_slot_sweep.csv":
                writer.writerow({"slots": "1,2,3", "status": "NOT_MEASURED", "note": "Runtime retains one current-layer transient staging set; configurable group slots are not implemented."})
            elif name == "prefetch_sweep.csv":
                writer.writerow({"distance": "0,1,2,3,4", "status": "NOT_MEASURED", "note": "This E2B decode path has no group-level asynchronous prefetch queue."})
            else:
                writer.writerow({"scheduler": "deadline", "status": "NOT_MEASURED", "note": "Deadline scheduler is not implemented; no overlap is claimed."})

    whole = []
    grouped = []
    for case in matched:
        target = grouped if case["kind"] == "operation-group" else whole
        rows = case["rows"]
        target.append((case["actual_persistent_bytes"], statistics.median(r["median_tps"] for r in rows)))
    full = [(p["actual_persistent_warm_bytes"], p["median_tps"]) for p in near]
    _write_svg(output / "memory_speed_frontier.svg", "Gemma E2B: matched residency throughput",
               [("whole layer", whole), ("operation group", grouped), ("near-full groups", full)],
               "Persistent decoder warm bytes", "Steady decode tokens/sec")
    _write_svg(output / "near_full_frontier.svg", "Gemma E2B: adding the last streamed groups",
               [("operation-group sets", [(p["actual_persistent_warm_bytes"], p["median_tps"]) for p in near])],
               "Persistent decoder warm bytes", "Steady decode tokens/sec")

    # A timestamp timeline would be misleading: this runtime has no async
    # stage trace. This view is explicitly a measured per-token stage profile.
    stages = latency["points"][0]
    stage_keys = ["file_read_ms_per_token", "decompression_ms_per_token",
                  "reconstruction_ms_per_token", "mlx_readiness_and_update_ms_per_token",
                  "compute_ms_per_token", "scheduler_residual_ms_per_token"]
    labels = ["file/read", "decompress + hash", "reconstruct", "MLX ready/update", "compute", "scheduler residual"]
    max_value = max(stages[k] for k in stage_keys)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="390" viewBox="0 0 1000 390">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="500" y="30" text-anchor="middle" font-family="sans-serif" font-size="20">Observed synchronous stage profile — 3.50 GB warm</text>',
           '<text x="500" y="58" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#555">Aggregate timer buckets per steady token; not an overlapped timeline (async prefetch not implemented).</text>']
    for i, (label, key) in enumerate(zip(labels, stage_keys)):
        y = 90 + i*43
        value = stages[key]
        bar = value/max_value*700
        svg.extend([f'<text x="205" y="{y+17}" text-anchor="end" font-family="sans-serif" font-size="13">{label}</text>',
                    f'<rect x="220" y="{y}" width="{bar:.1f}" height="25" fill="#3973ac"/>',
                    f'<text x="{230+bar:.1f}" y="{y+17}" font-family="sans-serif" font-size="12">{value:.2f} ms</text>'])
    svg.extend(['<text x="220" y="365" font-family="sans-serif" font-size="11" fill="#555">Warm cache 3.500 GB; median across three independent 32-token runs, tokens 5 onward.</text>', '</svg>'])
    (output / "timeline_trace.svg").write_text("\n".join(svg) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    generate(args.input, args.output_dir)


if __name__ == "__main__":
    main()
