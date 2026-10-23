"""Render measured preparation/compute events as a compact SVG timeline."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


LANES = [
    ("storage_read", "Storage read"),
    ("decompression", "Decompression"),
    ("tensor_reconstruction", "Tensor reconstruction"),
    ("mlx_array_ready", "MLX array ready"),
    ("transformer_compute", "MPS compute"),
]


def render(events, output: Path, pass_index=1):
    selected = [event for event in events
                if event.get("pass_index") == pass_index and
                event.get("stage") in {stage for stage, _ in LANES}]
    if not selected:
        raise ValueError(f"No timeline events found for pass index {pass_index}")
    start = min(event["start_seconds"] for event in selected)
    end = max(event["end_seconds"] for event in selected)
    duration = max(1e-6, end - start)
    left, top, plot_width, lane_height = 170, 55, 1180, 64
    height = top + lane_height * len(LANES) + 48
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="{height}" viewBox="0 0 1400 {height}">',
                '<rect width="100%" height="100%" fill="white"/>',
                '<text x="170" y="28" font-family="sans-serif" font-size="16">Measured ModelVM pipeline, pass index '
                + str(pass_index) + f' ({duration * 1000:.2f} ms)</text>']
    ticks = 10
    for tick in range(ticks + 1):
        x = left + plot_width * tick / ticks
        label = (duration * tick / ticks) * 1000
        elements.append(f'<line x1="{x:.1f}" y1="{top-8}" x2="{x:.1f}" y2="{top+lane_height*len(LANES)}" stroke="#e5e7eb"/>')
        elements.append(f'<text x="{x:.1f}" y="{height-12}" text-anchor="middle" font-family="sans-serif" font-size="10">{label:.1f} ms</text>')
    colors = {"storage_read": "#4e79a7", "decompression": "#f28e2b",
              "tensor_reconstruction": "#e15759", "mlx_array_ready": "#b07aa1",
              "transformer_compute": "#59a14f"}
    for lane, (stage, label) in enumerate(LANES):
        y = top + lane * lane_height
        elements.append(f'<text x="8" y="{y+22}" font-family="sans-serif" font-size="13">{html.escape(label)}</text>')
        elements.append(f'<line x1="{left}" y1="{y+lane_height-5}" x2="{left+plot_width}" y2="{y+lane_height-5}" stroke="#d1d5db"/>')
        for event in selected:
            if event["stage"] != stage:
                continue
            x = left + (event["start_seconds"] - start) / duration * plot_width
            width = max(1.5, event["duration_seconds"] / duration * plot_width)
            width = min(width, left + plot_width - x)
            elements.append(f'<rect x="{x:.2f}" y="{y+7}" width="{width:.2f}" height="20" rx="2" fill="{colors[stage]}" opacity="0.86"><title>{html.escape(stage + " " + str(event.get("chunk_id", event.get("tensor", event.get("operation", "")))) + f" {event['duration_seconds']*1000:.3f} ms")}</title></rect>')
    elements.append("</svg>")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(elements) + "\n")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_json", type=Path)
    parser.add_argument("--row", type=int, default=0,
                        help="result row index containing a pipeline_trace")
    parser.add_argument("--pass-index", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("pipeline_trace.svg"))
    args = parser.parse_args()
    document = json.loads(args.trace_json.read_text())
    events = document["results"][args.row]["pipeline_trace"]
    print(render(events, args.output, args.pass_index))


if __name__ == "__main__":
    main()
