"""Write CSV and SVG artifacts for a ModelVM backend comparison run."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def plot_frontier(source: Path, output_dir: Path) -> tuple[Path, Path]:
    data = json.loads(source.read_text())
    rows = []
    air = data["mlx_airllm_style"]
    air_mb = air["active_block_parameter_peak_bytes"] / 1024**2
    rows.append({"mode": "AirLLM-style one block", "retained_parameter_mb": air_mb,
                 "steady_ms_per_pass": air["steady_ms"],
                 "passes_per_second": 1000 / air["steady_ms"]})
    for row in data["mlx_memory_performance_frontier"]:
        mode = "Resident MLX" if row["measured_mode"] == "mlx_resident" else "ModelVM pipeline"
        rows.append({"mode": mode,
                     "retained_parameter_mb": row["unique_parameter_residency_peak_mb"],
                     "steady_ms_per_pass": row["steady_ms"],
                     "passes_per_second": row["passes_per_second"]})
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "memory_performance_frontier.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    modelvm = [r for r in rows if r["mode"] == "ModelVM pipeline"]
    modelvm.sort(key=lambda r: r["retained_parameter_mb"])
    resident = [r for r in rows if r["mode"] == "Resident MLX"]
    air_rows = [r for r in rows if r["mode"] == "AirLLM-style one block"]
    width, height = 820, 520
    left, right, top, bottom = 90, 790, 60, 450
    max_x = max(row["retained_parameter_mb"] for row in rows) * 1.05
    max_y = max(row["passes_per_second"] for row in rows) * 1.05

    def xy(row):
        x = left + row["retained_parameter_mb"] / max_x * (right - left)
        y = bottom - row["passes_per_second"] / max_y * (bottom - top)
        return x, y

    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="410" y="28" text-anchor="middle" font-family="sans-serif" font-size="17">Four-block hidden-512 MLX memory/performance frontier</text>']
    for tick in range(0, 6):
        value = max_x * tick / 5
        x = left + (right - left) * tick / 5
        svg.extend([f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}" stroke="#dddddd"/>',
                    f'<text x="{x:.1f}" y="{bottom + 22}" text-anchor="middle" font-family="sans-serif" font-size="12">{value:.1f}</text>'])
        value_y = max_y * tick / 5
        y = bottom - (bottom - top) * tick / 5
        svg.extend([f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="#dddddd"/>',
                    f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">{value_y:.0f}</text>'])
    svg.extend([f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#222"/>',
                f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#222"/>',
                f'<text x="{(left + right) / 2}" y="{height - 20}" text-anchor="middle" font-family="sans-serif" font-size="14">Peak retained parameter memory (MiB)</text>',
                f'<text transform="translate(22 {(top + bottom) / 2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="14">Steady passes / second</text>'])
    points = [xy(row) for row in modelvm]
    svg.append('<polyline fill="none" stroke="#1769aa" stroke-width="2.5" points="' +
               ' '.join(f'{x:.1f},{y:.1f}' for x, y in points) + '"/>')
    for x, y in points:
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#1769aa"/>')
    for group, color, shape in ((air_rows, "#b45817", "rect"),
                                (resident, "#22823b", "circle")):
        for row in group:
            x, y = xy(row)
            if shape == "rect":
                svg.append(f'<rect x="{x-5:.1f}" y="{y-5:.1f}" width="10" height="10" fill="{color}"/>')
            else:
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{color}"/>')
    legend = [("ModelVM pipeline + stable warm", "#1769aa"),
              ("AirLLM-style one block", "#b45817"), ("Resident MLX", "#22823b")]
    for index, (label, color) in enumerate(legend):
        y = 485 + index * 0
        x = 180 + index * 225
        svg.extend([f'<line x1="{x}" y1="{y}" x2="{x+24}" y2="{y}" stroke="{color}" stroke-width="3"/>',
                    f'<text x="{x+30}" y="{y+4}" font-family="sans-serif" font-size="11">{label}</text>'])
    svg.append('</svg>')
    svg_path = output_dir / "memory_performance_frontier.svg"
    svg_path.write_text("\n".join(svg) + "\n")
    return csv_path, svg_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    csv_path, svg_path = plot_frontier(args.source, args.output_dir)
    print(json.dumps({"csv": str(csv_path), "svg": str(svg_path)}, indent=2))


if __name__ == "__main__":
    main()
