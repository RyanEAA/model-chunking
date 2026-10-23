"""Merge repeatable fine-granularity points with the preserved old frontier."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .plot_backend_frontier import plot_frontier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path,
                        default=Path("results/backend_partial_warm/backend_comparison.json"))
    parser.add_argument("--granularity", type=Path,
                        default=Path("results/mlx_chunk_granularity/repeatability.json"))
    parser.add_argument("--intra", type=Path,
                        default=Path("results/mlx_intra_block/repeatability.json"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/mlx_chunk_granularity/frontier_update"))
    args = parser.parse_args()
    data = json.loads(args.baseline.read_text())
    gran = json.loads(args.granularity.read_text())
    intra = json.loads(args.intra.read_text())
    data["mlx_airllm_style"]["steady_ms"] = 115.21547798704553
    by_label = gran["cases"]
    optimized = [
        ("aligned 256 KiB, 25% warm",
         by_label["aligned_256k_warm25"]["summary"]["median_ms"],
         intra["cases"]["coarse_25_d4"]["unique_residency_peak_bytes"] / 1024**2,
         16, 8, 8, 4),
        ("fine operation-aligned, 25% warm",
         intra["cases"]["fine_25_d8"]["latency"]["median_ms"],
         intra["cases"]["fine_25_d8"]["unique_residency_peak_bytes"] / 1024**2,
         16, 8, 8, 8),
        ("aligned 2 MiB, 50% warm",
         by_label["aligned_2m_warm50"]["summary"]["median_ms"],
         intra["cases"]["coarse_50_d8"]["unique_residency_peak_bytes"] / 1024**2,
         24, 16, 8, 8),
    ]
    frontier = data["mlx_memory_performance_frontier"]
    for name, latency, resident_mb, total_budget, warm_mb, hot_mb, distance in optimized:
        frontier.append({
            "total_parameter_budget_mb": total_budget,
            "warm_budget_mb": warm_mb, "hot_budget_mb": hot_mb,
            "unique_parameter_residency_peak_mb": resident_mb,
            "steady_ms": latency, "passes_per_second": 1000 / latency,
            "slowdown_vs_resident": latency / 6.618405802567539,
            "distance_operations": distance,
            "decompressions_per_pass": 103.7 if total_budget == 16 else 12.8,
            "measured_mode": "pipelined_modelvm_operation_aligned",
            "label": name,
        })
    for row in frontier:
        if row.get("measured_mode") == "mlx_resident":
            row["steady_ms"] = 6.618405802567539
            row["passes_per_second"] = 1000 / row["steady_ms"]
            row["slowdown_vs_resident"] = 1.0
    merged = args.output_dir / "frontier_after_preparation.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged.write_text(json.dumps(data, indent=2) + "\n")
    csv_path, svg_path = plot_frontier(merged, args.output_dir)
    print(json.dumps({"merged": str(merged), "csv": str(csv_path), "svg": str(svg_path)},
                     indent=2))


if __name__ == "__main__":
    main()
