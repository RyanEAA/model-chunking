"""Bounded-memory Gemma E2B decode and layer-residency policy benchmark."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path

from transformers import AutoTokenizer

from .gemma_inference import _run_one


def layer_sizes(inventory_path: Path) -> dict[int, int]:
    inventory = json.loads(inventory_path.read_text())
    sizes = {i: 0 for i in range(35)}
    for tensor in inventory["tensors"]:
        name = tensor["name"]
        if "model.language_model.layers." not in name:
            continue
        rest = name.split(".layers.", 1)[1]
        layer = int(rest.split(".", 1)[0])
        if layer >= 15 and any(part in rest for part in
                               ("self_attn.k_proj", "self_attn.v_proj", "self_attn.k_norm")):
            continue
        sizes[layer] += int(tensor["bytes"])
    return sizes


def _select_pins(policy: str, budget: int, sizes: dict[int, int],
                 costs: dict[int, float], exposed_costs: dict[int, float] | None = None):
    if policy == "lru":
        return []
    layers = list(range(len(sizes)))
    if policy == "pin_first_layers":
        order = layers
    elif policy == "pin_last_layers":
        order = list(reversed(layers))
    elif policy == "pin_highest_reload_cost":
        order = sorted(layers, key=lambda i: costs.get(i, 0) / max(sizes[i], 1),
                       reverse=True)
    elif policy == "exposed_cost":
        # Estimate reload time that remains exposed after the previous layer's
        # compute window, then rank by exposed cost per byte.
        exposed_costs = exposed_costs or costs
        order = sorted(layers, key=lambda i: exposed_costs.get(i, 0) / max(sizes[i], 1),
                       reverse=True)
    elif policy == "cyclic_stable":
        order = sorted(layers, key=lambda i: (
            costs.get(i, 0) / max(sizes[i], 1), -i), reverse=True)
    elif policy == "pin_evenly_spaced":
        possible = [i for i in layers if sizes[i] <= budget]
        count = min(len(possible), budget // max(1, int(statistics.median(sizes.values()))))
        anchors = [round(j * (len(layers) - 1) / max(count - 1, 1))
                   for j in range(count)] if count else []
        order = anchors + [i for i in layers if i not in anchors]
    else:
        raise ValueError(f"Unknown residency policy: {policy}")
    selected, used = [], 0
    for layer in order:
        if used + sizes[layer] <= budget:
            selected.append(layer)
            used += sizes[layer]
    return selected


def _step_summaries(run: dict):
    rows = []
    previous_ple_logical = 0
    for record in run["steps"]:
        timing = record["seconds"]
        bytes_info = record.get("packed_metric_delta") or {}
        ple_logical = record["ple_logical_bytes"] - previous_ple_logical
        previous_ple_logical = record["ple_logical_bytes"]
        rows.append({
            "step": record["step"],
            "stage": "prefill" if record["step"] == 0 else "decode",
            "predicted_token_id": record["predicted_token_id"],
            "latency_seconds": timing["forward_seconds"],
            "compute_seconds": timing["layer_compute_seconds"],
            "ssd_read_seconds": timing["file_read_seconds"],
            "lz4_decode_seconds": timing["decompression_seconds"],
            "reconstruction_seconds": timing["tensor_reconstruction_seconds"],
            "mlx_readiness_seconds": timing["mlx_array_construction_seconds"],
            "compressed_bytes": bytes_info.get("compressed_bytes_read", 0),
            "decompressed_bytes": bytes_info.get("decompressed_bytes", 0),
            "chunk_reads": bytes_info.get("chunk_reads", 0),
            "layers_reloaded": sum(not x["warm_hit"] for x in timing["layer_profile"]),
            "layers_warm_hit": sum(x["warm_hit"] for x in timing["layer_profile"]),
            "layer_evictions_total": record["layer_cache_evictions"],
            "layer_cache_bytes": record["layer_cache_bytes"],
            "ple_compressed_bytes": timing["ple_metrics_delta"].get(
                "compressed_bytes_read", 0),
            "ple_decompressed_bytes": timing["ple_metrics_delta"].get(
                "decompressed_bytes", 0),
            "ple_read_seconds": timing["ple_metrics_delta"].get(
                "storage_read_seconds", 0),
            "ple_decode_seconds": timing["ple_metrics_delta"].get(
                "decompression_seconds", 0),
            "ple_cache_hits_total": record["ple_cache_hits"],
            "ple_cache_misses_total": record["ple_cache_misses"],
            "ple_cache_bytes": record["ple_cache_bytes"],
            "ple_logical_bytes_total": record["ple_logical_bytes"],
            "ple_logical_bytes": ple_logical,
            "ssd_lower_bound_seconds_2mib": bytes_info.get(
                "compressed_bytes_read", 0) / 866_000_000,
            "lz4_lower_bound_seconds_12gbps": bytes_info.get(
                "decompressed_bytes", 0) / 12_100_000_000,
            "ssd_lower_bound_fraction_of_forward": (
                bytes_info.get("compressed_bytes_read", 0) / 866_000_000 /
                max(timing["forward_seconds"], 1e-12)),
            "lz4_lower_bound_fraction_of_forward": (
                bytes_info.get("decompressed_bytes", 0) / 12_100_000_000 /
                max(timing["forward_seconds"], 1e-12)),
            "layer_profile": timing["layer_profile"],
        })
    return rows


def _run_case(label, checkpoint, packed, ids, forwards, budget, sizes, costs,
              exposed_costs=None,
              policy="lru", ple_cache_mb=64):
    pins = _select_pins(policy, budget, sizes, costs, exposed_costs)
    print(f"[{label}] forwards={forwards} cache={budget} policy={policy} pins={pins}",
          flush=True)
    result = _run_one(checkpoint, packed, ids, forwards - 1, budget,
                      pinned_layers=pins, ple_cache_bytes=ple_cache_mb * 1024**2)
    rows = _step_summaries(result)
    decoded = rows[1:]
    steady = [row["latency_seconds"] for row in rows if row["step"] >= 4]
    decode_values = [row["latency_seconds"] for row in decoded]
    transient_layer_bytes = (0 if result["layer_cache_bytes"] >= sum(sizes.values())
                             else max(sizes.values()))
    result_summary = {
        "label": label, "policy": policy, "warm_budget_bytes": budget,
        "pinned_layers": pins, "pinned_bytes": sum(sizes[i] for i in pins),
        "max_layer_parameter_bytes": max(sizes.values()),
        "transient_layer_bytes": transient_layer_bytes,
        "global_parameter_bytes": result["global_parameter_bytes"],
        "layer_cache_bytes": result["layer_cache_bytes"],
        "warm_layer_fraction": result["layer_cache_bytes"] / max(1, sum(sizes.values())),
        "peak_parameter_residency_estimate_bytes": result["global_parameter_bytes"] +
            result["layer_cache_bytes"] + transient_layer_bytes + result["ple_cache_bytes"],
        "decode_tokens_measured": len(decoded),
        "decode_mean_seconds_per_token": statistics.mean(
            [row["latency_seconds"] for row in decoded]) if decoded else None,
        "decode_median_seconds_per_token": statistics.median(
            [row["latency_seconds"] for row in decoded]) if decoded else None,
        "decode_p95_seconds_per_token": _percentile(
            decode_values, .95),
        "decode_min_seconds_per_token": min(decode_values) if decode_values else None,
        "decode_max_seconds_per_token": max(decode_values) if decode_values else None,
        "decode_steady_tokens5_32_mean_seconds": statistics.mean(steady) if steady else None,
        "decode_steady_tokens5_32_median_seconds": statistics.median(steady) if steady else None,
        "decode_tokens_per_second": (1 / statistics.mean(
            [row["latency_seconds"] for row in decoded]) if decoded and
            statistics.mean([row["latency_seconds"] for row in decoded]) else None),
        "mean_ssd_bytes_per_decode_token": statistics.mean(
            [row["compressed_bytes"] for row in decoded]) if decoded else None,
        "mean_decompressed_bytes_per_decode_token": statistics.mean(
            [row["decompressed_bytes"] for row in decoded]) if decoded else None,
        "mean_ple_compressed_bytes_per_decode_token": statistics.mean(
            [row["ple_compressed_bytes"] for row in decoded]) if decoded else None,
        "mean_layer_compute_seconds_per_decode_token": statistics.mean(
            [row["compute_seconds"] for row in decoded]) if decoded else None,
        "mean_file_read_seconds_per_decode_token": statistics.mean(
            [row["ssd_read_seconds"] for row in decoded]) if decoded else None,
        "mean_decompression_seconds_per_decode_token": statistics.mean(
            [row["lz4_decode_seconds"] for row in decoded]) if decoded else None,
        "mean_reconstruction_seconds_per_decode_token": statistics.mean(
            [row["reconstruction_seconds"] for row in decoded]) if decoded else None,
        "mean_mlx_readiness_seconds_per_decode_token": statistics.mean(
            [row["mlx_readiness_seconds"] for row in decoded]) if decoded else None,
        "layer_cache_hit_rate": result["steps"][-1]["layer_cache_hits"] /
            max(1, result["steps"][-1]["layer_cache_hits"] +
                result["steps"][-1]["layer_cache_misses"]),
        "cache_evictions": result["steps"][-1]["layer_cache_evictions"],
        "layer_cache_hits": result["layer_cache_hits"],
        "layer_cache_misses": result["layer_cache_misses"],
        "layer_reloads_per_token": [row["layers_reloaded"] for row in decoded],
        "modelvm_setup_and_global_seconds": result["global_parameter_load_seconds"],
        "model_construction_seconds": result["model_construction_seconds"],
        "total_case_seconds": result["elapsed_seconds_including_setup_and_global_load"],
        "prefill_seconds_including_global_setup": result["model_construction_seconds"] +
            result["global_parameter_load_seconds"] + rows[0]["latency_seconds"],
        "prefill_ms_per_prompt_token": 1000 * (result["model_construction_seconds"] +
            result["global_parameter_load_seconds"] + rows[0]["latency_seconds"]) /
            max(1, len(ids)),
        "prefill_prompt_tokens_per_second": len(ids) / max(1e-9,
            result["model_construction_seconds"] + result["global_parameter_load_seconds"] +
            rows[0]["latency_seconds"]),
        "global_setup_packed_metrics": result["setup_packed_metric_delta"],
        "ple_cache_final_bytes": result["ple_cache_bytes"],
        "ple_cache_hits": result["ple_cache_hits"],
        "ple_cache_misses": result["ple_cache_misses"],
        "ple_cache_evictions": result["ple_cache_evictions"],
        "ple_logical_bytes": result["ple_logical_bytes"],
        "logical_parameter_bytes_touched_per_forward": sum(sizes.values()) +
            result["global_parameter_bytes"] +
            statistics.mean([row["ple_logical_bytes"] for row in rows]),
        "process_rss_highwater_bytes": result["peak_process_rss_bytes"],
        "mlx_active_memory_bytes": result["mlx_active_memory_bytes"],
        "mlx_peak_memory_bytes": result["mlx_peak_memory_bytes"],
        "steps": rows,
    }
    return result_summary


def _percentile(values, p):
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, math.ceil(p * len(s)) - 1)]


def run(checkpoint: Path, packed: Path, inventory: Path, output_dir: Path,
        prompt: str, decode_tokens: int, warm_budgets_gib: list[float],
        sweep_tokens: int, policies: list[str], policy_budget_gib: float,
        ple_cache_mb: int):
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    ids = tokenizer(prompt, return_tensors="np", add_special_tokens=True)["input_ids"][0].tolist()
    sizes = layer_sizes(inventory)
    layer_bytes = sum(sizes.values())
    costs = {i: 1.0 for i in sizes}
    cases = []

    # The source-file path with all useful layer weights warm is the safest
    # maximum-warm reference. It leaves the multi-gigabyte PLE table sliced.
    ref = _run_case("source_max_warm", checkpoint, None, ids, decode_tokens,
                    layer_bytes, sizes, costs, policy="lru", ple_cache_mb=ple_cache_mb)
    cases.append(ref)
    (output_dir / "gemma_e2b_source_max_warm.json").write_text(
        json.dumps(ref, indent=2) + "\n")
    vm_max = _run_case("modelvm_max_warm", checkpoint, packed, ids, decode_tokens,
                       layer_bytes, sizes, costs, policy="lru", ple_cache_mb=ple_cache_mb)
    cases.append(vm_max)
    measured = {}
    computes = {}
    for step in vm_max["steps"]:
        for entry in step["layer_profile"]:
            if not entry["warm_hit"]:
                measured[entry["layer"]] = (entry.get("ssd_read_seconds", 0) +
                                             entry.get("decompression_seconds", 0) +
                                             entry.get("reconstruction_seconds", 0) +
                                             entry.get("array_construction_seconds", 0))
            if entry.get("compute_seconds", 0):
                computes[entry["layer"]] = entry["compute_seconds"]
    costs = measured or costs
    exposed = {layer: max(0.0, costs.get(layer, 0.0) -
                          computes.get(layer - 1, 0.0)) for layer in sizes}

    (output_dir / "gemma_e2b_modelvm_max_warm.json").write_text(
        json.dumps(vm_max, indent=2) + "\n")

    airllm = _run_case("airllm_one_layer_source", checkpoint, None, ids,
                       max(2, sweep_tokens), 0, sizes, costs,
                       policy="lru", ple_cache_mb=ple_cache_mb)
    cases.append(airllm)
    (output_dir / "gemma_e2b_airllm_one_layer.json").write_text(
        json.dumps(airllm, indent=2) + "\n")

    budget_cases = []
    for gib in warm_budgets_gib:
        budget = min(layer_bytes, int(gib * 1024**3))
        if budget >= layer_bytes:
            continue
        forwards = max(2, sweep_tokens)
        case = _run_case(f"lru_{gib:g}GiB", checkpoint, packed, ids, forwards,
                         budget, sizes, costs, exposed, "lru", ple_cache_mb)
        cases.append(case)
        budget_cases.append(case)
        (output_dir / f"gemma_e2b_{case['label']}.json").write_text(
            json.dumps(case, indent=2) + "\n")

    policy_cases = []
    policy_budget = min(layer_bytes, int(policy_budget_gib * 1024**3))
    for policy in policies:
        if policy == "lru":
            continue
        case = _run_case(f"{policy}_{policy_budget_gib:g}GiB", checkpoint, packed,
                         ids, max(2, sweep_tokens), policy_budget, sizes, costs,
                         exposed, policy, ple_cache_mb)
        cases.append(case)
        policy_cases.append(case)
        (output_dir / f"gemma_e2b_{case['label']}.json").write_text(
            json.dumps(case, indent=2) + "\n")

    reference_decode_seconds = ref["decode_mean_seconds_per_token"]
    pareto = []
    for case in [vm_max, *budget_cases]:
        decode_seconds = case["decode_mean_seconds_per_token"]
        pareto.append({"label": case["label"],
                       "warm_layer_bytes": case["warm_budget_bytes"],
                       "actual_warm_layer_bytes": case["layer_cache_bytes"],
                       "estimated_total_parameter_residency_bytes":
                           case["peak_parameter_residency_estimate_bytes"],
                       "decode_seconds_per_token": decode_seconds,
                       "decode_tokens_per_second": case["decode_tokens_per_second"],
                       "slowdown_vs_source_max_warm": decode_seconds /
                           max(reference_decode_seconds or 0, 1e-12),
                       "compressed_bytes_per_token":
                           case["mean_ssd_bytes_per_decode_token"],
                       "decompressed_bytes_per_token":
                           case["mean_decompressed_bytes_per_decode_token"]})
    throughput_thresholds = {}
    slowdown_thresholds = {}
    for target in (.25, .5, 1.0, 2.0):
        eligible = [item for item in pareto
                    if (item["decode_tokens_per_second"] or 0) >= target]
        throughput_thresholds[str(target)] = min(
            (item["warm_layer_bytes"] for item in eligible), default=None)
    for target in (20, 10, 5, 3, 2):
        eligible = [item for item in pareto
                    if item["slowdown_vs_source_max_warm"] <= target]
        slowdown_thresholds[str(target)] = min(
            (item["warm_layer_bytes"] for item in eligible), default=None)
    source_tokens = [row["predicted_token_id"] for row in ref["steps"]]
    modelvm_tokens = [row["predicted_token_id"] for row in vm_max["steps"]]

    all_rows = []
    for case in cases:
        for row in case["steps"]:
            all_rows.append({"case": case["label"], "policy": case["policy"],
                             "warm_budget_bytes": case["warm_budget_bytes"], **row})
    csv_path = output_dir / "gemma_e2b_token_trace.csv"
    if all_rows:
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
    layer_rows = []
    for case in cases:
        for step in case["steps"]:
            for layer in step["layer_profile"]:
                layer_rows.append({"case": case["label"], "policy": case["policy"],
                                   "step": step["step"], **layer})
    if layer_rows:
        with (output_dir / "gemma_e2b_layer_trace.csv").open("w", newline="") as f:
            fieldnames = list(dict.fromkeys(key for row in layer_rows for key in row))
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(layer_rows)
    _write_heatmap(cases, output_dir / "gemma_e2b_token_layer_heatmap.svg")
    report = {
        "model_id": "google/gemma-4-E2B", "dtype": "original checkpoint tensor dtypes",
        "prompt": prompt, "input_token_ids": ids, "decode_forward_count": decode_tokens,
        "warm_sweep_forwards_per_case": max(2, sweep_tokens),
        "layer_parameter_bytes_after_MLX_Gemma4_shared_KV_sanitization": layer_bytes,
        "layer_size_bytes": sizes, "profiled_layer_reload_cost_seconds": costs,
        "global_parameter_bytes": vm_max["global_parameter_bytes"],
        "ple_logical_tensor_bytes": 4_725_253_120,
        "ple_cache_budget_bytes": ple_cache_mb * 1024**2,
        "measured_storage_bandwidth_bytes_per_second_at_2mib": 866_000_000,
        "standalone_lz4_decode_bytes_per_second": 12_100_000_000,
        "cases": cases,
        "cache_budget_sweep": budget_cases,
        "policy_comparison": policy_cases,
        "memory_speed_pareto": pareto,
        "minimum_warm_bytes_by_tokens_per_second_target": throughput_thresholds,
        "minimum_warm_bytes_by_slowdown_target": slowdown_thresholds,
        "max_warm_generated_token_sequence_agreement": source_tokens == modelvm_tokens,
        "limitations": [
            "Maximum-warm reference is source-safetensors streaming with all text decoder layer arrays retained; it is not a full multimodal resident load.",
            "Shorter decode traces are used for low-cache points because sequential cold delivery is slow.",
            "No network/remote tier is involved.",
            "Operation-aligned per-layer cache is the current execution unit.",
        ],
    }
    (output_dir / "gemma_e2b_decode_benchmark.json").write_text(
        json.dumps(report, indent=2) + "\n")
    return report


def _write_heatmap(cases, path):
    selected = [case for case in cases if case["steps"]]
    columns = [(case, step) for case in selected for step in case["steps"]]
    cell, left, top = 14, 180, 48
    width, height = left + len(columns) * cell + 15, top + 35 * cell + 24
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="8" y="18" font-family="sans-serif" font-size="12">Gemma E2B layer residency by forward (blue=warm hit, red=reload)</text>']
    for layer in range(35):
        y = top + layer * cell
        parts.append(f'<text x="8" y="{y+11}" font-family="sans-serif" font-size="10">layer {layer}</text>')
    for col, (case, step) in enumerate(columns):
        x = left + col * cell
        label = f'{case["label"][:12]}:{step["step"]}'
        parts.append(f'<text transform="translate({x+8},{top-3}) rotate(-55)" font-family="sans-serif" font-size="8">{label}</text>')
        for layer in step["layer_profile"]:
            y = top + layer["layer"] * cell
            color = "#2b83ba" if layer["warm_hit"] else "#d7191c"
            parts.append(f'<rect x="{x}" y="{y}" width="{cell-1}" height="{cell-1}" fill="{color}"/>')
    parts.append('</svg>')
    path.write_text("\n".join(parts) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/checkpoints/gemma-4-E2B"))
    parser.add_argument("--packed", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-lz4"))
    parser.add_argument("--inventory", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/results/gemma_e2b_tensor_inventory.json"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/results/decode_benchmark"))
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--warm-budgets-gib", type=float, nargs="+",
                        default=[0, .5, 1, 1.5, 2, 2.5, 3, 3.5])
    parser.add_argument("--sweep-tokens", type=int, default=4)
    parser.add_argument("--policies", nargs="+", default=[
        "pin_first_layers", "pin_last_layers", "pin_evenly_spaced",
        "pin_highest_reload_cost", "cyclic_stable", "exposed_cost"])
    parser.add_argument("--policy-budget-gib", type=float, default=1.5)
    parser.add_argument("--ple-cache-mb", type=int, default=64)
    args = parser.parse_args()
    result = run(args.checkpoint, args.packed, args.inventory, args.output_dir,
                 args.prompt, args.decode_tokens, args.warm_budgets_gib,
                 args.sweep_tokens, args.policies, args.policy_budget_gib,
                 args.ple_cache_mb)
    print(json.dumps({"output_dir": str(args.output_dir),
                      "cases": len(result["cases"]),
                      "layer_bytes": result["layer_parameter_bytes_after_MLX_Gemma4_shared_KV_sanitization"]},
                     indent=2))


if __name__ == "__main__":
    main()
