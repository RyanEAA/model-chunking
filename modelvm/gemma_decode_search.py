"""Noise-tolerant residency threshold search for original Gemma 4 E2B."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path

from transformers import AutoTokenizer

from .gemma_decode_benchmark import layer_sizes
from .gemma_inference import _run_one

GiB = 1024 ** 3
MiB = 1024 ** 2
TARGET_TPS = (0.5, 1.0, 2.0, 5.0)
TARGET_SLOWDOWN = (10.0, 5.0, 3.0, 2.0)


def select_nested(order: list[int], budget: int, sizes: dict[int, int]) -> list[int]:
    """Select a prefix that fits; sets are nested for increasing budgets."""
    selected: list[int] = []
    used = 0
    for layer in order:
        size = sizes[layer]
        if used + size > budget:
            break
        selected.append(layer)
        used += size
    return selected


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)]


def _load_costs(path: Path, sizes: dict[int, int]):
    report = json.loads(path.read_text())
    costs = {int(k): float(v) for k, v in
             report["profiled_layer_reload_cost_seconds"].items()}
    # Prefer a stable cost/byte order, then account for the immediately
    # preceding layer's compute window when estimating exposed reload time.
    max_case = next(c for c in report["cases"] if c["label"] == "modelvm_max_warm")
    compute = {}
    for step in max_case["steps"]:
        if step["step"]:
            for item in step["layer_profile"]:
                compute[item["layer"]] = max(compute.get(item["layer"], 0.0),
                                               float(item.get("compute_seconds", 0)))
    exposed = {i: max(0.0, costs[i] - compute.get(i - 1, 0.0)) for i in sizes}
    cost_order = sorted(sizes, key=lambda i: (costs[i] / sizes[i], -i), reverse=True)
    exposed_order = sorted(sizes, key=lambda i: (exposed[i] / sizes[i], -i), reverse=True)
    return costs, exposed, cost_order, exposed_order


def summarize_run(raw: dict, requested: int, pins: list[int], sizes: dict[int, int],
                  label: str, repeat: int, policy: str):
    steps = raw["steps"]
    steady = [step for step in steps if step["step"] >= 5]
    latencies = [float(s["seconds"]["forward_seconds"]) for s in steady]
    mean_latency = statistics.mean(latencies)
    median_latency = statistics.median(latencies)
    actual = sum(sizes[i] for i in pins)
    last = steps[-1]
    byte_rows = [s["packed_metric_delta"] or {} for s in steady]
    def mean_metric(field):
        return statistics.mean(float(x.get(field, 0)) for x in byte_rows)
    ssd_bytes = mean_metric("compressed_bytes_read")
    decoded_bytes = mean_metric("decompressed_bytes")
    file_times = [float(s["seconds"]["file_read_seconds"]) for s in steady]
    decode_times = [float(s["seconds"]["decompression_seconds"]) for s in steady]
    reconstruction = [float(s["seconds"]["tensor_reconstruction_seconds"]) for s in steady]
    readiness = [float(s["seconds"]["mlx_array_construction_seconds"] +
                        s["seconds"]["module_update_seconds"]) for s in steady]
    compute = [float(s["seconds"]["layer_compute_seconds"]) for s in steady]
    reloads = [sum(not l["warm_hit"] for l in s["seconds"]["layer_profile"])
               for s in steady]
    lz4_floor = decoded_bytes / 12_100_000_000
    storage_floor = ssd_bytes / 866_000_000
    return {
        "label": label, "repeat": repeat, "policy": policy,
        "requested_layer_budget_bytes": requested,
        "selected_pinned_bytes": actual, "selected_layers": pins,
        "selected_layer_count": len(pins),
        "number_of_steady_tokens": len(steady),
        "steady_tokens_per_second_mean": 1 / mean_latency,
        "steady_tokens_per_second_median": 1 / median_latency,
        "steady_latency_mean_ms": 1000 * mean_latency,
        "steady_latency_stddev_ms": 1000 * statistics.stdev(latencies) if len(latencies) > 1 else 0,
        "steady_latency_min_ms": 1000 * min(latencies),
        "steady_latency_max_ms": 1000 * max(latencies),
        "steady_latency_p50_ms": 1000 * median_latency,
        "steady_latency_p95_ms": 1000 * _percentile(latencies, .95),
        "steady_token_latencies_ms": [1000 * x for x in latencies],
        "prefill_including_setup_seconds": raw["model_construction_seconds"] +
            raw["global_parameter_load_seconds"] +
            float(steps[0]["seconds"]["forward_seconds"]),
        "first_decode_ms": 1000 * float(steps[1]["seconds"]["forward_seconds"]),
        "compressed_bytes_per_token": ssd_bytes,
        "decompressed_bytes_per_token": decoded_bytes,
        "ple_compressed_bytes_per_token": statistics.mean(
            float(s["seconds"]["ple_metrics_delta"].get("compressed_bytes_read", 0))
            for s in steady),
        "logical_layer_bytes_touched_per_token": sum(sizes.values()),
        "layer_reloads_per_token": statistics.mean(reloads),
        "decompressions_per_token": statistics.mean(
            float(x.get("decompressions", 0)) for x in byte_rows),
        "file_read_ms_per_token": 1000 * statistics.mean(file_times),
        "lz4_decode_plus_sha_ms_per_token": 1000 * statistics.mean(decode_times),
        "reconstruction_ms_per_token": 1000 * statistics.mean(reconstruction),
        "mlx_readiness_ms_per_token": 1000 * statistics.mean(readiness),
        "layer_compute_ms_per_token": 1000 * statistics.mean(compute),
        "scheduler_overhead_ms_per_token": max(0.0, 1000 * (mean_latency -
            statistics.mean(file_times) - statistics.mean(decode_times) -
            statistics.mean(reconstruction) - statistics.mean(readiness) -
            statistics.mean(compute))),
        "exposed_parameter_wait_ms_per_token": 1000 * max(0.0,
            statistics.mean(file_times) + statistics.mean(decode_times) +
            statistics.mean(reconstruction) + statistics.mean(readiness)),
        "ssd_lower_bound_ms_per_token_at_866MBps": 1000 * storage_floor,
        "lz4_lower_bound_ms_per_token_at_12_1GBps": 1000 * lz4_floor,
        "layer_cache_bytes_at_end": int(last["layer_cache_bytes"]),
        "global_parameter_bytes": int(raw["global_parameter_bytes"]),
        "ple_cache_bytes": int(raw["ple_cache_bytes"]),
        "transient_parameter_bytes_estimate": (0 if len(pins) == len(sizes)
            else max(sizes.values())),
        "mlx_active_memory_bytes": int(raw["mlx_active_memory_bytes"]),
        "mlx_peak_memory_bytes": int(raw["mlx_peak_memory_bytes"]),
        "process_rss_highwater_bytes": int(raw["peak_process_rss_bytes"]),
        "layer_cache_hits_total": int(raw["layer_cache_hits"]),
        "layer_cache_misses_total": int(raw["layer_cache_misses"]),
        "layer_evictions_total": int(raw["layer_cache_evictions"]),
        "steady_layer_warm_hit_rate": max(0.0, 1 - statistics.mean(reloads) / len(sizes)),
        "layer_evictions_per_generated_token": raw["layer_cache_evictions"] /
            max(1, len(steps) - 1),
        "unique_layers_streamed_per_token": statistics.mean(reloads),
    }


def run_point(label: str, budget: int, order: list[int], sizes: dict[int, int],
              checkpoint: Path, packed: Path, token_ids: list[int], output: Path,
              repeats: int, generated: int, ple_bytes: int, policy: str):
    pins = select_nested(order, budget, sizes)
    actual = sum(sizes[i] for i in pins)
    points = []
    for repeat in range(repeats):
        print(f"[{label}] rep={repeat + 1}/{repeats} requested={budget} "
              f"selected={actual} layers={len(pins)} tokens={generated}", flush=True)
        raw = _run_one(checkpoint, packed, token_ids, generated, budget,
                       pinned_layers=pins, ple_cache_bytes=ple_bytes)
        point = summarize_run(raw, budget, pins, sizes, label, repeat + 1, policy)
        points.append(point)
        output.parent.mkdir(parents=True, exist_ok=True)
        with (output / "runs.jsonl").open("a") as f:
            f.write(json.dumps(point) + "\n")
        del raw
    return points


def _aggregate(points: list[dict]):
    latencies = [x for p in points for x in p["steady_token_latencies_ms"]]
    med_latency = statistics.median(latencies)
    tps = [1000 / (p.get("steady_latency_pooled_p50_ms") or
                   p["steady_latency_p50_ms"]) for p in points]
    merged = dict(points[-1])
    merged.update({
        "repeat_count": len(points),
        "steady_tokens_per_second_median_of_repeats": 1000 / med_latency,
        "steady_tokens_per_second_mean_of_repeats": statistics.mean(tps),
        "steady_tokens_per_second_stddev_of_repeats": statistics.stdev(tps) if len(tps) > 1 else 0,
        "steady_tokens_per_second_min_of_repeats": min(tps),
        "steady_tokens_per_second_max_of_repeats": max(tps),
        "steady_latency_p50_ms_median_of_repeats": statistics.median(latencies),
        "steady_latency_pooled_mean_ms": statistics.mean(latencies),
        "steady_latency_pooled_stddev_ms": statistics.stdev(latencies) if len(latencies) > 1 else 0,
        "steady_latency_pooled_min_ms": min(latencies),
        "steady_latency_pooled_max_ms": max(latencies),
        "steady_latency_pooled_p50_ms": med_latency,
        "steady_latency_pooled_p95_ms": _percentile(latencies, .95),
        "steady_tokens_per_second_pooled_median": 1000 / med_latency,
        "steady_token_latencies_ms": latencies,
    })
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("/Volumes/SanDISK/modelvm/checkpoints/gemma-4-E2B"))
    parser.add_argument("--packed", type=Path, default=Path("/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-lz4"))
    parser.add_argument("--inventory", type=Path, default=Path("/Volumes/SanDISK/modelvm/results/gemma_e2b_tensor_inventory.json"))
    parser.add_argument("--cost-report", type=Path, default=Path("/Volumes/SanDISK/modelvm/results/decode_frontier/gemma_e2b_decode_benchmark.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("/Volumes/SanDISK/modelvm/results/decode_binary_search"))
    parser.add_argument("--generated-tokens", type=int, default=20,
                        help="tokens 5 onward provide the required 16 steady samples")
    parser.add_argument("--baseline-repeats", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=1,
                        help="repeats for initial anchors; borderline repeats are added")
    parser.add_argument("--policy-compare-tokens", type=int, default=20)
    parser.add_argument("--tolerance-mib", type=int, default=64)
    parser.add_argument("--fallback-tolerance-mib", type=int, default=128)
    parser.add_argument("--fresh", action="store_true",
                        help="start a new search even if a prior result exists")
    parser.add_argument("--prompt", default="The capital of France is")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    existing_report = out / "binary_search_results.json"
    if existing_report.exists() and not args.fresh:
        refine_existing(existing_report, args)
        return
    sizes = layer_sizes(args.inventory)
    total = sum(sizes.values())
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    ids = tokenizer(args.prompt, return_tensors="np", add_special_tokens=True)["input_ids"][0].tolist()
    costs, exposed, cost_order, exposed_order = _load_costs(args.cost_report, sizes)
    first_order = list(range(len(sizes)))

    # Policy comparison at a representative constrained point; all use the
    # same actual bytes whenever a given ranking permits it.
    compare_budget = int(1.5 * GiB)
    comparisons = {}
    for name, order in (("pin_first", first_order), ("reload_cost", cost_order),
                        ("exposed_cost", exposed_order)):
        points = run_point(f"policy_{name}_1.5GiB", compare_budget, order, sizes,
                           args.checkpoint, args.packed, ids, out, 1,
                           args.policy_compare_tokens, 16 * MiB, name)
        comparisons[name] = _aggregate(points)
    selected_policy = max(comparisons, key=lambda k:
                          comparisons[k]["steady_tokens_per_second_median_of_repeats"])
    order = {"pin_first": first_order, "reload_cost": cost_order,
             "exposed_cost": exposed_order}[selected_policy]
    print(f"selected nested policy={selected_policy}", flush=True)

    # Independently repeat the maximum-warm ModelVM baseline before target search.
    baseline_runs = run_point("maximum_warm_baseline", total, list(range(len(sizes))), sizes,
                              args.checkpoint, args.packed, ids, out,
                              args.baseline_repeats, 32, 16 * MiB, "all_warm")
    baseline = _aggregate(baseline_runs)
    baseline_latency = float(baseline["steady_latency_p50_ms_median_of_repeats"])
    baseline_tps = 1000 / baseline_latency

    # Anchor curve points are shared by every threshold search.
    budgets = sorted(set([int(1.5 * GiB), int(2 * GiB), int(2.5 * GiB),
                          int(3 * GiB), total]))
    point_cache: dict[int, dict] = {total: baseline}
    for budget in budgets[:-1]:
        sample = run_point(f"anchor_{budget}", budget, order, sizes, args.checkpoint,
                           args.packed, ids, out, args.repeats,
                           args.generated_tokens, 16 * MiB, selected_policy)
        point_cache[budget] = _aggregate(sample)

    # Search every target over shared discrete residency states. The midpoint
    # is requested bytes, while comparisons and termination use effective bytes.
    target_specs = [("tps", t) for t in TARGET_TPS] + [("slowdown", t) for t in TARGET_SLOWDOWN]
    searches = {}
    for kind, target in target_specs:
        def passes(point):
            speed = point["steady_tokens_per_second_median_of_repeats"]
            if kind == "tps":
                return speed >= target * 1.05
            return speed >= baseline_tps / (target * .95)

        ordered = sorted(point_cache.values(), key=lambda p: p["selected_pinned_bytes"])
        passing = [p for p in ordered if passes(p)]
        failing = [p for p in ordered if not passes(p)]
        if not passing:
            searches[f"{kind}_{target:g}"] = {"status": "NOT REACHED", "target": target}
            continue
        upper = min(passing, key=lambda p: p["selected_pinned_bytes"])
        lower = max((p for p in failing if p["selected_pinned_bytes"] < upper["selected_pinned_bytes"]),
                    key=lambda p: p["selected_pinned_bytes"], default=None)
        retries = 0
        while lower and upper["selected_pinned_bytes"] - lower["selected_pinned_bytes"] > args.tolerance_mib * MiB:
            requested = (int(lower["requested_layer_budget_bytes"]) +
                         int(upper["requested_layer_budget_bytes"])) // 2
            candidate_layers = select_nested(order, requested, sizes)
            effective = sum(sizes[i] for i in candidate_layers)
            existing = next((p for p in point_cache.values()
                             if p["selected_pinned_bytes"] == effective), None)
            if existing:
                if effective == lower["selected_pinned_bytes"] or effective == upper["selected_pinned_bytes"]:
                    break
                candidate = existing
            else:
                reps = 1
                sample = run_point(f"search_{kind}_{target:g}_{effective}", requested,
                                   order, sizes, args.checkpoint, args.packed, ids, out,
                                   reps, args.generated_tokens, 16 * MiB, selected_policy)
                candidate = _aggregate(sample)
                point_cache[effective] = candidate
            # Borderline region gets two further independent repeats at most.
            speed = candidate["steady_tokens_per_second_median_of_repeats"]
            scalar = speed / target if kind == "tps" else speed * target / baseline_tps
            borderline = .95 <= scalar <= 1.05
            if borderline and retries < 2:
                more = run_point(f"repeat_{kind}_{target:g}_{effective}", requested,
                                 order, sizes, args.checkpoint, args.packed, ids, out,
                                 2, args.generated_tokens, 16 * MiB, selected_policy)
                candidate = _aggregate([candidate, *more])
                point_cache[effective] = candidate
                retries += 1
            if passes(candidate):
                upper = candidate
            else:
                lower = candidate
        searches[f"{kind}_{target:g}"] = {
            "status": "REACHED", "target": target,
            "smallest_passing": upper,
            "previous_failing": lower,
            "uncertainty_bytes": (upper["selected_pinned_bytes"] -
                                  lower["selected_pinned_bytes"]) if lower else None,
            "decision_rule": "pass at >=105% target, fail at <=95%; borderline repeated up to twice",
        }

    points = sorted(point_cache.values(), key=lambda p: p["selected_pinned_bytes"])
    # Flag any reproducible direction violation; monotonicity is an empirical
    # diagnostic, never assumed by the threshold report.
    violations = []
    for a, b in zip(points, points[1:]):
        if b["steady_tokens_per_second_median_of_repeats"] < a["steady_tokens_per_second_median_of_repeats"] * .9:
            violations.append({"lower_budget": a, "higher_budget": b})

    thresholds = []
    for kind, target in target_specs:
        result = searches.get(f"{kind}_{target:g}", {})
        item = result.get("smallest_passing")
        thresholds.append({"kind": kind, "target": target,
                           "status": result.get("status", "NOT REACHED"),
                           "budget_bytes": item.get("selected_pinned_bytes") if item else None,
                           "warm_layers": item.get("selected_layer_count") if item else None,
                           "median_tok_s": item.get("steady_tokens_per_second_median_of_repeats") if item else None,
                           "compressed_GB_per_token": item.get("compressed_bytes_per_token", 0) / 1e9 if item else None,
                           "slowdown": baseline_tps / item["steady_tokens_per_second_median_of_repeats"] if item else None})

    report = {
        "model": "google/gemma-4-E2B", "dtype": "original BF16 checkpoint; no quantization",
        "fixed_prompt": args.prompt, "input_token_ids": ids,
        "layer_bytes_total": total, "layer_sizes_bytes": sizes,
        "global_text_parameter_bytes": baseline["global_parameter_bytes"],
        "ple_cache_budget_bytes": 16 * MiB,
        "baseline": baseline,
        "baseline_repeat_runs": baseline_runs,
        "reference_baseline_source": "ModelVM maximum useful warm; source-streamed reference remains in prior frontier report",
        "selected_policy": selected_policy,
        "policy_comparison_1_5GiB": comparisons,
        "ranking": order,
        "profiled_reload_cost_seconds": costs,
        "profiled_exposed_reload_cost_seconds": exposed,
        "points": points, "searches": searches, "threshold_summary": thresholds,
        "monotonicity_violations_over_10_percent": violations,
        "anchor_requested_budgets_bytes": budgets,
        "rules": {"steady_tokens": "decode forwards step >= 5; 16 samples when generated_tokens=20",
                  "target_pass_band": 1.05, "target_fail_band": .95,
                  "requested_interval_tolerance_bytes": args.tolerance_mib * MiB,
                  "fallback_tolerance_bytes": args.fallback_tolerance_mib * MiB,
                  "minimum_repeats_near_boundary": 3,
                  "search_monotonicity_assumption_checked": True},
        "limitations": [
            "All points use one fixed prompt and greedy generated-token sequence.",
            "Storage read timers include OS page-cache effects and do not guarantee physical SSD traffic.",
            "LZ4 runtime stage includes SHA verification and Python overhead; standalone codec throughput is only a lower-bound comparator.",
            "MLX maximum-warm reference retains decoder layers and global text parameters, not full multimodal PLE weights.",
        ]}
    (out / "binary_search_results.json").write_text(json.dumps(report, indent=2) + "\n")
    with (out / "binary_search_points.csv").open("w", newline="") as f:
        fields = ["label", "requested_layer_budget_bytes", "selected_pinned_bytes", "selected_layer_count",
                  "steady_tokens_per_second_median_of_repeats", "steady_latency_p50_ms_median_of_repeats",
                  "steady_latency_pooled_mean_ms", "steady_latency_pooled_stddev_ms",
                  "steady_latency_pooled_min_ms", "steady_latency_pooled_max_ms",
                  "steady_latency_pooled_p50_ms", "steady_latency_pooled_p95_ms",
                  "steady_latency_p95_ms", "compressed_bytes_per_token", "decompressed_bytes_per_token",
                  "layer_reloads_per_token", "file_read_ms_per_token", "lz4_decode_plus_sha_ms_per_token",
                  "reconstruction_ms_per_token", "mlx_readiness_ms_per_token", "layer_compute_ms_per_token",
                  "global_parameter_bytes", "ple_cache_bytes", "transient_parameter_bytes_estimate",
                  "mlx_active_memory_bytes", "mlx_peak_memory_bytes", "process_rss_highwater_bytes"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(points)
    with (out / "threshold_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(thresholds[0]))
        writer.writeheader(); writer.writerows(thresholds)
    _plot(points, out / "warm_memory_vs_toks.svg", "steady tokens/sec")
    _plot(points, out / "warm_memory_vs_ssd_bytes.svg", "compressed GB per token")
    print(json.dumps({"selected_policy": selected_policy,
                      "baseline_tps": baseline_tps,
                      "points": len(points), "output": str(out)}, indent=2))


def refine_existing(report_path: Path, args):
    """Repeat borderline anchor points and resolve discrete thresholds."""
    report = json.loads(report_path.read_text())
    out = report_path.parent
    sizes = {int(k): int(v) for k, v in report["layer_sizes_bytes"].items()}
    order = [int(i) for i in report["ranking"]]
    point_cache = {int(p["selected_pinned_bytes"]): p for p in report["points"]}
    baseline = report["baseline"]
    baseline_tps = float(baseline["steady_tokens_per_second_median_of_repeats"])
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    ids = tokenizer(args.prompt, return_tensors="np", add_special_tokens=True)["input_ids"][0].tolist()
    total = sum(sizes.values())
    target_specs = [("tps", t) for t in TARGET_TPS] + [("slowdown", t) for t in TARGET_SLOWDOWN]

    def score(point, kind, target):
        speed = float(point["steady_tokens_per_second_median_of_repeats"])
        return speed / target if kind == "tps" else speed * target / baseline_tps

    # Anchors near any decision band need the same repeat treatment as search
    # midpoints. A repeated point is classified by its pooled median against
    # the target itself; the +/-5% bands are used to trigger extra sampling.
    for effective, point in list(point_cache.items()):
        is_borderline = any(.95 <= score(point, kind, target) <= 1.05
                            for kind, target in target_specs)
        existing_repeats = int(point.get("repeat_count", 1))
        if is_borderline and existing_repeats < 3:
            needed = 3 - existing_repeats
            requested = int(point["requested_layer_budget_bytes"])
            additions = run_point(f"boundary_repeat_{effective}", requested, order,
                                  sizes, args.checkpoint, args.packed, ids, out,
                                  needed, args.generated_tokens, 16 * MiB,
                                  report["selected_policy"])
            point = _aggregate([point, *additions])
            point_cache[effective] = point

    searches = {}
    for kind, target in target_specs:
        def passed(point):
            s = score(point, kind, target)
            # Clearly separated points use the noise guard. Repeated borderline
            # points are decided by their pooled median, as specified.
            if .95 <= s <= 1.05 and int(point.get("repeat_count", 1)) >= 3:
                return s >= 1.0
            return s >= 1.05

        ordered = sorted(point_cache.values(), key=lambda p: p["selected_pinned_bytes"])
        passing = [p for p in ordered if passed(p)]
        if not passing:
            searches[f"{kind}_{target:g}"] = {"status": "NOT REACHED", "target": target}
            continue
        upper = min(passing, key=lambda p: p["selected_pinned_bytes"])
        lower = max((p for p in ordered if not passed(p) and
                     p["selected_pinned_bytes"] < upper["selected_pinned_bytes"]),
                    key=lambda p: p["selected_pinned_bytes"], default=None)
        granularity_limited = False
        while lower and upper["selected_pinned_bytes"] - lower["selected_pinned_bytes"] > args.tolerance_mib * MiB:
            requested = (int(lower["requested_layer_budget_bytes"]) +
                         int(upper["requested_layer_budget_bytes"])) // 2
            pins = select_nested(order, requested, sizes)
            effective = sum(sizes[i] for i in pins)
            if effective in (lower["selected_pinned_bytes"], upper["selected_pinned_bytes"]):
                granularity_limited = True
                break
            candidate = point_cache.get(effective)
            if candidate is None:
                initial = run_point(f"refine_{kind}_{target:g}_{effective}", requested,
                                    order, sizes, args.checkpoint, args.packed, ids,
                                    out, 1, args.generated_tokens, 16 * MiB,
                                    report["selected_policy"])
                candidate = _aggregate(initial)
                s = score(candidate, kind, target)
                if .95 <= s <= 1.05:
                    more = run_point(f"refine_repeat_{kind}_{target:g}_{effective}",
                                     requested, order, sizes, args.checkpoint,
                                     args.packed, ids, out, 2, args.generated_tokens,
                                     16 * MiB, report["selected_policy"])
                    candidate = _aggregate([candidate, *more])
                point_cache[effective] = candidate
            if passed(candidate):
                upper = candidate
            else:
                lower = candidate
        searches[f"{kind}_{target:g}"] = {
            "status": "REACHED", "target": target,
            "smallest_passing": upper, "previous_failing": lower,
            "uncertainty_bytes": upper["selected_pinned_bytes"] -
                lower["selected_pinned_bytes"] if lower else None,
            "granularity_limited": granularity_limited,
            "decision_rule": "clear points use +/-5% guard; repeated borderline points classified by pooled median",
        }

    points = sorted(point_cache.values(), key=lambda p: p["selected_pinned_bytes"])
    for point in points:
        point["transient_parameter_bytes_estimate"] = (
            0 if point["selected_layer_count"] == len(sizes) else max(sizes.values()))
        point["steady_layer_warm_hit_rate"] = max(0.0,
            1 - float(point["unique_layers_streamed_per_token"]) / len(sizes))
        point["layer_evictions_per_generated_token"] = (
            float(point.get("layer_evictions_total", 0)) /
            max(1, int(point.get("number_of_steady_tokens", 1))))
    violations = []
    for a, b in zip(points, points[1:]):
        if b["steady_tokens_per_second_median_of_repeats"] < a["steady_tokens_per_second_median_of_repeats"] * .9:
            violations.append({"lower_budget_bytes": a["selected_pinned_bytes"],
                               "higher_budget_bytes": b["selected_pinned_bytes"],
                               "lower_tok_s": a["steady_tokens_per_second_median_of_repeats"],
                               "higher_tok_s": b["steady_tokens_per_second_median_of_repeats"],
                               "repeated_to_resolve": False})
    thresholds = []
    for kind, target in target_specs:
        result = searches.get(f"{kind}_{target:g}", {})
        item = result.get("smallest_passing")
        previous = result.get("previous_failing")
        thresholds.append({"kind": kind, "target": target,
                           "status": result.get("status", "NOT REACHED"),
                           "budget_bytes": item.get("selected_pinned_bytes") if item else None,
                           "requested_budget_bytes": item.get("requested_layer_budget_bytes") if item else None,
                           "warm_layers": item.get("selected_layer_count") if item else None,
                           "median_tok_s": item.get("steady_tokens_per_second_median_of_repeats") if item else None,
                           "compressed_GB_per_token": item.get("compressed_bytes_per_token", 0) / 1e9 if item else None,
                           "slowdown": baseline_tps / item["steady_tokens_per_second_median_of_repeats"] if item else None,
                           "previous_failing_bytes": previous.get("selected_pinned_bytes") if previous else None,
                           "previous_failing_tok_s": previous.get("steady_tokens_per_second_median_of_repeats") if previous else None,
                           "uncertainty_bytes": result.get("uncertainty_bytes"),
                           "granularity_limited": result.get("granularity_limited", False)})
    # Collect true per-token stage medians at the resolved thresholds. The
    # original search summary keeps per-token latency samples; this targeted
    # profiling pass retains stage timing samples without rerunning the full
    # sweep.
    stage_profiles = dict(report.get("threshold_stage_profiles", {}))
    for kind, target in target_specs:
        search = searches.get(f"{kind}_{target:g}", {})
        point = search.get("smallest_passing")
        if not point:
            continue
        key = str(point["selected_pinned_bytes"])
        if key in stage_profiles:
            continue
        print(f"[stage-profile] {key} bytes, {point['selected_layer_count']} layers", flush=True)
        raw = _run_one(args.checkpoint, args.packed, ids,
                       args.generated_tokens,
                       int(point["requested_layer_budget_bytes"]),
                       pinned_layers=[int(i) for i in point["selected_layers"]],
                       ple_cache_bytes=16 * MiB)
        sampled = [s for s in raw["steps"] if s["step"] >= 5]
        stage_values = {"file_read_ms": [], "lz4_decode_plus_sha_ms": [],
                        "reconstruction_ms": [], "mlx_readiness_ms": [],
                        "layer_compute_ms": [], "scheduler_residual_ms": [],
                        "exposed_parameter_wait_ms": []}
        for step in sampled:
            timing = step["seconds"]
            fields = {
                "file_read_ms": 1000 * timing["file_read_seconds"],
                "lz4_decode_plus_sha_ms": 1000 * timing["decompression_seconds"],
                "reconstruction_ms": 1000 * timing["tensor_reconstruction_seconds"],
                "mlx_readiness_ms": 1000 * (timing["mlx_array_construction_seconds"] +
                                              timing["module_update_seconds"]),
                "layer_compute_ms": 1000 * timing["layer_compute_seconds"],
            }
            fields["scheduler_residual_ms"] = max(0.0,
                1000 * timing["forward_seconds"] - sum(fields.values()))
            fields["exposed_parameter_wait_ms"] = (fields["file_read_ms"] +
                fields["lz4_decode_plus_sha_ms"] + fields["reconstruction_ms"] +
                fields["mlx_readiness_ms"])
            for name, value in fields.items():
                stage_values[name].append(value)
        stage_profiles[key] = {
            "selected_layers": point["selected_layers"],
            "selected_layer_bytes": point["selected_pinned_bytes"],
            "requested_budget_bytes": point["requested_layer_budget_bytes"],
            "steady_tokens": len(sampled),
            "median_ms_per_token": {name: statistics.median(values)
                                    for name, values in stage_values.items()},
            "mean_ms_per_token": {name: statistics.mean(values)
                                  for name, values in stage_values.items()},
            "stage_samples_ms": stage_values,
            "remote_bytes_per_token": 0,
            "process_rss_highwater_bytes": raw["peak_process_rss_bytes"],
            "mlx_active_memory_bytes": raw["mlx_active_memory_bytes"],
            "mlx_peak_memory_bytes": raw["mlx_peak_memory_bytes"],
        }
    report.update({"points": points, "searches": searches,
                   "threshold_summary": thresholds,
                   "threshold_stage_profiles": stage_profiles,
                   "monotonicity_violations_over_10_percent": violations,
                   "refined_after_borderline_anchor_review": True})
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    with (out / "binary_search_points.csv").open("w", newline="") as f:
        fields = ["label", "requested_layer_budget_bytes", "selected_pinned_bytes", "selected_layer_count",
                  "selected_layers", "layer_cache_bytes_at_end", "steady_layer_warm_hit_rate",
                  "layer_evictions_per_generated_token",
                  "repeat_count", "steady_tokens_per_second_median_of_repeats",
                  "steady_latency_pooled_mean_ms", "steady_latency_pooled_stddev_ms",
                  "steady_latency_pooled_min_ms", "steady_latency_pooled_max_ms",
                  "steady_latency_pooled_p50_ms", "steady_latency_pooled_p95_ms",
                  "prefill_including_setup_seconds", "first_decode_ms",
                  "compressed_bytes_per_token", "decompressed_bytes_per_token",
                  "ple_compressed_bytes_per_token", "logical_layer_bytes_touched_per_token",
                  "layer_reloads_per_token", "unique_layers_streamed_per_token",
                  "decompressions_per_token", "layer_evictions_total",
                  "file_read_ms_per_token", "lz4_decode_plus_sha_ms_per_token",
                  "reconstruction_ms_per_token", "mlx_readiness_ms_per_token", "layer_compute_ms_per_token",
                  "scheduler_overhead_ms_per_token", "exposed_parameter_wait_ms_per_token",
                  "ssd_lower_bound_ms_per_token_at_866MBps", "lz4_lower_bound_ms_per_token_at_12_1GBps",
                  "global_parameter_bytes", "ple_cache_bytes", "transient_parameter_bytes_estimate",
                  "mlx_active_memory_bytes", "mlx_peak_memory_bytes", "process_rss_highwater_bytes"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(points)
    with (out / "threshold_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(thresholds[0]))
        writer.writeheader(); writer.writerows(thresholds)
    _plot(points, out / "warm_memory_vs_toks.svg", "steady tokens/sec")
    _plot(points, out / "warm_memory_vs_ssd_bytes.svg", "compressed GB per token")
    print(json.dumps({"refined_points": len(points), "thresholds": thresholds,
                      "output": str(out)}, indent=2))


def _plot(points, path: Path, y_key: str):
    x_key = "selected_pinned_bytes"
    vals = [(float(p[x_key]) / GiB,
             float(p["steady_tokens_per_second_median_of_repeats"])
             if y_key == "steady tokens/sec" else float(p["compressed_bytes_per_token"]) / 1e9)
            for p in points]
    width, height, left, top = 900, 520, 76, 36
    x_max = max((x for x, _ in vals), default=1)
    y_max = max((y for _, y in vals), default=1)
    if y_key == "compressed GB per token":
        y_max *= 1.08
    else:
        y_max *= 1.08
    plot_w, plot_h = width - left - 24, height - top - 65
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{left}" y="22" font-family="sans-serif" font-size="17">Warm memory vs {y_key}</text>',
             f'<path d="M {left} {top} V {top+plot_h} H {left+plot_w}" stroke="#333" fill="none"/>']
    for i in range(6):
        gx = left + plot_w * i / 5
        gy = top + plot_h * i / 5
        parts += [f'<path d="M {gx:.1f} {top} V {top+plot_h}" stroke="#ddd"/>',
                  f'<path d="M {left} {gy:.1f} H {left+plot_w}" stroke="#ddd"/>']
        parts.append(f'<text x="{gx-12:.1f}" y="{top+plot_h+20}" font-size="11">{x_max*i/5:.2f}</text>')
        parts.append(f'<text x="{left-44}" y="{gy+4:.1f}" font-size="11">{y_max*(5-i)/5:.2f}</text>')
    coords = [(left + x / x_max * plot_w, top + plot_h - y / y_max * plot_h) for x, y in vals]
    parts.append('<polyline fill="none" stroke="#2369a1" stroke-width="2" points="' +
                 " ".join(f"{x:.1f},{y:.1f}" for x, y in coords) + '"/>')
    for x, y in coords:
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#d95f02"/>')
    parts += [f'<text x="{left+plot_w/2-50}" y="{height-10}" font-size="12">Pinned warm layer GiB</text>',
              f'<text transform="translate(16,{top+plot_h/2}) rotate(-90)" font-size="12">{y_key}</text>', '</svg>']
    path.write_text("\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
