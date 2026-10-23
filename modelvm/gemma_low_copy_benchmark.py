"""Interleaved E2B representation/staging benchmark at a fixed residency set.

Trials deliberately share one deterministic prompt and selected operation
groups.  The script supports child-process trials so same-process allocator
reuse can be compared with a fresh MLX process without changing the workload.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from .gemma_inference import _run_one
from .gemma_benchmark_config import load_selection_config, resolve_pack_paths


REPRESENTATIONS = ("lz4", "raw", "mmap", "execution_mmap")


def _resolve_packs(args) -> dict[str, dict]:
    return resolve_pack_paths(args.lz4_pack, args.raw_pack, args.execution_pack)


def _summary(mode: str, packs: dict[str, dict], checkpoint: Path, token_ids: list[int],
             tokens: int, warm_bytes: int, selected: list[str],
             staging_slots: int = 0, reference_logits=None,
             prefetch_distance: int = 0):
    import mlx.core as mx

    before = resource.getrusage(resource.RUSAGE_SELF)
    try:
        import psutil
        process = psutil.Process()
        rss_before = process.memory_info().rss
    except ImportError:
        process = None
        rss_before = None
    started = time.perf_counter()
    source = Path(packs[mode]["path"])
    use_mmap = mode in {"mmap", "execution_mmap"}
    result = _run_one(checkpoint, source, token_ids, tokens, warm_bytes,
        ple_cache_bytes=16*1024**2, verify_mode="once", pinned_groups=selected,
        prefetch_distance=prefetch_distance, raw_mmap=use_mmap,
        prepared_descriptors=True, mmap_staging_slots=staging_slots)
    elapsed = time.perf_counter()-started
    after = resource.getrusage(resource.RUSAGE_SELF)
    rss_after = process.memory_info().rss if process is not None else None
    latencies = [float(x["seconds"]["token_wall_seconds"])
                 for x in result["steps"] if int(x["step"]) >= 5]
    metric = result["mmap_metrics"] if use_mmap else result["packed_metrics"]
    metric = metric or {}
    logits = np.asarray(result["logits"], dtype=np.float32)
    correctness = None
    if reference_logits is not None:
        ref = np.asarray(reference_logits, dtype=np.float32)
        diff = np.abs(logits-ref)
        correctness = {"max_abs_logit_error": float(diff.max()),
            "mean_abs_logit_error": float(diff.mean()),
            "top1_agreement": float(np.mean(np.argmax(logits,-1)==np.argmax(ref,-1))),
            "token_ids_equal": [x["predicted_token_id"] for x in result["steps"]] ==
                               [int(np.argmax(x)) for x in ref]}
    steps = [x for x in result["steps"] if int(x["step"]) >= 5]
    def step_sum(name):
        return sum(float(x["seconds"].get(name, 0)) for x in steps)*1000/max(len(steps),1)
    measured_wall = sum(latencies)
    return {"mode": mode, "pack": packs[mode], "staging_slots": staging_slots,
        "elapsed_seconds": elapsed, "steady_tokens": len(latencies),
        "steady_median_ms_per_token": 1000*statistics.median(latencies),
        "steady_mean_ms_per_token": 1000*statistics.mean(latencies),
        "steady_p95_ms_per_token": 1000*float(np.percentile(latencies,95)),
        "steady_total_token_wall_seconds": measured_wall,
        "steady_throughput_tokens_per_second": len(latencies)/measured_wall,
        "steady_inverse_median_latency_tok_per_sec": 1/statistics.median(latencies),
        "steady_tok_per_sec": len(latencies)/measured_wall,
        "prefetch_distance": prefetch_distance,
        "process_rss_highwater_bytes": result["peak_process_rss_bytes"],
        "process_rss_before_bytes": rss_before,
        "process_rss_after_bytes": rss_after,
        "mlx_active_bytes": result["mlx_active_memory_bytes"],
        "mlx_peak_bytes": result["mlx_peak_memory_bytes"],
        "minor_faults_delta": after.ru_minflt-before.ru_minflt,
        "major_faults_delta": after.ru_majflt-before.ru_majflt,
        "user_cpu_seconds_delta": after.ru_utime-before.ru_utime,
        "system_cpu_seconds_delta": after.ru_stime-before.ru_stime,
        "system_load_1m": os.getloadavg()[0] if hasattr(os,"getloadavg") else None,
        "file_read_ms_per_token": step_sum("file_read_seconds"),
        "decode_ms_per_token": step_sum("decompression_seconds"),
        "reconstruction_ms_per_token": step_sum("tensor_reconstruction_seconds"),
        "mlx_creation_ms_per_token": step_sum("mlx_array_creation_seconds"),
        "module_update_ms_per_token": step_sum("module_update_seconds"),
        "compute_ms_per_token": step_sum("layer_compute_seconds"),
        "packed_bytes_per_token": sum(int(x.get("packed_metric_delta",{}).get(
            "compressed_bytes_read",0)) for x in steps)//max(len(steps),1),
        "decompressed_bytes_per_token": sum(int(x.get("packed_metric_delta",{}).get(
            "decompressed_bytes",0)) for x in steps)//max(len(steps),1),
        "mmap_bytes_per_token": sum(int((x.get("mmap_metric_delta") or {}).get(
            "mapped_bytes_requested",0)) for x in steps)//max(len(steps),1),
        "mmap_staged_bytes_per_token": sum(int((x.get("mmap_metric_delta") or {}).get(
            "tensor_copy_bytes",0)) for x in steps)//max(len(steps),1),
        "prefetch_wait_ms_per_token": sum(float(x["seconds"].get("prefetch_wait_seconds",0))
                                           for x in steps)*1000/max(len(steps),1),
        "prefetched_bytes_per_token": sum(int(x["seconds"].get("prefetched_parameter_bytes",0))
                                            for x in steps)//max(len(steps),1),
        "staging_allocations": int(metric.get("staging_buffer_allocations",0)),
        "staging_capacity_bytes": int(metric.get("staging_buffer_capacity_bytes",0)),
        "staging_bytes_written": int(metric.get("staging_buffer_bytes_written",0)),
        "correctness_vs_reference": correctness,
        "generated_ids": [int(x["predicted_token_id"]) for x in result["steps"]],
        "logits": logits.tolist()}


def _load_workload(checkpoint: Path, report: Path | None, frontier_point: int,
                   selection_config: Path | None = None,
                   execution_pack: Path | None = None):
    if selection_config is not None:
        if execution_pack is None:
            raise ValueError("--execution-pack is required with --selection-config")
        selected, budget = load_selection_config(selection_config, execution_pack)
    else:
        if report is None:
            raise ValueError("Provide either --selection-config or --residency-report")
        base = json.loads(report.read_text())["near_full_frontier"][frontier_point]
        selected = base["repeat_rows"][0]["selected_groups"]
        budget = int(base["actual_persistent_warm_bytes"])
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    ids = tokenizer("The capital of France is", return_tensors="np",
                    add_special_tokens=True)["input_ids"][0].tolist()
    return ids, selected, budget


def run(args):
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    packs = _resolve_packs(args)
    ids, selected, budget = _load_workload(
        args.checkpoint, args.residency_report, args.frontier_point,
        args.selection_config, args.execution_pack)
    rng = random.Random(args.seed)
    schedule = [(mode, rep) for rep in range(args.repeats) for mode in args.representations]
    rng.shuffle(schedule)
    rows = []
    reference = None
    for trial, (mode, rep) in enumerate(schedule,1):
        print(f"[same-process {trial}/{len(schedule)}] {mode} replicate={rep+1}",flush=True)
        row = _summary(mode, packs, args.checkpoint, ids,args.tokens,budget,
                       selected,args.staging_slots,reference)
        if reference is None:
            reference = np.asarray(row.pop("logits"),dtype=np.float32)
            np.savez_compressed(output/"reference_logits.npz",logits=reference)
        else:
            row.pop("logits",None)
        row.update({"process_mode":"same_process","trial":trial,
                    "replicate":rep+1,"schedule_seed":args.seed})
        rows.append(row)
        _append_csv(output/"interleaved_representation_trials.csv",row)
        (output/"trials.json").write_text(json.dumps(rows,indent=2)+"\n")
        gc.collect()

    if args.fresh_repeats:
        fresh_schedule=[(mode,rep) for rep in range(args.fresh_repeats)
                        for mode in args.representations]
        rng.shuffle(fresh_schedule)
        for trial,(mode,rep) in enumerate(fresh_schedule,1):
            result_path=output/f"fresh_{trial:02d}.json"
            cmd=[sys.executable,"-m","modelvm.gemma_low_copy_benchmark",
                 "--checkpoint",str(args.checkpoint),"--frontier-point",str(args.frontier_point),
                 "--tokens",str(args.tokens),
                 "--lz4-pack",str(args.lz4_pack), "--raw-pack",str(args.raw_pack),
                 "--execution-pack",str(args.execution_pack),
                 "--single-mode",mode,"--single-output",str(result_path),
                 "--reference-logits",str(output/"reference_logits.npz"),
                 "--staging-slots",str(args.staging_slots)]
            if args.selection_config is not None:
                cmd.extend(["--selection-config", str(args.selection_config)])
            elif args.residency_report is not None:
                cmd.extend(["--residency-report", str(args.residency_report)])
            print(f"[fresh-process {trial}/{len(fresh_schedule)}] {mode} replicate={rep+1}",flush=True)
            subprocess.run(cmd,check=True)
            row=json.loads(result_path.read_text())
            row.update({"process_mode":"fresh_process","trial":trial,"replicate":rep+1})
            rows.append(row)
            _append_csv(output/"fresh_vs_same_process.csv",row)

    grouped={}
    for mode in args.representations:
        vals=[r["steady_tok_per_sec"] for r in rows
              if r["mode"]==mode and r["process_mode"]=="same_process"]
        if vals:
            mean=statistics.mean(vals)
            sd=statistics.stdev(vals) if len(vals)>1 else 0.0
            # Two-sided Student-t 95% CI for the trial mean (n<=10 use table).
            t_critical = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
                          7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}.get(len(vals), 1.96)
            grouped[mode]={"n":len(vals),"median_tok_s":statistics.median(vals),
                "mean_tok_s":mean,"stddev_tok_s":sd,
                "ci95_student_t":[mean-t_critical*sd/(len(vals)**0.5),mean+t_critical*sd/(len(vals)**0.5)],
                "median_ms_token":statistics.median(1000/r for r in vals),
                "min_tok_s":min(vals),"max_tok_s":max(vals)}
    summary={"model":"google/gemma-4-E2B","prompt":"The capital of France is",
        "tokens_requested":args.tokens,"steady_window":"generated token steps >= 5",
        "persistent_decoder_warm_bytes":budget,"global_text_bytes":832835072,
        "ple_cache_bytes":16*1024**2,"selected_groups":len(selected),
        "seed":args.seed,"same_process_trials":grouped,
        "representation_speedups":{
            "raw_over_lz4":_ratio(grouped,"raw","lz4"),
            "mmap_over_lz4":_ratio(grouped,"mmap","lz4"),
            "mmap_over_raw":_ratio(grouped,"mmap","raw"),
            "execution_mmap_over_mmap":_ratio(grouped,"execution_mmap","mmap")},
        "filesystem_cache_note":"macOS page cache may serve reads; no unsafe system cache purge was used.",
        "thermal_note":"No supported unprivileged thermal-state measurement was collected.",
        "all_trials":rows}
    (output/"interleaved_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary


def run_staging_sweep(args):
    """Compare bounded reusable RAW mmap staging arenas at equal residency."""
    output=args.output_dir
    output.mkdir(parents=True,exist_ok=True)
    packs = _resolve_packs(args)
    ids,selected,budget=_load_workload(args.checkpoint,args.residency_report,args.frontier_point,
                                       args.selection_config,args.execution_pack)
    ref_path=output/"reference_logits.npz"
    reference=np.load(ref_path)["logits"] if ref_path.exists() else None
    rows=[]
    slot_values = (args.staging_slots,) if args.staging_slots else (1,2,3)
    for slots in slot_values:
        for repeat in range(1,args.repeats+1):
            print(f"[mmap staging slots={slots}, trial {repeat}/{args.repeats}]",flush=True)
            row=_summary("mmap",packs,args.checkpoint,ids,args.tokens,budget,
                         selected,slots,reference)
            row.pop("logits",None)
            row.update({"repeat":repeat,"persistent_warm_bytes":budget})
            rows.append(row)
            _append_csv(output/"staging_buffer_sweep.csv",row)
            (output/"staging_buffer_sweep.json").write_text(json.dumps(rows,indent=2)+"\n")
            gc.collect()
    groups={}
    for slots in slot_values:
        values=[r["steady_tok_per_sec"] for r in rows if r["staging_slots"]==slots]
        groups[str(slots)]={"n":len(values),"median_tok_s":statistics.median(values),
            "mean_tok_s":statistics.mean(values),"stddev_tok_s":statistics.stdev(values) if len(values)>1 else 0,
            "median_staging_capacity_bytes":statistics.median(
                r["staging_capacity_bytes"] for r in rows if r["staging_slots"]==slots),
            "median_allocations":statistics.median(
                r["staging_allocations"] for r in rows if r["staging_slots"]==slots)}
    result={"persistent_decoder_warm_bytes":budget,"slots":groups,
        "note":"slot count bounds reusable CPU staging arenas; mmap still copies split group bytes into the arena and MLX array construction remains a separate materialization."}
    (output/"staging_buffer_summary.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def run_prefetch_sweep(args):
    output=args.output_dir
    output.mkdir(parents=True,exist_ok=True)
    packs = _resolve_packs(args)
    ids,selected,budget=_load_workload(args.checkpoint,args.residency_report,args.frontier_point,
                                       args.selection_config,args.execution_pack)
    ref_path=output/"reference_logits.npz"
    reference=np.load(ref_path)["logits"] if ref_path.exists() else None
    rows=[]
    for distance in (0,4):
        for repeat in range(1,args.repeats+1):
            print(f"[RAW prefetch distance={distance}, trial {repeat}/{args.repeats}]",flush=True)
            row=_summary("raw",packs,args.checkpoint,ids,args.tokens,budget,
                         selected,0,reference,distance)
            row.pop("logits",None)
            row.update({"repeat":repeat,"persistent_warm_bytes":budget})
            rows.append(row)
            _append_csv(output/"prefetch_recheck.csv",row)
            (output/"prefetch_recheck.json").write_text(json.dumps(rows,indent=2)+"\n")
            gc.collect()
    summary={str(distance):{"n":sum(1 for r in rows if r["prefetch_distance"]==distance),
        "median_tok_s":statistics.median(r["steady_tok_per_sec"] for r in rows
                                         if r["prefetch_distance"]==distance),
        "median_exposed_prefetch_wait_ms":statistics.median(r["prefetch_wait_ms_per_token"]
            for r in rows if r["prefetch_distance"]==distance),
        "median_prefetched_bytes_per_token":statistics.median(r["prefetched_bytes_per_token"]
            for r in rows if r["prefetch_distance"]==distance)} for distance in (0,4)}
    (output/"prefetch_recheck_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary


def run_frontier_sweep(args):
    output=args.output_dir
    output.mkdir(parents=True,exist_ok=True)
    reference_path=output/"reference_logits.npz"
    reference=np.load(reference_path)["logits"] if reference_path.exists() else None
    rows=[]
    packs = _resolve_packs(args)
    schedule=[(point,repeat) for point in (0,4,5,6)
              for repeat in range(1,args.repeats+1)]
    random.Random(args.seed).shuffle(schedule)
    for point,repeat in schedule:
        ids,selected,budget=_load_workload(args.checkpoint,args.residency_report,point,
                                           args.selection_config,args.execution_pack)
        print(f"[randomized frontier {point}, warm={budget} bytes, trial {repeat}/{args.repeats}]",flush=True)
        row=_summary(args.frontier_representation,packs,args.checkpoint,ids,args.tokens,budget,
                     selected,1,reference)
        if reference is None:
            reference=np.asarray(row["logits"],dtype=np.float32)
            np.savez_compressed(reference_path,logits=reference)
        row.pop("logits",None)
        row.update({"frontier_point":point,"repeat":repeat,
                    "persistent_warm_bytes":budget,
                    "warm_group_count":len(selected),"schedule_seed":args.seed})
        rows.append(row)
        _append_csv(output/"stable_near_full_frontier.csv",row)
        (output/"stable_near_full_frontier.json").write_text(json.dumps(rows,indent=2)+"\n")
        gc.collect()
    summary={str(point):{"n":sum(1 for r in rows if r["frontier_point"]==point),
        "persistent_warm_bytes":next(r["persistent_warm_bytes"] for r in rows
                                      if r["frontier_point"]==point),
        "median_tok_s":statistics.median(r["steady_tok_per_sec"] for r in rows
                                         if r["frontier_point"]==point),
        "min_tok_s":min(r["steady_tok_per_sec"] for r in rows if r["frontier_point"]==point),
        "max_tok_s":max(r["steady_tok_per_sec"] for r in rows if r["frontier_point"]==point)}
        for point in (0,4,5,6)}
    (output/"stable_near_full_frontier_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary


def run_staging_comparison(args):
    output=args.output_dir
    output.mkdir(parents=True,exist_ok=True)
    packs = _resolve_packs(args)
    ids,selected,budget=_load_workload(args.checkpoint,args.residency_report,args.frontier_point,
                                       args.selection_config,args.execution_pack)
    ref_path=output/"reference_logits.npz"
    reference=np.load(ref_path)["logits"] if ref_path.exists() else None
    schedule=[(slots,rep) for rep in range(args.repeats) for slots in (0,1)]
    random.Random(args.seed).shuffle(schedule)
    rows=[]
    for trial,(slots,rep) in enumerate(schedule,1):
        print(f"[randomized mmap staging A/B {trial}/{len(schedule)}; slots={slots}]",flush=True)
        row=_summary("mmap",packs,args.checkpoint,ids,args.tokens,budget,
                     selected,slots,reference)
        if reference is None:
            reference=np.asarray(row["logits"],dtype=np.float32)
            np.savez_compressed(ref_path,logits=reference)
        row.pop("logits",None)
        row.update({"trial":trial,"replicate":rep+1,"persistent_warm_bytes":budget,
                    "schedule_seed":args.seed})
        rows.append(row)
        _append_csv(output/"staging_buffer_interleaved.csv",row)
        (output/"staging_buffer_interleaved.json").write_text(json.dumps(rows,indent=2)+"\n")
        gc.collect()
    summary={str(slots):{"n":args.repeats,
        "median_tok_s":statistics.median(r["steady_tok_per_sec"] for r in rows
                                         if r["staging_slots"]==slots),
        "mean_tok_s":statistics.mean(r["steady_tok_per_sec"] for r in rows
                                     if r["staging_slots"]==slots),
        "stddev_tok_s":statistics.stdev(r["steady_tok_per_sec"] for r in rows
                                        if r["staging_slots"]==slots)} for slots in (0,1)}
    (output/"staging_buffer_interleaved_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary


def _ratio(grouped,a,b):
    if a not in grouped or b not in grouped: return None
    return grouped[a]["median_tok_s"]/grouped[b]["median_tok_s"]


def _append_csv(path,row):
    clean={k:v for k,v in row.items() if not isinstance(v,(dict,list))}
    previous=[]
    fields=[]
    if path.exists():
        with path.open(newline="") as f:
            reader=csv.DictReader(f)
            fields=list(reader.fieldnames or ())
            previous=list(reader)
    for key in clean:
        if key not in fields:
            fields.append(key)
    previous.append(clean)
    temporary=path.with_suffix(path.suffix+".tmp")
    with temporary.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        writer.writeheader(); writer.writerows(previous)
    temporary.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,default=Path("/Volumes/SanDISK/modelvm/checkpoints/gemma-4-E2B"))
    p.add_argument("--lz4-pack",type=Path,default=Path("/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-lz4"))
    p.add_argument("--raw-pack",type=Path,default=Path("/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-raw"))
    p.add_argument("--execution-pack",type=Path,default=Path("/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-execution-aligned-raw"))
    p.add_argument("--representations", nargs="+", choices=REPRESENTATIONS,
                   default=list(REPRESENTATIONS))
    p.add_argument("--residency-report",type=Path,default=Path("/Volumes/SanDISK/modelvm/results/e2b_group_async/group_repeatability.json"))
    p.add_argument("--selection-config",type=Path,
                   help="Standalone measured group selection JSON; avoids the full residency report")
    p.add_argument("--output-dir",type=Path,default=Path("/Volumes/SanDISK/modelvm/results/e2b_low_copy"))
    p.add_argument("--frontier-point",type=int,default=0)
    p.add_argument("--tokens",type=int,default=32)
    p.add_argument("--repeats",type=int,default=10)
    p.add_argument("--fresh-repeats",type=int,default=3)
    p.add_argument("--seed",type=int,default=48271)
    p.add_argument("--staging-slots",type=int,choices=range(4),default=0)
    p.add_argument("--single-mode",choices=REPRESENTATIONS)
    p.add_argument("--single-output",type=Path)
    p.add_argument("--reference-logits",type=Path)
    p.add_argument("--staging-sweep",action="store_true")
    p.add_argument("--prefetch-sweep",action="store_true")
    p.add_argument("--near-full-frontier",action="store_true")
    p.add_argument("--frontier-representation", choices=("mmap", "execution_mmap"), default="mmap")
    p.add_argument("--staging-comparison",action="store_true")
    args=p.parse_args()
    if args.single_mode:
        packs=_resolve_packs(args)
        ids,selected,budget=_load_workload(args.checkpoint,args.residency_report,args.frontier_point,
                                           args.selection_config,args.execution_pack)
        ref=np.load(args.reference_logits)["logits"] if args.reference_logits else None
        row=_summary(args.single_mode,packs,args.checkpoint,ids,args.tokens,budget,
                     selected,args.staging_slots,ref)
        row.pop("logits",None)
        args.single_output.parent.mkdir(parents=True,exist_ok=True)
        args.single_output.write_text(json.dumps(row,indent=2)+"\n")
        print(json.dumps({k:row[k] for k in ("mode","steady_tok_per_sec","major_faults_delta","mlx_peak_bytes")}),flush=True)
    else:
        if args.staging_sweep: result=run_staging_sweep(args)
        elif args.prefetch_sweep: result=run_prefetch_sweep(args)
        elif args.near_full_frontier: result=run_frontier_sweep(args)
        elif args.staging_comparison: result=run_staging_comparison(args)
        else: result=run(args)
        print(json.dumps(result,indent=2))


if __name__=="__main__": main()
