"""Merge measured E2B runtime-overhead runs into the milestone artifact set."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def _read(path):
    return json.loads(Path(path).read_text())


def _csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def _stats(profile):
    runs = profile["runs"]
    tps = [float(x["steady_median_tokens_per_second"]) for x in runs]
    ms = [float(x["steady_median_ms_per_token"]) for x in runs]
    return {"repeat_count": len(runs), "median_tok_s": statistics.median(tps),
        "mean_tok_s": statistics.mean(tps),
        "stddev_tok_s": statistics.stdev(tps) if len(tps)>1 else 0,
        "min_tok_s": min(tps), "max_tok_s": max(tps),
        "median_ms_token": statistics.median(ms),
        "p50_ms_token_across_tokens": statistics.median(
            float(x["token_wall_ms"]) for x in profile.get("steady_token_metrics", []))
            if profile.get("steady_token_metrics") else None,
        "p95_ms_token_across_tokens": sorted(
            (float(x["token_wall_ms"]) for x in profile.get("steady_token_metrics", [])))[
                max(0, int(.95*len(profile.get("steady_token_metrics", [])))-1)]
            if profile.get("steady_token_metrics") else None}


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),extrasaction="ignore")
        writer.writeheader();writer.writerows(rows)


def run(root: Path, prior_path: Path):
    root.mkdir(parents=True,exist_ok=True)
    sources={
        "lz4_old":root/"lz4_3500/runtime_profile.json",
        "lz4_final":root/"lz4_final/runtime_profile.json",
        "raw_file":root/"raw_read_3500/runtime_profile.json",
        "raw_mmap_early":root/"raw_mmap_3500/runtime_profile.json",
        "raw_mmap":root/"raw_mmap_final/runtime_profile.json",
        "prefetch4":root/"lz4_prefetch4_3500/runtime_profile.json",
        "mmap_3651":root/"raw_mmap_3651/runtime_profile.json",
        "mmap_3689":root/"raw_mmap_3689/runtime_profile.json",
        "mmap_full":root/"raw_mmap_full/runtime_profile.json",
        "unprepared":root/"unprepared_descriptors/runtime_profile.json",
        "gc_disabled":root/"gc_disabled_smoke/runtime_profile.json",
        "lz4_smoke":root/"lz4_smoke/runtime_profile.json",
    }
    profiles={name:_read(path) for name,path in sources.items() if path.exists()}
    prior=_read(prior_path)
    base=prior["near_full_frontier"][0]
    transient=int(base["repeat_rows"][0].get("transient_active_layer_bytes_estimate",0))
    global_bytes=int(base["repeat_rows"][0]["global_text_parameter_bytes"])
    ple=int(base["repeat_rows"][0]["ple_cache_bytes"])

    run_rows=[]
    for name,profile in profiles.items():
        if name not in ("lz4_old","lz4_final","raw_file","raw_mmap_early","raw_mmap","prefetch4","mmap_3651","mmap_3689","mmap_full"):
            continue
        st=_stats(profile)
        run=profile["runs"][-1]
        run_rows.append({"configuration":name,"codec":profile["codec"],
            "persistent_decoder_warm_bytes":int(run["layer_cache_bytes"]),
            "persistent_decoder_warm_GB":int(run["layer_cache_bytes"])/1e9,
            "transient_parameter_bytes_estimate":transient,
            "global_text_bytes":int(run["global_parameter_bytes"]),"ple_cache_bytes":int(run["ple_cache_bytes"]),
            "median_tok_s":st["median_tok_s"],"mean_tok_s":st["mean_tok_s"],
            "stddev_tok_s":st["stddev_tok_s"],"min_tok_s":st["min_tok_s"],"max_tok_s":st["max_tok_s"],
            "median_ms_token":st["median_ms_token"],"p50_ms_token":st["p50_ms_token_across_tokens"],
            "p95_ms_token":st["p95_ms_token_across_tokens"],
            "process_rss_highwater_bytes":int(run["peak_process_rss_bytes"]),
            "mlx_active_bytes":int(run["mlx_active_memory_bytes"]),
            "mlx_peak_bytes":int(run["mlx_peak_memory_bytes"]),
            "logit_max_abs_error":run.get("correctness_vs_reference",{}).get("max_abs_logit_error"),
            "generated_ids_agree":run.get("correctness_vs_reference",{}).get("generated_token_ids_agree")})
    _write_csv(root/"end_to_end_3500gb.csv",run_rows)

    old_points=prior["near_full_frontier"]
    old_by_bytes={int(x["actual_persistent_warm_bytes"]):x for x in old_points}
    new_names={0:"raw_mmap",4:"mmap_3651",5:"mmap_3689",6:"mmap_full"}
    frontier=[]
    for idx in (0,4,5,6):
        old=old_points[idx]
        name=new_names[idx]
        if name not in profiles: continue
        st=_stats(profiles[name])
        old_tps=float(old["median_tps"])
        frontier.append({"frontier_index":idx,
            "persistent_warm_bytes":int(old["actual_persistent_warm_bytes"]),
            "persistent_warm_GB":int(old["actual_persistent_warm_bytes"])/1e9,
            "old_LZ4_group_tok_s":old_tps,"new_RAW_mmap_median_tok_s":st["median_tok_s"],
            "new_repeat_min_tok_s":st["min_tok_s"],"new_repeat_max_tok_s":st["max_tok_s"],
            "speedup_vs_old":st["median_tok_s"]/old_tps,
            "warm_groups":int(old["selected_group_count"]),"new_configuration":name})
    _write_csv(root/"near_full_frontier_updated.csv",frontier)

    # Combine actual time intervals from the key matched 3.5 GB LZ4 and mmap runs.
    timeline=[]
    for variant in ("LZ4", "RAW_MMAP"):
        name="lz4_final" if variant=="LZ4" else "raw_mmap_final"
        path=root/name/"token_timeline.csv"
        if not path.exists(): continue
        for item in _csv(path):
            timeline.append({"variant":variant,**item})
    _write_csv(root/"token_timeline.csv",timeline)
    (root/"runtime_timeline.svg").write_text(
        (root/"raw_mmap_final/runtime_timeline.svg").read_text())

    closure={name:_read((root/name)/"accounting_closure.json")
             for name in ("lz4_final","raw_mmap_final")
             if (root/name/"accounting_closure.json").exists()}
    (root/"accounting_closure.json").write_text(json.dumps(closure,indent=2)+"\n")
    sync={name:_read(root/name/"sync_breakdown.json") for name in ("lz4_final","raw_mmap_final")
          if (root/name/"sync_breakdown.json").exists()}
    (root/"sync_breakdown.json").write_text(json.dumps(sync,indent=2)+"\n")

    # Reconcile the top-level group-load wall interval against actual detailed
    # substage intervals. The layer compute and mx.eval intervals are nested.
    timeline_by_variant=defaultdict(lambda:defaultdict(float))
    tokens_by_variant=defaultdict(set)
    for row in timeline:
        if row["steady"]!="True": continue
        v=row["variant"]; tokens_by_variant[v].add((row["repeat"],row["token_index"]))
        timeline_by_variant[v][row["stage"]]+=float(row["duration_ms"])
    budgets={}
    for variant in ("LZ4","RAW_MMAP"):
        d=timeline_by_variant[variant]; n=max(1,len(tokens_by_variant[variant]))
        load=d["cold_read_decode_reconstruct"]/n
        if variant=="LZ4":
            known_load=sum(d[s] for s in ("file_open","file_read","codec_decode",
                "compressed_sha256","decompressed_sha256","tensor_sha256",
                "tensor_buffer_allocation","tensor_slice_reconstruction",
                "tensor_object_construction","manifest_chunk_lookup"))/n
            load_internal=max(0.0,load-known_load)
            profile=profiles["lz4_final"]
        else:
            mmap_rebuild=d["mmap_tensor_view_or_reconstruct"]/n
            known_load=mmap_rebuild+(d["mmap_open"]+d["mmap_chunk_sha256"]+
                d["mmap_tensor_sha256"])/n
            # Earlier RAW mmap runs retained the detailed tensor intervals but
            # not a separate encompassing `load_tensors` wall interval.
            load=None
            load_internal=None
            profile=profiles["raw_mmap"]
        bytoken=profile.get("steady_token_metrics",[])
        med=lambda key: statistics.median(float(x.get(key,0)) for x in bytoken) if bytoken else 0.0
        stages={"group_load_wall_ms":load,"group_load_known_substages_ms":known_load,
            "group_load_internal_residual_ms":load_internal,
            "mmap_tensor_reconstruction_and_view_ms":(d["mmap_tensor_view_or_reconstruct"]/n if variant=="RAW_MMAP" else 0),
            "file_read_ms":med("file_read_ms"),"decompression_ms":med("decompression_ms"),
            "reconstruction_ms":med("reconstruction_ms"),
            "mlx_array_create_ms":med("mlx_array_creation_ms"),
            "mlx_array_eval_ms":med("mlx_array_eval_ms"),
            "module_update_ms":med("module_update_ms"),
            "layer_compute_ms":med("layer_compute_ms"),
            "layer_eval_sync_ms_nested_in_compute":med("layer_eval_sync_ms"),
            "module_clear_ms":med("module_clear_ms"),
            "tree_traversal_ms_nested_in_clear":med("tree_traversal_ms"),
            "final_logits_sync_ms":med("final_logits_sync_ms"),
            "token_wall_ms":med("token_wall_ms"),
            "unaccounted_token_ms":med("unaccounted_ms")}
        budgets[variant]=stages
    (root/"latency_breakdown.json").write_text(json.dumps(budgets,indent=2)+"\n")
    (root/"latency_budget.json").write_text(json.dumps({
        "measured_3_500_GB_warm":budgets,
        "notes":["Nested synchronization is included in layer_compute_ms.",
                 "The load internal residual is group_load_wall minus measured detailed substage intervals.",
                 "Mmap page faults may be served from the macOS page cache; physical SSD bytes are unknown."]},indent=2)+"\n")
    if "raw_mmap" in profiles:
        d=profiles["raw_mmap"]
        runs=d["runs"]
        steady=_csv(root/"raw_mmap_final/steady_token_metrics.csv")
        raw_bytes=[int(x["raw_mapped_bytes"]) for x in steady]
        staged=[int(x["mmap_staged_copy_bytes"]) for x in steady]
        copy={"persistent_warm_bytes":int(runs[0]["layer_cache_bytes"]),
            "mapped_bytes_per_steady_token_median":statistics.median(raw_bytes),
            "cpu_reconstruction_copy_bytes_per_steady_token_median":statistics.median(staged),
            "mlx_materialization_copy_estimate_per_token":statistics.median(raw_bytes),
            "peak_virtual_mapped_bytes":int(runs[0]["mmap_metrics"]["peak_virtual_mapped_bytes"]),
            "peak_process_rss_bytes":int(runs[0]["peak_process_rss_bytes"]),
            "mlx_active_memory_bytes":int(runs[0]["mlx_active_memory_bytes"]),
            "mlx_peak_memory_bytes":int(runs[0]["mlx_peak_memory_bytes"]),
            "physical_page_reads":"unknown; macOS page cache may serve mmap faults",
            "copy_semantics":"Mapped tensor slices spanning multiple ModelVM chunks are copied into a contiguous CPU byte buffer. mx.array then materializes an MLX array. This is not zero-copy."}
        (root/"copy_accounting.json").write_text(json.dumps(copy,indent=2)+"\n")

    # Group-specific delivery microprofile from the exact streamed groups.
    group_rows=[]
    for label,name in (("LZ4", "lz4_final"),("RAW_FILE","raw_file"),("RAW_MMAP","raw_mmap")):
        path=root/name/"token_timeline.csv"
        if not path.exists(): continue
        sums=defaultdict(float); counts=defaultdict(int)
        for item in _csv(path):
            if item["steady"]!="True" or not item.get("group"): continue
            key=(item["group"],item["stage"])
            sums[key]+=float(item["duration_ms"]);counts[key]+=1
        groups=sorted({group for group,_ in sums})
        token_count=len({(item["repeat"],item["token_index"]) for item in _csv(path)
                         if item["steady"]=="True"})
        for group in groups:
            row={"representation":label,"group":group}
            for stage in ("file_open","file_read","codec_decode","compressed_sha256",
                "decompressed_sha256","tensor_sha256","tensor_buffer_allocation",
                "tensor_slice_reconstruction","tensor_object_construction","mmap_open",
                "mmap_tensor_view_or_reconstruct","mlx_array_create_and_eval"):
                row[stage+"_ms_per_token"]=sums[(group,stage)]/max(1,token_count)
            group_rows.append(row)
    _write_csv(root/"raw_mmap_microbench.csv",group_rows)

    # Clear-slot descriptor ablation: repeated full-model tree flatten versus
    # precomputed immutable parameter-name lists.
    if "unprepared" in profiles and "lz4_final" in profiles:
        def clear_average(profile_dir):
            rows=_csv(root/profile_dir/"token_timeline.csv")
            toks=len({(x["repeat"],x["token_index"]) for x in rows if x["steady"]=="True"})
            return {stage:sum(float(x["duration_ms"]) for x in rows
                if x["steady"]=="True" and x["stage"]==stage)/max(1,toks)
                for stage in ("parameter_tree_traversal","module_clear","module_clear_update")}
        overhead={"unprepared_descriptors_ms_per_token":clear_average("unprepared_descriptors"),
            "prepared_descriptors_ms_per_token":clear_average("lz4_final"),
            "gc_disabled_smoke":profiles.get("gc_disabled",{}).get("runs",[{}])[0].get("steady_median_ms_per_token"),
            "gc_enabled_smoke":profiles.get("lz4_smoke",{}).get("runs",[{}])[0].get("steady_median_ms_per_token"),
            "interpretation":"GC comparison is one short unpaired run; it is not sufficient evidence for a performance change."}
        (root/"python_overhead.json").write_text(json.dumps(overhead,indent=2)+"\n")
    if "lz4_final" in profiles:
        run=profiles["lz4_final"]["runs"][-1]
        (root/"module_update_breakdown.json").write_text(json.dumps({
            "load_weights_plus_replacement_eval_ms_per_token":statistics.median(
                float(x.get("module_update_ms",0)) for x in profiles["lz4_final"].get("steady_token_metrics",[])),
            "layer_clear_ms_per_token":statistics.median(float(x.get("module_clear_ms",0))
                for x in profiles["lz4_final"].get("steady_token_metrics",[])),
            "parameter_tree_traversal_ms_per_token":statistics.median(float(x.get("tree_traversal_ms",0))
                for x in profiles["lz4_final"].get("steady_token_metrics",[])),
            "note":"warm_group module rebinding is included in load_weights timings.",
            "peak_process_rss_bytes":run["peak_process_rss_bytes"]},indent=2)+"\n")

    # Old/new curve graphic.
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="520">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="450" y="25" text-anchor="middle" font-family="sans-serif" font-size="18">E2B near-full frontier: LZ4 groups vs RAW mmap</text>']
    if frontier:
        xmax=max(x["persistent_warm_GB"] for x in frontier); ymax=max(max(x["old_LZ4_group_tok_s"],x["new_RAW_mmap_median_tok_s"]) for x in frontier)*1.08
        def pt(x,y): return (90+(x/xmax)*750,440-(y/ymax)*370)
        for key,color,label in (("old_LZ4_group_tok_s","#bf6b32","previous LZ4"),("new_RAW_mmap_median_tok_s","#2878a8","RAW mmap")):
            points=[pt(x["persistent_warm_GB"],x[key]) for x in frontier]
            svg.append('<polyline fill="none" stroke="%s" stroke-width="3" points="%s"/>'%(color," ".join(f"{a:.1f},{b:.1f}" for a,b in points)))
            for x,y in points: svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
            svg.append(f'<text x="650" y="{45+(0 if key.startswith("old") else 18)}" font-family="sans-serif" font-size="12" fill="{color}">{label}</text>')
        svg.extend(['<text x="450" y="495" text-anchor="middle" font-family="sans-serif" font-size="12">Persistent decoder warm memory (decimal GB)</text>',
                    '<text x="20" y="250" transform="rotate(-90 20 250)" font-family="sans-serif" font-size="12">steady tokens/sec</text>'])
    svg.append('</svg>');(root/"old_vs_new.svg").write_text("\n".join(svg)+"\n")
    (root/"memory_speed_frontier.svg").write_text((root/"old_vs_new.svg").read_text())
    (root/"near_full_frontier.svg").write_text((root/"old_vs_new.svg").read_text())
    return {"profiles":list(profiles),"frontier":frontier,"end_to_end_rows":run_rows}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("/Volumes/SanDISK/modelvm/results/e2b_runtime_overhead"))
    parser.add_argument("--prior",type=Path,default=Path("/Volumes/SanDISK/modelvm/results/e2b_group_async/group_repeatability.json"))
    args=parser.parse_args()
    print(json.dumps(run(args.root,args.prior),indent=2))


if __name__=="__main__":main()
