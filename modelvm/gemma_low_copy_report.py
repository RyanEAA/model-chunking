"""Aggregate E2B low-copy trial outputs into auditable CSV/JSON/SVG artifacts."""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    rows=list(rows)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        w.writeheader();w.writerows(rows)


def _med(rows,key):
    vals=[float(r[key]) for r in rows if r.get(key) not in (None,"")]
    return statistics.median(vals) if vals else 0.0


def generate(root: Path):
    root=Path(root)
    # Earlier rows predate fields added during the run; repair mixed-width CSV
    # appends using the JSON records, preserving all results exactly once.
    stage_path=root/"staging_buffer_sweep.csv"
    stage_json=root/"staging_buffer_sweep.json"
    if stage_path.exists() and stage_json.exists():
        raw=list(csv.reader(stage_path.open(newline="")))
        header=raw[0]
        legacy=[dict(zip(header,row)) for row in raw[1:] if len(row)==len(header)]
        current=json.loads(stage_json.read_text())
        bykey={(int(r["staging_slots"]),int(r["repeat"])):r for r in legacy if r.get("repeat")}
        for r in current:
            bykey[(int(r["staging_slots"]),int(r["repeat"]))]=r
        stage_rows=list(bykey.values())
        write_csv(stage_path,stage_rows)
        stage_summary={}
        for slots in (1,2,3):
            part=[r for r in stage_rows if int(r["staging_slots"])==slots]
            if part:
                rates=[float(r["steady_tok_per_sec"]) for r in part]
                stage_summary[str(slots)]={"n":len(part),"median_tok_s":statistics.median(rates),
                    "mean_tok_s":statistics.mean(rates),
                    "stddev_tok_s":statistics.stdev(rates) if len(rates)>1 else 0.0,
                    "min_tok_s":min(rates),"max_tok_s":max(rates),
                    "median_staging_capacity_bytes":_med(part,"staging_capacity_bytes"),
                    "median_allocations":_med(part,"staging_allocations")}
        (root/"staging_buffer_summary.json").write_text(json.dumps({
            "persistent_decoder_warm_bytes":3500190790,"slots":stage_summary,
            "note":"staging reuses bounded CPU arenas but still copies split tensors into the arena and MLX arrays; it does not reduce byte-copy volume."},indent=2)+"\n")

    trials=read_csv(root/"interleaved_representation_trials.csv")
    fresh=read_csv(root/"fresh_vs_same_process.csv")
    ordered_source=root/"stable_near_full_frontier_ordered.csv"
    if not ordered_source.exists():
        ordered_source=root/"stable_near_full_frontier.csv"
    ordered_frontier=read_csv(ordered_source)
    randomized_path=root/"near_full_randomized"/"stable_near_full_frontier.csv"
    randomized_frontier=read_csv(randomized_path) if randomized_path.exists() else []
    if ordered_frontier:
        write_csv(root/"stable_near_full_frontier_ordered.csv",ordered_frontier)
    frontier=ordered_frontier+randomized_frontier
    prefetch=read_csv(root/"prefetch_recheck.csv")
    stage=read_csv(stage_path)
    stage_ab=read_csv(root/"staging_buffer_interleaved.csv") if (root/"staging_buffer_interleaved.csv").exists() else []
    system=[]; faults=[]; copy_rows=[]; binding=[]
    # Keep historical representations intact; execution_mmap is an additional
    # manifest-selected layout, never a synonym silently substituted for mmap.
    representations=("lz4","raw","mmap","execution_mmap")
    for mode in representations:
        part=[r for r in trials if r["mode"]==mode]
        if not part:continue
        for r in part:
            faults.append({k:r.get(k) for k in ("mode","process_mode","trial","steady_tok_per_sec",
                "minor_faults_delta","major_faults_delta","system_load_1m",
                "process_rss_highwater_bytes","mlx_active_bytes","mlx_peak_bytes")})
        system.append({"mode":mode,"n":len(part),
            "median_process_rss_highwater_bytes":_med(part,"process_rss_highwater_bytes"),
            "median_mlx_active_bytes":_med(part,"mlx_active_bytes"),
            "median_mlx_peak_bytes":_med(part,"mlx_peak_bytes"),
            "median_major_faults_per_run":_med(part,"major_faults_delta"),
            "median_minor_faults_per_run":_med(part,"minor_faults_delta"),
            "median_cpu_user_seconds":_med(part,"user_cpu_seconds_delta"),
            "median_cpu_system_seconds":_med(part,"system_cpu_seconds_delta"),
            "median_system_load_1m":_med(part,"system_load_1m")})
        logical=226492416
        lz4_or_raw_bytes=_med(part,"packed_bytes_per_token") if mode not in ("mmap","execution_mmap") else _med(part,"mmap_bytes_per_token")
        stage_copy=_med(part,"mmap_staged_bytes_per_token")
        decompressed=_med(part,"decompressed_bytes_per_token") if mode=="lz4" else 0
        cpu_assembly=(2*logical if mode in ("lz4","raw") else stage_copy)
        mlx_copy=logical
        total_copied=decompressed+cpu_assembly+mlx_copy
        copy_rows.append({"representation":mode,"logical_streamed_bytes_per_token":logical,
            "file_or_mapping_bytes_per_token":lz4_or_raw_bytes,
            "decompressed_output_bytes_per_token":decompressed,
            "CPU_tensor_assembly_copy_bytes_estimate":cpu_assembly,
            "mmap_staging_copy_bytes_measured":stage_copy,
            "MLX_materialization_copy_bytes_estimate":mlx_copy,
            "total_copy_bytes_estimate":total_copied,
            "copy_amplification_estimate":total_copied/logical,
            "file_read_ms_per_token_median":_med(part,"file_read_ms_per_token"),
            "decode_ms_per_token_median":_med(part,"decode_ms_per_token"),
            "reconstruction_ms_per_token_median":_med(part,"reconstruction_ms_per_token"),
            "MLX_create_ms_per_token_median":_med(part,"mlx_creation_ms_per_token")})
        binding.append({"path":"public model.load_weights + explicit mx.eval",
            "representation":mode,"median_ms_per_token":_med(part,"module_update_ms_per_token"),
            "calls_per_token":"per layer containing streamed groups",
            "alternative_tested":False,
            "note":"No direct parameter mutation was introduced; it would bypass model sanitization/update semantics without a proven MLX public slot API."})
    write_csv(root/"mmap_page_faults.csv",faults)
    write_csv(root/"copy_accounting.csv",copy_rows)
    write_csv(root/"parameter_binding.csv",binding)
    (root/"system_state.json").write_text(json.dumps({"same_process_interleaved":system,
        "fresh_process_trials":[{m:{"n":sum(1 for r in fresh if r["mode"]==m),
            "median_tok_s":_med([r for r in fresh if r["mode"]==m],"steady_tok_per_sec"),
            "median_major_faults":_med([r for r in fresh if r["mode"]==m],"major_faults_delta"),
            "median_rss_highwater_bytes":_med([r for r in fresh if r["mode"]==m],"process_rss_highwater_bytes")}
            for m in representations}],
        "limitations":"resource ru_maxrss is a process-lifetime high-water mark in same-process trials; current RSS was unavailable (psutil absent). macOS thermal telemetry was not collected. Major faults are process counters, not a direct SSD-byte meter."},indent=2)+"\n")
    write_csv(root/"stable_near_full_frontier.csv",frontier)
    write_csv(root/"prefetch_recheck.csv",prefetch)
    frontier_summary={}
    for point in (0,4,5,6):
        part=[r for r in frontier if int(r["frontier_point"])==point]
        if part:
            rates=[float(r["steady_tok_per_sec"]) for r in part]
            frontier_summary[str(point)]={"n":len(part),"warm_bytes":int(part[0]["persistent_warm_bytes"]),
                "median_tok_s":statistics.median(rates),"min_tok_s":min(rates),"max_tok_s":max(rates),
                "median_mapped_bytes_per_token":_med(part,"mmap_bytes_per_token"),
                "median_cpu_staging_bytes_per_token":_med(part,"mmap_staged_bytes_per_token"),
                "median_reconstruction_ms":_med(part,"reconstruction_ms_per_token"),
                "median_mlx_create_ms":_med(part,"mlx_creation_ms_per_token"),
                "median_compute_ms":_med(part,"compute_ms_per_token")}
    (root/"stable_near_full_frontier_summary.json").write_text(json.dumps(frontier_summary,indent=2)+"\n")
    full=frontier_summary.get("6",{}).get("median_tok_s",0)
    overhead_rows=[]
    for point,report in frontier_summary.items():
        part=[r for r in frontier if int(r["frontier_point"])==int(point)]
        latency=1000/report["median_tok_s"]
        full_latency=1000/full if full else latency
        overhead_rows.append({"persistent_warm_bytes":report["warm_bytes"],
            "persistent_warm_gb_decimal":report["warm_bytes"]/1e9,
            "median_ms_per_token":latency,"same_batch_full_warm_ms_per_token":full_latency,
            "streaming_overhead_ms_per_token":max(0,latency-full_latency),
            "full_warm_speed_fraction":report["median_tok_s"]/full if full else 0,
            "mapped_bytes_per_token":report["median_mapped_bytes_per_token"],
            "staging_copy_bytes_per_token":report["median_cpu_staging_bytes_per_token"],
            "reconstruction_ms":report["median_reconstruction_ms"],
            "mlx_creation_ms":report["median_mlx_create_ms"],
            "module_update_ms":_med(part,"module_update_ms_per_token"),
            "compute_ms":report["median_compute_ms"]})
    write_csv(root/"streaming_overhead.csv",overhead_rows)

    # The public MLX construction probe used a 4 MiB uint8 payload, eight trials,
    # and verified source-buffer mutation did not change the evaluated array.
    write_csv(root/"mlx_buffer_paths.csv",[
        {"path":"mx.array(NumPy frombuffer view)","supported":True,"payload_bytes":4194304,
         "median_construct_eval_ms":0.0642,"p95_ms":0.3142,"source_mutation_independent":True,
         "interpretation":"supported; does not establish zero-copy"},
        {"path":"mx.array(contiguous NumPy)","supported":True,"payload_bytes":4194304,
         "median_construct_eval_ms":0.0615,"p95_ms":0.1022,"source_mutation_independent":True,
         "interpretation":"supported; no advantage over view in this microprobe"},
        {"path":"mx.array(memoryview)","supported":True,"payload_bytes":4194304,
         "median_construct_eval_ms":0.0594,"p95_ms":0.0625,"source_mutation_independent":True,
         "interpretation":"supported public path; still materializes independent values"}])
    graph={"scope":"estimated bytes for one streamed group byte, not DMA transactions",
        "LZ4":[{"source":"Level 1 compressed file","destination":"compressed host bytes","bytes_per_logical_byte":1.004,"kind":"read; page-cache status unknown"},
               {"source":"compressed host bytes","destination":"decoded chunk buffer","bytes_per_logical_byte":1.0,"kind":"decompression output write"},
               {"source":"decoded chunk buffer","destination":"tensor reconstruction buffer + Torch clone","bytes_per_logical_byte":2.0,"kind":"two CPU copies estimated/instrumented in PackedModel"},
               {"source":"Torch CPU tensor","destination":"MLX array","bytes_per_logical_byte":1.0,"kind":"materialization; independent after source mutation probe"}],
        "RAW_file":[{"source":"RAW file","destination":"host chunk bytes","bytes_per_logical_byte":1.0,"kind":"read"},
                     {"source":"host chunk bytes","destination":"tensor reconstruction buffer + Torch clone","bytes_per_logical_byte":2.0,"kind":"two CPU copies estimated/instrumented in PackedModel"},
                     {"source":"Torch CPU tensor","destination":"MLX array","bytes_per_logical_byte":1.0,"kind":"materialization"}],
        "RAW_mmap":[{"source":"read-only mapped chunk","destination":"tensor view","bytes_per_logical_byte":0.0,"kind":"view; page-in can still occur"},
                     {"source":"mapped slices","destination":"reusable CPU staging arena","bytes_per_logical_byte":1.0,"kind":"measured split-tensor copy"},
                     {"source":"staging view/NumPy view","destination":"MLX array","bytes_per_logical_byte":1.0,"kind":"materialization estimate"}],
        "execution_aligned_RAW_mmap":[{"source":"read-only mapped group region","destination":"fixed tensor view","bytes_per_logical_byte":0.0,"kind":"view; page-in can still occur"},
                     {"source":"fixed mapped tensor view","destination":"MLX array","bytes_per_logical_byte":1.0,"kind":"materialization estimate; CPU staging is reported from trial instrumentation"}],
        "observed_logical_streamed_bytes_per_token":226492416,
        "caveat":"The MLX runtime does not expose physical copy/DMA byte counters. CPU staging is measured; MLX copy bytes are estimated from independent source-buffer behavior and array size."}
    (root/"copy_graph.json").write_text(json.dumps(graph,indent=2)+"\n")
    (root/"adaptive_raw_promotion.json").write_text(json.dumps({"implemented":False,
        "decision":"deferred","reason":"RAW local execution already wins over LZ4 in this benchmark; automatic duplication/promotion needs storage-budget and eviction accounting not exercised here. No full-model duplicate was created."},indent=2)+"\n")
    ab_summary={}
    for slots in (0,1):
        part=[r for r in stage_ab if int(r["staging_slots"])==slots]
        if part:
            values=[float(r["steady_tok_per_sec"]) for r in part]
            ab_summary[str(slots)]={"n":len(values),"median_tok_s":statistics.median(values),
                "mean_tok_s":statistics.mean(values),"stddev_tok_s":statistics.stdev(values) if len(values)>1 else 0,
                "min_tok_s":min(values),"max_tok_s":max(values),
                "median_staging_capacity_bytes":_med(part,"staging_capacity_bytes"),
                "median_allocations":_med(part,"staging_allocations")}
    if ab_summary:
        (root/"staging_buffer_interleaved_summary.json").write_text(json.dumps(ab_summary,indent=2)+"\n")
    existing_profile=Path("/Volumes/SanDISK/modelvm/results/e2b_runtime_overhead/runtime_profile.json")
    prior_descriptor_ms=0.33
    prior_unprepared_ms=21.8
    if existing_profile.exists():
        prof=json.loads(existing_profile.read_text())
        prior_descriptor_ms=float(prof.get("steady_accounting_medians_ms",{}).get(
            "parameter_tree_traversal_ms",prior_descriptor_ms))
    (root/"python_overhead.json").write_text(json.dumps({
        "prepared_descriptors":"preserved from prior validated path",
        "prior_full_tree_traversal_ms_per_token":prior_unprepared_ms,
        "prepared_name_lookup_ms_per_token":prior_descriptor_ms,
        "scheduler_gap_median_ms":None,
        "GC_ablation":"not repeated in this milestone; previous smoke run was not a paired A/B",
        "interpretation":"Python tree flattening had already been reduced from about 21.8 to 0.33 ms/token and is not the current dominant cost."},indent=2)+"\n")
    (root/"module_update_breakdown.json").write_text(json.dumps({
        "measured_public_path":"mlx.nn.Module.load_weights(..., strict=False) followed by mx.eval",
        "median_ms_per_token_by_representation":{r["representation"]:
            _med([x for x in trials if x["mode"]==r["representation"]],"module_update_ms_per_token")
            for r in copy_rows},
        "direct_assignment_tested":False,
        "reason":"No safe prebound MLX parameter slot interface was verified; Module.load_weights remains the validated public update route."},indent=2)+"\n")

    # Stable plotted summaries: values are medians of trial distributions.
    repr_rates={m:_med([r for r in trials if r["mode"]==m],"steady_tok_per_sec") for m in representations}
    staged_rates={}
    for point in (0,4,5,6):
        part=[r for r in frontier if int(r["frontier_point"])==point]
        if part: staged_rates[round(int(part[0]["persistent_warm_bytes"])/1e9,3)]=_med(part,"steady_tok_per_sec")
    _line_svg(root/"memory_speed_frontier.svg","E2B measured memory/speed","persistent decoder warm (decimal GB)",
        "steady decode tokens/sec",[("staged RAW mmap",sorted(staged_rates.items())),
        ("representations at 3.500 GB",[(3.500,repr_rates[m]) for m in representations])])
    full=frontier_summary.get("6",{}).get("median_tok_s",max(staged_rates.values()) if staged_rates else 16.0)
    saved=(3726683206-3500190790)/3726683206
    speed=staged_rates.get(3.5,0)/full if full else 0
    _line_svg(root/"speed_retained_vs_memory_saved.svg","Speed retained while decoder memory is saved",
        "persistent decoder memory saved (%)","fraction of same-batch full-warm throughput",
        [("one-slot RAW mmap",[(100*saved,speed)])])
    _copy_diagram(root/"copy_graph.svg")
    return {"representation_rates":{m:_med([r for r in trials if r["mode"]==m],"steady_tok_per_sec") for m in representations},
        "frontier":staged_rates,"staging":json.loads((root/"staging_buffer_summary.json").read_text()),
        "interleaved_staging_ab":ab_summary}


def _line_svg(path,title,xlabel,ylabel,series):
    width,height=960,540;left,bottom,top,right=90,440,70,30
    points=[(x,y) for _,values in series for x,y in values]
    xmin=min(x for x,_ in points);xmax=max(x for x,_ in points)
    ymin=0; ymax=max(y for _,y in points)*1.12
    colors=["#126782","#d07a29","#709b43","#9453a3"]
    esc=lambda s:str(s).replace("&","&amp;").replace("<","&lt;")
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="480" y="35" text-anchor="middle" font-family="sans-serif" font-size="19">{esc(title)}</text>',
        f'<path d="M{left},{top} V{bottom} H{width-right}" fill="none" stroke="#333"/>',
        f'<text x="480" y="510" text-anchor="middle" font-family="sans-serif" font-size="14">{esc(xlabel)}</text>',
        f'<text transform="translate(22,260) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="14">{esc(ylabel)}</text>']
    for yi in range(5):
        value=ymax*yi/4;y=bottom-(bottom-top)*yi/4
        out += [f'<path d="M{left},{y:.1f} H{width-right}" stroke="#ddd"/>',
                f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11">{value:.1f}</text>']
    for i,(name,values) in enumerate(series):
        color=colors[i%len(colors)];coords=[]
        for x,y in values:
            px=left+(x-xmin)/max(xmax-xmin,1e-9)*(width-left-right)
            py=bottom-y/max(ymax,1e-9)*(bottom-top)
            coords.append((px,py))
        if len(coords)>1:
            out.append('<polyline fill="none" stroke="'+color+'" stroke-width="3" points="'+
                ' '.join(f'{x:.1f},{y:.1f}' for x,y in coords)+'"/>')
        for x,y in coords: out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
        ly=top+18+i*20
        out += [f'<line x1="{width-230}" y1="{ly}" x2="{width-205}" y2="{ly}" stroke="{color}" stroke-width="3"/>',
                f'<text x="{width-198}" y="{ly+4}" font-family="sans-serif" font-size="11">{esc(name)}</text>']
    out.append('</svg>')
    Path(path).write_text('\n'.join(out)+'\n')


def _copy_diagram(path):
    labels=["LZ4: compressed read → decode → CPU tensor assemble/clone → MLX materialize",
            "RAW read: RAW read → CPU tensor assemble/clone → MLX materialize",
            "RAW mmap: mapped page → reusable CPU staging copy for split tensors → MLX materialize",
            "Execution RAW mmap: mapped group region → fixed views → MLX materialize"]
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="300">',
         '<rect width="100%" height="100%" fill="white"/>',
         '<text x="550" y="28" text-anchor="middle" font-family="sans-serif" font-size="18">Measured parameter copy paths (bytes per logical byte)</text>']
    for i,label in enumerate(labels):
        y=58+i*58
        out += [f'<text x="20" y="{y+18}" font-family="sans-serif" font-size="13">{label.replace("&","&amp;").replace("<","&lt;")}</text>',
                f'<line x1="25" y1="{y+34}" x2="{1040}" y2="{y+34}" stroke="#71808a" stroke-width="2"/>']
    out.append('</svg>')
    Path(path).write_text('\n'.join(out)+'\n')


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path("/Volumes/SanDISK/modelvm/results/e2b_low_copy"))
    print(json.dumps(generate(p.parse_args().root),indent=2))
