"""Long-repeat matched whole-layer/group-cache E2B measurements."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from .gemma_decode_benchmark import layer_sizes
from .gemma_inference import _run_one

GiB = 1024**3
MiB = 1024**2


def _measure(raw: dict, kind: str, requested: int, actual: int,
             selected: list, group_bytes: int, transient: int, repeat: int,
             reference_logits=None):
    steady = [step for step in raw["steps"] if step["step"] >= 5]
    times = [float(step["seconds"]["forward_seconds"]) for step in steady]
    def median_field(field):
        return 1000*statistics.median(float(s["seconds"].get(field,0)) for s in steady)
    packed = [s["packed_metric_delta"] or {} for s in steady]
    correctness = None
    if reference_logits is not None:
        errors, top, generated_match = [], [], []
        for expected, actual_logits in zip(reference_logits, raw["logits"]):
            a=np.asarray(expected,dtype=np.float32); b=np.asarray(actual_logits,dtype=np.float32)
            errors.append(np.abs(a-b)); top.append(bool(a.argmax()==b.argmax()))
            generated_match.append(int(a.argmax())==int(b.argmax()))
        flat=np.concatenate([x.ravel() for x in errors])
        correctness={"max_abs_logit_error":float(flat.max()),
                     "mean_abs_logit_error":float(flat.mean()),
                     "cosine_similarity":float(np.sum(np.asarray(reference_logits[0],dtype=np.float32)*
                         np.asarray(raw["logits"][0],dtype=np.float32))/
                         (np.linalg.norm(np.asarray(reference_logits[0],dtype=np.float32))*
                          np.linalg.norm(np.asarray(raw["logits"][0],dtype=np.float32))+1e-20)),
                     "top1_all_steps_agree":all(top),
                     "generated_ids_agree":all(generated_match)}
    tps=[1/x for x in times]
    persistent=raw["layer_cache_bytes"]
    file_ms=median_field("file_read_seconds")
    hash_ms=median_field("compressed_hash_seconds")+median_field("decompressed_hash_seconds")+median_field("tensor_hash_seconds")
    decode_ms=median_field("decompression_seconds")
    reconstruction_ms=median_field("tensor_reconstruction_seconds")
    mlx_ms=median_field("mlx_array_construction_seconds")+median_field("module_update_seconds")
    compute_ms=median_field("layer_compute_seconds")
    exposed=file_ms+hash_ms+decode_ms+reconstruction_ms+mlx_ms
    return {"residency_kind":kind,"repeat":repeat,"requested_budget_bytes":requested,
        "actual_persistent_warm_bytes":persistent,"selected_bytes_by_planner":actual,
        "warm_group_count":len(selected) if kind=="operation-group" else None,
        "selected_groups":selected if kind=="operation-group" else None,
        "selected_layers":selected if kind=="whole-layer" else None,
        "transient_active_layer_bytes_estimate":transient,
        "global_text_parameter_bytes":raw["global_parameter_bytes"],
        "ple_cache_bytes":raw["ple_cache_bytes"],"steady_tokens":len(steady),
        "median_tps":statistics.median(tps),"mean_tps":statistics.mean(tps),
        "stddev_tps":statistics.stdev(tps) if len(tps)>1 else 0,
        "median_ms_per_token":1000*statistics.median(times),
        "p50_ms_per_token":1000*statistics.median(times),
        "p95_ms_per_token":1000*sorted(times)[min(len(times)-1,max(0,__import__('math').ceil(.95*len(times))-1))],
        "min_ms_per_token":1000*min(times),"max_ms_per_token":1000*max(times),
        "parameter_efficiency_tok_s_per_GB":statistics.median(tps)/(persistent/1e9),
        "file_read_ms_per_token":file_ms,"hash_ms_per_token":hash_ms,
        "decompression_ms_per_token":decode_ms,"reconstruction_ms_per_token":reconstruction_ms,
        "mlx_readiness_and_update_ms_per_token":mlx_ms,
        "compute_ms_per_token":compute_ms,
        "scheduler_residual_ms_per_token":max(0,1000*statistics.median(times)-exposed-compute_ms),
        "exposed_delivery_wait_ms_per_token":exposed,
        "compressed_bytes_per_token":statistics.mean(x.get("compressed_bytes_read",0) for x in packed),
        "decompressed_bytes_per_token":statistics.mean(x.get("decompressed_bytes",0) for x in packed),
        "decompressions_per_token":statistics.mean(x.get("decompressions",0) for x in packed),
        "group_cache_hit_rate":raw["layer_cache_hits"]/max(1,raw["layer_cache_hits"]+raw["layer_cache_misses"]),
        "process_rss_highwater_bytes":raw["peak_process_rss_bytes"],
        "mlx_active_memory_bytes":raw["mlx_active_memory_bytes"],
        "mlx_peak_memory_bytes":raw["mlx_peak_memory_bytes"],"correctness":correctness,
        "latencies_ms":[1000*x for x in times]}


def _run(checkpoint, packed, ids, tokens, budget, kind, selected, transient):
    if kind=="operation-group":
        return _run_one(checkpoint,packed,ids,tokens,budget,ple_cache_bytes=16*MiB,
                        verify_mode="once",pinned_groups=selected)
    return _run_one(checkpoint,packed,ids,tokens,budget,pinned_layers=selected,
                    ple_cache_bytes=16*MiB,verify_mode="once")


def run(checkpoint:Path,packed:Path,inventory_path:Path,search_path:Path,
        prior_group_path:Path,output:Path,tokens:int=32,repeats:int=3,
        near_repeats:int=3):
    output.mkdir(parents=True,exist_ok=True)
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    ids=tokenizer("The capital of France is",return_tensors="np",
                  add_special_tokens=True)["input_ids"][0].tolist()
    inv=json.loads(inventory_path.read_text())
    layer_bytes=layer_sizes(inventory_path); transient=max(layer_bytes.values())
    prior=json.loads(prior_group_path.read_text())
    profile_run=_run_one(checkpoint,packed,ids,1,0,ple_cache_bytes=16*MiB,
                         verify_mode="once",pinned_groups=[])
    measured={}
    for s in profile_run["steps"]:
        if s["step"]!=1: continue
        for layer in s["seconds"]["layer_profile"]:
            for item in layer.get("operation_groups",[]): measured[item["group"]]=item
    ranking=[g for g in prior["profile_run"]["ranking"] if g in measured]
    group_sizes={g:int(measured[g]["parameter_bytes"]) for g in ranking}
    old=json.loads(search_path.read_text())
    targets=[(2.5,0),(3.0,1),(3.27,2),(3.5,3)]
    paired=[]; group_sets=[]
    for label,point_index in targets:
        gp=prior["points"][point_index]
        pins=[g for g in gp["selected_groups"] if g in group_sizes]
        group_actual=sum(group_sizes[g] for g in pins)
        # Match to the established whole-layer residency point with nearest bytes.
        oldpoint=min(old["points"],key=lambda p:abs(p["selected_pinned_bytes"]-group_actual))
        layer_pins=[int(x) for x in oldpoint["selected_layers"]]
        group_logits_by_repeat={}
        for kind,budget,actual,selection in (
            ("operation-group",group_actual,group_actual,pins),
            ("whole-layer",int(oldpoint["requested_layer_budget_bytes"]),
             int(oldpoint["selected_pinned_bytes"]),layer_pins)):
            samples=[]
            for repeat in range(1,repeats+1):
                print(f"[{label}GB {kind} repeat {repeat}/{repeats}]",flush=True)
                raw=_run(checkpoint,packed,ids,tokens,budget,kind,selection,transient)
                comparison=(group_logits_by_repeat.get(repeat) if kind=="whole-layer" else None)
                row=_measure(raw,kind,budget,actual,selection,group_actual,transient,repeat,
                             comparison)
                if kind=="operation-group": group_logits_by_repeat[repeat]=raw["logits"]
                samples.append(row)
            paired.append({"label_gb":label,"kind":kind,"requested_bytes":budget,
                           "actual_persistent_bytes":actual,"selected":selection,
                           "rows":samples})
        group_sets.append((label,pins,group_actual))

    # Near-full curve: start from the measured ~3.50 GB nested group set, then
    # promote only the remaining active groups in the fixed measured ranking.
    base_label,base,base_bytes=group_sets[2]
    remaining=[g for g in ranking if g not in set(base)]
    near=[]
    selections=[base]
    current=list(base)
    for group in remaining:
        current=current+[group]
        selections.append(current)
    # Keep eight meaningful states at most; preserve base/full endpoints.
    if len(selections)>8:
        indexes=sorted(set([0]+[round(i*(len(selections)-1)/7) for i in range(1,7)]+[len(selections)-1]))
        selections=[selections[i] for i in indexes]
    for n,pins in enumerate(selections):
        budget=sum(group_sizes[g] for g in pins)
        rows=[]
        for repeat in range(1,near_repeats+1):
            print(f"[near-full {n+1}/{len(selections)} repeat {repeat}/{near_repeats} bytes={budget}]",flush=True)
            raw=_run(checkpoint,packed,ids,tokens,budget,"operation-group",pins,transient)
            rows.append(_measure(raw,"operation-group",budget,budget,pins,budget,
                                 transient,repeat))
        merged={"point":n,"actual_persistent_warm_bytes":budget,
                "added_groups":pins[len(base):],"selected_group_count":len(pins),
                "repeat_rows":rows,
                "median_tps":statistics.median(x["median_tps"] for x in rows),
                "mean_tps":statistics.mean(x["mean_tps"] for x in rows),
                "stddev_tps":statistics.stdev([x["median_tps"] for x in rows]) if len(rows)>1 else 0,
                "median_ms_per_token":statistics.median(x["median_ms_per_token"] for x in rows),
                "compressed_bytes_per_token":statistics.mean(x["compressed_bytes_per_token"] for x in rows),
                "exposed_wait_ms_per_token":statistics.median(x["exposed_delivery_wait_ms_per_token"] for x in rows)}
        near.append(merged)

    # List groups absent at the measured ~3.50 GB point with tensor/chunk details.
    base_set=set(base); tensor_group={}
    for item in inv["tensors"]:
        group=item.get("execution_group")
        if group in remaining: tensor_group.setdefault(group,[]).append(item["name"])
    manifest=json.loads((packed/"manifest.json").read_text())
    chunk_by_tensor={}
    for chunk in manifest["chunks"]:
        for part in chunk.get("parts",[]):
            chunk_by_tensor.setdefault(part["tensor"],set()).add(chunk["id"])
    chunks={x["id"]:x for x in manifest["chunks"]}
    final_groups=[]
    for group in remaining:
        names=tensor_group.get(group,[])
        ids_for_group=set().union(*(chunk_by_tensor.get(name,set()) for name in names)) if names else set()
        final_groups.append({"group":group,"layer_id":int(group.split("_")[1]),
            "resident_bytes_if_pinned":group_sizes[group],"tensor_names":names,
            "stored_bytes":sum(int(chunks[c]["compressed_size"]) for c in ids_for_group),
            "codec":"lz4","measured_prepare_ms":1000*sum(float(measured[group].get(k,0)) for k in
                ("file_read_seconds","codec_decode_seconds","compressed_hash_seconds",
                 "decompressed_hash_seconds","tensor_hash_seconds","reconstruction_seconds",
                 "array_construction_seconds")),
            "read_ms":1000*float(measured[group].get("file_read_seconds",0)),
            "decode_ms":1000*float(measured[group].get("codec_decode_seconds",0)),
            "reconstruction_ms":1000*float(measured[group].get("reconstruction_seconds",0)),
            "readiness_ms":1000*float(measured[group].get("array_construction_seconds",0)),
            "compute_ms":"not isolated below full layer"})

    report={"model":"google/gemma-4-E2B","dtype":"original checkpoint tensor dtype",
        "prompt":"The capital of France is","tokens":tokens,"steady_window":"steps >= 5",
        "repeats":repeats,"near_full_repeats":near_repeats,"verify_mode":"once",
        "codec":"LZ4","ple_cache_bytes":16*MiB,
        "profiled_active_groups":len(ranking),"group_ranking":ranking,
        "matched_memory_runs":paired,"near_full_frontier":near,
        "groups_remaining_at_base_near_full":final_groups,
        "warnings":["OS page cache may serve application reads; these are not guaranteed physical SSD transactions.",
                    "Whole-layer memory is matched to the nearest prior actual layer state; differences are reported explicitly.",
                    "Near-full states add remaining groups in measured reload-cost-per-byte order."]}
    (output/"group_repeatability.json").write_text(json.dumps(report,indent=2)+"\n")
    flat=[]
    for case in paired:
        flat.extend({"memory_label_gb":case["label_gb"],"kind":case["kind"],**r}
                    for r in case["rows"])
    fields=[k for k in flat[0] if k not in ("selected_groups","selected_layers","correctness","latencies_ms",
                                                   "correctness_vs_whole_layer_first_repeat")] if flat else []
    with (output/"whole_vs_group.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(flat)
    nearflat=[{k:v for k,v in p.items() if k!="repeat_rows"} for p in near]
    with (output/"near_full_frontier.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(nearflat[0]) if nearflat else []);w.writeheader();w.writerows(nearflat)
    with (output/"partial_group_pinning.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["point","actual_persistent_warm_bytes","added_groups","selected_group_count","median_tps","median_ms_per_token","compressed_bytes_per_token","exposed_wait_ms_per_token"]);w.writeheader()
        w.writerows({k:p[k] for k in ("point","actual_persistent_warm_bytes","added_groups","selected_group_count","median_tps","median_ms_per_token","compressed_bytes_per_token","exposed_wait_ms_per_token")} for p in near)
    with (output/"final_streamed_groups.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(final_groups[0]) if final_groups else []);w.writeheader();w.writerows(final_groups)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,default=Path("/Volumes/SanDISK/modelvm/checkpoints/gemma-4-E2B"))
    p.add_argument("--packed",type=Path,default=Path("/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-lz4"))
    p.add_argument("--inventory",type=Path,default=Path("/Volumes/SanDISK/modelvm/results/gemma_e2b_tensor_inventory.json"))
    p.add_argument("--search-report",type=Path,default=Path("/Volumes/SanDISK/modelvm/results/decode_binary_search/binary_search_results.json"))
    p.add_argument("--prior-group-report",type=Path,default=Path("/Volumes/SanDISK/modelvm/results/e2b_speed_optimization/groups_curve/group_residency.json"))
    p.add_argument("--output-dir",type=Path,default=Path("/Volumes/SanDISK/modelvm/results/e2b_group_async"))
    p.add_argument("--tokens",type=int,default=32)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--near-repeats",type=int,default=3)
    a=p.parse_args()
    run(a.checkpoint,a.packed,a.inventory,a.search_report,a.prior_group_report,
        a.output_dir,a.tokens,a.repeats,a.near_repeats)


if __name__=="__main__": main()
