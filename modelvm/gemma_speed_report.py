"""Assemble speed-optimization benchmark artifacts from recorded E2B runs."""
import csv
import json
from pathlib import Path

ROOT = Path("/Volumes/SanDISK/modelvm/results/e2b_speed_optimization")


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_svg(path, points):
    width, height, left, top = 900, 520, 78, 36
    pw, ph = width-left-24, height-top-64
    xmax = max(p["memory_gb"] for p in points) * 1.05
    ymax = max(p["tps"] for p in points) * 1.08
    colors = {"whole-layer":"#d95f02", "operation-group":"#1b9e77"}
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="78" y="22" font-size="17">Gemma E2B warm memory vs decode speed</text>',
           f'<path d="M{left} {top}V{top+ph}H{left+pw}" stroke="#333" fill="none"/>']
    for i in range(6):
        x, y = left+pw*i/5, top+ph*i/5
        out += [f'<path d="M{x:.1f} {top}V{top+ph}" stroke="#ddd"/>',
                f'<path d="M{left} {y:.1f}H{left+pw}" stroke="#ddd"/>',
                f'<text x="{x-10:.1f}" y="{top+ph+18}" font-size="10">{xmax*i/5:.1f}</text>',
                f'<text x="{left-38}" y="{y+4:.1f}" font-size="10">{ymax*(5-i)/5:.1f}</text>']
    for series, color in colors.items():
        selected = sorted((p for p in points if p["series"] == series),
                          key=lambda p:p["memory_gb"])
        coords = [(left+p["memory_gb"]/xmax*pw,
                   top+ph-p["tps"]/ymax*ph) for p in selected]
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="' +
                   " ".join(f"{x:.1f},{y:.1f}" for x,y in coords) + '"/>')
        out.extend(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>'
                   for x,y in coords)
    out += ['<text x="370" y="500" font-size="12">Persistent decoder warm GB</text>',
            '<text transform="translate(16,300) rotate(-90)" font-size="12">tokens/sec</text>',
            '<text x="700" y="48" fill="#d95f02" font-size="12">whole-layer</text>',
            '<text x="800" y="48" fill="#1b9e77" font-size="12">operation-group</text>',
            '</svg>']
    path.write_text("\n".join(out)+"\n")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    hash_rows = []
    for folder in ("hash_low", "hash_modes"):
        hash_rows += read(ROOT/folder/"codec_verify_ablation.json")["rows"]
    (ROOT/"hash_ablation.json").write_text(json.dumps({
        "verification_modes": ["always", "once", "trusted"], "rows":hash_rows,
        "note":"trusted is benchmark-only; verify once is per PackedModel instance."}, indent=2)+"\n")

    rawlz4 = read(ROOT/"codec_verify_ablation.json")["rows"]
    repeats = read(ROOT/"repeats"/"codec_verify_ablation.json")["rows"]
    hybrid_rows = read(ROOT/"hybrid_correctness"/"codec_verify_ablation.json")["rows"]
    rawlz4 = [x for x in rawlz4 if x["warm_layers"] in (32,34,35)]
    rawlz4 += [x for x in repeats if x["warm_layers"] in (34,35)]
    rawlz4 += [x for x in hybrid_rows if x["codec"] == "hybrid"]
    write_csv(ROOT/"raw_vs_lz4.csv", rawlz4)

    groups = read(ROOT/"groups_curve"/"group_residency.json")
    write_csv(ROOT/"group_residency.csv", groups["points"])
    old = read(Path("/Volumes/SanDISK/modelvm/results/decode_binary_search/binary_search_results.json"))
    frontier = [{"series":"whole-layer", "memory_bytes":p["selected_pinned_bytes"],
                 "memory_gb":p["selected_pinned_bytes"]/1e9,
                 "tps":p["steady_tokens_per_second_median_of_repeats"],
                 "compressed_bytes_per_token":p["compressed_bytes_per_token"]}
                for p in old["points"]]
    frontier += [{"series":"operation-group", "memory_bytes":p["actual_group_warm_bytes"],
                  "memory_gb":p["actual_group_warm_bytes"]/1e9,
                  "tps":p["tokens_per_second"],
                  "compressed_bytes_per_token":p["compressed_bytes_per_token"]}
                 for p in groups["points"]]
    write_csv(ROOT/"combined_frontier.csv", frontier)
    make_svg(ROOT/"old_vs_new.svg", frontier)
    make_svg(ROOT/"memory_speed_frontier.svg", frontier)

    manifest = read(Path("/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-lz4/manifest.json"))
    bw, decode = 866_000_000, 12_100_000_000
    decisions = []
    counts = {"raw":0,"lz4":0}
    total_time = {"raw":0.0,"lz4":0.0,"selected":0.0}
    raw_bytes = packed_bytes = 0
    for chunk in manifest["chunks"]:
        n, c = int(chunk["decompressed_size"]), int(chunk["compressed_size"])
        tr, tl = n/bw, c/bw+n/decode
        codec = "raw" if tr <= tl else "lz4"
        counts[codec] += 1
        raw_bytes += n
        packed_bytes += n if codec == "raw" else c
        total_time["raw"] += tr; total_time["lz4"] += tl
        total_time["selected"] += min(tr,tl)
        decisions.append({"chunk_id":chunk["id"],"codec":codec,"raw_bytes":n,
                          "lz4_bytes":c,"raw_s":tr,"lz4_s":tl})
    policy = {
        "storage_bytes_per_second":bw,"lz4_decode_bytes_per_second":decode,
        "chunk_counts":counts,"logical_bytes":raw_bytes,"selected_stored_bytes":packed_bytes,
        "expected_total_seconds":total_time,"decisions":decisions,
        "assumption":"Measured 2 MiB local SSD bandwidth and real-weight standalone LZ4 throughput; OS page-cache effects are not physical SSD guarantees."}
    hybrid_manifest = read(Path("/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-hybrid/manifest.json"))
    hybrid_bytes = sum(int(chunk["compressed_size"]) for chunk in hybrid_manifest["chunks"])
    hybrid_counts = {codec:sum(chunk.get("compression")==codec for chunk in hybrid_manifest["chunks"])
                     for codec in ("raw","lz4")}
    policy["actual_hybrid_pack"] = {"stored_bytes":hybrid_bytes,"codec_counts":hybrid_counts,
                                    "logits_match_lz4":all(
                                        x.get("matches_lz4_logits",{}).get("max_abs_logit_error")==0
                                        for x in hybrid_rows if x["codec"]=="hybrid")}
    (ROOT/"codec_policy.json").write_text(json.dumps(policy,indent=2)+"\n")
    for name, reason in (("final_layer_partial_residency.csv","NOT MEASURED: group policy swept model-wide, no isolated final-layer incremental budget sweep"),
                         ("pipeline_buffering.csv","NOT MEASURED: asynchronous MLX preparation/buffer variants not run"),
                         ("prefetch_comparison.csv","NOT MEASURED: deadline-prefetch ablation not run")):
        write_csv(ROOT/name,[{"status":reason}], ["status"])
    (ROOT/"latency_breakdown.json").write_text(json.dumps({
        "hash_rows":hash_rows,"group_points":groups["points"],
        "pipeline_measured":False,"page_cache_caveat":"OS cache can serve reads."},indent=2)+"\n")
    (ROOT/"traffic_breakdown.json").write_text(json.dumps({
        "group_points":[{k:p[k] for k in ("actual_group_warm_bytes","compressed_bytes_per_token","decompressed_bytes_per_token","decompressions_per_token")} for p in groups["points"]],
        "codec_rows":rawlz4},indent=2)+"\n")


if __name__ == "__main__":
    main()
