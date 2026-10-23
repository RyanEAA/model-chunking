"""Create a verified per-chunk RAW/LZ4 E2B pack using delivery-time costs."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

from .format import _decode_chunk, _sha256


def create(source: Path, destination: Path, storage_bps: float,
           lz4_decode_bps: float) -> dict:
    src_manifest = json.loads((source/"manifest.json").read_text())
    destination.mkdir(parents=True, exist_ok=True)
    chunk_dir = destination/"chunks"
    chunk_dir.mkdir(exist_ok=True)
    chunks = []
    counts = {"raw":0,"lz4":0}
    byte_counts = {"raw":0,"lz4":0}
    delivery = {"raw":0.0,"lz4":0.0,"selected":0.0}
    start = time.perf_counter()
    for i, source_chunk in enumerate(src_manifest["chunks"]):
        source_path = source/source_chunk["file"]
        compressed = source_path.read_bytes()
        raw = _decode_chunk(compressed, source_chunk, "lz4",
                             verify_compressed=True, verify_decompressed=True)
        raw_cost = len(raw)/storage_bps
        lz4_cost = len(compressed)/storage_bps + len(raw)/lz4_decode_bps
        codec = "raw" if raw_cost <= lz4_cost else "lz4"
        filename = f"{source_chunk['id']}.mvmc"
        target = chunk_dir/filename
        temp = target.with_suffix(target.suffix+".partial")
        payload = raw if codec == "raw" else compressed
        with temp.open("wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, target)
        chunk = dict(source_chunk)
        chunk.update({"file":f"chunks/{filename}", "compression":codec,
                      "compressed_size":len(payload),
                      "compressed_sha256":_sha256(payload),
                      "sha256":_sha256(raw)})
        chunks.append(chunk)
        counts[codec] += 1
        byte_counts[codec] += len(payload)
        delivery["raw"] += raw_cost
        delivery["lz4"] += lz4_cost
        delivery["selected"] += min(raw_cost,lz4_cost)
        if (i+1) % 500 == 0:
            print(f"verified and selected {i+1}/{len(src_manifest['chunks'])} chunks",flush=True)
    manifest = dict(src_manifest)
    manifest["compression"] = "mixed"
    manifest["chunks"] = chunks
    (destination/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    # Byte-level smoke: every output chunk is decoded and verified again.
    for chunk in chunks:
        payload=(destination/chunk["file"]).read_bytes()
        _decode_chunk(payload,chunk,"mixed",verify_compressed=True,verify_decompressed=True)
    return {"source":str(source),"destination":str(destination),
            "codec_counts":counts,"stored_bytes_by_codec":byte_counts,
            "total_stored_bytes":sum(byte_counts.values()),
            "logical_bytes":sum(int(x["decompressed_size"]) for x in chunks),
            "estimated_delivery_seconds":delivery,
            "conversion_and_full_reverify_seconds":time.perf_counter()-start,
            "all_chunks_verified":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path("/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-lz4"))
    parser.add_argument("--destination",type=Path,default=Path("/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-hybrid"))
    parser.add_argument("--storage-mbps",type=float,default=866,
                        help="decimal MB/s; default is the measured 866 MB/s")
    parser.add_argument("--lz4-gbps",type=float,default=12.1)
    args=parser.parse_args()
    result=create(args.source,args.destination,args.storage_mbps*1e6,args.lz4_gbps*1e9)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
