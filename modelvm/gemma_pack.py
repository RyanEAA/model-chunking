"""Inventory and losslessly pack the original Gemma 4 E2B safetensors file."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

from safetensors import safe_open

from .format import (PackedModel, _sha256, _tensor_byte_view,
                     pack_execution_aligned_raw, pack_state_dict)

MODEL_ID = "google/gemma-4-E2B"
PLE_NAME = "model.language_model.embed_tokens_per_layer.weight"
PLE_WIDTH = 256


def _bytes_per_element(dtype: str) -> int:
    return {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
            "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
            "U32": 4, "I32": 4, "F32": 4,
            "U64": 8, "I64": 8, "F64": 8}[dtype]


def _category(name: str) -> str:
    low = name.lower()
    if "language_model.embed_tokens_per_layer" in low or "per_layer_input" in low:
        return "per_layer_embeddings"
    if "language_model.embed_tokens" in low or "embed_vision" in low or "embed_audio" in low:
        return "embeddings"
    if "vision_tower" in low:
        return "multimodal_vision"
    if "audio_tower" in low:
        return "multimodal_audio"
    if "self_attn" in low or ".q_proj" in low or ".k_proj" in low or ".v_proj" in low or ".o_proj" in low:
        return "attention"
    if ".mlp" in low or ".gate_proj" in low or ".up_proj" in low or ".down_proj" in low:
        return "mlp"
    if "norm" in low:
        return "normalization"
    if "lm_head" in low or "output" in low:
        return "output_head"
    return "other"


def _execution_group(name: str) -> str:
    layer_match = re.search(r"(?:layers|layer)\.(\d+)", name)
    # The inference runtime consumes only language-model layer groups. Other
    # checkpoint towers can use similar component names/indices, so keep their
    # physical regions disjoint rather than accidentally mixing a vision/audio
    # layer with a decoder group in the execution-aligned layout.
    if name.startswith("model.language_model.layers."):
        layer = f"layer_{int(layer_match.group(1)):02d}" if layer_match else "global"
    elif name.startswith("model.audio_tower"):
        layer = f"audio_layer_{int(layer_match.group(1)):02d}" if layer_match else "audio_global"
    elif name.startswith("model.vision_tower"):
        layer = f"vision_layer_{int(layer_match.group(1)):02d}" if layer_match else "vision_global"
    else:
        layer = "global"
    low = name.lower()
    if "embed_tokens_per_layer" in low:
        return f"{layer}_ple"
    if "embed_tokens" in low or "embed_vision" in low or "embed_audio" in low:
        return "global_embeddings"
    for needle, group in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"),
                          ("o_proj", "attention_output"), ("gate_proj", "mlp_gate"),
                          ("up_proj", "mlp_up"), ("down_proj", "mlp_down")):
        if needle in low:
            return f"{layer}_{group}"
    if "self_attn" in low or "attention" in low:
        return f"{layer}_attention_other"
    if ".mlp" in low or "feed_forward" in low:
        return f"{layer}_mlp_other"
    if "norm" in low:
        return f"{layer}_norm"
    return f"{layer}_other"


def _tensor_inventory(path: Path) -> tuple[list[dict], dict]:
    categories = defaultdict(lambda: {"tensors": 0, "parameters": 0, "bytes": 0})
    items = []
    with safe_open(str(path), framework="pt", device="cpu") as source:
        for name in source.keys():
            view = source.get_slice(name)
            shape, dtype = list(view.get_shape()), view.get_dtype()
            n = math.prod(shape) if shape else 1
            size = n * _bytes_per_element(dtype)
            layer_match = re.search(r"(?:layers|layer)\.(\d+)", name)
            item = {"name": name, "module_layer": (
                        f"layer {int(layer_match.group(1))}" if layer_match else name.split(".")[1]
                        if name.startswith("model.") else name.split(".")[0]),
                    "shape": shape, "dtype": dtype, "parameters": n,
                    "bytes": size, "category": _category(name),
                    "execution_group": _execution_group(name)}
            items.append(item)
            total = categories[item["category"]]
            total["tensors"] += 1
            total["parameters"] += n
            total["bytes"] += size
    return items, dict(categories)


def _hash_full_tensor(source, name: str, shape: list[int]) -> str:
    digest = hashlib.sha256()
    view = source.get_slice(name)
    # Small row windows preserve original row-major tensor byte order without
    # materializing the 4.7 GB E2B per-layer embedding tensor.
    rows_per_window = max(1, min(shape[0], (8 << 20) // max(1, math.prod(shape[1:]) * 2)))
    for start in range(0, shape[0], rows_per_window):
        rows = view[start:min(shape[0], start + rows_per_window)]
        digest.update(_tensor_byte_view(rows))
    return digest.hexdigest()


def inspect_checkpoint(checkpoint_dir: Path, result_dir: Path) -> tuple[list[dict], dict]:
    weights = checkpoint_dir / "model.safetensors"
    config = json.loads((checkpoint_dir / "config.json").read_text())
    tensors, categories = _tensor_inventory(weights)
    total_bytes = sum(item["bytes"] for item in tensors)
    inventory = {"model_id": MODEL_ID, "checkpoint_dtype": config.get("dtype"),
                 "revision": "d29ff6b45f081a49ee2733a859c9c9c2d95d1a6f",
                 "total_tensors": len(tensors), "total_parameter_count": sum(
                     item["parameters"] for item in tensors),
                 "total_tensor_bytes": total_bytes, "categories": categories,
                 "architecture": config, "tensors": tensors}
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "gemma_e2b_tensor_inventory.json").write_text(
        json.dumps(inventory, indent=2) + "\n")
    return tensors, inventory


def _iter_source_tensors(source, metadata: list[dict], view_meta: dict,
                         groups: dict[str, str], chunk_size: int,
                         execution_aligned: bool = False):
    by_name = {item["name"]: item for item in metadata}
    for name in source.keys():
        item = by_name[name]
        if name == PLE_NAME:
            shape = item["shape"]
            if len(shape) != 2 or shape[1] % PLE_WIDTH:
                raise ValueError(f"Unexpected E2B per-layer embedding shape: {shape}")
            source_hash = _hash_full_tensor(source, name, shape)
            pieces = []
            row_bytes = shape[1] * _bytes_per_element(item["dtype"])
            rows_per_piece = max(1, chunk_size // row_bytes)
            for start in range(0, shape[0], rows_per_piece):
                end = min(shape[0], start + rows_per_piece)
                piece_name = f"{name}#rows_{start:06d}_{end:06d}"
                tensor = source.get_slice(name)[start:end, :]
                pieces.append({"tensor": piece_name, "start": start, "end": end})
                # In execution-aligned RAW, a PLE band must stay individually
                # addressable: the PLE cache loads one band, not the 4.7 GB table.
                groups[piece_name] = (f"ple_band:{piece_name}" if execution_aligned
                                      else "per_layer_embedding_rows")
                yield piece_name, tensor
            view_meta[name] = {"shape": shape, "dtype": item["dtype"],
                               "numel": item["parameters"], "original_size": item["bytes"],
                               "sha256": source_hash, "axis": 0, "pieces": pieces}
        else:
            groups[name] = item["execution_group"]
            yield name, source.get_tensor(name)


def pack_checkpoint(checkpoint_dir: Path, packed_dir: Path, result_dir: Path,
                    chunk_size: int = 2 * 1024 * 1024,
                    codec: str = "lz4", layout: str = "chunked") -> dict:
    weights = checkpoint_dir / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"Missing original checkpoint weights: {weights}")
    metadata, inventory = inspect_checkpoint(checkpoint_dir, result_dir)
    groups: dict[str, str] = {}
    tensor_views: dict = {}
    started = time.perf_counter()
    with safe_open(str(weights), framework="pt", device="cpu") as source:
        tensors = _iter_source_tensors(source, metadata, tensor_views, groups, chunk_size,
                                       execution_aligned=(layout == "execution_aligned_raw"))
        if layout == "execution_aligned_raw":
            if codec != "raw":
                raise ValueError("execution_aligned_raw requires --codec raw")
            manifest_path = pack_execution_aligned_raw(
                tensors, packed_dir, group_by=groups, alignment_bytes=4096)
        else:
            manifest_path = pack_state_dict(tensors, packed_dir, chunk_size_bytes=chunk_size,
                                            compression_level=1, group_by=groups, codec=codec)
    manifest = json.loads(manifest_path.read_text())
    manifest["tensor_views"] = tensor_views
    manifest["model_metadata"] = {"model_id": MODEL_ID,
                                  "source_revision": inventory["revision"],
                                  "source_dtype": inventory["checkpoint_dtype"],
                                  "source_weight_file": "model.safetensors",
                                  "source_tensor_count": inventory["total_tensors"],
                                  "logical_tensor_bytes": inventory["total_tensor_bytes"],
                                  "operation_grouping": "layer/operation, with the PLE table split into sequential vocabulary-row bands",
                                  "physical_layout": layout}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    packed = PackedModel(packed_dir)
    checks = []
    with safe_open(str(weights), framework="pt", device="cpu") as source:
        for item in metadata:
            name = item["name"]
            if name == PLE_NAME:
                for piece in tensor_views[name]["pieces"]:
                    start, end = piece["start"], piece["end"]
                    original = source.get_slice(name)[start:end, :]
                    reconstructed = packed.load_tensor(piece["tensor"])
                    original_bytes = _tensor_byte_view(original)
                    restored_bytes = _tensor_byte_view(reconstructed)
                    if (original.dtype != reconstructed.dtype or
                            tuple(original.shape) != tuple(reconstructed.shape) or
                            _sha256(original_bytes) != _sha256(restored_bytes)):
                        raise ValueError(f"Bit-exact verification failed: {piece['tensor']}")
                    checks.append({"name": piece["tensor"], "dtype": str(original.dtype),
                                   "shape": list(original.shape), "bytes": len(original_bytes),
                                   "sha256": _sha256(restored_bytes), "exact": True})
            else:
                original = source.get_tensor(name)
                reconstructed = packed.load_tensor(name)
                original_bytes = _tensor_byte_view(original)
                restored_bytes = _tensor_byte_view(reconstructed)
                if (original.dtype != reconstructed.dtype or
                        tuple(original.shape) != tuple(reconstructed.shape) or
                        _sha256(original_bytes) != _sha256(restored_bytes)):
                    raise ValueError(f"Bit-exact verification failed: {name}")
                checks.append({"name": name, "dtype": str(original.dtype),
                               "shape": list(original.shape), "bytes": len(original_bytes),
                               "sha256": _sha256(restored_bytes), "exact": True})

    packed_bytes = sum(entry["compressed_size"] for entry in packed.manifest["chunks"])
    duration = time.perf_counter() - started
    doc = {"model_id": MODEL_ID, "source_path": str(weights),
           "packed_path": str(packed_dir), "codec": codec, "layout": layout,
           "chunk_size_bytes": chunk_size,
           "chunk_count": len(packed.manifest["chunks"]),
           "original_tensor_bytes": inventory["total_tensor_bytes"],
           "original_checkpoint_file_bytes": weights.stat().st_size,
           "packed_compressed_bytes": packed_bytes,
           "compression_ratio_original_over_packed": inventory["total_tensor_bytes"] / packed_bytes,
           "packing_and_exact_verification_seconds": duration,
           "verified_tensor_views_or_tensors": len(checks),
           "all_tensor_hashes_exact": all(item["exact"] for item in checks),
           "largest_chunk_bytes": max(x["decompressed_size"] for x in packed.manifest["chunks"]),
           "median_chunk_bytes": int(statistics.median(
               x["decompressed_size"] for x in packed.manifest["chunks"])),
           "category_bytes": inventory["categories"]}
    (result_dir / "gemma_e2b_packing.json").write_text(json.dumps(doc, indent=2) + "\n")
    (result_dir / "gemma_e2b_exact_tensor_hashes.json").write_text(
        json.dumps(checks, indent=2) + "\n")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/checkpoints/gemma-4-E2B"))
    parser.add_argument("--packed-dir", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-lz4"))
    parser.add_argument("--result-dir", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/results"))
    parser.add_argument("--chunk-mb", type=int, default=2)
    parser.add_argument("--codec", choices=("lz4", "zlib", "zstd", "raw"),
                        default="lz4")
    parser.add_argument("--layout", choices=("chunked", "execution_aligned_raw"),
                        default="chunked")
    args = parser.parse_args()
    print(json.dumps(pack_checkpoint(args.checkpoint_dir, args.packed_dir,
                                     args.result_dir, args.chunk_mb * 1024**2,
                                     args.codec, args.layout), indent=2))


if __name__ == "__main__":
    main()
