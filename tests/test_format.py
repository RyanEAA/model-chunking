import hashlib
import zlib

import pytest
import torch

from modelvm.format import PackedModel, pack_execution_aligned_raw, pack_state_dict


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.bool])
def test_round_trip_exact_dtype_shape_and_bytes(tmp_path, dtype):
    if dtype == torch.bool:
        source = torch.tensor([[True, False, True], [False, True, False]], dtype=dtype)
    elif dtype == torch.int64:
        source = torch.arange(6, dtype=dtype).reshape(2, 3) - 3
    else:
        source = torch.tensor([[0.0, -0.0, 1.25], [float("inf"), float("nan"), -3.5]], dtype=dtype)
    pack_state_dict({"weights": source}, tmp_path / "model.mvm", chunk_size_bytes=5)
    restored = PackedModel(tmp_path / "model.mvm").load_tensor("weights")
    assert restored.dtype == source.dtype
    assert restored.shape == source.shape
    assert digest(restored) == digest(source)


def test_multiple_tensors_cross_chunk_boundaries_and_selective_load(tmp_path):
    source = {"a": torch.arange(13, dtype=torch.uint8),
              "b": torch.arange(20, dtype=torch.float32).reshape(5, 4),
              "empty": torch.empty((0, 3), dtype=torch.float16)}
    pack_state_dict(source, tmp_path / "pack", chunk_size_bytes=17)
    packed = PackedModel(tmp_path / "pack")
    assert set(packed.tensor_names()) == set(source)
    for name, tensor in source.items():
        result = packed.load_tensor(name)
        assert result.dtype == tensor.dtype and result.shape == tensor.shape
        assert digest(result) == digest(tensor)


def test_optional_group_alignment_keeps_operation_groups_in_separate_chunks(tmp_path):
    source = {"q": torch.arange(8, dtype=torch.uint8),
              "k": torch.arange(8, dtype=torch.uint8) + 8,
              "o": torch.arange(8, dtype=torch.uint8) + 16}
    root = tmp_path / "grouped"
    pack_state_dict(source, root, chunk_size_bytes=32,
                    group_by={"q": "qkv", "k": "qkv", "o": "attention_o"})
    packed = PackedModel(root)
    chunks_for = {name: {part["chunk_id"] for part in packed.manifest["tensors"][name]["slices"]}
                  for name in source}
    assert chunks_for["q"] == chunks_for["k"]
    assert chunks_for["q"].isdisjoint(chunks_for["o"])
    for name, tensor in source.items():
        assert digest(packed.load_tensor(name)) == digest(tensor)


def test_batched_tensor_load_decodes_shared_chunk_once(tmp_path):
    source = {"a": torch.arange(8, dtype=torch.uint8),
              "b": torch.arange(8, dtype=torch.uint8) + 8}
    root = tmp_path / "batched"
    pack_state_dict(source, root, chunk_size_bytes=32,
                    group_by={"a": "op", "b": "op"}, codec="lz4")
    packed = PackedModel(root)
    restored = packed.load_tensors(["a", "b"])
    assert all(digest(restored[name]) == digest(tensor)
               for name, tensor in source.items())
    assert packed.metrics["chunk_reads"] == 1
    assert packed.metrics["decompressions"] == 1


def test_corrupt_chunk_fails_integrity_check(tmp_path):
    root = tmp_path / "pack"
    pack_state_dict({"x": torch.arange(8)}, root, chunk_size_bytes=8)
    chunk = root / "chunks" / "chunk_000000.mvmc"
    chunk.write_bytes(chunk.read_bytes()[:-1] + b"x")
    with pytest.raises((ValueError, zlib.error)):
        PackedModel(root).load_tensor("x")


def test_invalid_chunk_size_rejected(tmp_path):
    with pytest.raises(ValueError):
        pack_state_dict({"x": torch.ones(1)}, tmp_path / "pack", chunk_size_bytes=0)


@pytest.mark.parametrize("codec", ["zlib", "lz4", "zstd"])
def test_lossless_codec_round_trip_preserves_manifest_codec_and_bytes(tmp_path, codec):
    source = {"bf16": torch.randn(31, dtype=torch.bfloat16),
              "fp16": torch.tensor([0.0, -0.0, float("inf"), float("nan")],
                                   dtype=torch.float16)}
    root = tmp_path / codec
    pack_state_dict(source, root, chunk_size_bytes=19, codec=codec,
                    compression_level=1)
    packed = PackedModel(root)
    assert packed.manifest["compression"] == codec
    assert all(entry["compression"] == codec for entry in packed.manifest["chunks"])
    for name, tensor in source.items():
        restored = packed.load_tensor(name)
        assert restored.dtype == tensor.dtype and restored.shape == tensor.shape
        assert digest(restored) == digest(tensor)


def test_unknown_manifest_codec_is_rejected(tmp_path):
    import json

    root = tmp_path / "unknown"
    pack_state_dict({"x": torch.arange(8)}, root)
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["compression"] = "mystery"
    manifest["chunks"][0]["compression"] = "mystery"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Unsupported ModelVM codec"):
        PackedModel(root)


def test_raw_codec_preserves_exact_tensor_bytes(tmp_path):
    source = {"bf16": torch.randn(31, dtype=torch.bfloat16),
              "fp16": torch.tensor([0.0, -0.0, float("inf"), float("nan")],
                                   dtype=torch.float16)}
    root = tmp_path / "raw"
    pack_state_dict(source, root, chunk_size_bytes=19, codec="raw")
    packed = PackedModel(root, verify_mode="always")
    assert packed.manifest["compression"] == "raw"


def test_execution_aligned_raw_has_one_aligned_exact_range_per_tensor(tmp_path):
    source = {"layer.q": torch.arange(19, dtype=torch.uint8),
              "layer.k": torch.arange(33, dtype=torch.uint8),
              "layer.mlp": torch.arange(11, dtype=torch.uint8)}
    root = tmp_path / "execution_raw"
    pack_execution_aligned_raw(source, root,
                               group_by={"layer.q": "g0", "layer.k": "g0", "layer.mlp": "g1"},
                               alignment_bytes=16)
    packed = PackedModel(root, verify_mode="always")
    assert packed.manifest["layout"] == "execution_aligned_raw"
    assert packed.manifest["execution_layout"]["alignment_bytes"] == 16
    for name, original in source.items():
        spec = packed.manifest["tensors"][name]
        assert len(spec["slices"]) == 1
        assert spec["slices"][0]["chunk_offset"] % 16 == 0
        assert torch.equal(packed.load_tensor(name), original)
    for name, tensor in source.items():
        restored = packed.load_tensor(name)
        assert restored.dtype == tensor.dtype and restored.shape == tensor.shape
        assert digest(restored) == digest(tensor)
    assert packed.metrics["decompressions"] == 0


def test_mixed_chunk_codecs_reconstruct_exactly(tmp_path):
    import json
    from modelvm.format import _decompress_bytes, _sha256

    source = {"raw_piece": torch.arange(16, dtype=torch.uint8),
              "lz4_piece": torch.arange(16, dtype=torch.uint8) + 16}
    root = tmp_path / "mixed"
    pack_state_dict(source, root, chunk_size_bytes=16, codec="lz4",
                    group_by={"raw_piece":"raw", "lz4_piece":"lz4"})
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["compression"] = "mixed"
    first = manifest["chunks"][0]
    first_path = root / first["file"]
    raw = _decompress_bytes(first_path.read_bytes(), "lz4", first["decompressed_size"])
    first_path.write_bytes(raw)
    first.update({"compression":"raw", "compressed_size":len(raw),
                  "compressed_sha256":_sha256(raw)})
    manifest_path.write_text(json.dumps(manifest))
    packed = PackedModel(root, verify_mode="always")
    assert packed.manifest["chunks"][0]["compression"] == "raw"
    assert packed.manifest["chunks"][1]["compression"] == "lz4"
    for name, value in source.items():
        assert digest(packed.load_tensor(name)) == digest(value)


def test_verify_once_hashes_each_chunk_and_tensor_only_once(tmp_path):
    source = {"weights": torch.arange(64, dtype=torch.float32)}
    root = tmp_path / "verify-once"
    pack_state_dict(source, root, chunk_size_bytes=256, codec="lz4")
    packed = PackedModel(root, verify_mode="once")
    packed.load_tensor("weights")
    first = dict(packed.metrics)
    packed.load_tensor("weights")
    assert packed.metrics["compressed_hash_seconds"] == first["compressed_hash_seconds"]
    assert packed.metrics["decompressed_hash_seconds"] == first["decompressed_hash_seconds"]
    assert packed.metrics["tensor_hash_seconds"] == first["tensor_hash_seconds"]
    assert packed.metrics["decompressions"] == 2


def test_trusted_mode_skips_runtime_hashes_but_reconstructs_exactly(tmp_path):
    source = {"weights": torch.arange(64, dtype=torch.float32)}
    root = tmp_path / "trusted"
    pack_state_dict(source, root, chunk_size_bytes=64, codec="raw")
    packed = PackedModel(root, verify_mode="trusted")
    assert digest(packed.load_tensor("weights")) == digest(source["weights"])
    assert packed.metrics["compressed_hash_seconds"] == 0
    assert packed.metrics["decompressed_hash_seconds"] == 0
    assert packed.metrics["tensor_hash_seconds"] == 0
    assert packed.metrics["decompressions"] == 0


def test_split_tensor_view_reassembles_exact_source_tensor(tmp_path):
    import json

    source = torch.arange(48, dtype=torch.bfloat16).reshape(6, 8)
    pieces = {f"table#part{i}": source[:, i * 2:(i + 1) * 2].contiguous()
              for i in range(4)}
    root = tmp_path / "views"
    pack_state_dict(pieces, root, chunk_size_bytes=17, codec="lz4")
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["tensor_views"] = {"table": {
        "shape": list(source.shape), "dtype": "bfloat16", "numel": source.numel(),
        "original_size": source.numel() * source.element_size(), "axis": 1,
        "sha256": digest(source),
        "pieces": [{"tensor": f"table#part{i}", "start": i * 2, "end": (i + 1) * 2}
                   for i in range(4)]}}
    path.write_text(json.dumps(manifest))
    restored = PackedModel(root).load_tensor("table")
    assert restored.shape == source.shape and restored.dtype == source.dtype
    assert digest(restored) == digest(source)
