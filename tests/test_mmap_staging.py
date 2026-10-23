import pytest
import torch

from modelvm.format import pack_execution_aligned_raw, pack_state_dict


@pytest.mark.parametrize("slots", [1, 2, 3])
def test_raw_mmap_reuses_bounded_staging_slots_exactly(tmp_path, slots):
    pytest.importorskip("mlx.core")
    from modelvm.gemma_inference import RawMMapReader

    source = torch.arange(257, dtype=torch.uint8)
    root = tmp_path / "raw"
    pack_state_dict({"x": source}, root, chunk_size_bytes=31, codec="raw")
    import json
    manifest = json.loads((root / "manifest.json").read_text())
    reader = RawMMapReader(root, manifest, verify_mode="always", staging_slots=slots)
    first = reader.load_tensors(["x"])["x"]
    assert bytes(first.payload) == source.numpy().tobytes()
    del first
    second = reader.load_tensors(["x"])["x"]
    assert bytes(second.payload) == source.numpy().tobytes()
    assert len(reader.staging_buffers) == slots
    assert reader.metrics["staging_buffer_allocations"] == min(2, slots)
    assert reader.metrics["staging_buffer_bytes_written"] == 2 * source.numel()
    reader.close()


def test_execution_aligned_reader_uses_fixed_views_without_cpu_staging(tmp_path):
    pytest.importorskip("mlx.core")
    from modelvm.gemma_inference import RawMMapReader
    import json

    source = {"q": torch.arange(17, dtype=torch.uint8),
              "k": torch.arange(23, dtype=torch.uint8)}
    root = tmp_path / "execution_raw"
    pack_execution_aligned_raw(source, root, group_by={"q": "group", "k": "group"},
                               alignment_bytes=16)
    manifest = json.loads((root / "manifest.json").read_text())
    reader = RawMMapReader(root, manifest, verify_mode="always")
    restored = reader.load_execution_group("group", ["q", "k"])
    assert bytes(restored["q"].payload) == source["q"].numpy().tobytes()
    assert bytes(restored["k"].payload) == source["k"].numpy().tobytes()
    assert reader.metrics["tensor_copy_bytes"] == 0
    assert reader.metrics["direct_region_tensor_views"] == 2
    reader.close()


def test_raw_mmap_always_detects_mutation_after_initial_read(tmp_path):
    pytest.importorskip("mlx.core")
    from modelvm.gemma_inference import RawMMapReader
    import json

    root = tmp_path / "raw"
    pack_state_dict({"x": torch.arange(31, dtype=torch.uint8)}, root,
                    chunk_size_bytes=64, codec="raw")
    manifest = json.loads((root / "manifest.json").read_text())
    reader = RawMMapReader(root, manifest, verify_mode="always")
    first = reader.load_tensors(["x"])["x"]
    del first
    payload = root / manifest["chunks"][0]["file"]
    with payload.open("r+b") as stream:
        stream.seek(0)
        stream.write(b"\xff")
    with pytest.raises(ValueError, match="integrity"):
        reader.load_tensors(["x"])
    reader.close()


def test_execution_descriptor_cache_respects_requested_names_and_order(tmp_path):
    pytest.importorskip("mlx.core")
    from modelvm.gemma_inference import RawMMapReader
    import json

    source = {name: torch.tensor([index], dtype=torch.uint8)
              for index, name in enumerate(("a", "b", "c"))}
    root = tmp_path / "execution_raw"
    pack_execution_aligned_raw(source, root, group_by={name: "group" for name in source})
    reader = RawMMapReader(root, json.loads((root / "manifest.json").read_text()))
    for requested in (["a"], ["a", "b", "c"], ["c", "a"]):
        restored = reader.load_execution_group("group", requested)
        assert list(restored) == requested
        assert [bytes(restored[name].payload) for name in requested] == [
            source[name].numpy().tobytes() for name in requested]
    assert reader.metrics["prepared_group_descriptor_builds"] == 3
    reader.close()


def test_raw_mmap_rejects_unknown_verification_mode(tmp_path):
    pytest.importorskip("mlx.core")
    from modelvm.gemma_inference import RawMMapReader
    with pytest.raises(ValueError, match="verify_mode"):
        RawMMapReader(tmp_path, {"chunks": [], "tensors": {}}, verify_mode="sometimes")
