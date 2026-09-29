import hashlib
import zlib

import pytest
import torch

from modelvm.format import PackedModel, pack_state_dict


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
