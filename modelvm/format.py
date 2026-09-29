"""Packing and selective reconstruction of PyTorch state_dict tensors."""

from __future__ import annotations

import hashlib
import json
import zlib
from pathlib import Path
from typing import Any, Mapping

import torch

FORMAT_VERSION = 1


def _sha256(data: bytes | bytearray | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    # Viewing as bytes preserves NaN payloads, signed zero, and low precision formats.
    raw = tensor.detach().to(device="cpu").contiguous().view(torch.uint8)
    return raw.numpy().tobytes()


def _dtype_table() -> dict[str, torch.dtype]:
    # Restrict names to actual torch dtype attributes; the manifest never executes code.
    return {
        name: value
        for name, value in vars(torch).items()
        if name.startswith("_") is False and isinstance(value, torch.dtype)
    }


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _safe_dtype(name: str) -> torch.dtype:
    try:
        return _dtype_table()[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported dtype in manifest: {name}") from exc


def pack_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    destination: str | Path,
    *,
    chunk_size_bytes: int = 64 * 1024 * 1024,
    compression_level: int = 6,
) -> Path:
    """Pack tensors into independently zlib-compressed byte chunks.

    Chunk boundaries are byte-oriented and may cross tensor boundaries. The manifest
    records each tensor's slices, so a tensor is reconstructed from only its own chunks.
    The caller's state_dict is used as the source; this offline packer does not mutate it.
    """
    if chunk_size_bytes <= 0:
        raise ValueError("chunk_size_bytes must be positive")
    if not 0 <= compression_level <= 9:
        raise ValueError("compression_level must be between 0 and 9")
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    chunks_dir = root / "chunks"
    chunks_dir.mkdir(exist_ok=True)

    # The pending buffer never exceeds the target chunk size. Tensor byte views are
    # processed one at a time, avoiding an additional model-sized aggregate buffer.
    manifest_tensors: dict[str, dict[str, Any]] = {}
    chunks: list[dict[str, Any]] = []
    pending = bytearray()
    pending_parts: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal pending, pending_parts
        if not pending:
            return
        chunk_id = f"chunk_{len(chunks):06d}"
        raw = bytes(pending)
        encoded = zlib.compress(raw, level=compression_level)
        filename = f"{chunk_id}.mvmc"
        (chunks_dir / filename).write_bytes(encoded)
        chunks.append({
            "id": chunk_id,
            "file": f"chunks/{filename}",
            "compression": "zlib",
            "compressed_size": len(encoded),
            "decompressed_size": len(raw),
            "sha256": _sha256(raw),
            "parts": pending_parts,
        })
        pending = bytearray()
        pending_parts = []

    for name, tensor in state_dict.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise TypeError("state_dict must map string names to torch.Tensor values")
        data = _tensor_bytes(tensor)
        entry: dict[str, Any] = {
            "shape": list(tensor.shape),
            "dtype": _dtype_name(tensor.dtype),
            "numel": tensor.numel(),
            "original_size": len(data),
            "sha256": _sha256(data),
            "slices": [],
        }
        manifest_tensors[name] = entry
        offset = 0
        while offset < len(data):
            if len(pending) == chunk_size_bytes:
                flush()
            take = min(chunk_size_bytes - len(pending), len(data) - offset)
            chunk_offset = len(pending)
            pending.extend(data[offset:offset + take])
            part = {"tensor": name, "tensor_offset": offset,
                    "chunk_offset": chunk_offset, "length": take}
            pending_parts.append(part)
            entry["slices"].append({"chunk_id": f"chunk_{len(chunks):06d}",
                                    "tensor_offset": offset,
                                    "chunk_offset": chunk_offset, "length": take})
            offset += take
        # Empty tensors have no backing bytes but remain reconstructible from metadata.
    flush()

    manifest = {
        "format": "modelvm",
        "format_version": FORMAT_VERSION,
        "compression": "zlib",
        "chunk_size_bytes": chunk_size_bytes,
        "tensors": manifest_tensors,
        "chunks": chunks,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest_path


class PackedModel:
    """Read tensors selectively from a ModelVM packed directory."""

    def __init__(self, path: str | Path):
        self.root = Path(path)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if self.manifest.get("format") != "modelvm" or self.manifest.get("format_version") != FORMAT_VERSION:
            raise ValueError("Unsupported ModelVM manifest")
        self._chunks = {chunk["id"]: chunk for chunk in self.manifest["chunks"]}

    def tensor_names(self) -> list[str]:
        return list(self.manifest["tensors"])

    def load_tensor(self, name: str) -> torch.Tensor:
        try:
            spec = self.manifest["tensors"][name]
        except KeyError as exc:
            raise KeyError(f"Tensor not found: {name}") from exc
        data = bytearray(spec["original_size"])
        loaded: dict[str, bytes] = {}
        for slice_spec in spec["slices"]:
            chunk_id = slice_spec["chunk_id"]
            if chunk_id not in loaded:
                chunk = self._chunks[chunk_id]
                compressed = (self.root / chunk["file"]).read_bytes()
                if len(compressed) != chunk["compressed_size"]:
                    raise ValueError(f"Compressed size mismatch for {chunk_id}")
                raw = zlib.decompress(compressed)
                if len(raw) != chunk["decompressed_size"] or _sha256(raw) != chunk["sha256"]:
                    raise ValueError(f"Chunk integrity failure: {chunk_id}")
                loaded[chunk_id] = raw
            src = loaded[chunk_id]
            start = slice_spec["chunk_offset"]
            tstart = slice_spec["tensor_offset"]
            length = slice_spec["length"]
            data[tstart:tstart + length] = src[start:start + length]
        if _sha256(data) != spec["sha256"]:
            raise ValueError(f"Tensor integrity failure: {name}")
        dtype = _safe_dtype(spec["dtype"])
        expected_size = torch.empty((), dtype=dtype).element_size() * spec["numel"]
        if expected_size != spec["original_size"]:
            raise ValueError(f"Tensor byte size inconsistent with dtype/shape: {name}")
        if spec["numel"] == 0:
            tensor = torch.empty(spec["shape"], dtype=dtype)
        else:
            tensor = torch.frombuffer(data, dtype=torch.uint8).clone().view(dtype)
            tensor = tensor.reshape(spec["shape"])
        if tensor.dtype != dtype or list(tensor.shape) != spec["shape"]:
            raise ValueError(f"Tensor metadata reconstruction failure: {name}")
        return tensor
