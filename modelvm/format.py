"""Packing and selective reconstruction of PyTorch state_dict tensors."""

from __future__ import annotations

import hashlib
import json
import zlib
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch

FORMAT_VERSION = 1
SUPPORTED_CODECS = {"raw", "zlib", "lz4", "zstd"}


def _sha256(data: bytes | bytearray | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def _compress_bytes(data: bytes, codec: str, level: int) -> bytes:
    if codec == "raw":
        return data
    if codec == "zlib":
        if not 0 <= level <= 9:
            raise ValueError("zlib compression level must be between 0 and 9")
        return zlib.compress(data, level=level)
    if codec == "lz4":
        try:
            import lz4.block
        except ImportError as exc:
            raise RuntimeError("LZ4 codec requested; install modelvm[lz4] or lz4") from exc
        return lz4.block.compress(data, store_size=True)
    if codec == "zstd":
        try:
            import zstandard
        except ImportError as exc:
            raise RuntimeError("Zstandard codec requested; install modelvm[zstd] or zstandard") from exc
        return zstandard.ZstdCompressor(level=level).compress(data)
    raise ValueError(f"Unsupported ModelVM codec: {codec}")


def _decompress_bytes(data: bytes, codec: str, expected_size: int | None = None,
                      *, hash_metrics: dict[str, float] | None = None,
                      trace: list[dict[str, Any]] | None = None) -> bytes:
    if codec not in SUPPORTED_CODECS:
        raise ValueError(f"Unsupported ModelVM codec: {codec}")
    decode_started = time.perf_counter()
    try:
        if codec == "raw":
            raw = data
        elif codec == "zlib":
            raw = zlib.decompress(data)
        elif codec == "lz4":
            import lz4.block
            raw = lz4.block.decompress(data)
        else:
            import zstandard
            raw = zstandard.ZstdDecompressor().decompress(
                data, max_output_size=expected_size or 0)
    except Exception as exc:
        if isinstance(exc, (ImportError, ValueError)):
            raise
        raise ValueError(f"Failed to decompress ModelVM {codec} chunk: {exc}") from exc
    if hash_metrics is not None and codec != "raw":
        hash_metrics["codec_decompression_seconds"] = (
            hash_metrics.get("codec_decompression_seconds", 0.0) +
            time.perf_counter() - decode_started)
    if trace is not None:
        trace.append({"stage": "codec_decode", "start": decode_started,
                      "end": time.perf_counter()})
    if expected_size is not None and len(raw) != expected_size:
        raise ValueError(f"Decompressed size mismatch: expected {expected_size}, got {len(raw)}")
    return raw


def _decode_chunk(data: bytes, chunk: Mapping[str, Any], default_codec: str = "zlib",
                  *, verify_compressed: bool = True,
                  verify_decompressed: bool = True,
                  hash_metrics: dict[str, float] | None = None,
                  trace: list[dict[str, Any]] | None = None) -> bytes:
    expected = chunk.get("compressed_size")
    if expected is not None and len(data) != expected:
        raise ValueError(f"Compressed size mismatch for {chunk.get('id', 'chunk')}")
    digest = chunk.get("compressed_sha256")
    if digest and verify_compressed:
        started = time.perf_counter()
        valid = _sha256(data) == digest
        if hash_metrics is not None:
            hash_metrics["compressed_hash_seconds"] = (
                hash_metrics.get("compressed_hash_seconds", 0.0) + time.perf_counter() - started)
        if not valid:
            raise ValueError(f"Compressed chunk integrity failure: {chunk.get('id', 'chunk')}")
        if trace is not None:
            trace.append({"stage": "compressed_sha256", "chunk": chunk.get("id"),
                          "start": started, "end": time.perf_counter()})
    codec = chunk.get("compression", default_codec)
    raw = _decompress_bytes(data, codec, chunk.get("decompressed_size"),
                            hash_metrics=hash_metrics, trace=trace)
    raw_digest = chunk.get("sha256")
    if raw_digest and verify_decompressed:
        # For RAW chunks compressed and decompressed payloads are identical.
        if codec == "raw" and digest == raw_digest and verify_compressed:
            pass
        else:
            started = time.perf_counter()
            valid = _sha256(raw) == raw_digest
            if hash_metrics is not None:
                hash_metrics["decompressed_hash_seconds"] = (
                    hash_metrics.get("decompressed_hash_seconds", 0.0) + time.perf_counter() - started)
            if not valid:
                raise ValueError(f"Chunk integrity failure: {chunk.get('id', 'chunk')}")
            if trace is not None:
                trace.append({"stage": "decompressed_sha256", "chunk": chunk.get("id"),
                              "start": started, "end": time.perf_counter()})
    return raw


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    # Viewing as bytes preserves NaN payloads, signed zero, and low precision formats.
    raw = tensor.detach().to(device="cpu").contiguous().reshape(-1).view(torch.uint8)
    return raw.numpy().tobytes()


def _tensor_byte_view(tensor: torch.Tensor) -> memoryview:
    """A zero-copy CPU byte view used by streaming packs of large tensors."""
    if tensor.numel() == 0:
        return memoryview(b"")
    raw = tensor.detach().to(device="cpu").contiguous().reshape(-1).view(torch.uint8)
    return memoryview(raw.numpy()).cast("B")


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
    state_dict: Mapping[str, torch.Tensor] | Iterable[tuple[str, torch.Tensor]],
    destination: str | Path,
    *,
    chunk_size_bytes: int = 64 * 1024 * 1024,
    compression_level: int = 6,
    group_by: Mapping[str, str] | None = None,
    codec: str = "zlib",
) -> Path:
    """Pack tensors into independently compressed lossless byte chunks.

    Chunk boundaries are byte-oriented and may cross tensor boundaries by default.
    The manifest records each tensor's slices, so a tensor is reconstructed from
    only its own chunks. When ``group_by`` is provided, pending bytes are flushed
    when the group changes so chunks do not span the supplied execution groups.
    The caller's state_dict is used as the source; this offline packer does not
    mutate it.
    """
    if chunk_size_bytes <= 0:
        raise ValueError("chunk_size_bytes must be positive")
    if codec not in SUPPORTED_CODECS:
        raise ValueError(f"Unsupported ModelVM codec: {codec}")
    if codec == "zlib" and not 0 <= compression_level <= 9:
        raise ValueError("zlib compression_level must be between 0 and 9")
    if codec == "zstd" and not -7 <= compression_level <= 22:
        raise ValueError("zstd compression_level must be between -7 and 22")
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
    pending_group: str | None = None

    def flush() -> None:
        nonlocal pending, pending_parts
        if not pending:
            return
        chunk_id = f"chunk_{len(chunks):06d}"
        raw = bytes(pending)
        encoded = _compress_bytes(raw, codec, compression_level)
        filename = f"{chunk_id}.mvmc"
        (chunks_dir / filename).write_bytes(encoded)
        chunks.append({
            "id": chunk_id,
            "file": f"chunks/{filename}",
            "compression": codec,
            "compressed_size": len(encoded),
            "compressed_sha256": _sha256(encoded),
            "decompressed_size": len(raw),
            "sha256": _sha256(raw),
            "parts": pending_parts,
        })
        pending = bytearray()
        pending_parts = []

    tensor_items = state_dict.items() if isinstance(state_dict, Mapping) else state_dict
    for name, tensor in tensor_items:
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise TypeError("state_dict must map string names to torch.Tensor values")
        current_group = group_by.get(name) if group_by is not None else None
        if pending and group_by is not None and current_group != pending_group:
            flush()
        pending_group = current_group
        data = _tensor_byte_view(tensor)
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
        "compression": codec,
        "chunk_size_bytes": chunk_size_bytes,
        "tensors": manifest_tensors,
        "chunks": chunks,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest_path


def pack_execution_aligned_raw(
    state_dict: Mapping[str, torch.Tensor] | Iterable[tuple[str, torch.Tensor]],
    destination: str | Path,
    *,
    group_by: Mapping[str, str],
    alignment_bytes: int = 4096,
) -> Path:
    """Write an optional RAW layout with one contiguous file per execution group.

    Unlike :func:`pack_state_dict`, this deliberately does not impose a fixed
    chunk size.  Each tensor is written exactly once into its group's region;
    tensor starts are aligned but padding is outside every tensor byte range.
    It is intended for mmap execution, while retaining the normal manifest
    ``chunks``/``slices`` shape so ``PackedModel`` can still validate it.
    """
    if alignment_bytes <= 0 or alignment_bytes & (alignment_bytes - 1):
        raise ValueError("alignment_bytes must be a positive power of two")
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    regions_dir = root / "regions"
    regions_dir.mkdir(exist_ok=True)
    items = state_dict.items() if isinstance(state_dict, Mapping) else state_dict
    # Source order may be arbitrary. Files accumulate each group's tensors in
    # that order, but every group's resulting byte range remains contiguous.
    handles: dict[str, Any] = {}
    offsets: dict[str, int] = {}
    region_names: dict[str, str] = {}
    tensors: dict[str, dict[str, Any]] = {}
    group_tensors: dict[str, list[str]] = {}
    try:
        for name, tensor in items:
            if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
                raise TypeError("state_dict must map string names to torch.Tensor values")
            try:
                group = group_by[name]
            except KeyError as exc:
                raise KeyError(f"No execution group supplied for {name}") from exc
            # Stable, readable filenames; digest prevents group-name collisions.
            region_id = region_names.setdefault(
                group, "region_" + hashlib.sha256(group.encode()).hexdigest()[:16])
            if group not in handles:
                handles[group] = (regions_dir / f"{region_id}.raw").open("wb")
                offsets[group] = 0
                group_tensors[group] = []
            stream = handles[group]
            offset = offsets[group]
            padding = (-offset) % alignment_bytes
            if padding:
                stream.write(b"\0" * padding)
                offset += padding
            data = _tensor_byte_view(tensor)
            stream.write(data)
            offsets[group] = offset + len(data)
            group_tensors[group].append(name)
            tensors[name] = {
                "shape": list(tensor.shape), "dtype": _dtype_name(tensor.dtype),
                "numel": tensor.numel(), "original_size": len(data),
                "sha256": _sha256(data),
                "slices": [{"chunk_id": region_id, "tensor_offset": 0,
                            "chunk_offset": offset, "length": len(data)}],
            }
    finally:
        for stream in handles.values():
            stream.close()

    chunks, regions = [], {}
    for group, region_id in region_names.items():
        path = regions_dir / f"{region_id}.raw"
        raw_size = path.stat().st_size
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        rel = f"regions/{path.name}"
        chunks.append({"id": region_id, "file": rel, "compression": "raw",
                       "compressed_size": raw_size, "compressed_sha256": digest.hexdigest(),
                       "decompressed_size": raw_size, "sha256": digest.hexdigest(),
                       "parts": []})
        logical = sum(int(tensors[name]["original_size"]) for name in group_tensors[group])
        regions[group] = {"id": region_id, "file": rel, "offset": 0,
                          "length": raw_size, "logical_bytes": logical,
                          "padding_bytes": raw_size-logical,
                          "tensors": group_tensors[group]}
    manifest = {"format": "modelvm", "format_version": FORMAT_VERSION,
                "compression": "raw", "chunk_size_bytes": None,
                "layout": "execution_aligned_raw", "tensors": tensors,
                "chunks": chunks,
                "execution_layout": {"alignment_bytes": alignment_bytes,
                                     "regions": regions}}
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest_path


class PackedModel:
    """Read tensors selectively from a ModelVM packed directory."""

    def __init__(self, path: str | Path | None = None, *, manifest: dict[str, Any] | None = None,
                 cold_store: Any | None = None, verify_mode: str = "once"):
        if verify_mode not in {"always", "once", "trusted"}:
            raise ValueError("verify_mode must be always, once, or trusted")
        self.verify_mode = verify_mode
        self._verified_chunks: set[str] = set()
        self._verified_tensors: set[str] = set()
        self.root = Path(path) if path is not None else None
        if manifest is None:
            if self.root is None:
                raise ValueError("path or manifest is required")
            self.manifest = json.loads((self.root / "manifest.json").read_text())
        else:
            self.manifest = manifest
        if cold_store is None and self.root is not None:
            from .storage import FileColdStore
            cold_store = FileColdStore(self.root)
        self.cold_store = cold_store
        if self.manifest.get("format") != "modelvm" or self.manifest.get("format_version") != FORMAT_VERSION:
            raise ValueError("Unsupported ModelVM manifest")
        self._chunks = {chunk["id"]: chunk for chunk in self.manifest["chunks"]}
        self.trace: list[dict[str, Any]] = []
        self.metrics = {"chunk_reads": 0, "compressed_bytes_read": 0,
                        "storage_read_seconds": 0.0, "decompressions": 0,
                        "decompressed_bytes": 0, "decompression_seconds": 0.0,
                        "file_open_seconds": 0.0, "file_read_body_seconds": 0.0,
                        "manifest_lookup_seconds": 0.0,
                        "tensor_reconstruction_seconds": 0.0,
                        "tensor_buffer_allocation_seconds": 0.0,
                        "tensor_slice_copy_seconds": 0.0,
                        "tensor_object_construction_seconds": 0.0,
                        "tensor_copy_bytes": 0, "tensor_objects": 0,
                        "codec_decompression_seconds": 0.0,
                        "compressed_hash_seconds": 0.0,
                        "decompressed_hash_seconds": 0.0,
                        "tensor_hash_seconds": 0.0}
        for chunk in self._chunks.values():
            if chunk.get("compression", self.manifest.get("compression", "zlib")) not in SUPPORTED_CODECS:
                raise ValueError(f"Unsupported ModelVM codec for {chunk['id']}: "
                                 f"{chunk.get('compression')}")

    def tensor_names(self) -> list[str]:
        return list(self.manifest["tensors"])

    def load_tensor(self, name: str) -> torch.Tensor:
        view_specs = self.manifest.get("tensor_views", {})
        if name not in self.manifest["tensors"] and name in view_specs:
            return self._load_tensor_view(name, view_specs[name])
        return self.load_tensors([name])[name]

    def load_tensors(self, names: Iterable[str]) -> dict[str, torch.Tensor]:
        """Load several tensors while reading/decompressing shared chunks once.

        Operation-aligned packing commonly stores adjacent tensors in the same
        compressed chunk. A layer-wise consumer should not decode that chunk
        once per tensor, so this batch API shares decoded chunk buffers within
        one requested group.
        """
        names = list(names)
        lookup_started = time.perf_counter()
        view_specs = self.manifest.get("tensor_views", {})
        if any(name not in self.manifest["tensors"] for name in names):
            return {name: self.load_tensor(name) for name in names}
        loaded: dict[str, bytes] = {}
        output: dict[str, torch.Tensor] = {}
        needed = dict.fromkeys(
            slice_spec["chunk_id"]
            for name in names
            for slice_spec in self.manifest["tensors"][name]["slices"])
        self.metrics["manifest_lookup_seconds"] += time.perf_counter() - lookup_started
        self.trace.append({"stage": "manifest_chunk_lookup", "start": lookup_started,
                           "end": time.perf_counter()})
        for chunk_id in needed:
            chunk = self._chunks[chunk_id]
            assert self.cold_store is not None
            read_started = time.perf_counter()
            read_profile = {}
            if hasattr(self.cold_store, "get_chunk_profiled"):
                compressed, read_profile = self.cold_store.get_chunk_profiled(chunk_id, chunk)
                self.metrics["file_open_seconds"] += read_profile["file_open_seconds"]
                self.metrics["file_read_body_seconds"] += read_profile["file_read_body_seconds"]
            else:
                compressed = self.cold_store.get_chunk(chunk_id, chunk)
            self.metrics["storage_read_seconds"] += time.perf_counter() - read_started
            if "file_open_start" in read_profile:
                self.trace.append({"stage": "file_open", "chunk": chunk_id,
                    "start": read_profile["file_open_start"], "end": read_profile["file_open_end"]})
                self.trace.append({"stage": "file_read", "chunk": chunk_id,
                    "start": read_profile["file_read_start"], "end": read_profile["file_read_end"]})
            self.metrics["chunk_reads"] += 1
            self.metrics["compressed_bytes_read"] += len(compressed)
            decode_started = self.metrics["codec_decompression_seconds"]
            verify_chunk = (self.verify_mode == "always" or
                            (self.verify_mode == "once" and chunk_id not in self._verified_chunks))
            raw = _decode_chunk(compressed, chunk,
                                self.manifest.get("compression", "zlib"),
                                verify_compressed=verify_chunk,
                                verify_decompressed=verify_chunk,
                                hash_metrics=self.metrics, trace=self.trace)
            codec = chunk.get("compression", self.manifest.get("compression", "zlib"))
            if codec != "raw":
                self.metrics["decompression_seconds"] += (
                    self.metrics["codec_decompression_seconds"] - decode_started)
                self.metrics["decompressions"] += 1
            self.metrics["decompressed_bytes"] += len(raw)
            if verify_chunk and self.verify_mode == "once":
                self._verified_chunks.add(chunk_id)
            loaded[chunk_id] = raw
        for name in names:
            try:
                spec = self.manifest["tensors"][name]
            except KeyError as exc:
                raise KeyError(f"Tensor not found: {name}") from exc
            allocation_started = time.perf_counter()
            data = bytearray(spec["original_size"])
            self.metrics["tensor_buffer_allocation_seconds"] += time.perf_counter() - allocation_started
            self.trace.append({"stage": "tensor_buffer_allocation", "tensor": name,
                               "start": allocation_started, "end": time.perf_counter()})
            reconstruction_started = time.perf_counter()
            slice_copy_started = time.perf_counter()
            for slice_spec in spec["slices"]:
                chunk_id = slice_spec["chunk_id"]
                src = loaded[chunk_id]
                start = slice_spec["chunk_offset"]
                tstart = slice_spec["tensor_offset"]
                length = slice_spec["length"]
                data[tstart:tstart + length] = src[start:start + length]
            self.metrics["tensor_slice_copy_seconds"] += time.perf_counter() - slice_copy_started
            self.trace.append({"stage": "tensor_slice_reconstruction", "tensor": name,
                               "start": slice_copy_started, "end": time.perf_counter()})
            self.metrics["tensor_reconstruction_seconds"] += time.perf_counter() - reconstruction_started
            verify_tensor = (self.verify_mode == "always" or
                             (self.verify_mode == "once" and name not in self._verified_tensors))
            if verify_tensor:
                hash_started = time.perf_counter()
                if _sha256(data) != spec["sha256"]:
                    raise ValueError(f"Tensor integrity failure: {name}")
                self.metrics["tensor_hash_seconds"] += time.perf_counter() - hash_started
                self.trace.append({"stage": "tensor_sha256", "tensor": name,
                                   "start": hash_started, "end": time.perf_counter()})
                if self.verify_mode == "once":
                    self._verified_tensors.add(name)
            dtype = _safe_dtype(spec["dtype"])
            expected_size = torch.empty((), dtype=dtype).element_size() * spec["numel"]
            if expected_size != spec["original_size"]:
                raise ValueError(f"Tensor byte size inconsistent with dtype/shape: {name}")
            if spec["numel"] == 0:
                object_started = time.perf_counter()
                tensor = torch.empty(spec["shape"], dtype=dtype)
            else:
                object_started = time.perf_counter()
                tensor = torch.frombuffer(data, dtype=torch.uint8).clone().view(dtype)
                tensor = tensor.reshape(spec["shape"])
            self.metrics["tensor_object_construction_seconds"] += time.perf_counter() - object_started
            self.trace.append({"stage": "tensor_object_construction", "tensor": name,
                               "start": object_started, "end": time.perf_counter()})
            self.metrics["tensor_copy_bytes"] += int(spec["original_size"]) * 2
            self.metrics["tensor_objects"] += 1
            if tensor.dtype != dtype or list(tensor.shape) != spec["shape"]:
                raise ValueError(f"Tensor metadata reconstruction failure: {name}")
            output[name] = tensor
        return output

    def _load_tensor_view(self, name: str, view: Mapping[str, Any]) -> torch.Tensor:
        """Reassemble lossless tensor views split along a declared logical axis."""
        shape = view["shape"]
        dtype = _safe_dtype(view["dtype"])
        axis = int(view["axis"])
        if not shape or axis < 0 or axis >= len(shape):
            raise ValueError(f"Invalid tensor view metadata: {name}")
        result = torch.empty(shape, dtype=dtype)
        coverage = [False] * shape[axis]
        for piece in view["pieces"]:
            start, end = int(piece["start"]), int(piece["end"])
            if start < 0 or end <= start or end > shape[axis] or any(coverage[start:end]):
                raise ValueError(f"Overlapping or out-of-bounds tensor view piece: {name}")
            value = self.load_tensor(piece["tensor"])
            expected = list(shape)
            expected[axis] = end - start
            if value.dtype != dtype or list(value.shape) != expected:
                raise ValueError(f"Tensor view piece metadata mismatch: {piece['tensor']}")
            index = [slice(None)] * len(shape)
            index[axis] = slice(start, end)
            result[tuple(index)] = value
            coverage[start:end] = [True] * (end - start)
        if not all(coverage):
            raise ValueError(f"Tensor view does not cover original tensor: {name}")
        expected_hash = view.get("sha256")
        verify_tensor = (self.verify_mode == "always" or
                         (self.verify_mode == "once" and name not in self._verified_tensors))
        if expected_hash and verify_tensor:
            hash_started = time.perf_counter()
            if _sha256(_tensor_byte_view(result)) != expected_hash:
                raise ValueError(f"Tensor integrity failure: {name}")
            self.metrics["tensor_hash_seconds"] += time.perf_counter() - hash_started
            if self.verify_mode == "once":
                self._verified_tensors.add(name)
        return result
