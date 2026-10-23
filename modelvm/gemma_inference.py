"""Memory-bounded text-only Gemma 4 E2B correctness and streaming benchmark.

This intentionally constructs the official MLX-LM Gemma 4 model skeleton but
loads its language-model weights one layer at a time. The reference path reads
the original safetensors; the ModelVM path reads only packed LZ4 chunks.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import mmap
import json
import resource
import statistics
import time
from collections import OrderedDict
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from .format import PackedModel, _tensor_byte_view


class _MappedTensor:
    def __init__(self, payload, shape, dtype):
        self.payload, self.shape, self.dtype = payload, tuple(shape), dtype


class RawMMapReader:
    """Read-only, bounded mmap access to RAW ModelVM chunk files."""
    def __init__(self, root: Path, manifest: dict, max_open_mappings: int = 128,
                 verify_mode: str = "once", staging_slots: int = 0):
        import numpy as np
        self.np = np
        self.root = root
        self.chunks = {item["id"]: item for item in manifest["chunks"]}
        self.tensors = manifest["tensors"]
        self.execution_layout = manifest.get("execution_layout")
        self.limit = max_open_mappings
        if verify_mode not in {"always", "once", "trusted"}:
            raise ValueError("verify_mode must be always, once, or trusted")
        self.verify_mode = verify_mode
        if staging_slots < 0 or staging_slots > 3:
            raise ValueError("staging_slots must be between 0 and 3")
        self.staging_slots = staging_slots
        self.staging_buffers: list[bytearray] = [bytearray() for _ in range(staging_slots)]
        self.staging_slot_cursor = 0
        self.maps: OrderedDict[str, mmap.mmap] = OrderedDict()
        self.verified_chunks: set[str] = set()
        self.verified_tensors: set[str] = set()
        self.metrics = {"mapped_chunk_opens": 0, "mapped_chunk_cache_hits": 0,
                        "mapped_bytes_requested": 0, "tensor_copy_bytes": 0,
                        "mmap_chunk_hash_seconds": 0.0,
                        "mmap_tensor_hash_seconds": 0.0,
                        "tensor_reconstruction_seconds": 0.0,
                        "peak_virtual_mapped_bytes": 0,
                        "staging_buffer_allocations": 0,
                        "staging_buffer_capacity_bytes": 0,
                        "staging_buffer_bytes_written": 0,
                        "prepared_group_descriptor_hits": 0,
                        "prepared_group_descriptor_builds": 0,
                        "direct_region_tensor_views": 0}
        self.virtual_mapped_bytes = 0
        self.trace: list[dict] = []
        self.prepared_groups: dict[tuple[str, tuple[str, ...]], tuple[tuple[str, dict, dict], ...]] = {}

    def _should_verify(self, verified: set[str], key: str) -> bool:
        """Honor documented integrity modes for immutable local packs."""
        return self.verify_mode == "always" or (
            self.verify_mode == "once" and key not in verified)

    def _mapping(self, chunk_id: str):
        if chunk_id in self.maps:
            self.metrics["mapped_chunk_cache_hits"] += 1
            self.maps.move_to_end(chunk_id)
            return self.maps[chunk_id]
        entry = self.chunks[chunk_id]
        if entry.get("compression", "raw") != "raw":
            raise ValueError(f"mmap RAW reader cannot open {entry.get('compression')} chunk {chunk_id}")
        path = self.root / entry["file"]
        open_started = time.perf_counter()
        with path.open("rb") as stream:
            view = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        open_ended = time.perf_counter()
        self.trace.append({"stage": "mmap_open", "chunk": chunk_id,
                           "start": open_started, "end": open_ended})
        if len(view) != int(entry["compressed_size"]):
            view.close()
            raise ValueError(f"RAW mmap chunk length mismatch: {chunk_id}")
        if self._should_verify(self.verified_chunks, chunk_id):
            started = time.perf_counter()
            digest = hashlib.sha256(memoryview(view)).hexdigest()
            self.metrics["mmap_chunk_hash_seconds"] += time.perf_counter()-started
            if digest != entry["compressed_sha256"]:
                view.close()
                raise ValueError(f"RAW mmap chunk integrity failure: {chunk_id}")
            if self.verify_mode == "once":
                self.verified_chunks.add(chunk_id)
            self.trace.append({"stage": "mmap_chunk_sha256", "chunk": chunk_id,
                               "start": started, "end": time.perf_counter()})
        self.maps[chunk_id] = view
        self.metrics["mapped_chunk_opens"] += 1
        self.virtual_mapped_bytes += len(view)
        self.metrics["peak_virtual_mapped_bytes"] = max(
            self.metrics["peak_virtual_mapped_bytes"], self.virtual_mapped_bytes)
        while len(self.maps) > self.limit:
            old_id, old = self.maps.popitem(last=False)
            old_size = len(old)
            try:
                old.close()
                self.virtual_mapped_bytes -= old_size
            except BufferError:
                self.maps[old_id] = old
                break
        return view

    def load_tensors(self, names: list[str]) -> dict[str, _MappedTensor]:
        output = {}
        split_sizes = [int(self.tensors[name]["original_size"])
                       for name in names if len(self.tensors[name]["slices"]) > 1]
        staging = None
        staging_offset = 0
        if split_sizes and self.staging_slots:
            slot = self.staging_slot_cursor % self.staging_slots
            self.staging_slot_cursor += 1
            staging = self.staging_buffers[slot]
            required = sum(split_sizes)
            if len(staging) < required:
                staging.extend(b"\0" * (required-len(staging)))
                self.metrics["staging_buffer_allocations"] += 1
                self.metrics["staging_buffer_capacity_bytes"] = sum(
                    len(item) for item in self.staging_buffers)
        for name in names:
            spec = self.tensors[name]
            started = time.perf_counter()
            slices = spec["slices"]
            payload = None
            if len(slices) == 1:
                part = slices[0]
                mapped = self._mapping(part["chunk_id"])
                payload = memoryview(mapped)[int(part["chunk_offset"]):
                    int(part["chunk_offset"])+int(part["length"])]
            else:
                if staging is None:
                    buffer = bytearray(int(spec["original_size"]))
                    buffer_start = 0
                else:
                    buffer = staging
                    buffer_start = staging_offset
                    staging_offset += int(spec["original_size"])
                for part in slices:
                    mapped = self._mapping(part["chunk_id"])
                    start, end = int(part["chunk_offset"]), int(part["chunk_offset"])+int(part["length"])
                    tstart = int(part["tensor_offset"])
                    buffer[buffer_start+tstart:buffer_start+tstart+end-start] = mapped[start:end]
                payload = memoryview(buffer)[buffer_start:buffer_start+int(spec["original_size"])]
                self.metrics["tensor_copy_bytes"] += int(spec["original_size"])
                self.metrics["staging_buffer_bytes_written"] += int(spec["original_size"])
            self.metrics["tensor_reconstruction_seconds"] += time.perf_counter()-started
            self.trace.append({"stage": "mmap_tensor_view_or_reconstruct", "tensor": name,
                               "start": started, "end": time.perf_counter(),
                               "copied_bytes": int(spec["original_size"]) if len(slices)>1 else 0})
            self.metrics["mapped_bytes_requested"] += int(spec["original_size"])
            if self._should_verify(self.verified_tensors, name):
                hash_started = time.perf_counter()
                digest = hashlib.sha256(payload).hexdigest()
                self.metrics["mmap_tensor_hash_seconds"] += time.perf_counter()-hash_started
                if digest != spec["sha256"]:
                    raise ValueError(f"RAW mmap tensor integrity failure: {name}")
                if self.verify_mode == "once":
                    self.verified_tensors.add(name)
                self.trace.append({"stage": "mmap_tensor_sha256", "tensor": name,
                                   "start": hash_started, "end": time.perf_counter()})
            output[name] = _MappedTensor(payload, spec["shape"], spec["dtype"])
        return output

    def load_execution_group(self, group_id: str, names: list[str]) -> dict[str, _MappedTensor]:
        """Load fixed descriptors for an execution-aligned RAW group.

        Canonical chunked packs keep the established general path.  In the
        optional layout every requested tensor is a single in-region range, so
        this avoids per-token manifest/slice discovery and CPU assembly.
        """
        if not self.execution_layout:
            return self.load_tensors(names)
        descriptor_key = (group_id, tuple(names))
        descriptors = self.prepared_groups.get(descriptor_key)
        if descriptors is None:
            region = self.execution_layout.get("regions", {}).get(group_id)
            if region is None or not set(names).issubset(set(region.get("tensors", ()))):
                # Group ordering is part of the runtime contract; retain a safe
                # fallback for manifests made by other compatible producers.
                return self.load_tensors(names)
            # Some shared-KV tensors are intentionally skipped by later Gemma
            # layers. Their region remains an immutable physical superset; the
            # active names still receive fixed descriptors with no search.
            descriptors = tuple((name, self.tensors[name], self.tensors[name]["slices"][0])
                                for name in names)
            if any(len(spec["slices"]) != 1 for _, spec, _ in descriptors):
                return self.load_tensors(names)
            self.prepared_groups[descriptor_key] = descriptors
            self.metrics["prepared_group_descriptor_builds"] += 1
        else:
            self.metrics["prepared_group_descriptor_hits"] += 1
        output = {}
        for name, spec, part in descriptors:
            started = time.perf_counter()
            mapped = self._mapping(part["chunk_id"])
            start = int(part["chunk_offset"])
            payload = memoryview(mapped)[start:start + int(part["length"])]
            self.metrics["mapped_bytes_requested"] += int(spec["original_size"])
            self.metrics["direct_region_tensor_views"] += 1
            self.metrics["tensor_reconstruction_seconds"] += time.perf_counter()-started
            self.trace.append({"stage": "mmap_execution_region_fixed_view", "tensor": name,
                               "group": group_id, "start": started, "end": time.perf_counter(),
                               "copied_bytes": 0})
            if self._should_verify(self.verified_tensors, name):
                hash_started = time.perf_counter()
                if hashlib.sha256(payload).hexdigest() != spec["sha256"]:
                    raise ValueError(f"RAW execution-region tensor integrity failure: {name}")
                self.metrics["mmap_tensor_hash_seconds"] += time.perf_counter()-hash_started
                if self.verify_mode == "once":
                    self.verified_tensors.add(name)
            output[name] = _MappedTensor(payload, spec["shape"], spec["dtype"])
        return output

    def close(self):
        for view in self.maps.values():
            try:
                size = len(view)
                view.close()
                self.virtual_mapped_bytes -= size
            except BufferError:
                pass
        self.maps.clear()


def _rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; other supported test hosts report KiB.
    return int(value if value > 10**8 else value * 1024)


def _model(checkpoint: Path):
    from mlx_lm.models import gemma4
    from mlx_lm.utils import load_config

    args = gemma4.ModelArgs.from_dict(load_config(checkpoint))
    model = gemma4.Model(args)
    return model


def _convert(torch_tensor: torch.Tensor):
    # DLPack conversion preserves BF16 payload bits on this MLX build.
    arr = mx.array(torch_tensor)
    mx.eval(arr)
    return arr


def _convert_profiled(torch_tensor: torch.Tensor):
    """Convert a CPU tensor to MLX while separating creation from readiness."""
    started = time.perf_counter()
    arr = mx.array(torch_tensor)
    created = time.perf_counter()
    mx.eval(arr)
    ready = time.perf_counter()
    return arr, {"mlx_array_creation_seconds": created-started,
                 "mlx_array_eval_seconds": ready-created}


def _dummy():
    # Replace unused initialized parameters so the skeleton's lazy random
    # initializers do not retain model-sized computation graphs.
    return mx.zeros((0,), dtype=mx.bfloat16)


class WeightSource:
    def __init__(self, checkpoint: Path, packed_path: Path | None,
                 ple_cache_capacity: int = 64 * 1024 * 1024,
                 verify_mode: str = "once"):
        self.checkpoint = checkpoint
        self.packed = PackedModel(packed_path, verify_mode=verify_mode) if packed_path else None
        self.mmap_store: RawMMapReader | None = None
        self.source = safe_open(str(checkpoint / "model.safetensors"),
                                framework="pt", device="cpu")
        self.source.__enter__()
        self.names = set(self.source.keys())
        from .gemma_pack import _execution_group
        self.operation_groups_by_layer: dict[int, dict[str, list[str]]] = {}
        for name in sorted(self.names):
            prefix = "model.language_model.layers."
            if not name.startswith(prefix):
                continue
            layer = int(name[len(prefix):].split(".", 1)[0])
            if layer >= 15 and any(part in name for part in
                                   ("self_attn.k_proj", "self_attn.v_proj",
                                    "self_attn.k_norm")):
                continue
            group = _execution_group(name)
            self.operation_groups_by_layer.setdefault(layer, {}).setdefault(group, []).append(name)
        self.ple_name = "model.language_model.embed_tokens_per_layer.weight"
        self.ple_views = (self.packed.manifest.get("tensor_views", {}).get(self.ple_name, {})
                          if self.packed else {})
        self.ple_cache: OrderedDict[int, torch.Tensor] = OrderedDict()
        self.ple_cache_capacity = ple_cache_capacity
        self.ple_cache_bytes = 0
        self.ple_hits = self.ple_misses = self.ple_evictions = 0
        self.ple_logical_bytes = 0

    def torch_tensor(self, name: str) -> torch.Tensor:
        if self.packed is None:
            return self.source.get_tensor(name)
        return self.packed.load_tensor(name)

    def ple_rows(self, ids: list[int]) -> torch.Tensor:
        view = self.source.get_slice(self.ple_name)
        if self.packed is None:
            # Source reference uses the safetensors row reader, without loading
            # the 4.7 GB PLE table into memory.
            return torch.stack([view[token, :] for token in ids]).unsqueeze(0)
        pieces = self.ple_views["pieces"]
        ends = [int(piece["end"]) for piece in pieces]
        import bisect
        rows = []
        for token in ids:
            index = bisect.bisect_right(ends, token)
            piece = pieces[index]
            start = int(piece["start"])
            if index not in self.ple_cache:
                self.ple_misses += 1
                tensor = self.packed.load_tensor(piece["tensor"])
                size = tensor.numel() * tensor.element_size()
                while self.ple_cache and self.ple_cache_bytes + size > self.ple_cache_capacity:
                    _, old = self.ple_cache.popitem(last=False)
                    self.ple_cache_bytes -= old.numel() * old.element_size()
                    self.ple_evictions += 1
                if size <= self.ple_cache_capacity:
                    self.ple_cache[index] = tensor
                    self.ple_cache_bytes += size
            else:
                self.ple_hits += 1
                self.ple_cache.move_to_end(index)
            tensor = self.ple_cache.get(index)
            if tensor is None:
                # Oversized one-off band: serve it without retaining it.
                tensor = self.packed.load_tensor(piece["tensor"])
            self.ple_logical_bytes += tensor.shape[-1] * tensor.element_size()
            rows.append(tensor[token - start])
        return torch.stack(rows).unsqueeze(0)

    def close(self):
        self.source.__exit__(None, None, None)


class LayerCache:
    """Byte-bounded LRU of decoded MLX layer parameters."""
    def __init__(self, capacity: int, pinned_layers: list[int] | None = None):
        self.capacity = capacity
        self.pinned_layers = set(pinned_layers or [])
        self.items: OrderedDict[int, tuple[list[tuple[str, mx.array]], int]] = OrderedDict()
        self.bytes = 0
        self.hits = self.misses = self.evictions = 0

    def get(self, key: int):
        item = self.items.get(key)
        if item is None:
            self.misses += 1
            return None
        self.items.move_to_end(key)
        self.hits += 1
        return item[0]

    def put(self, key: int, weights: list[tuple[str, mx.array]], size: int):
        if size > self.capacity:
            return
        previous = self.items.pop(key, None)
        if previous:
            self.bytes -= previous[1]
        while self.items and self.bytes + size > self.capacity:
            victim = next((candidate for candidate in self.items
                           if candidate not in self.pinned_layers), None)
            if victim is None:
                return
            _, old_size = self.items.pop(victim)
            self.bytes -= old_size
            self.evictions += 1
        if self.bytes + size <= self.capacity:
            self.items[key] = (weights, size)
            self.bytes += size


class OperationGroupCache:
    """Experimental stable cache for selected per-layer execution groups."""
    def __init__(self, capacity: int, pinned_groups: list[str]):
        self.capacity = capacity
        self.pinned_groups = set(pinned_groups)
        self.items: dict[str, tuple[list[tuple[str, mx.array]], int]] = {}
        self.bytes = self.hits = self.misses = 0

    def get(self, key: str):
        item = self.items.get(key)
        if item is None:
            self.misses += 1
            return None
        self.hits += 1
        return item[0]

    def contains(self, key: str) -> bool:
        return key in self.items

    def put(self, key: str, weights: list[tuple[str, mx.array]], size: int):
        if (key in self.pinned_groups and key not in self.items and
                size <= self.capacity and self.bytes + size <= self.capacity):
            self.items[key] = (weights, size)
            self.bytes += size


def _parameter_entries(model, layer_idx: int):
    # Clearing a streamed layer used to tree-flatten the entire model once per
    # layer per token. Cache only immutable names (never parameter arrays) so
    # clearing avoids repeated full-model traversal without retaining weights.
    names_by_layer = getattr(model, "_modelvm_parameter_names_by_layer", None)
    if not getattr(model, "_modelvm_prepared_descriptors", True):
        prefix = f"language_model.model.layers.{layer_idx}."
        return [(key, value) for key, value in tree_flatten(model.parameters())
                if key.startswith(prefix)]
    if names_by_layer is None:
        names_by_layer = {}
        for key, _ in tree_flatten(model.parameters()):
            prefix = "language_model.model.layers."
            if key.startswith(prefix):
                suffix = key[len(prefix):]
                index_text, _, _rest = suffix.partition(".")
                if index_text.isdigit():
                    names_by_layer.setdefault(int(index_text), []).append(key)
        for names in names_by_layer.values():
            names.sort()
        model._modelvm_parameter_names_by_layer = names_by_layer
    return [(key, None) for key in names_by_layer.get(layer_idx, ())]


def _load_global(model, weights: WeightSource):
    # This 4.7 GB table is indexed by token. The streamed path passes only the
    # selected rows to the model, so do not evaluate the skeleton's initializer.
    model.load_weights([("language_model.model.embed_tokens_per_layer.weight",
                         _dummy())], strict=False)
    names = [name for name in sorted(weights.names)
             if name.startswith("model.language_model.")
             and ".layers." not in name
             and name != weights.ple_name]
    converted = []
    source_bytes = 0
    for name in names:
        tensor = weights.torch_tensor(name)
        source_bytes += tensor.numel() * tensor.element_size()
        converted.append((name, _convert(tensor)))
        del tensor
    model.load_weights(model.sanitize(dict(converted)).items(), strict=False)
    return source_bytes


def _layer_weights(model, weights: WeightSource, idx: int):
    prefix = f"model.language_model.layers.{idx}."
    names = [name for name in sorted(weights.names) if name.startswith(prefix)
             and not (idx >= 15 and any(part in name for part in
                                        ("self_attn.k_proj", "self_attn.v_proj",
                                         "self_attn.k_norm")))]
    if weights.packed is not None:
        tensors = weights.packed.load_tensors(names)
    else:
        tensors = {name: weights.source.get_tensor(name) for name in names}
    array_seconds = 0.0
    source = []
    for name in names:
        started = time.perf_counter()
        array = _convert(tensors[name])
        array_seconds += time.perf_counter() - started
        source.append((name, array))
    sanitized = list(model.sanitize(dict(source)).items())
    return sanitized, sum(int(arr.nbytes) for _, arr in sanitized), array_seconds


def _layer_operation_weights(model, weights: WeightSource, idx: int,
                             cache: OperationGroupCache,
                             prefetched: dict | None = None):
    """Load/cache selected groups defined from the original Gemma tensor names."""
    groups = weights.operation_groups_by_layer.get(idx, {})
    all_weights: list[tuple[str, mx.array]] = []
    profile = []
    cache_lookup_seconds = 0.0
    for group_id, group_names in groups.items():
        lookup_started = time.perf_counter()
        cached = cache.get(group_id)
        cache_lookup_seconds += time.perf_counter() - lookup_started
        if cached is not None:
            all_weights.extend(cached)
            profile.append({"group": group_id, "warm_hit": True,
                            "parameter_bytes": sum(int(arr.nbytes) for _, arr in cached),
                            "cache_lookup_seconds": cache_lookup_seconds,
                            "timeline": [{"stage": "warm_cache_lookup", "start": lookup_started,
                                          "end": time.perf_counter()}]})
            cache_lookup_seconds = 0.0
            continue
        prefetched_item = (prefetched or {}).get(group_id)
        before = dict(weights.packed.metrics) if weights.packed and prefetched_item is None else {}
        trace_start = len(weights.packed.trace) if weights.packed and prefetched_item is None else 0
        mmap_before = dict(weights.mmap_store.metrics) if weights.mmap_store and prefetched_item is None else {}
        mmap_trace_start = len(weights.mmap_store.trace) if weights.mmap_store and prefetched_item is None else 0
        started = time.perf_counter()
        if prefetched_item is not None:
            tensors, prefetched_metrics = prefetched_item
        else:
            if weights.mmap_store is not None:
                tensors = weights.mmap_store.load_execution_group(group_id, group_names)
            else:
                tensors = (weights.packed.load_tensors(group_names) if weights.packed else
                           {name: weights.source.get_tensor(name) for name in group_names})
            prefetched_metrics = None
        tensor_load_end = time.perf_counter()
        tensor_load_wall = tensor_load_end - started
        array_started = time.perf_counter()
        converted = []
        array_creation_seconds = array_eval_seconds = 0.0
        for name in group_names:
            value = tensors[name]
            if isinstance(value, _MappedTensor):
                dtype_map = {"bfloat16": mx.bfloat16, "float16": mx.float16,
                    "float32": mx.float32, "int64": mx.int64, "int32": mx.int32,
                    "int16": mx.int16, "int8": mx.int8, "uint8": mx.uint8,
                    "bool": mx.bool_}
                if value.dtype not in dtype_map:
                    raise ValueError(f"Unsupported MLX mmap dtype: {value.dtype}")
                started = time.perf_counter()
                byte_array = weights.mmap_store.np.frombuffer(
                    value.payload, dtype=weights.mmap_store.np.uint8)
                arr = mx.array(byte_array)
                arr = mx.view(arr, dtype_map[value.dtype]).reshape(value.shape)
                created = time.perf_counter()
                mx.eval(arr)
                ready = time.perf_counter()
                conversion = {"mlx_array_creation_seconds": created-started,
                              "mlx_array_eval_seconds": ready-created}
            else:
                arr, conversion = _convert_profiled(value)
            converted.append((name, arr))
            array_creation_seconds += conversion["mlx_array_creation_seconds"]
            array_eval_seconds += conversion["mlx_array_eval_seconds"]
        # Do not keep Python views into a reusable mmap staging arena alive
        # across groups; mx.eval above establishes the MLX-owned array first.
        if "byte_array" in locals():
            del byte_array
        if "arr" in locals():
            del arr
        if "value" in locals():
            del value
        array_seconds = time.perf_counter() - array_started
        sanitize_started = time.perf_counter()
        sanitized = list(model.sanitize(dict(converted)).items())
        sanitize_seconds = time.perf_counter() - sanitize_started
        size = sum(int(arr.nbytes) for _, arr in sanitized)
        cache_insert_started = time.perf_counter()
        cache.put(group_id, sanitized, size)
        cache_insert_seconds = time.perf_counter() - cache_insert_started
        after = weights.packed.metrics if weights.packed and prefetched_item is None else {}
        stage_metrics = prefetched_metrics if prefetched_metrics is not None else {
            key: after.get(key, 0) - before.get(key, 0) for key in after}
        if weights.mmap_store and prefetched_item is None:
            mmap_after = weights.mmap_store.metrics
            stage_metrics.update({f"mmap_{key}": mmap_after.get(key, 0)-mmap_before.get(key, 0)
                                  for key in mmap_after})
            # Keep the per-group report schema backend-neutral while preserving
            # mmap-specific counters under their original prefixed names too.
            stage_metrics["tensor_reconstruction_seconds"] = stage_metrics.get(
                "mmap_tensor_reconstruction_seconds", 0.0)
            stage_metrics["tensor_copy_bytes"] = stage_metrics.get("mmap_tensor_copy_bytes", 0)
            detailed_trace = [dict(event, group=group_id)
                              for event in weights.mmap_store.trace[mmap_trace_start:]]
            trace_seconds = sum(max(0.0, float(e["end"])-float(e["start"]))
                                for e in detailed_trace)
            load_internal_residual = max(0.0, tensor_load_wall-trace_seconds)
        else:
            detailed_trace = ([dict(event, group=group_id) for event in weights.packed.trace[trace_start:]]
                              if weights.packed and prefetched_item is None else [])
            component_seconds = sum(float(stage_metrics.get(key, 0)) for key in (
                "storage_read_seconds", "decompression_seconds", "compressed_hash_seconds",
                "decompressed_hash_seconds", "tensor_hash_seconds",
                "tensor_reconstruction_seconds", "tensor_buffer_allocation_seconds",
                "tensor_object_construction_seconds", "manifest_lookup_seconds"))
            load_internal_residual = max(0.0, tensor_load_wall-component_seconds)
        profile.append({"group": group_id, "warm_hit": False,
                        "parameter_bytes": size,
                        "prefetched": prefetched_item is not None,
                        "cache_lookup_seconds": cache_lookup_seconds,
                        "tensor_load_wall_seconds": tensor_load_wall,
                        "manifest_lookup_seconds": stage_metrics.get("manifest_lookup_seconds", 0),
                        "file_open_seconds": stage_metrics.get("file_open_seconds", 0),
                        "file_read_body_seconds": stage_metrics.get("file_read_body_seconds", 0),
                        "tensor_buffer_allocation_seconds": stage_metrics.get("tensor_buffer_allocation_seconds", 0),
                        "tensor_slice_copy_seconds": stage_metrics.get("tensor_slice_copy_seconds", 0),
                        "tensor_object_construction_seconds": stage_metrics.get("tensor_object_construction_seconds", 0),
                        "tensor_copy_bytes": stage_metrics.get("tensor_copy_bytes", 0),
                        "packed_load_internal_residual_seconds": load_internal_residual,
                        "mmap_bytes_requested": stage_metrics.get("mmap_mapped_bytes_requested", 0),
                        "mmap_copy_bytes": stage_metrics.get("mmap_tensor_copy_bytes", 0),
                        "mlx_array_creation_seconds": array_creation_seconds,
                        "mlx_array_eval_seconds": array_eval_seconds,
                        "sanitize_seconds": sanitize_seconds,
                        "cache_insert_seconds": cache_insert_seconds,
                        "file_read_seconds": stage_metrics.get("storage_read_seconds", 0),
                        "codec_decode_seconds": stage_metrics.get("decompression_seconds", 0),
                        "compressed_hash_seconds": stage_metrics.get("compressed_hash_seconds", 0),
                        "decompressed_hash_seconds": stage_metrics.get("decompressed_hash_seconds", 0),
                        "tensor_hash_seconds": stage_metrics.get("tensor_hash_seconds", 0),
                        "reconstruction_seconds": stage_metrics.get("tensor_reconstruction_seconds", 0),
                        "array_construction_seconds": array_seconds,
                        "prepare_wall_seconds": time.perf_counter() - started,
                        "timeline": [
                            {"stage": "cache_lookup", "start": lookup_started, "end": started},
                            {"stage": "cold_read_decode_reconstruct", "start": started,
                             "end": tensor_load_end},
                            {"stage": "mlx_array_create_and_eval", "start": array_started,
                             "end": array_started + array_seconds},
                            {"stage": "sanitize", "start": sanitize_started,
                             "end": sanitize_started + sanitize_seconds},
                            {"stage": "warm_cache_insert", "start": cache_insert_started,
                             "end": cache_insert_started + cache_insert_seconds},
                            *detailed_trace]})
        cache_lookup_seconds = 0.0
        all_weights.extend(sanitized)
        del tensors, converted
    return all_weights, sum(int(arr.nbytes) for _, arr in all_weights), profile


def _prefetch_operation_layer(weights: WeightSource, idx: int,
                              cache: OperationGroupCache, event: dict):
    """Read/decode/reconstruct cold groups off-thread; MLX conversion stays on caller."""
    event["start_seconds"] = time.perf_counter()
    prefetched = {}
    for group_id, group_names in weights.operation_groups_by_layer.get(idx, {}).items():
        if cache.contains(group_id):
            continue
        group_start = time.perf_counter()
        before = dict(weights.packed.metrics) if weights.packed else {}
        tensors = (weights.packed.load_tensors(group_names) if weights.packed else
                   {name: weights.source.get_tensor(name) for name in group_names})
        after = weights.packed.metrics if weights.packed else {}
        delta = ({key: after.get(key, 0) - before.get(key, 0) for key in after}
                 if weights.packed else {})
        prefetched[group_id] = (tensors, delta)
        event.setdefault("groups", []).append({"group": group_id,
            "start_seconds": group_start, "end_seconds": time.perf_counter(),
            "parameter_bytes": sum(int(t.numel()) * int(t.element_size())
                                    for t in tensors.values()),
            "file_read_seconds": delta.get("storage_read_seconds", 0),
            "decompression_seconds": delta.get("decompression_seconds", 0),
            "reconstruction_seconds": delta.get("tensor_reconstruction_seconds", 0)})
    event["end_seconds"] = time.perf_counter()
    return prefetched


def _clear_layer(model, idx: int, profile: dict | None = None):
    total_started = time.perf_counter()
    entries_started = time.perf_counter()
    entries = _parameter_entries(model, idx)
    entries_ended = time.perf_counter()
    dummy_started = time.perf_counter()
    if getattr(model, "_modelvm_reuse_clear_slots", False):
        dummy = getattr(model, "_modelvm_dummy_parameter", None)
        if dummy is None:
            dummy = _dummy()
            model._modelvm_dummy_parameter = dummy
        values = [(name, dummy) for name, _ in entries]
    else:
        values = [(name, _dummy()) for name, _ in entries]
    dummy_ended = time.perf_counter()
    update_started = time.perf_counter()
    if values:
        model.load_weights(values, strict=False)
    update_ended = time.perf_counter()
    if profile is not None:
        profile.update({"parameter_tree_traversal_seconds": entries_ended-entries_started,
            "dummy_slot_creation_seconds": dummy_ended-dummy_started,
            "module_clear_update_seconds": update_ended-update_started,
            "clear_layer_seconds": time.perf_counter()-total_started,
            "parameters_cleared": len(values),
            "clear_timeline": [
                {"stage": "parameter_tree_traversal", "start": entries_started,
                 "end": entries_ended},
                {"stage": "clear_slot_creation", "start": dummy_started,
                 "end": dummy_ended},
                {"stage": "module_clear_update", "start": update_started,
                 "end": update_ended}]})


def _array_leaves(value):
    if isinstance(value, mx.array):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _array_leaves(item)


def _forward(model, weights: WeightSource, ids: list[int], cache_capacity: int,
             pinned_groups: list[str] | None = None,
             prefetch_distance: int = 0):
    forward_started = time.perf_counter()
    sync_points = []
    tm = model.language_model
    input_ids = mx.array([ids], dtype=mx.int32)
    output_embedding = tm.model.embed_tokens(input_ids)
    hidden = output_embedding * tm.model.embed_scale
    ple_metrics_before = dict(weights.packed.metrics) if weights.packed else {}
    ple_logical_before = weights.ple_logical_bytes
    ple_torch = weights.ple_rows(ids)
    ple_metrics_after = weights.packed.metrics if weights.packed else {}
    ple_metrics_delta = ({key: ple_metrics_after[key] - ple_metrics_before[key]
                          for key in ple_metrics_after} if weights.packed else {})
    ple_logical_delta = weights.ple_logical_bytes - ple_logical_before
    ple, ple_conversion = _convert_profiled(ple_torch)
    sync_points.append({"location": "per-layer-embedding-array-ready",
                        "duration_seconds": ple_conversion["mlx_array_eval_seconds"]})
    ple = ple * tm.model.embed_tokens_per_layer_scale
    ple = mx.unflatten(ple, -1, (tm.args.num_hidden_layers,
                                 tm.model.hidden_size_per_layer_input))
    per_layer_inputs = tm.model._project_per_layer_inputs(hidden, ple)
    per_layer_inputs = [per_layer_inputs[:, :, i, :] for i in range(len(tm.model.layers))]
    del ple, ple_torch, output_embedding
    input_setup_end = time.perf_counter()

    # Caller attaches this cache across decode calls.
    kv_cache = getattr(model, "_modelvm_kv_cache", None)
    if kv_cache is None:
        kv_cache = tm.make_cache()
        model._modelvm_kv_cache = kv_cache
    kv_cache = kv_cache + [None] * (len(tm.model.layers) - len(kv_cache))
    masks = tm.model._make_masks(hidden, kv_cache)
    intermediates = [(None, None)] * len(tm.model.layers)
    group_mode = pinned_groups is not None
    if group_mode:
        group_cache = getattr(model, "_modelvm_group_cache", None)
        if group_cache is None:
            group_cache = OperationGroupCache(cache_capacity, pinned_groups)
            model._modelvm_group_cache = group_cache
        layer_cache = None
    else:
        layer_cache = getattr(model, "_modelvm_layer_cache", None)
        if layer_cache is None:
            layer_cache = LayerCache(cache_capacity,
                                     getattr(model, "_modelvm_pinned_layers", None))
            model._modelvm_layer_cache = layer_cache
        group_cache = None
    timing = {"layer_load_seconds": 0.0, "layer_compute_seconds": 0.0,
              "file_read_seconds": 0.0, "decompression_seconds": 0.0,
              "compressed_hash_seconds": 0.0,
              "decompressed_hash_seconds": 0.0, "tensor_hash_seconds": 0.0,
              "tensor_reconstruction_seconds": 0.0,
              "mlx_array_construction_seconds": 0.0,
              "module_update_seconds": 0.0,
              "loaded_layer_bytes": 0, "layer_loads": 0}
    layer_profile = []
    timeline = []
    prefetch_executor = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="modelvm-prefetch")
                         if group_mode and prefetch_distance > 0 else None)
    prefetch_futures = {}
    prefetch_events = []
    prefetch_wait_seconds = 0.0
    prefetched_group_count = 0
    prefetched_parameter_bytes = 0
    prefetch_staging_peak_bytes = 0
    layer_previous_end = input_setup_end

    def update_prefetch_peak(current_bytes: int = 0):
        nonlocal prefetch_staging_peak_bytes
        staged = current_bytes
        for future in prefetch_futures.values():
            if future.done() and not future.cancelled() and future.exception() is None:
                loaded = future.result()
                staged += sum(int(t.numel()) * int(t.element_size())
                              for tensors, _ in loaded.values() for t in tensors.values())
        prefetch_staging_peak_bytes = max(prefetch_staging_peak_bytes, staged)

    def schedule_prefetch(target_layer: int):
        if (prefetch_executor is not None and target_layer < len(tm.model.layers)
                and target_layer not in prefetch_futures):
            event = {"layer": target_layer}
            prefetch_events.append(event)
            prefetch_futures[target_layer] = prefetch_executor.submit(
                _prefetch_operation_layer, weights, target_layer, group_cache, event)

    if prefetch_executor is not None:
        for target in range(1, min(len(tm.model.layers), prefetch_distance + 1)):
            schedule_prefetch(target)

    for idx, (layer, c, mask, prev_idx, layer_input) in enumerate(zip(
            tm.model.layers, kv_cache, masks, tm.model.previous_kvs, per_layer_inputs)):
        layer_entry_started = time.perf_counter()
        shared, offset = intermediates[prev_idx]
        layer_record = {"layer": idx, "warm_hit": False, "parameter_bytes": 0}
        prepare_started = time.perf_counter()
        layer_record["python_loop_gap_seconds"] = max(0.0, prepare_started-layer_previous_end)
        if group_mode:
            start = time.perf_counter()
            wait_started = time.perf_counter()
            prefetched = prefetch_futures.pop(idx).result() if idx in prefetch_futures else None
            wait_ended = time.perf_counter()
            prefetch_wait_seconds += wait_ended - wait_started
            if idx in prefetch_futures or wait_ended > wait_started:
                timeline.append({"stage": "prefetch_future_wait", "layer": idx,
                                 "start": wait_started, "end": wait_ended})
            if prefetched:
                prefetched_group_count += len(prefetched)
                current_prefetch_bytes = sum(
                    int(tensor.numel()) * int(tensor.element_size())
                    for tensors, _ in prefetched.values() for tensor in tensors.values())
                prefetched_parameter_bytes += current_prefetch_bytes
                update_prefetch_peak(current_prefetch_bytes)
            else:
                current_prefetch_bytes = 0
            raw_weights, layer_bytes, group_profile = _layer_operation_weights(
                model, weights, idx, group_cache, prefetched)
            layer_record.update({"warm_hit": all(x["warm_hit"] for x in group_profile),
                                 "parameter_bytes": layer_bytes,
                                 "operation_groups": group_profile})
            timing["mlx_array_construction_seconds"] += sum(
                x.get("array_construction_seconds", 0) for x in group_profile)
            timing["mlx_array_creation_seconds"] = timing.get("mlx_array_creation_seconds", 0.0) + sum(
                x.get("mlx_array_creation_seconds", 0) for x in group_profile)
            timing["mlx_array_eval_seconds"] = timing.get("mlx_array_eval_seconds", 0.0) + sum(
                x.get("mlx_array_eval_seconds", 0) for x in group_profile)
            timing["packed_load_internal_residual_seconds"] = timing.get(
                "packed_load_internal_residual_seconds", 0.0) + sum(
                    x.get("packed_load_internal_residual_seconds", 0) for x in group_profile)
            timing["file_read_seconds"] += sum(x.get("file_read_seconds", 0)
                                                for x in group_profile)
            timing["decompression_seconds"] += sum(x.get("codec_decode_seconds", 0)
                                                    for x in group_profile)
            for field in ("compressed_hash_seconds", "decompressed_hash_seconds",
                          "tensor_hash_seconds", "reconstruction_seconds"):
                timing_key = ("tensor_reconstruction_seconds" if field == "reconstruction_seconds"
                              else field)
                timing[timing_key] += sum(x.get(field, 0) for x in group_profile)
            del prefetched
            ready_started = time.perf_counter()
            model.load_weights(raw_weights, strict=False)
            module_load_ended = time.perf_counter()
            mx.eval(*(arr for _, arr in raw_weights))
            module_eval_ended = time.perf_counter()
            timeline.append({"stage": "module_parameter_update", "layer": idx,
                             "start": ready_started, "end": module_load_ended})
            timeline.append({"stage": "module_update_eval_sync", "layer": idx,
                             "start": module_load_ended, "end": module_eval_ended})
            timing["module_load_weights_seconds"] = timing.get("module_load_weights_seconds", 0.0) + module_load_ended-ready_started
            timing["module_update_eval_seconds"] = timing.get("module_update_eval_seconds", 0.0) + module_eval_ended-module_load_ended
            timing["module_update_seconds"] += module_eval_ended-ready_started
            sync_points.append({"location": f"layer-{idx}-parameter-update", "duration_seconds": module_eval_ended-module_load_ended})
            layer_record["module_update_start_seconds"] = ready_started - forward_started
            layer_record["module_update_end_seconds"] = module_eval_ended - forward_started
            timing["loaded_layer_bytes"] += layer_bytes
            timing["layer_loads"] += 1
            timing["layer_load_seconds"] += time.perf_counter() - start
            layer_record["prepare_wall_seconds"] = time.perf_counter() - start
            # Keep at most `prefetch_distance` future layers queued. The worker
            # performs only cold read/decode/reconstruction; MLX stays on this thread.
            schedule_prefetch(idx + prefetch_distance)
            update_prefetch_peak()
        else:
            layer_weights = layer_cache.get(idx)
            layer_record["warm_hit"] = layer_weights is not None
        if not group_mode and layer_weights is None:
            before = dict(weights.packed.metrics) if weights.packed else {}
            start = time.perf_counter()
            raw_weights, _, array_seconds = _layer_weights(model, weights, idx)
            timing["mlx_array_construction_seconds"] += array_seconds
            layer_record["parameter_bytes"] = sum(int(arr.nbytes) for _, arr in raw_weights)
            if weights.packed:
                after = weights.packed.metrics
                layer_record["ssd_read_seconds"] = (
                    after["storage_read_seconds"] - before["storage_read_seconds"])
                layer_record["decompression_seconds"] = (
                    after["decompression_seconds"] - before["decompression_seconds"])
                layer_record["reconstruction_seconds"] = (
                    after["tensor_reconstruction_seconds"] -
                    before["tensor_reconstruction_seconds"])
                timing["file_read_seconds"] += layer_record["ssd_read_seconds"]
                timing["decompression_seconds"] += layer_record["decompression_seconds"]
                for field in ("compressed_hash_seconds", "decompressed_hash_seconds",
                              "tensor_hash_seconds"):
                    layer_record[field] = after[field] - before[field]
                    timing[field] += layer_record[field]
                timing["tensor_reconstruction_seconds"] += layer_record["reconstruction_seconds"]
                layer_record["compressed_bytes"] = (
                    after["compressed_bytes_read"] - before["compressed_bytes_read"])
                layer_record["decompressed_bytes"] = (
                    after["decompressed_bytes"] - before["decompressed_bytes"])
            ready_started = time.perf_counter()
            model.load_weights(raw_weights, strict=False)
            module_load_ended = time.perf_counter()
            mx.eval(*(arr for _, arr in raw_weights))
            module_eval_ended = time.perf_counter()
            timeline.append({"stage": "module_parameter_update", "layer": idx,
                             "start": ready_started, "end": module_load_ended})
            timeline.append({"stage": "module_update_eval_sync", "layer": idx,
                             "start": module_load_ended, "end": module_eval_ended})
            timing["module_load_weights_seconds"] = timing.get("module_load_weights_seconds", 0.0) + module_load_ended-ready_started
            timing["module_update_eval_seconds"] = timing.get("module_update_eval_seconds", 0.0) + module_eval_ended-module_load_ended
            timing["module_update_seconds"] += module_eval_ended-ready_started
            sync_points.append({"location": f"layer-{idx}-parameter-update", "duration_seconds": module_eval_ended-module_load_ended})
            layer_bytes = sum(int(arr.nbytes) for _, arr in raw_weights)
            layer_cache.put(idx, raw_weights, layer_bytes)
            timing["layer_load_seconds"] += time.perf_counter() - start
            timing["loaded_layer_bytes"] += layer_bytes
            timing["layer_loads"] += 1
            layer_record["array_construction_seconds"] = array_seconds
            layer_record["prepare_wall_seconds"] = time.perf_counter() - start
        elif not group_mode:
            update_started = time.perf_counter()
            model.load_weights(layer_weights, strict=False)
            update_ended = time.perf_counter()
            layer_record["warm_module_rebind_seconds"] = update_ended-update_started
            timeline.append({"stage": "warm_module_rebind", "layer": idx,
                             "start": update_started, "end": update_ended})
        prepare_ended = time.perf_counter()
        layer_record["layer_prepare_interval_seconds"] = prepare_ended-prepare_started
        for group_profile_item in layer_record.get("operation_groups", []):
            for span in group_profile_item.get("timeline", []):
                timeline.append({**span, "layer": idx, "group": group_profile_item["group"]})
        compute_started = time.perf_counter()
        layer_record["compute_start_seconds"] = compute_started - forward_started
        hidden, kvs, offset = layer(hidden, mask, c,
                                    per_layer_input=layer_input,
                                    shared_kv=shared, offset=offset)
        dispatch_ended = time.perf_counter()
        leaves = list(_array_leaves(kvs))
        sync_started = time.perf_counter()
        mx.eval(hidden, *leaves)
        sync_ended = time.perf_counter()
        timeline.append({"stage": "layer_python_dispatch", "layer": idx,
                         "start": compute_started, "end": dispatch_ended})
        timeline.append({"stage": "layer_output_tree_walk", "layer": idx,
                         "start": dispatch_ended, "end": sync_started})
        timeline.append({"stage": "layer_mx_eval_sync", "layer": idx,
                         "start": sync_started, "end": sync_ended})
        layer_record["layer_dispatch_seconds"] = dispatch_ended-compute_started
        layer_record["output_tree_walk_seconds"] = sync_started-dispatch_ended
        layer_record["layer_mx_eval_seconds"] = sync_ended-sync_started
        sync_points.append({"location": f"layer-{idx}-compute", "duration_seconds": sync_ended-sync_started})
        compute_ended = time.perf_counter()
        timing["layer_compute_seconds"] += compute_ended - compute_started
        update_prefetch_peak()
        layer_record["compute_seconds"] = compute_ended - compute_started
        layer_record["compute_end_seconds"] = compute_ended - forward_started
        clear_profile = {}
        clear_started = time.perf_counter()
        _clear_layer(model, idx, clear_profile)
        clear_ended = time.perf_counter()
        timeline.append({"stage": "module_clear", "layer": idx,
                         "start": clear_started, "end": clear_ended})
        layer_record.update(clear_profile)
        timeline.extend({**span, "layer": idx} for span in clear_profile.get("clear_timeline", []))
        layer_record["layer_entry_clock"] = layer_entry_started-forward_started
        layer_record["prepare_start_clock"] = prepare_started-forward_started
        layer_record["prepare_end_clock"] = prepare_ended-forward_started
        layer_record["clear_end_clock"] = time.perf_counter()-forward_started
        layer_profile.append(layer_record)
        intermediates[idx] = (kvs, offset)
        # The separate warm cache owns reusable arrays. Detach them from the
        # module every time so active module residency is only the current layer.
        layer_previous_end = time.perf_counter()

    head_started = time.perf_counter()
    hidden = tm.model.norm(hidden)
    logits = tm.model.embed_tokens.as_linear(hidden)
    if tm.final_logit_softcapping is not None:
        from mlx_lm.models.gemma4_text import logit_softcap
        logits = logit_softcap(tm.final_logit_softcapping, logits)
    head_eval_started = time.perf_counter()
    mx.eval(logits)
    head_eval_ended = time.perf_counter()
    timeline.append({"stage": "final_logits_eval_sync", "start": head_eval_started,
                     "end": head_eval_ended})
    sync_points.append({"location": "final-logits", "duration_seconds": head_eval_ended-head_eval_started})
    model._modelvm_kv_cache = kv_cache[:len(tm.model.layers) - tm.args.num_kv_shared_layers]
    timing["layer_profile"] = layer_profile
    timing["input_setup_seconds"] = input_setup_end-forward_started
    timing["final_head_seconds"] = time.perf_counter()-head_started
    timing["final_logits_eval_seconds"] = head_eval_ended-head_eval_started
    timing["sync_points"] = sync_points
    timing["timeline"] = timeline
    timing["forward_start_clock"] = forward_started
    timing["prefetch_wait_seconds"] = prefetch_wait_seconds
    timing["prefetched_group_count"] = prefetched_group_count
    timing["prefetched_parameter_bytes"] = prefetched_parameter_bytes
    timing["prefetch_staging_peak_bytes"] = prefetch_staging_peak_bytes
    timing["ple_metrics_delta"] = ple_metrics_delta
    timing["ple_logical_bytes"] = ple_logical_delta
    timing["scheduler_gap_seconds"] = sum(float(row.get("python_loop_gap_seconds", 0))
                                             for row in layer_profile)
    timing["module_clear_seconds"] = sum(float(row.get("clear_layer_seconds", 0))
                                            for row in layer_profile)
    timing["parameter_tree_traversal_seconds"] = sum(float(row.get("parameter_tree_traversal_seconds", 0))
                                                        for row in layer_profile)
    timing["clear_slot_creation_seconds"] = sum(float(row.get("dummy_slot_creation_seconds", 0))
                                                   for row in layer_profile)
    timing["module_clear_update_seconds"] = sum(float(row.get("module_clear_update_seconds", 0))
                                                   for row in layer_profile)
    timing["layer_dispatch_seconds"] = sum(float(row.get("layer_dispatch_seconds", 0))
                                             for row in layer_profile)
    timing["layer_output_tree_walk_seconds"] = sum(float(row.get("output_tree_walk_seconds", 0))
                                                     for row in layer_profile)
    timing["layer_eval_sync_seconds"] = sum(float(row.get("layer_mx_eval_seconds", 0))
                                               for row in layer_profile)
    timing["forward_seconds"] = time.perf_counter() - forward_started
    layer_gaps = sum(float(row.get("python_loop_gap_seconds", 0)) for row in layer_profile)
    layer_prepares = sum(float(row.get("layer_prepare_interval_seconds", 0)) for row in layer_profile)
    layer_computes = sum(float(row.get("compute_seconds", 0)) for row in layer_profile)
    layer_clears = sum(float(row.get("clear_layer_seconds", 0)) for row in layer_profile)
    timing["accounting_known_seconds"] = (timing["input_setup_seconds"] + layer_gaps +
        layer_prepares + layer_computes + layer_clears + timing["final_head_seconds"])
    timing["accounting_unaccounted_seconds"] = timing["forward_seconds"] - timing["accounting_known_seconds"]
    if prefetch_executor is not None:
        prefetch_executor.shutdown(wait=True, cancel_futures=True)
    timing["prefetch_trace"] = prefetch_events
    return logits, timing


def _run_one(checkpoint: Path, packed_path: Path | None, token_ids: list[int],
             new_tokens: int, warm_bytes: int, pinned_layers: list[int] | None = None,
             ple_cache_bytes: int = 64 * 1024 * 1024,
             verify_mode: str = "once",
             pinned_groups: list[str] | None = None,
             prefetch_distance: int = 0,
             reuse_clear_slots: bool = False,
             disable_gc: bool = False,
             raw_mmap: bool = False,
             prepared_descriptors: bool = True,
             mmap_staging_slots: int = 0):
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    run_started = time.perf_counter()
    weights = WeightSource(checkpoint, packed_path, ple_cache_bytes, verify_mode)
    if raw_mmap:
        if weights.packed is None:
            raise ValueError("RAW mmap execution requires a RAW packed model")
        weights.mmap_store = RawMMapReader(Path(packed_path), weights.packed.manifest,
                                           verify_mode=verify_mode,
                                           staging_slots=mmap_staging_slots)
    model_started = time.perf_counter()
    model = _model(checkpoint)
    model._modelvm_reuse_clear_slots = reuse_clear_slots
    model._modelvm_prepared_descriptors = prepared_descriptors
    model_construction_seconds = time.perf_counter() - model_started
    setup_metrics_before = dict(weights.packed.metrics) if weights.packed else {}
    global_started = time.perf_counter()
    global_bytes = _load_global(model, weights)
    global_parameter_load_seconds = time.perf_counter() - global_started
    setup_metrics_after = weights.packed.metrics if weights.packed else {}
    setup_metrics = ({key: setup_metrics_after[key] - setup_metrics_before[key]
                      for key in setup_metrics_after} if weights.packed else None)
    model._modelvm_pinned_layers = pinned_layers or []
    all_ids = list(token_ids)
    pass_records = []
    logits_list = []
    execution_started = time.perf_counter()
    gc_was_enabled = gc.isenabled()
    if disable_gc and gc_was_enabled:
        gc.disable()
    for step in range(new_tokens + 1):
        token_started = time.perf_counter()
        before = dict(weights.packed.metrics) if weights.packed else {}
        mmap_before = dict(weights.mmap_store.metrics) if weights.mmap_store else {}
        logits, timing = _forward(model, weights, all_ids, warm_bytes, pinned_groups,
                                  prefetch_distance)
        vector = logits[:, -1, :]
        sample_eval_started = time.perf_counter()
        mx.eval(vector)
        sample_eval_ended = time.perf_counter()
        logits_list.append(vector)
        argmax_started = time.perf_counter()
        argmax_array = mx.argmax(vector, axis=-1)
        argmax_ended = time.perf_counter()
        item_started = time.perf_counter()
        predicted = int(argmax_array.item())
        item_ended = time.perf_counter()
        token_ended = time.perf_counter()
        timing["sample_vector_eval_seconds"] = sample_eval_ended-sample_eval_started
        timing["argmax_dispatch_seconds"] = argmax_ended-argmax_started
        timing["sample_item_sync_seconds"] = item_ended-item_started
        timing["token_wall_seconds"] = token_ended-token_started
        timing["token_start_clock"] = token_started
        timing["sampling_timeline"] = [
            {"stage": "sample_vector_eval_sync", "start": sample_eval_started,
             "end": sample_eval_ended},
            {"stage": "argmax_dispatch", "start": argmax_started, "end": argmax_ended},
            {"stage": "sample_item_sync", "start": item_started, "end": item_ended}]
        timing["token_accounting_unaccounted_seconds"] = token_ended-token_started - (
            timing["forward_seconds"] + timing["sample_vector_eval_seconds"] +
            timing["argmax_dispatch_seconds"] + timing["sample_item_sync_seconds"])
        after = weights.packed.metrics if weights.packed else {}
        metric_delta = ({key: after[key] - before[key] for key in after}
                        if weights.packed else None)
        mmap_after = weights.mmap_store.metrics if weights.mmap_store else {}
        mmap_delta = ({key: mmap_after[key]-mmap_before.get(key, 0) for key in mmap_after}
                      if weights.mmap_store else None)
        cache = (model._modelvm_group_cache if pinned_groups is not None else
                 model._modelvm_layer_cache)
        pass_records.append({"step": step, "seconds": timing,
                             "packed_metric_delta": metric_delta,
                             "mmap_metric_delta": mmap_delta,
                             "layer_cache_bytes": cache.bytes,
                             "layer_cache_hits": cache.hits,
                             "layer_cache_misses": cache.misses,
                             "layer_cache_evictions": getattr(cache, "evictions", 0),
                             "ple_cache_bytes": weights.ple_cache_bytes,
                             "ple_cache_hits": weights.ple_hits,
                             "ple_cache_misses": weights.ple_misses,
                             "ple_cache_evictions": weights.ple_evictions,
                             "ple_logical_bytes": weights.ple_logical_bytes,
                             "predicted_token_id": predicted})
        all_ids = [predicted]
    if disable_gc and gc_was_enabled:
        gc.enable()
    execution_seconds = time.perf_counter() - execution_started
    elapsed = time.perf_counter() - run_started
    cache = (model._modelvm_group_cache if pinned_groups is not None else
             model._modelvm_layer_cache)
    result = {"elapsed_seconds_including_setup_and_global_load": elapsed,
              "model_construction_seconds": model_construction_seconds,
              "global_parameter_load_seconds": global_parameter_load_seconds,
              "forward_and_decode_seconds": execution_seconds,
              "global_parameter_bytes": global_bytes,
              "peak_process_rss_bytes": _rss_bytes(),
              "mlx_peak_memory_bytes": int(mx.get_peak_memory()),
              "mlx_active_memory_bytes": int(mx.get_active_memory()),
              "layer_cache_bytes": cache.bytes,
              "layer_cache_hits": cache.hits,
              "layer_cache_misses": cache.misses,
              "layer_cache_evictions": getattr(cache, "evictions", 0),
              "ple_cache_bytes": weights.ple_cache_bytes,
              "ple_cache_hits": weights.ple_hits,
              "ple_cache_misses": weights.ple_misses,
              "ple_cache_evictions": weights.ple_evictions,
              "ple_logical_bytes": weights.ple_logical_bytes,
              "setup_packed_metric_delta": setup_metrics,
              "packed_metrics": weights.packed.metrics if weights.packed else None,
              "mmap_metrics": dict(weights.mmap_store.metrics) if weights.mmap_store else None,
              "steps": pass_records,
              "logits": [x.tolist() for x in logits_list]}
    weights.close()
    if weights.mmap_store is not None:
        weights.mmap_store.close()
    return result


def run(checkpoint: Path, packed_path: Path, output: Path, prompt: str,
        new_tokens: int, warm_gib: float):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    ids = tokenizer(prompt, return_tensors="np", add_special_tokens=True)["input_ids"][0].tolist()
    budget = int(warm_gib * 1024**3)
    print(f"token_ids={ids}; warm_layer_cache_budget={budget} bytes", flush=True)
    resident = _run_one(checkpoint, None, ids, new_tokens, budget)
    print("Original safetensors streaming reference complete", flush=True)
    vm = _run_one(checkpoint, packed_path, ids, new_tokens, budget)
    print("ModelVM LZ4 streaming complete", flush=True)
    import numpy as np
    errors = []
    top_match = []
    cosine = []
    for a, b in zip(resident["logits"], vm["logits"]):
        aa, bb = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
        errors.append(np.abs(aa - bb))
        top_match.append(int(aa.argmax() == bb.argmax()))
        cosine.append(float((aa.ravel() @ bb.ravel()) /
                            (np.linalg.norm(aa.ravel()) * np.linalg.norm(bb.ravel()) + 1e-20)))
    all_err = np.concatenate([e.ravel() for e in errors])
    logits_path = output.with_suffix(".logits.npz")
    np.savez_compressed(logits_path,
                        source_reference_logits=np.asarray(resident["logits"], dtype=np.float32),
                        modelvm_logits=np.asarray(vm["logits"], dtype=np.float32))
    report = {"model_id": "google/gemma-4-E2B", "prompt": prompt,
              "input_token_ids": ids, "requested_new_tokens": new_tokens,
              "actual_generated_token_ids_source_reference": [
                  x["predicted_token_id"] for x in resident["steps"]],
              "actual_generated_token_ids_modelvm": [
                  x["predicted_token_id"] for x in vm["steps"]],
              "logits_archive": str(logits_path),
              "reference_kind": "official MLX-LM architecture, original safetensors streamed one layer at a time; not fully resident",
              "modelvm_codec": "lz4", "warm_layer_cache_budget_bytes": budget,
              "max_abs_logit_error": float(all_err.max()),
              "mean_abs_logit_error": float(all_err.mean()),
              "cosine_similarity": cosine,
              "top1_token_agreement": top_match,
              "reference_mlx_peak_memory_bytes": resident["mlx_peak_memory_bytes"],
              "modelvm_mlx_peak_memory_bytes": vm["mlx_peak_memory_bytes"],
              "generated_tokens_agree": [x["predicted_token_id"] for x in resident["steps"]]
                  == [x["predicted_token_id"] for x in vm["steps"]],
              "reference": {k: v for k, v in resident.items() if k != "logits"},
              "modelvm": {k: v for k, v in vm.items() if k != "logits"}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/checkpoints/gemma-4-E2B"))
    parser.add_argument("--packed", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-lz4"))
    parser.add_argument("--output", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/results/gemma_e2b_first_inference.json"))
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--new-tokens", type=int, default=1)
    parser.add_argument("--warm-gib", type=float, default=2.0)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.packed, args.output, args.prompt,
                         args.new_tokens, args.warm_gib), indent=2))


if __name__ == "__main__":
    main()
