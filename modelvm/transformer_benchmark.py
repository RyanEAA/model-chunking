"""Real transformer-block streaming benchmark for Apple Silicon MPS."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import queue
import resource
import statistics
import tempfile
import threading
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .compression.benchmark import benchmark_payload
from .format import (PackedModel, _decode_chunk, _dtype_table, _sha256,
                     _tensor_bytes, pack_state_dict)
from .storage import CachedRemoteStore, FileColdStore, RemoteHTTPStore


@dataclass(frozen=True)
class Operation:
    name: str
    parameters: tuple[str, ...]


def make_block_weights(hidden: int, seed: int = 23) -> dict[str, torch.Tensor]:
    """Construct a reproducible FP16 pre-norm attention + gated MLP block."""
    if hidden not in {512, 1024, 2048}:
        raise ValueError("hidden must be one of 512, 1024, or 2048")
    torch.manual_seed(seed + hidden)
    inner = 4 * hidden
    weights = {
        "norm1.weight": torch.ones(hidden, dtype=torch.float16),
        "q.weight": torch.randn(hidden, hidden, dtype=torch.float16) * 0.02,
        "k.weight": torch.randn(hidden, hidden, dtype=torch.float16) * 0.02,
        "v.weight": torch.randn(hidden, hidden, dtype=torch.float16) * 0.02,
        "o.weight": torch.randn(hidden, hidden, dtype=torch.float16) * 0.02,
        "norm2.weight": torch.ones(hidden, dtype=torch.float16),
        "gate.weight": torch.randn(inner, hidden, dtype=torch.float16) * 0.02,
        "up.weight": torch.randn(inner, hidden, dtype=torch.float16) * 0.02,
        "down.weight": torch.randn(hidden, inner, dtype=torch.float16) * 0.02,
    }
    return weights


def _operations() -> list[Operation]:
    return [
        Operation("norm1", ("norm1.weight",)),
        Operation("qkv", ("q.weight", "k.weight", "v.weight")),
        Operation("attention_o", ("o.weight",)),
        Operation("norm2", ("norm2.weight",)),
        Operation("mlp", ("gate.weight", "up.weight", "down.weight")),
    ]


class EventLog:
    def __init__(self):
        self.start = time.perf_counter()
        self.events: list[dict] = []
        self.lock = threading.Lock()

    def add(self, stage: str, operation: str, started: float, ended: float,
            **fields):
        with self.lock:
            self.events.append({
                "stage": stage,
                "operation": operation,
                "start_seconds": max(0.0, started - self.start),
                "end_seconds": max(0.0, ended - self.start),
                "duration_seconds": max(0.0, ended - started),
                "thread": threading.current_thread().name,
                **fields,
            })


class TensorWarmCache:
    """CPU tensor LRU. Cached tensors avoid file reads, decode, and reconstruction."""

    def __init__(self, capacity_bytes: int, events: EventLog | None = None,
                 policy: str = "lru", pinned_names=()):
        self.capacity = max(0, capacity_bytes)
        self.policy = policy.lower()
        if self.policy not in {"lru", "cost_aware", "pin_first", "pin_last", "pin_even",
                               "pin_reload", "cyclic"}:
            raise ValueError(f"Unknown warm residency policy: {policy}")
        self.pinned_names = set(pinned_names)
        self.reload_costs = {}
        self.items: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.used = 0
        self.peak = 0
        self.hits = self.accesses = 0
        self.promotions = self.evictions = 0
        self.lock = threading.Lock()
        self.events = events

    def get(self, name: str):
        with self.lock:
            self.accesses += 1
            value = self.items.get(name)
            if value is not None:
                self.hits += 1
                self.items.move_to_end(name)
            return value

    def put(self, name: str, value: torch.Tensor):
        size = value.numel() * value.element_size()
        evicted = []
        with self.lock:
            if name in self.items or size > self.capacity or self.capacity == 0:
                return evicted, False
            while self.used + size > self.capacity:
                evictable = [key for key in self.items if key not in self.pinned_names]
                if self.policy == "cost_aware" and evictable:
                    candidate = min(evictable, key=lambda key: self.reload_costs.get(
                        key, self.items[key].numel() * self.items[key].element_size()))
                else:
                    candidate = evictable[0] if evictable else None
                if candidate is None:
                    return evicted, False
                old_name = candidate
                old = self.items.pop(old_name)
                evicted.append(old_name)
                self.used -= old.numel() * old.element_size()
                self.evictions += 1
            self.items[name] = value
            self.used += size
            self.peak = max(self.peak, self.used)
            self.promotions += 1
        return evicted, True


class RawChunkHotCache:
    """Bounded decoded-chunk cache cleared at each repeated block traversal."""

    def __init__(self, capacity_bytes: int):
        self.capacity = max(0, capacity_bytes)
        self.items: OrderedDict[str, bytes] = OrderedDict()
        self.used = self.peak = 0
        self.accesses = self.hits = self.promotions = self.evictions = 0
        self.pass_index = None
        self.lock = threading.Lock()

    def begin_pass(self, pass_index: int):
        with self.lock:
            evicted = []
            if self.pass_index is not None and self.pass_index != pass_index:
                evicted = list(self.items)
                self.items.clear()
                self.used = 0
            self.pass_index = pass_index
            return evicted

    def get(self, key: str):
        with self.lock:
            self.accesses += 1
            value = self.items.get(key)
            if value is not None:
                self.hits += 1
                self.items.move_to_end(key)
            return value

    def put(self, key: str, value: bytes):
        with self.lock:
            if self.capacity == 0 or len(value) > self.capacity or key in self.items:
                return []
            evicted = []
            while self.used + len(value) > self.capacity:
                old_key, old = self.items.popitem(last=False)
                self.used -= len(old)
                self.evictions += 1
                evicted.append(old_key)
            self.items[key] = value
            self.used += len(value)
            self.peak = max(self.peak, self.used)
            self.promotions += 1
            return evicted


class MPSHotCache:
    """Byte-bounded LRU of already materialized parameter tensors on the executor device."""
    def __init__(self, capacity_bytes=0):
        self.capacity = max(0, capacity_bytes)
        self.items: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.used = self.peak = self.hits = self.accesses = self.evictions = 0
        self.lock = threading.Lock()

    def configure(self, capacity_bytes):
        with self.lock:
            self.capacity = max(0, capacity_bytes)
            while self.used > self.capacity and self.items:
                _, tensor = self.items.popitem(last=False)
                self.used -= tensor.numel() * tensor.element_size()
                self.evictions += 1

    def get_many(self, names):
        found = {}
        with self.lock:
            for name in names:
                self.accesses += 1
                value = self.items.get(name)
                if value is not None:
                    self.hits += 1
                    self.items.move_to_end(name)
                    found[name] = value
        return found

    def put(self, name, tensor):
        size = tensor.numel() * tensor.element_size()
        with self.lock:
            if self.capacity == 0 or size > self.capacity or name in self.items:
                return []
            evicted = []
            while self.used + size > self.capacity:
                old_name, old = self.items.popitem(last=False)
                self.used -= old.numel() * old.element_size()
                self.evictions += 1
                evicted.append(old_name)
            self.items[name] = tensor
            self.used += size
            self.peak = max(self.peak, self.used)
            return evicted

    def clear(self):
        with self.lock:
            self.items.clear(); self.used = 0
            self.peak = self.hits = self.accesses = self.evictions = 0

    def contains(self, name):
        with self.lock:
            return name in self.items

class PackedTensorStreamer:
    """Instrumented exact reconstruction over the existing MVM chunk format."""

    def __init__(self, path: Path, warm_bytes: int, events: EventLog, stats: dict,
                 reuse_cpu_buffers: bool = False, hot_bytes: int = 0,
                 cold_store=None, warm_policy="lru", pinned_names=(),
                 reload_costs=None):
        self.packed = PackedModel(path)
        self.cold_store = cold_store or FileColdStore(path)
        self.specs = self.packed.manifest["tensors"]
        self.chunks = self.packed.manifest["chunks"]
        self.chunk_by_id = {entry["id"]: entry for entry in self.chunks}
        self.warm = TensorWarmCache(warm_bytes, events, warm_policy, pinned_names)
        self.warm.reload_costs = dict(reload_costs or {})
        self.hot = RawChunkHotCache(hot_bytes)
        self.events = events
        self.stats = stats
        self.lock = threading.Lock()
        self.no_cache_reads = False
        self.reuse_cpu_buffers = reuse_cpu_buffers and warm_bytes == 0
        self.cpu_buffers: list[bytearray] = []
        self.pending_chunks: dict[str, threading.Event] = {}
        self.pending_lock = threading.Lock()

    def _read(self, path: Path) -> bytes:
        started = time.perf_counter()
        data = None
        if self.no_cache_reads and hasattr(os, "O_RDONLY") and platform.system() == "Darwin":
            import fcntl
            fd = os.open(path, os.O_RDONLY)
            try:
                try:
                    fcntl.fcntl(fd, 48, 1)  # macOS F_NOCACHE
                except OSError:
                    pass
                parts = []
                while True:
                    part = os.read(fd, 8 * 1024 * 1024)
                    if not part:
                        break
                    parts.append(part)
                data = b"".join(parts)
            finally:
                os.close(fd)
        else:
            data = path.read_bytes()
        elapsed = time.perf_counter() - started
        with self.lock:
            self.stats["storage_seconds"] += elapsed
            self.stats["cold_bytes"] += len(data)
        return data

    def read_operation(self, operation: Operation, pass_index: int, skip_parameters=()):
        for chunk_id in self.hot.begin_pass(pass_index):
            self.events.add("residency_transition", operation.name,
                            time.perf_counter(), time.perf_counter(),
                            chunk_id=chunk_id, pass_index=pass_index,
                            transition="hot-chunk->pass-end release")
        hits = {}
        missing = []
        chunk_sources = {}
        skip_parameters = set(skip_parameters)
        for name in operation.parameters:
            if name in skip_parameters:
                continue
            value = self.warm.get(name)
            if value is None:
                missing.append(name)
            else:
                hits[name] = value
                self.stats["hierarchy_accesses"]["WARM_HIT"] += 1
                self.stats["hierarchy_bytes"]["WARM_HIT"] += value.numel() * value.element_size()
                self.events.add("warm_cache_hit", operation.name,
                                time.perf_counter(), time.perf_counter(),
                                tensor=name, pass_index=pass_index,
                                residency_transition="warm->active")

        chunk_ids = []
        for name in missing:
            for part in self.specs[name]["slices"]:
                if part["chunk_id"] not in chunk_ids:
                    chunk_ids.append(part["chunk_id"])
        warm_chunks_avoided = {
            part["chunk_id"]
            for name in hits
            for part in self.specs[name]["slices"]
        }
        self.stats["warm_chunk_accesses_avoided"] += len(warm_chunks_avoided)
        compressed = {}
        raw_chunks = {}
        for chunk_id in chunk_ids:
            raw = self.hot.get(chunk_id)
            if raw is not None:
                raw_chunks[chunk_id] = raw
                chunk_sources[chunk_id] = "WARM_HIT"
                self.events.add("decoded_chunk_reuse", operation.name,
                                time.perf_counter(), time.perf_counter(),
                                chunk_id=chunk_id, pass_index=pass_index,
                                residency_transition="decoded-chunk reuse")
                continue
            if self.hot.capacity > 0:
                while True:
                    with self.pending_lock:
                        pending = self.pending_chunks.get(chunk_id)
                        if pending is None:
                            pending = threading.Event()
                            self.pending_chunks[chunk_id] = pending
                            owner = True
                        else:
                            owner = False
                    if owner:
                        break
                    pending.wait()
                    raw = self.hot.get(chunk_id)
                    if raw is not None:
                        raw_chunks[chunk_id] = raw
                        break
                if raw is not None:
                    continue
            entry = self.chunk_by_id[chunk_id]
            began = time.perf_counter()
            data, source, elapsed, remote_wait = self.cold_store.get_chunk_with_source(chunk_id, entry)
            ended = time.perf_counter()
            if source == "REMOTE_MISS":
                self.stats["remote_wait_seconds"] += remote_wait or elapsed
                self.stats["remote_bytes"] += len(data)
                self.stats["remote_requests"] += 1
            else:
                self.stats["local_read_wait_seconds"] += elapsed
            self.stats["chunk_accesses"][source] += 1
            self.stats["chunk_bytes"][source] += len(data)
            chunk_sources[chunk_id] = source
            self.stats["cold_chunk_reads"] += 1
            self.stats["storage_seconds"] += elapsed
            self.stats["cold_bytes"] += len(data)
            self.events.add("remote_download" if source == "REMOTE_MISS" else "storage_read", operation.name, began, ended,
                            chunk_id=chunk_id, compressed_bytes=len(data),
                            source=source, pass_index=pass_index)
            if len(data) != entry["compressed_size"]:
                raise ValueError(f"Compressed size mismatch for {chunk_id}")
            compressed[chunk_id] = data
        for name in missing:
            required = list(dict.fromkeys(part["chunk_id"] for part in self.specs[name]["slices"]))
            sources = [chunk_sources.get(cid, "WARM_HIT") for cid in required]
            source = ("REMOTE_MISS" if "REMOTE_MISS" in sources else
                      "LOCAL_COMPRESSED_HIT" if "LOCAL_COMPRESSED_HIT" in sources else "WARM_HIT")
            self.stats["hierarchy_accesses"][source] += 1
            self.stats["hierarchy_bytes"][source] += self.specs[name]["original_size"]
        return operation, pass_index, hits, missing, compressed, raw_chunks

    def decode_operation(self, payload):
        operation, pass_index, hits, missing, compressed, raw_chunks = payload
        for chunk_id, encoded in compressed.items():
            entry = self.chunk_by_id[chunk_id]
            began = time.perf_counter()
            raw = _decode_chunk(encoded, entry,
                                self.packed.manifest.get("compression", "zlib"))
            ended = time.perf_counter()
            self.events.add("decompression", operation.name, began, ended,
                            chunk_id=chunk_id, decompressed_bytes=len(raw),
                            pass_index=pass_index)
            self.stats["decompression_seconds"] += ended - began
            self.stats["decompression_wait_seconds"] += ended - began
            self.stats["decompressed_bytes"] += len(raw)
            self.stats["decompressions"] += 1
            raw_chunks[chunk_id] = raw
            for evicted_id in self.hot.put(chunk_id, raw):
                self.events.add("residency_transition", operation.name, ended, ended,
                                chunk_id=evicted_id, pass_index=pass_index,
                                transition="hot-chunk->evicted")
            if self.hot.capacity > 0:
                self.events.add("residency_transition", operation.name, ended, ended,
                                chunk_id=chunk_id, pass_index=pass_index,
                                transition="decompressed->hot-chunk")
                with self.pending_lock:
                    pending = self.pending_chunks.pop(chunk_id, None)
                    if pending is not None:
                        pending.set()

        result = dict(hits)
        for slot, name in enumerate(missing):
            spec = self.specs[name]
            began = time.perf_counter()
            if self.reuse_cpu_buffers and spec["numel"]:
                if len(self.cpu_buffers) <= slot:
                    self.cpu_buffers.append(bytearray(spec["original_size"]))
                buffer = self.cpu_buffers[slot]
                if len(buffer) < spec["original_size"]:
                    buffer = bytearray(spec["original_size"])
                    self.cpu_buffers[slot] = buffer
                data = memoryview(buffer)[:spec["original_size"]]
            else:
                data = bytearray(spec["original_size"])
            for part in spec["slices"]:
                raw = raw_chunks[part["chunk_id"]]
                dst, src, length = part["tensor_offset"], part["chunk_offset"], part["length"]
                data[dst:dst + length] = raw[src:src + length]
            if _sha256(data) != spec["sha256"]:
                raise ValueError(f"Tensor integrity failure: {name}")
            dtype = _dtype_table()[spec["dtype"]]
            if spec["numel"]:
                if self.reuse_cpu_buffers:
                    tensor = torch.frombuffer(data, dtype=torch.uint8).view(dtype)
                else:
                    tensor = torch.frombuffer(data, dtype=torch.uint8).clone().view(dtype)
                tensor = tensor.reshape(spec["shape"])
            else:
                tensor = torch.empty(spec["shape"], dtype=dtype)
            ended = time.perf_counter()
            self.stats["tensor_reconstruction_seconds"] += ended - began
            self.events.add("tensor_reconstruction", operation.name, began, ended,
                            tensor=name, tensor_bytes=spec["original_size"],
                            pass_index=pass_index)
            evicted, promoted = self.warm.put(name, tensor)
            self.events.add("residency_transition", operation.name, ended, ended,
                            tensor=name, pass_index=pass_index,
                            transition=("decompressed->warm-cache" if promoted
                                        else "decompressed->active-only"),
                            tensor_bytes=spec["original_size"])
            for old_name in evicted:
                self.events.add("residency_transition", operation.name, ended, ended,
                                tensor=old_name, pass_index=pass_index,
                                transition="warm-cache->evicted")
            result[name] = tensor
        return operation, pass_index, result


def _rms_norm(value, scale):
    variance = value.float().square().mean(dim=-1, keepdim=True)
    return (value.float() * torch.rsqrt(variance + 1e-5)).to(value.dtype) * scale


class TransformerBlockRunner:
    def __init__(self, hidden: int, device: torch.device, seq_len: int = 32):
        self.hidden = hidden
        self.heads = max(1, hidden // 64)
        self.head_dim = hidden // self.heads
        self.device = device
        self.reuse_mps_buffers = False
        self.mps_buffer_pool: dict[torch.dtype, list[torch.Tensor]] = {}
        self.hot_cache = MPSHotCache()
        generator = torch.Generator(device="cpu").manual_seed(101 + hidden)
        self.input_cpu = torch.randn((1, seq_len, hidden), generator=generator,
                                     dtype=torch.float16) * 0.1
        mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
        self.causal_mask = mask.to(device)
        self.input_device = self.input_cpu.to(device)
        self.context = {}

    def reset(self):
        self.context = {"hidden": self.input_device}

    def execute(self, operation: Operation, cpu_weights: dict[str, torch.Tensor],
                events: EventLog, pass_index: int, stats: dict,
                preloaded_mps: dict[str, torch.Tensor] | None = None):
        moved = dict(preloaded_mps or {})
        dtype_slots: dict[torch.dtype, int] = {}
        for name, tensor in cpu_weights.items():
            began = time.perf_counter()
            if self.reuse_mps_buffers and self.device.type == "mps":
                slot = dtype_slots.get(tensor.dtype, 0)
                dtype_slots[tensor.dtype] = slot + 1
                pool = self.mps_buffer_pool.setdefault(tensor.dtype, [])
                if len(pool) <= slot:
                    pool.append(torch.empty((tensor.numel(),), dtype=tensor.dtype,
                                            device=self.device))
                buffer = pool[slot]
                if buffer.numel() < tensor.numel():
                    buffer = torch.empty((tensor.numel(),), dtype=tensor.dtype,
                                         device=self.device)
                    pool[slot] = buffer
                destination = buffer[:tensor.numel()].view(tensor.shape)
                destination.copy_(tensor)
                moved[name] = destination
            else:
                moved[name] = tensor.to(self.device)
            if self.device.type == "mps":
                torch.mps.synchronize()
            ended = time.perf_counter()
            stats["materialize_seconds"] += ended - began
            self.eventsafe(events, "mps_materialization", operation.name, began, ended,
                           tensor=name, tensor_bytes=tensor.numel() * tensor.element_size(),
                           pass_index=pass_index,
                           method="reused_copy" if self.reuse_mps_buffers else "fresh_to")
            events.add("residency_transition", operation.name, ended, ended,
                       tensor=name, pass_index=pass_index,
                       transition="CPU->MPS active")
            for evicted in self.hot_cache.put(name, moved[name]):
                events.add("residency_transition", operation.name, ended, ended,
                           tensor=evicted, pass_index=pass_index,
                           transition="HOT_MPS->evicted")
        began = time.perf_counter()
        # Multi-block benchmarks namespace parameter keys (``block007.q.weight``)
        # while reusing this block implementation. Strip only that block prefix
        # for the mathematical operation; cache identity remains namespaced.
        forward_weights = {
            (name.split(".", 1)[1] if name.startswith("block") and
             name.split(".", 1)[0][5:].isdigit() else name): tensor
            for name, tensor in moved.items()
        }
        self._forward_operation(operation.name, forward_weights)
        if self.device.type == "mps":
            torch.mps.synchronize()
        ended = time.perf_counter()
        stats["compute_seconds"] += ended - began
        current, driver = _mps_memory(self.device)
        if current is not None:
            stats["mps_current_allocated_bytes_peak"] = max(
                stats["mps_current_allocated_bytes_peak"], current)
            stats["mps_driver_allocated_bytes_peak"] = max(
                stats["mps_driver_allocated_bytes_peak"], driver)
        mps_current, mps_driver = _mps_memory(self.device)
        if mps_current is not None:
            stats["mps_current_allocated_bytes_peak"] = max(
                stats["mps_current_allocated_bytes_peak"], mps_current)
            stats["mps_driver_allocated_bytes_peak"] = max(
                stats["mps_driver_allocated_bytes_peak"], mps_driver)
        self.eventsafe(events, "transformer_compute", operation.name, began, ended,
                       pass_index=pass_index)
        for name, tensor in moved.items():
            events.add("residency_transition", operation.name, ended, ended,
                       tensor=name, pass_index=pass_index,
                       transition=("MPS active->HOT_MPS retained" if self.hot_cache.contains(name)
                                   else "MPS active->released"),
                       tensor_bytes=tensor.numel() * tensor.element_size())
        stats["active_cpu_parameter_bytes_peak"] = max(
            stats["active_cpu_parameter_bytes_peak"],
            sum(t.numel() * t.element_size() for t in cpu_weights.values()))
        stats["active_mps_parameter_bytes_peak"] = max(
            stats["active_mps_parameter_bytes_peak"],
            sum(t.numel() * t.element_size() for t in moved.values()))
        stats["activation_bytes_peak"] = max(
            stats["activation_bytes_peak"], self.activation_bytes_estimate())
        del moved

    @staticmethod
    def eventsafe(events, *args, **kwargs):
        events.add(*args, **kwargs)

    def _forward_operation(self, name, weights):
        state = self.context
        if name == "norm1":
            state["normalized"] = _rms_norm(state["hidden"], weights["norm1.weight"])
        elif name == "qkv":
            normalized = state["normalized"]
            q = F.linear(normalized, weights["q.weight"])
            k = F.linear(normalized, weights["k.weight"])
            v = F.linear(normalized, weights["v.weight"])
            shape = (1, normalized.shape[1], self.heads, self.head_dim)
            state["q"] = q.reshape(shape).transpose(1, 2)
            state["k"] = k.reshape(shape).transpose(1, 2)
            state["v"] = v.reshape(shape).transpose(1, 2)
        elif name == "attention_o":
            q, k, v = state["q"], state["k"], state["v"]
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / self.head_dim**0.5
            scores = scores.masked_fill(self.causal_mask, float("-inf"))
            attention = torch.softmax(scores, dim=-1).to(v.dtype)
            result = torch.matmul(attention, v).transpose(1, 2).reshape_as(state["hidden"])
            result = F.linear(result, weights["o.weight"])
            state["hidden"] = state["hidden"] + result
            for key in ("normalized", "q", "k", "v"):
                state.pop(key, None)
        elif name == "norm2":
            state["mlp_input"] = _rms_norm(state["hidden"], weights["norm2.weight"])
        elif name == "mlp":
            source = state["mlp_input"]
            gate = F.linear(source, weights["gate.weight"])
            up = F.linear(source, weights["up.weight"])
            result = F.linear(F.silu(gate) * up, weights["down.weight"])
            state["hidden"] = state["hidden"] + result
            state.pop("mlp_input", None)
        else:
            raise ValueError(name)

    def activation_bytes(self):
        return sum(value.numel() * value.element_size()
                   for value in self.context.values() if isinstance(value, torch.Tensor))

    def activation_bytes_estimate(self):
        seq, hidden = self.input_device.shape[1:]
        qkv = 6 * seq * hidden
        scores = self.heads * seq * seq * 4
        mlp = 24 * seq * hidden
        return max(qkv + scores + 4 * seq * hidden,
                   mlp + 4 * seq * hidden)

    def output(self):
        return self.context["hidden"].detach().to("cpu")


def _new_stats():
    return {
        "storage_seconds": 0.0, "decompression_seconds": 0.0,
        "tensor_reconstruction_seconds": 0.0, "materialize_seconds": 0.0,
        "startup_materialize_seconds": 0.0,
        "compute_seconds": 0.0, "parameter_wait_time": 0.0,
        "scheduler_wait_seconds": 0.0,
        "remote_wait_seconds": 0.0, "local_read_wait_seconds": 0.0,
        "decompression_wait_seconds": 0.0, "warm_to_hot_wait_seconds": 0.0,
        "remote_bytes": 0, "remote_requests": 0,
        "hierarchy_accesses": {k: 0 for k in ("HOT_HIT", "WARM_HIT", "LOCAL_COMPRESSED_HIT", "REMOTE_MISS")},
        "hierarchy_bytes": {k: 0 for k in ("HOT_HIT", "WARM_HIT", "LOCAL_COMPRESSED_HIT", "REMOTE_MISS")},
        "chunk_accesses": {k: 0 for k in ("WARM_HIT", "LOCAL_COMPRESSED_HIT", "REMOTE_MISS")},
        "chunk_bytes": {k: 0 for k in ("WARM_HIT", "LOCAL_COMPRESSED_HIT", "REMOTE_MISS")},
        "cold_bytes": 0, "decompressed_bytes": 0, "decompressions": 0,
        "cold_chunk_reads": 0, "warm_chunk_accesses_avoided": 0,
        "active_cpu_parameter_bytes_peak": 0,
        "hot_parameter_window_bytes_peak": 0,
        "active_mps_parameter_bytes_peak": 0, "activation_bytes_peak": 0,
        "mps_current_allocated_bytes_peak": 0,
        "mps_driver_allocated_bytes_peak": 0,
    }


def _mps_memory(device):
    if device.type != "mps":
        return None, None
    return torch.mps.current_allocated_memory(), torch.mps.driver_allocated_memory()


def _base_result(mode, hidden, passes, elapsed, latencies, stats, streamer, runner,
                 model_bytes, compressed_bytes, mps_peaks, events=None):
    total = max(elapsed, 1e-12)
    cold_per_pass = stats["cold_bytes"] / max(passes, 1)
    decoded_per_pass = stats["decompressed_bytes"] / max(passes, 1)
    logical_per_pass = model_bytes
    decompressed_working_set_peak = (
        streamer.hot.peak + max(stats["active_cpu_parameter_bytes_peak"],
                                stats["hot_parameter_window_bytes_peak"],
                                streamer.warm.peak))
    result = {
        "mode": mode, "hidden_size": hidden, "dtype": "float16",
        "device": str(runner.device), "passes": passes,
        "tokens_per_second": passes / total,
        "block_passes_per_second": passes / total,
        "tokens_per_second_is_block_pass_proxy": True,
        "cold_start_latency_seconds": latencies[0] if latencies else 0.0,
        "steady_state_seconds_per_pass": statistics.mean(latencies[1:]) if len(latencies) > 1 else total,
        "steady_state_block_passes_per_second": 1.0 / max(
            statistics.mean(latencies[1:]) if len(latencies) > 1 else total, 1e-12),
        "total_execution_time_seconds": elapsed,
        "parameter_wait_time_seconds": stats["parameter_wait_time"],
        "parameter_wait_fraction": stats["parameter_wait_time"] / total,
        "remote_wait_ms": stats["remote_wait_seconds"] * 1000,
        "local_read_wait_ms": stats["local_read_wait_seconds"] * 1000,
        "decompression_wait_ms": stats["decompression_wait_seconds"] * 1000,
        "warm_to_hot_wait_ms": stats["warm_to_hot_wait_seconds"] * 1000,
        "scheduler_wait_ms": stats["scheduler_wait_seconds"] * 1000,
        "total_parameter_wait_ms": stats["parameter_wait_time"] * 1000,
        "remote_wait_fraction": stats["remote_wait_seconds"] / total,
        "decompression_wait_fraction": stats["decompression_wait_seconds"] / total,
        "total_parameter_wait_fraction": stats["parameter_wait_time"] / total,
        "parameter_accesses_by_level": stats["hierarchy_accesses"],
        "parameter_bytes_by_level": stats["hierarchy_bytes"],
        "chunk_accesses_by_level": stats["chunk_accesses"],
        "chunk_bytes_by_level": stats["chunk_bytes"],
        "remote_bytes_downloaded": stats["remote_bytes"],
        "remote_requests_for_parameters": stats["remote_requests"],
        "storage_read_seconds": stats["storage_seconds"],
        "decompression_seconds": stats["decompression_seconds"],
        "tensor_reconstruction_seconds": stats["tensor_reconstruction_seconds"],
        "cpu_to_mps_materialization_seconds": stats["materialize_seconds"],
        "transformer_compute_seconds": stats["compute_seconds"],
        "scheduler_overhead_seconds_estimate": max(
            0.0, elapsed - stats["parameter_wait_time"] - stats["compute_seconds"]),
        "scheduler_wait_seconds": stats["scheduler_wait_seconds"],
        "original_parameter_bytes": model_bytes,
        "compressed_backing_bytes": compressed_bytes,
        "cold_storage_bytes_total": stats["cold_bytes"],
        "cold_storage_bytes_per_pass": cold_per_pass,
        "cold_storage_bytes_per_generated_token": cold_per_pass,
        "decompressed_bytes_total": stats["decompressed_bytes"],
        "decompressed_bytes_per_pass": decoded_per_pass,
        "decompressed_bytes_per_generated_token": decoded_per_pass,
        "logical_hot_parameter_bytes_per_pass": logical_per_pass,
        "logical_hot_bytes_per_generated_token": logical_per_pass,
        "bytes_moved_per_generated_token": cold_per_pass + decoded_per_pass + logical_per_pass,
        "storage_bound_lower_limit_seconds_per_pass": (
            stats["storage_seconds"] / max(passes, 1)
            if stats["cold_bytes"] else 0.0),
        "decompression_bound_lower_limit_seconds_per_pass": (
            stats["decompression_seconds"] / max(passes, 1)
            if stats["decompressed_bytes"] else 0.0),
        "measured_seconds_per_pass": elapsed / max(passes, 1),
        "measured_storage_GBps": (stats["cold_bytes"] / stats["storage_seconds"] / 1e9
                                   if stats["storage_seconds"] else None),
        "measured_decompression_GBps": (stats["decompressed_bytes"] /
                                         stats["decompression_seconds"] / 1e9
                                         if stats["decompression_seconds"] else None),
        "measured_reconstruction_GBps": (
            stats["decompressed_bytes"] / stats["tensor_reconstruction_seconds"] / 1e9
            if stats["tensor_reconstruction_seconds"] else None),
        "warm_cache_hit_rate": streamer.warm.hits / max(1, streamer.warm.accesses),
        "warm_cache_miss_rate": 1.0 - streamer.warm.hits / max(1, streamer.warm.accesses),
        "hot_cache_hit_rate": streamer.hot.hits / max(1, streamer.hot.accesses),
        "cold_chunk_miss_rate": (
            stats["cold_chunk_reads"] /
            max(1, streamer.hot.accesses + stats["warm_chunk_accesses_avoided"])),
        "hot_chunk_cache_hits": streamer.hot.hits,
        "hot_chunk_cache_accesses": streamer.hot.accesses,
        "hot_chunk_cache_bytes_peak": streamer.hot.peak,
        "hot_chunk_cache_promotions": streamer.hot.promotions,
        "hot_chunk_cache_evictions": streamer.hot.evictions,
        "warm_cache_hits": streamer.warm.hits,
        "warm_reuse_hits": streamer.warm.hits,
        "warm_chunk_accesses_avoided": stats["warm_chunk_accesses_avoided"],
        "cold_chunk_reads": stats["cold_chunk_reads"],
        "cold_reads_avoided_by_hot_cache": streamer.hot.hits,
        "warm_cache_bytes_peak": streamer.warm.peak,
        "warm_cache_promotions": streamer.warm.promotions,
        "warm_cache_evictions": streamer.warm.evictions,
        "active_cpu_parameter_bytes_peak": max(
            stats["active_cpu_parameter_bytes_peak"],
            stats["hot_parameter_window_bytes_peak"]),
        "active_mps_parameter_bytes_peak": stats["active_mps_parameter_bytes_peak"],
        "hot_mps_cache_bytes_peak": runner.hot_cache.peak,
        "hot_mps_cache_budget_bytes": runner.hot_cache.capacity,
        "hot_mps_cache_hits": runner.hot_cache.hits,
        "hot_mps_cache_evictions": runner.hot_cache.evictions,
        "hot_mps_cache_hit_rate": runner.hot_cache.hits / max(1, runner.hot_cache.accesses),
        "active_parameter_working_set_bytes_peak": (
            decompressed_working_set_peak + stats["active_mps_parameter_bytes_peak"]),
        "active_decompressed_parameter_working_set_bytes_peak": decompressed_working_set_peak,
        "warm_cpu_tensor_bytes_peak": streamer.warm.peak,
        "mps_current_allocated_bytes_peak": max(
            mps_peaks[0], stats["mps_current_allocated_bytes_peak"]),
        "mps_driver_allocated_bytes_peak": max(
            mps_peaks[1], stats["mps_driver_allocated_bytes_peak"]),
        "activation_bytes_peak": stats["activation_bytes_peak"],
        "kv_cache_bytes": 0,
        "process_peak_rss_bytes": _rss_bytes(),
        "chunk_promotions": streamer.warm.promotions,
        "chunk_evictions": streamer.warm.evictions,
        "decompressions": stats["decompressions"],
        "pass_records": stats.get("pass_records", []),
    }
    if events is not None:
        stages = {"remote_download": 0.0, "storage_read": 0.0, "decompression": 0.0,
                  "tensor_reconstruction": 0.0, "mps_materialization": 0.0,
                  "transformer_compute": 0.0}
        for event in events:
            if event["stage"] in stages:
                stages[event["stage"]] += event["duration_seconds"]
        supply = [stages[stage] for stage in stages if stage != "transformer_compute"]
        compute = stages["transformer_compute"]
        if mode in {"airllm_style_serial", "modelvm_serial_reused_buffers",
                    "modelvm_serial_no_buffer_reuse"}:
            overlapped = 0.0
            exposed = sum(supply)
        else:
            overlapped = max(supply, default=0.0)
            exposed = max(0.0, stats["parameter_wait_time"] -
                          stages["mps_materialization"])
        predicted = (max(overlapped, compute) + exposed +
                     result["scheduler_overhead_seconds_estimate"])
        result["latency_model"] = {
            "predicted_seconds": predicted,
            "observed_seconds": elapsed,
            "absolute_error_seconds": abs(predicted - elapsed),
            "relative_error_fraction": abs(predicted - elapsed) / total,
            "overlapped_delivery_critical_path_seconds": overlapped,
            "unhidden_parameter_stall_seconds_estimate": exposed,
            "compute_seconds": compute,
            "scheduler_seconds_estimate": result["scheduler_overhead_seconds_estimate"],
        }
        remote_exposed = _exposed_stage_wait(events, {"remote_download"})
        decode_exposed = _exposed_stage_wait(events, {"decompression"})
        result["remote_wait_ms"] = remote_exposed * 1000
        result["decompression_wait_ms"] = decode_exposed * 1000
        result["remote_wait_fraction"] = remote_exposed / total
        result["decompression_wait_fraction"] = decode_exposed / total
    return result


def _rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system() == "Darwin" else value * 1024)


def _load_all(streamer, operations):
    result = {}
    for op in operations:
        result.update(streamer.decode_operation(streamer.read_operation(op, 0))[2])
    return result


def _operation_bytes(streamer, op):
    return sum(streamer.specs[name]["original_size"] for name in op.parameters)


def _lookup_hot_parameters(runner, operation, stats, log, pass_index):
    started = time.perf_counter()
    found = runner.hot_cache.get_many(operation.parameters)
    ended = time.perf_counter()
    for name, tensor in found.items():
        stats["hierarchy_accesses"]["HOT_HIT"] += 1
        size = tensor.numel() * tensor.element_size()
        stats["hierarchy_bytes"]["HOT_HIT"] += size
        log.add("hot_cache_hit", operation.name, started, ended,
                tensor=name, tensor_bytes=size, pass_index=pass_index,
                residency_transition="HOT_MPS->compute")
    return found


def _run_serial(streamer, runner, operations, passes, log, stats,
                window_budget_bytes: int | None = None):
    latencies, mps_peaks = [], [0, 0]
    started = time.perf_counter()
    expected = None
    for pass_index in range(passes):
        one = time.perf_counter()
        runner.reset()
        pass_before = {key: stats.get(key, 0) for key in (
            "remote_bytes", "remote_requests", "decompressions", "parameter_wait_time")}
        before_access = dict(stats["hierarchy_accesses"])
        for op in operations:
            active_bytes = _operation_bytes(streamer, op)
            if window_budget_bytes is not None and active_bytes > window_budget_bytes:
                raise MemoryError(f"operation {op.name} needs {active_bytes} bytes, "
                                  f"window budget is {window_budget_bytes}")
            mps_hot = _lookup_hot_parameters(runner, op, stats, log, pass_index)
            delivery = time.perf_counter()
            prepared = streamer.decode_operation(streamer.read_operation(
                op, pass_index, skip_parameters=mps_hot))
            delivery_end = time.perf_counter()
            stats["parameter_wait_time"] += delivery_end - delivery
            log.add("parameter_wait", op.name, delivery, delivery_end,
                    pass_index=pass_index, reason="serial parameter delivery")
            before = stats["materialize_seconds"]
            runner.execute(op, prepared[2], log, pass_index, stats, preloaded_mps=mps_hot)
            stats["parameter_wait_time"] += stats["materialize_seconds"] - before
            stats["warm_to_hot_wait_seconds"] += stats["materialize_seconds"] - before
            del prepared
            mps, driver = _mps_memory(runner.device)
            if mps is not None:
                mps_peaks[0] = max(mps_peaks[0], mps)
                mps_peaks[1] = max(mps_peaks[1], driver)
        output = runner.output()
        if expected is None:
            expected = output
        else:
            torch.testing.assert_close(output, expected, rtol=1e-3, atol=1e-3)
        latencies.append(time.perf_counter() - one)
        stats.setdefault("pass_records", []).append({
            "pass": pass_index + 1, "latency_seconds": latencies[-1],
            "remote_bytes": stats["remote_bytes"] - pass_before["remote_bytes"],
            "remote_requests": stats["remote_requests"] - pass_before["remote_requests"],
            "decompressions": stats["decompressions"] - pass_before["decompressions"],
            "parameter_wait_seconds": stats["parameter_wait_time"] - pass_before["parameter_wait_time"],
            "parameter_wait_fraction": (stats["parameter_wait_time"] - pass_before["parameter_wait_time"])
                                       / max(latencies[-1], 1e-12),
            "source_accesses": {k: stats["hierarchy_accesses"][k] - before_access[k]
                                 for k in before_access},
        })
    return time.perf_counter() - started, latencies, mps_peaks, expected


def _run_pipeline(streamer, runner, operations, passes, distance, log, stats,
                  window_budget_bytes: int):
    if distance == 0:
        return _run_serial(streamer, runner, operations, passes, log, stats,
                           window_budget_bytes)
    read_q, ready_q = queue.Queue(distance + 1), queue.Queue(distance + 1)
    sentinel = object()
    permits = threading.BoundedSemaphore(distance + 1)
    budget_condition = threading.Condition()
    active_parameter_bytes = 0
    errors = []

    def reader():
        nonlocal active_parameter_bytes
        try:
            for pass_index in range(passes):
                for op in operations:
                    size = _operation_bytes(streamer, op)
                    if size > window_budget_bytes:
                        raise MemoryError(f"operation {op.name} needs {size} bytes, "
                                          f"window budget is {window_budget_bytes}")
                    permits.acquire()
                    with budget_condition:
                        wait_begin = time.perf_counter()
                        while active_parameter_bytes + size > window_budget_bytes:
                            budget_condition.wait()
                        wait_end = time.perf_counter()
                        stats["scheduler_wait_seconds"] += wait_end - wait_begin
                        active_parameter_bytes += size
                        stats["hot_parameter_window_bytes_peak"] = max(
                            stats["hot_parameter_window_bytes_peak"], active_parameter_bytes)
                    mps_hot = _lookup_hot_parameters(runner, op, stats, log, pass_index)
                    ready_q_item = streamer.read_operation(
                        op, pass_index, skip_parameters=mps_hot)
                    log.add("residency_transition", op.name, time.perf_counter(),
                            time.perf_counter(), pass_index=pass_index,
                            transition="cold/warm->prefetch-window",
                            parameter_bytes=size)
                    read_q.put((ready_q_item, mps_hot))
        except BaseException as exc:
            errors.append(exc)
        finally:
            read_q.put(sentinel)

    def decoder():
        try:
            while True:
                payload = read_q.get()
                if payload is sentinel:
                    ready_q.put(sentinel)
                    return
                read_payload, mps_hot = payload
                ready_q.put((streamer.decode_operation(read_payload), mps_hot))
        except BaseException as exc:
            errors.append(exc)
            ready_q.put(sentinel)

    log.start = time.perf_counter()
    started = log.start
    latencies, mps_peaks = [], [0, 0]
    ends_by_pass = [None] * passes
    begins_by_pass = [None] * passes
    reader_thread = threading.Thread(target=reader, name="modelvm-storage", daemon=True)
    decoder_thread = threading.Thread(target=decoder, name="modelvm-decompress", daemon=True)
    reader_thread.start()
    decoder_thread.start()
    expected = None
    for pass_index in range(passes):
        begins_by_pass[pass_index] = time.perf_counter()
        runner.reset()
        for op in operations:
            wait = time.perf_counter()
            prepared = ready_q.get()
            wait_end = time.perf_counter()
            stats["parameter_wait_time"] += wait_end - wait
            log.add("parameter_wait", op.name, wait, wait_end,
                    pass_index=pass_index, reason="pipeline readiness")
            if prepared is sentinel:
                errors.append(RuntimeError("pipeline ended before all operations were ready"))
                break
            decoded, mps_hot = prepared
            _, actual_pass, weights = decoded
            if actual_pass != pass_index or decoded[0].name != op.name:
                errors.append(RuntimeError("out-of-order parameter operation"))
                break
            before = stats["materialize_seconds"]
            runner.execute(op, weights, log, pass_index, stats, preloaded_mps=mps_hot)
            stats["parameter_wait_time"] += stats["materialize_seconds"] - before
            stats["warm_to_hot_wait_seconds"] += stats["materialize_seconds"] - before
            permits.release()
            with budget_condition:
                active_parameter_bytes -= _operation_bytes(streamer, op)
                budget_condition.notify_all()
            mps, driver = _mps_memory(runner.device)
            if mps is not None:
                mps_peaks[0] = max(mps_peaks[0], mps)
                mps_peaks[1] = max(mps_peaks[1], driver)
        output = runner.output()
        if expected is None:
            expected = output
        else:
            torch.testing.assert_close(output, expected, rtol=1e-3, atol=1e-3)
        ends_by_pass[pass_index] = time.perf_counter()
    reader_thread.join()
    decoder_thread.join()
    if errors:
        raise errors[0]
    elapsed = time.perf_counter() - started
    latencies = [ends_by_pass[i] - begins_by_pass[i] for i in range(passes)]
    return elapsed, latencies, mps_peaks, expected


def _ordinary_resident_forward(x, weights, hidden):
    heads = hidden // 64
    head_dim = hidden // heads
    normed = _rms_norm(x, weights["norm1.weight"])
    q, k, v = (F.linear(normed, weights[f"{key}.weight"]) for key in ("q", "k", "v"))
    q = q.reshape(1, x.shape[1], heads, head_dim).transpose(1, 2)
    k = k.reshape(1, x.shape[1], heads, head_dim).transpose(1, 2)
    v = v.reshape(1, x.shape[1], heads, head_dim).transpose(1, 2)
    mask = torch.triu(torch.ones(x.shape[1], x.shape[1], device=x.device,
                                 dtype=torch.bool), diagonal=1)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / head_dim**0.5
    scores = scores.masked_fill(mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1).to(v.dtype)
    attended = torch.matmul(attn, v).transpose(1, 2).reshape_as(x)
    hidden_state = x + F.linear(attended, weights["o.weight"])
    normed = _rms_norm(hidden_state, weights["norm2.weight"])
    mlp = F.linear(F.silu(F.linear(normed, weights["gate.weight"])) *
                   F.linear(normed, weights["up.weight"]), weights["down.weight"])
    return hidden_state + mlp


def _run_resident(path, runner, operations, passes, events, stats, model_bytes,
                  compressed_bytes, no_cache_reads=True):
    streamer = PackedTensorStreamer(path, 0, events, stats)
    streamer.no_cache_reads = no_cache_reads
    startup = time.perf_counter()
    cpu = _load_all(streamer, operations)
    weights = {}
    materialize_begin = time.perf_counter()
    for name, tensor in cpu.items():
        began = time.perf_counter()
        weights[name] = tensor.to(runner.device)
        ended = time.perf_counter()
        stats["materialize_seconds"] += ended - began
        events.add("mps_materialization", "resident_load", began, ended,
                   tensor=name, tensor_bytes=tensor.numel() * tensor.element_size(),
                   method="fresh_to")
    if runner.device.type == "mps":
        torch.mps.synchronize()
    stats["startup_materialize_seconds"] = time.perf_counter() - materialize_begin
    startup_seconds = time.perf_counter() - startup
    latencies = []
    mps_peaks = [0, 0]
    expected = None
    for pass_index in range(passes):
        began = time.perf_counter()
        result = _ordinary_resident_forward(runner.input_device, weights, runner.hidden)
        if runner.device.type == "mps":
            torch.mps.synchronize()
        latencies.append(time.perf_counter() - began)
        stats["activation_bytes_peak"] = max(
            stats["activation_bytes_peak"], runner.activation_bytes_estimate())
        current, driver = _mps_memory(runner.device)
        if current is not None:
            stats["mps_current_allocated_bytes_peak"] = max(
                stats["mps_current_allocated_bytes_peak"], current)
            stats["mps_driver_allocated_bytes_peak"] = max(
                stats["mps_driver_allocated_bytes_peak"], driver)
        if expected is None:
            expected = result.detach().to("cpu")
        else:
            torch.testing.assert_close(result.detach().to("cpu"), expected,
                                       rtol=1e-3, atol=1e-3)
        mps, driver = _mps_memory(runner.device)
        if mps is not None:
            mps_peaks[0] = max(mps_peaks[0], mps)
            mps_peaks[1] = max(mps_peaks[1], driver)
    elapsed = sum(latencies)
    stats["compute_seconds"] = elapsed
    return streamer, elapsed, latencies, mps_peaks, expected, startup_seconds


def _run_airllm_layer_serial(path, runner, operations, passes, events, stats,
                            model_bytes, compressed_bytes, no_cache_reads=True):
    """Read and execute one complete transformer block (one decoder layer) at a time."""
    streamer = PackedTensorStreamer(path, 0, events, stats, hot_bytes=model_bytes)
    streamer.no_cache_reads = no_cache_reads
    latencies, mps_peaks = [], [0, 0]
    started = time.perf_counter()
    expected = None
    for pass_index in range(passes):
        pass_start = time.perf_counter()
        cpu_weights = {}
        delivery_start = time.perf_counter()
        for operation in operations:
            cpu_weights.update(streamer.decode_operation(
                streamer.read_operation(operation, pass_index))[2])
        stats["parameter_wait_time"] += time.perf_counter() - delivery_start
        weights = {}
        materialize_before = stats["materialize_seconds"]
        for name, tensor in cpu_weights.items():
            began = time.perf_counter()
            weights[name] = tensor.to(runner.device)
            if runner.device.type == "mps":
                torch.mps.synchronize()
            ended = time.perf_counter()
            stats["materialize_seconds"] += ended - began
            events.add("mps_materialization", "block_layer", began, ended,
                       tensor=name, tensor_bytes=tensor.numel() * tensor.element_size(),
                       pass_index=pass_index, method="fresh_to")
            events.add("residency_transition", "block_layer", ended, ended,
                       tensor=name, pass_index=pass_index,
                       transition="CPU->MPS active")
        stats["parameter_wait_time"] += stats["materialize_seconds"] - materialize_before
        began = time.perf_counter()
        result = _ordinary_resident_forward(runner.input_device, weights, runner.hidden)
        if runner.device.type == "mps":
            torch.mps.synchronize()
        ended = time.perf_counter()
        stats["compute_seconds"] += ended - began
        events.add("transformer_compute", "block_layer", began, ended,
                   pass_index=pass_index)
        stats["active_cpu_parameter_bytes_peak"] = max(
            stats["active_cpu_parameter_bytes_peak"], model_bytes)
        stats["active_mps_parameter_bytes_peak"] = max(
            stats["active_mps_parameter_bytes_peak"], model_bytes)
        stats["activation_bytes_peak"] = max(
            stats["activation_bytes_peak"], runner.activation_bytes_estimate())
        current, driver = _mps_memory(runner.device)
        if current is not None:
            mps_peaks[0] = max(mps_peaks[0], current)
            mps_peaks[1] = max(mps_peaks[1], driver)
        for name, tensor in weights.items():
            events.add("residency_transition", "block_layer", ended, ended,
                       tensor=name, pass_index=pass_index,
                       transition="MPS active->layer-evicted",
                       tensor_bytes=tensor.numel() * tensor.element_size())
        cpu_result = result.detach().to("cpu")
        if expected is None:
            expected = cpu_result
        else:
            torch.testing.assert_close(cpu_result, expected, rtol=1e-3, atol=1e-3)
        latencies.append(time.perf_counter() - pass_start)
        del cpu_weights, weights
    return time.perf_counter() - started, latencies, mps_peaks, expected, streamer


def _write_timeline(events: list[dict], destination: Path):
    rows = ["remote_download", "storage_read", "decompression", "tensor_reconstruction",
            "warm_cache_hit", "hot_cache_hit", "mps_materialization",
            "parameter_wait", "transformer_compute"]
    colors = {"remote_download": "#af7aa1", "storage_read": "#4e79a7", "decompression": "#f28e2b",
              "tensor_reconstruction": "#e15759", "mps_materialization": "#76b7b2",
              "transformer_compute": "#59a14f", "warm_cache_hit": "#edc948",
              "hot_cache_hit": "#ff9da7", "parameter_wait": "#bab0ac"}
    filtered = [event for event in events if event["stage"] in rows and event.get("pass_index", 0) < 2]
    end = max((item["end_seconds"] for item in filtered), default=1.0)
    width, left, top, row_height = 1100, 190, 44, 50
    scale = (width - left - 24) / max(end, 1e-9)
    height = top + len(rows) * row_height + 30
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                '<rect width="100%" height="100%" fill="#ffffff"/>',
                '<style>text{font:13px sans-serif;fill:#222}.label{font-weight:bold}</style>',
                '<text x="18" y="24" class="label">Measured transformer parameter delivery and compute timeline (first two passes)</text>']
    for row, stage in enumerate(rows):
        y = top + row * row_height
        elements.append(f'<text x="12" y="{y+17}">{stage.replace("_", " ")}</text>')
        elements.append(f'<line x1="{left}" y1="{y+23}" x2="{width-12}" y2="{y+23}" stroke="#ddd"/>')
        for event in filtered:
            if event["stage"] != stage:
                continue
            x = left + event["start_seconds"] * scale
            w = max(1.0, event["duration_seconds"] * scale)
            elements.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="19" rx="3" fill="{colors[stage]}"><title>{event["operation"]} {event.get("chunk_id", event.get("tensor", ""))}: {event["duration_seconds"]*1000:.3f} ms; {event["thread"]}</title></rect>')
    elements.append(f'<text x="{left}" y="{height-8}">0 ms</text><text x="{width-74}" y="{height-8}">{end*1000:.1f} ms</text>')
    elements.append("</svg>")
    destination.write_text("\n".join(elements) + "\n")


def _delivery_slack(events):
    grouped: dict[tuple[int, str], dict[str, float]] = {}
    stage_map = {"remote_download": "read", "storage_read": "read", "decompression": "decompress",
                 "tensor_reconstruction": "reconstruct",
                 "mps_materialization": "materialize",
                 "transformer_compute": "compute"}
    for event in events:
        stage = stage_map.get(event["stage"])
        if stage:
            key = (event.get("pass_index", 0), event["operation"])
            grouped.setdefault(key, {}).setdefault(stage, 0.0)
            grouped[key][stage] += event["duration_seconds"]
    rows = []
    for (pass_index, operation), stages in grouped.items():
        delivery = sum(stages.get(key, 0.0) for key in
                       ("read", "decompress", "reconstruct", "materialize"))
        compute = stages.get("compute", 0.0)
        rows.append({"pass_index": pass_index, "operation": operation,
                     "compute_seconds": compute,
                     "read_seconds": stages.get("read", 0.0),
                     "decompression_seconds": stages.get("decompress", 0.0),
                     "materialization_seconds": stages.get("materialize", 0.0),
                     "delivery_slack_seconds": compute - delivery})
    return rows


def _overlap_summary(events):
    """Count measured intervals where delivery stages overlap MPS compute."""
    delivery = ("remote_download", "storage_read", "decompression", "tensor_reconstruction")
    compute = [event for event in events
               if event["stage"] == "transformer_compute"]
    result = {}
    for stage in delivery:
        intervals = [event for event in events if event["stage"] == stage]
        pairs = [(left, right) for left in intervals for right in compute
                 if left["start_seconds"] < right["end_seconds"]
                 and right["start_seconds"] < left["end_seconds"]]
        result[stage] = {
            "overlapping_interval_pairs": len(pairs),
            "overlap_seconds_union_estimate": _interval_intersection_union(pairs),
        }
    return result


def _interval_intersection_union(pairs):
    intersections = sorted((max(a["start_seconds"], b["start_seconds"]),
                            min(a["end_seconds"], b["end_seconds"]))
                           for a, b in pairs)
    merged = []
    for start, end in intersections:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return sum(end - start for start, end in merged)


def _exposed_stage_wait(events, stages):
    waits = [e for e in events if e["stage"] == "parameter_wait"]
    work = [e for e in events if e["stage"] in stages]
    return _interval_intersection_union([
        (wait, item) for wait in waits for item in work
        if wait["start_seconds"] < item["end_seconds"]
        and item["start_seconds"] < wait["end_seconds"]])


def _linear_fit(xs, ys):
    x_mean, y_mean = statistics.mean(xs), statistics.mean(ys)
    denominator = sum((value - x_mean) ** 2 for value in xs)
    slope = (sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) /
             denominator if denominator else 0.0)
    return y_mean - slope * x_mean, slope


def benchmark_mps_transfers(output_dir: Path, device: str = "auto", repeats: int = 5):
    """Measure fresh placement and preallocated copy over a size sweep."""
    available = torch.backends.mps.is_available()
    if device == "cpu" or not available:
        result = {"available": False, "reason": "MPS unavailable in this process"}
        (output_dir / "mps_transfer_results.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    sizes_mib = (1, 4, 16, 32, 64, 128, 256)
    rows = []
    for size_mib in sizes_mib:
        source = torch.empty(size_mib * 1024 * 1024 // 2, dtype=torch.float16)
        source.normal_()
        destination = torch.empty(source.shape, dtype=source.dtype, device="mps")
        alloc_times, reuse_times = [], []
        for iteration in range(repeats + 1):
            began = time.perf_counter()
            target = source.to("mps")
            torch.mps.synchronize()
            alloc_elapsed = time.perf_counter() - began
            del target
            began = time.perf_counter()
            destination.copy_(source)
            torch.mps.synchronize()
            reuse_elapsed = time.perf_counter() - began
            if iteration > 0:  # discard first iteration after MPS warm-up
                alloc_times.append(alloc_elapsed)
                reuse_times.append(reuse_elapsed)
        size_bytes = size_mib * 1024 * 1024
        rows.append({
            "size_mib": size_mib,
            "fresh_to_median_seconds": statistics.median(alloc_times),
            "reused_copy_median_seconds": statistics.median(reuse_times),
            "fresh_to_effective_GBps": size_bytes / statistics.median(alloc_times) / 1e9,
            "reused_copy_effective_GBps": size_bytes / statistics.median(reuse_times) / 1e9,
        })
    byte_sizes = [row["size_mib"] * 1024 * 1024 for row in rows]
    fresh_overhead, fresh_s_per_byte = _linear_fit(
        byte_sizes, [row["fresh_to_median_seconds"] for row in rows])
    reuse_overhead, reuse_s_per_byte = _linear_fit(
        byte_sizes, [row["reused_copy_median_seconds"] for row in rows])
    result = {
        "available": True,
        "torch_version": torch.__version__,
        "repeats_after_one_warmup": repeats,
        "fresh_to_fit_fixed_overhead_seconds": fresh_overhead,
        "fresh_to_fit_bandwidth_GBps": 1 / fresh_s_per_byte / 1e9,
        "reused_copy_fit_fixed_overhead_seconds": reuse_overhead,
        "reused_copy_fit_bandwidth_GBps": 1 / reuse_s_per_byte / 1e9,
        "rows": rows,
    }
    (output_dir / "mps_transfer_results.json").write_text(json.dumps(result, indent=2) + "\n")
    with (output_dir / "mps_transfer_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result


def benchmark_real_weight_codecs(hidden: int, output_dir: Path,
                                 storage_gbps: float, repeats: int = 2):
    weights = make_block_weights(hidden)
    payload = b"".join(_tensor_bytes(tensor) for tensor in weights.values())
    rows = benchmark_payload(payload, storage_bandwidth_gbps=storage_gbps,
                              repeats=repeats)
    for row in rows:
        row["source"] = "initialized transformer block weights"
        row["hidden_size"] = hidden
        row["storage_bandwidth_GBps_measured"] = storage_gbps
    (output_dir / "real_weight_codec_results.json").write_text(
        json.dumps(rows, indent=2) + "\n")
    if rows:
        with (output_dir / "real_weight_codec_results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def benchmark_scale(hidden: int, *, passes: int = 3, warm_bytes: int = 0,
                    prefetch_distance: int = 1, chunk_bytes: int = 8 * 1024 * 1024,
                    device: str = "auto", output_dir: Path = Path("results/transformer"),
                    window_bytes: int = 256 * 1024 * 1024, no_cache_reads: bool = True,
                    mode_filter: set[str] | None = None):
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but torch.backends.mps.is_available() is false")
    torch_device = torch.device(device)
    weights = make_block_weights(hidden)
    operations = _operations()
    model_bytes = sum(t.numel() * t.element_size() for t in weights.values())
    if max(sum(weights[name].numel() * weights[name].element_size()
               for name in op.parameters) for op in operations) > window_bytes:
        raise MemoryError("window budget cannot hold the largest operation's parameters")
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"modelvm-block-{hidden}-") as tmp:
        pack_path = Path(tmp) / "block.mvm"
        manifest_path = pack_state_dict(weights, pack_path,
                                        chunk_size_bytes=chunk_bytes, compression_level=1)
        del weights
        packed = PackedModel(pack_path)
        compressed_bytes = sum(entry["compressed_size"] for entry in packed.manifest["chunks"])
        runner = TransformerBlockRunner(hidden, torch_device)
        rows, event_sets, slack_rows = [], [], []

        # The all-resident path is the compute and numerical reference.
        resident_log, resident_stats = EventLog(), _new_stats()
        resident_streamer, resident_elapsed, resident_latencies, resident_mps, resident_output, startup = _run_resident(
            pack_path, runner, operations, passes, resident_log, resident_stats,
            model_bytes, compressed_bytes, no_cache_reads)
        resident_result = _base_result("fully_resident", hidden, passes, resident_elapsed,
                                       resident_latencies, resident_stats, resident_streamer,
                                       runner, model_bytes, compressed_bytes, resident_mps)
        resident_result["startup_load_and_materialization_seconds"] = startup
        resident_result["parameter_wait_time_seconds"] = 0.0
        resident_result["parameter_wait_fraction"] = 0.0
        resident_result["remote_wait_ms"] = 0.0
        resident_result["local_read_wait_ms"] = 0.0
        resident_result["decompression_wait_ms"] = 0.0
        resident_result["warm_to_hot_wait_ms"] = 0.0
        resident_result["scheduler_wait_ms"] = 0.0
        resident_result["remote_wait_fraction"] = 0.0
        resident_result["decompression_wait_fraction"] = 0.0
        resident_result["total_parameter_wait_fraction"] = 0.0
        resident_result["parameter_accesses_by_level"] = {
            key: 0 for key in ("HOT_HIT", "WARM_HIT", "LOCAL_COMPRESSED_HIT", "REMOTE_MISS")}
        resident_result["parameter_bytes_by_level"] = {
            key: 0 for key in ("HOT_HIT", "WARM_HIT", "LOCAL_COMPRESSED_HIT", "REMOTE_MISS")}
        resident_result["remote_bytes_downloaded"] = 0
        resident_result["remote_requests_for_parameters"] = 0
        resident_result["active_cpu_parameter_bytes_peak"] = model_bytes
        resident_result["active_mps_parameter_bytes_peak"] = model_bytes
        resident_result["active_parameter_working_set_bytes_peak"] = model_bytes * 2
        resident_result["active_decompressed_parameter_working_set_bytes_peak"] = model_bytes
        resident_result["warm_cpu_tensor_bytes_peak"] = 0
        resident_result["activation_bytes_peak_estimate"] = runner.activation_bytes_estimate()
        resident_result["startup_load_and_materialization_seconds"] = startup
        resident_result["startup_cold_storage_bytes"] = resident_stats["cold_bytes"]
        resident_result["startup_decompressed_bytes"] = resident_stats["decompressed_bytes"]
        resident_result["cold_storage_bytes_per_pass"] = 0
        resident_result["decompressed_bytes_per_pass"] = 0
        resident_result["cold_storage_bytes_per_generated_token"] = 0
        resident_result["decompressed_bytes_per_generated_token"] = 0
        resident_result["logical_hot_bytes_per_generated_token"] = model_bytes
        resident_result["storage_bound_lower_limit_seconds_per_pass"] = 0.0
        resident_result["decompression_bound_lower_limit_seconds_per_pass"] = 0.0
        resident_result["cold_chunk_miss_rate"] = 0.0
        resident_result["bytes_moved_per_generated_token"] = model_bytes
        rows.append(resident_result)
        del resident_streamer

        reference = resident_output
        if mode_filter is None or "airllm_style_serial" in mode_filter:
            layer_log, layer_stats = EventLog(), _new_stats()
            layer_log.start = time.perf_counter()
            layer_elapsed, layer_latencies, layer_mps, layer_output, layer_streamer = (
                _run_airllm_layer_serial(
                    pack_path, runner, operations, passes, layer_log, layer_stats,
                    model_bytes, compressed_bytes, no_cache_reads))
            torch.testing.assert_close(layer_output, reference, rtol=1e-3, atol=1e-3)
            layer_result = _base_result(
                "airllm_style_serial", hidden, passes, layer_elapsed,
                layer_latencies, layer_stats, layer_streamer, runner,
                model_bytes, compressed_bytes, layer_mps, layer_log.events)
            layer_result.update({"warm_cache_budget_bytes": 0,
                                 "prefetch_distance_operations": 0,
                                 "window_budget_bytes": window_bytes,
                                 "hot_chunk_cache_budget_bytes": model_bytes,
                                 "same_output_as_resident": True,
                                 "mps_available": torch.backends.mps.is_available()})
            rows.append(layer_result)
            event_sets.append(("airllm_style_serial", layer_log.events))
            slack_rows.extend({"mode": "airllm_style_serial", **row}
                              for row in _delivery_slack(layer_log.events))

        for mode, distance, cache_budget, reuse_buffers in (
            ("modelvm_pipeline", prefetch_distance, 0, False),
            ("modelvm_pipeline_warm", prefetch_distance, warm_bytes, False),
            ("modelvm_serial_no_buffer_reuse", 0, 0, False),
            ("modelvm_serial_reused_buffers", 0, 0, True),
        ):
            if mode_filter is not None and mode not in mode_filter:
                continue
            log, stats = EventLog(), _new_stats()
            log.start = time.perf_counter()
            largest_chunk_bytes = max(
                (int(entry["decompressed_size"]) for entry in packed.manifest["chunks"]),
                default=0)
            hot_budget_bytes = (min(largest_chunk_bytes, window_bytes // 4)
                                if mode in {"modelvm_pipeline", "modelvm_pipeline_warm"}
                                else 0)
            streamer = PackedTensorStreamer(pack_path, cache_budget, log, stats,
                                            hot_bytes=hot_budget_bytes,
                                            reuse_cpu_buffers=reuse_buffers)
            streamer.no_cache_reads = no_cache_reads
            runner.reuse_mps_buffers = reuse_buffers
            if distance == 0:
                elapsed, latencies, mps_peaks, output = _run_serial(
                    streamer, runner, operations, passes, log, stats,
                    window_bytes - hot_budget_bytes)
            else:
                elapsed, latencies, mps_peaks, output = _run_pipeline(
                    streamer, runner, operations, passes, distance, log, stats,
                    window_bytes - hot_budget_bytes)
            runner.reuse_mps_buffers = False
            torch.testing.assert_close(output, reference, rtol=1e-3, atol=1e-3)
            result = _base_result(mode, hidden, passes, elapsed, latencies, stats,
                                  streamer, runner, model_bytes, compressed_bytes,
                                  mps_peaks, log.events)
            result.update({"warm_cache_budget_bytes": cache_budget,
                           "prefetch_distance_operations": distance,
                           "window_budget_bytes": window_bytes,
                           "hot_chunk_cache_budget_bytes": hot_budget_bytes,
                           "cpu_buffer_reuse": reuse_buffers,
                           "mps_buffer_reuse": reuse_buffers and runner.device.type == "mps",
                           "same_output_as_resident": True,
                           "mps_available": torch.backends.mps.is_available()})
            result["measured_pipeline_overlap"] = _overlap_summary(log.events)
            rows.append(result)
            event_sets.append((mode, log.events))
            slack_rows.extend({"mode": mode, **row} for row in _delivery_slack(log.events))

        timeline_mode, timeline_events = next(
            ((mode, events) for mode, events in event_sets
             if mode == "modelvm_pipeline"), ("none", []))
        if timeline_events:
            (output_dir / f"timeline_h{hidden}.json").write_text(
                json.dumps(timeline_events, indent=2) + "\n")
            _write_timeline(timeline_events, output_dir / f"timeline_h{hidden}.svg")
        (output_dir / f"delivery_slack_h{hidden}.json").write_text(
            json.dumps(slack_rows, indent=2) + "\n")
        result_path = output_dir / f"block_h{hidden}.json"
        result_path.write_text(json.dumps(rows, indent=2) + "\n")
        with (output_dir / f"block_h{hidden}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted({
                key for row in rows for key in row
            }))
            writer.writeheader()
            writer.writerows(rows)
        return rows, pack_path


def _run_sweep(hidden, mode, values, output_dir, device, passes=2,
               chunk_bytes=8 * 1024 * 1024):
    """Execute parameter sweeps; separate temporary packs preserve the MVM format."""
    rows = []
    for value in values:
        if mode == "prefetch_distance":
            distance, warm_bytes, window = value, 0, 256 * 1024 * 1024
            mode_filter = {"modelvm_pipeline"}
        elif mode == "warm_cache":
            distance, warm_bytes, window = 1, value * 1024 * 1024, 256 * 1024 * 1024
            mode_filter = {"modelvm_pipeline_warm"}
        else:
            distance, warm_bytes, window = 4, 0, value * 1024 * 1024
            mode_filter = {"modelvm_pipeline"}
        case_dir = output_dir / f"{mode}_h{hidden}_{value}"
        try:
            result, _ = benchmark_scale(hidden, passes=passes, warm_bytes=warm_bytes,
                                        prefetch_distance=distance, device=device,
                                        output_dir=case_dir,
                                        window_bytes=window,
                                        chunk_bytes=chunk_bytes,
                                        mode_filter=mode_filter)
            for row in result[1:]:
                row["sweep_type"] = mode
                row["sweep_value"] = value
                rows.append(row)
        except MemoryError as exc:
            rows.append({"mode": "skipped", "hidden_size": hidden,
                         "sweep_type": mode, "sweep_value": value,
                         "skip_reason": str(exc)})
    return rows


def _window_pareto_frontier(rows):
    frontier = []
    windows = [row for row in rows
               if row.get("sweep_type") == "window_bytes"
               and "block_passes_per_second" in row
               and "active_decompressed_parameter_working_set_bytes_peak" in row]
    for hidden in sorted({row["hidden_size"] for row in windows}):
        group = [row for row in windows if row["hidden_size"] == hidden]
        for candidate in group:
            memory = candidate["active_decompressed_parameter_working_set_bytes_peak"]
            speed = candidate["block_passes_per_second"]
            dominated = any(
                other["active_decompressed_parameter_working_set_bytes_peak"] <= memory
                and other["block_passes_per_second"] >= speed
                and (other["active_decompressed_parameter_working_set_bytes_peak"] < memory
                     or other["block_passes_per_second"] > speed)
                for other in group if other is not candidate)
            if not dominated:
                frontier.append(candidate)
    return frontier


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scales", nargs="+", type=int, default=[512, 1024, 2048])
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--chunk-mb", type=int, default=8)
    parser.add_argument("--window-mb", type=int, default=256)
    parser.add_argument("--warm-cache-mb", type=int, default=256)
    parser.add_argument("--output-dir", type=Path, default=Path("results/transformer"))
    parser.add_argument("--skip-sweeps", action="store_true")
    parser.add_argument("--sweep-only", action="store_true",
                        help="run the configured sweeps without repeating base, codec, or copy benchmarks")
    parser.add_argument("--transfer-only", action="store_true",
                        help="run only the CPU-to-MPS placement size sweep")
    parser.add_argument("--mps-repeats", type=int, default=15)
    parser.add_argument("--allow-page-cache", action="store_true")
    args = parser.parse_args(argv)
    if args.transfer_only:
        print(json.dumps(benchmark_mps_transfers(
            args.output_dir, args.device, repeats=args.mps_repeats), indent=2))
        return
    outputs = []
    if not args.sweep_only:
        for hidden in args.scales:
            rows, _ = benchmark_scale(hidden, passes=args.passes,
                                      warm_bytes=args.warm_cache_mb * 1024 * 1024,
                                      chunk_bytes=args.chunk_mb * 1024 * 1024,
                                      window_bytes=args.window_mb * 1024 * 1024,
                                      device=args.device, output_dir=args.output_dir,
                                      no_cache_reads=not args.allow_page_cache)
            outputs.extend(rows)
        small_hidden = min(args.scales)
        codec_storage_rate = next((row["measured_storage_GBps"] for row in outputs
                                   if row["mode"] == "airllm_style_serial"
                                   and row["measured_storage_GBps"]), 1.0)
        benchmark_real_weight_codecs(small_hidden, args.output_dir,
                                     codec_storage_rate)
        benchmark_mps_transfers(args.output_dir, args.device, repeats=args.mps_repeats)
    if not args.skip_sweeps:
        sweep_rows = []
        sweep_rows += _run_sweep(args.scales[0], "prefetch_distance", range(5),
                                 args.output_dir, args.device,
                                 chunk_bytes=args.chunk_mb * 1024 * 1024)
        for hidden in args.scales:
            sweep_rows += _run_sweep(hidden, "window_bytes",
                                     [16, 32, 64, 128, 256], args.output_dir,
                                     args.device,
                                     chunk_bytes=args.chunk_mb * 1024 * 1024)
        sweep_hidden = max(args.scales)
        sweep_rows += _run_sweep(sweep_hidden, "warm_cache",
                                 [0, 64, 128, 256, 512], args.output_dir,
                                 args.device,
                                 chunk_bytes=args.chunk_mb * 1024 * 1024)
        with (args.output_dir / "sweeps.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted({key for row in sweep_rows for key in row}))
            writer.writeheader()
            writer.writerows(sweep_rows)
        (args.output_dir / "sweeps.json").write_text(json.dumps(sweep_rows, indent=2) + "\n")
        (args.output_dir / "window_pareto_frontier.json").write_text(
            json.dumps(_window_pareto_frontier(sweep_rows), indent=2) + "\n")
    if outputs:
        print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
