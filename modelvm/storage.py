"""Cold storage backends and a bounded, verified Level 1 remote cache."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ColdStore(ABC):
    """Source of immutable compressed ModelVM chunks."""
    @abstractmethod
    def contains(self, chunk_id: str) -> bool: ...

    @abstractmethod
    def get_chunk(self, chunk_id: str, metadata: dict[str, Any] | None = None) -> bytes: ...

    def get_chunk_with_source(self, chunk_id: str, metadata: dict[str, Any] | None = None):
        started = time.perf_counter()
        data = self.get_chunk(chunk_id, metadata)
        return data, "LOCAL_COMPRESSED_HIT", time.perf_counter() - started, 0.0

    def prefetch(self, chunk_ids: Iterable[str]) -> list[concurrent.futures.Future]:
        return []

    def stat(self, chunk_id: str) -> dict[str, Any]:
        return {"chunk_id": chunk_id, "exists": self.contains(chunk_id)}


class FileColdStore(ColdStore):
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def contains(self, chunk_id: str) -> bool:
        return any(c.get("id") == chunk_id and (self.root / c["file"]).is_file()
                   for c in self._manifest_chunks())

    def _manifest_chunks(self) -> list[dict[str, Any]]:
        try:
            return json.loads((self.root / "manifest.json").read_text())["chunks"]
        except (OSError, ValueError, KeyError):
            return []

    def get_chunk(self, chunk_id: str, metadata: dict[str, Any] | None = None) -> bytes:
        return self.get_chunk_profiled(chunk_id, metadata)[0]

    def get_chunk_profiled(self, chunk_id: str,
                           metadata: dict[str, Any] | None = None) -> tuple[bytes, dict[str, float]]:
        if metadata is None:
            metadata = next((c for c in self._manifest_chunks() if c.get("id") == chunk_id), None)
        if metadata is None:
            raise KeyError(f"Unknown chunk: {chunk_id}")
        path = self.root / metadata["file"]
        started = time.perf_counter()
        stream = path.open("rb")
        opened = time.perf_counter()
        with stream:
            data = stream.read()
        ended = time.perf_counter()
        return data, {"file_open_seconds": opened-started,
                      "file_read_body_seconds": ended-opened,
                      "file_open_start": started, "file_open_end": opened,
                      "file_read_start": opened, "file_read_end": ended}


class RemoteHTTPStore(ColdStore):
    """HTTP manifest and one-file-per-chunk source. Only static model bytes are requested."""
    def __init__(self, manifest_url: str, *, timeout: float = 30.0, retries: int = 2,
                 offline: bool = False, manifest_cache: str | Path | None = None):
        self.manifest_url, self.timeout, self.retries = manifest_url, timeout, retries
        self.offline = offline
        self._lock = threading.Lock()
        self.metrics: dict[str, float | int] = {
            "remote_requests": 0, "remote_bytes_downloaded": 0, "remote_duration_seconds": 0.0,
            "time_to_first_byte_seconds": 0.0, "remote_failures": 0,
        }
        if offline:
            if manifest_cache is None or not Path(manifest_cache).is_file():
                raise FileNotFoundError("Offline mode requires a cached manifest")
            raw = Path(manifest_cache).read_bytes()
        else:
            raw = self._request(manifest_url)
            if manifest_cache is not None:
                p = Path(manifest_cache)
                p.parent.mkdir(parents=True, exist_ok=True)
                _atomic_write(p, raw)
        try:
            self.manifest = json.loads(raw)
            self._validate_manifest(self.manifest)
        except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid remote ModelVM manifest: {exc}") from exc
        self.manifest_hash = sha256(raw)
        self.model_id = str(self.manifest.get("model_id") or self.manifest_hash[:24])
        self.base_url = manifest_url.rsplit("/", 1)[0] + "/"
        self._chunks = {c["id"]: c for c in self.manifest["chunks"]}

    @staticmethod
    def _validate_manifest(manifest: dict[str, Any]) -> None:
        if manifest.get("format") != "modelvm" or manifest.get("format_version") != 1:
            raise ValueError("unsupported format/version")
        if not isinstance(manifest.get("chunks"), list) or not isinstance(manifest.get("tensors"), dict):
            raise ValueError("chunks and tensors are required")
        ids = set()
        for c in manifest["chunks"]:
            if not isinstance(c, dict) or not isinstance(c.get("id"), str):
                raise ValueError("malformed chunk entry")
            if c["id"] in ids: raise ValueError("duplicate chunk id")
            ids.add(c["id"])
            if not isinstance(c.get("compressed_size"), int) or c["compressed_size"] < 0:
                raise ValueError(f"invalid compressed size for {c['id']}")
            if not isinstance(c.get("decompressed_size"), int) or c["decompressed_size"] < 0:
                raise ValueError(f"invalid decompressed size for {c['id']}")
            if not isinstance(c.get("compressed_sha256"), str) or len(c["compressed_sha256"]) != 64:
                raise ValueError(f"compressed_sha256 required for {c['id']}")
            rel = c.get("file")
            if not isinstance(rel, str) or urllib.parse.urlparse(rel).scheme:
                raise ValueError(f"invalid chunk URL for {c['id']}")
            if ".." in Path(urllib.parse.urlparse(rel).path).parts:
                raise ValueError(f"chunk URL escapes model root for {c['id']}")
        chunk_map = {c["id"]: c for c in manifest["chunks"]}
        for name, tensor in manifest["tensors"].items():
            if not isinstance(name, str) or not isinstance(tensor, dict):
                raise ValueError("malformed tensor entry")
            size, shape, slices = tensor.get("original_size"), tensor.get("shape"), tensor.get("slices")
            if not isinstance(size, int) or size < 0 or not isinstance(shape, list) or not isinstance(slices, list):
                raise ValueError(f"invalid tensor bounds for {name}")
            if any(not isinstance(d, int) or d < 0 for d in shape):
                raise ValueError(f"invalid tensor shape for {name}")
            digest = tensor.get("sha256")
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError(f"invalid tensor hash for {name}")
            for part in slices:
                if not isinstance(part, dict) or part.get("chunk_id") not in chunk_map:
                    raise ValueError(f"invalid tensor-to-chunk mapping for {name}")
                toff, coff, length = (part.get(k) for k in ("tensor_offset", "chunk_offset", "length"))
                if any(not isinstance(v, int) or v < 0 for v in (toff, coff, length)):
                    raise ValueError(f"negative or invalid slice bound for {name}")
                if toff + length > size or coff + length > chunk_map[part["chunk_id"]]["decompressed_size"]:
                    raise ValueError(f"slice exceeds declared tensor/chunk bounds for {name}")

    def _request(self, url: str, *, headers: dict[str, str] | None = None) -> bytes:
        if self.offline:
            raise RuntimeError("Offline mode forbids remote requests")
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            start = time.perf_counter()
            try:
                req = urllib.request.Request(url, headers=headers or {})
                with urllib.request.urlopen(req, timeout=self.timeout) as response:
                    first = time.perf_counter()
                    data = response.read()
                    if response.status != 200:
                        raise OSError(f"HTTP {response.status}")
                    with self._lock:
                        self.metrics["remote_requests"] += 1
                        self.metrics["remote_bytes_downloaded"] += len(data)
                        self.metrics["remote_duration_seconds"] += time.perf_counter() - start
                        self.metrics["time_to_first_byte_seconds"] += first - start
                    return data
            except Exception as exc:
                last = exc
                with self._lock: self.metrics["remote_failures"] += 1
                if attempt < self.retries: time.sleep(min(.05 * (attempt + 1), .2))
        raise RuntimeError(f"HTTP fetch failed for {url}: {last}") from last

    def contains(self, chunk_id: str) -> bool: return chunk_id in self._chunks

    def get_chunk(self, chunk_id: str, metadata: dict[str, Any] | None = None) -> bytes:
        c = metadata or self._chunks.get(chunk_id)
        if c is None: raise KeyError(f"Unknown remote chunk: {chunk_id}")
        failures = []
        for _ in range(self.retries + 1):
            try:
                url = urllib.parse.urljoin(self.base_url, c["file"])
                payload = self._request(url)
                if len(payload) != c["compressed_size"]:
                    raise ValueError(f"content length mismatch for {chunk_id}: expected {c['compressed_size']}, got {len(payload)}")
                if sha256(payload) != c["compressed_sha256"]:
                    raise ValueError(f"SHA-256 mismatch for remote chunk {chunk_id}")
                return payload
            except Exception as exc:
                failures.append(str(exc))
        raise ValueError(f"Remote chunk {chunk_id} failed verification after retries: {'; '.join(failures)}")

    def get_chunk_with_source(self, chunk_id: str, metadata: dict[str, Any] | None = None):
        started = time.perf_counter()
        before = float(self.metrics["remote_duration_seconds"])
        data = self.get_chunk(chunk_id, metadata)
        return data, "REMOTE_MISS", time.perf_counter() - started, float(
            self.metrics["remote_duration_seconds"]) - before

    def stat(self, chunk_id: str) -> dict[str, Any]:
        c = self._chunks.get(chunk_id)
        return {"chunk_id": chunk_id, "exists": c is not None,
                "compressed_bytes": c["compressed_size"] if c else None}


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp-{os.getpid()}-{threading.get_ident()}")
    try:
        with temp.open("wb") as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        try: temp.unlink()
        except FileNotFoundError: pass


class CachedRemoteStore(ColdStore):
    """Bounded LRU cache of compressed chunks, with deduplicated asynchronous prefetch."""
    def __init__(self, remote: RemoteHTTPStore, cache_dir: str | Path, max_bytes: int,
                 *, max_concurrent_downloads: int = 4, max_prefetch_bytes: int = 512 * 1024**2,
                 offline: bool = False):
        if max_bytes < 0: raise ValueError("max_bytes must be non-negative")
        self.remote, self.max_bytes, self.max_prefetch_bytes = remote, max_bytes, max_prefetch_bytes
        self.offline = offline or remote.offline
        self.root = Path(cache_dir) / "models" / remote.model_id
        self.chunks_dir = self.root / "chunks"
        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self.metrics: dict[str, int | float] = {
            "local_cache_hits": 0, "local_cache_misses": 0, "evictions": 0,
            "downloads": 0, "redownloads": 0, "prefetch_hits": 0, "prefetch_misses": 0,
            "prefetched_chunks": 0, "prefetched_bytes": 0, "prefetched_used_bytes": 0,
            "prefetched_unused_bytes": 0, "cache_bytes": 0,
        }
        self._lock = threading.RLock()
        self._inflight: dict[str, concurrent.futures.Future] = {}
        self._counted_futures: set[concurrent.futures.Future] = set()
        self._downloaded_chunks: set[str] = set()
        self._prefetched: set[str] = set()
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_concurrent_downloads))
        self._index: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._recover_index()

    def _path(self, chunk_id: str, meta: dict[str, Any]) -> Path:
        return self.chunks_dir / f"{meta['compressed_sha256']}.mvmc"

    def _recover_index(self) -> None:
        try:
            data = json.loads(self.index_path.read_text())
            entries = data.get("entries", {})
        except (OSError, ValueError, AttributeError): entries = {}
        for cid, meta in self.remote._chunks.items():
            p = self._path(cid, meta)
            if p.is_file() and p.stat().st_size == meta["compressed_size"]:
                # Hash-check on first access; index recovery only validates structural fields.
                ts = entries.get(cid, {}).get("last_access", p.stat().st_mtime)
                self._index[cid] = {"path": str(p), "bytes": p.stat().st_size,
                                    "hash": meta["compressed_sha256"], "last_access": ts}
        self._index = OrderedDict(sorted(self._index.items(), key=lambda kv: kv[1]["last_access"]))
        self._sync_bytes()
        self._evict_to_budget()

    def _sync_bytes(self) -> None:
        self.metrics["cache_bytes"] = sum(e["bytes"] for e in self._index.values())

    def _record_download(self, chunk_id: str, future: concurrent.futures.Future) -> None:
        if future in self._counted_futures:
            return
        self._counted_futures.add(future)
        if chunk_id in self._downloaded_chunks:
            self.metrics["redownloads"] += 1
        else:
            self._downloaded_chunks.add(chunk_id)
        self.metrics["downloads"] += 1

    def _save_index(self) -> None:
        data = {"model_id": self.remote.model_id, "manifest_hash": self.remote.manifest_hash,
                "entries": self._index}
        _atomic_write(self.index_path, json.dumps(data, sort_keys=True).encode())

    def _evict_to_budget(self, protect: str | None = None) -> None:
        while int(self.metrics["cache_bytes"]) > self.max_bytes and self._index:
            cid = next((k for k in self._index if k != protect), None)
            if cid is None: break
            ent = self._index.pop(cid)
            try: Path(ent["path"]).unlink()
            except FileNotFoundError: pass
            self.metrics["evictions"] += 1
            self._sync_bytes()
        self._save_index()

    def contains(self, chunk_id: str) -> bool:
        return chunk_id in self.remote._chunks

    def _cached(self, chunk_id: str, meta: dict[str, Any]) -> bytes | None:
        entry = self._index.get(chunk_id)
        if entry is None: return None
        p = Path(entry["path"])
        try: data = p.read_bytes()
        except OSError: data = b""
        if len(data) != meta["compressed_size"] or sha256(data) != meta["compressed_sha256"]:
            try: p.unlink()
            except FileNotFoundError: pass
            self._index.pop(chunk_id, None); self._sync_bytes(); self._save_index()
            return None
        entry["last_access"] = time.time(); self._index.move_to_end(chunk_id)
        self._save_index()
        return data

    def get_chunk(self, chunk_id: str, metadata: dict[str, Any] | None = None) -> bytes:
        meta = metadata or self.remote._chunks.get(chunk_id)
        if meta is None: raise KeyError(f"Unknown chunk: {chunk_id}")
        prefetch_requested = False
        with self._lock:
            local = self._cached(chunk_id, meta)
            if local is not None:
                self.metrics["local_cache_hits"] += 1
                if chunk_id in self._prefetched:
                    self._prefetched.remove(chunk_id); self.metrics["prefetch_hits"] += 1
                    self.metrics["prefetched_used_bytes"] += meta["compressed_size"]
                return local
            prefetch_requested = chunk_id in self._prefetched
            self.metrics["local_cache_misses"] += 1
            future = self._inflight.get(chunk_id)
            if future is None:
                if self.offline: raise FileNotFoundError(f"Offline cache miss for chunk {chunk_id}")
                future = self._executor.submit(self.remote.get_chunk, chunk_id, meta)
                self._inflight[chunk_id] = future
        try: data = future.result()
        finally:
            with self._lock: self._inflight.pop(chunk_id, None)
        with self._lock:
            if chunk_id in self._prefetched:
                self._prefetched.remove(chunk_id)
                self.metrics["prefetch_hits"] += 1
                self.metrics["prefetched_used_bytes"] += meta["compressed_size"]
            elif prefetch_requested:
                self.metrics["prefetch_misses"] += 1
            self._record_download(chunk_id, future)
        if len(data) > self.max_bytes:
            # Return the verified chunk without caching an item larger than the budget.
            return data
        with self._lock:
            # A concurrent waiter may have already committed this chunk.
            committed = self._cached(chunk_id, meta)
            if committed is not None:
                return committed
            p = self._path(chunk_id, meta)
            if not p.is_file(): _atomic_write(p, data)
            self._index[chunk_id] = {"path": str(p), "bytes": len(data),
                                     "hash": meta["compressed_sha256"], "last_access": time.time()}
            self._index.move_to_end(chunk_id); self._sync_bytes()
            self._evict_to_budget(protect=chunk_id)
            # An entry larger than the complete budget is not retained.
            if int(self.metrics["cache_bytes"]) > self.max_bytes or self.max_bytes == 0:
                try: p.unlink()
                except FileNotFoundError: pass
                self._index.pop(chunk_id, None); self._sync_bytes(); self._save_index()
        return data

    def get_chunk_with_source(self, chunk_id: str, metadata: dict[str, Any] | None = None):
        started = time.perf_counter()
        before_hits = int(self.metrics["local_cache_hits"])
        before_remote = float(self.remote.metrics["remote_duration_seconds"])
        data = self.get_chunk(chunk_id, metadata)
        elapsed = time.perf_counter() - started
        if int(self.metrics["local_cache_hits"]) > before_hits:
            source = "LOCAL_COMPRESSED_HIT"
        else:
            source = "REMOTE_MISS"
        remote_wait = float(self.remote.metrics["remote_duration_seconds"]) - before_remote
        return data, source, elapsed, remote_wait

    def prefetch(self, chunk_ids: Iterable[str]) -> list[concurrent.futures.Future]:
        futures = []
        reserved = 0
        for cid in chunk_ids:
            meta = self.remote._chunks.get(cid)
            if meta is None: continue
            with self._lock:
                if self._cached(cid, meta) is not None: continue
                if reserved + meta["compressed_size"] > self.max_prefetch_bytes: break
                reserved += meta["compressed_size"]
                if cid in self._inflight:
                    future = self._inflight[cid]
                else:
                    if self.offline: continue
                    future = self._executor.submit(self.remote.get_chunk, cid, meta)
                    self._inflight[cid] = future
                    future.add_done_callback(lambda done, chunk=cid, spec=meta:
                                             self._finish_prefetch(chunk, spec, done))
                self._prefetched.add(cid)
                self.metrics["prefetched_chunks"] += 1
                self.metrics["prefetched_bytes"] += meta["compressed_size"]
                futures.append(future)
        return futures

    def _finish_prefetch(self, chunk_id: str, meta: dict[str, Any],
                         future: concurrent.futures.Future) -> None:
        try: data = future.result()
        except Exception:
            with self._lock:
                self._inflight.pop(chunk_id, None)
                if chunk_id in self._prefetched:
                    self._prefetched.remove(chunk_id)
                    self.metrics["prefetch_misses"] += 1
            return
        with self._lock:
            self._record_download(chunk_id, future)
            p = self._path(chunk_id, meta)
            if len(data) <= self.max_bytes:
                if not p.is_file(): _atomic_write(p, data)
                if chunk_id not in self._index:
                    self._index[chunk_id] = {"path": str(p), "bytes": len(data),
                                             "hash": meta["compressed_sha256"], "last_access": time.time()}
                    self._sync_bytes(); self._evict_to_budget(protect=chunk_id)
            self._inflight.pop(chunk_id, None)

    def close(self) -> None:
        for cid in tuple(self._prefetched):
            meta = self.remote._chunks.get(cid, {})
            self.metrics["prefetched_unused_bytes"] += meta.get("compressed_size", 0)
        self._executor.shutdown(wait=True)

    def stat(self, chunk_id: str) -> dict[str, Any]:
        e = self._index.get(chunk_id)
        return {"chunk_id": chunk_id, "cached": e is not None,
                "compressed_bytes": e["bytes"] if e else None, "cache_bytes": self.metrics["cache_bytes"]}


def open_remote_model(manifest_url: str, *, cache_dir: str | Path, max_cache_bytes: int,
                      timeout: float = 30, retries: int = 2, offline: bool = False,
                      manifest_cache: str | Path | None = None):
    """Construct a PackedModel backed by remote immutable chunks and a local cache."""
    from .format import PackedModel
    if manifest_cache is None:
        manifest_cache = Path(cache_dir) / "manifests" / f"{sha256(manifest_url.encode())}.json"
    remote = RemoteHTTPStore(manifest_url, timeout=timeout, retries=retries,
                             offline=offline, manifest_cache=manifest_cache)
    cached = CachedRemoteStore(remote, cache_dir, max_cache_bytes, offline=offline)
    return PackedModel(manifest=remote.manifest, cold_store=cached), cached
