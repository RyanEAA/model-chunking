import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import torch

from modelvm.format import pack_state_dict
from modelvm.storage import CachedRemoteStore, RemoteHTTPStore, open_remote_model


class Server:
    def __init__(self, root):
        self.root = root
        self.counts = {}
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                owner.counts[self.path] = owner.counts.get(self.path, 0) + 1
                rel = self.path.lstrip("/")
                if rel.startswith("slow/"):
                    time.sleep(.15); rel = rel[5:]
                path = owner.root / rel
                if not path.is_file():
                    self.send_error(404); return
                body = path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try: self.wfile.write(body)
                except BrokenPipeError: pass

            def log_message(self, *_): pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.http.server_port}"

    def close(self):
        self.http.shutdown(); self.thread.join(); self.http.server_close()


@pytest.fixture
def remote_pack(tmp_path):
    root = tmp_path / "remote"
    pack_state_dict({f"t{i}": torch.arange(64, dtype=torch.float32) + i for i in range(4)},
                    root, chunk_size_bytes=128)
    return root


@pytest.fixture
def server(remote_pack):
    s = Server(remote_pack)
    yield s
    s.close()


def store(server, tmp_path, budget=4096, **kwargs):
    remote = RemoteHTTPStore(server.url + "/manifest.json", **kwargs)
    return remote, CachedRemoteStore(remote, tmp_path / "cache", budget)


def test_manifest_fetch_and_on_demand_cached_model(server, tmp_path):
    model, cached = open_remote_model(server.url + "/manifest.json", cache_dir=tmp_path,
                                      max_cache_bytes=4096)
    before = sum(server.counts.get("/chunks/" + c["id"] + ".mvmc", 0)
                 for c in model.manifest["chunks"])
    out = model.load_tensor("t0")
    assert torch.equal(out, torch.arange(64, dtype=torch.float32))
    chunk_gets = sum(v for k, v in server.counts.items() if k.startswith("/chunks/"))
    assert chunk_gets > before
    model.load_tensor("t0")
    assert sum(v for k, v in server.counts.items() if k.startswith("/chunks/")) == chunk_gets
    assert cached.metrics["local_cache_hits"] > 0
    cached.close()


def test_lru_eviction_and_budget(server, tmp_path):
    remote, c = store(server, tmp_path, budget=160)
    chunks = remote.manifest["chunks"]
    c.get_chunk(chunks[0]["id"], chunks[0]); c.get_chunk(chunks[1]["id"], chunks[1])
    assert c.metrics["cache_bytes"] <= 160
    assert c.metrics["evictions"] >= 1
    assert len(list(c.chunks_dir.glob("*.mvmc"))) <= 1
    c.close()


def test_corrupt_local_cache_is_removed_and_refetched(server, tmp_path):
    remote, c = store(server, tmp_path)
    meta = remote.manifest["chunks"][0]
    c.get_chunk(meta["id"], meta)
    p = c._path(meta["id"], meta); p.write_bytes(b"corrupt")
    c.get_chunk(meta["id"], meta)
    assert p.read_bytes() != b"corrupt"
    assert c.metrics["redownloads"] == 1
    c.close()


def test_deduplicates_concurrent_requests(server, tmp_path):
    remote, c = store(server, tmp_path)
    meta = remote.manifest["chunks"][0]
    barrier = threading.Barrier(8)
    def get():
        barrier.wait(); return c.get_chunk(meta["id"], meta)
    with concurrent_pool(8) as pool:
        results = list(pool.map(lambda _: get(), range(8)))
    assert all(v == results[0] for v in results)
    assert server.counts.get("/" + meta["file"], 0) == 1
    c.close()


class concurrent_pool:
    def __init__(self, size):
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(size)
    def __enter__(self): return self.pool
    def __exit__(self, *args): self.pool.shutdown()


def test_prefetch_and_already_cached(server, tmp_path):
    remote, c = store(server, tmp_path)
    meta = remote.manifest["chunks"][0]
    assert c.prefetch([meta["id"]])
    for f in list(c._inflight.values()): f.result()
    c.get_chunk(meta["id"], meta)
    n = server.counts.get("/" + meta["file"], 0)
    assert c.prefetch([meta["id"]]) == []
    assert server.counts.get("/" + meta["file"], 0) == n
    assert c.metrics["prefetch_hits"] >= 1
    c.close()


def test_offline_cached_read_and_missing_failure(server, tmp_path):
    remote, c = store(server, tmp_path)
    meta = remote.manifest["chunks"][0]
    c.get_chunk(meta["id"], meta)
    c.close()
    manifest_copy = tmp_path / "manifest.json"
    manifest_copy.write_bytes((server.root / "manifest.json").read_bytes())
    offline_remote = RemoteHTTPStore(server.url + "/manifest.json", offline=True,
                                     manifest_cache=manifest_copy)
    offline_cache = CachedRemoteStore(offline_remote, tmp_path / "cache", 4096, offline=True)
    assert offline_cache.get_chunk(meta["id"], meta)
    with pytest.raises(FileNotFoundError, match="Offline cache miss"):
        offline_cache.get_chunk(offline_remote.manifest["chunks"][-1]["id"],
                                offline_remote.manifest["chunks"][-1])
    offline_cache.close()


def test_timeout_404_bad_hash_and_manifest_validation(tmp_path, remote_pack):
    slow = Server(remote_pack)
    try:
        with pytest.raises(RuntimeError, match="HTTP fetch failed"):
            RemoteHTTPStore(slow.url + "/slow/manifest.json", timeout=.01, retries=0)
        remote = RemoteHTTPStore(slow.url + "/manifest.json")
        with pytest.raises(ValueError, match="failed verification"):
            remote.get_chunk("missing", {"id": "missing", "file": "not-found", "compressed_size": 1,
                                          "compressed_sha256": "0" * 64})
        valid = remote.manifest["chunks"][0]
        with pytest.raises(ValueError, match="content length mismatch"):
            remote.get_chunk(valid["id"], dict(valid, compressed_size=valid["compressed_size"] + 1))
        # Hash corruption is rejected before cache insertion.
        meta = remote.manifest["chunks"][0]
        meta = dict(meta, compressed_sha256="0" * 64)
        with pytest.raises(ValueError, match="failed verification"):
            remote.get_chunk(meta["id"], meta)
        with pytest.raises(RuntimeError, match="HTTP fetch failed"):
            RemoteHTTPStore("http://127.0.0.1:1/manifest.json", timeout=.1, retries=0)
    finally: slow.close()


def test_manifest_index_recovery_and_atomic_cache_files(server, tmp_path):
    remote, c = store(server, tmp_path)
    meta = remote.manifest["chunks"][0]
    c.get_chunk(meta["id"], meta)
    assert not list(c.chunks_dir.glob("*.tmp-*"))
    c.close()
    reopened = CachedRemoteStore(remote, tmp_path / "cache", 4096)
    assert reopened.stat(meta["id"])["cached"]
    reopened.close()
