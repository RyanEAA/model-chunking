"""Supervised ordinary (unmodified) MLX-LM resident-baseline probes.

The parent deliberately does not import MLX. A child, in its own process
group, uses supported ``mlx_lm.load(..., lazy=False)`` and
``mlx_lm.stream_generate`` APIs. Failed attempts remain auditable even when a
child, terminal, or supervisor is terminated under system pressure.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import os
import resource
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
import re
from pathlib import Path
from typing import Any


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="milliseconds")


def _write_json(path: Path, value: dict[str, Any]) -> None:
    """Atomically replace a small record, after flushing it to disk."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a") as f:
        f.write(json.dumps(value, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _stage(attempt_dir: Path, stage: str, **extra: Any) -> None:
    _append_jsonl(attempt_dir / "stages.jsonl", {"timestamp": _now(), "stage": stage, **extra})


def _rss_highwater() -> int:
    # macOS ru_maxrss is bytes; Linux reports KiB. This is process-lifetime,
    # not a current-RSS measurement.
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if value > 10**8 else value * 1024)


def _safe_distribution_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _selected_environment() -> dict[str, str]:
    # Avoid placing arbitrary environment values (possibly credentials) in logs.
    names = ("PATH", "PYTHONPATH", "VIRTUAL_ENV", "TERM", "LANG", "LC_ALL")
    return {name: os.environ[name] for name in names if name in os.environ}


def _child(checkpoint: Path, attempt_dir: Path, prompt: str, tokens: int, load_only: bool,
           test_child: str | None = None) -> None:
    """Run only in the supervised child. ``test_child`` never imports MLX."""
    attempt_dir.mkdir(parents=True, exist_ok=True)
    _write_json(attempt_dir / "child.json", {
        "pid": os.getpid(), "ppid": os.getppid(), "started": _now(),
        "checkpoint": str(checkpoint), "load_only": load_only, "tokens": tokens,
        "test_child": test_child,
    })
    _stage(attempt_dir, "child_started", pid=os.getpid())
    try:
        if test_child:
            _stage(attempt_dir, "imports_completed", mode="dummy")
            print("dummy child stdout", flush=True)
            print("dummy child stderr", file=sys.stderr, flush=True)
            if test_child == "python_error":
                raise RuntimeError("intentional dummy child failure")
            if test_child == "sleep":
                _stage(attempt_dir, "model_loading_started", mode="dummy")
                time.sleep(60)
            if test_child == "abrupt":
                _stage(attempt_dir, "model_loading_started", mode="dummy")
                os._exit(17)
            _write_json(attempt_dir / "child_result.json", {"status": "ok", "dummy": True, "ended": _now()})
            _stage(attempt_dir, "report_completed", mode="dummy")
            return

        _stage(attempt_dir, "imports_started")
        import mlx.core as mx
        from mlx_lm import load, stream_generate
        _stage(attempt_dir, "imports_completed", mlx_version=_safe_distribution_version("mlx"),
               mlx_lm_version=_safe_distribution_version("mlx-lm"))
        started = time.perf_counter()
        _stage(attempt_dir, "model_loading_started")
        model, tokenizer, config = load(str(checkpoint), lazy=False, return_config=True)
        loaded = time.perf_counter()
        _stage(attempt_dir, "model_loading_completed", elapsed_seconds=loaded - started)
        result: dict[str, Any] = {
            "status": "ok", "ordinary_api": "mlx_lm.load(lazy=False) + mlx_lm.stream_generate",
            "mlx_version": _safe_distribution_version("mlx"), "mlx_lm_version": _safe_distribution_version("mlx-lm"),
            "checkpoint": str(checkpoint), "config_dtype": config.get("dtype"),
            "text_config_dtype": config.get("text_config", {}).get("dtype"),
            "quantization": config.get("quantization") or config.get("quantization_config"),
            "lazy": False, "setup_seconds": loaded - started,
            "process_rss_highwater_bytes": _rss_highwater(),
            "mlx_active_memory_bytes": int(mx.get_active_memory()),
            "mlx_cached_memory_bytes": int(mx.get_cached_memory()) if hasattr(mx, "get_cached_memory") else None,
            "mlx_peak_memory_bytes": int(mx.get_peak_memory()),
            "mlx_cached_memory_note": "null when this MLX build exposes no public cached-memory counter",
            "note": "Normal Gemma text loading may sanitize unused vision/audio weights; this harness does not alter that behavior.",
        }
        if load_only:
            result["load_only"] = True
            _write_json(attempt_dir / "child_result.json", result)
            _stage(attempt_dir, "report_completed", load_only=True)
            return
        responses = []
        _stage(attempt_dir, "prefill_started")
        for index, response in enumerate(stream_generate(model, tokenizer, prompt, max_tokens=tokens)):
            if index == 0:
                _stage(attempt_dir, "prefill_completed")
            responses.append({"token": int(response.token), "generation_tokens": response.generation_tokens,
                              "generation_tps": response.generation_tps, "prompt_tps": response.prompt_tps,
                              "peak_memory": response.peak_memory, "clock": time.perf_counter()})
            _stage(attempt_dir, "decode_progress", generated=index + 1)
        result.update({"generation_seconds": time.perf_counter() - loaded, "responses": responses,
                       "process_rss_highwater_bytes": _rss_highwater(),
                       "mlx_active_memory_bytes": int(mx.get_active_memory()),
                       "mlx_cached_memory_bytes": int(mx.get_cached_memory()) if hasattr(mx, "get_cached_memory") else None,
                       "mlx_peak_memory_bytes": int(mx.get_peak_memory())})
        _write_json(attempt_dir / "child_result.json", result)
        _stage(attempt_dir, "report_completed", generated=len(responses))
    except BaseException as exc:
        (attempt_dir / "child_exception.txt").write_text("".join(traceback.format_exception(exc)))
        _stage(attempt_dir, "child_exception", exception_type=type(exc).__name__, message=str(exc))
        raise


def _command_output(command: list[str]) -> str | None:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL, timeout=3).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _sample_memory(stop: threading.Event, path: Path, child_pid: int, interval_seconds: float) -> None:
    """External best-effort samples; this never imports MLX or initializes Metal."""
    while not stop.is_set():
        sample: dict[str, Any] = {"timestamp": _now(), "child_pid": child_pid}
        rss = _command_output(["/bin/ps", "-o", "rss=", "-p", str(child_pid)])
        sample["child_current_rss_bytes"] = int(rss) * 1024 if rss and rss.isdigit() else None
        vm_stat = _command_output(["/usr/bin/vm_stat"])
        if vm_stat:
            values: dict[str, int] = {}
            page_size = 4096
            match = re.search(r"page size of (\d+) bytes", vm_stat)
            if match:
                page_size = int(match.group(1))
            for line in vm_stat.splitlines():
                if ":" in line:
                    name, raw = line.split(":", 1)
                    try:
                        values[name.strip().lower()] = int(raw.strip().rstrip("."))
                    except ValueError:
                        pass
            for name in ("pages free", "pages inactive", "pages speculative"):
                sample["vm_" + name.split()[-1] + "_bytes"] = values.get(name, 0) * page_size
            sample["vm_available_estimate_bytes"] = sum(sample["vm_" + name.split()[-1] + "_bytes"] for name in ("pages free", "pages inactive", "pages speculative"))
            sample["vm_available_estimate_note"] = "free + inactive + speculative pages; not a guarantee of allocatable unified memory"
        sample["swapusage"] = _command_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"])
        _append_jsonl(path, sample)
        stop.wait(interval_seconds)


def _new_attempt_dir(output_dir: Path) -> Path:
    stamp = dt.datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")
    attempt = output_dir / f"attempt_{stamp}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    attempt.mkdir(parents=True, exist_ok=False)
    return attempt


def _terminate_group(child: subprocess.Popen[Any], grace_seconds: float = 5.0) -> dict[str, Any]:
    result: dict[str, Any] = {"target_process_group": child.pid}
    try:
        os.killpg(child.pid, signal.SIGTERM)
        result["sent"] = "SIGTERM"
        child.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        result["sent"] = "SIGKILL_after_SIGTERM"
        child.wait(timeout=grace_seconds)
    except ProcessLookupError:
        result["sent"] = "already_exited"
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Supervise one child; public so dummy-child tests can exercise it."""
    attempt_dir = _new_attempt_dir(args.output_dir)
    command = [sys.executable, "-m", "modelvm.ordinary_mlx_baseline", "--child", "--checkpoint", str(args.checkpoint),
               "--attempt-dir", str(attempt_dir), "--prompt", args.prompt, "--tokens", str(args.tokens)]
    if args.load_only:
        command.append("--load-only")
    if getattr(args, "test_child", None):
        command.extend(["--test-child", args.test_child])
    parent = {"status": "launching", "pid": os.getpid(), "started": _now(), "command": command,
              "environment": _selected_environment(), "configuration": {"checkpoint": str(args.checkpoint), "tokens": args.tokens,
              "load_only": args.load_only, "timeout_seconds": args.timeout_seconds, "sample_interval_seconds": args.sample_interval_seconds}}
    _write_json(attempt_dir / "parent.json", parent)
    stdout_path, stderr_path = attempt_dir / "child.stdout.log", attempt_dir / "child.stderr.log"
    started = time.perf_counter()
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        child = subprocess.Popen(command, stdout=stdout, stderr=stderr, start_new_session=True)
        parent.update({"status": "running", "child_pid": child.pid, "child_process_group": child.pid, "launched": _now()})
        _write_json(attempt_dir / "parent.json", parent)
        stop = threading.Event()
        sampler = threading.Thread(target=_sample_memory, args=(stop, attempt_dir / "memory_samples.jsonl", child.pid, args.sample_interval_seconds), daemon=True)
        sampler.start()
        timed_out = False
        cleanup: dict[str, Any] | None = None
        try:
            returncode = child.wait(timeout=args.timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            cleanup = _terminate_group(child)
            returncode = child.returncode
        finally:
            stop.set()
            sampler.join(timeout=max(2.0, args.sample_interval_seconds * 2))
    child_result_path = attempt_dir / "child_result.json"
    child_result = json.loads(child_result_path.read_text()) if child_result_path.exists() else None
    report = {"status": "ok" if returncode == 0 and child_result is not None and not timed_out else "failed",
              "attempt_dir": str(attempt_dir), "ended": _now(), "wall_seconds": time.perf_counter() - started,
              "returncode": returncode, "terminating_signal": -returncode if returncode is not None and returncode < 0 else None,
              "timed_out": timed_out, "timeout_cleanup": cleanup, "child_result": child_result,
              "stdout_path": str(stdout_path), "stderr_path": str(stderr_path),
              "exception_path": str(attempt_dir / "child_exception.txt") if (attempt_dir / "child_exception.txt").exists() else None}
    parent.update({"status": report["status"], "ended": report["ended"], "returncode": returncode,
                   "terminating_signal": report["terminating_signal"], "timed_out": timed_out, "timeout_cleanup": cleanup})
    _write_json(attempt_dir / "parent.json", parent)
    _write_json(attempt_dir / "supervisor_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("/Volumes/SanDISK/modelvm/checkpoints/gemma-4-E2B"))
    parser.add_argument("--output-dir", type=Path, default=Path("/Volumes/SanDISK/modelvm/results/e2b_ordinary_mlx_baseline"))
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--tokens", type=int, default=2)
    parser.add_argument("--timeout-seconds", type=float, default=300)
    parser.add_argument("--sample-interval-seconds", type=float, default=1.0)
    parser.add_argument("--load-only", action="store_true")
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--attempt-dir", type=Path)
    parser.add_argument("--test-child", choices=("success", "python_error", "sleep", "abrupt"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        if args.attempt_dir is None:
            parser.error("--child requires --attempt-dir")
        _child(args.checkpoint, args.attempt_dir, args.prompt, args.tokens, args.load_only, args.test_child)
    else:
        print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
