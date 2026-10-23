"""Supervisor tests: dummy children must never import MLX or load Gemma."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from modelvm.ordinary_mlx_baseline import run


def _args(tmp_path: Path, mode: str, timeout: float = 5.0) -> argparse.Namespace:
    return argparse.Namespace(
        output_dir=tmp_path, checkpoint=Path("/not/a/model"), prompt="dummy", tokens=1,
        load_only=False, timeout_seconds=timeout, sample_interval_seconds=0.01,
        test_child=mode,
    )


def _stages(attempt: Path) -> list[str]:
    return [json.loads(line)["stage"] for line in (attempt / "stages.jsonl").read_text().splitlines()]


def test_supervisor_preserves_incremental_success_logs(tmp_path):
    report = run(_args(tmp_path, "success"))
    attempt = Path(report["attempt_dir"])
    assert report["status"] == "ok"
    assert (attempt / "parent.json").exists()
    assert (attempt / "child.json").exists()
    assert "dummy child stdout" in (attempt / "child.stdout.log").read_text()
    assert "dummy child stderr" in (attempt / "child.stderr.log").read_text()
    assert _stages(attempt) == ["child_started", "imports_completed", "report_completed"]
    assert list(tmp_path.glob("attempt_*")) == [attempt]


def test_each_supervised_attempt_uses_a_distinct_directory(tmp_path):
    first = run(_args(tmp_path, "success"))
    second = run(_args(tmp_path, "success"))
    assert first["attempt_dir"] != second["attempt_dir"]
    assert len(list(tmp_path.glob("attempt_*"))) == 2


def test_supervisor_captures_python_failure_and_keeps_stderr(tmp_path):
    report = run(_args(tmp_path, "python_error"))
    attempt = Path(report["attempt_dir"])
    assert report["status"] == "failed"
    assert report["returncode"] != 0
    assert "intentional dummy child failure" in (attempt / "child_exception.txt").read_text()
    assert "RuntimeError" in (attempt / "child.stderr.log").read_text()
    assert _stages(attempt)[-1] == "child_exception"


def test_supervisor_records_timeout_and_kills_only_child_group(tmp_path):
    report = run(_args(tmp_path, "sleep", timeout=0.1))
    attempt = Path(report["attempt_dir"])
    assert report["status"] == "failed"
    assert report["timed_out"] is True
    assert report["timeout_cleanup"]["target_process_group"] > 0
    assert report["timeout_cleanup"]["sent"].startswith("SIG")
    assert "model_loading_started" in _stages(attempt)


def test_supervisor_records_abrupt_child_exit_with_partial_markers(tmp_path):
    report = run(_args(tmp_path, "abrupt"))
    attempt = Path(report["attempt_dir"])
    assert report["status"] == "failed"
    assert report["returncode"] == 17
    assert report["child_result"] is None
    assert _stages(attempt) == ["child_started", "imports_completed", "model_loading_started"]
