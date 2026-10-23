"""CPU-only tests for the developer-created coding-agent demonstration harness."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from modelvm.coding_agent import (
    AgentRunner,
    DEMO_TASKS,
    ModelReply,
    ScriptedAdapter,
    ToolCall,
    WorkspaceTools,
    materialize_task,
    reset_task_workspace,
)


def _task(tmp_path: Path, name: str = "even-negative"):
    task = next(item for item in DEMO_TASKS if item.identifier == name)
    root = tmp_path / "task"
    workspace, evaluator = materialize_task(task, root)
    tools = WorkspaceTools(workspace, {"visible": [sys.executable, "-m", "pytest", "-q", "tests"]})
    return root, workspace, evaluator, tools


def test_materialized_tasks_keep_evaluator_outside_visible_workspace(tmp_path):
    root, workspace, evaluator, _ = _task(tmp_path)
    assert len(DEMO_TASKS) == 5
    assert evaluator.is_dir() and not (workspace / "evaluator").exists()
    assert (root / "initial" / "mathops.py").read_text() == (workspace / "mathops.py").read_text()


def test_dummy_agent_reads_edits_tests_and_exports_patch(tmp_path):
    root, workspace, evaluator, tools = _task(tmp_path)
    adapter = ScriptedAdapter([
        ModelReply(tool_call=ToolCall("read_file", {"path": "mathops.py"})),
        ModelReply(tool_call=ToolCall("apply_edit", {"path": "mathops.py", "old": "value % 2 == 1", "new": "value % 2 == 0"})),
        ModelReply(tool_call=ToolCall("run_tests", {"name": "visible"})),
        ModelReply(text="fixed"),
    ])
    summary = AgentRunner(adapter, tools, root / "agent").run("fix it")
    assert summary["status"] == "completed"
    assert summary["tool_calls"] == 3
    assert "value % 2 == 0" in (root / "final.patch").read_text()
    evaluated = subprocess.run([sys.executable, "-m", "pytest", "-q", str(evaluator)], cwd=workspace, text=True, capture_output=True)
    assert evaluated.returncode == 0, evaluated.stdout + evaluated.stderr
    assert (root / "agent" / "transcript.jsonl").read_text()


def test_invalid_tool_and_workspace_escape_are_recorded(tmp_path):
    root, workspace, _, tools = _task(tmp_path)
    with pytest.raises(ValueError, match="escapes task workspace"):
        tools.read_file("../outside")
    adapter = ScriptedAdapter([ModelReply(tool_call=ToolCall("shell", {"command": "whoami"})), ModelReply(text="stop")])
    AgentRunner(adapter, tools, root / "agent").run("bad tool")
    transcript = (root / "agent" / "transcript.jsonl").read_text()
    assert "tool is not allowed" in transcript
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    (workspace / "escape").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        tools.read_file("escape")


def test_timeout_failure_and_budget_exhaustion_are_bounded(tmp_path):
    root, workspace, _, _ = _task(tmp_path)
    tools = WorkspaceTools(workspace, {"slow": [sys.executable, "-c", "import time; time.sleep(2)"]}, timeout_seconds=0.05)
    result = tools.run_tests("slow")
    assert result["timed_out"] is True
    adapter = ScriptedAdapter([ModelReply(tool_call=ToolCall("search_text", {"query": "def"}))] * 3)
    summary = AgentRunner(adapter, tools, root / "agent", max_tool_calls=2).run("exhaust")
    assert summary["status"] == "budget_exhausted"
    assert summary["tool_calls"] == 2


def test_task_workspaces_are_isolated_and_cleanly_reset(tmp_path):
    first, first_workspace, _, first_tools = _task(tmp_path / "one")
    second, second_workspace, _, _ = _task(tmp_path / "two")
    first_tools.apply_edit("mathops.py", "value % 2 == 1", "value % 2 == 0")
    assert "== 0" in (first_workspace / "mathops.py").read_text()
    assert "== 1" in (second_workspace / "mathops.py").read_text()
    reset_task_workspace(first)
    assert "== 1" in (first_workspace / "mathops.py").read_text()
    with pytest.raises(FileExistsError):
        materialize_task(DEMO_TASKS[0], first)
