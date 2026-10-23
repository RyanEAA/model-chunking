"""Small, offline, auditable coding-agent harness.

This is a developer-created demonstration harness, not a SWE benchmark.  Its
model adapter is deliberately replaceable so its safety and task plumbing can
be tested without importing MLX or loading a model.
"""
from __future__ import annotations

import dataclasses
import difflib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Protocol


MAX_TOOL_OUTPUT = 16_384


@dataclasses.dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class ModelReply:
    text: str = ""
    tool_call: ToolCall | None = None
    input_tokens: int = 0
    output_tokens: int = 0


class ModelAdapter(Protocol):
    """Future ModelVM integration point; adapters produce one reply per turn."""

    def reply(self, messages: list[dict[str, Any]]) -> ModelReply: ...


def _write_json(path: Path, value: dict[str, Any]) -> None:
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


def _bounded(text: str) -> tuple[str, bool]:
    if len(text) <= MAX_TOOL_OUTPUT:
        return text, False
    return text[:MAX_TOOL_OUTPUT] + "\n[output truncated]", True


class WorkspaceTools:
    """Bounded tools whose every path is contained in one isolated workspace."""

    def __init__(self, workspace: Path, test_commands: dict[str, list[str]], timeout_seconds: float = 10.0):
        self.workspace = workspace.resolve()
        self.test_commands = test_commands
        self.timeout_seconds = timeout_seconds

    def _path(self, relative: str, *, for_write: bool = False) -> Path:
        candidate = Path(relative)
        if candidate.is_absolute():
            raise ValueError("absolute paths are not allowed")
        target = self.workspace / candidate
        if target.exists() and target.is_symlink():
            raise ValueError("symlink targets are not permitted")
        # Existing symlinks are resolved. For a new write, resolve its parent;
        # this prevents a symlinked directory from escaping the workspace.
        resolved = target.resolve(strict=False) if not for_write else target.parent.resolve(strict=False) / target.name
        try:
            resolved.relative_to(self.workspace)
        except ValueError as exc:
            raise ValueError("path escapes task workspace") from exc
        return resolved

    def read_file(self, path: str) -> dict[str, Any]:
        target = self._path(path)
        if not target.is_file():
            raise ValueError("not a regular file")
        text, truncated = _bounded(target.read_text())
        return {"path": path, "content": text, "truncated": truncated}

    def search_text(self, query: str, path: str = ".") -> dict[str, Any]:
        if not query or len(query) > 256:
            raise ValueError("query must contain 1..256 characters")
        root = self._path(path)
        if not root.is_dir():
            raise ValueError("search path is not a directory")
        matches: list[dict[str, Any]] = []
        for file in sorted(root.rglob("*")):
            if len(matches) >= 100 or file.is_symlink() or not file.is_file():
                continue
            try:
                for number, line in enumerate(file.read_text(errors="replace").splitlines(), 1):
                    if query in line:
                        matches.append({"path": str(file.relative_to(self.workspace)), "line": number, "text": line[:400]})
                        if len(matches) >= 100:
                            break
            except OSError:
                continue
        return {"query": query, "matches": matches, "truncated": len(matches) >= 100}

    def apply_edit(self, path: str, old: str, new: str) -> dict[str, Any]:
        target = self._path(path, for_write=True)
        if not target.is_file():
            raise ValueError("edit target is not a regular existing file")
        text = target.read_text()
        if text.count(old) != 1:
            raise ValueError("old text must occur exactly once")
        target.write_text(text.replace(old, new, 1))
        return {"path": path, "status": "edited", "bytes": target.stat().st_size}

    def run_tests(self, name: str) -> dict[str, Any]:
        if name not in self.test_commands:
            raise ValueError("unknown configured test command")
        command = self.test_commands[name]
        started = time.monotonic()
        try:
            completed = subprocess.run(command, cwd=self.workspace, text=True, capture_output=True,
                                       timeout=self.timeout_seconds, env={"PATH": os.environ.get("PATH", "")})
            output, truncated = _bounded(completed.stdout + completed.stderr)
            return {"name": name, "command": command, "returncode": completed.returncode,
                    "timed_out": False, "wall_seconds": time.monotonic() - started,
                    "output": output, "truncated": truncated}
        except subprocess.TimeoutExpired as exc:
            data = (exc.stdout or "") + (exc.stderr or "")
            output, truncated = _bounded(data if isinstance(data, str) else str(data))
            return {"name": name, "command": command, "returncode": None, "timed_out": True,
                    "wall_seconds": time.monotonic() - started, "output": output, "truncated": truncated}

    def dispatch(self, call: ToolCall) -> dict[str, Any]:
        allowed = {"read_file": self.read_file, "search_text": self.search_text,
                   "apply_edit": self.apply_edit, "run_tests": self.run_tests}
        if call.name not in allowed:
            raise ValueError("tool is not allowed")
        return allowed[call.name](**call.arguments)


@dataclasses.dataclass(frozen=True)
class DemoTask:
    identifier: str
    prompt: str
    files: dict[str, str]
    visible_tests: dict[str, str]
    evaluator_test: str


DEMO_TASKS: tuple[DemoTask, ...] = (
    DemoTask("even-negative", "Fix is_even so it works for all integers.",
             {"mathops.py": "def is_even(value):\n    return value % 2 == 1\n"},
             {"test_visible.py": "from mathops import is_even\ndef test_positive(): assert is_even(2)\n"},
             "from mathops import is_even\ndef test_hidden(): assert is_even(-2) and not is_even(-3)\n"),
    DemoTask("slug-trim", "Fix slugify whitespace handling.",
             {"textutil.py": "def slugify(value):\n    return value.lower().replace(' ', '-')\n"},
             {"test_visible.py": "from textutil import slugify\ndef test_word(): assert slugify('Hi') == 'hi'\n"},
             "from textutil import slugify\ndef test_hidden(): assert slugify('  Hello World  ') == 'hello-world'\n"),
    DemoTask("port-type", "Fix the default port type.",
             {"config.py": "def default_port():\n    return '8080'\n"},
             {"test_visible.py": "from config import default_port\ndef test_value(): assert default_port() == '8080'\n"},
             "from config import default_port\ndef test_hidden(): assert default_port() == 8080 and isinstance(default_port(), int)\n"),
    DemoTask("word-count", "Fix count_words for extra whitespace.",
             {"words.py": "def count_words(value):\n    return len(value.split(' '))\n"},
             {"test_visible.py": "from words import count_words\ndef test_simple(): assert count_words('one two') == 2\n"},
             "from words import count_words\ndef test_hidden(): assert count_words(' one   two\\nthree ') == 3\n"),
    DemoTask("clamp-order", "Fix clamp for reversed bounds.",
             {"numbers.py": "def clamp(value, lower, upper):\n    return max(lower, min(value, upper))\n"},
             {"test_visible.py": "from numbers import clamp\ndef test_normal(): assert clamp(9, 0, 5) == 5\n"},
             "from numbers import clamp\ndef test_hidden(): assert clamp(3, 5, 0) == 3\n"),
)


def materialize_task(task: DemoTask, root: Path) -> tuple[Path, Path]:
    """Create fresh agent-visible and evaluator-only trees under ``root``."""
    root.mkdir(parents=True, exist_ok=False)
    workspace, evaluator, initial = root / "workspace", root / "evaluator", root / "initial"
    for directory in (workspace, evaluator, initial):
        directory.mkdir()
    for relative, content in {**task.files, **{f"tests/{name}": value for name, value in task.visible_tests.items()}}.items():
        for base in (workspace, initial):
            target = base / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
    (evaluator / "test_evaluator.py").write_text(task.evaluator_test)
    _write_json(root / "task.json", {"identifier": task.identifier, "prompt": task.prompt,
                                       "visible_test_files": sorted(task.visible_tests), "evaluator_outside_workspace": True})
    return workspace, evaluator


def reset_task_workspace(root: Path) -> Path:
    """Restore only this task's visible workspace from its immutable initial tree."""
    root = root.resolve()
    workspace, initial = root / "workspace", root / "initial"
    if not initial.is_dir() or workspace.parent != root or initial.parent != root:
        raise ValueError("not a materialized task root")
    if workspace.is_symlink():
        raise ValueError("refusing to reset a symlinked workspace")
    if workspace.exists():
        shutil.rmtree(workspace)
    shutil.copytree(initial, workspace)
    return workspace


def export_patch(root: Path) -> Path:
    workspace, initial = root / "workspace", root / "initial"
    lines: list[str] = []
    relatives = {item.relative_to(initial) for item in initial.rglob("*") if item.is_file() and not item.is_symlink()}
    relatives.update(item.relative_to(workspace) for item in workspace.rglob("*")
                     if item.is_file() and not item.is_symlink() and "__pycache__" not in item.parts)
    for relative in sorted(relatives):
        current = workspace / relative
        if not current.is_file() or current.is_symlink():
            continue
        before = initial / relative
        old = before.read_text().splitlines(keepends=True) if before.exists() else []
        new = current.read_text().splitlines(keepends=True)
        lines.extend(difflib.unified_diff(old, new, fromfile=f"a/{relative}", tofile=f"b/{relative}"))
    patch = root / "final.patch"
    patch.write_text("".join(lines))
    return patch


class AgentRunner:
    def __init__(self, adapter: ModelAdapter, tools: WorkspaceTools, artifact_dir: Path,
                 max_tool_calls: int = 12, max_output_tokens: int = 4096):
        self.adapter, self.tools, self.artifact_dir = adapter, tools, artifact_dir
        self.max_tool_calls, self.max_output_tokens = max_tool_calls, max_output_tokens

    def run(self, prompt: str) -> dict[str, Any]:
        self.artifact_dir.mkdir(parents=True, exist_ok=False)
        transcript = self.artifact_dir / "transcript.jsonl"
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        _append_jsonl(transcript, messages[-1])
        calls = input_tokens = output_tokens = 0
        status = "budget_exhausted"
        while calls < self.max_tool_calls and output_tokens < self.max_output_tokens:
            reply = self.adapter.reply(messages)
            input_tokens += reply.input_tokens
            output_tokens += reply.output_tokens
            record: dict[str, Any] = {"role": "assistant", "content": reply.text,
                                      "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens}
            if reply.tool_call is None:
                _append_jsonl(transcript, record)
                status = "completed"
                break
            record["tool_call"] = dataclasses.asdict(reply.tool_call)
            _append_jsonl(transcript, record)
            calls += 1
            try:
                result = self.tools.dispatch(reply.tool_call)
                tool_message = {"role": "tool", "name": reply.tool_call.name, "result": result}
            except (TypeError, ValueError, OSError) as exc:
                tool_message = {"role": "tool", "name": reply.tool_call.name,
                                "error": type(exc).__name__, "message": str(exc)}
            messages.extend([record, tool_message])
            _append_jsonl(transcript, tool_message)
        patch = export_patch(self.artifact_dir.parent)
        summary = {"status": status, "tool_calls": calls, "input_tokens": input_tokens,
                   "output_tokens": output_tokens, "transcript": str(transcript), "final_patch": str(patch)}
        _write_json(self.artifact_dir / "summary.json", summary)
        return summary


class ScriptedAdapter:
    """Deterministic dummy adapter used solely for infrastructure tests."""

    def __init__(self, replies: list[ModelReply]):
        self.replies = iter(replies)

    def reply(self, messages: list[dict[str, Any]]) -> ModelReply:
        return next(self.replies, ModelReply(text="done"))


def run_dummy_demo(root: Path, python: str) -> dict[str, Any]:
    """Produce one durable, deterministic demonstration run without MLX."""
    task = next(item for item in DEMO_TASKS if item.identifier == "even-negative")
    workspace, evaluator = materialize_task(task, root)
    tools = WorkspaceTools(workspace, {"visible": [python, "-m", "pytest", "-q", "tests"]})
    adapter = ScriptedAdapter([
        ModelReply(tool_call=ToolCall("read_file", {"path": "mathops.py"})),
        ModelReply(tool_call=ToolCall("apply_edit", {"path": "mathops.py", "old": "value % 2 == 1", "new": "value % 2 == 0"})),
        ModelReply(tool_call=ToolCall("run_tests", {"name": "visible"})),
        ModelReply(text="Fixed the parity condition."),
    ])
    summary = AgentRunner(adapter, tools, root / "agent").run(task.prompt)
    evaluated = subprocess.run([python, "-m", "pytest", "-q", str(evaluator)], cwd=workspace,
                               text=True, capture_output=True)
    output, truncated = _bounded(evaluated.stdout + evaluated.stderr)
    result = {**summary, "task": task.identifier,
              "visible_tests_are_agent_accessible": True,
              "evaluator_tests_are_outside_workspace": True,
              "evaluator_returncode": evaluated.returncode,
              "evaluator_output": output, "evaluator_output_truncated": truncated,
              "model": "ScriptedAdapter (deterministic dummy; no MLX inference)"}
    _write_json(root / "demo_result.json", result)
    return result
