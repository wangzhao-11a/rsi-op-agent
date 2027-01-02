"""Operator-specialized tool runtime (AST symbols, scoped edits, live probe/verify)."""
from __future__ import annotations

import ast
import fnmatch
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ..profiler import TraceQueryIndex
from ..sandbox import GateDecision, SandboxRunner

_SKIP_DIRS = {".git", "__pycache__", ".pytest_cache"}
_MAX_READ_LINES = 250
_MAX_TOOL_OUTPUT_CHARS = 14_000

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files under a workspace-relative directory matching a glob pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative dir (default '.')."},
                    "glob_pattern": {"type": "string", "description": "Filename or relative-path glob (default '*.py', e.g. '**/qwen4_exp/*.py')."},
                    "limit": {"type": "integer", "description": "Max entries (default 80)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_symbols",
            "description": "Parse a Python file with AST and list all classes, functions, methods, decorators (e.g. @triton.jit), signatures, and line ranges. Use this BEFORE read_file to avoid reading large files blindly.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Python file path relative to workspace."}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Regex search across .py/.json/.toml/.md files under a workspace-relative path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Python regex."},
                    "path": {"type": "string", "description": "Relative dir or file (default '.')."},
                    "max_hits": {"type": "integer", "description": "Max matches (default 40)."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read numbered lines from a workspace-relative file (max 250 lines per call).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "description": "1-indexed start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-indexed end line (default start+199)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_diff",
            "description": "Show concise git status and diff for workspace (optionally filtered to one relative path).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Optional relative path."}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact substring in an allowed file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite an allowed file (creates parent directories).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "revert_file",
            "description": "Revert an allowed file to HEAD (or remove if untracked).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_trace",
            "description": (
                "Inspect the captured profiling trace objectively. "
                "Use action='summary' for wall/busy/idle/runtime stats, "
                "'top_gaps' for aggregated idle gap pairs and largest single gaps, "
                "'gap_context' (with optional before/after regex) to see overlapping host/runtime/python events inside gaps, "
                "'top_kernels' for hottest device kernels, "
                "'search_events' (with regex pattern and optional cat), "
                "'callers_of' (with pattern) to resolve thread-aware enclosing caller stacks (same pid+tid, then same tid, then cross-thread), "
                "'children_of' (with pattern) to inspect direct child spans, self_ms, and non-python leaf/runtime ops inside a slow host frame, or "
                "'amdahl_check' (with pattern and optional speedup) to compute the target symbol's merged trace wall-time share and deterministic Amdahl E2E upper bound BEFORE editing."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["summary", "top_gaps", "gap_context", "top_kernels", "search_events", "callers_of", "children_of", "amdahl_check"],
                    },
                    "before": {"type": "string", "description": "Optional regex matching event before gap."},
                    "after": {"type": "string", "description": "Optional regex matching event after gap."},
                    "pattern": {"type": "string", "description": "Optional regex for search_events / callers_of / children_of / amdahl_check."},
                    "cat": {"type": "string", "description": "Optional category/Task Type filter for search_events."},
                    "min_gap_us": {"type": "number", "description": "Minimum gap microseconds (default 50)."},
                    "speedup": {"type": "number", "description": "Hypothesized speedup ratio for amdahl_check (default 2.0)."},
                    "limit": {"type": "integer", "description": "Max entries to return (default 15, max 50)."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_probe",
            "description": "Run a short Python micro-probe on the real GPU/NPU sandbox (with op_agent_harness and package overlay) to measure baseline device or host wall latency before editing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python script source executed in sandbox."},
                    "timeout_s": {"type": "number", "description": "Optional timeout seconds (default 90)."},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_verify",
            "description": "Run .op_agent/verify.py through the mandatory objective gates (accuracy/equivalence, graph, jit, bubble regression guard, and speedup/reduction for mode='kernel' or 'framework') on the real GPU/NPU sandbox.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Finish this inner-loop iteration and hand off the structured action card.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["submit", "abandon"]},
                    "action_type": {
                        "type": "string",
                        "enum": ["framework_patch", "operator_kernel"],
                        "description": "Whether this code edit targets inference framework runtime/scheduling or an operator/kernel.",
                    },
                    "target_symbol": {
                        "type": "string",
                        "description": "Exact trace function or kernel name targeted by this optimization (must appear in trace).",
                    },
                    "id": {"type": "string"},
                    "op": {"type": "string"},
                    "hypothesis": {"type": "string"},
                    "expected": {"type": "string"},
                    "reason": {"type": "string"},
                    "cited_memory_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "IDs of memory entries (e.g. fct-..., rcp-..., fl-..., dep-..., peer-...) that guided this decision.",
                    },
                },
                "required": ["action"],
            },
        },
    },
]


def tools_for_names(allowed_names: set[str]) -> list[dict]:
    """Filter TOOL_SCHEMAS to only the tool names permitted in the current phase."""
    return [t for t in TOOL_SCHEMAS if (t.get("function") or {}).get("name") in allowed_names]


@dataclass
class ToolResult:
    output: str
    phase_hint: str | None = None
    finish_card: dict | None = None
    gate_decision: GateDecision | None = None
    is_read_only: bool = False


def _format_decorators(node: ast.AST) -> str:
    decs = getattr(node, "decorator_list", None) or []
    parts = []
    for d in decs:
        try:
            parts.append("@" + ast.unparse(d))
        except Exception:
            parts.append("@?")
    return (" ".join(parts) + " ") if parts else ""


def _format_args(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    names = [a.arg for a in node.args.args]
    if node.args.vararg:
        names.append("*" + node.args.vararg.arg)
    names.extend(a.arg for a in node.args.kwonlyargs)
    if node.args.kwarg:
        names.append("**" + node.args.kwarg.arg)
    return ", ".join(names)


class OperatorToolRuntime:
    def __init__(
        self,
        workspace: Path,
        allowed_paths: list[str],
        verify_script_rel: str,
        sandbox: SandboxRunner | None = None,
        trace_path: str | Path | None = None,
        anchor_regex: str | None = None,
    ):
        self.ws = Path(workspace).resolve()
        self.allowed_paths = [p.replace("\\", "/") for p in allowed_paths]
        self.verify_script_rel = verify_script_rel.replace("\\", "/")
        self.verify_top = self.verify_script_rel.split("/", 1)[0]
        self.sandbox = sandbox
        self.trace_path = Path(trace_path) if trace_path else None
        self.anchor_regex = anchor_regex
        self._trace_idx: TraceQueryIndex | None = None

    def _resolve_safe(self, rel: str) -> tuple[Path | None, str | None]:
        raw = (rel or ".").replace("\\", "/")
        if raw.startswith("/") or (len(raw) >= 2 and raw[1] == ":"):
            return None, f"ERROR: absolute paths are forbidden: {rel!r}"
        try:
            target = (self.ws / raw).resolve()
            target.relative_to(self.ws)
        except ValueError:
            return None, f"ERROR: path escapes workspace: {rel!r}"
        return target, None

    def _is_engine_path(self, rel: str) -> bool:
        norm = rel.replace("\\", "/")
        return any(norm.startswith(p) for p in self.allowed_paths)

    def _is_temp_path(self, rel: str) -> bool:
        norm = rel.replace("\\", "/")
        return norm == self.verify_script_rel or norm.startswith(self.verify_top + "/")

    def _check_write_scope(self, target: Path) -> str | None:
        rel = target.relative_to(self.ws).as_posix()
        if self._is_temp_path(rel) or self._is_engine_path(rel):
            return None
        return f"ERROR: write out of scope ({rel!r}); allowed={self.allowed_paths + [self.verify_top + '/']}"

    def _list_files(self, args: dict) -> ToolResult:
        rel = args.get("path") or "."
        pattern = (args.get("glob_pattern") or "*.py").replace("\\", "/")
        limit = max(1, min(300, int(args.get("limit") or 80)))
        target, err = self._resolve_safe(rel)
        if err or target is None:
            return ToolResult(err or "ERROR: invalid path", is_read_only=True)
        if not target.exists():
            return ToolResult(f"ERROR: path not found: {rel}", is_read_only=True)
        has_slash = "/" in pattern
        pat_variants = [pattern]
        if pattern.startswith("**/"):
            pat_variants.append(pattern[3:])

        def _matches(full_path: Path, fname: str) -> bool:
            if not has_slash:
                return fnmatch.fnmatch(fname, pattern)
            rel_target = full_path.relative_to(target).as_posix()
            rel_ws = full_path.relative_to(self.ws).as_posix()
            for candidate in (rel_target, rel_ws):
                pc = PurePosixPath(candidate)
                for pv in pat_variants:
                    if fnmatch.fnmatch(candidate, pv) or pc.match(pv):
                        return True
            return False

        hits: list[str] = []
        for root, dirs, files in os.walk(target):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
            for fn in sorted(files):
                if fn.endswith(".pyc"):
                    continue
                fp = Path(root) / fn
                if _matches(fp, fn):
                    hits.append(fp.relative_to(self.ws).as_posix())
                    if len(hits) >= limit:
                        return ToolResult(
                            f"[list_files: {rel} {pattern}]\n" + "\n".join(hits) + f"\n... (truncated at {limit})",
                            is_read_only=True,
                        )
        body = "\n".join(hits) if hits else "(no matching files)"
        return ToolResult(f"[list_files: {rel} {pattern}]\n{body}", is_read_only=True)

    def _get_symbols(self, args: dict) -> ToolResult:
        rel = args.get("path") or ""
        target, err = self._resolve_safe(rel)
        if err or target is None:
            return ToolResult(err or "ERROR: invalid path", is_read_only=True)
        if not target.is_file():
            return ToolResult(f"ERROR: file not found: {rel}", is_read_only=True)
        src = target.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError as exc:
            return ToolResult(f"ERROR: AST parse failed for {rel}: {exc}", is_read_only=True)
        total_lines = len(src.splitlines())
        lines = [f"[get_symbols: {rel} ({total_lines} lines)]"]
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end = getattr(node, "end_lineno", node.lineno)
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                lines.append(f"L{node.lineno}-{end}: {_format_decorators(node)}{prefix} {node.name}({_format_args(node)})")
            elif isinstance(node, ast.ClassDef):
                end = getattr(node, "end_lineno", node.lineno)
                lines.append(f"L{node.lineno}-{end}: {_format_decorators(node)}class {node.name}")
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        iend = getattr(item, "end_lineno", item.lineno)
                        lines.append(f"  L{item.lineno}-{iend}: {_format_decorators(item)}def {item.name}({_format_args(item)})")
        return ToolResult("\n".join(lines)[:_MAX_TOOL_OUTPUT_CHARS], is_read_only=True)

    def _grep_search(self, args: dict) -> ToolResult:
        pat_str = args.get("pattern") or ""
        if not pat_str:
            return ToolResult("ERROR: pattern is required", is_read_only=True)
        try:
            pat = re.compile(pat_str)
        except re.error as exc:
            return ToolResult(f"ERROR: invalid regex: {exc}", is_read_only=True)
        rel = args.get("path") or "."
        max_hits = max(1, min(150, int(args.get("max_hits") or 40)))
        target, err = self._resolve_safe(rel)
        if err or target is None:
            return ToolResult(err or "ERROR: invalid path", is_read_only=True)
        if not target.exists():
            return ToolResult(f"ERROR: path not found: {rel}", is_read_only=True)
        files = [target] if target.is_file() else []
        if target.is_dir():
            for root, dirs, fnames in os.walk(target):
                dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
                for fn in sorted(fnames):
                    if fn.endswith((".py", ".json", ".toml", ".md")):
                        files.append(Path(root) / fn)
        hits: list[str] = []
        for fp in files:
            try:
                text = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            rpath = fp.relative_to(self.ws).as_posix()
            for lineno, line in enumerate(text.splitlines(), 1):
                if pat.search(line):
                    hits.append(f"{rpath}:{lineno}: {line[:220]}")
                    if len(hits) >= max_hits:
                        return ToolResult(
                            f"[grep_search: {pat_str} in {rel}]\n" + "\n".join(hits) + f"\n... (truncated at {max_hits})",
                            is_read_only=True,
                        )
        body = "\n".join(hits) if hits else "(no matches)"
        return ToolResult(f"[grep_search: {pat_str} in {rel}]\n{body}", is_read_only=True)

    def _read_file(self, args: dict) -> ToolResult:
        rel = args.get("path") or ""
        target, err = self._resolve_safe(rel)
        if err or target is None:
            return ToolResult(err or "ERROR: invalid path", is_read_only=True)
        if not target.is_file():
            return ToolResult(f"ERROR: file not found: {rel}", is_read_only=True)
        start = max(1, int(args.get("start_line") or 1))
        end = int(args.get("end_line") or (start + 199))
        if end < start:
            end = start
        if end - start + 1 > _MAX_READ_LINES:
            end = start + _MAX_READ_LINES - 1
        all_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(all_lines)
        shown_end = min(end, total)
        sliced = all_lines[start - 1 : shown_end]
        header = f"[{rel}: lines {start}-{shown_end} of {total}]\n"
        body = "\n".join(f"{start + i}: {ln}" for i, ln in enumerate(sliced))
        return ToolResult((header + body)[:_MAX_TOOL_OUTPUT_CHARS], is_read_only=True)

    def _git_diff(self, args: dict) -> ToolResult:
        rel = args.get("path") or ""
        extra = ["--", rel] if rel else []
        st = subprocess.run(["git", "status", "--short", *extra], cwd=self.ws, capture_output=True, text=True, encoding="utf-8", errors="replace")
        df = subprocess.run(["git", "diff", *extra], cwd=self.ws, capture_output=True, text=True, encoding="utf-8", errors="replace")
        text = f"[git_diff]\nSTATUS:\n{st.stdout.strip() or '(clean)'}\n\nDIFF:\n{df.stdout.strip() or '(no tracked diff)'}"
        return ToolResult(text[:8000], is_read_only=True)

    def _edit_file(self, args: dict) -> ToolResult:
        rel = args.get("path") or ""
        old_text = args.get("old_text")
        new_text = args.get("new_text")
        if not isinstance(old_text, str) or not isinstance(new_text, str):
            return ToolResult("ERROR: old_text and new_text must be strings")
        target, err = self._resolve_safe(rel)
        if err or target is None:
            return ToolResult(err or "ERROR: invalid path")
        scope_err = self._check_write_scope(target)
        if scope_err:
            return ToolResult(scope_err)
        if not target.is_file():
            return ToolResult(f"ERROR: file not found: {rel}")
        text = target.read_text(encoding="utf-8", errors="replace")
        count = text.count(old_text)
        if count == 0:
            return ToolResult(f"ERROR: old_text not found in {rel}")
        target.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
        norm = target.relative_to(self.ws).as_posix()
        hint = "IMPLEMENT" if self._is_engine_path(norm) else None
        return ToolResult(f"OK: edited {norm} (replaced 1 of {count} occurrence(s))", phase_hint=hint)

    def _write_file(self, args: dict) -> ToolResult:
        rel = args.get("path") or ""
        content = args.get("content")
        if not isinstance(content, str):
            return ToolResult("ERROR: content must be a string")
        target, err = self._resolve_safe(rel)
        if err or target is None:
            return ToolResult(err or "ERROR: invalid path")
        scope_err = self._check_write_scope(target)
        if scope_err:
            return ToolResult(scope_err)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        norm = target.relative_to(self.ws).as_posix()
        hint = "IMPLEMENT" if self._is_engine_path(norm) else None
        return ToolResult(f"OK: wrote {norm} ({len(content)} chars)", phase_hint=hint)

    def _revert_file(self, args: dict) -> ToolResult:
        rel = args.get("path") or ""
        target, err = self._resolve_safe(rel)
        if err or target is None:
            return ToolResult(err or "ERROR: invalid path")
        scope_err = self._check_write_scope(target)
        if scope_err:
            return ToolResult(scope_err)
        norm = target.relative_to(self.ws).as_posix()
        chk = subprocess.run(["git", "ls-files", "--error-unmatch", norm], cwd=self.ws, capture_output=True)
        if chk.returncode == 0:
            subprocess.run(["git", "checkout", "--", norm], cwd=self.ws, capture_output=True)
            return ToolResult(f"OK: reverted tracked file {norm}")
        if target.exists():
            target.unlink(missing_ok=True)
            return ToolResult(f"OK: removed untracked file {norm}")
        return ToolResult(f"OK: {norm} did not exist")

    def _run_probe(self, args: dict) -> ToolResult:
        if self.sandbox is None:
            return ToolResult("ERROR: sandbox is not configured for run_probe", phase_hint="PROBE")
        code = args.get("code")
        if not isinstance(code, str) or not code.strip():
            return ToolResult("ERROR: non-empty Python code string is required", phase_hint="PROBE")
        probe_rel = f"{self.verify_top}/_probe.py"
        probe_path = self.ws / probe_rel
        probe_path.parent.mkdir(parents=True, exist_ok=True)
        probe_path.write_text(code, encoding="utf-8")
        old_timeout = self.sandbox.cfg.timeout_s
        try:
            req_timeout = args.get("timeout_s")
            if req_timeout is not None:
                self.sandbox.cfg.timeout_s = max(5.0, min(old_timeout, float(req_timeout)))
            rc, out = self.sandbox.run_script_raw(self.ws, probe_rel)
        finally:
            self.sandbox.cfg.timeout_s = old_timeout
            probe_path.unlink(missing_ok=True)
        tail = (out or "")[-4000:]
        return ToolResult(f"[run_probe rc={rc}]\n{tail}", phase_hint="PROBE")

    def _run_verify(self) -> ToolResult:
        if self.sandbox is None:
            return ToolResult("ERROR: sandbox is not configured for run_verify", phase_hint="VERIFY_REPAIR")
        dec = self.sandbox.run(self.ws, self.verify_script_rel)
        payload = dec.to_dict()
        text = "[run_verify]\n" + json.dumps(payload, ensure_ascii=False, indent=2)
        if not dec.passed and dec.raw_output:
            text += "\n--- raw_output tail ---\n" + dec.raw_output[-2500:]
        return ToolResult(text, phase_hint="VERIFY_REPAIR", gate_decision=dec)

    def _query_trace(self, args: dict) -> ToolResult:
        if not self.trace_path:
            return ToolResult("ERROR: profiler.trace_path is not configured", is_read_only=True)
        if not self.trace_path.exists():
            return ToolResult(f"ERROR: trace file not found: {self.trace_path}", is_read_only=True)
        if self._trace_idx is None:
            self._trace_idx = TraceQueryIndex(self.trace_path, anchor_regex=self.anchor_regex)
        try:
            out = self._trace_idx.query(
                action=str(args.get("action") or "summary"),
                before=str(args.get("before") or ""),
                after=str(args.get("after") or ""),
                pattern=str(args.get("pattern") or ""),
                cat=str(args.get("cat") or ""),
                min_gap_us=float(args.get("min_gap_us") or 50.0),
                limit=int(args.get("limit") or 15),
                speedup=float(args.get("speedup") or 2.0),
            )
            return ToolResult(out[:_MAX_TOOL_OUTPUT_CHARS], is_read_only=True)
        except Exception as exc:
            return ToolResult(f"ERROR: query_trace failed: {exc}", is_read_only=True)

    def execute(self, name: str, args: dict) -> ToolResult:
        if name == "list_files":
            return self._list_files(args)
        if name == "get_symbols":
            return self._get_symbols(args)
        if name == "grep_search":
            return self._grep_search(args)
        if name == "read_file":
            return self._read_file(args)
        if name == "git_diff":
            return self._git_diff(args)
        if name == "query_trace":
            return self._query_trace(args)
        if name == "edit_file":
            return self._edit_file(args)
        if name == "write_file":
            return self._write_file(args)
        if name == "revert_file":
            return self._revert_file(args)
        if name == "run_probe":
            return self._run_probe(args)
        if name == "run_verify":
            return self._run_verify()
        if name == "finish":
            card: dict = {
                k: str(args[k])
                for k in ("action", "action_type", "target_symbol", "id", "op", "hypothesis", "expected", "reason")
                if k in args and args[k] is not None
            }
            cited = args.get("cited_memory_ids")
            if isinstance(cited, list):
                card["cited_memory_ids"] = [str(x).strip() for x in cited if str(x).strip()]
            if not card.get("action"):
                card["action"] = "submit"
            return ToolResult("OK: finished", finish_card=card)
        return ToolResult(f"ERROR: unknown tool {name!r}")
