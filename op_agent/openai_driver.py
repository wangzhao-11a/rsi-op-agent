"""Codex-free native OpenAI-compatible Chat Completions tool-calling driver (stdlib only)."""
from __future__ import annotations

import fnmatch
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from .codex import CodexReply, parse_action_card
from .config import CodexConfig

_SKIP_DIRS = {".git", "__pycache__", ".pytest_cache"}
_MAX_READ_LINES = 300
_MAX_TOOL_OUTPUT_CHARS = 16000

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files under a workspace-relative directory matching a glob pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory relative to workspace root (default '.')."},
                    "glob_pattern": {"type": "string", "description": "Filename glob pattern (default '*.py')."},
                    "limit": {"type": "integer", "description": "Max entries to return (default 100)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Regex search across .py and .json files under a workspace-relative directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Python regex pattern."},
                    "path": {"type": "string", "description": "Directory or file relative to workspace root (default '.')."},
                    "max_hits": {"type": "integer", "description": "Max matching lines to return (default 50)."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read numbered lines from a workspace-relative file (max 300 lines per call).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to workspace root."},
                    "start_line": {"type": "integer", "description": "1-indexed start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-indexed inclusive end line (default 200)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact substring in an allowed workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to workspace root."},
                    "old_text": {"type": "string", "description": "Exact text to replace (must appear at least once)."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite an allowed workspace file (creates parent directories).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to workspace root."},
                    "content": {"type": "string", "description": "Full file content."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Complete this inner-loop iteration and hand off the action card.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["submit", "abandon"]},
                    "id": {"type": "string", "description": "Short candidate identifier."},
                    "op": {"type": "string", "description": "Target operator name."},
                    "hypothesis": {"type": "string", "description": "What changed and why it should be faster."},
                    "expected": {"type": "string", "description": "Expected primary metric change."},
                    "reason": {"type": "string", "description": "Reason when action='abandon'."},
                },
                "required": ["action"],
            },
        },
    },
]

_SYSTEM_PROMPT = (
    "You are an autonomous kernel/operator optimization engineer inside rsi-op-agent. "
    "Use list_files, grep_search, and read_file to inspect the codebase concisely. "
    "Make minimal, surgical edits ONLY inside the allowed engine paths using edit_file or write_file, "
    "and write the self-check script (.op_agent/verify.py) using the documented op_agent_harness API. "
    "You do not have shell access; the outer harness runs your verify.py on the real device immediately after you finish. "
    "When ready, call the finish tool with action='submit' (or action='abandon' if no worthwhile optimization exists)."
)


class OpenAIAgentDriver:
    """Drive any OpenAI-compatible /v1/chat/completions endpoint with native tool calling."""

    def __init__(
        self,
        cfg: CodexConfig,
        allowed_paths: list[str],
        verify_script_rel: str,
        post_fn: Callable[[dict], dict] | None = None,
    ):
        self.cfg = cfg
        self.allowed_paths = [p.replace("\\", "/") for p in allowed_paths]
        self.verify_script_rel = verify_script_rel.replace("\\", "/")
        self.verify_top = self.verify_script_rel.split("/", 1)[0]
        self._post_fn = post_fn

    def _resolve_safe(self, workspace: Path, rel: str) -> tuple[Path | None, str | None]:
        raw = (rel or ".").replace("\\", "/")
        if raw.startswith("/") or (len(raw) >= 2 and raw[1] == ":"):
            return None, f"ERROR: absolute paths are forbidden: {rel!r}"
        ws = workspace.resolve()
        try:
            target = (ws / raw).resolve()
            target.relative_to(ws)
        except ValueError:
            return None, f"ERROR: path escapes workspace: {rel!r}"
        return target, None

    def _check_write_scope(self, workspace: Path, target: Path) -> str | None:
        rel = target.relative_to(workspace.resolve()).as_posix()
        if rel == self.verify_script_rel or rel.startswith(self.verify_top + "/"):
            return None
        if any(rel.startswith(prefix) for prefix in self.allowed_paths):
            return None
        return f"ERROR: write out of scope ({rel!r}); allowed={self.allowed_paths + [self.verify_top + '/']}"

    def _tool_list_files(self, ws: Path, args: dict) -> str:
        rel = args.get("path") or "."
        pattern = args.get("glob_pattern") or "*.py"
        limit = max(1, min(500, int(args.get("limit") or 100)))
        target, err = self._resolve_safe(ws, rel)
        if err or target is None:
            return err or "ERROR: invalid path"
        if not target.exists():
            return f"ERROR: path not found: {rel}"
        hits: list[str] = []
        ws_root = ws.resolve()
        for root, dirs, files in os.walk(target):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
            for fn in sorted(files):
                if fn.endswith(".pyc"):
                    continue
                if fnmatch.fnmatch(fn, pattern):
                    hits.append((Path(root) / fn).relative_to(ws_root).as_posix())
                    if len(hits) >= limit:
                        return "\n".join(hits) + f"\n... (truncated at limit={limit})"
        return "\n".join(hits) if hits else "(no matching files)"

    def _tool_grep_search(self, ws: Path, args: dict) -> str:
        pat_str = args.get("pattern") or ""
        if not pat_str:
            return "ERROR: pattern is required"
        try:
            pat = re.compile(pat_str)
        except re.error as exc:
            return f"ERROR: invalid regex: {exc}"
        rel = args.get("path") or "."
        max_hits = max(1, min(200, int(args.get("max_hits") or 50)))
        target, err = self._resolve_safe(ws, rel)
        if err or target is None:
            return err or "ERROR: invalid path"
        if not target.exists():
            return f"ERROR: path not found: {rel}"
        ws_root = ws.resolve()
        files_to_scan: list[Path] = []
        if target.is_file():
            files_to_scan.append(target)
        else:
            for root, dirs, files in os.walk(target):
                dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
                for fn in sorted(files):
                    if fn.endswith((".py", ".json", ".toml", ".md")):
                        files_to_scan.append(Path(root) / fn)
        hits: list[str] = []
        for fp in files_to_scan:
            try:
                text = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            rpath = fp.relative_to(ws_root).as_posix()
            for lineno, line in enumerate(text.splitlines(), 1):
                if pat.search(line):
                    hits.append(f"{rpath}:{lineno}: {line[:240]}")
                    if len(hits) >= max_hits:
                        return "\n".join(hits) + f"\n... (truncated at max_hits={max_hits})"
        return "\n".join(hits) if hits else "(no matches)"

    def _tool_read_file(self, ws: Path, args: dict) -> str:
        rel = args.get("path") or ""
        target, err = self._resolve_safe(ws, rel)
        if err or target is None:
            return err or "ERROR: invalid path"
        if not target.is_file():
            return f"ERROR: file not found: {rel}"
        start = max(1, int(args.get("start_line") or 1))
        end = int(args.get("end_line") or (start + 199))
        if end < start:
            end = start
        if end - start + 1 > _MAX_READ_LINES:
            end = start + _MAX_READ_LINES - 1
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        sliced = lines[start - 1 : min(end, total)]
        body = "\n".join(f"{start + i}: {line}" for i, line in enumerate(sliced))
        header = f"[{rel}: lines {start}-{min(end, total)} of {total}]\n"
        return (header + body)[:_MAX_TOOL_OUTPUT_CHARS]

    def _tool_edit_file(self, ws: Path, args: dict) -> str:
        rel = args.get("path") or ""
        old_text = args.get("old_text")
        new_text = args.get("new_text")
        if not isinstance(old_text, str) or not isinstance(new_text, str):
            return "ERROR: old_text and new_text must be strings"
        target, err = self._resolve_safe(ws, rel)
        if err or target is None:
            return err or "ERROR: invalid path"
        scope_err = self._check_write_scope(ws, target)
        if scope_err:
            return scope_err
        if not target.is_file():
            return f"ERROR: file not found: {rel}"
        text = target.read_text(encoding="utf-8", errors="replace")
        count = text.count(old_text)
        if count == 0:
            return f"ERROR: old_text not found in {rel}"
        target.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
        return f"OK: edited {rel} (replaced 1 of {count} occurrence(s))"

    def _tool_write_file(self, ws: Path, args: dict) -> str:
        rel = args.get("path") or ""
        content = args.get("content")
        if not isinstance(content, str):
            return "ERROR: content must be a string"
        target, err = self._resolve_safe(ws, rel)
        if err or target is None:
            return err or "ERROR: invalid path"
        scope_err = self._check_write_scope(ws, target)
        if scope_err:
            return scope_err
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"OK: wrote {rel} ({len(content)} chars)"

    def _dispatch_tool(self, ws: Path, name: str, args: dict) -> tuple[str, dict | None]:
        if name == "list_files":
            return self._tool_list_files(ws, args), None
        if name == "grep_search":
            return self._tool_grep_search(ws, args), None
        if name == "read_file":
            return self._tool_read_file(ws, args), None
        if name == "edit_file":
            return self._tool_edit_file(ws, args), None
        if name == "write_file":
            return self._tool_write_file(ws, args), None
        if name == "finish":
            card = {
                k: str(args[k])
                for k in ("action", "id", "op", "hypothesis", "expected", "reason")
                if k in args and args[k] is not None
            }
            if not card.get("action"):
                card["action"] = "submit"
            return "OK: finished", card
        return f"ERROR: unknown tool {name!r}", None

    def _post_chat(self, payload: dict) -> dict:
        if self._post_fn is not None:
            return self._post_fn(payload)
        if not self.cfg.api_base:
            raise RuntimeError("codex.api_base is required when mode='openai_api'")
        url = self.cfg.api_base.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.cfg.api_key_env, "") if self.cfg.api_key_env else ""
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.cfg.http_timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def propose(self, workspace: Path, brief_text: str) -> CodexReply:
        messages: list[dict] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": brief_text},
        ]
        deadline = time.monotonic() + self.cfg.timeout_s
        last_content = ""
        card: dict = {}

        for turn in range(1, self.cfg.max_tool_turns + 1):
            if time.monotonic() >= deadline:
                return CodexReply(
                    returncode=124,
                    last_message=last_content,
                    card=card,
                    stderr=f"openai_api timed out after {self.cfg.timeout_s:.0f}s (turn {turn - 1})",
                )
            payload = {
                "model": self.cfg.model,
                "messages": messages,
                "tools": TOOL_SCHEMAS,
                "temperature": self.cfg.temperature,
                "max_tokens": self.cfg.max_tokens,
            }
            t0 = time.monotonic()
            try:
                resp = self._post_chat(payload)
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError) as exc:
                return CodexReply(
                    returncode=1,
                    last_message=last_content,
                    stderr=f"openai_api request failed on turn {turn}: {exc}",
                )
            dt = time.monotonic() - t0
            choices = resp.get("choices") or []
            if not choices:
                return CodexReply(
                    returncode=1,
                    last_message=last_content,
                    stderr=f"openai_api returned empty choices on turn {turn}",
                )
            msg = choices[0].get("message") or {}
            content = msg.get("content") or ""
            if content:
                last_content = content
            tool_calls = msg.get("tool_calls") or []
            tool_names = [((tc.get("function") or {}).get("name") or "?") for tc in tool_calls]
            print(
                f"[openai_api turn {turn}/{self.cfg.max_tool_turns}] {dt:.1f}s tools={tool_names}",
                flush=True,
            )

            if not tool_calls:
                parsed = parse_action_card(content)
                return CodexReply(returncode=0, last_message=content, card=parsed)

            assistant_msg: dict = {"role": "assistant", "tool_calls": tool_calls}
            if content:
                assistant_msg["content"] = content
            messages.append(assistant_msg)

            finished_card: dict | None = None
            for tc in tool_calls:
                tc_id = tc.get("id") or f"call_{turn}"
                fn = tc.get("function") or {}
                fn_name = fn.get("name") or ""
                raw_args = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    if not isinstance(args, dict):
                        raise ValueError("tool arguments must be a JSON object")
                except (ValueError, TypeError) as exc:
                    result_text = f"ERROR: malformed JSON arguments for {fn_name}: {exc}"
                    fc = None
                else:
                    result_text, fc = self._dispatch_tool(workspace, fn_name, args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": fn_name,
                        "content": result_text,
                    }
                )
                if fc is not None:
                    finished_card = fc

            if finished_card is not None:
                return CodexReply(returncode=0, last_message=last_content, card=finished_card)

        return CodexReply(
            returncode=0,
            last_message=last_content,
            card=parse_action_card(last_content),
            stderr=f"openai_api reached max_tool_turns={self.cfg.max_tool_turns}",
        )
