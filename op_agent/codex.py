"""Codex CLI driver (local, docker-sandboxed, and offline replay)."""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .config import CodexConfig


@dataclass
class CodexReply:
    returncode: int
    last_message: str
    card: dict = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""


def parse_action_card(text: str) -> dict:
    """Extract the last JSON object containing 'id' or 'action' from Codex's reply."""
    card: dict = {}
    for m in re.finditer(r"\{[^{}]*\}", text or ""):
        try:
            obj = json.loads(m.group(0))
        except ValueError:
            continue
        if isinstance(obj, dict) and (obj.get("id") or obj.get("action")):
            card = {
                k: str(obj[k])
                for k in ("id", "hypothesis", "expected", "action", "op", "reason")
                if k in obj
            }
            if isinstance(obj.get("cited_memory_ids"), list):
                card["cited_memory_ids"] = [str(x).strip() for x in obj["cited_memory_ids"] if str(x).strip()]
    return card


class CodexDriver:
    """Invoke `codex exec` either directly or inside an isolated Docker sandbox."""

    def __init__(self, cfg: CodexConfig):
        self.cfg = cfg

    def propose(self, workspace: Path, brief_text: str) -> CodexReply:
        if self.cfg.mode == "local":
            return self._run_local(workspace, brief_text)
        if self.cfg.mode == "docker":
            return self._run_docker(workspace, brief_text)
        raise RuntimeError(f"CodexDriver does not handle mode={self.cfg.mode!r}; use ReplayCodexDriver")

    def _run_local(self, workspace: Path, brief_text: str) -> CodexReply:
        with tempfile.TemporaryDirectory(prefix="rsi-op-codex-") as td:
            td_path = Path(td)
            last_msg = td_path / "last.txt"
            env = dict(os.environ)
            if self.cfg.codex_config:
                shutil.copyfile(self.cfg.codex_config, td_path / "config.toml")
                env["CODEX_HOME"] = str(td_path)
            cmd_str = self.cfg.cmd.format(last_msg=str(last_msg))
            try:
                p = subprocess.run(
                    shlex.split(cmd_str, posix=(os.name != "nt")),
                    input=brief_text,
                    cwd=workspace,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.cfg.timeout_s,
                )
            except subprocess.TimeoutExpired:
                return CodexReply(returncode=124, last_message="", stderr=f"codex timed out after {self.cfg.timeout_s:.0f}s")
            msg = last_msg.read_text(encoding="utf-8", errors="replace") if last_msg.exists() else (p.stdout or "")
            return CodexReply(
                returncode=p.returncode,
                last_message=msg,
                card=parse_action_card(msg),
                stdout=p.stdout or "",
                stderr=p.stderr or "",
            )

    def _run_docker(self, workspace: Path, brief_text: str) -> CodexReply:
        cname = f"rsi-op-codex-{uuid.uuid4().hex[:8]}"
        with tempfile.TemporaryDirectory(prefix="rsi-op-codex-home-") as td:
            codex_home = Path(td)
            if self.cfg.codex_config:
                shutil.copyfile(self.cfg.codex_config, codex_home / "config.toml")
            cmd = [
                "docker", "run", "--rm", "-i", "--name", cname,
                "--network", "host",
                f"--cpus={self.cfg.cpus}",
                "-e", "CODEX_HOME=/codex",
                "-v", f"{codex_home}:/codex",
                "-v", f"{workspace}:/work",
                "-w", "/work",
                self.cfg.docker_image,
                "codex", "exec",
                "--skip-git-repo-check",
                "--dangerously-bypass-approvals-and-sandbox",
                "--output-last-message", "/codex/last.txt",
                "-",
            ]
            if hasattr(os, "getuid") and hasattr(os, "getgid"):
                uid_idx = cmd.index("--network")
                cmd[uid_idx:uid_idx] = ["--user", f"{os.getuid()}:{os.getgid()}"]
            try:
                p = subprocess.run(
                    cmd,
                    input=brief_text,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.cfg.timeout_s,
                )
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return CodexReply(returncode=124, last_message="", stderr=f"docker codex timed out after {self.cfg.timeout_s:.0f}s")
            last_msg = codex_home / "last.txt"
            msg = last_msg.read_text(encoding="utf-8", errors="replace") if last_msg.exists() else (p.stdout or "")
            return CodexReply(
                returncode=p.returncode,
                last_message=msg,
                card=parse_action_card(msg),
                stdout=p.stdout or "",
                stderr=p.stderr or "",
            )


class ReplayCodexDriver:
    """Deterministic offline driver for testing the inner loop without Codex or a GPU."""

    def __init__(self, steps: list[Callable[[Path, str], CodexReply]]):
        self.steps = list(steps)
        self.calls: list[str] = []

    def propose(self, workspace: Path, brief_text: str) -> CodexReply:
        self.calls.append(brief_text)
        if not self.steps:
            return CodexReply(returncode=0, last_message="", card={"action": "abandon", "reason": "no scripted steps left"})
        fn = self.steps.pop(0)
        return fn(workspace, brief_text)
