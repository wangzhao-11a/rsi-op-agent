"""Preflight environment readiness probe inspired by InferRSI `doctor`."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import AgentConfig


@dataclass
class DoctorCheck:
    name: str
    status: str  # "PASS" | "WARN" | "FAIL"
    detail: str


@dataclass
class DoctorReport:
    checks: list[DoctorCheck] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.status != "FAIL" for c in self.checks)

    def to_dict(self) -> dict:
        return {"passed": self.passed, "checks": [asdict(c) for c in self.checks]}

    def render_text(self) -> str:
        icon = {"PASS": "[PASS]", "WARN": "[WARN]", "FAIL": "[FAIL]"}
        lines = ["=== rsi-op-agent doctor ==="]
        for c in self.checks:
            lines.append(f"{icon.get(c.status, '[?]')} {c.name}: {c.detail}")
        lines.append(f"OVERALL: {'PASS' if self.passed else 'FAIL'}")
        return "\n".join(lines)


def _check_hardware(cfg: AgentConfig) -> DoctorCheck:
    hw = cfg.hw
    detail = f"{hw.name} ({hw.vendor}/{hw.arch}, L2={hw.l2_mb:.0f}MB, cold_pool>={hw.cold_pool_mb:.0f}MB, graph={hw.graph_api})"
    if hw.status != "verified":
        return DoctorCheck("hardware_profile", "WARN", detail + f" [status={hw.status}]")
    return DoctorCheck("hardware_profile", "PASS", detail)


def _check_workspace(cfg: AgentConfig, workspace: Path) -> DoctorCheck:
    ws = workspace.resolve()
    if not ws.is_dir():
        return DoctorCheck("workspace_git", "FAIL", f"Workspace does not exist: {ws}")
    issues: list[str] = []
    if not (ws / ".git").exists():
        issues.append("not a git repo (.git missing)")
    for rel in cfg.engine.allowed_paths:
        if not (ws / rel).exists():
            issues.append(f"allowed_path missing: {rel}")
    broken_links = []
    for entry in ws.iterdir():
        if entry.is_symlink() and not entry.exists():
            broken_links.append(entry.name)
    if broken_links:
        issues.append(f"broken symlinks: {broken_links[:5]}")
    if issues:
        return DoctorCheck("workspace_git", "FAIL", f"{ws} -> " + "; ".join(issues))
    return DoctorCheck("workspace_git", "PASS", f"{ws} (allowed={cfg.engine.allowed_paths})")


def _check_llm_endpoint(cfg: AgentConfig) -> DoctorCheck:
    mode = cfg.codex.mode
    if mode == "replay":
        return DoctorCheck("llm_endpoint", "PASS", "mode=replay (offline)")
    if mode in ("native_loop", "openai_api"):
        if mode == "native_loop" and cfg.agent_loop.provider == "anthropic":
            api_base = cfg.agent_loop.api_base or "https://api.anthropic.com"
            key_env = cfg.agent_loop.api_key_env if cfg.agent_loop.api_key_env != "OPENAI_API_KEY" else "ANTHROPIC_API_KEY"
            has_key = bool(os.environ.get(key_env))
            st = "PASS" if has_key else "WARN"
            return DoctorCheck("llm_endpoint", st, f"anthropic {api_base} model={cfg.agent_loop.model} key_env({key_env})={'set' if has_key else 'unset'}")
        api_base = (cfg.agent_loop.api_base if mode == "native_loop" else cfg.codex.api_base) or cfg.codex.api_base
        model = (cfg.agent_loop.model if mode == "native_loop" else cfg.codex.model) or cfg.codex.model
        if not api_base:
            return DoctorCheck("llm_endpoint", "FAIL", f"mode={mode} requires api_base")
        url = api_base.rstrip("/") + "/models"
        headers = {}
        key_env = cfg.agent_loop.api_key_env if mode == "native_loop" else cfg.codex.api_key_env
        if key_env and os.environ.get(key_env):
            headers["Authorization"] = f"Bearer {os.environ[key_env]}"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            ids = [d.get("id") for d in (data.get("data") or []) if isinstance(d, dict)]
            if model and ids and model not in ids:
                return DoctorCheck("llm_endpoint", "WARN", f"{url} reachable, but model {model!r} not in {ids[:5]}")
            return DoctorCheck("llm_endpoint", "PASS", f"{url} reachable (models={ids[:4]})")
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            return DoctorCheck("llm_endpoint", "FAIL", f"{url} unreachable: {exc}")

    if mode == "docker":
        if not shutil.which("docker"):
            return DoctorCheck("llm_endpoint", "FAIL", "docker binary not found")
        if cfg.codex.codex_config and not Path(cfg.codex.codex_config).is_file():
            return DoctorCheck("llm_endpoint", "FAIL", f"codex_config missing: {cfg.codex.codex_config}")
        p = subprocess.run(["docker", "image", "inspect", cfg.codex.docker_image], capture_output=True)
        if p.returncode != 0:
            return DoctorCheck("llm_endpoint", "FAIL", f"docker image missing: {cfg.codex.docker_image}")
        return DoctorCheck("llm_endpoint", "PASS", f"docker codex image={cfg.codex.docker_image}")

    # local codex
    binary = cfg.codex.cmd.split()[0] if cfg.codex.cmd else "codex"
    if not shutil.which(binary):
        return DoctorCheck("llm_endpoint", "FAIL", f"codex binary not found: {binary}")
    return DoctorCheck("llm_endpoint", "PASS", f"local codex binary={shutil.which(binary)}")


def _check_sandbox(cfg: AgentConfig) -> DoctorCheck:
    sb = cfg.sandbox
    lock_path = Path(sb.lock_file)
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+b"):
            pass
    except OSError as exc:
        return DoctorCheck("sandbox_env", "FAIL", f"lock_file not writable ({lock_path}): {exc}")

    if sb.mode == "mock":
        return DoctorCheck("sandbox_env", "PASS", "mode=mock (offline)")
    if sb.mode == "docker":
        if not shutil.which("docker"):
            return DoctorCheck("sandbox_env", "FAIL", "docker binary not found for sandbox")
        p = subprocess.run(["docker", "image", "inspect", sb.docker_image], capture_output=True)
        if p.returncode != 0:
            return DoctorCheck("sandbox_env", "FAIL", f"sandbox image missing: {sb.docker_image}")
        return DoctorCheck("sandbox_env", "PASS", f"docker sandbox image={sb.docker_image} overlay={sb.overlay_packages}")

    # local sandbox
    py_bin = shutil.which(sb.python_bin) or sb.python_bin
    if not Path(py_bin).exists():
        return DoctorCheck("sandbox_env", "FAIL", f"python_bin not found: {sb.python_bin}")
    probe_code = (
        "import json, importlib.util\n"
        "info = {'cuda': 0, 'npu': 0, 'torch': False}\n"
        "try:\n"
        "  import torch; info['torch'] = True\n"
        "  if torch.cuda.is_available(): info['cuda'] = torch.cuda.device_count()\n"
        "except Exception as e: info['torch_err'] = str(e)\n"
        "try:\n"
        "  import torch_npu, torch\n"
        "  if hasattr(torch, 'npu') and torch.npu.is_available(): info['npu'] = torch.npu.device_count()\n"
        "except Exception: pass\n"
        f"info['pkgs'] = {{p: bool(importlib.util.find_spec(p)) for p in {sb.overlay_packages!r}}}\n"
        "print(json.dumps(info))\n"
    )
    env = {**os.environ, **sb.extra_env}
    try:
        p = subprocess.run([py_bin, "-c", probe_code], env=env, capture_output=True, text=True, timeout=30)
        if p.returncode != 0:
            return DoctorCheck("sandbox_env", "FAIL", f"local python probe failed: {(p.stderr or p.stdout).strip()[-200:]}")
        info = json.loads((p.stdout or "{}").strip().splitlines()[-1])
        missing_pkgs = [k for k, v in (info.get("pkgs") or {}).items() if not v]
        if missing_pkgs:
            return DoctorCheck("sandbox_env", "FAIL", f"overlay_packages not importable: {missing_pkgs}")
        if cfg.hw.vendor == "ascend" and info.get("npu", 0) <= 0:
            return DoctorCheck("sandbox_env", "FAIL", f"no Ascend NPU detected (info={info})")
        if cfg.hw.vendor == "nvidia" and info.get("cuda", 0) <= 0:
            return DoctorCheck("sandbox_env", "FAIL", f"no CUDA GPU detected (info={info})")
        return DoctorCheck("sandbox_env", "PASS", f"local {py_bin} cuda={info['cuda']} npu={info['npu']} overlay={sb.overlay_packages}")
    except Exception as exc:
        return DoctorCheck("sandbox_env", "FAIL", f"local sandbox probe error: {exc}")


def _check_memory_and_profiler(cfg: AgentConfig) -> DoctorCheck:
    issues: list[str] = []
    mem_root = Path(cfg.memory.root)
    try:
        mem_root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        issues.append(f"memory.root not writable: {exc}")
    if cfg.profiler.report_path and not Path(cfg.profiler.report_path).exists():
        issues.append(f"profiler.report_path missing: {cfg.profiler.report_path}")
    if cfg.profiler.trace_path and not Path(cfg.profiler.trace_path).exists():
        issues.append(f"profiler.trace_path missing: {cfg.profiler.trace_path}")
    if issues:
        return DoctorCheck("memory_and_profiler", "FAIL", "; ".join(issues))
    return DoctorCheck("memory_and_profiler", "PASS", f"memory.root={mem_root}")


def run_doctor(cfg: AgentConfig, workspace: str | Path) -> DoctorReport:
    ws = Path(workspace)
    checks = [
        _check_hardware(cfg),
        _check_workspace(cfg, ws),
        _check_llm_endpoint(cfg),
        _check_sandbox(cfg),
        _check_memory_and_profiler(cfg),
    ]
    return DoctorReport(checks=checks)
