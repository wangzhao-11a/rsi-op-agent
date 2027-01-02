"""TOML configuration schema for rsi-op-agent."""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .backends import HardwareProfile, get_profile


class HardwareConfig(BaseModel):
    profile: str = "gb10-sm121"
    l2_mb: float | None = Field(default=None, gt=0)
    spec_bw_gbps: float | None = Field(default=None, gt=0)
    sustained_bw_gbps: float | None = Field(default=None, gt=0)
    cold_pool_mb: float | None = Field(default=None, gt=0)

    def resolve(self) -> HardwareProfile:
        return get_profile(
            self.profile,
            l2_mb=self.l2_mb,
            spec_bw_gbps=self.spec_bw_gbps,
            sustained_bw_gbps=self.sustained_bw_gbps,
            cold_pool_mb=self.cold_pool_mb,
        )


class EngineConfig(BaseModel):
    name: str = "vllm"
    model: str = "Qwen4-35B-A3B-FP8"
    allowed_paths: list[str] = Field(default_factory=lambda: ["vllm/"])
    verify_script_rel: str = ".op_agent/verify.py"


class AgentLoopConfig(BaseModel):
    provider: Literal["openai_chat", "anthropic"] = "openai_chat"
    api_base: str = ""
    api_key_env: str = "OPENAI_API_KEY"
    model: str = ""
    stream: bool = True
    http_timeout_s: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(default=8192, gt=0)
    max_tool_turns: int = Field(default=25, gt=0)
    triage_max_turns: int = Field(default=5, gt=0)
    probe_max_turns: int = Field(default=4, gt=0)
    implement_max_turns: int = Field(default=8, gt=0)
    verify_max_turns: int = Field(default=8, gt=0)
    implement_read_turns: int = Field(default=2, ge=0)
    max_context_chars: int = Field(default=90_000, gt=1000)
    keep_recent_turns: int = Field(default=5, gt=0)
    fold_only_over_budget: bool = True
    hard_phase_mask: bool = True


class CodexConfig(BaseModel):
    mode: Literal["local", "docker", "openai_api", "native_loop", "replay"] = "docker"
    cmd: str = "codex exec --skip-git-repo-check --dangerously-bypass-approvals-and-sandbox --output-last-message {last_msg} -"
    docker_image: str = "rsi-agent:codex"
    codex_config: str = ""
    api_base: str = ""
    api_key_env: str = "OPENAI_API_KEY"
    model: str = ""
    max_tool_turns: int = Field(default=24, gt=0)
    http_timeout_s: float = Field(default=180.0, gt=0)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(default=8192, gt=0)
    cpus: int = Field(default=4, gt=0)
    timeout_s: float = Field(default=1500.0, gt=0)
    max_inner_iters: int = Field(default=4, gt=0)
    max_hypotheses: int = Field(default=3, gt=0)


class SandboxConfig(BaseModel):
    mode: Literal["docker", "local", "mock"] = "docker"
    docker_image: str = "vllm/vllm-openai:qwen4"
    overlay_packages: list[str] = Field(default_factory=list)
    extra_args: list[str] = Field(
        default_factory=lambda: ["--gpus", "all", "--ipc=host", "-e", "PYTHONDONTWRITEBYTECODE=1"]
    )
    extra_env: dict[str, str] = Field(default_factory=dict)
    python_bin: str = "python3"
    timeout_s: float = Field(default=300.0, gt=0)
    lock_file: str = ".op_agent_device.lock"
    external_gate_cmd: str = ""


class GateThresholds(BaseModel):
    min_cos: float = Field(default=0.99999, ge=-1.0, le=1.0)
    max_abs_diff: float = Field(default=0.05, ge=0.0)
    max_top2_logp_err: float = Field(default=0.01, ge=0.0)
    require_real_layout: bool = False
    require_graph: bool = True
    max_first_to_steady_ratio: float = Field(default=2.5, gt=1.0)
    max_first_ms_abs: float = Field(default=5.0, gt=0.0)
    min_speedup_ratio: float = Field(default=1.05, gt=1.0)
    min_tok_delta_ms: float = Field(default=0.10, ge=0.0)
    max_regression_ratio: float = Field(default=1.02, ge=1.0)
    max_host_regression_ratio: float = Field(default=1.05, ge=1.0)
    require_cold_l2: bool = True
    required_batch_sizes: list[int] = Field(default_factory=lambda: [1, 2, 4, 8, 16, 32])
    enforce_step_impact: bool = False
    allow_structural_only: bool = True
    min_step_gain_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    outer_tol_multiplier: float = Field(default=2.0, ge=0.0)
    require_trace_amdahl: bool = False
    require_abba_stats: bool = False
    max_baseline_cv_pct: float = Field(default=10.0, gt=0.0)


class MemoryConfig(BaseModel):
    root: str = ".op_agent_memory"
    max_items_per_kind: int = Field(default=12, gt=0)


class ProfilerConfig(BaseModel):
    trace_path: str = ""
    report_path: str = ""
    capture_cmd: str = ""
    capture_timeout_s: float = Field(default=600.0, gt=0)
    reprofile_on_commit: bool = False
    anchor_regex: str = r"_lm_head_q4_coarse_kernel"
    saturation_pct: float = Field(default=85.0, gt=0.0, le=100.0)
    op_bytes_mb: dict[str, float] = Field(default_factory=dict)


class AgentConfig(BaseModel):
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    engine: EngineConfig = Field(default_factory=EngineConfig)
    codex: CodexConfig = Field(default_factory=CodexConfig)
    agent_loop: AgentLoopConfig = Field(default_factory=AgentLoopConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    gates: GateThresholds = Field(default_factory=GateThresholds)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    profiler: ProfilerConfig = Field(default_factory=ProfilerConfig)
    artifacts_dir: str = ".op_agent_runs"

    @property
    def hw(self) -> HardwareProfile:
        return self.hardware.resolve()

    def scope(self, op: str = "") -> dict[str, str]:
        return {
            "soc": self.hardware.profile,
            "engine": self.engine.name,
            "model": self.engine.model,
            "op": op,
        }


def load_config(path: str | Path) -> AgentConfig:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return AgentConfig.model_validate(data)
