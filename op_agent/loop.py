"""Autonomous gated inner loop: diagnose -> Codex edit -> 4-gate verify -> repair/abandon -> handoff."""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import brief, profiler
from .agent_loop import NativeAgentEngine
from .codex import CodexDriver, ReplayCodexDriver
from .config import AgentConfig
from .memory import MemoryStore, ingest_rsi_ledger
from .openai_driver import OpenAIAgentDriver
from .sandbox import DeviceLock, GateDecision, SandboxRunner


def _git(workspace: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=workspace,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def _changed_files(workspace: Path) -> list[str]:
    p = _git(workspace, "status", "--porcelain=v1", "-uall")
    files: list[str] = []
    for line in p.stdout.splitlines():
        if len(line) < 4:
            continue
        path = line[3:].strip()
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        files.append(path.replace("\\", "/").strip('"'))
    return sorted(set(files))


def _is_temp_path(path: str, verify_rel: str) -> bool:
    norm = path.replace("\\", "/")
    top = verify_rel.replace("\\", "/").split("/", 1)[0]
    return norm == verify_rel or norm.startswith(top + "/")


def _out_of_scope(paths: list[str], allowed_prefixes: list[str], verify_rel: str) -> list[str]:
    bad: list[str] = []
    for p in paths:
        if _is_temp_path(p, verify_rel):
            continue
        if p.endswith(".pyc") or "/__pycache__/" in f"/{p}":
            continue
        if not any(p.startswith(prefix) for prefix in allowed_prefixes):
            bad.append(p)
    return bad


def _cleanup_temp(workspace: Path, verify_rel: str) -> None:
    top = verify_rel.replace("\\", "/").split("/", 1)[0]
    target = workspace / top
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)


def _reset_workspace(workspace: Path, verify_rel: str) -> None:
    _git(workspace, "checkout", "--", ".", check=False)
    _git(workspace, "clean", "-fd", check=False)
    _cleanup_temp(workspace, verify_rel)


@dataclass
class LoopResult:
    status: str  # "submitted" | "no_change" | "exhausted"
    card: dict = field(default_factory=dict)
    gate_decision: GateDecision | None = None
    trajectory: list[dict] = field(default_factory=list)
    ingested: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "card": self.card,
            "gate_decision": self.gate_decision.to_dict() if self.gate_decision else None,
            "ingested": self.ingested,
            "steps": len(self.trajectory),
            "trajectory": self.trajectory,
        }


class OpAgentLoop:
    def __init__(
        self,
        cfg: AgentConfig,
        driver: CodexDriver | OpenAIAgentDriver | NativeAgentEngine | ReplayCodexDriver | None = None,
        sandbox: SandboxRunner | None = None,
        memory: MemoryStore | None = None,
    ):
        self.cfg = cfg
        self.hw = cfg.hw
        self.sandbox = sandbox or SandboxRunner(cfg.sandbox, cfg.gates, self.hw)
        if driver is not None:
            self.driver = driver
        elif cfg.codex.mode == "native_loop":
            self.driver = NativeAgentEngine(cfg, sandbox=self.sandbox)
        elif cfg.codex.mode == "openai_api":
            self.driver = OpenAIAgentDriver(
                cfg.codex, cfg.engine.allowed_paths, cfg.engine.verify_script_rel
            )
        else:
            self.driver = CodexDriver(cfg.codex)
        self.memory = memory or MemoryStore(cfg.memory.root)

    def _load_roofline_md(self) -> str:
        pcfg = self.cfg.profiler
        if pcfg.report_path and Path(pcfg.report_path).exists():
            return Path(pcfg.report_path).read_text(encoding="utf-8")
        if pcfg.trace_path and not Path(pcfg.trace_path).exists() and pcfg.capture_cmd.strip():
            with DeviceLock(self.cfg.sandbox.lock_file):
                subprocess.run(
                    pcfg.capture_cmd,
                    shell=True,
                    check=False,
                    timeout=pcfg.capture_timeout_s,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
        if pcfg.trace_path and Path(pcfg.trace_path).exists():
            rep = profiler.analyze_trace_file(
                pcfg.trace_path,
                hw=self.hw,
                anchor_regex=pcfg.anchor_regex or None,
                op_bytes_mb=pcfg.op_bytes_mb or None,
                saturation_pct=pcfg.saturation_pct,
            )
            return profiler.render_roofline_markdown(rep)
        return ""

    def _save_trajectory(self, result: LoopResult) -> Path:
        out_dir = Path(self.cfg.artifacts_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_path = out_dir / f"inner-trajectory-{ts}.json"
        out_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return out_path

    def run(
        self,
        workspace: str | Path,
        rsi_brief_path: str | Path | None = None,
        rsi_context_path: str | Path | None = None,
        rsi_card_path: str | Path | None = None,
    ) -> LoopResult:
        ws = Path(workspace).resolve()
        verify_rel = self.cfg.engine.verify_script_rel
        base_scope = self.cfg.scope()

        # 1. Ingest outer ledger if passed via RSI_CONTEXT
        ingested = {"facts": 0, "failures": 0, "recipes": 0}
        if rsi_context_path and Path(rsi_context_path).exists():
            ctx = json.loads(Path(rsi_context_path).read_text(encoding="utf-8"))
            ledger = ctx.get("ledger")
            if ledger:
                ingested = ingest_rsi_ledger(self.memory, ledger, base_scope)

        outer_brief = ""
        if rsi_brief_path and Path(rsi_brief_path).exists():
            outer_brief = Path(rsi_brief_path).read_text(encoding="utf-8")

        roofline_md = self._load_roofline_md()
        trajectory: list[dict] = []
        prior_attempts: list[str] = []

        # 2. Outer hypothesis loop
        for h_idx in range(1, self.cfg.codex.max_hypotheses + 1):
            last_decision: GateDecision | None = None
            last_diff_stat = ""
            current_op = ""

            for it in range(1, self.cfg.codex.max_inner_iters + 1):
                mem_md = self.memory.render_markdown(
                    base_scope, max_items_per_kind=self.cfg.memory.max_items_per_kind
                )
                prompt = brief.render_inner_brief(
                    cfg=self.cfg,
                    hw=self.hw,
                    outer_brief=outer_brief,
                    roofline_md=roofline_md,
                    memory_md=mem_md,
                    hypothesis_idx=h_idx,
                    inner_iter=it,
                    last_decision=last_decision,
                    last_diff_stat=last_diff_stat,
                    prior_attempts=prior_attempts,
                )
                reply = self.driver.propose(ws, prompt)
                card = dict(reply.card or {})
                current_op = card.get("op") or card.get("id") or current_op
                step_rec = {
                    "hypothesis": h_idx,
                    "iter": it,
                    "codex_rc": reply.returncode,
                    "card": card,
                }

                if reply.returncode != 0:
                    step_rec["outcome"] = "codex_error"
                    if reply.stderr:
                        step_rec["codex_stderr"] = reply.stderr[-500:]
                    trajectory.append(step_rec)
                    prior_attempts.append(f"假设#{h_idx} Codex 退出码 {reply.returncode}：{reply.stderr[-120:]}")
                    _reset_workspace(ws, verify_rel)
                    break

                changed = _changed_files(ws)
                engine_changed = [
                    p for p in changed
                    if not _is_temp_path(p, verify_rel) and not p.endswith(".pyc") and "/__pycache__/" not in f"/{p}"
                ]

                if card.get("action") == "abandon" or not engine_changed:
                    reason = card.get("reason") or "no engine diff left"
                    step_rec["outcome"] = "abandon"
                    step_rec["reason"] = reason
                    trajectory.append(step_rec)
                    if card.get("action") == "abandon" and card.get("reason"):
                        self.memory.add(
                            "fact",
                            scope={**base_scope, "op": current_op},
                            summary=f"自主放弃诊断 ({current_op or 'unknown'}): {str(reason)[:400]}",
                            evidence={"source": "agent_abandon", "expected": card.get("expected", "")},
                        )
                    _reset_workspace(ws, verify_rel)
                    if h_idx == 1 and it == 1 and not engine_changed:
                        res = LoopResult(status="no_change", trajectory=trajectory, ingested=ingested)
                        self._save_trajectory(res)
                        return res
                    prior_attempts.append(f"假设#{h_idx} ({current_op or 'unknown'}) 放弃：{reason}")
                    break

                # Scope check before running sandbox
                bad = _out_of_scope(changed, self.cfg.engine.allowed_paths, verify_rel)
                if bad:
                    last_decision = GateDecision(
                        passed=False,
                        failed_gates=["scope"],
                        summary=f"Out-of-scope edits: {', '.join(bad)}",
                        repair_hint=f"已检测到越界修改 {bad}，请仅修改 {self.cfg.engine.allowed_paths} 与 {verify_rel}。",
                    )
                    step_rec["outcome"] = "scope_violation"
                    step_rec["bad_paths"] = bad
                    trajectory.append(step_rec)
                    # Revert only out-of-scope files so allowed edits survive for repair
                    for bp in bad:
                        full = ws / bp
                        tracked = _git(ws, "ls-files", "--error-unmatch", bp, check=False).returncode == 0
                        if tracked:
                            _git(ws, "checkout", "--", bp, check=False)
                        elif full.exists():
                            full.unlink(missing_ok=True)
                    last_diff_stat = _git(ws, "diff", "--stat", check=False).stdout
                    continue

                # 3. Execute 4-gate sandbox verifier
                decision = self.sandbox.run(ws, verify_rel)
                step_rec["gate"] = decision.to_dict()

                if decision.passed:
                    step_rec["outcome"] = "submitted"
                    trajectory.append(step_rec)
                    _cleanup_temp(ws, verify_rel)
                    cited_ids = list(card.get("cited_memory_ids") or [])
                    if cited_ids:
                        self.memory.record_attribution(cited_ids, "win", op=current_op, details={"summary": decision.summary})
                    out_card = {
                        "id": card.get("id") or f"op-h{h_idx}",
                        "hypothesis": card.get("hypothesis") or f"Verified via 4-gate sandbox ({decision.summary})",
                        "expected": card.get("expected") or decision.summary,
                    }
                    if cited_ids:
                        out_card["cited_memory_ids"] = cited_ids
                    if rsi_card_path:
                        Path(rsi_card_path).write_text(
                            json.dumps(out_card, ensure_ascii=False, indent=2), encoding="utf-8"
                        )
                    res = LoopResult(
                        status="submitted",
                        card=out_card,
                        gate_decision=decision,
                        trajectory=trajectory,
                        ingested=ingested,
                    )
                    self._save_trajectory(res)
                    return res

                # Failed gates
                step_rec["outcome"] = "gate_failed"
                trajectory.append(step_rec)
                if decision.fatal_headroom:
                    cited_ids = list(card.get("cited_memory_ids") or [])
                    if cited_ids:
                        self.memory.record_attribution(cited_ids, "abandon", op=current_op, details={"summary": decision.summary})
                    self.memory.add(
                        "failure",
                        scope={**base_scope, "op": current_op},
                        summary=f"冷 L2 收益不足提前放弃：{decision.summary}",
                        evidence={"details": decision.details, "hypothesis": card.get("hypothesis", "")},
                    )
                    prior_attempts.append(f"假设#{h_idx} ({current_op or 'unknown'}) 收益不足：{decision.summary}")
                    _reset_workspace(ws, verify_rel)
                    break

                last_decision = decision
                last_diff_stat = _git(ws, "diff", "--stat", check=False).stdout
            else:
                # Exhausted inner repairs for this hypothesis
                if last_decision is not None:
                    cited_ids = list(card.get("cited_memory_ids") or [])
                    if cited_ids:
                        self.memory.record_attribution(cited_ids, "loss", op=current_op, details={"summary": last_decision.summary})
                    self.memory.add(
                        "failure",
                        scope={**base_scope, "op": current_op},
                        summary=f"内层 {self.cfg.codex.max_inner_iters} 轮未过门控：{last_decision.summary}",
                        evidence={"failed_gates": last_decision.failed_gates, "hint": last_decision.repair_hint},
                    )
                    prior_attempts.append(f"假设#{h_idx} ({current_op or 'unknown'}) 未过门控：{last_decision.summary}")
                _reset_workspace(ws, verify_rel)

        res = LoopResult(status="exhausted", trajectory=trajectory, ingested=ingested)
        self._save_trajectory(res)
        return res
