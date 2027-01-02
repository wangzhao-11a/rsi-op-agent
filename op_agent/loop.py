"""Autonomous gated inner loop: diagnose -> Codex edit -> 4-gate verify -> repair/abandon -> handoff."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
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

    def _load_roofline_md(self, ws: Path | None = None) -> str:
        pcfg = self.cfg.profiler
        head = (
            _git(ws, "rev-parse", "--short=12", "HEAD", check=False).stdout.strip()
            if ws is not None
            else ""
        )
        if pcfg.report_path:
            commit_sidecar: Path | None = Path(pcfg.report_path + ".commit")
        elif pcfg.trace_path:
            commit_sidecar = Path(pcfg.trace_path + ".commit")
        else:
            commit_sidecar = None

        last_commit = (
            commit_sidecar.read_text(encoding="utf-8").strip()
            if commit_sidecar and commit_sidecar.exists()
            else ""
        )
        commit_changed = bool(pcfg.reprofile_on_commit and head and last_commit != head)
        trace_exists = bool(pcfg.trace_path and Path(pcfg.trace_path).exists())
        report_exists = bool(pcfg.report_path and Path(pcfg.report_path).exists())

        if report_exists and not commit_changed:
            return Path(pcfg.report_path).read_text(encoding="utf-8")

        need_capture = bool(pcfg.capture_cmd.strip() and (not trace_exists or commit_changed))
        captured_ok = False
        if need_capture:
            env = dict(os.environ)
            if ws is not None:
                env["RSI_WORKSPACE"] = str(ws)
            if head:
                env["RSI_HEAD"] = head
            with DeviceLock(self.cfg.sandbox.lock_file):
                proc = subprocess.run(
                    pcfg.capture_cmd,
                    shell=True,
                    check=False,
                    timeout=pcfg.capture_timeout_s,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                )
            captured_ok = proc.returncode == 0

        if (
            pcfg.trace_path
            and Path(pcfg.trace_path).exists()
            and (not report_exists or captured_ok or not need_capture)
        ):
            rep = profiler.analyze_trace_file(
                pcfg.trace_path,
                hw=self.hw,
                anchor_regex=pcfg.anchor_regex or None,
                op_bytes_mb=pcfg.op_bytes_mb or None,
                saturation_pct=pcfg.saturation_pct,
            )
            md = profiler.render_roofline_markdown(rep)
            if pcfg.report_path:
                rp = Path(pcfg.report_path)
                rp.parent.mkdir(parents=True, exist_ok=True)
                rp.write_text(md, encoding="utf-8")
                rp.with_suffix(".json").write_text(
                    json.dumps(rep.to_dict(), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            if commit_sidecar and head and (captured_ok or not need_capture):
                commit_sidecar.parent.mkdir(parents=True, exist_ok=True)
                commit_sidecar.write_text(head, encoding="utf-8")
            if commit_changed and captured_ok:
                if rep.top_gap_pairs:
                    tg = rep.top_gap_pairs[0]
                    top_gap_str = f"{tg['before']} -> {tg['after']} ({tg['total_ms']}ms / {tg['count']}x)"
                else:
                    top_gap_str = "none"
                self.memory.add(
                    "fact",
                    scope=self.cfg.scope(),
                    summary=(
                        f"Profile@{head}: span={rep.span_ms:.1f}ms busy={rep.union_ms:.1f}ms "
                        f"gap={rep.gap_ms:.1f}ms ({rep.idle_pct:.1f}% idle); top_gap={top_gap_str}"
                    ),
                    evidence={
                        "commit": head,
                        "span_ms": round(rep.span_ms, 2),
                        "union_ms": round(rep.union_ms, 2),
                        "gap_ms": round(rep.gap_ms, 2),
                        "idle_pct": round(rep.idle_pct, 2),
                        "top_gap": rep.top_gap_pairs[:3],
                    },
                )
            return md

        if report_exists:
            return Path(pcfg.report_path).read_text(encoding="utf-8")
        return ""

    def _extract_step_budget(self, ctx: dict) -> dict | None:
        """Compute dynamic step-level minimum savings from outer RSI_CONTEXT & calibrated state.json."""
        bms = ctx.get("best_metrics_seconds") or {}
        if not isinstance(bms, dict) or not bms:
            return None
        primary_name = "W0" if "W0" in bms else next(iter(bms))
        wm = bms.get(primary_name) or {}
        tpot_s = wm.get("tpot")
        if not isinstance(tpot_s, (int, float)) or tpot_s <= 0:
            return None
        base_tpot_ms = float(tpot_s) * 1000.0
        outer_tol_pct = 0.0
        run_dir = ctx.get("run_dir")
        if run_dir:
            sp = Path(run_dir) / "state.json"
            if sp.exists():
                try:
                    st = json.loads(sp.read_text(encoding="utf-8"))
                    rms = ((st.get("noise") or {}).get(primary_name) or {}).get("rms") or {}
                    e2e_rms = rms.get("e2e")
                    if isinstance(e2e_rms, (int, float)) and e2e_rms > 0:
                        outer_tol_pct = round(100.0 * float(e2e_rms) * 1.5, 2)
                except Exception:
                    pass
        required_gain_pct = max(
            float(self.cfg.gates.min_step_gain_pct),
            outer_tol_pct * float(self.cfg.gates.outer_tol_multiplier),
        )
        effective_min_delta_ms = max(
            float(self.cfg.gates.min_tok_delta_ms),
            base_tpot_ms * (required_gain_pct / 100.0),
        )
        return {
            "primary_workload": primary_name,
            "base_tpot_ms": round(base_tpot_ms, 3),
            "outer_tol_pct": outer_tol_pct,
            "required_gain_pct": round(required_gain_pct, 2),
            "effective_min_delta_ms": round(effective_min_delta_ms, 3),
        }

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

        # 1. Ingest outer ledger & extract dynamic step budget if passed via RSI_CONTEXT
        ingested = {"facts": 0, "failures": 0, "recipes": 0}
        step_budget: dict | None = None
        if rsi_context_path and Path(rsi_context_path).exists():
            ctx = json.loads(Path(rsi_context_path).read_text(encoding="utf-8"))
            ledger = ctx.get("ledger")
            if ledger:
                ingested = ingest_rsi_ledger(self.memory, ledger, base_scope)
            step_budget = self._extract_step_budget(ctx)

        outer_brief = ""
        if rsi_brief_path and Path(rsi_brief_path).exists():
            outer_brief = Path(rsi_brief_path).read_text(encoding="utf-8")

        roofline_md = self._load_roofline_md(ws)
        trace_idx = None
        if self.cfg.profiler.trace_path and Path(self.cfg.profiler.trace_path).exists():
            trace_idx = profiler.TraceQueryIndex(
                self.cfg.profiler.trace_path,
                hw=self.hw,
                anchor_regex=self.cfg.profiler.anchor_regex or None,
            )
        if self.sandbox is not None:
            self.sandbox.step_budget = step_budget
            self.sandbox.trace_index = trace_idx
        deadline = time.monotonic() + float(self.cfg.codex.timeout_s)
        trajectory: list[dict] = []
        prior_attempts: list[str] = []

        # 2. Outer hypothesis loop
        for h_idx in range(1, self.cfg.codex.max_hypotheses + 1):
            last_decision: GateDecision | None = None
            last_diff_stat = ""
            current_op = ""

            for it in range(1, self.cfg.codex.max_inner_iters + 1):
                if deadline - time.monotonic() < 60.0:
                    trajectory.append({
                        "hypothesis": h_idx,
                        "iter": it,
                        "outcome": "budget_exhausted",
                        "reason": f"remaining wall-clock budget < 60s (limit={self.cfg.codex.timeout_s:.0f}s)",
                    })
                    _reset_workspace(ws, verify_rel)
                    res = LoopResult(status="exhausted", trajectory=trajectory, ingested=ingested)
                    self._save_trajectory(res)
                    return res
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
                    step_budget=step_budget,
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
                    partial_changed = [
                        p for p in _changed_files(ws)
                        if not _is_temp_path(p, verify_rel) and not p.endswith(".pyc") and "/__pycache__/" not in f"/{p}"
                    ]
                    step_rec["outcome"] = "codex_error"
                    step_rec["partial_changed"] = partial_changed
                    if reply.stderr:
                        step_rec["codex_stderr"] = reply.stderr[-500:]
                    trajectory.append(step_rec)
                    err_tail = (reply.stderr or "").strip()[-200:]
                    self.memory.add(
                        "failure",
                        scope={**base_scope, "op": current_op or "timeout"},
                        summary=f"内层执行中断 (rc={reply.returncode}): {err_tail}; partial_files={partial_changed}",
                        evidence={"returncode": reply.returncode, "partial_files": partial_changed, "stderr": err_tail},
                        invalidators=["budget time for run_verify before timeout; keep edits focused on one cohesive hot function or sub-pipeline per call"],
                    )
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
                        # Unmeasured LLM abandon opinions must NOT pollute verified Facts
                        # (otherwise repeated abandons form a self-reinforcing doom loop).
                        abandon_scope = {**base_scope, "op": current_op}
                        self.memory.add(
                            "fact",
                            scope=abandon_scope,
                            summary=f"自主放弃诊断 ({current_op or 'unknown'}): {str(reason)[:400]}",
                            evidence={"source": "agent_abandon", "expected": card.get("expected", "")},
                            status="unverified",
                            confidence="unverified",
                            dedup_key=f"agent_abandon:{json.dumps(abandon_scope, sort_keys=True)}",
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
                        # InferRSI rule: inner gate pass is NOT an outer win; record neutral 'submitted' only.
                        self.memory.record_attribution(cited_ids, "submitted", op=current_op, details={"summary": decision.summary})
                    out_card = {
                        "id": card.get("id") or f"op-h{h_idx}",
                        "hypothesis": card.get("hypothesis") or f"Verified via 4-gate sandbox ({decision.summary})",
                        "expected": card.get("expected") or decision.summary,
                    }
                    if card.get("action_type"):
                        out_card["action_type"] = card["action_type"]
                    if card.get("target_symbol"):
                        out_card["target_symbol"] = card["target_symbol"]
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
