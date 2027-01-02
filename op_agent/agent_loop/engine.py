"""Phased autonomous Agent Loop engine (TRIAGE -> PROBE -> IMPLEMENT -> VERIFY_REPAIR)."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from ..codex import CodexReply, parse_action_card
from ..config import AgentConfig
from ..sandbox import SandboxRunner
from .context import ContextManager
from .journal import EventJournal
from .provider import LLMProvider, build_provider
from .tools import TOOL_SCHEMAS, OperatorToolRuntime, tools_for_names

PHASE_TRIAGE = "TRIAGE"
PHASE_PROBE = "PROBE"
PHASE_IMPLEMENT = "IMPLEMENT"
PHASE_VERIFY_REPAIR = "VERIFY_REPAIR"

_PHASE_ORDER = {
    PHASE_TRIAGE: 0,
    PHASE_PROBE: 1,
    PHASE_IMPLEMENT: 2,
    PHASE_VERIFY_REPAIR: 3,
}

_PHASE_ALLOWED_TOOLS: dict[str, set[str]] = {
    PHASE_TRIAGE: {
        "list_files", "get_symbols", "grep_search", "read_file", "git_diff",
        "query_trace", "run_probe", "edit_file", "write_file", "finish",
    },
    PHASE_PROBE: {
        "query_trace", "grep_search", "run_probe", "read_file", "edit_file", "write_file", "git_diff", "finish",
    },
    PHASE_IMPLEMENT: {
        "edit_file", "write_file", "revert_file", "read_file", "git_diff",
        "run_verify", "finish",
    },
    PHASE_VERIFY_REPAIR: {
        "run_verify", "edit_file", "write_file", "revert_file", "read_file",
        "git_diff", "finish",
    },
}

_SYSTEM_PROMPT = """You are an autonomous inference performance optimization agent running inside a phased state machine:
  1. TRIAGE: Inspect the profiling report, use `query_trace` (if available) to drill into idle gaps, host/runtime overlap, or device hotspots — including `callers_of` (thread-aware caller stacks), `children_of` (direct children, `self_ms`, leaf ops), and `amdahl_check` (to verify the target symbol's merged trace wall-time share and Amdahl E2E upper bound BEFORE writing any code). Target ONLY genuine framework-code (`framework_patch`) or operator/kernel (`operator_kernel`) bottlenecks whose Amdahl upper bound clears the required step-level gain bar — NEVER submit tiny sub-threshold micro-optimizations or config/launch-script tweaks.
  2. PROBE: Run a short `run_probe` microbench or `query_trace(action='amdahl_check', ...)` to verify baseline latency and confirm the target clears the required absolute step-delta (`ms/tok`) and Amdahl bound before editing. If no editable bottleneck has sufficient headroom, call `finish(action='abandon', ...)` with concrete measured evidence.
  3. IMPLEMENT: Make minimal, surgical framework or operator/kernel edits ONLY inside allowed engine paths (`edit_file`/`write_file`). Write `.op_agent/verify.py` using `op_agent_harness` (`bench_abba_pair`, `make_ro_l2_flush` for kernels) with `mode='kernel'` or `mode='framework'`, ALWAYS including `target_symbol` (matching a real trace event) and `abba` stats in the emitted report.
  4. VERIFY_REPAIR: Call `run_verify` to run the objective gates (accuracy/equivalence, graph, zero JIT, bubble regression guard, ABBA noise/CI gate, step-impact delta, and trace-backed Amdahl bound). Fix failures using returned diagnostics. When all gates pass, call `finish(action='submit', action_type=..., target_symbol=..., ...)`. If only speedup/amdahl fails (headroom too small), call `finish(action='abandon', ...)`.

Keep every step focused, fast, and strictly grounded in real measurements."""


def _summarize_tool_args(name: str, args: dict) -> str:
    """Build a compact diagnostic summary of tool call arguments for events.jsonl."""
    if name in ("list_files", "git_diff"):
        parts = [str(args.get("path") or ".")]
        if args.get("glob_pattern"):
            parts.append(str(args["glob_pattern"]))
        return " ".join(parts)[:160]
    if name == "get_symbols":
        return str(args.get("path") or "")[:160]
    if name == "grep_search":
        return f"pat={args.get('pattern')!r} path={args.get('path') or '.'}"[:160]
    if name == "read_file":
        s = args.get("start_line") or 1
        e = args.get("end_line") or ""
        return f"{args.get('path') or ''}:{s}-{e}"[:160]
    if name in ("edit_file", "write_file", "revert_file"):
        path = str(args.get("path") or "")
        if name == "write_file":
            return f"{path} ({len(str(args.get('content') or ''))} chars)"[:160]
        if name == "edit_file":
            return f"{path} (old={len(str(args.get('old_text') or ''))} new={len(str(args.get('new_text') or ''))})"[:160]
        return path[:160]
    if name == "query_trace":
        parts = [str(args.get("action") or "summary")]
        for k in ("before", "after", "pattern", "cat"):
            if args.get(k):
                parts.append(f"{k}={args[k]}")
        return " ".join(parts)[:160]
    if name == "run_probe":
        return f"code={len(str(args.get('code') or ''))} chars"[:160]
    if name == "finish":
        return f"action={args.get('action')} op={args.get('op') or ''}"[:160]
    return ""


def _has_engine_diff(workspace: Path, allowed_paths: list[str], verify_rel: str) -> bool:
    """Return True if at least one non-temp file under allowed_paths is modified/untracked."""
    p = subprocess.run(
        ["git", "status", "--porcelain=v1", "-uall"],
        cwd=workspace,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if p.returncode != 0:
        return True  # fail safe: keep existing behavior if git status unavailable
    norm_verify = verify_rel.replace("\\", "/").lstrip("./")
    norm_allowed = [a.replace("\\", "/").lstrip("./") for a in allowed_paths]
    for line in p.stdout.splitlines():
        if len(line) < 4:
            continue
        path = line[3:].strip()
        if " -> " in path:
            path = path.split(" -> ", 1)[1].strip()
        path = path.strip('"').replace("\\", "/").lstrip("./")
        if (
            path == norm_verify
            or path.startswith(".op_agent/")
            or path.endswith(".pyc")
            or "/__pycache__/" in f"/{path}"
        ):
            continue
        if not norm_allowed:
            return True
        for prefix in norm_allowed:
            p_clean = prefix.rstrip("/")
            if path == p_clean or path.startswith(p_clean + "/"):
                return True
    return False


class NativeAgentEngine:
    """Self-owned phased Agent Loop compatible with OpAgentLoop's driver interface."""

    def __init__(
        self,
        cfg: AgentConfig,
        provider: LLMProvider | None = None,
        sandbox: SandboxRunner | None = None,
        journal_path: Path | None = None,
    ):
        self.cfg = cfg
        self.lcfg = cfg.agent_loop
        self.provider = provider or build_provider(self.lcfg, cfg.codex)
        self.sandbox = sandbox
        self.ctx_mgr = ContextManager(
            max_context_chars=self.lcfg.max_context_chars,
            keep_recent_turns=self.lcfg.keep_recent_turns,
            fold_only_over_budget=self.lcfg.fold_only_over_budget,
        )
        default_journal = Path(cfg.artifacts_dir) / "events.jsonl"
        self.journal = EventJournal(journal_path or default_journal)

    def _phase_limit(self, phase: str) -> int:
        return {
            PHASE_TRIAGE: self.lcfg.triage_max_turns,
            PHASE_PROBE: self.lcfg.probe_max_turns,
            PHASE_IMPLEMENT: self.lcfg.implement_max_turns,
            PHASE_VERIFY_REPAIR: self.lcfg.verify_max_turns,
        }.get(phase, self.lcfg.max_tool_turns)

    def propose(self, workspace: Path, brief_text: str) -> CodexReply:
        runtime = OperatorToolRuntime(
            workspace=workspace,
            allowed_paths=self.cfg.engine.allowed_paths,
            verify_script_rel=self.cfg.engine.verify_script_rel,
            sandbox=self.sandbox,
            trace_path=self.cfg.profiler.trace_path or None,
            anchor_regex=self.cfg.profiler.anchor_regex or None,
        )
        if self.sandbox is not None and getattr(self.sandbox, "trace_index", None) is not None:
            runtime._trace_idx = self.sandbox.trace_index
        messages: list[dict] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": brief_text},
        ]
        deadline = time.monotonic() + self.cfg.codex.timeout_s
        phase = PHASE_TRIAGE
        phase_turns = 0
        consecutive_ro = 0
        length_recoveries = 0
        force_finish_only = False
        allow_read_next_turn = False
        last_verify_sig = ""
        dup_verify_count = 0
        last_content = ""
        self.journal.emit(
            "loop_start",
            workspace=str(workspace),
            phase=phase,
            max_turns=self.lcfg.max_tool_turns,
            hard_phase_mask=self.lcfg.hard_phase_mask,
        )

        for turn in range(1, self.lcfg.max_tool_turns + 1):
            if time.monotonic() >= deadline:
                self.journal.emit("loop_timeout", phase=phase, turn=turn)
                return CodexReply(
                    returncode=124,
                    last_message=last_content,
                    stderr=f"native_loop timed out after {self.cfg.codex.timeout_s:.0f}s (phase={phase}, turn={turn - 1})",
                )

            compacted, folded, total_chars = self.ctx_mgr.compact(messages)

            if force_finish_only:
                active_tools = tools_for_names({"finish"})
            elif self.lcfg.hard_phase_mask:
                allowed = set(_PHASE_ALLOWED_TOOLS.get(phase, set()))
                if (
                    phase in (PHASE_IMPLEMENT, PHASE_VERIFY_REPAIR)
                    and phase_turns >= self.lcfg.implement_read_turns
                    and not allow_read_next_turn
                    and folded == 0
                ):
                    allowed.discard("read_file")
                active_tools = tools_for_names(allowed)
            else:
                active_tools = TOOL_SCHEMAS
            allow_read_next_turn = False
            active_names = [((t.get("function") or {}).get("name") or "") for t in active_tools]
            active_name_set = set(active_names)

            t0 = time.monotonic()
            try:
                resp = self.provider.complete(compacted, active_tools)
            except Exception as exc:
                self.journal.emit("provider_error", phase=phase, turn=turn, error=str(exc))
                return CodexReply(
                    returncode=1,
                    last_message=last_content,
                    stderr=f"native_loop provider failed on turn {turn} ({phase}): {exc}",
                )
            dt = time.monotonic() - t0

            if resp.content:
                last_content = resp.content
            tool_names = [tc.name for tc in resp.tool_calls]
            ptok = resp.usage.get("prompt_tokens", "?")
            ctok = resp.usage.get("completion_tokens", "?")
            print(
                f"[native_loop {phase} turn {turn}/{self.lcfg.max_tool_turns}] "
                f"{dt:.1f}s tok={ptok}+{ctok} ctx={total_chars} folded={folded} "
                f"mask={len(active_names)} tools={tool_names}",
                flush=True,
            )
            self.journal.emit(
                "llm_turn",
                phase=phase,
                turn=turn,
                dt_s=round(dt, 2),
                usage=resp.usage,
                ctx_chars=total_chars,
                folded=folded,
                allowed_tools=len(active_names),
                finish_reason=resp.finish_reason,
                tools=tool_names,
            )

            if not resp.tool_calls:
                if resp.finish_reason == "length" and length_recoveries < 2:
                    length_recoveries += 1
                    if folded > 0:
                        allow_read_next_turn = True
                    nudge = (
                        "[Loop Controller] Your last output hit max_tokens without calling a tool. "
                        "Stop long reasoning and immediately issue ONE small, focused tool call "
                        "(e.g. a compact edit_file hunk, read_file if context was folded, run_verify, or finish)."
                    )
                    messages.append({"role": "user", "content": nudge})
                    self.journal.emit("length_recovery", phase=phase, turn=turn, attempt=length_recoveries)
                    continue
                parsed = parse_action_card(resp.content)
                self.journal.emit("loop_end_text", phase=phase, turn=turn, card=parsed)
                return CodexReply(returncode=0, last_message=resp.content, card=parsed)
            length_recoveries = 0

            assistant_msg: dict = {
                "role": "assistant",
                "tool_calls": [tc.to_openai_dict() for tc in resp.tool_calls],
            }
            if resp.content:
                assistant_msg["content"] = resp.content
            messages.append(assistant_msg)

            phase_turns += 1
            all_read_only = True
            finished_card: dict | None = None
            nudge: str | None = None

            for tc in resp.tool_calls:
                try:
                    args = json.loads(tc.arguments_raw or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("tool arguments must be a JSON object")
                except (ValueError, TypeError) as exc:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": f"ERROR: malformed JSON arguments for {tc.name}: {exc}",
                        }
                    )
                    all_read_only = False
                    continue

                if self.lcfg.hard_phase_mask and tc.name not in active_name_set:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": (
                                f"ERROR: tool {tc.name!r} is disabled in phase {phase}. "
                                f"Choose ONLY from allowed tools: {sorted(active_name_set)}."
                            ),
                        }
                    )
                    self.journal.emit(
                        "tool_blocked",
                        phase=phase,
                        turn=turn,
                        tool=tc.name,
                        allowed=sorted(active_name_set),
                    )
                    all_read_only = False
                    continue

                res = runtime.execute(tc.name, args)
                if not res.is_read_only:
                    all_read_only = False
                if tc.name == "edit_file" and res.output.startswith("ERROR:"):
                    allow_read_next_turn = True
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": res.output,
                    }
                )
                err_tail = ""
                if res.gate_decision is not None and not res.gate_decision.passed:
                    raw_lines = [ln.strip() for ln in (res.gate_decision.raw_output or "").splitlines() if ln.strip()]
                    if raw_lines:
                        err_tail = raw_lines[-1][:240]
                self.journal.emit(
                    "tool_call",
                    phase=phase,
                    turn=turn,
                    tool=tc.name,
                    args_summary=_summarize_tool_args(tc.name, args),
                    phase_hint=res.phase_hint,
                    out_len=len(res.output),
                    out_preview=res.output[:240],
                    gate_passed=res.gate_decision.passed if res.gate_decision else None,
                    failed_gates=res.gate_decision.failed_gates if res.gate_decision else None,
                    gate_summary=res.gate_decision.summary if res.gate_decision else None,
                    gate_mode=res.gate_decision.details.get("mode") if res.gate_decision else None,
                    gate_err_tail=err_tail or None,
                )
                if res.phase_hint and _PHASE_ORDER.get(res.phase_hint, 0) > _PHASE_ORDER.get(phase, 0):
                    old_phase = phase
                    phase = res.phase_hint
                    phase_turns = 0
                    self.journal.emit("phase_transition", from_phase=old_phase, to_phase=phase, turn=turn, reason="tool")
                if res.gate_decision is not None:
                    if res.gate_decision.passed:
                        dup_verify_count = 0
                        last_verify_sig = ""
                        if _has_engine_diff(
                            workspace,
                            self.cfg.engine.allowed_paths,
                            self.cfg.engine.verify_script_rel,
                        ):
                            force_finish_only = True
                            nudge = (
                                "[Loop Controller] ALL 4 GATES PASSED! Only `finish` is enabled now. "
                                "Call `finish(action='submit', id=..., op=..., hypothesis=..., expected=..., cited_memory_ids=[...])` immediately."
                            )
                        else:
                            allow_read_next_turn = True
                            self.journal.emit(
                                "verify_passed_no_diff",
                                phase=phase,
                                turn=turn,
                                summary=res.gate_decision.summary,
                            )
                            nudge = (
                                "[Loop Controller] `run_verify` reported PASS, but NO file under allowed_paths has been modified yet. "
                                "Do NOT submit a zero-diff candidate: inspect/edit the target file under allowed_paths via `edit_file`/`write_file` "
                                "and re-run `run_verify` to verify your actual change."
                            )
                    elif res.gate_decision.fatal_headroom:
                        if _has_engine_diff(
                            workspace,
                            self.cfg.engine.allowed_paths,
                            self.cfg.engine.verify_script_rel,
                        ):
                            force_finish_only = True
                            nudge = (
                                "[Loop Controller] Only the speedup/reduction gate failed (headroom too small). "
                                "Only `finish` is enabled now. Call `finish(action='abandon', op=..., reason=..., cited_memory_ids=[...])`."
                            )
                        else:
                            allow_read_next_turn = True
                            self.journal.emit(
                                "baseline_verify_ready",
                                phase=phase,
                                turn=turn,
                                summary=res.gate_decision.summary,
                            )
                            nudge = (
                                "[Loop Controller] Baseline `.op_agent/verify.py` ran cleanly, but no file under "
                                "allowed_paths has been modified yet (speedup=1.0x is expected on unmodified code). "
                                "Do NOT abandon yet: apply your optimization under allowed_paths via `edit_file`/`write_file` "
                                "and re-run `run_verify`."
                            )
                    else:
                        sig = f"{res.gate_decision.failed_gates}|{res.gate_decision.summary}|{err_tail[:180]}"
                        if sig == last_verify_sig:
                            dup_verify_count += 1
                        else:
                            last_verify_sig = sig
                            dup_verify_count = 1
                        if dup_verify_count == 3:
                            allow_read_next_turn = True
                            self.journal.emit(
                                "stuck_loop_warn",
                                phase=phase,
                                turn=turn,
                                dup_count=dup_verify_count,
                                failed_gates=res.gate_decision.failed_gates,
                                summary=res.gate_decision.summary,
                            )
                            nudge = (
                                "[Loop Controller] Stuck-loop warning: `run_verify` returned the exact same failure "
                                f"3 times in a row ({res.gate_decision.summary}). `read_file` is unlocked for 1 turn so "
                                "you can inspect exact source lines. Change your root approach now; one more identical "
                                "failure will force `finish(action='abandon', ...)`."
                            )
                        elif dup_verify_count >= 4:
                            force_finish_only = True
                            self.journal.emit(
                                "stuck_loop_break",
                                phase=phase,
                                turn=turn,
                                dup_count=dup_verify_count,
                                failed_gates=res.gate_decision.failed_gates,
                                summary=res.gate_decision.summary,
                            )
                            nudge = (
                                "[Loop Controller] Stuck-loop breaker triggered: `run_verify` failed identically "
                                f"{dup_verify_count} times ({res.gate_decision.summary}). Only `finish` is enabled now. "
                                "Call `finish(action='abandon', op=..., reason=...)` with what blocked verification."
                            )
                if res.finish_card is not None:
                    finished_card = res.finish_card

            if finished_card is not None:
                self.journal.emit("loop_finish", phase=phase, turn=turn, card=finished_card)
                return CodexReply(returncode=0, last_message=last_content, card=finished_card)

            consecutive_ro = (consecutive_ro + 1) if all_read_only else 0

            # Hard phase transitions + tool masking (prevents read/probe spirals)
            if nudge is None:
                if phase == PHASE_TRIAGE and phase_turns >= self._phase_limit(PHASE_TRIAGE):
                    if self.lcfg.hard_phase_mask:
                        phase = PHASE_PROBE
                        phase_turns = 0
                        self.journal.emit("phase_transition", from_phase=PHASE_TRIAGE, to_phase=PHASE_PROBE, turn=turn, reason="budget")
                        nudge = (
                            "[Loop Controller] Hard phase transition -> PROBE. Inspection tools (`list_files`, "
                            "`get_symbols`) are now masked out. Use `query_trace` / `grep_search` / `run_probe` to verify one concrete bottleneck "
                            "(host/sync/graph bubble or device kernel), or edit the target file and `.op_agent/verify.py` directly."
                        )
                    else:
                        nudge = (
                            "[Loop Controller] Phase budget alert (TRIAGE): stop bulk-reading files. "
                            "Use `get_symbols` if needed, then pick ONE concrete operator and either call "
                            "`run_probe` to measure its real baseline latency/bandwidth or edit the target file "
                            "and `.op_agent/verify.py` directly."
                        )
                    consecutive_ro = 0
                elif phase == PHASE_PROBE and phase_turns >= self._phase_limit(PHASE_PROBE):
                    if self.lcfg.hard_phase_mask:
                        phase = PHASE_IMPLEMENT
                        phase_turns = 0
                        self.journal.emit("phase_transition", from_phase=PHASE_PROBE, to_phase=PHASE_IMPLEMENT, turn=turn, reason="budget")
                        nudge = (
                            "[Loop Controller] Hard phase transition -> IMPLEMENT. `run_probe` is now masked out. "
                            "Apply your optimization via `edit_file`/`write_file` and create `.op_agent/verify.py`, "
                            "or call `finish(action='abandon', ...)` if headroom is too small."
                        )
                    else:
                        nudge = (
                            "[Loop Controller] Phase budget alert (PROBE): decide now based on measured numbers. "
                            "Either apply your optimization via `edit_file`/`write_file` (moves to IMPLEMENT) "
                            "or call `finish(action='abandon', ...)` if headroom is too small."
                        )
                elif phase == PHASE_IMPLEMENT and phase_turns >= self._phase_limit(PHASE_IMPLEMENT):
                    if self.lcfg.hard_phase_mask:
                        phase = PHASE_VERIFY_REPAIR
                        phase_turns = 0
                        self.journal.emit("phase_transition", from_phase=PHASE_IMPLEMENT, to_phase=PHASE_VERIFY_REPAIR, turn=turn, reason="budget")
                        nudge = (
                            "[Loop Controller] Hard phase transition -> VERIFY_REPAIR. Finish `.op_agent/verify.py` "
                            "and call `run_verify` now to test all 4 gates on the real device."
                        )
                    else:
                        nudge = (
                            "[Loop Controller] Phase budget alert (IMPLEMENT): finish writing `.op_agent/verify.py` "
                            "and call `run_verify` now to test all 4 gates on the real device."
                        )
            if nudge:
                messages.append({"role": "user", "content": nudge})
                self.journal.emit("phase_nudge", phase=phase, turn=turn, nudge=nudge)

        self.journal.emit("loop_max_turns", phase=phase, turn=self.lcfg.max_tool_turns)
        return CodexReply(
            returncode=0,
            last_message=last_content,
            card=parse_action_card(last_content),
            stderr=f"native_loop reached max_tool_turns={self.lcfg.max_tool_turns}",
        )
