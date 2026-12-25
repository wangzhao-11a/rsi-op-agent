"""Phased autonomous Agent Loop engine (TRIAGE -> PROBE -> IMPLEMENT -> VERIFY_REPAIR)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from ..codex import CodexReply, parse_action_card
from ..config import AgentConfig
from ..sandbox import SandboxRunner
from .context import ContextManager
from .journal import EventJournal
from .provider import LLMProvider, build_provider
from .tools import TOOL_SCHEMAS, OperatorToolRuntime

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

_SYSTEM_PROMPT = """You are an autonomous operator optimization agent running inside a phased state machine:
  1. TRIAGE: Inspect file structure concisely using `list_files`, `grep_search`, and `get_symbols` (AST outlines). Do NOT bulk-read entire files blindly! Pick ONE concrete operator hotspot with measurable headroom.
  2. PROBE: Run a short `run_probe` microbench on the real GPU/NPU sandbox (with `op_agent_harness`) to measure baseline latency/effective bandwidth before editing. If already saturated, call `finish(action='abandon', ...)`.
  3. IMPLEMENT: Make minimal, surgical edits ONLY inside allowed engine paths (`edit_file`/`write_file`), and write `.op_agent/verify.py` using `op_agent_harness`.
  4. VERIFY_REPAIR: Call `run_verify` directly to test all 4 mandatory gates (accuracy, graph, jit, cold-L2 speedup + multi-M no-regression). Fix failures immediately based on the returned diagnostics. When ALL 4 GATES PASS, call `finish(action='submit', ...)`. If only speedup fails (headroom too small), call `finish(action='abandon', ...)`.

Keep every step focused, fast, and grounded in real measured numbers."""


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
        )
        messages: list[dict] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": brief_text},
        ]
        deadline = time.monotonic() + self.cfg.codex.timeout_s
        phase = PHASE_TRIAGE
        phase_turns = 0
        consecutive_ro = 0
        last_content = ""
        self.journal.emit("loop_start", workspace=str(workspace), phase=phase, max_turns=self.lcfg.max_tool_turns)

        for turn in range(1, self.lcfg.max_tool_turns + 1):
            if time.monotonic() >= deadline:
                self.journal.emit("loop_timeout", phase=phase, turn=turn)
                return CodexReply(
                    returncode=124,
                    last_message=last_content,
                    stderr=f"native_loop timed out after {self.cfg.codex.timeout_s:.0f}s (phase={phase}, turn={turn - 1})",
                )

            compacted, folded, total_chars = self.ctx_mgr.compact(messages)
            t0 = time.monotonic()
            try:
                resp = self.provider.complete(compacted, TOOL_SCHEMAS)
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
                f"{dt:.1f}s tok={ptok}+{ctok} ctx={total_chars} folded={folded} tools={tool_names}",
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
                tools=tool_names,
            )

            if not resp.tool_calls:
                parsed = parse_action_card(resp.content)
                self.journal.emit("loop_end_text", phase=phase, turn=turn, card=parsed)
                return CodexReply(returncode=0, last_message=resp.content, card=parsed)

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

                res = runtime.execute(tc.name, args)
                if not res.is_read_only:
                    all_read_only = False
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": res.output,
                    }
                )
                self.journal.emit(
                    "tool_call",
                    phase=phase,
                    turn=turn,
                    tool=tc.name,
                    phase_hint=res.phase_hint,
                    out_len=len(res.output),
                    gate_passed=res.gate_decision.passed if res.gate_decision else None,
                )
                if res.phase_hint and _PHASE_ORDER.get(res.phase_hint, 0) > _PHASE_ORDER.get(phase, 0):
                    phase = res.phase_hint
                    phase_turns = 0
                if res.gate_decision is not None:
                    if res.gate_decision.passed:
                        nudge = (
                            "[Loop Controller] ALL 4 GATES PASSED! Call `finish(action='submit', id=..., op=..., "
                            "hypothesis=..., expected=...)` immediately without making further edits."
                        )
                    elif res.gate_decision.fatal_headroom:
                        nudge = (
                            "[Loop Controller] Only the cold-L2 speedup gate failed (headroom too small). "
                            "Call `finish(action='abandon', op=..., reason=...)` now so the outer loop records "
                            "this finding and moves on."
                        )
                if res.finish_card is not None:
                    finished_card = res.finish_card

            if finished_card is not None:
                self.journal.emit("loop_finish", phase=phase, turn=turn, card=finished_card)
                return CodexReply(returncode=0, last_message=last_content, card=finished_card)

            consecutive_ro = (consecutive_ro + 1) if all_read_only else 0

            # Guardrail nudges preventing infinite read spirals and enforcing phase progression
            if nudge is None:
                if phase == PHASE_TRIAGE and (consecutive_ro >= 3 or phase_turns >= self._phase_limit(PHASE_TRIAGE)):
                    nudge = (
                        "[Loop Controller] Phase budget alert (TRIAGE): stop bulk-reading files. "
                        "Use `get_symbols` if needed, then pick ONE concrete operator and either call "
                        "`run_probe` to measure its real baseline latency/bandwidth or edit the target file "
                        "and `.op_agent/verify.py` directly."
                    )
                    consecutive_ro = 0
                elif phase == PHASE_PROBE and phase_turns >= self._phase_limit(PHASE_PROBE):
                    nudge = (
                        "[Loop Controller] Phase budget alert (PROBE): decide now based on measured numbers. "
                        "Either apply your optimization via `edit_file`/`write_file` (moves to IMPLEMENT) "
                        "or call `finish(action='abandon', ...)` if headroom is too small."
                    )
                elif phase == PHASE_IMPLEMENT and phase_turns >= self._phase_limit(PHASE_IMPLEMENT):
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
