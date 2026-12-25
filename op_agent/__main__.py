"""CLI entry point for rsi-op-agent."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import profiler
from .backends import get_profile
from .config import load_config
from .loop import OpAgentLoop
from .memory import MemoryStore, ingest_rsi_ledger, seed_gb10_qwen4
from .sandbox import SandboxRunner


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="rsi-op-agent",
        description="Autonomous gated inner-loop operator optimization agent wrapping Codex CLI",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run inner agent loop (plugs into rsi-infra-mini --agent-cmd)")
    p_run.add_argument("--config", required=True, help="TOML config path")
    p_run.add_argument("--workspace", default=".", help="Target engine workspace directory")
    p_run.add_argument("--brief", default=os.environ.get("RSI_BRIEF"), help="Optional outer RSI_BRIEF path")
    p_run.add_argument("--context", default=os.environ.get("RSI_CONTEXT"), help="Optional outer RSI_CONTEXT path")
    p_run.add_argument("--card", default=os.environ.get("RSI_CARD"), help="Optional output RSI_CARD path")

    p_prof = sub.add_parser("profile", help="Analyze Chrome/PyTorch trace with multi-stream Roofline attribution")
    p_prof.add_argument("--trace", required=True, help="Path to *.pt.trace.json")
    p_prof.add_argument("--hardware", default="gb10-sm121", help="Hardware profile name")
    p_prof.add_argument("--anchor", default="_lm_head_q4_coarse_kernel", help="Decode-step anchor kernel regex (empty for full trace)")
    p_prof.add_argument("--bytes-json", help="Optional JSON file mapping category -> MB/token")
    p_prof.add_argument("--out", help="Write markdown summary to this path")
    p_prof.add_argument("--json-out", help="Write structured JSON report to this path")

    p_ver = sub.add_parser("verify", help="Run 4-gate sandbox verifier standalone on workspace")
    p_ver.add_argument("--config", required=True, help="TOML config path")
    p_ver.add_argument("--workspace", default=".", help="Target engine workspace directory")

    p_mem = sub.add_parser("memory", help="Inspect, seed, or ingest provenance memory")
    mem_sub = p_mem.add_subparsers(dest="mem_cmd", required=True)
    m_list = mem_sub.add_parser("list", help="Render scoped memory as markdown")
    m_list.add_argument("--root", default=".op_agent_memory")
    m_list.add_argument("--soc", default="gb10-sm121")
    m_list.add_argument("--engine", default="vllm")
    m_list.add_argument("--model", default="Qwen4-35B-A3B-FP8")

    m_seed = mem_sub.add_parser("init-gb10", help="Seed verified GB10 / Qwen4 facts, failures, and recipes")
    m_seed.add_argument("--root", default=".op_agent_memory")

    m_ing = mem_sub.add_parser("ingest", help="Ingest rsi-infra-mini ledger.jsonl into memory")
    m_ing.add_argument("--root", default=".op_agent_memory")
    m_ing.add_argument("--ledger", required=True)
    m_ing.add_argument("--soc", default="gb10-sm121")
    m_ing.add_argument("--engine", default="vllm")
    m_ing.add_argument("--model", default="Qwen4-35B-A3B-FP8")

    args = ap.parse_args(argv)

    if args.cmd == "run":
        cfg = load_config(args.config)
        res = OpAgentLoop(cfg).run(
            workspace=args.workspace,
            rsi_brief_path=args.brief,
            rsi_context_path=args.context,
            rsi_card_path=args.card,
        )
        print(f"rsi-op-agent: status={res.status} steps={len(res.trajectory)} card={res.card}", flush=True)
        return 0

    if args.cmd == "profile":
        hw = get_profile(args.hardware)
        op_bytes = json.loads(Path(args.bytes_json).read_text(encoding="utf-8")) if args.bytes_json else None
        rep = profiler.analyze_trace_file(
            args.trace, hw=hw, anchor_regex=args.anchor or None, op_bytes_mb=op_bytes
        )
        md = profiler.render_roofline_markdown(rep)
        if args.out:
            Path(args.out).write_text(md, encoding="utf-8")
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        print(md)
        return 0

    if args.cmd == "verify":
        cfg = load_config(args.config)
        dec = SandboxRunner(cfg.sandbox, cfg.gates, cfg.hw).run(
            Path(args.workspace).resolve(), cfg.engine.verify_script_rel
        )
        print(json.dumps(dec.to_dict(), ensure_ascii=False, indent=2))
        if not dec.passed and dec.raw_output:
            print(dec.raw_output, file=sys.stderr)
        return 0 if dec.passed else 1

    if args.cmd == "memory":
        store = MemoryStore(args.root)
        if args.mem_cmd == "init-gb10":
            c = seed_gb10_qwen4(store)
            print(f"seeded gb10-qwen4 memory at {args.root}: {c}")
            return 0
        if args.mem_cmd == "ingest":
            scope = {"soc": args.soc, "engine": args.engine, "model": args.model, "op": ""}
            c = ingest_rsi_ledger(store, args.ledger, scope)
            print(f"ingested {args.ledger}: {c}")
            return 0
        scope = {"soc": args.soc, "engine": args.engine, "model": args.model, "op": ""}
        print(store.render_markdown(scope))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
