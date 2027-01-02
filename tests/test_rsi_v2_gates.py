"""Tests for RSI v2 gates: step-impact floor, trace-backed Amdahl bound, ABBA noise gate, and 3-state memory."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from op_agent.backends import get_profile
from op_agent.config import (
    AgentConfig,
    CodexConfig,
    EngineConfig,
    GateThresholds,
    HardwareConfig,
    MemoryConfig,
    ProfilerConfig,
    SandboxConfig,
)
from op_agent.loop import OpAgentLoop
from op_agent.memory import MemoryStore, ingest_rsi_ledger
from op_agent.profiler import TraceQueryIndex
from op_agent.sandbox import SandboxRunner, evaluate_gates
from op_agent.verify_templates import REPORT_PREFIX


def _make_sample_trace(path: Path) -> Path:
    """Create a 100ms trace where `uses_turboquant_groups` is 1.5% and `build_attn_metadata` is 35%."""
    events = [
        # Two device kernels defining 100ms wall span [0, 100_000us]
        {"ph": "X", "pid": 1, "tid": 3, "cat": "kernel", "name": "k_start", "ts": 0, "dur": 1000},
        {"ph": "X", "pid": 1, "tid": 3, "cat": "kernel", "name": "k_end", "ts": 99000, "dur": 1000},
        # Mosquito-meat helper: 1.5ms total (1.5% of 100ms wall)
        {"ph": "X", "pid": 10, "tid": 10, "cat": "python_function", "name": "cache.py(36): uses_turboquant_groups", "ts": 2000, "dur": 1500},
        # Dominant host frame: 35ms total (35% of 100ms wall), plus a nested call to verify union merging (no >100% double-count)
        {"ph": "X", "pid": 10, "tid": 10, "cat": "python_function", "name": "attn_utils.py(329): build_attn_metadata", "ts": 10000, "dur": 35000},
        {"ph": "X", "pid": 10, "tid": 10, "cat": "python_function", "name": "attn_utils.py(329): build_attn_metadata", "ts": 15000, "dur": 10000},
    ]
    path.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
    return path


def test_enforce_step_impact_rejects_high_speedup_mosquito_meat():
    hw = get_profile("ascend-910b")
    th = GateThresholds(
        enforce_step_impact=True,
        allow_structural_only=False,
        min_speedup_ratio=1.05,
        min_tok_delta_ms=0.8,
        min_step_gain_pct=5.0,
        require_cold_l2=False,
    )
    # 271x speedup on a 0.041ms toy helper must be REJECTED (closes OR loophole)
    rep = {
        "mode": "framework",
        "primary_m": 1,
        "jit_warnings": 0,
        "sync_count": 0,
        "baseline_sync_count": 1,
        "cases": [
            {
                "m": 1,
                "exact_match": True,
                "graph_ok": True,
                "first_ms": 0.001,
                "steady_ms": 0.00015,
                "baseline_ms": 0.041,
            }
        ],
    }
    dec = evaluate_gates(rep, th, hw, step_budget={"effective_min_delta_ms": 0.91, "required_gain_pct": 5.0})
    assert not dec.passed
    assert "speedup" in dec.failed_gates
    assert dec.fatal_headroom is True


def test_trace_amdahl_gate_blocks_low_wall_share_and_accepts_dominant_hotspot(tmp_path: Path):
    tp = _make_sample_trace(tmp_path / "trace.json")
    hw = get_profile("ascend-910b")
    idx = TraceQueryIndex(tp, hw=hw)

    # Check interval merging: nested build_attn_metadata must merge to 35ms (35%), not 45ms
    b_big = idx.estimate_amdahl_bound("build_attn_metadata", measured_speedup=1.30)
    assert b_big["target_union_ms"] == 35.0
    assert b_big["target_share_pct"] == 35.0
    assert b_big["amdahl_max_gain_pct"] > 8.0

    # Mosquito target: 1.5% share even at 271x speedup => Amdahl max 1.49% < 5.0%
    b_tiny = idx.estimate_amdahl_bound("uses_turboquant_groups", measured_speedup=271.0)
    assert b_tiny["target_share_pct"] == 1.5
    assert b_tiny["amdahl_max_gain_pct"] < 1.51

    th = GateThresholds(
        enforce_step_impact=True,
        allow_structural_only=False,
        min_tok_delta_ms=0.8,
        min_step_gain_pct=5.0,
        require_trace_amdahl=True,
        require_cold_l2=False,
    )
    # Even if agent inflates calls_per_tok to fake tok_delta_ms=2.0, trace Amdahl catches it!
    fake_rep = {
        "mode": "framework",
        "target_symbol": "uses_turboquant_groups",
        "primary_m": 1,
        "calls_per_tok": 50.0,
        "jit_warnings": 0,
        "cases": [{"m": 1, "exact_match": True, "graph_ok": True, "first_ms": 0.01, "steady_ms": 0.001, "baseline_ms": 0.05}],
    }
    dec_fail = evaluate_gates(fake_rep, th, hw, step_budget={"effective_min_delta_ms": 0.9, "required_gain_pct": 5.0}, trace_index=idx)
    assert not dec_fail.passed
    assert "amdahl_headroom" in dec_fail.failed_gates
    assert dec_fail.fatal_headroom is True

    # Real dominant target with 1.30x speedup and 3.5ms delta passes cleanly
    real_rep = {
        "mode": "framework",
        "target_symbol": "build_attn_metadata",
        "primary_m": 1,
        "calls_per_tok": 1.0,
        "jit_warnings": 0,
        "cases": [{"m": 1, "exact_match": True, "graph_ok": True, "first_ms": 12.0, "steady_ms": 11.5, "baseline_ms": 15.0}],
    }
    dec_ok = evaluate_gates(real_rep, th, hw, step_budget={"effective_min_delta_ms": 0.9, "required_gain_pct": 5.0}, trace_index=idx)
    assert dec_ok.passed, dec_ok.summary


def test_abba_noise_before_performance_gate():
    hw = get_profile("ascend-910b")
    th = GateThresholds(
        enforce_step_impact=True,
        require_abba_stats=True,
        max_baseline_cv_pct=8.0,
        min_tok_delta_ms=0.8,
        require_cold_l2=False,
    )
    base_rep = {
        "mode": "framework",
        "primary_m": 1,
        "jit_warnings": 0,
        "cases": [{"m": 1, "exact_match": True, "graph_ok": True, "first_ms": 12.0, "steady_ms": 11.0, "baseline_ms": 15.0}],
    }
    # Missing abba rejected when require_abba_stats=True
    assert "abba_stats" in evaluate_gates(base_rep, th, hw).failed_gates

    # Noisy baseline or CI crossing 1.0 rejected
    noisy = {**base_rep, "abba": {"baseline_cv_pct": 14.2, "ci_lo": 0.98, "ci_hi": 1.40, "win_rate": 0.50}}
    dec_noisy = evaluate_gates(noisy, th, hw)
    assert not dec_noisy.passed
    assert "abba_stats" in dec_noisy.failed_gates
    assert dec_noisy.fatal_headroom is False  # noisy is NOT fatal headroom

    # Clean ABBA stats pass
    clean = {**base_rep, "abba": {"baseline_cv_pct": 1.5, "ci_lo": 1.25, "ci_hi": 1.42, "win_rate": 0.94}}
    assert evaluate_gates(clean, th, hw).passed


def test_infer_rsi_three_state_memory_distillation_and_replay_promotion(tmp_path: Path):
    mem = MemoryStore(tmp_path / "mem")
    scope = {"soc": "ascend-910b", "engine": "vllm-ascend", "model": "Qwen4-35B-A3B-w4a8", "op": ""}
    fct = mem.add("fact", scope, "host bound 65% idle")
    assert fct is not None

    # 1. Inner submission must NOT count as a 'win'
    mem.record_attribution([fct["id"]], "submitted", op="cand-x")
    st = mem.attribution_stats()[fct["id"]]
    assert st["wins"] == 0 and st["submitted"] == 1

    # 2. Outer INCONCLUSIVE (insufficient, -0.8%) writes NO recipe, records inconclusive, and writes [below_bar] negative card
    ledger1 = tmp_path / "run1" / "ledger.jsonl"
    ledger1.parent.mkdir()
    ledger1.write_text(
        json.dumps({
            "n": 1, "id": "tiny-memo", "commit": "aaa111", "verdict": "insufficient",
            "stage": "主负载", "reason": "端到端 -0.8%，未过容差",
            "changed": ["vllm_ascend/cache.py"], "primary": {"e2e": {"ratio": 0.992}},
            "cited_memory_ids": [fct["id"]],
        }) + "\n",
        encoding="utf-8",
    )
    c1 = ingest_rsi_ledger(mem, ledger1, scope)
    assert c1["recipes"] == 0
    assert c1["failures"] == 1  # [below_bar] negative card
    assert mem.attribution_stats()[fct["id"]]["wins"] == 0
    assert mem.attribution_stats()[fct["id"]]["inconclusives"] == 1
    assert "[below_bar]" in mem.load_kind("failure")[0]["summary"]

    # 3. First outer PASS creates recipe with confidence='candidate' and records win
    ledger2 = tmp_path / "run2" / "ledger.jsonl"
    ledger2.parent.mkdir()
    ledger2.write_text(
        json.dumps({
            "n": 1, "id": "attn-meta-pool", "commit": "bbb222", "verdict": "improve",
            "stage": "主负载", "reason": "端到端 -8.5%", "action_type": "framework_patch",
            "changed": ["vllm_ascend/worker/v2/attn_utils.py"], "primary": {"e2e": {"ratio": 0.915}},
            "cited_memory_ids": [fct["id"]],
        }) + "\n",
        encoding="utf-8",
    )
    c2 = ingest_rsi_ledger(mem, ledger2, scope)
    assert c2["recipes"] == 1
    recipes = mem.load_kind("recipe")
    assert len(recipes) == 1 and recipes[0]["confidence"] == "candidate"
    assert mem.attribution_stats()[fct["id"]]["wins"] == 1

    # 4. Second independent outer PASS promotes same recipe from 'candidate' -> 'verified'
    ledger3 = tmp_path / "run3" / "ledger.jsonl"
    ledger3.parent.mkdir()
    ledger3.write_text(
        json.dumps({
            "n": 1, "id": "attn-meta-pool", "commit": "ccc333", "verdict": "improve",
            "stage": "主负载", "reason": "独立复测端到端 -8.2%", "action_type": "framework_patch",
            "changed": ["vllm_ascend/worker/v2/attn_utils.py"], "primary": {"e2e": {"ratio": 0.918}},
        }) + "\n",
        encoding="utf-8",
    )
    ingest_rsi_ledger(mem, ledger3, scope)
    recipes_after = mem.load_kind("recipe")
    assert len(recipes_after) == 1
    assert recipes_after[0]["confidence"] == "verified"
    md = mem.render_markdown(scope)
    assert "[verified]" in md and "invalidators:" in md


def test_dynamic_step_budget_and_external_gate(tmp_path: Path):
    run_dir = tmp_path / "outer_run"
    run_dir.mkdir()
    (run_dir / "state.json").write_text(
        json.dumps({"noise": {"W0": {"rms": {"e2e": 0.0165}}}}),
        encoding="utf-8",
    )
    ctx = {
        "run_dir": str(run_dir),
        "best_metrics_seconds": {"W0": {"ttft": 0.36, "tpot": 0.01813, "e2e": 2.667}},
    }
    cfg = AgentConfig(
        hardware=HardwareConfig(profile="ascend-910b"),
        engine=EngineConfig(name="vllm-ascend", model="Q4", allowed_paths=["vllm_ascend/"]),
        codex=CodexConfig(mode="replay"),
        gates=GateThresholds(min_tok_delta_ms=0.5, min_step_gain_pct=5.0, outer_tol_multiplier=2.0),
        sandbox=SandboxConfig(mode="mock", lock_file=str(tmp_path / "lock"), external_gate_cmd=f'"{sys.executable}" -c "import sys; sys.exit(1)"'),
        memory=MemoryConfig(root=str(tmp_path / "mem")),
        artifacts_dir=str(tmp_path / "runs"),
    )
    loop = OpAgentLoop(cfg)
    sb = loop._extract_step_budget(ctx)
    assert sb is not None
    assert sb["base_tpot_ms"] == 18.13
    assert sb["outer_tol_pct"] == 2.48
    assert sb["required_gain_pct"] == 5.0
    assert sb["effective_min_delta_ms"] >= 0.90

    # External gate failure rejects even when inner mock verify passes
    ws = tmp_path / "ws"
    (ws / ".op_agent").mkdir(parents=True)
    (ws / ".op_agent" / "verify.py").write_text("# dummy\n", encoding="utf-8")
    pass_rep = {
        "mode": "framework",
        "primary_m": 1,
        "jit_warnings": 0,
        "cases": [{"m": 1, "exact_match": True, "graph_ok": True, "first_ms": 10.0, "steady_ms": 10.0, "baseline_ms": 15.0}],
    }
    runner = SandboxRunner(
        cfg.sandbox,
        GateThresholds(require_cold_l2=False),
        cfg.hw,
        mock_fn=lambda _w: (0, REPORT_PREFIX + json.dumps(pass_rep)),
    )
    dec = runner.run(ws, ".op_agent/verify.py")
    assert not dec.passed
    assert dec.failed_gates == ["external_gate"]


def test_read_file_stays_enabled_when_context_folded_and_timeout_persists_memory(tmp_path: Path):
    from op_agent.agent_loop.engine import NativeAgentEngine
    from op_agent.agent_loop.provider import LLMResponse, ToolCall
    from op_agent.codex import CodexReply
    from op_agent.config import AgentLoopConfig

    ws = tmp_path / "repo"
    (ws / "vllm_ascend").mkdir(parents=True)
    big_file = "\n".join(f"LINE_{i} = {i}" for i in range(120)) + "\n"
    (ws / "vllm_ascend" / "mod.py").write_text(big_file, encoding="utf-8")
    subprocess.run(["git", "init"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=ws, check=True)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=ws, check=True, capture_output=True)

    seen_sets: list[set[str]] = []

    class FoldProv:
        def __init__(self):
            self.calls = [
                LLMResponse(tool_calls=[ToolCall("1", "read_file", json.dumps({"path": "vllm_ascend/mod.py", "start_line": 1, "end_line": 120}))]),
                LLMResponse(tool_calls=[ToolCall("2", "read_file", json.dumps({"path": "vllm_ascend/mod.py", "start_line": 1, "end_line": 120}))]),
                LLMResponse(tool_calls=[ToolCall("3", "read_file", json.dumps({"path": "vllm_ascend/mod.py", "start_line": 1, "end_line": 120}))]),
                LLMResponse(tool_calls=[ToolCall("4", "finish", json.dumps({"action": "abandon", "op": "mod", "reason": "ok"}))]),
            ]
            self.i = 0

        def complete(self, messages, tools):
            seen_sets.append({t["function"]["name"] for t in tools})
            r = self.calls[self.i]
            self.i += 1
            return r

    cfg = AgentConfig(
        hardware=HardwareConfig(profile="ascend-910b"),
        engine=EngineConfig(name="vllm-ascend", model="Q4", allowed_paths=["vllm_ascend/"]),
        codex=CodexConfig(mode="native_loop", max_hypotheses=1, max_inner_iters=1),
        agent_loop=AgentLoopConfig(
            api_base="http://fake", model="m",
            triage_max_turns=1, probe_max_turns=1, implement_max_turns=4, verify_max_turns=4,
            implement_read_turns=0, max_context_chars=2500, keep_recent_turns=1, hard_phase_mask=True,
        ),
        sandbox=SandboxConfig(mode="mock", lock_file=str(tmp_path / "lock")),
        memory=MemoryConfig(root=str(tmp_path / "mem")),
        artifacts_dir=str(tmp_path / "runs"),
    )
    eng = NativeAgentEngine(cfg, provider=FoldProv(), sandbox=SandboxRunner(cfg.sandbox, cfg.gates, cfg.hw, mock_fn=lambda _w: (0, "")))
    eng.propose(ws, "Go")
    # Turn 3 is in IMPLEMENT with implement_read_turns=0, yet context was folded (>0), so read_file MUST stay available!
    assert "read_file" in seen_sets[2]

    # Timeout (rc=124) in OpAgentLoop must persist a failure note into memory
    class TimeoutDriver:
        def propose(self, workspace, prompt):
            (workspace / "vllm_ascend" / "mod.py").write_text("EDITED = 1\n", encoding="utf-8")
            return CodexReply(returncode=124, last_message="", stderr="native_loop timed out after 1200s")

    mem_dir = tmp_path / "mem_timeout"
    cfg2 = cfg.model_copy(update={"memory": MemoryConfig(root=str(mem_dir))})
    loop = OpAgentLoop(cfg2, driver=TimeoutDriver())
    res = loop.run(ws)
    assert res.status == "exhausted"
    fails = MemoryStore(mem_dir).load_kind("failure")
    assert len(fails) == 1
    assert "rc=124" in fails[0]["summary"] and "vllm_ascend/mod.py" in fails[0]["summary"]


def test_agent_abandon_does_not_poison_verified_facts_and_brief_guides_diffuse_host(tmp_path: Path):
    from op_agent.brief import render_inner_brief
    from op_agent.codex import CodexReply

    ws = tmp_path / "repo"
    (ws / "vllm_ascend").mkdir(parents=True)
    (ws / "vllm_ascend" / "mod.py").write_text("X = 1\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=ws, check=True)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=ws, check=True, capture_output=True)

    class AbandonDriver:
        def __init__(self):
            self.n = 0

        def propose(self, workspace, prompt):
            self.n += 1
            return CodexReply(
                returncode=0,
                last_message="",
                card={"action": "abandon", "op": "hot_fn", "reason": f"speculation #{self.n}"},
            )

    mem_dir = tmp_path / "mem_abandon"
    cfg = AgentConfig(
        hardware=HardwareConfig(profile="ascend-910b"),
        engine=EngineConfig(name="vllm-ascend", model="Q4", allowed_paths=["vllm_ascend/"]),
        codex=CodexConfig(mode="replay", max_hypotheses=1, max_inner_iters=1),
        sandbox=SandboxConfig(mode="mock", lock_file=str(tmp_path / "lock")),
        memory=MemoryConfig(root=str(mem_dir)),
        artifacts_dir=str(tmp_path / "runs"),
    )
    drv = AbandonDriver()
    loop = OpAgentLoop(cfg, driver=drv)
    assert loop.run(ws).status == "no_change"
    assert loop.run(ws).status == "no_change"

    store = MemoryStore(mem_dir)
    raw_facts = store.load_kind("fact")
    # Deduplicated to 1 audit entry and marked unverified so it never poisons future prompts
    assert len(raw_facts) == 1
    assert raw_facts[0]["status"] == "unverified"
    md = store.render_markdown(cfg.scope())
    assert "speculation" not in md
    assert "暂无历史记忆" in md

    brief_txt = render_inner_brief(
        cfg, cfg.hw, "", "", md, hypothesis_idx=1, inner_iter=1,
        step_budget={"base_tpot_ms": 18.13, "outer_tol_pct": 2.47, "required_gain_pct": 3.71, "effective_min_delta_ms": 0.672},
    )
    assert "弥散型主机瓶颈" in brief_txt
    assert "上游只读包" in brief_txt


def test_amdahl_matches_literal_parentheses_and_zero_match_is_not_fatal_headroom(tmp_path: Path):
    trace_path = tmp_path / "trace_parens.json"
    trace_path.write_text(
        json.dumps({
            "traceEvents": [
                {"name": "pkg/mod.py(156): prepare_attn", "cat": "python_function", "ph": "X", "ts": 0, "dur": 40000, "pid": "1", "tid": "10"},
                {"name": "MatMulKernel", "cat": "kernel", "ph": "X", "ts": 0, "dur": 100000, "pid": "1", "tid": "3", "args": {"Task Type": "AI_CORE"}},
            ]
        }),
        encoding="utf-8",
    )
    idx = TraceQueryIndex(trace_path)
    # 1. Exact literal trace name containing regex metacharacters "(156)" MUST match
    hit = idx.estimate_amdahl_bound("pkg/mod.py(156): prepare_attn", measured_speedup=2.0)
    assert hit["matched_count"] == 1
    assert hit["target_share_pct"] == 40.0
    assert hit["amdahl_max_gain_pct"] == 20.0

    # 2. Shifted line number "(162)" after editing file MUST still match via relaxed fallback
    shifted = idx.estimate_amdahl_bound("pkg/mod.py(162): prepare_attn", measured_speedup=2.0)
    assert shifted["matched_count"] == 1
    assert shifted["target_share_pct"] == 40.0

    # 3. Genuine symbol typo (matched_count == 0) must fail amdahl_headroom WITHOUT setting fatal_headroom=True
    hw = get_profile("ascend-910b")
    th = GateThresholds(
        require_cold_l2=False,
        enforce_step_impact=True,
        min_tok_delta_ms=0.5,
        min_step_gain_pct=3.5,
        require_trace_amdahl=True,
        require_abba_stats=True,
    )
    rep = {
        "mode": "framework",
        "target_symbol": "nonexistent_typo_symbol",
        "primary_m": 1,
        "jit_warnings": 0,
        "abba": {
            "repeats": 12, "baseline_ms": 3.0, "steady_ms": 0.25, "delta_ms": 2.75,
            "geomean_speedup": 12.0, "ci_lo": 11.5, "ci_hi": 12.5, "win_rate": 1.0, "baseline_cv_pct": 1.1,
        },
        "cases": [{"m": 1, "exact_match": True, "graph_ok": True, "first_ms": 0.3, "steady_ms": 0.25, "baseline_ms": 3.0}],
    }
    dec = evaluate_gates(rep, th, hw, trace_index=idx)
    assert not dec.passed
    assert dec.failed_gates == ["amdahl_headroom"]
    assert dec.fatal_headroom is False


def test_anti_parent_spoofing_container_cap_and_trace_scale_cap(tmp_path: Path):
    # Trace: 10 steps, wall=1000ms.
    # parent_container: 10 calls x 40ms = 400ms (40% wall)
    # big_child:        10 calls x 12ms = 120ms (12% wall)
    # tiny_leaf:        10 calls x 1.5ms = 15ms (1.5% wall)
    events = [{"name": "MatMulKernel", "cat": "kernel", "ph": "X", "ts": 0, "dur": 1000000, "pid": "1", "tid": "3", "args": {"Task Type": "AI_CORE"}}]
    for i in range(10):
        t0 = i * 100000
        events.append({"name": "pkg/mod.py(10): parent_container", "cat": "python_function", "ph": "X", "ts": t0, "dur": 40000, "pid": "1", "tid": "10"})
        events.append({"name": "pkg/mod.py(50): big_child", "cat": "python_function", "ph": "X", "ts": t0 + 1000, "dur": 12000, "pid": "1", "tid": "10"})
        events.append({"name": "pkg/mod.py(90): tiny_leaf", "cat": "python_function", "ph": "X", "ts": t0 + 20000, "dur": 1500, "pid": "1", "tid": "10"})
    trace_path = tmp_path / "trace_spoof.json"
    trace_path.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
    idx = TraceQueryIndex(trace_path)
    hw = get_profile("ascend-910b")
    th = GateThresholds(
        require_cold_l2=False,
        enforce_step_impact=True,
        min_tok_delta_ms=0.60,
        min_step_gain_pct=3.5,
        require_trace_amdahl=True,
        require_abba_stats=True,
    )

    # Case 1: Spoofing parent_container while verify.py only calls tiny_leaf (AST check catches string-only reference!)
    spoof_verify_src = (
        "def run():\n"
        "    out = tiny_leaf()\n"
        "    report = {'target_symbol': 'pkg/mod.py(10): parent_container'}\n"
    )
    spoof_rep = {
        "mode": "framework",
        "target_symbol": "pkg/mod.py(10): parent_container",
        "primary_m": 1,
        "jit_warnings": 0,
        "abba": {
            "repeats": 16, "baseline_ms": 6.0, "steady_ms": 0.1, "delta_ms": 5.9,
            "geomean_speedup": 60.0, "ci_lo": 58.0, "ci_hi": 62.0, "win_rate": 1.0, "baseline_cv_pct": 1.0,
        },
        "cases": [{"m": 1, "exact_match": True, "graph_ok": True, "first_ms": 0.2, "steady_ms": 0.1, "baseline_ms": 6.0}],
    }
    dec1 = evaluate_gates(spoof_rep, th, hw, trace_index=idx, verify_source=spoof_verify_src)
    assert not dec1.passed
    assert "amdahl_headroom" in dec1.failed_gates
    assert dec1.fatal_headroom is False  # repairable so agent sets tight symbol

    # Case 2: Honest tiny_leaf with container-capped Amdahl (even if verify.py mentions parent_container!)
    # Honest 1-call tiny_leaf: 1.5ms -> 0.05ms (delta=1.45ms). On 40ms parent_container -> eff_speedup = 40 / 38.55 = 1.038x -> Amdahl = 1.45% < 3.5%!
    honest_tiny_rep = {
        "mode": "framework",
        "target_symbol": "pkg/mod.py(10): parent_container",
        "primary_m": 1,
        "jit_warnings": 0,
        "abba": {
            "repeats": 16, "baseline_ms": 1.5, "steady_ms": 0.05, "delta_ms": 1.45,
            "geomean_speedup": 30.0, "ci_lo": 28.0, "ci_hi": 32.0, "win_rate": 1.0, "baseline_cv_pct": 1.0,
        },
        "cases": [{"m": 1, "exact_match": True, "graph_ok": True, "first_ms": 0.1, "steady_ms": 0.05, "baseline_ms": 1.5}],
    }
    dec2 = evaluate_gates(honest_tiny_rep, th, hw, trace_index=idx, verify_source="parent_container()\n")
    assert not dec2.passed
    assert dec2.failed_gates == ["amdahl_headroom"]
    assert dec2.fatal_headroom is True
    assert dec2.details["amdahl"]["container_capped"] is True
    assert dec2.details["amdahl"]["amdahl_max_gain_pct"] < 2.0

    # Case 3: Loop-inflated tiny_leaf with tight target_symbol='tiny_leaf' -> trace-scale caps tok_delta AND Amdahl blocks (1.5% < 3.5%)
    inflated_tiny_rep = {
        **spoof_rep,
        "target_symbol": "pkg/mod.py(90): tiny_leaf",
    }
    dec3 = evaluate_gates(inflated_tiny_rep, th, hw, trace_index=idx, verify_source="tiny_leaf()\n")
    assert not dec3.passed
    assert "amdahl_headroom" in dec3.failed_gates
    assert dec3.details["tok_delta_ms"] <= 1.5

    # Case 4: Legitimate big_child optimization (8.0ms -> 0.5ms, delta=7.5ms) passes cleanly!
    legit_rep = {
        "mode": "framework",
        "target_symbol": "pkg/mod.py(50): big_child",
        "primary_m": 1,
        "jit_warnings": 0,
        "abba": {
            "repeats": 16, "baseline_ms": 8.0, "steady_ms": 0.5, "delta_ms": 7.5,
            "geomean_speedup": 16.0, "ci_lo": 15.0, "ci_hi": 17.0, "win_rate": 1.0, "baseline_cv_pct": 1.0,
        },
        "cases": [{"m": 1, "exact_match": True, "graph_ok": True, "first_ms": 0.6, "steady_ms": 0.5, "baseline_ms": 8.0}],
    }
    dec4 = evaluate_gates(legit_rep, th, hw, trace_index=idx, verify_source="big_child()\n")
    assert dec4.passed
    # 8.0ms >= 0.35 * 12.0ms -> not container-capped (accounts for profiler overhead), Amdahl ~11.25% >= 3.5%
    assert dec4.details["amdahl"]["container_capped"] is False
    assert dec4.details["amdahl"]["amdahl_max_gain_pct"] >= 10.0




