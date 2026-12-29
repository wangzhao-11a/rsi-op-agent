import json
import subprocess
from pathlib import Path

from op_agent.agent_loop import (
    LLMResponse,
    NativeAgentEngine,
    ScriptedProvider,
    ToolCall,
)
from op_agent.backends import get_profile
from op_agent.config import (
    AgentConfig,
    AgentLoopConfig,
    CodexConfig,
    EngineConfig,
    GateThresholds,
    HardwareConfig,
    MemoryConfig,
    ProfilerConfig,
    SandboxConfig,
)
from op_agent.loop import OpAgentLoop
from op_agent.memory import MemoryStore
from op_agent.profiler import TraceQueryIndex, analyze_trace_events, render_roofline_markdown
from op_agent.sandbox import SandboxRunner, evaluate_gates
from op_agent.verify_templates import REPORT_PREFIX


def _init_repo(ws: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=ws, check=True, capture_output=True)


def _sample_ascend_trace() -> list[dict]:
    return [
        # Step 1 compute + MEMCPY_ASYNC gap + host python_function inside gap + MODEL_EXECUTE
        {"ph": "X", "name": "fused_gdn_gating_kernel", "ts": 1000, "dur": 100, "args": {"Task Type": "AI_VECTOR_CORE", "Physic Stream Id": 3}},
        {"ph": "X", "name": "prepare_gdn_metadata", "cat": "python_function", "ts": 1120, "dur": 1150, "args": {}},
        {"ph": "X", "name": "aclrtMemcpyAsync", "cat": "cpu_op", "ts": 1200, "dur": 900, "args": {}},
        {"ph": "X", "name": "MEMCPY_ASYNC", "ts": 2300, "dur": 50, "args": {"Task Type": "SDMA_SQE", "Physic Stream Id": 3}},
        {"ph": "X", "name": "MODEL_EXECUTE", "ts": 2950, "dur": 200, "args": {"Task Type": "MODEL_EXECUTE", "Physic Stream Id": 3}},
        {"ph": "X", "name": "aclnnGroupedMatmulWeightNz", "ts": 3000, "dur": 300, "args": {"Task Type": "MIX_AIC", "Physic Stream Id": 3}},
        {"ph": "X", "name": "EVENT WAIT", "ts": 3300, "dur": 20, "args": {"Task Type": "EVENT WAIT", "Physic Stream Id": 3}},
        {"ph": "X", "name": "HCCLAllReduce", "ts": 3320, "dur": 150, "args": {"Task Type": "COMMUNICATION", "Physic Stream Id": 45}},
    ]


def test_profiler_gap_breakdown_and_trace_query_index(tmp_path: Path):
    events = _sample_ascend_trace()
    hw = get_profile("ascend-910b")
    rep = analyze_trace_events(events, hw=hw, anchor_regex=None)

    assert rep.idle_pct > 50.0
    assert rep.gap_buckets["ge_1ms"]["count"] == 1
    assert rep.gap_buckets["100_1000us"]["count"] == 1
    assert rep.runtime_stats["memcpy"]["count"] == 1
    assert rep.runtime_stats["event_wait"]["count"] == 1
    assert rep.runtime_stats["comm"]["count"] == 1
    assert rep.runtime_stats["graph_exec"]["count"] == 1
    pair_names = {(p["before"], p["after"]) for p in rep.top_gap_pairs}
    assert ("fused_gdn_gating_kernel", "MEMCPY_ASYNC") in pair_names
    assert ("MEMCPY_ASYNC", "MODEL_EXECUTE") in pair_names

    md = render_roofline_markdown(rep)
    assert "Top 12 空泡对" in md
    assert "MEMCPY_ASYNC" in md
    assert "device_busy_ms" in md
    assert "idle_gap_ms" in md

    trace_file = tmp_path / "trace_view.json"
    trace_file.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
    idx = TraceQueryIndex(trace_file, hw=hw, anchor_regex=None)

    s_out = idx.query("summary")
    assert "idle_pct" in s_out
    assert "runtime_stats" in s_out

    g_out = idx.query("top_gaps", min_gap_us=50.0)
    assert "fused_gdn_gating_kernel" in g_out
    assert "MEMCPY_ASYNC" in g_out

    ctx_out = idx.query("gap_context", before="fused_gdn", after="MEMCPY_ASYNC", min_gap_us=500.0)
    assert "prepare_gdn_metadata" in ctx_out
    assert "aclrtMemcpyAsync" in ctx_out

    tk_out = idx.query("top_kernels", limit=5)
    assert "aclnnGroupedMatmulWeightNz" in tk_out

    se_out = idx.query("search_events", pattern="Memcpy", cat="cpu_op")
    assert "aclrtMemcpyAsync" in se_out


def test_framework_mode_and_structural_reduction():
    hw = get_profile("ascend-910b")
    th = GateThresholds()

    # Pass without 384MB cold pool using exact_match + host wall speedup
    dec = evaluate_gates(
        {
            "mode": "framework",
            "primary_m": 1,
            "jit_warnings": 0,
            "cases": [
                {
                    "m": 1,
                    "exact_match": True,
                    "graph_ok": True,
                    "first_ms": 1.2,
                    "steady_ms": 1.0,
                    "baseline_ms": 1.3,
                    "host_wall_ms": 1.1,
                    "baseline_host_ms": 1.4,
                    "sync_count": 0,
                    "baseline_sync_count": 2,
                }
            ],
        },
        th,
        hw,
    )
    assert dec.passed, dec.summary
    assert dec.details["mode"] == "framework"

    # Pass via strict structural bubble reduction even when speedup < 1.05x
    dec_struct = evaluate_gates(
        {
            "mode": "framework",
            "primary_m": 1,
            "jit_warnings": 0,
            "sync_count": 0,
            "baseline_sync_count": 1,
            "cases": [
                {"m": 1, "exact_match": True, "graph_ok": True, "first_ms": 1.0, "steady_ms": 1.0, "baseline_ms": 1.01}
            ],
        },
        th,
        hw,
    )
    assert dec_struct.passed, dec_struct.summary
    assert dec_struct.details["structural_reduction"] is True

    # Fail when framework mode breaks graph or regresses
    dec_bad = evaluate_gates(
        {
            "mode": "framework",
            "primary_m": 1,
            "jit_warnings": 0,
            "graph_breaks": 2,
            "baseline_graph_breaks": 0,
            "cases": [
                {"m": 1, "exact_match": True, "graph_ok": False, "first_ms": 1.0, "steady_ms": 1.2, "baseline_ms": 1.0}
            ],
        },
        th,
        hw,
    )
    assert not dec_bad.passed
    assert "graph" in dec_bad.failed_gates
    assert "bubble_regression" in dec_bad.failed_gates
    assert "multi_m_regression" in dec_bad.failed_gates


def test_bubble_regression_guard_blocks_fast_kernel_with_host_overhead():
    hw = get_profile("ascend-910b")
    th = GateThresholds(max_host_regression_ratio=1.05)

    dec = evaluate_gates(
        {
            "mode": "kernel",
            "real_layout_tested": True,
            "pool_mb": 400.0,
            "primary_m": 1,
            "jit_warnings": 0,
            "cases": [
                {
                    "m": 1,
                    "cos": 1.0,
                    "max_abs_diff": 0.0,
                    "graph_ok": True,
                    "first_ms": 0.3,
                    "steady_ms": 0.2,
                    "baseline_ms": 0.4,
                    "host_wall_ms": 0.55,
                    "baseline_host_ms": 0.45,
                    "sync_count": 1,
                    "baseline_sync_count": 0,
                }
            ],
        },
        th,
        hw,
    )
    assert not dec.passed
    assert "bubble_regression" in dec.failed_gates
    assert not dec.fatal_headroom


def test_native_engine_query_trace_phase_mask_and_framework_submit(tmp_path: Path):
    ws = tmp_path / "repo"
    (ws / "vllm_ascend").mkdir(parents=True)
    (ws / "vllm_ascend" / "runner.py").write_text("SYNC = True\n", encoding="utf-8")
    _init_repo(ws)

    trace_file = tmp_path / "trace_view.json"
    trace_file.write_text(json.dumps({"traceEvents": _sample_ascend_trace()}), encoding="utf-8")

    def mock_sandbox(_w: Path):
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
                    "first_ms": 0.8,
                    "steady_ms": 0.7,
                    "baseline_ms": 1.0,
                    "host_wall_ms": 0.72,
                    "baseline_host_ms": 1.05,
                }
            ],
        }
        return 0, REPORT_PREFIX + json.dumps(rep)

    cfg = AgentConfig(
        hardware=HardwareConfig(profile="ascend-910b"),
        engine=EngineConfig(name="vllm-ascend", model="Q4", allowed_paths=["vllm_ascend/"]),
        codex=CodexConfig(mode="native_loop", max_hypotheses=1, max_inner_iters=1),
        agent_loop=AgentLoopConfig(
            api_base="http://fake",
            model="m",
            triage_max_turns=1,
            probe_max_turns=1,
            implement_max_turns=4,
            verify_max_turns=4,
            hard_phase_mask=True,
        ),
        sandbox=SandboxConfig(mode="mock", lock_file=str(tmp_path / "lock")),
        profiler=ProfilerConfig(trace_path=str(trace_file), anchor_regex=""),
        memory=MemoryConfig(root=str(tmp_path / "mem")),
        artifacts_dir=str(tmp_path / "runs"),
    )
    sb = SandboxRunner(cfg.sandbox, cfg.gates, cfg.hw, mock_fn=mock_sandbox)
    prov = ScriptedProvider(
        [
            # TRIAGE: query_trace allowed
            LLMResponse(tool_calls=[ToolCall("1", "query_trace", json.dumps({"action": "top_gaps"}))]),
            # PROBE: query_trace still allowed
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        "2",
                        "query_trace",
                        json.dumps({"action": "gap_context", "before": "fused_gdn", "after": "MEMCPY_ASYNC"}),
                    )
                ]
            ),
            # IMPLEMENT: query_trace MUST be blocked
            LLMResponse(tool_calls=[ToolCall("3", "query_trace", json.dumps({"action": "summary"}))]),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        "4",
                        "edit_file",
                        json.dumps({"path": "vllm_ascend/runner.py", "old_text": "SYNC = True", "new_text": "SYNC = False"}),
                    ),
                    ToolCall("5", "write_file", json.dumps({"path": ".op_agent/verify.py", "content": "pass\n"})),
                ]
            ),
            LLMResponse(tool_calls=[ToolCall("6", "run_verify", "{}")]),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        "7",
                        "finish",
                        json.dumps({"action": "submit", "id": "rm-sync", "op": "runner_sync", "hypothesis": "drop sync"}),
                    )
                ]
            ),
        ]
    )
    eng = NativeAgentEngine(cfg, provider=prov, sandbox=sb)
    reply = eng.propose(ws, "Optimize end-to-end latency.")
    assert reply.returncode == 0
    assert reply.card["id"] == "rm-sync"
    assert any("MEMCPY_ASYNC" in str(m.get("content") or "") for m in prov.calls[1])
    assert any("prepare_gdn_metadata" in str(m.get("content") or "") for m in prov.calls[2])
    assert any("tool 'query_trace' is disabled in phase IMPLEMENT" in str(m.get("content") or "") for m in prov.calls[3])


def test_loop_auto_records_abandon_fact_into_empty_memory(tmp_path: Path):
    ws = tmp_path / "repo"
    (ws / "vllm_ascend").mkdir(parents=True)
    (ws / "vllm_ascend" / "a.py").write_text("X = 1\n", encoding="utf-8")
    _init_repo(ws)

    class AbandonDriver:
        def propose(self, _ws, _brief):
            from op_agent.codex import CodexReply

            return CodexReply(
                returncode=0,
                last_message="",
                card={"action": "abandon", "op": "demo_op", "reason": "measured launch-bound flat 99us"},
            )

    mem_root = tmp_path / "empty_mem"
    cfg = AgentConfig(
        hardware=HardwareConfig(profile="ascend-910b"),
        engine=EngineConfig(name="vllm-ascend", model="Q4", allowed_paths=["vllm_ascend/"]),
        codex=CodexConfig(mode="native_loop", max_hypotheses=1, max_inner_iters=1),
        sandbox=SandboxConfig(mode="mock", lock_file=str(tmp_path / "lock")),
        memory=MemoryConfig(root=str(mem_root)),
        artifacts_dir=str(tmp_path / "runs"),
    )
    loop = OpAgentLoop(cfg, driver=AbandonDriver())
    res = loop.run(ws)
    assert res.status == "no_change"
    facts = MemoryStore(mem_root).load_kind("fact")
    assert len(facts) == 1
    assert "measured launch-bound flat 99us" in facts[0]["summary"]


def test_edit_file_error_unlocks_read_file_for_one_turn(tmp_path: Path):
    ws = tmp_path / "repo"
    (ws / "vllm_ascend").mkdir(parents=True)
    (ws / "vllm_ascend" / "op.py").write_text("REAL_LINE = 42\n", encoding="utf-8")
    _init_repo(ws)

    seen_tool_sets: list[set[str]] = []

    class RecordingProvider(ScriptedProvider):
        def complete(self, messages, tools):
            seen_tool_sets.append({t["function"]["name"] for t in tools})
            return super().complete(messages, tools)

    cfg = AgentConfig(
        hardware=HardwareConfig(profile="ascend-910b"),
        engine=EngineConfig(name="vllm-ascend", model="Q4", allowed_paths=["vllm_ascend/"]),
        codex=CodexConfig(mode="native_loop", max_hypotheses=1, max_inner_iters=1),
        agent_loop=AgentLoopConfig(
            api_base="http://fake",
            model="m",
            triage_max_turns=1,
            probe_max_turns=1,
            implement_max_turns=6,
            verify_max_turns=4,
            hard_phase_mask=True,
        ),
        sandbox=SandboxConfig(mode="mock", lock_file=str(tmp_path / "lock")),
        memory=MemoryConfig(root=str(tmp_path / "mem")),
        artifacts_dir=str(tmp_path / "runs"),
    )
    prov = RecordingProvider(
        [
            # Turn 1 (TRIAGE -> PROBE)
            LLMResponse(tool_calls=[ToolCall("1", "list_files", "{}")]),
            # Turn 2 (PROBE -> IMPLEMENT)
            LLMResponse(tool_calls=[ToolCall("2", "git_diff", "{}")]),
            # Turn 3 (IMPLEMENT pt=0: read_file allowed)
            LLMResponse(tool_calls=[ToolCall("3", "git_diff", "{}")]),
            # Turn 4 (IMPLEMENT pt=1: read_file allowed)
            LLMResponse(tool_calls=[ToolCall("4", "git_diff", "{}")]),
            # Turn 5 (IMPLEMENT pt=2: read_file MASKED OUT) -> edit_file ERROR triggers 1-turn unlock
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        "5",
                        "edit_file",
                        json.dumps({"path": "vllm_ascend/op.py", "old_text": "NOPE", "new_text": "YES"}),
                    )
                ]
            ),
            # Turn 6 (IMPLEMENT pt=3: read_file UNLOCKED for 1 turn)
            LLMResponse(tool_calls=[ToolCall("6", "read_file", json.dumps({"path": "vllm_ascend/op.py"}))]),
            # Turn 7 (IMPLEMENT pt=4: read_file MASKED OUT again)
            LLMResponse(tool_calls=[ToolCall("7", "finish", json.dumps({"action": "abandon", "op": "op", "reason": "done"}))]),
        ]
    )
    eng = NativeAgentEngine(cfg, provider=prov, sandbox=SandboxRunner(cfg.sandbox, cfg.gates, cfg.hw, mock_fn=lambda _w: (0, "")))
    reply = eng.propose(ws, "Go")
    assert reply.returncode == 0
    assert "read_file" in seen_tool_sets[3]
    assert "read_file" not in seen_tool_sets[4]
    assert "read_file" in seen_tool_sets[5]
    assert "read_file" not in seen_tool_sets[6]


def test_duplicate_run_verify_triggers_stuck_loop_breaker_and_journal_details(tmp_path: Path):
    ws = tmp_path / "repo"
    (ws / "vllm_ascend").mkdir(parents=True)
    (ws / "vllm_ascend" / "op.py").write_text("X = 1\n", encoding="utf-8")
    _init_repo(ws)

    seen_tool_sets: list[set[str]] = []

    class RecordingProvider(ScriptedProvider):
        def complete(self, messages, tools):
            seen_tool_sets.append({t["function"]["name"] for t in tools})
            return super().complete(messages, tools)

    def mock_sandbox(_w: Path):
        return 1, "ModuleNotFoundError: bad verify script\n"

    journal = tmp_path / "runs" / "events.jsonl"
    cfg = AgentConfig(
        hardware=HardwareConfig(profile="ascend-910b"),
        engine=EngineConfig(name="vllm-ascend", model="Q4", allowed_paths=["vllm_ascend/"]),
        codex=CodexConfig(mode="native_loop", max_hypotheses=1, max_inner_iters=1),
        agent_loop=AgentLoopConfig(
            api_base="http://fake",
            model="m",
            triage_max_turns=1,
            probe_max_turns=1,
            implement_max_turns=6,
            verify_max_turns=10,
            hard_phase_mask=True,
        ),
        sandbox=SandboxConfig(mode="mock", lock_file=str(tmp_path / "lock")),
        memory=MemoryConfig(root=str(tmp_path / "mem")),
        artifacts_dir=str(tmp_path / "runs"),
    )
    sb = SandboxRunner(cfg.sandbox, cfg.gates, cfg.hw, mock_fn=mock_sandbox)
    prov = RecordingProvider(
        [
            # Turn 1 (TRIAGE): write verify script
            LLMResponse(tool_calls=[ToolCall("1", "write_file", json.dumps({"path": ".op_agent/verify.py", "content": "x\n"}))]),
            # Turn 2 (PROBE): write engine file -> moves to IMPLEMENT
            LLMResponse(tool_calls=[ToolCall("2", "write_file", json.dumps({"path": "vllm_ascend/op.py", "content": "X = 2\n"}))]),
            # Turn 3 (IMPLEMENT): run_verify #1 -> VERIFY_REPAIR (dup=1)
            LLMResponse(tool_calls=[ToolCall("3", "run_verify", "{}")]),
            # Turn 4 (VERIFY_REPAIR): run_verify #2 (dup=2)
            LLMResponse(tool_calls=[ToolCall("4", "run_verify", "{}")]),
            # Turn 5 (VERIFY_REPAIR): run_verify #3 (dup=3) -> warn + unlock read_file
            LLMResponse(tool_calls=[ToolCall("5", "run_verify", "{}")]),
            # Turn 6 (VERIFY_REPAIR): read_file unlocked; run_verify #4 (dup=4) -> force finish only
            LLMResponse(tool_calls=[ToolCall("6", "run_verify", "{}")]),
            # Turn 7: ONLY finish enabled
            LLMResponse(tool_calls=[ToolCall("7", "finish", json.dumps({"action": "abandon", "op": "op", "reason": "stuck"}))]),
        ]
    )
    eng = NativeAgentEngine(cfg, provider=prov, sandbox=sb, journal_path=journal)
    reply = eng.propose(ws, "Go")
    assert reply.returncode == 0
    assert reply.card["action"] == "abandon"
    assert "read_file" in seen_tool_sets[5]
    assert seen_tool_sets[6] == {"finish"}

    events = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines() if line.strip()]
    ev_names = [e["event"] for e in events]
    assert "stuck_loop_warn" in ev_names
    assert "stuck_loop_break" in ev_names
    ver_calls = [e for e in events if e["event"] == "tool_call" and e["tool"] == "run_verify"]
    assert ver_calls
    assert ver_calls[0]["failed_gates"] == ["compile"]
    assert "exited with code 1" in ver_calls[0]["gate_summary"]
    assert "run_verify" in ver_calls[0]["out_preview"]
    wf_calls = [e for e in events if e["event"] == "tool_call" and e["tool"] == "write_file"]
    assert ".op_agent/verify.py" in wf_calls[0]["args_summary"]


def test_list_files_supports_nested_path_globs(tmp_path: Path):
    from op_agent.agent_loop.tools import OperatorToolRuntime

    ws = tmp_path / "repo"
    (ws / "vllm_ascend" / "ops" / "triton" / "qwen4_exp").mkdir(parents=True)
    (ws / "vllm_ascend" / "ops" / "triton" / "qwen4_exp" / "hc.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "vllm_ascend" / "models" / "qwen4_exp").mkdir(parents=True)
    (ws / "vllm_ascend" / "models" / "qwen4_exp" / "cpu_length_sync.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "vllm_ascend" / "top.py").write_text("x = 1\n", encoding="utf-8")

    rt = OperatorToolRuntime(ws, ["vllm_ascend/"], ".op_agent/verify.py")

    r1 = rt.execute("list_files", {"path": "vllm_ascend", "glob_pattern": "**/qwen4_exp/*.py"}).output
    assert "vllm_ascend/ops/triton/qwen4_exp/hc.py" in r1
    assert "vllm_ascend/models/qwen4_exp/cpu_length_sync.py" in r1
    assert "vllm_ascend/top.py" not in r1

    r2 = rt.execute("list_files", {"path": "vllm_ascend/ops/triton", "glob_pattern": "qwen4_exp/*.py"}).output
    assert "vllm_ascend/ops/triton/qwen4_exp/hc.py" in r2
    assert "cpu_length_sync.py" not in r2

    r3 = rt.execute("list_files", {"path": "vllm_ascend", "glob_pattern": "*.py"}).output
    assert "vllm_ascend/top.py" in r3


def test_triage_honors_triage_max_turns_and_probe_allows_grep_and_custom_read_budget(tmp_path: Path):
    ws = tmp_path / "repo"
    (ws / "vllm_ascend").mkdir(parents=True)
    (ws / "vllm_ascend" / "op.py").write_text("X = 1\n", encoding="utf-8")
    _init_repo(ws)

    seen_tool_sets: list[set[str]] = []

    class RecordingProvider(ScriptedProvider):
        def complete(self, messages, tools):
            seen_tool_sets.append({t["function"]["name"] for t in tools})
            return super().complete(messages, tools)

    cfg = AgentConfig(
        hardware=HardwareConfig(profile="ascend-910b"),
        engine=EngineConfig(name="vllm-ascend", model="Q4", allowed_paths=["vllm_ascend/"]),
        codex=CodexConfig(mode="native_loop", max_hypotheses=1, max_inner_iters=1),
        agent_loop=AgentLoopConfig(
            api_base="http://fake",
            model="m",
            triage_max_turns=5,
            probe_max_turns=1,
            implement_max_turns=6,
            verify_max_turns=4,
            implement_read_turns=4,
            hard_phase_mask=True,
        ),
        sandbox=SandboxConfig(mode="mock", lock_file=str(tmp_path / "lock")),
        memory=MemoryConfig(root=str(tmp_path / "mem")),
        artifacts_dir=str(tmp_path / "runs"),
    )
    prov = RecordingProvider(
        [
            # 5 read-only TRIAGE turns (must NOT cut off at 3)
            LLMResponse(tool_calls=[ToolCall("1", "list_files", "{}")]),
            LLMResponse(tool_calls=[ToolCall("2", "list_files", "{}")]),
            LLMResponse(tool_calls=[ToolCall("3", "list_files", "{}")]),
            LLMResponse(tool_calls=[ToolCall("4", "list_files", "{}")]),
            LLMResponse(tool_calls=[ToolCall("5", "list_files", "{}")]),
            # Turn 6 (PROBE): grep_search enabled, list_files masked out
            LLMResponse(tool_calls=[ToolCall("6", "grep_search", json.dumps({"pattern": "X"}))]),
            # Turns 7-10 (IMPLEMENT pt=0..3): read_file stays enabled with implement_read_turns=4
            LLMResponse(tool_calls=[ToolCall("7", "read_file", json.dumps({"path": "vllm_ascend/op.py"}))]),
            LLMResponse(tool_calls=[ToolCall("8", "read_file", json.dumps({"path": "vllm_ascend/op.py"}))]),
            LLMResponse(tool_calls=[ToolCall("9", "read_file", json.dumps({"path": "vllm_ascend/op.py"}))]),
            LLMResponse(tool_calls=[ToolCall("10", "read_file", json.dumps({"path": "vllm_ascend/op.py"}))]),
            # Turn 11 (IMPLEMENT pt=4): read_file now masked out
            LLMResponse(tool_calls=[ToolCall("11", "finish", json.dumps({"action": "abandon", "op": "op", "reason": "done"}))]),
        ]
    )
    eng = NativeAgentEngine(cfg, provider=prov, sandbox=SandboxRunner(cfg.sandbox, cfg.gates, cfg.hw, mock_fn=lambda _w: (0, "")))
    reply = eng.propose(ws, "Go")
    assert reply.returncode == 0
    for i in range(5):
        assert "list_files" in seen_tool_sets[i]
    assert "list_files" not in seen_tool_sets[5]
    assert "grep_search" in seen_tool_sets[5]
    for i in (6, 7, 8, 9):
        assert "read_file" in seen_tool_sets[i]
    assert "read_file" not in seen_tool_sets[10]


def test_context_manager_fold_only_over_budget_preserves_reads():
    from op_agent.agent_loop.context import ContextManager

    r1 = "[a.py: lines 1-50]\n" + ("a" * 800)
    r2 = "[b.py: lines 1-50]\n" + ("b" * 800)
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "brief"},
        {"role": "assistant", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "name": "read_file", "content": r1},
        {"role": "assistant", "tool_calls": [{"id": "2", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "2", "name": "read_file", "content": r2},
        {"role": "assistant", "tool_calls": [{"id": "3", "type": "function", "function": {"name": "git_diff", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "3", "name": "git_diff", "content": "clean"},
    ]

    # Under budget: ZERO folding even for old read_file outputs
    cm_roomy = ContextManager(max_context_chars=5000, keep_recent_turns=1, fold_only_over_budget=True)
    comp, folded, _ = cm_roomy.compact(msgs)
    assert folded == 0
    assert comp[3]["content"] == r1
    assert comp[5]["content"] == r2

    # Slightly over budget: folds oldest read (r1) only and preserves r2 verbatim
    cm_tight = ContextManager(max_context_chars=1500, keep_recent_turns=1, fold_only_over_budget=True)
    comp2, folded2, total2 = cm_tight.compact(msgs)
    assert folded2 == 1
    assert comp2[3]["content"].startswith("[folded read_file:")
    assert comp2[5]["content"] == r2
    assert total2 <= 1500


def test_loop_reprofiles_automatically_on_commit_change(tmp_path: Path):
    import sys
    from op_agent.loop import OpAgentLoop

    ws = tmp_path / "repo"
    (ws / "vllm_ascend").mkdir(parents=True)
    (ws / "vllm_ascend" / "m.py").write_text("X = 1\n", encoding="utf-8")
    _init_repo(ws)
    c1 = subprocess.run(
        ["git", "rev-parse", "--short=12", "HEAD"],
        cwd=ws, capture_output=True, text=True, check=True,
    ).stdout.strip()

    trace_path = tmp_path / "trace_view.json"
    report_path = tmp_path / "roofline.md"
    calls_log = tmp_path / "cap_calls.log"
    cap_script = tmp_path / "cap.py"
    sample_json = json.dumps({"traceEvents": _sample_ascend_trace()})
    cap_script.write_text(
        "import os, pathlib\n"
        f"pathlib.Path({str(trace_path)!r}).write_text({sample_json!r}, encoding='utf-8')\n"
        f"with open({str(calls_log)!r}, 'a', encoding='utf-8') as f:\n"
        "    f.write((os.environ.get('RSI_HEAD') or '') + '\\n')\n",
        encoding="utf-8",
    )

    cfg = AgentConfig(
        hardware=HardwareConfig(profile="ascend-910b"),
        engine=EngineConfig(name="vllm-ascend", model="Q4", allowed_paths=["vllm_ascend/"]),
        codex=CodexConfig(mode="native_loop", max_hypotheses=1, max_inner_iters=1),
        agent_loop=AgentLoopConfig(api_base="http://fake", model="m"),
        sandbox=SandboxConfig(mode="mock", lock_file=str(tmp_path / "lock")),
        profiler=ProfilerConfig(
            trace_path=str(trace_path),
            report_path=str(report_path),
            capture_cmd=f'"{sys.executable}" "{cap_script}"',
            reprofile_on_commit=True,
            anchor_regex="",
        ),
        memory=MemoryConfig(root=str(tmp_path / "mem")),
        artifacts_dir=str(tmp_path / "runs"),
    )
    loop = OpAgentLoop(cfg, driver=ScriptedProvider([]), sandbox=SandboxRunner(cfg.sandbox, cfg.gates, cfg.hw, mock_fn=lambda _w: (0, "")))

    # 1. First call on c1 triggers capture, writes report & .commit, records fact
    md1 = loop._load_roofline_md(ws)
    assert md1
    assert report_path.exists()
    sidecar = Path(str(report_path) + ".commit")
    assert sidecar.read_text(encoding="utf-8").strip() == c1
    calls = calls_log.read_text(encoding="utf-8").splitlines()
    assert calls == [c1]
    facts = [item["summary"] for item in loop.memory.load_kind("fact")]
    assert any(f"Profile@{c1}:" in s for s in facts)

    # 2. Second call on same HEAD skips capture
    md2 = loop._load_roofline_md(ws)
    assert md2 == md1
    assert calls_log.read_text(encoding="utf-8").splitlines() == [c1]

    # 3. New commit c2 triggers automatic re-profile and records Profile@c2
    (ws / "vllm_ascend" / "m.py").write_text("X = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "c2"], cwd=ws, check=True)
    c2 = subprocess.run(
        ["git", "rev-parse", "--short=12", "HEAD"],
        cwd=ws, capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert c2 != c1

    md3 = loop._load_roofline_md(ws)
    assert md3
    assert sidecar.read_text(encoding="utf-8").strip() == c2
    assert calls_log.read_text(encoding="utf-8").splitlines() == [c1, c2]
    facts2 = [item["summary"] for item in loop.memory.load_kind("fact")]
    assert any(f"Profile@{c2}:" in s for s in facts2)


def test_ascend_cuda_error_adds_npu_repair_hint():
    hw = get_profile("ascend-910b")
    th = GateThresholds()
    dec = evaluate_gates(
        None,
        th,
        hw,
        exit_code=1,
        raw_output="Traceback...\nAssertionError: Torch not compiled with CUDA enabled\n",
    )
    assert not dec.passed
    assert "compile" in dec.failed_gates
    assert "torch_npu" in dec.repair_hint
    assert "op_agent_harness.get_device_name()" in dec.repair_hint

    hw_nv = get_profile("gb10-sm121")
    dec_nv = evaluate_gates(
        None,
        th,
        hw_nv,
        exit_code=1,
        raw_output="RuntimeError: CUDA error: invalid argument\n",
    )
    assert "torch_npu" not in dec_nv.repair_hint


def test_fatal_headroom_does_not_force_abandon_before_engine_edit(tmp_path: Path):
    # Case A: speedup=1.0x before editing vllm_ascend/ -> do NOT lock to finish, allow edit -> submit
    ws_a = tmp_path / "repo_a"
    (ws_a / "vllm_ascend").mkdir(parents=True)
    (ws_a / "vllm_ascend" / "runner.py").write_text("SYNC = True\n", encoding="utf-8")
    _init_repo(ws_a)

    verify_calls_a = {"n": 0}

    def mock_a(_w: Path):
        verify_calls_a["n"] += 1
        if verify_calls_a["n"] == 1:
            rep = {
                "mode": "framework",
                "primary_m": 1,
                "jit_warnings": 0,
                "cases": [{"m": 1, "exact_match": True, "graph_ok": True, "first_ms": 1.0, "steady_ms": 1.0, "baseline_ms": 1.0}],
            }
        else:
            rep = {
                "mode": "framework",
                "primary_m": 1,
                "jit_warnings": 0,
                "sync_count": 0,
                "baseline_sync_count": 1,
                "cases": [{"m": 1, "exact_match": True, "graph_ok": True, "first_ms": 0.8, "steady_ms": 0.7, "baseline_ms": 1.0}],
            }
        return 0, REPORT_PREFIX + json.dumps(rep)

    cfg_a = AgentConfig(
        hardware=HardwareConfig(profile="ascend-910b"),
        engine=EngineConfig(name="vllm-ascend", model="Q4", allowed_paths=["vllm_ascend/"]),
        codex=CodexConfig(mode="native_loop", max_hypotheses=1, max_inner_iters=1),
        agent_loop=AgentLoopConfig(
            api_base="http://fake", model="m",
            triage_max_turns=2, probe_max_turns=2, implement_max_turns=6, verify_max_turns=6,
            hard_phase_mask=True,
        ),
        sandbox=SandboxConfig(mode="mock", lock_file=str(tmp_path / "lock_a")),
        memory=MemoryConfig(root=str(tmp_path / "mem_a")),
        artifacts_dir=str(tmp_path / "runs_a"),
    )
    prov_a = ScriptedProvider([
        LLMResponse(tool_calls=[ToolCall("1", "write_file", json.dumps({"path": ".op_agent/verify.py", "content": "# base\n"}))]),
        LLMResponse(tool_calls=[ToolCall("2", "run_verify", "{}")]),
        # Must NOT be locked to finish-only here because vllm_ascend/ has no diff yet!
        LLMResponse(tool_calls=[ToolCall("3", "edit_file", json.dumps({"path": "vllm_ascend/runner.py", "old_text": "SYNC = True", "new_text": "SYNC = False"}))]),
        LLMResponse(tool_calls=[ToolCall("4", "run_verify", "{}")]),
        LLMResponse(tool_calls=[ToolCall("5", "finish", json.dumps({"action": "submit", "id": "ok-1", "op": "runner", "hypothesis": "skip sync", "expected": "faster"}))]),
    ])
    eng_a = NativeAgentEngine(cfg_a, provider=prov_a, sandbox=SandboxRunner(cfg_a.sandbox, cfg_a.gates, cfg_a.hw, mock_fn=mock_a))
    reply_a = eng_a.propose(ws_a, "Go")
    assert reply_a.returncode == 0
    assert reply_a.card.get("action") == "submit"
    assert (ws_a / "vllm_ascend" / "runner.py").read_text(encoding="utf-8") == "SYNC = False\n"

    # Case B: speedup=1.0x AFTER editing vllm_ascend/ -> MUST lock to finish-only!
    ws_b = tmp_path / "repo_b"
    (ws_b / "vllm_ascend").mkdir(parents=True)
    (ws_b / "vllm_ascend" / "runner.py").write_text("SYNC = True\n", encoding="utf-8")
    _init_repo(ws_b)

    def mock_b(_w: Path):
        rep = {
            "mode": "framework",
            "primary_m": 1,
            "jit_warnings": 0,
            "cases": [{"m": 1, "exact_match": True, "graph_ok": True, "first_ms": 1.0, "steady_ms": 1.0, "baseline_ms": 1.0}],
        }
        return 0, REPORT_PREFIX + json.dumps(rep)

    cfg_b = AgentConfig(
        hardware=HardwareConfig(profile="ascend-910b"),
        engine=EngineConfig(name="vllm-ascend", model="Q4", allowed_paths=["vllm_ascend/"]),
        codex=CodexConfig(mode="native_loop", max_hypotheses=1, max_inner_iters=1),
        agent_loop=AgentLoopConfig(
            api_base="http://fake", model="m",
            triage_max_turns=2, probe_max_turns=2, implement_max_turns=6, verify_max_turns=6,
            hard_phase_mask=True,
        ),
        sandbox=SandboxConfig(mode="mock", lock_file=str(tmp_path / "lock_b")),
        memory=MemoryConfig(root=str(tmp_path / "mem_b")),
        artifacts_dir=str(tmp_path / "runs_b"),
    )
    prov_b = ScriptedProvider([
        LLMResponse(tool_calls=[ToolCall("1", "edit_file", json.dumps({"path": "vllm_ascend/runner.py", "old_text": "SYNC = True", "new_text": "SYNC = False"}))]),
        LLMResponse(tool_calls=[ToolCall("2", "write_file", json.dumps({"path": ".op_agent/verify.py", "content": "# edited\n"}))]),
        LLMResponse(tool_calls=[ToolCall("3", "run_verify", "{}")]),
        # Now edit_file MUST be blocked because fatal_headroom locked to finish-only
        LLMResponse(tool_calls=[ToolCall("4", "edit_file", json.dumps({"path": "vllm_ascend/runner.py", "old_text": "SYNC = False", "new_text": "SYNC = True"}))]),
        LLMResponse(tool_calls=[ToolCall("5", "finish", json.dumps({"action": "abandon", "op": "runner", "reason": "no headroom"}))]),
    ])
    eng_b = NativeAgentEngine(cfg_b, provider=prov_b, sandbox=SandboxRunner(cfg_b.sandbox, cfg_b.gates, cfg_b.hw, mock_fn=mock_b))
    reply_b = eng_b.propose(ws_b, "Go")
    assert reply_b.card.get("action") == "abandon"
    events_b = [json.loads(l) for l in (tmp_path / "runs_b" / "events.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert any(e.get("event") == "tool_blocked" and e.get("tool") == "edit_file" for e in events_b)


def test_gate_passed_without_engine_diff_does_not_lock_to_submit(tmp_path: Path):
    ws = tmp_path / "repo"
    (ws / "vllm_ascend").mkdir(parents=True)
    (ws / "vllm_ascend" / "runner.py").write_text("SYNC = True\n", encoding="utf-8")
    _init_repo(ws)

    def mock_pass(_w: Path):
        rep = {
            "mode": "framework",
            "primary_m": 1,
            "jit_warnings": 0,
            "sync_count": 0,
            "baseline_sync_count": 1,
            "cases": [{"m": 1, "exact_match": True, "graph_ok": True, "first_ms": 0.8, "steady_ms": 0.7, "baseline_ms": 1.0}],
        }
        return 0, REPORT_PREFIX + json.dumps(rep)

    cfg = AgentConfig(
        hardware=HardwareConfig(profile="ascend-910b"),
        engine=EngineConfig(name="vllm-ascend", model="Q4", allowed_paths=["vllm_ascend/"]),
        codex=CodexConfig(mode="native_loop", max_hypotheses=1, max_inner_iters=1),
        agent_loop=AgentLoopConfig(
            api_base="http://fake", model="m",
            triage_max_turns=1, probe_max_turns=1, implement_max_turns=6, verify_max_turns=6,
            hard_phase_mask=True,
        ),
        sandbox=SandboxConfig(mode="mock", lock_file=str(tmp_path / "lock")),
        memory=MemoryConfig(root=str(tmp_path / "mem")),
        artifacts_dir=str(tmp_path / "runs"),
    )
    prov = ScriptedProvider([
        LLMResponse(tool_calls=[ToolCall("t1", "list_files", "{}")]),
        LLMResponse(tool_calls=[ToolCall("p1", "git_diff", "{}")]),
        LLMResponse(tool_calls=[ToolCall("1", "write_file", json.dumps({"path": ".op_agent/verify.py", "content": "# base\n"}))]),
        LLMResponse(tool_calls=[ToolCall("2", "run_verify", "{}")]),
        # Zero diff under vllm_ascend/ -> must NOT lock to finish-only, must allow edit_file -> re-verify -> submit
        LLMResponse(tool_calls=[ToolCall("3", "edit_file", json.dumps({"path": "vllm_ascend/runner.py", "old_text": "SYNC = True", "new_text": "SYNC = False"}))]),
        LLMResponse(tool_calls=[ToolCall("4", "run_verify", "{}")]),
        LLMResponse(tool_calls=[ToolCall("5", "finish", json.dumps({"action": "submit", "id": "real-1", "op": "runner", "hypothesis": "skip sync", "expected": "faster"}))]),
    ])
    eng = NativeAgentEngine(cfg, provider=prov, sandbox=SandboxRunner(cfg.sandbox, cfg.gates, cfg.hw, mock_fn=mock_pass))
    reply = eng.propose(ws, "Go")
    assert reply.returncode == 0
    assert reply.card.get("action") == "submit"
    assert (ws / "vllm_ascend" / "runner.py").read_text(encoding="utf-8") == "SYNC = False\n"
    events = [json.loads(l) for l in (tmp_path / "runs" / "events.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert any(e.get("event") == "verify_passed_no_diff" for e in events)


def test_query_trace_callers_of_same_tid_across_synthetic_pid(tmp_path: Path):
    from op_agent.profiler import TraceQueryIndex

    trace = {
        "traceEvents": [
            # Main thread (pid=6321, tid=6321): build_attn_metadata overlaps in wall-clock time
            {"ph": "X", "pid": 6321, "tid": 6321, "cat": "python_function", "name": "worker/attn.py(10): build_attn_metadata", "ts": 1000, "dur": 15000},
            # Async output thread (pid=6321, tid=6731): enqueue_output -> get_output
            {"ph": "X", "pid": 6321, "tid": 6731, "cat": "python_function", "name": "executor.py(1133): enqueue_output", "ts": 1500, "dur": 14000},
            {"ph": "X", "pid": 6321, "tid": 6731, "cat": "python_function", "name": "async_utils.py(194): get_output", "ts": 2000, "dur": 13000},
            # Synthetic CANN PID (pid=99999) sharing real OS TID 6731
            {"ph": "X", "pid": 99999, "tid": 6731, "cat": "", "name": "AscendCL@aclrtSynchronizeEvent", "ts": 2500, "dur": 12000},
            # One kernel event so analyze_trace_events succeeds
            {"ph": "X", "pid": 1, "tid": 3, "cat": "kernel", "name": "dummy_kernel", "ts": 1000, "dur": 500},
        ]
    }
    tp = tmp_path / "trace.json"
    tp.write_text(json.dumps(trace), encoding="utf-8")
    idx = TraceQueryIndex(tp)
    out = idx.query("callers_of", pattern="aclrtSynchronizeEvent")
    data = json.loads(out.split("\n", 1)[1])
    assert data["matched_total"] == 1
    top = data["caller_stacks"][0]
    assert top["tid"] == "6731"
    assert top["match_mode"] == "same_tid"
    assert any("enqueue_output" in f for f in top["stack"])
    assert any("get_output" in f for f in top["stack"])
    assert not any("build_attn_metadata" in f for f in top["stack"])


def test_query_trace_children_of_direct_and_leaf_ops(tmp_path: Path):
    from op_agent.profiler import TraceQueryIndex

    trace = {
        "traceEvents": [
            {"ph": "X", "pid": 10, "tid": 10, "cat": "python_function", "name": "attn.py(50): build_attn_metadata", "ts": 1000, "dur": 10000},
            # Direct child 1 (nested grandchild should NOT double-count direct_union or appear in direct_children)
            {"ph": "X", "pid": 10, "tid": 10, "cat": "python_function", "name": "qsa.py(20): prepare_qsa", "ts": 1500, "dur": 4000},
            {"ph": "X", "pid": 10, "tid": 10, "cat": "cpu_op", "name": "aten::index_select", "ts": 2000, "dur": 3000},
            # Direct child 2 (non-python runtime op)
            {"ph": "X", "pid": 10, "tid": 10, "cat": "cpu_op", "name": "aten::copy_", "ts": 6000, "dur": 2500},
            # Kernel event
            {"ph": "X", "pid": 1, "tid": 3, "cat": "kernel", "name": "k1", "ts": 1000, "dur": 100},
        ]
    }
    tp = tmp_path / "trace.json"
    tp.write_text(json.dumps(trace), encoding="utf-8")
    idx = TraceQueryIndex(tp)
    out = idx.query("children_of", pattern="build_attn_metadata")
    data = json.loads(out.split("\n", 1)[1])
    assert data["parent_total_ms"] == 10.0
    assert data["self_ms"] == 3.5  # 10.0 - (4.0 + 2.5)
    direct_names = [c["name"] for c in data["top_direct_children"]]
    assert "qsa.py(20): prepare_qsa" in direct_names
    assert "aten::copy_" in direct_names
    assert "aten::index_select" not in direct_names
    leaf_names = [c["name"] for c in data["top_leaf_ops"]]
    assert "aten::index_select" in leaf_names
    assert "aten::copy_" in leaf_names


def test_roofline_host_bound_markdown_expands_host_hotspots():
    from op_agent.backends import get_profile
    from op_agent.profiler import analyze_trace_events, render_roofline_markdown

    events = [
        {"ph": "X", "pid": 1, "tid": 3, "cat": "kernel", "name": "k_a", "ts": 0, "dur": 1000},
        {"ph": "X", "pid": 1, "tid": 3, "cat": "kernel", "name": "k_b", "ts": 9000, "dur": 1000},
        {"ph": "X", "pid": 100, "tid": 6321, "cat": "python_function", "name": "/ws/mamba.py(50): build_meta", "ts": 1000, "dur": 7500},
        {"ph": "X", "pid": 100, "tid": 6321, "cat": "python_function", "name": "threading.py(323): wait", "ts": 1000, "dur": 7500},
        {"ph": "X", "pid": 999, "tid": 6731, "cat": "", "name": "AscendCL@aclrtSynchronizeEvent", "ts": 2000, "dur": 5000},
    ]
    rep = analyze_trace_events(events, hw=get_profile("ascend-910b"), anchor_regex=None)
    assert rep.idle_pct >= 40.0
    md = render_roofline_markdown(rep)
    assert "主机侧耗时剖析" in md
    assert "build_meta" in md
    assert "6321" in md
    assert "threading.py" not in md
    assert "aclrtSynchronizeEvent" in md
    assert "6731" in md







