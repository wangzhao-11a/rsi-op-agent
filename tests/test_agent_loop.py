import json
import subprocess
from pathlib import Path

from op_agent.agent_loop import (
    PHASE_IMPLEMENT,
    PHASE_PROBE,
    PHASE_TRIAGE,
    PHASE_VERIFY_REPAIR,
    AnthropicMessagesProvider,
    ContextManager,
    LLMResponse,
    NativeAgentEngine,
    OpenAIChatProvider,
    OperatorToolRuntime,
    ScriptedProvider,
    ToolCall,
)
from op_agent.config import (
    AgentConfig,
    AgentLoopConfig,
    CodexConfig,
    EngineConfig,
    GateThresholds,
    HardwareConfig,
    MemoryConfig,
    SandboxConfig,
)
from op_agent.loop import OpAgentLoop
from op_agent.memory import MemoryStore
from op_agent.sandbox import SandboxRunner
from op_agent.verify_templates import REPORT_PREFIX


def _init_git_repo(ws: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=ws, check=True, capture_output=True)


def test_openai_sse_chunked_tool_calls_and_retry():
    calls = {"n": 0}
    sse_lines = [
        'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"hi "}}]}\n',
        'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"tc1","function":{"name":"get_"}}]}}]}\n',
        'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"symbols","arguments":"{\\"path\\": "}}]}}]}\n',
        'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"a.py\\"}"}}]},"finish_reason":"tool_calls"}]}\n',
        'data: {"choices":[],"usage":{"prompt_tokens":120,"completion_tokens":25}}\n',
        "data: [DONE]\n",
    ]
    sleeps: list[float] = []

    def transport(_payload: dict) -> tuple[str, list[str]]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError("transient read timeout")
        return "sse", sse_lines

    prov = OpenAIChatProvider(
        api_base="http://127.0.0.1:18000/v1",
        model="ds-0731",
        max_retries=2,
        transport_fn=transport,
        sleep_fn=sleeps.append,
    )
    resp = prov.complete([{"role": "user", "content": "hi"}], [])
    assert calls["n"] == 2
    assert sleeps == [2.0]
    assert resp.content == "hi "
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "tc1"
    assert resp.tool_calls[0].name == "get_symbols"
    assert json.loads(resp.tool_calls[0].arguments_raw) == {"path": "a.py"}
    assert resp.usage == {"prompt_tokens": 120, "completion_tokens": 25}


def test_anthropic_provider_translation():
    seen: list[dict] = []

    def transport(payload: dict) -> dict:
        seen.append(payload)
        return {
            "content": [
                {"type": "text", "text": "Checking"},
                {"type": "tool_use", "id": "tu_1", "name": "list_files", "input": {"path": "."}},
            ],
            "usage": {"input_tokens": 50, "output_tokens": 12},
            "stop_reason": "tool_use",
        }

    prov = AnthropicMessagesProvider(api_base="http://fake", model="claude", transport_fn=transport)
    resp = prov.complete(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "go"},
        ],
        [{"type": "function", "function": {"name": "list_files", "description": "ls", "parameters": {"type": "object"}}}],
    )
    assert seen[0]["system"] == "sys"
    assert seen[0]["tools"][0]["name"] == "list_files"
    assert resp.tool_calls[0].name == "list_files"
    assert resp.usage == {"prompt_tokens": 50, "completion_tokens": 12}


def test_context_manager_folds_old_reads_and_preserves_recent():
    cm = ContextManager(max_context_chars=1500, keep_recent_turns=2)
    big_read = "[vllm_ascend/hc.py: lines 1-200 of 900]\n" + ("x = 1\n" * 200)
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "brief"},
        {"role": "assistant", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "name": "read_file", "content": big_read},
        {"role": "assistant", "tool_calls": [{"id": "2", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "2", "name": "read_file", "content": "recent-1"},
        {"role": "assistant", "tool_calls": [{"id": "3", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "3", "name": "read_file", "content": "recent-2"},
    ]
    compacted, folded, _total = cm.compact(msgs)
    assert folded == 1
    assert compacted[3]["content"].startswith("[folded read_file:")
    assert compacted[5]["content"] == "recent-1"
    assert compacted[7]["content"] == "recent-2"
    # Original list untouched
    assert msgs[3]["content"] == big_read


def test_tool_runtime_symbols_revert_scope_and_probe(tmp_path: Path):
    ws = tmp_path / "ws"
    (ws / "vllm_ascend").mkdir(parents=True)
    op_file = ws / "vllm_ascend" / "gate.py"
    op_file.write_text(
        "import torch\n\n@triton.jit\ndef _my_kernel(x_ptr, n):\n    pass\n\nclass Helper:\n    def run(self, x):\n        return x\n",
        encoding="utf-8",
    )
    (ws / "README.md").write_text("keep\n", encoding="utf-8")
    _init_git_repo(ws)

    def mock_sandbox(w: Path) -> tuple[int, str]:
        assert (w / ".op_agent" / "_probe.py").exists()
        return 0, "probe_ms=0.123\n"

    cfg_sb = SandboxConfig(mode="mock", lock_file=str(tmp_path / "npu.lock"))
    cfg_gt = GateThresholds(require_real_layout=True)
    from op_agent.backends import get_profile

    sb = SandboxRunner(cfg_sb, cfg_gt, get_profile("ascend-910b"), mock_fn=mock_sandbox)
    rt = OperatorToolRuntime(ws, ["vllm_ascend/"], ".op_agent/verify.py", sandbox=sb)

    sym = rt.execute("get_symbols", {"path": "vllm_ascend/gate.py"})
    assert "@triton.jit def _my_kernel(x_ptr, n)" in sym.output
    assert "class Helper" in sym.output
    assert "def run(self, x)" in sym.output

    # Scope block
    bad = rt.execute("edit_file", {"path": "README.md", "old_text": "keep", "new_text": "bad"})
    assert "out of scope" in bad.output

    # Probe runs and cleans up _probe.py
    pr = rt.execute("run_probe", {"code": "print('probe')"})
    assert pr.phase_hint == PHASE_PROBE
    assert "probe_ms=0.123" in pr.output
    assert not (ws / ".op_agent" / "_probe.py").exists()

    # Edit + revert
    ed = rt.execute("edit_file", {"path": "vllm_ascend/gate.py", "old_text": "return x", "new_text": "return x * 2"})
    assert ed.phase_hint == PHASE_IMPLEMENT
    rv = rt.execute("revert_file", {"path": "vllm_ascend/gate.py"})
    assert "reverted tracked file" in rv.output
    assert "return x\n" in op_file.read_text(encoding="utf-8")


def test_native_agent_engine_phased_fsm_nudge_and_loop(tmp_path: Path):
    ws = tmp_path / "repo"
    (ws / "vllm_ascend").mkdir(parents=True)
    (ws / "vllm_ascend" / "op.py").write_text("SCALE = 1\n", encoding="utf-8")
    _init_git_repo(ws)

    journal_path = tmp_path / "runs" / "events.jsonl"
    cfg = AgentConfig(
        hardware=HardwareConfig(profile="ascend-910b"),
        engine=EngineConfig(name="vllm-ascend", model="Qwen4", allowed_paths=["vllm_ascend/"]),
        codex=CodexConfig(mode="native_loop", max_hypotheses=1, max_inner_iters=2),
        agent_loop=AgentLoopConfig(
            api_base="http://fake", model="ds-0731", triage_max_turns=2, max_tool_turns=12
        ),
        sandbox=SandboxConfig(mode="mock", lock_file=str(tmp_path / "npu.lock")),
        gates=GateThresholds(require_real_layout=True),
        memory=MemoryConfig(root=str(tmp_path / "mem")),
        artifacts_dir=str(tmp_path / "runs"),
    )

    def mock_sandbox(w: Path) -> tuple[int, str]:
        if (w / ".op_agent" / "_probe.py").exists():
            return 0, "baseline=0.50ms\n"
        rep = {
            "real_layout_tested": True,
            "pool_mb": 400.0,
            "cold_l2": True,
            "primary_m": 1,
            "calls_per_tok": 1.0,
            "jit_warnings": 0,
            "cases": [{"m": 1, "cos": 1.0, "max_abs_diff": 0.0, "graph_ok": True,
                       "first_ms": 0.5, "steady_ms": 0.35, "baseline_ms": 0.5}],
        }
        return 0, REPORT_PREFIX + json.dumps(rep)

    sb = SandboxRunner(cfg.sandbox, cfg.gates, cfg.hw, mock_fn=mock_sandbox)
    prov = ScriptedProvider([
        # Turn 1 (TRIAGE): read symbols
        LLMResponse(tool_calls=[ToolCall("t1", "get_symbols", json.dumps({"path": "vllm_ascend/op.py"}))]),
        # Turn 2 (TRIAGE -> budget alert nudge!)
        LLMResponse(tool_calls=[ToolCall("t2", "list_files", json.dumps({"path": "vllm_ascend"}))]),
        # Turn 3 (PROBE)
        LLMResponse(tool_calls=[ToolCall("t3", "run_probe", json.dumps({"code": "print('hi')"}))]),
        # Turn 4 (IMPLEMENT)
        LLMResponse(tool_calls=[
            ToolCall("t4", "edit_file", json.dumps({"path": "vllm_ascend/op.py", "old_text": "SCALE = 1", "new_text": "SCALE = 2"})),
            ToolCall("t5", "write_file", json.dumps({"path": ".op_agent/verify.py", "content": "pass\n"})),
        ]),
        # Turn 5 (VERIFY_REPAIR -> passes all 4 gates -> nudge submit!)
        LLMResponse(tool_calls=[ToolCall("t6", "run_verify", "{}")]),
        # Turn 6 (finish)
        LLMResponse(tool_calls=[ToolCall("t7", "finish", json.dumps({
            "action": "submit", "id": "op-scale2", "op": "op.py", "hypothesis": "2x", "expected": "1.43x"
        }))]),
    ])

    engine = NativeAgentEngine(cfg, provider=prov, sandbox=sb, journal_path=journal_path)
    card_path = tmp_path / "card.json"
    loop = OpAgentLoop(cfg, driver=engine, sandbox=sb, memory=MemoryStore(cfg.memory.root))
    res = loop.run(ws, rsi_card_path=card_path)

    assert res.status == "submitted"
    assert res.card["id"] == "op-scale2"
    assert card_path.exists()
    assert not (ws / ".op_agent").exists()
    assert (ws / "vllm_ascend" / "op.py").read_text(encoding="utf-8") == "SCALE = 2\n"

    # Verify TRIAGE -> PROBE transition nudge was actually injected before Turn 3
    turn3_msgs = prov.calls[2]
    assert any("Hard phase transition -> PROBE" in str(m.get("content") or "") or "Phase budget alert (TRIAGE)" in str(m.get("content") or "") for m in turn3_msgs)
    # Verify ALL 4 GATES PASSED nudge was injected before Turn 6
    turn6_msgs = prov.calls[5]
    assert any("ALL 4 GATES PASSED" in str(m.get("content") or "") for m in turn6_msgs)

    # Verify events.jsonl captured every phase transition
    events = [json.loads(line) for line in journal_path.read_text(encoding="utf-8").splitlines()]
    phases_seen = {e.get("phase") for e in events if e.get("event") == "llm_turn"}
    assert PHASE_TRIAGE in phases_seen
    assert PHASE_PROBE in phases_seen
    assert PHASE_IMPLEMENT in phases_seen
    assert PHASE_VERIFY_REPAIR in phases_seen
