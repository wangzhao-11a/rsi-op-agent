import json
import subprocess
from pathlib import Path

from op_agent.__main__ import main
from op_agent.agent_loop import (
    LLMResponse,
    NativeAgentEngine,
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
from op_agent.memory import MemoryStore
from op_agent.sandbox import SandboxRunner
from op_agent.verify_templates import REPORT_PREFIX


def _init_repo(ws: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=ws, check=True, capture_output=True)


def test_hard_phase_masking_and_length_recovery(tmp_path: Path):
    ws = tmp_path / "repo"
    (ws / "vllm_ascend").mkdir(parents=True)
    (ws / "vllm_ascend" / "op.py").write_text("X = 1\n", encoding="utf-8")
    _init_repo(ws)

    seen_tool_sets: list[set[str]] = []

    class RecordingProvider(ScriptedProvider):
        def complete(self, messages, tools):
            seen_tool_sets.append({t["function"]["name"] for t in tools})
            return super().complete(messages, tools)

    def mock_sandbox(w: Path):
        if (w / ".op_agent" / "_probe.py").exists():
            return 0, "ok\n"
        rep = {
            "real_layout_tested": True, "pool_mb": 400.0, "cold_l2": True,
            "primary_m": 1, "calls_per_tok": 1.0, "jit_warnings": 0,
            "cases": [{"m": 1, "cos": 1.0, "max_abs_diff": 0.0, "graph_ok": True,
                       "first_ms": 0.4, "steady_ms": 0.3, "baseline_ms": 0.5}],
        }
        return 0, REPORT_PREFIX + json.dumps(rep)

    cfg = AgentConfig(
        hardware=HardwareConfig(profile="ascend-910b"),
        engine=EngineConfig(name="vllm-ascend", model="Qwen4", allowed_paths=["vllm_ascend/"]),
        codex=CodexConfig(mode="native_loop", max_hypotheses=1, max_inner_iters=2),
        agent_loop=AgentLoopConfig(
            api_base="http://fake", model="ds",
            triage_max_turns=1, probe_max_turns=1, implement_max_turns=4, verify_max_turns=4,
            hard_phase_mask=True,
        ),
        sandbox=SandboxConfig(mode="mock", lock_file=str(tmp_path / "npu.lock")),
        memory=MemoryConfig(root=str(tmp_path / "mem")),
        artifacts_dir=str(tmp_path / "runs"),
    )
    sb = SandboxRunner(cfg.sandbox, cfg.gates, cfg.hw, mock_fn=mock_sandbox)
    prov = RecordingProvider([
        # Turn 1: TRIAGE -> hits budget -> hard advance to PROBE
        LLMResponse(tool_calls=[ToolCall("1", "list_files", "{}")]),
        # Turn 2: PROBE (get_symbols/list_files masked out) -> hits budget -> hard advance to IMPLEMENT
        LLMResponse(tool_calls=[ToolCall("2", "run_probe", json.dumps({"code": "print(1)"}))]),
        # Turn 3: IMPLEMENT turn 0 -> hallucinates masked grep_search (MUST be blocked!)
        LLMResponse(tool_calls=[ToolCall("2b", "grep_search", json.dumps({"pattern": "X"}))]),
        # Turn 4: IMPLEMENT turn 1 -> read_file still allowed, simulated length truncation -> recover!
        LLMResponse(tool_calls=[ToolCall("2c", "read_file", json.dumps({"path": "vllm_ascend/op.py"}))]),
        LLMResponse(content="thinking...", tool_calls=[], finish_reason="length"),
        # Turn 6: IMPLEMENT phase_turns>=2 (read_file now masked out too!) -> edit + write verify
        LLMResponse(tool_calls=[
            ToolCall("3", "edit_file", json.dumps({"path": "vllm_ascend/op.py", "old_text": "X = 1", "new_text": "X = 2"})),
            ToolCall("4", "write_file", json.dumps({"path": ".op_agent/verify.py", "content": "pass\n"})),
        ]),
        # Turn 7: run_verify passes -> force finish-only!
        LLMResponse(tool_calls=[ToolCall("5", "run_verify", "{}")]),
        # Turn 8: ONLY `finish` tool available!
        LLMResponse(tool_calls=[ToolCall("6", "finish", json.dumps({
            "action": "submit", "id": "x2", "op": "op", "cited_memory_ids": ["dep-123"]
        }))]),
    ])
    eng = NativeAgentEngine(cfg, provider=prov, sandbox=sb)
    reply = eng.propose(ws, "Go")
    assert reply.returncode == 0
    assert reply.card["cited_memory_ids"] == ["dep-123"]
    assert "get_symbols" in seen_tool_sets[0]
    assert "get_symbols" not in seen_tool_sets[1]
    assert "run_probe" not in seen_tool_sets[2]
    assert "read_file" in seen_tool_sets[2]
    assert "read_file" not in seen_tool_sets[5]
    assert seen_tool_sets[7] == {"finish"}
    # Verify execution-side block rejected hallucinated grep_search
    assert any("tool 'grep_search' is disabled in phase IMPLEMENT" in str(m.get("content") or "") for m in prov.calls[3])


def test_memory_kinds_attribution_and_demotion(tmp_path: Path):
    store = MemoryStore(tmp_path / "mem")
    scope = {"soc": "ascend-910b", "engine": "vllm-ascend", "model": "Q4", "op": "hc"}
    dep = store.add("dependency", scope, "Triton 3.6 requires do_not_specialize on dynamic rows.")
    peer = store.add("peer", scope, "Two-stage lm_head pattern from GB10.")
    bad_rec = store.add("recipe", scope, "Bad heuristic that keeps failing.")
    assert dep and dep["id"].startswith("dep-")
    assert peer and peer["id"].startswith("peer-")
    assert bad_rec

    store.record_attribution([dep["id"]], "win", op="hc")
    store.record_attribution([bad_rec["id"], bad_rec["id"], bad_rec["id"]], "loss", op="hc")
    md = store.render_markdown(scope)
    assert "依赖版本边界" in md
    assert "跨后端可迁移技法" in md
    assert "(wins=1/1)" in md
    # Repeatedly losing non-failure recipe is demoted out of active query/render
    assert "Bad heuristic" not in md


def test_doctor_and_dashboard_cli(tmp_path: Path, capsys):
    ws = tmp_path / "repo"
    (ws / "vllm_ascend").mkdir(parents=True)
    (ws / "vllm_ascend" / "__init__.py").write_text("", encoding="utf-8")
    _init_repo(ws)

    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    (runs_dir / "events.jsonl").write_text(
        json.dumps({"ts": "2026-12-25T00:00:00+00:00", "event": "llm_turn", "phase": "TRIAGE", "turn": 1,
                    "dt_s": 5.2, "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
                    "ctx_chars": 4000, "folded": 0, "allowed_tools": 9, "tools": ["get_symbols"]}) + "\n"
        + json.dumps({"ts": "2026-12-25T00:00:05+00:00", "event": "phase_transition",
                      "from_phase": "TRIAGE", "to_phase": "PROBE", "turn": 1, "reason": "budget"}) + "\n",
        encoding="utf-8",
    )
    (runs_dir / "inner-trajectory-20261225.json").write_text(
        json.dumps({"status": "submitted", "steps": 1, "card": {"id": "c1", "cited_memory_ids": ["dep-1"]},
                    "gate_decision": {"summary": "ALL 4 GATES PASSED"}}),
        encoding="utf-8",
    )
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({"n": 1, "id": "c1", "verdict": "improve", "stage": "主负载",
                                  "primary": {"e2e": {"ratio": 0.94}}, "l1": {"real": 0, "max_drift": 0.1},
                                  "reason": "-6%"}) + "\n", encoding="utf-8")

    cfg_path = tmp_path / "cfg.toml"
    cfg_path.write_text(f"""
artifacts_dir = {json.dumps(str(runs_dir))}
[hardware]
profile = "ascend-910b"
[engine]
name = "vllm-ascend"
model = "Q4"
allowed_paths = ["vllm_ascend/"]
[codex]
mode = "replay"
[sandbox]
mode = "mock"
lock_file = {json.dumps(str(tmp_path / "npu.lock"))}
[memory]
root = {json.dumps(str(tmp_path / "mem"))}
""", encoding="utf-8")

    assert main(["doctor", "--config", str(cfg_path), "--workspace", str(ws), "--json"]) == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert doc_out["passed"] is True

    dash_html = tmp_path / "dashboard.html"
    assert main(["dashboard", "--runs-dir", str(runs_dir), "--ledger", str(ledger), "--out", str(dash_html)]) == 0
    content = dash_html.read_text(encoding="utf-8")
    assert "rsi-op-agent Case Trace Dashboard" in content
    assert "TRIAGE" in content and "PROBE" in content
    assert "ALL 4 GATES PASSED" in content
    assert "0.940x" in content
