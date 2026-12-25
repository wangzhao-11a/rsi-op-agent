import json
import subprocess
from pathlib import Path

from op_agent.config import AgentConfig, CodexConfig, EngineConfig, GateThresholds, HardwareConfig, MemoryConfig, SandboxConfig
from op_agent.loop import OpAgentLoop
from op_agent.memory import MemoryStore
from op_agent.openai_driver import OpenAIAgentDriver
from op_agent.sandbox import SandboxRunner
from op_agent.verify_templates import REPORT_PREFIX


def _tc(tc_id: str, name: str, args: dict) -> dict:
    return {"id": tc_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _resp(content: str = "", tool_calls: list[dict] | None = None) -> dict:
    msg: dict = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {"choices": [{"message": msg}]}


def test_openai_driver_multiturn_edit_and_finish(tmp_path: Path):
    ws = tmp_path / "ws"
    (ws / "vllm_ascend").mkdir(parents=True)
    (ws / "vllm_ascend" / "op.py").write_text("SCALE = 1\n", encoding="utf-8")

    replies = iter([
        _resp(tool_calls=[_tc("1", "list_files", {"path": "vllm_ascend"})]),
        _resp(tool_calls=[_tc("2", "grep_search", {"pattern": "SCALE", "path": "vllm_ascend"})]),
        _resp(tool_calls=[_tc("3", "read_file", {"path": "vllm_ascend/op.py", "start_line": 1, "end_line": 10})]),
        _resp(tool_calls=[
            _tc("4", "edit_file", {"path": "vllm_ascend/op.py", "old_text": "SCALE = 1", "new_text": "SCALE = 2"}),
            _tc("5", "write_file", {"path": ".op_agent/verify.py", "content": "print('ok')\n"}),
        ]),
        _resp(tool_calls=[_tc("6", "finish", {
            "action": "submit", "id": "scale-2", "op": "op.py", "hypothesis": "double scale", "expected": "2x"
        })]),
    ])
    seen_tool_outputs: list[str] = []

    def fake_post(payload: dict) -> dict:
        for m in payload["messages"]:
            if m.get("role") == "tool" and m["content"] not in seen_tool_outputs:
                seen_tool_outputs.append(m["content"])
        return next(replies)

    cfg = CodexConfig(mode="openai_api", api_base="http://127.0.0.1:18000/v1", model="ds-0731", max_tool_turns=10)
    driver = OpenAIAgentDriver(cfg, ["vllm_ascend/"], ".op_agent/verify.py", post_fn=fake_post)
    reply = driver.propose(ws, "Optimize op.py")

    assert reply.returncode == 0
    assert reply.card["action"] == "submit"
    assert reply.card["id"] == "scale-2"
    assert (ws / "vllm_ascend" / "op.py").read_text(encoding="utf-8") == "SCALE = 2\n"
    assert (ws / ".op_agent" / "verify.py").exists()
    assert any("vllm_ascend/op.py" in s for s in seen_tool_outputs)
    assert any("1: SCALE = 1" in s for s in seen_tool_outputs)


def test_openai_driver_blocks_out_of_scope_and_traversal(tmp_path: Path):
    ws = tmp_path / "ws"
    (ws / "vllm_ascend").mkdir(parents=True)
    (ws / "README.md").write_text("do not touch\n", encoding="utf-8")

    observed: list[str] = []
    replies = iter([
        _resp(tool_calls=[
            _tc("1", "write_file", {"path": "../escape.py", "content": "x"}),
            _tc("2", "write_file", {"path": "README.md", "content": "x"}),
            _tc("3", "edit_file", {"path": "README.md", "old_text": "do not", "new_text": "bad"}),
        ]),
        _resp(tool_calls=[_tc("4", "finish", {"action": "abandon", "reason": "blocked"})]),
    ])

    def fake_post(payload: dict) -> dict:
        if len(payload["messages"]) > 2:
            observed.extend(m["content"] for m in payload["messages"] if m.get("role") == "tool")
        return next(replies)

    cfg = CodexConfig(mode="openai_api", api_base="http://127.0.0.1:18000/v1", model="ds-0731")
    driver = OpenAIAgentDriver(cfg, ["vllm_ascend/"], ".op_agent/verify.py", post_fn=fake_post)
    reply = driver.propose(ws, "Try bad edits")

    assert reply.card["action"] == "abandon"
    assert not (tmp_path / "escape.py").exists()
    assert (ws / "README.md").read_text(encoding="utf-8") == "do not touch\n"
    assert any("escapes workspace" in s for s in observed)
    assert sum("out of scope" in s for s in observed) >= 2


def test_openai_driver_plaintext_json_fallback_and_malformed_args(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    replies = iter([
        _resp(tool_calls=[{"id": "bad1", "type": "function", "function": {"name": "read_file", "arguments": "{bad json"}}]),
        _resp(content='All done.\n{"action": "abandon", "op": "hc", "reason": "saturated"}'),
    ])
    cfg = CodexConfig(mode="openai_api", api_base="http://127.0.0.1:18000/v1", model="ds-0731")
    driver = OpenAIAgentDriver(cfg, ["vllm_ascend/"], ".op_agent/verify.py", post_fn=lambda _: next(replies))
    reply = driver.propose(ws, "Check hc")
    assert reply.returncode == 0
    assert reply.card == {"action": "abandon", "op": "hc", "reason": "saturated"}


def test_loop_integration_with_openai_api_driver(tmp_path: Path):
    ws = tmp_path / "repo"
    (ws / "vllm_ascend").mkdir(parents=True)
    (ws / "vllm_ascend" / "k.py").write_text("V = 1\n", encoding="utf-8")
    subprocess.run(["git", "init", "-b", "main"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=ws, check=True, capture_output=True)

    cfg = AgentConfig(
        hardware=HardwareConfig(profile="ascend-910b"),
        engine=EngineConfig(name="vllm-ascend", model="Qwen4", allowed_paths=["vllm_ascend/"]),
        codex=CodexConfig(mode="openai_api", api_base="http://127.0.0.1:18000/v1", model="ds-0731", max_hypotheses=1, max_inner_iters=2),
        sandbox=SandboxConfig(mode="mock", lock_file=str(tmp_path / "npu.lock")),
        gates=GateThresholds(require_real_layout=True),
        memory=MemoryConfig(root=str(tmp_path / "mem")),
        artifacts_dir=str(tmp_path / "runs"),
    )
    turns = iter([
        _resp(tool_calls=[
            _tc("1", "edit_file", {"path": "vllm_ascend/k.py", "old_text": "V = 1", "new_text": "V = 2"}),
            _tc("2", "write_file", {"path": ".op_agent/verify.py", "content": "pass\n"}),
        ]),
        _resp(tool_calls=[_tc("3", "finish", {"action": "submit", "id": "k-v2", "op": "k", "hypothesis": "faster", "expected": "1.2x"})]),
    ])
    driver = OpenAIAgentDriver(cfg.codex, cfg.engine.allowed_paths, cfg.engine.verify_script_rel, post_fn=lambda _: next(turns))

    def mock_sandbox(_ws: Path) -> tuple[int, str]:
        rep = {
            "real_layout_tested": True,
            "pool_mb": 400.0,
            "cold_l2": True,
            "primary_m": 1,
            "calls_per_tok": 1.0,
            "jit_warnings": 0,
            "cases": [{"m": 1, "cos": 1.0, "max_abs_diff": 0.0, "graph_ok": True,
                       "first_ms": 0.5, "steady_ms": 0.4, "baseline_ms": 0.5}],
        }
        return 0, REPORT_PREFIX + json.dumps(rep)

    card_path = tmp_path / "card.json"
    loop = OpAgentLoop(cfg, driver=driver, sandbox=SandboxRunner(cfg.sandbox, cfg.gates, cfg.hw, mock_fn=mock_sandbox), memory=MemoryStore(cfg.memory.root))
    res = loop.run(ws, rsi_card_path=card_path)
    assert res.status == "submitted"
    assert card_path.exists()
    assert not (ws / ".op_agent").exists()
    assert (ws / "vllm_ascend" / "k.py").read_text(encoding="utf-8") == "V = 2\n"
