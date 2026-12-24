import json
import subprocess
from pathlib import Path

from op_agent.codex import CodexReply, ReplayCodexDriver
from op_agent.config import AgentConfig, CodexConfig, EngineConfig, GateThresholds, SandboxConfig
from op_agent.loop import OpAgentLoop
from op_agent.memory import MemoryStore
from op_agent.sandbox import SandboxRunner
from op_agent.verify_templates import REPORT_PREFIX


def _init_repo(tmp_path: Path) -> Path:
    ws = tmp_path / "engine"
    (ws / "vllm").mkdir(parents=True)
    (ws / "vllm" / "op.py").write_text("VALUE = 1\n", encoding="utf-8")
    (ws / "server.py").write_text("PORT = 8000\n", encoding="utf-8")
    subprocess.run(["git", "init", "-b", "main"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=ws, check=True)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-m", "baseline"], cwd=ws, check=True, capture_output=True)
    return ws


def _make_cfg(tmp_path: Path, max_h: int = 3, max_it: int = 3) -> AgentConfig:
    return AgentConfig(
        engine=EngineConfig(name="vllm", model="Qwen4-35B-A3B-FP8", allowed_paths=["vllm/"]),
        codex=CodexConfig(mode="replay", max_hypotheses=max_h, max_inner_iters=max_it),
        sandbox=SandboxConfig(mode="mock", lock_file=str(tmp_path / "dev.lock")),
        gates=GateThresholds(min_speedup_ratio=1.05, min_tok_delta_ms=0.10),
        artifacts_dir=str(tmp_path / "runs"),
    )


def _emit(report: dict) -> tuple[int, str]:
    return 0, REPORT_PREFIX + json.dumps(report)


def test_jit_spike_triggers_inner_repair_then_submits_clean_diff(tmp_path: Path):
    ws = _init_repo(tmp_path)
    cfg = _make_cfg(tmp_path)
    mem = MemoryStore(tmp_path / "mem")
    card_path = tmp_path / "rsi_card.json"

    def step1_edit_no_prewarm(w: Path, _brief: str) -> CodexReply:
        (w / "vllm" / "op.py").write_text("VALUE = 2  # no prewarm\n", encoding="utf-8")
        (w / ".op_agent").mkdir(exist_ok=True)
        (w / ".op_agent" / "verify.py").write_text("print('v1')\n", encoding="utf-8")
        return CodexReply(0, "", card={"action": "submit", "id": "p2-lmhead", "op": "lm_head", "hypothesis": "q4"})

    def step2_fix_prewarm(w: Path, brief_text: str) -> CodexReply:
        assert "jit" in brief_text.lower()
        assert "183.4" in brief_text
        (w / "vllm" / "op.py").write_text("VALUE = 2  # prewarmed\n", encoding="utf-8")
        return CodexReply(0, "", card={"action": "submit", "id": "p2v3-lmhead", "op": "lm_head", "hypothesis": "q4+prewarm"})

    driver = ReplayCodexDriver([step1_edit_no_prewarm, step2_fix_prewarm])
    calls = {"n": 0}

    def mock_sandbox(_w: Path):
        calls["n"] += 1
        first_ms = 183.4 if calls["n"] == 1 else 1.7
        return _emit({
            "real_layout_tested": True, "pool_mb": 120.0, "cold_l2": True, "primary_m": 1, "calls_per_tok": 1.0,
            "jit_warnings": 0,
            "cases": [
                {"m": 1, "cos": 1.0, "max_abs_diff": 0.0, "graph_ok": True, "first_ms": 1.4, "steady_ms": 1.25, "baseline_ms": 4.38},
                {"m": 16, "cos": 1.0, "max_abs_diff": 0.0, "graph_ok": True, "first_ms": first_ms, "steady_ms": 1.68, "baseline_ms": 4.47},
            ],
        })

    sandbox = SandboxRunner(cfg.sandbox, cfg.gates, cfg.hw, mock_fn=mock_sandbox)
    res = OpAgentLoop(cfg, driver=driver, sandbox=sandbox, memory=mem).run(ws, rsi_card_path=card_path)

    assert res.status == "submitted"
    assert len(res.trajectory) == 2
    assert not (ws / ".op_agent").exists()  # temporary verify dir MUST be cleaned!
    assert "prewarmed" in (ws / "vllm" / "op.py").read_text(encoding="utf-8")
    card = json.loads(card_path.read_text(encoding="utf-8"))
    assert card["id"] == "p2v3-lmhead"


def test_headroom_dead_end_abandons_records_memory_and_switches_hypothesis(tmp_path: Path):
    ws = _init_repo(tmp_path)
    cfg = _make_cfg(tmp_path)
    mem = MemoryStore(tmp_path / "mem")

    def h1_dead_end(w: Path, _brief: str) -> CodexReply:
        (w / "vllm" / "op.py").write_text("VALUE = 99  # hc tiny gain\n", encoding="utf-8")
        (w / ".op_agent").mkdir(exist_ok=True)
        (w / ".op_agent" / "verify.py").write_text("print('h1')\n", encoding="utf-8")
        return CodexReply(0, "", card={"action": "submit", "id": "p4-hc", "op": "hc_up", "hypothesis": "tiny"})

    def h2_winner(w: Path, brief_text: str) -> CodexReply:
        # Memory from h1 failure must appear in h2's brief!
        assert "hc_up" in brief_text
        assert "VALUE = 1" in (w / "vllm" / "op.py").read_text(encoding="utf-8")  # workspace was reset!
        (w / "vllm" / "op.py").write_text("VALUE = 42  # real win\n", encoding="utf-8")
        (w / ".op_agent").mkdir(exist_ok=True)
        (w / ".op_agent" / "verify.py").write_text("print('h2')\n", encoding="utf-8")
        return CodexReply(0, "", card={"action": "submit", "id": "p3-gateup", "op": "shared_gate_up", "hypothesis": "win"})

    calls = {"n": 0}

    def mock_sandbox(_w: Path):
        calls["n"] += 1
        if calls["n"] == 1:
            return _emit({
                "pool_mb": 120.0, "cold_l2": True, "primary_m": 1, "calls_per_tok": 1.0,
                "cases": [{"m": 1, "cos": 1.0, "max_abs_diff": 0.0, "graph_ok": True,
                           "first_ms": 1.8, "steady_ms": 1.84, "baseline_ms": 1.85}],
            })
        return _emit({
            "pool_mb": 120.0, "cold_l2": True, "primary_m": 1, "calls_per_tok": 40.0,
            "cases": [{"m": 1, "cos": 1.0, "max_abs_diff": 0.0, "graph_ok": True,
                       "first_ms": 0.02, "steady_ms": 0.017, "baseline_ms": 0.028}],
        })

    res = OpAgentLoop(
        cfg,
        driver=ReplayCodexDriver([h1_dead_end, h2_winner]),
        sandbox=SandboxRunner(cfg.sandbox, cfg.gates, cfg.hw, mock_fn=mock_sandbox),
        memory=mem,
    ).run(ws)

    assert res.status == "submitted"
    assert res.card["id"] == "p3-gateup"
    assert len(mem.load_kind("failure")) == 1
    assert "hc_up" in mem.load_kind("failure")[0]["scope"]["op"]


def test_scope_violation_reverted_and_ledger_ingested(tmp_path: Path):
    ws = _init_repo(tmp_path)
    cfg = _make_cfg(tmp_path)
    mem = MemoryStore(tmp_path / "mem")
    ledger = tmp_path / "run" / "ledger.jsonl"
    ledger.parent.mkdir()
    ledger.write_text(json.dumps({
        "n": 1, "id": "bad-router", "commit": "deadbeef", "verdict": "rejected",
        "stage": "正确性", "reason": "real=1", "changed": ["vllm/router.py"],
        "l1": {"real": 1, "max_drift": 0.35},
    }), encoding="utf-8")
    ctx = tmp_path / "ctx.json"
    ctx.write_text(json.dumps({"ledger": str(ledger)}), encoding="utf-8")
    outer_brief = tmp_path / "brief.md"
    outer_brief.write_text("OUTER_RULE_MARKER\n", encoding="utf-8")

    def s1_oob(w: Path, brief_text: str) -> CodexReply:
        assert "OUTER_RULE_MARKER" in brief_text
        assert "bad-router" in brief_text  # ingested automatically from RSI_CONTEXT!
        (w / "server.py").write_text("PORT = 9999\n", encoding="utf-8")
        (w / "vllm" / "op.py").write_text("VALUE = 3\n", encoding="utf-8")
        (w / ".op_agent").mkdir(exist_ok=True)
        (w / ".op_agent" / "verify.py").write_text("pass\n", encoding="utf-8")
        return CodexReply(0, "", card={"action": "submit", "id": "s1"})

    def s2_fixed(w: Path, brief_text: str) -> CodexReply:
        assert "server.py" in brief_text
        assert "PORT = 8000" in (w / "server.py").read_text(encoding="utf-8")  # reverted!
        return CodexReply(0, "", card={"action": "submit", "id": "s2"})

    def mock_sandbox(_w: Path):
        return _emit({
            "pool_mb": 120.0, "cold_l2": True, "primary_m": 1, "calls_per_tok": 1.0,
            "cases": [{"m": 1, "cos": 1.0, "max_abs_diff": 0.0, "graph_ok": True,
                       "first_ms": 1.2, "steady_ms": 1.0, "baseline_ms": 2.0}],
        })

    res = OpAgentLoop(
        cfg,
        driver=ReplayCodexDriver([s1_oob, s2_fixed]),
        sandbox=SandboxRunner(cfg.sandbox, cfg.gates, cfg.hw, mock_fn=mock_sandbox),
        memory=mem,
    ).run(ws, rsi_brief_path=outer_brief, rsi_context_path=ctx)

    assert res.status == "submitted"
    assert res.ingested["failures"] == 1
    assert "PORT = 8000" in (ws / "server.py").read_text(encoding="utf-8")
