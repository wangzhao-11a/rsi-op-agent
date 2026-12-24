import json
from pathlib import Path

from op_agent.memory import MemoryStore, ingest_rsi_ledger, seed_gb10_qwen4


def test_scope_isolation_and_dedup(tmp_path: Path):
    store = MemoryStore(tmp_path / "mem")
    gb10 = {"soc": "gb10-sm121", "engine": "vllm", "model": "Qwen4-35B-A3B-FP8", "op": "lm_head"}
    asc = {"soc": "ascend-910b", "engine": "vllm-ascend", "model": "Qwen4-35B-A3B-FP8", "op": "lm_head"}

    r1 = store.add("fact", gb10, "GB10 sustained BW is 250 GB/s")
    r2 = store.add("fact", gb10, "GB10 sustained BW is 250 GB/s")
    assert r1 is not None and r2 is None  # deduplicated

    store.add("failure", asc, "Ascend-only failure")

    q_gb10 = store.query(gb10)
    assert len(q_gb10["fact"]) == 1
    assert len(q_gb10["failure"]) == 0  # Ascend failure must NOT leak into GB10!

    q_asc = store.query(asc)
    assert len(q_asc["fact"]) == 0
    assert len(q_asc["failure"]) == 1


def test_ingest_rsi_ledger_and_gb10_seed(tmp_path: Path):
    store = MemoryStore(tmp_path / "mem")
    ledger = tmp_path / "20261222-test" / "ledger.jsonl"
    ledger.parent.mkdir(parents=True)
    rows = [
        {
            "n": 1, "id": "P1-moe", "commit": "aaa111", "verdict": "improve",
            "stage": "主负载", "reason": "e2e 0.92x", "changed": ["deep_gemm_moe.py"],
            "primary": {"e2e": {"ratio": 0.92}}, "l1": {"real": 0, "max_drift": 0.32},
        },
        {
            "n": 2, "id": "P3r-router", "commit": "bbb222", "verdict": "rejected",
            "stage": "正确性", "reason": "1 条回放与基线实质分叉", "changed": ["low_latency_gemm.py"],
            "l1": {"real": 1, "max_drift": 0.323},
        },
    ]
    ledger.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    scope = {"soc": "gb10-sm121", "engine": "vllm", "model": "Qwen4-35B-A3B-FP8", "op": ""}
    c1 = ingest_rsi_ledger(store, ledger, scope)
    c2 = ingest_rsi_ledger(store, ledger, scope)  # idempotent
    assert c1 == {"facts": 0, "failures": 1, "recipes": 1}
    assert c2 == {"facts": 0, "failures": 0, "recipes": 0}

    seeded = seed_gb10_qwen4(store)
    assert seeded["fact"] >= 4 and seeded["failure"] >= 4 and seeded["recipe"] >= 3
    md = store.render_markdown(scope)
    assert "P3r-router" in md
    assert "shared_down" in md
