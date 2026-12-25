from pathlib import Path

from op_agent.backends import get_profile
from op_agent.config import GateThresholds
from op_agent.sandbox import OVERLAY_EXEC_SOURCE, DeviceLock, evaluate_gates, parse_report_json
from op_agent.verify_templates import REPORT_PREFIX


def _passing_report():
    return {
        "real_layout_tested": True,
        "pool_mb": 120.0,
        "cold_l2": True,
        "primary_m": 1,
        "calls_per_tok": 1.0,
        "jit_warnings": 0,
        "cases": [
            {"m": 1, "cos": 1.0, "max_abs_diff": 0.0, "argmax_match": 1.0, "top2_logp_err": 0.004,
             "graph_ok": True, "first_ms": 1.4, "steady_ms": 1.25, "baseline_ms": 4.38},
            {"m": 8, "cos": 1.0, "max_abs_diff": 0.0, "argmax_match": 1.0, "top2_logp_err": 0.005,
             "graph_ok": True, "first_ms": 1.6, "steady_ms": 1.57, "baseline_ms": 4.41},
        ],
    }


def test_all_four_gates_pass():
    hw = get_profile("gb10-sm121")
    dec = evaluate_gates(_passing_report(), GateThresholds(require_real_layout=True), hw)
    assert dec.passed is True
    assert dec.failed_gates == []
    assert "ALL 4 GATES PASSED" in dec.summary


def test_jit_gate_catches_first_call_spike_and_warning():
    hw = get_profile("gb10-sm121")
    rep = _passing_report()
    rep["cases"][1]["first_ms"] = 183.4  # Triton M%16==0 specialization spike
    dec = evaluate_gates(rep, GateThresholds(), hw)
    assert dec.passed is False
    assert "jit" in dec.failed_gates
    assert dec.fatal_headroom is False

    rep2 = _passing_report()
    dec2 = evaluate_gates(
        rep2, GateThresholds(), hw,
        raw_output="WARNING Triton kernel JIT compilation during inference: _lm_head_q4_coarse_kernel",
    )
    assert "jit" in dec2.failed_gates


def test_speedup_gate_flags_headroom_and_multi_m_regression():
    hw = get_profile("gb10-sm121")
    # Small headroom (like P4: -0.03 ms/tok)
    rep = _passing_report()
    rep["cases"] = [
        {"m": 1, "cos": 1.0, "max_abs_diff": 0.0, "graph_ok": True,
         "first_ms": 1.8, "steady_ms": 1.82, "baseline_ms": 1.85},
    ]
    dec = evaluate_gates(rep, GateThresholds(min_speedup_ratio=1.05, min_tok_delta_ms=0.15), hw)
    assert dec.failed_gates == ["speedup"]
    assert dec.fatal_headroom is True

    # Multi-M regression (like P2v2 at M=8)
    rep2 = _passing_report()
    rep2["cases"][1]["steady_ms"] = 4.65
    rep2["cases"][1]["baseline_ms"] = 4.41
    dec2 = evaluate_gates(rep2, GateThresholds(), hw)
    assert "multi_m_regression" in dec2.failed_gates
    assert dec2.fatal_headroom is False


def test_accuracy_and_graph_gates():
    hw = get_profile("gb10-sm121")
    rep = _passing_report()
    rep["cases"][0]["graph_ok"] = False
    rep["cases"][0]["argmax_match"] = 0.98
    rep["real_layout_tested"] = False
    dec = evaluate_gates(rep, GateThresholds(require_real_layout=True), hw)
    assert "accuracy" in dec.failed_gates
    assert "graph" in dec.failed_gates


def test_parse_report_json():
    out = f"noise line\n{REPORT_PREFIX}" + '{"pool_mb": 100, "cases": []}\n'
    assert parse_report_json(out) == {"pool_mb": 100, "cases": []}


def test_device_lock_mutual_exclusion(tmp_path: Path):
    lock_file = tmp_path / "gpu.lock"
    l1 = DeviceLock(lock_file)
    l2 = DeviceLock(lock_file)
    assert l1.acquire(blocking=False) is True
    assert l2.acquire(blocking=False) is False
    l1.release()
    assert l2.acquire(blocking=False) is True
    l2.release()


def test_overlay_directory_preserves_binaries_and_clears_stale_pyc(tmp_path: Path):
    ns: dict = {}
    exec(compile(OVERLAY_EXEC_SOURCE, "_overlay_exec.py", "exec"), ns)
    overlay_directory = ns["overlay_directory"]

    src = tmp_path / "src_vllm"
    dst = tmp_path / "site_vllm"
    (src / "sub" / "__pycache__").mkdir(parents=True)
    (dst / "sub" / "__pycache__").mkdir(parents=True)

    # New/modified source in workspace + bytecode that must be skipped
    (src / "sub" / "mod.py").write_text("VALUE = 2\n", encoding="utf-8")
    (src / "sub" / "__pycache__" / "mod.cpython-314.pyc").write_bytes(b"src-pyc")
    (src / "sub" / "extra.pyc").write_bytes(b"extra-pyc")

    # Existing site-packages with old source, stale pyc, and compiled .so
    (dst / "sub" / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    stale_pyc = dst / "sub" / "__pycache__" / "mod.cpython-314.pyc"
    stale_pyc.write_bytes(b"stale")
    so_file = dst / "sub" / "_C.so"
    so_file.write_bytes(b"native-binary")

    copied = overlay_directory(src, dst)
    assert copied == ["sub/mod.py"]
    assert (dst / "sub" / "mod.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert not stale_pyc.exists()
    assert so_file.read_bytes() == b"native-binary"
    assert not (dst / "sub" / "extra.pyc").exists()
