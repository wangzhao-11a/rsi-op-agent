from op_agent.backends import get_profile
from op_agent.profiler import analyze_trace_events, render_roofline_markdown


def test_multistream_sweep_line_and_roofline():
    hw = get_profile("gb10-sm121")
    # Build two steady-state steps bracketed by _lm_head_ anchor calls
    events = [
        {"cat": "kernel", "ph": "X", "ts": 0, "dur": 1000, "tid": 7, "name": "_lm_head_q4_coarse_kernel"},
        # Step 1 (sliced):
        # stream 3966: P1 MoE 1000..5000 (4ms)
        {"cat": "kernel", "ph": "X", "ts": 1000, "dur": 4000, "tid": 3966, "name": "_gb10_fp8_moe_w1_silu_kernel"},
        # stream 3967: gemvx overlaps 2000..4000 (2ms)
        {"cat": "kernel", "ph": "X", "ts": 2000, "dur": 2000, "tid": 3967, "name": "internal::gemvx::kernel"},
        # stream 7: skinny_gemm solo 5000..9000 (4ms)
        {"cat": "kernel", "ph": "X", "ts": 5000, "dur": 4000, "tid": 7, "name": "CuteSkinnyGemm"},
        # gap 9000..10000 (1ms)
        {"cat": "kernel", "ph": "X", "ts": 10000, "dur": 1000, "tid": 7, "name": "_lm_head_q4_coarse_kernel"},
    ]
    # Add an earlier anchor so skip_steps=2 still picks a valid slice cleanly
    rep = analyze_trace_events(
        events,
        hw=hw,
        anchor_regex=r"_lm_head_",
        op_bytes_mb={"CuteDSL_skinny_gemm": 950.0, "P1_fp8_moe": 500.0},
        saturation_pct=85.0,
    )
    assert rep.step_mode is True
    assert round(rep.span_ms, 2) == 10.0
    assert round(rep.union_ms, 2) == 9.0
    assert round(rep.dur_sum_ms, 2) == 11.0
    assert round(rep.gap_ms, 2) == 1.0
    assert rep.overlap_ratio > 1.2

    by_name = {c.name: c for c in rep.categories}
    assert round(by_name["P1_fp8_moe"].solo_ms, 2) == 2.0
    assert round(by_name["P1_fp8_moe"].ovlp_ms, 2) == 1.0
    assert round(by_name["cuBLASLt_gemvx"].solo_ms, 2) == 0.0
    assert round(by_name["cuBLASLt_gemvx"].ovlp_ms, 2) == 1.0
    # CuteDSL: 950 MB / 4 ms = 237.5 GB/s -> 95% of 250 GB/s -> SATURATED
    assert by_name["CuteDSL_skinny_gemm"].saturated is True
    # P1: 500 MB / 4 ms = 125 GB/s -> 50% -> NOT saturated
    assert by_name["P1_fp8_moe"].saturated is False

    md = render_roofline_markdown(rep)
    assert "overlap_ratio = 1.222" in md
    assert "SATURATED（跳过）" in md


def test_slice_decode_step_deduplicates_close_anchor_subkernels():
    hw = get_profile("gb10-sm121")
    # Simulate coarse + rescore inside the same _lm_head_ call (~1.2 ms start-to-start, like real profile3)
    events = [
        {"cat": "kernel", "ph": "X", "ts": 0, "dur": 1185, "tid": 7, "name": "_lm_head_q4_coarse_kernel"},
        {"cat": "kernel", "ph": "X", "ts": 1233, "dur": 22, "tid": 7, "name": "_lm_head_bf16_rescore_kernel"},
        {"cat": "kernel", "ph": "X", "ts": 1300, "dur": 20000, "tid": 7, "name": "CuteSkinnyGemm"},
        {"cat": "kernel", "ph": "X", "ts": 23000, "dur": 1094, "tid": 7, "name": "_lm_head_q4_coarse_kernel"},
        {"cat": "kernel", "ph": "X", "ts": 24140, "dur": 11, "tid": 7, "name": "_lm_head_bf16_rescore_kernel"},
    ]
    rep = analyze_trace_events(events, hw=hw, anchor_regex=r"_lm_head_")
    assert rep.step_mode is True
    assert rep.span_ms > 20.0
    assert any(c.name == "CuteDSL_skinny_gemm" for c in rep.categories)
