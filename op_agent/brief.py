"""Structured brief builder feeding outer RSI brief, Roofline, memory, and gate failures to Codex."""
from __future__ import annotations

from .backends import HardwareProfile
from .config import AgentConfig
from .sandbox import GateDecision


def render_inner_brief(
    cfg: AgentConfig,
    hw: HardwareProfile,
    outer_brief: str,
    roofline_md: str,
    memory_md: str,
    hypothesis_idx: int,
    inner_iter: int,
    last_decision: GateDecision | None = None,
    last_diff_stat: str = "",
    prior_attempts: list[str] | None = None,
) -> str:
    allowed = "、".join(f"`{p}`" for p in cfg.engine.allowed_paths)
    bs_list = ", ".join(str(m) for m in cfg.gates.required_batch_sizes)
    lines: list[str] = [
        "# 自主算子优化内层任务书（rsi-op-agent）",
        "",
        f"- 硬件后端：`{hw.name}`（{hw.arch}，L2 `{hw.l2_mb:.0f} MB`，规格带宽 `{hw.spec_bw_gbps:.0f} GB/s`，持续带宽 `{hw.sustained_bw_gbps:.0f} GB/s`，冷池要求 `≥ {hw.cold_pool_mb:.0f} MB`，图 API `{hw.graph_api}`）",
        f"- 目标引擎/模型：`{cfg.engine.name}` / `{cfg.engine.model}`",
        f"- 当前进度：假设 **#{hypothesis_idx}/{cfg.codex.max_hypotheses}**，内层迭代 **#{inner_iter}/{cfg.codex.max_inner_iters}**",
        "",
    ]

    if outer_brief.strip():
        lines += ["## 外层裁判任务书（来自 rsi-infra-mini）", "", outer_brief.strip(), ""]

    if roofline_md.strip():
        lines += [roofline_md.strip(), ""]

    if memory_md.strip():
        lines += [memory_md.strip(), ""]

    if prior_attempts:
        lines += ["## 本次调用已尝试并放弃的方向", ""]
        for item in prior_attempts:
            lines.append(f"- {item}")
        lines.append("")

    lines += [
        "## 内层工程契约与 4 道硬门控",
        "",
        f"1. **路径白名单**：只能修改 {allowed} 下的引擎源码，以及临时自检脚本 `{cfg.engine.verify_script_rel}`（交卷前外层会自动删除 `.op_agent/`）。",
        f"2. **编写自检脚本 `{cfg.engine.verify_script_rel}`**：可 `import op_agent_harness`（只读挂载），"
        f"覆盖 `M ∈ [{bs_list}]`，最后调用 `op_agent_harness.emit_report(result)` 输出单行 JSON。",
        "   `op_agent_harness` 可用函数（无需搜索文件系统）：",
        "   - `emit_report(report: dict) -> None`",
        "   - `make_cold_pool(shape, dtype, min_mb: float = 96.0, scale: float = 0.02) -> (list[Tensor], float_pool_mb)`",
        "   - `check_accuracy_tensors(ref, out, tol_cos=0.99999, check_lm_head_top2=False) -> dict`",
        "   - `check_cuda_graph_exact(eager_out, capture_fn) -> bool`（会先 warmup 再捕获、清零输出后 replay 校验逐位相等）",
        "   - `bench_cold_pool_cuda_graph(fns, warmup=3, rep=15) -> float`（返回**微秒 us**）",
        "   报告 JSON 契约（`first_ms` / `steady_ms` / `baseline_ms` 单位均为**毫秒 ms**；注意 `op_agent_harness.bench_cold_pool_cuda_graph()` 返回的是**微秒 us**，必须 `/ 1000.0`）：",
        "   ```json",
        "   {",
        '     "real_layout_tested": true,',
        '     "pool_mb": 100.0,',
        '     "primary_m": 1,',
        '     "calls_per_tok": 1.0,',
        '     "jit_warnings": 0,',
        '     "cases": [',
        '       {"m": 1, "cos": 1.0, "max_abs_diff": 0.0, "graph_ok": true, "first_ms": 0.05, "steady_ms": 0.02, "baseline_ms": 0.04}',
        "     ]",
        "   }",
        "   ```",
        "   若为 `lm_head`，每个 case 另加 `\"argmax_match\"` 与 `\"top2_logp_err\"`。",
        "3. **必须全部通过 4 道硬门控才允许提交给外层裁判**：",
        f"   - **精度门控**：`cos ≥ {cfg.gates.min_cos}`、`max_abs_diff ≤ {cfg.gates.max_abs_diff}`、若为 `lm_head` 需 `argmax_match == 1.0` 且 `top2_logp_err ≤ {cfg.gates.max_top2_logp_err}`；必须测真实张量布局（非连续 stride + 边界 dummy `-1`）。",
        f"   - **图模式门控**：`require_graph = {cfg.gates.require_graph}`，确保 `{hw.graph_api}` 捕获与 replay 逐位一致。",
        f"   - **零推理期 JIT 门控**：`jit_warnings == 0`，且预热后每个 `M` 的 `first_ms ≤ max({cfg.gates.max_first_ms_abs}, steady_ms × {cfg.gates.max_first_to_steady_ratio})`（注意 `M % 16 == 0` 等 Triton 整除特化）。",
        f"   - **冷 L2 收益与多档并发不退化**：权重池 `≥ {hw.cold_pool_mb:.0f} MB`，主档 `speedup ≥ {cfg.gates.min_speedup_ratio}x` 或 `tok_delta_ms ≥ {cfg.gates.min_tok_delta_ms} ms/tok`，且**没有任何一档 `M` 相对基线慢于 `{cfg.gates.max_regression_ratio}x`**。",
        "",
    ]

    if last_decision is not None:
        lines += [
            "## 上一轮内层自检失败诊断（请针对性修复！）",
            "",
            f"- 结论：`{last_decision.summary}`",
            f"- 未通过门控：`{', '.join(last_decision.failed_gates)}`",
            f"- 修复指引：{last_decision.repair_hint}",
        ]
        if last_diff_stat.strip():
            lines += ["", "当前工作区 `git diff --stat`：", "```text", last_diff_stat.strip(), "```"]
        if last_decision.raw_output.strip():
            lines += ["", "沙箱输出尾部：", "```text", last_decision.raw_output.strip()[-1800:], "```"]
        lines.append("")

    lines += [
        "## 回复格式",
        "",
        "改完引擎代码和 `.op_agent/verify.py` 后，在回复末尾输出一个 JSON：",
        '```json',
        '{"action": "submit", "id": "short-name", "op": "target_op", "hypothesis": "改了什么、预期为什么更快", "expected": "预期主指标变化", "cited_memory_ids": ["fct-...", "rcp-..."]}',
        '```',
        "如果确认无值得优化的空间或已撞物理带宽墙，不要改文件并输出：",
        '```json',
        '{"action": "abandon", "op": "target_op", "reason": "放弃原因", "cited_memory_ids": []}',
        '```',
        "",
    ]
    return "\n".join(lines)
