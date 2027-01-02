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
    step_budget: dict | None = None,
) -> str:
    allowed = "、".join(f"`{p}`" for p in cfg.engine.allowed_paths)
    bs_list = ", ".join(str(m) for m in cfg.gates.required_batch_sizes)
    lines: list[str] = [
        "# 自主推理性能优化内层任务书（rsi-op-agent）",
        "",
        f"- 硬件后端：`{hw.name}`（{hw.arch}，L2 `{hw.l2_mb:.0f} MB`，规格带宽 `{hw.spec_bw_gbps:.0f} GB/s`，持续带宽 `{hw.sustained_bw_gbps:.0f} GB/s`，冷池要求 `≥ {hw.cold_pool_mb:.0f} MB`，图 API `{hw.graph_api}`）",
        f"- 目标引擎/模型：`{cfg.engine.name}` / `{cfg.engine.model}`",
        f"- 当前进度：假设 **#{hypothesis_idx}/{cfg.codex.max_hypotheses}**，内层迭代 **#{inner_iter}/{cfg.codex.max_inner_iters}**",
        "",
    ]

    if cfg.profiler.trace_path:
        lines += [
            "- 原始 trace 可通过 `query_trace` 工具自主钻取（`summary` / `top_gaps` / `gap_context` / `top_kernels` / `search_events` / `callers_of` / `children_of` / `amdahl_check`），请基于实测证据自行判断瓶颈类型。",
            "",
        ]
    eff_min_delta = max(
        cfg.gates.min_tok_delta_ms,
        float((step_budget or {}).get("effective_min_delta_ms") or 0.0),
    )
    req_gain_pct = max(
        cfg.gates.min_step_gain_pct,
        float((step_budget or {}).get("required_gain_pct") or 0.0),
    )
    if step_budget or cfg.gates.enforce_step_impact or cfg.gates.require_trace_amdahl:
        tpot_s = (
            f"当前主负载基线 TPOT=`{step_budget['base_tpot_ms']:.2f} ms/tok`"
            if (step_budget and step_budget.get("base_tpot_ms"))
            else "基线整步耗时"
        )
        tol_s = (
            f"，外层噪声容差≈`{step_budget['outer_tol_pct']:.2f}%`"
            if (step_budget and step_budget.get("outer_tol_pct"))
            else ""
        )
        lines += [
            f"- **整步收益与 Amdahl 上界硬门槛**：{tpot_s}{tol_s}；要求有效整步节省 **`≥ {eff_min_delta:.2f} ms/tok`**"
            + (f" 且 Trace Amdahl 理论收益上界 **`≥ {req_gain_pct:.1f}%`**" if req_gain_pct > 0 else "")
            + "。**只允许框架源码（`framework_patch`）或算子核函数（`operator_kernel`）优化，严禁改配置参数/启动脚本，严禁提交低于整步门槛的碎片微优化。**",
            "- **弥散型主机瓶颈与上游只读路径原则**：若 trace 显示高 Host 空闲且高占比容器函数（墙钟占比 `≥ 15%`）由大量细碎小算子/Python 调度组成，**不要**因为单个叶子算子不足整步门槛就放弃——应对整个热容器函数/子流水线做整体合并优化（消除重复分配、拷贝、dtype 转换与同步，或用预分配缓冲区/向量化/融合核函数替换整段小算子序列），并在 `verify.py` 中将 `target_symbol` 指向该容器函数；若热点被调函数位于 `allowed_paths` 之外的上游只读包，可在 `allowed_paths` 内通过子类覆写、调用点替换或后端特化快路径实现等价加速。",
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
        "## 内层工程契约与双模式客观门控",
        "",
        f"1. **路径白名单**：只能修改 {allowed} 下的引擎源码，以及临时自检脚本 `{cfg.engine.verify_script_rel}`（交卷前外层会自动删除 `.op_agent/`）。",
        f"2. **编写自检脚本 `{cfg.engine.verify_script_rel}`**：可 `import op_agent_harness`（只读挂载），"
        "最后调用 `op_agent_harness.emit_report(result)` 输出单行 JSON。",
        "   `op_agent_harness` 可用函数（无需搜索文件系统）：",
        "   - `emit_report(report: dict) -> None`",
        "   - `make_cold_pool(shape, dtype, min_mb: float = 96.0, scale: float = 0.02) -> (list[Tensor], float_pool_mb)`",
        "   - `check_accuracy_tensors(ref, out, tol_cos=0.99999, check_lm_head_top2=False) -> dict`",
        "   - `check_cuda_graph_exact(eager_out, capture_fn) -> bool`（alias: `check_graph_exact`）",
        "   - `bench_cold_pool_cuda_graph(fns, warmup=3, rep=15) -> float`（alias: `bench_cold_pool_graph`，返回**微秒 us**）",
        "   - `bench_host_wall(fn, warmup=3, rep=15, sync_after=True) -> float`（返回端到端 host 墙钟**微秒 us**）",
        "   - `bench_e2e_pair(base_fn, cand_fn, warmup=3, rep=15, sync_after=True) -> dict`（返回 ms 级 `baseline_host_ms` / `host_wall_ms`）",
        "   - `make_ro_l2_flush(min_mb=384.0) -> Callable[[], None]`（只读 L2 驱逐，严禁 `zero_()`）",
        "   - `bench_abba_pair(base_fn, cand_fn, repeats=16, warmup=8, sync_after=True, flush_fn=None) -> dict`（交错 A-B-B-A 测速，返回 `baseline_ms` / `steady_ms` / `delta_ms` / `geomean_speedup` / `ci_lo` / `ci_hi` / `win_rate` / `baseline_cv_pct`）",
        "   支持两种自检报告模式（按实际改动类型自选）：",
        "   - **`\"mode\": \"kernel\"`**（单算子优化，默认）：需冷 L2 池、`M ∈ [" + bs_list + "]`、精度/入图/零 JIT/冷 L2 收益与多档不退化。",
        "   - **`\"mode\": \"framework\"`**（调度/同步/拷贝/图切分/多算子融合减空泡）：不强制 384MB 冷池，允许 `\"exact_match\": true` 或数值精度达标，要求 `graph_ok`、零 JIT，且端到端/子图 host wall 或设备耗时达标；`base_fn`/`cand_fn` 必须测**单次真实调用耗时**（若内部循环多次必须折算回单次），且 `target_symbol` 必须指向 `verify.py` 实际调用并测速的最紧致 trace 函数（严禁挂未在 `verify.py` 中调用的父容器名借壳）。",
        "   报告 JSON 示例（所有 `*_ms` 字段单位均为**毫秒 ms**；注意 `bench_*` 中 `bench_host_wall`/`bench_cold_pool_graph` 返回**微秒 us** 需 `/ 1000.0`，`bench_abba_pair` 直接返回 **毫秒 ms**）：",
        "   ```json",
        "   {",
        '     "mode": "kernel",',
        '     "target_symbol": "exact_trace_function_or_kernel_name",',
        '     "real_layout_tested": true,',
        '     "pool_mb": 100.0,',
        '     "primary_m": 1,',
        '     "calls_per_tok": 1.0,',
        '     "jit_warnings": 0,',
        '     "abba": {"repeats": 16, "baseline_ms": 15.0, "steady_ms": 12.0, "delta_ms": 3.0, "geomean_speedup": 1.25, "ci_lo": 1.21, "ci_hi": 1.29, "win_rate": 1.0, "baseline_cv_pct": 1.2},',
        '     "cases": [',
        '       {"m": 1, "cos": 1.0, "max_abs_diff": 0.0, "graph_ok": true, "first_ms": 0.05, "steady_ms": 12.0, "baseline_ms": 15.0, "host_wall_ms": 12.0, "baseline_host_ms": 15.0}',
        "     ]",
        "   }",
        "   ```",
        "3. **客观门控（包含空泡回归护栏、ABBA 噪声门禁与 Trace Amdahl 上界门禁）**：",
        f"   - **精度/等价门控**：`cos ≥ {cfg.gates.min_cos}`、`max_abs_diff ≤ {cfg.gates.max_abs_diff}`（`framework` 模式也接受 `exact_match=true`）。",
        f"   - **图模式门控**：`require_graph = {cfg.gates.require_graph}`，确保 `{hw.graph_api}` 捕获与 replay 一致。",
        f"   - **零推理期 JIT 门控**：`jit_warnings == 0`，且预热后每个 `M` 的 `first_ms ≤ max({cfg.gates.max_first_ms_abs}, steady_ms × {cfg.gates.max_first_to_steady_ratio})`（注意动态 shape/stride 特化）。",
        f"   - **空泡回归护栏**：若提供 `host_wall_ms` / `baseline_host_ms`，要求比值 `≤ {cfg.gates.max_host_regression_ratio}x`；若提供 `sync_count` / `graph_breaks`，不得高于基线。",
        f"   - **ABBA 噪声门控**：`require_abba_stats = {cfg.gates.require_abba_stats}`（要求 `baseline_cv_pct ≤ {cfg.gates.max_baseline_cv_pct}%`、`ci_lo > 1.0`、`win_rate ≥ 0.6`）。",
        f"   - **收益、整步影响与 Amdahl 上界**：主档要求 `speedup ≥ {cfg.gates.min_speedup_ratio}x` "
        + ("**且**" if cfg.gates.enforce_step_impact else "或")
        + f" `tok_delta_ms ≥ {eff_min_delta:.3f} ms/tok`"
        + (f"，且 `target_symbol` 在真实 trace 中的 Amdahl 理论收益上界 `≥ {req_gain_pct:.1f}%`" if cfg.gates.require_trace_amdahl else "")
        + f"，且**没有任何一档 `M` 慢于基线 `{cfg.gates.max_regression_ratio}x`**；`kernel` 模式额外要求冷 L2 池 `≥ {hw.cold_pool_mb:.0f} MB`。",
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
