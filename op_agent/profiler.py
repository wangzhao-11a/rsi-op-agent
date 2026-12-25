"""Multi-stream PyTorch/Chrome trace analyzer with sweep-line wall attribution and Roofline ranking."""
from __future__ import annotations

import collections
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .backends import HardwareProfile

DEFAULT_RULES: list[tuple[str, str]] = [
    ("P1_fp8_moe", r"_gb10_fp8_moe_"),
    ("P2_lm_head", r"_lm_head_"),
    ("P3_tiny_bf16_gemv", r"_tiny_bf16_gemv"),
    ("CuteDSL_skinny_gemm", r"skinny_gemm|cuteskinnygemm"),
    ("DeepGEMM_moe", r"deep_gemm|sm120_fp8|fp8_fp4_gemm|m_grouped"),
    ("HC_up_gate_mix", r"hc_up_gate_mix"),
    ("HC_down_silu", r"hc_down_silu"),
    ("HC_triton", r"_hc_combine|_hc_gate_mix"),
    ("cuBLASLt_gemvx", r"gemvx|splitkreduce|cutlass_80_|nvjet|cublas"),
    ("GDN_attn", r"delta_rule|gdn|causal_conv1d|fused_recurrent_gated"),
    ("QSA_attn", r"qsa"),
    ("MoE_glue", r"silu_mul_quant|ep_scatter|ep_gather|per_token_group_quant|topkgating|topk_gating|count_expert"),
    ("Ascend_hc", r"hc_fused|hc_down|hc_up|hc_combine|hc_gate"),
    ("Ascend_qsa", r"gbsa|lightning_indexer|prepare_qli|qsa_compressed|qsa_hisparse"),
    ("Ascend_gdn", r"fused_gdn|gdn_layer_norm|gated_delta"),
    ("Ascend_moe", r"grouped_matmul|moe_gate_add|moe_init_routing|moe_token_unpermute|swiglu_quant"),
    ("Ascend_matmul", r"aclnnmm|aclnnmatmul|aclnnbmm|matmul_all_reduce|quant_matmul|weight_quant"),
    ("Ascend_comm", r"hccl|all_reduce|all_gather|reduce_scatter|all_to_all"),
    ("Ascend_norm", r"rmsnorm|addrmsnorm|layernorm|rope|mrope"),
    ("Ascend_triton", r"triton_"),
]


@dataclass
class CategoryStats:
    name: str
    calls: int = 0
    raw_ms: float = 0.0
    solo_ms: float = 0.0
    ovlp_ms: float = 0.0
    wall_ms: float = 0.0
    wall_pct: float = 0.0
    bytes_mb: float | None = None
    ideal_ms: float | None = None
    eff_bw_gbps: float | None = None
    bw_util_pct: float | None = None
    headroom_ms: float | None = None
    saturated: bool = False


@dataclass
class ProfileReport:
    hardware: str
    sustained_bw_gbps: float
    step_mode: bool
    num_kernels: int
    streams: dict[str, int]
    span_ms: float
    union_ms: float
    dur_sum_ms: float
    gap_ms: float
    overlap_ratio: float
    categories: list[CategoryStats] = field(default_factory=list)
    top_kernels: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "hardware": self.hardware,
            "sustained_bw_gbps": self.sustained_bw_gbps,
            "step_mode": self.step_mode,
            "num_kernels": self.num_kernels,
            "streams": self.streams,
            "span_ms": round(self.span_ms, 3),
            "union_ms": round(self.union_ms, 3),
            "dur_sum_ms": round(self.dur_sum_ms, 3),
            "gap_ms": round(self.gap_ms, 3),
            "overlap_ratio": round(self.overlap_ratio, 3),
            "top_kernels": self.top_kernels,
            "categories": [
                {
                    "name": c.name,
                    "calls": c.calls,
                    "raw_ms": round(c.raw_ms, 3),
                    "solo_ms": round(c.solo_ms, 3),
                    "ovlp_ms": round(c.ovlp_ms, 3),
                    "wall_ms": round(c.wall_ms, 3),
                    "wall_pct": round(c.wall_pct, 2),
                    "bytes_mb": c.bytes_mb,
                    "ideal_ms": round(c.ideal_ms, 3) if c.ideal_ms is not None else None,
                    "eff_bw_gbps": round(c.eff_bw_gbps, 1) if c.eff_bw_gbps is not None else None,
                    "bw_util_pct": round(c.bw_util_pct, 1) if c.bw_util_pct is not None else None,
                    "headroom_ms": round(c.headroom_ms, 3) if c.headroom_ms is not None else None,
                    "saturated": c.saturated,
                }
                for c in self.categories
            ],
        }


def categorize_kernel(name: str, rules: list[tuple[str, str]] | None = None) -> str:
    for label, pattern in (rules or DEFAULT_RULES):
        if re.search(pattern, name, re.IGNORECASE):
            return label
    return "Other"


def _sweep_line_attribution(
    events: list[dict],
    rules: list[tuple[str, str]] | None = None,
) -> tuple[float, float, float, float, dict[str, list[float]]]:
    """Return (span_ms, union_ms, dur_sum_ms, gap_ms, {cat: [calls, raw_us, solo_us, ovlp_us]})."""
    if not events:
        return 0.0, 0.0, 0.0, 0.0, {}

    t_start = min(e["ts"] for e in events)
    t_end = max(e["ts"] + e["dur"] for e in events)
    span_us = max(0.0, t_end - t_start)

    acc: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    boundaries: list[tuple[float, int, int]] = []
    dur_sum_us = 0.0
    cats: list[str] = []
    for idx, e in enumerate(events):
        c = categorize_kernel(e["name"], rules)
        cats.append(c)
        acc[c][0] += 1
        acc[c][1] += e["dur"]
        dur_sum_us += e["dur"]
        s = e["ts"]
        end = s + e["dur"]
        if end > s:
            boundaries.append((s, 1, idx))
            boundaries.append((end, 0, idx))

    # End events before start events at equal timestamp so zero-length slices aren't counted
    boundaries.sort(key=lambda item: (item[0], item[1]))
    active: set[int] = set()
    union_us = 0.0
    gap_us = 0.0
    prev_t = t_start
    i = 0
    nb = len(boundaries)
    while i < nb:
        t = boundaries[i][0]
        dt = t - prev_t
        if dt > 0:
            if not active:
                gap_us += dt
            elif len(active) == 1:
                union_us += dt
                only = next(iter(active))
                acc[cats[only]][2] += dt
            else:
                union_us += dt
                share = dt / len(active)
                for idx in active:
                    acc[cats[idx]][3] += share
            prev_t = t
        while i < nb and boundaries[i][0] == t:
            _, kind, idx = boundaries[i]
            if kind == 0:
                active.discard(idx)
            else:
                active.add(idx)
            i += 1

    return span_us / 1000.0, union_us / 1000.0, dur_sum_us / 1000.0, gap_us / 1000.0, acc


def slice_decode_step(
    events: list[dict],
    anchor_regex: str,
    skip_steps: int = 2,
    min_step_us: float = 3000.0,
) -> list[dict]:
    """Extract a single steady-state step between two anchor kernel calls at least min_step_us apart."""
    pat = re.compile(anchor_regex, re.IGNORECASE)
    raw_idxs = [i for i, e in enumerate(events) if pat.search(e["name"])]
    if len(raw_idxs) < 2:
        return events
    # Deduplicate intra-step sub-kernels (e.g. coarse + rescore within the same lm_head call)
    idxs = [raw_idxs[0]]
    for i in raw_idxs[1:]:
        if events[i]["ts"] - events[idxs[-1]]["ts"] >= min_step_us:
            idxs.append(i)
    if len(idxs) < 2:
        return events
    pick = min(skip_steps, len(idxs) - 2)
    return events[idxs[pick] + 1 : idxs[pick + 1] + 1]


_ASCEND_TASK_TYPES = {
    "AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV", "HCCL", "FFTS_PLUS", "AI_CPU"
}


def _extract_kernel_events(trace_events: list[dict]) -> list[dict]:
    """Normalize NVIDIA Chrome trace (`cat=kernel`) and Ascend `trace_view.json` (`Task Type`)."""
    out: list[dict] = []
    for e in trace_events:
        if e.get("ph") != "X":
            continue
        raw_dur = e.get("dur", 0)
        try:
            dur = float(raw_dur)
        except (TypeError, ValueError):
            continue
        if dur <= 0:
            continue
        cat = (e.get("cat") or "").lower()
        args = e.get("args") or {}
        task_type = args.get("Task Type")
        name = str(e.get("name") or "")
        if cat == "kernel" or (task_type in _ASCEND_TASK_TYPES and name != "PROFILING_DISABLE"):
            try:
                ts = float(e["ts"])
            except (KeyError, TypeError, ValueError):
                continue
            tid = args.get("Physic Stream Id", e.get("tid"))
            out.append({"name": name, "ts": ts, "dur": dur, "tid": tid})
    out.sort(key=lambda e: e["ts"])
    return out


def analyze_trace_events(
    trace_events: list[dict],
    hw: HardwareProfile,
    anchor_regex: str | None = r"_lm_head_q4_coarse_kernel",
    op_bytes_mb: dict[str, float] | None = None,
    saturation_pct: float = 85.0,
    rules: list[tuple[str, str]] | None = None,
) -> ProfileReport:
    kernels = _extract_kernel_events(trace_events)

    step_mode = False
    target = kernels
    if anchor_regex:
        sliced = slice_decode_step(kernels, anchor_regex)
        if sliced is not kernels:
            target = sliced
            step_mode = True

    span_ms, union_ms, dur_sum_ms, gap_ms, acc = _sweep_line_attribution(target, rules)
    overlap_ratio = (dur_sum_ms / union_ms) if union_ms > 0 else 1.0
    streams = {str(k): v for k, v in collections.Counter(e.get("tid") for e in target).items()}

    denom = span_ms if span_ms > 0 else 1.0
    bw_map = op_bytes_mb or {}
    cats: list[CategoryStats] = []
    for name, (calls, raw_us, solo_us, ovlp_us) in acc.items():
        solo_ms = solo_us / 1000.0
        ovlp_ms = ovlp_us / 1000.0
        wall_ms = solo_ms + ovlp_ms
        raw_ms = raw_us / 1000.0
        cs = CategoryStats(
            name=name,
            calls=int(calls),
            raw_ms=raw_ms,
            solo_ms=solo_ms,
            ovlp_ms=ovlp_ms,
            wall_ms=wall_ms,
            wall_pct=100.0 * wall_ms / denom,
        )
        if name in bw_map and bw_map[name] > 0:
            mb = bw_map[name]
            cs.bytes_mb = mb
            cs.ideal_ms = mb / hw.sustained_bw_gbps
            if raw_ms > 0:
                cs.eff_bw_gbps = mb / raw_ms
                cs.bw_util_pct = 100.0 * cs.eff_bw_gbps / hw.sustained_bw_gbps
            cs.headroom_ms = max(0.0, raw_ms - cs.ideal_ms)
            cs.saturated = (cs.bw_util_pct or 0.0) >= saturation_pct
        cats.append(cs)

    # Sort primarily by wall_ms, then raw_ms
    cats.sort(key=lambda c: (-c.wall_ms, -c.raw_ms))

    # Top 15 individual kernels by raw duration
    k_acc: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
    for e in target:
        k_acc[e["name"]][0] += 1
        k_acc[e["name"]][1] += e["dur"]
    tot_dur_us = sum(v[1] for v in k_acc.values()) or 1.0
    top_kernels = []
    for kname, (cnt, dur_us) in sorted(k_acc.items(), key=lambda item: -item[1][1])[:15]:
        top_kernels.append(
            {
                "name": kname,
                "category": categorize_kernel(kname, rules),
                "calls": int(cnt),
                "raw_ms": round(dur_us / 1000.0, 3),
                "avg_us": round(dur_us / max(1.0, cnt), 1),
                "pct": round(100.0 * dur_us / tot_dur_us, 2),
            }
        )

    return ProfileReport(
        hardware=hw.name,
        sustained_bw_gbps=hw.sustained_bw_gbps,
        step_mode=step_mode,
        num_kernels=len(target),
        streams=streams,
        span_ms=span_ms,
        union_ms=union_ms,
        dur_sum_ms=dur_sum_ms,
        gap_ms=gap_ms,
        overlap_ratio=overlap_ratio,
        categories=cats,
        top_kernels=top_kernels,
    )


def analyze_trace_file(
    trace_path: str | Path,
    hw: HardwareProfile,
    anchor_regex: str | None = r"_lm_head_q4_coarse_kernel",
    op_bytes_mb: dict[str, float] | None = None,
    saturation_pct: float = 85.0,
) -> ProfileReport:
    data = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    events = data.get("traceEvents", []) if isinstance(data, dict) else data
    return analyze_trace_events(
        events,
        hw=hw,
        anchor_regex=anchor_regex,
        op_bytes_mb=op_bytes_mb,
        saturation_pct=saturation_pct,
    )


def render_roofline_markdown(report: ProfileReport) -> str:
    mode = "单步 decode 稳态窗口" if report.step_mode else "全 trace"
    lines = [
        f"## 多流时间线与 Roofline 剖析（{report.hardware}，{mode}）",
        "",
        f"- kernel 数：`{report.num_kernels}`；流分布：`{report.streams}`",
        f"- 真实墙钟跨度：`{report.span_ms:.2f} ms`；GPU 并集忙时：`{report.union_ms:.2f} ms`；"
        f"各流累计耗时：`{report.dur_sum_ms:.2f} ms`；**重叠倍率 `overlap_ratio = {report.overlap_ratio:.3f}`**；"
        f"空闲空洞：`{report.gap_ms:.2f} ms`",
        f"- 持续带宽基线：`{report.sustained_bw_gbps:.0f} GB/s`（切勿只看未去重叠的 `raw_ms` 判断瓶颈！）",
        "",
        "| 算子类别 | calls | raw_ms | wall_ms | solo_ms | ovlp_ms | wall% | eff_GB/s | ideal_ms | headroom_ms | 状态 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for c in report.categories:
        eff = f"{c.eff_bw_gbps:.1f}" if c.eff_bw_gbps is not None else "—"
        ideal = f"{c.ideal_ms:.2f}" if c.ideal_ms is not None else "—"
        hr = f"{c.headroom_ms:.2f}" if c.headroom_ms is not None else "—"
        status = "SATURATED（跳过）" if c.saturated else ("优先" if (c.headroom_ms or 0) >= 0.3 or c.wall_pct >= 10 else "常规")
        lines.append(
            f"| `{c.name}` | {c.calls} | {c.raw_ms:.2f} | {c.wall_ms:.2f} | {c.solo_ms:.2f} | {c.ovlp_ms:.2f} | "
            f"{c.wall_pct:.1f}% | {eff} | {ideal} | {hr} | {status} |"
        )
    if report.top_kernels:
        lines += [
            "",
            "### Top 15 热点算子核（按原始耗时）",
            "",
            "| kernel | category | calls | raw_ms | avg_us | raw% |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for k in report.top_kernels:
            short = k["name"] if len(k["name"]) <= 80 else k["name"][:77] + "..."
            lines.append(
                f"| `{short}` | `{k['category']}` | {k['calls']} | {k['raw_ms']:.3f} | {k['avg_us']:.1f} | {k['pct']:.1f}% |"
            )
    return "\n".join(lines) + "\n"
