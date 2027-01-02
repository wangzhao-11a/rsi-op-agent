"""Multi-stream PyTorch/Chrome trace analyzer with sweep-line wall attribution and Roofline ranking."""
from __future__ import annotations

import bisect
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
    idle_pct: float = 0.0
    gap_buckets: dict[str, dict] = field(default_factory=dict)
    top_gap_pairs: list[dict] = field(default_factory=list)
    runtime_stats: dict[str, dict] = field(default_factory=dict)
    categories: list[CategoryStats] = field(default_factory=list)
    top_kernels: list[dict] = field(default_factory=list)
    top_host_python: list[dict] = field(default_factory=list)
    top_host_syncs: list[dict] = field(default_factory=list)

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
            "idle_pct": round(self.idle_pct, 2),
            "overlap_ratio": round(self.overlap_ratio, 3),
            "gap_buckets": self.gap_buckets,
            "top_gap_pairs": self.top_gap_pairs,
            "runtime_stats": self.runtime_stats,
            "top_kernels": self.top_kernels,
            "top_host_python": self.top_host_python,
            "top_host_syncs": self.top_host_syncs,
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

_TIMELINE_EXTRA_TASK_TYPES = {
    "SDMA_SQE", "PCIE_DMA_SQE", "COMMUNICATION", "MODEL_EXECUTE", "EVENT WAIT"
}

_HOST_CATS = {
    "python_function", "cpu_op", "cann_api", "ascendcl", "cuda_runtime",
    "node", "enqueue", "dequeue", "user_annotation", "runtime",
}

_HOST_PY_BOILERPLATE = (
    "threading.py",
    "multiprocessing/",
    "queue.py",
    "torch/utils/_contextlib.py",
    "<string>",
    "worker_main",
    "worker_busy_loop",
    "async_output_busy_",
    "decorate_context",
    "tqdm/",
)

_STACK_CATS = {"python_function", "cpu_op", "user_annotation"}
_SYNC_KEYWORDS = ("synchronize", "event wait", "model_wait_complete", "memcpy")


def _shorten_frame(name: str, max_len: int = 68) -> str:
    if len(name) <= max_len:
        return name
    return ".../" + name[-(max_len - 4):]


def _extract_host_hotspots(
    trace_events: list[dict],
    span_ms: float,
    t_start: float | None = None,
    t_end: float | None = None,
) -> tuple[list[dict], list[dict]]:
    """Extract top non-boilerplate Python frames and runtime sync/wait/memcpy events grouped by (tid, name)."""
    py_acc: dict[tuple[str, str], list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
    sync_acc: dict[tuple[str, str], list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
    for e in trace_events:
        if e.get("ph") != "X":
            continue
        dur = _safe_float(e.get("dur", 0))
        if dur <= 0:
            continue
        ts = _safe_float(e.get("ts"), -1.0)
        if ts < 0:
            continue
        if t_start is not None and ts + dur < t_start:
            continue
        if t_end is not None and ts > t_end:
            continue
        cat_l = str(e.get("cat") or "").lower()
        name = str(e.get("name") or "")
        if not name or name == "PROFILING_DISABLE":
            continue
        tid = str(e.get("tid") or "")
        if cat_l == "python_function":
            if any(bp in name for bp in _HOST_PY_BOILERPLATE):
                continue
            py_acc[(tid, name)][0] += 1
            py_acc[(tid, name)][1] += dur
        elif cat_l not in ("python_function", "cpu_op"):
            nl = name.lower()
            if any(k in nl for k in _SYNC_KEYWORDS):
                sync_acc[(tid, name)][0] += 1
                sync_acc[(tid, name)][1] += dur

    denom = span_ms if span_ms > 0 else 1.0
    top_py = [
        {
            "tid": tid,
            "name": name,
            "calls": int(cnt),
            "total_ms": round(tot / 1000.0, 3),
            "avg_ms": round((tot / 1000.0) / max(1.0, cnt), 3),
            "wall_pct": round(100.0 * (tot / 1000.0) / denom, 1),
        }
        for (tid, name), (cnt, tot) in sorted(py_acc.items(), key=lambda kv: -kv[1][1])[:12]
    ]
    top_sync = [
        {
            "tid": tid,
            "name": name,
            "calls": int(cnt),
            "total_ms": round(tot / 1000.0, 3),
            "avg_ms": round((tot / 1000.0) / max(1.0, cnt), 3),
        }
        for (tid, name), (cnt, tot) in sorted(sync_acc.items(), key=lambda kv: -kv[1][1])[:8]
    ]
    return top_py, top_sync


def _safe_float(val, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _classify_runtime_event(name: str, cat: str, task_type: str) -> str | None:
    cl = cat.lower()
    if cl in ("python_function", "cpu_op"):
        return None
    nl = name.lower()
    ttu = task_type.upper()
    if ttu in ("SDMA_SQE", "PCIE_DMA_SQE") or "memcpy" in nl or "cudamemcpy" in nl or cl == "gpu_memcpy":
        return "memcpy"
    if ttu == "EVENT WAIT" or "event wait" in nl or "synchronize" in nl:
        return "event_wait"
    if ttu in ("COMMUNICATION", "HCCL") or any(k in nl for k in ("hccl", "hcom", "nccl", "allreduce", "all_reduce", "allgather", "all_gather", "reducescatter", "reduce_scatter", "alltoall", "all_to_all")):
        return "comm"
    if ttu == "MODEL_EXECUTE" or "model_execute" in nl or "cudagraphlaunch" in nl or "graph_launch" in nl:
        return "graph_exec"
    return None


def _extract_timeline_and_stats(
    trace_events: list[dict],
    t_start: float | None = None,
    t_end: float | None = None,
) -> tuple[list[dict], dict[str, dict]]:
    """Extract merged-interval timeline events (kernels + transfer/sync/comm/graph) and runtime stats."""
    timeline: list[dict] = []
    rt_acc: dict[str, list[float]] = {
        "memcpy": [0.0, 0.0],
        "event_wait": [0.0, 0.0],
        "comm": [0.0, 0.0],
        "graph_exec": [0.0, 0.0],
    }
    for e in trace_events:
        if e.get("ph") != "X":
            continue
        dur = _safe_float(e.get("dur", 0))
        if dur <= 0:
            continue
        ts = _safe_float(e.get("ts"), -1.0)
        if ts < 0:
            continue
        if t_start is not None and ts + dur < t_start:
            continue
        if t_end is not None and ts > t_end:
            continue
        cat = str(e.get("cat") or "")
        cat_l = cat.lower()
        args = e.get("args") or {}
        tt = str(args.get("Task Type") or "")
        name = str(e.get("name") or "")
        if name == "PROFILING_DISABLE":
            continue

        rt_kind = _classify_runtime_event(name, cat, tt)
        if rt_kind is not None:
            rt_acc[rt_kind][0] += 1
            rt_acc[rt_kind][1] += dur

        is_kernel = (cat_l == "kernel") or (tt in _ASCEND_TASK_TYPES)
        is_extra = (tt in _TIMELINE_EXTRA_TASK_TYPES) or (cat_l == "gpu_memcpy") or (rt_kind == "memcpy" and cat_l in ("kernel", "gpu_memcpy", ""))
        if is_kernel or is_extra:
            timeline.append({"name": name, "ts": ts, "dur": dur, "end": ts + dur, "tt": tt, "cat": cat})

    timeline.sort(key=lambda x: x["ts"])
    runtime_stats = {
        k: {"count": int(v[0]), "total_ms": round(v[1] / 1000.0, 3)}
        for k, v in rt_acc.items()
    }
    return timeline, runtime_stats


def _compute_gaps(
    timeline_events: list[dict],
    min_gap_us: float = 50.0,
    max_gap_us: float = 50000.0,
    top_n: int = 12,
) -> tuple[dict[str, dict], list[dict], list[dict]]:
    """Compute merged-interval gap buckets, aggregated (before->after) pairs, and single largest gaps."""
    buckets = {
        "ge_1ms": {"count": 0, "total_ms": 0.0},
        "100_1000us": {"count": 0, "total_ms": 0.0},
        "50_100us": {"count": 0, "total_ms": 0.0},
    }
    if not timeline_events:
        return buckets, [], []

    merged: list[list] = []
    for ev in timeline_events:
        s = ev["ts"]
        e = ev["end"]
        nm = ev["name"]
        if not merged or s > merged[-1][1]:
            merged.append([s, e, nm, nm])
        elif e > merged[-1][1]:
            merged[-1][1] = e
            merged[-1][3] = nm

    pair_acc: dict[tuple[str, str], list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
    singles: list[dict] = []
    for i in range(1, len(merged)):
        g_start = merged[i - 1][1]
        g_end = merged[i][0]
        g_us = g_end - g_start
        if g_us < min_gap_us:
            continue
        if g_us >= 1000.0:
            bk = "ge_1ms"
        elif g_us >= 100.0:
            bk = "100_1000us"
        else:
            bk = "50_100us"
        buckets[bk]["count"] += 1
        buckets[bk]["total_ms"] += g_us / 1000.0
        b_name = merged[i - 1][3]
        a_name = merged[i][2]
        singles.append(
            {
                "gap_us": round(g_us, 1),
                "start_us": g_start,
                "end_us": g_end,
                "before": b_name,
                "after": a_name,
            }
        )
        if g_us < max_gap_us:
            key = (b_name[:60], a_name[:60])
            pair_acc[key][0] += 1
            pair_acc[key][1] += g_us

    for bk in buckets:
        buckets[bk]["total_ms"] = round(buckets[bk]["total_ms"], 3)

    top_pairs = [
        {
            "before": b,
            "after": a,
            "count": int(cnt),
            "total_ms": round(tot / 1000.0, 3),
            "avg_us": round(tot / max(1.0, cnt), 1),
        }
        for (b, a), (cnt, tot) in sorted(pair_acc.items(), key=lambda kv: -kv[1][1])[:top_n]
    ]
    singles.sort(key=lambda x: -x["gap_us"])
    return buckets, top_pairs, singles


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
    idle_pct = (100.0 * gap_ms / span_ms) if span_ms > 0 else 0.0
    streams = {str(k): v for k, v in collections.Counter(e.get("tid") for e in target).items()}

    win_start = min((e["ts"] for e in target), default=None) if step_mode else None
    win_end = max((e["ts"] + e["dur"] for e in target), default=None) if step_mode else None
    timeline, runtime_stats = _extract_timeline_and_stats(trace_events, t_start=win_start, t_end=win_end)
    gap_buckets, top_gap_pairs, _ = _compute_gaps(timeline)
    top_host_python, top_host_syncs = _extract_host_hotspots(
        trace_events, span_ms=span_ms, t_start=win_start, t_end=win_end
    )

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
        idle_pct=idle_pct,
        gap_buckets=gap_buckets,
        top_gap_pairs=top_gap_pairs,
        runtime_stats=runtime_stats,
        categories=cats,
        top_kernels=top_kernels,
        top_host_python=top_host_python,
        top_host_syncs=top_host_syncs,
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
    mode = "单步稳态窗口" if report.step_mode else "全 trace"
    busy_pct = (100.0 * report.union_ms / report.span_ms) if report.span_ms > 0 else 0.0
    idle_pct = report.idle_pct or ((100.0 * report.gap_ms / report.span_ms) if report.span_ms > 0 else 0.0)
    lines = [
        f"## 多流时间线与时间账剖析（{report.hardware}，{mode}）",
        "",
        f"- kernel 数：`{report.num_kernels}`；流分布：`{report.streams}`",
        f"- 墙钟跨度 `wall_ms`：`{report.span_ms:.2f} ms`；设备并集忙时 `device_busy_ms`：`{report.union_ms:.2f} ms`（**`{busy_pct:.1f}%`**）；"
        f"空闲空洞 `idle_gap_ms`：`{report.gap_ms:.2f} ms`（**`{idle_pct:.1f}%`**）；"
        f"各流累计耗时：`{report.dur_sum_ms:.2f} ms`；重叠倍率 `overlap_ratio = {report.overlap_ratio:.3f}`",
        f"- 持续带宽基线：`{report.sustained_bw_gbps:.0f} GB/s`",
    ]
    if report.runtime_stats:
        rt_parts = [
            f"`{k}`: {v.get('count', 0)}× / {v.get('total_ms', 0.0):.2f} ms"
            for k, v in report.runtime_stats.items()
        ]
        lines.append("- 运行时事件统计：" + "；".join(rt_parts))
    if report.gap_buckets:
        gb = report.gap_buckets
        lines.append(
            "- 空泡分桶："
            f"`>=1ms`: {gb.get('ge_1ms', {}).get('count', 0)}× ({gb.get('ge_1ms', {}).get('total_ms', 0.0):.1f} ms)；"
            f"`100-1000us`: {gb.get('100_1000us', {}).get('count', 0)}× ({gb.get('100_1000us', {}).get('total_ms', 0.0):.1f} ms)；"
            f"`50-100us`: {gb.get('50_100us', {}).get('count', 0)}× ({gb.get('50_100us', {}).get('total_ms', 0.0):.1f} ms)"
        )
    lines += [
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
    if report.top_gap_pairs:
        lines += [
            "",
            "### Top 12 空泡对（按累计空闲时间，50us–50ms）",
            "",
            "| before | after | count | total_ms | avg_us |",
            "|---|---|---:|---:|---:|",
        ]
        for g in report.top_gap_pairs[:12]:
            lines.append(
                f"| `{g['before']}` | `{g['after']}` | {g['count']} | {g['total_ms']:.2f} | {g['avg_us']:.1f} |"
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
    if idle_pct >= 40.0 and (report.top_host_python or report.top_host_syncs):
        lines += [
            "",
            "### 主机侧耗时剖析（Host-Bound 自动展开，按 tid 区分线程）",
        ]
        if report.top_host_python:
            lines += [
                "",
                "| tid | python_frame | calls | total_ms | avg_ms | wall% |",
                "|---|---|---:|---:|---:|---:|",
            ]
            for h in report.top_host_python:
                lines.append(
                    f"| `{h['tid']}` | `{_shorten_frame(h['name'], 68)}` | {h['calls']} | "
                    f"{h['total_ms']:.2f} | {h['avg_ms']:.2f} | {h['wall_pct']:.1f}% |"
                )
        if report.top_host_syncs:
            lines += [
                "",
                "| tid | sync_or_memcpy_event | calls | total_ms | avg_ms |",
                "|---|---|---:|---:|---:|",
            ]
            for s in report.top_host_syncs:
                lines.append(
                    f"| `{s['tid']}` | `{_shorten_frame(s['name'], 68)}` | {s['calls']} | "
                    f"{s['total_ms']:.2f} | {s['avg_ms']:.2f} |"
                )
    return "\n".join(lines) + "\n"


def _match_text(text: str, needle: str) -> bool:
    if not needle:
        return True
    if needle.lower() in text.lower():
        return True
    try:
        return re.search(needle, text, re.IGNORECASE) is not None
    except re.error:
        return False


class TraceQueryIndex:
    """Lazy-loaded, bisect-indexed trace query helper for autonomous agent drill-down."""

    def __init__(
        self,
        trace_path: str | Path,
        hw: HardwareProfile | None = None,
        anchor_regex: str | None = None,
    ):
        self.trace_path = Path(trace_path)
        self.hw = hw or HardwareProfile(
            name="generic", vendor="generic", arch="generic",
            l2_mb=64.0, spec_bw_gbps=1000.0, sustained_bw_gbps=1000.0,
            cold_pool_mb=128.0, graph_api="graph", jit_warning_pattern="",
        )
        self.anchor_regex = anchor_regex
        self._loaded = False
        self._report: ProfileReport | None = None
        self._timeline: list[dict] = []
        self._all_x_events: list[dict] = []
        self._host_events: list[tuple[float, float, float, str, str]] = []
        self._host_starts: list[float] = []
        self._host_prefix_max_end: list[float] = []
        self._stack_by_pt: dict[tuple[str, str], tuple[list[tuple[float, float, float, str, str, str, str]], list[float], list[float]]] = {}
        self._stack_by_tid: dict[str, tuple[list[tuple[float, float, float, str, str, str, str]], list[float], list[float]]] = {}
        self._all_by_tid: dict[str, tuple[list[tuple[float, float, float, str, str]], list[float]]] = {}

    @staticmethod
    def _build_interval_index(
        items: list[tuple[float, float, float, str, str, str, str]],
    ) -> tuple[list[tuple[float, float, float, str, str, str, str]], list[float], list[float]]:
        items.sort(key=lambda x: (x[0], -x[2]))
        starts: list[float] = []
        pmax: list[float] = []
        cur = -1.0
        for s, end, _, _, _, _, _ in items:
            starts.append(s)
            if end > cur:
                cur = end
            pmax.append(cur)
        return items, starts, pmax

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if not self.trace_path.exists():
            raise FileNotFoundError(f"Trace file not found: {self.trace_path}")
        data = json.loads(self.trace_path.read_text(encoding="utf-8"))
        events = data.get("traceEvents", []) if isinstance(data, dict) else data
        self._report = analyze_trace_events(events, hw=self.hw, anchor_regex=self.anchor_regex)
        self._timeline, _ = _extract_timeline_and_stats(events)
        all_x: list[dict] = []
        host_evs: list[tuple[float, float, float, str, str]] = []
        raw_stack_pt: dict[tuple[str, str], list[tuple[float, float, float, str, str, str, str]]] = collections.defaultdict(list)
        raw_stack_tid: dict[str, list[tuple[float, float, float, str, str, str, str]]] = collections.defaultdict(list)
        raw_all_tid: dict[str, list[tuple[float, float, float, str, str]]] = collections.defaultdict(list)
        for e in events:
            if e.get("ph") != "X":
                continue
            dur = _safe_float(e.get("dur", 0))
            if dur <= 0:
                continue
            ts = _safe_float(e.get("ts"), -1.0)
            if ts < 0:
                continue
            end = ts + dur
            cat = str(e.get("cat") or "")
            cat_l = cat.lower()
            args = e.get("args") or {}
            tt = str(args.get("Task Type") or "")
            name = str(e.get("name") or "")
            pid = str(e.get("pid") or "")
            tid = str(e.get("tid") or "")
            label_cat = cat or (f"TaskType:{tt}" if tt else "unknown")
            all_x.append({"name": name, "ts": ts, "end": end, "dur": dur, "cat": label_cat, "cat_l": cat_l, "tt": tt, "pid": pid, "tid": tid})
            if cat_l in _HOST_CATS or tt in ("EVENT WAIT", "SDMA_SQE", "PCIE_DMA_SQE", "COMMUNICATION"):
                host_evs.append((ts, end, dur, name, label_cat))
            if cat_l in _STACK_CATS:
                rec = (ts, end, dur, name, label_cat, pid, tid)
                raw_stack_pt[(pid, tid)].append(rec)
                raw_stack_tid[tid].append(rec)
            is_non_kernel_host = (
                cat_l in _HOST_CATS
                or (cat == "" and tt not in _ASCEND_TASK_TYPES)
                or tt in ("EVENT WAIT", "SDMA_SQE", "PCIE_DMA_SQE", "COMMUNICATION", "MODEL_EXECUTE")
            )
            if is_non_kernel_host and name != "PROFILING_DISABLE":
                raw_all_tid[tid].append((ts, end, dur, name, label_cat))
        host_evs.sort(key=lambda x: x[0])
        starts: list[float] = []
        pmax: list[float] = []
        cur = -1.0
        for s, end, _, _, _ in host_evs:
            starts.append(s)
            if end > cur:
                cur = end
            pmax.append(cur)
        self._all_x_events = all_x
        self._host_events = host_evs
        self._host_starts = starts
        self._host_prefix_max_end = pmax
        self._stack_by_pt = {k: self._build_interval_index(v) for k, v in raw_stack_pt.items()}
        self._stack_by_tid = {k: self._build_interval_index(v) for k, v in raw_stack_tid.items()}
        self._all_by_tid = {}
        for tid, items in raw_all_tid.items():
            items.sort(key=lambda x: (x[0], -x[2]))
            self._all_by_tid[tid] = (items, [x[0] for x in items])
        self._loaded = True

    def estimate_amdahl_bound(
        self,
        target_symbol: str,
        measured_speedup: float = 2.0,
        baseline_ms: float | None = None,
        steady_ms: float | None = None,
    ) -> dict:
        """Deterministically compute merged trace wall-time share and Amdahl E2E upper bound for target_symbol.

        When ``baseline_ms`` and ``steady_ms`` are provided and ``baseline_ms < target_avg_ms``,
        caps the effective speedup of ``target_symbol`` by treating ``(target_avg_ms - baseline_ms)``
        as unbenchmarked unchanged work (making Amdahl invariant to parent-container borrowing).
        """
        self._ensure_loaded()
        rep = self._report
        assert rep is not None
        sym = (target_symbol or "").strip()
        if not sym:
            return {
                "target_symbol": "",
                "matched_count": 0,
                "merged_spans": 0,
                "target_union_ms": 0.0,
                "target_avg_ms": 0.0,
                "trace_wall_ms": round(rep.span_ms, 3),
                "target_share_pct": 0.0,
                "measured_speedup": round(float(measured_speedup), 4),
                "effective_speedup": round(max(1.0, float(measured_speedup)), 4),
                "container_capped": False,
                "amdahl_max_gain_pct": 0.0,
            }
        intervals: list[tuple[float, float]] = []
        for e in self._all_x_events:
            if _match_text(e["name"], sym):
                intervals.append((e["ts"], e["end"]))
        if not intervals and re.search(r"\(\d+\):", sym):
            # Fallback if source edits shifted the line number in "path/file.py(123): func"
            relaxed = re.sub(r"\\\(\d+\\\):", r"\\(\\d+\\):", re.escape(sym))
            for e in self._all_x_events:
                if _match_text(e["name"], relaxed):
                    intervals.append((e["ts"], e["end"]))
        if not intervals:
            return {
                "target_symbol": sym,
                "matched_count": 0,
                "merged_spans": 0,
                "target_union_ms": 0.0,
                "target_avg_ms": 0.0,
                "trace_wall_ms": round(rep.span_ms, 3),
                "target_share_pct": 0.0,
                "measured_speedup": round(float(measured_speedup), 4),
                "effective_speedup": round(max(1.0, float(measured_speedup)), 4),
                "container_capped": False,
                "amdahl_max_gain_pct": 0.0,
            }
        intervals.sort()
        union_us = 0.0
        merged_spans = 1
        cur_s, cur_e = intervals[0]
        for s, e_end in intervals[1:]:
            if s <= cur_e:
                if e_end > cur_e:
                    cur_e = e_end
            else:
                union_us += max(0.0, cur_e - cur_s)
                cur_s, cur_e = s, e_end
                merged_spans += 1
        union_us += max(0.0, cur_e - cur_s)
        target_union_ms = union_us / 1000.0
        target_avg_ms = target_union_ms / max(1, merged_spans)
        span_ms = rep.span_ms
        share_pct = min(100.0, (100.0 * target_union_ms / span_ms)) if span_ms > 0 else 0.0
        spd = max(1.0, float(measured_speedup))
        eff_spd = spd
        container_capped = False
        if (
            baseline_ms is not None
            and steady_ms is not None
            and float(baseline_ms) > 0.0
            and float(steady_ms) > 0.0
            and float(baseline_ms) < 0.35 * target_avg_ms
        ):
            delta_ms = max(0.0, float(baseline_ms) - float(steady_ms))
            cand_container_ms = max(target_avg_ms - delta_ms, float(steady_ms))
            eff_spd = max(1.0, min(spd, target_avg_ms / cand_container_ms))
            container_capped = eff_spd < spd - 1e-6
        amdahl_pct = share_pct * (1.0 - 1.0 / eff_spd)
        return {
            "target_symbol": sym,
            "matched_count": len(intervals),
            "merged_spans": merged_spans,
            "target_union_ms": round(target_union_ms, 3),
            "target_avg_ms": round(target_avg_ms, 4),
            "trace_wall_ms": round(span_ms, 3),
            "target_share_pct": round(share_pct, 2),
            "measured_speedup": round(float(measured_speedup), 4),
            "effective_speedup": round(eff_spd, 4),
            "container_capped": container_capped,
            "amdahl_max_gain_pct": round(amdahl_pct, 2),
        }

    def query(
        self,
        action: str,
        before: str = "",
        after: str = "",
        pattern: str = "",
        cat: str = "",
        min_gap_us: float = 50.0,
        max_gap_us: float = 50000.0,
        limit: int = 15,
        speedup: float = 2.0,
    ) -> str:
        self._ensure_loaded()
        lim = max(1, min(50, int(limit or 15)))
        act = (action or "summary").strip().lower()
        rep = self._report
        assert rep is not None

        if act == "summary":
            payload = {
                "trace": str(self.trace_path),
                "step_mode": rep.step_mode,
                "num_kernels": rep.num_kernels,
                "streams": rep.streams,
                "wall_ms": round(rep.span_ms, 3),
                "busy_ms": round(rep.union_ms, 3),
                "idle_gap_ms": round(rep.gap_ms, 3),
                "idle_pct": round(rep.idle_pct, 2),
                "overlap_ratio": round(rep.overlap_ratio, 3),
                "gap_buckets": rep.gap_buckets,
                "runtime_stats": rep.runtime_stats,
            }
            return "[query_trace: summary]\n" + json.dumps(payload, ensure_ascii=False, indent=2)

        if act == "top_gaps":
            buckets, pairs, singles = _compute_gaps(
                self._timeline, min_gap_us=min_gap_us, max_gap_us=max_gap_us, top_n=lim
            )
            payload = {
                "gap_buckets": buckets,
                "top_gap_pairs": pairs,
                "top_single_gaps": [
                    {k: v for k, v in s.items() if k not in ("start_us", "end_us")}
                    for s in singles[:10]
                ],
            }
            return "[query_trace: top_gaps]\n" + json.dumps(payload, ensure_ascii=False, indent=2)

        if act == "gap_context":
            _, _, singles = _compute_gaps(
                self._timeline, min_gap_us=min_gap_us, max_gap_us=max_gap_us, top_n=lim
            )
            matched = [
                g for g in singles
                if g["gap_us"] < max_gap_us
                and _match_text(g["before"], before)
                and _match_text(g["after"], after)
            ]
            if not matched:
                return f"[query_trace: gap_context]\nNo gaps matched before={before!r} after={after!r} min_gap_us={min_gap_us}."
            sample_gaps = matched[: min(30, len(matched))]
            ov_acc: dict[tuple[str, str], list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
            for g in sample_gaps:
                ws = g["start_us"] - 50.0
                we = g["end_us"] + 50.0
                # Find rightmost index with start <= we, then walk backwards while prefix_max_end >= ws
                hi = bisect.bisect_right(self._host_starts, we)
                for i in range(hi - 1, -1, -1):
                    if self._host_prefix_max_end[i] < ws:
                        break
                    s, end, _dur, name, lcat = self._host_events[i]
                    ov = min(end, we) - max(s, ws)
                    if ov > 0:
                        key = (lcat, name[:120])
                        ov_acc[key][0] += 1
                        ov_acc[key][1] += ov
            top_ctx = [
                {
                    "cat": lcat,
                    "name": nm,
                    "hits": int(cnt),
                    "overlap_ms": round(ov_us / 1000.0, 3),
                }
                for (lcat, nm), (cnt, ov_us) in sorted(ov_acc.items(), key=lambda kv: -kv[1][1])[:lim]
            ]
            payload = {
                "matched_gaps": len(matched),
                "sampled_gaps": len(sample_gaps),
                "filter": {"before": before, "after": after, "min_gap_us": min_gap_us},
                "sample_timings": [
                    {"gap_us": g["gap_us"], "before": g["before"], "after": g["after"]}
                    for g in sample_gaps[:5]
                ],
                "overlapping_host_runtime_events": top_ctx,
            }
            return "[query_trace: gap_context]\n" + json.dumps(payload, ensure_ascii=False, indent=2)

        if act == "top_kernels":
            return "[query_trace: top_kernels]\n" + json.dumps(rep.top_kernels[:lim], ensure_ascii=False, indent=2)

        if act == "search_events":
            pat = pattern or ""
            ev_acc: dict[tuple[str, str], list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
            for e in self._all_x_events:
                if cat and not _match_text(e["cat"], cat) and not _match_text(e["tt"], cat):
                    continue
                if pat and not _match_text(e["name"], pat):
                    continue
                key = (e["cat"], e["name"][:120])
                ev_acc[key][0] += 1
                ev_acc[key][1] += e["dur"]
            hits = [
                {
                    "cat": lcat,
                    "name": nm,
                    "count": int(cnt),
                    "total_ms": round(tot / 1000.0, 3),
                    "avg_us": round(tot / max(1.0, cnt), 1),
                }
                for (lcat, nm), (cnt, tot) in sorted(ev_acc.items(), key=lambda kv: -kv[1][1])[:lim]
            ]
            return "[query_trace: search_events]\n" + json.dumps(hits, ensure_ascii=False, indent=2)

        if act == "callers_of":
            if not pattern:
                return "ERROR: callers_of requires a non-empty 'pattern'"
            matches = [
                e for e in self._all_x_events
                if (not cat or _match_text(e["cat"], cat) or _match_text(e["tt"], cat))
                and _match_text(e["name"], pattern)
            ]
            if not matches:
                return f"[query_trace: callers_of]\nNo events matched pattern={pattern!r} cat={cat!r}."
            matches.sort(key=lambda x: -x["dur"])
            sampled = matches[:50]
            stack_acc: dict[tuple[str, str, tuple[str, ...]], list[float]] = collections.defaultdict(lambda: [0.0, 0.0])

            def _enclosing(idx_tuple, ts: float, end: float, self_name: str, self_dur: float) -> list[tuple[float, float, str]]:
                if not idx_tuple:
                    return []
                items, starts, pmax = idx_tuple
                hi = bisect.bisect_right(starts, ts)
                found: list[tuple[float, float, str]] = []
                for i in range(hi - 1, -1, -1):
                    if pmax[i] < end:
                        break
                    s, e_end, s_dur, s_name, _s_cat, _p, _t = items[i]
                    if s <= ts and e_end >= end:
                        if s == ts and e_end == end and s_name == self_name and s_dur == self_dur:
                            continue
                        found.append((s, -s_dur, s_name))
                found.sort()
                return found

            for m in sampled:
                ts, end, dur, pid, tid, mname = m["ts"], m["end"], m["dur"], m["pid"], m["tid"], m["name"]
                enc = _enclosing(self._stack_by_pt.get((pid, tid)), ts, end, mname, dur)
                match_mode = "same_pid_tid"
                if not enc:
                    enc = _enclosing(self._stack_by_tid.get(tid), ts, end, mname, dur)
                    match_mode = "same_tid"
                if not enc:
                    # Fallback cross-thread scan for host python/cpu_op spans enclosing [ts, end]
                    hi = bisect.bisect_right(self._host_starts, ts)
                    cross: list[tuple[float, float, str]] = []
                    for i in range(hi - 1, -1, -1):
                        if self._host_prefix_max_end[i] < end:
                            break
                        s, e_end, s_dur, s_name, s_cat = self._host_events[i]
                        if s_cat.lower() in ("python_function", "cpu_op") and s <= ts and e_end >= end:
                            cross.append((s, -s_dur, s_name))
                    cross.sort()
                    enc = cross
                    match_mode = "cross_thread" if enc else "none"
                frames = tuple(_shorten_frame(fn, 110) for _, _, fn in enc[-6:]) if enc else ("(no enclosing frame)",)
                key = (tid, match_mode, frames)
                stack_acc[key][0] += 1
                stack_acc[key][1] += dur

            caller_stacks = [
                {
                    "tid": tid,
                    "match_mode": mode,
                    "count": int(cnt),
                    "total_ms": round(tot / 1000.0, 3),
                    "avg_us": round(tot / max(1.0, cnt), 1),
                    "stack": list(frames),
                }
                for (tid, mode, frames), (cnt, tot) in sorted(stack_acc.items(), key=lambda kv: -kv[1][1])[:lim]
            ]
            payload = {
                "pattern": pattern,
                "cat": cat,
                "matched_total": len(matches),
                "sampled": len(sampled),
                "caller_stacks": caller_stacks,
            }
            return "[query_trace: callers_of]\n" + json.dumps(payload, ensure_ascii=False, indent=2)

        if act == "children_of":
            if not pattern:
                return "ERROR: children_of requires a non-empty 'pattern'"
            all_matches = [
                e for e in self._all_x_events
                if (not cat or _match_text(e["cat"], cat) or _match_text(e["tt"], cat))
                and _match_text(e["name"], pattern)
            ]
            if not all_matches:
                return f"[query_trace: children_of]\nNo events matched pattern={pattern!r} cat={cat!r}."
            if not cat:
                preferred = [e for e in all_matches if e["cat_l"] in ("python_function", "cpu_op")]
                matches = preferred if preferred else all_matches
            else:
                matches = all_matches
            matches.sort(key=lambda x: -x["dur"])
            sampled = matches[:50]

            parent_total_us = 0.0
            direct_union_us = 0.0
            tids_seen: set[str] = set()
            direct_acc: dict[tuple[str, str], list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
            leaf_acc: dict[tuple[str, str], list[float]] = collections.defaultdict(lambda: [0.0, 0.0])

            for p in sampled:
                ts, end, dur, tid, pname = p["ts"], p["end"], p["dur"], p["tid"], p["name"]
                parent_total_us += dur
                tids_seen.add(tid)
                entry = self._all_by_tid.get(tid)
                if not entry:
                    continue
                items, starts = entry
                idx = bisect.bisect_left(starts, ts)
                cur_direct_end = -1.0
                for i in range(idx, len(items)):
                    s, e_end, c_dur, c_name, c_cat = items[i]
                    if s > end:
                        break
                    if e_end > end:
                        continue
                    if s == ts and e_end == end and c_name == pname:
                        continue
                    if c_cat.lower() != "python_function":
                        lkey = (c_cat, c_name[:120])
                        leaf_acc[lkey][0] += 1
                        leaf_acc[lkey][1] += c_dur
                    # Items are sorted by (ts, -dur): a span starting >= cur_direct_end is a direct child
                    if s >= cur_direct_end:
                        dkey = (c_cat, c_name[:120])
                        direct_acc[dkey][0] += 1
                        direct_acc[dkey][1] += c_dur
                        direct_union_us += c_dur
                        cur_direct_end = e_end

            parent_total_ms = parent_total_us / 1000.0
            direct_union_ms = direct_union_us / 1000.0
            payload = {
                "pattern": pattern,
                "cat": cat,
                "matched_total": len(matches),
                "sampled": len(sampled),
                "tids": sorted(tids_seen),
                "parent_total_ms": round(parent_total_ms, 3),
                "parent_avg_ms": round(parent_total_ms / max(1, len(sampled)), 3),
                "self_ms": round(max(0.0, parent_total_ms - direct_union_ms), 3),
                "top_direct_children": [
                    {
                        "cat": lcat,
                        "name": nm,
                        "count": int(cnt),
                        "total_ms": round(tot / 1000.0, 3),
                        "avg_us": round(tot / max(1.0, cnt), 1),
                    }
                    for (lcat, nm), (cnt, tot) in sorted(direct_acc.items(), key=lambda kv: -kv[1][1])[:lim]
                ],
                "top_leaf_ops": [
                    {
                        "cat": lcat,
                        "name": nm,
                        "count": int(cnt),
                        "total_ms": round(tot / 1000.0, 3),
                        "avg_us": round(tot / max(1.0, cnt), 1),
                    }
                    for (lcat, nm), (cnt, tot) in sorted(leaf_acc.items(), key=lambda kv: -kv[1][1])[:lim]
                ],
            }
            return "[query_trace: children_of]\n" + json.dumps(payload, ensure_ascii=False, indent=2)

        if act == "amdahl_check":
            if not pattern:
                return "ERROR: amdahl_check requires a non-empty 'pattern'"
            res = self.estimate_amdahl_bound(pattern, measured_speedup=speedup)
            return "[query_trace: amdahl_check]\n" + json.dumps(res, ensure_ascii=False, indent=2)

        return (
            f"ERROR: unknown query_trace action {action!r}; valid: "
            "summary, top_gaps, gap_context, top_kernels, search_events, callers_of, children_of, amdahl_check"
        )
