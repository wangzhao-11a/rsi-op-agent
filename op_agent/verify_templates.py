"""Standardized microbench helper template mounted read-only into sandbox runs."""
from __future__ import annotations

REPORT_PREFIX = "OP_AGENT_REPORT_JSON: "

HARNESS_SOURCE = '''"""Read-only helper mounted into sandbox runs for .op_agent/verify.py (NVIDIA CUDA & Ascend NPU)."""
from __future__ import annotations

import json

REPORT_PREFIX = "OP_AGENT_REPORT_JSON: "


def _get_backend():
    import torch

    try:
        import torch_npu  # noqa: F401
        if hasattr(torch, "npu") and torch.npu.is_available():
            return "npu", torch.npu
    except Exception:
        pass
    return "cuda", torch.cuda


def get_device_name() -> str:
    dev, _ = _get_backend()
    return dev


def emit_report(report: dict) -> None:
    """Emit a single-line structured JSON report parsed by rsi-op-agent gates."""
    print(REPORT_PREFIX + json.dumps(report, ensure_ascii=False), flush=True)


def check_accuracy_tensors(ref, out, tol_cos: float = 0.99999, check_lm_head_top2: bool = False) -> dict:
    import torch
    import torch.nn.functional as F

    rf = ref.float()
    of = out.float()
    cos = F.cosine_similarity(rf.flatten().unsqueeze(0), of.flatten().unsqueeze(0)).item()
    max_abs_diff = (rf - of).abs().max().item()
    res = {"cos": cos, "max_abs_diff": max_abs_diff}
    if check_lm_head_top2:
        res["argmax_match"] = (out.argmax(-1) == ref.argmax(-1)).float().mean().item()
        lp_ref = torch.log_softmax(rf, dim=-1).topk(2, dim=-1).values
        lp_out = torch.log_softmax(of, dim=-1).topk(2, dim=-1).values
        res["top2_logp_err"] = (lp_ref - lp_out).abs().max().item()
    return res


def bench_cold_pool_cuda_graph(fns, warmup: int = 3, rep: int = 15) -> float:
    """Return median microseconds per call across distinct weight buffers in a CUDA/NPU Graph."""
    dev, backend = _get_backend()
    graph_cls = backend.NPUGraph if dev == "npu" else backend.CUDAGraph

    for _ in range(warmup):
        for fn in fns:
            fn()
    backend.synchronize()
    g = graph_cls()
    with backend.graph(g):
        for fn in fns:
            fn()
    backend.synchronize()
    s = backend.Event(enable_timing=True)
    e = backend.Event(enable_timing=True)
    ts = []
    for _ in range(rep):
        s.record()
        g.replay()
        e.record()
        backend.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0 / len(fns))
    ts.sort()
    return ts[len(ts) // 2]


bench_cold_pool_graph = bench_cold_pool_cuda_graph


def check_cuda_graph_exact(eager_out, capture_fn) -> bool:
    import torch

    dev, backend = _get_backend()
    graph_cls = backend.NPUGraph if dev == "npu" else backend.CUDAGraph

    _ = capture_fn()
    backend.synchronize()
    g = graph_cls()
    with backend.graph(g):
        graph_out = capture_fn()
    graph_out.zero_()
    backend.synchronize()
    g.replay()
    backend.synchronize()
    return bool(torch.equal(eager_out, graph_out))


check_graph_exact = check_cuda_graph_exact


def make_cold_pool(shape, dtype, min_mb: float = 96.0, scale: float = 0.02):
    import torch

    dev, _ = _get_backend()
    elem_sz = torch.tensor([], dtype=dtype).element_size()
    numel = 1
    for d in shape:
        numel *= int(d)
    bytes_one = numel * elem_sz
    n = max(4, min(512, int((min_mb * 1e6) // max(1, bytes_one)) + 1))
    return [torch.randn(shape, device=dev, dtype=dtype) * scale for _ in range(n)], (n * bytes_one / 1e6)


def bench_host_wall(fn, warmup: int = 3, rep: int = 15, sync_after: bool = True) -> float:
    """Return median end-to-end host wall-clock time in microseconds (us), including Python glue and optional sync."""
    import time

    _, backend = _get_backend()
    for _ in range(warmup):
        fn()
        if sync_after:
            backend.synchronize()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter()
        fn()
        if sync_after:
            backend.synchronize()
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    return ts[len(ts) // 2]


def bench_e2e_pair(base_fn, cand_fn, warmup: int = 3, rep: int = 15, sync_after: bool = True) -> dict:
    """Measure paired baseline vs candidate host wall-clock latency in ms."""
    base_ms = bench_host_wall(base_fn, warmup=warmup, rep=rep, sync_after=sync_after) / 1000.0
    cand_ms = bench_host_wall(cand_fn, warmup=warmup, rep=rep, sync_after=sync_after) / 1000.0
    return {
        "baseline_host_ms": base_ms,
        "host_wall_ms": cand_ms,
        "host_speedup": (base_ms / cand_ms) if cand_ms > 0 else 0.0,
        "host_delta_ms": base_ms - cand_ms,
    }
'''
