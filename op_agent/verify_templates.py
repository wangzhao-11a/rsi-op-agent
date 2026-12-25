"""Standardized microbench helper template mounted read-only into sandbox runs."""
from __future__ import annotations

REPORT_PREFIX = "OP_AGENT_REPORT_JSON: "

HARNESS_SOURCE = '''"""Read-only helper mounted into sandbox runs for .op_agent/verify.py."""
from __future__ import annotations

import json
import sys

REPORT_PREFIX = "OP_AGENT_REPORT_JSON: "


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
    """Return median microseconds per call across distinct weight buffers in a CUDA Graph."""
    import torch

    for _ in range(warmup):
        for fn in fns:
            fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for fn in fns:
            fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(rep):
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0 / len(fns))
    ts.sort()
    return ts[len(ts) // 2]


def check_cuda_graph_exact(eager_out, capture_fn) -> bool:
    import torch

    _ = capture_fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        graph_out = capture_fn()
    graph_out.zero_()
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    return bool(torch.equal(eager_out, graph_out))


def make_cold_pool(shape, dtype, min_mb: float = 96.0, scale: float = 0.02):
    import torch

    elem_sz = torch.tensor([], dtype=dtype).element_size()
    numel = 1
    for d in shape:
        numel *= int(d)
    bytes_one = numel * elem_sz
    n = max(4, min(512, int((min_mb * 1e6) // max(1, bytes_one)) + 1))
    return [torch.randn(shape, device="cuda", dtype=dtype) * scale for _ in range(n)], (n * bytes_one / 1e6)
'''
