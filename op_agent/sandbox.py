"""Exclusive device locking, sandbox execution, and 4-gate verification evaluator."""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .backends import HardwareProfile
from .config import GateThresholds, SandboxConfig
from .verify_templates import HARNESS_SOURCE, REPORT_PREFIX

OVERLAY_EXEC_SOURCE = '''"""Overlay workspace package files onto installed site-packages without shadowing binaries."""
from __future__ import annotations

import argparse
import filecmp
import importlib.util
import os
import shutil
import sys
from pathlib import Path


def overlay_directory(src_dir: Path, dst_dir: Path) -> list[str]:
    copied: list[str] = []
    if not src_dir.is_dir():
        return copied
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        root_p = Path(root)
        for fname in files:
            if fname.endswith(".pyc"):
                continue
            s = root_p / fname
            rel = s.relative_to(src_dir)
            d = dst_dir / rel
            if not d.exists() or not filecmp.cmp(s, d, shallow=False):
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(s, d)
                copied.append(rel.as_posix())
                if fname.endswith(".py"):
                    stem = d.stem
                    pycache = d.parent / "__pycache__"
                    if pycache.is_dir():
                        for pyc in pycache.glob(f"{stem}.*.pyc"):
                            pyc.unlink(missing_ok=True)
                        (pycache / f"{stem}.pyc").unlink(missing_ok=True)
    return copied


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlay", action="append", default=[])
    ap.add_argument("--work-root", default="/work")
    ap.add_argument("target")
    args = ap.parse_args(argv)
    work_root = Path(args.work_root)
    for pkg in args.overlay:
        src = work_root / pkg
        if not src.is_dir():
            continue
        spec = importlib.util.find_spec(pkg)
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError(f"Cannot locate installed package {pkg!r} for overlay")
        dst = Path(next(iter(spec.submodule_search_locations)))
        copied = overlay_directory(src, dst)
        print(f"op-agent overlay {pkg}: {len(copied)} file(s) updated", flush=True)
    os.execv(sys.executable, [sys.executable, args.target])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


class DeviceLock:
    """Cross-platform exclusive file lock preventing concurrent GPU/NPU runs."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._fh = None

    def acquire(self, blocking: bool = True) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+b")
        fh.seek(0)
        if self.path.stat().st_size == 0:
            fh.write(b"0")
            fh.flush()
            fh.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
                msvcrt.locking(fh.fileno(), mode, 1)
            else:
                import fcntl

                flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
                fcntl.flock(fh.fileno(), flags)
        except OSError:
            fh.close()
            return False
        self._fh = fh
        return True

    def release(self) -> None:
        if self._fh is None:
            return
        try:
            self._fh.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        finally:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> DeviceLock:
        self.acquire(blocking=True)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


@dataclass
class GateDecision:
    passed: bool
    failed_gates: list[str] = field(default_factory=list)
    summary: str = ""
    repair_hint: str = ""
    details: dict = field(default_factory=dict)
    raw_output: str = ""
    fatal_headroom: bool = False  # True when only speedup failed -> abandon hypothesis early

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "failed_gates": self.failed_gates,
            "summary": self.summary,
            "repair_hint": self.repair_hint,
            "fatal_headroom": self.fatal_headroom,
            "details": self.details,
        }


def parse_report_json(output: str) -> dict | None:
    """Extract the last OP_AGENT_REPORT_JSON payload from sandbox stdout/stderr."""
    found = None
    for line in output.splitlines():
        if REPORT_PREFIX in line:
            raw = line.split(REPORT_PREFIX, 1)[1].strip()
            try:
                found = json.loads(raw)
            except json.JSONDecodeError:
                continue
    return found


def _has_structural_reduction(src: dict) -> bool:
    for cand_k, base_k in (
        ("sync_count", "baseline_sync_count"),
        ("memcpy_count", "baseline_memcpy_count"),
        ("launch_count", "baseline_launch_count"),
        ("graph_breaks", "baseline_graph_breaks"),
    ):
        cv = src.get(cand_k)
        bv = src.get(base_k)
        if cv is not None and bv is not None and cv < bv:
            return True
    return False


def _extract_code_identifiers(source: str) -> set[str] | None:
    """Return Python code identifiers (excluding string literals/comments) referenced in verify.py."""
    if not source or not source.strip():
        return None
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    idents: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            idents.add(node.id)
        elif isinstance(node, ast.Attribute):
            idents.add(node.attr)
        elif isinstance(node, ast.FunctionDef):
            idents.add(node.name)
        elif isinstance(node, ast.AsyncFunctionDef):
            idents.add(node.name)
        elif isinstance(node, ast.ClassDef):
            idents.add(node.name)
        elif isinstance(node, ast.alias):
            idents.add(node.name.split(".")[-1])
            if node.asname:
                idents.add(node.asname)
    return idents


def _extract_target_func_ident(target_symbol: str) -> str:
    """Extract Python function identifier from a trace name like 'pkg/mod.py(156): prepare_attn'."""
    sym = (target_symbol or "").strip()
    if not sym:
        return ""
    if ": " in sym:
        sym = sym.rsplit(": ", 1)[-1].strip()
    sym = sym.rstrip("()")
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", sym):
        return sym
    return ""


def evaluate_gates(
    report: dict | None,
    thresholds: GateThresholds,
    hw: HardwareProfile,
    exit_code: int = 0,
    raw_output: str = "",
    step_budget: dict | None = None,
    trace_index=None,
    verify_source: str = "",
) -> GateDecision:
    """Evaluate mandatory gates for both `kernel` and `framework` modes plus bubble regression guard."""
    if exit_code != 0:
        hint = "修复编译/运行时错误（确保包含真实张量布局与边界守卫），再重新运行验证。"
        if (
            "Torch not compiled with CUDA enabled" in raw_output
            or (hw.vendor == "ascend" and "cuda" in raw_output.lower())
        ):
            hint += (
                " 检测到在 Ascend NPU 环境中触发了 torch.cuda 调用："
                "请先 import torch_npu，使用 op_agent_harness.get_device_name() / torch.npu，"
                "避免在验证脚本中直接调用 torch.cuda.* 或触发未初始化 Ascend 平台的 vLLM CUDA 辅助路径。"
            )
        return GateDecision(
            passed=False,
            failed_gates=["compile"],
            summary=f"Verification script exited with code {exit_code}",
            repair_hint=hint,
            raw_output=raw_output[-2500:],
        )
    if not isinstance(report, dict):
        return GateDecision(
            passed=False,
            failed_gates=["protocol"],
            summary="Missing OP_AGENT_REPORT_JSON line in verify.py output",
            repair_hint="确保 .op_agent/verify.py 调用 op_agent_harness.emit_report(result) 输出标准化 JSON 报告。",
            raw_output=raw_output[-2500:],
        )

    failed: list[str] = []
    hints: list[str] = []
    details: dict = {}

    raw_mode = str(report.get("mode") or "kernel").lower().strip()
    is_framework = raw_mode in ("framework", "host_bubble", "subgraph")
    mode_label = "framework" if is_framework else "kernel"
    details["mode"] = mode_label

    cases = report.get("cases") or []
    if not cases:
        return GateDecision(
            passed=False,
            failed_gates=["protocol"],
            summary="Report contains no test cases",
            repair_hint="请在 report['cases'] 中至少给出受影响档位的精度/Graph/JIT/耗时对比结果。",
            raw_output=raw_output[-2500:],
        )

    # Gate 1: Accuracy / Equivalence
    acc_errs: list[str] = []
    if is_framework:
        if report.get("real_layout_tested") is False:
            acc_errs.append("real_layout_tested == False")
        for c in cases:
            m = c.get("m")
            if c.get("exact_match") is True:
                continue
            cos = c.get("cos")
            md = c.get("max_abs_diff")
            if cos is None or cos < thresholds.min_cos:
                acc_errs.append(f"M={m}: cos={cos} < {thresholds.min_cos}")
            if md is None or md > thresholds.max_abs_diff:
                acc_errs.append(f"M={m}: max_abs_diff={md} > {thresholds.max_abs_diff}")
    else:
        if thresholds.require_real_layout and not report.get("real_layout_tested", False):
            acc_errs.append("real_layout_tested != True")
        for c in cases:
            m = c.get("m")
            cos = c.get("cos")
            md = c.get("max_abs_diff")
            if cos is None or cos < thresholds.min_cos:
                acc_errs.append(f"M={m}: cos={cos} < {thresholds.min_cos}")
            if md is None or md > thresholds.max_abs_diff:
                acc_errs.append(f"M={m}: max_abs_diff={md} > {thresholds.max_abs_diff}")
            if "argmax_match" in c and c["argmax_match"] < 1.0:
                acc_errs.append(f"M={m}: argmax_match={c['argmax_match']} < 1.0")
            if "top2_logp_err" in c and c["top2_logp_err"] > thresholds.max_top2_logp_err:
                acc_errs.append(f"M={m}: top2_logp_err={c['top2_logp_err']} > {thresholds.max_top2_logp_err}")
    if acc_errs:
        failed.append("accuracy")
        hints.append("精度/等价门控未通过：" + "; ".join(acc_errs[:5]) + "。")
    details["accuracy_errors"] = acc_errs

    # Gate 2: Graph capture & replay
    graph_errs: list[str] = []
    if thresholds.require_graph:
        if is_framework:
            any_graph = False
            for c in cases:
                if "graph_ok" in c:
                    any_graph = True
                    if not c.get("graph_ok", False):
                        graph_errs.append(f"M={c.get('m')}: graph_ok={c.get('graph_ok')}")
            if not any_graph and report.get("graph_ok") is not True:
                graph_errs.append("missing graph_ok=True in framework report or cases")
        else:
            for c in cases:
                if not c.get("graph_ok", False):
                    graph_errs.append(f"M={c.get('m')}: graph_ok={c.get('graph_ok')}")
    if graph_errs:
        failed.append("graph")
        hints.append(f"{hw.graph_api} 门控未通过：" + "; ".join(graph_errs[:5]) + "。避免捕获期间引入动态 host 控制流或编译。")
    details["graph_errors"] = graph_errs

    # Gate 3: Zero inference-time JIT spikes
    jit_errs: list[str] = []
    jit_warn_count = int(report.get("jit_warnings", 0) or 0)
    if jit_warn_count > 0:
        jit_errs.append(f"jit_warnings={jit_warn_count}")
    if hw.jit_warning_pattern and re.search(hw.jit_warning_pattern, raw_output):
        jit_errs.append("matched jit_monitor warning in output")
    for c in cases:
        m = c.get("m")
        first_ms = c.get("first_ms")
        steady_ms = c.get("steady_ms")
        if first_ms is not None and steady_ms is not None and steady_ms > 0:
            limit = max(thresholds.max_first_ms_abs, steady_ms * thresholds.max_first_to_steady_ratio)
            if first_ms > limit:
                jit_errs.append(f"M={m}: first_ms={first_ms:.2f} > limit={limit:.2f} (steady={steady_ms:.3f})")
    if jit_errs:
        failed.append("jit")
        hints.append("推理期 JIT 门控未通过：" + "; ".join(jit_errs[:5]) + "。请在加载期预热所有动态 shape/stride 特化。")
    details["jit_errors"] = jit_errs

    # Gate 4: Bubble regression guard (applies to BOTH kernel and framework modes)
    bubble_errs: list[str] = []
    for c in cases:
        bh = c.get("baseline_host_ms")
        ch = c.get("host_wall_ms")
        if bh and ch and bh > 0 and ch / bh > thresholds.max_host_regression_ratio:
            bubble_errs.append(
                f"M={c.get('m')}: host_wall_ms={ch:.3f} vs baseline_host_ms={bh:.3f} ({ch/bh:.2f}x > {thresholds.max_host_regression_ratio:.2f}x)"
            )
    for scope_name, src in [("report", report)] + [(f"M={c.get('m')}", c) for c in cases]:
        sc, bsc = src.get("sync_count"), src.get("baseline_sync_count")
        if sc is not None and bsc is not None and sc > bsc:
            bubble_errs.append(f"{scope_name}: sync_count={sc} > baseline_sync_count={bsc}")
        gb, bgb = src.get("graph_breaks"), src.get("baseline_graph_breaks")
        if gb is not None and bgb is not None and gb > bgb:
            bubble_errs.append(f"{scope_name}: graph_breaks={gb} > baseline_graph_breaks={bgb}")
    if bubble_errs:
        failed.append("bubble_regression")
        hints.append("空泡回归护栏未通过：" + "; ".join(bubble_errs[:5]) + "。检查是否新增了 Python 胶水、隐式同步或图切分。")
    details["bubble_regression_errors"] = bubble_errs

    # Gate 5: ABBA noise-before-performance, Speedup / Step-Impact, Amdahl Bound & multi-M no-regression
    spd_errs: list[str] = []
    reg_errs: list[str] = []
    abba_errs: list[str] = []
    amdahl_errs: list[str] = []
    pool_mb = float(report.get("pool_mb", 0.0) or 0.0)
    cold_l2 = bool(report.get("cold_l2", False) or pool_mb >= hw.cold_pool_mb)
    if not is_framework and thresholds.require_cold_l2 and not cold_l2:
        spd_errs.append(f"pool_mb={pool_mb:.1f} < cold_pool_mb={hw.cold_pool_mb:.1f}")

    primary_m = report.get("primary_m", 1)
    primary_case = next((c for c in cases if c.get("m") == primary_m), cases[0])
    base_ms = primary_case.get("baseline_ms")
    cand_ms = primary_case.get("steady_ms")
    if is_framework and (not base_ms or not cand_ms):
        base_ms = base_ms or primary_case.get("baseline_host_ms")
        cand_ms = cand_ms or primary_case.get("host_wall_ms")

    # InferRSI noise-before-performance gate (when ABBA stats provided or required)
    abba = report.get("abba") if isinstance(report.get("abba"), dict) else None
    if abba is None and isinstance(primary_case.get("abba"), dict):
        abba = primary_case.get("abba")
    if abba is not None:
        cv = abba.get("baseline_cv_pct")
        if cv is not None and float(cv) > thresholds.max_baseline_cv_pct:
            abba_errs.append(f"baseline_cv_pct={float(cv):.2f}% > {thresholds.max_baseline_cv_pct:.1f}%")
        ci_lo = abba.get("ci_lo")
        if ci_lo is not None and float(ci_lo) <= 1.0:
            abba_errs.append(f"ABBA 90% CI crosses 1.0 (ci_lo={float(ci_lo):.4f})")
        wr = abba.get("win_rate")
        if wr is not None and float(wr) < 0.6:
            abba_errs.append(f"ABBA win_rate={float(wr):.2f} < 0.60")
        if not base_ms and abba.get("baseline_ms"):
            base_ms = abba["baseline_ms"]
        if not cand_ms and abba.get("steady_ms"):
            cand_ms = abba["steady_ms"]
    elif thresholds.require_abba_stats:
        abba_errs.append("missing report['abba'] from op_agent_harness.bench_abba_pair()")

    effective_min_delta_ms = max(
        thresholds.min_tok_delta_ms,
        float((step_budget or {}).get("effective_min_delta_ms") or 0.0),
    )
    required_gain_pct = max(
        thresholds.min_step_gain_pct,
        float((step_budget or {}).get("required_gain_pct") or 0.0),
    )

    calls_per_tok = float(report.get("calls_per_tok", 1.0) or 1.0)
    speedup = None
    tok_delta_ms = None
    tok_delta_capped_from: float | None = None
    structural_ok = is_framework and (_has_structural_reduction(report) or _has_structural_reduction(primary_case))
    if base_ms and cand_ms and cand_ms > 0:
        speedup = base_ms / cand_ms
        tok_delta_ms = (base_ms - cand_ms) * calls_per_tok

    # Deterministic Trace-Backed Amdahl Upper-Bound Gate (anti-toy-microbench & anti-parent-spoofing)
    amdahl_info: dict | None = None
    amdahl_symbol_unbound = False
    if thresholds.require_trace_amdahl and trace_index is not None:
        target_sym = str(report.get("target_symbol") or "").strip()
        if not target_sym:
            amdahl_errs.append("missing report['target_symbol'] matching a profiled trace event")
        else:
            if is_framework and verify_source:
                func_ident = _extract_target_func_ident(target_sym)
                code_idents = _extract_code_identifiers(verify_source)
                if func_ident and code_idents is not None and func_ident not in code_idents:
                    amdahl_symbol_unbound = True
                    amdahl_errs.append(
                        f"target_symbol={target_sym!r} (func={func_ident!r}) is not called/referenced in verify.py; "
                        f"set target_symbol to the tightest trace function actually benchmarked (do not borrow an unbenchmarked parent container)"
                    )
            try:
                amdahl_info = trace_index.estimate_amdahl_bound(
                    target_sym,
                    measured_speedup=speedup or 1.0,
                    baseline_ms=base_ms,
                    steady_ms=cand_ms,
                )
            except Exception as exc:
                amdahl_errs.append(f"trace Amdahl lookup failed for {target_sym!r}: {exc}")
            else:
                if amdahl_info.get("matched_count", 0) == 0:
                    amdahl_errs.append(
                        f"target_symbol={target_sym!r} matched 0 events in trace; provide an actual trace function/kernel name"
                    )
                else:
                    # Guard against un-divided inner-loop amplification inside base_fn (e.g. looping 100x a 0.1ms leaf)
                    t_avg = float(amdahl_info.get("target_avg_ms") or 0.0)
                    if t_avg > 0.0 and base_ms and speedup and speedup > 1.0 and base_ms > 3.0 * t_avg:
                        capped_delta = t_avg * (1.0 - 1.0 / speedup) * calls_per_tok
                        if tok_delta_ms is not None and tok_delta_ms > capped_delta:
                            tok_delta_capped_from = tok_delta_ms
                            tok_delta_ms = capped_delta
                    if required_gain_pct > 0.0 and amdahl_info.get("amdahl_max_gain_pct", 0.0) < required_gain_pct:
                        eff_spd = amdahl_info.get("effective_speedup", amdahl_info.get("measured_speedup", 1.0))
                        cap_note = (
                            f" (container-capped from {amdahl_info['measured_speedup']:.2f}x; "
                            f"bench_base={base_ms:.3f}ms vs trace_avg={amdahl_info.get('target_avg_ms', 0.0):.3f}ms)"
                            if amdahl_info.get("container_capped")
                            else ""
                        )
                        amdahl_errs.append(
                            f"target_symbol={target_sym!r} wall_share={amdahl_info['target_share_pct']:.2f}% "
                            f"@ eff_speedup={eff_spd:.2f}x{cap_note} => Amdahl upper bound "
                            f"{amdahl_info['amdahl_max_gain_pct']:.2f}% < required {required_gain_pct:.2f}%"
                        )

    if base_ms and cand_ms and cand_ms > 0 and speedup is not None and tok_delta_ms is not None:
        if thresholds.enforce_step_impact:
            meets_perf = (speedup >= thresholds.min_speedup_ratio) and (tok_delta_ms >= effective_min_delta_ms)
            meets_struct = (
                thresholds.allow_structural_only
                and structural_ok
                and (cand_ms <= base_ms)
            )
        else:
            meets_perf = (speedup >= thresholds.min_speedup_ratio) or (tok_delta_ms >= effective_min_delta_ms)
            meets_struct = structural_ok and (cand_ms <= base_ms)
        if not meets_perf and not meets_struct:
            op_word = "AND" if thresholds.enforce_step_impact else "or"
            cap_hint = f" [trace-scale capped from {tok_delta_capped_from:.3f}ms]" if tok_delta_capped_from is not None else ""
            spd_errs.append(
                f"primary M={primary_case.get('m')}: speedup={speedup:.3f}x (need >= {thresholds.min_speedup_ratio}x) "
                f"{op_word} tok_delta={tok_delta_ms:.3f}ms{cap_hint} (need >= {effective_min_delta_ms:.3f}ms)"
            )
    elif not (structural_ok and (thresholds.allow_structural_only or not thresholds.enforce_step_impact)):
        spd_errs.append("missing baseline_ms/steady_ms (or baseline_host_ms/host_wall_ms) on primary case")

    for c in cases:
        bm = c.get("baseline_ms")
        cm = c.get("steady_ms")
        if is_framework and (not bm or not cm):
            bm = bm or c.get("baseline_host_ms")
            cm = cm or c.get("host_wall_ms")
        if bm and cm and bm > 0 and cm / bm > thresholds.max_regression_ratio:
            reg_errs.append(f"M={c.get('m')}: {cm:.3f}ms vs base {bm:.3f}ms ({cm/bm:.2f}x)")

    if abba_errs:
        failed.append("abba_stats")
        hints.append(
            "ABBA 统计/噪声门控未通过：" + "; ".join(abba_errs[:5])
            + "。请使用 op_agent_harness.bench_abba_pair() 并在低噪声稳态下验证显著加速。"
        )
    if reg_errs:
        failed.append("multi_m_regression")
        hints.append("多档并发退化门控未通过：" + "; ".join(reg_errs[:5]) + "。")
    if spd_errs:
        failed.append("speedup")
        hints.append(
            "收益/整步影响门控未通过：" + "; ".join(spd_errs[:5])
            + "。禁止提交对整步耗时贡献低于门槛的微优化；若该方向 headroom 不足请立即放弃并转向更高占比瓶颈。"
        )
    if amdahl_errs:
        failed.append("amdahl_headroom")
        hints.append(
            "Trace Amdahl 理论收益上界门控未通过：" + "; ".join(amdahl_errs[:3])
            + "。请用 query_trace(action='amdahl_check', pattern=...) 先确认目标在真实 trace 中的墙钟占比足够高。"
        )

    details.update(
        {
            "cold_l2": cold_l2,
            "pool_mb": pool_mb,
            "speedup": round(speedup, 4) if speedup is not None else None,
            "tok_delta_ms": round(tok_delta_ms, 4) if tok_delta_ms is not None else None,
            "effective_min_delta_ms": round(effective_min_delta_ms, 4),
            "required_gain_pct": round(required_gain_pct, 2),
            "structural_reduction": structural_ok,
            "abba": abba,
            "abba_errors": abba_errs,
            "amdahl": amdahl_info,
            "amdahl_errors": amdahl_errs,
            "speedup_errors": spd_errs,
            "regression_errors": reg_errs,
        }
    )

    passed = not failed
    amdahl_lookup_miss = bool(
        thresholds.require_trace_amdahl
        and trace_index is not None
        and "amdahl_headroom" in failed
        and (
            amdahl_symbol_unbound
            or not str(report.get("target_symbol") or "").strip()
            or amdahl_info is None
            or amdahl_info.get("matched_count", 0) == 0
        )
    )
    headroom_only = bool(failed) and set(failed) <= {"speedup", "amdahl_headroom"}
    fatal_headroom = (
        headroom_only
        and not reg_errs
        and not amdahl_lookup_miss
        and (True if is_framework else cold_l2)
    )
    if passed:
        prefix = "ALL GATES PASSED [framework]" if is_framework else "ALL 4 GATES PASSED"
        if speedup is not None and tok_delta_ms is not None:
            summary = (
                f"{prefix} (primary M={primary_case.get('m')}: "
                f"{speedup:.2f}x, -{tok_delta_ms:.3f} ms/tok)"
            )
        else:
            summary = f"{prefix} (structural bubble reduction verified)"
    else:
        summary = f"FAILED gates [{mode_label}]: {', '.join(failed)}"
    return GateDecision(
        passed=passed,
        failed_gates=failed,
        summary=summary,
        repair_hint=" ".join(hints),
        details=details,
        raw_output=raw_output[-2500:] if not passed else "",
        fatal_headroom=fatal_headroom,
    )


class SandboxRunner:
    """Execute .op_agent/verify.py inside an isolated sandbox under exclusive DeviceLock."""

    def __init__(
        self,
        cfg: SandboxConfig,
        thresholds: GateThresholds,
        hw: HardwareProfile,
        mock_fn: Callable[[Path], tuple[int, str]] | None = None,
        step_budget: dict | None = None,
        trace_index=None,
    ):
        self.cfg = cfg
        self.thresholds = thresholds
        self.hw = hw
        self.mock_fn = mock_fn
        self.step_budget = step_budget
        self.trace_index = trace_index

    def _run_external_gate(self, workspace: Path) -> tuple[int, str]:
        cmd = (self.cfg.external_gate_cmd or "").strip()
        if not cmd:
            return 0, ""
        env = {**os.environ, **self.cfg.extra_env, "RSI_WORKSPACE": str(workspace)}
        with DeviceLock(self.cfg.lock_file):
            try:
                p = subprocess.run(
                    cmd,
                    shell=True,
                    cwd=workspace,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.cfg.timeout_s,
                )
                return p.returncode, (p.stdout or "") + "\n" + (p.stderr or "")
            except subprocess.TimeoutExpired:
                return 124, f"External gate timed out after {self.cfg.timeout_s:.0f}s"

    def run_script_raw(self, workspace: Path, script_rel: str) -> tuple[int, str]:
        """Run an arbitrary workspace-relative script in the sandbox under exclusive DeviceLock."""
        script_path = workspace / script_rel
        if not script_path.exists():
            return 2, f"Missing script {script_rel}"
        with DeviceLock(self.cfg.lock_file):
            if self.cfg.mode == "mock":
                if self.mock_fn is None:
                    raise RuntimeError("Sandbox mode='mock' requires mock_fn")
                return self.mock_fn(workspace)
            if self.cfg.mode == "local":
                return self._run_local(workspace, script_path)
            return self._run_docker(workspace, script_rel)

    def run(self, workspace: Path, verify_script_rel: str) -> GateDecision:
        verify_path = workspace / verify_script_rel
        if not verify_path.exists():
            return GateDecision(
                passed=False,
                failed_gates=["protocol"],
                summary=f"Missing verification script {verify_script_rel}",
                repair_hint=f"请先编写 {verify_script_rel}（可 import op_agent_harness）验证精度/Graph/首调 JIT/冷 L2 多档 M 收益。",
            )

        rc, out = self.run_script_raw(workspace, verify_script_rel)
        report = parse_report_json(out)
        verify_source = verify_path.read_text(encoding="utf-8", errors="replace")
        dec = evaluate_gates(
            report,
            self.thresholds,
            self.hw,
            exit_code=rc,
            raw_output=out,
            step_budget=self.step_budget,
            trace_index=self.trace_index,
            verify_source=verify_source,
        )
        if dec.passed and self.cfg.external_gate_cmd.strip():
            ext_rc, ext_out = self._run_external_gate(workspace)
            if ext_rc != 0:
                return GateDecision(
                    passed=False,
                    failed_gates=["external_gate"],
                    summary=f"Immutable external gate failed (rc={ext_rc})",
                    repair_hint="外部只读评测门禁未通过，请根据输出修复真实引擎路径退化或正确性问题。",
                    details={**dec.details, "external_gate_rc": ext_rc},
                    raw_output=ext_out[-2500:],
                )
        return dec

    def _write_harness(self, target_dir: Path) -> Path:
        target_dir.mkdir(parents=True, exist_ok=True)
        hp = target_dir / "op_agent_harness.py"
        hp.write_text(HARNESS_SOURCE, encoding="utf-8")
        return hp

    def _run_local(self, workspace: Path, verify_path: Path) -> tuple[int, str]:
        with tempfile.TemporaryDirectory(prefix="op-agent-harness-") as td:
            td_path = Path(td)
            self._write_harness(td_path)
            existing_pp = os.environ.get("PYTHONPATH", "")
            if self.cfg.overlay_packages:
                overlay_script = td_path / "_overlay_exec.py"
                overlay_script.write_text(OVERLAY_EXEC_SOURCE, encoding="utf-8")
                pp_parts = [td]
                cmd = [self.cfg.python_bin, str(overlay_script), "--work-root", str(workspace)]
                for pkg in self.cfg.overlay_packages:
                    cmd.extend(["--overlay", pkg])
                cmd.extend(["--", str(verify_path)])
            else:
                pp_parts = [td, str(workspace)]
                cmd = [self.cfg.python_bin, str(verify_path)]
            if existing_pp:
                pp_parts.append(existing_pp)
            env = {
                **os.environ,
                **self.cfg.extra_env,
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": os.pathsep.join(pp_parts),
            }
            try:
                p = subprocess.run(
                    cmd,
                    cwd=workspace,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.cfg.timeout_s,
                )
                return p.returncode, (p.stdout or "") + "\n" + (p.stderr or "")
            except subprocess.TimeoutExpired:
                return 124, f"Sandbox timed out after {self.cfg.timeout_s:.0f}s"

    def _run_docker(self, workspace: Path, verify_script_rel: str) -> tuple[int, str]:
        cname = f"rsi-op-verify-{uuid.uuid4().hex[:8]}"
        with tempfile.TemporaryDirectory(prefix="op-agent-harness-") as td:
            td_path = Path(td)
            self._write_harness(td_path)
            target = f"/work/{verify_script_rel}"
            if self.cfg.overlay_packages:
                (td_path / "_overlay_exec.py").write_text(OVERLAY_EXEC_SOURCE, encoding="utf-8")
                py_path = "/harness"
                exec_args = ["/harness/_overlay_exec.py"]
                for pkg in self.cfg.overlay_packages:
                    exec_args.extend(["--overlay", pkg])
                exec_args.extend(["--", target])
            else:
                py_path = "/harness:/work"
                exec_args = [target]
            cmd = [
                "docker", "run", "--rm", "--name", cname,
                *self.cfg.extra_args,
                "-v", f"{workspace}:/work:ro",
                "-v", f"{td}:/harness:ro",
                "-e", f"PYTHONPATH={py_path}",
                "--entrypoint", self.cfg.python_bin,
                self.cfg.docker_image,
                *exec_args,
            ]
            try:
                p = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.cfg.timeout_s,
                )
                return p.returncode, (p.stdout or "") + "\n" + (p.stderr or "")
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return 124, f"Docker sandbox timed out after {self.cfg.timeout_s:.0f}s"
