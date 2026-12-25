"""Exclusive device locking, sandbox execution, and 4-gate verification evaluator."""
from __future__ import annotations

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


def evaluate_gates(
    report: dict | None,
    thresholds: GateThresholds,
    hw: HardwareProfile,
    exit_code: int = 0,
    raw_output: str = "",
) -> GateDecision:
    """Evaluate all 4 mandatory gates: accuracy, graph, jit, speedup."""
    if exit_code != 0:
        return GateDecision(
            passed=False,
            failed_gates=["compile"],
            summary=f"Verification script exited with code {exit_code}",
            repair_hint="修复编译/运行时错误（确保包含真实张量布局与边界守卫如 e<0、mask_n），再重新运行验证。",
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

    cases = report.get("cases") or []
    if not cases:
        return GateDecision(
            passed=False,
            failed_gates=["protocol"],
            summary="Report contains no test cases",
            repair_hint="请在 report['cases'] 中至少给出所有受影响 M 的精度/Graph/首调 JIT/冷 L2 耗时结果。",
            raw_output=raw_output[-2500:],
        )

    # Gate 1: Accuracy
    acc_errs: list[str] = []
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
        hints.append("精度门控未通过：" + "; ".join(acc_errs[:5]) + "。保持 FP32 累加，核对 scale 布局与 mask。")
    details["accuracy_errors"] = acc_errs

    # Gate 2: Graph capture & replay
    graph_errs: list[str] = []
    if thresholds.require_graph:
        for c in cases:
            if not c.get("graph_ok", False):
                graph_errs.append(f"M={c.get('m')}: graph_ok={c.get('graph_ok')}")
    if graph_errs:
        failed.append("graph")
        hints.append(f"{hw.graph_api} 门控未通过：" + "; ".join(graph_errs[:5]) + "。避免捕获期间分配动态 host 控制流或触发编译。")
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
        hints.append("推理期 JIT 门控未通过：" + "; ".join(jit_errs[:5]) + "。请在模型加载期预热所有 Triton 特化尺寸（注意 M%16==0 等整除特化）。")
    details["jit_errors"] = jit_errs

    # Gate 4: Cold-L2 speedup & multi-M no-regression
    spd_errs: list[str] = []
    reg_errs: list[str] = []
    pool_mb = float(report.get("pool_mb", 0.0) or 0.0)
    cold_l2 = bool(report.get("cold_l2", False) or pool_mb >= hw.cold_pool_mb)
    if thresholds.require_cold_l2 and not cold_l2:
        spd_errs.append(f"pool_mb={pool_mb:.1f} < cold_pool_mb={hw.cold_pool_mb:.1f}")

    primary_m = report.get("primary_m", 1)
    primary_case = next((c for c in cases if c.get("m") == primary_m), cases[0])
    base_ms = primary_case.get("baseline_ms")
    cand_ms = primary_case.get("steady_ms")
    calls_per_tok = float(report.get("calls_per_tok", 1.0) or 1.0)
    speedup = None
    tok_delta_ms = None
    if base_ms and cand_ms and cand_ms > 0:
        speedup = base_ms / cand_ms
        tok_delta_ms = (base_ms - cand_ms) * calls_per_tok
        if speedup < thresholds.min_speedup_ratio and tok_delta_ms < thresholds.min_tok_delta_ms:
            spd_errs.append(
                f"primary M={primary_case.get('m')}: speedup={speedup:.3f}x (<{thresholds.min_speedup_ratio}x) "
                f"and tok_delta={tok_delta_ms:.3f}ms (<{thresholds.min_tok_delta_ms:.2f}ms)"
            )
    else:
        spd_errs.append("missing baseline_ms/steady_ms on primary case")

    for c in cases:
        bm = c.get("baseline_ms")
        cm = c.get("steady_ms")
        if bm and cm and bm > 0 and cm / bm > thresholds.max_regression_ratio:
            reg_errs.append(f"M={c.get('m')}: {cm:.3f}ms vs base {bm:.3f}ms ({cm/bm:.2f}x)")

    if reg_errs:
        failed.append("multi_m_regression")
        hints.append("多档并发退化门控未通过：" + "; ".join(reg_errs[:5]) + "。改为权重单次流式复用或收紧 _MAX_M 触发上限。")
    if spd_errs:
        failed.append("speedup")
        hints.append("冷 L2 收益门控未通过：" + "; ".join(spd_errs[:5]) + "。若已贴近硬件带宽墙请直接放弃该假设。")

    details.update(
        {
            "cold_l2": cold_l2,
            "pool_mb": pool_mb,
            "speedup": round(speedup, 4) if speedup is not None else None,
            "tok_delta_ms": round(tok_delta_ms, 4) if tok_delta_ms is not None else None,
            "speedup_errors": spd_errs,
            "regression_errors": reg_errs,
        }
    )

    passed = not failed
    fatal_headroom = (failed == ["speedup"]) and not reg_errs and cold_l2
    summary = (
        f"ALL 4 GATES PASSED (primary M={primary_case.get('m')}: "
        f"{speedup:.2f}x, -{tok_delta_ms:.3f} ms/tok)"
        if passed
        else f"FAILED gates: {', '.join(failed)}"
    )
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
    ):
        self.cfg = cfg
        self.thresholds = thresholds
        self.hw = hw
        self.mock_fn = mock_fn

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
        return evaluate_gates(report, self.thresholds, self.hw, exit_code=rc, raw_output=out)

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
