"""Hardware backend profiles and Roofline parameters."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    vendor: str                 # "nvidia" | "ascend"
    arch: str                   # e.g. "sm_121", "910b", "a3"
    l2_mb: float
    spec_bw_gbps: float
    sustained_bw_gbps: float
    cold_pool_mb: float
    graph_api: str              # "cuda_graph" | "acl_graph"
    jit_warning_pattern: str
    status: str = "verified"    # "verified" | "validating"
    notes: str = ""

    def ideal_ms(self, bytes_count: float) -> float:
        """Theoretical floor in ms using sustained DRAM bandwidth."""
        if self.sustained_bw_gbps <= 0:
            return 0.0
        return (bytes_count / 1e6) / self.sustained_bw_gbps

    def to_dict(self) -> dict:
        return asdict(self)


PROFILES: dict[str, HardwareProfile] = {
    "gb10-sm121": HardwareProfile(
        name="gb10-sm121",
        vendor="nvidia",
        arch="sm_121",
        l2_mb=24.0,
        spec_bw_gbps=273.0,
        sustained_bw_gbps=250.0,
        cold_pool_mb=96.0,
        graph_api="cuda_graph",
        jit_warning_pattern=r"Triton kernel JIT compilation during inference:\s*(\S+)",
        status="verified",
        notes="NVIDIA DGX Spark GB10 (121 GiB unified LPDDR5X, compute capability (12, 1)).",
    ),
    "ascend-910b": HardwareProfile(
        name="ascend-910b",
        vendor="ascend",
        arch="910b",
        l2_mb=192.0,
        spec_bw_gbps=1600.0,
        sustained_bw_gbps=1200.0,
        cold_pool_mb=384.0,
        graph_api="acl_graph",
        jit_warning_pattern=r"(JIT|compile).*during inference",
        status="validating",
        notes="Ascend 910B (🟡 验证中: CANN / vllm-ascend 适配与实机验收进行中).",
    ),
    "ascend-a3": HardwareProfile(
        name="ascend-a3",
        vendor="ascend",
        arch="a3",
        l2_mb=192.0,
        spec_bw_gbps=1600.0,
        sustained_bw_gbps=1200.0,
        cold_pool_mb=384.0,
        graph_api="acl_graph",
        jit_warning_pattern=r"(JIT|compile).*during inference",
        status="validating",
        notes="Atlas A3 / 910_93 (🟡 验证中: CANN 9.2.1 / vllm-ascend).",
    ),
    "h100-sm90": HardwareProfile(
        name="h100-sm90",
        vendor="nvidia",
        arch="sm_90",
        l2_mb=50.0,
        spec_bw_gbps=3350.0,
        sustained_bw_gbps=2800.0,
        cold_pool_mb=200.0,
        graph_api="cuda_graph",
        jit_warning_pattern=r"Triton kernel JIT compilation during inference:\s*(\S+)",
        status="verified",
        notes="NVIDIA H100 SXM5 80GB HBM3.",
    ),
}


def get_profile(name: str, **overrides) -> HardwareProfile:
    if name not in PROFILES:
        avail = ", ".join(sorted(PROFILES))
        raise ValueError(f"Unknown hardware profile {name!r}; available: {avail}")
    base = PROFILES[name]
    filtered = {k: v for k, v in overrides.items() if v is not None}
    if not filtered:
        return base
    return HardwareProfile(**{**asdict(base), **filtered})
