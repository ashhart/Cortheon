"""Hardware-aware concurrency curves and parallelism policy for Cortheon & God-Mode.

Adapted from `Maxrio9/loopcd-cortheon` (MIT) with extensions for Cortheon's
God-Mode (`PerfForge`, `AutoForge`) parallel stream budgeting.
"""

from __future__ import annotations

import ipaddress
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Optional
from urllib.parse import urlparse

from .client import CallSpec, TensorFoldClient

HardwareProfile = Literal["auto", "single_gpu", "multi_gpu", "api"]
ResolvedProfile = Literal["single_gpu", "multi_gpu", "api"]


@dataclass(frozen=True)
class ScalingCurve:
    """Measured or preset aggregate decode throughput (tok/s across all streams)."""

    c1_tok_s: float
    c2_tok_s: float
    c4_tok_s: float
    c8_tok_s: Optional[float] = None
    c16_tok_s: Optional[float] = None
    source: str = "preset"

    @property
    def speedup_c2(self) -> float:
        return (self.c2_tok_s / self.c1_tok_s) if self.c1_tok_s > 0 else 1.0

    @property
    def eff_c2(self) -> float:
        return self.speedup_c2 / 2.0

    @property
    def speedup_c4(self) -> float:
        return (self.c4_tok_s / self.c1_tok_s) if self.c1_tok_s > 0 else 1.0

    @property
    def eff_c4(self) -> float:
        return self.speedup_c4 / 4.0

    @property
    def speedup_c8(self) -> Optional[float]:
        if self.c8_tok_s is None or self.c1_tok_s <= 0:
            return None
        return self.c8_tok_s / self.c1_tok_s

    @classmethod
    def from_probe_json(cls, path: str | Path, arm: Optional[str] = None) -> "ScalingCurve":
        """Load a ScalingCurve from concurrency probe JSON output."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not data:
            raise ValueError(f"Empty or invalid probe JSON at {path}")
        arm_name = arm or next(iter(data.keys()))
        if arm_name not in data:
            raise KeyError(f"Arm {arm_name!r} not found in {path}")
        arm_obj = data[arm_name]
        waves = arm_obj.get("waves", arm_obj) if isinstance(arm_obj, dict) else {}
        return cls(
            c1_tok_s=float(waves["1"]["agg_tok_s"]),
            c2_tok_s=float(waves["2"]["agg_tok_s"]),
            c4_tok_s=float(waves["4"]["agg_tok_s"]),
            c8_tok_s=float(waves["8"]["agg_tok_s"]) if "8" in waves else None,
            c16_tok_s=float(waves["16"]["agg_tok_s"]) if "16" in waves else None,
            source=f"probe:{arm_name}",
        )


SINGLE_GPU_CONSERVATIVE_CURVE = ScalingCurve(
    c1_tok_s=98.11,
    c2_tok_s=108.06,
    c4_tok_s=148.98,
    c8_tok_s=187.61,
    source="preset_single_gpu_conservative",
)

SINGLE_GPU_V4_CURVE = ScalingCurve(
    c1_tok_s=161.39,
    c2_tok_s=208.23,
    c4_tok_s=283.83,
    c8_tok_s=393.84,
    c16_tok_s=567.98,
    source="preset_single_gpu_v4",
)

MULTI_GPU_CURVE = ScalingCurve(
    c1_tok_s=161.39,
    c2_tok_s=306.64,
    c4_tok_s=581.00,
    c8_tok_s=1065.17,
    source="preset_multi_gpu",
)

API_CURVE = ScalingCurve(
    c1_tok_s=120.0,
    c2_tok_s=240.0,
    c4_tok_s=480.0,
    c8_tok_s=960.0,
    source="preset_api",
)


@dataclass(frozen=True)
class ParallelismPolicy:
    """Resolved per-domain concurrency and escalation policy."""

    profile: ResolvedProfile
    scaling: ScalingCurve
    reason_streams: int
    think_streams: int
    code_streams: int
    god_perf_streams: int
    code_with_oracle_escalate: bool
    code_without_oracle_escalate: bool
    direct_code_thinking_budget: int
    direct_code_max_tokens: int
    allow_direct_consensus: bool
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_local_or_private_host(host: str) -> bool:
    clean = host.strip().lower().rstrip(".")
    if not clean or clean in {"localhost", "127.0.0.1", "::1", "0.0.0.0"} or clean.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(clean)
        return bool(ip.is_loopback or ip.is_private)
    except ValueError:
        return False


def infer_hardware_profile(
    base_url: str,
    requested: HardwareProfile = "auto",
    *,
    is_tensorfold: bool = True,
    max_parallel_hint: Optional[int] = None,
) -> ResolvedProfile:
    """Resolve deployment topology (`single_gpu`, `multi_gpu`, or `api`) from CLI/config & endpoint URL."""
    _ = max_parallel_hint
    if requested in ("single_gpu", "multi_gpu", "api"):
        return requested  # type: ignore[return-value]

    parsed = urlparse(base_url if "://" in base_url else f"http://{base_url}")
    host = (parsed.hostname or "").lower()
    if host in {"127.0.0.1", "localhost", "::1", "0.0.0.0"}:
        return "single_gpu"
    if is_tensorfold and _is_local_or_private_host(host):
        return "single_gpu"
    return "api"


def build_parallelism_policy(
    profile: ResolvedProfile,
    *,
    num_streams: int = 4,
    deep: bool = False,
    scaling: Optional[ScalingCurve] = None,
    code_speedup_threshold: float = 1.50,
) -> ParallelismPolicy:
    """Compute stream budgets and escalation rules matched to hardware concurrency scaling."""
    streams = max(1, int(num_streams))

    if profile == "single_gpu":
        curve = scaling or SINGLE_GPU_CONSERVATIVE_CURVE
        reason_streams = min(streams, 4)
        think_streams = min(streams, 4) if (curve.speedup_c4 >= 2.20 or deep) else min(streams, 3)
        code_streams = min(streams, 3 if curve.speedup_c4 >= 2.40 else 2) if deep else min(streams, 2)
        god_perf_streams = min(streams, 4) if (curve.speedup_c4 >= 2.00 or deep) else min(streams, 2)
        code_without_oracle_escalate = bool(deep or curve.speedup_c2 >= code_speedup_threshold)
        summary = (
            f"single_gpu ({curve.source}): c2={curve.speedup_c2:.2f}x, c4={curve.speedup_c4:.2f}x; "
            f"streams(R={reason_streams}, T={think_streams}, C={code_streams}, Perf={god_perf_streams}); "
            f"unoracled_code={'escalate' if code_without_oracle_escalate else 'direct_code'}"
        )
        return ParallelismPolicy(
            profile=profile,
            scaling=curve,
            reason_streams=reason_streams,
            think_streams=think_streams,
            code_streams=code_streams,
            god_perf_streams=god_perf_streams,
            code_with_oracle_escalate=True,
            code_without_oracle_escalate=code_without_oracle_escalate,
            direct_code_thinking_budget=22000,
            direct_code_max_tokens=28672,
            allow_direct_consensus=False,
            summary=summary,
        )

    default_curve = MULTI_GPU_CURVE if profile == "multi_gpu" else API_CURVE
    curve = scaling or default_curve
    reason_streams = min(streams, 4)
    think_streams = min(streams, 4)
    code_streams = min(streams, 4)
    god_perf_streams = min(streams, 4)
    summary = (
        f"{profile} ({curve.source}): c2={curve.speedup_c2:.2f}x, c4={curve.speedup_c4:.2f}x; "
        f"streams(R={reason_streams}, T={think_streams}, C={code_streams}, Perf={god_perf_streams}); "
        f"unoracled_code=escalate"
    )
    return ParallelismPolicy(
        profile=profile,
        scaling=curve,
        reason_streams=reason_streams,
        think_streams=think_streams,
        code_streams=code_streams,
        god_perf_streams=god_perf_streams,
        code_with_oracle_escalate=True,
        code_without_oracle_escalate=True,
        direct_code_thinking_budget=22000,
        direct_code_max_tokens=28672,
        allow_direct_consensus=False,
        summary=summary,
    )


async def probe_live_scaling(
    client: TensorFoldClient,
    *,
    tokens_per_stream: int = 256,
) -> Optional[ScalingCurve]:
    """Run a bounded live C={1,2,4} concurrency probe against `client`. Returns None on failure."""
    base_prompt = (
        "Derive and explain step by step how a binary indexed tree supports point updates and "
        "range prefix queries in O(log n) time and O(n) space, including index bit-manipulation invariants."
    )
    try:
        await client.probe()
        toks = max(64, int(tokens_per_stream))
        agg_by_c: dict[int, float] = {}
        for conc in (1, 2, 4):
            specs = [
                CallSpec(
                    messages=[{"role": "user", "content": f"{base_prompt} [hw_probe_c{conc}_{idx}]"}],
                    tag=f"hw_probe_c{conc}_{idx}",
                    max_tokens=toks,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=0,
                    min_p=0.0,
                    seed=700 + conc * 10 + idx,
                    enable_thinking=False,
                    loop_guard=False,
                )
                for idx in range(conc)
            ]
            t0 = time.perf_counter()
            results = await client.batch(specs)
            wall_s = time.perf_counter() - t0
            if wall_s <= 0 or not results or not all(r.ok for r in results):
                return None
            total_comp = sum(r.completion_tokens for r in results)
            if total_comp <= 0:
                return None
            agg_by_c[conc] = round(total_comp / wall_s, 2)

        return ScalingCurve(
            c1_tok_s=agg_by_c[1],
            c2_tok_s=agg_by_c[2],
            c4_tok_s=agg_by_c[4],
            source="measured",
        )
    except Exception:
        return None
