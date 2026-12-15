"""A10 saturation scorecard + H100 readiness rubric (pure python, unit-tested).

Philosophy: *fix the workload before you buy a bigger GPU.* If an A10 is starved by the
input pipeline, the CPU, or Python overhead, an H100 (~8x the BF16 tensor peak) will be
starved even harder and you'll pay ~4-6x more per hour for the same idle time.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass

PASS, WARN, FAIL, NA = "PASS", "WARN", "FAIL", "N/A"


@dataclass(frozen=True)
class Thresholds:
    gpu_util_mean_pass: float = 90.0  # NVML "kernel running" %, sustained
    gpu_util_mean_warn: float = 75.0
    mfu_pass: float = 0.35  # vs dense tensor peak for the run's precision
    mfu_warn: float = 0.20
    data_wait_frac_pass: float = 0.05  # dataloader wait share of step time
    data_wait_frac_warn: float = 0.15
    mem_used_frac_pass: float = 0.70  # peak memory used / total; low => grow batch
    mem_used_frac_warn: float = 0.40
    power_frac_pass: float = 0.80  # mean power / power limit
    power_frac_warn: float = 0.60
    h2d_frac_pass: float = 0.05
    h2d_frac_warn: float = 0.15


@dataclass
class Check:
    name: str
    value: float | None
    status: str
    target: str
    advice: str


def _band(value: float | None, pass_at: float, warn_at: float, higher_is_better: bool = True) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return NA
    if higher_is_better:
        return PASS if value >= pass_at else WARN if value >= warn_at else FAIL
    return PASS if value <= pass_at else WARN if value <= warn_at else FAIL


def evaluate(m: Mapping[str, float | None], t: Thresholds = Thresholds()) -> list[Check]:
    """Score one run's summary metrics.

    Expected keys (missing => N/A): gpu_util_mean, mfu, data_wait_frac, h2d_frac,
    mem_used_frac_max, power_frac_of_limit_mean, throttle_thermal_frac.
    """
    g = m.get
    checks = [
        Check(
            "gpu_busy",
            g("gpu_util_mean"),
            _band(g("gpu_util_mean"), t.gpu_util_mean_pass, t.gpu_util_mean_warn),
            f">= {t.gpu_util_mean_pass:.0f}% sustained",
            "GPU idles between kernels: input pipeline, host sync (.item()/print), or Python overhead.",
        ),
        Check(
            "mfu",
            g("mfu"),
            _band(g("mfu"), t.mfu_pass, t.mfu_warn),
            f">= {t.mfu_pass:.0%} of dense tensor peak",
            "Kernels busy but slow: use AMP bf16, channels_last, torch.compile, larger batch.",
        ),
        Check(
            "input_pipeline",
            g("data_wait_frac"),
            _band(g("data_wait_frac"), t.data_wait_frac_pass, t.data_wait_frac_warn, higher_is_better=False),
            f"<= {t.data_wait_frac_pass:.0%} of step",
            "Dataloader-bound: more workers, pin_memory, persistent_workers, GPU decode (DALI/nvjpeg), cache.",
        ),
        Check(
            "h2d_copy",
            g("h2d_frac"),
            _band(g("h2d_frac"), t.h2d_frac_pass, t.h2d_frac_warn, higher_is_better=False),
            f"<= {t.h2d_frac_pass:.0%} of step",
            "Host->device copies on the critical path: pin_memory + non_blocking, uint8 transfer + GPU normalize.",
        ),
        Check(
            "memory_headroom",
            g("mem_used_frac_max"),
            _band(g("mem_used_frac_max"), t.mem_used_frac_pass, t.mem_used_frac_warn),
            f">= {t.mem_used_frac_pass:.0%} of 24 GB used",
            "Lots of free HBM/GDDR: increase batch size (scale LR) before concluding you need 80 GB.",
        ),
        Check(
            "power_draw",
            g("power_frac_of_limit_mean"),
            _band(g("power_frac_of_limit_mean"), t.power_frac_pass, t.power_frac_warn),
            f">= {t.power_frac_pass:.0%} of power limit",
            "Low power at high 'util' => light kernels/latency bound; "
            "a saturated A10G runs near its 300 W limit (150 W on a datasheet A10).",
        ),
    ]
    thermal = g("throttle_thermal_frac")
    if thermal is not None:
        checks.append(
            Check(
                "no_thermal_throttle",
                thermal,
                PASS if thermal < 0.05 else WARN,
                "< 5% of samples throttled",
                "Clocks reduced for thermal/HW reasons - not fixable by you on serverless; note it and re-run.",
            )
        )
    return checks


def decide(checks: list[Check]) -> dict[str, str]:
    """Turn checks into a H100 readiness decision."""
    by = {c.name: c.status for c in checks}
    fails = [c.name for c in checks if c.status == FAIL]
    warns = [c.name for c in checks if c.status == WARN]
    pipeline_bound = by.get("input_pipeline") == FAIL or by.get("gpu_busy") == FAIL
    core_pass = all(by.get(k) == PASS for k in ("gpu_busy", "mfu", "input_pipeline"))
    if pipeline_bound:
        verdict = "FIX_FIRST"
        reason = "GPU is starved (idle time / dataloader). A faster GPU will idle more; fix the input pipeline first."
    elif fails:
        verdict = "FIX_FIRST"
        reason = f"Failing checks: {', '.join(fails)}. Apply the optimization ladder before scaling."
    elif not core_pass:
        verdict = "TUNE_THEN_SCALE"
        reason = f"No hard failures; tune {', '.join(warns) or 'MFU / utilization'} (AMP, compile, batch) then trial an H100."
    else:
        verdict = "READY_FOR_H100"
        reason = (
            "A10 is saturated (busy, high MFU, no input stalls)"
            + (f"; minor warnings: {', '.join(warns)}" if warns else "")
            + ". Benchmark 1xH100 with the same code and compare cost per sample."
        )
    return {"verdict": verdict, "reason": reason, "fails": ",".join(fails), "warns": ",".join(warns)}


def checks_to_rows(run_name: str, checks: list[Check]) -> list[dict]:
    return [{"run_name": run_name, **asdict(c)} for c in checks]


def cost_per_million_samples(samples_per_s: float, usd_per_hour: float) -> float:
    """$ per 1M samples at a given throughput and hourly price."""
    if samples_per_s <= 0:
        return float("inf")
    return usd_per_hour / (samples_per_s * 3600.0) * 1e6


def h100_breakeven_speedup(a10_usd_per_hour: float, h100_usd_per_hour: float) -> float:
    """Speedup H100 must deliver over A10 to match A10 cost-per-sample."""
    if a10_usd_per_hour <= 0:
        raise ValueError("a10_usd_per_hour must be > 0")
    return h100_usd_per_hour / a10_usd_per_hour
