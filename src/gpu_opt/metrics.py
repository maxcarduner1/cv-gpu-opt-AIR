"""Pure-python metric math: MFU, throughput, step-time breakdown, NVML sample aggregation.

No torch / NVML imports here so it is unit-testable on a laptop without a GPU.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

from .hw import A10, GpuSpec

# Analytic fallback FLOPs (forward pass, per 224x224 image, multiply-add = 2 FLOPs).
# ResNet-50: ~4.1 GMACs => ~8.2 GFLOPs forward. Training ~= 3x forward (fwd + 2x bwd).
RESNET50_FWD_FLOPS_224 = 8.2e9
TRAIN_FLOPS_MULTIPLIER = 3.0


def training_flops_per_sample(fwd_flops_per_sample: float, multiplier: float = TRAIN_FLOPS_MULTIPLIER) -> float:
    """fwd+bwd FLOPs/sample from forward FLOPs (bwd ~= 2x fwd)."""
    return fwd_flops_per_sample * multiplier


def achieved_tflops(flops_per_step: float, step_time_s: float) -> float:
    if step_time_s <= 0:
        raise ValueError("step_time_s must be > 0")
    return flops_per_step / step_time_s / 1e12


def mfu(flops_per_step: float, step_time_s: float, peak_tflops: float, num_gpus: int = 1) -> float:
    """Model FLOPs Utilization in [0, 1]: achieved model FLOP/s / (peak FLOP/s * num_gpus)."""
    if peak_tflops <= 0 or num_gpus <= 0:
        raise ValueError("peak_tflops and num_gpus must be > 0")
    return achieved_tflops(flops_per_step, step_time_s) / (peak_tflops * num_gpus)


def mfu_from_throughput(
    samples_per_s: float, train_flops_per_sample: float, spec: GpuSpec = A10, precision: str = "bf16", num_gpus: int = 1
) -> float:
    """MFU computed from throughput: (samples/s * FLOPs/sample) / peak."""
    if samples_per_s < 0:
        raise ValueError("samples_per_s must be >= 0")
    return (samples_per_s * train_flops_per_sample) / (spec.peak_tflops(precision) * 1e12 * num_gpus)


def throughput(samples: int, seconds: float) -> float:
    if seconds <= 0:
        raise ValueError("seconds must be > 0")
    return samples / seconds


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in [0, 100]) without numpy."""
    if not values:
        return float("nan")
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    k = (len(xs) - 1) * (q / 100.0)
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return float(xs[int(k)])
    return float(xs[lo] + (xs[hi] - xs[lo]) * (k - lo))


def mean(values: Iterable[float]) -> float:
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(sum(vals) / len(vals)) if vals else float("nan")


def step_breakdown(phase_ms: Mapping[str, Sequence[float]]) -> dict[str, float]:
    """Aggregate per-step phase timings (ms) into mean ms + fraction of total step.

    ``phase_ms`` e.g. {"data_wait": [...], "h2d": [...], "forward": [...], "backward": [...],
    "optimizer": [...]}; returns {"<phase>_ms": mean, "<phase>_frac": share, "step_ms": sum}.
    """
    out: dict[str, float] = {}
    means = {k: mean(v) for k, v in phase_ms.items() if len(v) > 0}
    total = sum(m for m in means.values() if not math.isnan(m))
    for k, m in means.items():
        out[f"{k}_ms"] = m
        out[f"{k}_frac"] = (m / total) if total > 0 else float("nan")
    out["step_ms"] = total
    return out


# NVML clock-throttle reason bitmask (nvmlClocksEventReasons / nvmlClocksThrottleReasons).
THROTTLE_REASONS = {
    0x0000000000000001: "gpu_idle",
    0x0000000000000002: "applications_clocks_setting",
    0x0000000000000004: "sw_power_cap",
    0x0000000000000008: "hw_slowdown",
    0x0000000000000010: "sync_boost",
    0x0000000000000020: "sw_thermal_slowdown",
    0x0000000000000040: "hw_thermal_slowdown",
    0x0000000000000080: "hw_power_brake_slowdown",
    0x0000000000000100: "display_clock_setting",
}


def decode_throttle_reasons(mask: int | None) -> list[str]:
    if not mask:
        return []
    return [name for bit, name in THROTTLE_REASONS.items() if mask & bit]


def summarize_nvml_samples(samples: Sequence[Mapping[str, float]], tdp_w: float | None = None) -> dict[str, float]:
    """Aggregate NVML sampler rows into summary stats.

    Each sample may contain: gpu_util, mem_util, mem_used_mb, mem_total_mb, power_w,
    power_limit_w, sm_clock_mhz, sm_clock_max_mhz, temp_c, throttle_mask.
    Returns means, p50/p95 for util, fraction of samples >= 90% util, power and clock ratios,
    and the fraction of samples with power-cap / thermal throttling.
    """
    if not samples:
        return {}

    def col(key: str) -> list[float]:
        return [float(s[key]) for s in samples if s.get(key) is not None]

    out: dict[str, float] = {"n_samples": float(len(samples))}
    util = col("gpu_util")
    if util:
        out.update(
            gpu_util_mean=mean(util),
            gpu_util_p50=percentile(util, 50),
            gpu_util_p05=percentile(util, 5),
            gpu_util_frac_ge90=sum(1 for u in util if u >= 90) / len(util),
        )
    for key in ("mem_util", "temp_c", "power_w", "sm_clock_mhz"):
        vals = col(key)
        if vals:
            out[f"{key}_mean"] = mean(vals)
            out[f"{key}_max"] = max(vals)
    used, total = col("mem_used_mb"), col("mem_total_mb")
    if used and total:
        out["mem_used_mb_max"] = max(used)
        out["mem_used_frac_max"] = max(used) / max(total)
    power, limit = col("power_w"), col("power_limit_w")
    limit_w = (max(limit) if limit else None) or tdp_w
    if power and limit_w:
        out["power_frac_of_limit_mean"] = mean(power) / limit_w
    clk, clk_max = col("sm_clock_mhz"), col("sm_clock_max_mhz")
    if clk and clk_max:
        out["sm_clock_frac_of_max_mean"] = mean(clk) / max(clk_max)
    masks = [int(s.get("throttle_mask") or 0) for s in samples]
    power_bits, thermal_bits = 0x4 | 0x80, 0x20 | 0x40 | 0x8
    out["throttle_power_frac"] = sum(1 for m in masks if m & power_bits) / len(masks)
    out["throttle_thermal_frac"] = sum(1 for m in masks if m & thermal_bits) / len(masks)
    return out
