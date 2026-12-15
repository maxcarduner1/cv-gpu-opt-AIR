"""Steady-state GPU utilization: metrics computed only over the *timed* measurement window(s).

Why this exists: MLflow's *System metrics* tab (``system/gpu_0_utilization_percentage``) averages over the whole run,
which includes model build, cuDNN autotune / warmup, ``torch.compile`` (~1 min per compiled config), the max-batch
search and artifact logging. For a short benchmark run most of the wall clock is setup, so the whole-run average can
read ~50 % while the GPU is ~100 % busy during the steps that are actually timed.

The ``steady_state/*`` metrics answer "how busy was the GPU while the workload was running?":

=====================================  ===========================================================================
``steady_state/gpu_util_mean``         mean NVML util over samples inside the timed window(s)
``steady_state/gpu_util_p50`` / p05    median / 5th percentile of those samples (p05 shows dips)
``steady_state/gap_frac``              GPU idle gap share of the step (CUDA events), where measured
``steady_state/timed_seconds``         total length of the timed window(s)
``steady_state/run_seconds``           wall clock of the whole MLflow run (what the System-metrics tab spans)
``steady_state/wall_clock_share_timed``  timed_seconds / run_seconds
``steady_state/n_samples``             NVML samples inside the window(s)
=====================================  ===========================================================================

Window boundaries are logged as params (``steady_state.window_start_epoch_s`` / ``..._end_epoch_s``, epoch seconds)
so a reader can locate them on the System-metrics timeline.

Pure python (no torch / NVML) so it is unit-testable without a GPU.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .metrics import mean, percentile

PREFIX = "steady_state/"
Window = tuple[float, float]


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def normalize_windows(windows: Iterable[Sequence[float | None]]) -> list[Window]:
    """Drop invalid windows (missing / non-finite / end < start), sort, and merge overlaps."""
    valid = sorted((float(s), float(e)) for s, e in windows if _finite(s) and _finite(e) and float(e) >= float(s))
    merged: list[Window] = []
    for s, e in valid:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def total_seconds(windows: Iterable[Sequence[float | None]]) -> float:
    """Length of the union of ``windows`` (overlaps counted once)."""
    return sum(e - s for s, e in normalize_windows(windows))


def slice_samples(
    samples: Sequence[Mapping[str, Any]], windows: Iterable[Sequence[float | None]], ts_key: str = "ts"
) -> list[Mapping[str, Any]]:
    """Samples whose timestamp falls inside any window (inclusive bounds)."""
    ws = normalize_windows(windows)
    out = []
    for s in samples:
        t = s.get(ts_key)
        if _finite(t) and any(a <= float(t) <= b for a, b in ws):
            out.append(s)
    return out


def wall_clock_share(timed_s: float | None, run_s: float | None) -> float:
    """timed / run, clipped to [0, 1]; NaN if either is missing or run_s <= 0."""
    if not (_finite(timed_s) and _finite(run_s)) or float(run_s) <= 0:
        return float("nan")
    return min(max(float(timed_s) / float(run_s), 0.0), 1.0)


def time_weighted_mean(values: Sequence[float | None], weights: Sequence[float | None]) -> float:
    """sum(v*w)/sum(w) over pairs where both are finite and w > 0; NaN if none."""
    pairs = [(float(v), float(w)) for v, w in zip(values, weights, strict=True) if _finite(v) and _finite(w) and w > 0]
    tot = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / tot if tot > 0 else float("nan")


def util_stats(samples: Sequence[Mapping[str, Any]], key: str = "gpu_util") -> dict[str, float]:
    vals = [float(s[key]) for s in samples if _finite(s.get(key))]
    if not vals:
        return {"n_samples": 0.0}
    return {
        "gpu_util_mean": mean(vals),
        "gpu_util_p50": percentile(vals, 50),
        "gpu_util_p05": percentile(vals, 5),
        "n_samples": float(len(vals)),
    }


def steady_state_metrics(
    samples: Sequence[Mapping[str, Any]],
    windows: Iterable[Sequence[float | None]],
    run_seconds: float | None = None,
    gap_frac: float | None = None,
    prefix: str = PREFIX,
) -> dict[str, float]:
    """``steady_state/*`` metrics for one run from NVML sampler rows and its timed window(s)."""
    ws = normalize_windows(windows)
    timed = sum(e - s for s, e in ws)
    out: dict[str, float] = dict(util_stats(slice_samples(samples, ws)))
    out["timed_seconds"] = timed
    if _finite(run_seconds):
        out["run_seconds"] = float(run_seconds)
        out["wall_clock_share_timed"] = wall_clock_share(timed, run_seconds)
    if _finite(gap_frac):
        out["gap_frac"] = float(gap_frac)
    return {f"{prefix}{k}": v for k, v in out.items()}


def aggregate_runs(
    per_run: Sequence[Mapping[str, Any]],
    parent_run_seconds: float | None = None,
    pooled_samples: Sequence[Mapping[str, Any]] | None = None,
    prefix: str = PREFIX,
) -> dict[str, float]:
    """Aggregate child runs' ``steady_state/*`` metrics for a parent run.

    * ``gpu_util_mean`` and ``gap_frac``: weighted by each child's ``timed_seconds``. Children sample at the same
      rate, so this equals the mean over the pooled samples.
    * ``gpu_util_p50`` / ``gpu_util_p05``: **exact** percentiles over ``pooled_samples``, the children's in-window
      NVML samples. A weighted average of percentiles is not a percentile. ``percentiles_pooled`` is 1 only when at
      least one pooled sample exists; if ``pooled_samples`` is None or holds no usable sample, they fall back to the
      timed_seconds-weighted average of the child percentiles and ``percentiles_pooled`` is 0.
    * ``gpu_util_p05_min``: worst child p05 (diagnostic).
    * ``timed_seconds``: sum over children. ``run_seconds`` / ``wall_clock_share_timed``: the parent's wall clock and
      timed / parent.
    """
    def col(k: str) -> list[float | None]:
        return [r.get(f"{prefix}{k}") for r in per_run]

    timed = col("timed_seconds")
    total_timed = sum(float(t) for t in timed if _finite(t))
    out: dict[str, float] = {
        "gpu_util_mean": time_weighted_mean(col("gpu_util_mean"), timed),
        "gap_frac": time_weighted_mean(col("gap_frac"), timed),
        "gpu_util_p05_min": min((float(v) for v in col("gpu_util_p05") if _finite(v)), default=float("nan")),
        "timed_seconds": total_timed,
        "n_runs": float(sum(1 for t in timed if _finite(t))),
    }
    pooled = util_stats(pooled_samples) if pooled_samples is not None else {"n_samples": 0.0}
    if pooled["n_samples"] > 0:
        out["gpu_util_p50"] = pooled["gpu_util_p50"]
        out["gpu_util_p05"] = pooled["gpu_util_p05"]
        out["n_samples"] = pooled["n_samples"]
        out["percentiles_pooled"] = 1.0
    else:  # no pooled samples (None, empty, or none with a finite gpu_util): fall back, and say so
        out["gpu_util_p50"] = time_weighted_mean(col("gpu_util_p50"), timed)
        out["gpu_util_p05"] = time_weighted_mean(col("gpu_util_p05"), timed)
        out["percentiles_pooled"] = 0.0
    if _finite(parent_run_seconds):
        out["run_seconds"] = float(parent_run_seconds)
        out["wall_clock_share_timed"] = wall_clock_share(total_timed, parent_run_seconds)
    return {f"{prefix}{k}": v for k, v in out.items() if not (isinstance(v, float) and math.isnan(v))}


def parent_aggregate(
    rungs: Sequence[Mapping[str, Any]],
    parent_run_seconds: float | None,
    baseline_name: str | None = None,
    prefix: str = PREFIX,
) -> dict[str, float]:
    """Parent-run contract for a ladder of child runs.

    ``rungs``: dicts with ``name``, ``steady_state`` (the child's steady_state/* metrics) and optionally
    ``window_samples`` (the child's in-window NVML rows, which give exact pooled percentiles). Returns
    :func:`aggregate_runs` over all rungs, plus ``gpu_util_mean_excl_baseline`` and ``gap_frac_excl_baseline``
    (every rung except ``baseline_name``).
    """
    ss = [r.get("steady_state") or {} for r in rungs]
    have_samples = bool(rungs) and all("window_samples" in r for r in rungs)
    pooled = [s for r in rungs for s in r["window_samples"]] if have_samples else None
    out = aggregate_runs(ss, parent_run_seconds=parent_run_seconds, pooled_samples=pooled, prefix=prefix)
    rest = [r.get("steady_state") or {} for r in rungs if r.get("name") != baseline_name]
    excl = aggregate_runs(rest, prefix=prefix)
    for k in ("gpu_util_mean", "gap_frac"):
        if f"{prefix}{k}" in excl:
            out[f"{prefix}{k}_excl_baseline"] = excl[f"{prefix}{k}"]
    return out


def window_params(windows: Iterable[Sequence[float | None]], param_prefix: str = "steady_state.") -> dict[str, str]:
    """MLflow params locating the timed window(s) on the System-metrics timeline (epoch seconds)."""
    ws = normalize_windows(windows)
    if not ws:
        return {}
    return {
        f"{param_prefix}window_start_epoch_s": f"{ws[0][0]:.3f}",
        f"{param_prefix}window_end_epoch_s": f"{ws[-1][1]:.3f}",
        f"{param_prefix}n_windows": str(len(ws)),
    }
