"""MLflow helpers: experiment setup, system metrics, flattening + batched metric logging."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from typing import Any

TAG_PREFIX = "gpu_opt"


def setup_experiment(experiment_id: str | None = None, experiment_path: str | None = None) -> str:
    """Point MLflow at the bundle-managed experiment (id preferred, path fallback)."""
    import mlflow

    if experiment_id:
        exp = mlflow.set_experiment(experiment_id=experiment_id)
    elif experiment_path:
        exp = mlflow.set_experiment(experiment_path)
    else:
        raise ValueError("Provide experiment_id or experiment_path")
    return exp.experiment_id


def enable_system_metrics(sampling_interval_s: float = 1.0) -> bool:
    """Turn on MLflow system metrics (CPU/RAM/disk/net + GPU util/mem/power via pynvml).

    Default sampling is 10 s; we lower it so short benchmark runs still get points.
    """
    try:
        import mlflow
        import psutil  # noqa: F401 - without it, mlflow.start_run() raises once system metrics are enabled

        mlflow.enable_system_metrics_logging()
        try:
            mlflow.set_system_metrics_sampling_interval(sampling_interval_s)
            mlflow.set_system_metrics_samples_before_logging(1)
        except Exception:  # noqa: BLE001 - older MLflow
            pass
        return True
    except Exception:  # noqa: BLE001
        return False


def clean_metrics(d: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    """Keep finite numeric values; MLflow rejects NaN/inf/None. Keys get ``prefix``."""
    out: dict[str, float] = {}
    for k, v in d.items():
        if isinstance(v, bool):
            v = float(v)
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            out[f"{prefix}{k}"] = float(v)
    return out


def log_metrics_safe(d: Mapping[str, Any], prefix: str = "", step: int | None = None) -> None:
    import mlflow

    m = clean_metrics(d, prefix)
    if m:
        mlflow.log_metrics(m, step=step)


def log_timeseries(samples: Sequence[Mapping[str, Any]], keys: Sequence[str], prefix: str = "nvml/") -> int:
    """Log a sampler's rows as MLflow time series (step = sample index, real timestamps)."""
    import mlflow
    from mlflow.entities import Metric
    from mlflow.tracking import MlflowClient

    run = mlflow.active_run()
    if run is None or not samples:
        return 0
    batch: list[Metric] = []
    for i, s in enumerate(samples):
        ts_ms = int(float(s.get("ts", 0)) * 1000)
        for k in keys:
            v = s.get(k)
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                batch.append(Metric(key=f"{prefix}{k}", value=float(v), timestamp=ts_ms, step=i))
    client = MlflowClient()
    for i in range(0, len(batch), 1000):  # MLflow log_batch limit is 1000 metrics
        client.log_batch(run.info.run_id, metrics=batch[i : i + 1000])
    return len(batch)


def log_dict_artifact(obj: Any, name: str) -> None:
    import mlflow

    mlflow.log_text(json.dumps(obj, indent=2, default=str), name)


def standard_tags(notebook: str, pipeline_run_id: str | None, **extra: Any) -> dict[str, str]:
    tags = {f"{TAG_PREFIX}.notebook": notebook, f"{TAG_PREFIX}.pipeline_run_id": pipeline_run_id or "interactive"}
    for k, v in extra.items():
        tags[f"{TAG_PREFIX}.{k}"] = str(v)
    for env_key in ("DATABRICKS_RUNTIME_VERSION", "DB_ENVIRONMENT_VERSION"):
        if os.environ.get(env_key):
            tags[f"{TAG_PREFIX}.env.{env_key.lower()}"] = os.environ[env_key]
    return tags


def active_run_seconds(now: float | None = None) -> float | None:
    """Wall clock (s) since the active MLflow run started -- the span the System-metrics tab averages over."""
    import time

    import mlflow

    run = mlflow.active_run()
    if run is None or not run.info.start_time:
        return None
    return (now or time.time()) - run.info.start_time / 1000.0


def log_steady_state(
    samples: Sequence[Mapping[str, Any]],
    windows: Sequence[Sequence[float | None]],
    gap_frac: float | None = None,
    run_seconds: float | None = None,
) -> dict[str, float]:
    """Compute + log ``steady_state/*`` metrics and the window params for the active run (see gpu_opt.steady_state)."""
    import mlflow

    from . import steady_state

    run_s = run_seconds if run_seconds is not None else active_run_seconds()
    m = steady_state.steady_state_metrics(samples, windows, run_seconds=run_s, gap_frac=gap_frac)
    log_metrics_safe(m)
    params = steady_state.window_params(windows)
    if params:
        mlflow.log_params(params)
    return m
