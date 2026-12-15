"""torch.profiler wrapper that writes Chrome/TensorBoard traces to a local dir, then copies
them to a Unity Catalog volume and logs them as MLflow artifacts.

torch.profiler uses CUPTI's *activity/tracing* API (kernel timelines, memcpy, CPU ops), which
does NOT need the admin-only performance-counter permission. Hardware counter collection
(Nsight Compute style metrics) is a different CUPTI API and is typically blocked on
multi-tenant/serverless GPUs (ERR_NVGPUCTRPERM) - run 00_gpu_capability_probe to confirm.
"""

from __future__ import annotations

import glob
import os
import shutil
import time
from contextlib import contextmanager


def make_profiler(
    trace_dir: str,
    wait: int = 5,
    warmup: int = 3,
    active: int = 5,
    repeat: int = 1,
    record_shapes: bool = True,
    profile_memory: bool = True,
    with_stack: bool = True,
    with_flops: bool = True,
):
    """Return a configured ``torch.profiler.profile``; call ``prof.step()`` once per train step.

    The schedule skips ``wait`` steps (startup noise, cudnn autotune), warms up the
    profiler for ``warmup`` steps (traced but discarded) and records ``active`` steps.
    The TensorBoard handler writes ``*.pt.trace.json`` files, which are Chrome-trace format:
    open them in https://ui.perfetto.dev, chrome://tracing, or TensorBoard's profiler plugin.
    """
    import torch
    from torch.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler

    os.makedirs(trace_dir, exist_ok=True)
    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)
    return profile(
        activities=activities,
        schedule=schedule(wait=wait, warmup=warmup, active=active, repeat=repeat),
        on_trace_ready=tensorboard_trace_handler(trace_dir, use_gzip=False),
        record_shapes=record_shapes,
        profile_memory=profile_memory,
        with_stack=with_stack,
        with_flops=with_flops,
    )


def profiler_steps_needed(wait: int, warmup: int, active: int, repeat: int = 1) -> int:
    return (wait + warmup + active) * max(repeat, 1)


def key_averages_tables(prof, row_limit: int = 15) -> dict[str, str]:
    """Return the standard tables used in the demo (strings, ready to print / log_text)."""
    ka = prof.key_averages()
    tables = {}
    for sort_by, name in [
        ("self_cuda_time_total", "top_cuda_kernels"),
        ("self_cpu_time_total", "top_cpu_ops"),
        ("self_cuda_memory_usage", "top_cuda_memory"),
    ]:
        try:
            tables[name] = ka.table(sort_by=sort_by, row_limit=row_limit)
        except Exception as e:  # noqa: BLE001 - some sort keys unavailable without CUDA
            tables[name] = f"<unavailable: {e}>"
    try:
        tables["by_input_shape"] = prof.key_averages(group_by_input_shape=True).table(
            sort_by="self_cuda_time_total", row_limit=row_limit
        )
    except Exception as e:  # noqa: BLE001
        tables["by_input_shape"] = f"<unavailable: {e}>"
    return tables


def publish_traces(local_dir: str, volume_dir: str | None, artifact_path: str = "profiler_traces") -> dict:
    """Copy trace files to the UC volume and log them to the active MLflow run."""
    import mlflow

    files = sorted(glob.glob(os.path.join(local_dir, "**", "*"), recursive=True))
    files = [f for f in files if os.path.isfile(f)]
    result = {"n_files": len(files), "volume_dir": None, "mlflow_artifact_path": artifact_path}
    if volume_dir:
        try:
            os.makedirs(volume_dir, exist_ok=True)
            for f in files:
                rel = os.path.relpath(f, local_dir)
                dst = os.path.join(volume_dir, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(f, dst)
            result["volume_dir"] = volume_dir
        except Exception as e:  # noqa: BLE001
            result["volume_error"] = str(e)
    try:
        if mlflow.active_run() is not None and files:
            mlflow.log_artifacts(local_dir, artifact_path=artifact_path)
    except Exception as e:  # noqa: BLE001
        result["mlflow_error"] = str(e)
    return result


@contextmanager
def nvtx_range(name: str):
    """NVTX range (shows up in Nsight Systems timelines if nsys is available)."""
    try:
        import torch

        torch.cuda.nvtx.range_push(name)
        pushed = True
    except Exception:  # noqa: BLE001
        pushed = False
    try:
        yield
    finally:
        if pushed:
            import torch

            torch.cuda.nvtx.range_pop()


def timestamp_dir(base: str, prefix: str) -> str:
    return os.path.join(base, f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}")
