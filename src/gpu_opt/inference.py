"""Inference latency / throughput benchmarking (batch sweep x precision x compile)."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

from .metrics import percentile


def build_torchvision_detector(name: str = "fasterrcnn_mobilenet_v3_large_fpn", pretrained: bool = False):
    """torchvision detector that always runs (no AGPL deps). Random weights by default so no
    download is needed. NOTE: with random weights the post-NMS box count differs from a trained
    model, which slightly changes post-processing latency - set pretrained=True for realism."""
    import torchvision

    fn = getattr(torchvision.models.detection, name)
    kwargs: dict[str, Any] = {"weights": "DEFAULT" if pretrained else None, "weights_backbone": None}
    if pretrained:
        kwargs.pop("weights_backbone")
    return fn(**kwargs)


def benchmark(
    forward: Callable[[Any], Any],
    make_input: Callable[[int], Any],
    batch_sizes: Sequence[int],
    iters: int = 30,
    warmup: int = 5,
    label: str = "",
    on_oom: str = "skip",
) -> list[dict[str, Any]]:
    """Time ``forward(make_input(bs))`` with CUDA events; returns one row per batch size.

    Each ok row carries ``t_measure_start`` / ``t_measure_end`` (epoch s) bracketing the timed iterations (warmup
    excluded) so NVML samples can be sliced to the steady-state window (see ``gpu_opt.steady_state``).
    """
    import torch

    is_cuda = torch.cuda.is_available()
    rows = []
    for bs in batch_sizes:
        try:
            x = make_input(bs)
            with torch.inference_mode():
                for _ in range(warmup):
                    forward(x)
                if is_cuda:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                lat_ms = []
                t_start = time.time()
                t0 = time.perf_counter()
                for _ in range(iters):
                    if is_cuda:
                        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        s.record()
                        forward(x)
                        e.record()
                        e.synchronize()
                        lat_ms.append(s.elapsed_time(e))
                    else:
                        ts = time.perf_counter()
                        forward(x)
                        lat_ms.append((time.perf_counter() - ts) * 1000)
                if is_cuda:
                    torch.cuda.synchronize()
                wall = time.perf_counter() - t0
                t_end = time.time()
            rows.append(
                {
                    "variant": label,
                    "batch_size": bs,
                    "latency_p50_ms": percentile(lat_ms, 50),
                    "latency_p95_ms": percentile(lat_ms, 95),
                    "latency_p99_ms": percentile(lat_ms, 99),
                    "throughput_img_s": bs * iters / wall,
                    "peak_mem_gb": (torch.cuda.max_memory_allocated() / 1e9) if is_cuda else 0.0,
                    "t_measure_start": t_start,
                    "t_measure_end": t_end,
                    "status": "ok",
                }
            )
        except torch.cuda.OutOfMemoryError:
            rows.append({"variant": label, "batch_size": bs, "status": "oom"})
            if is_cuda:
                torch.cuda.empty_cache()
            if on_oom == "stop":
                break
        except Exception as e:  # noqa: BLE001 - e.g. torch.compile failures on detection heads
            rows.append({"variant": label, "batch_size": bs, "status": f"error: {type(e).__name__}: {e}"[:300]})
    return rows
