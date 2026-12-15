"""Lightweight background NVML sampler.

Why not just MLflow system metrics? ``mlflow.enable_system_metrics_logging()`` records GPU
utilization / memory / power at ~10 s granularity. That's fine for dashboards but too coarse
to see per-step stalls, and it doesn't record clocks, power limit or throttle reasons -- the
signals that tell you whether a "100% utilized" GPU is actually doing heavy work.

NVML (``pynvml`` from the ``nvidia-ml-py`` package) is user-space and needs no special
privileges, so it works on serverless GPU. Note what NVML *cannot* tell you:

* ``utilization.gpu`` = % of time *at least one kernel* was running. A tiny kernel on 1 of 72
  SMs counts as 100%. SM occupancy / tensor-pipe activity require profiling counters
  (DCGM_FI_PROF_* or Nsight Compute), which are typically admin-restricted -- see 00_probe.
* GPM metrics (``nvmlGpmMetricsGet``) give SM/tensor activity without admin rights, but only
  on Hopper+ (H100), not on the A10.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from .metrics import summarize_nvml_samples


class NvmlSampler:
    """Polls NVML every ``interval_s`` on a daemon thread. Fail-safe: if NVML is missing, it no-ops."""

    def __init__(self, *, interval_s: float = 0.5, device_index: int = 0, max_samples: int = 100_000):
        """Keyword-only args: a positional 0.25 would otherwise silently be taken as the device index."""
        self.device_index = device_index
        self.interval_s = interval_s
        self.max_samples = max_samples
        self.samples: list[dict[str, Any]] = []
        self.available = False
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml = None
        self._handle = None
        self._static: dict[str, Any] = {}
        self._t0 = 0.0

    # ---- lifecycle -------------------------------------------------------------------
    def _init(self) -> None:
        try:
            import pynvml  # nvidia-ml-py

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            h = self._handle
            self._static["name"] = _s(pynvml.nvmlDeviceGetName(h))
            self._static["mem_total_mb"] = pynvml.nvmlDeviceGetMemoryInfo(h).total / 2**20
            self._static["power_limit_w"] = _try(lambda: pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0)
            self._static["sm_clock_max_mhz"] = _try(lambda: pynvml.nvmlDeviceGetMaxClockInfo(h, pynvml.NVML_CLOCK_SM))
            self.available = True
        except Exception as e:  # noqa: BLE001 - must be fail-safe on any runtime
            self.error = f"{type(e).__name__}: {e}"
            self.available = False

    def start(self) -> NvmlSampler:
        self._init()
        if not self.available:
            return self
        self._t0 = time.time()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="nvml-sampler", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> NvmlSampler:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        return self

    def __enter__(self) -> NvmlSampler:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # ---- sampling ----------------------------------------------------------------------
    def sample_once(self) -> dict[str, Any] | None:
        if not self.available:
            return None
        n, h = self._nvml, self._handle
        row: dict[str, Any] = {"ts": time.time()}
        row["t_rel_s"] = row["ts"] - self._t0
        util = _try(lambda: n.nvmlDeviceGetUtilizationRates(h))
        if util is not None:
            row["gpu_util"] = float(util.gpu)
            row["mem_util"] = float(util.memory)  # % time memory controller busy (bandwidth proxy)
        mem = _try(lambda: n.nvmlDeviceGetMemoryInfo(h))
        if mem is not None:
            row["mem_used_mb"] = mem.used / 2**20
            row["mem_total_mb"] = mem.total / 2**20
        row["power_w"] = _try(lambda: n.nvmlDeviceGetPowerUsage(h) / 1000.0)
        row["power_limit_w"] = self._static.get("power_limit_w")
        row["sm_clock_mhz"] = _try(lambda: n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM))
        row["mem_clock_mhz"] = _try(lambda: n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_MEM))
        row["sm_clock_max_mhz"] = self._static.get("sm_clock_max_mhz")
        row["temp_c"] = _try(lambda: n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU))
        reasons_fn = getattr(n, "nvmlDeviceGetCurrentClocksEventReasons", None) or getattr(
            n, "nvmlDeviceGetCurrentClocksThrottleReasons", None
        )
        row["throttle_mask"] = _try(lambda: int(reasons_fn(h))) if reasons_fn else None
        pcie_tx = _try(lambda: n.nvmlDeviceGetPcieThroughput(h, n.NVML_PCIE_UTIL_TX_BYTES))
        pcie_rx = _try(lambda: n.nvmlDeviceGetPcieThroughput(h, n.NVML_PCIE_UTIL_RX_BYTES))
        if pcie_tx is not None:
            row["pcie_tx_mbs"] = pcie_tx / 1024.0  # NVML returns KB/s
        if pcie_rx is not None:
            row["pcie_rx_mbs"] = pcie_rx / 1024.0
        return row

    def _run(self) -> None:
        while not self._stop.is_set():
            row = self.sample_once()
            if row is not None and len(self.samples) < self.max_samples:
                self.samples.append(row)
            self._stop.wait(self.interval_s)

    # ---- results -----------------------------------------------------------------------
    def latest(self) -> dict[str, Any]:
        return dict(self.samples[-1]) if self.samples else {}

    def window(self, t_start: float, t_end: float) -> list[dict[str, Any]]:
        return [s for s in self.samples if t_start <= s["ts"] <= t_end]

    def summary(self, t_start: float | None = None, t_end: float | None = None) -> dict[str, float]:
        rows = self.samples if t_start is None else self.window(t_start, t_end or time.time())
        return summarize_nvml_samples(rows, tdp_w=self._static.get("power_limit_w"))

    @property
    def static_info(self) -> dict[str, Any]:
        return dict(self._static)

    def to_pandas(self):
        import pandas as pd

        return pd.DataFrame(self.samples)


def _try(fn):
    try:
        return fn()
    except Exception:  # noqa: BLE001
        return None


def _s(x) -> str:
    return x.decode() if isinstance(x, bytes) else str(x)
