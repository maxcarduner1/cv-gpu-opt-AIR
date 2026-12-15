# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Baseline profile — a naive CV training loop on an A10
# MAGIC
# MAGIC **Questions #2, #3, #4:** *How do we capture profiling traces? How do we log GPU metrics + traces to
# MAGIC MLflow? Which metrics prove the GPU is fully used?*
# MAGIC
# MAGIC We train **torchvision ResNet-50** on **synthetic images** (no dataset download) with *deliberately naive* settings
# MAGIC that mirror a typical first-cut training script:
# MAGIC
# MAGIC | Setting | Baseline value | Why it hurts |
# MAGIC |---|---|---|
# MAGIC | `num_workers` | 0 | decode/augment runs in the training process → GPU waits |
# MAGIC | `pin_memory` / `non_blocking` | False | pageable H2D copies are synchronous |
# MAGIC | precision | FP32 (TF32 for convs) | no BF16 tensor-core math |
# MAGIC | memory format | NCHW | cuDNN inserts layout transposes for tensor cores |
# MAGIC | optimizer | AdamW `foreach=False` | one tiny kernel per parameter tensor |
# MAGIC | `loss.item()` every step | yes | host↔device sync every step |
# MAGIC | batch | 64 | leaves most of the 24 GB idle |
# MAGIC
# MAGIC What we capture (all in one MLflow run):
# MAGIC 1. **MLflow system metrics**: code run *directly in a notebook* gets no automatic system-metrics run
# MAGIC    ([docs](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/monitor-deploy/tracking-observability)),
# MAGIC    so we call `mlflow.start_run(log_system_metrics=True)` and lower the sampling interval from the 10 s default with
# MAGIC    `mlflow.set_system_metrics_sampling_interval(1)` ([MLflow docs](https://mlflow.org/docs/latest/ml/tracking/system-metrics/)).
# MAGIC    GPU keys: `system/gpu_0_utilization_percentage`, `system/gpu_0_memory_usage_megabytes`,
# MAGIC    `system/gpu_0_memory_usage_percentage`, `system/gpu_0_power_usage_watts`, `system/gpu_0_power_usage_percentage`
# MAGIC    (plus CPU / RAM / disk / network).
# MAGIC 2. **Custom NVML sampler** (0.5 s): SM util, memory-controller util, memory used, **power vs limit**,
# MAGIC    **SM clock vs max**, temperature, **throttle reasons**, PCIe throughput — logged as MLflow time series.
# MAGIC 3. **Step-time breakdown via CUDA events**: GPU idle gap ↔ H2D ↔ forward ↔ backward ↔ optimizer.
# MAGIC 4. **Throughput (img/s) and MFU** vs A10 peak.
# MAGIC 5. **torch.profiler trace** (Chrome/TensorBoard format) → UC volume **and** MLflow artifacts, plus
# MAGIC    `key_averages()` tables.
# MAGIC
# MAGIC ### A10 / A10G reference numbers (dense)
# MAGIC Serverless GPU "A10" on AWS reports itself as an **NVIDIA A10G** (the AWS `g5` variant): run 00 to confirm.
# MAGIC `gpu_opt.hw.spec_for_device_name()` picks the right spec automatically.
# MAGIC
# MAGIC | | A10 ([datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a10/pdf/a10-datasheet.pdf)) | **A10G** (serverless; no NVIDIA datasheet, commonly cited) |
# MAGIC |---|---|---|
# MAGIC | BF16 / FP16 tensor | 125 TFLOPS | **~70 TFLOPS** (est.) |
# MAGIC | TF32 tensor | 62.5 TFLOPS | ~35 TFLOPS (est.) |
# MAGIC | FP32 (CUDA cores) | 31.2 TFLOPS | ~31 TFLOPS |
# MAGIC | Memory | 24 GB GDDR6 @ 600 GB/s | 24 GB GDDR6 @ 600 GB/s (23,028 MiB visible) |
# MAGIC | Power limit · SMs | 150 W · 72 SMs | **300 W** · 80 SMs @ 1710 MHz max (measured by 00) |
# MAGIC
# MAGIC **MFU** = achieved model FLOP/s ÷ peak FLOP/s for the precision used. FLOPs/sample are *measured* with
# MAGIC `torch.utils.flop_counter.FlopCounterMode` (ResNet-50 @224 ≈ 8.2 GFLOP fwd, ≈ 24.6 GFLOP fwd+bwd).

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements-gpu.txt

# COMMAND ----------

dbutils.library.restartPython()  # noqa: F821

# COMMAND ----------

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..")))

dbutils.widgets.text("catalog", "main")  # noqa: F821
dbutils.widgets.text("schema", "cv_gpu_opt")  # noqa: F821
dbutils.widgets.text("volume", "gpu_opt_artifacts")  # noqa: F821
dbutils.widgets.text("experiment_id", "")  # noqa: F821
dbutils.widgets.text("experiment_path", "")  # noqa: F821
dbutils.widgets.text("pipeline_run_id", "interactive")  # noqa: F821
dbutils.widgets.text("model", "resnet50")  # noqa: F821
dbutils.widgets.text("batch_size", "64")  # noqa: F821
dbutils.widgets.text("steps", "60")  # noqa: F821
dbutils.widgets.text("data_dir", "")  # noqa: F821  (optional ImageFolder on a UC volume = real-data toggle)

W = {k: dbutils.widgets.get(k) for k in ["catalog", "schema", "volume", "experiment_id", "experiment_path",  # noqa: F821
                                          "pipeline_run_id", "model", "batch_size", "steps", "data_dir"]}
if not W["experiment_id"] and not W["experiment_path"]:
    W["experiment_path"] = f"/Users/{spark.sql('select current_user()').first()[0]}/cv_gpu_opt_interactive"  # noqa: F821
print(W)

# COMMAND ----------

import mlflow  # noqa: E402
import torch  # noqa: E402

from gpu_opt import mlflow_utils, profiling, uc  # noqa: E402
from gpu_opt.nvml_sampler import NvmlSampler  # noqa: E402
from gpu_opt.workload import TrainConfig, run_training, scorecard_inputs  # noqa: E402
from gpu_opt import scorecard  # noqa: E402

uc.ensure_uc(spark, W["catalog"], W["schema"], W["volume"])  # noqa: F821
exp_id = mlflow_utils.setup_experiment(W["experiment_id"] or None, W["experiment_path"] or None)
SYSMET = mlflow_utils.enable_system_metrics(sampling_interval_s=1.0)  # True only if psutil present
print("experiment:", exp_id, "| device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configure the naive baseline + profiler schedule
# MAGIC `schedule(wait=5, warmup=3, active=5)`: skip 5 steps (cuDNN autotune, allocator warm-up), trace 3 warm-up steps
# MAGIC that are discarded, then record 5 steps. Those 13 profiled steps are **excluded** from the throughput window
# MAGIC because profiling adds overhead.

# COMMAND ----------

cfg = TrainConfig(
    name="01_baseline_naive",
    model=W["model"],
    batch_size=int(W["batch_size"]),
    steps=int(W["steps"]),
    warmup_steps=10,
    num_workers=0,
    pin_memory=False,
    non_blocking=False,
    amp_dtype=None,
    channels_last=False,
    optimizer_impl="loop",
    sync_every_step=True,
    data_dir=W["data_dir"] or None,
)
WAIT, WARMUP, ACTIVE = 5, 3, 5
prof_steps = profiling.profiler_steps_needed(WAIT, WARMUP, ACTIVE)
local_trace_dir = profiling.timestamp_dir("/tmp/gpu_opt_traces", cfg.name)
volume_trace_dir = os.path.join(
    uc.volume_path(W["catalog"], W["schema"], W["volume"], "traces"), W["pipeline_run_id"], os.path.basename(local_trace_dir)
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run: profile → measure → log

# COMMAND ----------

tags = mlflow_utils.standard_tags("01_baseline_profile", W["pipeline_run_id"], rung="baseline")
with mlflow.start_run(run_name=cfg.name, tags=tags, log_system_metrics=SYSMET) as run:
    mlflow.log_params(cfg.as_params())

    def _on_log(step, payload):
        mlflow_utils.log_metrics_safe(payload, prefix="step/", step=step)

    prof = profiling.make_profiler(local_trace_dir, wait=WAIT, warmup=WARMUP, active=ACTIVE)
    # Context manager: the sampler thread is stopped even if training or profiling throws.
    with NvmlSampler(interval_s=0.5) as sampler, prof:
        mlflow.log_params({f"gpu.{k}": v for k, v in sampler.static_info.items()})
        res = run_training(cfg, sampler=sampler, profiler=prof, profiler_steps=prof_steps, on_log=_on_log)

    mlflow_utils.log_metrics_safe(res)
    n_ts = mlflow_utils.log_timeseries(
        sampler.samples,
        ["gpu_util", "mem_util", "mem_used_mb", "power_w", "sm_clock_mhz", "temp_c", "throttle_mask", "pcie_tx_mbs", "pcie_rx_mbs"],
    )
    # Steady-state = only the timed training window (excludes model build, profiled steps, warmup and logging).
    steady = mlflow_utils.log_steady_state(sampler.samples, [(res["t_measure_start"], res["t_measure_end"])],
                                           gap_frac=res.get("gap_frac"))
    tables = profiling.key_averages_tables(prof)
    for name, txt in tables.items():
        mlflow.log_text(txt, f"profiler_tables/{name}.txt")
    pub = profiling.publish_traces(local_trace_dir, volume_trace_dir)
    checks = scorecard.evaluate(scorecard_inputs(res))
    decision = scorecard.decide(checks)
    mlflow.set_tags({"gpu_opt.verdict": decision["verdict"]})
    mlflow_utils.log_dict_artifact({"result": res, "scorecard": [c.__dict__ for c in checks], "decision": decision}, "summary.json")
    sampler.to_pandas().to_csv("/tmp/nvml_samples_01.csv", index=False)
    mlflow.log_artifact("/tmp/nvml_samples_01.csv", "nvml")
    RUN_ID = run.info.run_id

print(f"NVML points logged: {n_ts} | traces: {pub}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Results

# COMMAND ----------

import pandas as pd  # noqa: E402

keys = [
    "device_name", "batch_size", "throughput_img_s", "step_time_ms", "achieved_tflops", "precision", "peak_tflops", "mfu",
    "mfu_vs_bf16_peak", "peak_mem_reserved_gb", "nvml_gpu_util_mean", "nvml_power_w_mean",
    "nvml_power_frac_of_limit_mean", "nvml_sm_clock_frac_of_max_mean", "nvml_mem_used_frac_max", "data_wait_frac_host",
]
display(pd.DataFrame([{**{k: res.get(k) for k in keys}, **steady}]).T.rename(columns={0: "baseline"}))  # noqa: F821

# COMMAND ----------

# MAGIC %md
# MAGIC ### Step-time breakdown (GPU-side, CUDA events)
# MAGIC * **gap** = GPU idle between steps → input pipeline, `.item()` syncs, Python overhead.
# MAGIC * **h2d** = host→device copy. With pageable memory the copy is synchronous.
# MAGIC * forward / backward / optimizer = useful work (the naive `foreach=False` optimizer is surprisingly large).

# COMMAND ----------

from gpu_opt import plotting  # noqa: E402

fig = plotting.step_breakdown_figure(
    {p: res.get(f"{p}_ms") for p in plotting.STEP_PHASES},
    f"Baseline step breakdown — {res['throughput_img_s']:.0f} img/s, MFU {res['mfu']:.1%}",
)
print("layout check:", plotting.layout_problems(fig) or "no overlaps")
plotting.show(fig, display)  # noqa: F821  (display once, then close -> no second inline render)

# COMMAND ----------

# MAGIC %md
# MAGIC ### torch.profiler: top CUDA kernels and CPU-bound ops
# MAGIC Look for: (1) `aten::copy_` / `Memcpy HtoD (Pageable -> Device)` high in the list; (2) many small
# MAGIC `multi_tensor_apply`-less optimizer kernels; (3) `nchwToNhwcKernel` / layout-transform kernels (fixed by
# MAGIC `channels_last`); (4) `sm80_xmma`/`cutlass` FP32/TF32 kernels instead of BF16 ones; (5) CPU ops whose
# MAGIC *self CPU* time ≫ CUDA time → CPU-bound.

# COMMAND ----------

print(tables["top_cuda_kernels"])

# COMMAND ----------

print(tables["top_cpu_ops"])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Scorecard for the baseline

# COMMAND ----------

display(pd.DataFrame([c.__dict__ for c in checks]))  # noqa: F821
print(decision)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Where the traces are & how to open them
# MAGIC * **MLflow** → run → *Artifacts* → `profiler_traces/*.pt.trace.json` (download) and *System metrics* tab.
# MAGIC * **UC volume** → `/Volumes/<catalog>/<schema>/gpu_opt_artifacts/traces/<pipeline_run_id>/...`
# MAGIC * Open the JSON in **<https://ui.perfetto.dev>** (drag & drop) or `chrome://tracing`, or point TensorBoard at the
# MAGIC   folder (`pip install torch-tb-profiler; tensorboard --logdir <dir>`).
# MAGIC * Trace files can be large (`with_stack=True` + `record_shapes=True`). Keep `active` small (3–5 steps).
# MAGIC
# MAGIC ### Which metrics prove the GPU is "fully used"? (question #4)
# MAGIC | Signal | Healthy A10 training | What it misses |
# MAGIC |---|---|---|
# MAGIC | NVML `utilization.gpu` | > 90 % sustained | 100 % just means "some kernel was running" — not that all 72 SMs were busy |
# MAGIC | **MFU** | 35–60 % (BF16 CNN) | depends on accurate FLOP count |
# MAGIC | **Power / power limit** (300 W on A10G) | > 80 % | crude, but tracks real SM + tensor + memory activity |
# MAGIC | SM clock / max | ~1.0 unless power capped | throttle reasons explain dips |
# MAGIC | Memory used / ~22.5 GiB | > 70 % | high ≠ busy (could be allocator cache) |
# MAGIC | GPU idle gap share | < 5 % | input pipeline + host syncs |
# MAGIC
# MAGIC Use them **together**: high util + low power + low MFU = many tiny kernels / latency bound → fix the code,
# MAGIC not the GPU.
# MAGIC
# MAGIC ### Whole-run vs steady-state utilization
# MAGIC * The MLflow **System metrics** tab (`system/gpu_0_utilization_percentage`) covers the **whole run**: model build,
# MAGIC   profiled steps, cuDNN autotune / warmup and artifact logging included. For a short benchmark that drags the
# MAGIC   average well below what the GPU sees while training.
# MAGIC * The **`steady_state/*`** metrics cover only the timed training window: `steady_state/gpu_util_mean`, `_p50`,
# MAGIC   `_p05`, `steady_state/gap_frac`, `steady_state/timed_seconds`, `steady_state/run_seconds` and
# MAGIC   `steady_state/wall_clock_share_timed` (= timed ÷ run). The window boundaries are logged as params
# MAGIC   `steady_state.window_start_epoch_s` / `steady_state.window_end_epoch_s` so you can find it on the
# MAGIC   System-metrics timeline. `nvml_gpu_util_*` are kept and are computed over the same window.
# MAGIC * NVML "utilization" = *some kernel was running* during the sample interval, not how full the GPU was. That is
# MAGIC   why MFU is quoted alongside it.

# COMMAND ----------

dbutils.notebook.exit(RUN_ID)  # noqa: F821
