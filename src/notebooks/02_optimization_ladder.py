# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Optimization ladder — fill the A10 before you reach for an H100
# MAGIC
# MAGIC **Goal #5:** *confirm we fully use A10s before moving to H100s.*
# MAGIC
# MAGIC Same ResNet-50 workload as 01, changed **one thing at a time**. Each rung is a child MLflow run under one parent
# MAGIC run, so the MLflow *Compare* view shows exactly what each change bought.
# MAGIC
# MAGIC | # | Rung | Change (cumulative) | Typical effect on A10 |
# MAGIC |---|---|---|---|
# MAGIC | 0 | `baseline` | naive (see 01) | GPU idle gaps, FP32/TF32 math |
# MAGIC | 1 | `dataloader` | `num_workers=N`, `pin_memory`, `non_blocking`, `persistent_workers`, `prefetch_factor`, no per-step `.item()`, `foreach` optimizer | removes the GPU idle gap |
# MAGIC | 2 | `amp_bf16` | `torch.autocast(dtype=bfloat16)` | 2× tensor peak (TF32 → BF16; ~35 → ~70 TF on A10G), half the activation bytes |
# MAGIC | 3 | `channels_last` | NHWC model + inputs | removes layout transposes; cuDNN picks NHWC tensor-core kernels |
# MAGIC | 4 | `big_batch` | largest batch that fits ≤ 90 % of 24 GB | amortizes per-step overhead, larger GEMMs |
# MAGIC | 5 | `compile` | `torch.compile(model)` | fuses elementwise ops (BN/ReLU/add), fewer kernels |
# MAGIC | 6 | `fused_cudagraphs` (optional) | `fused=True` AdamW + `mode="reduce-overhead"` (CUDA graphs) | kills launch overhead for small-kernel models |
# MAGIC
# MAGIC **FP16 note:** on Ampere, BF16 and FP16 have the same tensor peak. BF16 needs no loss scaling; FP16 needs
# MAGIC `torch.amp.GradScaler` (implemented in `gpu_opt.workload` when `amp_dtype="fp16"`). Prefer BF16 on A10/H100.
# MAGIC
# MAGIC **Batch size note:** changing batch size changes optimization dynamics — scale LR (linear/sqrt rule) and warm up.
# MAGIC Throughput wins don't count if accuracy regresses.
# MAGIC
# MAGIC ### Reading GPU utilization in MLflow: whole-run vs steady state
# MAGIC * The **System metrics** tab (`system/gpu_0_utilization_percentage`) averages over the **whole run** — model
# MAGIC   build, warmup, `torch.compile` (~1 min per compiled rung), the max-batch search and logging included. On the
# MAGIC   parent run only roughly a third of the wall clock is timed training steps, so its whole-run average looks
# MAGIC   much lower than what the GPU sees while training.
# MAGIC * Use the **`steady_state/*`** metrics for the training window. Each rung logs `steady_state/gpu_util_mean`,
# MAGIC   `_p50`, `_p05`, `steady_state/gap_frac` (GPU idle gap share, CUDA events), `steady_state/timed_seconds`,
# MAGIC   `steady_state/run_seconds` and `steady_state/wall_clock_share_timed` (= timed ÷ run). The parent logs the same
# MAGIC   names aggregated over all rungs: util mean and gap time-weighted by timed seconds, `gpu_util_p50` / `_p05`
# MAGIC   **exact percentiles over the pooled in-window samples of all rungs** (not an average of rung percentiles),
# MAGIC   `gpu_util_p05_min` = worst rung, `gpu_util_mean_excl_baseline` / `gap_frac_excl_baseline` = r1+ only (the naive
# MAGIC   r0 drags the all-rung mean down), plus its own `wall_clock_share_timed`. Window boundaries are
# MAGIC   params `steady_state.window_start_epoch_s` / `steady_state.window_end_epoch_s` (epoch seconds) so you can find
# MAGIC   them on the System-metrics timeline. `nvml_gpu_util_*` are kept (same window) for backwards compatibility.
# MAGIC * NVML "utilization" = **some kernel was running** during the sample interval — not how full the GPU was. A GPU
# MAGIC   can read 100 % with few SMs busy, which is why we quote **MFU** next to it.
# MAGIC * **MFU denominators differ by rung:** r0/r1 run FP32 math on TF32 tensor cores, so their MFU is against the
# MAGIC   **TF32 peak**; r2+ use BF16 and are measured against the **BF16 peak (2× higher)**. MFU can therefore *dip* at r2
# MAGIC   while throughput rises. `mfu_vs_bf16_peak` puts every rung on the same BF16 denominator.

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
dbutils.widgets.text("steps", "60")  # noqa: F821
dbutils.widgets.text("num_workers", "auto")  # noqa: F821
dbutils.widgets.dropdown("include_compile", "true", ["true", "false"])  # noqa: F821
dbutils.widgets.dropdown("include_cudagraphs", "true", ["true", "false"])  # noqa: F821
dbutils.widgets.text("max_batch", "512")  # noqa: F821
dbutils.widgets.text("data_dir", "")  # noqa: F821

W = {k: dbutils.widgets.get(k) for k in ["catalog", "schema", "volume", "experiment_id", "experiment_path",  # noqa: F821
                                          "pipeline_run_id", "model", "steps", "num_workers", "include_compile",
                                          "include_cudagraphs", "max_batch", "data_dir"]}
if not W["experiment_id"] and not W["experiment_path"]:
    W["experiment_path"] = f"/Users/{spark.sql('select current_user()').first()[0]}/cv_gpu_opt_interactive"  # noqa: F821
print(W)

# COMMAND ----------

from dataclasses import replace  # noqa: E402

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from gpu_opt import mlflow_utils, scorecard, steady_state, uc  # noqa: E402
from gpu_opt.nvml_sampler import NvmlSampler  # noqa: E402
from gpu_opt.workload import TrainConfig, find_max_batch, run_training, scorecard_inputs  # noqa: E402

uc.ensure_uc(spark, W["catalog"], W["schema"], W["volume"])  # noqa: F821
exp_id = mlflow_utils.setup_experiment(W["experiment_id"] or None, W["experiment_path"] or None)
SYSMET = mlflow_utils.enable_system_metrics(1.0)  # 1 s sampling; True only if psutil+NVML deps present
cpus = len(os.sched_getaffinity(0))
NUM_WORKERS = max(1, min(8, cpus - 1)) if W["num_workers"] == "auto" else int(W["num_workers"])
print(f"device={torch.cuda.get_device_name(0)} cpus={cpus} -> num_workers={NUM_WORKERS}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Define the ladder

# COMMAND ----------

base = TrainConfig(
    name="r0_baseline", model=W["model"], batch_size=64, steps=int(W["steps"]), warmup_steps=10, data_dir=W["data_dir"] or None
)
r1 = replace(
    base, name="r1_dataloader", num_workers=NUM_WORKERS, pin_memory=True, non_blocking=True,
    persistent_workers=True, prefetch_factor=4, sync_every_step=False, optimizer_impl="foreach",
)
r2 = replace(r1, name="r2_amp_bf16", amp_dtype="bf16")
r3 = replace(r2, name="r3_channels_last", channels_last=True)
LADDER = [base, r1, r2, r3]  # r4+ depend on the max-batch search below

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run the ladder (one child run per rung)
# MAGIC The big-batch search runs fwd+bwd at increasing batch sizes and keeps the largest one whose
# MAGIC `max_memory_reserved` stays ≤ 90 % of device memory.

# COMMAND ----------

results, all_checks = [], []
WINDOW_SAMPLES = {}  # rung name -> in-window NVML rows (kept out of result.json)
parent_tags = mlflow_utils.standard_tags("02_optimization_ladder", W["pipeline_run_id"], rung="parent")


def run_rung(cfg):
    tags = mlflow_utils.standard_tags("02_optimization_ladder", W["pipeline_run_id"], rung=cfg.name)
    with mlflow.start_run(run_name=cfg.name, nested=True, tags=tags, log_system_metrics=SYSMET):
        mlflow.log_params(cfg.as_params())
        sampler = NvmlSampler(interval_s=0.5).start()
        try:
            res = run_training(cfg, sampler=sampler,
                               on_log=lambda s, p: mlflow_utils.log_metrics_safe(p, prefix="step/", step=s))
            res["status"] = "ok"
        except Exception as e:  # keep the ladder going (e.g. compile failure)
            res = {"name": cfg.name, "status": f"error: {type(e).__name__}: {str(e)[:300]}"}
            mlflow.set_tag("gpu_opt.error", res["status"])
        finally:
            sampler.stop()
        mlflow_utils.log_metrics_safe({k: v for k, v in res.items() if k not in ("t_measure_start", "t_measure_end")})
        mlflow_utils.log_timeseries(sampler.samples, ["gpu_util", "mem_util", "mem_used_mb", "power_w", "sm_clock_mhz"])
        if res["status"] == "ok":  # steady state = this rung's timed steps only (no build / compile / warmup / logging)
            window = [(res["t_measure_start"], res["t_measure_end"])]
            res["steady_state"] = mlflow_utils.log_steady_state(sampler.samples, window, gap_frac=res.get("gap_frac"))
            WINDOW_SAMPLES[cfg.name] = steady_state.slice_samples(sampler.samples, window)  # for exact parent percentiles
            checks = scorecard.evaluate(scorecard_inputs(res))
            dec = scorecard.decide(checks)
            mlflow.set_tag("gpu_opt.verdict", dec["verdict"])
            all_checks.extend(scorecard.checks_to_rows(cfg.name, checks))
        res["config"] = cfg.as_params()
        mlflow_utils.log_dict_artifact(res, "result.json")
        print(f"{cfg.name:20s} {res.get('throughput_img_s', float('nan')):8.1f} img/s  "
              f"MFU={res.get('mfu', float('nan')):.1%}  "
              f"steady util={res.get('steady_state', {}).get('steady_state/gpu_util_mean', float('nan')):.0f}%  "
              f"{res['status']}")
        results.append(res)
        torch.cuda.empty_cache()
        return res


with mlflow.start_run(run_name="02_optimization_ladder", tags=parent_tags, log_system_metrics=SYSMET) as parent:
    PARENT_ID = parent.info.run_id
    for cfg in LADDER:
        run_rung(cfg)

    max_bs = find_max_batch(r3, torch.device("cuda"),
                            candidates=[b for b in (96, 128, 192, 256, 320, 384, 448, 512, 640, 768) if b <= int(W["max_batch"])])
    mlflow.log_param("max_batch_found", max_bs)
    r4 = replace(r3, name="r4_big_batch", batch_size=max_bs)
    run_rung(r4)
    if W["include_compile"] == "true":
        r5 = replace(r4, name="r5_compile", compile=True, warmup_steps=15)
        run_rung(r5)
        if W["include_cudagraphs"] == "true":
            r6 = replace(r5, name="r6_fused_cudagraphs", optimizer_impl="fused", compile_mode="reduce-overhead")
            run_rung(r6)

    ok = [r for r in results if r.get("status") == "ok"]
    best = max(ok, key=lambda r: r["throughput_img_s"])
    base_tp = ok[0]["throughput_img_s"] if ok else float("nan")
    mlflow.log_metrics({"best_throughput_img_s": best["throughput_img_s"], "best_mfu": best["mfu"],
                        "speedup_vs_baseline": best["throughput_img_s"] / base_tp})
    mlflow.set_tag("gpu_opt.best_rung", best["name"])

    # Parent aggregates over the rungs' timed windows (time-weighted by each rung's timed seconds).
    # p50/p05 are exact percentiles over the pooled in-window samples of all rungs; *_excl_baseline drops r0.
    rungs = [{"name": r["name"], "steady_state": r.get("steady_state", {}),
              "window_samples": WINDOW_SAMPLES.get(r["name"], [])} for r in ok]
    PARENT_STEADY = steady_state.parent_aggregate(rungs, mlflow_utils.active_run_seconds(), baseline_name=base.name)
    mlflow_utils.log_metrics_safe(PARENT_STEADY)
    WIN_PARAMS = steady_state.window_params([(r["t_measure_start"], r["t_measure_end"]) for r in ok])
    if WIN_PARAMS:
        mlflow.log_params(WIN_PARAMS)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Comparison table

# COMMAND ----------

for r in results:  # flatten steady-state metrics into the comparison table
    r.update({k.replace("/", "_"): v for k, v in r.get("steady_state", {}).items()})
cols = ["name", "batch_size", "throughput_img_s", "mfu", "achieved_tflops", "precision", "steady_state_gpu_util_mean",
        "steady_state_gpu_util_p05", "steady_state_timed_seconds", "steady_state_wall_clock_share_timed",
        "nvml_gpu_util_mean", "nvml_power_w_mean", "nvml_power_frac_of_limit_mean", "peak_mem_reserved_gb", "gap_frac", "h2d_frac",
        "forward_frac", "backward_frac", "optimizer_frac", "step_time_ms", "status"]
cmp = pd.DataFrame([{c: r.get(c) for c in cols} for r in results])
cmp["speedup_vs_baseline"] = cmp["throughput_img_s"] / cmp["throughput_img_s"].iloc[0]
display(cmp)  # noqa: F821
mlflow.log_table(cmp, artifact_file="ladder_comparison.json", run_id=PARENT_ID)
print("parent (aggregated over rung timed windows):", PARENT_STEADY)

# COMMAND ----------

from gpu_opt import plotting  # noqa: E402

okdf = cmp[cmp["status"] == "ok"]
fig = plotting.ladder_figure(
    okdf["name"].tolist(),
    okdf["throughput_img_s"].tolist(),
    okdf["mfu"].tolist(),
    {p: okdf[f"{p}_frac"].fillna(0).tolist() for p in plotting.STEP_PHASES},
)
print("layout check:", plotting.layout_problems(fig) or "no overlaps")
fig.savefig("/tmp/ladder.png", dpi=120)
mlflow.log_artifact("/tmp/ladder.png", run_id=PARENT_ID)
plotting.show(fig, display)  # noqa: F821  (display once, then close -> no second inline render)

# COMMAND ----------

display(pd.DataFrame(all_checks))  # noqa: F821

# COMMAND ----------

# MAGIC %md
# MAGIC ## Reading the ladder
# MAGIC * If **r1** gives the biggest jump, your real pipeline is *input-bound* — on real JPEGs this is even more
# MAGIC   pronounced. Next levers: GPU JPEG decode (`torchvision.io.decode_jpeg(device="cuda")` / NVIDIA DALI),
# MAGIC   pre-resized shards (MDS/WebDataset) on UC volumes, `databricks.air.data.UCVolumeDataset` local caching.
# MAGIC * **r2–r3** are pure math wins: BF16 + NHWC should move MFU substantially. If they don't, the model is not
# MAGIC   conv/GEMM dominated (look at the profiler's top kernels).
# MAGIC * **r4** shows how much of the 24 GB you were wasting. If you can't grow the batch *and* the model barely fits,
# MAGIC   **that** is a legitimate reason for an 80 GB H100.
# MAGIC * **r5/r6**: `torch.compile` costs 1–3 min of compile time per process (cache it with
# MAGIC   `TORCHINDUCTOR_CACHE_DIR` on a volume for jobs); CUDA graphs need static shapes.
# MAGIC
# MAGIC **Applying this to detectors and large ViTs (YOLO, SAM-class models):** these models have heavier post-processing and dynamic shapes. Start
# MAGIC with r1–r3 (always safe), use the profiler to find the dominant kernels, and only then try compile (with
# MAGIC `dynamic=False` + padded/bucketed input sizes).

# COMMAND ----------

dbutils.notebook.exit(PARENT_ID)  # noqa: F821
