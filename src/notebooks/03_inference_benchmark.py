# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Inference benchmark — latency vs throughput for a detector on A10
# MAGIC
# MAGIC Batch inference (e.g. running a detector over every frame of every pitch video) has a different saturation
# MAGIC story than training: there is no backward pass, so the GPU is starved *faster* by decode, pre/post-processing
# MAGIC and small batches.
# MAGIC
# MAGIC We sweep **batch size × precision × torch.compile** and record p50/p95/p99 latency and img/s:
# MAGIC
# MAGIC | Variant | What it is |
# MAGIC |---|---|
# MAGIC | `tv_det_fp32` | torchvision `fasterrcnn_mobilenet_v3_large_fpn` (always runs, BSD-licensed) |
# MAGIC | `tv_det_bf16` | same under `torch.autocast(bfloat16)` |
# MAGIC | `backbone_*` | ResNet-50 classifier backbone FP32 / BF16+channels_last / +`torch.compile` — the dense-compute part of most detectors |
# MAGIC | `yolo_*` (optional) | Ultralytics YOLO (e.g. YOLO26) — **AGPL-3.0**: needs an Enterprise license for closed/commercial use. Off by default. |
# MAGIC
# MAGIC **Production serving notes** (not run here): export to **ONNX** (`torch.onnx.export(..., dynamo=True)`) and build a
# MAGIC **TensorRT** engine (`trtexec --fp16` or Torch-TensorRT `torch.compile(backend="tensorrt")`) for another 1.5–3×
# MAGIC on detection heads; Ultralytics offers `model.export(format="engine", half=True)`. TensorRT engines are
# MAGIC GPU-architecture specific — build one per target (sm_86 A10 vs sm_90 H100).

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
dbutils.widgets.text("batch_sizes", "1,4,8,16,32")  # noqa: F821
dbutils.widgets.text("image_size", "640")  # noqa: F821
dbutils.widgets.dropdown("include_compile", "true", ["true", "false"])  # noqa: F821
dbutils.widgets.dropdown("enable_ultralytics", "false", ["false", "true"])  # noqa: F821
dbutils.widgets.text("yolo_weights", "yolo26n.pt")  # noqa: F821

W = {k: dbutils.widgets.get(k) for k in ["catalog", "schema", "volume", "experiment_id", "experiment_path",  # noqa: F821
                                          "pipeline_run_id", "batch_sizes", "image_size", "include_compile",
                                          "enable_ultralytics", "yolo_weights"]}
if not W["experiment_id"] and not W["experiment_path"]:
    W["experiment_path"] = f"/Users/{spark.sql('select current_user()').first()[0]}/cv_gpu_opt_interactive"  # noqa: F821
BATCHES = [int(b) for b in W["batch_sizes"].split(",") if b.strip()]
IMG = int(W["image_size"])
print(W)

# COMMAND ----------

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from gpu_opt import inference, mlflow_utils  # noqa: E402
from gpu_opt.nvml_sampler import NvmlSampler  # noqa: E402

mlflow_utils.setup_experiment(W["experiment_id"] or None, W["experiment_path"] or None)
SYSMET = mlflow_utils.enable_system_metrics(1.0)  # 1 s sampling; True only if psutil+NVML deps present
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True
rows = []

# COMMAND ----------

# MAGIC %md
# MAGIC ## torchvision detector (always runs)
# MAGIC Detection models take a *list* of CHW tensors and do resize/normalize + NMS internally (part CPU-ish, part GPU),
# MAGIC so expect sub-linear scaling with batch size. Random weights → no download; post-NMS box counts differ from a
# MAGIC trained model (set `pretrained=True` in `build_torchvision_detector` for realism if egress is allowed).

# COMMAND ----------


def run_detector_sweep():
    det = inference.build_torchvision_detector().to(dev).eval()

    def det_input(bs):
        return [torch.rand(3, IMG, IMG, device=dev) for _ in range(bs)]

    def det_fwd_bf16(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return det(x)

    out = inference.benchmark(det, det_input, BATCHES, label="tv_det_fp32", iters=15)
    out += inference.benchmark(det_fwd_bf16, det_input, BATCHES, label="tv_det_bf16", iters=15)
    del det
    torch.cuda.empty_cache()
    return out


# COMMAND ----------

# MAGIC %md
# MAGIC ## Dense backbone: FP32 → BF16 + channels_last → torch.compile

# COMMAND ----------

import torchvision  # noqa: E402


def run_backbone_sweep():
    bb = torchvision.models.resnet50(weights=None).to(dev).eval()
    bb_cl = torchvision.models.resnet50(weights=None).to(dev).eval().to(memory_format=torch.channels_last)

    def bb_input(bs):
        return torch.rand(bs, 3, 224, 224, device=dev)

    def bb_input_cl(bs):
        return bb_input(bs).contiguous(memory_format=torch.channels_last)

    def bb_bf16(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return bb_cl(x)

    bb_batches = sorted(set(BATCHES + [128, 256]))
    out = inference.benchmark(bb, bb_input, bb_batches, label="backbone_fp32")
    out += inference.benchmark(bb_bf16, bb_input_cl, bb_batches, label="backbone_bf16_cl")
    if W["include_compile"] == "true":
        bb_c = torch.compile(bb_cl, dynamic=False)  # "max-autotune" can add 10+ min of autotuning

        def bb_bf16_c(x):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return bb_c(x)

        out += inference.benchmark(bb_bf16_c, bb_input_cl, bb_batches, label="backbone_bf16_cl_compile", warmup=3)
    del bb, bb_cl
    torch.cuda.empty_cache()
    return out


# COMMAND ----------

# MAGIC %md
# MAGIC ## Optional: Ultralytics YOLO (AGPL-3.0)
# MAGIC Enable with the `enable_ultralytics` widget. Requires egress to PyPI + GitHub (weights). Fail-safe: any error is
# MAGIC recorded and the notebook continues.

# COMMAND ----------


def run_yolo_sweep():
    if W["enable_ultralytics"] != "true":
        print("Ultralytics disabled (AGPL-3.0). torchvision path is the supported default.")
        return []
    import subprocess

    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True, timeout=600)
        from ultralytics import YOLO

        try:
            yolo = YOLO(W["yolo_weights"])
        except Exception as e:
            print("falling back to yolo11n.pt:", e)
            yolo = YOLO("yolo11n.pt")
        ym = yolo.model.to(dev).eval()

        def y_in(bs):
            return torch.rand(bs, 3, IMG, IMG, device=dev)

        def y_fp16(x):
            with torch.autocast("cuda", dtype=torch.float16):
                return ym(x)

        out = inference.benchmark(ym, y_in, BATCHES, label=f"yolo_{W['yolo_weights']}_fp32")
        out += inference.benchmark(y_fp16, y_in, BATCHES, label=f"yolo_{W['yolo_weights']}_fp16")
        print("Raw nn.Module timing excludes Ultralytics pre/post-processing (letterbox, NMS).")
        return out
    except Exception as e:
        return [{"variant": "yolo", "status": f"error: {type(e).__name__}: {str(e)[:300]}"}]


# COMMAND ----------

# MAGIC %md
# MAGIC ## Run the sweep inside one MLflow run (system metrics on) → log results
# MAGIC Code run directly in a notebook gets no automatic system-metrics run, so the **whole sweep** executes inside
# MAGIC `mlflow.start_run(log_system_metrics=True)` with an explicit 1 s sampling interval, plus our NVML sampler
# MAGIC (context manager → always stopped, even if a benchmark throws).

# COMMAND ----------

tags = mlflow_utils.standard_tags("03_inference_benchmark", W["pipeline_run_id"], rung="inference")
mlflow.set_system_metrics_sampling_interval(1)  # explicit: default is 10 s
with mlflow.start_run(run_name="03_inference_benchmark", tags=tags, log_system_metrics=SYSMET) as run:
    mlflow.log_params({"batch_sizes": W["batch_sizes"], "image_size": IMG, "device": torch.cuda.get_device_name(0)})
    with NvmlSampler(interval_s=0.5) as sweep_sampler:
        rows += run_detector_sweep()
        rows += run_backbone_sweep()
        rows += run_yolo_sweep()
    mlflow_utils.log_timeseries(sweep_sampler.samples, ["gpu_util", "mem_used_mb", "power_w", "sm_clock_mhz"])
    mlflow_utils.log_metrics_safe(sweep_sampler.summary(), prefix="sweep_nvml_")

    res = pd.DataFrame(rows)
    ok = res[res["status"] == "ok"]
    for variant, g in ok.groupby("variant"):
        for _, r in g.iterrows():
            mlflow_utils.log_metrics_safe(
                {"throughput_img_s": r["throughput_img_s"], "latency_p50_ms": r["latency_p50_ms"],
                 "latency_p99_ms": r["latency_p99_ms"]}, prefix=f"{variant}/", step=int(r["batch_size"]))
        best = g.loc[g["throughput_img_s"].idxmax()]
        mlflow_utils.log_metrics_safe({f"{variant}/best_throughput_img_s": best["throughput_img_s"],
                                       f"{variant}/best_batch": best["batch_size"]})
    if len(ok):
        mlflow.log_metric("throughput_img_s", float(ok["throughput_img_s"].max()))

    # short steady-state utilization check at the best backbone config
    with NvmlSampler(interval_s=0.25) as sampler:
        x = torch.rand(256, 3, 224, 224, device=dev).contiguous(memory_format=torch.channels_last)
        m = torchvision.models.resnet50(weights=None).to(dev).eval().to(memory_format=torch.channels_last)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(40):
                m(x)
        torch.cuda.synchronize()
    mlflow_utils.log_metrics_safe(sampler.summary(), prefix="nvml_")
    # Steady state = union of every benchmark's timed iterations (no model build / compile / warmup / logging).
    windows = list(zip(ok["t_measure_start"], ok["t_measure_end"], strict=True)) if len(ok) else []
    steady = mlflow_utils.log_steady_state(sweep_sampler.samples, windows)
    mlflow_utils.log_dict_artifact([{"start_epoch_s": s, "end_epoch_s": e} for s, e in windows], "steady_state_windows.json")
    print("steady state:", steady)
    mlflow.log_table(res, artifact_file="inference_sweep.json")
    RUN_ID = run.info.run_id

display(res)  # noqa: F821

# COMMAND ----------

from gpu_opt import plotting  # noqa: E402

fig = plotting.inference_figure(
    (variant, g["batch_size"].tolist(), g["throughput_img_s"].tolist(), g["latency_p99_ms"].tolist())
    for variant, g in ok.groupby("variant")
)
print("layout check:", plotting.layout_problems(fig) or "no overlaps")
plotting.show(fig, display)  # noqa: F821  (display once, then close -> no second inline render)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Reading GPU utilization for this run
# MAGIC * The MLflow **System metrics** tab averages `system/gpu_0_utilization_percentage` over the **whole run** — model
# MAGIC   builds, `torch.compile`, warmup iterations and logging between sweeps included.
# MAGIC * **`steady_state/*`** covers only the timed iterations of every (variant × batch) benchmark:
# MAGIC   `steady_state/gpu_util_mean`, `_p50`, `_p05`, `steady_state/timed_seconds`, `steady_state/run_seconds`,
# MAGIC   `steady_state/wall_clock_share_timed`. The individual windows are in the `steady_state_windows.json` artifact;
# MAGIC   params `steady_state.window_start_epoch_s` / `steady_state.window_end_epoch_s` give the first/last bound.
# MAGIC   (No `gap_frac` here: inference latency is timed per call, there is no step-to-step CUDA-event gap.)
# MAGIC * Expect steady-state util below 100 % at batch 1–4: each timed call synchronizes, so the GPU idles while the host
# MAGIC   launches the next one. NVML "utilization" = *some kernel was running*, not how full the GPU was — compare
# MAGIC   throughput, not util, across batch sizes.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Takeaways
# MAGIC * The **knee** of the throughput curve is the batch size to use for offline/batch inference; beyond it you only
# MAGIC   add latency.
# MAGIC * If the detector curve flattens early while the backbone keeps scaling, the bottleneck is pre/post-processing
# MAGIC   (resize, NMS, Python) — fix that (GPU NMS, batched letterbox, TensorRT) before buying a bigger GPU.
# MAGIC * For video, decode on GPU (NVDEC via `torchaudio.io.StreamReader`/PyNvVideoCodec/DALI) — CPU decode is the usual
# MAGIC   real-world limiter, and serverless GPU nodes have a fixed CPU budget (see 00 probe).

# COMMAND ----------

dbutils.notebook.exit(RUN_ID)  # noqa: F821
