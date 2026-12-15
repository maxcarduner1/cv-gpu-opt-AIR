# cv_gpu_opt — GPU optimization accelerator for PyTorch / CV on Databricks Serverless GPU

A deployable **Declarative Automation Bundle (DAB)** plus demo-ready notebooks that answer one question with
evidence: **"Are we fully using our A10s — and when does moving to H100 actually pay off?"**

Built for PyTorch CV training/inference (ResNet-style classifiers, detectors such as YOLO, SAM-class encoders) on
**Databricks AI Runtime (serverless GPU)**, A10 first (on AWS serverless this is an **NVIDIA A10G**: 24 GB, Ampere
sm_86, 80 SMs, 300 W), H100 second.

| Question | Where it is answered |
|---|---|
| 1. What can/can't we access for profiling (Nsight, perf counters, CUPTI, nvidia-smi, NVML, DCGM)? | `00_gpu_capability_probe` → Delta table `gpu_capability_probe` + CAN/CAN'T matrix |
| 2. How do we capture profiling traces? | `01_baseline_profile` (`torch.profiler` → UC volume + MLflow artifacts) |
| 3. How do we log GPU metrics + traces to MLflow? | `01`/`02`/`03` (MLflow system metrics + custom NVML sampler time series + trace artifacts) |
| 4. Which metrics prove the GPU is fully used? | `01` metric guide, `04` scorecard |
| 5. Confirm A10s are saturated before moving to H100 | `02_optimization_ladder` + `04_utilization_report` (scorecard, decision rubric, $/1M images) |
| Real images: is the GPU waiting on storage? | `06_real_data_loading` (FUSE direct vs `UCVolumeDataset` vs staging to local disk) → Delta table `data_loading_benchmark` |
| When are streaming shards worth it? | `07_litdata_streaming` (LitData shards on `/Volumes` vs `UCVolumeDataset` vs local copy, size sweep) → Delta table `litdata_benchmark` |

## Architecture

```
databricks.yml                       bundle: variables (catalog, schema, volume, accelerator, env version, experiment,
                                     manifest_table / image_root / dataset_tar for 06/07)
resources/
  gpu_opt.experiment.yml             MLflow experiment  /Workspace/Users/<you>/cv_gpu_opt_experiment
  gpu_opt_pipeline.job.yml           job "gpu_opt_pipeline" = the pipeline accelerator
src/
  requirements-gpu.txt               pinned deps (torch 2.11.0 / torchvision 0.26.0 for AI Runtime env 6, CUDA 13)
  requirements-dataload.txt          06 only: the GPU pins + databricks-sdk-air[data]>=0.1.3 (databricks.air.data)
  requirements-litdata.txt           07 only: requirements-dataload.txt + litdata==0.2.78 (Apache-2.0)
  gpu_opt/                           importable helper package used by every notebook
    hw.py            A10 / H100 peak specs (sourced)       metrics.py    MFU, step breakdown, NVML aggregation
    scorecard.py     saturation rubric + H100 decision      nvml_sampler.py  0.5 s NVML background sampler
    profiling.py     torch.profiler wrapper + trace publish mlflow_utils.py  system metrics, time-series logging
    workload.py      ResNet-50 synthetic-data train loop w/ CUDA-event phase timing
    inference.py     latency/throughput sweep               probe.py      fail-safe capability probes
    cost.py          $/GPU-h resolution + cost per 1M images
    uc.py            schema/volume bootstrap, Delta writes  steady_state.py  timed-window util, time-weighted aggregates
    realdata.py      06: manifest labels, YOLO label parse, letterbox decode, input-pipeline variants, epoch loop
    streaming.py     07: LitData optimize/stream helpers, replica staging, shuffle metrics, crossover math
  notebooks/
    00_gpu_capability_probe.py  01_baseline_profile.py  02_optimization_ladder.py
    03_inference_benchmark.py   04_utilization_report.py  05_appendix_multi_gpu.py (not in job)
    06_real_data_loading.py     07_litdata_streaming.py
tests/                               pytest for pure helpers (no GPU needed)
recipes/nsys_air_run/                Nsight Systems timeline via `databricks air run` (workload.yaml, run_nsys.sh, Dockerfile)
```

**Job `gpu_opt_pipeline`** (tasks run sequentially; tasks 00–03 each run on their own serverless GPU, task 04 runs on
serverless CPU because it only aggregates MLflow results and writes Delta):

```
probe_00 ─▶ baseline_profile_01 ─▶ optimization_ladder_02 ─▶ inference_benchmark_03 ─▶ utilization_report_04
 [GPU_1xA10]      [GPU_1xA10]             [GPU_1xA10]                [GPU_1xA10]            [serverless CPU]
    │
    └─▶ has_manifest_table (condition: manifest_table != "") ─┬─▶ dataload_06   [GPU_1xA10, env air_data_env]
                                                              └─▶ litdata_07    [GPU_1xA10, env litdata_env]
```

`dataload_06` (real images, see [below](#real-image-data-loading-06)) and `litdata_07` (see
[below](#litdata-shard-streaming-07)) run on their own GPUs in parallel with 01–04 and are skipped when the
`manifest_table` variable is empty.

* GPU tasks (00–03) select hardware with `compute.hardware_accelerator: ${var.accelerator}` (enum in `databricks bundle schema`:
  `GPU_1xA10 | GPU_1xH100 | GPU_8xH100 | GPU_8xB300`) and the job environment `environment_version: "6"`
  (AI Runtime Standard env 6: Python 3.12, CUDA 13; torch is *not* preinstalled, so it is pinned).
* Docs note that AI Runtime **scheduled jobs don't install Environments-panel dependencies**, so every notebook also
  runs `%pip install -r ../requirements-gpu.txt` (the documented path). The pins are kept in the job environment spec too.
* Every MLflow run is tagged `gpu_opt.pipeline_run_id={{job.run_id}}` so 04 reports on exactly one pipeline run.
* Outputs: `<catalog>.<schema>.gpu_capability_probe`, `<catalog>.<schema>.gpu_utilization_summary`,
  `<catalog>.<schema>.data_loading_benchmark` (06), `<catalog>.<schema>.litdata_benchmark` (07),
  `/Volumes/<catalog>/<schema>/gpu_opt_artifacts/traces/<run>/…`, and the MLflow experiment.
* The **schema must already exist** (`<catalog>.<schema>`, default `main.cv_gpu_opt`); the bundle only references it via variables and
  never creates/manages it (so `bundle destroy` can't drop it). The notebooks create just the artifacts **volume**
  (`CREATE VOLUME IF NOT EXISTS`); the bundle manages the MLflow experiment and the job.

## Setup for a fresh workspace

Prerequisites: a workspace with **serverless GPU (AI Runtime)** enabled, Unity Catalog, and the Databricks CLI
(v0.250+ with `databricks bundle`). No workspace host is committed in `databricks.yml`; the target workspace comes
from your CLI profile (`--profile <your-profile>`) or the `DATABRICKS_HOST` environment variable.

1. **Authenticate** once: `databricks auth login --host <your-workspace-url> --profile <your-profile>`.
2. **Pick a catalog and schema.** The defaults are `main` / `cv_gpu_opt`, and `main` may not be writable in your
   workspace. Override both on every deploy and run:
   ```bash
   databricks bundle deploy -t dev --profile <your-profile> --var catalog=<your_catalog> --var schema=<your_schema>
   databricks bundle run gpu_opt_pipeline -t dev --profile <your-profile> --var catalog=<your_catalog> --var schema=<your_schema>
   ```
   The schema is **referenced, not created**: neither the bundle nor the notebooks create (or drop) it, so create it
   first (`CREATE SCHEMA IF NOT EXISTS <your_catalog>.<your_schema>`, needs `USE CATALOG` + `CREATE SCHEMA`) or use an
   existing one. The job's identity needs `USE CATALOG`, `USE SCHEMA`, `CREATE TABLE` and `CREATE VOLUME` on it: the
   notebooks create the result tables and the artifacts volume (`gpu_opt_artifacts`) themselves.
3. **Pick an accelerator** (`--var accelerator=GPU_1xA10` default, or `GPU_1xH100` / `GPU_8xH100` / `GPU_8xB300`).
4. **Optional real-image notebooks (06, 07)** are off by default (`manifest_table` is empty). To enable it, load your own
   image set (see [Real-image data loading](#real-image-data-loading-06) and [Dataset licensing](#dataset-licensing--attribution))
   and pass `--var manifest_table=<catalog>.<schema>.<table>`.

## Deploy & run

```bash
databricks bundle validate -t dev --profile <your-profile> --var catalog=<catalog> --var schema=<schema>
databricks bundle deploy   -t dev --profile <your-profile> --var catalog=<catalog> --var schema=<schema>
databricks bundle run gpu_opt_pipeline -t dev --profile <your-profile> --var catalog=<catalog> --var schema=<schema>

# Same pipeline on H100 for the A10-vs-H100 comparison (deploy + run with the variable)
databricks bundle deploy -t dev --profile <your-profile> --var catalog=<catalog> --var schema=<schema> --var accelerator=GPU_1xH100
databricks bundle run gpu_opt_pipeline -t dev --profile <your-profile> --var catalog=<catalog> --var schema=<schema> --var accelerator=GPU_1xH100
# other variables: --var environment_version=6 --var a10_usd_per_hour=... --var h100_usd_per_hour=...

# 06 real-image data: point at your own manifest table / volume (image_root / dataset_tar default to
# /Volumes/<catalog>/<schema>/raw_images/yolo[_dataset.tar])
databricks bundle deploy -t dev --profile <your-profile> --var catalog=<catalog> --var schema=<schema> \
  --var manifest_table=<catalog>.<schema>.<manifest> --var image_root=/Volumes/<catalog>/<schema>/<vol>/yolo \
  --var dataset_tar=/Volumes/<catalog>/<schema>/<vol>/yolo_dataset.tar
```

`mode: development` prefixes deployed resources with `[dev <your-user>]` and pauses any schedules.

| Variable (06, 07) | Default | Meaning |
|---|---|---|
| `manifest_table` | `""` (06 and 07 skipped) | one row per image: `image_path, split, n_ball, n_bat, n_glove, source_dataset, source_version, license, attribution_url`; empty string skips `dataload_06` and `litdata_07` |
| `image_root` | `/Volumes/<catalog>/<schema>/raw_images/yolo` | `<image_root>/<split>/{images,labels}` (YOLO layout) |
| `dataset_tar` | `/Volumes/<catalog>/<schema>/raw_images/yolo_dataset.tar` | one tar of the same files with a top-level `yolo/` directory (variant C1) |

Interactive demo: open any notebook in the deployed bundle folder, attach to **Serverless GPU → A10**, environment
version 6 (Standard) or the Databricks AI environment, and run top to bottom. Widgets default to `main` / `cv_gpu_opt`
(set the `catalog` / `schema` widgets to yours); leave `experiment_id` empty to log to `/Users/<you>/cv_gpu_opt_interactive`.

Local dev gates:

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python pytest ruff
.venv/bin/python -m py_compile $(git ls-files '*.py')
.venv/bin/ruff check .
.venv/bin/pytest -q
```

## Adapting to your own training loops (detectors, ViTs)

The notebooks use ResNet-50 on synthetic images so they run anywhere with no data download. To profile *your* code:

1. **Wrap your loop, don't rewrite it.** Keep your model/dataloader; add the three instrumentation pieces:
   ```python
   from gpu_opt.nvml_sampler import NvmlSampler
   from gpu_opt import profiling, mlflow_utils
   mlflow_utils.enable_system_metrics(1.0)
   with mlflow.start_run(log_system_metrics=True), NvmlSampler(interval_s=0.5) as s, profiling.make_profiler("/tmp/tr", wait=5, warmup=3, active=5) as prof:
       for step, batch in enumerate(loader):
           ...  # your forward/backward/step
           prof.step()
       mlflow_utils.log_timeseries(s.samples, ["gpu_util", "power_w", "mem_used_mb", "sm_clock_mhz"])
       mlflow_utils.log_metrics_safe(s.summary(), prefix="nvml_")
   profiling.publish_traces("/tmp/tr", "/Volumes/<catalog>/<schema>/gpu_opt_artifacts/traces/my_model")
   ```
2. **Per-phase timing:** copy the CUDA-event pattern from `gpu_opt/workload.py::run_training` (record events around
   H2D / forward / backward / optimizer, read them once at the end — never `synchronize()` every step).
3. **MFU:** count FLOPs once with `torch.utils.flop_counter.FlopCounterMode` on a small batch (see
   `count_train_flops_per_sample`) and divide by `gpu_opt.hw.spec_for_device_name(torch.cuda.get_device_name()).peak_tflops("bf16")` (A10G ≈ 70 TF). For SAM-class ViTs, MFU of
   40–55 % in BF16 is achievable; for detectors with heavy NMS/post-processing expect lower and look at the profiler.
4. **Real data:** run `06_real_data_loading` against your own manifest table and volume to see which input pipeline
   keeps the GPU fed (or set 02's `data_dir` widget to an `ImageFolder` on a UC volume). For large image sets prefer
   packed shards or `databricks.air.data.UCVolumeDataset` (local caching): the input pipeline, not the GPU, is usually
   the first bottleneck. `07_litdata_streaming` tells you when converting to shards is worth the prep step.
5. **Ultralytics YOLO (e.g. YOLO26):** AGPL-3.0 — keep it behind the `enable_ultralytics` widget in 03 unless you hold an
   Ultralytics Enterprise license. `yolo.model` is a plain `nn.Module`, so the same AMP / channels_last / compile rungs apply.
6. **Large ViT models (SAM-class encoders):** typically a ViT-H backbone; memory, not compute, is often the constraint on A10 → try
   BF16 + activation checkpointing + smaller batch first; if it still doesn't fit in 24 GB that is a valid H100 trigger.

## Example results on an A10G (serverless "A10", ResNet-50 synthetic 224², env 6)

| Rung | Batch | img/s | MFU* | GPU util | Power / 300 W | Mem used | GPU idle gap | Verdict |
|---|---|---|---|---|---|---|---|---|
| baseline (naive) | 64 | 147 | 10% (TF32) | 47% | 41% | 31% | 54% | FIX_FIRST |
| + dataloader (14 workers, pinned, non_blocking, no per-step `.item()`) | 64 | 335 | 23% (TF32) | 100% | 70% | 31% | 0% | FIX_FIRST (memory) |
| + AMP bf16 | 64 | 557 | 19% | 100% | 68% | 19% | 0% | FIX_FIRST |
| + channels_last | 64 | 672 | 23% | 100% | 68% | 19% | 1% | FIX_FIRST |
| + max batch (≤ 90% mem) | 384 | 719 | 25% | 100% | 71% | 85% | 0% | TUNE_THEN_SCALE |
| + torch.compile | 384 | 916 | 32% | 99% | 76% | 87% | 0% | TUNE_THEN_SCALE |
| + fused AdamW + CUDA graphs | 384 | **922** | 32% | 100% | 75% | 89% | 0% | TUNE_THEN_SCALE |

**6.3× from software alone on the same GPU.** *MFU vs the precision's dense peak on the A10G (~35 TF TF32 /
~70 TF BF16, estimates). Note "GPU util" hits 100% at rung 1 while MFU is only 23% — utilization alone does not prove
saturation. Inference (03): ResNet-50 BF16 + channels_last backbone peaks at ~3.6k img/s.

## Real-image data loading (06)

`06_real_data_loading` trains the same ResNet-50 (multi-label ball / bat / glove, BCE, BF16 + `channels_last`, batch 64,
224 px letterbox) on 1,800 real JPEGs (~126 MB) from a UC volume and changes only
the input pipeline. Labels come from the manifest **table** (loaded once); pixels from the **volume**. One child MLflow
run per variant under a parent run; results go to `<catalog>.<schema>.data_loading_benchmark` (re-runs replace a run's
rows). `databricks.air.data` variants are skipped with a recorded reason if the SDK lacks them.

| Variant | Input pipeline |
|---|---|
| A  | `/Volumes` JPEGs read directly, default `DataLoader` (`num_workers=0`) |
| A' | same + 02's tuned knobs (8 workers, `pin_memory`, `non_blocking`, persistent workers, `prefetch_factor=4`) |
| B  | `databricks.air.data.UCVolumeDataset` (local cache) + decode wrapper + `databricks.air.data.DataLoader(num_workers=8)` |
| C1 | copy one 156 MB tar to local disk, extract, then tuned knobs on local files |
| C2 | `databricks.air.data.parallel_copy_from_uc_volume` to a fresh local dir, then tuned knobs |

Example results on an A10G (serverless "A10", env 6, torch 2.11.0, `databricks-sdk-air` 0.1.4, 10 epochs).
"Cold epoch 1 alone" comes from separate runs of variant B and A' alone in a fresh session, because inside one run
only the first reader of a file sees it cold. Your numbers will vary with dataset, region and environment version.

| Variant | Staging s | Epoch 1 img/s (in run) | Epoch 1 img/s (alone, cold) | Steady img/s (epochs 2–10) | × vs A | Total s (staging + 10 epochs) | GPU idle gap | Steady GPU util |
|---|---|---|---|---|---|---|---|---|
| A  FUSE direct (naive) | 0 | 11.9 (cold) | 11.9 | 78 | 1.0 | 358 | 89 % | 13 % |
| A' FUSE + tuned knobs | 0 | 262 (warm) | 50 | 590 | 7.5 | 34 | 16 % | 85 % |
| B  UCVolumeDataset | 0 | 180 (warm) | 78 | 579 | 7.4 | 38 | 17 % | 79 % |
| C1 tar → local disk | 3.9 | 283 (cold) | — | 607 | 7.7 | 37 | 14 % | 91 % |
| C2 parallel copy → local | 1.8 | 286 (warm) | — | 609 | 7.8 | 35 | 13 % | 85 % |

Every variant trained on the same 1,800 images per epoch (18,000 in total, `n_missing = 0`). A variant whose staged
copy or stream is missing manifest images is marked errored rather than benchmarked on fewer images.

How to read it:
* **Epoch 1 is the I/O story.** Read cold from the volume one file at a time, the naive loader manages 12 img/s
  (~150 s for 1,800 small files). Parallel reads help (A' 50, B 78 img/s cold), and staging the data as **one large
  file** (C1: 3.9 s copy + extract) or with **parallel copy** (C2: 1.8 s) makes epoch 1 local-disk fast.
* **Steady state is the model story.** This 126 MB set fits in the page cache, so after epoch 1 every variant with
  workers reaches ~580–610 img/s; on a dataset larger than RAM, A/A' keep paying their epoch-1 cost every epoch. The
  remaining 13–17 % GPU idle gap is not storage and not saturated decode (container CPU ~25 % of 16 vCPUs): an epoch
  here is only 29 steps, so refilling the prefetch queue at each epoch start shows up as gap. With 4× longer epochs
  (`replicate_k=4`, variant C1) the gap drops to 3.6 %, GPU util to 95 % and throughput rises to
  668 img/s, matching 02's synthetic `r3_channels_last` rung (672 img/s). Decode cost still scales with images:
  `UCVolumeDataset` removes the I/O stall, not the JPEG decode work.
* `databricks.air.data.DataLoader` logs its own timings to the MLflow run: `dataloader/fetch_seconds/rank_0`
  (~0.013 s), `dataloader/between_next_seconds/rank_0` (~0.08 s) and their `_variance` keys.
* Labels: the manifest matched all 1,800 YOLO label files (0 mismatches).

### Dataset licensing & attribution
No images are committed to this repository. The example above used a small **public sample dataset** of
baseball-equipment photos (classes ball / bat / glove) assembled from Roboflow Universe datasets released under
**MIT** and **CC BY 4.0**. If you reuse those or any other public images, keep the per-image `source_dataset`,
`source_version`, `license` and `attribution_url` columns in your manifest: notebook 06's **Credits** cell renders an
attribution table from them, which CC BY 4.0 requires when you share results. Any YOLO-format dataset works
(`<image_root>/<split>/{images,labels}`); with different class names, change `CLASSES` in
`gpu_opt/realdata.py` (the manifest's `n_<class>` count columns follow it). Check each source's license before redistribution.

## LitData shard streaming (07)

`07_litdata_streaming` asks when it pays to convert images into streaming shards. It uses the same 1,800 JPEGs,
manifest labels, decode and ResNet-50 as 06. The raw files are read once with `UCVolumeDataset`, packed with
[LitData](https://github.com/Lightning-AI/litdata) `optimize()` into 64 MB chunks (Apache-2.0, pinned `litdata==0.2.78`,
own job environment `litdata_env`, torch stays at 2.11.0), uploaded to the bundle's volume
(`<volume>/litdata_07/<run>/`, removed at the end) and read five ways. `k` replicates the set (1.8k / 18k / 90k
images, 0.13 / 1.3 / 6.3 GB). The shards and C2 hold k real copies; B re-reads its cache (I/O-only). Results go to
`<catalog>.<schema>.litdata_benchmark` (re-runs replace a run's rows).

| Variant | Input path |
|---|---|
| C2 | `parallel_copy_from_uc_volume` of the raw JPEG dir to local disk (k copies), tuned `DataLoader` |
| B  | `UCVolumeDataset` over the raw JPEG dir + `databricks.air.data.DataLoader` |
| L1 | `litdata.StreamingDataset("/Volumes/.../shards")`: chunks read in place through the mount |
| L2 | shards staged to local disk with `parallel_copy_from_uc_volume`, then `StreamingDataset(local_dir)` |
| L3 | `StreamingDataset("local:/Volumes/...")`: LitData copies chunks into its local cache (`max_cache_size`) |

Example results on an A10G (serverless "A10", 16 vCPU, 66.6 GB RAM, 557 GB free on `/local_disk0`; env 6,
torch 2.11.0, litdata 0.2.78, `databricks-sdk-air` 0.1.4; 8 workers, batch 64). Raw files were warm at the volume
after the prep read, so C2 / B "cold" numbers are optimistic. Shard build at 90k images: `optimize` 8.5 s +
upload 14.2 s = 104 chunks × 61 MB. Your numbers will vary with dataset, region and environment version.

**io phase** (read every item twice, bytes only, no decode). Cold img/s / seconds before epoch 1:

| Images per pass | C2 copy → local | B UCVolumeDataset | L1 shards on /Volumes | L2 shards → local | L3 `local:` cache |
|---|---|---|---|---|---|
| 1,800 (0.13 GB) | 538 / 0.7 s | 1,814 / 0 | 994 / 2.1 s build | 558 / 2.1 + 0.4 s | 797 / 2.1 s build |
| 18,000 (1.3 GB) | 44,641 / 6.1 s | 19,063 / 0 | 2,187 / 5.3 s build | 2,808 / 5.3 + 1.3 s | 1,695 / 5.3 s build |
| 90,000 (6.3 GB) | 22,476 / 28.1 s | 52,183 / 0 | 2,334 / 22.7 s build | 3,139 / 22.7 + 0.9 s | 2,950 / 22.7 s build |

**train phase** (ResNet-50, 3 epochs: steady img/s, GPU idle gap, steady GPU util):

| Images per epoch | C2 | B | L1 | L2 | L3 |
|---|---|---|---|---|---|
| 1,800 | 622 · 12 % · 78 % | 588 · 16 % · 82 % | 594 · 16 % · 82 % | 594 · 15 % · 87 % | 594 · 16 % · 84 % |
| 18,000 | 680 · 2 % · 98 % | 675 · 2 % · 98 % | 676 · 2 % · 98 % | 678 · 2 % · 98 % | 665 · 4 % · 98 % |

How to read it:
* **On one A10, the input path stops mattering once it outpaces the GPU.** Every path trains at 665–680 img/s with
  98 % GPU util at 18k images. Shards streamed straight from `/Volumes` delivered 2.3k img/s (bytes only), 3.4× the
  680 img/s the GPU consumes, so L1 needs no local staging.
* **Raw local files read much faster than shards** (C2 22–45k img/s, B up to 52k from its cache, vs 2–3k img/s for
  LitData's per-item reader with 8 workers), so if you use the CPU headroom for decode or augmentation,
  copy/`UCVolumeDataset` leave more of it.
* **Shard build ≈ 1.8× a raw parallel copy** (fitted: copy 0.31 s, `optimize` + upload 0.24 s per 1,000 images on
  top of the same raw read). For data that fits locally, LitData pays off from the **2nd training** that reuses the
  same shards. A local copy idles the GPU for ~2 % of a 10-epoch job.
* **Capacity is the hard crossover.** This A10 container has 557 GB of free local disk (~474 GB usable at 85 %, about
  6.8 M images of this size) and 66.6 GB RAM. Below ~33 GB, epochs 2..N come from the page cache on every path.
  Above local disk, a copy is impossible and per-file caching fills the disk. L1 (in place) and L3 (bounded cache)
  keep streaming.
* **Shuffle:** shards give a seeded chunk + window shuffle (rank correlation with storage order −0.03 at 90k);
  `UCVolumeDataset` yields in storage order (+1.00) unless you shuffle yourself; C2's map-style `DataLoader` gives a
  full shuffle (0.00).

### When to use LitData

**Use LitData when** the dataset is larger than local disk, the same shards serve ≥ 2 trainings or sweeps, the job
is multi-GPU / multi-node (each rank streams only its chunks instead of every node copying everything; documented,
not measured here on a single A10), or you need a reproducible shuffle and mid-epoch resume
(`StreamingDataLoader.state_dict()`). **Otherwise**, copy to local disk with `parallel_copy_from_uc_volume`; it is the
cheapest prep and reads fastest.

**Default: local copy, not `UCVolumeDataset`.** Both fix the small-file problem: `parallel_copy_from_uc_volume`
copies the whole folder to local disk once, up front; `UCVolumeDataset` copies each file lazily on first read and
splits files across ranks and workers automatically. On a single node, prefer the copy:

* **Shuffle:** after a copy you use a normal map-style `Dataset`, so the `DataLoader` shuffles every epoch.
  `UCVolumeDataset` is iterable, has no shuffle option and yielded files in storage order here (see above).
* **Speed:** equal or slightly faster (622 vs 588 img/s at 1.8k images, 680 vs 675 at 18k).
* **Cost:** the copy took ~2 % of a 10-epoch job; local disk holds ~470 GB.
* **Simplicity:** plain PyTorch in the training loop, no Beta API.

Use `UCVolumeDataset` when per-rank sharding matters (multi-node) or a full copy before the first step isn't
acceptable. Use LitData once data outgrows local disk or is reused across runs.

| Situation | Use |
|---|---|
| **Default:** fits on local disk, single node | `parallel_copy_from_uc_volume` + shuffled map-style `Dataset` |
| Multi-node, or no time for an up-front copy | `UCVolumeDataset` (add your own shuffle) |
| Larger than local disk, reused across runs, or multi-node with reproducible shuffle / resume | LitData shards read from `/Volumes` |

**LitData and `UCVolumeDataset` are alternatives, not a stack.**

| Stage | Together? | Why |
|---|---|---|
| Training-time reads | No, pick one | `UCVolumeDataset` streams and caches raw files; LitData streams its own shards with its own local cache. Pointing `UCVolumeDataset` at shards caches the same bytes twice (it duplicates L3), and copying shards locally first (L2) gained nothing because reading them from `/Volumes` (L1) already had ~3.4× headroom over the GPU. |
| One-time shard build | Yes, optionally | `optimize()` must read every raw image once; `parallel_copy_from_uc_volume` (or `UCVolumeDataset`) can do that read quickly. Training then reads only the shards. |
| Labels / metadata | Alongside either | Keep labels in a UC table and join them to whichever image path you use; with LitData they can also be written into the shards at build time. |

Notes: torch's fd-based tensor sharing failed (`OSError: bad message length`) after ~1,400 tiny-tensor batches per
pass with LitData's loader, so the bytes-only sweep collates plain lists. LitData defaults to 75 % of free disk for
its cache, phones PyPI unless `LITDATA_DISABLE_VERSION_CHECK=1`, and calls `hashlib.md5()` (fine on env 6; check on
FIPS images).

## Profiling on Serverless GPU: what you can and can't do

AI Runtime is a managed, multi-tenant service: notebooks run as a non-root user in a container on a GPU you don't
administer. Each row has **two independent slots**: the *documented* status (public docs only; `UNDOCUMENTED` = no
public doc, `UNDOCUMENTED (verified empirically)` = not in docs, behaviour verified empirically by notebook 00) and the
*empirical* result from `00_gpu_capability_probe` (example run on serverless "A10" = **NVIDIA A10G**, env 6, CUDA 13,
driver 595.91.07, Dec 2026). The source of truth is `src/gpu_opt/capabilities.py`; re-run 00 after any environment
version change and read `<catalog>.<schema>.gpu_capability_probe`.

| Capability | Documented status | Doc | Empirical (00 probe) | Notes |
|---|---|---|---|---|
| nvidia-smi (summary, --query-gpu, -q -d PERFORMANCE,CLOCK,POWER) | CAN | [doc](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/connecting/notebooks) | **CAN** — 20/20 `--query-gpu` fields readable | Documented for the notebook web terminal (environment version 5+). |
| NVML via nvidia-ml-py (util, memory, power, clocks, temp) | UNDOCUMENTED | [doc](https://mlflow.org/docs/latest/ml/tracking/system-metrics/) | **CAN** — util/mem/power/clocks/temp OK | Not documented for AI Runtime; MLflow's GPU system metrics are NVML-based. Use nvidia-ml-py (pynvml pkg is deprecated). |
| NVML clock throttle / event reasons | UNDOCUMENTED | — | **CAN** — reasons bitmask readable | User-space NVML query. |
| NVML GPM metrics (SM/tensor activity, Hopper+) | UNDOCUMENTED | — | **CAN'T** — not supported (Ampere) | Hopper+ only by NVIDIA design; not available on Ampere (A10/A10G). |
| MLflow system metrics (system/gpu_<i>_utilization_percentage, _memory_*, _power_*) | CAN | [doc](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/monitor-deploy/tracking-observability) | **CAN** — `system/gpu_0_*` metrics logged | Automatic for managed runs (air run, .distributed(), ai_runtime_task). Code run directly in a notebook needs mlflow.start_run(log_system_metrics=True). Default sampling 10 s (set_system_metrics_sampling_interval). |
| Notebook GPU resources pane (live util / memory / temp) | CAN | [doc](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/monitor-deploy/tracking-observability) | **n/a (UI)**  | UI feature (not probeable from code): 10 s refresh, 2 h history. |
| torch.profiler CUDA kernel tracing (CUPTI activity API) | CAN | [doc](https://www.databricks.com/blog/reducing-qwen-training-time-6x-ai-runtime) | **CAN** — CUDA kernel events captured | Used in Databricks AI Runtime material (blog + ai-runtime-cookbook); no dedicated docs page. No counters needed. |
| CUPTI HW performance counters (range profiler) | UNDOCUMENTED (verified empirically) | [doc](https://developer.nvidia.com/ERR_NVGPUCTRPERM) | **CAN'T** — no counter values recorded | Same GPU performance counters as ncu; blocked when the host driver restricts profiling to admin users. |
| Host driver restricts GPU perf counters to admin (RmProfilingAdminOnly) | UNDOCUMENTED (verified empirically) | [doc](https://developer.nvidia.com/ERR_NVGPUCTRPERM) | **CAN'T** — `RmProfilingAdminOnly: 1` | NVIDIA default since CVE-2018-6260; host driver setting, not changeable from a notebook or custom image. |
| Host NVIDIA driver version | PARTIAL | [doc](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/connecting/cli/docker-images) | **CAN** — 595.91.07 (open kernel module) | Readable, but the host driver is platform-managed and cannot be changed. |
| Nsight Systems preinstalled | UNDOCUMENTED | — | **CAN'T** — not found | Not in the managed environments. |
| Nsight Systems rootless install | UNDOCUMENTED | [doc](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/connecting/cli/docker-images) | **CAN** — nsys-cli 2026.6.1 extracted to /tmp | Unpack NVIDIA's .deb into a user folder, or bake it into a custom image (CLI workloads). |
| Nsight Systems timeline (cuda,nvtx[,osrt]) | UNDOCUMENTED (verified empirically) | [doc](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/connecting/cli/docker-images) | **PARTIAL** — exit 1 — 'Connection refused' (nsys daemon port) | Verified empirically in `databricks air run` CLI jobs (custom image / self-installed nsys; see the nsys recipe). Interactive sessions can fail with 'Connection refused' (nsys daemon port is not allowed). |
| Nsight Systems --gpu-metrics-devices (HW sampling) | UNDOCUMENTED (verified empirically) | [doc](https://developer.nvidia.com/ERR_NVGPUCTRPERM) | **CAN'T** — `ERR_NVGPUCTRPERM` | Needs GPU perf counters -> ERR_NVGPUCTRPERM. |
| Nsight Compute preinstalled | UNDOCUMENTED | — | **CAN'T** — not found |  |
| Nsight Compute rootless install | UNDOCUMENTED | — | **CAN** — ncu 2026.4.1 extracted to /tmp |  |
| Nsight Compute kernel metrics (HW perf counters) | UNDOCUMENTED (verified empirically) | [doc](https://developer.nvidia.com/ERR_NVGPUCTRPERM) | **CAN'T** — `ERR_NVGPUCTRPERM` | Not available: ERR_NVGPUCTRPERM on every path (notebook and CLI, even as root in a container). Reproduce the kernel on hardware where you control the driver. |
| DCGM (dcgmi / nv-hostengine / exporter) | UNDOCUMENTED | — | **CAN'T** — not installed, no exporter | Not in the managed environments; basic fields might work from a user-space install (custom image). |
| DCGM_FI_PROF_* profiling fields (SM active, tensor active, DRAM active) | UNDOCUMENTED | [doc](https://developer.nvidia.com/ERR_NVGPUCTRPERM) | **CAN'T** — not attempted (no DCGM; same counters as ncu) | Read the same counters as ncu -> expected blocked. |
| Root / passwordless sudo / apt | UNDOCUMENTED | — | **CAN'T** — uid 1012 (non-root), no sudo, dpkg not writable | Not documented. CLI (air run) containers run as root with restricted Docker capabilities; see probe. |
| Linux capabilities (CAP_SYS_ADMIN / CAP_PERFMON) | UNDOCUMENTED (verified empirically) | — | **CAN'T** — no CAP_SYS_ADMIN / CAP_PERFMON | Containers do not get CAP_SYS_ADMIN / CAP_PERFMON. |
| Linux perf events (CPU HW counters) | UNDOCUMENTED | — | **CAN'T** — `perf_event_paranoid=2` |  |
| Change clocks / power limit / persistence | CAN'T | [doc](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/connecting/cli/docker-images) | **CAN'T** — not attempted (non-root) | Host/driver is fully managed by the platform. |
| Custom Docker image (e.g. with Nsight / DCGM preinstalled) | PARTIAL | [doc](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/connecting/cli/docker-images) | **n/a (CLI only)**  | CLI (`databricks air run`) workloads only, base image databricksruntime/air, < 30 GB; host driver and container permissions stay platform-controlled. |
| TensorBoard inline in notebook (%load_ext tensorboard) | UNDOCUMENTED | [doc](https://docs.databricks.com/aws/en/machine-learning/train-model/tensorboard) | **CAN** — loopback :6006 OK (UI proxy untested) | General Databricks docs cover ports 6006-6106; not documented for AI Runtime. Fallback: traces on a UC volume, view locally (Perfetto/TensorBoard). |
| GPU utilization in system tables | CAN'T | [doc](https://docs.databricks.com/aws/en/admin/system-tables/compute) | **n/a (see 04)**  | system.compute.node_timeline has no GPU columns / no serverless rows. Only billing: system.billing.usage (billing column product_features.serverless_gpu). Workaround: notebook 04 exports MLflow metrics to Delta. |
| Multi-GPU in a notebook (@distributed) | PARTIAL | [doc](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/connecting/distributed-training) | **n/a (A10 = 1 GPU)**  | `from databricks.air import distributed` (databricks-sdk-air). A10 notebooks are single-GPU; multi-GPU notebooks need 8xH100/8xB300; multi-node (incl. A10) is CLI only. |
| Loopback ports for local daemons (3000-3999 vs random high ports) | UNDOCUMENTED (verified empirically) | — | **CAN'T** — 3000 & 6006 OK; random high port refused | Interactive sessions allow loopback only on a restricted port range; tools whose daemon picks a random high port (e.g. nsys) get 'Connection refused'. |
| Network egress (PyPI / NVIDIA downloads) | UNDOCUMENTED | — | **CAN** — PyPI, NVIDIA, GitHub reachable |  |
| Usable CPUs / RAM (dataloader budget) | UNDOCUMENTED | — | **CAN** — 16 CPUs, 62 GiB RAM, Ubuntu 24.04 |  |

**Bottom line**
* **Works:** nvidia-smi, NVML (`nvidia-ml-py`), MLflow system metrics, the GPU resources pane, `torch.profiler`
  (CUPTI activity tracing) with traces on UC volumes + MLflow artifacts, NVTX.
* **System timeline (Nsight Systems):** not from an interactive notebook (daemon port refused). Documented path: a short
  **`databricks air run`** CLI job with nsys self-installed or baked into a custom image — see the recipe below.
* **Not available: ncu / HW performance counters** (`ERR_NVGPUCTRPERM`, `RmProfilingAdminOnly=1`, no
  `CAP_SYS_ADMIN`/`CAP_PERFMON`) on any path, including custom images. This includes CUPTI range-profiler counters,
  `nsys --gpu-metrics-devices` and DCGM `DCGM_FI_PROF_*`. For kernel-level "why", reproduce the hot kernel on
  hardware where you control the driver (e.g. a cloud VM you administer) and run `ncu` there.
* **Proxies when counters are blocked:** MFU (achieved model FLOP/s ÷ dense peak), power vs the 300 W limit, SM clock
  vs max + throttle reasons, and the torch.profiler kernel table.

### MLflow system metrics
Managed runs (`databricks air run`, `.distributed()`, `ai_runtime_task`) capture system metrics automatically
([docs](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/monitor-deploy/tracking-observability)). Code
run **directly in a notebook gets no automatic run**, so the notebooks call
`mlflow.start_run(log_system_metrics=True)` and `mlflow.set_system_metrics_sampling_interval(1)` (default 10 s;
also `MLFLOW_SYSTEM_METRICS_SAMPLING_INTERVAL`, [MLflow docs](https://mlflow.org/docs/latest/ml/tracking/system-metrics/)).
Observed GPU keys on the A10G: `system/gpu_0_utilization_percentage`, `system/gpu_0_memory_usage_megabytes`,
`system/gpu_0_memory_usage_percentage`, `system/gpu_0_power_usage_watts`, `system/gpu_0_power_usage_percentage`
(index per GPU), plus CPU / memory / disk / network. The custom `NvmlSampler` adds clocks, throttle reasons, PCIe
and power-limit context at 0.5 s (`nvml/*` keys).

### Whole-run vs steady-state GPU utilization
* The **System metrics** tab (`system/gpu_0_utilization_percentage`) averages over the **whole MLflow run**: model build,
  warmup, `torch.compile` (~1 min per compiled config), the max-batch search and logging. For short benchmark runs
  that is most of the wall clock, so the whole-run average reads far below what the GPU sees while training.
* Every measured run (01 baseline, each 02 rung, the 03 sweep) also logs **`steady_state/*`**, computed only over the
  timed window: `gpu_util_mean`, `gpu_util_p50`, `gpu_util_p05`, `gap_frac` (CUDA-event GPU idle gap, training only),
  `timed_seconds`, `run_seconds` and `wall_clock_share_timed` (= timed ÷ run). Window bounds are params
  `steady_state.window_start_epoch_s` / `steady_state.window_end_epoch_s` (epoch s) for lining up with the
  System-metrics timeline. The 02 parent logs the same names aggregated over its rungs (mean/gap time-weighted by
  timed seconds; p50/p05 exact over the pooled in-window samples), `gpu_util_mean_excl_baseline` (r1+) and its own
  `wall_clock_share_timed`. The pure math lives in `gpu_opt/steady_state.py` (unit-tested).
* `nvml_gpu_util_*` are kept for backwards compatibility (same sampler and window). `04`'s scorecard uses
  `steady_state/gpu_util_mean`, falling back to `nvml_gpu_util_mean` for older runs.
* NVML "utilization" = *some kernel was running* during the sample, not how full the GPU is — hence MFU is quoted too.
  r0/r1 MFU uses the **TF32** peak and r2+ the **BF16** peak (2×), so MFU can dip at r2 while throughput rises
  (`mfu_vs_bf16_peak` uses one denominator for all rungs).

### Cost table (04): where the $/GPU-hour comes from
`04_utilization_report` prices the best A10 run and **projects** H100 cost (measured A10 throughput × a speedup
scenario — the H100 rows are not measurements). Each row's `price_source` is one of, by precedence:
`user input` (widgets `a10_usd_per_hour` / `h100_usd_per_hour`), `measured (system.billing)` (DBUs per GPU-hour of this
pipeline's own serverless GPU usage in `system.billing.usage` × $/DBU from `system.billing.list_prices`; the most recent
run with billing data is used because billing lags by hours), or `list price` (bundle variables `a10_usd_per_hour` /
`h100_usd_per_hour`, defaulting to the public on-demand AI Runtime prices on AWS: A10 $2.50, H100 $7.00 per GPU-hour,
<https://www.databricks.com/product/pricing/ai-runtime>, checked 2026-12-14). Without access to `system.billing` the
notebook prints why and uses the list price. These are list prices; contracted discounts differ. Cost math lives in
`gpu_opt/cost.py` (unit-tested).

### GPU metrics are not in system tables
`system.compute.node_timeline` has no GPU columns and no serverless rows
([docs](https://docs.databricks.com/aws/en/admin/system-tables/compute)); the only serverless-GPU system data is billing
(`system.billing.usage` with the billing column `product_features.serverless_gpu`,
[docs](https://docs.databricks.com/aws/en/admin/system-tables/billing)). Workaround: `04_utilization_report` exports the
MLflow/NVML metrics to `gpu_utilization_summary` and includes a billing query to join cost with utilization.

### Recipe: Nsight Systems timeline via `databricks air run`
`recipes/nsys_air_run/` contains a CLI workload that captures `nsys profile -t cuda,nvtx,osrt` of a short NVTX-annotated
training run and copies the `.nsys-rep` to `/Volumes/<catalog>/<schema>/gpu_opt_artifacts/nsys/` (edit the path in `workload.yaml`):

```bash
databricks air run --file recipes/nsys_air_run/workload.yaml --watch --profile <your-profile>
```

* **Option A (default):** managed environment v6; `run_nsys.sh` installs `nsight-systems-cli` rootlessly from NVIDIA's
  repo (same helper as notebook 00).
* **Option B:** build `recipes/nsys_air_run/Dockerfile` (base `databricksruntime/air`, < 30 GB), push with
  `databricks air images push`, and set `environment.unity_catalog_image` in the YAML
  ([custom images](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/connecting/cli/docker-images)).
* Download the `.nsys-rep` and open it in the Nsight Systems GUI. `--gpu-metrics-devices` stays unavailable.
* Multi-GPU / multi-node (incl. multiple A10s) also goes through `databricks air run`; A10 notebooks are single-GPU,
  multi-GPU notebooks need 8×H100 / 8×B300 (`from databricks.air import distributed`; see `05_appendix_multi_gpu`).

## Suggested walkthrough order

Deploy and run the job once first so every notebook has results, then open them in this order:

| Notebook | Key takeaway |
|---|---|
| `00_gpu_capability_probe` | Telemetry (nvidia-smi, NVML) and tracing (`torch.profiler`) work; HW perf counters are blocked by the host driver. Note the usable CPU count: it bounds `num_workers`, often the first real CV bottleneck. |
| `01_baseline_profile` | Open the MLflow run: System metrics tab, `nvml/*` series, and a `profiler_traces/` file in <https://ui.perfetto.dev> (look for gaps between kernels and pageable `Memcpy HtoD`). Utilization alone ≠ saturated. |
| `02_optimization_ladder` | Use MLflow **Compare** on the child runs; each rung removes one bottleneck. The software-only speedup on the same GPU usually changes the H100 discussion. Caveats: batch ↔ LR scaling, compile time, dynamic shapes. |
| `03_inference_benchmark` | Find the batch knee and the p99-vs-throughput trade-off. If a detector flattens early, it is pre/post-processing (resize, NMS, Python), not the GPU. |
| `04_utilization_report` | Scorecard → `FIX_FIRST` / `TUNE_THEN_SCALE` / `READY_FOR_H100`, and $/1M images. Valid H100 triggers even when the A10 isn't saturated: the model doesn't fit in 24 GB, FP8, NVLink multi-GPU, time-to-result. |
| `06_real_data_loading` (optional) | Idle GPU time on real data is usually I/O: pack into large files, stage to local disk, or stream with `UCVolumeDataset`. |
| `07_litdata_streaming` (optional) | Shards or files? On one A10 every input path that outpaces the GPU trains at the same speed; shards pay off when data exceeds local disk, shards are reused across trainings, multi-node, or you need reproducible shuffle + mid-epoch resume. |
| `05_appendix_multi_gpu` | Scale out only after single-GPU saturation; check scaling efficiency ≥ 0.9. |

## FAQ
* **What is MFU?** Model FLOPs Utilization: achieved model FLOP/s ÷ the GPU's dense peak for that precision. It is the
  closest proxy for "how full is the GPU" when HW counters are blocked; NVML "utilization" only means *a kernel was running*.
* **Why does the MLflow System metrics tab show ~50 % GPU while training looks busy?** It averages over the whole run
  (model build, warmup, `torch.compile`, logging). Use the `steady_state/*` metrics (see above).
* **Can we get `ncu` / HW counters?** Not on serverless GPU (`ERR_NVGPUCTRPERM`, a host driver setting). Use
  `torch.profiler` + MFU, or reproduce the hot kernel on hardware where you control the driver.
* **Is DCGM available?** No; MLflow system metrics + NVML cover util / memory / power. DCGM PROF fields need the same counters.
* **Are GPU metrics in system tables?** No, only billing; `04` exports the MLflow/NVML metrics to Delta.
* **How much does profiling slow training?** `torch.profiler` with stacks/shapes is noticeable: keep `active` to 3–5
  steps. NVML sampling at 0.5 s is negligible.
* **Should I convert my images to LitData shards?** Only if the data doesn't fit on local disk, the same shards are
  reused by ≥ 2 trainings, the job is multi-node, or you need reproducible shuffle / mid-epoch resume. Otherwise copy
  to local disk with `parallel_copy_from_uc_volume` and use a normal shuffled `Dataset` (see [07](#litdata-shard-streaming-07)).
* **`parallel_copy_from_uc_volume` or `UCVolumeDataset`?** Default to the copy on a single node: real per-epoch shuffle,
  equal or better speed, plain PyTorch. `UCVolumeDataset` has no shuffle option; use it for multi-node sharding or
  when you can't wait for a copy.
* **A10 vs A10G?** Serverless "A10" on AWS reports as an A10G (similar Ampere GA102, different clocks/power); 00 records the device name.

## Hardware reference (dense peaks)

| | A10 (datasheet) | **A10G** (serverless "A10") | H100 SXM |
|---|---|---|---|
| BF16/FP16 tensor | 125 TFLOPS | ~70 TFLOPS (est.) | 989 TFLOPS |
| TF32 tensor | 62.5 | ~35 (est.) | 495 |
| FP32 | 31.2 | ~31 | 67 |
| Memory | 24 GB GDDR6 @ 600 GB/s | 24 GB GDDR6 @ 600 GB/s (23,028 MiB visible) | 80 GB HBM3 @ 3.35 TB/s |
| SMs · power limit | 72 · 150 W | 80 @ 1710 MHz · 300 W (measured) | 132 · 700 W |

Sources: [NVIDIA A10 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a10/pdf/a10-datasheet.pdf),
[NVIDIA H100 datasheet](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet). Which H100
form factor backs serverless GPU is not documented — 00 records `power.max_limit` (700 W ⇒ SXM). NVIDIA publishes
no A10G datasheet; the A10G tensor figures are commonly cited estimates, so treat A10G MFU as approximate.

## Key docs
* AI Runtime overview & limitations: <https://docs.databricks.com/aws/en/machine-learning/ai-runtime/overview>
* Notebook jobs on AI Runtime (`hardware_accelerator`, environments): <https://docs.databricks.com/aws/en/machine-learning/ai-runtime/connecting/notebook-jobs>
* Environments (Standard vs AI, env 6): <https://docs.databricks.com/aws/en/machine-learning/ai-runtime/develop-workloads/environment>
* `@distributed` (`databricks.air`): <https://docs.databricks.com/aws/en/machine-learning/ai-runtime/connecting/distributed-training>
* Tracking & observability (MLflow system metrics): <https://docs.databricks.com/aws/en/machine-learning/ai-runtime/monitor-deploy/tracking-observability>
