# Databricks notebook source
# MAGIC %md
# MAGIC # Appendix · Scaling out: `@distributed`, DDP and multi-GPU on AI Runtime
# MAGIC
# MAGIC *Not part of the default pipeline* (the job never requests multi-GPU A10). Attach this notebook to a
# MAGIC **GPU_8xH100** (or 8xB300) accelerator for real multi-GPU; on a 1×A10 it runs as a single-process dry run.
# MAGIC
# MAGIC ### API
# MAGIC | Package | Import | GPU count arg | GPU type values |
# MAGIC |---|---|---|---|
# MAGIC | Databricks AI Runtime SDK (`databricks-sdk-air`) | `from databricks.air import distributed` | `num_accelerators` | `"GPU_1xA10"`, `"GPU_1xH100"`, `"GPU_8xH100"`, `"GPU_8xB300"` |
# MAGIC
# MAGIC Source: [Distributed training in notebooks](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/connecting/distributed-training)
# MAGIC (Beta). Key facts:
# MAGIC * Notebook `@distributed` runs on **one node**: all GPUs of the attached accelerator (8 on 8×H100 / 8×B300).
# MAGIC   **A10 notebooks are single-GPU** — multi-GPU in a notebook requires 8×H100 or 8×B300.
# MAGIC * **Multi-node** (e.g. 16×H100, or **multiple A10s**) is **CLI only**: `databricks air run` (or a job
# MAGIC   `ai_runtime_task` with `compute.accelerator_type` + `accelerator_count`).
# MAGIC * Profile per rank: key trace dirs on `RANK`/`LOCAL_RANK` (one subdirectory per rank on the UC volume).
# MAGIC * Each `.distributed()` call creates an MLflow run (nested if one is active); worker stdout lands in the run's
# MAGIC   **Logs** tab.
# MAGIC
# MAGIC ### Before you scale out, check per-GPU efficiency
# MAGIC Scaling a starved single-GPU job to 8 GPUs gives you 8 starved GPUs. Run 02 first; then verify
# MAGIC **scaling efficiency** = (N-GPU throughput) / (N × 1-GPU throughput) ≥ 0.9 for DDP on NVLink.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements-gpu.txt

# COMMAND ----------

dbutils.library.restartPython()  # noqa: F821

# COMMAND ----------

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..")))
SRC = os.path.abspath(os.path.join(os.getcwd(), ".."))

# Use the AI Runtime SDK (package `databricks-sdk-air`, preinstalled in GPU env 6+).
from databricks.air import distributed

print("using databricks.air")

# COMMAND ----------

# MAGIC %md
# MAGIC ## DDP ResNet-50 with the same optimizations from the ladder
# MAGIC Everything inside the function runs **in each worker process** — imports, data loading, model creation.

# COMMAND ----------


@distributed()
def train_ddp(steps: int = 40, per_gpu_batch: int = 128):
    import os
    import sys
    import time

    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    sys.path.insert(0, SRC)
    from gpu_opt.workload import TrainConfig, build_loader, build_model

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")
    dist.init_process_group("nccl")
    world = dist.get_world_size()

    cfg = TrainConfig(batch_size=per_gpu_batch, num_workers=4, pin_memory=True, non_blocking=True,
                      persistent_workers=True, amp_dtype="bf16", channels_last=True)
    # NOTE: synthetic data; with real data use DistributedSampler (or databricks.air.data.UCVolumeDataset).
    loader = build_loader(cfg, length=per_gpu_batch * (steps + 12))
    model = build_model(cfg).to(dev).to(memory_format=torch.channels_last)
    model = DDP(model, device_ids=[local_rank], gradient_as_bucket_view=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
    it = iter(loader)
    for step in range(steps + 10):
        if step == 10:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        x, y = next(it)
        x = x.to(dev, non_blocking=True).contiguous(memory_format=torch.channels_last)
        y = y.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    tp = steps * per_gpu_batch * world / (time.perf_counter() - t0)
    # Per-rank tracing would go to f"{trace_root}/rank_{dist.get_rank()}" (one dir per rank).
    if dist.get_rank() == 0:
        import mlflow

        mlflow.log_metrics({"ddp_throughput_img_s": tp, "world_size": world})
        print(f"world={world} throughput={tp:.0f} img/s ({tp / world:.0f}/GPU)")
    dist.destroy_process_group()
    return tp


# COMMAND ----------

result = train_ddp.distributed(steps=40, per_gpu_batch=128)
print(result)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Multi-node / job form (for reference)
# MAGIC ```yaml
# MAGIC # bundle task using the AI Runtime task type (CLI-style workload, multi-node capable)
# MAGIC tasks:
# MAGIC   - task_key: ddp_train
# MAGIC     ai_runtime_task:
# MAGIC       experiment: cv_gpu_opt_ddp
# MAGIC       deployments:
# MAGIC         - compute:
# MAGIC             accelerator_type: GPU_8xH100
# MAGIC             accelerator_count: 16      # 2 nodes x 8 GPUs
# MAGIC           # command / code source: see `databricks bundle schema` -> jobs.DeploymentSpec
# MAGIC ```
# MAGIC Easiest path: write a `workload.yaml` and `databricks air run --file workload.yaml --watch`, then convert it with
# MAGIC [Convert a workload to a bundle](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/monitor-deploy/convert-workload-to-bundle).
# MAGIC Use `torchrun`-style env vars (`RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`) — same DDP code as above.
