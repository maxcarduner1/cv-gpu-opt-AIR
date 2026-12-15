# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · GPU capability probe — what can you see on Serverless GPU?
# MAGIC
# MAGIC **Question #1:** *"What can and can't we access on the serverless runtime for profiling?
# MAGIC Nsight Systems / Compute, hardware perf counters, CUPTI, nvidia-smi, NVML, DCGM?"*
# MAGIC
# MAGIC Rather than answer from memory, this notebook **tests every tool empirically on the GPU you are attached to**
# MAGIC and writes a CAN / CAN'T matrix to `<catalog>.<schema>.gpu_capability_probe`. Re-run it whenever the
# MAGIC environment version changes (e.g. AI Runtime env 6 → 7) — the answers can change.
# MAGIC
# MAGIC | Layer | Tool | Needs special privileges? |
# MAGIC |---|---|---|
# MAGIC | Device telemetry | `nvidia-smi`, NVML (`pynvml`) | No — user-space driver queries |
# MAGIC | Kernel timeline | `torch.profiler` (CUPTI **Activity** API), Nsight Systems timeline | No |
# MAGIC | HW perf counters | Nsight Compute (`ncu`), CUPTI range profiler, `nsys --gpu-metrics-devices`, DCGM `DCGM_FI_PROF_*` | **Yes** — blocked when the driver sets `RmProfilingAdminOnly=1` (`NVreg_RestrictProfilingToAdminUsers`) → `ERR_NVGPUCTRPERM` |
# MAGIC | Device control | `nvidia-smi -lgc / -pl / -pm` (clocks, power, persistence) | Root — platform-controlled on serverless |
# MAGIC
# MAGIC Every probe is **fail-safe** (try/except + subprocess timeouts), so this notebook always completes and records
# MAGIC *why* something failed.
# MAGIC
# MAGIC > Serverless GPU = Databricks **AI Runtime**. Docs: <https://docs.databricks.com/aws/en/machine-learning/ai-runtime/overview>

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup
# MAGIC AI Runtime **scheduled jobs don't install dependencies from the Environments panel**
# MAGIC ([docs](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/connecting/notebook-jobs)),
# MAGIC so every notebook installs its pinned requirements itself. In env 6 the Standard environment ships CUDA 13
# MAGIC but **not** `torch`; we pin the Databricks-tested `torch==2.11.0`.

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
dbutils.widgets.dropdown("try_install_nsight", "true", ["true", "false"])  # noqa: F821
dbutils.widgets.text("pipeline_run_id", "interactive")  # noqa: F821

CATALOG = dbutils.widgets.get("catalog")  # noqa: F821
SCHEMA = dbutils.widgets.get("schema")  # noqa: F821
VOLUME = dbutils.widgets.get("volume")  # noqa: F821
TRY_INSTALL = dbutils.widgets.get("try_install_nsight") == "true"  # noqa: F821
PIPELINE_RUN_ID = dbutils.widgets.get("pipeline_run_id")  # noqa: F821

from gpu_opt import capabilities, probe, uc  # noqa: E402

print("UC bootstrap:", uc.ensure_uc(spark, CATALOG, SCHEMA, VOLUME))  # noqa: F821

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run all probes
# MAGIC `try_install_nsight=true` attempts a **rootless** install of Nsight Systems CLI / Nsight Compute by downloading
# MAGIC NVIDIA's official `.deb` packages and extracting them into `/tmp` (no `apt`, no sudo). That tells us two separate
# MAGIC things: (a) is the binary present / installable, and (b) does it actually *work* given the driver's permission
# MAGIC settings. Expect ~2–5 minutes for the downloads (~230 MB nsys-cli, ~400 MB ncu).

# COMMAND ----------

import time  # noqa: E402

import pandas as pd  # noqa: E402

t0 = time.time()
results = probe.run_all(try_install_nsight=TRY_INSTALL)
print(f"{len(results)} probes in {time.time() - t0:.0f}s")

# Each row gets two slots: documented (doc_status/doc_url from gpu_opt.capabilities) and empirical (status).
df = pd.DataFrame(capabilities.annotate_rows([r.as_row() for r in results]))
df.insert(0, "pipeline_run_id", PIPELINE_RUN_ID)
df.insert(1, "probe_ts", pd.Timestamp.utcnow().tz_localize(None))
gpu_name = next((r.detail for r in results if r.capability == "PyTorch CUDA runtime"), "")
df.insert(2, "gpu_context", gpu_name[:300])

# COMMAND ----------

# MAGIC %md
# MAGIC ## The CAN / CAN'T matrix — documented vs. empirical
# MAGIC One row per capability: **documented** status + doc link (curated in `gpu_opt/capabilities.py`; `PENDING` =
# MAGIC no citation confirmed yet) next to the **empirical** result measured on *this* GPU right now. Where they
# MAGIC disagree, trust the empirical column for this env version and flag the doc gap.

# COMMAND ----------

def _color(v):
    return {
        "CAN": "background-color:#d4edda",
        "CAN'T": "background-color:#f8d7da",
        "PARTIAL": "background-color:#fff3cd",
    }.get(v, "background-color:#e2e3e5")


summary_matrix = pd.DataFrame(capabilities.matrix(df.to_dict("records")))
try:
    displayHTML(  # noqa: F821
        summary_matrix.style.map(_color, subset=["doc_status", "empirical_status"]).hide(axis="index").to_html()
    )
except Exception:
    display(summary_matrix)  # noqa: F821

# COMMAND ----------

# MAGIC %md
# MAGIC ### All probe rows (each sub-check)

# COMMAND ----------

detail = df[["capability_id", "category", "capability", "status", "detail", "doc_status", "doc_url"]]
try:
    displayHTML(detail.style.map(_color, subset=["status", "doc_status"]).hide(axis="index").to_html())  # noqa: F821
except Exception:
    display(detail)  # noqa: F821

# COMMAND ----------

# MAGIC ### Evidence (raw command output) — expand for details

# COMMAND ----------

for r in results:
    if r.evidence:
        print(f"===== [{r.status}] {r.category} :: {r.capability} ({r.duration_s}s)\n{r.evidence[:1500]}\n")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Persist to Delta

# COMMAND ----------

table = uc.fq(CATALOG, SCHEMA, "gpu_capability_probe")
try:  # idempotent per pipeline run (task retries / repairs replace rows)
    spark.sql(f"DELETE FROM {table} WHERE pipeline_run_id = '{PIPELINE_RUN_ID}'")  # noqa: F821
except Exception as e:
    print("delete skipped:", str(e)[:120])
uc.write_delta(spark, df, table, mode="append")  # noqa: F821
print("wrote", len(df), "rows to", table)
display(spark.sql(f"SELECT status, count(*) n FROM {table} WHERE pipeline_run_id = '{PIPELINE_RUN_ID}' GROUP BY status"))  # noqa: F821

# COMMAND ----------

# MAGIC %md
# MAGIC ## How to read this
# MAGIC
# MAGIC * **NVML / nvidia-smi = CAN.** Utilization, memory, power vs limit, SM clock vs max, temperature and
# MAGIC   **throttle reasons** are all readable. That is enough to answer *"is the A10 busy and drawing power?"* →
# MAGIC   notebooks 01/02 log them to MLflow every 0.5 s.
# MAGIC * **torch.profiler = CAN.** Kernel-level timelines (CUPTI activity tracing) do *not* need perf-counter rights.
# MAGIC   This is the primary deep-dive tool on serverless: per-op CUDA time, memory, shapes, stacks, Chrome traces.
# MAGIC * **Nsight Systems timeline** — whatever the matrix says for `nsys profile -t cuda,nvtx,osrt`. Timeline tracing is
# MAGIC   CUPTI-activity based, so it usually works once the binary is available; `--gpu-metrics-devices` (HW sampling) needs counters.
# MAGIC * **HW perf counters (ncu, CUPTI range profiler, DCGM PROF fields)** — if `RmProfilingAdminOnly=1` and you are not
# MAGIC   root, these are blocked (`ERR_NVGPUCTRPERM`). That is a *driver/host* setting on a managed multi-tenant service,
# MAGIC   not something a notebook can change. Workarounds:
# MAGIC   1. Use **MFU** (achieved model FLOP/s ÷ peak) as the "are the tensor cores busy" proxy — computed in 01/02.
# MAGIC   2. Use **power draw vs the power limit (300 W on the serverless A10G)** as a hardware-level proxy for real SM/tensor activity.
# MAGIC   3. If you truly need per-kernel roofline counters for a specific kernel, reproduce it on **classic GPU compute**
# MAGIC      (a `g5.*` A10G instance where you control the init script / driver params) and run `ncu` there.
# MAGIC * **DCGM** is not part of the serverless image; GPU telemetry is surfaced through MLflow **System metrics** and the
# MAGIC   notebook **GPU resources** pane instead.

# COMMAND ----------

dbutils.notebook.exit(summary_matrix[["capability_id", "doc_status", "empirical_status"]].to_json(orient="records"))  # noqa: F821
