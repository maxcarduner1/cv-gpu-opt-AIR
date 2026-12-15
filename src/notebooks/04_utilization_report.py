# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Utilization report — A10 saturation scorecard & H100 readiness
# MAGIC
# MAGIC **Goal #5:** *Are we fully using A10s, and when does moving to H100 make sense?*
# MAGIC
# MAGIC This notebook reads the MLflow runs produced by 01–03 for one pipeline run, writes
# MAGIC `<catalog>.<schema>.gpu_utilization_summary`, scores each training configuration and produces a decision.
# MAGIC It needs no GPU (runs on serverless CPU in the job).
# MAGIC
# MAGIC ### The rubric
# MAGIC | Check | PASS | WARN | FAIL → fix first |
# MAGIC |---|---|---|---|
# MAGIC | GPU busy (NVML util, steady-state mean over the timed window) | ≥ 90 % | 75–90 % | < 75 % |
# MAGIC | MFU (vs dense peak for the precision used) | ≥ 35 % | 20–35 % | < 20 % |
# MAGIC | Input stall (GPU idle gap share of step) | ≤ 5 % | 5–15 % | > 15 % |
# MAGIC | H2D copy share of step | ≤ 5 % | 5–15 % | > 15 % |
# MAGIC | Memory used (peak / 24 GB) | ≥ 70 % | 40–70 % | < 40 % |
# MAGIC | Power draw (mean / NVML power limit; 300 W on A10G) | ≥ 80 % | 60–80 % | < 60 % |
# MAGIC | Thermal/HW throttling | < 5 % of samples | ≥ 5 % | — |
# MAGIC
# MAGIC **Which utilization number?** The scorecard's *GPU busy* check uses **`steady_state/gpu_util_mean`** — NVML util
# MAGIC over the timed training steps only. It is **not** the MLflow System-metrics average
# MAGIC (`system/gpu_0_utilization_percentage`), which spans the whole run including model build, warmup, `torch.compile`
# MAGIC and logging. Runs logged before the steady-state metrics existed fall back to `nvml_gpu_util_mean` (same NVML
# MAGIC sampler, sliced to the same window). The table also reports `wall_clock_share_timed` so you can see how much of
# MAGIC each run was timed. NVML util = *some kernel was running*; read it together with MFU and power.
# MAGIC
# MAGIC **Decision:** `FIX_FIRST` if the GPU is starved or any check fails · `TUNE_THEN_SCALE` if only warnings remain
# MAGIC and memory isn't the constraint · `READY_FOR_H100` when the A10 is saturated — *then* benchmark 1×H100 with the
# MAGIC same code and compare **cost per sample**, not hourly price.

# COMMAND ----------

# MAGIC %pip install -q "mlflow-skinny[databricks]>=3.1" matplotlib pandas

# COMMAND ----------

dbutils.library.restartPython()  # noqa: F821

# COMMAND ----------

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..")))

dbutils.widgets.text("catalog", "main")  # noqa: F821
dbutils.widgets.text("schema", "cv_gpu_opt")  # noqa: F821
dbutils.widgets.text("experiment_id", "")  # noqa: F821
dbutils.widgets.text("experiment_path", "")  # noqa: F821
dbutils.widgets.text("pipeline_run_id", "interactive")  # noqa: F821
dbutils.widgets.text("a10_usd_per_hour", "")  # noqa: F821  (user override; blank = measured/list price)
dbutils.widgets.text("h100_usd_per_hour", "")  # noqa: F821  (user override; blank = measured/list price)
dbutils.widgets.text("a10_list_usd_per_hour", "2.50")  # noqa: F821  (bundle var a10_usd_per_hour)
dbutils.widgets.text("h100_list_usd_per_hour", "7.00")  # noqa: F821  (bundle var h100_usd_per_hour)

W = {k: dbutils.widgets.get(k) for k in ["catalog", "schema", "experiment_id", "experiment_path", "pipeline_run_id",  # noqa: F821
                                          "a10_usd_per_hour", "h100_usd_per_hour", "a10_list_usd_per_hour",
                                          "h100_list_usd_per_hour"]}
if not W["experiment_id"] and not W["experiment_path"]:
    W["experiment_path"] = f"/Users/{spark.sql('select current_user()').first()[0]}/cv_gpu_opt_interactive"  # noqa: F821
print(W)

# COMMAND ----------

import math  # noqa: E402

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402

from gpu_opt import hw, scorecard, uc  # noqa: E402

exp = mlflow.get_experiment(W["experiment_id"]) if W["experiment_id"] else mlflow.get_experiment_by_name(W["experiment_path"])
flt = f"tags.`gpu_opt.pipeline_run_id` = '{W['pipeline_run_id']}'"
runs = mlflow.search_runs(experiment_ids=[exp.experiment_id], filter_string=flt, max_results=500)
if runs.empty:  # fall back to the most recent pipeline run in the experiment
    allr = mlflow.search_runs(experiment_ids=[exp.experiment_id], max_results=500, order_by=["start_time DESC"])
    latest = allr["tags.gpu_opt.pipeline_run_id"].dropna().iloc[0]
    runs = allr[allr["tags.gpu_opt.pipeline_run_id"] == latest]
    print("No runs for requested pipeline_run_id; using latest:", latest)
print(f"{len(runs)} runs found")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Build the summary table

# COMMAND ----------

M = {
    "throughput_img_s": "metrics.throughput_img_s",
    "mfu": "metrics.mfu",
    "achieved_tflops": "metrics.achieved_tflops",
    "peak_tflops": "metrics.peak_tflops",
    "batch_size": "metrics.batch_size",
    "gpu_util_mean": "metrics.steady_state/gpu_util_mean",  # falls back to nvml_gpu_util_mean (see FALLBACK)
    "gpu_util_p05": "metrics.steady_state/gpu_util_p05",
    "steady_timed_seconds": "metrics.steady_state/timed_seconds",
    "run_seconds": "metrics.steady_state/run_seconds",
    "wall_clock_share_timed": "metrics.steady_state/wall_clock_share_timed",
    "nvml_gpu_util_mean": "metrics.nvml_gpu_util_mean",
    "gpu_util_frac_ge90": "metrics.nvml_gpu_util_frac_ge90",
    "power_w_mean": "metrics.nvml_power_w_mean",
    "power_frac_of_limit_mean": "metrics.nvml_power_frac_of_limit_mean",
    "sm_clock_frac_of_max_mean": "metrics.nvml_sm_clock_frac_of_max_mean",
    "mem_used_frac_max": "metrics.nvml_mem_used_frac_max",
    "mem_reserved_frac": "metrics.mem_reserved_frac",
    "data_wait_frac": "metrics.data_wait_frac",
    "data_wait_frac_host": "metrics.data_wait_frac_host",
    "h2d_frac": "metrics.h2d_frac",
    "step_time_ms": "metrics.step_time_ms",
    "throttle_thermal_frac": "metrics.nvml_throttle_thermal_frac",
    "throttle_power_frac": "metrics.nvml_throttle_power_frac",
}


# Older runs (before steady_state/* existed): fall back to the legacy NVML names.
FALLBACK = {"gpu_util_mean": "metrics.nvml_gpu_util_mean", "gpu_util_p05": "metrics.nvml_gpu_util_p05"}


def g(row, col):
    v = row.get(col)
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def metric(row, key):
    v = g(row, M[key])
    return g(row, FALLBACK[key]) if v is None and key in FALLBACK else v


records, score_rows = [], []
for _, r in runs.iterrows():
    nb = r.get("tags.gpu_opt.notebook")
    rung = r.get("tags.gpu_opt.rung")
    rec = {
        "pipeline_run_id": r.get("tags.gpu_opt.pipeline_run_id"),
        "notebook": nb,
        "rung": rung,
        "run_name": r.get("tags.mlflow.runName"),
        "run_id": r["run_id"],
        "start_time": r["start_time"],
        "precision": r.get("params.amp_dtype") if r.get("params.amp_dtype") not in (None, "None") else "fp32/tf32",
        "model": r.get("params.model"),
        **{k: metric(r, k) for k in M},
        "gpu_util_source": "steady_state" if g(r, M["gpu_util_mean"]) is not None else "nvml_legacy",
    }
    is_train = nb in ("01_baseline_profile", "02_optimization_ladder") and rung not in ("parent", None)
    if is_train and rec["throughput_img_s"]:
        checks = scorecard.evaluate(
            {
                "gpu_util_mean": rec["gpu_util_mean"],
                "mfu": rec["mfu"],
                "data_wait_frac": rec["data_wait_frac"] if rec["data_wait_frac"] is not None else rec["data_wait_frac_host"],
                "h2d_frac": rec["h2d_frac"],
                "mem_used_frac_max": rec["mem_used_frac_max"] or rec["mem_reserved_frac"],
                "power_frac_of_limit_mean": rec["power_frac_of_limit_mean"],
                "throttle_thermal_frac": rec["throttle_thermal_frac"],
            }
        )
        dec = scorecard.decide(checks)
        rec.update(verdict=dec["verdict"], verdict_reason=dec["reason"], n_fail=len(dec["fails"].split(",")) if dec["fails"] else 0)
        score_rows += scorecard.checks_to_rows(rec["run_name"], checks)
    records.append(rec)

summary = pd.DataFrame(records).sort_values("start_time")
summary["start_time"] = pd.to_datetime(summary["start_time"], utc=True).dt.tz_localize(None)
# Explicit dtypes: an all-None pandas column can't be schema-inferred by Spark.
for k in list(M) + ["n_fail"]:
    summary[k] = pd.to_numeric(summary[k], errors="coerce").astype("float64") if k in summary else float("nan")
for k in ["pipeline_run_id", "notebook", "rung", "run_name", "run_id", "precision", "model", "verdict", "verdict_reason",
          "gpu_util_source"]:
    summary[k] = summary[k].fillna("").astype(str) if k in summary else ""
display(summary)  # noqa: F821

# COMMAND ----------

table = uc.fq(W["catalog"], W["schema"], "gpu_utilization_summary")
# Idempotent per pipeline run: re-running / repairing this task replaces its rows instead of duplicating them.
for pid in summary["pipeline_run_id"].unique():
    try:
        spark.sql(f"DELETE FROM {table} WHERE pipeline_run_id = '{pid}'")  # noqa: F821
    except Exception as e:  # table doesn't exist yet on the first run
        print("delete skipped:", str(e)[:120])
uc.write_delta(spark, summary.astype({"start_time": "datetime64[us]"}), table, mode="append")  # noqa: F821
print("wrote", len(summary), "rows ->", table)

# COMMAND ----------

# MAGIC %md
# MAGIC ## A10 saturation scorecard

# COMMAND ----------

sc = pd.DataFrame(score_rows)
if not sc.empty:
    pivot = sc.pivot_table(index="run_name", columns="name", values="status", aggfunc="first")
    order = [n for n in summary["run_name"] if n in pivot.index]
    pivot = pivot.loc[order]

    def _c(v):
        return {"PASS": "background-color:#d4edda", "WARN": "background-color:#fff3cd",
                "FAIL": "background-color:#f8d7da"}.get(v, "")

    try:
        displayHTML(pivot.style.map(_c).to_html())  # noqa: F821
    except Exception:
        display(pivot)  # noqa: F821

# COMMAND ----------

train = summary[summary["verdict"] != ""]
base = train.iloc[0] if len(train) else None
best = train.loc[train["throughput_img_s"].idxmax()] if len(train) else None
if best is not None:
    print(f"Baseline : {base['run_name']:22s} {base['throughput_img_s']:8.1f} img/s  MFU {base['mfu'] or 0:.1%}  -> {base['verdict']}")
    print(f"Best     : {best['run_name']:22s} {best['throughput_img_s']:8.1f} img/s  MFU {best['mfu'] or 0:.1%}  -> {best['verdict']}")
    print(f"Speedup from software alone: {best['throughput_img_s'] / base['throughput_img_s']:.2f}x on the same A10")
    print("\nDECISION:", best["verdict"], "—", best["verdict_reason"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Back-of-envelope: A10 vs H100 cost per 1M images
# MAGIC **Where the $/GPU-hour comes from** (column `price_source` in the table), highest precedence first:
# MAGIC 1. **`user input`** — the `a10_usd_per_hour` / `h100_usd_per_hour` widgets (blank by default; enter your
# MAGIC    contracted rate here).
# MAGIC 2. **`measured (system.billing)`** — this pipeline's own serverless GPU usage: DBUs per GPU-hour from
# MAGIC    `system.billing.usage` (`product_features.serverless_gpu`, job runs of this pipeline, classified A10 vs H100 by
# MAGIC    the GPU name logged in MLflow) × the $/DBU from `system.billing.list_prices`. Billing lags by hours, so the
# MAGIC    current run usually isn't there yet: the most recent completed run with billing data is used instead.
# MAGIC 3. **`list price`** — bundle variables `a10_usd_per_hour` / `h100_usd_per_hour`, defaulting to the public
# MAGIC    on-demand AI Runtime list prices on AWS: **A10 $2.50 / GPU-hr, H100 $7.00 / GPU-hr**
# MAGIC    (<https://www.databricks.com/product/pricing/ai-runtime>, checked 2026-12-14). `system.billing.list_prices`
# MAGIC    has no GPU-type-specific serverless SKU (usage is billed as DBUs on the Model Training SKU), so the H100 price
# MAGIC    falls back to this unless the pipeline has already been run on an H100.
# MAGIC
# MAGIC These are **list prices — contracted discounts differ.** The **A10 row is measured** (best throughput from the
# MAGIC runs above); **H100 rows are PROJECTED**: the measured A10 throughput × a speedup scenario, not an H100
# MAGIC measurement.
# MAGIC
# MAGIC H100 speedup scenarios (same code, BF16):
# MAGIC * **compute-bound ceiling** = BF16 peak ratio 989 / ~70 (A10G) ≈ **14×** (rarely reached for CNNs)
# MAGIC * **bandwidth-bound** = 3.35 TB/s / 0.6 TB/s ≈ **5.6×**
# MAGIC * **typical CNN/detector** ≈ **3×** (kernel launch / small-op overhead doesn't shrink with a bigger GPU)
# MAGIC
# MAGIC H100 wins on cost only if its realized speedup > price ratio (`h100_breakeven_speedup`). Replace the scenario
# MAGIC numbers with a measured 1×H100 run (`databricks bundle run gpu_opt_pipeline -t dev --var accelerator=GPU_1xH100`).

# COMMAND ----------

try:
    display(spark.sql(  # noqa: F821
        "SELECT sku_name, usage_unit, pricing.default AS list_price_per_unit FROM system.billing.list_prices "
        "WHERE price_end_time IS NULL AND (upper(sku_name) LIKE '%MODEL_TRAINING%' OR upper(sku_name) LIKE '%GPU%') LIMIT 50"
    ))
except Exception as e:
    print("system.billing.list_prices not accessible:", str(e)[:200])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Why we export GPU metrics to Delta ourselves
# MAGIC GPU utilization is **not** in system tables: `system.compute.node_timeline` has no GPU columns and no serverless
# MAGIC rows ([docs](https://docs.databricks.com/aws/en/admin/system-tables/compute)). The only serverless-GPU system data
# MAGIC is **billing**: `system.billing.usage` with `product_features.serverless_gpu`
# MAGIC ([docs](https://docs.databricks.com/aws/en/admin/system-tables/billing)). The `gpu_utilization_summary` table
# MAGIC written above is the workaround — join it to billing on time / job run to get *cost per utilized GPU-hour*.

# COMMAND ----------

try:
    display(spark.sql(  # noqa: F821
        """
        SELECT usage_date, sku_name, usage_metadata.job_id AS job_id, usage_metadata.job_run_id AS job_run_id,
               product_features.serverless_gpu AS serverless_gpu, SUM(usage_quantity) AS dbus
        FROM system.billing.usage
        WHERE product_features.serverless_gpu IS NOT NULL AND usage_date >= current_date() - INTERVAL 14 DAYS
        GROUP BY ALL ORDER BY usage_date DESC LIMIT 100
        """
    ))
except Exception as e:
    print("system.billing.usage not accessible (needs system-table grants):", str(e)[:200])

# COMMAND ----------

from gpu_opt import cost as costlib  # noqa: E402

# 1) GPU type of each pipeline (= job) run, from the GPU name 01 logs as an MLflow param.
allruns = mlflow.search_runs(experiment_ids=[exp.experiment_id], max_results=2000)
run_gpu = {}
if "params.gpu.name" in allruns:
    for _, r in allruns.dropna(subset=["params.gpu.name"]).iterrows():
        rid = r.get("tags.gpu_opt.pipeline_run_id")
        if rid and rid != "interactive":
            run_gpu[str(rid)] = costlib.gpu_family(r["params.gpu.name"])
print("pipeline runs with a known GPU:", {k: v for k, v in list(run_gpu.items())[:10]})

# 2) Their serverless GPU billing records + $/DBU list price (fail-safe: no grants -> fall back to list price).
measured, billing_note = {}, ""
ids = [i for i in run_gpu if i.isdigit()]
if ids:
    try:
        id_list = ", ".join(f"'{i}'" for i in ids)
        bill = spark.sql(f"""
            SELECT u.usage_metadata.job_run_id AS job_run_id, u.usage_quantity, u.usage_start_time, u.usage_end_time,
                   CAST(p.pricing.default AS DOUBLE) AS usd_per_dbu
            FROM system.billing.usage u
            LEFT JOIN system.billing.list_prices p
              ON u.sku_name = p.sku_name AND u.cloud = p.cloud AND u.usage_unit = p.usage_unit AND p.currency_code = 'USD'
             AND u.usage_start_time >= p.price_start_time
             AND (p.price_end_time IS NULL OR u.usage_start_time < p.price_end_time)
            WHERE u.product_features.serverless_gpu IS NOT NULL AND u.usage_unit = 'DBU'
              AND u.usage_date >= current_date() - INTERVAL 60 DAYS
              AND u.usage_metadata.job_run_id IN ({id_list})
        """).toPandas()
        measured = costlib.measured_prices(bill.to_dict("records"), run_gpu, prefer_run_ids=[W["pipeline_run_id"]])
        billing_note = f"{len(bill)} billing records for {bill['job_run_id'].nunique() if len(bill) else 0} job runs"
    except Exception as e:  # noqa: BLE001 - e.g. no SELECT on system.billing
        billing_note = f"system.billing not accessible, using list prices: {type(e).__name__}: {str(e)[:200]}"
else:
    billing_note = "no job runs of this pipeline with a known GPU yet (interactive run?), using list prices"
print(billing_note)
for fam, m in measured.items():
    cur = " (current run)" if m["job_run_id"] == W["pipeline_run_id"] else " (most recent run with billing data)"
    print(f"measured {fam}: {m['dbu_per_gpu_hour']:.3f} DBU/GPU-h x ${m['usd_per_dbu']:.3f}/DBU = "
          f"${m['usd_per_hour']:.2f}/GPU-h from job run {m['job_run_id']}{cur}")

A10_PRICE = costlib.resolve_price(W["a10_usd_per_hour"], measured.get("A10", {}).get("usd_per_hour"),
                                  W["a10_list_usd_per_hour"])
H100_PRICE = costlib.resolve_price(W["h100_usd_per_hour"], measured.get("H100", {}).get("usd_per_hour"),
                                   W["h100_list_usd_per_hour"])
print("A10 price:", A10_PRICE, "| H100 price:", H100_PRICE)

# COMMAND ----------

if best is not None:
    cost = pd.DataFrame(costlib.cost_rows(
        best["throughput_img_s"], A10_PRICE, H100_PRICE,
        {"typical CNN/detector": 3.0,
         "bandwidth-bound": hw.H100_SXM.mem_bw_gbs / hw.A10G.mem_bw_gbs,
         "compute ceiling (BF16 peak ratio)": hw.H100_SXM.bf16_tflops / hw.A10G.bf16_tflops}))
    display(cost)  # noqa: F821
    if A10_PRICE[0] and H100_PRICE[0]:
        print(f"H100 must be > {costlib.h100_breakeven_speedup(A10_PRICE[0], H100_PRICE[0]):.1f}x faster than your best "
              "A10 run to be cheaper per image. It is *always* faster in wall-clock; decide on time-to-result vs cost.")
        print("Prices are list prices (source per row in price_source); contracted discounts differ.")
    else:
        print("No usable price: set a10_usd_per_hour / h100_usd_per_hour (widgets or bundle variables).")

# COMMAND ----------

# MAGIC %md
# MAGIC ## When an H100 is the right call (even if the A10 isn't saturated)
# MAGIC * The model + activations **don't fit in 24 GB** even with BF16, activation checkpointing and a small batch
# MAGIC   (common for SAM-class ViT-H encoders at high resolution) → 80 GB H100.
# MAGIC * You need **FP8** (Transformer Engine) or **multi-GPU NVLink** (8×H100 node) for transformer training.
# MAGIC * **Time-to-result** matters more than $/sample (e.g. nightly retrain window).
# MAGIC
# MAGIC Otherwise: get the A10 to `READY_FOR_H100` first — every fix you make on A10 carries over and is worth *more* on H100.

# COMMAND ----------

dbutils.notebook.exit(str(best["verdict"]) if best is not None else "NO_TRAINING_RUNS")  # noqa: F821
