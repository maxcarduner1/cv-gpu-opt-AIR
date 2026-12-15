# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Real images: is your GPU waiting on storage?
# MAGIC
# MAGIC Notebooks 01–03 use synthetic images so the GPU is the only variable. Real training jobs read files, and on
# MAGIC serverless GPU **the most common reason a GPU sits idle is input I/O, not the model.** This notebook trains the same
# MAGIC ResNet-50 on the same sample set of real images (a small public baseball-equipment dataset) five ways and changes **only the input pipeline**.
# MAGIC
# MAGIC ### Why idle time is usually I/O
# MAGIC Unity Catalog volumes are backed by cloud object storage. Through the `/Volumes/...` mount they are **fast for large
# MAGIC sequential files** (high bandwidth, aggressive read-ahead) and **slow for many small files**: every small JPEG pays a
# MAGIC per-file round trip (open, metadata, first byte) that the GPU can't hide. A CV training set is typically millions of
# MAGIC 30–300 KB images, which is the slow case.
# MAGIC
# MAGIC ### Three fixes
# MAGIC | Fix | How | Variant here |
# MAGIC |---|---|---|
# MAGIC | **Pack** small files into large ones | tar / WebDataset / MDS shards of roughly 1–10 GiB; read sequentially | `C1` (one tar, copied then extracted) |
# MAGIC | **Stage** to local disk before training | `databricks.air.data.parallel_copy_from_uc_volume` (many copies in parallel) | `C2` |
# MAGIC | **Stream** with local caching | `databricks.air.data.UCVolumeDataset` + `databricks.air.data.DataLoader` | `B` |
# MAGIC
# MAGIC Baselines: `A` reads the JPEGs straight from `/Volumes` with a default `DataLoader` (`num_workers=0`), `A'` is the
# MAGIC same with the tuned `DataLoader` knobs from 02's `r1_dataloader` rung (workers, pinned memory, `non_blocking`,
# MAGIC persistent workers, prefetch). `C1`/`C2` use the same tuned knobs on local files.
# MAGIC
# MAGIC **Fixed for every variant:** ResNet-50 multi-label classifier (ball / bat / glove present, BCE loss), BF16 autocast,
# MAGIC `channels_last`, batch 64, one shared `decode()` (PIL → letterbox to a fixed square → `uint8` tensor; normalization
# MAGIC runs on the GPU). Labels come from a **UC table** and are loaded once at startup; no label file is read per item.
# MAGIC
# MAGIC Docs: [Load data on AI Runtime](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/develop-workloads/dataloading)
# MAGIC · [`databricks.air.data` API](https://api-docs.databricks.com/python/databricks-sdk-air/api/data.html)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup
# MAGIC `databricks-sdk-air[data]` provides `databricks.air.data` (`UCVolumeDataset` is **Beta**; GPU environment 6+;
# MAGIC `parallel_copy_from_uc_volume` needs `databricks-sdk-air` 0.1.3+). Its `data` extra also brings a compatible
# MAGIC `torch`, so the next cell prints the versions that were actually installed and flags a difference from the
# MAGIC `torch` pin the other notebooks use. If a `databricks.air.data` feature is missing, its variant is **skipped with a
# MAGIC recorded reason** instead of failing the notebook.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements-dataload.txt

# COMMAND ----------

dbutils.library.restartPython()  # noqa: F821

# COMMAND ----------

import importlib.metadata as _md
import os
import re


def _ver(pkg):
    try:
        return _md.version(pkg)
    except _md.PackageNotFoundError:
        return None


_req = open(os.path.join(os.getcwd(), "..", "requirements-gpu.txt")).read()
TORCH_PIN = (re.search(r"^torch==([\w.]+)", _req, re.M) or [None, None])[1]
VERSIONS = {p: _ver(p) for p in ("torch", "torchvision", "databricks-sdk-air", "pillow", "mlflow")}
TORCH_MATCHES_PIN = bool(VERSIONS["torch"]) and VERSIONS["torch"].split("+")[0] == TORCH_PIN
for k, v in VERSIONS.items():
    print(f"{k:20s} {v}")
print(f"gpu_env torch pin    {TORCH_PIN}  ->  "
      + ("matches" if TORCH_MATCHES_PIN else "DIFFERS: databricks-sdk-air[data] resolved a different torch; "
                                             "results stay comparable within this notebook, not to 01-03"))

# COMMAND ----------

import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..")))

dbutils.widgets.text("catalog", "main")  # noqa: F821
dbutils.widgets.text("schema", "cv_gpu_opt")  # noqa: F821
dbutils.widgets.text("experiment_id", "")  # noqa: F821
dbutils.widgets.text("experiment_path", "")  # noqa: F821
dbutils.widgets.text("pipeline_run_id", "interactive")  # noqa: F821
dbutils.widgets.text("manifest_table", "")  # noqa: F821
dbutils.widgets.text("image_root", "/Volumes/main/cv_gpu_opt/raw_images/yolo")  # noqa: F821
dbutils.widgets.text("dataset_tar", "/Volumes/main/cv_gpu_opt/raw_images/yolo_dataset.tar")  # noqa: F821
dbutils.widgets.text("split", "train")  # noqa: F821
dbutils.widgets.text("epochs", "10")  # noqa: F821
dbutils.widgets.text("batch_size", "64")  # noqa: F821
dbutils.widgets.text("imgsz", "224")  # noqa: F821
dbutils.widgets.text("num_workers", "auto")  # noqa: F821
dbutils.widgets.text("replicate_k", "1")  # noqa: F821
dbutils.widgets.text("variants", "all")  # noqa: F821
dbutils.widgets.text("max_images", "0")  # noqa: F821

W = {k: dbutils.widgets.get(k) for k in [  # noqa: F821
    "catalog", "schema", "experiment_id", "experiment_path", "pipeline_run_id", "manifest_table", "image_root",
    "dataset_tar", "split", "epochs", "batch_size", "imgsz", "num_workers", "replicate_k", "variants", "max_images"]}
print(W)
if not W["manifest_table"].strip():
    dbutils.notebook.exit("skipped: manifest_table is empty")  # noqa: F821
if not W["experiment_id"] and not W["experiment_path"]:
    W["experiment_path"] = f"/Users/{spark.sql('select current_user()').first()[0]}/cv_gpu_opt_interactive"  # noqa: F821

EPOCHS = int(W["epochs"])
assert EPOCHS >= 2, "need >= 2 epochs: epoch 1 is the cold epoch, 2..N are steady state"
BS, IMGSZ, REPLICATE_K = int(W["batch_size"]), int(W["imgsz"]), max(int(W["replicate_k"]), 1)
IMAGE_ROOT, SPLIT = W["image_root"].rstrip("/"), W["split"]

# COMMAND ----------

import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from gpu_opt import mlflow_utils, plotting, uc  # noqa: E402
from gpu_opt import realdata as rd  # noqa: E402
from gpu_opt.nvml_sampler import NvmlSampler  # noqa: E402

exp_id = mlflow_utils.setup_experiment(W["experiment_id"] or None, W["experiment_path"] or None)
SYSMET = mlflow_utils.enable_system_metrics(1.0)  # explicit 1 s system-metrics sampling (MLflow default is 10 s)
CPUS = rd.usable_cpus()
NUM_WORKERS = max(1, min(8, CPUS - 1)) if W["num_workers"] == "auto" else int(W["num_workers"])  # same rule as 02 r1
if mp.get_start_method(allow_none=True) != "fork":  # databricks.air.data.DataLoader requires fork for num_workers > 0
    mp.set_start_method("fork", force=True)
FEATURES = rd.air_data_features()
VARIANTS = rd.select_variants(W["variants"])
print(f"device={torch.cuda.get_device_name(0)} cpus={CPUS} num_workers={NUM_WORKERS} start_method={mp.get_start_method()}")
print("databricks.air.data features:", {k: v or "available" for k, v in FEATURES.items()})
print("variants:", VARIANTS)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Labels live in a UC table, pixels in a UC volume
# MAGIC The manifest table has one row per image (`image_path`, `split`, per-class box counts, license, attribution).
# MAGIC Loading it is one query, and the image-level targets (`n_* > 0`) are a Python dict for the rest of the run.
# MAGIC Keeping labels in a table means they are versioned, governed, joinable and filterable with SQL, and the data
# MAGIC loader never opens a label file per item (that would double the number of small-file reads). The YOLO label
# MAGIC files are still parsed once from the staged copy in `C1` / `C2` to cross-check the table.

# COMMAND ----------

_mdf = spark.table(W["manifest_table"]).where(f"split = '{SPLIT}'").orderBy("image_path").toPandas()  # noqa: F821
if int(W["max_images"]) > 0:
    _mdf = _mdf.head(int(W["max_images"]))
MANIFEST = _mdf.to_dict("records")
TARGETS = rd.manifest_targets(MANIFEST)
COUNTS = rd.manifest_counts(MANIFEST)
VOL_PATHS = rd.image_paths(MANIFEST, IMAGE_ROOT)
N_IMAGES = len(VOL_PATHS)
prevalence = {c: sum(t[i] for t in TARGETS.values()) / max(N_IMAGES, 1) for i, c in enumerate(rd.CLASSES)}
print(f"{N_IMAGES} {SPLIT} images from {W['manifest_table']}; class prevalence "
      + ", ".join(f"{c} {p:.0%}" for c, p in prevalence.items()))
print(f"replicate_k={REPLICATE_K} -> {N_IMAGES * REPLICATE_K} images per epoch"
      + ("  (I/O-only scale-up: the same files are read k times per epoch)" if REPLICATE_K > 1 else ""))
assert N_IMAGES > 0, f"no rows for split={SPLIT!r} in {W['manifest_table']}"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Cold vs warm: read epoch 1 and epochs 2..N separately
# MAGIC * **Epoch 1 (cold)** touches every file for the first time: object-storage reads through the volume (A/A'), filling
# MAGIC   `UCVolumeDataset`'s local cache (B), or local disk after staging (C1/C2, whose copy time is reported separately
# MAGIC   as **staging seconds**).
# MAGIC * **Epochs 2..N (steady state)** are what most of a long training job looks like. This sample set is small
# MAGIC   (1,800 train JPEGs, about 126 MB), so **it fits in the OS page cache**: after epoch 1 even the naive `/Volumes`
# MAGIC   read can be served from memory, and A/A' look better in steady state than they would on a real dataset that is
# MAGIC   many times larger than RAM. Treat epoch 1 as the honest per-epoch cost of reading from the volume at scale.
# MAGIC * **Only the first variant to read a file sees it cold.** Files that an earlier variant already read stay warm for
# MAGIC   later variants in the same session (asking the kernel to drop them from the page cache did not make them cold
# MAGIC   again in our runs, so caching sits below the page cache too). The table's `cold_epoch_state` column says which
# MAGIC   epoch-1 numbers are cold. A reads the images first; C1 reads a different file (the tar). To measure another
# MAGIC   variant's true epoch 1, run it alone in a fresh session (widget `variants`, e.g. `B`).
# MAGIC * `replicate_k > 1` lists every file k times per epoch to lengthen epochs. It scales **I/O only** (repeats are cache
# MAGIC   hits) and is not a substitute for a bigger dataset.
# MAGIC * `UCVolumeDataset` removes the I/O stall but **not the decode cost**: JPEG decode + resize still runs on the CPU
# MAGIC   workers. If steady-state GPU util stays low with B/C, the bottleneck has moved to decode (more workers, smaller
# MAGIC   stored images, or GPU decode such as `torchvision.io.decode_jpeg(device="cuda")` / NVIDIA DALI).

# COMMAND ----------

RESULTS = []
LABEL_CHECK, DATA_BYTES = {}, {}
EXPECTED_PER_EPOCH = N_IMAGES * REPLICATE_K  # every variant must train on exactly this many images per epoch


def tuned_loader(ds):
    """02's r1_dataloader knobs (persistent_workers / prefetch_factor only when NUM_WORKERS > 0)."""
    return DataLoader(ds, **rd.loader_kwargs(NUM_WORKERS, BS, tuned=True))


def _dir_bytes(d):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)


def _check_labels(label_dir):
    parsed, bad = rd.read_label_dir(label_dir)  # local disk, read once
    chk = rd.compare_label_counts(COUNTS, parsed)
    chk["n_bad_lines"] = bad
    return chk


def _staged_dataset(variant, images_dir):
    """Local copies of every manifest image, or IncompleteDataError (the variant errors instead of training on fewer)."""
    paths, missing = rd.local_paths(VOL_PATHS, images_dir)
    rd.require_complete(variant, N_IMAGES, missing, images_dir)
    return rd.PathListDataset(rd.replicate(paths, REPLICATE_K), TARGETS, IMGSZ), missing


def build(variant, scratch):
    """-> (loader, staging dict, non_blocking, params). Staging (C1/C2) is timed here, before epoch 1.

    ``scratch`` (rd.ScratchDirs) owns the staging dirs: each is registered before the copy starts and removed when
    the variant's run ends, also when staging or training fails."""
    if variant in ("A_fuse_naive", "A2_fuse_tuned"):
        ds = rd.PathListDataset(rd.replicate(VOL_PATHS, REPLICATE_K), TARGETS, IMGSZ)
        if variant == "A_fuse_naive":
            naive = DataLoader(ds, **rd.loader_kwargs(0, BS, tuned=False))
            return naive, {"staging_s": 0.0, "n_missing": 0}, False, {"num_workers": 0}
        return tuned_loader(ds), {"staging_s": 0.0, "n_missing": 0}, True, {"num_workers": NUM_WORKERS}
    if variant == "B_ucvolumedataset":
        from databricks.air.data import DataLoader as AirDataLoader
        from databricks.air.data import UCVolumeDataset

        paths_ds = UCVolumeDataset(f"{IMAGE_ROOT}/{SPLIT}/images")  # fresh instance -> its own (empty) local cache
        ds = rd.make_volume_stream_dataset(paths_ds, TARGETS, IMGSZ, REPLICATE_K)
        # explicit num_workers: the default (48) would leave each worker < 1 batch of this dataset.
        # n_missing for B is checked after training (the stream lists the volume dir, not the manifest).
        kw = rd.loader_kwargs(NUM_WORKERS, BS, tuned=True, shuffle=False)
        kw.pop("shuffle")
        kw.pop("persistent_workers", None)  # forced on by the air DataLoader when num_workers > 0
        loader = AirDataLoader(ds, **kw)
        return loader, {"staging_s": 0.0}, True, {"num_workers": NUM_WORKERS}
    if variant == "C1_tar_local":
        st = rd.stage_tar(W["dataset_tar"], scratch.new("c1_tar_"))
        split_dir = os.path.join(st["root"], "yolo", SPLIT)
        LABEL_CHECK[variant] = _check_labels(os.path.join(split_dir, "labels"))
        DATA_BYTES[variant] = _dir_bytes(os.path.join(split_dir, "images"))
        ds, st["n_missing"] = _staged_dataset(variant, os.path.join(split_dir, "images"))
        return tuned_loader(ds), st, True, {"num_workers": NUM_WORKERS}
    if variant == "C2_parallel_copy":
        st = rd.stage_parallel_copy(f"{IMAGE_ROOT}/{SPLIT}", scratch.new("c2_copy_"))
        LABEL_CHECK[variant] = _check_labels(os.path.join(st["root"], "labels"))
        DATA_BYTES[variant] = _dir_bytes(os.path.join(st["root"], "images"))
        ds, st["n_missing"] = _staged_dataset(variant, os.path.join(st["root"], "images"))
        return tuned_loader(ds), st, True, {"num_workers": NUM_WORKERS}
    raise ValueError(variant)


def _shutdown(loader):
    it = getattr(loader, "_iterator", None)
    if it is not None and hasattr(it, "_shutdown_workers"):
        it._shutdown_workers()


def run_variant(variant):
    reason = rd.skip_reason(variant, FEATURES)
    if reason:
        print(f"{variant:20s} SKIPPED: {reason}")
        res = rd.skipped_result(variant, reason)
        with mlflow.start_run(run_name=variant, nested=True,
                              tags=mlflow_utils.standard_tags("06_real_data_loading", W["pipeline_run_id"],
                                                              variant=variant, status="skipped")):
            mlflow.set_tag("gpu_opt.skip_reason", reason[:500])
        return res
    tags = mlflow_utils.standard_tags("06_real_data_loading", W["pipeline_run_id"], variant=variant)
    logged = set()

    def log(d, prefix="", step=None):
        m = mlflow_utils.clean_metrics(d, prefix)
        logged.update(m)
        if m:
            mlflow.log_metrics(m, step=step)

    # ScratchDirs wraps the whole variant run: staging dirs are removed even if staging or training raises.
    with rd.ScratchDirs() as scratch, \
            mlflow.start_run(run_name=variant, nested=True, tags=tags, log_system_metrics=SYSMET) as child:
        mlflow.log_params({"variant": variant, "batch_size": BS, "imgsz": IMGSZ, "epochs": EPOCHS, "n_images": N_IMAGES,
                           "replicate_k": REPLICATE_K, "split": SPLIT, "image_root": IMAGE_ROOT,
                           "images_per_epoch_expected": EXPECTED_PER_EPOCH})
        prior = rd.prior_readers(variant, [r["variant"] for r in RESULTS])
        cold_state = "cold" if not prior else "warm: same files already read by " + ", ".join(prior)
        mlflow.set_tag("gpu_opt.cold_epoch_state", cold_state)
        cpu_mark = {}

        def on_epoch(ep, m):
            log(m, prefix="epoch/", step=ep + 1)
            if ep == 0:  # steady window starts now
                cpu_mark["t0"], cpu_mark["c0"] = time.perf_counter(), rd.cpu_usage_seconds()[0]
            print(f"  {variant} epoch {ep + 1:2d}: {m['epoch_img_s']:7.1f} img/s  ({m['epoch_s']:.1f} s)")

        with NvmlSampler(interval_s=0.5) as sampler:  # sampling stops before the post-run logging below
            loader = None
            try:
                loader, staging, non_blocking, extra = build(variant, scratch)
                mlflow.log_params({k: v for k, v in {**extra, "non_blocking": non_blocking}.items()})
                log({k: v for k, v in staging.items() if k != "root"}, prefix="staging/")
                tr = rd.train_epochs(loader, EPOCHS, non_blocking=non_blocking, imgsz=IMGSZ, warmup_batch=BS,
                                     on_epoch=on_epoch)
                rd.check_images_per_epoch(variant, tr["epoch_images"], EXPECTED_PER_EPOCH)
                c1, src = rd.cpu_usage_seconds()
                cpu_pct = (rd.cpu_util_percent(c1 - cpu_mark["c0"], time.perf_counter() - cpu_mark["t0"], CPUS)
                           if c1 is not None and cpu_mark.get("c0") is not None else float("nan"))
                res = {"variant": variant, "label": rd.VARIANT_LABELS[variant], "status": rd.STATUS_OK, **extra,
                       "cold_epoch_state": cold_state, "images_per_epoch_expected": EXPECTED_PER_EPOCH,
                       "n_missing": staging.get("n_missing", 0),
                       **rd.summarize_epochs(tr["epoch_images"], tr["epoch_seconds"], staging_s=staging["staging_s"]),
                       "gap_frac": tr.get("gap_frac"), "steady_cpu_util_pct": cpu_pct, "cpu_source": src,
                       "unmatched_labels": tr["unmatched_labels"], "device_name": tr["device_name"],
                       "data_wait_frac_host_steady": tr["data_wait_frac_host_steady"], "final_loss": tr["final_loss"],
                       "first_batch_s": tr["epoch_first_batch_s"][0], "epoch_seconds": tr["epoch_seconds"],
                       "epoch_images": tr["epoch_images"], "staging": {k: v for k, v in staging.items() if k != "root"}}
                res.update({f"{p}_frac": tr.get(f"{p}_frac") for p in plotting.STEP_PHASES})
            except Exception as e:  # recorded (incl. incomplete data); the notebook fails at the end so errors aren't silent
                res = rd.errored_result(variant, e)
                mlflow.set_tag("gpu_opt.error", res["status"])
                tr = None
            finally:
                if loader is not None:
                    _shutdown(loader)
                torch.cuda.empty_cache()
        if tr is not None and tr["steady_window"]:
            ss = mlflow_utils.log_steady_state(sampler.samples, [tr["steady_window"]], gap_frac=tr.get("gap_frac"))
            logged.update(ss)
            res["steady_gpu_util_mean"] = ss.get("steady_state/gpu_util_mean")
            res["steady_gpu_util_p05"] = ss.get("steady_state/gpu_util_p05")
        log({k: v for k, v in res.items() if not isinstance(v, (list, dict))})
        mlflow_utils.log_timeseries(sampler.samples, ["gpu_util", "mem_util", "power_w", "pcie_rx_mbs"])
        mlflow_utils.log_dict_artifact(res, "result.json")
        run_id = child.info.run_id
    res["mlflow_run_id"] = run_id
    if variant == "B_ucvolumedataset" and res["status"] == rd.STATUS_OK:
        # databricks.air.data.DataLoader logs its own next() timings to the active run: keep whatever it logged
        allm = mlflow.tracking.MlflowClient().get_run(run_id).data.metrics
        res["air_dataloader_metrics"] = {k: v for k, v in allm.items()
                                         if k not in logged and not k.startswith(("system/", "nvml/"))}
        print("  air DataLoader metrics:", res["air_dataloader_metrics"] or "none found")
    f = {k: (v if isinstance(v, (int, float)) and v == v else float("nan")) for k, v in res.items()}
    print(f"{variant:20s} staging {f.get('staging_s', float('nan')):6.1f} s  cold {f.get('cold_img_s', float('nan')):7.1f}"
          f"  steady {f.get('steady_img_s', float('nan')):7.1f} img/s  gap {f.get('gap_frac', float('nan')):.0%}"
          f"  util {f.get('steady_gpu_util_mean', float('nan')):.0f}%  {res['status']}")
    return res


# COMMAND ----------

parent_tags = mlflow_utils.standard_tags("06_real_data_loading", W["pipeline_run_id"], variant="parent",
                                         torch_matches_pin=TORCH_MATCHES_PIN)
with mlflow.start_run(run_name="06_real_data_loading", tags=parent_tags, log_system_metrics=SYSMET) as parent:
    PARENT_ID = parent.info.run_id
    mlflow.log_params({"manifest_table": W["manifest_table"], "image_root": IMAGE_ROOT, "dataset_tar": W["dataset_tar"],
                       "split": SPLIT, "n_images": N_IMAGES, "epochs": EPOCHS, "batch_size": BS, "imgsz": IMGSZ,
                       "replicate_k": REPLICATE_K, "num_workers": NUM_WORKERS, "cpus": CPUS,
                       **{f"version.{k}": str(v) for k, v in VERSIONS.items()}, "torch_pin": TORCH_PIN})
    for k, v in FEATURES.items():
        mlflow.set_tag(f"gpu_opt.air_data.{k}", "available" if v is None else v[:500])
    for v in VARIANTS:
        RESULTS.append(run_variant(v))
    mlflow_utils.log_dict_artifact({"label_check": LABEL_CHECK, "data_bytes": DATA_BYTES}, "label_check.json")
    ok = [r for r in RESULTS if r["status"] == rd.STATUS_OK]
    if ok:
        best = max(ok, key=lambda r: r["steady_img_s"])
        mlflow.log_metrics({"best_steady_img_s": best["steady_img_s"], "n_variants_ok": len(ok),
                            "n_variants_skipped": sum(r["status"] == rd.STATUS_SKIPPED for r in RESULTS)})
        mlflow.set_tag("gpu_opt.best_variant", best["variant"])
print("label cross-check (manifest vs YOLO label files):", LABEL_CHECK)
print("train image bytes on local disk:", {k: f"{v / 1e6:.1f} MB" for k, v in DATA_BYTES.items()})

# COMMAND ----------

# MAGIC %md
# MAGIC ## Results

# COMMAND ----------

RUN_KEY = W["pipeline_run_id"] if W["pipeline_run_id"] != "interactive" else PARENT_ID
META = {"run_key": RUN_KEY, "pipeline_run_id": W["pipeline_run_id"], "parent_run_id": PARENT_ID, "n_images": N_IMAGES,
        "replicate_k": REPLICATE_K, "batch_size": BS, "imgsz": IMGSZ, "n_epochs": EPOCHS,
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
ROWS = rd.table_rows(RESULTS, META)
cmp = pd.DataFrame(ROWS)
show_cols = ["label", "status", "n_missing", "images_per_epoch", "images_trained", "staging_s", "cold_img_s", "cold_epoch_state", "steady_img_s", "speedup_steady_vs_naive",
             "total_s", "gap_frac", "steady_gpu_util_mean", "steady_cpu_util_pct", "num_workers", "skip_reason"]
display(cmp[show_cols])  # noqa: F821
mlflow.log_table(cmp, artifact_file="data_loading_comparison.json", run_id=PARENT_ID)
TABLE = uc.fq(W["catalog"], W["schema"], "data_loading_benchmark")
n = rd.write_benchmark_table(spark, ROWS, TABLE, RUN_KEY)  # noqa: F821
print(f"wrote {n} rows to {TABLE} (run_key={RUN_KEY}; re-running replaces them)")
air_m = {r["variant"]: r.get("air_dataloader_metrics") for r in RESULTS if r.get("air_dataloader_metrics") is not None}
if air_m:
    print("databricks.air.data.DataLoader timings logged to MLflow:", json.dumps(air_m, indent=1, default=str)[:3000])

# COMMAND ----------

names = [r["label"] + ("" if r["status"] == rd.STATUS_OK else f" ({r['status'].split(':')[0]})") for r in ROWS]
fig = plotting.data_loading_figure(names, cmp["staging_s"].tolist(), cmp["cold_img_s"].tolist(),
                                   cmp["steady_img_s"].tolist(), cmp["steady_gpu_util_mean"].tolist(),
                                   cmp["gap_frac"].tolist())
fig.suptitle(f"ResNet-50 on {N_IMAGES * REPLICATE_K:,} real images/epoch, batch {BS}, {IMGSZ}px, {EPOCHS} epochs")
print("layout check:", plotting.layout_problems(fig) or "no overlaps")
fig.savefig("/tmp/data_loading.png", dpi=120)
mlflow.log_artifact("/tmp/data_loading.png", run_id=PARENT_ID)
plotting.show(fig, display)  # noqa: F821  (display once, then close -> no second inline render)

# COMMAND ----------

errors = [r for r in RESULTS if r["status"].startswith("error")]
skipped = [r for r in RESULTS if r["status"] == rd.STATUS_SKIPPED]
for r in skipped:
    print(f"SKIPPED {r['variant']}: {r['skip_reason']}")
assert not errors, f"variants failed: {[(r['variant'], r['status']) for r in errors]}"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Reading the results
# MAGIC * **A vs A'**: workers and prefetch hide per-file latency by keeping many reads in flight, but every epoch still
# MAGIC   goes back to the volume (on a dataset larger than RAM) and the decode work is unchanged.
# MAGIC * **B (`UCVolumeDataset`)**: epoch 1 pays for filling the local cache, while the GPU trains; epochs 2..N read local
# MAGIC   files. There is no separate staging step, and `databricks.air.data.DataLoader` logs its own `next()` timings to
# MAGIC   the MLflow run. Note the API differences from a map-style dataset: it is an `IterableDataset` that **yields local
# MAGIC   paths valid only until the next item** (decode immediately, as `make_volume_stream_dataset` does), has **no
# MAGIC   shuffle or transform arguments** (shuffle with a buffer in your wrapper, or pre-shuffle the files), and its
# MAGIC   `DataLoader` defaults to 48 workers, `prefetch_factor=4` and persistent workers, and needs the `fork` start
# MAGIC   method. Set `num_workers` to what your CPUs and dataset size support.
# MAGIC * **C1 / C2 (stage locally)**: you pay **staging seconds** before epoch 1, then every epoch reads local disk. One
# MAGIC   large tar is a single sequential read; `parallel_copy_from_uc_volume` keeps hundreds of small-file copies in
# MAGIC   flight. It never deletes files that exist only in the destination, so always copy into a fresh directory.
# MAGIC   Staging pays off after about `staging_s ÷ (direct epoch s − staged epoch s)` epochs.
# MAGIC * **Steady GPU util and gap**: once the input pipeline keeps up, the idle gap goes to ~0 and the remaining limit is
# MAGIC   the model math, which is where notebook 02's ladder (BF16, `channels_last`, bigger batch, compile) takes over. If
# MAGIC   the gap stays high with local files, check `steady_cpu_util_pct`: near 100 % of the workers' CPUs means decode-bound.
# MAGIC   On a small sample set an epoch is only a few dozen steps, so refilling the prefetch queue at each epoch start
# MAGIC   also shows up as gap; `replicate_k` lengthens epochs to separate the two.
# MAGIC
# MAGIC **For your own data**: keep labels and metadata in UC tables and pixels in UC volumes. For large or growing image
# MAGIC sets, pack them into shards of roughly 1–10 GiB, or stream with `UCVolumeDataset`. For small sets of small files,
# MAGIC copy to local disk first with `parallel_copy_from_uc_volume`.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Credits
# MAGIC The images and boxes come from public Roboflow Universe datasets. The table below is generated from the manifest's
# MAGIC `source_dataset`, `license` and `attribution_url` columns.

# COMMAND ----------

credits = spark.sql(f"""SELECT source_dataset, source_version, license, attribution_url, count(*) AS n_images
                        FROM {W['manifest_table']} GROUP BY ALL""").toPandas().to_dict("records")  # noqa: F821
displayHTML(rd.credits_html(credits))  # noqa: F821
print(rd.credits_markdown(credits))

# COMMAND ----------

dbutils.notebook.exit(PARENT_ID)  # noqa: F821
