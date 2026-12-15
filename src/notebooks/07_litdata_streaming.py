# Databricks notebook source
# MAGIC %md
# MAGIC # 07 · Shards or files? LitData streaming vs `UCVolumeDataset` vs a local copy
# MAGIC
# MAGIC Notebook 06 showed that on serverless GPU the input pipeline, not the model, usually decides whether the GPU
# MAGIC waits, and that many small JPEGs on a UC volume are the slow case. This notebook asks the follow-up question:
# MAGIC **when is it worth converting the images into streaming shards, instead of copying the files to local disk or
# MAGIC streaming them one by one with `UCVolumeDataset`?** Same ResNet-50, same images, same decode and labels as 06.
# MAGIC
# MAGIC ### What LitData is
# MAGIC [LitData](https://github.com/Lightning-AI/litdata) (Lightning AI, **Apache-2.0**, version pinned here: 0.2.78) has
# MAGIC two halves:
# MAGIC * **`litdata.optimize(fn, inputs, output_dir, chunk_bytes=..., num_workers=...)`** runs `fn` over every input in
# MAGIC   parallel and packs the returned samples into **chunked binary shards** (`chunk-<worker>-<i>.bin`, default
# MAGIC   `chunk_bytes` 64 MB) plus an `index.json`. Each sample is a pytree (here `{"jpeg": bytes, "key": str,
# MAGIC   "target": float32[3], "idx": int}`); each leaf has a serializer (`bytes`, `numpy`, `str`, `int`, `jpeg`, ...).
# MAGIC   Optional `compression="zstd"` (pointless for JPEG bytes, so not used here).
# MAGIC * **`litdata.StreamingDataset(input_dir, shuffle=True, cache_dir=..., max_cache_size=...)`** and
# MAGIC   **`StreamingDataLoader`** read those shards: chunks are downloaded (object storage, `local:` network drives)
# MAGIC   or memory-mapped in place (local paths), shuffled at chunk level plus a window inside each chunk, sharded
# MAGIC   automatically across `DataLoader` workers and `torch.distributed` ranks, and the loader has a
# MAGIC   `state_dict()` / `load_state_dict()` for **mid-epoch resume**. `CombinedStreamingDataset` mixes several
# MAGIC   shard sets with weights. Supported inputs: local paths, `s3://`, `gs://`, `r2://`, `azure://`, `hf://`, and
# MAGIC   `local:<path>` (a network drive whose chunks LitData copies into its local cache, evicting consumed chunks
# MAGIC   beyond `max_cache_size`; default 75 % of free disk).
# MAGIC
# MAGIC ### How it differs from `UCVolumeDataset`
# MAGIC | | `databricks.air.data.UCVolumeDataset` (Beta) | LitData `StreamingDataset` |
# MAGIC |---|---|---|
# MAGIC | Unit of I/O | **one file per item**, copied to a local cache on first access | **one 64 MB chunk = hundreds of items** |
# MAGIC | Prep step | none, reads your files as they are | `optimize()` once (CPU + a full read + a full write) |
# MAGIC | Shuffle | none built in (pre-shuffle or buffer in a wrapper) | chunk order + in-chunk window, seeded, reproducible |
# MAGIC | Local disk | grows with the files read (cache) | bounded by `max_cache_size` (`local:`), or zero (in place) |
# MAGIC | Resume mid-epoch | no | yes (`StreamingDataLoader.state_dict()`) |
# MAGIC | Multi-GPU / multi-node | files partitioned across ranks and workers | chunks partitioned across ranks and workers |
# MAGIC | Volume access | `/Volumes` path; the SDK handles the copies | a plain `/Volumes` FUSE path or `local:/Volumes/...` |
# MAGIC
# MAGIC ### What the docs say about file sizes
# MAGIC * Databricks: *"consolidate data into fewer, larger files, roughly 1 GiB to 10 GiB per file"* so AI Runtime can
# MAGIC   prefetch, and for many small files *copy them locally first*
# MAGIC   ([Load data on AI Runtime](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/develop-workloads/dataloading)).
# MAGIC   The page does not mention LitData, WebDataset or MDS.
# MAGIC * LitData: optimized shards stream ImageNet-1.2M from S3 at ~5.8k img/s (epoch 1) / 6.7k (epoch 2) vs WebDataset
# MAGIC   3.1k / 3.9k and Mosaic MDS 2.9k / 5.1k, and it warns that FUSE mounts are *"fine for browsing, not for
# MAGIC   training I/O"* (~600 img/s hand-read over FUSE vs ~11k from shards on their platform)
# MAGIC   ([LitData README, Benchmarks / FUSE vs LitData](https://github.com/Lightning-AI/litdata#benchmarks)).
# MAGIC   Those are object-storage numbers on Lightning's hardware; this notebook measures the `/Volumes` case.
# MAGIC
# MAGIC ### Which combinations with `databricks.air.data` make sense
# MAGIC * **Valid: `UCVolumeDataset` (or `parallel_copy_from_uc_volume`) as the read path for `optimize()`.** One parallel
# MAGIC   pass over the raw JPEGs feeds the shard writer. Done here.
# MAGIC * **Valid: shards on a UC volume, read in place through `/Volumes` (L1), staged to local disk with
# MAGIC   `parallel_copy_from_uc_volume` (L2), or through LitData's own `local:` chunk cache (L3).**
# MAGIC * **Redundant: `UCVolumeDataset` over the shard files.** It would cache whole 64 MB chunks per file, which is what
# MAGIC   `local:` (L3) already does with eviction, and you would still need LitData's reader for the chunk format.
# MAGIC * **Not possible: `litdata.optimize(output_dir="/Volumes/...")` relying on in-place writes.** We write shards to
# MAGIC   local disk and upload the finished files (large sequential writes, which volumes handle well).
# MAGIC
# MAGIC Docs: [LitData](https://github.com/Lightning-AI/litdata) · [PyPI](https://pypi.org/project/litdata/) ·
# MAGIC [`databricks.air.data` API](https://api-docs.databricks.com/python/databricks-sdk-air/api/data.html)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup
# MAGIC `requirements-litdata.txt` = notebook 06's dependencies plus `litdata==0.2.78`. LitData requires `torch>=2.4` and
# MAGIC does not pin torch, so the `torch==2.11.0` pin of the other notebooks is kept (checked below). If LitData can't be
# MAGIC installed or imported, every LitData variant is **recorded as skipped with the reason** and the rest still runs.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements-litdata.txt

# COMMAND ----------

dbutils.library.restartPython()  # noqa: F821

# COMMAND ----------

import importlib.metadata as _md
import os
import re
import sys

# no PyPI "newer version" lookups from inside training workers
os.environ.setdefault("LITDATA_DISABLE_VERSION_CHECK", "1")
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..")))

from gpu_opt import streaming as st  # noqa: E402


def _ver(pkg):
    try:
        return _md.version(pkg)
    except _md.PackageNotFoundError:
        return None


_req = open(os.path.join(os.getcwd(), "..", "requirements-gpu.txt")).read()
TORCH_PIN = (re.search(r"^torch==([\w.]+)", _req, re.M) or [None, None])[1]
VERSIONS = {p: _ver(p) for p in ("torch", "torchvision", "litdata", "databricks-sdk-air", "pillow", "mlflow", "numpy")}
TORCH_MATCHES_PIN = bool(VERSIONS["torch"]) and VERSIONS["torch"].split("+")[0] == TORCH_PIN
LITDATA_VERSION, LITDATA_SKIP = st.litdata_status()
MD5 = st.md5_status()
for k, v in VERSIONS.items():
    print(f"{k:20s} {v}")
print(f"gpu_env torch pin    {TORCH_PIN}  ->  " + ("matches" if TORCH_MATCHES_PIN else "DIFFERS (results comparable within 07 only)"))
print(f"litdata import       {'ok ' + str(LITDATA_VERSION) if not LITDATA_SKIP else 'SKIPPED: ' + LITDATA_SKIP}")
print(f"hashlib.md5 (FIPS)   {MD5}")

# COMMAND ----------

# No workspace-specific defaults: the bundle job passes catalog / manifest_table / image_root; run interactively by
# filling the widgets (empty manifest_table / image_root / catalog = skip with a message).
dbutils.widgets.text("catalog", "main")  # noqa: F821
dbutils.widgets.text("schema", "cv_gpu_opt")  # noqa: F821
dbutils.widgets.text("volume", "gpu_opt_artifacts")  # noqa: F821
dbutils.widgets.text("experiment_id", "")  # noqa: F821
dbutils.widgets.text("experiment_path", "")  # noqa: F821
dbutils.widgets.text("pipeline_run_id", "interactive")  # noqa: F821
dbutils.widgets.text("manifest_table", "")  # noqa: F821  e.g. <catalog>.<schema>.<manifest table>
dbutils.widgets.text("image_root", "")  # noqa: F821  e.g. /Volumes/<catalog>/<schema>/<volume>/<dir with split/images>
dbutils.widgets.text("split", "train")  # noqa: F821
dbutils.widgets.text("io_sweep_k", "1,10,50")  # noqa: F821
dbutils.widgets.text("train_k", "1,10")  # noqa: F821
dbutils.widgets.text("epochs", "3")  # noqa: F821
dbutils.widgets.text("batch_size", "64")  # noqa: F821
dbutils.widgets.text("imgsz", "224")  # noqa: F821
dbutils.widgets.text("num_workers", "auto")  # noqa: F821
dbutils.widgets.text("variants", "all")  # noqa: F821
dbutils.widgets.text("chunk_bytes", "64MB")  # noqa: F821
dbutils.widgets.text("l3_max_cache_size", "")  # noqa: F821
dbutils.widgets.text("time_budget_s", "1500")  # noqa: F821
dbutils.widgets.text("keep_shards", "false")  # noqa: F821
dbutils.widgets.text("max_images", "0")  # noqa: F821

W = {k: dbutils.widgets.get(k) for k in [  # noqa: F821
    "catalog", "schema", "volume", "experiment_id", "experiment_path", "pipeline_run_id", "manifest_table", "image_root",
    "split", "io_sweep_k", "train_k", "epochs", "batch_size", "imgsz", "num_workers", "variants", "chunk_bytes",
    "l3_max_cache_size", "time_budget_s", "keep_shards", "max_images"]}
print(W)
_missing = [k for k in ("manifest_table", "image_root", "catalog", "schema", "volume") if not W[k].strip()]
if _missing:
    _msg = (f"skipped: widget(s) {', '.join(_missing)} empty. Set manifest_table (UC table, one row per image), "
            "image_root (/Volumes dir with <split>/images) and catalog / schema / volume (results + shard scratch), "
            "or run the bundle job, which passes them.")
    print(_msg)
    dbutils.notebook.exit(_msg)  # noqa: F821
if not W["experiment_id"] and not W["experiment_path"]:
    W["experiment_path"] = f"/Users/{spark.sql('select current_user()').first()[0]}/cv_gpu_opt_interactive"  # noqa: F821

EPOCHS = int(W["epochs"])
assert EPOCHS >= 2, "need >= 2 epochs: epoch 1 is the cold epoch, 2..N are steady state"
BS, IMGSZ = int(W["batch_size"]), int(W["imgsz"])
IMAGE_ROOT, SPLIT = W["image_root"].rstrip("/"), W["split"]
IO_K, TRAIN_K = st.parse_k_list(W["io_sweep_k"]), st.parse_k_list(W["train_k"])
VARIANTS = st.select_variants(W["variants"])
TIME_BUDGET_S = float(W["time_budget_s"])
L3_MAX_CACHE = W["l3_max_cache_size"].strip() or None
KEEP_SHARDS = W["keep_shards"].strip().lower() == "true"

# COMMAND ----------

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

T_START = time.perf_counter()
exp_id = mlflow_utils.setup_experiment(W["experiment_id"] or None, W["experiment_path"] or None)
SYSMET = mlflow_utils.enable_system_metrics(1.0)  # explicit 1 s system-metrics sampling
CPUS = rd.usable_cpus()
NUM_WORKERS = max(1, min(8, CPUS - 1)) if W["num_workers"] == "auto" else int(W["num_workers"])  # same rule as 02 / 06
if mp.get_start_method(allow_none=True) != "fork":  # databricks.air.data.DataLoader needs fork; LitData works with it
    mp.set_start_method("fork", force=True)
AIR = rd.air_data_features()
COPY_FN = None
if AIR.get("parallel_copy_from_uc_volume") is None:
    from databricks.air.data import parallel_copy_from_uc_volume as COPY_FN  # noqa: N812
LOCAL_ROOT = rd.local_scratch_root()
os.environ.setdefault("LITDATA_CACHE_DIR", os.path.join(LOCAL_ROOT, "litdata_cache"))  # keep LitData caches off $HOME
DISK0, MEM0 = st.disk_stats(LOCAL_ROOT), st.mem_stats()
uc_status = uc.ensure_uc(spark, W["catalog"], W["schema"], W["volume"])  # noqa: F821
RUN_TAG = W["pipeline_run_id"] if W["pipeline_run_id"] != "interactive" else datetime.now().strftime("i%Y%m%d%H%M%S")
VOL_SCRATCH = uc.volume_path(W["catalog"], W["schema"], W["volume"], "litdata_07", RUN_TAG)
print(f"device={torch.cuda.get_device_name(0)} cpus={CPUS} num_workers={NUM_WORKERS} start_method={mp.get_start_method()}")
print(f"local scratch {LOCAL_ROOT}: {st.human_bytes(DISK0['disk_free_bytes'])} free of "
      f"{st.human_bytes(DISK0['disk_total_bytes'])}; RAM {st.human_bytes(MEM0['mem_total_bytes'])} "
      f"({st.human_bytes(MEM0['mem_available_bytes'])} available)")
print("databricks.air.data:", {k: v or "available" for k, v in AIR.items()}, "| UC:", uc_status)
print(f"shard scratch on the volume: {VOL_SCRATCH}  (removed at the end unless keep_shards=true)")
print(f"variants={VARIANTS}  io_sweep_k={IO_K}  train_k={TRAIN_K}  epochs={EPOCHS}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Labels from the UC table, pixels read once
# MAGIC Same manifest as 06 (one row per image, labels loaded once). The raw JPEGs are then read **once** through
# MAGIC `UCVolumeDataset` + `databricks.air.data.DataLoader` (parallel, cached) into memory; that pass is the input of
# MAGIC `optimize()`. Every later read of the raw files in this notebook (B, C2) is therefore **not cold** at the volume
# MAGIC level; the `cold_state` column says so.

# COMMAND ----------

_mdf = spark.table(W["manifest_table"]).where(f"split = '{SPLIT}'").orderBy("image_path").toPandas()  # noqa: F821
if int(W["max_images"]) > 0:
    _mdf = _mdf.head(int(W["max_images"]))
MANIFEST = _mdf.to_dict("records")
TARGETS = rd.manifest_targets(MANIFEST)
VOL_PATHS = rd.image_paths(MANIFEST, IMAGE_ROOT)
N_IMAGES = len(VOL_PATHS)
assert N_IMAGES > 0, f"no rows for split={SPLIT!r} in {W['manifest_table']}"
NAMES = [os.path.basename(p) for p in VOL_PATHS]
KEYS = [rd.image_key(p) for p in VOL_PATHS]
KEY_INDEX = {k: i for i, k in enumerate(KEYS)}
RAW_DIR = f"{IMAGE_ROOT}/{SPLIT}/images"

t0 = time.perf_counter()
PREP_PATH = "UCVolumeDataset"
try:
    if AIR.get("UCVolumeDataset") or AIR.get("DataLoader"):
        raise RuntimeError(AIR.get("UCVolumeDataset") or AIR.get("DataLoader"))
    BLOBS = st.read_raw_ucvolumedataset(RAW_DIR, NUM_WORKERS)
except Exception as e:  # noqa: BLE001 - fall back to a thread pool over the FUSE paths
    print(f"UCVolumeDataset read path unavailable ({type(e).__name__}: {str(e)[:200]}); using a FUSE thread pool")
    PREP_PATH = "fuse_threadpool"
    BLOBS = st.read_raw_threadpool(VOL_PATHS)
PREP_READ_S = time.perf_counter() - t0
missing = [k for k in KEYS if k not in BLOBS]
rd.require_complete("prep_read", N_IMAGES, len(missing), RAW_DIR)
BYTES_PER_IMAGE = sum(len(BLOBS[k]) for k in KEYS) / N_IMAGES
print(f"{N_IMAGES} {SPLIT} images, {st.human_bytes(BYTES_PER_IMAGE * N_IMAGES)} "
      f"({st.human_bytes(BYTES_PER_IMAGE)}/image) read once via {PREP_PATH} in {PREP_READ_S:.1f} s "
      f"({N_IMAGES / PREP_READ_S:.0f} img/s)")
for k in sorted(set(IO_K) | set(TRAIN_K)):
    print(f"  k={k:3d}: {N_IMAGES * k:8,d} images per pass, {st.human_bytes(BYTES_PER_IMAGE * N_IMAGES * k):>9s}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Scale with `k` (replication)
# MAGIC `optimize()` writes **k real copies** of every image into the shards, and C2 copies the raw directory k times
# MAGIC into separate local directories, so bytes on storage and on local disk grow with k. `UCVolumeDataset` (B) can
# MAGIC only re-read its own cache k times (we don't write k copies of the raw files to the volume): **I/O-only
# MAGIC replication** for B. **Build cost** of a shard set = reading the raw files once + `optimize` + upload. The raw
# MAGIC read is the same work a local copy does, so the break-even compares like with like: it uses C2's measured copy
# MAGIC time at the same size for both sides (warm here, since the prep pass already read the files; a cold read adds the
# MAGIC same seconds to both). `optimize` + upload is the extra, one-time conversion cost.
# MAGIC
# MAGIC Two phases per size: **io** = read every item twice (cold, warm) without decoding (pure input-path ceiling,
# MAGIC 8 workers, batch 64), and **train** = ResNet-50 multi-label like 06 (decode on CPU workers, BF16,
# MAGIC `channels_last`), epoch 1 cold and epochs 2..N steady.

# COMMAND ----------

SHARDS = {}  # k -> {"dir": volume dir, optimize_s, upload_s, n_shards, shard_bytes, build_s}
RESULTS = []


def over_budget():
    return time.perf_counter() - T_START > TIME_BUDGET_S


def ensure_shards(k):
    """Build the k-replica shard set once (local optimize -> upload to the volume); reused by io and train phases."""
    if k in SHARDS:
        return SHARDS[k]
    if LITDATA_SKIP:
        raise RuntimeError(LITDATA_SKIP)
    with rd.ScratchDirs(LOCAL_ROOT) as scratch:
        local = scratch.new(f"shards_k{k}_")
        info = st.build_shards(st.ShardSample(KEYS, BLOBS, TARGETS), N_IMAGES * k, local, chunk_bytes=W["chunk_bytes"],
                               num_workers=NUM_WORKERS)
        dst = os.path.join(VOL_SCRATCH, f"k{k}")
        os.makedirs(dst, exist_ok=True)
        info["upload_s"] = st.copy_tree_threaded(local, dst, threads=8)
    info["dir"] = dst
    info["prep_read_s"] = PREP_READ_S * k  # what a cold UCVolumeDataset read of a k-times-larger set would take
    info["build_s"] = info["optimize_s"] + info["upload_s"]  # conversion work on top of reading the raw files
    SHARDS[k] = info
    print(f"  shards k={k}: optimize {info['optimize_s']:.1f} s + upload {info['upload_s']:.1f} s, {info['n_shards']} "
          f"chunks x {info['mean_shard_mb']:.0f} MB = {st.human_bytes(info['shard_bytes'])}")
    return info


def precheck(phase, variant, k):
    if over_budget():
        return f"time budget ({TIME_BUDGET_S:.0f} s) used up before this point"
    if variant in st.LITDATA_VARIANTS and LITDATA_SKIP:
        return LITDATA_SKIP
    reasons = [AIR[n] for n in st.AIR_REQUIRED.get(variant, ()) if AIR.get(n)]
    if reasons:
        return "; ".join(dict.fromkeys(reasons))
    return st.disk_skip_reason(variant, BYTES_PER_IMAGE * N_IMAGES * k, st.disk_stats(LOCAL_ROOT)["disk_free_bytes"])


def cold_state(variant):
    if variant in ("C2_local_copy", "B_ucvolumedataset"):
        return f"warm at the volume: raw files already read once by the {PREP_PATH} prep pass"
    return "first read of freshly uploaded shards (may be cached by the mount after the upload)"


def io_litdata_loader(ds):
    return st.litdata_loader(ds, batch_size=BS, num_workers=NUM_WORKERS, pin_memory=False, collate_fn=st.pairs_collate)


def make_io_loader(variant, k, scratch):
    """-> (loader of (n_bytes, idx) batches, staging_s, dirs counted as local disk, items per storage block)."""
    n = N_IMAGES * k
    if variant == "C2_local_copy":
        dst = scratch.new("c2_")
        staging = st.stage_replicas(RAW_DIR, dst, k, COPY_FN)
        paths, miss = st.replica_paths(dst, k, NAMES)
        rd.require_complete(variant, n, miss, dst)
        kw = {**rd.loader_kwargs(NUM_WORKERS, BS, tuned=True), "pin_memory": False, "collate_fn": st.pairs_collate}
        return DataLoader(st.PathBytesDataset(paths), **kw), staging, [dst], None
    if variant == "B_ucvolumedataset":
        from databricks.air.data import DataLoader as AirDataLoader
        from databricks.air.data import UCVolumeDataset

        ds = st.volume_bytes_stream(UCVolumeDataset(RAW_DIR), KEY_INDEX, k)
        return AirDataLoader(ds, batch_size=BS, num_workers=NUM_WORKERS, collate_fn=st.pairs_collate), 0.0, [], None
    sh = ensure_shards(k)
    block = n / max(sh["n_shards"], 1)
    if variant == "L1_litdata_volume":
        ds = st.litdata_dataset(sh["dir"], st.BytesItem(), shuffle=True, cache_dir=scratch.new("l1_cache_"))
        return io_litdata_loader(ds), 0.0, [], block
    if variant == "L2_litdata_local":
        dst = scratch.new("l2_")
        staging = st.stage_dir(sh["dir"], dst, COPY_FN)
        ds = st.litdata_dataset(dst, st.BytesItem(), shuffle=True, cache_dir=scratch.new("l2_cache_"))
        return io_litdata_loader(ds), staging, [dst], block
    if variant == "L3_litdata_cache":
        cache = scratch.new("l3_cache_")
        ds = st.litdata_dataset("local:" + sh["dir"], st.BytesItem(), shuffle=True, cache_dir=cache,
                                max_cache_size=L3_MAX_CACHE)
        return io_litdata_loader(ds), 0.0, [cache], block
    raise ValueError(variant)


def make_train_loader(variant, k, scratch):
    """-> (loader of (uint8 image, target, matched) batches, staging_s, non_blocking, local disk dirs)."""
    n = N_IMAGES * k
    if variant == "C2_local_copy":
        dst = scratch.new("c2_")
        staging = st.stage_replicas(RAW_DIR, dst, k, COPY_FN)
        paths, miss = st.replica_paths(dst, k, NAMES)
        rd.require_complete(variant, n, miss, dst)
        return DataLoader(rd.PathListDataset(paths, TARGETS, IMGSZ), **rd.loader_kwargs(NUM_WORKERS, BS, tuned=True)), \
            staging, True, [dst]
    if variant == "B_ucvolumedataset":
        from databricks.air.data import DataLoader as AirDataLoader
        from databricks.air.data import UCVolumeDataset

        ds = rd.make_volume_stream_dataset(UCVolumeDataset(RAW_DIR), TARGETS, IMGSZ, k)
        kw = rd.loader_kwargs(NUM_WORKERS, BS, tuned=True, shuffle=False)
        kw.pop("shuffle")
        kw.pop("persistent_workers", None)
        return AirDataLoader(ds, **kw), 0.0, True, []
    sh = ensure_shards(k)
    dec = st.DecodeItem(IMGSZ)
    if variant == "L1_litdata_volume":
        ds = st.litdata_dataset(sh["dir"], dec, shuffle=True, cache_dir=scratch.new("l1_cache_"))
        return st.litdata_loader(ds, batch_size=BS, num_workers=NUM_WORKERS), 0.0, True, []
    if variant == "L2_litdata_local":
        dst = scratch.new("l2_")
        staging = st.stage_dir(sh["dir"], dst, COPY_FN)
        ds = st.litdata_dataset(dst, dec, shuffle=True, cache_dir=scratch.new("l2_cache_"))
        return st.litdata_loader(ds, batch_size=BS, num_workers=NUM_WORKERS), staging, True, [dst]
    if variant == "L3_litdata_cache":
        cache = scratch.new("l3_cache_")
        ds = st.litdata_dataset("local:" + sh["dir"], dec, shuffle=True, cache_dir=cache, max_cache_size=L3_MAX_CACHE)
        return st.litdata_loader(ds, batch_size=BS, num_workers=NUM_WORKERS), 0.0, True, [cache]
    raise ValueError(variant)


def _shutdown(loader):
    it = getattr(loader, "_iterator", None)
    if it is not None and hasattr(it, "_shutdown_workers"):
        it._shutdown_workers()


def _base(phase, variant, k):
    sh = SHARDS.get(k, {}) if variant in st.LITDATA_VARIANTS else {}
    return {"phase": phase, "variant": variant, "label": st.VARIANT_LABELS[variant], "replicate_k": k,
            "n_unique_images": N_IMAGES, "n_images": N_IMAGES * k, "dataset_bytes": BYTES_PER_IMAGE * N_IMAGES * k,
            "num_workers": NUM_WORKERS, "batch_size": BS, "litdata_version": LITDATA_VERSION or "",
            "prep_read_s": sh.get("prep_read_s"), "optimize_s": sh.get("optimize_s"), "upload_s": sh.get("upload_s"),
            "n_shards": sh.get("n_shards"), "shard_bytes": sh.get("shard_bytes"), "mem_total_bytes": MEM0["mem_total_bytes"],
            "cold_state": cold_state(variant)}


def _child(phase, variant, k, **extra):
    tags = mlflow_utils.standard_tags("07_litdata_streaming", W["pipeline_run_id"], variant=variant, phase=phase,
                                      replicate_k=k, **extra)
    return mlflow.start_run(run_name=f"{phase}_k{k}_{variant}", nested=True, tags=tags, log_system_metrics=SYSMET)


def run_io(variant, k):
    reason = precheck("io", variant, k)
    if reason:
        print(f"io    k={k:3d} {variant:18s} SKIPPED: {reason}")
        with _child("io", variant, k, status="skipped"):
            mlflow.set_tag("gpu_opt.skip_reason", reason[:500])
        return {**_base("io", variant, k), **st.skipped("io", variant, k, reason)}
    n = N_IMAGES * k
    with rd.ScratchDirs(LOCAL_ROOT) as scratch, _child("io", variant, k) as child:
        loader = None
        try:
            loader, staging, disk_dirs, block = make_io_loader(variant, k, scratch)
            res = _base("io", variant, k)  # after make_io_loader: includes shard build stats for L*
            cold = st.io_pass(loader)
            used = sum(st.dir_bytes(d) for d in disk_dirs)
            free = st.disk_stats(LOCAL_ROOT)["disk_free_bytes"]
            warm = st.io_pass(loader)
            for p in (cold, warm):
                rd.check_images_per_epoch(variant, [p["n_items"]], n)
            order = cold["order"]
            res.update({"status": st.STATUS_OK, "staging_s": staging, "cold_img_s": cold["img_s"], "cold_mb_s": cold["mb_s"],
                        "warm_img_s": warm["img_s"], "warm_mb_s": warm["mb_s"], "first_batch_s": cold["first_batch_s"],
                        "total_s": staging + cold["seconds"] + warm["seconds"], "local_disk_used_bytes": float(used),
                        "local_disk_free_bytes": free, "shuffle_rank_corr": st.rank_correlation(order),
                        "shuffle_locality": st.neighbour_locality(order, int(block) if block else 0)})
        except Exception as e:  # noqa: BLE001 - recorded; the notebook fails at the end if anything errored
            res = {**_base("io", variant, k), **st.errored("io", variant, k, e)}
            mlflow.set_tag("gpu_opt.error", res["status"][:500])
        finally:
            if loader is not None:
                _shutdown(loader)
        mlflow.log_params({"phase": "io", "variant": variant, "replicate_k": k, "n_images": n})
        mlflow.log_metrics(mlflow_utils.clean_metrics({k_: v for k_, v in res.items() if not isinstance(v, (list, dict))}))
        res["mlflow_run_id"] = child.info.run_id
    f = {k_: (v if isinstance(v, (int, float)) and v == v else float("nan")) for k_, v in res.items()}
    print(f"io    k={k:3d} {variant:18s} staging {f.get('staging_s', float('nan')):6.1f} s  cold "
          f"{f.get('cold_img_s', float('nan')):8.0f} img/s ({f.get('cold_mb_s', float('nan')):6.0f} MB/s)  warm "
          f"{f.get('warm_img_s', float('nan')):8.0f} img/s  disk {st.human_bytes(f.get('local_disk_used_bytes'))}  "
          f"rho {f.get('shuffle_rank_corr', float('nan')):+.2f}  {res['status']}")
    return res


def run_train(variant, k):
    reason = precheck("train", variant, k)
    if reason:
        print(f"train k={k:3d} {variant:18s} SKIPPED: {reason}")
        with _child("train", variant, k, status="skipped"):
            mlflow.set_tag("gpu_opt.skip_reason", reason[:500])
        return {**_base("train", variant, k), **st.skipped("train", variant, k, reason)}
    n = N_IMAGES * k
    with rd.ScratchDirs(LOCAL_ROOT) as scratch, _child("train", variant, k) as child:
        mlflow.log_params({"phase": "train", "variant": variant, "replicate_k": k, "n_images": n, "epochs": EPOCHS,
                           "batch_size": BS, "imgsz": IMGSZ, "num_workers": NUM_WORKERS})
        mark, tr = {}, None

        def on_epoch(ep, m):
            mlflow.log_metrics(mlflow_utils.clean_metrics(m, "epoch/"), step=ep + 1)
            if ep == 0:
                mark["t0"], mark["c0"] = time.perf_counter(), rd.cpu_usage_seconds()[0]
            print(f"  train k={k} {variant} epoch {ep + 1}: {m['epoch_img_s']:7.1f} img/s ({m['epoch_s']:.1f} s)")

        with NvmlSampler(interval_s=0.5) as sampler:
            loader = None
            try:
                loader, staging, non_blocking, disk_dirs = make_train_loader(variant, k, scratch)
                res = _base("train", variant, k)
                tr = rd.train_epochs(loader, EPOCHS, non_blocking=non_blocking, imgsz=IMGSZ, warmup_batch=BS,
                                     on_epoch=on_epoch)
                rd.check_images_per_epoch(variant, tr["epoch_images"], n)
                c1, src = rd.cpu_usage_seconds()
                cpu = (rd.cpu_util_percent(c1 - mark["c0"], time.perf_counter() - mark["t0"], CPUS)
                       if c1 is not None and mark.get("c0") is not None else float("nan"))
                summ = rd.summarize_epochs(tr["epoch_images"], tr["epoch_seconds"], staging_s=staging)
                res.update({"status": st.STATUS_OK, "staging_s": staging, "cold_img_s": summ["cold_img_s"],
                            "steady_img_s": summ["steady_img_s"], "total_s": summ["total_s"], "n_epochs": EPOCHS,
                            "first_batch_s": tr["epoch_first_batch_s"][0], "gap_frac": tr.get("gap_frac"),
                            "steady_cpu_util_pct": cpu, "device_name": tr["device_name"],
                            "local_disk_used_bytes": float(sum(st.dir_bytes(d) for d in disk_dirs)),
                            "local_disk_free_bytes": st.disk_stats(LOCAL_ROOT)["disk_free_bytes"]})
            except Exception as e:  # noqa: BLE001
                res = {**_base("train", variant, k), **st.errored("train", variant, k, e)}
                mlflow.set_tag("gpu_opt.error", res["status"][:500])
                tr = None
            finally:
                if loader is not None:
                    _shutdown(loader)
                torch.cuda.empty_cache()
        if tr is not None and tr["steady_window"]:
            ss = mlflow_utils.log_steady_state(sampler.samples, [tr["steady_window"]], gap_frac=tr.get("gap_frac"))
            res["steady_gpu_util_mean"] = ss.get("steady_state/gpu_util_mean")
            res["steady_gpu_util_p05"] = ss.get("steady_state/gpu_util_p05")
        mlflow.log_metrics(mlflow_utils.clean_metrics({k_: v for k_, v in res.items() if not isinstance(v, (list, dict))}))
        mlflow_utils.log_timeseries(sampler.samples, ["gpu_util", "mem_util", "power_w", "pcie_rx_mbs"])
        res["mlflow_run_id"] = child.info.run_id
    f = {k_: (v if isinstance(v, (int, float)) and v == v else float("nan")) for k_, v in res.items()}
    print(f"train k={k:3d} {variant:18s} staging {f.get('staging_s', float('nan')):6.1f} s  cold "
          f"{f.get('cold_img_s', float('nan')):7.1f}  steady {f.get('steady_img_s', float('nan')):7.1f} img/s  gap "
          f"{f.get('gap_frac', float('nan')):.0%}  util {f.get('steady_gpu_util_mean', float('nan')):.0f}%  {res['status']}")
    return res


# COMMAND ----------

parent_tags = mlflow_utils.standard_tags("07_litdata_streaming", W["pipeline_run_id"], variant="parent",
                                         torch_matches_pin=TORCH_MATCHES_PIN, litdata=LITDATA_VERSION or "missing")
with mlflow.start_run(run_name="07_litdata_streaming", tags=parent_tags, log_system_metrics=SYSMET) as parent:
    PARENT_ID = parent.info.run_id
    mlflow.log_params({"manifest_table": W["manifest_table"], "image_root": IMAGE_ROOT, "split": SPLIT,
                       "n_images": N_IMAGES, "epochs": EPOCHS, "batch_size": BS, "imgsz": IMGSZ,
                       "num_workers": NUM_WORKERS, "cpus": CPUS, "io_sweep_k": W["io_sweep_k"], "train_k": W["train_k"],
                       "chunk_bytes": W["chunk_bytes"], "l3_max_cache_size": L3_MAX_CACHE or "litdata default",
                       "prep_read_path": PREP_PATH, "md5": MD5[:200],
                       **{f"version.{k}": str(v) for k, v in VERSIONS.items()}, "torch_pin": TORCH_PIN})
    mlflow.log_metrics(mlflow_utils.clean_metrics({**DISK0, **MEM0, "prep_read_s": PREP_READ_S,
                                                   "bytes_per_image": BYTES_PER_IMAGE}))
    if LITDATA_SKIP:
        mlflow.set_tag("gpu_opt.litdata_skip_reason", LITDATA_SKIP[:500])
    try:
        for k in IO_K:
            for v in VARIANTS:
                RESULTS.append(run_io(v, k))
        for k in TRAIN_K:
            for v in VARIANTS:
                RESULTS.append(run_train(v, k))
    finally:
        if not KEEP_SHARDS:
            import shutil

            shutil.rmtree(VOL_SCRATCH, ignore_errors=True)
            print(f"removed shard scratch {VOL_SCRATCH}: {'gone' if not os.path.exists(VOL_SCRATCH) else 'STILL THERE'}")
    mlflow.log_dict({str(k): {kk: vv for kk, vv in v.items() if kk != "dir"} for k, v in SHARDS.items()}, "shards.json")
print(f"benchmark wall time {time.perf_counter() - T_START:.0f} s (budget {TIME_BUDGET_S:.0f} s)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Results

# COMMAND ----------

RUN_KEY = W["pipeline_run_id"] if W["pipeline_run_id"] != "interactive" else PARENT_ID
META = {"run_key": RUN_KEY, "pipeline_run_id": W["pipeline_run_id"], "parent_run_id": PARENT_ID,
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
ROWS = st.table_rows(RESULTS, META)
res_df = pd.DataFrame(ROWS)
io_cols = ["label", "replicate_k", "n_images", "dataset_bytes", "status", "cold_state", "optimize_s", "upload_s", "n_shards",
           "staging_s", "first_batch_s", "cold_img_s", "cold_mb_s", "warm_img_s", "local_disk_used_bytes",
           "shuffle_rank_corr", "shuffle_locality", "skip_reason"]
train_cols = ["label", "replicate_k", "n_images", "status", "cold_state", "staging_s", "cold_img_s", "steady_img_s", "total_s",
              "gap_frac", "steady_gpu_util_mean", "steady_cpu_util_pct", "local_disk_used_bytes", "skip_reason"]
display(res_df[res_df.phase == "io"][io_cols])  # noqa: F821
display(res_df[res_df.phase == "train"][train_cols])  # noqa: F821
mlflow.log_table(res_df, artifact_file="litdata_benchmark.json", run_id=PARENT_ID)
TABLE = uc.fq(W["catalog"], W["schema"], "litdata_benchmark")
n_rows = rd.write_benchmark_table(spark, ROWS, TABLE, RUN_KEY, columns=st.TABLE_COLUMNS)  # noqa: F821
print(f"wrote {n_rows} rows to {TABLE} (run_key={RUN_KEY}; re-running replaces them)")

# COMMAND ----------

ok_train = [r for r in ROWS if r["phase"] == "train" and r["status"] == st.STATUS_OK]
GPU_IMG_S = max((r["steady_img_s"] for r in ok_train), default=float("nan"))
io_ok = {(r["variant"], r["replicate_k"]): r for r in ROWS if r["phase"] == "io" and r["status"] == st.STATUS_OK}
c2 = sorted((r["n_images"], r["staging_s"]) for (v, _), r in io_ok.items() if v == "C2_local_copy")
# Like for like: building shards = reading the raw files once (same cost as the C2 copy at that size, measured in
# this run) + optimize + upload. Both sides use the same (here warm) raw read, so the ratio isolates the conversion.
c2_by_n = dict(c2)
builds = sorted((N_IMAGES * k, c2_by_n[N_IMAGES * k] + s["build_s"]) for k, s in SHARDS.items() if N_IMAGES * k in c2_by_n)
l1 = [r for (v, _), r in io_ok.items() if v == "L1_litdata_volume"]
STREAM_IMG_S = max(l1, key=lambda r: r["n_images"])["cold_img_s"] if l1 else float("nan")
l1_train = [r for r in ok_train if r["variant"] == "L1_litdata_volume"]
STREAM_TRAIN_IMG_S = max(l1_train, key=lambda r: r["n_images"])["steady_img_s"] if l1_train else float("nan")
if l1_train:  # compare at the same size
    GPU_AT = [r["steady_img_s"] for r in ok_train if r["n_images"] == max(l1_train, key=lambda r: r["n_images"])["n_images"]]
    GPU_IMG_S = max(GPU_AT) if GPU_AT else GPU_IMG_S
CX = st.crossover([n for n, _ in c2], [s for _, s in c2], [s for _, s in builds], STREAM_IMG_S, GPU_IMG_S,
                  BYTES_PER_IMAGE, DISK0["disk_free_bytes"], epochs=10, optimize_n_images=[n for n, _ in builds],
                  stream_train_img_s=STREAM_TRAIN_IMG_S)
RECO = st.recommendation(CX, MEM0["mem_total_bytes"], BYTES_PER_IMAGE)
print("crossover inputs/outputs:", {k: round(v, 4) if isinstance(v, float) else v for k, v in CX.items()})
print("\n".join("* " + line for line in RECO))
mlflow.log_metrics(mlflow_utils.clean_metrics(CX, "crossover/"), run_id=PARENT_ID)
mlflow.log_text("\n".join(RECO), "recommendation.md", run_id=PARENT_ID)

# COMMAND ----------

labels = {v: st.VARIANT_LABELS[v] for v in st.VARIANTS}
prep = {}
for (v, _k), r in io_ok.items():
    pre = r["staging_s"] if v in ("C2_local_copy", "L2_litdata_local") else 0.0
    if v in st.LITDATA_VARIANTS:
        pre += SHARDS.get(int(r["replicate_k"]), {}).get("build_s", 0.0)
    prep.setdefault(v, {})[r["n_images"]] = pre  # B has no step before epoch 1 (0 s): left out of the log panel
big_k = max((r["replicate_k"] for r in ROWS if r["phase"] == "train"), default=None)
tr_rows = [r for r in ROWS if r["phase"] == "train" and r["replicate_k"] == big_k]
fig = plotting.litdata_figure(st.pivot(ROWS, "io", "cold_img_s"), prep,
                              [r["label"] + ("" if r["status"] == st.STATUS_OK else f" ({r['status'].split(':')[0]})")
                               for r in tr_rows],
                              [r["steady_img_s"] for r in tr_rows], [r["steady_gpu_util_mean"] for r in tr_rows],
                              labels=labels, gpu_img_s=GPU_IMG_S)
fig.suptitle(f"LitData shards vs UCVolumeDataset vs local copy: {N_IMAGES:,} real images x k "
             f"({st.human_bytes(BYTES_PER_IMAGE)}/image); B needs no step before epoch 1"
             + (f"; training panel at k={big_k:.0f}" if big_k else ""))
print("layout check:", plotting.layout_problems(fig) or "no overlaps")
fig.savefig("/tmp/litdata_benchmark.png", dpi=120)
mlflow.log_artifact("/tmp/litdata_benchmark.png", run_id=PARENT_ID)
plotting.show(fig, display)  # noqa: F821  (display once, then close)

# COMMAND ----------

errors = [r for r in ROWS if r["status"].startswith("error")]
for r in ROWS:
    if r["status"] == st.STATUS_SKIPPED:
        print(f"SKIPPED {r['phase']} k={r['replicate_k']:.0f} {r['variant']}: {r['skip_reason']}")
assert not errors, f"variants failed: {[(r['phase'], r['replicate_k'], r['variant'], r['status']) for r in errors]}"

# COMMAND ----------

# MAGIC %md
# MAGIC ## When to use which
# MAGIC The decision lines printed above come from this run's measurements (`crossover/*` metrics on the parent MLflow
# MAGIC run). The table summarises them; the README has the full reference tables.
# MAGIC
# MAGIC **Measured crossover** (reference run on a serverless A10G: 16 vCPU, 66.6 GB RAM, 557 GB free local disk;
# MAGIC 69.9 KB/image): every path trains ResNet-50 at 665–680 img/s with 98 % GPU util at 18k images; shards streamed
# MAGIC from `/Volumes` deliver ~2.3k img/s (3.4× the GPU's need); building shards costs ~1.8× a raw parallel copy (copy
# MAGIC 0.31 s vs `optimize` + upload 0.24 s extra per 1,000 images), so shards pay off from the **2nd training** that
# MAGIC reuses them; a local copy holds up to ~474 GB (~6.8 M such images) and costs ~2 % of a 10-epoch job.
# MAGIC **Use LitData when the data exceeds local disk, the shards are reused, or the job is multi-node / needs resume;
# MAGIC otherwise copy to local disk.**
# MAGIC
# MAGIC | Situation | Use | Why |
# MAGIC |---|---|---|
# MAGIC | Dataset fits on local disk (`df` above; ~85 % of free space) and is trained once or a few times | **Copy to local disk** (`parallel_copy_from_uc_volume`, or one tar) | Cheapest prep: a parallel copy is faster than building shards, and after it every epoch reads local disk |
# MAGIC | Dataset fits in **RAM / page cache** | Anything with workers (copy, `UCVolumeDataset`) | Epochs 2..N come from memory; only epoch 1 differs |
# MAGIC | You want to start training without a copy step and the files are reasonably large | **`UCVolumeDataset`** + `databricks.air.data.DataLoader` | Streams and caches per file while the GPU trains; no format conversion |
# MAGIC | Dataset **larger than local disk** | **LitData shards**, streamed from `/Volumes` (L1) or via the `local:` chunk cache (L3) | A local copy is impossible; per-file caching would fill the disk; shards stream with bounded disk |
# MAGIC | Same shards reused across **many trainings / hyper-parameter sweeps** | **LitData shards** | `optimize()` is paid once; every later job skips the copy (break-even = `crossover/reuse_break_even` jobs) |
# MAGIC | **Multi-GPU / multi-node** (`databricks air run`, `@distributed`) | **LitData shards** | Each rank streams only its chunks; a local copy would copy the full set to every node |
# MAGIC | Need **reproducible global shuffle** or **mid-epoch resume** | **LitData shards** | Seeded chunk + window shuffle, `StreamingDataLoader.state_dict()` |
# MAGIC | Many tiny files and a one-off job | **Copy to local disk** | Shard building reads every file anyway; nothing is saved by converting first |
# MAGIC
# MAGIC **Caveats.** Measured on one serverless A10 (single GPU, one container): the multi-node argument comes from how
# MAGIC both libraries shard (documented), not from a measurement here. `k` replicates real bytes for C2 and the shards,
# MAGIC but B re-reads its cache (I/O-only). The io phase reads bytes without decoding, so it shows the input path's
# MAGIC ceiling; with decode, all paths are capped by CPU decode at the same rate (see the train phase). LitData mmaps
# MAGIC local-path chunks in place, so L1 relies on the `/Volumes` mount for read-ahead; L3 copies chunks to local disk
# MAGIC and evicts them beyond `max_cache_size`.
# MAGIC
# MAGIC **License / supply chain.** LitData is Apache-2.0. It pulls `boto3`, `obstore`, `tifffile` and
# MAGIC `lightning-utilities`; it phones PyPI for a newer-version check unless `LITDATA_DISABLE_VERSION_CHECK=1` (set
# MAGIC above; off by default in recent versions). It hashes cache paths with `hashlib.md5()` without
# MAGIC `usedforsecurity=False`, which fails on a FIPS-enforcing OpenSSL; the `hashlib.md5 (FIPS)` line in the setup cell
# MAGIC shows whether that applies to your environment. Pickle deserialization is off by default (`allow_pickle=False`);
# MAGIC the samples here use only `bytes`, `str`, `int` and `numpy` serializers.

# COMMAND ----------

dbutils.notebook.exit(PARENT_ID)  # noqa: F821
