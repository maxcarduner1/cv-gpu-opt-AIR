"""LitData shard streaming vs ``UCVolumeDataset`` vs local copy (used by notebook 07).

Same images, labels and decode as notebook 06 (:mod:`gpu_opt.realdata`); this module adds the LitData path:

1. **Read once** the raw JPEGs from the UC volume (through ``databricks.air.data.UCVolumeDataset`` when available,
   else a thread pool over the ``/Volumes`` FUSE paths) into memory.
2. **Optimize**: ``litdata.optimize()`` packs ``{"jpeg": bytes, "key": str, "target": float32[3], "idx": int}``
   samples into chunked binary shards on local disk, which are then uploaded to a UC volume directory (large
   sequential writes; ``index.json`` + ``chunk-*.bin``).
3. **Stream** the shards with ``litdata.StreamingDataset`` / ``StreamingDataLoader`` in three ways.

==========================  ========================================================================================
``C2_local_copy``           baseline: ``parallel_copy_from_uc_volume`` of the raw JPEG dir to local disk (k copies)
``B_ucvolumedataset``       ``UCVolumeDataset`` over the raw JPEG dir (per-file local cache; k passes = cache hits)
``L1_litdata_volume``       ``StreamingDataset("/Volumes/.../shards")``: chunks read in place through the FUSE mount
``L2_litdata_local``        shards staged to local disk first (parallel copy), then ``StreamingDataset(local_dir)``
``L3_litdata_cache``        ``StreamingDataset("local:/Volumes/...")``: LitData copies chunks into its own local cache
                            (bounded by ``max_cache_size``, consumed chunks evicted) while training
==========================  ========================================================================================

Replication (``k``): LitData shards hold **k real copies** of every image (bytes on storage scale with k), and
C2 copies the raw directory k times into separate local dirs. B cannot replicate on the volume without writing new
files there, so it re-reads its cache k times (I/O-only replication, labelled as such).

Pure helpers (size parsing, disk-fit checks, order correlation, crossover math, table rows) have no torch / litdata
dependency and are unit tested; everything else imports lazily.
"""

from __future__ import annotations

import io
import math
import os
import re
import shutil
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

VARIANTS = ("C2_local_copy", "B_ucvolumedataset", "L1_litdata_volume", "L2_litdata_local", "L3_litdata_cache")
VARIANT_LABELS = {
    "C2_local_copy": "C2 parallel copy → local",
    "B_ucvolumedataset": "B UCVolumeDataset",
    "L1_litdata_volume": "L1 LitData shards on /Volumes",
    "L2_litdata_local": "L2 LitData shards → local",
    "L3_litdata_cache": "L3 LitData local: cache",
}
LITDATA_VARIANTS = ("L1_litdata_volume", "L2_litdata_local", "L3_litdata_cache")
# variants that need databricks.air.data symbols (others fall back or don't use it)
AIR_REQUIRED = {"C2_local_copy": ("parallel_copy_from_uc_volume",), "B_ucvolumedataset": ("UCVolumeDataset", "DataLoader")}
# local-disk footprint of a variant relative to the dataset size (L3 is bounded by max_cache_size instead)
DISK_FACTOR = {"C2_local_copy": 1.0, "B_ucvolumedataset": 0.0, "L1_litdata_volume": 0.0, "L2_litdata_local": 1.0,
               "L3_litdata_cache": 0.0}
STATUS_OK, STATUS_SKIPPED = "ok", "skipped"
_UNITS = {"": 1, "B": 1, "K": 10**3, "KB": 10**3, "M": 10**6, "MB": 10**6, "G": 10**9, "GB": 10**9, "T": 10**12,
          "TB": 10**12, "KIB": 2**10, "MIB": 2**20, "GIB": 2**30, "TIB": 2**40}


# ---------------------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------------------
def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def parse_k_list(spec: str) -> list[int]:
    """Widget ``"1,10,50"`` -> sorted unique positive replication factors (``""`` -> ``[]``)."""
    out = set()
    for tok in (spec or "").replace(";", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        k = int(tok)
        if k < 1:
            raise ValueError(f"replication factor must be >= 1, got {k}")
        out.add(k)
    return sorted(out)


def parse_bytes(spec: str | int | float) -> int:
    """``"64MB"`` / ``"1.5GiB"`` / ``1024`` -> bytes (decimal units for KB/MB/GB, binary for KiB/MiB/GiB)."""
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        return int(spec)
    m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([A-Za-z]*)\s*", str(spec))
    if not m or m.group(2).upper() not in _UNITS:
        raise ValueError(f"can't parse a byte size from {spec!r}")
    return int(float(m.group(1)) * _UNITS[m.group(2).upper()])


def human_bytes(n: float | None) -> str:
    if not _finite(n):
        return "n/a"
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} TB"


def select_variants(spec: str) -> list[str]:
    """``all`` or a comma list of names / prefixes (``C2,L1``)."""
    s = (spec or "all").strip()
    if s.lower() == "all":
        return list(VARIANTS)
    want = [w.strip() for w in s.split(",") if w.strip()]
    unknown = [w for w in want if not any(v == w or v.split("_")[0] == w for v in VARIANTS)]
    if unknown:
        raise ValueError(f"unknown variants {unknown}; choose from {list(VARIANTS)}")
    return [v for v in VARIANTS if any(v == w or v.split("_")[0] == w for w in want)]


def disk_skip_reason(variant: str, dataset_bytes: float, free_bytes: float | None, headroom: float = 0.85) -> str | None:
    """Why ``variant`` can't stage ``dataset_bytes`` on local disk (needs ``DISK_FACTOR`` x size <= headroom x free)."""
    need = DISK_FACTOR.get(variant, 0.0) * float(dataset_bytes)
    if need <= 0 or not _finite(free_bytes):
        return None
    if need > headroom * float(free_bytes):
        return (f"needs {human_bytes(need)} on local disk, only {human_bytes(free_bytes)} free "
                f"(limit {headroom:.0%} of free): the dataset does not fit, copy-to-local is not an option")
    return None


def rank_correlation(order: Sequence[int]) -> float:
    """Spearman rho between yield position and storage index (``order[i]`` = storage index of the i-th item).

    1.0 = read back in storage order (no shuffle), ~0 = well shuffled, -1 = reversed. Ties are not expected (every
    item is yielded once); NaN for < 3 items.
    """
    n = len(order)
    if n < 3:
        return float("nan")
    ranks = {v: r for r, v in enumerate(sorted(order))}
    d2 = sum((i - ranks[v]) ** 2 for i, v in enumerate(order))
    return 1.0 - 6.0 * d2 / (n * (n * n - 1))


def neighbour_locality(order: Sequence[int], block: int) -> float:
    """Share of consecutive yields that come from the same storage block of ``block`` items (e.g. one shard).

    A global shuffle over ``B`` blocks gives about ``1 / B``; reading chunk by chunk gives ~1.0.
    """
    if len(order) < 2 or block <= 0:
        return float("nan")
    same = sum(1 for a, b in zip(order, order[1:], strict=False) if a // block == b // block)
    return same / (len(order) - 1)


def io_rates(n_items: int, n_bytes: float, seconds: float) -> dict[str, float]:
    ok = _finite(seconds) and seconds > 0
    return {"img_s": n_items / seconds if ok else float("nan"), "mb_s": n_bytes / 1e6 / seconds if ok else float("nan")}


def linear_fit(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float]:
    """Least-squares ``y = a + b x`` -> ``(a, b)``. One point -> line through the origin. NaN if no finite points."""
    pts = [(float(x), float(y)) for x, y in zip(xs, ys, strict=False) if _finite(x) and _finite(y)]
    if not pts:
        return float("nan"), float("nan")
    if len(pts) == 1 or len({x for x, _ in pts}) == 1:
        x, y = pts[0]
        return 0.0, (y / x if x else float("nan"))
    n = len(pts)
    mx, my = sum(x for x, _ in pts) / n, sum(y for _, y in pts) / n
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    b = sum((x - mx) * (y - my) for x, y in pts) / sxx
    return my - b * mx, b


def crossover(
    n_images: Sequence[float],
    copy_staging_s: Sequence[float],
    optimize_s: Sequence[float],
    stream_img_s: float,
    gpu_img_s: float,
    bytes_per_image: float,
    local_free_bytes: float,
    epochs: int = 10,
    headroom: float = 0.85,
    optimize_n_images: Sequence[float] | None = None,
    stream_train_img_s: float | None = None,
) -> dict[str, float]:
    """Turn the measured sweep into the decision numbers for "local copy vs LitData shards".

    * ``copy_s_per_1k`` / ``optimize_s_per_1k``: fitted seconds per 1,000 images to stage raw files to local disk vs
      to build + upload shards (one-time; fitted over ``optimize_n_images`` when given, else ``n_images``).
    * ``stream_keeps_up``: 1 if streaming shards straight from the volume (cold) delivers >= the GPU's training rate.
    * ``copy_share_of_job``: staging time as a share of an ``epochs``-epoch job at GPU speed (size-independent once the
      fit is linear: both grow with N).
    * ``reuse_break_even``: number of trainings that must reuse one set of shards before ``optimize`` costs less than
      copying raw files before every job (``optimize / copy``).
    * ``disk_limit_images`` / ``disk_limit_bytes``: largest dataset a local copy can hold (``headroom`` x free disk).
    * ``stream_train_ratio``: ResNet-50 steady img/s when training from streamed shards / ``gpu_img_s`` (best path).
    """
    a_c, b_c = linear_fit(n_images, copy_staging_s)
    a_o, b_o = linear_fit(n_images if optimize_n_images is None else optimize_n_images, optimize_s)
    out: dict[str, float] = {
        "copy_s_per_1k": 1000 * b_c if _finite(b_c) else float("nan"),
        "copy_intercept_s": a_c,
        "optimize_s_per_1k": 1000 * b_o if _finite(b_o) else float("nan"),
        "optimize_intercept_s": a_o,
        "stream_img_s": float(stream_img_s) if _finite(stream_img_s) else float("nan"),
        "gpu_img_s": float(gpu_img_s) if _finite(gpu_img_s) else float("nan"),
        "epochs": float(epochs),
    }
    out["stream_keeps_up"] = (float(stream_img_s >= gpu_img_s) if _finite(stream_img_s) and _finite(gpu_img_s)
                              else float("nan"))
    if _finite(b_c) and _finite(gpu_img_s) and gpu_img_s > 0 and b_c > 0:
        train_per_img = epochs / gpu_img_s
        out["copy_share_of_job"] = b_c / (b_c + train_per_img)
    else:
        out["copy_share_of_job"] = float("nan")
    out["stream_train_ratio"] = (float(stream_train_img_s) / float(gpu_img_s)
                                 if _finite(stream_train_img_s) and _finite(gpu_img_s) and gpu_img_s > 0 else float("nan"))
    out["reuse_break_even"] = b_o / b_c if _finite(b_o) and _finite(b_c) and b_c > 0 else float("nan")
    if _finite(bytes_per_image) and bytes_per_image > 0 and _finite(local_free_bytes):
        out["disk_limit_bytes"] = headroom * float(local_free_bytes)
        out["disk_limit_images"] = out["disk_limit_bytes"] / float(bytes_per_image)
    else:
        out["disk_limit_bytes"] = out["disk_limit_images"] = float("nan")
    return out


def recommendation(cx: Mapping[str, float], mem_total_bytes: float | None, bytes_per_image: float) -> list[str]:
    """Plain-language decision lines from :func:`crossover` (used in the notebook and the README)."""
    lines = []
    lim = cx.get("disk_limit_images")
    if _finite(lim):
        lines.append(f"Copy to local disk while the dataset fits: up to ~{lim:,.0f} images "
                     f"(~{human_bytes(cx['disk_limit_bytes'])} at {human_bytes(bytes_per_image)}/image). "
                     "Beyond that, stream shards (L1 / L3): a local copy is impossible.")
    if _finite(mem_total_bytes):
        lines.append(f"Below ~{human_bytes(0.5 * float(mem_total_bytes))} (half of {human_bytes(mem_total_bytes)} RAM) "
                     "epochs 2..N are served from the page cache whichever way you read, so only epoch 1 differs.")
    if _finite(cx.get("reuse_break_even")):
        lines.append(f"Building shards costs ~{cx['reuse_break_even']:.1f}x a raw parallel copy, so for data that fits "
                     f"locally LitData pays off once the same shards serve >= {math.ceil(cx['reuse_break_even'])} "
                     "trainings (or many nodes, which would each copy the full set).")
    if _finite(cx.get("copy_share_of_job")):
        lines.append(f"A local copy idles the GPU for ~{cx['copy_share_of_job']:.0%} of a {cx['epochs']:.0f}-epoch job "
                     "(staging before epoch 1); streaming starts training immediately.")
    if cx.get("stream_keeps_up") == 1.0:
        lines.append(f"Shards streamed straight from /Volumes ({cx['stream_img_s']:,.0f} img/s cold, bytes only) "
                     f"outpace the GPU ({cx['gpu_img_s']:,.0f} img/s), so L1 needs no local staging at all.")
        if _finite(cx.get("stream_train_ratio")) and cx["stream_train_ratio"] < 0.97:
            lines.append(f"With JPEG decode in the loop, training from those shards ran at {cx['stream_train_ratio']:.0%} "
                         "of the fastest path: the shard reader costs some CPU per item, so on one GPU with data that fits "
                         "locally it is not a speed-up.")
    elif cx.get("stream_keeps_up") == 0.0:
        lines.append(f"Shards streamed from /Volumes ({cx['stream_img_s']:,.0f} img/s) are slower than the GPU "
                     f"({cx['gpu_img_s']:,.0f} img/s): add the local chunk cache (L3) or more workers.")
    return lines


# ---------------------------------------------------------------------------------------
# Environment: litdata availability, FIPS-style md5 check, disk + memory
# ---------------------------------------------------------------------------------------
def litdata_status(import_fn: Callable[[str], Any] | None = None) -> tuple[str | None, str | None]:
    """``(version, None)`` if litdata imports, else ``(None, reason)``."""
    import importlib

    try:
        mod = (import_fn or importlib.import_module)("litdata")
    except Exception as e:  # noqa: BLE001 - ImportError or a broken install
        return None, f"litdata not importable ({type(e).__name__}: {str(e)[:200]})"
    for name in ("optimize", "StreamingDataset", "StreamingDataLoader"):
        if not hasattr(mod, name):
            return getattr(mod, "__version__", "?"), f"litdata.{name} not found"
    return getattr(mod, "__version__", "?"), None


def md5_status() -> str:
    """litdata hashes cache paths with ``hashlib.md5()`` (no ``usedforsecurity=False``), which a FIPS-enforcing
    OpenSSL rejects. Returns ``"ok"`` or the error."""
    import hashlib

    try:
        hashlib.md5(b"litdata")  # noqa: S324 - mirrors what litdata calls
        return "ok"
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {str(e)[:200]}"


def disk_stats(path: str) -> dict[str, float]:
    try:
        du = shutil.disk_usage(path)
        return {"disk_total_bytes": float(du.total), "disk_free_bytes": float(du.free)}
    except Exception:  # noqa: BLE001
        return {"disk_total_bytes": float("nan"), "disk_free_bytes": float("nan")}


def parse_meminfo(text: str) -> dict[str, float]:
    """``/proc/meminfo`` text -> ``{"mem_total_bytes", "mem_available_bytes"}`` (NaN if absent)."""
    vals = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in ("MemTotal:", "MemAvailable:"):
            vals[parts[0][:-1]] = float(parts[1]) * 1024
    return {"mem_total_bytes": vals.get("MemTotal", float("nan")),
            "mem_available_bytes": vals.get("MemAvailable", float("nan"))}


def mem_stats() -> dict[str, float]:
    try:
        with open("/proc/meminfo") as f:
            return parse_meminfo(f.read())
    except Exception:  # noqa: BLE001
        return {"mem_total_bytes": float("nan"), "mem_available_bytes": float("nan")}


def dir_bytes(d: str) -> int:
    total = 0
    for r, _, fs in os.walk(d):
        for f in fs:
            try:
                total += os.path.getsize(os.path.join(r, f))
            except OSError:
                pass
    return total


def dir_files(d: str) -> int:
    return sum(len(fs) for _, _, fs in os.walk(d))


# ---------------------------------------------------------------------------------------
# Read raw JPEGs once (UCVolumeDataset path, thread-pool FUSE fallback)
# ---------------------------------------------------------------------------------------
def _read_bytes(p: str) -> bytes:
    with open(p, "rb") as f:
        return f.read()


def read_raw_threadpool(paths: Sequence[str], threads: int = 32) -> dict[str, bytes]:
    from .realdata import image_key

    with ThreadPoolExecutor(max_workers=threads) as ex:
        return {image_key(p): b for p, b in zip(paths, ex.map(_read_bytes, paths), strict=True)}


def read_raw_ucvolumedataset(image_dir: str, num_workers: int, batch_size: int = 32) -> dict[str, bytes]:
    """One parallel pass of ``UCVolumeDataset`` over ``image_dir``: ``{file stem: jpeg bytes}``.

    Each yielded local path is read immediately (it is only valid until the next item)."""
    from databricks.air.data import DataLoader as AirDataLoader
    from databricks.air.data import UCVolumeDataset
    from torch.utils.data import IterableDataset

    from .realdata import image_key

    class _Bytes(IterableDataset):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def __iter__(self):
            for p in self.inner:
                yield image_key(str(p)), _read_bytes(str(p))

    loader = AirDataLoader(_Bytes(UCVolumeDataset(image_dir)), batch_size=batch_size, num_workers=num_workers,
                           collate_fn=_list_collate)
    out: dict[str, bytes] = {}
    for batch in loader:
        out.update(batch)
    return out


def _list_collate(batch):
    return batch


# ---------------------------------------------------------------------------------------
# Optimize: samples -> shards (local) -> UC volume
# ---------------------------------------------------------------------------------------
class ShardSample:
    """``optimize()`` fn: global index -> sample dict. Index ``i`` is replica ``i // n`` of image ``keys[i % n]``.

    Stores the original JPEG bytes (no re-encode, no zstd: JPEG is already compressed), the file stem, the multi-label
    target as ``float32[3]`` and the global index (to measure read order / shuffle quality)."""

    def __init__(self, keys: Sequence[str], blobs: Mapping[str, bytes], targets: Mapping[str, Sequence[float]]):
        self.keys = list(keys)
        self.blobs = dict(blobs)
        self.targets = {k: list(v) for k, v in targets.items()}

    def __call__(self, i: int) -> dict[str, Any]:
        import numpy as np

        from .realdata import CLASSES

        key = self.keys[i % len(self.keys)]
        t = self.targets.get(key) or [0.0] * len(CLASSES)
        return {"jpeg": self.blobs[key], "key": key, "target": np.asarray(t, dtype=np.float32), "idx": int(i)}


def build_shards(sample_fn: ShardSample, n_items: int, out_dir: str, *, chunk_bytes: str, num_workers: int) -> dict:
    """``litdata.optimize`` into a fresh local ``out_dir`` -> timings and shard stats."""
    import litdata as ld

    t0 = time.perf_counter()
    ld.optimize(fn=sample_fn, inputs=list(range(n_items)), output_dir=out_dir, chunk_bytes=chunk_bytes,
                num_workers=max(1, num_workers), mode="overwrite", start_method="fork", reorder_files=False,
                verbose=False)
    dt = time.perf_counter() - t0
    chunks = [f for f in os.listdir(out_dir) if f.endswith(".bin")]
    return {"optimize_s": dt, "n_shards": len(chunks), "shard_bytes": float(dir_bytes(out_dir)),
            "mean_shard_mb": (dir_bytes(out_dir) / 1e6 / len(chunks)) if chunks else float("nan")}


def copy_tree_threaded(src: str, dst: str, threads: int = 16) -> float:
    """Copy every file of ``src`` into ``dst`` (flat or nested) with a thread pool -> seconds. Large files only."""
    t0 = time.perf_counter()
    jobs = []
    for r, _, fs in os.walk(src):
        rel = os.path.relpath(r, src)
        os.makedirs(os.path.join(dst, rel), exist_ok=True)
        jobs += [(os.path.join(r, f), os.path.join(dst, rel, f)) for f in fs]
    with ThreadPoolExecutor(max_workers=threads) as ex:
        list(ex.map(lambda sd: shutil.copyfile(*sd), jobs))
    return time.perf_counter() - t0


def stage_dir(src: str, dst: str, copy_fn: Callable[..., Any] | None) -> float:
    """``parallel_copy_from_uc_volume(src, dst)`` when available, else a threaded copy -> seconds."""
    t0 = time.perf_counter()
    if copy_fn is not None:
        copy_fn(src, dst)
    else:
        copy_tree_threaded(src, dst)
    return time.perf_counter() - t0


def stage_replicas(src: str, dst_root: str, k: int, copy_fn: Callable[..., Any] | None) -> float:
    """Copy ``src`` k times into ``dst_root/r0 .. r{k-1}`` (real bytes and files on local disk) -> seconds."""
    t0 = time.perf_counter()
    for r in range(k):
        stage_dir(src, os.path.join(dst_root, f"r{r}"), copy_fn)
    return time.perf_counter() - t0


def replica_paths(dst_root: str, k: int, stems_to_names: Sequence[str]) -> tuple[list[str], int]:
    """Local paths of the k staged copies of each image name -> ``(paths, n_missing)``."""
    out, missing = [], 0
    for r in range(k):
        for name in stems_to_names:
            p = os.path.join(dst_root, f"r{r}", name)
            if os.path.exists(p):
                out.append(p)
            else:
                missing += 1
    return out, missing


# ---------------------------------------------------------------------------------------
# Streaming datasets / loaders
# ---------------------------------------------------------------------------------------
class DecodeItem:
    """LitData ``transform``: shard sample -> ``(uint8 CHW image, float target, True)`` like notebook 06's datasets."""

    def __init__(self, imgsz: int):
        self.imgsz = imgsz

    def __call__(self, item: Mapping[str, Any]):
        import torch

        from .realdata import decode

        return decode(io.BytesIO(item["jpeg"]), self.imgsz), torch.as_tensor(item["target"]).float(), True


class BytesItem:
    """LitData ``transform`` for the I/O sweep: shard sample -> ``(n_bytes, idx)`` (no decode)."""

    def __call__(self, item: Mapping[str, Any]):
        return len(item["jpeg"]), int(item["idx"])


def litdata_dataset(input_dir: str, transform, *, shuffle: bool, cache_dir: str | None = None,
                    max_cache_size: str | None = None, seed: int = 42):
    import litdata as ld

    kw: dict[str, Any] = {"shuffle": shuffle, "seed": seed, "transform": transform}
    if cache_dir:
        kw["cache_dir"] = cache_dir
    if max_cache_size:
        kw["max_cache_size"] = max_cache_size
    return ld.StreamingDataset(input_dir, **kw)


def litdata_loader(ds, *, batch_size: int, num_workers: int, pin_memory: bool = True, prefetch_factor: int = 4,
                   persistent_workers: bool = True, collate_fn: Callable | None = None):
    """``StreamingDataLoader`` with 02's tuned knobs (pinned memory, prefetch 4, persistent workers between epochs)."""
    import litdata as ld

    kw: dict[str, Any] = {"batch_size": batch_size, "num_workers": num_workers, "pin_memory": pin_memory}
    if num_workers > 0:
        kw["prefetch_factor"] = prefetch_factor
        kw["persistent_workers"] = persistent_workers
    if collate_fn is not None:
        kw["collate_fn"] = collate_fn
    return ld.StreamingDataLoader(ds, **kw)


def pairs_collate(batch):
    """I/O-sweep collate: ``[(n_bytes, idx), ...]`` -> ``([n_bytes...], [idx...])`` as plain lists.

    No tensors cross the worker queue, so the sweep doesn't depend on torch's fd-based tensor sharing (which failed
    with ``OSError: bad message length`` after ~1,400 tiny-tensor batches per pass in our k=50 run)."""
    return [b[0] for b in batch], [b[1] for b in batch]


class PathBytesDataset:
    """Map-style ``(n_bytes, idx)`` over local / FUSE paths for the I/O sweep (no decode)."""

    def __init__(self, paths: Sequence[str]):
        self.paths = list(paths)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        return len(_read_bytes(self.paths[i])), i


def volume_bytes_stream(path_dataset, key_index: Mapping[str, int], k: int):
    """``UCVolumeDataset`` -> ``(n_bytes, storage index)`` for k passes (I/O-only replication)."""
    from torch.utils.data import IterableDataset

    from .realdata import image_key

    n = len(key_index)

    class _S(IterableDataset):
        def __iter__(self):
            for r in range(k):
                for p in path_dataset:
                    yield len(_read_bytes(str(p))), r * n + key_index.get(image_key(str(p)), -1)

    return _S()


def io_pass(loader) -> dict[str, Any]:
    """Iterate a loader of ``(n_bytes, idx)`` batches once -> items, bytes, seconds, first-batch latency, order."""
    t0 = time.perf_counter()
    first = None
    n, nbytes, order = 0, 0.0, []
    for nb, idx in loader:
        if first is None:
            first = time.perf_counter() - t0
        nb_list = nb.tolist() if hasattr(nb, "tolist") else list(nb)
        idx_list = idx.tolist() if hasattr(idx, "tolist") else list(idx)
        n += len(nb_list)
        nbytes += float(sum(nb_list))
        order += [int(i) for i in idx_list]
    dt = time.perf_counter() - t0
    return {"n_items": n, "n_bytes": nbytes, "seconds": dt, "first_batch_s": first if first is not None else float("nan"),
            "order": order, **io_rates(n, nbytes, dt)}


# ---------------------------------------------------------------------------------------
# Results table (pure) + Delta write
# ---------------------------------------------------------------------------------------
TABLE_COLUMNS: dict[str, str] = {
    "run_key": "string",
    "pipeline_run_id": "string",
    "parent_run_id": "string",
    "mlflow_run_id": "string",
    "phase": "string",  # io (bytes-only read sweep) | train (ResNet-50)
    "variant": "string",
    "label": "string",
    "status": "string",
    "skip_reason": "string",
    "device_name": "string",
    "litdata_version": "string",
    "replicate_k": "double",
    "n_unique_images": "double",
    "n_images": "double",  # images per epoch / pass
    "dataset_bytes": "double",
    "num_workers": "double",
    "batch_size": "double",
    "n_epochs": "double",
    "prep_read_s": "double",
    "optimize_s": "double",
    "upload_s": "double",
    "n_shards": "double",
    "shard_bytes": "double",
    "staging_s": "double",
    "cold_img_s": "double",
    "cold_mb_s": "double",
    "warm_img_s": "double",
    "warm_mb_s": "double",
    "first_batch_s": "double",
    "steady_img_s": "double",
    "total_s": "double",
    "gap_frac": "double",
    "steady_gpu_util_mean": "double",
    "steady_gpu_util_p05": "double",
    "steady_cpu_util_pct": "double",
    "local_disk_used_bytes": "double",
    "local_disk_free_bytes": "double",
    "mem_total_bytes": "double",
    "shuffle_rank_corr": "double",
    "shuffle_locality": "double",
    "cold_state": "string",  # whether epoch 1 / pass 1 really read cold storage (raw files are warm after prep)
    "recorded_at": "string",
}


def table_rows(results: Sequence[Mapping[str, Any]], meta: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One typed row per result (doubles NaN when missing, strings "")."""
    rows = []
    for r in results:
        merged = {**meta, **r}
        row: dict[str, Any] = {}
        for col, typ in TABLE_COLUMNS.items():
            v = merged.get(col)
            if typ == "double":
                row[col] = float(v) if _finite(v) else float("nan")
            else:
                row[col] = "" if v is None else str(v)
        rows.append(row)
    return rows


def skipped(phase: str, variant: str, k: int, reason: str) -> dict[str, Any]:
    return {"phase": phase, "variant": variant, "label": VARIANT_LABELS.get(variant, variant), "replicate_k": k,
            "status": STATUS_SKIPPED, "skip_reason": reason}


def errored(phase: str, variant: str, k: int, exc: BaseException) -> dict[str, Any]:
    return {"phase": phase, "variant": variant, "label": VARIANT_LABELS.get(variant, variant), "replicate_k": k,
            "status": f"error: {type(exc).__name__}: {str(exc)[:300]}"}


def pivot(rows: Iterable[Mapping[str, Any]], phase: str, metric: str) -> dict[str, dict[float, float]]:
    """``{variant: {n_images: metric}}`` for ok rows of one phase (chart input)."""
    out: dict[str, dict[float, float]] = {}
    for r in rows:
        if r.get("phase") == phase and r.get("status") == STATUS_OK and _finite(r.get(metric)) and _finite(r.get("n_images")):
            out.setdefault(str(r["variant"]), {})[float(r["n_images"])] = float(r[metric])
    return out
