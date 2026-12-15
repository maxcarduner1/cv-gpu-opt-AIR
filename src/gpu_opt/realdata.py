"""Real-image data loading on serverless GPU: one workload, five input pipelines (used by notebook 06).

Data: a small YOLO-format image set on a UC volume (``<image_root>/{train,val,test}/{images,labels}``), a single-file
copy of it (``dataset_tar``), and a manifest table with one row per image (``image_path, split, n_ball, n_bat, n_glove``
plus license / attribution columns). Labels come from the manifest (a UC table) and are read **once** at startup.
Per-item reads only ever touch pixels, never label files through the FUSE mount.

Variants (same model, same decode, same batch; only the input pipeline changes):

==========================  ========================================================================================
``A_fuse_naive``            map-style dataset reading ``/Volumes/...`` JPEGs directly, ``num_workers=0`` (naive)
``A2_fuse_tuned``           same, with the tuned DataLoader knobs from notebook 02's ``r1_dataloader`` rung
``B_ucvolumedataset``       ``databricks.air.data.UCVolumeDataset`` + decode wrapper + ``databricks.air.data.DataLoader``
``C1_tar_local``            copy one tar from the volume to local disk, extract, read locally (tuned knobs)
``C2_parallel_copy``        ``databricks.air.data.parallel_copy_from_uc_volume`` to a fresh local dir (tuned knobs)
==========================  ========================================================================================

The pure helpers (label parsing, letterbox math, manifest -> multi-label targets, throughput / staging summaries,
skip handling, Delta rows, credits) have no torch dependency and are unit tested. torch / PIL / databricks.air are
imported lazily inside the functions that need them.
"""

from __future__ import annotations

import math
import os
import shutil
import tarfile
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

CLASSES = ("ball", "bat", "glove")  # YOLO class ids 0, 1, 2
COUNT_COLS = tuple(f"n_{c}" for c in CLASSES)
LETTERBOX_FILL = 114  # gray padding, the usual YOLO letterbox value

VARIANTS = ("A_fuse_naive", "A2_fuse_tuned", "B_ucvolumedataset", "C1_tar_local", "C2_parallel_copy")
VARIANT_LABELS = {
    "A_fuse_naive": "A  FUSE direct (naive)",
    "A2_fuse_tuned": "A' FUSE + tuned knobs",
    "B_ucvolumedataset": "B  UCVolumeDataset",
    "C1_tar_local": "C1 tar -> local disk",
    "C2_parallel_copy": "C2 parallel copy -> local",
}
STATUS_OK = "ok"
STATUS_SKIPPED = "skipped"


# ---------------------------------------------------------------------------------------
# Labels (pure)
# ---------------------------------------------------------------------------------------
def parse_yolo_label_text(text: str, n_classes: int = len(CLASSES)) -> tuple[list[tuple[int, float, float, float, float]], int]:
    """Parse YOLO label text (``cls cx cy w h`` per line, normalized coords).

    Returns ``(boxes, n_bad)``: blank lines are ignored; lines that don't have 5 numeric fields, have a class id
    outside ``[0, n_classes)`` or coordinates outside ``[0, 1]`` are counted in ``n_bad`` and skipped.
    """
    boxes: list[tuple[int, float, float, float, float]] = []
    bad = 0
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            if len(parts) != 5:
                raise ValueError
            c_f = float(parts[0])
            cx, cy, w, h = (float(p) for p in parts[1:])
        except ValueError:
            bad += 1
            continue
        if c_f != int(c_f) or not 0 <= int(c_f) < n_classes or not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
            bad += 1
            continue
        boxes.append((int(c_f), cx, cy, w, h))
    return boxes, bad


def counts_from_boxes(boxes: Iterable[Sequence[float]], n_classes: int = len(CLASSES)) -> list[int]:
    counts = [0] * n_classes
    for b in boxes:
        counts[int(b[0])] += 1
    return counts


def multilabel_from_counts(counts: Sequence[int | float | None]) -> list[float]:
    """Image-level multi-label target: class present (count > 0) -> 1.0 else 0.0 (missing counts -> 0)."""
    return [1.0 if (c is not None and not (isinstance(c, float) and math.isnan(c)) and c > 0) else 0.0 for c in counts]


def image_key(path: str) -> str:
    """Join key between manifest rows, label files and any local copy of an image: the file stem."""
    return os.path.splitext(os.path.basename(path))[0]


def manifest_targets(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[float]]:
    """``{image stem: [ball, bat, glove] multi-label target}`` from manifest rows (``n_ball, n_bat, n_glove``)."""
    return {image_key(str(r["image_path"])): multilabel_from_counts([r.get(c) for c in COUNT_COLS]) for r in rows}


def manifest_counts(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[int]]:
    return {image_key(str(r["image_path"])): [int(r.get(c) or 0) for c in COUNT_COLS] for r in rows}


def read_label_dir(label_dir: str) -> tuple[dict[str, list[int]], int]:
    """Read every ``*.txt`` in a (local) label dir ONCE -> ``({stem: per-class counts}, n_bad_lines)``."""
    out: dict[str, list[int]] = {}
    bad_total = 0
    for name in sorted(os.listdir(label_dir)):
        if not name.endswith(".txt"):
            continue
        with open(os.path.join(label_dir, name)) as f:
            boxes, bad = parse_yolo_label_text(f.read())
        bad_total += bad
        out[image_key(name)] = counts_from_boxes(boxes)
    return out, bad_total


def compare_label_counts(expected: Mapping[str, Sequence[int]], parsed: Mapping[str, Sequence[int]]) -> dict[str, int]:
    """Cross-check manifest counts against parsed label files (images without a label file count as all-zero)."""
    mismatched = sum(1 for k, v in expected.items() if list(parsed.get(k, [0] * len(v))) != list(v))
    return {
        "n_expected": len(expected),
        "n_label_files": sum(1 for k in expected if k in parsed),
        "n_mismatched": mismatched,
        "n_extra_label_files": sum(1 for k in parsed if k not in expected),
    }


def image_paths(rows: Iterable[Mapping[str, Any]], image_root: str, split_key: str = "split") -> list[str]:
    """``<image_root>/<split>/images/<file>`` for each manifest row (so the root can be overridden by a widget)."""
    return [os.path.join(image_root, str(r[split_key]), "images", os.path.basename(str(r["image_path"]))) for r in rows]


def replicate(items: Sequence[Any], k: int) -> list[Any]:
    """``items`` repeated ``k`` times (I/O-only scale-up: the same files are read k times per epoch)."""
    return list(items) * max(int(k), 1)


# ---------------------------------------------------------------------------------------
# Letterbox (pure math + PIL/torch decode)
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Letterbox:
    scale: float
    new_w: int
    new_h: int
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int


def letterbox_params(w: int, h: int, size: int) -> Letterbox:
    """Resize ``w x h`` to fit ``size x size`` keeping aspect ratio, then center-pad to a square."""
    if w <= 0 or h <= 0 or size <= 0:
        raise ValueError(f"invalid letterbox input w={w} h={h} size={size}")
    scale = min(size / w, size / h)
    new_w = min(size, max(1, round(w * scale)))
    new_h = min(size, max(1, round(h * scale)))
    pad_w, pad_h = size - new_w, size - new_h
    left, top = pad_w // 2, pad_h // 2
    return Letterbox(scale, new_w, new_h, left, top, pad_w - left, pad_h - top)


def decode(path: str, imgsz: int):
    """JPEG -> RGB -> letterbox to ``imgsz`` -> ``uint8`` CHW tensor. Normalization happens on the GPU."""
    import numpy as np
    import torch
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        lb = letterbox_params(im.width, im.height, imgsz)
        if (lb.new_w, lb.new_h) != (im.width, im.height):
            im = im.resize((lb.new_w, lb.new_h), Image.BILINEAR)
        canvas = Image.new("RGB", (imgsz, imgsz), (LETTERBOX_FILL,) * 3)
        canvas.paste(im, (lb.pad_left, lb.pad_top))
    arr = np.asarray(canvas, dtype=np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()


# ---------------------------------------------------------------------------------------
# Datasets (lazy torch). Every item is (uint8 image, float target[3], matched flag).
# ---------------------------------------------------------------------------------------
class PathListDataset:
    """Map-style dataset over a list of image paths (FUSE ``/Volumes/...`` or local disk). Labels are in memory."""

    def __init__(self, paths: Sequence[str], targets: Mapping[str, Sequence[float]], imgsz: int):
        self.paths = list(paths)
        self.targets = dict(targets)
        self.imgsz = imgsz

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        import torch

        p = self.paths[idx]
        t = self.targets.get(image_key(p))
        return decode(p, self.imgsz), torch.tensor(t or [0.0] * len(CLASSES)), t is not None


def make_volume_stream_dataset(path_dataset, targets: Mapping[str, Sequence[float]], imgsz: int, replicate_k: int = 1):
    """Wrap ``UCVolumeDataset`` (yields local cached paths, valid only until the next item) with decode + labels.

    Each yielded path is decoded immediately, before pulling the next one. Labels are joined by file stem from the
    in-memory manifest dict. ``replicate_k`` re-iterates the stream k times per epoch (I/O-only scale-up; repeats
    are served from the dataset's local cache).
    """
    import torch
    from torch.utils.data import IterableDataset

    class DecodedVolumeStream(IterableDataset):
        def __init__(self):
            super().__init__()
            self.path_dataset = path_dataset
            self.targets = dict(targets)
            self.imgsz = imgsz
            self.replicate_k = max(int(replicate_k), 1)

        def __iter__(self):
            for _ in range(self.replicate_k):
                for local_path in self.path_dataset:
                    t = self.targets.get(image_key(str(local_path)))
                    img = decode(str(local_path), self.imgsz)  # consume now: the path is only valid until next()
                    yield img, torch.tensor(t or [0.0] * len(CLASSES)), t is not None

    return DecodedVolumeStream()


# ---------------------------------------------------------------------------------------
# Feature availability / skip handling (pure)
# ---------------------------------------------------------------------------------------
REQUIRED_FEATURES = {
    "B_ucvolumedataset": ("UCVolumeDataset", "DataLoader"),
    "C2_parallel_copy": ("parallel_copy_from_uc_volume",),
}


def air_data_features(import_fn: Callable[[str], Any] | None = None) -> dict[str, str | None]:
    """``{feature: None if available else reason}`` for the ``databricks.air.data`` symbols the variants need."""
    import importlib

    names = sorted({n for ns in REQUIRED_FEATURES.values() for n in ns})
    try:
        mod = (import_fn or importlib.import_module)("databricks.air.data")
    except Exception as e:  # noqa: BLE001 - ImportError, or anything a broken install raises
        reason = f"databricks.air.data not importable ({type(e).__name__}: {str(e)[:200]})"
        return {n: reason for n in names}
    return {n: None if hasattr(mod, n) else f"databricks.air.data.{n} not found (needs databricks-sdk-air[data]>=0.1.3)"
            for n in names}


def skip_reason(variant: str, features: Mapping[str, str | None]) -> str | None:
    """Why ``variant`` can't run in this environment, or None if it can."""
    reasons = [features.get(n) for n in REQUIRED_FEATURES.get(variant, ()) if features.get(n)]
    return "; ".join(dict.fromkeys(reasons)) or None


def skipped_result(variant: str, reason: str) -> dict[str, Any]:
    return {"variant": variant, "label": VARIANT_LABELS.get(variant, variant), "status": STATUS_SKIPPED,
            "skip_reason": reason}


def select_variants(spec: str) -> list[str]:
    """Widget value -> variant list: ``all`` or a comma list of names / prefixes (``A,B,C1``)."""
    s = (spec or "all").strip()
    if s.lower() == "all":
        return list(VARIANTS)
    want = [w.strip() for w in s.split(",") if w.strip()]
    alias = {"A'": "A2"}
    out = []
    for v in VARIANTS:
        if any(v == w or v.split("_")[0] == alias.get(w, w) for w in want):
            out.append(v)
    unknown = [w for w in want if not any(v == w or v.split("_")[0] == alias.get(w, w) for v in VARIANTS)]
    if unknown:
        raise ValueError(f"unknown variants {unknown}; choose from {list(VARIANTS)}")
    return out


# ---------------------------------------------------------------------------------------
# Throughput / staging / CPU summaries (pure)
# ---------------------------------------------------------------------------------------
def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def summarize_epochs(
    epoch_images: Sequence[int], epoch_seconds: Sequence[float], staging_s: float = 0.0, steady_from: int = 1
) -> dict[str, float]:
    """Per-variant throughput summary.

    * ``cold_img_s``: epoch 1 (index 0) -- first touch of every file (and, for B, filling its local cache).
    * ``steady_img_s``: total images / total seconds over epochs ``steady_from+1 .. N`` (default 2..N).
    * ``total_s`` = staging + all epochs; ``effective_img_s`` = all images / total_s (what you pay for).
    * ``staging_share``: staging / total_s.
    """
    if len(epoch_images) != len(epoch_seconds):
        raise ValueError("epoch_images and epoch_seconds differ in length")
    staging = float(staging_s) if _finite(staging_s) else 0.0
    out: dict[str, float] = {"staging_s": staging, "n_epochs": float(len(epoch_images))}
    if not epoch_images:
        return out
    out["cold_img_s"] = epoch_images[0] / epoch_seconds[0] if epoch_seconds[0] > 0 else float("nan")
    out["cold_epoch_s"] = float(epoch_seconds[0])
    st_i, st_s = sum(epoch_images[steady_from:]), sum(epoch_seconds[steady_from:])
    out["steady_img_s"] = st_i / st_s if st_s > 0 else float("nan")
    out["steady_epoch_s"] = st_s / len(epoch_seconds[steady_from:]) if epoch_seconds[steady_from:] else float("nan")
    total = staging + sum(epoch_seconds)
    out["total_s"] = total
    out["effective_img_s"] = sum(epoch_images) / total if total > 0 else float("nan")
    out["staging_share"] = staging / total if total > 0 else float("nan")
    out["images_per_epoch"] = float(epoch_images[0])
    out["images_trained"] = float(sum(epoch_images))
    return out


def staging_break_even_epochs(staging_s: float, staged_epoch_s: float, direct_epoch_s: float) -> float:
    """Epochs after which staging (``staging_s`` upfront, then ``staged_epoch_s`` per epoch) beats reading directly.

    inf if staging never pays off (staged epochs aren't faster); 0 if there is no staging cost.
    """
    if not all(_finite(v) for v in (staging_s, staged_epoch_s, direct_epoch_s)):
        return float("nan")
    if staging_s <= 0:
        return 0.0
    saved = direct_epoch_s - staged_epoch_s
    return staging_s / saved if saved > 0 else float("inf")


def cpu_util_percent(cpu_seconds: float | None, wall_seconds: float | None, n_cpus: int | None) -> float:
    """CPU busy % of the usable CPUs over a window (100 = every usable CPU busy the whole time)."""
    if not (_finite(cpu_seconds) and _finite(wall_seconds) and n_cpus) or wall_seconds <= 0:
        return float("nan")
    return 100.0 * float(cpu_seconds) / (float(wall_seconds) * int(n_cpus))


def cpu_usage_seconds() -> tuple[float | None, str]:
    """Cumulative CPU seconds for this container: cgroup v2 ``cpu.stat`` (includes DataLoader workers), else
    system-wide busy time from psutil (may include other tenants on a shared host)."""
    try:
        with open("/sys/fs/cgroup/cpu.stat") as f:
            for line in f:
                k, v = line.split()
                if k == "usage_usec":
                    return int(v) / 1e6, "cgroup"
    except Exception:  # noqa: BLE001
        pass
    try:
        import psutil

        t = psutil.cpu_times()
        return float(t.user + t.system + getattr(t, "nice", 0.0)), "psutil_system"
    except Exception:  # noqa: BLE001
        return None, "unavailable"


def usable_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except Exception:  # noqa: BLE001
        return os.cpu_count() or 1


# ---------------------------------------------------------------------------------------
# Staging (C1 / C2)
# ---------------------------------------------------------------------------------------
def local_scratch_root() -> str:
    """Fast local disk for staged copies: /local_disk0 when writable, else the temp dir."""
    for cand in ("/local_disk0/tmp", "/local_disk0"):
        try:
            os.makedirs(cand, exist_ok=True)
            if os.access(cand, os.W_OK):
                return cand
        except Exception:  # noqa: BLE001
            continue
    return tempfile.gettempdir()


def fresh_dir(prefix: str, root: str | None = None) -> str:
    """A brand-new empty directory (parallel_copy never deletes dst-only files, so never reuse a destination)."""
    return tempfile.mkdtemp(prefix=prefix, dir=root or local_scratch_root())


def stage_tar(tar_src: str, dst_dir: str) -> dict[str, Any]:
    """Copy one tar from the volume to local disk (one large sequential read), extract it, delete the tar."""
    t0 = time.perf_counter()
    local_tar = os.path.join(dst_dir, os.path.basename(tar_src))
    shutil.copyfile(tar_src, local_tar)
    t1 = time.perf_counter()
    with tarfile.open(local_tar) as tar:
        try:
            tar.extractall(dst_dir, filter="data")
        except TypeError:  # Python < 3.12 without extraction filters
            tar.extractall(dst_dir)  # noqa: S202 - our own archive
    t2 = time.perf_counter()
    size = os.path.getsize(local_tar)
    os.remove(local_tar)
    return {"copy_s": t1 - t0, "extract_s": t2 - t1, "staging_s": t2 - t0, "tar_bytes": size, "root": dst_dir}


def stage_parallel_copy(src_dir: str, dst_dir: str, copy_fn: Callable[..., Any] | None = None) -> dict[str, Any]:
    """``parallel_copy_from_uc_volume(src_dir, dst_dir)`` into a fresh local dir (images + labels)."""
    if copy_fn is None:
        from databricks.air.data import parallel_copy_from_uc_volume as copy_fn
    t0 = time.perf_counter()
    copy_fn(src_dir, dst_dir)
    dt = time.perf_counter() - t0
    n = sum(len(fs) for _, _, fs in os.walk(dst_dir))
    return {"staging_s": dt, "n_files": n, "root": dst_dir}


class ScratchDirs:
    """Context manager owning a variant's local staging dirs.

    ``new()`` creates a fresh dir and registers it *before* anything is copied into it, and ``__exit__`` removes every
    registered dir whether staging / training succeeded or raised, so a failed tar copy, extract or parallel copy can't
    leave partial data on local disk.
    """

    def __init__(self, root: str | None = None):
        self.root = root
        self.dirs: list[str] = []

    def new(self, prefix: str) -> str:
        d = fresh_dir(prefix, self.root)
        self.dirs.append(d)
        return d

    def cleanup(self) -> None:
        while self.dirs:
            shutil.rmtree(self.dirs.pop(), ignore_errors=True)

    def __enter__(self) -> ScratchDirs:
        return self

    def __exit__(self, *exc) -> None:
        self.cleanup()


class IncompleteDataError(RuntimeError):
    """A variant would train on fewer images than the manifest lists; it is reported as errored, never benchmarked."""

    def __init__(self, variant: str, n_expected: int, n_missing: int, where: str):
        self.variant, self.n_expected, self.n_missing = variant, int(n_expected), int(n_missing)
        super().__init__(f"{variant}: {n_missing} of {n_expected} manifest images missing in {where}; not benchmarked")


def require_complete(variant: str, n_expected: int, n_missing: int, where: str) -> None:
    if n_missing > 0:
        raise IncompleteDataError(variant, n_expected, n_missing, where)


def check_images_per_epoch(variant: str, epoch_images: Sequence[int], expected: int) -> None:
    """Every epoch must have trained on exactly ``expected`` images (catches e.g. a volume dir with fewer files)."""
    bad = [n for n in epoch_images if int(n) != int(expected)]
    if bad:
        raise IncompleteDataError(variant, expected, max(int(expected) - min(int(n) for n in bad), 0),
                                  f"the training loop (epoch sizes {sorted(set(int(n) for n in epoch_images))})")


def errored_result(variant: str, exc: BaseException) -> dict[str, Any]:
    out: dict[str, Any] = {"variant": variant, "label": VARIANT_LABELS.get(variant, variant),
                           "status": f"error: {type(exc).__name__}: {str(exc)[:300]}"}
    if isinstance(exc, IncompleteDataError):
        out["n_missing"] = exc.n_missing
        out["images_per_epoch_expected"] = exc.n_expected
    return out


def loader_kwargs(num_workers: int, batch_size: int, *, tuned: bool, shuffle: bool = True) -> dict[str, Any]:
    """DataLoader kwargs. ``tuned`` = 02's r1 knobs (pin_memory; with workers also persistent_workers +
    prefetch_factor=4). torch rejects persistent_workers / prefetch_factor when num_workers == 0, so they are omitted
    then (pin_memory still applies)."""
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")
    kw: dict[str, Any] = {"batch_size": batch_size, "shuffle": shuffle, "num_workers": int(num_workers)}
    if tuned:
        kw["pin_memory"] = True
        if num_workers > 0:
            kw["persistent_workers"] = True
            kw["prefetch_factor"] = 4
    return kw


def local_paths(volume_paths: Sequence[str], local_images_dir: str) -> tuple[list[str], int]:
    """Map volume image paths to their staged local copies by file name -> ``(paths, n_missing)``."""
    out, missing = [], 0
    for p in volume_paths:
        lp = os.path.join(local_images_dir, os.path.basename(p))
        if os.path.exists(lp):
            out.append(lp)
        else:
            missing += 1
    return out, missing


# Which source files each variant reads from the volume. Files an earlier variant in the same process already read can
# be served warm by caching below the page cache (posix_fadvise(DONTNEED) on the FUSE paths did not make them cold
# again in our runs), so epoch 1 of a later variant is only "cold" if no earlier variant read the same files.
SOURCE_READS = {
    "A_fuse_naive": "images",
    "A2_fuse_tuned": "images",
    "B_ucvolumedataset": "images",
    "C1_tar_local": "tar",
    "C2_parallel_copy": "images",
}


def prior_readers(variant: str, already_run: Sequence[str]) -> list[str]:
    """Variants that ran earlier in this process and read the same source files from the volume as ``variant``."""
    src = SOURCE_READS.get(variant)
    return [v for v in already_run if v != variant and SOURCE_READS.get(v) == src]


# ---------------------------------------------------------------------------------------
# Training (lazy torch): ResNet-50 multi-label BCE, epoch loop with CUDA-event phase timing
# ---------------------------------------------------------------------------------------
def build_multilabel_model(n_classes: int = len(CLASSES)):
    import torchvision

    return torchvision.models.resnet50(weights=None, num_classes=n_classes)


def train_epochs(
    loader,
    epochs: int,
    *,
    non_blocking: bool,
    warmup_steps: int = 5,
    warmup_batch: int = 64,
    imgsz: int = 224,
    on_epoch: Callable[[int, dict], None] | None = None,
    lr: float = 1e-3,
) -> dict[str, Any]:
    """Train a fresh ResNet-50 (bf16 autocast, channels_last, foreach AdamW, BCE) for ``epochs`` over ``loader``.

    The model is warmed up on random tensors first, so epoch 1 measures the *input pipeline's* cold start, not
    cuDNN autotuning. CUDA events are recorded around each phase (same scheme as ``gpu_opt.workload.run_training``:
    gap / h2d / forward / backward / optimizer) and read once at the end; the GPU-visible idle gap share is computed
    over the steady-state epochs (2..N) only.
    """
    import torch

    from .metrics import step_breakdown
    from .workload import IMAGENET_MEAN, IMAGENET_STD

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    model = build_multilabel_model().to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, foreach=True)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=is_cuda)
    model.train()

    def step(x_u8, y):
        x = (x_u8.float() / 255.0 - mean) / std
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(**amp):
            loss = loss_fn(model(x).float(), y)
        return x, loss

    # GPU warmup on random data (cuDNN autotune, allocator) -- excluded from every measurement
    for _ in range(warmup_steps):
        xw = torch.randint(0, 256, (warmup_batch, 3, imgsz, imgsz), dtype=torch.uint8, device=device)
        yw = torch.randint(0, 2, (warmup_batch, len(CLASSES)), device=device).float()
        _, loss = step(xw, yw)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    if is_cuda:
        torch.cuda.synchronize()

    def ev():
        return torch.cuda.Event(enable_timing=True) if is_cuda else None

    epoch_images: list[int] = []
    epoch_seconds: list[float] = []
    epoch_bounds: list[tuple[float, float]] = []
    epoch_first_batch_s: list[float] = []
    events: list[tuple[int, tuple]] = []  # (epoch, events)
    unmatched = 0
    data_wait_s = [0.0] * epochs
    loss = None
    for ep in range(epochs):
        t_wall0 = time.time()
        t0 = time.perf_counter()
        n_img = 0
        first = None
        it = iter(loader)
        while True:
            tw = time.perf_counter()
            try:
                xb, yb, matched = next(it)
            except StopIteration:
                break
            data_wait_s[ep] += time.perf_counter() - tw
            if first is None:
                first = time.perf_counter() - t0
            unmatched += int((~matched).sum().item()) if hasattr(matched, "sum") else 0
            e = [ev() for _ in range(5)]
            if is_cuda:
                e[0].record()
            xb = xb.to(device, non_blocking=non_blocking)
            yb = yb.to(device, non_blocking=non_blocking).float()
            if is_cuda:
                e[1].record()
            _, loss = step(xb, yb)
            if is_cuda:
                e[2].record()
            loss.backward()
            if is_cuda:
                e[3].record()
            opt.step()
            opt.zero_grad(set_to_none=True)
            if is_cuda:
                e[4].record()
            events.append((ep, tuple(e)))
            n_img += int(xb.shape[0])
        if is_cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        epoch_images.append(n_img)
        epoch_seconds.append(dt)
        epoch_bounds.append((t_wall0, time.time()))
        epoch_first_batch_s.append(first if first is not None else float("nan"))
        if on_epoch:
            on_epoch(ep, {"epoch_img_s": n_img / dt if dt > 0 else float("nan"), "epoch_s": dt, "epoch_images": n_img,
                          "data_wait_s": data_wait_s[ep], "first_batch_s": epoch_first_batch_s[-1]})
        del it

    phases: dict[str, list[float]] = {"gap": [], "h2d": [], "forward": [], "backward": [], "optimizer": []}
    if is_cuda:
        for i, (ep, e) in enumerate(events):
            if ep < 1:  # steady state = epochs 2..N
                continue
            if i > 0:
                phases["gap"].append(max(events[i - 1][1][4].elapsed_time(e[0]), 0.0))
            phases["h2d"].append(e[0].elapsed_time(e[1]))
            phases["forward"].append(e[1].elapsed_time(e[2]))
            phases["backward"].append(e[2].elapsed_time(e[3]))
            phases["optimizer"].append(e[3].elapsed_time(e[4]))
    br = step_breakdown(phases) if is_cuda and phases["h2d"] else {}
    steady_wall = sum(epoch_seconds[1:])
    res: dict[str, Any] = {
        "epoch_images": epoch_images,
        "epoch_seconds": epoch_seconds,
        "epoch_bounds": epoch_bounds,
        "epoch_first_batch_s": epoch_first_batch_s,
        "steady_window": (epoch_bounds[1][0], epoch_bounds[-1][1]) if len(epoch_bounds) > 1 else None,
        "unmatched_labels": unmatched,
        "data_wait_frac_host_steady": (sum(data_wait_s[1:]) / steady_wall) if steady_wall > 0 else float("nan"),
        "final_loss": float(loss.item()) if loss is not None else float("nan"),
        "device_name": torch.cuda.get_device_name(device) if is_cuda else "cpu",
    }
    res.update(br)
    model.zero_grad(set_to_none=True)
    if is_cuda:
        torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------------------------------
# Results table (pure) + Delta write
# ---------------------------------------------------------------------------------------
TABLE_COLUMNS: dict[str, str] = {
    "run_key": "string",
    "pipeline_run_id": "string",
    "parent_run_id": "string",
    "mlflow_run_id": "string",
    "variant": "string",
    "label": "string",
    "status": "string",
    "skip_reason": "string",
    "device_name": "string",
    "n_images": "double",
    "replicate_k": "double",
    "batch_size": "double",
    "imgsz": "double",
    "num_workers": "double",
    "n_epochs": "double",
    "staging_s": "double",
    "cold_img_s": "double",
    "cold_epoch_s": "double",
    "steady_img_s": "double",
    "steady_epoch_s": "double",
    "total_s": "double",
    "effective_img_s": "double",
    "gap_frac": "double",
    "steady_gpu_util_mean": "double",
    "steady_gpu_util_p05": "double",
    "steady_cpu_util_pct": "double",
    "cpu_source": "string",
    "unmatched_labels": "double",
    "n_missing": "double",
    "images_per_epoch_expected": "double",
    "images_per_epoch": "double",
    "images_trained": "double",
    "cold_epoch_state": "string",
    "speedup_steady_vs_naive": "double",
    "air_dataloader_metrics": "string",
    "recorded_at": "string",
}


def table_rows(results: Sequence[Mapping[str, Any]], meta: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One row per variant with every :data:`TABLE_COLUMNS` column, typed (doubles NaN when missing, strings "")."""
    import json

    naive = next((r for r in results if r.get("variant") == VARIANTS[0] and r.get("status") == STATUS_OK), None)
    base = naive.get("steady_img_s") if naive else None
    rows = []
    for r in results:
        merged = {**meta, **r}
        if _finite(merged.get("steady_img_s")) and _finite(base) and base > 0:
            merged["speedup_steady_vs_naive"] = merged["steady_img_s"] / base
        if isinstance(merged.get("air_dataloader_metrics"), Mapping):
            merged["air_dataloader_metrics"] = json.dumps(merged["air_dataloader_metrics"], sort_keys=True)
        row: dict[str, Any] = {}
        for col, typ in TABLE_COLUMNS.items():
            v = merged.get(col)
            if typ == "double":
                row[col] = float(v) if _finite(v) else float("nan")
            else:
                row[col] = "" if v is None else str(v)
        rows.append(row)
    return rows


def write_benchmark_table(spark, rows: Sequence[Mapping[str, Any]], table_fqn: str, run_key: str,
                          columns: Mapping[str, str] | None = None) -> int:
    """Idempotent write: delete this ``run_key``'s rows, then append. Re-running the cell never duplicates rows.

    ``columns`` (name -> ``string`` | ``double``) defaults to :data:`TABLE_COLUMNS` (notebook 06's table)."""
    from pyspark.sql import types as T

    cols = dict(columns or TABLE_COLUMNS)
    tmap = {"string": T.StringType(), "double": T.DoubleType()}
    schema = T.StructType([T.StructField(c, tmap[t], True) for c, t in cols.items()])
    cols_sql = ", ".join(f"`{c}` {t.upper()}" for c, t in cols.items())
    spark.sql(f"CREATE TABLE IF NOT EXISTS {table_fqn} ({cols_sql}) USING DELTA")
    spark.sql(f"DELETE FROM {table_fqn} WHERE run_key = '{run_key.replace(chr(39), '')}'")
    df = spark.createDataFrame([tuple(r[c] for c in cols) for r in rows], schema=schema)
    df.write.format("delta").mode("append").option("mergeSchema", "true").saveAsTable(table_fqn)
    return len(rows)


# ---------------------------------------------------------------------------------------
# Credits (pure)
# ---------------------------------------------------------------------------------------
def credits_markdown(rows: Iterable[Mapping[str, Any]]) -> str:
    """Markdown attribution table from manifest rows (one line per source dataset + version + license)."""
    agg: dict[tuple[str, str, str, str], int] = {}
    for r in rows:
        key = tuple(str(r.get(k) or "") for k in ("source_dataset", "source_version", "license", "attribution_url"))
        agg[key] = agg.get(key, 0) + int(r.get("n_images") or 1)
    lines = ["| Source dataset | Version | License | Images | Link |", "|---|---|---|---|---|"]
    for (ds, ver, lic, url), n in sorted(agg.items()):
        link = f"[{url}]({url})" if url else ""
        lines.append(f"| {ds} | {ver} | {lic} | {n:,} | {link} |")
    return "\n".join(lines)


def credits_html(rows: Iterable[Mapping[str, Any]]) -> str:
    """The :func:`credits_markdown` table as HTML (for ``displayHTML`` in a notebook)."""
    import html

    md = credits_markdown(rows).splitlines()
    head = [c.strip() for c in md[0].strip("|").split("|")]
    out = ["<table><thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr></thead><tbody>"]
    for line in md[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        url = cells[-1][1:cells[-1].index("]")] if cells[-1].startswith("[") else ""
        tds = [f"<td>{html.escape(c)}</td>" for c in cells[:-1]]
        tds.append(f'<td><a href="{html.escape(url)}">{html.escape(url)}</a></td>' if url else "<td></td>")
        out.append("<tr>" + "".join(tds) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)
