"""Representative CV training workload + instrumented training loop.

The loop records CUDA events around each phase *without* synchronizing every step (that
would hide the very async overlap we want to measure). Events are read once at the end.

GPU-side phases per step
    gap        : GPU idle between the end of step i-1 and the start of step i's H2D copy.
                 This is what input-pipeline / Python / host-sync stalls look like *to the GPU*.
    h2d        : host->device copy (+ optional on-GPU normalize / channels_last conversion)
    forward    : model forward + loss
    backward   : loss.backward()
    optimizer  : optimizer.step() + zero_grad
Host-side
    data_wait  : time the Python loop blocked in ``next(dataloader_iter)``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from . import hw
from .metrics import RESNET50_FWD_FLOPS_224, TRAIN_FLOPS_MULTIPLIER, step_breakdown

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class TrainConfig:
    name: str = "baseline"
    model: str = "resnet50"
    image_size: int = 224
    num_classes: int = 1000
    batch_size: int = 64
    # input pipeline
    num_workers: int = 0
    pin_memory: bool = False
    non_blocking: bool = False
    persistent_workers: bool = False
    prefetch_factor: int | None = None
    cpu_augment: bool = True  # simulate decode/resize/augment CPU cost per image
    gpu_normalize: bool = False  # ship uint8 to GPU, normalize there (4x fewer H2D bytes)
    data_dir: str | None = None  # optional ImageFolder on a UC volume (real-data toggle)
    # math
    amp_dtype: str | None = None  # None | "bf16" | "fp16"
    allow_tf32: bool = True
    channels_last: bool = False
    compile: bool = False
    compile_mode: str | None = None  # "reduce-overhead" => CUDA graphs, "max-autotune"
    optimizer_impl: str = "loop"  # "loop" (naive per-param), "foreach", "fused"
    sync_every_step: bool = True  # naive: loss.item() each step forces a host<->GPU sync
    lr: float = 1e-3
    # run length / instrumentation
    steps: int = 60
    warmup_steps: int = 10
    log_every: int = 10
    extra: dict = field(default_factory=dict)

    def as_params(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("extra", None)
        return {k: ("None" if v is None else v) for k, v in d.items()}


# ---------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------
class SyntheticImageDataset:
    """Random images generated on the CPU, with optional decode/augment-like CPU work.

    ``cpu_augment`` emulates the cost of JPEG decode + resize + random crop/flip that a
    real CV pipeline pays per image (bilinear resize from 1.5x resolution). This is what
    makes ``num_workers`` matter, exactly like with real data. Defined at module level (and
    importing torch lazily) so it pickles for spawn/forkserver DataLoader workers.
    """

    def __init__(self, length: int, image_size: int, num_classes: int, cpu_augment: bool, as_uint8: bool):
        self.length = length
        self.image_size = image_size
        self.num_classes = num_classes
        self.cpu_augment = cpu_augment
        self.as_uint8 = as_uint8

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        import torch

        g = torch.Generator().manual_seed(idx)
        s = self.image_size
        if self.cpu_augment:
            big = int(s * 1.5)
            img = torch.randint(0, 256, (3, big, big), dtype=torch.uint8, generator=g)
            img = torch.nn.functional.interpolate(
                img.unsqueeze(0).float(), size=(s + 32, s + 32), mode="bilinear", align_corners=False
            ).squeeze(0)
            i, j = torch.randint(0, 32, (2,), generator=g).tolist()
            img = img[:, i : i + s, j : j + s]
            if torch.rand(1, generator=g).item() < 0.5:
                img = img.flip(-1)
            img = img.clamp_(0, 255)
        else:
            img = torch.randint(0, 256, (3, s, s), dtype=torch.uint8, generator=g).float()
        if self.as_uint8:
            img = img.to(torch.uint8)
        else:
            mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
            std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
            img = (img / 255.0 - mean) / std
        label = int(torch.randint(0, self.num_classes, (1,), generator=g).item())
        return img, label


def build_dataset(cfg: TrainConfig, length: int):
    if cfg.data_dir:
        from torchvision import datasets, transforms

        t = [transforms.RandomResizedCrop(cfg.image_size), transforms.RandomHorizontalFlip()]
        if cfg.gpu_normalize:
            t.append(transforms.PILToTensor())
        else:
            t += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
        return datasets.ImageFolder(cfg.data_dir, transform=transforms.Compose(t))
    return SyntheticImageDataset(length, cfg.image_size, cfg.num_classes, cfg.cpu_augment, as_uint8=cfg.gpu_normalize)


def build_loader(cfg: TrainConfig, length: int):
    from torch.utils.data import DataLoader

    ds = build_dataset(cfg, length)
    kw: dict[str, Any] = dict(
        batch_size=cfg.batch_size,
        shuffle=bool(cfg.data_dir),
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=True,
    )
    if cfg.num_workers > 0:
        kw["persistent_workers"] = cfg.persistent_workers
        if cfg.prefetch_factor:
            kw["prefetch_factor"] = cfg.prefetch_factor
    return DataLoader(ds, **kw)


# ---------------------------------------------------------------------------------------
# Model / optimizer
# ---------------------------------------------------------------------------------------
def build_model(cfg: TrainConfig):
    import torchvision

    name = cfg.model.lower()
    if name == "resnet50":
        return torchvision.models.resnet50(weights=None, num_classes=cfg.num_classes)
    if name == "resnet18":
        return torchvision.models.resnet18(weights=None, num_classes=cfg.num_classes)
    if name in ("convnext_tiny", "efficientnet_b0", "mobilenet_v3_large", "vit_b_16"):
        return getattr(torchvision.models, name)(weights=None, num_classes=cfg.num_classes)
    raise ValueError(f"Unsupported model {cfg.model}")


def build_optimizer(cfg: TrainConfig, params):
    import torch

    if cfg.optimizer_impl == "fused":
        return torch.optim.AdamW(params, lr=cfg.lr, fused=True)
    if cfg.optimizer_impl == "foreach":
        return torch.optim.AdamW(params, lr=cfg.lr, foreach=True)
    return torch.optim.AdamW(params, lr=cfg.lr, foreach=False)


def count_train_flops_per_sample(cfg: TrainConfig, device) -> tuple[float, str]:
    """Measure fwd+bwd FLOPs/sample with torch's FlopCounterMode; analytic fallback."""
    try:
        import torch
        from torch.utils.flop_counter import FlopCounterMode

        m = build_model(cfg).to(device)
        x = torch.randn(2, 3, cfg.image_size, cfg.image_size, device=device)
        counter = FlopCounterMode(display=False)
        with counter:
            m(x).sum().backward()
        total = counter.get_total_flops()
        del m
        if total > 0:
            return total / 2.0, "flop_counter"
    except Exception:  # noqa: BLE001
        pass
    scale = (cfg.image_size / 224) ** 2
    return RESNET50_FWD_FLOPS_224 * scale * TRAIN_FLOPS_MULTIPLIER, "analytic_resnet50"


def find_max_batch(cfg: TrainConfig, device, candidates=(64, 96, 128, 192, 256, 320, 384, 512), mem_frac_limit=0.90):
    """Largest batch whose fwd+bwd fits under ``mem_frac_limit`` of GPU memory."""
    import torch

    if device.type != "cuda":
        return cfg.batch_size
    total = torch.cuda.get_device_properties(device).total_memory
    best = cfg.batch_size
    model = build_model(cfg).to(device)
    if cfg.channels_last:
        model = model.to(memory_format=torch.channels_last)
    opt = build_optimizer(replace(cfg, optimizer_impl="foreach"), model.parameters())
    dtype = _amp_dtype(cfg)
    for bs in candidates:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            x = torch.randn(bs, 3, cfg.image_size, cfg.image_size, device=device)
            if cfg.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            y = torch.randint(0, cfg.num_classes, (bs,), device=device)
            for _ in range(2):
                with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                    loss = torch.nn.functional.cross_entropy(model(x), y)
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            frac = torch.cuda.max_memory_reserved(device) / total
            del x, y, loss
            if frac > mem_frac_limit:
                break
            best = bs
        except torch.cuda.OutOfMemoryError:
            break
    del model, opt
    torch.cuda.empty_cache()
    return best


def _amp_dtype(cfg: TrainConfig):
    import torch

    return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg.amp_dtype or "", None)


# ---------------------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------------------
def run_training(
    cfg: TrainConfig,
    sampler=None,
    profiler=None,
    profiler_steps: int = 0,
    on_log: Callable[[int, dict], None] | None = None,
) -> dict[str, Any]:
    """Run ``warmup_steps + steps`` steps and return a metrics dict for the measured window.

    If ``profiler`` is given it is stepped for the first ``profiler_steps`` steps, which are
    excluded from the measurement window (profiling adds overhead).
    """
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = cfg.allow_tf32
    torch.backends.cudnn.allow_tf32 = cfg.allow_tf32
    torch.backends.cudnn.benchmark = True

    warmup = max(cfg.warmup_steps, profiler_steps)
    total_steps = warmup + cfg.steps
    loader = build_loader(cfg, length=cfg.batch_size * (total_steps + 2))

    flops_per_sample, flops_source = count_train_flops_per_sample(cfg, device)
    model = build_model(cfg).to(device)
    if cfg.channels_last:
        model = model.to(memory_format=torch.channels_last)
    opt = build_optimizer(cfg, model.parameters())
    dtype = _amp_dtype(cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.amp_dtype == "fp16" and is_cuda))
    step_model = torch.compile(model, mode=cfg.compile_mode) if cfg.compile else model
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    model.train()

    def ev():
        return torch.cuda.Event(enable_timing=True) if is_cuda else None

    events: list[tuple] = []
    data_wait_ms: list[float] = []
    step_wall_ms: list[float] = []
    it = iter(loader)
    t_measure_start = t_measure_end = None
    wall_start = None
    last_loss = float("nan")

    for step in range(total_steps):
        if step == warmup:
            if is_cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
            t_measure_start = time.time()
            wall_start = time.perf_counter()
        t_step0 = time.perf_counter()
        x, y = next(it)
        t_data = (time.perf_counter() - t_step0) * 1000

        e = [ev() for _ in range(5)]
        if is_cuda:
            e[0].record()
        x = x.to(device, non_blocking=cfg.non_blocking)
        y = y.to(device, non_blocking=cfg.non_blocking)
        if cfg.gpu_normalize:
            x = (x.float() / 255.0 - mean) / std
        if cfg.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        if is_cuda:
            e[1].record()
        with torch.autocast(device.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None):
            out = step_model(x)
            loss = torch.nn.functional.cross_entropy(out, y)
        if is_cuda:
            e[2].record()
        scaler.scale(loss).backward()
        if is_cuda:
            e[3].record()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if is_cuda:
            e[4].record()
        if cfg.sync_every_step:
            last_loss = loss.item()  # anti-pattern: forces CPU to wait for the GPU each step

        if profiler is not None and step < profiler_steps:
            profiler.step()
        if step >= warmup:
            events.append(tuple(e))
            data_wait_ms.append(t_data)
            step_wall_ms.append((time.perf_counter() - t_step0) * 1000)
            k = step - warmup
            if on_log and cfg.log_every and k % cfg.log_every == 0:
                payload = {"step_wall_ms": step_wall_ms[-1], "data_wait_ms": t_data}
                if sampler is not None:
                    payload.update({f"nvml_{kk}": v for kk, v in sampler.latest().items() if kk not in ("ts",)})
                on_log(k, payload)

    if is_cuda:
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - wall_start
    t_measure_end = time.time()
    if not cfg.sync_every_step:
        last_loss = float(loss.item())

    phases: dict[str, list[float]] = {"gap": [], "h2d": [], "forward": [], "backward": [], "optimizer": []}
    if is_cuda:
        for i, e in enumerate(events):
            if i > 0:
                phases["gap"].append(max(events[i - 1][4].elapsed_time(e[0]), 0.0))
            phases["h2d"].append(e[0].elapsed_time(e[1]))
            phases["forward"].append(e[1].elapsed_time(e[2]))
            phases["backward"].append(e[2].elapsed_time(e[3]))
            phases["optimizer"].append(e[3].elapsed_time(e[4]))
    br = step_breakdown(phases) if is_cuda else {}

    n_samples = cfg.steps * cfg.batch_size
    sps = n_samples / wall_s
    step_s = wall_s / cfg.steps
    dev_name = torch.cuda.get_device_name(device) if is_cuda else "cpu"
    spec = hw.spec_for_device_name(dev_name)
    prec = hw.precision_key(cfg.amp_dtype, cfg.allow_tf32)
    peak = spec.peak_tflops(prec)
    achieved = sps * flops_per_sample / 1e12
    total_mem = torch.cuda.get_device_properties(device).total_memory if is_cuda else 1
    res: dict[str, Any] = {
        "name": cfg.name,
        "device_name": dev_name,
        "batch_size": cfg.batch_size,
        "throughput_img_s": sps,
        "step_time_ms": step_s * 1000,
        "data_wait_ms_host": sum(data_wait_ms) / max(len(data_wait_ms), 1),
        "data_wait_frac_host": (sum(data_wait_ms) / max(sum(step_wall_ms), 1e-9)) if step_wall_ms else math.nan,
        "flops_per_sample": flops_per_sample,
        "flops_source": flops_source,
        "achieved_tflops": achieved,
        "precision": prec,
        "peak_tflops": peak,
        "mfu": achieved / peak,
        "mfu_vs_bf16_peak": achieved / spec.bf16_tflops,
        "peak_mem_alloc_gb": (torch.cuda.max_memory_allocated(device) / 1e9) if is_cuda else 0.0,
        "peak_mem_reserved_gb": (torch.cuda.max_memory_reserved(device) / 1e9) if is_cuda else 0.0,
        "mem_reserved_frac": (torch.cuda.max_memory_reserved(device) / total_mem) if is_cuda else 0.0,
        "final_loss": last_loss,
        "wall_s": wall_s,
        "t_measure_start": t_measure_start,
        "t_measure_end": t_measure_end,
    }
    res.update(br)
    if br.get("step_ms"):
        # GPU-visible input stall share: idle gap between steps / (gap + busy phases)
        res["data_wait_frac"] = br.get("gap_frac", math.nan)
    if sampler is not None and getattr(sampler, "available", False):
        res.update({f"nvml_{k}": v for k, v in sampler.summary(t_measure_start, t_measure_end).items()})
    del step_model, model, opt, loader, it
    if is_cuda:
        torch.cuda.empty_cache()
    return res


def scorecard_inputs(res: dict[str, Any]) -> dict[str, float | None]:
    """Map a run_training() result onto the scorecard's expected keys."""
    mem_frac = res.get("nvml_mem_used_frac_max", res.get("mem_reserved_frac"))
    return {
        "gpu_util_mean": res.get("nvml_gpu_util_mean"),
        "mfu": res.get("mfu"),
        "data_wait_frac": res.get("data_wait_frac", res.get("data_wait_frac_host")),
        "h2d_frac": res.get("h2d_frac"),
        "mem_used_frac_max": mem_frac,
        "power_frac_of_limit_mean": res.get("nvml_power_frac_of_limit_mean"),
        "throttle_thermal_frac": res.get("nvml_throttle_thermal_frac"),
    }
