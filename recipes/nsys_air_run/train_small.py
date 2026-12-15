"""Short instrumented training run used by the nsys recipe (NVTX ranges show up on the timeline)."""

import torch

from gpu_opt.profiling import nvtx_range
from gpu_opt.workload import TrainConfig, build_loader, build_model


def main(steps: int = 30) -> None:
    cfg = TrainConfig(batch_size=128, num_workers=8, pin_memory=True, non_blocking=True, amp_dtype="bf16", channels_last=True)
    dev = torch.device("cuda")
    model = build_model(cfg).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
    it = iter(build_loader(cfg, length=cfg.batch_size * (steps + 2)))
    for step in range(steps):
        with nvtx_range(f"step_{step}"):
            with nvtx_range("data"):
                x, y = next(it)
                x = x.to(dev, non_blocking=True).contiguous(memory_format=torch.channels_last)
                y = y.to(dev, non_blocking=True)
            with nvtx_range("fwd_bwd"), torch.autocast("cuda", dtype=torch.bfloat16):
                loss = torch.nn.functional.cross_entropy(model(x), y)
                loss.backward()
            with nvtx_range("optimizer"):
                opt.step()
                opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    print("done, loss", float(loss))


if __name__ == "__main__":
    main()
