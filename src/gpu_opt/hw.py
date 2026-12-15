"""GPU hardware peak specs used for MFU / roofline estimates.

All numbers are *dense* (no 2:4 sparsity) vendor peak figures. Real kernels never hit
100% of these; well-tuned CNN training typically lands at 30-60% MFU on tensor cores.

Sources
-------
* NVIDIA A10 datasheet:
  https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a10/pdf/a10-datasheet.pdf
  FP32 31.2 TF | TF32 tensor 62.5 TF (125 sparse) | BF16/FP16 tensor 125 TF (250 sparse)
  INT8 250 TOPS | 24 GB GDDR6 @ 600 GB/s | 150 W max TDP | 72 SMs (GA102), sm_86.
* NVIDIA H100 datasheet / Hopper whitepaper:
  https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet
  H100 SXM: FP32 67 TF | TF32 494.7 TF dense (989 sparse) | BF16/FP16 989.4 TF dense
  (1979 sparse) | FP8 1979 TF dense | 80 GB HBM3 @ 3.35 TB/s | up to 700 W | 132 SMs, sm_90.
  H100 PCIe: FP32 51 TF | BF16 756 TF dense | 2.0 TB/s | 350 W.

Note: the A10 uses GDDR6 (not HBM). Databricks serverless GPU "A10" is an **A10G** (see A10G below).
Which H100 form factor backs serverless GPU is not documented;
check ``nvidia-smi --query-gpu=name,power.max_limit`` (700 W => SXM).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GpuSpec:
    name: str
    fp32_tflops: float
    tf32_tflops: float
    bf16_tflops: float
    fp16_tflops: float
    fp8_tflops: float | None
    mem_gb: float
    mem_bw_gbs: float
    tdp_w: float
    sm_count: int
    compute_capability: str

    def peak_tflops(self, precision: str) -> float:
        """Dense peak TFLOPS for a precision key: fp32 | tf32 | bf16 | fp16 | fp8."""
        p = precision.lower()
        table = {
            "fp32": self.fp32_tflops,
            "tf32": self.tf32_tflops,
            "bf16": self.bf16_tflops,
            "fp16": self.fp16_tflops,
            "fp8": self.fp8_tflops,
        }
        if p not in table or table[p] is None:
            raise ValueError(f"Unknown/unsupported precision {precision!r} for {self.name}")
        return float(table[p])

    @property
    def ridge_point_flops_per_byte(self) -> float:
        """Arithmetic intensity (FLOP/byte) where BF16 tensor compute == memory bound."""
        return (self.bf16_tflops * 1e12) / (self.mem_bw_gbs * 1e9)


A10 = GpuSpec(
    name="NVIDIA A10",
    fp32_tflops=31.2,
    tf32_tflops=62.5,
    bf16_tflops=125.0,
    fp16_tflops=125.0,
    fp8_tflops=None,
    mem_gb=24.0,
    mem_bw_gbs=600.0,
    tdp_w=150.0,
    sm_count=72,
    compute_capability="8.6",
)

# NVIDIA A10G = the AWS variant (g5 instances) and what Databricks serverless GPU "A10" reports
# (verified by 00_probe: "NVIDIA A10G", 80 SMs, max SM clock 1710 MHz, 300 W power limit, 23028 MiB).
# NVIDIA publishes no A10G datasheet. Tensor figures are commonly cited estimates (~70 TF dense
# FP16/BF16, 140 with sparsity; ~35 TF TF32) -- treat MFU against them as approximate.
A10G = GpuSpec(
    name="NVIDIA A10G",
    fp32_tflops=31.2,
    tf32_tflops=35.0,
    bf16_tflops=70.0,
    fp16_tflops=70.0,
    fp8_tflops=None,
    mem_gb=24.0,
    mem_bw_gbs=600.0,
    tdp_w=300.0,
    sm_count=80,
    compute_capability="8.6",
)

H100_SXM = GpuSpec(
    name="NVIDIA H100 80GB HBM3 (SXM)",
    fp32_tflops=67.0,
    tf32_tflops=494.7,
    bf16_tflops=989.4,
    fp16_tflops=989.4,
    fp8_tflops=1978.9,
    mem_gb=80.0,
    mem_bw_gbs=3350.0,
    tdp_w=700.0,
    sm_count=132,
    compute_capability="9.0",
)

H100_PCIE = GpuSpec(
    name="NVIDIA H100 PCIe",
    fp32_tflops=51.0,
    tf32_tflops=378.0,
    bf16_tflops=756.0,
    fp16_tflops=756.0,
    fp8_tflops=1513.0,
    mem_gb=80.0,
    mem_bw_gbs=2000.0,
    tdp_w=350.0,
    sm_count=114,
    compute_capability="9.0",
)

KNOWN_GPUS = {"A10": A10, "A10G": A10G, "H100": H100_SXM, "H100_SXM": H100_SXM, "H100_PCIE": H100_PCIE}


def spec_for_device_name(device_name: str | None) -> GpuSpec:
    """Map a CUDA device name (``torch.cuda.get_device_name()``) to a spec. Defaults to A10."""
    n = (device_name or "").upper()
    if "H100" in n:
        return H100_PCIE if "PCIE" in n else H100_SXM
    if "A10G" in n:
        return A10G
    return A10


def precision_key(amp_dtype: str | None, tf32_enabled: bool = True) -> str:
    """Which peak applies to a run.

    * AMP bf16/fp16 -> tensor-core half-precision peak.
    * fp32 with TF32 allowed (PyTorch default for cuDNN convs on Ampere+) -> TF32 peak.
    * fp32 strict -> FP32 CUDA-core peak.
    """
    if amp_dtype in ("bf16", "bfloat16"):
        return "bf16"
    if amp_dtype in ("fp16", "float16"):
        return "fp16"
    return "tf32" if tf32_enabled else "fp32"
