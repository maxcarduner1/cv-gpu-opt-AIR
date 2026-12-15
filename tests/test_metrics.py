import math

import pytest

from gpu_opt import hw, metrics


def test_mfu_basic():
    # 125 TFLOP in 1 s on a 125 TFLOPS GPU = 100% MFU
    assert metrics.mfu(125e12, 1.0, 125.0) == pytest.approx(1.0)
    assert metrics.mfu(62.5e12, 1.0, 125.0) == pytest.approx(0.5)
    assert metrics.mfu(125e12, 1.0, 125.0, num_gpus=2) == pytest.approx(0.5)


def test_mfu_from_throughput_resnet50_a10():
    flops = metrics.training_flops_per_sample(metrics.RESNET50_FWD_FLOPS_224)
    assert flops == pytest.approx(24.6e9)
    # 1000 img/s * 24.6 GFLOP = 24.6 TFLOP/s -> 19.68% of 125 TF
    assert metrics.mfu_from_throughput(1000, flops, hw.A10, "bf16") == pytest.approx(0.1968)


@pytest.mark.parametrize("bad", [0, -1])
def test_invalid_inputs(bad):
    with pytest.raises(ValueError):
        metrics.mfu(1e12, bad, 125)
    with pytest.raises(ValueError):
        metrics.throughput(10, bad)


def test_percentile_and_mean():
    assert metrics.percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert metrics.percentile([5], 99) == 5
    assert math.isnan(metrics.percentile([], 50))
    assert metrics.mean([1.0, float("nan"), 3.0]) == 2.0


def test_step_breakdown():
    br = metrics.step_breakdown({"gap": [1, 1], "forward": [3, 3], "backward": [6, 6], "empty": []})
    assert br["step_ms"] == pytest.approx(10)
    assert br["gap_frac"] == pytest.approx(0.1)
    assert br["backward_frac"] == pytest.approx(0.6)
    assert "empty_ms" not in br


def test_decode_throttle():
    assert metrics.decode_throttle_reasons(0) == []
    assert set(metrics.decode_throttle_reasons(0x4 | 0x1)) == {"gpu_idle", "sw_power_cap"}


def test_summarize_nvml_samples():
    samples = [
        {
            "gpu_util": 100,
            "mem_used_mb": 20000,
            "mem_total_mb": 24000,
            "power_w": 140,
            "power_limit_w": 150,
            "sm_clock_mhz": 1695,
            "sm_clock_max_mhz": 1695,
            "throttle_mask": 0x4,
        },
        {
            "gpu_util": 80,
            "mem_used_mb": 18000,
            "mem_total_mb": 24000,
            "power_w": 120,
            "power_limit_w": 150,
            "sm_clock_mhz": 1500,
            "sm_clock_max_mhz": 1695,
            "throttle_mask": 0,
        },
    ]
    s = metrics.summarize_nvml_samples(samples)
    assert s["gpu_util_mean"] == 90
    assert s["gpu_util_frac_ge90"] == 0.5
    assert s["mem_used_frac_max"] == pytest.approx(20000 / 24000)
    assert s["power_frac_of_limit_mean"] == pytest.approx(130 / 150)
    assert s["throttle_power_frac"] == 0.5
    assert s["throttle_thermal_frac"] == 0
    assert metrics.summarize_nvml_samples([]) == {}


def test_hw_specs():
    assert hw.A10.peak_tflops("bf16") == 125.0
    assert hw.A10.peak_tflops("tf32") == 62.5
    with pytest.raises(ValueError):
        hw.A10.peak_tflops("fp8")
    assert hw.spec_for_device_name("NVIDIA H100 80GB HBM3") is hw.H100_SXM
    assert hw.spec_for_device_name("NVIDIA H100 PCIe") is hw.H100_PCIE
    assert hw.spec_for_device_name("NVIDIA A10") is hw.A10
    assert hw.spec_for_device_name("NVIDIA A10G") is hw.A10G
    assert hw.A10G.peak_tflops("bf16") == 70.0 and hw.A10G.tdp_w == 300.0
    assert hw.precision_key("bf16") == "bf16"
    assert hw.precision_key(None, tf32_enabled=True) == "tf32"
    assert hw.precision_key(None, tf32_enabled=False) == "fp32"
    assert hw.A10.ridge_point_flops_per_byte == pytest.approx(125e12 / 600e9)
