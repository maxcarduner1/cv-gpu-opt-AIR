"""Probe pure helpers + import-safety of GPU modules on a machine without torch/NVML."""

import importlib

import pytest

from gpu_opt import probe

PACKAGES = """Package: nsight-systems-cli-2026.5.1
Version: 2026.5.1.161-3889610
Filename: NsightSystems-linux-cli-public-2026.5.1.161-3889610.deb

Package: nsight-systems-cli-2026.6.1
Version: 2026.6.1.251-39333969
Filename: NsightSystems-linux-cli-public-2026.6.1.251-39333969.deb

Package: nsight-systems-cli
Version: 2026.6.1.251
Filename: nsight-systems-cli.deb
"""


def test_classify_permission_blocked():
    out = "==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters"
    assert probe.classify_profiler_output(out, 1)[0] == probe.CANT
    assert probe.classify_profiler_output("CUPTI_ERROR_INSUFFICIENT_PRIVILEGES", 0)[0] == probe.CANT


def test_classify_other():
    assert probe.classify_profiler_output("all good", 0)[0] == probe.CAN
    assert probe.classify_profiler_output("", None)[0] == probe.UNKNOWN
    assert probe.classify_profiler_output("boom", 3)[0] == probe.PARTIAL
    assert probe.classify_profiler_output("No such file", 127)[0] == probe.CANT


def test_pick_latest_package():
    pkg, fn = probe.pick_latest_package(PACKAGES, r"^nsight-systems-cli-\d")
    assert pkg == "nsight-systems-cli-2026.6.1"
    assert fn.endswith("251-39333969.deb")
    assert probe.pick_latest_package(PACKAGES, r"^nothing") is None


def test_parse_kv_lines():
    kv = probe.parse_kv_lines("RmProfilingAdminOnly: 1\nFoo: bar: baz\nnoval")
    assert kv == {"RmProfilingAdminOnly": "1", "Foo": "bar: baz"}


def test_run_cmd_failsafe():
    rc, out = probe.run_cmd(["definitely-not-a-real-binary-xyz"], timeout=5)
    assert rc == 127
    rc, out = probe.run_cmd("sleep 5", timeout=1)
    assert rc is None and "TIMEOUT" in out


def test_probe_never_raises():
    # Without torch/pynvml (CI laptop) these must return CAN'T rows, not raise.
    for fn in (probe.probe_nvml, probe.probe_privileges, probe.probe_driver_proc):
        rows = fn()
        assert rows and all(isinstance(r, probe.ProbeResult) for r in rows)


@pytest.mark.parametrize(
    "mod",
    ["gpu_opt.workload", "gpu_opt.inference", "gpu_opt.profiling", "gpu_opt.nvml_sampler", "gpu_opt.mlflow_utils", "gpu_opt.uc"],
)
def test_gpu_modules_import_without_torch(mod):
    importlib.import_module(mod)


def test_nvml_sampler_failsafe_without_nvml():
    from gpu_opt.nvml_sampler import NvmlSampler

    s = NvmlSampler(interval_s=0.01).start()
    s.stop()
    if not s.available:
        assert s.summary() == {} and s.latest() == {}


def test_trainconfig_params():
    from gpu_opt.workload import TrainConfig, scorecard_inputs

    p = TrainConfig(amp_dtype=None).as_params()
    assert p["amp_dtype"] == "None" and "extra" not in p
    si = scorecard_inputs({"mfu": 0.3, "nvml_gpu_util_mean": 95, "gap_frac": 0.02, "data_wait_frac": 0.02})
    assert si["mfu"] == 0.3 and si["gpu_util_mean"] == 95 and si["data_wait_frac"] == 0.02


def test_cupti_counter_classifier_requires_values():
    assert probe.classify_cupti_counter_output("COUNTER_EVENTS 14", 0)[0] == probe.PARTIAL
    assert probe.classify_cupti_counter_output("COUNTER_VALUES_FOUND none", 0)[0] == probe.CANT
    assert probe.classify_cupti_counter_output("COUNTER_VALUES_FOUND sm__inst_executed", 0)[0] == probe.CAN
    assert probe.classify_cupti_counter_output("CUPTI_ERROR_INSUFFICIENT_PRIVILEGES", 1)[0] == probe.CANT


def test_decode_capabilities():
    # CapEff of a default Docker container (no CAP_SYS_ADMIN / CAP_PERFMON)
    caps = probe.decode_capabilities("CapEff:\t00000000a80425fb\n")
    assert caps["CAP_SYS_ADMIN"] is False and caps["CAP_PERFMON"] is False
    full = probe.decode_capabilities("CapEff:\t000001ffffffffff\n")
    assert full["CAP_SYS_ADMIN"] and full["CAP_PERFMON"]
    assert probe.decode_capabilities("")["CAP_SYS_ADMIN"] is False


def test_loopback_probe_runs():
    rows = probe.probe_loopback_ports()
    assert len(rows) == 3


def test_nvml_sampler_is_keyword_only():
    from gpu_opt.nvml_sampler import NvmlSampler

    with pytest.raises(TypeError):
        NvmlSampler(0.25)  # positional would previously have been taken as device_index
    s = NvmlSampler(interval_s=0.25, device_index=0)
    assert s.interval_s == 0.25 and s.device_index == 0


def test_nvml_sampler_context_manager_stops_on_error():
    from gpu_opt.nvml_sampler import NvmlSampler

    s = NvmlSampler(interval_s=0.01)
    with pytest.raises(RuntimeError):
        with s:
            raise RuntimeError("boom")
    assert s._stop.is_set()
    assert s._thread is None or not s._thread.is_alive()


def test_no_positional_nvml_sampler_calls_in_repo():
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parents[1]
    files = [*root.glob("src/**/*.py"), *root.glob("recipes/**/*.py"), root / "README.md"]
    bad = [
        f"{f.name}: {m.group(0)}"
        for f in files
        for m in re.finditer(r"NvmlSampler\((?!\)|\*|interval_s=|device_index=|max_samples=)[^)]*\)", f.read_text())
    ]
    bad = [b for b in bad if "def " not in b]
    assert not bad, bad
