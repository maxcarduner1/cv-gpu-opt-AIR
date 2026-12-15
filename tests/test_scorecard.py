import pytest

from gpu_opt import scorecard as sc

SATURATED = {
    "gpu_util_mean": 98,
    "mfu": 0.45,
    "data_wait_frac": 0.01,
    "h2d_frac": 0.02,
    "mem_used_frac_max": 0.85,
    "power_frac_of_limit_mean": 0.93,
    "throttle_thermal_frac": 0.0,
}

STARVED = {
    "gpu_util_mean": 55,
    "mfu": 0.08,
    "data_wait_frac": 0.45,
    "h2d_frac": 0.20,
    "mem_used_frac_max": 0.25,
    "power_frac_of_limit_mean": 0.45,
}


def _by(checks):
    return {c.name: c.status for c in checks}


def test_saturated_is_ready():
    checks = sc.evaluate(SATURATED)
    assert all(c.status == sc.PASS for c in checks)
    assert sc.decide(checks)["verdict"] == "READY_FOR_H100"


def test_starved_fix_first():
    checks = sc.evaluate(STARVED)
    by = _by(checks)
    assert by["input_pipeline"] == sc.FAIL
    assert by["gpu_busy"] == sc.FAIL
    assert "no_thermal_throttle" not in by  # not provided -> not evaluated
    d = sc.decide(checks)
    assert d["verdict"] == "FIX_FIRST"
    assert "input_pipeline" in d["fails"]


def test_warn_band_and_tune_then_scale():
    m = dict(SATURATED, mfu=0.25, mem_used_frac_max=0.5)
    checks = sc.evaluate(m)
    by = _by(checks)
    assert by["mfu"] == sc.WARN
    assert by["memory_headroom"] == sc.WARN
    assert sc.decide(checks)["verdict"] == "TUNE_THEN_SCALE"


def test_mfu_warn_with_full_memory_is_tune_not_ready():
    checks = sc.evaluate(dict(SATURATED, mfu=0.30, power_frac_of_limit_mean=0.77))
    assert sc.decide(checks)["verdict"] == "TUNE_THEN_SCALE"


def test_power_warn_only_is_ready():
    checks = sc.evaluate(dict(SATURATED, power_frac_of_limit_mean=0.7))
    d = sc.decide(checks)
    assert d["verdict"] == "READY_FOR_H100" and "power_draw" in d["reason"]


def test_missing_values_are_na():
    checks = sc.evaluate({"gpu_util_mean": None, "mfu": float("nan")})
    by = _by(checks)
    assert by["gpu_busy"] == sc.NA and by["mfu"] == sc.NA


def test_lower_is_better_boundaries():
    t = sc.Thresholds()
    assert _by(sc.evaluate({"data_wait_frac": t.data_wait_frac_pass}))["input_pipeline"] == sc.PASS
    assert _by(sc.evaluate({"data_wait_frac": t.data_wait_frac_warn}))["input_pipeline"] == sc.WARN
    assert _by(sc.evaluate({"data_wait_frac": t.data_wait_frac_warn + 0.01}))["input_pipeline"] == sc.FAIL


def test_cost_helpers():
    # 1000 img/s at $3.6/h -> 3.6M img/h -> $1 per 1M images
    assert sc.cost_per_million_samples(1000, 3.6) == pytest.approx(1.0)
    assert sc.cost_per_million_samples(0, 3.6) == float("inf")
    assert sc.h100_breakeven_speedup(2.0, 10.0) == pytest.approx(5.0)
    with pytest.raises(ValueError):
        sc.h100_breakeven_speedup(0, 1)


def test_checks_to_rows():
    rows = sc.checks_to_rows("r0", sc.evaluate(SATURATED))
    assert rows[0]["run_name"] == "r0" and {"name", "status", "value"} <= rows[0].keys()
