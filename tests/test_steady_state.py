import math

import pytest

from gpu_opt import steady_state as ss


def _samples(pairs):
    return [{"ts": t, "gpu_util": u} for t, u in pairs]


def test_normalize_windows_merges_sorts_and_drops_invalid():
    ws = ss.normalize_windows([(5, 6), (0, 2), (1, 3), (None, 4), (7, 6), (float("nan"), 9)])
    assert ws == [(0.0, 3.0), (5.0, 6.0)]
    assert ss.total_seconds([(0, 2), (1, 3), (5, 6)]) == pytest.approx(4.0)


def test_slice_samples_inclusive_bounds_multiple_windows():
    s = _samples([(0, 0), (1, 100), (2, 100), (3, 0), (4, 50), (5, 0)])
    got = ss.slice_samples(s, [(1, 2), (4, 4)])
    assert [r["ts"] for r in got] == [1, 2, 4]
    assert ss.slice_samples(s, []) == []


def test_steady_state_excludes_setup_samples():
    # 10 s of setup at 0 %, then a 10 s timed window at 100 %, then 5 s of logging at 0 %.
    s = _samples([(t, 0) for t in range(0, 10)] + [(t, 100) for t in range(10, 21)] + [(t, 0) for t in range(21, 26)])
    m = ss.steady_state_metrics(s, [(10, 20)], run_seconds=25.0, gap_frac=0.001)
    assert m["steady_state/gpu_util_mean"] == 100
    assert m["steady_state/gpu_util_p50"] == 100
    assert m["steady_state/gpu_util_p05"] == 100
    assert m["steady_state/timed_seconds"] == 10
    assert m["steady_state/run_seconds"] == 25
    assert m["steady_state/wall_clock_share_timed"] == pytest.approx(0.4)
    assert m["steady_state/gap_frac"] == pytest.approx(0.001)
    assert m["steady_state/n_samples"] == 11
    # whole-run mean for contrast: what the System-metrics tab would show
    whole = sum(r["gpu_util"] for r in s) / len(s)
    assert whole < 50


def test_steady_state_p05_sees_dips_and_handles_missing():
    s = _samples([(t, 100) for t in range(19)] + [(19, 0)])
    m = ss.steady_state_metrics(s, [(0, 19)])
    assert m["steady_state/gpu_util_p05"] < 100
    assert "steady_state/run_seconds" not in m and "steady_state/gap_frac" not in m
    empty = ss.steady_state_metrics([], [(0, 1)], run_seconds=2)
    assert empty["steady_state/n_samples"] == 0 and "steady_state/gpu_util_mean" not in empty
    assert empty["steady_state/wall_clock_share_timed"] == pytest.approx(0.5)


def test_wall_clock_share_edge_cases():
    assert ss.wall_clock_share(3, 10) == pytest.approx(0.3)
    assert ss.wall_clock_share(12, 10) == 1.0
    assert math.isnan(ss.wall_clock_share(1, 0))
    assert math.isnan(ss.wall_clock_share(None, 10))


def test_time_weighted_mean():
    assert ss.time_weighted_mean([100, 50], [3, 1]) == pytest.approx(87.5)
    assert ss.time_weighted_mean([100, None, float("nan")], [1, 5, 5]) == pytest.approx(100)
    assert math.isnan(ss.time_weighted_mean([1.0], [0.0]))


def test_aggregate_runs_time_weighted_and_parent_share():
    rungs = [
        {"steady_state/gpu_util_mean": 60, "steady_state/gpu_util_p05": 20, "steady_state/timed_seconds": 30,
         "steady_state/gap_frac": 0.4},
        {"steady_state/gpu_util_mean": 100, "steady_state/gpu_util_p05": 100, "steady_state/timed_seconds": 10,
         "steady_state/gap_frac": 0.0},
        {"name": "failed rung without metrics"},
    ]
    a = ss.aggregate_runs(rungs, parent_run_seconds=100)
    assert a["steady_state/gpu_util_mean"] == pytest.approx(70)
    assert a["steady_state/gap_frac"] == pytest.approx(0.3)
    assert a["steady_state/gpu_util_p05_min"] == 20
    assert a["steady_state/timed_seconds"] == 40
    assert a["steady_state/n_runs"] == 2
    assert a["steady_state/wall_clock_share_timed"] == pytest.approx(0.4)
    # no pooled samples -> documented fallback: timed-weighted average of rung percentiles
    assert a["steady_state/gpu_util_p05"] == pytest.approx((20 * 30 + 100 * 10) / 40)
    assert a["steady_state/percentiles_pooled"] == 0.0
    empty = ss.aggregate_runs([])
    assert empty["steady_state/timed_seconds"] == 0.0 and empty["steady_state/n_runs"] == 0.0
    assert "steady_state/gpu_util_mean" not in empty


def test_pooled_percentiles_are_exact_not_averaged():
    # rung A: 10 samples at 0..90 step 10 ; rung B: 10 samples all 100
    a_s = _samples([(i, 10 * i) for i in range(10)])
    b_s = _samples([(100 + i, 100) for i in range(10)])
    rung_a = ss.steady_state_metrics(a_s, [(0, 9)])
    rung_b = ss.steady_state_metrics(b_s, [(100, 109)])
    agg = ss.aggregate_runs([rung_a, rung_b], pooled_samples=a_s + b_s)
    pooled = sorted([10 * i for i in range(10)] + [100] * 10)
    from gpu_opt.metrics import percentile
    assert agg["steady_state/gpu_util_p50"] == pytest.approx(percentile(pooled, 50))  # = 95.0
    assert agg["steady_state/gpu_util_p50"] == pytest.approx(95.0)
    assert agg["steady_state/gpu_util_p05"] == pytest.approx(percentile(pooled, 5))  # = 9.5
    assert agg["steady_state/gpu_util_p05"] == pytest.approx(9.5)
    # an average of the rung percentiles would be different: p50 (45+100)/2 = 72.5
    assert (rung_a["steady_state/gpu_util_p50"] + rung_b["steady_state/gpu_util_p50"]) / 2 == pytest.approx(72.5)
    assert agg["steady_state/percentiles_pooled"] == 1.0
    assert agg["steady_state/n_samples"] == 20


PARENT_CONTRACT = {
    "steady_state/gpu_util_mean", "steady_state/gpu_util_p50", "steady_state/gpu_util_p05", "steady_state/gap_frac",
    "steady_state/timed_seconds", "steady_state/run_seconds", "steady_state/wall_clock_share_timed",
    "steady_state/gpu_util_mean_excl_baseline", "steady_state/gpu_util_p05_min",
}


def test_parent_aggregate_full_contract_and_excl_baseline():
    r0_s = _samples([(i, 40) for i in range(0, 31)])  # 30 s baseline at 40 %
    r1_s = _samples([(i, 100) for i in range(100, 111)])  # 10 s rung at 100 %
    rungs = []
    for name, s, w, gap in (("r0_baseline", r0_s, (0, 30), 0.5), ("r1_dataloader", r1_s, (100, 110), 0.0)):
        rungs.append({"name": name, "steady_state": ss.steady_state_metrics(s, [w], run_seconds=60, gap_frac=gap),
                      "window_samples": ss.slice_samples(s, [w])})
    p = ss.parent_aggregate(rungs, parent_run_seconds=200.0, baseline_name="r0_baseline")
    assert PARENT_CONTRACT <= set(p), PARENT_CONTRACT - set(p)
    assert p["steady_state/gpu_util_mean"] == pytest.approx((40 * 30 + 100 * 10) / 40)  # 55
    assert p["steady_state/gpu_util_mean_excl_baseline"] == pytest.approx(100)
    assert p["steady_state/gap_frac_excl_baseline"] == pytest.approx(0.0)
    assert p["steady_state/gap_frac"] == pytest.approx(0.5 * 30 / 40)
    assert p["steady_state/gpu_util_p50"] == 40 and p["steady_state/gpu_util_p05"] == 40  # 31 of 42 samples at 40
    assert p["steady_state/gpu_util_p05_min"] == 40
    assert p["steady_state/timed_seconds"] == 40 and p["steady_state/run_seconds"] == 200
    assert p["steady_state/wall_clock_share_timed"] == pytest.approx(0.2)
    assert p["steady_state/percentiles_pooled"] == 1.0
    # without window samples it still emits the contract keys (weighted-average fallback for percentiles)
    for r in rungs:
        r.pop("window_samples")
    p2 = ss.parent_aggregate(rungs, parent_run_seconds=200.0, baseline_name="r0_baseline")
    assert PARENT_CONTRACT <= set(p2) and p2["steady_state/percentiles_pooled"] == 0.0


def test_window_params():
    p = ss.window_params([(20.5, 30), (1700000000.1234, 1700000005)])
    assert p["steady_state.n_windows"] == "2"
    assert p["steady_state.window_start_epoch_s"] == "20.500"
    assert p["steady_state.window_end_epoch_s"] == "1700000005.000"
    assert ss.window_params([]) == {}


@pytest.mark.parametrize("pooled", [[], [{"ts": 1.0}], [{"ts": 1.0, "gpu_util": None}]], ids=["empty", "no_util", "none"])
def test_percentiles_pooled_only_when_a_pooled_sample_exists(pooled):
    """An empty / unusable pooled list must not claim exact pooled percentiles: fall back and flag 0."""
    r_a = ss.steady_state_metrics(_samples([(t, 20) for t in range(0, 31)]), [(0, 30)], gap_frac=0.5)
    r_b = ss.steady_state_metrics(_samples([(t, 100) for t in range(100, 111)]), [(100, 110)], gap_frac=0.0)
    a = ss.aggregate_runs([r_a, r_b], pooled_samples=pooled)
    assert a["steady_state/percentiles_pooled"] == 0.0
    assert a["steady_state/gpu_util_p50"] == pytest.approx((20 * 30 + 100 * 10) / 40)
    assert "steady_state/n_samples" not in a
    # parent_aggregate: rungs that all carry window_samples, but every list is empty
    rungs = [{"name": "r0", "steady_state": r_a, "window_samples": []}, {"name": "r1", "steady_state": r_b,
                                                                         "window_samples": []}]
    p = ss.parent_aggregate(rungs, parent_run_seconds=100.0, baseline_name="r0")
    assert p["steady_state/percentiles_pooled"] == 0.0
    assert PARENT_CONTRACT <= set(p)
