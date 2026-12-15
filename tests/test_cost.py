from datetime import datetime, timezone

import pytest

from gpu_opt import cost


def _rec(run, start_min, qty, usd=0.65, minutes=5):
    s = datetime(2026, 12, 9, 22, 0, tzinfo=timezone.utc).timestamp() + start_min * 60
    return {"job_run_id": run, "usage_quantity": qty, "usage_start_time": s, "usage_end_time": s + minutes * 60,
            "usd_per_dbu": usd}


def test_cost_per_million_and_breakeven():
    assert cost.cost_per_million_samples(1000, 3.6) == pytest.approx(1.0)
    # $2.50/h at 1000 img/s -> 3.6M img/h -> $0.694 per 1M
    assert cost.cost_per_million_samples(1000, 2.5) == pytest.approx(0.6944, rel=1e-3)
    assert cost.h100_breakeven_speedup(2.5, 7.0) == pytest.approx(2.8)


def test_gpu_family():
    assert cost.gpu_family("NVIDIA A10G") == "A10"
    assert cost.gpu_family("NVIDIA H100 80GB HBM3") == "H100"
    assert cost.gpu_family(None) is None and cost.gpu_family("cpu") is None


def test_dbu_per_gpu_hour_uses_full_buckets_and_iso_strings():
    recs = [_rec("1", 0, 0.087), _rec("1", 5, 0.3205), _rec("1", 10, 0.1)]
    assert cost.dbu_per_gpu_hour(recs) == pytest.approx(3.846, rel=1e-3)
    iso = [{"usage_quantity": "0.3205", "usage_start_time": "2026-12-09T22:15:00.000Z",
            "usage_end_time": "2026-12-09T22:20:00.000Z"}]
    assert cost.dbu_per_gpu_hour(iso) == pytest.approx(3.846, rel=1e-3)
    assert cost.dbu_per_gpu_hour([]) is None
    assert cost.dbu_per_gpu_hour([{"usage_quantity": None}]) is None


def test_measured_prices_prefers_current_run_then_most_recent():
    recs = [_rec("old", 0, 0.3205), _rec("new", 60, 0.33), _rec("h", 30, 1.0, usd=0.65), _rec("unknown", 0, 9.9)]
    run_gpu = {"old": "A10", "new": "A10", "h": "H100"}
    m = cost.measured_prices(recs, run_gpu)
    assert m["A10"]["job_run_id"] == "new"  # most recent
    assert m["A10"]["usd_per_hour"] == pytest.approx(0.33 * 12 * 0.65)
    assert m["H100"]["usd_per_hour"] == pytest.approx(12 * 0.65)
    assert "unknown" not in {v["job_run_id"] for v in m.values()}
    assert cost.measured_prices(recs, run_gpu, prefer_run_ids=["old"])["A10"]["job_run_id"] == "old"
    assert cost.measured_prices([], run_gpu) == {}


def test_resolve_price_precedence():
    assert cost.resolve_price("3", 2.5, 2.0) == (3.0, cost.SRC_USER)
    assert cost.resolve_price("", 2.5, 2.0) == (2.5, cost.SRC_MEASURED)
    assert cost.resolve_price(None, None, "7.0") == (7.0, cost.SRC_LIST)
    assert cost.resolve_price("abc", float("nan"), 0) == (None, None)


def test_cost_rows_labels_h100_as_projected():
    rows = cost.cost_rows(1000.0, (2.5, cost.SRC_MEASURED), (7.0, cost.SRC_LIST), {"typical": 3.0})
    a10, h100 = rows
    assert a10["basis"] == "MEASURED" and a10["price_source"] == cost.SRC_MEASURED
    assert a10["usd_per_1M_images"] == pytest.approx(0.6944, rel=1e-3)
    assert h100["basis"] == "PROJECTED" and "PROJECTED" in h100["scenario"]
    assert h100["img_per_s"] == 3000.0 and h100["price_source"] == cost.SRC_LIST
    assert h100["usd_per_1M_images"] == pytest.approx(7.0 / (3000 * 3600) * 1e6)
    none = cost.cost_rows(10.0, (None, None), (None, None), {})
    assert none[0]["usd_per_1M_images"] is None and none[0]["price_source"] is None
