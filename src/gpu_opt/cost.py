"""Cost math for the A10 vs H100 table in 04 (pure python, unit-tested; no Spark).

Price resolution per GPU type, highest precedence first:

1. ``user input``                  -- the ``a10_usd_per_hour`` / ``h100_usd_per_hour`` widgets (blank by default)
2. ``measured (system.billing)``   -- this pipeline's own serverless GPU usage: DBUs per GPU-hour from
                                      ``system.billing.usage`` x the $/DBU list price from ``system.billing.list_prices``
3. ``list price``                  -- bundle variables ``a10_usd_per_hour`` / ``h100_usd_per_hour`` (public on-demand
                                      AI Runtime list prices)

All of these are *list* prices; contracted discounts differ.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any

from .scorecard import cost_per_million_samples, h100_breakeven_speedup

SRC_USER = "user input"
SRC_MEASURED = "measured (system.billing)"
SRC_LIST = "list price"

__all__ = [
    "SRC_LIST", "SRC_MEASURED", "SRC_USER", "cost_per_million_samples", "h100_breakeven_speedup", "gpu_family",
    "dbu_per_gpu_hour", "measured_prices", "resolve_price", "cost_rows",
]


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _ts(v: Any) -> float | None:
    """Epoch seconds from a datetime / ISO string / number."""
    if isinstance(v, datetime):
        return v.timestamp()
    if isinstance(v, str):
        try:
            return datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return _num(v)


def gpu_family(device_name: str | None) -> str | None:
    """'NVIDIA A10G' -> 'A10', 'NVIDIA H100 80GB HBM3' -> 'H100'; None if unknown."""
    n = (device_name or "").upper()
    for fam in ("H100", "H200", "B200", "B300", "A100", "A10"):
        if fam in n:
            return fam
    return None


def dbu_per_gpu_hour(records: Iterable[Mapping[str, Any]]) -> float | None:
    """Hourly DBU rate of one GPU from billing records (usage_quantity over [usage_start_time, usage_end_time]).

    Billing emits one record per compute per 5-min bucket; buckets where the GPU was up for only part of the
    window carry less. The fully-occupied buckets give the hourly rate, so take the max per-record rate.
    Assumes 1-GPU accelerators (one record = one GPU).
    """
    rates = []
    for r in records:
        q, s, e = _num(r.get("usage_quantity")), _ts(r.get("usage_start_time")), _ts(r.get("usage_end_time"))
        if q is not None and s is not None and e is not None and e > s and q > 0:
            rates.append(q / ((e - s) / 3600.0))
    return max(rates) if rates else None


def measured_prices(
    records: Sequence[Mapping[str, Any]],
    run_gpu: Mapping[str, str | None],
    prefer_run_ids: Sequence[str] = (),
) -> dict[str, dict[str, Any]]:
    """Effective $/GPU-hour per GPU family from billing records of this pipeline's job runs.

    ``records``: rows with job_run_id, usage_quantity, usage_start_time, usage_end_time, usd_per_dbu.
    ``run_gpu``: job_run_id -> GPU family (from the MLflow runs of that pipeline run).
    Uses the first run in ``prefer_run_ids`` (e.g. the current run) that has billing data, else the most recent
    run with data. Returns {family: {usd_per_hour, dbu_per_gpu_hour, usd_per_dbu, job_run_id}}.
    """
    by_run: dict[str, list[Mapping[str, Any]]] = {}
    for r in records:
        rid = str(r.get("job_run_id") or "")
        if rid and run_gpu.get(rid):
            by_run.setdefault(rid, []).append(r)

    def last_ts(rid: str) -> float:
        return max((_ts(x.get("usage_end_time")) or 0.0) for x in by_run[rid])

    order = [str(p) for p in prefer_run_ids if str(p) in by_run]
    order += sorted((r for r in by_run if r not in order), key=last_ts, reverse=True)
    out: dict[str, dict[str, Any]] = {}
    for rid in order:
        fam = run_gpu[rid]
        if fam in out:
            continue
        rate = dbu_per_gpu_hour(by_run[rid])
        prices = [p for p in (_num(x.get("usd_per_dbu")) for x in by_run[rid]) if p]
        if rate and prices:
            usd_per_dbu = max(set(prices), key=prices.count)  # modal $/DBU over the run
            out[fam] = {"usd_per_hour": rate * usd_per_dbu, "dbu_per_gpu_hour": rate, "usd_per_dbu": usd_per_dbu,
                        "job_run_id": rid}
    return out


def resolve_price(user: Any = None, measured: Any = None, list_price: Any = None) -> tuple[float | None, str | None]:
    """(price, source) with precedence user input > measured > list price; (None, None) if none usable."""
    for val, src in ((user, SRC_USER), (measured, SRC_MEASURED), (list_price, SRC_LIST)):
        v = _num(val)
        if v is not None and v > 0:
            return v, src
    return None, None


def cost_rows(
    a10_img_per_s: float,
    a10_price: tuple[float | None, str | None],
    h100_price: tuple[float | None, str | None],
    h100_speedups: Mapping[str, float],
) -> list[dict[str, Any]]:
    """Cost table: one MEASURED A10 row + PROJECTED H100 rows (A10 measured throughput x speedup scenario)."""
    rows = []

    def row(scenario: str, basis: str, tp: float, price: tuple[float | None, str | None]) -> dict[str, Any]:
        p, src = price
        return {
            "scenario": scenario,
            "basis": basis,
            "img_per_s": tp,
            "usd_per_hour": p,
            "price_source": src,
            "usd_per_1M_images": cost_per_million_samples(tp, p) if p else None,
            "hours_per_100M_images": 1e8 / tp / 3600 if tp > 0 else None,
        }

    rows.append(row("A10 (measured best)", "MEASURED", a10_img_per_s, a10_price))
    for name, x in h100_speedups.items():
        rows.append(row(f"H100 PROJECTED: {name} ({x:.1f}x A10)", "PROJECTED", a10_img_per_s * x, h100_price))
    return rows
