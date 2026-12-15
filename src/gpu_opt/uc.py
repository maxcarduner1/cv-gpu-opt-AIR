"""Unity Catalog helpers (schema / volume bootstrap, Delta writes) for notebooks."""

from __future__ import annotations

import os


def fq(catalog: str, schema: str, name: str) -> str:
    return f"`{catalog}`.`{schema}`.`{name}`"


def volume_path(catalog: str, schema: str, volume: str, *parts: str) -> str:
    return os.path.join("/Volumes", catalog, schema, volume, *parts)


def ensure_uc(spark, catalog: str, schema: str, volume: str, create_schema: bool = False) -> dict:
    """Idempotently create the managed artifacts volume in an EXISTING schema. Never raises.

    The schema (e.g. ``main.cv_gpu_opt``) is pre-existing and only referenced, never
    created or managed by the bundle (``bundle destroy`` must not drop it; dev mode would also
    prefix bundle-managed UC names). Set ``create_schema=True`` only for a brand-new environment.
    """
    status = {}
    stmts = []
    if create_schema:
        stmts.append(("schema", f"CREATE SCHEMA IF NOT EXISTS `{catalog}`.`{schema}`"))
    for label, sql in stmts + [
        ("volume", f"CREATE VOLUME IF NOT EXISTS `{catalog}`.`{schema}`.`{volume}` COMMENT 'profiler traces + artifacts'"),
    ]:
        try:
            spark.sql(sql)
            status[label] = "ok"
        except Exception as e:  # noqa: BLE001
            status[label] = f"error: {type(e).__name__}: {str(e)[:300]}"
    return status


def write_delta(spark, pdf, table_fqn: str, mode: str = "append") -> None:
    """Write a pandas DataFrame to Delta (schema merge on append)."""
    sdf = spark.createDataFrame(pdf)
    w = sdf.write.format("delta").mode(mode)
    if mode == "append":
        w = w.option("mergeSchema", "true")
    else:
        w = w.option("overwriteSchema", "true")
    w.saveAsTable(table_fqn)
