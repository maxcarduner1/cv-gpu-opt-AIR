"""Databricks source-format notebooks: every MAGIC cell must begin its own cell (else it's parsed as Python)."""

import pathlib

import pytest

NB_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "notebooks"
NOTEBOOKS = sorted(NB_DIR.glob("*.py"))


@pytest.mark.parametrize("nb", NOTEBOOKS, ids=lambda p: p.name)
def test_magic_cells_are_whole_cells(nb):
    text = nb.read_text()
    assert text.startswith("# Databricks notebook source")
    for i, cell in enumerate(text.split("# COMMAND ----------")):
        lines = [ln for ln in cell.strip().splitlines() if ln.strip()]
        if not lines:
            continue
        magic = [ln.startswith("# MAGIC") for ln in lines]
        if any(magic) and not all(magic):
            # allowed: notebook header line in cell 0
            body = [ln for ln in lines if ln != "# Databricks notebook source"]
            assert all(ln.startswith("# MAGIC") for ln in body), f"{nb.name} cell {i} mixes MAGIC and code"
