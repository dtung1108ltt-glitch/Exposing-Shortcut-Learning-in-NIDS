"""Automated verification tests for SHOR-4 / T03 raw data cleaning."""

from __future__ import annotations

import csv
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.t03_clean import CIC_NON_NUMERIC_COLS, LYCOS_NON_NUMERIC_COLS
from src.utils import PROJECT_ROOT

RESULTS_T03 = PROJECT_ROOT / "results" / "T03"


def test_t03_artifacts_exist() -> None:
    for fname in (
        "cleaning_log_summary.csv",
        "cleaning_log_by_file.csv",
        "cleaned_manifest.csv",
        "nan_inf_breakdown.json",
        "cleaning_report.md",
        "run_config.json",
    ):
        p = RESULTS_T03 / fname
        assert p.is_file(), f"Missing T03 artifact: {p}"
        assert p.stat().st_size > 0, f"Empty T03 artifact: {p}"


def test_step_log_arithmetic_consistency() -> None:
    with (RESULTS_T03 / "cleaning_log_summary.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8  # 4 steps x 2 datasets
    for r in rows:
        before = int(r["rows_before"])
        removed = int(r["rows_removed"])
        after = int(r["rows_after"])
        assert before - removed == after, f"Arithmetic mismatch in {r}"


def test_cic_empty_rows_gt_280k_verified() -> None:
    brk = json.loads((RESULTS_T03 / "nan_inf_breakdown.json").read_text(encoding="utf-8"))
    cic_empty = brk["CIC-IDS2017"]["totals"]["dropped_all_empty"]
    assert cic_empty > 280_000
    assert brk["CIC-IDS2017"]["empty_rows_gt_280k"] is True


def test_cleaned_parquet_zero_nan_zero_inf_and_stripped_cols() -> None:
    with (RESULTS_T03 / "cleaned_manifest.csv").open("r", encoding="utf-8", newline="") as f:
        manifest = list(csv.DictReader(f))
    assert len(manifest) == 13  # 8 CIC + 5 LYCOS

    for rec in manifest:
        pq_path = PROJECT_ROOT / rec["output_path"]
        assert pq_path.is_file()
        pf = pq.ParquetFile(pq_path)
        assert pf.metadata.num_rows == int(rec["rows_clean"])
        assert pf.metadata.row_group(0).column(0).compression.upper() == "ZSTD"

        df = pd.read_parquet(pq_path)
        # No leading/trailing whitespace in column names
        assert all(c == c.strip() for c in df.columns)
        # Zero NaN anywhere
        assert int(df.isna().sum().sum()) == 0
        # Zero +/-Infinity in all numeric columns
        non_num = CIC_NON_NUMERIC_COLS if rec["dataset"] == "CIC-IDS2017" else LYCOS_NON_NUMERIC_COLS
        for col in df.columns:
            if col in non_num:
                continue
            assert pd.api.types.is_numeric_dtype(df[col]), f"Non-numeric feature col {col} in {pq_path.name}"
            assert not np.isinf(df[col].to_numpy(dtype=np.float64, copy=False)).any(), (
                f"Residual Inf in {pq_path.name}:{col}"
            )


def test_disk_budget_after_t03() -> None:
    cfg = json.loads((RESULTS_T03 / "run_config.json").read_text(encoding="utf-8"))
    disk = cfg["extra"]["disk_and_ram"]
    assert disk["within_10gb_budget"] is True
    assert disk["above_20gb_floor"] is True
    assert isinstance(disk["peak_ram_mb"], (int, float)) and disk["peak_ram_mb"] > 0
