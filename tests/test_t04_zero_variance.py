"""Automated verification tests for SHOR-5 / T04 zero-variance feature removal."""

from __future__ import annotations

import csv
import json

import pyarrow.parquet as pq

from src.t03_clean import CIC_NON_NUMERIC_COLS, LYCOS_NON_NUMERIC_COLS
from src.t04_zero_variance import compute_dataset_variances
from src.utils import PROJECT_ROOT

RESULTS_T04 = PROJECT_ROOT / "results" / "T04"


def test_t04_artifacts_exist() -> None:
    for fname in (
        "column_variance_cic.csv",
        "column_variance_lycos.csv",
        "zero_variance_summary.json",
        "zero_variance_report.md",
        "t04_manifest.csv",
        "run_config.json",
    ):
        p = RESULTS_T04 / fname
        assert p.is_file(), f"Missing T04 artifact: {p}"
        assert p.stat().st_size > 0, f"Empty T04 artifact: {p}"


def test_t04_zero_variance_eliminated_completely() -> None:
    summary = json.loads((RESULTS_T04 / "zero_variance_summary.json").read_text(encoding="utf-8"))
    assert summary["CIC-IDS2017"]["post_check_zero_var_count"] == 0
    assert summary["LYCOS-IDS2017"]["post_check_zero_var_count"] == 0

    cic_recheck = compute_dataset_variances(
        "CIC-IDS2017",
        PROJECT_ROOT / "data" / "processed" / "t04_no_zero_var" / "cicids2017",
        CIC_NON_NUMERIC_COLS,
    )
    lycos_recheck = compute_dataset_variances(
        "LYCOS-IDS2017",
        PROJECT_ROOT / "data" / "processed" / "t04_no_zero_var" / "lycos",
        LYCOS_NON_NUMERIC_COLS,
    )
    assert cic_recheck["num_zero_var"] == 0
    assert lycos_recheck["num_zero_var"] == 0
    assert cic_recheck["total_rows"] == 2_827_876
    assert lycos_recheck["total_rows"] == 1_837_498


def test_t04_manifest_and_parquet_integrity() -> None:
    with (RESULTS_T04 / "t04_manifest.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 13  # 8 CIC + 5 LYCOS
    for r in rows:
        p = PROJECT_ROOT / r["output_path"]
        assert p.is_file()
        pf = pq.ParquetFile(p)
        assert pf.metadata.num_rows == int(r["rows"])
        assert pf.metadata.num_columns == int(r["cols_after"])
        assert pf.metadata.row_group(0).column(0).compression.upper() == "ZSTD"


def test_t04_disk_budget() -> None:
    cfg = json.loads((RESULTS_T04 / "run_config.json").read_text(encoding="utf-8"))
    disk = cfg["extra"]["disk_and_ram"]
    assert disk["within_10gb_budget"] is True
    assert disk["above_20gb_floor"] is True
    assert isinstance(disk["peak_ram_mb"], (int, float)) and disk["peak_ram_mb"] > 0
