"""Automated verification tests for SHOR-3 / T02 data acquisition, Parquet conversion, and data cards."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pyarrow.parquet as pq

from src.utils import PROJECT_ROOT

RESULTS_T02 = PROJECT_ROOT / "results" / "T02"


def test_datacards_and_reports_exist() -> None:
    for fname in (
        "datacard_cicids2017.md",
        "datacard_lycosids2017.md",
        "dataset_manifest.csv",
        "cic_header_check.json",
        "labelling_audit.json",
        "class_distributions.json",
        "run_config.json",
    ):
        path = RESULTS_T02 / fname
        assert path.is_file(), f"Missing T02 artifact: {path}"
        assert path.stat().st_size > 0, f"Empty T02 artifact: {path}"


def test_cic_headers_match_original_iscx() -> None:
    chk = json.loads((RESULTS_T02 / "cic_header_check.json").read_text(encoding="utf-8"))
    assert chk["csv_count"] == 8
    assert chk["all_have_timestamp"] is True
    assert chk["all_have_flow_id"] is True
    assert chk["all_have_source_ip"] is True
    assert chk["any_whitespace_in_headers"] is True
    assert chk["any_fwd_header_len_duplicate"] is True


def test_labelling_static_audit_clean() -> None:
    audit = json.loads((RESULTS_T02 / "labelling_audit.json").read_text(encoding="utf-8"))
    assert audit["is_clean_by_ast"] is True
    assert audit["suspicious_calls"] == []


def test_manifest_parquet_row_parity_and_zstd() -> None:
    manifest_path = RESULTS_T02 / "dataset_manifest.csv"
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 13  # 8 CIC + 5 LYCOS
    cic_rows = [r for r in rows if r["dataset"] == "CIC-IDS2017"]
    lycos_rows = [r for r in rows if r["dataset"] == "LYCOS-IDS2017"]
    assert len(cic_rows) == 8
    assert len(lycos_rows) == 5

    for rec in rows:
        assert rec["rows_match"] == "True", f"Row count mismatch in {rec['csv_name']}"
        pq_path = PROJECT_ROOT / rec["parquet_path"]
        assert pq_path.is_file(), f"Missing parquet file: {pq_path}"
        pf = pq.ParquetFile(pq_path)
        assert pf.metadata.num_rows == int(rec["csv_rows"])
        assert pf.metadata.num_columns == int(rec["num_cols"])
        # Verify zstd compression on first row group's first column
        comp = pf.metadata.row_group(0).column(0).compression
        assert comp.upper() == "ZSTD", f"Expected ZSTD compression, got {comp} in {pq_path.name}"


def test_disk_budget_respected() -> None:
    cfg = json.loads((RESULTS_T02 / "run_config.json").read_text(encoding="utf-8"))
    disk = cfg["extra"]["disk_and_ram"]
    assert disk["within_10gb_budget"] is True
    assert disk["above_20gb_floor"] is True
