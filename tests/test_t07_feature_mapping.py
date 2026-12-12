"""Automated verification tests for SHOR-8 / T07 1-to-1 feature mapping and error flags."""

from __future__ import annotations

import csv
import json

import pandas as pd
import pyarrow.parquet as pq

from src.t05_drop_identifiers import load_feature_schema
from src.t07_feature_mapping import verify_t06_label_scope_no_heartbleed
from src.utils import PROJECT_ROOT

RESULTS_T07 = PROJECT_ROOT / "results" / "T07"


def test_t07_artifacts_exist() -> None:
    for fname in (
        "mapping.csv",
        "error_flags_config.json",
        "duplicate_pairs_audit.json",
        "report_lycos_names_check.json",
        "discrepancies_t07.json",
        "t07_report.md",
        "run_config.json",
    ):
        p = RESULTS_T07 / fname
        assert p.is_file(), f"Missing T07 artifact: {p}"
        assert p.stat().st_size > 0, f"Empty T07 artifact: {p}"


def test_mapping_csv_required_columns_and_full_coverage() -> None:
    schema = load_feature_schema()
    with (RESULTS_T07 / "mapping.csv").open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        rows = list(reader)

    # AC1 required columns
    for req in ("cic_name", "lycos_name", "flag_buggy", "bug_type", "is_duplicate"):
        assert req in cols, f"Missing required column {req} in mapping.csv"

    cic_names = [r["cic_name"] for r in rows if r["cic_name"]]
    lyc_names = [r["lycos_name"] for r in rows if r["lycos_name"]]
    assert set(cic_names) == set(schema["CIC-IDS2017"]["feature_cols"])
    assert len(cic_names) == 70
    assert set(lyc_names) == set(schema["LYCOS-IDS2017"]["feature_cols"])
    assert len(lyc_names) == 73

    # Exactly 64 1-to-1 pairs, 3 confirmed duplicate CIC columns, and Average Packet Size marked N_vs_N+1 (is_duplicate=False)
    mapped_1to1 = [r for r in rows if r["mapping_status"] == "mapped_1to1"]
    dups = [r for r in rows if r["is_duplicate"] == "True"]
    avg_pkt_rows = [r for r in rows if r["cic_name"] == "Average Packet Size"]
    assert len(mapped_1to1) == 64
    assert len(dups) == 3
    assert len(avg_pkt_rows) == 1
    assert avg_pkt_rows[0]["is_duplicate"] == "False"
    assert avg_pkt_rows[0]["bug_type"] == "N_vs_N+1"

    # Every unmapped row must have an explicit reason and error flag
    for r in rows:
        if r["mapping_status"] != "mapped_1to1":
            assert r["unmapped_reason"].strip() != ""
            assert r["error_flags"] != "none"


def test_heartbleed_zero_in_t06_kept_rows() -> None:
    scope = verify_t06_label_scope_no_heartbleed()
    assert scope["CIC-IDS2017"]["heartbleed_in_kept"] == 0
    assert scope["LYCOS-IDS2017"]["heartbleed_in_kept"] == 0


def test_t07_aux_parquet_and_disk_budget() -> None:
    for fn in ("feature_mapping.parquet", "error_flags.parquet"):
        p = PROJECT_ROOT / "data" / "processed" / "t07_aux" / fn
        assert p.is_file()
        pf = pq.ParquetFile(p)
        assert pf.metadata.row_group(0).column(0).compression.upper() == "ZSTD"

    # t05_aux and t06_aux untouched
    assert (PROJECT_ROOT / "data/processed/t05_aux/cic_timestamp_aux.parquet").is_file()
    assert (PROJECT_ROOT / "data/processed/t06_aux/cic_labels_aux.parquet").is_file()

    cfg = json.loads((RESULTS_T07 / "run_config.json").read_text(encoding="utf-8"))
    disk = cfg["extra"]["disk_and_ram"]
    assert disk["within_10gb_budget"] is True
    assert disk["above_20gb_floor"] is True
    assert disk["t07_aux_mb"] < 50.0
    assert isinstance(disk["peak_ram_mb"], (int, float)) and disk["peak_ram_mb"] > 0
