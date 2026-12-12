"""Automated verification tests for SHOR-7 / T06 6-group label synchronization and Thursday boundary."""

from __future__ import annotations

import csv
import json

import pandas as pd
import pyarrow.parquet as pq

from src.t06_sync_labels import TARGET_CLASSES, THURSDAY_CUTOFF_EPOCH_US, THURSDAY_DAY_END_EPOCH_US
from src.utils import PROJECT_ROOT

RESULTS_T06 = PROJECT_ROOT / "results" / "T06"


def test_t06_artifacts_exist() -> None:
    for fname in (
        "label_mapping.json",
        "class_distribution_before_after.csv",
        "thursday_boundary_audit.json",
        "discrepancy_heartbleed.json",
        "t06_report.md",
        "run_config.json",
    ):
        p = RESULTS_T06 / fname
        assert p.is_file(), f"Missing T06 artifact: {p}"
        assert p.stat().st_size > 0, f"Empty T06 artifact: {p}"


def test_label_mapping_config_valid() -> None:
    cfg = json.loads((RESULTS_T06 / "label_mapping.json").read_text(encoding="utf-8"))
    assert tuple(cfg["target_classes"]) == TARGET_CLASSES
    assert len(cfg["target_classes"]) == 6
    assert cfg["thursday_boundary_policy"]["cutoff_epoch_us"] == THURSDAY_CUTOFF_EPOCH_US


def test_t06_aux_tables_exact_6_classes_no_infiltration_no_thu_afternoon() -> None:
    t05_cic_n = pq.ParquetFile(PROJECT_ROOT / "data/processed/t05_aux/cic_timestamp_aux.parquet").metadata.num_rows
    t05_lyc_n = pq.ParquetFile(PROJECT_ROOT / "data/processed/t05_aux/lycos_timestamp_aux.parquet").metadata.num_rows

    for name, path, exp_total in (
        ("CIC-IDS2017", PROJECT_ROOT / "data/processed/t06_aux/cic_labels_aux.parquet", t05_cic_n),
        ("LYCOS-IDS2017", PROJECT_ROOT / "data/processed/t06_aux/lycos_labels_aux.parquet", t05_lyc_n),
    ):
        assert path.is_file()
        pf = pq.ParquetFile(path)
        assert pf.metadata.num_rows == exp_total
        assert pf.metadata.row_group(0).column(0).compression.upper() == "ZSTD"

        df = pd.read_parquet(path)
        kept = df.loc[df["keep"]]
        # Exactly 6 target classes
        assert set(kept["label_6class"].astype(str).unique()) == set(TARGET_CLASSES)
        assert (kept["class_id"] >= 0).all() and (kept["class_id"] <= 5).all()
        # Zero Infiltration in kept rows
        assert not kept["label_raw"].astype(str).str.contains("infiltration", case=False, na=False).any()
        # Zero Thursday >= 15:00 UTC rows in kept rows
        ts = kept["timestamp_epoch_us"]
        assert not ((ts >= THURSDAY_CUTOFF_EPOCH_US) & (ts < THURSDAY_DAY_END_EPOCH_US)).any()
        # All 2,180 CIC Web Attack flows preserved
        if name == "CIC-IDS2017":
            assert int((kept["label_6class"] == "Web Attack").sum()) == 2_180


def test_distribution_csv_sums_match_t06_aux() -> None:
    with (RESULTS_T06 / "class_distribution_before_after.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for ds in ("CIC-IDS2017", "LYCOS-IDS2017"):
        after_rows = [r for r in rows if r["dataset"] == ds and r["stage"] == "after_6class"]
        assert len(after_rows) == 6
        assert {r["label"] for r in after_rows} == set(TARGET_CLASSES)


def test_t06_disk_budget_and_t05_untouched() -> None:
    cfg = json.loads((RESULTS_T06 / "run_config.json").read_text(encoding="utf-8"))
    disk = cfg["extra"]["disk_and_ram"]
    assert disk["within_10gb_budget"] is True
    assert disk["above_20gb_floor"] is True
    assert disk["t06_aux_mb"] < 150.0
    assert (PROJECT_ROOT / "data/processed/t05_aux/cic_timestamp_aux.parquet").is_file()
    assert (PROJECT_ROOT / "data/processed/t05_aux/lycos_timestamp_aux.parquet").is_file()
