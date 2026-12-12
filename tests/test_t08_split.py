"""Automated verification tests for SHOR-9 / T08 chronological split and leakage checks."""

from __future__ import annotations

import csv
import json

import pandas as pd
import pyarrow.parquet as pq

from src.t06_sync_labels import TARGET_CLASSES
from src.utils import PROJECT_ROOT

RESULTS_T08 = PROJECT_ROOT / "results" / "T08"


def test_t08_artifacts_exist() -> None:
    for fname in (
        "split_summary.csv",
        "cv5_fold_summary.csv",
        "leakage_audit.json",
        "t08_report.md",
        "run_config.json",
    ):
        p = RESULTS_T08 / fname
        assert p.is_file(), f"Missing T08 artifact: {p}"
        assert p.stat().st_size > 0, f"Empty T08 artifact: {p}"


def test_temporal_order_and_zero_overlap_on_both_datasets() -> None:
    for ds, fn, exp_n in (
        ("CIC-IDS2017", "cic_split_indices.parquet", 2_519_941),
        ("LYCOS-IDS2017", "lycos_split_indices.parquet", 1_837_487),
    ):
        p = PROJECT_ROOT / "data" / "processed" / "t08_split" / fn
        assert p.is_file()
        pf = pq.ParquetFile(p)
        assert pf.metadata.num_rows == exp_n
        assert pf.metadata.row_group(0).column(0).compression.upper() == "ZSTD"

        df = pd.read_parquet(p)
        assert len(df) == exp_n
        assert df["row_id"].is_unique
        assert set(df["label_6class"].astype(str).unique()) == set(TARGET_CLASSES)

        train_df = df.loc[df["chrono_split"] == "train"]
        test_df = df.loc[df["chrono_split"] == "test"]
        assert len(train_df) + len(test_df) == exp_n
        assert set(train_df["row_id"]).isdisjoint(set(test_df["row_id"]))

        # AC1: for every class, max(Timestamp train) <= min(Timestamp test)
        for cls in TARGET_CLASSES:
            tr_c = train_df.loc[train_df["label_6class"] == cls, "timestamp_epoch_us"]
            te_c = test_df.loc[test_df["label_6class"] == cls, "timestamp_epoch_us"]
            assert len(tr_c) > 0 and len(te_c) > 0
            assert int(tr_c.max()) <= int(te_c.min()), f"Temporal leakage in {ds}:{cls}"

        # 5-fold StratifiedKFold check
        assert set(df["cv5_fold"].unique().tolist()) == {0, 1, 2, 3, 4}


def test_split_summary_csv_complete() -> None:
    with (RESULTS_T08 / "split_summary.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12  # 6 classes x 2 datasets
    for r in rows:
        assert r["max_train_le_min_test"] == "True"
        assert int(r["train_n"]) + int(r["test_n"]) == int(r["total"])
        assert int(r["test_n"]) > 0


def test_t08_disk_budget_and_prior_aux_untouched() -> None:
    cfg = json.loads((RESULTS_T08 / "run_config.json").read_text(encoding="utf-8"))
    disk = cfg["extra"]["disk_and_ram"]
    assert disk["within_10gb_budget"] is True
    assert disk["above_20gb_floor"] is True
    assert disk["t08_split_mb"] < 150.0
    assert (PROJECT_ROOT / "data/processed/t05_aux/cic_timestamp_aux.parquet").is_file()
    assert (PROJECT_ROOT / "data/processed/t06_aux/cic_labels_aux.parquet").is_file()
    assert (PROJECT_ROOT / "data/processed/t07_aux/feature_mapping.parquet").is_file()


def test_t08_three_checkpoint_additions() -> None:
    tie_p = PROJECT_ROOT / "data" / "processed" / "t08_split" / "boundary_tie_rows.parquet"
    assert tie_p.is_file()
    pf = pq.ParquetFile(tie_p)
    assert pf.metadata.row_group(0).column(0).compression.upper() == "ZSTD"
    tie_df = pd.read_parquet(tie_p)
    # Sum of boundary ties across 5 CIC classes = (366+798)+(1036+5328)+(33639+10729)+(66+24)+(3+29) = 52,018
    assert len(tie_df) == 52_018
    assert int((tie_df["dataset"] == "CIC-IDS2017").sum()) == 52_018
    assert int((tie_df["dataset"] == "LYCOS-IDS2017").sum()) == 0
    assert tie_df["row_id"].is_unique

    report_text = (RESULTS_T08 / "t08_report.md").read_text(encoding="utf-8")
    expected_sentence = (
        "CIC có boundary_tie do Timestamp độ phân giải 1 phút; đã thỏa max(train) <= min(test) "
        "nhưng không strict <; sẽ báo cáo sensitivity check ở T10/T11 (loại luồng cùng phút biên) "
        "để đánh giá ảnh hưởng rò rỉ tinh vi"
    )
    assert expected_sentence in report_text
    assert "boundary_tie_rows.parquet" in report_text
    assert "LYCOS Bot = 147" in report_text
    assert "bootstrap" in report_text.lower()

