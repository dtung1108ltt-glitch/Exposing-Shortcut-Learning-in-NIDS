"""Automated verification tests for SHOR-6 / T05 identifier exclusion and auxiliary Timestamp tables."""

from __future__ import annotations

import json

import pandas as pd
import pyarrow.parquet as pq
import pytest

from src.t05_drop_identifiers import (
    CIC_IDENTIFIER_COLS,
    CIC_LABEL_COL,
    LYCOS_IDENTIFIER_COLS,
    LYCOS_LABEL_COL,
    assert_no_identifiers,
    load_feature_matrix_file,
    load_feature_schema,
    load_timestamp_aux,
)
from src.utils import PROJECT_ROOT

RESULTS_T05 = PROJECT_ROOT / "results" / "T05"


def test_t05_artifacts_exist() -> None:
    for fname in ("feature_schema.json", "timestamp_audit.json", "t05_report.md", "run_config.json"):
        p = RESULTS_T05 / fname
        assert p.is_file(), f"Missing T05 artifact: {p}"
        assert p.stat().st_size > 0, f"Empty T05 artifact: {p}"


def test_no_identifier_columns_in_feature_schema_or_loaded_X() -> None:
    schema = load_feature_schema()
    for dataset, forbidden in (
        ("CIC-IDS2017", set(CIC_IDENTIFIER_COLS) | {CIC_LABEL_COL}),
        ("LYCOS-IDS2017", set(LYCOS_IDENTIFIER_COLS) | {LYCOS_LABEL_COL}),
    ):
        ds = schema[dataset]
        feat_cols = ds["feature_cols"]
        assert len(feat_cols) > 0
        assert set(feat_cols).isdisjoint(forbidden)
        assert_no_identifiers(feat_cols, dataset=dataset)

        # Verify actual Parquet column projection on every file returns zero identifiers and all numeric dtypes
        for file_idx, fname in enumerate(ds["file_order"]):
            # Read full X for file_idx 0 and verify schema on all files
            pq_path = PROJECT_ROOT / ds["source_dir"] / fname
            all_names = set(pq.ParquetFile(pq_path).schema_arrow.names)
            assert set(feat_cols).issubset(all_names)
            if file_idx == 0:
                X = load_feature_matrix_file(dataset, file_idx=0)
                assert list(X.columns) == feat_cols
                assert_no_identifiers(X.columns, dataset=dataset)
                assert set(X.columns).isdisjoint(forbidden)
                for col in X.columns:
                    assert pd.api.types.is_numeric_dtype(X[col]), f"Non-numeric feature {col} in {dataset}"


@pytest.mark.parametrize(
    "bad_col",
    [
        "Flow ID",
        "Source IP",
        "Source Port",
        "Destination IP",
        "Destination Port",
        "Timestamp",
        "Label",
        "flow_id",
        "src_addr",
        "src_port",
        "dst_addr",
        "dst_port",
        "timestamp",
        "label",
    ],
)
def test_identifier_guard_actively_rejects_every_forbidden_column(bad_col: str) -> None:
    with pytest.raises(ValueError, match="Forbidden identifier"):
        assert_no_identifiers(["Flow Duration", bad_col])


def test_timestamp_aux_tables_complete_and_aligned() -> None:
    schema = load_feature_schema()
    expected_rows = {"CIC-IDS2017": 2_827_876, "LYCOS-IDS2017": 1_837_498}
    # Expected 2017-07-03 to 2017-07-08 UTC range in microseconds
    min_bound_us = int(pd.Timestamp("2017-07-03 00:00:00").value // 1000)
    max_bound_us = int(pd.Timestamp("2017-07-08 00:00:00").value // 1000)

    for dataset, exp_n in expected_rows.items():
        aux_path = PROJECT_ROOT / schema[dataset]["timestamp_aux_path"]
        assert aux_path.is_file()
        pf = pq.ParquetFile(aux_path)
        assert pf.metadata.num_rows == exp_n
        assert pf.metadata.row_group(0).column(0).compression.upper() == "ZSTD"

        aux = load_timestamp_aux(dataset)
        assert len(aux) == exp_n
        assert int(aux.isna().sum().sum()) == 0
        assert int(aux["row_id"].iloc[0]) == 0
        assert int(aux["row_id"].iloc[-1]) == exp_n - 1
        assert aux["row_id"].is_monotonic_increasing
        assert int(aux["timestamp_epoch_us"].min()) >= min_bound_us
        assert int(aux["timestamp_epoch_us"].max()) <= max_bound_us


def test_t05_disk_budget_and_no_matrix_duplication() -> None:
    cfg = json.loads((RESULTS_T05 / "run_config.json").read_text(encoding="utf-8"))
    disk = cfg["extra"]["disk_and_ram"]
    assert disk["within_10gb_budget"] is True
    assert disk["above_20gb_floor"] is True
    assert disk["t05_aux_mb"] < 200.0, f"Aux tables unexpectedly large: {disk['t05_aux_mb']} MiB"
    assert isinstance(disk["peak_ram_mb"], (int, float)) and disk["peak_ram_mb"] > 0
