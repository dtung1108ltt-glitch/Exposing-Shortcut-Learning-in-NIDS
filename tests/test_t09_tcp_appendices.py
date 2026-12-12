"""Automated verification tests for SHOR-10 / T09 CSV TCP appendices heuristic."""

from __future__ import annotations

import csv
import json

import pandas as pd
import pyarrow.parquet as pq

from src.t06_sync_labels import TARGET_CLASSES
from src.utils import PROJECT_ROOT

RESULTS_T09 = PROJECT_ROOT / "results" / "T09"
AUX_T09 = PROJECT_ROOT / "data" / "processed" / "t09_aux"


def test_t09_artifacts_exist() -> None:
    for fname in (
        "heuristic_config.json",
        "appendices_by_class.csv",
        "heuristic_variants_comparison.csv",
        "test_class_impact.csv",
        "t09_report.md",
        "run_config.json",
    ):
        p = RESULTS_T09 / fname
        assert p.is_file(), f"Missing T09 artifact: {p}"
        assert p.stat().st_size > 0, f"Empty T09 artifact: {p}"


def test_t09_aux_parquets_align_with_t08_split_and_zero_heartbleed() -> None:
    for ds, aux_fn, sp_fn, exp_n, exp_btie in (
        ("CIC-IDS2017", "cic_appendices_flags.parquet", "cic_split_indices.parquet", 2_519_941, 52_018),
        ("LYCOS-IDS2017", "lycos_appendices_flags.parquet", "lycos_split_indices.parquet", 1_837_487, 0),
    ):
        aux_p = AUX_T09 / aux_fn
        sp_p = PROJECT_ROOT / "data" / "processed" / "t08_split" / sp_fn
        assert aux_p.is_file()
        pf = pq.ParquetFile(aux_p)
        assert pf.metadata.num_rows == exp_n
        assert pf.metadata.row_group(0).column(0).compression.upper() == "ZSTD"

        adf = pd.read_parquet(aux_p)
        sdf = pd.read_parquet(sp_p, columns=["row_id", "label_6class", "chrono_split"])
        assert (adf["row_id"].to_numpy() == sdf["row_id"].to_numpy()).all()
        assert (adf["chrono_split"].astype(str).to_numpy() == sdf["chrono_split"].astype(str).to_numpy()).all()
        assert set(adf["label_6class"].astype(str).unique()) == set(TARGET_CLASSES)
        assert int(adf["is_boundary_tie"].sum()) == exp_btie
        # Status consistency: appendix, non_appendix, unknown are mutually exclusive & exhaustive
        assert set(adf["appendix_status"].astype(str).unique()).issubset({"appendix", "non_appendix", "unknown"})
        assert ((adf["appendix_status"] == "appendix") == adf["is_appendix"]).all()
        # Non-TCP flows can never be flagged as TCP appendix
        assert not bool((adf["is_appendix"] & (~adf["is_tcp"])).any())


def test_t09_arithmetic_consistency_and_minority_bot_impact() -> None:
    with (RESULTS_T09 / "appendices_by_class.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    # 2 datasets * 6 split views * 7 rows (ALL + 6 classes) = 84 rows
    assert len(rows) == 84
    for r in rows:
        tot = int(r["total_flows"])
        app = int(r["appendix_n"])
        unk = int(r["unknown_n"])
        non = int(r["non_appendix_n"])
        assert app + unk + non == tot
        assert int(r["unknown_protocol_0_n"]) + int(r["unknown_ambiguous_tcp_n"]) == unk
        assert int(r["remaining_if_removed_n"]) == tot - app

    with (RESULTS_T09 / "test_class_impact.csv").open("r", encoding="utf-8", newline="") as f:
        imp = list(csv.DictReader(f))
    assert len(imp) == 12
    lyc_bot = next(r for r in imp if r["dataset"] == "LYCOS-IDS2017" and r["class"] == "Bot")
    assert int(lyc_bot["test_original_n"]) == 147


def test_t09_disk_budget_and_prior_aux_untouched() -> None:
    cfg = json.loads((RESULTS_T09 / "run_config.json").read_text(encoding="utf-8"))
    disk = cfg["extra"]["disk_and_ram"]
    assert disk["within_10gb_budget"] is True
    assert disk["above_20gb_floor"] is True
    assert disk["t09_aux_mb"] < 150.0
    assert (PROJECT_ROOT / "data/processed/t05_aux/cic_timestamp_aux.parquet").is_file()
    assert (PROJECT_ROOT / "data/processed/t06_aux/cic_labels_aux.parquet").is_file()
    assert (PROJECT_ROOT / "data/processed/t07_aux/feature_mapping.parquet").is_file()
    assert (PROJECT_ROOT / "data/processed/t08_split/cic_split_indices.parquet").is_file()
    assert (PROJECT_ROOT / "data/processed/t08_split/boundary_tie_rows.parquet").is_file()


def test_t09_three_checkpoint_additions() -> None:
    cfg = json.loads((RESULTS_T09 / "heuristic_config.json").read_text(encoding="utf-8"))
    assert cfg["selected_as_primary"] == "H1_primary_csv_tcp_teardown_v1"
    assert cfg["sensitivity_variants"] == ["H1_zero_data", "H1_strict_zero_bytes", "H1_reversed_port"]
    assert len(cfg["selection_rationale"]) > 20

    rep = (RESULTS_T09 / "t09_report.md").read_text(encoding="utf-8")
    expected_sentence = (
        "H1_primary được chốt làm định nghĩa chính cho T09/T15; "
        "H1_zero_data là sensitivity check ở T15; "
        "unknown (27,694 dòng CIC) giữ lại ở T15 kèm sensitivity check riêng"
    )
    assert expected_sentence in rep
    assert "CIC Bot time-shift" in rep
    assert "train **46.55%** / test **0.00%**" in rep

