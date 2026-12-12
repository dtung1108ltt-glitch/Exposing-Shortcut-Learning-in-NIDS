"""Automated verification tests for T14 (SHOR-15): RQ1 tables, 5-Fold control, and internal consistency."""

from __future__ import annotations

import json

import pandas as pd

from src.t03_clean import MAX_TOTAL_DATA_GB, MIN_FREE_DISK_GB, get_dir_size_bytes, get_free_gb
from src.utils import PROJECT_ROOT

T14_DIR = PROJECT_ROOT / "results/T14"


def test_t14_artifacts_exist() -> None:
    expected = [
        "rq1_main_table.csv",
        "rq1_per_class_table.csv",
        "rq1_macro_f1_decomposition.csv",
        "rq1_cv5_vs_temporal.csv",
        "rq1_false_alarms_10m.csv",
        "rq1_boosting_confusion_matrices.json",
        "rq1_report_discrepancies.json",
        "rq1_internal_consistency_audit.json",
        "t14_report.md",
        "run_config.json",
    ]
    for name in expected:
        p = T14_DIR / name
        assert p.exists() and p.is_file() and p.stat().st_size > 0, f"Missing T14 artifact: {name}"


def test_t14_main_per_class_decomp_and_cv5_complete() -> None:
    main = pd.read_csv(T14_DIR / "rq1_main_table.csv")
    assert len(main) == 22  # 11 models x 2 datasets
    assert "SVM tuyến tính (SGD, hinge)" in set(main["model"].unique())
    assert "SVM" not in set(main["model"].unique())

    pc = pd.read_csv(T14_DIR / "rq1_per_class_table.csv")
    assert len(pc) == 132  # 11 models x 2 datasets x 6 classes
    assert "support" in pc.columns
    cic_bot = pc[(pc["dataset"] == "CIC-IDS2017") & (pc["class_name"] == "Bot")]
    lyc_bot = pc[(pc["dataset"] == "LYCOS-IDS2017") & (pc["class_name"] == "Bot")]
    assert (cic_bot["support"] == 392).all()
    assert (lyc_bot["support"] == 147).all()

    dec = pd.read_csv(T14_DIR / "rq1_macro_f1_decomposition.csv")
    assert len(dec) == 22

    cv5 = pd.read_csv(T14_DIR / "rq1_cv5_vs_temporal.csv")
    assert len(cv5) == 10  # 5 models x 2 datasets
    assert set(cv5["model"].unique()) == {"XGBoost", "LightGBM", "CatBoost", "RF", "DT"}

    fa = pd.read_csv(T14_DIR / "rq1_false_alarms_10m.csv")
    assert len(fa) == 6  # 3 Boosting x 2 datasets
    assert (fa["cic_to_lycos_reduction_factor"] > 10.0).all()


def test_t14_internal_consistency_and_boosting_cms() -> None:
    audit = json.loads((T14_DIR / "rq1_internal_consistency_audit.json").read_text(encoding="utf-8"))
    assert audit["n_runs_checked"] == 110
    assert audit["all_consistent"] is True
    assert audit["max_abs_diff"] < 1e-9

    cms = json.loads((T14_DIR / "rq1_boosting_confusion_matrices.json").read_text(encoding="utf-8"))
    for ds in ("CIC-IDS2017", "LYCOS-IDS2017"):
        for m in ("XGBoost", "LightGBM", "CatBoost"):
            cm = cms[ds][m]["seed42_cm"]
            assert len(cm) == 6 and all(len(row) == 6 for row in cm)


def test_t14_disk_budget_and_f3_dagger_handled() -> None:
    disc = json.loads((T14_DIR / "rq1_report_discrepancies.json").read_text(encoding="utf-8"))
    ids = {d["id"] for d in disc["dagger_cells_f3_replaced"]}
    assert ids == {"F3-LDA-LYCOS-ACC", "F3-DT-LYCOS-MACROF1"}

    total_gb = (
        get_dir_size_bytes(PROJECT_ROOT / "data/raw")
        + get_dir_size_bytes(PROJECT_ROOT / "data/processed")
    ) / (1024**3)
    free_gb = get_free_gb(PROJECT_ROOT)
    assert total_gb <= MAX_TOTAL_DATA_GB
    assert free_gb >= MIN_FREE_DISK_GB
