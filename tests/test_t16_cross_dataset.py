"""Automated verification tests for T16 (SHOR-17): Cross-dataset generalization (CIC <-> LYCOS)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.t03_clean import MAX_TOTAL_DATA_GB, MIN_FREE_DISK_GB, get_dir_size_bytes, get_free_gb
from src.t05_drop_identifiers import assert_no_identifiers
from src.utils import PROJECT_ROOT

T16_DIR = PROJECT_ROOT / "results/T16"
T16_NPZ = PROJECT_ROOT / "data/processed/t16_aux/t16_test_ypred.npz"

EXPECTED_MODELS = {"XGBoost", "LightGBM", "CatBoost"}
EXPECTED_DIRECTIONS = {"CIC->CIC", "CIC->LYCOS", "LYCOS->LYCOS", "LYCOS->CIC"}


def test_t16_artifacts_exist() -> None:
    expected = [
        "t16_cross_dataset_summary.csv",
        "t16_per_class_metrics.csv",
        "t16_metrics_per_seed.csv",
        "t16_dropped_features.csv",
        "t16_sensitivity_checks.csv",
        "t16_false_alarms_10m.csv",
        "t16_confusion_matrices.json",
        "t16_numerical_stability_audit.json",
        "t16_shift_and_importance_diagnostics.json",
        "t16_report.md",
        "jira_checkpoint_comment.md",
        "run_config.json",
    ]
    for name in expected:
        p = T16_DIR / name
        assert p.exists() and p.is_file() and p.stat().st_size > 0, f"Missing T16 artifact: {name}"
    assert T16_NPZ.exists() and T16_NPZ.stat().st_size > 0


def test_t16_feature_mapping_and_dropped_features_ac2() -> None:
    dropped = pd.read_csv(T16_DIR / "t16_dropped_features.csv")
    assert len(dropped) == 15
    cic_dropped = set(dropped.loc[dropped["dataset"] == "CIC-IDS2017", "feature_name"])
    lyc_dropped = set(dropped.loc[dropped["dataset"] == "LYCOS-IDS2017", "feature_name"])
    assert len(cic_dropped) == 6
    assert len(lyc_dropped) == 9

    cfg = json.loads((T16_DIR / "run_config.json").read_text(encoding="utf-8"))
    pairs = cfg["extra"]["common_feature_pairs_64"]
    assert len(pairs) == 64
    cic_kept = [c for c, _ in pairs]
    lyc_kept = [l for _, l in pairs]
    assert len(set(cic_kept)) == 64
    assert len(set(lyc_kept)) == 64
    assert_no_identifiers(cic_kept)
    assert_no_identifiers(lyc_kept)

    schema = json.loads((PROJECT_ROOT / "results/T05/feature_schema.json").read_text(encoding="utf-8"))
    assert set(cic_kept) | cic_dropped == set(schema["CIC-IDS2017"]["feature_cols"])
    assert set(lyc_kept) | lyc_dropped == set(schema["LYCOS-IDS2017"]["feature_cols"])
    assert set(cic_kept).isdisjoint(cic_dropped)
    assert set(lyc_kept).isdisjoint(lyc_dropped)


def test_t16_tables_per_class_sensitivity_and_fpr_additivity() -> None:
    summary = pd.read_csv(T16_DIR / "t16_cross_dataset_summary.csv")
    assert len(summary) == 12  # 3 models x 4 directions
    assert set(summary["model"].unique()) == EXPECTED_MODELS
    assert set(summary["direction"].unique()) == EXPECTED_DIRECTIONS
    assert (summary["n_features"] == 64).all()

    per_seed = pd.read_csv(T16_DIR / "t16_metrics_per_seed.csv")
    assert len(per_seed) == 60  # 3 models x 4 directions x 5 seeds
    assert (per_seed["internal_consistent"].astype(bool)).all()
    assert (per_seed["max_abs_diff"] < 1e-9).all()

    pc = pd.read_csv(T16_DIR / "t16_per_class_metrics.csv")
    assert len(pc) == 72  # 3 models x 4 directions x 6 classes
    # Sum of benign_to_class_fpr across the 5 attack classes equals overall fpr
    for _, srow in summary.iterrows():
        sub = pc[(pc["model"] == srow["model"]) & (pc["direction"] == srow["direction"])]
        assert len(sub) == 6
        sum_attack_bfpr = float(sub.loc[sub["class_id"] > 0, "benign_to_class_fpr_mean"].sum())
        assert abs(sum_attack_bfpr - float(srow["fpr_mean"])) < 2e-5

    sens = pd.read_csv(T16_DIR / "t16_sensitivity_checks.csv")
    assert len(sens) == 21  # 12 no_boundary_tie + 6 full_target + 3 cic_test_no_appendices_h1
    assert set(sens["sensitivity_variant"].unique()) == {
        "no_boundary_tie_test",
        "full_target_lycos",
        "full_target_cic",
        "cic_test_no_appendices_h1",
    }

    fa = pd.read_csv(T16_DIR / "t16_false_alarms_10m.csv")
    assert len(fa) == 3
    assert set(fa["model"].unique()) == EXPECTED_MODELS


def test_t16_stability_consistency_cms_and_disk_budget() -> None:
    audit = json.loads((T16_DIR / "t16_numerical_stability_audit.json").read_text(encoding="utf-8"))
    assert audit["n_models_audited"] == 30
    assert audit["all_completed_rounds"] is True
    assert audit["total_nan_inf_leaves"] == 0
    for m in audit["models"]:
        assert max(abs(float(m["min_leaf"])), abs(float(m["max_leaf"]))) < 100.0
        if m["model"] in {"LightGBM", "CatBoost"} or m["dataset"] == "LYCOS_64":
            assert int(m["n_abs_gt_50"]) == 0
    assert audit["n_evaluations_consistency_checked"] == 60
    assert audit["all_internally_consistent"] is True
    assert audit["max_internal_consistency_abs_diff"] < 1e-9

    cms = json.loads((T16_DIR / "t16_confusion_matrices.json").read_text(encoding="utf-8"))
    assert len(cms["directions"]) == 12
    for key, entry in cms["directions"].items():
        cm = np.asarray(entry["seed_42"])
        assert cm.shape == (6, 6)
        if key.endswith("->CIC"):
            assert int(cm.sum()) == 503_991
        else:
            assert int(cm.sum()) == 367_500

    diag = json.loads((T16_DIR / "t16_shift_and_importance_diagnostics.json").read_text(encoding="utf-8"))
    assert diag["n_common_features"] == 64
    assert diag["n_t07_buggy_in_common_64"] == 20
    assert diag["n_binary_cic_vs_count_lycos_flags"] >= 4
    assert len(diag["seed42_gain_share_by_model"]) == 6

    cfg = json.loads((T16_DIR / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["ticket"] == "SHOR-17/T16"
    assert cfg["seed"] == [42, 43, 44, 45, 46]
    assert not cfg["python_executable"].startswith("D:")
    assert "Users" not in cfg["python_executable"]

    npz = np.load(T16_NPZ)
    assert len(npz.files) == 60

    total_gb = (
        get_dir_size_bytes(PROJECT_ROOT / "data/raw")
        + get_dir_size_bytes(PROJECT_ROOT / "data/processed")
    ) / (1024**3)
    free_gb = get_free_gb(PROJECT_ROOT)
    assert total_gb <= MAX_TOTAL_DATA_GB
    assert free_gb >= MIN_FREE_DISK_GB
