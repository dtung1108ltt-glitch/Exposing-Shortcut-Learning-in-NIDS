"""Automated verification tests for T15 (SHOR-16): Controlled ablation removing TCP appendices from CIC-IDS2017."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.t03_clean import MAX_TOTAL_DATA_GB, MIN_FREE_DISK_GB, get_dir_size_bytes, get_free_gb
from src.utils import PROJECT_ROOT

T15_DIR = PROJECT_ROOT / "results/T15"
T15_NPZ = PROJECT_ROOT / "data/processed/t15_aux/t15_test_ypred.npz"

EXPECTED_MODELS = {
    "XGBoost",
    "LightGBM",
    "CatBoost",
    "MLP",
    "LDA",
    "QDA",
    "SVM tuyến tính (SGD, hinge)",
}


def test_t15_artifacts_exist() -> None:
    expected = [
        "t15_comparison_3way.csv",
        "t15_per_class_comparison.csv",
        "t15_2x2_decomposition.csv",
        "t15_metrics_per_seed.csv",
        "t15_sensitivity_variants.csv",
        "t15_false_alarms_10m.csv",
        "t15_confusion_matrices.json",
        "t15_numerical_stability_audit.json",
        "t15_residual_bug_diagnostics.json",
        "t15_report.md",
        "run_config.json",
    ]
    for name in expected:
        p = T15_DIR / name
        assert p.exists() and p.is_file() and p.stat().st_size > 0, f"Missing T15 artifact: {name}"
    assert T15_NPZ.exists() and T15_NPZ.stat().st_size > 0


def test_t15_3way_per_class_2x2_and_sensitivity_complete() -> None:
    comp = pd.read_csv(T15_DIR / "t15_comparison_3way.csv")
    assert len(comp) == 7
    assert set(comp["model"].unique()) == EXPECTED_MODELS
    assert "SVM" not in set(comp["model"].unique())

    per_seed = pd.read_csv(T15_DIR / "t15_metrics_per_seed.csv")
    assert len(per_seed) == 35  # 7 models x 5 seeds
    assert (per_seed["n_train"] == 1_514_800).all()
    assert (per_seed["n_test"] == 403_167).all()

    pc = pd.read_csv(T15_DIR / "t15_per_class_comparison.csv")
    assert len(pc) == 42  # 7 models x 6 classes
    bot_pc = pc[pc["class_name"] == "Bot"]
    assert (bot_pc["support_cic_orig"] == 392).all()
    assert (bot_pc["support_cic_no_app"] == 392).all()
    assert (bot_pc["support_lycos"] == 147).all()

    dec = pd.read_csv(T15_DIR / "t15_2x2_decomposition.csv")
    assert len(dec) == 7
    assert set(dec["model"].unique()) == EXPECTED_MODELS

    sens = pd.read_csv(T15_DIR / "t15_sensitivity_variants.csv")
    assert set(sens["variant"].unique()) == {
        "H1_primary (seed=42 ref)",
        "H1_zero_data",
        "drop_appendix_and_unknown",
        "H1_primary_no_boundary_tie_test",
    }
    assert len(sens) == 28  # 4 variants x 7 models

    fa = pd.read_csv(T15_DIR / "t15_false_alarms_10m.csv")
    assert len(fa) == 3
    assert set(fa["model"].unique()) == {"XGBoost", "LightGBM", "CatBoost"}


def test_t15_stability_consistency_and_cms() -> None:
    audit = json.loads((T15_DIR / "t15_numerical_stability_audit.json").read_text(encoding="utf-8"))
    assert audit["n_primary_models_audited"] == 35
    assert audit["n_sensitivity_models_audited"] == 14
    assert audit["total_models_audited"] == 49
    assert audit["total_nan_inf"] == 0
    assert audit["total_leaves_abs_gt_50"] == 0
    assert audit["total_svm_convergence_warnings"] == 0

    ic = audit["internal_consistency"]
    assert ic["n_primary_runs_checked"] == 35
    assert ic["all_consistent"] is True
    assert ic["max_abs_diff"] < 1e-9

    cms = json.loads((T15_DIR / "t15_confusion_matrices.json").read_text(encoding="utf-8"))
    assert set(cms.keys()) == EXPECTED_MODELS
    for m in EXPECTED_MODELS:
        cm = np.asarray(cms[m]["seed_42"])
        assert cm.shape == (6, 6)
        assert int(cm.sum()) == 403_167


def test_t15_residual_bugs_config_and_disk_budget() -> None:
    diag = json.loads((T15_DIR / "t15_residual_bug_diagnostics.json").read_text(encoding="utf-8"))
    assert diag["n_t07_buggy_features_in_cic_matrix"] == 26
    assert diag["exact_duplicate_fwd_header_len_persists_100pct"] is True
    assert diag["syn_flag_equals_fwd_psh_persists_100pct"] is True

    cfg = json.loads((T15_DIR / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["ticket"] == "SHOR-16/T15"
    assert cfg["seed"] == [42, 43, 44, 45, 46]
    assert not cfg["python_executable"].startswith("D:")
    assert "Users" not in cfg["python_executable"]

    total_gb = (
        get_dir_size_bytes(PROJECT_ROOT / "data/raw")
        + get_dir_size_bytes(PROJECT_ROOT / "data/processed")
    ) / (1024**3)
    free_gb = get_free_gb(PROJECT_ROOT)
    assert total_gb <= MAX_TOTAL_DATA_GB
    assert free_gb >= MIN_FREE_DISK_GB
