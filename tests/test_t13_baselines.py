"""Automated verification tests for T13 (SHOR-14): Full 8 baselines (LR, RF, MLP, DT, k-NN, LDA, QDA, SVM)."""

from __future__ import annotations

import json

import pandas as pd

from src.t03_clean import MAX_TOTAL_DATA_GB, MIN_FREE_DISK_GB, get_dir_size_bytes, get_free_gb
from src.utils import PROJECT_ROOT, sha256_file

T13_DIR = PROJECT_ROOT / "results/T13"
EXPECTED_MODELS = {"LR", "RF", "MLP", "DT", "k-NN", "LDA", "QDA", "SVM"}


def test_t13_artifacts_exist() -> None:
    expected = [
        "metrics_per_seed.csv",
        "metrics_summary_5seeds.csv",
        "bot_bootstrap_ci.csv",
        "boundary_tie_sensitivity.csv",
        "four_way_comparison.csv",
        "rosay_protocol_comparison.csv",
        "numerical_stability_audit.json",
        "confusion_matrices.json",
        "models_manifest.csv",
        "t13_report.md",
        "run_config.json",
    ]
    for name in expected:
        p = T13_DIR / name
        assert p.exists() and p.is_file() and p.stat().st_size > 0, f"Missing or empty T13 artifact: {name}"


def test_t13_all_80_models_saved_zero_leakage_and_numerical_stability() -> None:
    cfg = json.loads((T13_DIR / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["params"]["seeds"] == [42, 43, 44, 45, 46]
    assert cfg["params"]["test_used_for_tuning_or_early_stopping"] is False
    assert cfg["params"]["appendices_removed"] is False
    assert set(cfg["params"]["baselines"].keys()) == EXPECTED_MODELS
    assert cfg["params"]["baselines"]["MLP"]["early_stopping"] is False
    for m in ("LR", "MLP", "k-NN", "LDA", "QDA", "SVM"):
        assert cfg["params"]["baselines"][m]["scaling"] == "StandardScaler(fit_train_only)"

    per_seed = pd.read_csv(T13_DIR / "metrics_per_seed.csv")
    assert len(per_seed) == 80
    assert set(per_seed["model"].unique()) == EXPECTED_MODELS
    assert set(per_seed["dataset"].unique()) == {"CIC-IDS2017", "LYCOS-IDS2017"}

    manifest = pd.read_csv(T13_DIR / "models_manifest.csv")
    assert len(manifest) == 80
    compressed_npz = PROJECT_ROOT / "data/processed/t13_aux/t13_test_ypred.npz"
    if compressed_npz.exists():
        import numpy as _np
        with _np.load(compressed_npz) as z:
            assert len(z.files) == 80
    else:
        for row in manifest.itertuples():
            mp = PROJECT_ROOT / row.model_path
            pp = PROJECT_ROOT / row.pred_path
            assert mp.exists() and mp.stat().st_size == row.model_bytes
            assert pp.exists() and pp.stat().st_size == row.pred_bytes

    audit = json.loads((T13_DIR / "numerical_stability_audit.json").read_text(encoding="utf-8"))
    pc = audit["pass_checks"]
    assert len(audit["per_model_audit"]) == 80
    assert pc["lr_zero_nan_inf_weights"] is True
    assert pc["rf_all_10_models_100_trees"] is True
    assert pc["rf_zero_leaves_gt_50"] is True
    assert pc["mlp_zero_nan_inf_weights"] is True
    assert pc["dt_zero_leaves_gt_50"] is True
    assert pc["knn_zero_nan_inf"] is True
    assert pc["lda_zero_nan_inf_weights"] is True
    assert pc["qda_zero_nan_inf"] is True
    assert pc["svm_zero_nan_inf_weights"] is True
    assert pc["svm_zero_convergence_warnings"] is True
    assert pc["all_80_models_zero_overflow"] is True
    assert pc["has_numerical_discrepancy"] is False


def test_t13_bootstrap_sensitivity_comparison_rosay_and_report_sections() -> None:
    boot = pd.read_csv(T13_DIR / "bot_bootstrap_ci.csv")
    assert len(boot) == 80
    assert (boot["n_bootstrap"] >= 1000).all()
    assert (boot["bootstrap_random_state"] == 42).all()
    for row in boot.itertuples():
        assert row.bot_f1_ci_lower_95 <= row.bot_f1_ci_upper_95 + 1e-9

    sens = pd.read_csv(T13_DIR / "boundary_tie_sensitivity.csv")
    assert len(sens) == 144  # 8 models x 2 datasets x 9 metrics
    lyc = sens[sens["dataset"] == "LYCOS-IDS2017"]
    assert (lyc["delta_pp"].abs() == 0.0).all()

    fw = pd.read_csv(T13_DIR / "four_way_comparison.csv")
    assert len(fw) == 24  # 2 datasets x 12 rows (11 metrics + Bot F1 95% CI)
    assert set(fw["dataset"].unique()) == {"CIC-IDS2017", "LYCOS-IDS2017"}
    for col in ("xgboost_display", "lightgbm_display", "catboost_display", "lr_display", "rf_display", "mlp_display", "dt_display", "knn_display", "lda_display", "qda_display", "svm_display"):
        assert col in fw.columns

    rosay = pd.read_csv(T13_DIR / "rosay_protocol_comparison.csv")
    assert len(rosay) == 16
    assert (rosay["rosay_2022_reported"] == "[chưa xác minh]").all()

    report = (T13_DIR / "t13_report.md").read_text(encoding="utf-8")
    assert "Ghi chú CIC Bot F1 = 0% trên LR/MLP" in report
    assert "Bổ sung baseline" in report


def test_t13_disk_budget_and_prior_aux_untouched() -> None:
    total_gb = (
        get_dir_size_bytes(PROJECT_ROOT / "data/raw")
        + get_dir_size_bytes(PROJECT_ROOT / "data/processed")
    ) / (1024**3)
    free_gb = get_free_gb(PROJECT_ROOT)
    assert total_gb <= MAX_TOTAL_DATA_GB, f"Disk budget exceeded: {total_gb:.3f} GB"
    assert free_gb >= MIN_FREE_DISK_GB, f"Free disk below 20 GB: {free_gb:.3f} GB"

    # Prior splits & aux untouched
    assert sha256_file(PROJECT_ROOT / "data/processed/t08_split/cic_split_indices.parquet").startswith("388253a4")
    assert sha256_file(PROJECT_ROOT / "data/processed/t08_split/lycos_split_indices.parquet").startswith("78796bde")
    assert sha256_file(PROJECT_ROOT / "data/processed/t08_split/boundary_tie_rows.parquet").startswith("61d3a2ad")
    assert (PROJECT_ROOT / "results/T12_default_auto_lr/discrepancy_cb_leaf_overshoot.json").exists()
