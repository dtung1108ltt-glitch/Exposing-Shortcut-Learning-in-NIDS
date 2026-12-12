"""Automated verification tests for SHOR-11 / T10 XGBoost baseline (5 seeds)."""

from __future__ import annotations

import csv
import json

import numpy as np
import xgboost as xgb

from src.t10_xgboost import SEEDS, stratified_bootstrap_f1_ci
from src.utils import PROJECT_ROOT

RESULTS_T10 = PROJECT_ROOT / "results" / "T10"
AUX_T10 = PROJECT_ROOT / "data" / "processed" / "t10_aux"


def test_t10_artifacts_exist() -> None:
    for fname in (
        "metrics_per_seed.csv",
        "metrics_summary_5seeds.csv",
        "bot_bootstrap_ci.csv",
        "boundary_tie_sensitivity.csv",
        "confusion_matrices.json",
        "models_manifest.csv",
        "t10_report.md",
        "run_config.json",
    ):
        p = RESULTS_T10 / fname
        assert p.is_file(), f"Missing T10 artifact: {p}"
        assert p.stat().st_size > 0, f"Empty T10 artifact: {p}"


def test_t10_all_5_seeds_saved_and_no_test_tuning() -> None:
    cfg = json.loads((RESULTS_T10 / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["params"]["seeds"] == SEEDS
    assert cfg["params"]["test_used_for_tuning_or_early_stopping"] is False
    assert cfg["params"]["appendices_removed"] is False
    hp = cfg["params"]["hyperparameters"]
    assert hp["max_depth"] == 6
    assert hp["learning_rate"] == 0.1
    assert hp["n_estimators"] == 300
    assert hp["objective"] == "multi:softprob"
    assert hp["early_stopping_rounds"] is None

    with (RESULTS_T10 / "metrics_per_seed.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10  # 2 datasets x 5 seeds
    for ds in ("CIC-IDS2017", "LYCOS-IDS2017"):
        ds_seeds = sorted(int(r["seed"]) for r in rows if r["dataset"] == ds)
        assert ds_seeds == SEEDS

    with (RESULTS_T10 / "models_manifest.csv").open("r", encoding="utf-8", newline="") as f:
        man = list(csv.DictReader(f))
    assert len(man) == 20  # 10 models + 10 test_proba files
    for m in man:
        p = PROJECT_ROOT / m["path"]
        assert p.is_file(), f"Missing T10 aux file: {p}"
        assert p.stat().st_size == int(m["size_bytes"])

    # Verify saved model reloadability and test proba shapes (no train preds saved)
    for ds_slug, exp_test_n in (("cic", 503_991), ("lycos", 367_500)):
        proba = np.load(AUX_T10 / "preds" / f"xgb_{ds_slug}_seed42_test_proba.npy")
        assert proba.shape == (exp_test_n, 6)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)
        booster = xgb.Booster()
        booster.load_model(AUX_T10 / "models" / f"xgb_{ds_slug}_seed42.ubj")
        assert booster.num_boosted_rounds() == 300


def test_t10_bootstrap_ci_and_boundary_tie_sensitivity_valid() -> None:
    with (RESULTS_T10 / "bot_bootstrap_ci.csv").open("r", encoding="utf-8", newline="") as f:
        brows = list(csv.DictReader(f))
    assert len(brows) == 10
    for r in brows:
        assert int(r["n_bootstrap"]) >= 1000
        lo = float(r["bot_f1_ci_lower_95"])
        pt = float(r["bot_f1_point"])
        hi = float(r["bot_f1_ci_upper_95"])
        assert 0.0 <= lo <= pt <= hi <= 1.0
        if r["dataset"] == "CIC-IDS2017":
            assert int(r["n_test_target_class"]) == 392
        else:
            assert int(r["n_test_target_class"]) == 147

    with (RESULTS_T10 / "boundary_tie_sensitivity.csv").open("r", encoding="utf-8", newline="") as f:
        srows = list(csv.DictReader(f))
    assert len(srows) == 18  # 9 metrics x 2 datasets
    for r in srows:
        if r["dataset"] == "CIC-IDS2017":
            assert int(r["n_test_before"]) == 503_991
            assert int(r["n_test_removed_btie"]) == 16_908
            assert int(r["n_test_after"]) == 487_083
        else:
            assert int(r["n_test_removed_btie"]) == 0
            assert float(r["delta_pp"]) == 0.0

    # Unit-check stratified_bootstrap_f1_ci on synthetic 6-class labels
    rng = np.random.default_rng(7)
    y_true = np.repeat(np.arange(6), [500, 200, 150, 80, 50, 40])
    y_pred = y_true.copy()
    flip = rng.choice(len(y_true), size=30, replace=False)
    y_pred[flip] = (y_pred[flip] + 1) % 6
    res = stratified_bootstrap_f1_ci(y_true, y_pred, target_class_id=5, n_bootstrap=1000, random_state=42)
    assert 0.0 <= res["bot_f1_ci_lower_95"] <= res["bot_f1_point"] <= res["bot_f1_ci_upper_95"] <= 1.0


def test_t10_disk_budget_and_prior_aux_untouched() -> None:
    cfg = json.loads((RESULTS_T10 / "run_config.json").read_text(encoding="utf-8"))
    disk = cfg["extra"]["disk_and_ram"]
    assert disk["within_10gb_budget"] is True
    assert disk["above_20gb_floor"] is True
    assert (PROJECT_ROOT / "data/processed/t05_aux/cic_timestamp_aux.parquet").is_file()
    assert (PROJECT_ROOT / "data/processed/t06_aux/cic_labels_aux.parquet").is_file()
    assert (PROJECT_ROOT / "data/processed/t07_aux/feature_mapping.parquet").is_file()
    assert (PROJECT_ROOT / "data/processed/t08_split/boundary_tie_rows.parquet").is_file()
    assert (PROJECT_ROOT / "data/processed/t09_aux/cic_appendices_flags.parquet").is_file()


def test_t10_three_checkpoint_additions() -> None:
    cfg = json.loads((RESULTS_T10 / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["determinism_note"] == (
        "hist deterministic with subsample=1.0, colsample_bytree=1.0; variance measured via stratified bootstrap CI"
    )
    assert cfg["t15_hypothesis"] == "drop appendices expected to improve CIC Bot F1; revisit T09 heuristic if not"

    rep = (RESULTS_T10 / "t10_report.md").read_text(encoding="utf-8")
    assert (
        "5 seed 42–46 cho kết quả giống hệt (std=0.00%) do hist tất định với subsample=1.0, colsample_bytree=1.0; "
        "điều này xác nhận không có bug ngẫu nhiên, và phương sai mẫu đã được đo bằng stratified bootstrap 95% CI "
        "(1,000 lần lặp, random_state=42)"
    ) in rep
    assert (
        "kỳ vọng T15 (loại appendices) cải thiện Bot F1 CIC; nếu sau T15 Bot F1 CIC không cải thiện đáng kể, "
        "cần xem lại heuristic T09 (H1_primary) và/hoặc 33 đặc trưng lỗi CICFlowMeter"
    ) in rep

