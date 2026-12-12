"""Automated verification tests for SHOR-12 / T11 stabilized LightGBM baseline (5 seeds)."""

from __future__ import annotations

import csv
import json

import lightgbm as lgb
import numpy as np

from src.t10_xgboost import SEEDS
from src.utils import PROJECT_ROOT

RESULTS_T11 = PROJECT_ROOT / "results" / "T11"
RESULTS_T11_UNSTABLE = PROJECT_ROOT / "results" / "T11_default_unstable"
AUX_T11 = PROJECT_ROOT / "data" / "processed" / "t11_aux"


def test_t11_artifacts_exist() -> None:
    for fname in (
        "metrics_per_seed.csv",
        "metrics_summary_5seeds.csv",
        "bot_bootstrap_ci.csv",
        "boundary_tie_sensitivity.csv",
        "xgb_vs_lgb_comparison.csv",
        "three_way_comparison.csv",
        "leaf_stability_audit.json",
        "confusion_matrices.json",
        "models_manifest.csv",
        "t11_report.md",
        "run_config.json",
    ):
        p = RESULTS_T11 / fname
        assert p.is_file(), f"Missing T11 artifact: {p}"
        assert p.stat().st_size > 0, f"Empty T11 artifact: {p}"
    # Default unstable archive must remain intact
    assert (RESULTS_T11_UNSTABLE / "discrepancy_lgb_explosion.json").is_file()
    assert (RESULTS_T11_UNSTABLE / "metrics_summary_5seeds.csv").is_file()


def test_t11_all_5_seeds_saved_and_no_test_tuning() -> None:
    cfg = json.loads((RESULTS_T11 / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["params"]["seeds"] == SEEDS
    assert cfg["params"]["test_used_for_tuning_or_early_stopping"] is False
    assert cfg["params"]["appendices_removed"] is False
    assert cfg["stability_config"] == {
        "reg_lambda": 1.0,
        "max_delta_step": 1.0,
        "min_sum_hessian_in_leaf": 1.0,
    }
    assert len(cfg["stability_rationale"]) > 30
    hp = cfg["params"]["hyperparameters"]
    assert hp["num_leaves"] == 31
    assert hp["learning_rate"] == 0.05
    assert hp["n_estimators"] == 400
    assert hp["boosting_type"] == "gbdt"
    assert hp["early_stopping_rounds"] is None

    with (RESULTS_T11 / "metrics_per_seed.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10
    for ds in ("CIC-IDS2017", "LYCOS-IDS2017"):
        assert sorted(int(r["seed"]) for r in rows if r["dataset"] == ds) == SEEDS

    with (RESULTS_T11 / "models_manifest.csv").open("r", encoding="utf-8", newline="") as f:
        man = list(csv.DictReader(f))
    assert len(man) == 20
    for m in man:
        p = PROJECT_ROOT / m["path"]
        assert p.is_file(), f"Missing T11 aux file: {p}"
        assert p.stat().st_size == int(m["size_bytes"])

    # Verify all 10 models built exact 400 rounds (2,400 trees) and valid probabilities
    for ds_slug, exp_test_n in (("cic", 503_991), ("lycos", 367_500)):
        for sd in SEEDS:
            proba = np.load(AUX_T11 / "preds" / f"lgb_{ds_slug}_seed{sd}_test_proba.npy")
            assert proba.shape == (exp_test_n, 6)
            assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)
            booster = lgb.Booster(model_file=str(AUX_T11 / "models" / f"lgb_{ds_slug}_seed{sd}.txt"))
            assert booster.num_trees() == 400 * 6

    # Verify 0 leaves |value| > 50 across all 10 models
    audit = json.loads((RESULTS_T11 / "leaf_stability_audit.json").read_text(encoding="utf-8"))
    assert audit["pass_checks"]["all_10_models_400_rounds"] is True
    assert audit["pass_checks"]["zero_leaves_gt_50"] is True
    assert audit["pass_checks"]["total_leaves_gt_50"] == 0
    assert audit["pass_checks"]["bot_ci_nonzero_both"] is True


def test_t11_bootstrap_sensitivity_and_xgb_comparison_valid() -> None:
    with (RESULTS_T11 / "bot_bootstrap_ci.csv").open("r", encoding="utf-8", newline="") as f:
        brows = list(csv.DictReader(f))
    assert len(brows) == 10
    for r in brows:
        assert int(r["n_bootstrap"]) >= 1000
        lo = float(r["bot_f1_ci_lower_95"])
        pt = float(r["bot_f1_point"])
        hi = float(r["bot_f1_ci_upper_95"])
        assert 0.0 <= lo <= pt <= hi <= 1.0
        assert hi > 0.0, f"Bot F1 CI still collapsed to 0 on {r['dataset']} seed {r['seed']}"

    with (RESULTS_T11 / "boundary_tie_sensitivity.csv").open("r", encoding="utf-8", newline="") as f:
        srows = list(csv.DictReader(f))
    assert len(srows) == 18
    for r in srows:
        if r["dataset"] == "CIC-IDS2017":
            assert int(r["n_test_removed_btie"]) == 16_908
        else:
            assert int(r["n_test_removed_btie"]) == 0
            assert float(r["delta_pp"]) == 0.0

    with (RESULTS_T11 / "xgb_vs_lgb_comparison.csv").open("r", encoding="utf-8", newline="") as f:
        crows = list(csv.DictReader(f))
    assert len(crows) == 24
    with (RESULTS_T11 / "three_way_comparison.csv").open("r", encoding="utf-8", newline="") as f:
        trows = list(csv.DictReader(f))
    assert len(trows) == 24


def test_t11_disk_budget_and_prior_aux_untouched() -> None:
    cfg = json.loads((RESULTS_T11 / "run_config.json").read_text(encoding="utf-8"))
    disk = cfg["extra"]["disk_and_ram"]
    assert disk["within_10gb_budget"] is True
    assert disk["above_20gb_floor"] is True
    assert (PROJECT_ROOT / "data/processed/t08_split/boundary_tie_rows.parquet").is_file()
    assert (PROJECT_ROOT / "data/processed/t09_aux/cic_appendices_flags.parquet").is_file()
    assert (PROJECT_ROOT / "data/processed/t10_aux/models/xgb_cic_seed42.ubj").is_file()


def test_t11_two_checkpoint_additions() -> None:
    rep = (RESULTS_T11 / "t11_report.md").read_text(encoding="utf-8")
    s1 = (
        "CIC Bot F1 dao động mạnh giữa 5 seed (33.04%–46.58%) do biến động Precision (19.79%–30.38%); "
        "đây là hệ quả của time-shift + 33 đặc trưng lỗi, không phải lỗi mô hình; kỳ vọng T15 (loại appendices) "
        "cải thiện — nếu không, cần xem lại heuristic T09"
    )
    s2 = (
        "LightGBM ổn định vượt XGBoost trên LYCOS (+0.36 pp F1_macro, +1.99 pp Bot F1) nhưng kém hơn trên CIC "
        "(−1.01 pp F1_macro, −6.49 pp Bot F1); đây là kết quả khoa học hợp lệ, không phải lỗi cấu hình — "
        "cả 2 mô hình đều dùng cùng split, cùng seed, cùng baseline đặc trưng; kết quả này sẽ được dùng trong "
        "bảng so sánh 3 chiều ở T12"
    )
    assert s1 in rep
    assert s2 in rep

