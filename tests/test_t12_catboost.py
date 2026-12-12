"""Automated verification tests for SHOR-13 / T12 CatBoost baseline (5 seeds)."""

from __future__ import annotations

import csv
import json

import numpy as np
from catboost import CatBoostClassifier

from src.t10_xgboost import SEEDS
from src.utils import PROJECT_ROOT

RESULTS_T12 = PROJECT_ROOT / "results" / "T12"
AUX_T12 = PROJECT_ROOT / "data" / "processed" / "t12_aux"


def test_t12_artifacts_exist() -> None:
    for fname in (
        "metrics_per_seed.csv",
        "metrics_summary_5seeds.csv",
        "bot_bootstrap_ci.csv",
        "boundary_tie_sensitivity.csv",
        "three_way_comparison.csv",
        "cb_before_after_lr.csv",
        "leaf_stability_audit.json",
        "confusion_matrices.json",
        "models_manifest.csv",
        "t12_report.md",
        "run_config.json",
    ):
        p = RESULTS_T12 / fname
        assert p.is_file(), f"Missing T12 artifact: {p}"
        assert p.stat().st_size > 0, f"Empty T12 artifact: {p}"


def test_t12_all_5_seeds_saved_and_no_test_tuning() -> None:
    cfg = json.loads((RESULTS_T12 / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["params"]["seeds"] == SEEDS
    assert cfg["params"]["test_used_for_tuning_or_early_stopping"] is False
    assert cfg["params"]["appendices_removed"] is False
    hp = cfg["params"]["hyperparameters"]
    assert hp["depth"] == 6
    assert hp["iterations"] == 500
    assert hp["loss_function"] == "MultiClass"
    assert hp["early_stopping_rounds"] is None
    assert cfg["learning_rate"] == 0.1
    assert cfg["learning_rate_rationale"] == (
        "fixed to 0.1 to match XGBoost T10 for fair comparison; GPU auto=0.5 caused 77 leaves >50 and unfair comparison"
    )
    assert (PROJECT_ROOT / "results/T12_default_auto_lr/discrepancy_cb_leaf_overshoot.json").is_file()
    # Binary aux t12_default_auto_lr_aux cleaned in PHAN 2 disk cleanup; 11 archive reports remain intact in results/T12_default_auto_lr/

    with (RESULTS_T12 / "metrics_per_seed.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10
    for ds in ("CIC-IDS2017", "LYCOS-IDS2017"):
        assert sorted(int(r["seed"]) for r in rows if r["dataset"] == ds) == SEEDS

    with (RESULTS_T12 / "models_manifest.csv").open("r", encoding="utf-8", newline="") as f:
        man = list(csv.DictReader(f))
    assert len(man) == 20
    for m in man:
        p = PROJECT_ROOT / m["path"]
        assert p.is_file(), f"Missing T12 aux file: {p}"
        assert p.stat().st_size == int(m["size_bytes"])

    for ds_slug, exp_test_n in (("cic", 503_991), ("lycos", 367_500)):
        for sd in SEEDS:
            proba = np.load(AUX_T12 / "preds" / f"cb_{ds_slug}_seed{sd}_test_proba.npy")
            assert proba.shape == (exp_test_n, 6)
            assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)
            m = CatBoostClassifier()
            m.load_model(str(AUX_T12 / "models" / f"cb_{ds_slug}_seed{sd}.cbm"))
            assert m.tree_count_ == 500

    audit = json.loads((RESULTS_T12 / "leaf_stability_audit.json").read_text(encoding="utf-8"))
    assert audit["pass_checks"]["all_10_models_500_rounds"] is True
    assert audit["pass_checks"]["zero_leaves_gt_50"] is True
    assert audit["pass_checks"]["total_leaves_gt_50"] == 0
    assert audit["pass_checks"]["bot_ci_nonzero_both"] is True


def test_t12_bootstrap_sensitivity_and_three_way_comparison_valid() -> None:
    with (RESULTS_T12 / "bot_bootstrap_ci.csv").open("r", encoding="utf-8", newline="") as f:
        brows = list(csv.DictReader(f))
    assert len(brows) == 10
    for r in brows:
        assert int(r["n_bootstrap"]) >= 1000
        lo = float(r["bot_f1_ci_lower_95"])
        pt = float(r["bot_f1_point"])
        hi = float(r["bot_f1_ci_upper_95"])
        assert 0.0 <= lo <= pt <= hi <= 1.0
        assert hi > 0.0

    with (RESULTS_T12 / "boundary_tie_sensitivity.csv").open("r", encoding="utf-8", newline="") as f:
        srows = list(csv.DictReader(f))
    assert len(srows) == 18
    for r in srows:
        if r["dataset"] == "CIC-IDS2017":
            assert int(r["n_test_removed_btie"]) == 16_908
        else:
            assert int(r["n_test_removed_btie"]) == 0
            assert float(r["delta_pp"]) == 0.0

    with (RESULTS_T12 / "three_way_comparison.csv").open("r", encoding="utf-8", newline="") as f:
        trows = list(csv.DictReader(f))
    assert len(trows) == 24


def test_t12_disk_budget_and_prior_aux_untouched() -> None:
    cfg = json.loads((RESULTS_T12 / "run_config.json").read_text(encoding="utf-8"))
    disk = cfg["extra"]["disk_and_ram"]
    assert disk["within_10gb_budget"] is True
    assert disk["above_20gb_floor"] is True
    assert (PROJECT_ROOT / "data/processed/t08_split/boundary_tie_rows.parquet").is_file()
    assert (PROJECT_ROOT / "data/processed/t09_aux/cic_appendices_flags.parquet").is_file()
    assert (PROJECT_ROOT / "data/processed/t10_aux/models/xgb_cic_seed42.ubj").is_file()
    assert (PROJECT_ROOT / "data/processed/t11_aux/models/lgb_cic_seed42.txt").is_file()
    assert (PROJECT_ROOT / "results/T11_default_unstable/discrepancy_lgb_explosion.json").is_file()
