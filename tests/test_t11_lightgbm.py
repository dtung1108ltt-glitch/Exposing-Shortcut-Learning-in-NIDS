"""Automated verification tests for SHOR-12 / T11 LightGBM baseline (5 seeds)."""

from __future__ import annotations

import csv
import json

import lightgbm as lgb
import numpy as np

from src.t10_xgboost import SEEDS
from src.utils import PROJECT_ROOT

RESULTS_T11 = PROJECT_ROOT / "results" / "T11"
AUX_T11 = PROJECT_ROOT / "data" / "processed" / "t11_aux"


def test_t11_artifacts_exist() -> None:
    for fname in (
        "metrics_per_seed.csv",
        "metrics_summary_5seeds.csv",
        "bot_bootstrap_ci.csv",
        "boundary_tie_sensitivity.csv",
        "xgb_vs_lgb_comparison.csv",
        "confusion_matrices.json",
        "models_manifest.csv",
        "t11_report.md",
        "run_config.json",
    ):
        p = RESULTS_T11 / fname
        assert p.is_file(), f"Missing T11 artifact: {p}"
        assert p.stat().st_size > 0, f"Empty T11 artifact: {p}"


def test_t11_all_5_seeds_saved_and_no_test_tuning() -> None:
    cfg = json.loads((RESULTS_T11 / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["params"]["seeds"] == SEEDS
    assert cfg["params"]["test_used_for_tuning_or_early_stopping"] is False
    assert cfg["params"]["appendices_removed"] is False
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

    for ds_slug, exp_test_n in (("cic", 503_991), ("lycos", 367_500)):
        proba = np.load(AUX_T11 / "preds" / f"lgb_{ds_slug}_seed42_test_proba.npy")
        assert proba.shape == (exp_test_n, 6)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)
        booster = lgb.Booster(model_file=str(AUX_T11 / "models" / f"lgb_{ds_slug}_seed42.txt"))
        assert booster.num_trees() == 400 * 6


def test_t11_bootstrap_sensitivity_and_xgb_comparison_valid() -> None:
    with (RESULTS_T11 / "bot_bootstrap_ci.csv").open("r", encoding="utf-8", newline="") as f:
        brows = list(csv.DictReader(f))
    assert len(brows) == 10
    for r in brows:
        assert int(r["n_bootstrap"]) >= 1000
        assert 0.0 <= float(r["bot_f1_ci_lower_95"]) <= float(r["bot_f1_point"]) <= float(r["bot_f1_ci_upper_95"]) <= 1.0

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
    assert len(crows) == 24  # 12 rows x 2 datasets


def test_t11_disk_budget_and_prior_aux_untouched() -> None:
    cfg = json.loads((RESULTS_T11 / "run_config.json").read_text(encoding="utf-8"))
    disk = cfg["extra"]["disk_and_ram"]
    assert disk["within_10gb_budget"] is True
    assert disk["above_20gb_floor"] is True
    assert (PROJECT_ROOT / "data/processed/t08_split/boundary_tie_rows.parquet").is_file()
    assert (PROJECT_ROOT / "data/processed/t09_aux/cic_appendices_flags.parquet").is_file()
    assert (PROJECT_ROOT / "data/processed/t10_aux/models/xgb_cic_seed42.ubj").is_file()
