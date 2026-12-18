"""Automated verification tests for T17 (SHOR-18): TreeSHAP computation."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.t03_clean import MAX_TOTAL_DATA_GB, MIN_FREE_DISK_GB, get_dir_size_bytes, get_free_gb
from src.t06_sync_labels import TARGET_CLASSES
from src.t17_treeshap import (
    ADDITIVITY_TOL_F32,
    ADDITIVITY_TOL_F64,
    PROBA_MATCH_TOL,
    SAMPLE_N,
    SEEDS,
    aggregate_shap_abs_mean,
)
from src.utils import PROJECT_ROOT

T17_RES = PROJECT_ROOT / "results/T17"
T17_DATA = PROJECT_ROOT / "data/processed/t17_shap"
EXPECTED_MODELS = {"XGBoost", "LightGBM", "CatBoost"}
EXPECTED_DATASETS = {"CIC-IDS2017", "LYCOS-IDS2017"}


def test_t17_artifacts_and_convention_exist() -> None:
    expected = [
        "shap_aggregation_convention.json",
        "t17_additivity_audit.csv",
        "t17_runtime_memory_log.csv",
        "t17_global_importance_all_seeds.csv",
        "t17_global_importance_summary.csv",
        "t17_per_class_importance_seed42.csv",
        "t17_expected_values.json",
        "t17_sample_audit.json",
        "t17_report.md",
        "jira_done_comment.md",
        "run_config.json",
    ]
    for name in expected:
        p = T17_RES / name
        assert p.exists() and p.is_file() and p.stat().st_size > 0, f"Missing T17 artifact: {name}"

    conv = json.loads((T17_RES / "shap_aggregation_convention.json").read_text(encoding="utf-8"))
    assert "shap.TreeExplainer" in conv["explainer"]
    assert conv["model_output"] == "raw"
    assert conv["sample_size_per_dataset"] == SAMPLE_N
    assert conv["classes_order"] == list(TARGET_CLASSES)
    assert "mean_c(|S[i, f, c]|)" in conv["per_sample_class_aggregation"]

    cfg = json.loads((T17_RES / "run_config.json").read_text(encoding="utf-8"))
    # Must never leak absolute user home paths
    assert "C:\\Users" not in json.dumps(cfg)
    assert "D:\\" not in str(cfg.get("python_executable", ""))


def test_t17_stratified_sample_no_leakage_and_proportions() -> None:
    sa = json.loads((T17_RES / "t17_sample_audit.json").read_text(encoding="utf-8"))
    for ds_name, ds_slug, sp_rel, n_feat in (
        ("CIC-IDS2017", "cic", "data/processed/t08_split/cic_split_indices.parquet", 70),
        ("LYCOS-IDS2017", "lycos", "data/processed/t08_split/lycos_split_indices.parquet", 73),
    ):
        assert sa[ds_name]["n_sample"] == SAMPLE_N
        assert sa[ds_name]["n_features"] == n_feat

        idx_df = pd.read_parquet(T17_DATA / f"sample_{ds_slug}_indices.parquet")
        assert len(idx_df) == SAMPLE_N
        assert idx_df["row_id"].is_unique
        assert idx_df["test_pos"].is_unique
        assert set(idx_df["label_6class"].unique()) == set(TARGET_CLASSES)

        # Verify zero overlap with train split
        sp = pd.read_parquet(PROJECT_ROOT / sp_rel, columns=["row_id", "chrono_split"])
        train_rids = set(sp.loc[sp["chrono_split"] == "train", "row_id"].to_numpy())
        assert train_rids.isdisjoint(set(idx_df["row_id"].to_numpy()))

        # Verify X_sample and y_sample shapes & finiteness
        X = np.load(T17_DATA / f"sample_{ds_slug}_X.npy")
        y = np.load(T17_DATA / f"sample_{ds_slug}_y.npy")
        assert X.shape == (SAMPLE_N, n_feat)
        assert X.dtype == np.float32
        assert np.isfinite(X).all()
        assert y.shape == (SAMPLE_N,)
        assert np.array_equal(y, idx_df["class_id"].to_numpy(dtype=np.int32))

        for cls_row in sa[ds_name]["class_audit"]:
            assert cls_row["sample_count"] > 0
            assert abs(cls_row["sample_count"] - cls_row["expected_exact"]) <= 1.01


def test_t17_ac1_additivity_and_npy_integrity() -> None:
    add_df = pd.read_csv(T17_RES / "t17_additivity_audit.csv")
    assert len(add_df) == 30  # 3 models x 2 datasets x 5 seeds
    assert set(add_df["model"].unique()) == EXPECTED_MODELS
    assert set(add_df["dataset"].unique()) == EXPECTED_DATASETS
    assert set(add_df["seed"].unique()) == set(SEEDS)
    assert add_df["additivity_pass"].astype(bool).all()
    assert (add_df["max_abs_err_f64"].astype(float) < ADDITIVITY_TOL_F64).all()
    assert (add_df["max_abs_err_f32"].astype(float) < ADDITIVITY_TOL_F32).all()
    assert (add_df["max_proba_abs_diff"].astype(float) < PROBA_MATCH_TOL).all()
    assert (add_df["pred_agree_rate"].astype(float) >= 0.9999).all()

    # Verify all 30 NPY files exist and spot-check seed 42 shapes, finiteness, and aggregation identity
    ev = json.loads((T17_RES / "t17_expected_values.json").read_text(encoding="utf-8"))
    assert len(ev) == 30
    sum_df = pd.read_csv(T17_RES / "t17_global_importance_summary.csv")
    pc_df = pd.read_csv(T17_RES / "t17_per_class_importance_seed42.csv")

    for ds_name, ds_slug, n_feat in (("CIC-IDS2017", "cic", 70), ("LYCOS-IDS2017", "lycos", 73)):
        for model_name, slug in (("XGBoost", "xgb"), ("LightGBM", "lgb"), ("CatBoost", "cb")):
            for seed in SEEDS:
                p = T17_DATA / f"shap_{slug}_{ds_slug}_seed{seed}.npy"
                assert p.exists() and p.stat().st_size > 0
            arr = np.load(T17_DATA / f"shap_{slug}_{ds_slug}_seed42.npy")
            assert arr.shape == (SAMPLE_N, n_feat, len(TARGET_CLASSES))
            assert arr.dtype == np.float32
            assert np.isfinite(arr).all()

            # Check shared aggregation matches saved CSVs exactly
            _, per_cls, glob = aggregate_shap_abs_mean(arr)
            assert np.allclose(glob, per_cls.mean(axis=1), atol=1e-12)

            sub_sum = sum_df[(sum_df["dataset"] == ds_name) & (sum_df["model"] == model_name)].sort_values("feature_idx")
            assert len(sub_sum) == n_feat
            assert np.allclose(sub_sum["seed42_mean_abs_shap"].to_numpy(), glob, atol=1e-7)

            sub_pc = pc_df[(pc_df["dataset"] == ds_name) & (pc_df["model"] == model_name)].sort_values("feature_idx")
            assert len(sub_pc) == n_feat
            assert np.allclose(sub_pc["mean_abs_shap_macro"].to_numpy(), glob, atol=1e-7)


def test_t17_ac2_runtime_memory_and_disk_budget() -> None:
    rt_df = pd.read_csv(T17_RES / "t17_runtime_memory_log.csv")
    assert len(rt_df) == 30
    assert (rt_df["dur_sec"].astype(float) > 0.0).all()
    assert (rt_df["sec_per_1k_rows"].astype(float) > 0.0).all()
    assert (rt_df["peak_ram_mb"].astype(float) > 0.0).all()
    assert (rt_df["npy_size_bytes"].astype(int) > 0).all()

    raw_b = get_dir_size_bytes(PROJECT_ROOT / "data/raw")
    proc_b = get_dir_size_bytes(PROJECT_ROOT / "data/processed")
    total_gb = (raw_b + proc_b) / (1024**3)
    free_d = get_free_gb(PROJECT_ROOT)
    assert total_gb <= MAX_TOTAL_DATA_GB, f"Data budget exceeded: {total_gb:.3f} GiB > {MAX_TOTAL_DATA_GB}"
    assert free_d >= MIN_FREE_DISK_GB, f"Free D: below threshold: {free_d:.3f} GiB < {MIN_FREE_DISK_GB}"
