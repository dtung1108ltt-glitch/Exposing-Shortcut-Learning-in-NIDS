"""T15 (SHOR-16): Controlled ablation experiment — remove identified TCP appendices from CIC-IDS2017.

Retrains the 7 models specified in SHOR-16 on CIC-IDS2017 after removing H1_primary TCP appendices
(601,974 flows: 501,150 train + 100,824 test; keeping 27,694 unknown flows per T09 CHECKPOINT),
using the EXACT same T08 chronological 80/20 split boundaries, 70 CIC features (T05), 5 seeds (42..46),
and fixed hyperparameters from T10-T13 (zero test-set tuning, StandardScaler fit strictly on X_train):
  1. XGBoost (T10 params, GPU cuda)
  2. LightGBM stabilized (T11 params, CPU 16 threads)
  3. CatBoost lr=0.1 (T12 params, GPU)
  4. MLP (T13 params, StandardScaler train-only)
  5. LDA (T13 params, solver='svd', StandardScaler train-only)
  6. QDA (T13 params, reg_param=0.01, StandardScaler train-only)
  7. SVM tuyến tính (SGD, hinge) (T13 params, StandardScaler train-only)

Additional rigorous controls:
- 2x2 Train x Test counterfactual matrix isolating training-set cleanup (C - B on identical 403,167
  clean test rows) from test-set filtering effect (B - A), reusing saved T10-T13 CIC predictions.
- T09 CHECKPOINT sensitivity checks (seed=42 across all 7 models):
  * H1_zero_data (drop is_appendix & act_data_pkt_fwd == 0, 416,828 rows)
  * drop_appendix_and_unknown (drop 601,974 appendix + 27,694 unknown = 629,668 rows)
  * boundary_tie test exclusion check on primary H1_primary models
- Numerical stability audit on all 35 primary + 14 sensitivity models + internal consistency audit
  (confusion matrix vs sklearn metrics < 1e-9).
- Train-only residual feature-bug diagnostics (T07 33 buggy features, duplicate column, SYN==PSH,
  remaining negatives, rank/condition number, skewness) for AC2 root-cause analysis.
- Compact uint8 prediction cache under data/processed/t15_aux/t15_test_ypred.npz (~1.5 MiB) to
  preserve the <= 10 GB disk budget.
"""

from __future__ import annotations

import csv
import gc
import json
import time
import warnings
from pathlib import Path
from typing import Any

import catboost
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostError
from scipy.stats import skew
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.t03_clean import (
    MAX_TOTAL_DATA_GB,
    MIN_FREE_DISK_GB,
    get_dir_size_bytes,
    get_free_gb,
    get_peak_ram_mb,
)
from src.t05_drop_identifiers import assert_no_identifiers
from src.t06_sync_labels import TARGET_CLASSES
from src.t10_xgboost import (
    BOOTSTRAP_N,
    BOOTSTRAP_SEED,
    NUM_CLASSES,
    SEEDS,
    XGB_PARAMS,
    load_split_matrices,
)
from src.t11_lightgbm import LGB_PARAMS, _audit_booster_leaves
from src.t12_catboost import CB_BASE_PARAMS, _audit_catboost_leaves
from src.t13_baselines import MLP_BASE_PARAMS, _audit_mlp
from src.t13_baselines_ext import (
    LDA_BASE_PARAMS,
    QDA_BASE_PARAMS,
    SVM_BASE_PARAMS,
    _audit_lda,
    _audit_qda,
)
from src.t14_rq1_eval import (
    BOT_IDX,
    NON_BOT_IDXS,
    _load_temporal_ypred,
    _metrics_from_cm,
    _stratified_bootstrap_all_metrics,
)
from src.utils import PROJECT_ROOT, now_vn_iso, save_run_config, set_seed, sha256_file

T15_MODELS: list[tuple[str, str, str, bool, bool]] = [
    # (display_name, family, slug, is_deterministic_5seeds, needs_scaler)
    ("XGBoost", "boosting", "xgb", True, False),
    ("LightGBM", "boosting", "lgb", False, False),
    ("CatBoost", "boosting", "cb", False, False),
    ("MLP", "baseline", "mlp", False, True),
    ("LDA", "baseline", "lda", True, True),
    ("QDA", "baseline", "qda", True, True),
    ("SVM tuyến tính (SGD, hinge)", "baseline", "svm", False, True),
]

LINEAR_SMOOTH_MODELS = {"LDA", "SVM tuyến tính (SGD, hinge)", "QDA", "MLP"}
BOOSTING_MODELS = {"XGBoost", "LightGBM", "CatBoost"}


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _audit_svm_model(model: SGDClassifier, n_conv_warn: int, dataset_name: str, seed: int) -> dict[str, Any]:
    coef = np.asarray(model.coef_, dtype=np.float64).ravel()
    intercept = np.asarray(model.intercept_, dtype=np.float64).ravel()
    all_w = np.concatenate([coef, intercept])
    n_nan = int(np.isnan(all_w).sum())
    n_inf = int(np.isinf(all_w).sum())
    return {
        "model": "SVM tuyến tính (SGD, hinge)",
        "dataset": dataset_name,
        "seed": seed,
        "n_iter": int(getattr(model, "n_iter_", 0)),
        "max_iter": int(SVM_BASE_PARAMS["max_iter"]),
        "n_convergence_warnings": int(n_conv_warn),
        "n_params": int(all_w.size),
        "n_nan_weights": n_nan,
        "n_inf_weights": n_inf,
        "n_nan_inf_weights": n_nan + n_inf,
        "max_abs_weight": round(float(np.nanmax(np.abs(all_w))), 6) if all_w.size else 0.0,
    }


def _audit_xgb_model(model: xgb.XGBClassifier, dataset_name: str, seed: int) -> dict[str, Any]:
    booster = model.get_booster()
    df = booster.trees_to_dataframe()
    leaves = df.loc[df["Feature"] == "Leaf", "Gain"].to_numpy(dtype=np.float64)
    n_trees = int(booster.num_boosted_rounds() * NUM_CLASSES)
    expected = int(XGB_PARAMS["n_estimators"] * NUM_CLASSES)
    return {
        "model": "XGBoost",
        "dataset": dataset_name,
        "seed": seed,
        "num_trees_built": n_trees,
        "expected_trees": expected,
        "completed_all_rounds": bool(n_trees == expected),
        "n_leaves_total": int(len(leaves)),
        "min_leaf": round(float(np.nanmin(leaves)), 6) if len(leaves) else 0.0,
        "max_leaf": round(float(np.nanmax(leaves)), 6) if len(leaves) else 0.0,
        "n_abs_gt_50": int((np.abs(leaves) > 50.0).sum()) if len(leaves) else 0,
        "n_nan_inf": int((~np.isfinite(leaves)).sum()) if len(leaves) else 0,
    }


def _check_internal_consistency(y_true: np.ndarray, y_pred: np.ndarray, cm_metrics: dict[str, Any]) -> dict[str, Any]:
    labels = list(range(NUM_CLASSES))
    sk_acc = float(accuracy_score(y_true, y_pred))
    sk_prec = float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    sk_rec = float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    sk_f1_6 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    sk_f1_w = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    sk_mcc = float(matthews_corrcoef(y_true, y_pred))
    diffs = {
        "accuracy": abs(cm_metrics["accuracy"] - sk_acc),
        "precision_macro": abs(cm_metrics["precision_macro"] - sk_prec),
        "recall_macro": abs(cm_metrics["recall_macro"] - sk_rec),
        "f1_macro_6cls": abs(cm_metrics["f1_macro_6cls"] - sk_f1_6),
        "f1_weighted": abs(cm_metrics["f1_weighted"] - sk_f1_w),
        "mcc": abs(cm_metrics["mcc"] - sk_mcc),
    }
    max_diff = max(diffs.values())
    return {
        "consistent": bool(max_diff < 1e-9),
        "max_abs_diff": float(max_diff),
        "diffs": diffs,
    }


def _fit_predict_one(
    model_name: str,
    slug: str,
    seed: int,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_tr_scaled: np.ndarray,
    X_eval_dict: dict[str, tuple[np.ndarray, np.ndarray]],
    variant_label: str,
    tmp_dir: Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any], float, float]:
    """Train one model on train split and predict on every requested evaluation split.

    X_eval_dict maps split_key -> (X_raw, X_scaled) where X_scaled was transformed ONLY using
    StandardScaler fit on X_tr (strict zero leakage).
    """
    set_seed(seed)
    t_fit0 = time.perf_counter()
    preds: dict[str, np.ndarray] = {}
    audit: dict[str, Any] = {}

    if slug == "xgb":
        p = dict(XGB_PARAMS)
        p.pop("early_stopping_rounds", None)
        p["random_state"] = seed
        model = xgb.XGBClassifier(**p)
        model.fit(X_tr, y_tr, verbose=False)
        fit_sec = round(time.perf_counter() - t_fit0, 2)
        audit = _audit_xgb_model(model, variant_label, seed)
        t_pred0 = time.perf_counter()
        for k, (x_raw, _) in X_eval_dict.items():
            proba = model.predict_proba(x_raw)
            preds[k] = np.argmax(proba, axis=1).astype(np.int32)
        pred_sec = round(time.perf_counter() - t_pred0, 2)

    elif slug == "lgb":
        p = dict(LGB_PARAMS)
        p.pop("early_stopping_rounds", None)
        p["random_state"] = seed
        p["data_random_seed"] = seed
        p["feature_fraction_seed"] = seed
        p["bagging_seed"] = seed
        model = lgb.LGBMClassifier(**p)
        model.fit(X_tr, y_tr)
        fit_sec = round(time.perf_counter() - t_fit0, 2)
        audit = _audit_booster_leaves(model.booster_, variant_label, seed)
        audit["model"] = "LightGBM"
        audit["n_nan_inf"] = audit.get("n_nan", 0)
        t_pred0 = time.perf_counter()
        for k, (x_raw, _) in X_eval_dict.items():
            proba = model.predict_proba(x_raw)
            preds[k] = np.argmax(proba, axis=1).astype(np.int32)
        pred_sec = round(time.perf_counter() - t_pred0, 2)

    elif slug == "cb":
        p = dict(CB_BASE_PARAMS)
        p["random_seed"] = seed
        try:
            model = CatBoostClassifier(**p)
            model.fit(X_tr, y_tr)
        except CatBoostError:
            p["task_type"] = "CPU"
            model = CatBoostClassifier(**p)
            model.fit(X_tr, y_tr)
        fit_sec = round(time.perf_counter() - t_fit0, 2)
        audit = _audit_catboost_leaves(model, variant_label, seed, tmp_dir)
        audit["model"] = "CatBoost"
        audit["n_nan_inf"] = audit.get("n_nan", 0)
        t_pred0 = time.perf_counter()
        for k, (x_raw, _) in X_eval_dict.items():
            proba = model.predict_proba(x_raw)
            preds[k] = np.argmax(proba, axis=1).astype(np.int32)
        pred_sec = round(time.perf_counter() - t_pred0, 2)

    elif slug == "mlp":
        p = dict(MLP_BASE_PARAMS)
        p["random_state"] = seed
        model = MLPClassifier(**p)
        model.fit(X_tr_scaled, y_tr)
        fit_sec = round(time.perf_counter() - t_fit0, 2)
        audit = _audit_mlp(model, variant_label, seed)
        t_pred0 = time.perf_counter()
        for k, (_, x_sc) in X_eval_dict.items():
            proba = model.predict_proba(x_sc)
            preds[k] = np.argmax(proba, axis=1).astype(np.int32)
        pred_sec = round(time.perf_counter() - t_pred0, 2)

    elif slug == "lda":
        model = LinearDiscriminantAnalysis(solver=LDA_BASE_PARAMS["solver"])
        model.fit(X_tr_scaled, y_tr)
        fit_sec = round(time.perf_counter() - t_fit0, 2)
        audit = _audit_lda(model, variant_label, seed)
        t_pred0 = time.perf_counter()
        for k, (_, x_sc) in X_eval_dict.items():
            proba = model.predict_proba(x_sc)
            preds[k] = np.argmax(proba, axis=1).astype(np.int32)
        pred_sec = round(time.perf_counter() - t_pred0, 2)

    elif slug == "qda":
        model = QuadraticDiscriminantAnalysis(
            reg_param=float(QDA_BASE_PARAMS["reg_param"]),
            tol=float(QDA_BASE_PARAMS["tol"]),
        )
        model.fit(X_tr_scaled, y_tr)
        fit_sec = round(time.perf_counter() - t_fit0, 2)
        t_pred0 = time.perf_counter()
        first_proba = None
        for k, (_, x_sc) in X_eval_dict.items():
            proba = model.predict_proba(x_sc)
            if first_proba is None:
                first_proba = proba
            preds[k] = np.argmax(proba, axis=1).astype(np.int32)
        pred_sec = round(time.perf_counter() - t_pred0, 2)
        audit = _audit_qda(model, first_proba, variant_label, seed)

    elif slug == "svm":
        n_conv_warn = 0
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always", ConvergenceWarning)
            model = SGDClassifier(
                loss=SVM_BASE_PARAMS["loss"],
                penalty=SVM_BASE_PARAMS["penalty"],
                alpha=float(SVM_BASE_PARAMS["alpha"]),
                max_iter=int(SVM_BASE_PARAMS["max_iter"]),
                tol=float(SVM_BASE_PARAMS["tol"]),
                n_jobs=int(SVM_BASE_PARAMS["n_jobs"]),
                random_state=seed,
            )
            model.fit(X_tr_scaled, y_tr)
            n_conv_warn = sum(1 for w in w_list if issubclass(w.category, ConvergenceWarning))
        fit_sec = round(time.perf_counter() - t_fit0, 2)
        audit = _audit_svm_model(model, n_conv_warn, variant_label, seed)
        t_pred0 = time.perf_counter()
        for k, (_, x_sc) in X_eval_dict.items():
            scores = model.decision_function(x_sc)
            preds[k] = np.argmax(scores, axis=1).astype(np.int32)
        pred_sec = round(time.perf_counter() - t_pred0, 2)
    else:
        raise ValueError(f"Unknown model slug: {slug}")

    del model
    return preds, audit, fit_sec, pred_sec


def _compute_residual_bug_diagnostics(
    X_train_orig: np.ndarray,
    X_train_no_app: np.ndarray,
    y_train_no_app: np.ndarray,
    feature_cols: list[str],
    mapping_csv_path: Path,
    lycos_schema: dict[str, Any],
    lycos_split_path: Path,
) -> dict[str, Any]:
    """Train-only quantitative audit of remaining CIC feature bugs after removing appendices."""
    mapping_df = pd.read_csv(mapping_csv_path)
    buggy_rows = mapping_df.loc[mapping_df["flag_buggy"].astype(bool)]
    buggy_set = set(buggy_rows["cic_name"].astype(str))
    present_buggy = [c for c in feature_cols if c in buggy_set]
    col_idx = {c: i for i, c in enumerate(feature_cols)}

    # 1. Negative counts on T07 negative-value buggy features (orig vs no_app)
    neg_features = [
        c
        for c in present_buggy
        if "negative_value_bug"
        in str(mapping_df.loc[mapping_df["cic_name"] == c, "error_flags"].iloc[0])
    ]
    neg_comparison: list[dict[str, Any]] = []
    for c in neg_features:
        idx = col_idx[c]
        n_orig = int((X_train_orig[:, idx] < 0).sum())
        n_clean = int((X_train_no_app[:, idx] < 0).sum())
        pct_remaining = round(100.0 * n_clean / n_orig, 2) if n_orig > 0 else 0.0
        neg_comparison.append(
            {
                "feature": c,
                "train_neg_orig": n_orig,
                "train_neg_no_app": n_clean,
                "pct_remaining": pct_remaining,
                "min_val_no_app": float(np.min(X_train_no_app[:, idx])),
            }
        )

    # 2. Exact structural bugs surviving 100% of rows
    dup_exact = False
    if "Fwd Header Length" in col_idx and "Fwd Header Length.1" in col_idx:
        dup_exact = bool(
            np.array_equal(
                X_train_no_app[:, col_idx["Fwd Header Length"]],
                X_train_no_app[:, col_idx["Fwd Header Length.1"]],
            )
        )
    syn_eq_psh = False
    if "SYN Flag Count" in col_idx and "Fwd PSH Flags" in col_idx:
        syn_eq_psh = bool(
            np.array_equal(
                X_train_no_app[:, col_idx["SYN Flag Count"]],
                X_train_no_app[:, col_idx["Fwd PSH Flags"]],
            )
        )

    # 3. Collinearity, zero-variance after filtering, effective rank & condition number on standardized X_train
    def _matrix_health(X_mat: np.ndarray, cols: list[str]) -> dict[str, Any]:
        stds = np.std(X_mat.astype(np.float64), axis=0)
        zero_var_cols = [cols[i] for i, s in enumerate(stds) if s == 0.0]
        # Subsample deterministically (100k rows) for fast SVD/skew/corr health audit
        rng = np.random.default_rng(42)
        n_sub = min(100_000, len(X_mat))
        sub_idx = rng.choice(len(X_mat), size=n_sub, replace=False)
        X_sub = X_mat[sub_idx].astype(np.float64)
        scaler = StandardScaler()
        X_sc = scaler.fit_transform(X_sub)
        # Replace zero-std columns with 0 (already 0 from StandardScaler)
        svals = np.linalg.svd(X_sc, compute_uv=False)
        eff_rank = int((svals > 1e-6 * svals[0]).sum()) if len(svals) else 0
        cond_nonzero = float(svals[0] / svals[eff_rank - 1]) if eff_rank > 0 else float("inf")
        n_near_zero_sv = int((svals < 1e-4 * svals[0]).sum()) if len(svals) else 0
        skews = np.abs(skew(X_sub, axis=0, nan_policy="omit"))
        skews = np.where(np.isfinite(skews), skews, 0.0)
        n_extreme_skew_10 = int((skews > 10.0).sum())
        n_extreme_skew_100 = int((skews > 100.0).sum())
        top_skew_idx = np.argsort(skews)[::-1][:8]
        top_skew_feats = [
            {"feature": cols[i], "abs_skew": round(float(skews[i]), 2)} for i in top_skew_idx
        ]
        # Correlation pairs |r| >= 0.999
        valid = stds > 0
        corr = np.corrcoef(X_sub[:, valid], rowvar=False)
        iu = np.triu_indices(corr.shape[0], k=1)
        n_corr_999 = int((np.abs(corr[iu]) >= 0.999).sum())
        return {
            "n_rows": int(len(X_mat)),
            "n_features": int(len(cols)),
            "zero_var_cols_after_filter": zero_var_cols,
            "effective_rank": eff_rank,
            "rank_deficiency": int(len(cols) - eff_rank),
            "n_near_zero_singular_values": n_near_zero_sv,
            "condition_number_eff_rank": round(cond_nonzero, 2),
            "n_corr_ge_0999_pairs": n_corr_999,
            "n_features_abs_skew_gt_10": n_extreme_skew_10,
            "n_features_abs_skew_gt_100": n_extreme_skew_100,
            "median_abs_skew": round(float(np.median(skews)), 2),
            "top_skewed_features": top_skew_feats,
        }

    cic_orig_health = _matrix_health(X_train_orig, feature_cols)
    cic_clean_health = _matrix_health(X_train_no_app, feature_cols)

    # Load LYCOS X_train briefly for direct feature-space health comparison
    lycos_data = load_split_matrices("LYCOS-IDS2017", lycos_schema, lycos_split_path, set())
    lycos_health = _matrix_health(lycos_data["X_train"], lycos_data["feature_cols"])
    del lycos_data
    gc.collect()

    # Check QDA reg_param=0.0 on CIC_no_app X_train (does exact duplicate still break QDA?)
    scaler_chk = StandardScaler()
    X_chk = scaler_chk.fit_transform(X_train_no_app[:200_000].astype(np.float64))
    y_chk = y_train_no_app[:200_000]
    qda_reg0_error = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            QuadraticDiscriminantAnalysis(reg_param=0.0).fit(X_chk, y_chk)
    except Exception as exc:
        qda_reg0_error = f"{type(exc).__name__}: {exc}"
    del X_chk

    return {
        "n_t07_buggy_features_in_cic_matrix": int(len(present_buggy)),
        "exact_duplicate_fwd_header_len_persists_100pct": dup_exact,
        "syn_flag_equals_fwd_psh_persists_100pct": syn_eq_psh,
        "qda_reg_param_0_train_error": qda_reg0_error,
        "negative_value_bugs_train_audit": neg_comparison,
        "matrix_health_train_only": {
            "CIC_orig": cic_orig_health,
            "CIC_no_app": cic_clean_health,
            "LYCOS": lycos_health,
        },
        "t07_bug_categories_surviving_appendix_removal": [
            "duplicate_feature: Fwd Header Length == Fwd Header Length.1 (100% dòng, gây suy biến hạng ma trận hiệp phương sai LDA/QDA)",
            "flag_corruption: SYN Flag Count == Fwd PSH Flags (100% dòng, mất hoàn toàn tín hiệu bắt tay TCP SYN thật)",
            "negative_value_bugs: Flow Duration, Flow Bytes/s, Flow Packets/s, Flow IAT Mean/Max/Min, Fwd IAT Min, Fwd/Bwd Header Length vẫn giữ giá trị âm lớn sau khi bỏ appendices",
            "off_by_one_and_bulk_subflow_bugs: Packet Length Mean/Std/Variance, Subflow*, Avg*, Active/Idle, Init_Win_bytes_backward bị lỗi công thức CICFlowMeter trên mọi luồng TCP dài (không phải appendices)",
            "cic_bot_time_shift_and_minority_imbalance: ngay cả khi loại 46.55% appendices Bot ở tập train (giảm từ 1,564 xuống 836 mẫu), các mô hình tuyến tính/bậc hai (LDA/QDA/SVM) vẫn gặp dịch chuyển phân phối thời gian và đa cộng tuyến/độ lệch phân phối cực đại (skewness > 100)",
        ],
    }


def _gap_closure_pct(cic_orig: float, cic_no_app: float, lycos: float) -> float | None:
    denom = lycos - cic_orig
    if abs(denom) < 1e-12:
        return None
    return round(100.0 * (cic_no_app - cic_orig) / denom, 2)


def _fmt_pct(mean: float, std: float, dec: int = 2) -> str:
    return f"{mean * 100:.{dec}f}% ± {std * 100:.{dec}f}%"


def _fmt_pp(delta: float, dec: int = 2) -> str:
    return f"{delta * 100:+.{dec}f} pp"


def main() -> None:
    t_start = time.perf_counter()
    results_dir = PROJECT_ROOT / "results/T15"
    results_dir.mkdir(parents=True, exist_ok=True)
    aux_dir = PROJECT_ROOT / "data/processed/t15_aux"
    aux_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = PROJECT_ROOT / ".tmp/t15"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load schemas, T08 split, T09 appendix flags, T14 reference tables
    schema = json.loads((PROJECT_ROOT / "results/T05/feature_schema.json").read_text(encoding="utf-8"))
    cic_schema = schema["CIC-IDS2017"]
    lycos_schema = schema["LYCOS-IDS2017"]

    cic_split_path = PROJECT_ROOT / "data/processed/t08_split/cic_split_indices.parquet"
    lycos_split_path = PROJECT_ROOT / "data/processed/t08_split/lycos_split_indices.parquet"
    btie_path = PROJECT_ROOT / "data/processed/t08_split/boundary_tie_rows.parquet"
    flags_path = PROJECT_ROOT / "data/processed/t09_aux/cic_appendices_flags.parquet"

    btie_df = pd.read_parquet(btie_path)
    cic_btie_rids = set(btie_df.loc[btie_df["dataset"] == "CIC-IDS2017", "row_id"].astype(int).tolist())
    del btie_df

    print("[T15] Loading CIC-IDS2017 T08 split matrices (zero matrix duplication)...", flush=True)
    cic_data = load_split_matrices("CIC-IDS2017", cic_schema, cic_split_path, cic_btie_rids)
    feature_cols: list[str] = cic_data["feature_cols"]
    X_train_orig: np.ndarray = cic_data["X_train"]
    y_train_orig: np.ndarray = cic_data["y_train"]
    X_test_orig: np.ndarray = cic_data["X_test"]
    y_test_orig: np.ndarray = cic_data["y_test"]
    test_is_btie_orig: np.ndarray = cic_data["test_is_btie"]
    test_rids_orig: np.ndarray = cic_data["test_row_ids"]

    # Align T09 flags strictly with T08 train/test row order
    sp_cic = pd.read_parquet(cic_split_path, columns=["row_id", "chrono_split", "class_id"])
    fl_cic = pd.read_parquet(
        flags_path,
        columns=["row_id", "chrono_split", "class_id", "appendix_status", "is_appendix", "is_boundary_tie"],
    )
    if not np.array_equal(sp_cic["row_id"].to_numpy(), fl_cic["row_id"].to_numpy()):
        raise RuntimeError("row_id order mismatch between cic_split_indices and cic_appendices_flags!")
    if not np.array_equal(sp_cic["chrono_split"].astype(str).to_numpy(), fl_cic["chrono_split"].astype(str).to_numpy()):
        raise RuntimeError("chrono_split mismatch between T08 and T09!")
    if not np.array_equal(sp_cic["class_id"].to_numpy(), fl_cic["class_id"].to_numpy()):
        raise RuntimeError("class_id mismatch between T08 and T09!")

    is_train_row = sp_cic["chrono_split"].astype(str).to_numpy() == "train"
    is_test_row = sp_cic["chrono_split"].astype(str).to_numpy() == "test"
    train_rids_orig = sp_cic.loc[is_train_row, "row_id"].to_numpy(dtype=np.int64)
    if not np.array_equal(sp_cic.loc[is_test_row, "row_id"].to_numpy(dtype=np.int64), test_rids_orig):
        raise RuntimeError("Test row_id ordering mismatch!")

    tr_is_app = fl_cic.loc[is_train_row, "is_appendix"].to_numpy(dtype=bool)
    te_is_app = fl_cic.loc[is_test_row, "is_appendix"].to_numpy(dtype=bool)
    tr_status = fl_cic.loc[is_train_row, "appendix_status"].astype(str).to_numpy()
    te_status = fl_cic.loc[is_test_row, "appendix_status"].astype(str).to_numpy()
    del sp_cic, fl_cic

    # Primary mask: H1_primary (drop is_appendix == True, keep unknown per T09 CHECKPOINT)
    tr_keep_h1 = ~tr_is_app
    te_keep_h1 = ~te_is_app
    n_train_orig = int(len(y_train_orig))
    n_test_orig = int(len(y_test_orig))
    n_train_h1 = int(tr_keep_h1.sum())
    n_test_h1 = int(te_keep_h1.sum())
    n_drop_train_h1 = n_train_orig - n_train_h1
    n_drop_test_h1 = n_test_orig - n_test_h1
    assert n_drop_train_h1 + n_drop_test_h1 == 601_974, f"Expected 601,974 appendices, got {n_drop_train_h1 + n_drop_test_h1}"

    # Sensitivity mask 1: H1_zero_data (is_appendix & act_data_pkt_fwd == 0)
    act_idx = feature_cols.index("act_data_pkt_fwd")
    tr_is_zero_data = tr_is_app & (X_train_orig[:, act_idx] == 0.0)
    te_is_zero_data = te_is_app & (X_test_orig[:, act_idx] == 0.0)
    n_drop_zero_data = int(tr_is_zero_data.sum() + te_is_zero_data.sum())
    assert n_drop_zero_data == 416_828, f"Expected 416,828 H1_zero_data, got {n_drop_zero_data}"

    # Sensitivity mask 2: drop BOTH appendix AND unknown
    tr_keep_no_unk = tr_status == "non_appendix"
    te_keep_no_unk = te_status == "non_appendix"
    n_drop_app_unk = int((~tr_keep_no_unk).sum() + (~te_keep_no_unk).sum())
    assert n_drop_app_unk == 629_668, f"Expected 629,668 appendix+unknown, got {n_drop_app_unk}"

    print(
        f"[T15] Masks verified: H1_primary train={n_train_h1:,} (dropped {n_drop_train_h1:,}), "
        f"test={n_test_h1:,} (dropped {n_drop_test_h1:,}); "
        f"H1_zero_data dropped={n_drop_zero_data:,}; drop_app_unk dropped={n_drop_app_unk:,}",
        flush=True,
    )

    # Slice primary H1_primary matrices
    X_train_h1 = X_train_orig[tr_keep_h1]
    y_train_h1 = y_train_orig[tr_keep_h1]
    X_test_h1 = X_test_orig[te_keep_h1]
    y_test_h1 = y_test_orig[te_keep_h1]
    test_is_btie_h1 = test_is_btie_orig[te_keep_h1]
    keep_no_btie_h1 = ~test_is_btie_h1

    # Verify all 6 classes remain populated in both train & test
    for split_lbl, y_arr in [("train_h1", y_train_h1), ("test_h1", y_test_h1)]:
        counts = np.bincount(y_arr, minlength=NUM_CLASSES)
        if np.any(counts == 0):
            raise RuntimeError(f"Empty class in {split_lbl}: {counts.tolist()}")

    # Fit StandardScaler STRICTLY on X_train_h1 (zero test leakage)
    print("[T15] Fitting StandardScaler strictly on CIC_no_app X_train (H1_primary)...", flush=True)
    scaler_h1 = StandardScaler()
    X_train_h1_sc = scaler_h1.fit_transform(X_train_h1).astype(np.float32, copy=False)
    X_test_h1_sc = scaler_h1.transform(X_test_h1).astype(np.float32, copy=False)
    X_test_orig_sc = scaler_h1.transform(X_test_orig).astype(np.float32, copy=False)

    eval_dict_h1 = {
        "test_no_app": (X_test_h1, X_test_h1_sc),
        "test_orig": (X_test_orig, X_test_orig_sc),
    }

    # 2. Load T14 authoritative reference tables (CIC gốc & LYCOS)
    rq1_main_df = pd.read_csv(PROJECT_ROOT / "results/T14/rq1_main_table.csv")
    rq1_pc_df = pd.read_csv(PROJECT_ROOT / "results/T14/rq1_per_class_table.csv")

    def _ref_main(dataset: str, model_name: str) -> dict[str, Any]:
        sub = rq1_main_df.loc[(rq1_main_df["dataset"] == dataset) & (rq1_main_df["model"] == model_name)]
        if len(sub) != 1:
            raise RuntimeError(f"Missing T14 reference row for ({dataset}, {model_name})")
        return sub.iloc[0].to_dict()

    # 3. Compute 2x2 cell (B): Train=CIC_orig, Test=CIC_no_app from saved T10-T13 predictions
    print("[T15] Computing 2x2 counterfactual cell B (Train=CIC_orig, Test=CIC_no_app) from T10-T13 preds...", flush=True)
    t13_npz = np.load(PROJECT_ROOT / "data/processed/t13_aux/t13_test_ypred.npz")
    cell_b_summary: dict[str, dict[str, Any]] = {}
    for m_name, m_fam, slug, is_det, _ in T15_MODELS:
        seed_ms: list[dict[str, Any]] = []
        for seed in SEEDS:
            yp_orig = _load_temporal_ypred(slug, "cic", seed, t13_npz)
            yp_clean_test = yp_orig[te_keep_h1]
            cm_b = confusion_matrix(y_test_h1, yp_clean_test, labels=list(range(NUM_CLASSES)))
            seed_ms.append(_metrics_from_cm(cm_b))
        cell_b_summary[m_name] = {
            "accuracy_mean": float(np.mean([m["accuracy"] for m in seed_ms])),
            "accuracy_std": float(np.std([m["accuracy"] for m in seed_ms], ddof=1)),
            "f1_macro_6cls_mean": float(np.mean([m["f1_macro_6cls"] for m in seed_ms])),
            "f1_macro_6cls_std": float(np.std([m["f1_macro_6cls"] for m in seed_ms], ddof=1)),
            "f1_macro_5cls_mean": float(np.mean([m["f1_macro_5cls_no_bot"] for m in seed_ms])),
            "f1_macro_5cls_std": float(np.std([m["f1_macro_5cls_no_bot"] for m in seed_ms], ddof=1)),
            "mcc_mean": float(np.mean([m["mcc"] for m in seed_ms])),
            "mcc_std": float(np.std([m["mcc"] for m in seed_ms], ddof=1)),
            "fpr_mean": float(np.mean([m["fpr"] for m in seed_ms])),
            "fpr_std": float(np.std([m["fpr"] for m in seed_ms], ddof=1)),
            "f1_bot_mean": float(np.mean([m["per_class_f1"][BOT_IDX] for m in seed_ms])),
            "f1_bot_std": float(np.std([m["per_class_f1"][BOT_IDX] for m in seed_ms], ddof=1)),
        }
    t13_npz.close()

    # 4. PRIMARY EXPERIMENT: Train 7 models x 5 seeds = 35 runs on CIC_no_app (H1_primary)
    per_seed_rows: list[dict[str, Any]] = []
    comparison_3way_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    decomp_2x2_rows: list[dict[str, Any]] = []
    false_alarm_rows: list[dict[str, Any]] = []
    btie_sens_rows: list[dict[str, Any]] = []
    cms_export: dict[str, Any] = {}
    stability_audits: list[dict[str, Any]] = []
    consistency_audits: list[dict[str, Any]] = []
    ypred_cache: dict[str, np.ndarray] = {}

    for m_name, m_fam, slug, is_det, _ in T15_MODELS:
        print(f"[T15-PRIMARY] Training {m_name} (5 seeds 42..46 on CIC_no_app H1_primary)...", flush=True)
        seed_ms_c: list[dict[str, Any]] = []
        seed_ms_d: list[dict[str, Any]] = []
        seed_ms_nobtie: list[dict[str, Any]] = []
        seed_cms_c: list[np.ndarray] = []

        for seed in SEEDS:
            preds, audit, fit_sec, pred_sec = _fit_predict_one(
                m_name,
                slug,
                seed,
                X_train_h1,
                y_train_h1,
                X_train_h1_sc,
                eval_dict_h1,
                "CIC_no_app_H1_primary",
                tmp_dir,
            )
            yp_c = preds["test_no_app"]
            yp_d = preds["test_orig"]
            ypred_cache[f"{slug}_h1_test_no_app_seed{seed}"] = yp_c.astype(np.uint8)
            ypred_cache[f"{slug}_h1_test_orig_seed{seed}"] = yp_d.astype(np.uint8)

            cm_c = confusion_matrix(y_test_h1, yp_c, labels=list(range(NUM_CLASSES)))
            cm_d = confusion_matrix(y_test_orig, yp_d, labels=list(range(NUM_CLASSES)))
            cm_nb = confusion_matrix(y_test_h1[keep_no_btie_h1], yp_c[keep_no_btie_h1], labels=list(range(NUM_CLASSES)))

            m_c = _metrics_from_cm(cm_c)
            m_d = _metrics_from_cm(cm_d)
            m_nb = _metrics_from_cm(cm_nb)
            chk = _check_internal_consistency(y_test_h1, yp_c, m_c)

            seed_ms_c.append(m_c)
            seed_ms_d.append(m_d)
            seed_ms_nobtie.append(m_nb)
            seed_cms_c.append(cm_c)

            audit["fit_sec"] = fit_sec
            audit["pred_sec"] = pred_sec
            stability_audits.append(audit)
            consistency_audits.append(
                {
                    "model": m_name,
                    "seed": seed,
                    "consistent": chk["consistent"],
                    "max_abs_diff": chk["max_abs_diff"],
                }
            )

            per_seed_rows.append(
                {
                    "variant": "H1_primary",
                    "model": m_name,
                    "family": m_fam,
                    "seed": seed,
                    "n_train": n_train_h1,
                    "n_test": n_test_h1,
                    "accuracy": round(m_c["accuracy"], 6),
                    "precision_macro": round(m_c["precision_macro"], 6),
                    "recall_macro": round(m_c["recall_macro"], 6),
                    "f1_macro_6cls": round(m_c["f1_macro_6cls"], 6),
                    "f1_macro_5cls_no_bot": round(m_c["f1_macro_5cls_no_bot"], 6),
                    "f1_weighted": round(m_c["f1_weighted"], 6),
                    "mcc": round(m_c["mcc"], 6),
                    "fpr": round(m_c["fpr"], 6),
                    "f1_Benign": round(m_c["per_class_f1"][0], 6),
                    "f1_DoS_DDoS": round(m_c["per_class_f1"][1], 6),
                    "f1_PortScan": round(m_c["per_class_f1"][2], 6),
                    "f1_Brute_Force": round(m_c["per_class_f1"][3], 6),
                    "f1_Web_Attack": round(m_c["per_class_f1"][4], 6),
                    "f1_Bot": round(m_c["per_class_f1"][5], 6),
                    "fit_sec": fit_sec,
                    "pred_sec": pred_sec,
                }
            )
            print(
                f"  [{m_name} seed={seed}] Macro-F1(6)={m_c['f1_macro_6cls']*100:.2f}%, "
                f"5cls={m_c['f1_macro_5cls_no_bot']*100:.2f}%, Bot={m_c['per_class_f1'][BOT_IDX]*100:.2f}%, "
                f"FPR={m_c['fpr']*100:.4f}%, fit={fit_sec}s",
                flush=True,
            )

        # Aggregate 5 seeds for cell C (Train=CIC_no_app, Test=CIC_no_app)
        def _ms(ms_list: list[dict[str, Any]], key: str) -> tuple[float, float]:
            vals = [float(x[key]) for x in ms_list]
            return float(np.mean(vals)), float(np.std(vals, ddof=1))

        acc_m, acc_s = _ms(seed_ms_c, "accuracy")
        pr_m, pr_s = _ms(seed_ms_c, "precision_macro")
        rc_m, rc_s = _ms(seed_ms_c, "recall_macro")
        f6_m, f6_s = _ms(seed_ms_c, "f1_macro_6cls")
        f5_m, f5_s = _ms(seed_ms_c, "f1_macro_5cls_no_bot")
        fw_m, fw_s = _ms(seed_ms_c, "f1_weighted")
        mcc_m, mcc_s = _ms(seed_ms_c, "mcc")
        fpr_m, fpr_s = _ms(seed_ms_c, "fpr")
        bot_vals = [float(x["per_class_f1"][BOT_IDX]) for x in seed_ms_c]
        bot_m, bot_s = float(np.mean(bot_vals)), float(np.std(bot_vals, ddof=1))

        boot_c = _stratified_bootstrap_all_metrics(seed_cms_c[0], n_bootstrap=BOOTSTRAP_N, random_state=BOOTSTRAP_SEED)
        cms_export[m_name] = {
            "labels": list(TARGET_CLASSES),
            "n_test_no_app": n_test_h1,
            "seed_42": seed_cms_c[0].tolist(),
            "mean_5seeds": np.round(np.mean(np.stack(seed_cms_c, axis=0), axis=0), 2).tolist(),
        }

        # Reference rows from T14
        ref_cic = _ref_main("CIC-IDS2017", m_name)
        ref_lyc = _ref_main("LYCOS-IDS2017", m_name)

        comparison_3way_rows.append(
            {
                "model": m_name,
                "family": m_fam,
                "is_deterministic_5seeds": is_det,
                # CIC orig (T14)
                "cic_orig_acc_mean": round(float(ref_cic["accuracy_mean"]), 6),
                "cic_orig_f1_6cls_mean": round(float(ref_cic["f1_macro_6cls_mean"]), 6),
                "cic_orig_f1_6cls_std": round(float(ref_cic["f1_macro_6cls_std"]), 6),
                "cic_orig_f1_5cls_mean": round(float(ref_cic["f1_macro_5cls_no_bot_mean"]), 6),
                "cic_orig_mcc_mean": round(float(ref_cic["mcc_mean"]), 6),
                "cic_orig_fpr_mean": round(float(ref_cic["fpr_mean"]), 6),
                "cic_orig_bot_f1_mean": round(float(ref_cic["f1_bot_mean"]), 6),
                # CIC no_app (T15 H1_primary)
                "cic_no_app_acc_mean": round(acc_m, 6),
                "cic_no_app_acc_std": round(acc_s, 6),
                "cic_no_app_prec_mean": round(pr_m, 6),
                "cic_no_app_prec_std": round(pr_s, 6),
                "cic_no_app_rec_mean": round(rc_m, 6),
                "cic_no_app_rec_std": round(rc_s, 6),
                "cic_no_app_f1_6cls_mean": round(f6_m, 6),
                "cic_no_app_f1_6cls_std": round(f6_s, 6),
                "cic_no_app_f1_6cls_ci95_low": round(boot_c["f1_macro_6cls_ci95_low"], 6),
                "cic_no_app_f1_6cls_ci95_high": round(boot_c["f1_macro_6cls_ci95_high"], 6),
                "cic_no_app_f1_5cls_mean": round(f5_m, 6),
                "cic_no_app_f1_5cls_std": round(f5_s, 6),
                "cic_no_app_f1_wgt_mean": round(fw_m, 6),
                "cic_no_app_mcc_mean": round(mcc_m, 6),
                "cic_no_app_mcc_std": round(mcc_s, 6),
                "cic_no_app_fpr_mean": round(fpr_m, 6),
                "cic_no_app_fpr_std": round(fpr_s, 6),
                "cic_no_app_fpr_ci95_low": round(boot_c["fpr_ci95_low"], 6),
                "cic_no_app_fpr_ci95_high": round(boot_c["fpr_ci95_high"], 6),
                "cic_no_app_bot_f1_mean": round(bot_m, 6),
                "cic_no_app_bot_f1_std": round(bot_s, 6),
                "cic_no_app_bot_f1_ci95_low": round(boot_c["bot_f1_ci95_low"], 6),
                "cic_no_app_bot_f1_ci95_high": round(boot_c["bot_f1_ci95_high"], 6),
                # LYCOS (T14)
                "lycos_acc_mean": round(float(ref_lyc["accuracy_mean"]), 6),
                "lycos_f1_6cls_mean": round(float(ref_lyc["f1_macro_6cls_mean"]), 6),
                "lycos_f1_6cls_std": round(float(ref_lyc["f1_macro_6cls_std"]), 6),
                "lycos_f1_5cls_mean": round(float(ref_lyc["f1_macro_5cls_no_bot_mean"]), 6),
                "lycos_mcc_mean": round(float(ref_lyc["mcc_mean"]), 6),
                "lycos_fpr_mean": round(float(ref_lyc["fpr_mean"]), 6),
                "lycos_bot_f1_mean": round(float(ref_lyc["f1_bot_mean"]), 6),
                # Deltas & Gap Closure toward LYCOS
                "delta_f1_6cls_no_app_minus_orig": round(f6_m - float(ref_cic["f1_macro_6cls_mean"]), 6),
                "delta_f1_5cls_no_app_minus_orig": round(f5_m - float(ref_cic["f1_macro_5cls_no_bot_mean"]), 6),
                "delta_mcc_no_app_minus_orig": round(mcc_m - float(ref_cic["mcc_mean"]), 6),
                "delta_fpr_no_app_minus_orig": round(fpr_m - float(ref_cic["fpr_mean"]), 6),
                "delta_bot_f1_no_app_minus_orig": round(bot_m - float(ref_cic["f1_bot_mean"]), 6),
                "gap_closure_f1_6cls_pct": _gap_closure_pct(
                    float(ref_cic["f1_macro_6cls_mean"]), f6_m, float(ref_lyc["f1_macro_6cls_mean"])
                ),
                "gap_closure_f1_5cls_pct": _gap_closure_pct(
                    float(ref_cic["f1_macro_5cls_no_bot_mean"]), f5_m, float(ref_lyc["f1_macro_5cls_no_bot_mean"])
                ),
                "gap_closure_mcc_pct": _gap_closure_pct(
                    float(ref_cic["mcc_mean"]), mcc_m, float(ref_lyc["mcc_mean"])
                ),
                "gap_closure_fpr_pct": _gap_closure_pct(
                    float(ref_cic["fpr_mean"]), fpr_m, float(ref_lyc["fpr_mean"])
                ),
            }
        )

        # Per-class 3-way table
        for cid, cname in enumerate(TARGET_CLASSES):
            c_ref = rq1_pc_df.loc[
                (rq1_pc_df["dataset"] == "CIC-IDS2017") & (rq1_pc_df["model"] == m_name) & (rq1_pc_df["class_id"] == cid)
            ].iloc[0]
            l_ref = rq1_pc_df.loc[
                (rq1_pc_df["dataset"] == "LYCOS-IDS2017") & (rq1_pc_df["model"] == m_name) & (rq1_pc_df["class_id"] == cid)
            ].iloc[0]
            p_vals = [float(x["per_class_precision"][cid]) for x in seed_ms_c]
            r_vals = [float(x["per_class_recall"][cid]) for x in seed_ms_c]
            f_vals = [float(x["per_class_f1"][cid]) for x in seed_ms_c]
            sup_h1 = int(seed_ms_c[0]["per_class_support"][cid])
            per_class_rows.append(
                {
                    "model": m_name,
                    "class_id": cid,
                    "class_name": cname,
                    "support_cic_orig": int(c_ref["support"]),
                    "support_cic_no_app": sup_h1,
                    "support_lycos": int(l_ref["support"]),
                    "cic_orig_prec": round(float(c_ref["precision_mean"]), 6),
                    "cic_orig_rec": round(float(c_ref["recall_mean"]), 6),
                    "cic_orig_f1": round(float(c_ref["f1_mean"]), 6),
                    "cic_no_app_prec_mean": round(float(np.mean(p_vals)), 6),
                    "cic_no_app_rec_mean": round(float(np.mean(r_vals)), 6),
                    "cic_no_app_f1_mean": round(float(np.mean(f_vals)), 6),
                    "cic_no_app_f1_std": round(float(np.std(f_vals, ddof=1)), 6),
                    "lycos_prec": round(float(l_ref["precision_mean"]), 6),
                    "lycos_rec": round(float(l_ref["recall_mean"]), 6),
                    "lycos_f1": round(float(l_ref["f1_mean"]), 6),
                    "delta_f1_no_app_minus_orig": round(float(np.mean(f_vals)) - float(c_ref["f1_mean"]), 6),
                }
            )

        # 2x2 Train x Test decomposition
        b_m = cell_b_summary[m_name]
        d_f6_m, _ = _ms(seed_ms_d, "f1_macro_6cls")
        d_f5_m, _ = _ms(seed_ms_d, "f1_macro_5cls_no_bot")
        d_mcc_m, _ = _ms(seed_ms_d, "mcc")
        d_fpr_m, _ = _ms(seed_ms_d, "fpr")
        d_bot_m = float(np.mean([float(x["per_class_f1"][BOT_IDX]) for x in seed_ms_d]))
        decomp_2x2_rows.append(
            {
                "model": m_name,
                "A_trOrig_teOrig_f1_6": round(float(ref_cic["f1_macro_6cls_mean"]), 6),
                "B_trOrig_teClean_f1_6": round(b_m["f1_macro_6cls_mean"], 6),
                "C_trClean_teClean_f1_6": round(f6_m, 6),
                "D_trClean_teOrig_f1_6": round(d_f6_m, 6),
                "test_filter_effect_B_minus_A_f1_6": round(b_m["f1_macro_6cls_mean"] - float(ref_cic["f1_macro_6cls_mean"]), 6),
                "train_cleanup_effect_C_minus_B_f1_6": round(f6_m - b_m["f1_macro_6cls_mean"], 6),
                "A_trOrig_teOrig_f1_5": round(float(ref_cic["f1_macro_5cls_no_bot_mean"]), 6),
                "B_trOrig_teClean_f1_5": round(b_m["f1_macro_5cls_mean"], 6),
                "C_trClean_teClean_f1_5": round(f5_m, 6),
                "D_trClean_teOrig_f1_5": round(d_f5_m, 6),
                "A_trOrig_teOrig_fpr": round(float(ref_cic["fpr_mean"]), 6),
                "B_trOrig_teClean_fpr": round(b_m["fpr_mean"], 6),
                "C_trClean_teClean_fpr": round(fpr_m, 6),
                "D_trClean_teOrig_fpr": round(d_fpr_m, 6),
                "A_trOrig_teOrig_mcc": round(float(ref_cic["mcc_mean"]), 6),
                "B_trOrig_teClean_mcc": round(b_m["mcc_mean"], 6),
                "C_trClean_teClean_mcc": round(mcc_m, 6),
                "D_trClean_teOrig_mcc": round(d_mcc_m, 6),
                "A_trOrig_teOrig_bot": round(float(ref_cic["f1_bot_mean"]), 6),
                "B_trOrig_teClean_bot": round(b_m["f1_bot_mean"], 6),
                "C_trClean_teClean_bot": round(bot_m, 6),
                "D_trClean_teOrig_bot": round(d_bot_m, 6),
            }
        )

        # Boundary-tie test sensitivity on primary H1_primary
        nb_f6_m, _ = _ms(seed_ms_nobtie, "f1_macro_6cls")
        nb_fpr_m, _ = _ms(seed_ms_nobtie, "fpr")
        nb_bot_m = float(np.mean([float(x["per_class_f1"][BOT_IDX]) for x in seed_ms_nobtie]))
        btie_sens_rows.append(
            {
                "variant": "H1_primary_no_boundary_tie_test",
                "model": m_name,
                "seed": "42-46_mean",
                "n_train": n_train_h1,
                "n_test": int(keep_no_btie_h1.sum()),
                "accuracy": round(float(np.mean([x["accuracy"] for x in seed_ms_nobtie])), 6),
                "f1_macro_6cls": round(nb_f6_m, 6),
                "f1_macro_5cls_no_bot": round(float(np.mean([x["f1_macro_5cls_no_bot"] for x in seed_ms_nobtie])), 6),
                "mcc": round(float(np.mean([x["mcc"] for x in seed_ms_nobtie])), 6),
                "fpr": round(nb_fpr_m, 6),
                "f1_bot": round(nb_bot_m, 6),
                "delta_f1_6cls_vs_H1_primary": round(nb_f6_m - f6_m, 6),
            }
        )

        # 10M False Alarms for 3 Boosting models
        if m_name in BOOSTING_MODELS:
            fa_orig = 10_000_000.0 * float(ref_cic["fpr_mean"])
            fa_no_app = 10_000_000.0 * fpr_m
            fa_lyc = 10_000_000.0 * float(ref_lyc["fpr_mean"])
            false_alarm_rows.append(
                {
                    "model": m_name,
                    "cic_orig_fpr": round(float(ref_cic["fpr_mean"]), 6),
                    "cic_orig_fa_10m": round(fa_orig, 1),
                    "cic_no_app_fpr_mean": round(fpr_m, 6),
                    "cic_no_app_fpr_std": round(fpr_s, 6),
                    "cic_no_app_fa_10m_mean": round(fa_no_app, 1),
                    "cic_no_app_fa_10m_std": round(10_000_000.0 * fpr_s, 1),
                    "cic_no_app_fa_10m_ci95_low": round(10_000_000.0 * boot_c["fpr_ci95_low"], 1),
                    "cic_no_app_fa_10m_ci95_high": round(10_000_000.0 * boot_c["fpr_ci95_high"], 1),
                    "lycos_fpr": round(float(ref_lyc["fpr_mean"]), 6),
                    "lycos_fa_10m": round(fa_lyc, 1),
                    "ratio_orig_to_no_app": round(fa_orig / fa_no_app, 2) if fa_no_app > 0 else None,
                    "ratio_no_app_to_lycos": round(fa_no_app / fa_lyc, 2) if fa_lyc > 0 else None,
                }
            )

    # Free H1 scaled arrays before sensitivity runs
    del X_train_h1_sc, X_test_h1_sc, X_test_orig_sc, eval_dict_h1
    gc.collect()

    # 5. SENSITIVITY CHECKS per T09 CHECKPOINT (seed=42 across all 7 models)
    sensitivity_rows: list[dict[str, Any]] = []
    # Include H1_primary seed=42 rows for apples-to-apples single-seed sensitivity comparison
    h1_seed42_map: dict[str, dict[str, Any]] = {}
    for row in per_seed_rows:
        if row["seed"] == 42:
            h1_seed42_map[row["model"]] = row
            sensitivity_rows.append(
                {
                    "variant": "H1_primary (seed=42 ref)",
                    "model": row["model"],
                    "seed": 42,
                    "n_train": row["n_train"],
                    "n_test": row["n_test"],
                    "accuracy": row["accuracy"],
                    "f1_macro_6cls": row["f1_macro_6cls"],
                    "f1_macro_5cls_no_bot": row["f1_macro_5cls_no_bot"],
                    "mcc": row["mcc"],
                    "fpr": row["fpr"],
                    "f1_bot": row["f1_Bot"],
                    "delta_f1_6cls_vs_H1_primary": 0.0,
                }
            )

    sens_specs = [
        ("H1_zero_data", ~tr_is_zero_data, ~te_is_zero_data),
        ("drop_appendix_and_unknown", tr_keep_no_unk, te_keep_no_unk),
    ]
    for v_name, tr_m, te_m in sens_specs:
        X_tr_v = X_train_orig[tr_m]
        y_tr_v = y_train_orig[tr_m]
        X_te_v = X_test_orig[te_m]
        y_te_v = y_test_orig[te_m]
        print(
            f"[T15-SENS:{v_name}] train={len(y_tr_v):,}, test={len(y_te_v):,} (seed=42 x 7 models)...",
            flush=True,
        )
        sc_v = StandardScaler()
        X_tr_v_sc = sc_v.fit_transform(X_tr_v).astype(np.float32, copy=False)
        X_te_v_sc = sc_v.transform(X_te_v).astype(np.float32, copy=False)
        ev_v = {"test_v": (X_te_v, X_te_v_sc)}

        for m_name, _, slug, _, _ in T15_MODELS:
            preds_v, aud_v, fit_s, pred_s = _fit_predict_one(
                m_name, slug, 42, X_tr_v, y_tr_v, X_tr_v_sc, ev_v, f"CIC_{v_name}", tmp_dir
            )
            yp_v = preds_v["test_v"]
            ypred_cache[f"{slug}_{v_name}_seed42"] = yp_v.astype(np.uint8)
            cm_v = confusion_matrix(y_te_v, yp_v, labels=list(range(NUM_CLASSES)))
            mv = _metrics_from_cm(cm_v)
            aud_v["fit_sec"] = fit_s
            aud_v["pred_sec"] = pred_s
            stability_audits.append(aud_v)
            ref42 = h1_seed42_map[m_name]
            sensitivity_rows.append(
                {
                    "variant": v_name,
                    "model": m_name,
                    "seed": 42,
                    "n_train": int(len(y_tr_v)),
                    "n_test": int(len(y_te_v)),
                    "accuracy": round(mv["accuracy"], 6),
                    "f1_macro_6cls": round(mv["f1_macro_6cls"], 6),
                    "f1_macro_5cls_no_bot": round(mv["f1_macro_5cls_no_bot"], 6),
                    "mcc": round(mv["mcc"], 6),
                    "fpr": round(mv["fpr"], 6),
                    "f1_bot": round(mv["per_class_f1"][BOT_IDX], 6),
                    "delta_f1_6cls_vs_H1_primary": round(mv["f1_macro_6cls"] - float(ref42["f1_macro_6cls"]), 6),
                }
            )
            print(
                f"  [{v_name} | {m_name}] Macro-F1(6)={mv['f1_macro_6cls']*100:.2f}%, "
                f"Bot={mv['per_class_f1'][BOT_IDX]*100:.2f}%, FPR={mv['fpr']*100:.4f}%",
                flush=True,
            )
        del X_tr_v, y_tr_v, X_te_v, y_te_v, X_tr_v_sc, X_te_v_sc, ev_v
        gc.collect()

    sensitivity_rows.extend(btie_sens_rows)

    # Save compact uint8 prediction cache
    ypred_npz_path = aux_dir / "t15_test_ypred.npz"
    np.savez_compressed(ypred_npz_path, **ypred_cache)
    ypred_npz_sha = sha256_file(ypred_npz_path)
    ypred_npz_mb = round(ypred_npz_path.stat().st_size / (1024**2), 2)
    print(f"[T15] Saved compact test predictions: {ypred_npz_path.name} ({ypred_npz_mb} MiB, sha256={ypred_npz_sha[:8]})", flush=True)

    # 6. Train-only residual feature-bug diagnostics for AC2
    print("[T15] Running train-only residual feature-bug diagnostics (T07 + matrix health)...", flush=True)
    bug_diag = _compute_residual_bug_diagnostics(
        X_train_orig=X_train_orig,
        X_train_no_app=X_train_h1,
        y_train_no_app=y_train_h1,
        feature_cols=feature_cols,
        mapping_csv_path=PROJECT_ROOT / "results/T07/mapping.csv",
        lycos_schema=lycos_schema,
        lycos_split_path=lycos_split_path,
    )
    del X_train_orig, y_train_orig, X_test_orig, y_test_orig, X_train_h1, y_train_h1, X_test_h1, y_test_h1
    gc.collect()

    # 7. Write all structured CSV & JSON artifacts
    _write_csv(
        results_dir / "t15_comparison_3way.csv",
        comparison_3way_rows,
        list(comparison_3way_rows[0].keys()),
    )
    _write_csv(
        results_dir / "t15_per_class_comparison.csv",
        per_class_rows,
        list(per_class_rows[0].keys()),
    )
    _write_csv(
        results_dir / "t15_2x2_decomposition.csv",
        decomp_2x2_rows,
        list(decomp_2x2_rows[0].keys()),
    )
    _write_csv(
        results_dir / "t15_metrics_per_seed.csv",
        per_seed_rows,
        list(per_seed_rows[0].keys()),
    )
    _write_csv(
        results_dir / "t15_sensitivity_variants.csv",
        sensitivity_rows,
        list(sensitivity_rows[0].keys()),
    )
    _write_csv(
        results_dir / "t15_false_alarms_10m.csv",
        false_alarm_rows,
        list(false_alarm_rows[0].keys()),
    )

    (results_dir / "t15_confusion_matrices.json").write_text(
        json.dumps(cms_export, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Summarize stability & consistency audits
    total_nan_inf = sum(int(a.get("n_nan_inf", a.get("n_nan_inf_weights", 0))) + int(a.get("proba_nonfinite", 0)) for a in stability_audits)
    total_leaves_gt50 = sum(int(a.get("n_abs_gt_50", 0)) for a in stability_audits)
    total_svm_conv_warn = sum(int(a.get("n_convergence_warnings", 0)) for a in stability_audits)
    all_consistent = all(c["consistent"] for c in consistency_audits)
    max_consistency_diff = max(c["max_abs_diff"] for c in consistency_audits)

    audit_payload = {
        "n_primary_models_audited": len(T15_MODELS) * len(SEEDS),
        "n_sensitivity_models_audited": len(T15_MODELS) * 2,
        "total_models_audited": len(stability_audits),
        "total_nan_inf": total_nan_inf,
        "total_leaves_abs_gt_50": total_leaves_gt50,
        "total_svm_convergence_warnings": total_svm_conv_warn,
        "internal_consistency": {
            "n_primary_runs_checked": len(consistency_audits),
            "all_consistent": all_consistent,
            "max_abs_diff": max_consistency_diff,
            "tolerance": 1e-9,
            "runs": consistency_audits,
        },
        "models": stability_audits,
    }
    (results_dir / "t15_numerical_stability_audit.json").write_text(
        json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (results_dir / "t15_residual_bug_diagnostics.json").write_text(
        json.dumps(bug_diag, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 8. Build objective, data-driven AC2 verdict & Markdown report
    row_by_model = {r["model"]: r for r in comparison_3way_rows}
    decomp_by_model = {r["model"]: r for r in decomp_2x2_rows}
    lda_r = row_by_model["LDA"]
    svm_r = row_by_model["SVM tuyến tính (SGD, hinge)"]
    qda_r = row_by_model["QDA"]
    mlp_r = row_by_model["MLP"]

    lda_gap = lda_r["gap_closure_f1_6cls_pct"]
    svm_gap = svm_r["gap_closure_f1_6cls_pct"]
    qda_gap = qda_r["gap_closure_f1_6cls_pct"]
    mlp_gap = mlp_r["gap_closure_f1_6cls_pct"]

    # Objective classification of linear separability recovery hypothesis
    linear_models_rows = [lda_r, svm_r, qda_r]
    avg_lin_delta = float(np.mean([r["delta_f1_6cls_no_app_minus_orig"] for r in linear_models_rows]))
    if (lda_gap is not None and lda_gap >= 70.0) and (svm_gap is not None and svm_gap >= 70.0):
        hypothesis_verdict = "ỦNG HỘ GIẢ THUYẾT (phục hồi mạnh khả năng phân tách tuyến tính)"
    elif lda_r["delta_f1_6cls_no_app_minus_orig"] > 0.02 or avg_lin_delta > 0.02:
        hypothesis_verdict = (
            "ỦNG HỘ MỘT PHẦN / CHƯA PHỤC HỒI HOÀN TOÀN "
            "(loại appendices giúp cải thiện một phần nhưng KHÔNG đủ để đưa các mô hình tuyến tính/bậc hai ngang bằng LYCOS)"
        )
    else:
        hypothesis_verdict = (
            "BÁC BỎ GIẢ THUYẾT PHỤC HỒI PHÂN TÁCH TUYẾN TÍNH CHỈ BẰNG LOẠI APPENDICES "
            "(loại TCP appendices hầu như không phục hồi hoặc thậm chí không đóng đáng kể khoảng cách CIC -> LYCOS của LDA/SVM/QDA)"
        )

    dur_sec = round(time.perf_counter() - t_start, 2)
    peak_ram_mb = round(get_peak_ram_mb(), 2)
    raw_b = get_dir_size_bytes(PROJECT_ROOT / "data/raw")
    proc_b = get_dir_size_bytes(PROJECT_ROOT / "data/processed")
    total_data_gb = round((raw_b + proc_b) / (1024**3), 3)
    free_d_gb = round(get_free_gb(PROJECT_ROOT), 3)

    # Compose Markdown report
    md_lines: list[str] = [
        "# Báo cáo Thí nghiệm Kiểm soát Loại TCP Appendices — T15 (`SHOR-16`, CHECKPOINT chờ duyệt)",
        "",
        f"- **Thời điểm chạy**: `{now_vn_iso()}`",
        "- **Định nghĩa appendices chính**: `H1_primary_csv_tcp_teardown_v1` (chốt tại CHECKPOINT T09, `data/processed/t09_aux/cic_appendices_flags.parquet`, `sha256=e6dc4e30`).",
        f"  - Loại **`601,974`** luồng `appendix` khỏi CIC-IDS2017 (`501,150` train + `100,824` test; giữ lại `27,694` luồng `unknown` theo chốt T09).",
        f"  - Kích thước mẫu `CIC_no_app`: Train = **`{n_train_h1:,}`** (từ `{n_train_orig:,}`), Test = **`{n_test_h1:,}`** (từ `{n_test_orig:,}`).",
        "  - Giữ nguyên tuyệt đối ranh giới thời gian T08 (`max(Timestamp train) <= min(Timestamp test)` từng lớp), 70 đặc trưng T05, 5 seed `42–46`, siêu tham số cố định T10–T13, `StandardScaler` chỉ fit trên `X_train` sạch (0 rò rỉ).",
        "",
        "## 1. Bảng so sánh 3 chiều (AC1): `CIC gốc (T14)` vs `CIC đã loại appendices (T15)` vs `LYCOS (T14)`",
        "",
        "| Mô hình | CIC gốc `Macro-F1 (6)` | CIC bỏ app `Macro-F1 (6)` (`95% CI`) | LYCOS `Macro-F1 (6)` | Δ (`Bỏ app − Gốc`) | Lấp khoảng cách `CIC→LYCOS` | CIC gốc `FPR` | CIC bỏ app `FPR` | LYCOS `FPR` | CIC gốc `Bot F1` | CIC bỏ app `Bot F1` | LYCOS `Bot F1` |",
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in comparison_3way_rows:
        gc_str = f"{r['gap_closure_f1_6cls_pct']:+.1f}%" if r["gap_closure_f1_6cls_pct"] is not None else "N/A"
        md_lines.append(
            f"| **{r['model']}** | {r['cic_orig_f1_6cls_mean']*100:.2f}% | "
            f"**{r['cic_no_app_f1_6cls_mean']*100:.2f}% ± {r['cic_no_app_f1_6cls_std']*100:.2f}%** "
            f"`[{r['cic_no_app_f1_6cls_ci95_low']*100:.2f}%, {r['cic_no_app_f1_6cls_ci95_high']*100:.2f}%]` | "
            f"{r['lycos_f1_6cls_mean']*100:.2f}% | "
            f"{_fmt_pp(r['delta_f1_6cls_no_app_minus_orig'])} | {gc_str} | "
            f"{r['cic_orig_fpr_mean']*100:.4f}% | {r['cic_no_app_fpr_mean']*100:.4f}% | {r['lycos_fpr_mean']*100:.4f}% | "
            f"{r['cic_orig_bot_f1_mean']*100:.2f}% | {r['cic_no_app_bot_f1_mean']*100:.2f}% | {r['lycos_bot_f1_mean']*100:.2f}% |"
        )

    md_lines.extend(
        [
            "",
            "### Chỉ số bổ sung 3 chiều: Accuracy, Macro-F1 (5 lớp bỏ `Bot`), và MCC",
            "",
            "| Mô hình | CIC gốc `Acc` | CIC bỏ app `Acc` | LYCOS `Acc` | CIC gốc `F1(5 bỏ Bot)` | CIC bỏ app `F1(5 bỏ Bot)` | LYCOS `F1(5 bỏ Bot)` | CIC gốc `MCC` | CIC bỏ app `MCC` | LYCOS `MCC` | Lấp khoảng cách `MCC` |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in comparison_3way_rows:
        gc_mcc = f"{r['gap_closure_mcc_pct']:+.1f}%" if r["gap_closure_mcc_pct"] is not None else "N/A"
        md_lines.append(
            f"| **{r['model']}** | {r['cic_orig_acc_mean']*100:.2f}% | {r['cic_no_app_acc_mean']*100:.2f}% | {r['lycos_acc_mean']*100:.2f}% | "
            f"{r['cic_orig_f1_5cls_mean']*100:.2f}% | **{r['cic_no_app_f1_5cls_mean']*100:.2f}%** | {r['lycos_f1_5cls_mean']*100:.2f}% | "
            f"{r['cic_orig_mcc_mean']*100:.2f}% | {r['cic_no_app_mcc_mean']*100:.2f}% | {r['lycos_mcc_mean']*100:.2f}% | {gc_mcc} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Ma trận phân rã 2×2 (Tách hiệu ứng *lọc tập Test* khỏi hiệu ứng *làm sạch tập Train*)",
            "",
            "> So sánh `B − A` đo hiệu ứng thuần túy của việc loại `100,824` luồng appendix khỏi tập Test (cùng mô hình CIC gốc); so sánh **`C − B`** đo hiệu ứng thực sự của việc huấn luyện lại mô hình trên dữ liệu không có appendices (trên **cùng tập Test sạch `403,167` dòng**).",
            "",
            "| Mô hình | `(A)` Tr=Gốc, Te=Gốc `F1(6)` | `(B)` Tr=Gốc, Te=Sạch `F1(6)` | `(C)` Tr=Sạch, Te=Sạch `F1(6)` | `(D)` Tr=Sạch, Te=Gốc `F1(6)` | Hiệu ứng lọc Test `(B−A)` | **Hiệu ứng sạch Train `(C−B)`** | `(B)` `Bot F1` → `(C)` `Bot F1` | `(B)` `FPR` → `(C)` `FPR` |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for d in decomp_2x2_rows:
        md_lines.append(
            f"| **{d['model']}** | {d['A_trOrig_teOrig_f1_6']*100:.2f}% | {d['B_trOrig_teClean_f1_6']*100:.2f}% | "
            f"**{d['C_trClean_teClean_f1_6']*100:.2f}%** | {d['D_trClean_teOrig_f1_6']*100:.2f}% | "
            f"{_fmt_pp(d['test_filter_effect_B_minus_A_f1_6'])} | **{_fmt_pp(d['train_cleanup_effect_C_minus_B_f1_6'])}** | "
            f"{d['B_trOrig_teClean_bot']*100:.2f}% → {d['C_trClean_teClean_bot']*100:.2f}% | "
            f"{d['B_trOrig_teClean_fpr']*100:.4f}% → {d['C_trClean_teClean_fpr']*100:.4f}% |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Phân tích theo lớp cho các mô hình tuyến tính/bậc hai/mượt (`LDA`, `SVM`, `QDA`, `MLP`)",
            "",
            "| Mô hình | Lớp (`SUPPORT`: Gốc → Sạch / LYCOS) | CIC gốc `F1` | CIC bỏ app `F1` | LYCOS `F1` | Δ (`Bỏ app − Gốc`) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for pc in per_class_rows:
        if pc["model"] in LINEAR_SMOOTH_MODELS:
            md_lines.append(
                f"| {pc['model']} | `{pc['class_name']}` ({pc['support_cic_orig']:,} → {pc['support_cic_no_app']:,} / {pc['support_lycos']:,}) | "
                f"{pc['cic_orig_f1']*100:.2f}% | **{pc['cic_no_app_f1_mean']*100:.2f}%** | {pc['lycos_f1']*100:.2f}% | "
                f"{_fmt_pp(pc['delta_f1_no_app_minus_orig'])} |"
            )

    md_lines.extend(
        [
            "",
            "## 4. Ước lượng cảnh báo giả trên 10 triệu sự kiện BENIGN (3 mô hình Boosting)",
            "",
            "| Mô hình | CIC gốc `/10M` | CIC bỏ app `/10M` (`95% CI`) | LYCOS `/10M` | Tỷ lệ giảm (`Gốc / Bỏ app`) | Khoảng cách còn lại (`Bỏ app / LYCOS`) |",
            "| :--- | ---: | :--- | ---: | ---: | ---: |",
        ]
    )
    for fa in false_alarm_rows:
        r1 = f"{fa['ratio_orig_to_no_app']:.2f}×" if fa["ratio_orig_to_no_app"] is not None else "N/A"
        r2 = f"{fa['ratio_no_app_to_lycos']:.2f}×" if fa["ratio_no_app_to_lycos"] is not None else "N/A"
        md_lines.append(
            f"| **{fa['model']}** | {fa['cic_orig_fa_10m']:,.0f} | "
            f"**{fa['cic_no_app_fa_10m_mean']:,.0f} ± {fa['cic_no_app_fa_10m_std']:,.0f}** "
            f"`[{fa['cic_no_app_fa_10m_ci95_low']:,.0f}, {fa['cic_no_app_fa_10m_ci95_high']:,.0f}]` | "
            f"{fa['lycos_fa_10m']:,.0f} | {r1} | {r2} |"
        )

    md_lines.extend(
        [
            "",
            "## 5. Kiểm tra độ nhạy theo chốt CHECKPOINT T09 (`H1_zero_data`, bỏ cả `unknown`, và `boundary_tie`)",
            "",
            "| Biến thể | Mô hình | `n_train` / `n_test` | `Macro-F1 (6)` | Δ vs `H1_primary` | `FPR` | `Bot F1` |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for sr in sensitivity_rows:
        if sr["variant"] != "H1_primary (seed=42 ref)":
            md_lines.append(
                f"| `{sr['variant']}` | {sr['model']} | {sr['n_train']:,} / {sr['n_test']:,} | "
                f"{sr['f1_macro_6cls']*100:.2f}% | {_fmt_pp(sr['delta_f1_6cls_vs_H1_primary'])} | "
                f"{sr['fpr']*100:.4f}% | {sr['f1_bot']*100:.2f}% |"
            )

    mh = bug_diag["matrix_health_train_only"]
    md_lines.extend(
        [
            "",
            "## 6. Kết luận kiểm chứng giả thuyết & Chẩn đoán nguyên nhân còn lại (AC2)",
            "",
            f"- **Kết luận chính thức**: **{hypothesis_verdict}**.",
            f"- **Định lượng mức phục hồi phân tách tuyến tính/bậc hai/mượt (`Macro-F1 6 lớp`)**:",
            f"  - `LDA`: `{lda_r['cic_orig_f1_6cls_mean']*100:.2f}%` → **`{lda_r['cic_no_app_f1_6cls_mean']*100:.2f}%`** (LYCOS `59.98%`; Δ = `{_fmt_pp(lda_r['delta_f1_6cls_no_app_minus_orig'])}`, lấp `{lda_gap}%` khoảng cách; hiệu ứng sạch Train `C−B` = `{_fmt_pp(decomp_by_model['LDA']['train_cleanup_effect_C_minus_B_f1_6'])}`, `FPR`: `{lda_r['cic_orig_fpr_mean']*100:.2f}%` → `{lda_r['cic_no_app_fpr_mean']*100:.2f}%`).",
            f"  - `SVM tuyến tính (SGD, hinge)`: `{svm_r['cic_orig_f1_6cls_mean']*100:.2f}%` → **`{svm_r['cic_no_app_f1_6cls_mean']*100:.2f}%`** (LYCOS `57.24%`; Δ = `{_fmt_pp(svm_r['delta_f1_6cls_no_app_minus_orig'])}`, lấp `{svm_gap}%` khoảng cách; `C−B` = `{_fmt_pp(decomp_by_model['SVM tuyến tính (SGD, hinge)']['train_cleanup_effect_C_minus_B_f1_6'])}`).",
            f"  - `QDA`: `{qda_r['cic_orig_f1_6cls_mean']*100:.2f}%` → **`{qda_r['cic_no_app_f1_6cls_mean']*100:.2f}%`** (LYCOS `69.10%`; Δ = `{_fmt_pp(qda_r['delta_f1_6cls_no_app_minus_orig'])}`, lấp `{qda_gap}%` khoảng cách; `C−B` = `{_fmt_pp(decomp_by_model['QDA']['train_cleanup_effect_C_minus_B_f1_6'])}`, `FPR`: `{qda_r['cic_orig_fpr_mean']*100:.2f}%` → `{qda_r['cic_no_app_fpr_mean']*100:.2f}%`).",
            f"  - `MLP`: `{mlp_r['cic_orig_f1_6cls_mean']*100:.2f}%` → **`{mlp_r['cic_no_app_f1_6cls_mean']*100:.2f}%`** (LYCOS `83.39%`; Δ = `{_fmt_pp(mlp_r['delta_f1_6cls_no_app_minus_orig'])}`, lấp `{mlp_gap}%` khoảng cách; `C−B` = `{_fmt_pp(decomp_by_model['MLP']['train_cleanup_effect_C_minus_B_f1_6'])}`).",
            f"- **Tác động lên 3 mô hình Boosting (`XGBoost`, `LightGBM`, `CatBoost`)**:",
            f"  - `XGBoost`: Macro-F1(6) `{row_by_model['XGBoost']['cic_orig_f1_6cls_mean']*100:.2f}%` → **`{row_by_model['XGBoost']['cic_no_app_f1_6cls_mean']*100:.2f}%`** (Bot F1: `{row_by_model['XGBoost']['cic_orig_bot_f1_mean']*100:.2f}%` → `{row_by_model['XGBoost']['cic_no_app_bot_f1_mean']*100:.2f}%`, FPR: `{row_by_model['XGBoost']['cic_orig_fpr_mean']*100:.4f}%` → `{row_by_model['XGBoost']['cic_no_app_fpr_mean']*100:.4f}%`).",
            f"  - `LightGBM`: Macro-F1(6) `{row_by_model['LightGBM']['cic_orig_f1_6cls_mean']*100:.2f}%` → **`{row_by_model['LightGBM']['cic_no_app_f1_6cls_mean']*100:.2f}%`** (Bot F1: `{row_by_model['LightGBM']['cic_orig_bot_f1_mean']*100:.2f}%` → `{row_by_model['LightGBM']['cic_no_app_bot_f1_mean']*100:.2f}%`, FPR: `{row_by_model['LightGBM']['cic_orig_fpr_mean']*100:.4f}%` → `{row_by_model['LightGBM']['cic_no_app_fpr_mean']*100:.4f}%`).",
            f"  - `CatBoost`: Macro-F1(6) `{row_by_model['CatBoost']['cic_orig_f1_6cls_mean']*100:.2f}%` → **`{row_by_model['CatBoost']['cic_no_app_f1_6cls_mean']*100:.2f}%`** (Bot F1: `{row_by_model['CatBoost']['cic_orig_bot_f1_mean']*100:.2f}%` → `{row_by_model['CatBoost']['cic_no_app_bot_f1_mean']*100:.2f}%`, FPR: `{row_by_model['CatBoost']['cic_orig_fpr_mean']*100:.4f}%` → `{row_by_model['CatBoost']['cic_no_app_fpr_mean']*100:.4f}%`).",
            "",
            "### Bằng chứng định lượng về nguyên nhân còn lại sau khi loại appendices (chỉ đo trên `X_train`)",
            f"- **Toàn bộ `{bug_diag['n_t07_buggy_features_in_cic_matrix']}` đặc trưng lỗi của CICFlowMeter (T07)** vẫn nằm nguyên trong ma trận 70 cột của `CIC_no_app`:",
            f"  - Cột trùng tuyệt đối `Fwd Header Length == Fwd Header Length.1`: **`{bug_diag['exact_duplicate_fwd_header_len_persists_100pct']}`** (100% dòng → QDA `reg_param=0.0` vẫn lỗi `{bug_diag['qda_reg_param_0_train_error']}`).",
            f"  - Sai lệch cờ TCP `SYN Flag Count == Fwd PSH Flags`: **`{bug_diag['syn_flag_equals_fwd_psh_persists_100pct']}`** (100% dòng → mất tín hiệu bắt tay TCP SYN thật).",
            f"  - Độ lệch phân phối cực đại & đa cộng tuyến trên `X_train`: `CIC_orig` (rank thiếu `{mh['CIC_orig']['rank_deficiency']}`, cặp `|r|>=0.999` = `{mh['CIC_orig']['n_corr_ge_0999_pairs']}`, số cột `|skew|>100` = `{mh['CIC_orig']['n_features_abs_skew_gt_100']}`) → `CIC_no_app` (rank thiếu `{mh['CIC_no_app']['rank_deficiency']}`, cặp `|r|>=0.999` = `{mh['CIC_no_app']['n_corr_ge_0999_pairs']}`, số cột `|skew|>100` = `{mh['CIC_no_app']['n_features_abs_skew_gt_100']}`) vs `LYCOS` (rank thiếu `{mh['LYCOS']['rank_deficiency']}`, cặp `|r|>=0.999` = `{mh['LYCOS']['n_corr_ge_0999_pairs']}`, số cột `|skew|>100` = `{mh['LYCOS']['n_features_abs_skew_gt_100']}`).",
            "- Các lỗi giá trị âm còn tồn tại trên `X_train` sau khi bỏ appendices:",
        ]
    )
    for nc in bug_diag["negative_value_bugs_train_audit"]:
        md_lines.append(
            f"  - `{nc['feature']}`: `{nc['train_neg_orig']:,}` → **`{nc['train_neg_no_app']:,}`** dòng âm (`{nc['pct_remaining']:.1f}%` còn lại, min=`{nc['min_val_no_app']:.2g}`)."
        )

    md_lines.extend(
        [
            "",
            "## 7. Kiểm kê ổn định số học, nhất quán nội bộ & Tài nguyên",
            f"- Ổn định số học trên **`{len(stability_audits)}/{len(stability_audits)}`** mô hình (`35` chính + `14` sensitivity): **`{total_nan_inf}`** NaN/Inf, **`{total_leaves_gt50}`** lá `|value| > 50` (XGB/LGB/CB), **`{total_svm_conv_warn}`** cảnh báo hội tụ SVM.",
            f"- Nhất quán nội bộ `Accuracy/Precision/Recall/F1/MCC` trên **`{len(consistency_audits)}/{len(consistency_audits)}`** lần chạy chính: **`all_consistent = {all_consistent}`**, `max_abs_diff = {max_consistency_diff:.2e}` (`< 1e-9`).",
            f"- Thời gian chạy: **`{dur_sec}s`**, RAM đỉnh: **`{peak_ram_mb} MiB`**, tệp nhãn nén `data/processed/t15_aux/t15_test_ypred.npz`: **`{ypred_npz_mb} MiB`** (`sha256={ypred_npz_sha[:8]}`).",
            f"- Tổng đĩa `data/raw + data/processed`: **`{total_data_gb} / {MAX_TOTAL_DATA_GB} GB`** (`<= 10 GB`: `{total_data_gb <= MAX_TOTAL_DATA_GB}`), ổ `D:` còn trống: **`{free_d_gb} GB`** (`>= {MIN_FREE_DISK_GB} GB`: `{free_d_gb >= MIN_FREE_DISK_GB}`).",
        ]
    )
    (results_dir / "t15_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 9. Save run_config.json with artifact hashes
    artifact_files = [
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
    ]
    artifact_hashes = {fn: sha256_file(results_dir / fn) for fn in artifact_files}

    save_run_config(
        output_dir=results_dir,
        ticket="SHOR-16/T15",
        seed=SEEDS,
        params={
            "primary_filter": "H1_primary_csv_tcp_teardown_v1 (drop is_appendix==True, keep unknown)",
            "sensitivity_filters": ["H1_zero_data", "drop_appendix_and_unknown", "boundary_tie_test_excluded"],
            "models": [m[0] for m in T15_MODELS],
            "n_primary_runs": len(T15_MODELS) * len(SEEDS),
            "n_sensitivity_runs": len(T15_MODELS) * 2,
            "bootstrap_n": BOOTSTRAP_N,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "hyperparams_source": "Exact fixed hyperparameters from T10 (XGB), T11 (LGB stabilized), T12 (CB lr=0.1), T13 (MLP, LDA, QDA reg_param=0.01, SVM SGD hinge)",
            "scaler_leakage_guard": "StandardScaler fit strictly on X_train_clean only",
        },
        extra={
            "n_train_orig": n_train_orig,
            "n_test_orig": n_test_orig,
            "n_train_h1_no_app": n_train_h1,
            "n_test_h1_no_app": n_test_h1,
            "n_dropped_h1_primary": 601_974,
            "n_dropped_h1_zero_data": n_drop_zero_data,
            "n_dropped_appendix_and_unknown": n_drop_app_unk,
            "hypothesis_verdict": hypothesis_verdict,
            "ypred_npz_path": "data/processed/t15_aux/t15_test_ypred.npz",
            "ypred_npz_sha256": ypred_npz_sha,
            "ypred_npz_mib": ypred_npz_mb,
            "duration_sec": dur_sec,
            "peak_ram_mb": peak_ram_mb,
            "total_data_gb": total_data_gb,
            "disk_free_d_gb": free_d_gb,
            "artifact_hashes": artifact_hashes,
        },
    )
    print(f"[T15] DONE in {dur_sec}s | Peak RAM={peak_ram_mb} MiB | Verdict: {hypothesis_verdict}", flush=True)


if __name__ == "__main__":
    main()
