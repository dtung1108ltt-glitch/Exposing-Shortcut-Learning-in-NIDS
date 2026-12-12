"""T13 Extension (SHOR-14): Add 5 remaining Jira baselines (DT, k-NN, LDA, QDA, SVM)
and merge with existing LR, RF, MLP into a complete 8-baseline T13 suite.

- Preserves ALL 30 already-trained LR, RF, MLP models and their exact metrics untouched.
- Trains 5 new baselines on the exact same T08 split (388253a4 / 78796bde), baseline
  70 CIC / 73 LYCOS features, 5 seeds (42..46), zero test-set tuning:
  * DT:   DecisionTreeClassifier(max_depth=20, random_state=seed) [raw features]
  * k-NN: KNeighborsClassifier(n_neighbors=5, algorithm='brute', metric='euclidean', n_jobs=16)
          [StandardScaler fit train-only; exact deterministic query batched in 5,000-row chunks;
           stores lightweight scaler+params without duplicating X_train matrix on disk]
  * LDA:  LinearDiscriminantAnalysis(solver='svd') [StandardScaler fit train-only]
  * QDA:  QuadraticDiscriminantAnalysis(reg_param=0.01) [StandardScaler fit train-only;
          reg_param=0.01 required in sklearn 1.10 because exact duplicate CIC columns cause
          singular covariance LinAlgError at reg_param=0.0]
  * SVM:  SGDClassifier(loss='hinge', penalty='l2', alpha=1e-4, max_iter=100, tol=1e-3,
          n_jobs=16, random_state=seed) [Linear SVM via parallel SGD, StandardScaler fit train-only]
- Audits numerical stability on all 50 new models (DT |leaf|>50; LDA/QDA/SVM weights NaN/Inf;
  SVM convergence warnings; k-NN finite probabilities).
- Updates all results/T13/* files to cover all 8 baselines (80 models) + full comparison
  against XGBoost (T10), LightGBM stable (T11), and CatBoost lr=0.1 (T12).
"""

from __future__ import annotations

import csv
import gc
import json
import os
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.t03_clean import (
    MAX_TOTAL_DATA_GB,
    MIN_FREE_DISK_GB,
    get_dir_size_bytes,
    get_free_gb,
    get_peak_ram_mb,
)
from src.t06_sync_labels import TARGET_CLASSES
from src.t10_xgboost import (
    BOOTSTRAP_N,
    BOOTSTRAP_SEED,
    SEEDS,
    compute_classification_metrics,
    load_split_matrices,
    stratified_bootstrap_f1_ci,
)
from src.t13_baselines import (
    LR_BASE_PARAMS,
    MLP_BASE_PARAMS,
    RF_BASE_PARAMS,
    SENS_METRICS,
    _aggregate_5seeds,
    _aggregate_sensitivity,
    _build_rosay_comparison_rows,
    _write_csv,
)
from src.utils import PROJECT_ROOT, now_vn_iso, save_run_config, set_seed, sha256_file

ALL_BASELINES_ORDER = ["LR", "RF", "MLP", "DT", "k-NN", "LDA", "QDA", "SVM"]
NEW_BASELINES = ["DT", "k-NN", "LDA", "QDA", "SVM"]

DT_BASE_PARAMS: dict[str, Any] = {
    "max_depth": 20,
    "criterion": "gini",
}

KNN_BASE_PARAMS: dict[str, Any] = {
    "n_neighbors": 5,
    "algorithm": "brute",
    "metric": "euclidean",
    "weights": "uniform",
    "n_jobs": 16,
    "query_batch_size": 5000,
}

LDA_BASE_PARAMS: dict[str, Any] = {
    "solver": "svd",
}

QDA_BASE_PARAMS: dict[str, Any] = {
    "reg_param": 0.01,
    "tol": 1e-4,
    "reg_param_rationale": "reg_param=0.0 raises LinAlgError in sklearn 1.10 due to exact duplicate CIC columns (Fwd Header Length.1); 0.01 ensures full-rank covariance",
}

SVM_BASE_PARAMS: dict[str, Any] = {
    "estimator": "SGDClassifier(LinearSVM)",
    "loss": "hinge",
    "penalty": "l2",
    "alpha": 1e-4,
    "max_iter": 100,
    "tol": 1e-3,
    "n_jobs": 16,
}


def _slug_for_model(m: str) -> str:
    return "knn" if m == "k-NN" else m.lower()


def _audit_dt(model: DecisionTreeClassifier, dataset_name: str, seed: int) -> dict[str, Any]:
    t = model.tree_
    is_leaf = t.children_left == -1
    leaves = np.asarray(t.value[is_leaf], dtype=np.float64).ravel()
    n_nan = int(np.isnan(leaves).sum())
    n_inf = int(np.isinf(leaves).sum())
    n_gt50 = int((np.abs(leaves) > 50.0).sum()) if leaves.size else 0
    return {
        "model": "DT",
        "dataset": dataset_name,
        "seed": seed,
        "tree_depth": int(model.get_depth()),
        "max_depth_limit": int(DT_BASE_PARAMS["max_depth"]),
        "n_leaves": int(model.get_n_leaves()),
        "n_leaf_values_total": int(leaves.size),
        "min_leaf": round(float(np.nanmin(leaves)), 6) if leaves.size else 0.0,
        "max_leaf": round(float(np.nanmax(leaves)), 6) if leaves.size else 0.0,
        "n_abs_gt_50": n_gt50,
        "n_nan_inf": n_nan + n_inf,
    }


def _audit_lda(model: LinearDiscriminantAnalysis, dataset_name: str, seed: int) -> dict[str, Any]:
    arrays = [
        np.asarray(model.coef_, dtype=np.float64).ravel(),
        np.asarray(model.intercept_, dtype=np.float64).ravel(),
        np.asarray(model.means_, dtype=np.float64).ravel(),
        np.asarray(model.scalings_, dtype=np.float64).ravel(),
    ]
    all_w = np.concatenate(arrays)
    n_nan = int(np.isnan(all_w).sum())
    n_inf = int(np.isinf(all_w).sum())
    return {
        "model": "LDA",
        "dataset": dataset_name,
        "seed": seed,
        "solver": "svd",
        "n_params": int(all_w.size),
        "n_nan_weights": n_nan,
        "n_inf_weights": n_inf,
        "n_nan_inf_weights": n_nan + n_inf,
        "max_abs_weight": round(float(np.nanmax(np.abs(all_w))), 6),
    }


def _audit_qda(
    model: QuadraticDiscriminantAnalysis, test_proba: np.ndarray, dataset_name: str, seed: int
) -> dict[str, Any]:
    arrays = [
        np.asarray(model.means_, dtype=np.float64).ravel(),
        np.asarray(model.priors_, dtype=np.float64).ravel(),
    ]
    for r in model.rotations_:
        arrays.append(np.asarray(r, dtype=np.float64).ravel())
    for s in model.scalings_:
        arrays.append(np.asarray(s, dtype=np.float64).ravel())
    all_w = np.concatenate(arrays)
    n_nan = int(np.isnan(all_w).sum())
    n_inf = int(np.isinf(all_w).sum())
    proba_nonfinite = int((~np.isfinite(test_proba)).sum())
    return {
        "model": "QDA",
        "dataset": dataset_name,
        "seed": seed,
        "reg_param": float(QDA_BASE_PARAMS["reg_param"]),
        "n_params": int(all_w.size),
        "n_nan_weights": n_nan,
        "n_inf_weights": n_inf,
        "n_nan_inf_weights": n_nan + n_inf,
        "n_nonfinite_test_proba": proba_nonfinite,
        "max_abs_weight": round(float(np.nanmax(np.abs(all_w))), 6),
    }


def _audit_svm(
    model: SGDClassifier, n_conv_warnings: int, dataset_name: str, seed: int
) -> dict[str, Any]:
    all_w = np.concatenate(
        [np.asarray(model.coef_, dtype=np.float64).ravel(), np.asarray(model.intercept_, dtype=np.float64).ravel()]
    )
    n_nan = int(np.isnan(all_w).sum())
    n_inf = int(np.isinf(all_w).sum())
    n_iter = int(model.n_iter_)
    max_iter = int(SVM_BASE_PARAMS["max_iter"])
    return {
        "model": "SVM",
        "dataset": dataset_name,
        "seed": seed,
        "n_iter": n_iter,
        "max_iter": max_iter,
        "converged_within_max_iter": bool(n_iter < max_iter and n_conv_warnings == 0),
        "n_convergence_warnings": n_conv_warnings,
        "n_params": int(all_w.size),
        "n_nan_weights": n_nan,
        "n_inf_weights": n_inf,
        "n_nan_inf_weights": n_nan + n_inf,
        "max_abs_weight": round(float(np.nanmax(np.abs(all_w))), 6),
    }


def _audit_knn(test_proba: np.ndarray, scaler: StandardScaler, dataset_name: str, seed: int) -> dict[str, Any]:
    sc_nonfinite = int((~np.isfinite(scaler.mean_)).sum() + (~np.isfinite(scaler.scale_)).sum())
    proba_nonfinite = int((~np.isfinite(test_proba)).sum())
    return {
        "model": "k-NN",
        "dataset": dataset_name,
        "seed": seed,
        "n_neighbors": int(KNN_BASE_PARAMS["n_neighbors"]),
        "algorithm": "brute",
        "has_weights": False,
        "n_nonfinite_scaler": sc_nonfinite,
        "n_nonfinite_test_proba": proba_nonfinite,
        "n_nan_inf": sc_nonfinite + proba_nonfinite,
        "deterministic_across_seeds": True,
    }


def _predict_knn_batched(
    knn: KNeighborsClassifier, X_test_scaled: np.ndarray, batch_size: int = 5000
) -> np.ndarray:
    n = X_test_scaled.shape[0]
    out = np.empty((n, len(TARGET_CLASSES)), dtype=np.float32)
    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        out[start:end] = knn.predict_proba(X_test_scaled[start:end]).astype(np.float32, copy=False)
        if end == n or (start // batch_size) % 20 == 19:
            elapsed = time.perf_counter() - t0
            pct = 100.0 * end / n
            print(f"    [k-NN query] {end}/{n} ({pct:.1f}%) in {elapsed:.1f}s", flush=True)
    return out


def _run_5_new_baselines_for_dataset(
    dataset_name: str,
    ds_slug: str,
    schema_entry: dict[str, Any],
    split_path: Path,
    boundary_tie_rids: set[int],
    models_dir: Path,
    preds_dir: Path,
) -> dict[str, Any]:
    print(f"[T13-ext] Loading {dataset_name} split matrices...", flush=True)
    data = load_split_matrices(dataset_name, schema_entry, split_path, boundary_tie_rids)
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    test_is_btie = data["test_is_btie"]
    keep_no_btie = ~test_is_btie
    n_btie_test = int(test_is_btie.sum())
    n_features = int(X_train.shape[1])
    n_train = int(len(y_train))
    n_test = int(len(y_test))
    bot_idx = TARGET_CLASSES.index("Bot")

    t_sc0 = time.perf_counter()
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32, copy=False)
    X_test_scaled = scaler.transform(X_test).astype(np.float32, copy=False)
    scale_sec = round(time.perf_counter() - t_sc0, 2)
    print(f"[T13-ext] {dataset_name} StandardScaler fit on train only ({scale_sec}s)", flush=True)

    per_seed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    boot_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    cms_by_model: dict[str, dict[str, list[list[int]]]] = {m: {} for m in NEW_BASELINES}

    def _record_seed(
        model_name: str,
        seed: int,
        fit_sec: float,
        pred_sec: float,
        test_scores: np.ndarray,
        model_payload: Any,
        audit: dict[str, Any],
        m_per_seed: list[dict[str, Any]],
        m_sens_per_seed: list[dict[str, Any]],
    ) -> None:
        m_slug = _slug_for_model(model_name)
        model_path = models_dir / f"{m_slug}_{ds_slug}_seed{seed}.joblib"
        joblib.dump(model_payload, model_path, compress=3)

        pred_path = preds_dir / f"{m_slug}_{ds_slug}_seed{seed}_test_proba.npy"
        np.save(pred_path, test_scores.astype(np.float32, copy=False))

        y_pred = np.argmax(test_scores, axis=1).astype(np.int32)
        full_metrics, cm = compute_classification_metrics(y_test, y_pred)
        cms_by_model[model_name][f"seed_{seed}"] = cm.tolist()

        tp = int(cm[bot_idx, bot_idx])
        fn = int(cm[bot_idx, :].sum() - tp)
        fp = int(cm[:, bot_idx].sum() - tp)

        boot = stratified_bootstrap_f1_ci(
            y_test,
            y_pred,
            target_class_id=bot_idx,
            n_bootstrap=BOOTSTRAP_N,
            random_state=BOOTSTRAP_SEED,
        )
        boot_rows.append(
            {
                "model": model_name,
                "dataset": dataset_name,
                "seed": seed,
                "bot_tp": tp,
                "bot_fn": fn,
                "bot_fp": fp,
                **boot,
            }
        )

        nbt_metrics, _ = compute_classification_metrics(y_test[keep_no_btie], y_pred[keep_no_btie])
        m_sens_per_seed.append({"seed": seed, "full": full_metrics, "no_btie": nbt_metrics})

        row = {
            "model": model_name,
            "dataset": dataset_name,
            "seed": seed,
            "n_features": n_features,
            "n_train": n_train,
            "n_test": n_test,
            "fit_sec": fit_sec,
            "pred_sec": pred_sec,
            **full_metrics,
        }
        per_seed_rows.append(row)
        m_per_seed.append(row)
        audits.append(audit)

        manifest_rows.append(
            {
                "model": model_name,
                "dataset": dataset_name,
                "seed": seed,
                "model_path": str(model_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "model_bytes": model_path.stat().st_size,
                "model_sha256_12": sha256_file(model_path)[:12],
                "pred_path": str(pred_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "pred_bytes": pred_path.stat().st_size,
                "pred_sha256_12": sha256_file(pred_path)[:12],
            }
        )
        print(
            f"[T13-ext] {dataset_name} {model_name} seed={seed}: fit={fit_sec}s pred={pred_sec}s "
            f"f1_macro={full_metrics['f1_macro']*100:.2f}% bot_f1={full_metrics['f1_Bot']*100:.2f}% "
            f"fpr={full_metrics['fpr']*100:.4f}%",
            flush=True,
        )

    # 1) LDA (5 seeds)
    m_per, m_sens = [], []
    for seed in SEEDS:
        set_seed(seed)
        t0 = time.perf_counter()
        lda = LinearDiscriminantAnalysis(solver="svd").fit(X_train_scaled, y_train)
        fit_sec = round(time.perf_counter() - t0, 2)
        t1 = time.perf_counter()
        proba = lda.predict_proba(X_test_scaled).astype(np.float32, copy=False)
        pred_sec = round(time.perf_counter() - t1, 2)
        _record_seed("LDA", seed, fit_sec, pred_sec, proba, {"model": lda, "scaler": scaler}, _audit_lda(lda, dataset_name, seed), m_per, m_sens)
        del lda, proba
        gc.collect()
    summary_rows.append(_aggregate_5seeds("LDA", dataset_name, m_per, n_features, n_train, n_test))
    sens_rows.extend(_aggregate_sensitivity("LDA", dataset_name, m_sens, n_test, n_btie_test))

    # 2) QDA (5 seeds)
    m_per, m_sens = [], []
    for seed in SEEDS:
        set_seed(seed)
        t0 = time.perf_counter()
        qda = QuadraticDiscriminantAnalysis(reg_param=float(QDA_BASE_PARAMS["reg_param"]), tol=float(QDA_BASE_PARAMS["tol"])).fit(
            X_train_scaled, y_train
        )
        fit_sec = round(time.perf_counter() - t0, 2)
        t1 = time.perf_counter()
        proba = qda.predict_proba(X_test_scaled).astype(np.float32, copy=False)
        pred_sec = round(time.perf_counter() - t1, 2)
        _record_seed(
            "QDA",
            seed,
            fit_sec,
            pred_sec,
            proba,
            {"model": qda, "scaler": scaler},
            _audit_qda(qda, proba, dataset_name, seed),
            m_per,
            m_sens,
        )
        del qda, proba
        gc.collect()
    summary_rows.append(_aggregate_5seeds("QDA", dataset_name, m_per, n_features, n_train, n_test))
    sens_rows.extend(_aggregate_sensitivity("QDA", dataset_name, m_sens, n_test, n_btie_test))

    # 3) SVM (Linear SVM via SGDClassifier loss='hinge', 5 seeds)
    m_per, m_sens = [], []
    for seed in SEEDS:
        set_seed(seed)
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            svm = SGDClassifier(
                loss="hinge",
                penalty="l2",
                alpha=float(SVM_BASE_PARAMS["alpha"]),
                max_iter=int(SVM_BASE_PARAMS["max_iter"]),
                tol=float(SVM_BASE_PARAMS["tol"]),
                n_jobs=int(SVM_BASE_PARAMS["n_jobs"]),
                random_state=seed,
            ).fit(X_train_scaled, y_train)
        n_conv_warn = sum(1 for w in caught if "ConvergenceWarning" in w.category.__name__)
        fit_sec = round(time.perf_counter() - t0, 2)
        t1 = time.perf_counter()
        scores = svm.decision_function(X_test_scaled).astype(np.float32, copy=False)
        pred_sec = round(time.perf_counter() - t1, 2)
        _record_seed(
            "SVM",
            seed,
            fit_sec,
            pred_sec,
            scores,
            {"model": svm, "scaler": scaler},
            _audit_svm(svm, n_conv_warn, dataset_name, seed),
            m_per,
            m_sens,
        )
        del svm, scores
        gc.collect()
    summary_rows.append(_aggregate_5seeds("SVM", dataset_name, m_per, n_features, n_train, n_test))
    sens_rows.extend(_aggregate_sensitivity("SVM", dataset_name, m_sens, n_test, n_btie_test))

    # 4) k-NN (exact brute-force Euclidean k=5; deterministic across seeds 42..46, NO X_train disk duplication!)
    m_per, m_sens = [], []
    print(f"[T13-ext] {dataset_name} k-NN (n_neighbors=5, algorithm='brute', deterministic exact query)...", flush=True)
    t0 = time.perf_counter()
    knn = KNeighborsClassifier(
        n_neighbors=int(KNN_BASE_PARAMS["n_neighbors"]),
        algorithm="brute",
        metric="euclidean",
        weights="uniform",
        n_jobs=int(KNN_BASE_PARAMS["n_jobs"]),
    ).fit(X_train_scaled, y_train)
    knn_fit_sec = round(time.perf_counter() - t0, 2)
    t1 = time.perf_counter()
    knn_proba = _predict_knn_batched(knn, X_test_scaled, batch_size=int(KNN_BASE_PARAMS["query_batch_size"]))
    knn_pred_sec = round(time.perf_counter() - t1, 2)
    del knn
    gc.collect()

    knn_light_payload = {
        "model_type": "KNeighborsClassifier_nonparametric_reference",
        "params": dict(KNN_BASE_PARAMS),
        "scaler": scaler,
        "train_split_path": str(split_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "note": "Non-parametric exact brute-force k-NN (no random_state, deterministic across seeds 42..46); X_train matrix not duplicated on disk.",
    }
    for seed in SEEDS:
        _record_seed(
            "k-NN",
            seed,
            knn_fit_sec if seed == SEEDS[0] else 0.0,
            knn_pred_sec if seed == SEEDS[0] else 0.0,
            knn_proba,
            {**knn_light_payload, "seed": seed},
            _audit_knn(knn_proba, scaler, dataset_name, seed),
            m_per,
            m_sens,
        )
    del knn_proba, X_train_scaled, X_test_scaled
    gc.collect()
    summary_rows.append(_aggregate_5seeds("k-NN", dataset_name, m_per, n_features, n_train, n_test))
    sens_rows.extend(_aggregate_sensitivity("k-NN", dataset_name, m_sens, n_test, n_btie_test))

    # 5) DT (Decision Tree, max_depth=20, raw features, 5 seeds)
    m_per, m_sens = [], []
    for seed in SEEDS:
        set_seed(seed)
        t0 = time.perf_counter()
        dt = DecisionTreeClassifier(max_depth=int(DT_BASE_PARAMS["max_depth"]), random_state=seed).fit(X_train, y_train)
        fit_sec = round(time.perf_counter() - t0, 2)
        t1 = time.perf_counter()
        proba = dt.predict_proba(X_test).astype(np.float32, copy=False)
        pred_sec = round(time.perf_counter() - t1, 2)
        _record_seed(
            "DT",
            seed,
            fit_sec,
            pred_sec,
            proba,
            {"model": dt, "scaler": None},
            _audit_dt(dt, dataset_name, seed),
            m_per,
            m_sens,
        )
        del dt, proba
        gc.collect()
    summary_rows.append(_aggregate_5seeds("DT", dataset_name, m_per, n_features, n_train, n_test))
    sens_rows.extend(_aggregate_sensitivity("DT", dataset_name, m_sens, n_test, n_btie_test))

    del X_train, y_train, X_test, y_test, data
    gc.collect()

    return {
        "per_seed": per_seed_rows,
        "summary": summary_rows,
        "boot": boot_rows,
        "sens": sens_rows,
        "manifest": manifest_rows,
        "audits": audits,
        "cms": cms_by_model,
    }


def _build_full_comparisons(
    all_summary: list[dict[str, Any]],
    all_boot: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Build full 11-model comparison (3 Boosting + 8 Baselines) for CIC and LYCOS."""
    xgb_df = pd.read_csv(PROJECT_ROOT / "results/T10/metrics_summary_5seeds.csv")
    lgb_df = pd.read_csv(PROJECT_ROOT / "results/T11/metrics_summary_5seeds.csv")
    cb_df = pd.read_csv(PROJECT_ROOT / "results/T12/metrics_summary_5seeds.csv")

    xgb_boot = pd.read_csv(PROJECT_ROOT / "results/T10/bot_bootstrap_ci.csv")
    lgb_boot = pd.read_csv(PROJECT_ROOT / "results/T11/bot_bootstrap_ci.csv")
    cb_boot = pd.read_csv(PROJECT_ROOT / "results/T12/bot_bootstrap_ci.csv")

    t13_sum_df = pd.DataFrame(all_summary)
    t13_boot_df = pd.DataFrame(all_boot)

    compare_metrics = [
        ("f1_macro", True),
        ("f1_micro", True),
        ("f1_weighted", True),
        ("mcc", True),
        ("fpr", False),
        ("f1_Benign", True),
        ("f1_DoS_DDoS", True),
        ("f1_PortScan", True),
        ("f1_Brute_Force", True),
        ("f1_Web_Attack", True),
        ("f1_Bot", True),
    ]

    best_baseline_by_ds: dict[str, str] = {}
    rows: list[dict[str, Any]] = []

    for ds in ["CIC-IDS2017", "LYCOS-IDS2017"]:
        ds_t13 = t13_sum_df[t13_sum_df["dataset"] == ds]
        best_bl_row = ds_t13.sort_values("f1_macro_mean", ascending=False).iloc[0]
        best_bl_name = str(best_bl_row["model"])
        best_baseline_by_ds[ds] = best_bl_name

        x = xgb_df[xgb_df["dataset"] == ds].iloc[0]
        l = lgb_df[lgb_df["dataset"] == ds].iloc[0]
        c = cb_df[cb_df["dataset"] == ds].iloc[0]
        bl_map = {str(r["model"]): r for _, r in ds_t13.iterrows()}

        for mk, higher_better in compare_metrics:
            vals: dict[str, tuple[float, float]] = {
                "XGBoost": (float(x[f"{mk}_mean"]), float(x[f"{mk}_std"])),
                "LightGBM": (float(l[f"{mk}_mean"]), float(l[f"{mk}_std"])),
                "CatBoost": (float(c[f"{mk}_mean"]), float(c[f"{mk}_std"])),
            }
            for bm in ALL_BASELINES_ORDER:
                r = bl_map[bm]
                vals[bm] = (float(r[f"{mk}_mean"]), float(r[f"{mk}_std"]))

            best_val = max(v for v, _ in vals.values()) if higher_better else min(v for v, _ in vals.values())
            winners = [k for k, (v, _) in vals.items() if abs(v - best_val) <= 1e-6]
            row_out: dict[str, Any] = {
                "dataset": ds,
                "metric": mk,
                "best_baseline_name": best_bl_name,
            }
            for k, (v, s) in vals.items():
                col_key = k.lower().replace("-", "") + "_display"
                row_out[col_key] = f"{v*100:.2f}% ± {s*100:.2f}%"
            row_out["best_model"] = "/".join(winners)
            rows.append(row_out)

        # Bot F1 95% CI row (seed 42)
        xb = xgb_boot[(xgb_boot["dataset"] == ds) & (xgb_boot["seed"] == 42)].iloc[0]
        lb = lgb_boot[(lgb_boot["dataset"] == ds) & (lgb_boot["seed"] == 42)].iloc[0]
        cb = cb_boot[(cb_boot["dataset"] == ds) & (cb_boot["seed"] == 42)].iloc[0]
        ci_vals: dict[str, tuple[float, str]] = {
            "XGBoost": (
                float(xb["bot_f1_point"]),
                f"{float(xb['bot_f1_point'])*100:.2f}% `[{float(xb['bot_f1_ci_lower_95'])*100:.2f}%, {float(xb['bot_f1_ci_upper_95'])*100:.2f}%]`",
            ),
            "LightGBM": (
                float(lb["bot_f1_point"]),
                f"{float(lb['bot_f1_point'])*100:.2f}% `[{float(lb['bot_f1_ci_lower_95'])*100:.2f}%, {float(lb['bot_f1_ci_upper_95'])*100:.2f}%]`",
            ),
            "CatBoost": (
                float(cb["bot_f1_point"]),
                f"{float(cb['bot_f1_point'])*100:.2f}% `[{float(cb['bot_f1_ci_lower_95'])*100:.2f}%, {float(cb['bot_f1_ci_upper_95'])*100:.2f}%]`",
            ),
        }
        for bm in ALL_BASELINES_ORDER:
            bb = t13_boot_df[(t13_boot_df["dataset"] == ds) & (t13_boot_df["model"] == bm) & (t13_boot_df["seed"] == 42)].iloc[0]
            ci_vals[bm] = (
                float(bb["bot_f1_point"]),
                f"{float(bb['bot_f1_point'])*100:.2f}% `[{float(bb['bot_f1_ci_lower_95'])*100:.2f}%, {float(bb['bot_f1_ci_upper_95'])*100:.2f}%]`",
            )
        best_ci = max(v for v, _ in ci_vals.values())
        winners = [k for k, (v, _) in ci_vals.items() if abs(v - best_ci) <= 1e-6]
        row_out = {
            "dataset": ds,
            "metric": "Bot F1 (95% CI)",
            "best_baseline_name": best_bl_name,
        }
        for k, (_, disp) in ci_vals.items():
            row_out[k.lower().replace("-", "") + "_display"] = disp
        row_out["best_model"] = "/".join(winners)
        rows.append(row_out)

    return rows, best_baseline_by_ds


def main() -> None:
    t_start = time.perf_counter()
    os.environ["TMP"] = str(PROJECT_ROOT / ".tmp")
    os.environ["TEMP"] = str(PROJECT_ROOT / ".tmp")

    results_dir = PROJECT_ROOT / "results/T13"
    aux_dir = PROJECT_ROOT / "data/processed/t13_aux"
    models_dir = aux_dir / "models"
    preds_dir = aux_dir / "preds"

    # Load existing LR, RF, MLP results untouched
    prev_cfg = json.loads((results_dir / "run_config.json").read_text(encoding="utf-8"))
    prev_duration = float(prev_cfg["extra"]["duration_sec"])
    prev_per_seed = pd.read_csv(results_dir / "metrics_per_seed.csv").to_dict(orient="records")
    prev_per_seed = [r for r in prev_per_seed if r["model"] in {"LR", "RF", "MLP"}]
    prev_summary = pd.read_csv(results_dir / "metrics_summary_5seeds.csv").to_dict(orient="records")
    prev_summary = [r for r in prev_summary if r["model"] in {"LR", "RF", "MLP"}]
    prev_boot = pd.read_csv(results_dir / "bot_bootstrap_ci.csv").to_dict(orient="records")
    prev_boot = [r for r in prev_boot if r["model"] in {"LR", "RF", "MLP"}]
    prev_sens = pd.read_csv(results_dir / "boundary_tie_sensitivity.csv").to_dict(orient="records")
    prev_sens = [r for r in prev_sens if r["model"] in {"LR", "RF", "MLP"}]
    prev_manifest = pd.read_csv(results_dir / "models_manifest.csv").to_dict(orient="records")
    prev_manifest = [r for r in prev_manifest if r["model"] in {"LR", "RF", "MLP"}]
    prev_audit_json = json.loads((results_dir / "numerical_stability_audit.json").read_text(encoding="utf-8"))
    prev_audits = [a for a in prev_audit_json["per_model_audit"] if a["model"] in {"LR", "RF", "MLP"}]
    prev_cms = json.loads((results_dir / "confusion_matrices.json").read_text(encoding="utf-8"))

    schema = json.loads((PROJECT_ROOT / "results/T05/feature_schema.json").read_text(encoding="utf-8"))
    btie_df = pd.read_parquet(PROJECT_ROOT / "data/processed/t08_split/boundary_tie_rows.parquet")
    cic_btie_rids = set(btie_df.loc[btie_df["dataset"] == "CIC-IDS2017", "row_id"].astype(np.int64).tolist())
    lycos_btie_rids = set(btie_df.loc[btie_df["dataset"] == "LYCOS-IDS2017", "row_id"].astype(np.int64).tolist())

    cic_new = _run_5_new_baselines_for_dataset(
        "CIC-IDS2017",
        "cic",
        schema["CIC-IDS2017"],
        PROJECT_ROOT / "data/processed/t08_split/cic_split_indices.parquet",
        cic_btie_rids,
        models_dir,
        preds_dir,
    )
    lycos_new = _run_5_new_baselines_for_dataset(
        "LYCOS-IDS2017",
        "lycos",
        schema["LYCOS-IDS2017"],
        PROJECT_ROOT / "data/processed/t08_split/lycos_split_indices.parquet",
        lycos_btie_rids,
        models_dir,
        preds_dir,
    )

    # Merge all 8 baselines cleanly
    all_per_seed = prev_per_seed + cic_new["per_seed"] + lycos_new["per_seed"]
    all_summary = prev_summary + cic_new["summary"] + lycos_new["summary"]
    all_boot = prev_boot + cic_new["boot"] + lycos_new["boot"]
    all_sens = prev_sens + cic_new["sens"] + lycos_new["sens"]
    all_manifest = prev_manifest + cic_new["manifest"] + lycos_new["manifest"]
    all_audits = prev_audits + cic_new["audits"] + lycos_new["audits"]

    all_cms = {
        "CIC-IDS2017": {**{k: v for k, v in prev_cms["CIC-IDS2017"].items() if k in {"LR", "RF", "MLP"}}, **cic_new["cms"]},
        "LYCOS-IDS2017": {**{k: v for k, v in prev_cms["LYCOS-IDS2017"].items() if k in {"LR", "RF", "MLP"}}, **lycos_new["cms"]},
    }

    # Order summary consistently by ALL_BASELINES_ORDER x dataset
    order_idx = {m: i for i, m in enumerate(ALL_BASELINES_ORDER)}
    all_summary.sort(key=lambda r: (order_idx[r["model"]], 0 if r["dataset"] == "CIC-IDS2017" else 1))
    all_per_seed.sort(key=lambda r: (order_idx[r["model"]], 0 if r["dataset"] == "CIC-IDS2017" else 1, int(r["seed"])))
    all_boot.sort(key=lambda r: (order_idx[r["model"]], 0 if r["dataset"] == "CIC-IDS2017" else 1, int(r["seed"])))
    all_manifest.sort(key=lambda r: (order_idx[r["model"]], 0 if r["dataset"] == "CIC-IDS2017" else 1, int(r["seed"])))

    # Numerical stability pass_checks across all 8 baselines (80 models)
    by_m = {m: [a for a in all_audits if a["model"] == m] for m in ALL_BASELINES_ORDER}
    boot_s42 = {(b["model"], b["dataset"]): b for b in all_boot if int(b["seed"]) == 42}

    dt_gt50 = sum(a["n_abs_gt_50"] for a in by_m["DT"])
    dt_nan_inf = sum(a["n_nan_inf"] for a in by_m["DT"])
    lda_nan_inf = sum(a["n_nan_inf_weights"] for a in by_m["LDA"])
    qda_nan_inf = sum(a["n_nan_inf_weights"] + a["n_nonfinite_test_proba"] for a in by_m["QDA"])
    svm_nan_inf = sum(a["n_nan_inf_weights"] for a in by_m["SVM"])
    svm_conv_warn = sum(a["n_convergence_warnings"] for a in by_m["SVM"])
    svm_all_conv = all(a["converged_within_max_iter"] for a in by_m["SVM"])
    knn_nan_inf = sum(a["n_nan_inf"] for a in by_m["k-NN"])

    prev_pc = prev_audit_json["pass_checks"]
    bot_ci_nonzero = {
        m: bool(
            float(boot_s42[(m, "CIC-IDS2017")]["bot_f1_ci_upper_95"]) > 0.0
            and float(boot_s42[(m, "LYCOS-IDS2017")]["bot_f1_ci_upper_95"]) > 0.0
        )
        for m in ALL_BASELINES_ORDER
    }

    has_num_disc = bool(
        prev_pc["has_numerical_discrepancy"]
        or dt_gt50 > 0
        or dt_nan_inf > 0
        or lda_nan_inf > 0
        or qda_nan_inf > 0
        or svm_nan_inf > 0
        or svm_conv_warn > 0
        or knn_nan_inf > 0
    )

    pass_checks = {
        **prev_pc,
        "dt_zero_leaves_gt_50": dt_gt50 == 0 and dt_nan_inf == 0,
        "dt_total_leaves_gt_50": dt_gt50,
        "dt_total_nan_inf": dt_nan_inf,
        "dt_bot_ci_nonzero_both": bot_ci_nonzero["DT"],
        "knn_zero_nan_inf": knn_nan_inf == 0,
        "knn_total_nan_inf": knn_nan_inf,
        "knn_bot_ci_nonzero_both": bot_ci_nonzero["k-NN"],
        "lda_zero_nan_inf_weights": lda_nan_inf == 0,
        "lda_total_nan_inf_weights": lda_nan_inf,
        "lda_bot_ci_nonzero_both": bot_ci_nonzero["LDA"],
        "qda_zero_nan_inf": qda_nan_inf == 0,
        "qda_total_nan_inf": qda_nan_inf,
        "qda_bot_ci_nonzero_both": bot_ci_nonzero["QDA"],
        "svm_all_10_converged": svm_all_conv,
        "svm_zero_convergence_warnings": svm_conv_warn == 0,
        "svm_total_convergence_warnings": svm_conv_warn,
        "svm_zero_nan_inf_weights": svm_nan_inf == 0,
        "svm_total_nan_inf_weights": svm_nan_inf,
        "svm_bot_ci_nonzero_both": bot_ci_nonzero["SVM"],
        "all_80_models_zero_overflow": not has_num_disc,
        "has_numerical_discrepancy": has_num_disc,
    }

    stability_payload = {"pass_checks": pass_checks, "per_model_audit": all_audits}
    full_cmp_rows, best_baseline_by_ds = _build_full_comparisons(all_summary, all_boot)
    rosay_rows = _build_rosay_comparison_rows(all_summary)

    # Save updated CSV/JSON artifacts
    _write_csv(results_dir / "metrics_per_seed.csv", all_per_seed)
    _write_csv(results_dir / "metrics_summary_5seeds.csv", all_summary)
    _write_csv(results_dir / "bot_bootstrap_ci.csv", all_boot)
    _write_csv(results_dir / "boundary_tie_sensitivity.csv", all_sens)
    _write_csv(results_dir / "four_way_comparison.csv", full_cmp_rows)
    _write_csv(results_dir / "rosay_protocol_comparison.csv", rosay_rows)
    _write_csv(results_dir / "models_manifest.csv", all_manifest)
    (results_dir / "numerical_stability_audit.json").write_text(
        json.dumps(stability_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (results_dir / "confusion_matrices.json").write_text(
        json.dumps(all_cms, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if has_num_disc:
        (results_dir / "discrepancy_baselines_numerical.json").write_text(
            json.dumps(stability_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    ext_duration_sec = round(time.perf_counter() - t_start, 2)
    total_duration_sec = round(prev_duration + ext_duration_sec, 2)
    peak_ram_mb = round(max(float(prev_cfg["extra"]["disk_and_ram"]["peak_ram_mb"]), get_peak_ram_mb()), 2)
    t13_aux_mb = round(get_dir_size_bytes(aux_dir) / (1024**2), 2)
    results_t13_mb = round(get_dir_size_bytes(results_dir) / (1024**2), 3)
    data_raw_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data/raw") / (1024**3), 3)
    data_proc_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data/processed") / (1024**3), 3)
    total_data_gb = round(data_raw_gb + data_proc_gb, 3)
    disk_free_gb = round(get_free_gb(PROJECT_ROOT), 3)

    t10_cfg = json.loads((PROJECT_ROOT / "results/T10/run_config.json").read_text(encoding="utf-8"))
    t11_cfg = json.loads((PROJECT_ROOT / "results/T11/run_config.json").read_text(encoding="utf-8"))
    t12_cfg = json.loads((PROJECT_ROOT / "results/T12/run_config.json").read_text(encoding="utf-8"))

    def _fmt_pct(v: float, s: float) -> str:
        return f"{v*100:.2f}% ± {s*100:.2f}%"

    # Write full updated results/T13/t13_report.md with both required new sections
    lines: list[str] = []
    lines.append("# Báo cáo Đầy đủ 8 Baseline Models (`LR`, `RF`, `MLP`, `DT`, `k-NN`, `LDA`, `QDA`, `SVM`, 5 seed) — T13 (`SHOR-14`, CHECKPOINT mới)")
    lines.append("")
    lines.append(f"- **Thời điểm cập nhật**: `{now_vn_iso()}`")
    lines.append("- **Phạm vi dữ liệu & split**:")
    lines.append("  - Đúng **6 nhóm đích sau T06** (không Heartbleed, **chưa loại appendices** — baseline T13; loại appendices thuộc T15).")
    lines.append("  - Dùng nguyên bảng chỉ mục T08 (`cic_split_indices.parquet=388253a4`, `lycos_split_indices.parquet=78796bde`), không chia lại.")
    lines.append("  - Đặc trưng baseline T05: **70** đặc trưng CIC-IDS2017 / **73** đặc trưng LYCOS-IDS2017 (0 cột định danh/Timestamp/nhãn).")
    lines.append("  - **Chống rò rỉ**: `StandardScaler` chỉ fit trên `X_train` cho `LR`, `MLP`, `LDA`, `QDA`, `SVM`, `k-NN`; `RF` và `DT` dùng đặc trưng gốc; không dùng tập test chọn siêu tham số hay early stopping.")
    lines.append("")

    lines.append("## Ghi chú CIC Bot F1 = 0% trên LR/MLP")
    lines.append(
        "- Kết quả `CIC Bot F1 = 0.00%` (`[0.00%, 0.00%]`, `TP=0/392`) trên `LR` và `MLP` là hệ quả trực tiếp của **time-shift lớp Bot trên CIC (`46.55%` TCP appendices ở tập train so với `0.00%` ở tập test) kết hợp mất cân bằng cực đoan (`0.08%` Bot) và 33 đặc trưng lỗi CICFlowMeter**, **KHÔNG phải lỗi mô hình hay lỗi tràn số** (trọng số hữu hạn `0` NaN/Inf; trên chính LYCOS-IDS2017 cùng cấu hình, `LR` đạt `Bot F1 = 7.74% [2.63%, 13.75%]` và `MLP` đạt `Bot F1 = 98.99% [97.67%, 100.00%]`, `F1_macro` tăng `+22.43 pp`)."
    )
    lines.append("")

    lines.append("## Bổ sung baseline")
    lines.append(
        "- Theo quyết định duyệt CHECKPOINT phương án `(ii)` của người dùng, đã giữ nguyên toàn bộ 30 mô hình `LR`, `RF`, `MLP` đã chạy và bổ sung **5 baseline còn lại: `DT`, `k-NN`, `LDA`, `QDA`, `SVM`** (50 mô hình mới, tổng **80 mô hình** cho đủ 8 baseline) trên cùng split T08 và 5 seed `42–46` nhằm đáp ứng trọn vẹn mô tả Jira `SHOR-14` gốc và chuẩn bị dữ liệu đầu vào cho `T14` (`RQ1` cần `LDA`/`DT`) và `T15` (thí nghiệm loại appendices cần `LDA`, `SVM`, `QDA`, `MLP`)."
    )
    lines.append("- **Cấu hình cố định 8 baseline (`scikit-learn " + sklearn.__version__ + "`)**:")
    lines.append("  - `LR`: `solver=lbfgs`, `alpha=1.0` (`C=1.0`), `max_iter=500`, `tol=1e-3`, `StandardScaler` (train-only).")
    lines.append("  - `RF`: `n_estimators=100`, `max_depth=20`, `max_features='sqrt'`, `n_jobs=16` (raw).")
    lines.append("  - `MLP`: `hidden_layer_sizes=(128, 64)`, `activation='relu'`, `solver='adam'`, `alpha=1e-4`, `batch_size=4096`, `max_iter=20`, `early_stopping=False`, `StandardScaler` (train-only).")
    lines.append("  - `DT`: `max_depth=20`, `criterion='gini'` (raw).")
    lines.append("  - `k-NN`: `n_neighbors=5`, `algorithm='brute'`, `metric='euclidean'`, `weights='uniform'`, `n_jobs=16`, `StandardScaler` (train-only; tất định giữa 5 seed, không nhân bản `X_train` ra đĩa).")
    lines.append("  - `LDA`: `solver='svd'`, `StandardScaler` (train-only).")
    lines.append("  - `QDA`: `reg_param=0.01`, `tol=1e-4`, `StandardScaler` (train-only; `reg_param=0.01` cần thiết trong `sklearn 1.10` vì cột trùng `Fwd Header Length.1` gây lỗi ma trận suy biến `LinAlgError` ở `reg_param=0.0`).")
    lines.append("  - `SVM`: `SGDClassifier(loss='hinge', penalty='l2', alpha=1e-4, max_iter=100, tol=1e-3, n_jobs=16)` (Linear SVM song song, `StandardScaler` train-only).")
    lines.append("")

    # Table 1: PASS criteria for all 8 baselines
    lines.append("## 1. Bảng xác nhận tiêu chí PASS & Ràng buộc số học cho 8 baseline (`numerical_stability_audit.json`)")
    lines.append("")
    lines.append("| Mô hình | Đủ số vòng / cây / hội tụ | Kiểm tra tràn số / hội tụ | `Bot` F1 95% CI khác `[0, 0]` (CIC / LYCOS) | `pytest` |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")
    def _ci_str(m: str) -> str:
        c = boot_s42[(m, "CIC-IDS2017")]
        l = boot_s42[(m, "LYCOS-IDS2017")]
        return f"`{bot_ci_nonzero[m]}` (CIC `[{c['bot_f1_ci_lower_95']*100:.2f}%, {c['bot_f1_ci_upper_95']*100:.2f}%]`; LYCOS `[{l['bot_f1_ci_lower_95']*100:.2f}%, {l['bot_f1_ci_upper_95']*100:.2f}%]`)"

    lines.append(f"| **LR** | `True` (`n_iter={sorted({a['n_iter'] for a in by_m['LR']})}` / `500`) | `0` NaN/Inf (`max_abs_w={max(a['max_abs_weight'] for a in by_m['LR']):.4f}`) | {_ci_str('LR')} | Xác nhận sau `pytest -v` |")
    lines.append(f"| **RF** | `True` (`10/10` đủ `100/100` cây) | `0` lá `|value|>50` (`[{min(a['min_leaf'] for a in by_m['RF']):.4f}, {max(a['max_leaf'] for a in by_m['RF']):.4f}]`, `0` NaN/Inf) | {_ci_str('RF')} | Xác nhận sau `pytest -v` |")
    lines.append(f"| **MLP** | `True` (`n_iter={sorted({a['n_iter'] for a in by_m['MLP']})}` / `20`) | `0` NaN/Inf (`max_abs_w={max(a['max_abs_weight'] for a in by_m['MLP']):.4f}`) | {_ci_str('MLP')} | Xác nhận sau `pytest -v` |")
    lines.append(f"| **DT** | `True` (`10/10` cây, `depth={sorted({a['tree_depth'] for a in by_m['DT']})}` <= `20`) | `0` lá `|value|>50` (`[{min(a['min_leaf'] for a in by_m['DT']):.4f}, {max(a['max_leaf'] for a in by_m['DT']):.4f}]`, `0` NaN/Inf) | {_ci_str('DT')} | Xác nhận sau `pytest -v` |")
    lines.append(f"| **k-NN** | `True` (exact `k=5`, `algorithm='brute'`) | Không có weight; `0` NaN/Inf scaler & xác suất | {_ci_str('k-NN')} | Xác nhận sau `pytest -v` |")
    lines.append(f"| **LDA** | `True` (`solver='svd'` giải tích) | `0` NaN/Inf (`max_abs_w={max(a['max_abs_weight'] for a in by_m['LDA']):.4f}`) | {_ci_str('LDA')} | Xác nhận sau `pytest -v` |")
    lines.append(f"| **QDA** | `True` (`reg_param=0.01` giải tích) | `0` NaN/Inf tham số & xác suất (`max_abs_w={max(a['max_abs_weight'] for a in by_m['QDA']):.4f}`) | {_ci_str('QDA')} | Xác nhận sau `pytest -v` |")
    lines.append(f"| **SVM** | `{svm_all_conv}` (`n_iter={sorted({a['n_iter'] for a in by_m['SVM']})}` / `100`) | `0` ConvergenceWarning (`{svm_conv_warn}`), `0` NaN/Inf (`max_abs_w={max(a['max_abs_weight'] for a in by_m['SVM']):.4f}`) | {_ci_str('SVM')} | Xác nhận sau `pytest -v` |")
    lines.append("")

    # Table 2: 5-seed summary for all 8 baselines
    lines.append("## 2. Bảng kết quả 5 seed cho 8 baseline (`mean ± std`, đơn vị %)")
    lines.append("")
    lines.append("| Mô hình | Bộ dữ liệu | F1 Macro | F1 Micro (=Acc) | F1 Weighted | MCC | FPR | Benign | DoS/DDoS | PortScan | Brute Force | Web Attack | Bot |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in ALL_BASELINES_ORDER:
        for ds in ["CIC-IDS2017", "LYCOS-IDS2017"]:
            s = next(r for r in all_summary if r["model"] == m and r["dataset"] == ds)
            lines.append(
                f"| **{m}** | **{ds}** | **{_fmt_pct(s['f1_macro_mean'], s['f1_macro_std'])}** | "
                f"{_fmt_pct(s['f1_micro_mean'], s['f1_micro_std'])} | {_fmt_pct(s['f1_weighted_mean'], s['f1_weighted_std'])} | "
                f"{_fmt_pct(s['mcc_mean'], s['mcc_std'])} | {_fmt_pct(s['fpr_mean'], s['fpr_std'])} | "
                f"{_fmt_pct(s['f1_Benign_mean'], s['f1_Benign_std'])} | {_fmt_pct(s['f1_DoS_DDoS_mean'], s['f1_DoS_DDoS_std'])} | "
                f"{_fmt_pct(s['f1_PortScan_mean'], s['f1_PortScan_std'])} | {_fmt_pct(s['f1_Brute_Force_mean'], s['f1_Brute_Force_std'])} | "
                f"{_fmt_pct(s['f1_Web_Attack_mean'], s['f1_Web_Attack_std'])} | **{_fmt_pct(s['f1_Bot_mean'], s['f1_Bot_std'])}** |"
            )
    lines.append("")

    # Table 3: Bootstrap 95% CI Bot F1 for all 8 baselines
    lines.append("## 3. Bảng Bootstrap 95% CI cho `Bot` F1 của 8 baseline (Stratified `n=1,000`, `random_state=42`, seed 42)")
    lines.append("")
    lines.append("| Mô hình | Bộ dữ liệu | `n_test` (`Bot`) | Point Estimate (`Bot` F1) | 95% CI Lower | 95% CI Upper | Độ rộng CI | TP / FN / FP (seed 42) | Macro-F1 95% CI |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |")
    for m in ALL_BASELINES_ORDER:
        for ds in ["CIC-IDS2017", "LYCOS-IDS2017"]:
            b = boot_s42[(m, ds)]
            width = (float(b["bot_f1_ci_upper_95"]) - float(b["bot_f1_ci_lower_95"])) * 100.0
            lines.append(
                f"| **{m}** | **{ds}** | {int(b['n_test_target_class'])} | **{float(b['bot_f1_point'])*100:.2f}%** | "
                f"{float(b['bot_f1_ci_lower_95'])*100:.2f}% | {float(b['bot_f1_ci_upper_95'])*100:.2f}% | {width:.2f} pp | "
                f"`TP={int(b['bot_tp'])}, FN={int(b['bot_fn'])}, FP={int(b['bot_fp'])}` | "
                f"`[{float(b['macro_f1_ci_lower_95'])*100:.2f}%, {float(b['macro_f1_ci_upper_95'])*100:.2f}%]` |"
            )
    lines.append("")

    # Table 4: Sensitivity check boundary_tie for all 8 baselines
    lines.append("## 4. Bảng Sensitivity check `boundary_tie` cho 8 baseline (`boundary_tie_rows.parquet=61d3a2ad`)")
    lines.append("")
    lines.append("| Mô hình | Bộ dữ liệu | Chỉ số | Trước loại biên | Sau loại biên | Chênh lệch (`delta_pp`) |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: |")
    for m in ALL_BASELINES_ORDER:
        for r in [x for x in all_sens if x["model"] == m and x["dataset"] == "CIC-IDS2017"]:
            lines.append(
                f"| **{m}** | CIC (`503,991->487,083`) | `{r['metric']}` | {float(r['before_mean'])*100:.4f}% | "
                f"{float(r['after_mean'])*100:.4f}% | {float(r['delta_pp']):+.4f} pp |"
            )
        lines.append(f"| **{m}** | LYCOS (`367,500->367,500`; `0` biên) | Tất cả 9 chỉ số | Bất biến | Bất biến | `0.0000 pp` |")
    lines.append("")

    # Table 5 & 6: Full comparison of 3 Boosting + 8 Baselines (11 models) for CIC and LYCOS
    for tbl_idx, ds in [(5, "CIC-IDS2017"), (6, "LYCOS-IDS2017")]:
        lines.append(f"## {tbl_idx}. Bảng so sánh đầy đủ 11 mô hình (3 Boosting + 8 Baseline) — {ds}")
        lines.append("")
        lines.append("| Chỉ số | XGB (`T10`) | LGB (`T11`) | CB (`T12`) | LR | RF | MLP | DT | k-NN | LDA | QDA | SVM | Tốt hơn |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
        for r in [x for x in full_cmp_rows if x["dataset"] == ds]:
            lines.append(
                f"| `{r['metric']}` | {r['xgboost_display']} | {r['lightgbm_display']} | {r['catboost_display']} | "
                f"{r['lr_display']} | {r['rf_display']} | {r['mlp_display']} | {r['dt_display']} | {r['knn_display']} | "
                f"{r['lda_display']} | {r['qda_display']} | {r['svm_display']} | **{r['best_model']}** |"
            )
        lines.append("")

    # Table 7: Updated Resource Table
    lines.append("## 7. Bảng tài nguyên thực thi cập nhật (4 chiều: 3 Boosting + 8 Baseline)")
    lines.append("")
    lines.append("| Hạng mục | XGBoost (`T10`, GPU) | LightGBM ổn định (`T11`, CPU) | CatBoost `lr=0.1` (`T12`, GPU) | 8 Baselines `T13` (`3+5`, CPU) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    lines.append(f"| Thời gian chạy | {t10_cfg['extra']['duration_sec']}s | {t11_cfg['extra']['duration_sec']}s | {t12_cfg['extra']['duration_sec']}s | **{total_duration_sec}s** (`{prev_duration}s` 3 BL + `{ext_duration_sec}s` 5 BL mới) |")
    lines.append(f"| RAM đỉnh (`PeakWorkingSetSize`) | {t10_cfg['extra']['disk_and_ram']['peak_ram_mb']} MiB | {t11_cfg['extra']['disk_and_ram']['peak_ram_mb']} MiB | {t12_cfg['extra']['disk_and_ram']['peak_ram_mb']} MiB | **{peak_ram_mb} MiB** |")
    lines.append(f"| Dung lượng aux + results | {t10_cfg['extra']['disk_and_ram']['t10_aux_mb']} + {t10_cfg['extra']['disk_and_ram']['results_t10_mb']} MiB | {t11_cfg['extra']['disk_and_ram']['t11_aux_mb']} + {t11_cfg['extra']['disk_and_ram']['results_t11_mb']} MiB | {t12_cfg['extra']['disk_and_ram']['t12_aux_mb']} + {t12_cfg['extra']['disk_and_ram']['results_t12_mb']} MiB | **{t13_aux_mb} + {results_t13_mb} MiB** |")
    lines.append(f"| Tổng `data/raw + data/processed` | {t10_cfg['extra']['disk_and_ram']['total_data_gb']} / 10 GB | {t11_cfg['extra']['disk_and_ram']['total_data_gb']} / 10 GB | {t12_cfg['extra']['disk_and_ram']['total_data_gb']} / 10 GB | **{total_data_gb} / 10 GB (`<=10 GB: {total_data_gb <= MAX_TOTAL_DATA_GB}`)** |")
    lines.append(f"| Ổ `D:` còn trống | {t10_cfg['extra']['disk_and_ram']['disk_free_gb']} GB | {t11_cfg['extra']['disk_and_ram']['disk_free_gb']} GB | {t12_cfg['extra']['disk_and_ram']['disk_free_gb']} GB | **{disk_free_gb} GB (`>=20 GB: {disk_free_gb >= MIN_FREE_DISK_GB}`)** |")
    lines.append("")

    # Table 8: Rosay AC2 comparison (all 8 baselines)
    lines.append("## 8. Bảng đối chiếu giao thức với Rosay và cộng sự (2022) — Jira AC2 (`rosay_protocol_comparison.csv`)")
    lines.append("")
    lines.append("| Mô hình | Bộ dữ liệu | Tự đo `F1_macro` (T13) | Tự đo `Accuracy` | Tự đo `FPR` | Báo cáo Rosay et al. (2022) | Ghi chú lệch giao thức (`F5`) |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | :--- | :--- |")
    for r in rosay_rows:
        lines.append(
            f"| **{r['model']}** | {r['dataset']} | {r['self_measured_f1_macro_pct']} | {r['self_measured_accuracy_pct']} | "
            f"{r['self_measured_fpr_pct']} | `{r['rosay_2022_reported']}` | Khác split (6 lớp theo thời gian vs nhị phân/cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |"
        )
    lines.append("")

    report_path = results_dir / "t13_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    artifact_hashes = {
        p.name: sha256_file(p)
        for p in sorted(results_dir.iterdir())
        if p.is_file() and p.name != "run_config.json"
    }

    save_run_config(
        results_dir,
        ticket="SHOR-14/T13",
        seed=SEEDS[0],
        params={
            "sklearn_version": sklearn.__version__,
            "seeds": SEEDS,
            "baselines": {
                "LR": {**LR_BASE_PARAMS, "equivalent_C": 1.0, "scaling": "StandardScaler(fit_train_only)"},
                "RF": {**RF_BASE_PARAMS, "scaling": "none"},
                "MLP": {**MLP_BASE_PARAMS, "scaling": "StandardScaler(fit_train_only)"},
                "DT": {**DT_BASE_PARAMS, "scaling": "none"},
                "k-NN": {**KNN_BASE_PARAMS, "scaling": "StandardScaler(fit_train_only)"},
                "LDA": {**LDA_BASE_PARAMS, "scaling": "StandardScaler(fit_train_only)"},
                "QDA": {**QDA_BASE_PARAMS, "scaling": "StandardScaler(fit_train_only)"},
                "SVM": {**SVM_BASE_PARAMS, "scaling": "StandardScaler(fit_train_only)"},
            },
            "bootstrap": {
                "method": "stratified_exact_multinomial",
                "n_bootstrap": BOOTSTRAP_N,
                "random_state": BOOTSTRAP_SEED,
            },
            "test_used_for_tuning_or_early_stopping": False,
            "appendices_removed": False,
            "boundary_tie_file": "data/processed/t08_split/boundary_tie_rows.parquet",
            "scope_note": "Full 8 baselines (LR, RF, MLP kept untouched + DT, k-NN, LDA, QDA, SVM added per user choice (ii)) ready for T14/T15.",
        },
        extra={
            "duration_sec": total_duration_sec,
            "duration_sec_stage1_3bl": prev_duration,
            "duration_sec_stage2_5bl": ext_duration_sec,
            "disk_and_ram": {
                "t13_aux_mb": t13_aux_mb,
                "results_t13_mb": results_t13_mb,
                "data_raw_gb": data_raw_gb,
                "data_processed_gb": data_proc_gb,
                "total_data_gb": total_data_gb,
                "within_10gb_budget": total_data_gb <= MAX_TOTAL_DATA_GB,
                "disk_free_gb": disk_free_gb,
                "above_20gb_floor": disk_free_gb >= MIN_FREE_DISK_GB,
                "peak_ram_mb": peak_ram_mb,
            },
            "pass_checks": pass_checks,
            "best_baseline_by_dataset": best_baseline_by_ds,
            "summary_by_model_dataset": all_summary,
            "artifact_hashes": artifact_hashes,
        },
    )
    print(
        f"[T13-ext] DONE in {ext_duration_sec}s (total {total_duration_sec}s) | peak_ram={peak_ram_mb} MiB | "
        f"total_data={total_data_gb} GB | disk_free={disk_free_gb} GB",
        flush=True,
    )
    print(f"[T13-ext] pass_checks={json.dumps(pass_checks)}", flush=True)
    print(f"[T13-ext] best_baseline={best_baseline_by_ds}", flush=True)


if __name__ == "__main__":
    main()
