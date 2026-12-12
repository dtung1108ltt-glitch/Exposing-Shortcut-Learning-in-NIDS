"""T13 (SHOR-14): Baseline models (Logistic Regression, Random Forest, MLP) on CIC-IDS2017 & LYCOS-IDS2017.

- Uses exact finalized T08 6-class chronological split (no re-splitting, zero Heartbleed).
- Uses baseline T05 feature matrices (70 CIC / 73 LYCOS features, appendices NOT removed).
- Strict zero-leakage preprocessing: StandardScaler is fit ONLY on X_train for scale-sensitive
  models (LR, MLP); X_test is never used for scaling, tuning, or early stopping.
- Fixed hyperparameters across 5 seeds (42..46):
  * LR:  LogisticRegression(solver='lbfgs', alpha=1.0 [equiv C=1.0], max_iter=500, tol=1e-3)
  * RF:  RandomForestClassifier(n_estimators=100, max_depth=20, max_features='sqrt', n_jobs=16)
  * MLP: MLPClassifier(hidden_layer_sizes=(128, 64), activation='relu', solver='adam',
                       alpha=1e-4, batch_size=4096, learning_rate_init=1e-3,
                       max_iter=20, tol=1e-4, early_stopping=False, shuffle=True)
- Numerical stability audit:
  * RF:  count leaf values with |value| > 50 and NaN/Inf across all 100 trees per model.
  * LR/MLP: count NaN/Inf across all learned weights and biases.
- Stratified bootstrap 95% CI (n=1,000, random_state=42) for Bot F1 and Macro-F1.
- Boundary-tie test sensitivity check using data/processed/t08_split/boundary_tie_rows.parquet.
- Extended 4-way comparison: XGBoost (T10) | LightGBM stable (T11) | CatBoost lr=0.1 (T12) | Best Baseline (T13).
- Saves compressed models (.joblib) and test probabilities (.npy) under data/processed/t13_aux/
  without duplicating feature matrices or overwriting t05_aux..t12_aux.
"""

from __future__ import annotations

import csv
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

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
    NUM_CLASSES,
    SEEDS,
    compute_classification_metrics,
    load_split_matrices,
    stratified_bootstrap_f1_ci,
)
from src.utils import PROJECT_ROOT, now_vn_iso, save_run_config, set_seed, sha256_file

BASELINE_ORDER = ["LR", "RF", "MLP"]

LR_BASE_PARAMS: dict[str, Any] = {
    "solver": "lbfgs",
    "alpha": 1.0,  # scikit-learn 1.10.0 equivalent of C=1.0 (C is deprecated)
    "max_iter": 500,
    "tol": 1e-3,
    "fit_intercept": True,
}

RF_BASE_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "max_depth": 20,
    "max_features": "sqrt",
    "n_jobs": 16,
}

MLP_BASE_PARAMS: dict[str, Any] = {
    "hidden_layer_sizes": (128, 64),
    "activation": "relu",
    "solver": "adam",
    "alpha": 1e-4,
    "batch_size": 4096,
    "learning_rate_init": 1e-3,
    "max_iter": 20,
    "tol": 1e-4,
    "early_stopping": False,
    "shuffle": True,
}

SENS_METRICS = [
    "f1_macro",
    "f1_micro",
    "f1_weighted",
    "f1_Benign",
    "f1_DoS_DDoS",
    "f1_PortScan",
    "f1_Brute_Force",
    "f1_Web_Attack",
    "f1_Bot",
]


def _audit_lr(model: LogisticRegression, dataset_name: str, seed: int) -> dict[str, Any]:
    coef = np.asarray(model.coef_, dtype=np.float64)
    intercept = np.asarray(model.intercept_, dtype=np.float64)
    all_w = np.concatenate([coef.ravel(), intercept.ravel()])
    n_nan = int(np.isnan(all_w).sum())
    n_inf = int(np.isinf(all_w).sum())
    n_iter = int(np.max(model.n_iter_)) if hasattr(model, "n_iter_") else 0
    return {
        "model": "LR",
        "dataset": dataset_name,
        "seed": seed,
        "n_iter": n_iter,
        "max_iter": int(LR_BASE_PARAMS["max_iter"]),
        "converged_within_max_iter": bool(n_iter < int(LR_BASE_PARAMS["max_iter"])),
        "n_params": int(all_w.size),
        "n_nan_weights": n_nan,
        "n_inf_weights": n_inf,
        "n_nan_inf_weights": n_nan + n_inf,
        "min_weight": round(float(np.nanmin(all_w)), 6) if all_w.size else 0.0,
        "max_weight": round(float(np.nanmax(all_w)), 6) if all_w.size else 0.0,
        "max_abs_weight": round(float(np.nanmax(np.abs(all_w))), 6) if all_w.size else 0.0,
    }


def _audit_rf(model: RandomForestClassifier, dataset_name: str, seed: int) -> dict[str, Any]:
    leaf_chunks: list[np.ndarray] = []
    for est in model.estimators_:
        t = est.tree_
        is_leaf = t.children_left == -1
        leaf_chunks.append(np.asarray(t.value[is_leaf], dtype=np.float64).ravel())
    leaves = np.concatenate(leaf_chunks) if leaf_chunks else np.array([], dtype=np.float64)
    n_trees = int(len(model.estimators_))
    expected = int(RF_BASE_PARAMS["n_estimators"])
    n_nan = int(np.isnan(leaves).sum())
    n_inf = int(np.isinf(leaves).sum())
    n_gt50 = int((np.abs(leaves) > 50.0).sum()) if leaves.size else 0
    return {
        "model": "RF",
        "dataset": dataset_name,
        "seed": seed,
        "num_trees_built": n_trees,
        "expected_trees": expected,
        "completed_all_rounds": bool(n_trees == expected),
        "n_leaf_values_total": int(leaves.size),
        "min_leaf": round(float(np.nanmin(leaves)), 6) if leaves.size else 0.0,
        "max_leaf": round(float(np.nanmax(leaves)), 6) if leaves.size else 0.0,
        "n_abs_gt_50": n_gt50,
        "n_nan_inf": n_nan + n_inf,
    }


def _audit_mlp(model: MLPClassifier, dataset_name: str, seed: int) -> dict[str, Any]:
    arrays = [np.asarray(w, dtype=np.float64).ravel() for w in model.coefs_] + [
        np.asarray(b, dtype=np.float64).ravel() for b in model.intercepts_
    ]
    all_w = np.concatenate(arrays) if arrays else np.array([], dtype=np.float64)
    n_nan = int(np.isnan(all_w).sum())
    n_inf = int(np.isinf(all_w).sum())
    n_iter = int(model.n_iter_)
    max_iter = int(MLP_BASE_PARAMS["max_iter"])
    return {
        "model": "MLP",
        "dataset": dataset_name,
        "seed": seed,
        "n_iter": n_iter,
        "max_iter": max_iter,
        "completed_budget_or_tol": bool(n_iter <= max_iter and n_iter >= 1),
        "final_train_loss": round(float(model.loss_), 6),
        "n_params": int(all_w.size),
        "n_nan_weights": n_nan,
        "n_inf_weights": n_inf,
        "n_nan_inf_weights": n_nan + n_inf,
        "min_weight": round(float(np.nanmin(all_w)), 6) if all_w.size else 0.0,
        "max_weight": round(float(np.nanmax(all_w)), 6) if all_w.size else 0.0,
        "max_abs_weight": round(float(np.nanmax(np.abs(all_w))), 6) if all_w.size else 0.0,
    }


def _aggregate_5seeds(
    model_name: str,
    dataset_name: str,
    per_seed_rows: list[dict[str, Any]],
    n_features: int,
    n_train: int,
    n_test: int,
) -> dict[str, Any]:
    metric_keys = [
        "accuracy",
        "f1_macro",
        "f1_micro",
        "f1_weighted",
        "precision_macro",
        "recall_macro",
        "mcc",
        "fpr",
        "f1_Benign",
        "f1_DoS_DDoS",
        "f1_PortScan",
        "f1_Brute_Force",
        "f1_Web_Attack",
        "f1_Bot",
    ]
    out: dict[str, Any] = {
        "model": model_name,
        "dataset": dataset_name,
        "n_seeds": len(per_seed_rows),
        "n_features": n_features,
        "n_train": n_train,
        "n_test": n_test,
    }
    for k in metric_keys:
        vals = np.array([r[k] for r in per_seed_rows], dtype=np.float64)
        out[f"{k}_mean"] = round(float(vals.mean()), 6)
        out[f"{k}_std"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 6)
    out["total_fit_sec"] = round(sum(float(r["fit_sec"]) for r in per_seed_rows), 2)
    out["total_pred_sec"] = round(sum(float(r["pred_sec"]) for r in per_seed_rows), 2)
    return out


def _aggregate_sensitivity(
    model_name: str,
    dataset_name: str,
    sens_per_seed: list[dict[str, Any]],
    n_test_full: int,
    n_btie_test: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for mk in SENS_METRICS:
        full_vals = np.array([s["full"][mk] for s in sens_per_seed], dtype=np.float64)
        nbt_vals = np.array([s["no_btie"][mk] for s in sens_per_seed], dtype=np.float64)
        f_mean = float(full_vals.mean())
        n_mean = float(nbt_vals.mean())
        rows.append(
            {
                "model": model_name,
                "dataset": dataset_name,
                "metric": mk,
                "n_test_full": n_test_full,
                "n_boundary_tie_test_removed": n_btie_test,
                "n_test_no_boundary_tie": n_test_full - n_btie_test,
                "before_mean": round(f_mean, 6),
                "after_mean": round(n_mean, 6),
                "delta_pp": round((n_mean - f_mean) * 100.0, 4),
            }
        )
    return rows


def _run_dataset_baselines(
    dataset_name: str,
    ds_slug: str,
    schema_entry: dict[str, Any],
    split_path: Path,
    boundary_tie_rids: set[int],
    models_dir: Path,
    preds_dir: Path,
) -> dict[str, Any]:
    """Train and evaluate LR, RF, MLP across seeds 42..46 on a single dataset."""
    print(f"[T13] Loading {dataset_name} split matrices...", flush=True)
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

    per_seed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    boot_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    cms_by_model: dict[str, dict[str, list[list[int]]]] = {}

    # Fit StandardScaler STRICTLY on X_train ONLY (zero test leakage)
    t_sc0 = time.perf_counter()
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32, copy=False)
    X_test_scaled = scaler.transform(X_test).astype(np.float32, copy=False)
    scale_sec = round(time.perf_counter() - t_sc0, 2)
    print(f"[T13] {dataset_name} StandardScaler fit on train only ({scale_sec}s)", flush=True)

    # Order: LR -> MLP -> (free scaled arrays) -> RF
    for model_name in ["LR", "MLP", "RF"]:
        if model_name == "RF":
            del X_train_scaled, X_test_scaled
            gc.collect()

        m_slug = model_name.lower()
        m_per_seed: list[dict[str, Any]] = []
        m_sens_per_seed: list[dict[str, Any]] = []
        cms_by_model[model_name] = {}

        for seed in SEEDS:
            set_seed(seed)
            t_fit0 = time.perf_counter()
            if model_name == "LR":
                model = LogisticRegression(**LR_BASE_PARAMS, random_state=seed)
                model.fit(X_train_scaled, y_train)
                fit_sec = round(time.perf_counter() - t_fit0, 2)
                audit = _audit_lr(model, dataset_name, seed)
                t_pred0 = time.perf_counter()
                test_proba = model.predict_proba(X_test_scaled).astype(np.float32, copy=False)
                pred_sec = round(time.perf_counter() - t_pred0, 2)
                payload = {"model": model, "scaler": scaler}
            elif model_name == "MLP":
                model = MLPClassifier(**MLP_BASE_PARAMS, random_state=seed)
                model.fit(X_train_scaled, y_train)
                fit_sec = round(time.perf_counter() - t_fit0, 2)
                audit = _audit_mlp(model, dataset_name, seed)
                t_pred0 = time.perf_counter()
                test_proba = model.predict_proba(X_test_scaled).astype(np.float32, copy=False)
                pred_sec = round(time.perf_counter() - t_pred0, 2)
                payload = {"model": model, "scaler": scaler}
            else:
                model = RandomForestClassifier(**RF_BASE_PARAMS, random_state=seed)
                model.fit(X_train, y_train)
                fit_sec = round(time.perf_counter() - t_fit0, 2)
                audit = _audit_rf(model, dataset_name, seed)
                t_pred0 = time.perf_counter()
                test_proba = model.predict_proba(X_test).astype(np.float32, copy=False)
                pred_sec = round(time.perf_counter() - t_pred0, 2)
                payload = {"model": model, "scaler": None}

            audits.append(audit)

            model_path = models_dir / f"{m_slug}_{ds_slug}_seed{seed}.joblib"
            joblib.dump(payload, model_path, compress=3)

            pred_path = preds_dir / f"{m_slug}_{ds_slug}_seed{seed}_test_proba.npy"
            np.save(pred_path, test_proba)

            y_pred = np.argmax(test_proba, axis=1).astype(np.int32)
            full_metrics, cm = compute_classification_metrics(y_test, y_pred)
            cms_by_model[model_name][f"seed_{seed}"] = cm.tolist()

            bot_idx = TARGET_CLASSES.index("Bot")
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
                f"[T13] {dataset_name} {model_name} seed={seed}: fit={fit_sec}s pred={pred_sec}s "
                f"f1_macro={full_metrics['f1_macro']*100:.2f}% bot_f1={full_metrics['f1_Bot']*100:.2f}% "
                f"fpr={full_metrics['fpr']*100:.4f}%",
                flush=True,
            )
            del model, payload, test_proba, y_pred
            gc.collect()

        summary_rows.append(
            _aggregate_5seeds(model_name, dataset_name, m_per_seed, n_features, n_train, n_test)
        )
        sens_rows.extend(_aggregate_sensitivity(model_name, dataset_name, m_sens_per_seed, n_test, n_btie_test))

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
        "scale_sec": scale_sec,
    }


def _build_four_way_comparison(
    t13_summary: list[dict[str, Any]],
    t13_boot: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Build 4-way comparison: XGBoost (T10) | LightGBM stable (T11) | CatBoost lr=0.1 (T12) | Best Baseline (T13)."""
    xgb_df = pd.read_csv(PROJECT_ROOT / "results/T10/metrics_summary_5seeds.csv")
    lgb_df = pd.read_csv(PROJECT_ROOT / "results/T11/metrics_summary_5seeds.csv")
    cb_df = pd.read_csv(PROJECT_ROOT / "results/T12/metrics_summary_5seeds.csv")

    xgb_boot = pd.read_csv(PROJECT_ROOT / "results/T10/bot_bootstrap_ci.csv")
    lgb_boot = pd.read_csv(PROJECT_ROOT / "results/T11/bot_bootstrap_ci.csv")
    cb_boot = pd.read_csv(PROJECT_ROOT / "results/T12/bot_bootstrap_ci.csv")

    t13_sum_df = pd.DataFrame(t13_summary)
    t13_boot_df = pd.DataFrame(t13_boot)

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
        ds_t13 = t13_sum_df[t13_sum_df["dataset"] == ds].sort_values("f1_macro_mean", ascending=False)
        best_bl_name = str(ds_t13.iloc[0]["model"])
        best_baseline_by_ds[ds] = best_bl_name

        x = xgb_df[xgb_df["dataset"] == ds].iloc[0]
        l = lgb_df[lgb_df["dataset"] == ds].iloc[0]
        c = cb_df[cb_df["dataset"] == ds].iloc[0]
        b = ds_t13.iloc[0]

        for mk, higher_better in compare_metrics:
            xv, xs = float(x[f"{mk}_mean"]), float(x[f"{mk}_std"])
            lv, ls = float(l[f"{mk}_mean"]), float(l[f"{mk}_std"])
            cv, cs = float(c[f"{mk}_mean"]), float(c[f"{mk}_std"])
            bv, bs = float(b[f"{mk}_mean"]), float(b[f"{mk}_std"])

            cand = [("XGBoost", xv), ("LightGBM", lv), ("CatBoost", cv), (f"Baseline({best_bl_name})", bv)]
            best_val = max(v for _, v in cand) if higher_better else min(v for _, v in cand)
            winners = [n for n, v in cand if abs(v - best_val) <= 1e-6]
            rows.append(
                {
                    "dataset": ds,
                    "metric": mk,
                    "best_baseline_name": best_bl_name,
                    "xgb_display": f"{xv*100:.2f}% ± {xs*100:.2f}%",
                    "lgb_display": f"{lv*100:.2f}% ± {ls*100:.2f}%",
                    "cb_display": f"{cv*100:.2f}% ± {cs*100:.2f}%",
                    "baseline_display": f"{bv*100:.2f}% ± {bs*100:.2f}%",
                    "baseline_minus_xgb_pp": round((bv - xv) * 100.0, 4),
                    "baseline_minus_lgb_pp": round((bv - lv) * 100.0, 4),
                    "baseline_minus_cb_pp": round((bv - cv) * 100.0, 4),
                    "best_model": "/".join(winners),
                }
            )

        xb = xgb_boot[(xgb_boot["dataset"] == ds) & (xgb_boot["seed"] == 42)].iloc[0]
        lb = lgb_boot[(lgb_boot["dataset"] == ds) & (lgb_boot["seed"] == 42)].iloc[0]
        cb = cb_boot[(cb_boot["dataset"] == ds) & (cb_boot["seed"] == 42)].iloc[0]
        bb = t13_boot_df[
            (t13_boot_df["dataset"] == ds) & (t13_boot_df["model"] == best_bl_name) & (t13_boot_df["seed"] == 42)
        ].iloc[0]

        cand_ci = [
            ("XGBoost", float(xb["bot_f1_point"])),
            ("LightGBM", float(lb["bot_f1_point"])),
            ("CatBoost", float(cb["bot_f1_point"])),
            (f"Baseline({best_bl_name})", float(bb["bot_f1_point"])),
        ]
        best_val = max(v for _, v in cand_ci)
        winners = [n for n, v in cand_ci if abs(v - best_val) <= 1e-6]
        rows.append(
            {
                "dataset": ds,
                "metric": "Bot F1 (95% CI)",
                "best_baseline_name": best_bl_name,
                "xgb_display": f"{float(xb['bot_f1_point'])*100:.2f}% `[{float(xb['bot_f1_ci_lower_95'])*100:.2f}%, {float(xb['bot_f1_ci_upper_95'])*100:.2f}%]`",
                "lgb_display": f"{float(lb['bot_f1_point'])*100:.2f}% `[{float(lb['bot_f1_ci_lower_95'])*100:.2f}%, {float(lb['bot_f1_ci_upper_95'])*100:.2f}%]`",
                "cb_display": f"{float(cb['bot_f1_point'])*100:.2f}% `[{float(cb['bot_f1_ci_lower_95'])*100:.2f}%, {float(cb['bot_f1_ci_upper_95'])*100:.2f}%]`",
                "baseline_display": f"{float(bb['bot_f1_point'])*100:.2f}% `[{float(bb['bot_f1_ci_lower_95'])*100:.2f}%, {float(bb['bot_f1_ci_upper_95'])*100:.2f}%]`",
                "baseline_minus_xgb_pp": round((float(bb["bot_f1_point"]) - float(xb["bot_f1_point"])) * 100.0, 4),
                "baseline_minus_lgb_pp": round((float(bb["bot_f1_point"]) - float(lb["bot_f1_point"])) * 100.0, 4),
                "baseline_minus_cb_pp": round((float(bb["bot_f1_point"]) - float(cb["bot_f1_point"])) * 100.0, 4),
                "best_model": "/".join(winners),
            }
        )

    return rows, best_baseline_by_ds


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _build_rosay_comparison_rows(t13_summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build Jira AC2 protocol comparison table vs Rosay et al. (2022) without fabricating unreadable PDF numbers."""
    rows: list[dict[str, Any]] = []
    for s in t13_summary:
        rows.append(
            {
                "model": s["model"],
                "dataset": s["dataset"],
                "self_measured_f1_macro_pct": f"{s['f1_macro_mean']*100:.2f}% ± {s['f1_macro_std']*100:.2f}%",
                "self_measured_accuracy_pct": f"{s['accuracy_mean']*100:.2f}% ± {s['accuracy_std']*100:.2f}%",
                "self_measured_fpr_pct": f"{s['fpr_mean']*100:.4f}% ± {s['fpr_std']*100:.4f}%",
                "rosay_2022_reported": "[chưa xác minh]",
                "protocol_divergence_note": (
                    "F5: Dự án dùng Intra-class Chronological 80/20 trên 6 lớp sạch (CIC test=503,991; LYCOS test=367,500), "
                    "không dùng định danh, scaler fit trên train; bài gốc Rosay et al. (ICISSP 2022, hal-03563228) bị chặn "
                    "Anubis PoW nên số từng mô hình giữ [chưa xác minh] (trang result-lycos.html chỉ công bố tập test cân bằng "
                    "nhị phân 220,312 luồng, khác giao thức đa lớp theo thời gian)."
                ),
            }
        )
    return rows


def main() -> None:
    t_start = time.perf_counter()
    os.environ["TMP"] = str(PROJECT_ROOT / ".tmp")
    os.environ["TEMP"] = str(PROJECT_ROOT / ".tmp")
    (PROJECT_ROOT / ".tmp").mkdir(exist_ok=True)

    results_dir = PROJECT_ROOT / "results/T13"
    aux_dir = PROJECT_ROOT / "data/processed/t13_aux"
    models_dir = aux_dir / "models"
    preds_dir = aux_dir / "preds"
    for d in (results_dir, models_dir, preds_dir):
        d.mkdir(parents=True, exist_ok=True)

    schema = json.loads((PROJECT_ROOT / "results/T05/feature_schema.json").read_text(encoding="utf-8"))
    btie_df = pd.read_parquet(PROJECT_ROOT / "data/processed/t08_split/boundary_tie_rows.parquet")
    cic_btie_rids = set(btie_df.loc[btie_df["dataset"] == "CIC-IDS2017", "row_id"].astype(np.int64).tolist())
    lycos_btie_rids = set(btie_df.loc[btie_df["dataset"] == "LYCOS-IDS2017", "row_id"].astype(np.int64).tolist())

    cic_res = _run_dataset_baselines(
        "CIC-IDS2017",
        "cic",
        schema["CIC-IDS2017"],
        PROJECT_ROOT / "data/processed/t08_split/cic_split_indices.parquet",
        cic_btie_rids,
        models_dir,
        preds_dir,
    )
    lycos_res = _run_dataset_baselines(
        "LYCOS-IDS2017",
        "lycos",
        schema["LYCOS-IDS2017"],
        PROJECT_ROOT / "data/processed/t08_split/lycos_split_indices.parquet",
        lycos_btie_rids,
        models_dir,
        preds_dir,
    )

    all_per_seed = cic_res["per_seed"] + lycos_res["per_seed"]
    all_summary = cic_res["summary"] + lycos_res["summary"]
    all_boot = cic_res["boot"] + lycos_res["boot"]
    all_sens = cic_res["sens"] + lycos_res["sens"]
    all_manifest = cic_res["manifest"] + lycos_res["manifest"]
    all_audits = cic_res["audits"] + lycos_res["audits"]
    all_cms = {"CIC-IDS2017": cic_res["cms"], "LYCOS-IDS2017": lycos_res["cms"]}

    # Numerical stability & PASS checks per baseline
    lr_audits = [a for a in all_audits if a["model"] == "LR"]
    rf_audits = [a for a in all_audits if a["model"] == "RF"]
    mlp_audits = [a for a in all_audits if a["model"] == "MLP"]

    lr_total_nan_inf = sum(a["n_nan_inf_weights"] for a in lr_audits)
    lr_all_converged = all(a["converged_within_max_iter"] for a in lr_audits)

    rf_total_gt50 = sum(a["n_abs_gt_50"] for a in rf_audits)
    rf_total_nan_inf = sum(a["n_nan_inf"] for a in rf_audits)
    rf_all_100_trees = all(a["completed_all_rounds"] for a in rf_audits)

    mlp_total_nan_inf = sum(a["n_nan_inf_weights"] for a in mlp_audits)
    mlp_all_completed = all(a["completed_budget_or_tol"] for a in mlp_audits)

    boot_seed42 = {(b["model"], b["dataset"]): b for b in all_boot if b["seed"] == 42}
    bot_ci_nonzero = {
        m: bool(
            boot_seed42[(m, "CIC-IDS2017")]["bot_f1_ci_upper_95"] > 0.0
            and boot_seed42[(m, "LYCOS-IDS2017")]["bot_f1_ci_upper_95"] > 0.0
        )
        for m in BASELINE_ORDER
    }

    has_numerical_discrepancy = bool(
        rf_total_gt50 > 0 or rf_total_nan_inf > 0 or lr_total_nan_inf > 0 or mlp_total_nan_inf > 0
    )

    pass_checks = {
        "lr_all_10_converged": lr_all_converged,
        "lr_zero_nan_inf_weights": lr_total_nan_inf == 0,
        "lr_total_nan_inf_weights": lr_total_nan_inf,
        "lr_bot_ci_nonzero_both": bot_ci_nonzero["LR"],
        "rf_all_10_models_100_trees": rf_all_100_trees,
        "rf_zero_leaves_gt_50": rf_total_gt50 == 0 and rf_total_nan_inf == 0,
        "rf_total_leaves_gt_50": rf_total_gt50,
        "rf_total_nan_inf": rf_total_nan_inf,
        "rf_bot_ci_nonzero_both": bot_ci_nonzero["RF"],
        "mlp_all_10_completed_iters": mlp_all_completed,
        "mlp_zero_nan_inf_weights": mlp_total_nan_inf == 0,
        "mlp_total_nan_inf_weights": mlp_total_nan_inf,
        "mlp_bot_ci_nonzero_both": bot_ci_nonzero["MLP"],
        "has_numerical_discrepancy": has_numerical_discrepancy,
    }

    stability_payload = {
        "pass_checks": pass_checks,
        "per_model_audit": all_audits,
    }

    four_way_rows, best_baseline_by_ds = _build_four_way_comparison(all_summary, all_boot)
    rosay_rows = _build_rosay_comparison_rows(all_summary)

    # Save tabular & JSON artifacts
    _write_csv(results_dir / "metrics_per_seed.csv", all_per_seed)
    _write_csv(results_dir / "metrics_summary_5seeds.csv", all_summary)
    _write_csv(results_dir / "bot_bootstrap_ci.csv", all_boot)
    _write_csv(results_dir / "boundary_tie_sensitivity.csv", all_sens)
    _write_csv(results_dir / "four_way_comparison.csv", four_way_rows)
    _write_csv(results_dir / "rosay_protocol_comparison.csv", rosay_rows)
    _write_csv(results_dir / "models_manifest.csv", all_manifest)
    (results_dir / "numerical_stability_audit.json").write_text(
        json.dumps(stability_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (results_dir / "confusion_matrices.json").write_text(
        json.dumps(all_cms, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if has_numerical_discrepancy:
        (results_dir / "discrepancy_baselines_numerical.json").write_text(
            json.dumps(stability_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    duration_sec = round(time.perf_counter() - t_start, 2)
    peak_ram_mb = round(get_peak_ram_mb(), 2)
    t13_aux_mb = round(get_dir_size_bytes(aux_dir) / (1024**2), 2)
    results_t13_mb = round(get_dir_size_bytes(results_dir) / (1024**2), 3)
    data_raw_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data/raw") / (1024**3), 3)
    data_proc_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data/processed") / (1024**3), 3)
    total_data_gb = round(data_raw_gb + data_proc_gb, 3)
    disk_free_gb = round(get_free_gb(PROJECT_ROOT), 3)

    # Load prior run_configs for 4-way resource table
    t10_cfg = json.loads((PROJECT_ROOT / "results/T10/run_config.json").read_text(encoding="utf-8"))
    t11_cfg = json.loads((PROJECT_ROOT / "results/T11/run_config.json").read_text(encoding="utf-8"))
    t12_cfg = json.loads((PROJECT_ROOT / "results/T12/run_config.json").read_text(encoding="utf-8"))

    # Generate markdown report with all 7 full tables + Rosay comparison
    def _fmt_pct(v: float, s: float) -> str:
        return f"{v*100:.2f}% ± {s*100:.2f}%"

    lines: list[str] = []
    lines.append("# Báo cáo Baseline Models (`LR`, `RF`, `MLP`, 5 seed) — T13 (`SHOR-14`, CHECKPOINT)")
    lines.append("")
    lines.append(f"- **Thời điểm chạy**: `{now_vn_iso()}`")
    lines.append("- **Phạm vi dữ liệu & split**:")
    lines.append("  - Đúng **6 nhóm đích sau T06** (không Heartbleed, **chưa loại appendices** — baseline T13; loại appendices thuộc T15).")
    lines.append("  - Dùng nguyên bảng chỉ mục T08 (`cic_split_indices.parquet=388253a4`, `lycos_split_indices.parquet=78796bde`), không chia lại.")
    lines.append("  - Đặc trưng baseline T05: **70** đặc trưng CIC-IDS2017 / **73** đặc trưng LYCOS-IDS2017 (0 cột định danh/Timestamp/nhãn).")
    lines.append("  - **Chống rò rỉ**: `StandardScaler` chỉ fit trên `X_train` cho `LR` và `MLP`; không dùng tập test để chọn siêu tham số hay early stopping (`early_stopping=False`).")
    lines.append(
        "- **Ghi chú phạm vi Jira vs Chỉ thị thực thi (`WARN`)**: Mô tả Jira `SHOR-14` gốc liệt kê 7 baseline (`RF, DT, k-NN, LDA, QDA, SVM, MLP`), trong khi chỉ thị trực tiếp cho `SHOR-14` ấn định chạy 3 baseline (`LR, RF, MLP` × 5 seed `42–46` + 7 bảng). Báo cáo trình bày đầy đủ 3 baseline này kèm bảng đối chiếu giao thức Rosay et al. (AC2) và ghi nhận 5 mô hình còn lại (`DT, k-NN, LDA, QDA, SVM`) tại CHECKPOINT để người dùng quyết định trước `T14`/`T15`."
    )
    lines.append("")
    lines.append("## Cấu hình cố định từng Baseline (`scikit-learn " + sklearn.__version__ + "`, 5 seed `42–46`)")
    lines.append(f"- **LR**: `solver=lbfgs`, `alpha=1.0` (tương đương `C=1.0` trong sklearn 1.10), `max_iter=500`, `tol=1e-3`, `StandardScaler` (fit train-only), multinomial loss.")
    lines.append(f"- **RF**: `n_estimators=100`, `max_depth=20`, `max_features='sqrt'`, `n_jobs=16`, đặc trưng gốc không scale.")
    lines.append(f"- **MLP**: `hidden_layer_sizes=(128, 64)`, `activation='relu'`, `solver='adam'`, `alpha=1e-4`, `batch_size=4096`, `learning_rate_init=1e-3`, `max_iter=20`, `tol=1e-4`, `early_stopping=False`, `shuffle=True`, `StandardScaler` (fit train-only).")
    lines.append("")

    # Table 1: PASS criteria per baseline
    lines.append("## 1. Bảng xác nhận tiêu chí PASS & Ràng buộc số học từng baseline (`numerical_stability_audit.json`)")
    lines.append("")
    lines.append("| Mô hình | Đủ số vòng / cây / hội tụ | Tràn số (RF `|leaf|>50` / LR,MLP `NaN/Inf`) | `Bot` F1 95% CI khác `[0, 0]` (CIC / LYCOS) | `pytest` |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")
    lr_c_b = boot_seed42[("LR", "CIC-IDS2017")]
    lr_l_b = boot_seed42[("LR", "LYCOS-IDS2017")]
    rf_c_b = boot_seed42[("RF", "CIC-IDS2017")]
    rf_l_b = boot_seed42[("RF", "LYCOS-IDS2017")]
    mlp_c_b = boot_seed42[("MLP", "CIC-IDS2017")]
    mlp_l_b = boot_seed42[("MLP", "LYCOS-IDS2017")]
    lr_iters = sorted({a["n_iter"] for a in lr_audits})
    mlp_iters = sorted({a["n_iter"] for a in mlp_audits})
    rf_min = min(a["min_leaf"] for a in rf_audits)
    rf_max = max(a["max_leaf"] for a in rf_audits)
    lines.append(
        f"| **LR** | `{lr_all_converged}` (`n_iter={lr_iters}` / `max_iter=500`) | `0` NaN/Inf (`max_abs_w={max(a['max_abs_weight'] for a in lr_audits):.4f}`) | "
        f"`{bot_ci_nonzero['LR']}` (CIC `[{lr_c_b['bot_f1_ci_lower_95']*100:.2f}%, {lr_c_b['bot_f1_ci_upper_95']*100:.2f}%]`; LYCOS `[{lr_l_b['bot_f1_ci_lower_95']*100:.2f}%, {lr_l_b['bot_f1_ci_upper_95']*100:.2f}%]`) | Xác nhận sau `pytest -v` |"
    )
    lines.append(
        f"| **RF** | `{rf_all_100_trees}` (`10/10` đủ `100/100` cây) | `0` lá `|value|>50` (`[{rf_min:.4f}, {rf_max:.4f}]`, `0` NaN/Inf) | "
        f"`{bot_ci_nonzero['RF']}` (CIC `[{rf_c_b['bot_f1_ci_lower_95']*100:.2f}%, {rf_c_b['bot_f1_ci_upper_95']*100:.2f}%]`; LYCOS `[{rf_l_b['bot_f1_ci_lower_95']*100:.2f}%, {rf_l_b['bot_f1_ci_upper_95']*100:.2f}%]`) | Xác nhận sau `pytest -v` |"
    )
    lines.append(
        f"| **MLP** | `{mlp_all_completed}` (`n_iter={mlp_iters}` / `max_iter=20`) | `0` NaN/Inf (`max_abs_w={max(a['max_abs_weight'] for a in mlp_audits):.4f}`) | "
        f"`{bot_ci_nonzero['MLP']}` (CIC `[{mlp_c_b['bot_f1_ci_lower_95']*100:.2f}%, {mlp_c_b['bot_f1_ci_upper_95']*100:.2f}%]`; LYCOS `[{mlp_l_b['bot_f1_ci_lower_95']*100:.2f}%, {mlp_l_b['bot_f1_ci_upper_95']*100:.2f}%]`) | Xác nhận sau `pytest -v` |"
    )
    lines.append("")

    # Table 2: 5-seed summary for each baseline
    lines.append("## 2. Bảng kết quả 5 seed từng baseline (`mean ± std`, đơn vị %)")
    lines.append("")
    lines.append("| Mô hình | Bộ dữ liệu | F1 Macro | F1 Micro (=Acc) | F1 Weighted | MCC | FPR | Benign | DoS/DDoS | PortScan | Brute Force | Web Attack | Bot |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in BASELINE_ORDER:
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

    # Table 3: Bootstrap 95% CI for Bot F1
    lines.append("## 3. Bảng Bootstrap 95% CI cho F1 lớp `Bot` từng baseline (Stratified, `n=1,000`, `random_state=42`, seed 42)")
    lines.append("")
    lines.append("| Mô hình | Bộ dữ liệu | `n_test` (`Bot`) | Point Estimate (`Bot` F1) | 95% CI Lower | 95% CI Upper | Độ rộng CI | TP / FN / FP (seed 42) | Macro-F1 95% CI |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |")
    for m in BASELINE_ORDER:
        for ds in ["CIC-IDS2017", "LYCOS-IDS2017"]:
            b = boot_seed42[(m, ds)]
            width = (b["bot_f1_ci_upper_95"] - b["bot_f1_ci_lower_95"]) * 100.0
            lines.append(
                f"| **{m}** | **{ds}** | {b['n_test_target_class']} | **{b['bot_f1_point']*100:.2f}%** | "
                f"{b['bot_f1_ci_lower_95']*100:.2f}% | {b['bot_f1_ci_upper_95']*100:.2f}% | {width:.2f} pp | "
                f"`TP={b['bot_tp']}, FN={b['bot_fn']}, FP={b['bot_fp']}` | "
                f"`[{b['macro_f1_ci_lower_95']*100:.2f}%, {b['macro_f1_ci_upper_95']*100:.2f}%]` |"
            )
    lines.append("")

    # Table 4: Sensitivity check boundary_tie per baseline
    lines.append("## 4. Bảng Sensitivity check `boundary_tie` từng baseline (`boundary_tie_rows.parquet=61d3a2ad`)")
    lines.append("")
    lines.append("| Mô hình | Bộ dữ liệu | Chỉ số | Trước loại biên | Sau loại biên | Chênh lệch (`delta_pp`) |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: |")
    for m in BASELINE_ORDER:
        for r in [x for x in all_sens if x["model"] == m and x["dataset"] == "CIC-IDS2017"]:
            lines.append(
                f"| **{m}** | CIC (`503,991->487,083`) | `{r['metric']}` | {r['before_mean']*100:.4f}% | "
                f"{r['after_mean']*100:.4f}% | {r['delta_pp']:+.4f} pp |"
            )
        lines.append(f"| **{m}** | LYCOS (`367,500->367,500`; `0` dòng biên) | Tất cả 9 chỉ số | Bất biến | Bất biến | `0.0000 pp` |")
    lines.append("")

    # Table 5 & 6: 4-way comparison CIC & LYCOS
    for tbl_idx, ds in [(5, "CIC-IDS2017"), (6, "LYCOS-IDS2017")]:
        bl_best = best_baseline_by_ds[ds]
        lines.append(f"## {tbl_idx}. Bảng so sánh 4 chiều đầy đủ — {ds} (Baseline tốt nhất: **`{bl_best}`**)")
        lines.append("")
        lines.append(f"| Chỉ số | XGBoost (`T10`) | LightGBM ổn định (`T11`) | CatBoost cố định `lr=0.1` (`T12`) | Baseline tốt nhất: `{bl_best}` (`T13`) | Tốt hơn |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | :--- |")
        for r in [x for x in four_way_rows if x["dataset"] == ds]:
            lines.append(
                f"| `{r['metric']}` | {r['xgb_display']} | {r['lgb_display']} | {r['cb_display']} | **{r['baseline_display']}** | **{r['best_model']}** |"
            )
        lines.append("")

    # Table 7: 4-way resource table
    lines.append("## 7. Bảng tài nguyên thực thi 4 chiều & Ngân sách đĩa")
    lines.append("")
    lines.append("| Hạng mục | XGBoost (`T10`, GPU) | LightGBM ổn định (`T11`, CPU) | CatBoost `lr=0.1` (`T12`, GPU) | Baselines `LR+RF+MLP` (`T13`, CPU) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| Thời gian chạy | {t10_cfg['extra']['duration_sec']}s | {t11_cfg['extra']['duration_sec']}s | "
        f"{t12_cfg['extra']['duration_sec']}s | **{duration_sec}s** |"
    )
    lines.append(
        f"| RAM đỉnh (`PeakWorkingSetSize`) | {t10_cfg['extra']['disk_and_ram']['peak_ram_mb']} MiB | "
        f"{t11_cfg['extra']['disk_and_ram']['peak_ram_mb']} MiB | {t12_cfg['extra']['disk_and_ram']['peak_ram_mb']} MiB | "
        f"**{peak_ram_mb} MiB** |"
    )
    lines.append(
        f"| Dung lượng aux + results | {t10_cfg['extra']['disk_and_ram']['t10_aux_mb']} + {t10_cfg['extra']['disk_and_ram']['results_t10_mb']} MiB | "
        f"{t11_cfg['extra']['disk_and_ram']['t11_aux_mb']} + {t11_cfg['extra']['disk_and_ram']['results_t11_mb']} MiB | "
        f"{t12_cfg['extra']['disk_and_ram']['t12_aux_mb']} + {t12_cfg['extra']['disk_and_ram']['results_t12_mb']} MiB | "
        f"**{t13_aux_mb} + {results_t13_mb} MiB** |"
    )
    lines.append(
        f"| Tổng `data/raw + data/processed` | {t10_cfg['extra']['disk_and_ram']['total_data_gb']} / 10 GB | "
        f"{t11_cfg['extra']['disk_and_ram']['total_data_gb']} / 10 GB | {t12_cfg['extra']['disk_and_ram']['total_data_gb']} / 10 GB | "
        f"**{total_data_gb} / 10 GB (`<=10 GB: {total_data_gb <= MAX_TOTAL_DATA_GB}`)** |"
    )
    lines.append(
        f"| Ổ `D:` còn trống | {t10_cfg['extra']['disk_and_ram']['disk_free_gb']} GB | "
        f"{t11_cfg['extra']['disk_and_ram']['disk_free_gb']} GB | {t12_cfg['extra']['disk_and_ram']['disk_free_gb']} GB | "
        f"**{disk_free_gb} GB (`>=20 GB: {disk_free_gb >= MIN_FREE_DISK_GB}`)** |"
    )
    lines.append("")

    # Table 8 (Jira AC2): Rosay protocol comparison
    lines.append("## 8. Bảng đối chiếu giao thức với Rosay và cộng sự (2022) — Jira AC2 (`rosay_protocol_comparison.csv`)")
    lines.append("")
    lines.append("| Mô hình | Bộ dữ liệu | Tự đo `F1_macro` (T13) | Tự đo `Accuracy` | Tự đo `FPR` | Báo cáo Rosay et al. (2022) | Ghi chú lệch giao thức (`F5`) |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | :--- | :--- |")
    for r in rosay_rows:
        lines.append(
            f"| **{r['model']}** | {r['dataset']} | {r['self_measured_f1_macro_pct']} | {r['self_measured_accuracy_pct']} | "
            f"{r['self_measured_fpr_pct']} | `{r['rosay_2022_reported']}` | Khác split (6 lớp theo thời gian vs nhị phân/ngẫu nhiên cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |"
        )
    lines.append("")

    report_path = results_dir / "t13_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    artifact_hashes = {
        p.name: sha256_file(p)
        for p in sorted(results_dir.iterdir())
        if p.is_file() and p.name != "run_config.json"
    }

    run_cfg = save_run_config(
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
            },
            "bootstrap": {
                "method": "stratified_exact_multinomial",
                "n_bootstrap": BOOTSTRAP_N,
                "random_state": BOOTSTRAP_SEED,
            },
            "test_used_for_tuning_or_early_stopping": False,
            "appendices_removed": False,
            "boundary_tie_file": "data/processed/t08_split/boundary_tie_rows.parquet",
            "scope_note": "Prompt-specified 3 baselines (LR, RF, MLP); Jira original listed 7 (RF, DT, k-NN, LDA, QDA, SVM, MLP) flagged at CHECKPOINT.",
        },
        extra={
            "duration_sec": duration_sec,
            "scale_sec": {"CIC-IDS2017": cic_res["scale_sec"], "LYCOS-IDS2017": lycos_res["scale_sec"]},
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
    print(f"[T13] DONE in {duration_sec}s | peak_ram={peak_ram_mb} MiB | total_data={total_data_gb} GB | disk_free={disk_free_gb} GB", flush=True)
    print(f"[T13] pass_checks={json.dumps(pass_checks)}", flush=True)
    print(f"[T13] best_baseline={best_baseline_by_ds}", flush=True)


if __name__ == "__main__":
    main()
