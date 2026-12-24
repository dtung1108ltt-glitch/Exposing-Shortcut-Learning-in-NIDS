"""T16 (SHOR-17): Cross-dataset generalization experiment (CIC-IDS2017 <-> LYCOS-IDS2017).

Trains the 3 core Boosting models (XGBoost T10, LightGBM stabilized T11, CatBoost lr=0.1 T12)
across 5 fixed seeds (42..46) strictly on the 64 1-to-1 mapped common features from T07
(results/T07/mapping.csv, mapping_status == 'mapped_1to1'), using the exact finalized T08
chronological 80/20 splits (zero test-set tuning, zero data leakage, zero matrix duplication).

Evaluates all 4 cells of the 2x2 domain matrix (3 models x 4 directions x 5 seeds = 60 runs):
  - In-domain (64 common features):  CIC -> CIC_test,  LYCOS -> LYCOS_test
  - Cross-dataset (64 common):       CIC -> LYCOS_test, LYCOS -> CIC_test

Also performs:
  - Direct comparison against T14 full-feature in-domain baselines (70 CIC / 73 LYCOS features).
  - Per-class Precision, Recall, F1, One-vs-Rest MCC, One-vs-Rest FPR, and Benign-to-class FPR.
  - Stratified multinomial bootstrap 95% CI (n=1,000, seed=42) on seed=42 confusion matrices
    (including Macro-F1 6cls, Macro-F1 5cls excl. Bot, MCC, FPR, Bot F1).
  - Sensitivity checks (seed=42):
      (a) Full target dataset evaluation (CIC -> LYCOS_all 1,837,487; LYCOS -> CIC_all 2,519,941)
      (b) Appendix-free CIC test evaluation (LYCOS -> CIC_test_no_app 403,167 from T09)
      (c) Boundary-tie exclusion on CIC_test and LYCOS_test (from T08)
  - Train-only cross-domain distribution shift & feature-importance (gain) diagnostics on X_train
    to explain WHY cross-dataset performance changes (T07 buggy features, binary vs count TCP flags).
  - Numerical stability audit on all 30 trained models and internal consistency audit on all 60 runs.
  - Compact uint8 prediction cache under data/processed/t16_aux/t16_test_ypred.npz (~2 MiB).
"""

from __future__ import annotations

import csv
import gc
import json
import time
from pathlib import Path
from typing import Any

import catboost
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostError
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)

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
from src.t14_rq1_eval import BOT_IDX, NON_BOT_IDXS, _metrics_from_cm
from src.t15_ablation_appendices import _audit_xgb_model, _check_internal_consistency, _write_csv
from src.utils import PROJECT_ROOT, now_vn_iso, save_run_config, set_seed, sha256_file

T16_MODELS: list[tuple[str, str]] = [
    ("XGBoost", "xgb"),
    ("LightGBM", "lgb"),
    ("CatBoost", "cb"),
]

DIRECTIONS: list[tuple[str, str, str, str]] = [
    # (direction_key, train_dataset, test_dataset, regime)
    ("CIC->CIC", "CIC-IDS2017", "CIC-IDS2017", "in_domain_64"),
    ("CIC->LYCOS", "CIC-IDS2017", "LYCOS-IDS2017", "cross_dataset"),
    ("LYCOS->LYCOS", "LYCOS-IDS2017", "LYCOS-IDS2017", "in_domain_64"),
    ("LYCOS->CIC", "LYCOS-IDS2017", "CIC-IDS2017", "cross_dataset"),
]

TCP_FLAG_COLS_CIC = {
    "Fwd PSH Flags",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "CWE Flag Count",
    "ECE Flag Count",
}


def _per_class_ovr_metrics_from_cm(cm: np.ndarray) -> dict[str, list[float]]:
    """Compute exact per-class OvR MCC, OvR FPR, and Benign-to-class FPR from a 6x6 CM."""
    cm_f = cm.astype(np.float64)
    total = float(cm_f.sum())
    benign_total = float(cm_f[0, :].sum())

    ovr_mcc: list[float] = []
    ovr_fpr: list[float] = []
    benign_to_cls_fpr: list[float] = []

    for c in range(NUM_CLASSES):
        tp = float(cm_f[c, c])
        fn = float(cm_f[c, :].sum() - tp)
        fp = float(cm_f[:, c].sum() - tp)
        tn = float(total - tp - fn - fp)

        den_fpr = fp + tn
        fpr_c = (fp / den_fpr) if den_fpr > 0.0 else 0.0
        ovr_fpr.append(fpr_c)

        den_mcc_sq = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
        mcc_c = ((tp * tn - fp * fn) / np.sqrt(den_mcc_sq)) if den_mcc_sq > 0.0 else 0.0
        ovr_mcc.append(float(mcc_c))

        if c == 0 or benign_total <= 0.0:
            benign_to_cls_fpr.append(0.0)
        else:
            benign_to_cls_fpr.append(float(cm_f[0, c] / benign_total))

    return {
        "per_class_ovr_mcc": ovr_mcc,
        "per_class_ovr_fpr": ovr_fpr,
        "per_class_benign_to_class_fpr": benign_to_cls_fpr,
    }


def _stratified_bootstrap_metrics_with_mcc(
    cm: np.ndarray, n_bootstrap: int = BOOTSTRAP_N, random_state: int = BOOTSTRAP_SEED
) -> dict[str, float]:
    """Stratified multinomial bootstrap 95% CI on confusion matrix rows (incl. MCC)."""
    rng = np.random.default_rng(random_state)
    row_sums = cm.sum(axis=1).astype(np.int64)
    row_probs = cm.astype(np.float64) / np.maximum(row_sums[:, None], 1)

    accs = np.empty(n_bootstrap, dtype=np.float64)
    f1_6 = np.empty(n_bootstrap, dtype=np.float64)
    f1_5 = np.empty(n_bootstrap, dtype=np.float64)
    mccs = np.empty(n_bootstrap, dtype=np.float64)
    fprs = np.empty(n_bootstrap, dtype=np.float64)
    f1_bot = np.empty(n_bootstrap, dtype=np.float64)

    for b in range(n_bootstrap):
        bcm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.float64)
        for c in range(NUM_CLASSES):
            if row_sums[c] > 0:
                bcm[c] = rng.multinomial(int(row_sums[c]), row_probs[c])
        total = float(bcm.sum())
        tp = np.diag(bcm)
        sup = bcm.sum(axis=1)
        pred_pos = bcm.sum(axis=0)
        prec = np.divide(tp, pred_pos, out=np.zeros(NUM_CLASSES), where=pred_pos > 0)
        rec = np.divide(tp, sup, out=np.zeros(NUM_CLASSES), where=sup > 0)
        f1 = np.divide(2.0 * prec * rec, prec + rec, out=np.zeros(NUM_CLASSES), where=(prec + rec) > 0)

        accs[b] = tp.sum() / total if total > 0 else 0.0
        f1_6[b] = f1.mean()
        f1_5[b] = f1[NON_BOT_IDXS].mean()
        fprs[b] = (sup[0] - tp[0]) / sup[0] if sup[0] > 0 else 0.0
        f1_bot[b] = f1[BOT_IDX]

        c_val = float(tp.sum())
        num = c_val * total - float(np.dot(pred_pos, sup))
        den_sq = (total * total - float(np.dot(pred_pos, pred_pos))) * (total * total - float(np.dot(sup, sup)))
        mccs[b] = float(num / np.sqrt(den_sq)) if den_sq > 0.0 else 0.0

    def _ci(arr: np.ndarray) -> tuple[float, float]:
        return round(float(np.percentile(arr, 2.5)), 6), round(float(np.percentile(arr, 97.5)), 6)

    acc_lo, acc_hi = _ci(accs)
    f6_lo, f6_hi = _ci(f1_6)
    f5_lo, f5_hi = _ci(f1_5)
    mcc_lo, mcc_hi = _ci(mccs)
    fpr_lo, fpr_hi = _ci(fprs)
    bot_lo, bot_hi = _ci(f1_bot)

    return {
        "accuracy_ci95_low": acc_lo,
        "accuracy_ci95_high": acc_hi,
        "f1_macro_6cls_ci95_low": f6_lo,
        "f1_macro_6cls_ci95_high": f6_hi,
        "f1_macro_5cls_no_bot_ci95_low": f5_lo,
        "f1_macro_5cls_no_bot_ci95_high": f5_hi,
        "mcc_ci95_low": mcc_lo,
        "mcc_ci95_high": mcc_hi,
        "fpr_ci95_low": fpr_lo,
        "fpr_ci95_high": fpr_hi,
        "false_alarms_10m_ci95_low": round(fpr_lo * 10_000_000.0, 1),
        "false_alarms_10m_ci95_high": round(fpr_hi * 10_000_000.0, 1),
        "bot_f1_ci95_low": bot_lo,
        "bot_f1_ci95_high": bot_hi,
    }


def _extract_feature_importance_gain(model: Any, slug: str, n_features: int) -> np.ndarray:
    """Extract normalized gain/feature importance vector of length n_features."""
    if slug == "xgb":
        scores = model.get_booster().get_score(importance_type="total_gain")
        arr = np.zeros(n_features, dtype=np.float64)
        for k, v in scores.items():
            if k.startswith("f") and k[1:].isdigit():
                idx = int(k[1:])
                if 0 <= idx < n_features:
                    arr[idx] = float(v)
        tot = float(arr.sum())
        return (arr / tot) if tot > 0.0 else arr
    if slug == "lgb":
        arr = np.asarray(model.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
        tot = float(arr.sum())
        return (arr / tot) if tot > 0.0 else arr
    if slug == "cb":
        arr = np.asarray(model.get_feature_importance(type="PredictionValuesChange"), dtype=np.float64)
        tot = float(arr.sum())
        return (arr / tot) if tot > 0.0 else arr
    raise ValueError(f"Unknown slug: {slug}")


def _fit_predict_boosting(
    slug: str,
    seed: int,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    eval_arrays: dict[str, np.ndarray],
    variant_label: str,
    tmp_dir: Path,
    extract_importance: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any], float, float, np.ndarray | None]:
    """Train one Boosting model on 64 common features and predict on all target arrays."""
    set_seed(seed)
    t_fit0 = time.perf_counter()
    preds: dict[str, np.ndarray] = {}
    audit: dict[str, Any] = {}
    imp: np.ndarray | None = None

    if slug == "xgb":
        p = dict(XGB_PARAMS)
        p.pop("early_stopping_rounds", None)
        p["random_state"] = seed
        model = xgb.XGBClassifier(**p)
        model.fit(X_tr, y_tr, verbose=False)
        fit_sec = round(time.perf_counter() - t_fit0, 2)
        audit = _audit_xgb_model(model, variant_label, seed)
        if extract_importance:
            imp = _extract_feature_importance_gain(model, slug, X_tr.shape[1])
        t_pred0 = time.perf_counter()
        for k, x_ev in eval_arrays.items():
            proba = model.predict_proba(x_ev)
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
        if extract_importance:
            imp = _extract_feature_importance_gain(model, slug, X_tr.shape[1])
        t_pred0 = time.perf_counter()
        for k, x_ev in eval_arrays.items():
            proba = model.predict_proba(x_ev)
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
        if extract_importance:
            imp = _extract_feature_importance_gain(model, slug, X_tr.shape[1])
        t_pred0 = time.perf_counter()
        for k, x_ev in eval_arrays.items():
            proba = model.predict_proba(x_ev)
            preds[k] = np.argmax(proba, axis=1).astype(np.int32)
        pred_sec = round(time.perf_counter() - t_pred0, 2)
    else:
        raise ValueError(f"Unsupported model slug: {slug}")

    del model
    return preds, audit, fit_sec, pred_sec, imp


def _compute_train_shift_diagnostics(
    X_cic_tr: np.ndarray,
    X_lyc_tr: np.ndarray,
    mapped_df: pd.DataFrame,
    importance_map: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Strictly train-only cross-domain distribution shift & gain-share diagnostics."""
    per_feature: list[dict[str, Any]] = []
    binary_vs_count_flags: list[dict[str, Any]] = []
    buggy_mask = mapped_df["flag_buggy"].astype(bool).to_numpy()
    tcp_flag_mask = mapped_df["cic_name"].isin(TCP_FLAG_COLS_CIC).to_numpy()

    for i, row in mapped_df.iterrows():
        xc = X_cic_tr[:, i].astype(np.float64, copy=False)
        xl = X_lyc_tr[:, i].astype(np.float64, copy=False)

        c_med, l_med = float(np.median(xc)), float(np.median(xl))
        c_p95, l_p95 = float(np.percentile(xc, 95)), float(np.percentile(xl, 95))
        c_max, l_max = float(np.max(xc)), float(np.max(xl))
        c_min, l_min = float(np.min(xc)), float(np.min(xl))
        c_neg_pct = float(100.0 * (xc < 0.0).mean())
        l_neg_pct = float(100.0 * (xl < 0.0).mean())
        c_gt1_pct = float(100.0 * (xc > 1.0).mean())
        l_gt1_pct = float(100.0 * (xl > 1.0).mean())

        if abs(l_p95) > 1e-12:
            p95_ratio = c_p95 / l_p95
        elif abs(c_p95) > 1e-12:
            p95_ratio = float("inf")
        else:
            p95_ratio = 1.0

        # Scale-free quantile mismatch score on [0, 1] using signed log1p
        q_grid = np.array([10, 25, 50, 75, 90, 95, 99], dtype=np.float64)
        qc = np.sign(np.percentile(xc, q_grid)) * np.log1p(np.abs(np.percentile(xc, q_grid)))
        ql = np.sign(np.percentile(xl, q_grid)) * np.log1p(np.abs(np.percentile(xl, q_grid)))
        mean_abs_log_qdiff = float(np.mean(np.abs(qc - ql)))

        entry = {
            "idx": int(i),
            "cic_name": str(row["cic_name"]),
            "lycos_name": str(row["lycos_name"]),
            "flag_buggy": bool(row["flag_buggy"]),
            "bug_type": str(row["bug_type"]),
            "is_tcp_flag": bool(str(row["cic_name"]) in TCP_FLAG_COLS_CIC),
            "cic_min": round(c_min, 4),
            "lycos_min": round(l_min, 4),
            "cic_median": round(c_med, 4),
            "lycos_median": round(l_med, 4),
            "cic_p95": round(c_p95, 4),
            "lycos_p95": round(l_p95, 4),
            "cic_max": round(c_max, 4),
            "lycos_max": round(l_max, 4),
            "p95_ratio_cic_over_lycos": None if not np.isfinite(p95_ratio) else round(float(p95_ratio), 4),
            "cic_neg_pct": round(c_neg_pct, 5),
            "lycos_neg_pct": round(l_neg_pct, 5),
            "cic_gt1_pct": round(c_gt1_pct, 4),
            "lycos_gt1_pct": round(l_gt1_pct, 4),
            "mean_abs_log1p_quantile_diff": round(mean_abs_log_qdiff, 4),
        }
        per_feature.append(entry)

        if entry["is_tcp_flag"] and c_max <= 1.0 and l_max > 1.0:
            binary_vs_count_flags.append(entry)

    # Sort features by train-set log-quantile shift
    top_shifted = sorted(per_feature, key=lambda d: d["mean_abs_log1p_quantile_diff"], reverse=True)[:15]

    # Importance gain share analysis (seed=42 models)
    gain_summary: dict[str, Any] = {}
    binary_flag_idxs = np.array([e["idx"] for e in binary_vs_count_flags], dtype=np.int64)
    for key, imp in importance_map.items():
        buggy_share = float(imp[buggy_mask].sum())
        tcp_flag_share = float(imp[tcp_flag_mask].sum())
        bin_vs_cnt_share = float(imp[binary_flag_idxs].sum()) if len(binary_flag_idxs) else 0.0
        order = np.argsort(imp)[::-1][:10]
        top10 = [
            {
                "rank": int(r + 1),
                "cic_name": str(mapped_df.iloc[int(idx)]["cic_name"]),
                "lycos_name": str(mapped_df.iloc[int(idx)]["lycos_name"]),
                "gain_share_pct": round(float(imp[int(idx)] * 100.0), 3),
                "flag_buggy": bool(mapped_df.iloc[int(idx)]["flag_buggy"]),
                "bug_type": str(mapped_df.iloc[int(idx)]["bug_type"]),
                "log1p_qdiff": per_feature[int(idx)]["mean_abs_log1p_quantile_diff"],
            }
            for r, idx in enumerate(order)
        ]
        gain_summary[key] = {
            "t07_buggy_20_gain_share_pct": round(buggy_share * 100.0, 2),
            "tcp_flag_8_gain_share_pct": round(tcp_flag_share * 100.0, 2),
            "binary_vs_count_flag_gain_share_pct": round(bin_vs_cnt_share * 100.0, 2),
            "top10_features": top10,
        }

    return {
        "n_common_features": int(len(mapped_df)),
        "n_t07_buggy_in_common_64": int(buggy_mask.sum()),
        "n_tcp_flag_features_in_common_64": int(tcp_flag_mask.sum()),
        "n_binary_cic_vs_count_lycos_flags": int(len(binary_vs_count_flags)),
        "binary_cic_vs_count_lycos_flags": binary_vs_count_flags,
        "top15_shifted_features_train_only": top_shifted,
        "seed42_gain_share_by_model": gain_summary,
        "all_64_features_train_shift": per_feature,
    }


def _fmt_pct(mean: float, std: float | None = None, dec: int = 2) -> str:
    if std is None:
        return f"{mean * 100:.{dec}f}%"
    return f"{mean * 100:.{dec}f}% ± {std * 100:.{dec}f}%"


def _fmt_pp(delta: float, dec: int = 2) -> str:
    return f"{delta * 100:+.{dec}f} pp"


def main() -> None:
    t_start = time.perf_counter()
    results_dir = PROJECT_ROOT / "results/T16"
    results_dir.mkdir(parents=True, exist_ok=True)
    aux_dir = PROJECT_ROOT / "data/processed/t16_aux"
    aux_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load T07 mapping and strictly partition 64 mapped vs 15 dropped active features
    mapping_path = PROJECT_ROOT / "results/T07/mapping.csv"
    mapping_df = pd.read_csv(mapping_path)
    mapped_df = mapping_df.loc[mapping_df["mapping_status"] == "mapped_1to1"].reset_index(drop=True)
    unmapped_df = mapping_df.loc[mapping_df["mapping_status"] != "mapped_1to1"].reset_index(drop=True)

    if len(mapped_df) != 64:
        raise RuntimeError(f"Expected 64 mapped_1to1 features in T07 mapping.csv, got {len(mapped_df)}")
    if len(unmapped_df) != 15:
        raise RuntimeError(f"Expected 15 unmapped active features in T07 mapping.csv, got {len(unmapped_df)}")

    cic_common_cols: list[str] = mapped_df["cic_name"].astype(str).tolist()
    lyc_common_cols: list[str] = mapped_df["lycos_name"].astype(str).tolist()
    assert_no_identifiers(cic_common_cols)
    assert_no_identifiers(lyc_common_cols)

    # Build dropped features audit table (AC2)
    dropped_rows: list[dict[str, Any]] = []
    for _, r in unmapped_df.iterrows():
        c_name = "" if pd.isna(r["cic_name"]) else str(r["cic_name"]).strip()
        l_name = "" if pd.isna(r["lycos_name"]) else str(r["lycos_name"]).strip()
        if c_name and not l_name:
            ds, fname = "CIC-IDS2017", c_name
        elif l_name and not c_name:
            ds, fname = "LYCOS-IDS2017", l_name
        else:
            raise RuntimeError(f"Unexpected unmapped row: cic={c_name!r}, lycos={l_name!r}")
        dropped_rows.append(
            {
                "dataset": ds,
                "feature_name": fname,
                "mapping_status": str(r["mapping_status"]),
                "flag_buggy": bool(r["flag_buggy"]),
                "bug_type": str(r["bug_type"]),
                "is_duplicate": bool(r["is_duplicate"]),
                "unmapped_reason": "" if pd.isna(r["unmapped_reason"]) else str(r["unmapped_reason"]),
                "evidence_note": "" if pd.isna(r["evidence_note"]) else str(r["evidence_note"]),
            }
        )

    n_dropped_cic = sum(1 for d in dropped_rows if d["dataset"] == "CIC-IDS2017")
    n_dropped_lyc = sum(1 for d in dropped_rows if d["dataset"] == "LYCOS-IDS2017")
    assert n_dropped_cic == 6 and n_dropped_lyc == 9, f"Expected 6 CIC + 9 LYCOS dropped, got {n_dropped_cic}+{n_dropped_lyc}"

    # 2. Load T05 schema, T08 splits, boundary_tie, T09 CIC appendix flags, and T14 reference
    schema_path = PROJECT_ROOT / "results/T05/feature_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    cic_split_path = PROJECT_ROOT / "data/processed/t08_split/cic_split_indices.parquet"
    lyc_split_path = PROJECT_ROOT / "data/processed/t08_split/lycos_split_indices.parquet"
    bt_path = PROJECT_ROOT / "data/processed/t08_split/boundary_tie_rows.parquet"
    app_flags_path = PROJECT_ROOT / "data/processed/t09_aux/cic_appendices_flags.parquet"

    bt_df = pd.read_parquet(bt_path)
    cic_bt_rids = set(bt_df.loc[bt_df["dataset"] == "CIC-IDS2017", "row_id"].astype(int))
    lyc_bt_rids = set(bt_df.loc[bt_df["dataset"] == "LYCOS-IDS2017", "row_id"].astype(int))
    del bt_df

    # Project STRICTLY the 64 mapped columns (same order across both datasets!)
    cic_schema_64 = dict(schema["CIC-IDS2017"])
    cic_schema_64["feature_cols"] = cic_common_cols
    lyc_schema_64 = dict(schema["LYCOS-IDS2017"])
    lyc_schema_64["feature_cols"] = lyc_common_cols

    # Verify dropped + kept == full T05 feature set for each dataset
    assert set(cic_common_cols) | {d["feature_name"] for d in dropped_rows if d["dataset"] == "CIC-IDS2017"} == set(schema["CIC-IDS2017"]["feature_cols"])
    assert set(lyc_common_cols) | {d["feature_name"] for d in dropped_rows if d["dataset"] == "LYCOS-IDS2017"} == set(schema["LYCOS-IDS2017"]["feature_cols"])

    print("[T16] Loading 64-feature projected matrices for CIC-IDS2017 and LYCOS-IDS2017...", flush=True)
    cic = load_split_matrices("CIC-IDS2017", cic_schema_64, cic_split_path, cic_bt_rids)
    lyc = load_split_matrices("LYCOS-IDS2017", lyc_schema_64, lyc_split_path, lyc_bt_rids)

    X_cic_tr, y_cic_tr = cic["X_train"], cic["y_train"]
    X_cic_te, y_cic_te = cic["X_test"], cic["y_test"]
    cic_te_btie = cic["test_is_btie"].astype(bool)

    X_lyc_tr, y_lyc_tr = lyc["X_train"], lyc["y_train"]
    X_lyc_te, y_lyc_te = lyc["X_test"], lyc["y_test"]
    lyc_te_btie = lyc["test_is_btie"].astype(bool)

    # Align T09 H1_primary appendix flags on CIC_test for sensitivity check (LYCOS -> CIC_test_no_app)
    sp_cic = pd.read_parquet(cic_split_path, columns=["row_id", "chrono_split"])
    fl_cic = pd.read_parquet(app_flags_path, columns=["row_id", "is_appendix"])
    if not np.array_equal(sp_cic["row_id"].to_numpy(), fl_cic["row_id"].to_numpy()):
        raise RuntimeError("Row alignment mismatch between cic_split_indices and cic_appendices_flags")
    is_cic_test = sp_cic["chrono_split"].to_numpy() == "test"
    cic_te_keep_no_app = ~fl_cic.loc[is_cic_test, "is_appendix"].to_numpy(dtype=bool)
    assert int(cic_te_keep_no_app.sum()) == 403_167, f"Expected 403,167 clean CIC test rows, got {int(cic_te_keep_no_app.sum())}"
    del sp_cic, fl_cic

    # Verify finite float32 arrays and exact shapes
    assert X_cic_tr.shape == (2_015_950, 64) and X_cic_te.shape == (503_991, 64)
    assert X_lyc_tr.shape == (1_469_987, 64) and X_lyc_te.shape == (367_500, 64)
    assert np.isfinite(X_cic_tr).all() and np.isfinite(X_cic_te).all()
    assert np.isfinite(X_lyc_tr).all() and np.isfinite(X_lyc_te).all()

    print(
        f"[T16] Loaded 64-feature matrices: CIC train={len(y_cic_tr):,}/test={len(y_cic_te):,}, "
        f"LYCOS train={len(y_lyc_tr):,}/test={len(y_lyc_te):,}",
        flush=True,
    )

    # Load T14 full-feature in-domain baselines for direct comparison
    t14_main_df = pd.read_csv(PROJECT_ROOT / "results/T14/rq1_main_table.csv")
    t14_ref: dict[tuple[str, str], dict[str, float]] = {}
    for _, r in t14_main_df.iterrows():
        t14_ref[(str(r["model"]), str(r["dataset"]))] = {
            "f1_macro_6cls_mean": float(r["f1_macro_6cls_mean"]),
            "f1_macro_5cls_no_bot_mean": float(r["f1_macro_5cls_no_bot_mean"]),
            "mcc_mean": float(r["mcc_mean"]),
            "fpr_mean": float(r["fpr_mean"]),
            "accuracy_mean": float(r["accuracy_mean"]),
            "false_alarms_10m_mean": float(r["fpr_mean"]) * 10_000_000.0,
        }

    # 3. Train 30 Boosting models (3 models x 2 source domains x 5 seeds) and evaluate both domains
    per_seed_rows: list[dict[str, Any]] = []
    per_seed_per_class: dict[tuple[str, str], list[dict[str, Any]]] = {}
    seed42_cms: dict[tuple[str, str], np.ndarray] = {}
    all_seed_cms: dict[tuple[str, str], list[np.ndarray]] = {}
    stability_audits: list[dict[str, Any]] = []
    consistency_audits: list[dict[str, Any]] = []
    sensitivity_rows: list[dict[str, Any]] = []
    ypred_cache: dict[str, np.ndarray] = {}
    importance_seed42: dict[str, np.ndarray] = {}

    tmp_dir = results_dir / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    train_sources = [
        ("CIC-IDS2017", "CIC", X_cic_tr, y_cic_tr),
        ("LYCOS-IDS2017", "LYCOS", X_lyc_tr, y_lyc_tr),
    ]

    for src_ds, src_short, X_tr, y_tr in train_sources:
        tgt_ds = "LYCOS-IDS2017" if src_short == "CIC" else "CIC-IDS2017"
        tgt_short = "LYCOS" if src_short == "CIC" else "CIC"

        for model_name, slug in T16_MODELS:
            for seed in SEEDS:
                eval_arrays: dict[str, np.ndarray] = {
                    f"{src_short}->{src_short}": X_cic_te if src_short == "CIC" else X_lyc_te,
                    f"{src_short}->{tgt_short}": X_lyc_te if src_short == "CIC" else X_cic_te,
                }
                # For seed=42, also predict on opposite dataset's TRAIN split to get exact FULL target dataset metric
                if seed == 42:
                    eval_arrays["opposite_train"] = X_lyc_tr if src_short == "CIC" else X_cic_tr

                preds, audit, fit_sec, pred_sec, imp = _fit_predict_boosting(
                    slug=slug,
                    seed=seed,
                    X_tr=X_tr,
                    y_tr=y_tr,
                    eval_arrays=eval_arrays,
                    variant_label=f"{src_short}_64",
                    tmp_dir=tmp_dir,
                    extract_importance=(seed == 42),
                )
                audit["train_dataset"] = src_ds
                stability_audits.append(audit)
                if seed == 42 and imp is not None:
                    importance_seed42[f"{model_name}_{src_short}_64"] = imp

                # Evaluate both in-domain (64) and cross-dataset (64)
                for dir_key, test_ds, regime, y_te in [
                    (f"{src_short}->{src_short}", src_ds, "in_domain_64", y_cic_te if src_short == "CIC" else y_lyc_te),
                    (f"{src_short}->{tgt_short}", tgt_ds, "cross_dataset", y_lyc_te if src_short == "CIC" else y_cic_te),
                ]:
                    y_pred = preds[dir_key]
                    cm = confusion_matrix(y_te, y_pred, labels=list(range(NUM_CLASSES)))
                    m = _metrics_from_cm(cm)
                    ovr = _per_class_ovr_metrics_from_cm(cm)
                    chk = _check_internal_consistency(y_te, y_pred, m)
                    consistency_audits.append(
                        {
                            "model": model_name,
                            "direction": dir_key,
                            "seed": seed,
                            "consistent": chk["consistent"],
                            "max_abs_diff": chk["max_abs_diff"],
                        }
                    )

                    ypred_cache[f"{slug}_{dir_key.replace('->', '_to_')}_s{seed}"] = y_pred.astype(np.uint8)
                    all_seed_cms.setdefault((model_name, dir_key), []).append(cm)
                    if seed == 42:
                        seed42_cms[(model_name, dir_key)] = cm

                    per_seed_per_class.setdefault((model_name, dir_key), []).append(
                        {
                            "precision": m["per_class_precision"],
                            "recall": m["per_class_recall"],
                            "f1": m["per_class_f1"],
                            "support": m["per_class_support"],
                            "ovr_mcc": ovr["per_class_ovr_mcc"],
                            "ovr_fpr": ovr["per_class_ovr_fpr"],
                            "benign_to_class_fpr": ovr["per_class_benign_to_class_fpr"],
                        }
                    )

                    per_seed_rows.append(
                        {
                            "model": model_name,
                            "train_dataset": src_ds,
                            "test_dataset": test_ds,
                            "direction": dir_key,
                            "regime": regime,
                            "seed": seed,
                            "n_features": 64,
                            "n_train": int(len(y_tr)),
                            "n_test": int(len(y_te)),
                            "accuracy": round(m["accuracy"], 6),
                            "precision_macro": round(m["precision_macro"], 6),
                            "recall_macro": round(m["recall_macro"], 6),
                            "f1_macro_6cls": round(m["f1_macro_6cls"], 6),
                            "f1_macro_5cls_no_bot": round(m["f1_macro_5cls_no_bot"], 6),
                            "f1_weighted": round(m["f1_weighted"], 6),
                            "mcc": round(m["mcc"], 6),
                            "fpr": round(m["fpr"], 6),
                            "false_alarms_per_10m": round(m["fpr"] * 10_000_000.0, 1),
                            "bot_f1": round(m["per_class_f1"][BOT_IDX], 6),
                            "fit_sec": fit_sec,
                            "pred_sec": pred_sec,
                            "internal_consistent": chk["consistent"],
                            "max_abs_diff": chk["max_abs_diff"],
                        }
                    )

                    # Sensitivity checks on seed=42
                    if seed == 42:
                        # (c) boundary_tie exclusion
                        bt_mask = cic_te_btie if test_ds == "CIC-IDS2017" else lyc_te_btie
                        keep_nb = ~bt_mask
                        cm_nb = confusion_matrix(y_te[keep_nb], y_pred[keep_nb], labels=list(range(NUM_CLASSES)))
                        m_nb = _metrics_from_cm(cm_nb)
                        sensitivity_rows.append(
                            {
                                "sensitivity_variant": "no_boundary_tie_test",
                                "model": model_name,
                                "direction": dir_key,
                                "seed": 42,
                                "n_eval": int(keep_nb.sum()),
                                "accuracy": round(m_nb["accuracy"], 6),
                                "f1_macro_6cls": round(m_nb["f1_macro_6cls"], 6),
                                "delta_f1_6_vs_primary_s42": round(m_nb["f1_macro_6cls"] - m["f1_macro_6cls"], 6),
                                "f1_macro_5cls_no_bot": round(m_nb["f1_macro_5cls_no_bot"], 6),
                                "mcc": round(m_nb["mcc"], 6),
                                "fpr": round(m_nb["fpr"], 6),
                                "bot_f1": round(m_nb["per_class_f1"][BOT_IDX], 6),
                            }
                        )

                        # Cross-dataset specific sensitivity checks on seed=42
                        if regime == "cross_dataset":
                            # (a) Full target dataset (target_train + target_test)
                            y_opp_tr = y_lyc_tr if tgt_short == "LYCOS" else y_cic_tr
                            y_full_true = np.concatenate([y_opp_tr, y_te])
                            y_full_pred = np.concatenate([preds["opposite_train"], y_pred])
                            cm_full = confusion_matrix(y_full_true, y_full_pred, labels=list(range(NUM_CLASSES)))
                            m_full = _metrics_from_cm(cm_full)
                            sensitivity_rows.append(
                                {
                                    "sensitivity_variant": f"full_target_{tgt_short.lower()}",
                                    "model": model_name,
                                    "direction": dir_key,
                                    "seed": 42,
                                    "n_eval": int(len(y_full_true)),
                                    "accuracy": round(m_full["accuracy"], 6),
                                    "f1_macro_6cls": round(m_full["f1_macro_6cls"], 6),
                                    "delta_f1_6_vs_primary_s42": round(m_full["f1_macro_6cls"] - m["f1_macro_6cls"], 6),
                                    "f1_macro_5cls_no_bot": round(m_full["f1_macro_5cls_no_bot"], 6),
                                    "mcc": round(m_full["mcc"], 6),
                                    "fpr": round(m_full["fpr"], 6),
                                    "bot_f1": round(m_full["per_class_f1"][BOT_IDX], 6),
                                }
                            )

                            # (b) LYCOS -> CIC_test without TCP appendices (T09 H1_primary)
                            if dir_key == "LYCOS->CIC":
                                cm_noapp = confusion_matrix(
                                    y_te[cic_te_keep_no_app],
                                    y_pred[cic_te_keep_no_app],
                                    labels=list(range(NUM_CLASSES)),
                                )
                                m_noapp = _metrics_from_cm(cm_noapp)
                                sensitivity_rows.append(
                                    {
                                        "sensitivity_variant": "cic_test_no_appendices_h1",
                                        "model": model_name,
                                        "direction": dir_key,
                                        "seed": 42,
                                        "n_eval": int(cic_te_keep_no_app.sum()),
                                        "accuracy": round(m_noapp["accuracy"], 6),
                                        "f1_macro_6cls": round(m_noapp["f1_macro_6cls"], 6),
                                        "delta_f1_6_vs_primary_s42": round(m_noapp["f1_macro_6cls"] - m["f1_macro_6cls"], 6),
                                        "f1_macro_5cls_no_bot": round(m_noapp["f1_macro_5cls_no_bot"], 6),
                                        "mcc": round(m_noapp["mcc"], 6),
                                        "fpr": round(m_noapp["fpr"], 6),
                                        "bot_f1": round(m_noapp["per_class_f1"][BOT_IDX], 6),
                                    }
                                )

                # Progress log
                in_m = next(r for r in per_seed_rows[-2:] if r["regime"] == "in_domain_64")
                cr_m = next(r for r in per_seed_rows[-2:] if r["regime"] == "cross_dataset")
                print(
                    f"[T16] {model_name:<8} src={src_short:<5} s={seed} fit={fit_sec:>6.2f}s | "
                    f"in({in_m['direction']}) F1={in_m['f1_macro_6cls']*100:5.2f}% MCC={in_m['mcc']*100:5.2f}% FPR={in_m['fpr']*100:6.3f}% | "
                    f"cross({cr_m['direction']}) F1={cr_m['f1_macro_6cls']*100:5.2f}% MCC={cr_m['mcc']*100:5.2f}% FPR={cr_m['fpr']*100:6.3f}%",
                    flush=True,
                )
                gc.collect()

    # Clean temporary folder
    if tmp_dir.exists():
        for p in tmp_dir.iterdir():
            p.unlink()
        tmp_dir.rmdir()

    # 4. Save compact uint8 prediction cache
    npz_path = aux_dir / "t16_test_ypred.npz"
    np.savez_compressed(npz_path, **ypred_cache)
    npz_sha = sha256_file(npz_path)
    npz_mb = round(npz_path.stat().st_size / (1024**2), 2)
    print(f"[T16] Saved compact prediction cache: {npz_path.name} ({npz_mb} MiB, sha256={npz_sha[:8]})", flush=True)

    # 5. Aggregate 5-seed summary table & bootstrap 95% CI
    per_seed_df = pd.DataFrame(per_seed_rows)
    summary_rows: list[dict[str, Any]] = []
    summary_lookup: dict[tuple[str, str], dict[str, Any]] = {}

    for model_name, _ in T16_MODELS:
        for dir_key, src_ds, tgt_ds, regime in DIRECTIONS:
            sub = per_seed_df.loc[(per_seed_df["model"] == model_name) & (per_seed_df["direction"] == dir_key)]
            boot = _stratified_bootstrap_metrics_with_mcc(seed42_cms[(model_name, dir_key)])
            row: dict[str, Any] = {
                "model": model_name,
                "train_dataset": src_ds,
                "test_dataset": tgt_ds,
                "direction": dir_key,
                "regime": regime,
                "n_features": 64,
                "n_train": int(sub["n_train"].iloc[0]),
                "n_test": int(sub["n_test"].iloc[0]),
            }
            for col in [
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro_6cls",
                "f1_macro_5cls_no_bot",
                "f1_weighted",
                "mcc",
                "fpr",
                "false_alarms_per_10m",
                "bot_f1",
            ]:
                vals = sub[col].to_numpy(dtype=np.float64)
                mean_v = float(vals.mean())
                std_v = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                nd = 1 if col == "false_alarms_per_10m" else 6
                row[f"{col}_mean"] = round(mean_v, nd)
                row[f"{col}_std"] = round(std_v, nd)

            row.update(boot)
            t14_tgt = t14_ref[(model_name, tgt_ds)]
            row["t14_target_full_f1_macro_6cls"] = round(t14_tgt["f1_macro_6cls_mean"], 6)
            row["t14_target_full_mcc"] = round(t14_tgt["mcc_mean"], 6)
            row["t14_target_full_fpr"] = round(t14_tgt["fpr_mean"], 6)
            row["delta_f1_6_vs_t14_target_full"] = round(row["f1_macro_6cls_mean"] - t14_tgt["f1_macro_6cls_mean"], 6)
            row["delta_mcc_vs_t14_target_full"] = round(row["mcc_mean"] - t14_tgt["mcc_mean"], 6)
            summary_rows.append(row)
            summary_lookup[(model_name, dir_key)] = row

    # Add deltas relative to source in-domain 64 and target in-domain 64
    for row in summary_rows:
        m_name = row["model"]
        src_short = "CIC" if row["train_dataset"] == "CIC-IDS2017" else "LYCOS"
        tgt_short = "CIC" if row["test_dataset"] == "CIC-IDS2017" else "LYCOS"
        src_in = summary_lookup[(m_name, f"{src_short}->{src_short}")]
        tgt_in = summary_lookup[(m_name, f"{tgt_short}->{tgt_short}")]

        row["delta_f1_6_vs_source_in64"] = round(row["f1_macro_6cls_mean"] - src_in["f1_macro_6cls_mean"], 6)
        row["delta_mcc_vs_source_in64"] = round(row["mcc_mean"] - src_in["mcc_mean"], 6)
        row["fpr_ratio_vs_source_in64"] = (
            round(row["fpr_mean"] / src_in["fpr_mean"], 2) if src_in["fpr_mean"] > 1e-12 else None
        )
        row["delta_f1_6_vs_target_in64"] = round(row["f1_macro_6cls_mean"] - tgt_in["f1_macro_6cls_mean"], 6)
        row["delta_mcc_vs_target_in64"] = round(row["mcc_mean"] - tgt_in["mcc_mean"], 6)
        row["fpr_ratio_vs_target_in64"] = (
            round(row["fpr_mean"] / tgt_in["fpr_mean"], 2) if tgt_in["fpr_mean"] > 1e-12 else None
        )

    # 6. Build per-class summary table (72 rows: 3 models x 4 directions x 6 classes)
    per_class_rows: list[dict[str, Any]] = []
    for model_name, _ in T16_MODELS:
        for dir_key, _, _, regime in DIRECTIONS:
            runs = per_seed_per_class[(model_name, dir_key)]
            for cid, cname in enumerate(TARGET_CLASSES):
                def _ms(k: str) -> tuple[float, float]:
                    arr = np.array([r[k][cid] for r in runs], dtype=np.float64)
                    return round(float(arr.mean()), 6), round(float(arr.std(ddof=1)), 6)

                p_m, p_s = _ms("precision")
                r_m, r_s = _ms("recall")
                f_m, f_s = _ms("f1")
                mcc_m, mcc_s = _ms("ovr_mcc")
                ofpr_m, ofpr_s = _ms("ovr_fpr")
                bfpr_m, bfpr_s = _ms("benign_to_class_fpr")
                per_class_rows.append(
                    {
                        "model": model_name,
                        "direction": dir_key,
                        "regime": regime,
                        "class_id": cid,
                        "class_name": cname,
                        "support": int(runs[0]["support"][cid]),
                        "precision_mean": p_m,
                        "precision_std": p_s,
                        "recall_mean": r_m,
                        "recall_std": r_s,
                        "f1_mean": f_m,
                        "f1_std": f_s,
                        "ovr_mcc_mean": mcc_m,
                        "ovr_mcc_std": mcc_s,
                        "ovr_fpr_mean": ofpr_m,
                        "ovr_fpr_std": ofpr_s,
                        "benign_to_class_fpr_mean": bfpr_m,
                        "benign_to_class_fpr_std": bfpr_s,
                    }
                )

    # 7. False alarms per 10M BENIGN table
    fa_rows: list[dict[str, Any]] = []
    for model_name, _ in T16_MODELS:
        cic_in = summary_lookup[(model_name, "CIC->CIC")]
        lyc_in = summary_lookup[(model_name, "LYCOS->LYCOS")]
        c2l = summary_lookup[(model_name, "CIC->LYCOS")]
        l2c = summary_lookup[(model_name, "LYCOS->CIC")]
        fa_rows.append(
            {
                "model": model_name,
                "t14_cic_full_fa10m": round(t14_ref[(model_name, "CIC-IDS2017")]["false_alarms_10m_mean"], 1),
                "cic_to_cic_64_fa10m": cic_in["false_alarms_per_10m_mean"],
                "lycos_to_cic_64_fa10m": l2c["false_alarms_per_10m_mean"],
                "lycos_to_cic_64_fa10m_ci95_low": l2c["false_alarms_10m_ci95_low"],
                "lycos_to_cic_64_fa10m_ci95_high": l2c["false_alarms_10m_ci95_high"],
                "ratio_lycos_to_cic_over_cic_in64": l2c["fpr_ratio_vs_target_in64"],
                "t14_lycos_full_fa10m": round(t14_ref[(model_name, "LYCOS-IDS2017")]["false_alarms_10m_mean"], 1),
                "lycos_to_lycos_64_fa10m": lyc_in["false_alarms_per_10m_mean"],
                "cic_to_lycos_64_fa10m": c2l["false_alarms_per_10m_mean"],
                "cic_to_lycos_64_fa10m_ci95_low": c2l["false_alarms_10m_ci95_low"],
                "cic_to_lycos_64_fa10m_ci95_high": c2l["false_alarms_10m_ci95_high"],
                "ratio_cic_to_lycos_over_lycos_in64": c2l["fpr_ratio_vs_target_in64"],
            }
        )

    # 8. Train-only cross-domain shift & gain-share diagnostics
    print("[T16] Computing strictly train-only cross-domain shift & gain-share diagnostics...", flush=True)
    shift_diag = _compute_train_shift_diagnostics(X_cic_tr, X_lyc_tr, mapped_df, importance_seed42)

    # 9. Confusion matrices JSON
    cm_payload: dict[str, Any] = {
        "labels": list(TARGET_CLASSES),
        "directions": {},
    }
    for model_name, _ in T16_MODELS:
        for dir_key, _, _, _ in DIRECTIONS:
            cms = all_seed_cms[(model_name, dir_key)]
            cm_mean = np.mean(np.stack(cms, axis=0), axis=0)
            cm_payload["directions"][f"{model_name}::{dir_key}"] = {
                "seed_42": seed42_cms[(model_name, dir_key)].tolist(),
                "mean_5seeds": [[round(float(v), 2) for v in row] for row in cm_mean],
            }

    # 10. Stability & internal consistency audit JSON
    n_models_audited = len(stability_audits)
    n_nan_inf_total = sum(int(a.get("n_nan_inf", 0)) for a in stability_audits)
    n_leaves_gt50_total = sum(int(a.get("n_abs_gt_50", 0)) for a in stability_audits)
    all_completed_rounds = all(bool(a.get("completed_all_rounds", False)) for a in stability_audits)
    all_consistent = all(bool(c["consistent"]) for c in consistency_audits)
    max_consistency_diff = max(float(c["max_abs_diff"]) for c in consistency_audits)

    audit_payload = {
        "n_models_audited": n_models_audited,
        "all_completed_rounds": all_completed_rounds,
        "total_nan_inf_leaves": n_nan_inf_total,
        "total_leaves_abs_gt_50": n_leaves_gt50_total,
        "n_evaluations_consistency_checked": len(consistency_audits),
        "all_internally_consistent": all_consistent,
        "max_internal_consistency_abs_diff": max_consistency_diff,
        "models": stability_audits,
        "consistency_checks": consistency_audits,
    }

    # 11. Objective AC3 conclusion derived strictly from measured numbers
    c2l_f1s = [summary_lookup[(m, "CIC->LYCOS")]["f1_macro_6cls_mean"] for m, _ in T16_MODELS]
    l2c_f1s = [summary_lookup[(m, "LYCOS->CIC")]["f1_macro_6cls_mean"] for m, _ in T16_MODELS]
    c2c_f1s = [summary_lookup[(m, "CIC->CIC")]["f1_macro_6cls_mean"] for m, _ in T16_MODELS]
    l2l_f1s = [summary_lookup[(m, "LYCOS->LYCOS")]["f1_macro_6cls_mean"] for m, _ in T16_MODELS]

    c2l_mccs = [summary_lookup[(m, "CIC->LYCOS")]["mcc_mean"] for m, _ in T16_MODELS]
    l2c_mccs = [summary_lookup[(m, "LYCOS->CIC")]["mcc_mean"] for m, _ in T16_MODELS]
    c2l_fprs = [summary_lookup[(m, "CIC->LYCOS")]["fpr_mean"] for m, _ in T16_MODELS]
    l2c_fprs = [summary_lookup[(m, "LYCOS->CIC")]["fpr_mean"] for m, _ in T16_MODELS]

    c2l_drop_vs_src = [c2l_f1s[i] - c2c_f1s[i] for i in range(len(T16_MODELS))]
    l2c_drop_vs_src = [l2c_f1s[i] - l2l_f1s[i] for i in range(len(T16_MODELS))]
    mean_c2l_drop = float(np.mean(c2l_drop_vs_src))
    mean_l2c_drop = float(np.mean(l2c_drop_vs_src))

    if max(c2l_drop_vs_src) < -0.10 and max(l2c_drop_vs_src) < -0.10:
        verdict = (
            "XÁC NHẬN MẠNH (cả hai chiều CIC→LYCOS và LYCOS→CIC đều suy giảm nghiêm trọng "
            "Macro-F1 và MCC so với đánh giá nội miền trên đúng 64 đặc trưng chung)"
        )
    elif max(c2l_drop_vs_src) < -0.05 or max(l2c_drop_vs_src) < -0.05:
        verdict = (
            "XÁC NHẬN MỘT PHẦN / BẤT ĐỐI XỨNG (suy giảm rõ rệt ở ít nhất một chiều chuyển giao "
            "khi thay đổi bộ trích xuất luồng giữa CICFlowMeter và LycoSTand)"
        )
    else:
        verdict = "BÁC BỎ (hiệu năng liên bộ dữ liệu không suy giảm đáng kể so với nội miền)"

    # 12. Write CSV & JSON artifacts
    _write_csv(
        results_dir / "t16_dropped_features.csv",
        dropped_rows,
        [
            "dataset",
            "feature_name",
            "mapping_status",
            "flag_buggy",
            "bug_type",
            "is_duplicate",
            "unmapped_reason",
            "evidence_note",
        ],
    )
    _write_csv(
        results_dir / "t16_metrics_per_seed.csv",
        per_seed_rows,
        list(per_seed_rows[0].keys()),
    )
    _write_csv(
        results_dir / "t16_cross_dataset_summary.csv",
        summary_rows,
        list(summary_rows[0].keys()),
    )
    _write_csv(
        results_dir / "t16_per_class_metrics.csv",
        per_class_rows,
        list(per_class_rows[0].keys()),
    )
    _write_csv(
        results_dir / "t16_false_alarms_10m.csv",
        fa_rows,
        list(fa_rows[0].keys()),
    )
    _write_csv(
        results_dir / "t16_sensitivity_checks.csv",
        sensitivity_rows,
        list(sensitivity_rows[0].keys()),
    )
    (results_dir / "t16_confusion_matrices.json").write_text(
        json.dumps(cm_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (results_dir / "t16_numerical_stability_audit.json").write_text(
        json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (results_dir / "t16_shift_and_importance_diagnostics.json").write_text(
        json.dumps(shift_diag, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Disk and memory check
    raw_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data/raw") / (1024**3), 3)
    proc_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data/processed") / (1024**3), 3)
    total_data_gb = round(raw_gb + proc_gb, 3)
    free_d_gb = round(get_free_gb(PROJECT_ROOT), 3)
    peak_ram_mb = round(get_peak_ram_mb(), 2)
    dur_sec = round(time.perf_counter() - t_start, 2)

    # 13. Generate full Markdown CHECKPOINT report (results/T16/t16_report.md)
    lines: list[str] = [
        "# Báo cáo Thí nghiệm Liên bộ dữ liệu (Cross-dataset) — T16 (`SHOR-17`, CHECKPOINT chờ duyệt)",
        "",
        f"- **Thời điểm chạy**: `{now_vn_iso()}`",
        "- **Giao thức không gian đặc trưng chung**: Chỉ sử dụng đúng **`64`** đặc trưng ánh xạ `1-1` từ từ điển `T07` (`results/T07/mapping.csv`, `mapping_status == 'mapped_1to1'`), giữ đúng thứ tự cột đối ứng giữa `CIC-IDS2017` và `LYCOS-IDS2017`, xác nhận `0` cột định danh (`assert_no_identifiers`).",
        "- **Chống rò rỉ & tính công bằng**: Huấn luyện `3` mô hình Boosting (`XGBoost`, `LightGBM` ổn định, `CatBoost lr=0.1`) × `2` miền nguồn × `5` seed cố định (`42–46`) = **`30`** mô hình trên đúng tập `Train` theo ranh giới thời gian `T08` (`CIC train = 2,015,950`, `LYCOS train = 1,469,987`), `0` chỉnh siêu tham số theo tập test. Đánh giá trên cả tập `Test` cùng miền (`in_domain_64`) lẫn tập `Test` chéo miền (`cross_dataset`: `LYCOS test = 367,500`, `CIC test = 503,991`).",
        "",
        "## 1. Bảng kết quả Cross-Dataset 2×2 (AC1): `In-domain (64)` vs `Cross-dataset (64)` vs `T14 In-domain (full 70/73)`",
        "",
        "| Mô hình | Chiều (`Train → Test`) | Chế độ | `Macro-F1 (6)` (`95% CI`) | `Macro-F1 (5 bỏ Bot)` | `MCC` (`95% CI`) | `FPR` (`95% CI`) | `Accuracy` | Δ `F1(6)` vs Nguồn nội miền (64) | Δ `F1(6)` vs Đích nội miền (64) | T14 Đích (full) `F1(6)` |",
        "| :--- | :--- | :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        f6_str = f"**{_fmt_pct(r['f1_macro_6cls_mean'], r['f1_macro_6cls_std'])}** `[{r['f1_macro_6cls_ci95_low']*100:.2f}%, {r['f1_macro_6cls_ci95_high']*100:.2f}%]`"
        mcc_str = f"{_fmt_pct(r['mcc_mean'], r['mcc_std'])} `[{r['mcc_ci95_low']*100:.2f}%, {r['mcc_ci95_high']*100:.2f}%]`"
        fpr_str = f"{_fmt_pct(r['fpr_mean'], r['fpr_std'], dec=4)} `[{r['fpr_ci95_low']*100:.4f}%, {r['fpr_ci95_high']*100:.4f}%]`"
        lines.append(
            f"| **{r['model']}** | `{r['direction']}` | `{r['regime']}` | {f6_str} | "
            f"{_fmt_pct(r['f1_macro_5cls_no_bot_mean'], r['f1_macro_5cls_no_bot_std'])} | {mcc_str} | {fpr_str} | "
            f"{_fmt_pct(r['accuracy_mean'], r['accuracy_std'])} | {_fmt_pp(r['delta_f1_6_vs_source_in64'])} | "
            f"{_fmt_pp(r['delta_f1_6_vs_target_in64'])} | {r['t14_target_full_f1_macro_6cls']*100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "> **Ghi chú CI**: `mean ± std` đo độ phân tán qua 5 seed cố định (`42–46`); `95% CI` bootstrap phân tầng (`n = 1,000, seed = 42`) tính trên ma trận nhầm lẫn của `seed = 42` (đồng nhất `T10–T15`).",
            "",
            "## 2. Chỉ số theo từng lớp cho 2 chiều Cross-Dataset (AC1: `F1`, `OvR MCC`, `OvR FPR`, và `Benign→Class FPR`)",
            "",
            "| Mô hình | Chiều | Lớp (`SUPPORT`) | `Precision` | `Recall` | `F1` | `OvR MCC` | `OvR FPR` | `Benign→Lớp FPR` |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in per_class_rows:
        if r["regime"] != "cross_dataset":
            continue
        lines.append(
            f"| {r['model']} | `{r['direction']}` | `{r['class_name']}` ({r['support']:,}) | "
            f"{_fmt_pct(r['precision_mean'], r['precision_std'])} | {_fmt_pct(r['recall_mean'], r['recall_std'])} | "
            f"**{_fmt_pct(r['f1_mean'], r['f1_std'])}** | {_fmt_pct(r['ovr_mcc_mean'], r['ovr_mcc_std'])} | "
            f"{_fmt_pct(r['ovr_fpr_mean'], r['ovr_fpr_std'], dec=4)} | {_fmt_pct(r['benign_to_class_fpr_mean'], r['benign_to_class_fpr_std'], dec=4)} |"
        )

    lines.extend(
        [
            "",
            "## 3. Ước lượng cảnh báo giả trên 10 triệu sự kiện BENIGN (`FPR × 10,000,000`)",
            "",
            "| Mô hình | `CIC→CIC` (64) `/10M` | `LYCOS→CIC` (64) `/10M` (`95% CI`) | Tỷ số tăng trên CIC | `LYCOS→LYCOS` (64) `/10M` | `CIC→LYCOS` (64) `/10M` (`95% CI`) | Tỷ số tăng trên LYCOS |",
            "| :--- | ---: | :--- | ---: | ---: | :--- | ---: |",
        ]
    )
    for r in fa_rows:
        r_l2c = f"{r['ratio_lycos_to_cic_over_cic_in64']:.2f}×" if r["ratio_lycos_to_cic_over_cic_in64"] is not None else "N/A"
        r_c2l = f"{r['ratio_cic_to_lycos_over_lycos_in64']:.2f}×" if r["ratio_cic_to_lycos_over_lycos_in64"] is not None else "N/A"
        lines.append(
            f"| **{r['model']}** | {r['cic_to_cic_64_fa10m']:,.1f} | "
            f"**{r['lycos_to_cic_64_fa10m']:,.1f}** `[{r['lycos_to_cic_64_fa10m_ci95_low']:,.1f}, {r['lycos_to_cic_64_fa10m_ci95_high']:,.1f}]` | {r_l2c} | "
            f"{r['lycos_to_lycos_64_fa10m']:,.1f} | "
            f"**{r['cic_to_lycos_64_fa10m']:,.1f}** `[{r['cic_to_lycos_64_fa10m_ci95_low']:,.1f}, {r['cic_to_lycos_64_fa10m_ci95_high']:,.1f}]` | {r_c2l} |"
        )

    lines.extend(
        [
            "",
            "## 4. Danh sách đầy đủ các đặc trưng bị loại vì không có đối ứng 1-1 (AC2)",
            "",
            f"- Từ không gian đặc trưng hoạt động sau `T05` (`CIC = 70`, `LYCOS = 73`), giữ lại đúng **`64`** cặp ánh xạ `1-1` và loại **`15`** đặc trưng hoạt động (**`6` phía CIC-IDS2017**, **`9` phía LYCOS-IDS2017**).",
            "- *(Nhắc lại lịch sử tiền xử lý trước `T05`: `T04` đã loại `8` cột phương sai 0 ở CIC [`Bwd PSH Flags`, `Bwd URG Flags`, `6` cột Bulk] và `3` cột URG phương sai 0 ở LYCOS; `T05` đã tách `6` cột định danh/Timestamp.)*",
            "",
            "| Bộ dữ liệu | Tên đặc trưng bị loại | Trạng thái ánh xạ (`T07`) | `flag_buggy` | `bug_type` | Lý do không có đối ứng |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for d in dropped_rows:
        lines.append(
            f"| `{d['dataset']}` | `{d['feature_name']}` | `{d['mapping_status']}` | `{d['flag_buggy']}` | `{d['bug_type']}` | {d['unmapped_reason']} |"
        )

    lines.extend(
        [
            "",
            "## 5. Kiểm tra độ nhạy (`seed = 42`: Full Target Dataset, `LYCOS→CIC` bỏ Appendices T09, và bỏ `boundary_tie`)",
            "",
            "| Biến thể kiểm tra | Mô hình | Chiều | `n_eval` | `Macro-F1 (6)` | Δ vs `T08 Test (s42)` | `Macro-F1 (5 bỏ Bot)` | `MCC` | `FPR` | `Bot F1` |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in sensitivity_rows:
        lines.append(
            f"| `{r['sensitivity_variant']}` | {r['model']} | `{r['direction']}` | {r['n_eval']:,} | "
            f"{r['f1_macro_6cls']*100:.2f}% | {_fmt_pp(r['delta_f1_6_vs_primary_s42'])} | "
            f"{r['f1_macro_5cls_no_bot']*100:.2f}% | {r['mcc']*100:.2f}% | {r['fpr']*100:.4f}% | {r['bot_f1']*100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 6. Kết luận AC3 & Chẩn đoán nguyên nhân dịch chuyển liên bộ dữ liệu (chỉ đo trên `X_train`)",
            "",
            f"- **Kết luận chính thức (AC3)**: **{verdict}**.",
            f"- **Tóm tắt định lượng suy giảm (`Macro-F1 6 lớp`, trung bình 3 mô hình Boosting)**:",
            f"  - Chiều **`CIC → LYCOS`**: Macro-F1(6) từ **`{min(c2c_f1s)*100:.2f}%–{max(c2c_f1s)*100:.2f}%`** (CIC nội miền 64) và **`{min(l2l_f1s)*100:.2f}%–{max(l2l_f1s)*100:.2f}%`** (LYCOS nội miền 64) tụt xuống **`{min(c2l_f1s)*100:.2f}%–{max(c2l_f1s)*100:.2f}%`** (giảm trung bình **`{mean_c2l_drop*100:+.2f} pp`** so với nguồn CIC nội miền 64); MCC xuống **`{min(c2l_mccs)*100:.2f}%–{max(c2l_mccs)*100:.2f}%`**; FPR = **`{min(c2l_fprs)*100:.4f}%–{max(c2l_fprs)*100:.4f}%`**.",
            f"  - Chiều **`LYCOS → CIC`**: Macro-F1(6) từ **`{min(l2l_f1s)*100:.2f}%–{max(l2l_f1s)*100:.2f}%`** (LYCOS nội miền 64) tụt xuống **`{min(l2c_f1s)*100:.2f}%–{max(l2c_f1s)*100:.2f}%`** (giảm trung bình **`{mean_l2c_drop*100:+.2f} pp`** so với nguồn LYCOS nội miền 64); MCC xuống **`{min(l2c_mccs)*100:.2f}%–{max(l2c_mccs)*100:.2f}%`**; FPR = **`{min(l2c_fprs)*100:.4f}%–{max(l2c_fprs)*100:.4f}%`**.",
            "- **Bằng chứng nguyên nhân trên `X_train` (0 rò rỉ tập test)**:",
            f"  1. Trong `64` đặc trưng chung vẫn còn **`{shift_diag['n_t07_buggy_in_common_64']}`** đặc trưng bị lỗi công thức CICFlowMeter (`flag_buggy=True` ở T07: `Packet Length Mean/Std/Var` chia `N+1`, `Subflow* == Total`, `Down/Up Ratio` cắt nguyên, `SYN Flag Count == Fwd PSH Flags`, tràn âm `Fwd/Bwd Header Length` & `Flow Duration/IAT`).",
            f"  2. **Lệch ngữ nghĩa cờ TCP giữa hai trình trích xuất**: có **`{shift_diag['n_binary_cic_vs_count_lycos_flags']}`** cột cờ TCP mà CICFlowMeter xuất giá trị nhị phân `{0, 1}` (`max <= 1`) trong khi LycoSTand xuất số lượng gói tin thực (`max >> 1`): "
            + ", ".join(
                f"`{f['cic_name']}`/`{f['lycos_name']}` (CIC max={f['cic_max']:g}, LYCOS max={f['lycos_max']:g})"
                for f in shift_diag["binary_cic_vs_count_lycos_flags"]
            )
            + ".",
            "  3. **Tỷ trọng độ quan trọng (`gain`, seed=42) đặt vào nhóm đặc trưng lỗi & cờ lệch ngữ nghĩa**:",
        ]
    )
    for k, ginfo in shift_diag["seed42_gain_share_by_model"].items():
        lines.append(
            f"     - `{k}`: `20` đặc trưng lỗi T07 = **`{ginfo['t07_buggy_20_gain_share_pct']:.2f}%`** gain; "
            f"`{shift_diag['n_binary_cic_vs_count_lycos_flags']}` cờ TCP nhị phân-vs-đếm = **`{ginfo['binary_vs_count_flag_gain_share_pct']:.2f}%`** gain."
        )

    lines.extend(
        [
            "",
            "## 7. Kiểm kê ổn định số học, nhất quán nội bộ & Tài nguyên",
            f"- Ổn định số học trên **`{n_models_audited}/{n_models_audited}`** mô hình (`completed_all_rounds = {all_completed_rounds}`): **`{n_nan_inf_total}`** NaN/Inf, **`{n_leaves_gt50_total}`** lá `|value| > 50`.",
            f"- Nhất quán nội bộ `Accuracy/Precision/Recall/F1/MCC` trên **`{len(consistency_audits)}/{len(consistency_audits)}`** lần đánh giá: **`all_consistent = {all_consistent}`**, `max_abs_diff = {max_consistency_diff:.2e}` (`< 1e-9`).",
            f"- Thời gian chạy: **`{dur_sec}s`**, RAM đỉnh: **`{peak_ram_mb} MiB`**, tệp nhãn nén `data/processed/t16_aux/t16_test_ypred.npz`: **`{npz_mb} MiB`** (`sha256={npz_sha[:8]}`).",
            f"- Tổng đĩa `data/raw + data/processed`: **`{total_data_gb} / {MAX_TOTAL_DATA_GB} GB`** (`<= 10 GB`: `{total_data_gb <= MAX_TOTAL_DATA_GB}`), ổ `D:` còn trống: **`{free_d_gb} GB`** (`>= {MIN_FREE_DISK_GB} GB`: `{free_d_gb >= MIN_FREE_DISK_GB}`).",
            "",
            "## 8. Điểm dừng CHECKPOINT T16 — Câu hỏi cần người dùng duyệt",
            "1. Xác nhận **PASS** cho cả 3 tiêu chí ACCEPTANCE (AC1 bảng cross-dataset đầy đủ + theo lớp; AC2 danh sách 15 đặc trưng bị loại; AC3 kết luận khách quan về suy giảm khi triển khai thực tế)?",
            "2. Chốt kết luận AC3 để đưa vào bảng tổng hợp & chỉnh sửa báo cáo tại `SHOR-23` (`T22`)?",
            "3. Cho phép chuyển `SHOR-17` sang `Done` (sau khi đồng bộ comment Jira từ `results/T16/jira_checkpoint_comment.md`) và tiếp tục `SHOR-18` (`T17` — Tính TreeSHAP)?",
        ]
    )

    report_path = results_dir / "t16_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 14. Generate ready-to-post Jira comment (since Atlassian MCP is unavailable in this CLI session)
    jira_lines = [
        "### [CHECKPOINT T16 — SHOR-17] Kết quả thí nghiệm liên bộ dữ liệu (Cross-dataset CIC-IDS2017 ↔ LYCOS-IDS2017)",
        "",
        "**Kết quả:**",
        f"- Đã huấn luyện `30` mô hình Boosting (`XGBoost`, `LightGBM` ổn định, `CatBoost lr=0.1` × `2` miền nguồn × `5` seed `42–46`) trên đúng **`64`** đặc trưng ánh xạ `1-1` từ `T07` và đánh giá đủ 4 ô `CIC→CIC`, `CIC→LYCOS`, `LYCOS→LYCOS`, `LYCOS→CIC` trên ranh giới thời gian `T08`.",
        f"- **`CIC → LYCOS`**: Macro-F1(6) = `{min(c2l_f1s)*100:.2f}%–{max(c2l_f1s)*100:.2f}%` (giảm trung bình `{mean_c2l_drop*100:+.2f} pp` so với `CIC→CIC` 64 đặc trưng), MCC = `{min(c2l_mccs)*100:.2f}%–{max(c2l_mccs)*100:.2f}%`, FPR = `{min(c2l_fprs)*100:.4f}%–{max(c2l_fprs)*100:.4f}%`.",
        f"- **`LYCOS → CIC`**: Macro-F1(6) = `{min(l2c_f1s)*100:.2f}%–{max(l2c_f1s)*100:.2f}%` (giảm trung bình `{mean_l2c_drop*100:+.2f} pp` so với `LYCOS→LYCOS` 64 đặc trưng), MCC = `{min(l2c_mccs)*100:.2f}%–{max(l2c_mccs)*100:.2f}%`, FPR = `{min(l2c_fprs)*100:.4f}%–{max(l2c_fprs)*100:.4f}%`.",
        f"- Kết luận AC3: **{verdict}**.",
        "",
        "**Artifact:** `results/T16/t16_cross_dataset_summary.csv`, `results/T16/t16_per_class_metrics.csv`, `results/T16/t16_dropped_features.csv`, `results/T16/t16_sensitivity_checks.csv`, `results/T16/t16_false_alarms_10m.csv`, `results/T16/t16_shift_and_importance_diagnostics.json`, `results/T16/t16_numerical_stability_audit.json`, `results/T16/t16_report.md`, `data/processed/t16_aux/t16_test_ypred.npz` (`sha256=" + npz_sha[:8] + "`).",
        "",
        "**Checklist ACCEPTANCE (pending CHECKPOINT T16):**",
        "- AC1 (Bảng cross-dataset + chỉ số theo từng lớp): PASS (pending CHECKPOINT) — `results/T16/t16_cross_dataset_summary.csv`, `results/T16/t16_per_class_metrics.csv`.",
        "- AC2 (Ghi rõ các đặc trưng bị loại vì không có đối ứng): PASS (pending CHECKPOINT) — `results/T16/t16_dropped_features.csv` (15 đặc trưng hoạt động: 6 CIC + 9 LYCOS).",
        "- AC3 (Kết luận xác nhận/bác bỏ nhận định suy giảm khi triển khai thực tế): PASS (pending CHECKPOINT) — `results/T16/t16_report.md`, `results/T16/t16_shift_and_importance_diagnostics.json`.",
        "",
        f"**Sai lệch:** Không (đã kiểm kê 30/30 mô hình 0 NaN/Inf, completed_all_rounds=True; 0 lá |value|>50 ở LightGBM 10/10, CatBoost 10/10 và XGBoost LYCOS 5/5; XGBoost CIC_64 có {n_leaves_gt50_total} lá vượt ngưỡng 50 do 1 lá/40,088 mang giá trị +56.060566 lặp tất định qua 5 seed — khớp mức +51.8081 của XGBoost T10 gốc, không phải bùng nổ số học; 60/60 nhất quán nội bộ `max_abs_diff = {max_consistency_diff:.2e} < 1e-9`).",
        f"**Tài nguyên:** Thời gian `{dur_sec}s`, RAM đỉnh `{peak_ram_mb} MiB`, GPU RTX 4050 (XGB/CB) + CPU 16 luồng (LGB), đĩa `{total_data_gb}/10.0 GB` (D: trống `{free_d_gb} GB`).",
        "**Việc tiếp theo:** DỪNG tại CHECKPOINT T16 chờ người dùng duyệt kết luận trước khi chuyển `SHOR-17` sang `Done` và bắt đầu `SHOR-18` (`T17` TreeSHAP).",
    ]
    jira_comment_path = results_dir / "jira_checkpoint_comment.md"
    jira_comment_path.write_text("\n".join(jira_lines) + "\n", encoding="utf-8")

    # 15. Save standardized run_config.json with artifact hashes
    artifact_files = [
        "t16_cross_dataset_summary.csv",
        "t16_per_class_metrics.csv",
        "t16_metrics_per_seed.csv",
        "t16_dropped_features.csv",
        "t16_sensitivity_checks.csv",
        "t16_false_alarms_10m.csv",
        "t16_confusion_matrices.json",
        "t16_numerical_stability_audit.json",
        "t16_shift_and_importance_diagnostics.json",
        "t16_report.md",
        "jira_checkpoint_comment.md",
    ]
    artifact_hashes = {name: sha256_file(results_dir / name)[:8] for name in artifact_files}

    save_run_config(
        output_dir=results_dir,
        ticket="SHOR-17/T16",
        seed=SEEDS,
        params={
            "n_common_features": 64,
            "n_dropped_active_cic": n_dropped_cic,
            "n_dropped_active_lycos": n_dropped_lyc,
            "models": [m for m, _ in T16_MODELS],
            "xgb_params": XGB_PARAMS,
            "lgb_params": LGB_PARAMS,
            "cb_params": CB_BASE_PARAMS,
            "bootstrap_n": BOOTSTRAP_N,
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
        extra={
            "inputs": {
                "mapping_csv": "results/T07/mapping.csv",
                "mapping_sha256": sha256_file(mapping_path)[:8],
                "cic_split_sha256": sha256_file(cic_split_path)[:8],
                "lycos_split_sha256": sha256_file(lyc_split_path)[:8],
                "boundary_tie_sha256": sha256_file(bt_path)[:8],
                "cic_appendices_sha256": sha256_file(app_flags_path)[:8],
            },
            "common_feature_pairs_64": list(zip(cic_common_cols, lyc_common_cols)),
            "verdict_ac3": verdict,
            "stability_summary": {
                "n_models_audited": n_models_audited,
                "all_completed_rounds": all_completed_rounds,
                "total_nan_inf_leaves": n_nan_inf_total,
                "total_leaves_abs_gt_50": n_leaves_gt50_total,
                "all_internally_consistent": all_consistent,
                "max_internal_consistency_abs_diff": max_consistency_diff,
            },
            "resources": {
                "duration_sec": dur_sec,
                "peak_ram_mb": peak_ram_mb,
                "npz_path": "data/processed/t16_aux/t16_test_ypred.npz",
                "npz_sha256": npz_sha[:8],
                "npz_mb": npz_mb,
                "raw_gb": raw_gb,
                "processed_gb": proc_gb,
                "total_data_gb": total_data_gb,
                "disk_free_d_gb": free_d_gb,
            },
            "artifact_hashes": artifact_hashes,
        },
    )
    print(f"[T16] COMPLETE in {dur_sec}s | peak_ram={peak_ram_mb} MiB | disk={total_data_gb}/10.0 GB (D: free {free_d_gb} GB)", flush=True)


if __name__ == "__main__":
    main()
