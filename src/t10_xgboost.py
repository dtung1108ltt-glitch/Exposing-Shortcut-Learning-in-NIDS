"""T10 (SHOR-11): Baseline XGBoost training on CIC-IDS2017 & LYCOS-IDS2017 (5 seeds 42..46).

- Uses exact finalized T08 6-class chronological split (no re-splitting, zero Heartbleed).
- Uses baseline T05 feature matrices (70 CIC / 73 LYCOS features, appendices NOT removed).
- Fixed hyperparameters per SHOR-11 ticket (zero test-set tuning or test-set early stopping).
- Stratified bootstrap 95% CI (n=1,000, random_state=42) for Bot F1 and Macro-F1.
- Boundary-tie test sensitivity check using data/processed/t08_split/boundary_tie_rows.parquet.
- Saves models (.ubj) and test probabilities (.npy) under data/processed/t10_aux/ (no matrix copy).
"""

from __future__ import annotations

import csv
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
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
from src.utils import PROJECT_ROOT, now_vn_iso, save_run_config, set_seed, sha256_file

SEEDS = [42, 43, 44, 45, 46]
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 42
NUM_CLASSES = len(TARGET_CLASSES)

XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.1,
    "objective": "multi:softprob",
    "num_class": NUM_CLASSES,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "tree_method": "hist",
    "device": "cuda",
    "max_bin": 256,
    "n_jobs": 8,
    "early_stopping_rounds": None,
    "eval_metric": "mlogloss",
}


def load_split_matrices(
    dataset_name: str,
    schema_entry: dict[str, Any],
    split_path: Path,
    boundary_tie_rids: set[int],
) -> dict[str, Any]:
    """Load X_train, y_train, X_test, y_test (float32) by projecting T05 feature columns only."""
    feature_cols: list[str] = list(schema_entry["feature_cols"])
    assert_no_identifiers(feature_cols)

    sp = pd.read_parquet(split_path)
    present_classes = set(sp["label_6class"].astype(str).unique())
    if present_classes != set(TARGET_CLASSES):
        raise RuntimeError(f"[{dataset_name}] Expected exact 6 classes, got {sorted(present_classes)}")
    if not sp["row_id"].is_unique:
        raise RuntimeError(f"[{dataset_name}] Duplicate row_id in split indices")

    # Verify class_id aligns 1-to-1 with TARGET_CLASSES index
    id_map = sp.drop_duplicates("class_id").set_index("class_id")["label_6class"].astype(str).to_dict()
    for cid, cname in enumerate(TARGET_CLASSES):
        if id_map.get(cid) != cname:
            raise RuntimeError(f"[{dataset_name}] class_id mismatch: id={cid} -> {id_map.get(cid)} vs {cname}")

    train_sp = sp.loc[sp["chrono_split"] == "train"].reset_index(drop=True)
    test_sp = sp.loc[sp["chrono_split"] == "test"].reset_index(drop=True)
    del sp

    n_train = int(len(train_sp))
    n_test = int(len(test_sp))
    n_feat = len(feature_cols)

    X_train = np.empty((n_train, n_feat), dtype=np.float32)
    X_test = np.empty((n_test, n_feat), dtype=np.float32)

    src_dir = PROJECT_ROOT / schema_entry["source_dir"]
    file_order: list[str] = schema_entry["file_order"]

    tr_fidx = train_sp["file_idx"].to_numpy(dtype=np.int8, copy=False)
    tr_frow = train_sp["file_row_idx"].to_numpy(dtype=np.int32, copy=False)
    te_fidx = test_sp["file_idx"].to_numpy(dtype=np.int8, copy=False)
    te_frow = test_sp["file_row_idx"].to_numpy(dtype=np.int32, copy=False)

    for fidx, fname in enumerate(file_order):
        tr_pos = np.flatnonzero(tr_fidx == fidx)
        te_pos = np.flatnonzero(te_fidx == fidx)
        if len(tr_pos) == 0 and len(te_pos) == 0:
            continue
        df = pd.read_parquet(src_dir / fname, columns=feature_cols)
        arr = df.to_numpy(dtype=np.float32, copy=False)
        if len(tr_pos) > 0:
            X_train[tr_pos] = arr[tr_frow[tr_pos]]
        if len(te_pos) > 0:
            X_test[te_pos] = arr[te_frow[te_pos]]
        del df, arr

    y_train = train_sp["class_id"].to_numpy(dtype=np.int32, copy=True)
    y_test = test_sp["class_id"].to_numpy(dtype=np.int32, copy=True)
    test_rids = test_sp["row_id"].to_numpy(dtype=np.int64, copy=True)
    test_is_btie = (
        np.isin(test_rids, list(boundary_tie_rids))
        if boundary_tie_rids
        else np.zeros(n_test, dtype=bool)
    )
    del train_sp, test_sp
    gc.collect()

    return {
        "feature_cols": feature_cols,
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "test_row_ids": test_rids,
        "test_is_btie": test_is_btie,
    }


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    """Compute overall, per-class F1/precision/recall, MCC, FPR, and 6x6 confusion matrix."""
    labels = list(range(NUM_CLASSES))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    acc = float(accuracy_score(y_true, y_pred))
    f1_mac = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    f1_mic = float(f1_score(y_true, y_pred, labels=labels, average="micro", zero_division=0))
    f1_wgt = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    prec_mac = float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    rec_mac = float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred))

    # FPR per agent_behavior.txt: proportion of BENIGN (class 0) predicted as any attack class (!= 0)
    benign_total = int(cm[0].sum())
    benign_fp = int(benign_total - cm[0, 0])
    fpr = float(benign_fp / benign_total) if benign_total > 0 else 0.0

    f1_per = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    prec_per = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    rec_per = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    metrics: dict[str, Any] = {
        "n_eval": int(len(y_true)),
        "accuracy": round(acc, 6),
        "f1_macro": round(f1_mac, 6),
        "f1_micro": round(f1_mic, 6),
        "f1_weighted": round(f1_wgt, 6),
        "precision_macro": round(prec_mac, 6),
        "recall_macro": round(rec_mac, 6),
        "mcc": round(mcc, 6),
        "fpr": round(fpr, 6),
    }
    for cid, cname in enumerate(TARGET_CLASSES):
        key = cname.replace(" ", "_").replace("/", "_")
        metrics[f"f1_{key}"] = round(float(f1_per[cid]), 6)
        metrics[f"precision_{key}"] = round(float(prec_per[cid]), 6)
        metrics[f"recall_{key}"] = round(float(rec_per[cid]), 6)
    return metrics, cm


def stratified_bootstrap_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_class_id: int = 5,
    n_bootstrap: int = BOOTSTRAP_N,
    random_state: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Exact stratified bootstrap 95% CI on test set for target_class F1 and Macro-F1.

    Resampling n_c samples with replacement within each true class c produces a bootstrap
    confusion row distributed identically to Multinomial(n_c, cm[c] / n_c), yielding exact
    stratified bootstrap replicates in O(n_bootstrap * K^2) time without memory blowup.
    """
    labels = list(range(NUM_CLASSES))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    rng = np.random.default_rng(random_state)

    boot_cm = np.zeros((n_bootstrap, NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for c in range(NUM_CLASSES):
        n_c = int(cm[c].sum())
        if n_c == 0:
            continue
        probs = cm[c].astype(np.float64) / float(n_c)
        boot_cm[:, c, :] = rng.multinomial(n_c, probs, size=n_bootstrap)

    tp = np.diagonal(boot_cm, axis1=1, axis2=2).astype(np.float64)  # (B, K)
    row_sum = boot_cm.sum(axis=2).astype(np.float64)  # actual positives per class
    col_sum = boot_cm.sum(axis=1).astype(np.float64)  # predicted positives per class
    denom = row_sum + col_sum
    f1_all = np.where(denom > 0.0, (2.0 * tp) / denom, 0.0)  # (B, K)

    bot_boot = f1_all[:, target_class_id]
    macro_boot = f1_all.mean(axis=1)

    point_per = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    point_bot = float(point_per[target_class_id])
    point_macro = float(point_per.mean())

    return {
        "n_test_target_class": int(cm[target_class_id].sum()),
        "n_bootstrap": int(n_bootstrap),
        "bootstrap_random_state": int(random_state),
        "bot_f1_point": round(point_bot, 6),
        "bot_f1_ci_lower_95": round(float(np.percentile(bot_boot, 2.5)), 6),
        "bot_f1_ci_upper_95": round(float(np.percentile(bot_boot, 97.5)), 6),
        "bot_f1_boot_mean": round(float(bot_boot.mean()), 6),
        "bot_f1_boot_std": round(float(bot_boot.std(ddof=1)), 6),
        "macro_f1_point": round(point_macro, 6),
        "macro_f1_ci_lower_95": round(float(np.percentile(macro_boot, 2.5)), 6),
        "macro_f1_ci_upper_95": round(float(np.percentile(macro_boot, 97.5)), 6),
    }


def _train_and_eval_dataset(
    dataset_name: str,
    ds_slug: str,
    schema_entry: dict[str, Any],
    split_path: Path,
    boundary_tie_rids: set[int],
    models_dir: Path,
    preds_dir: Path,
) -> dict[str, Any]:
    """Train 5 XGBoost models (seeds 42..46), evaluate full test & no-boundary-tie test."""
    data = load_split_matrices(dataset_name, schema_entry, split_path, boundary_tie_rids)
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    test_is_btie = data["test_is_btie"]
    keep_no_btie = ~test_is_btie
    n_btie_test = int(test_is_btie.sum())

    per_seed_rows: list[dict[str, Any]] = []
    boot_rows: list[dict[str, Any]] = []
    sens_per_seed: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    cms: dict[str, list[list[int]]] = {}
    effective_device = XGB_PARAMS["device"]

    for seed in SEEDS:
        set_seed(seed)
        params = dict(XGB_PARAMS)
        params["random_state"] = seed
        if params["early_stopping_rounds"] is None:
            params.pop("early_stopping_rounds")

        t_fit0 = time.perf_counter()
        try:
            model = xgb.XGBClassifier(**params)
            model.fit(X_train, y_train)
        except xgb.core.XGBoostError:
            params["device"] = "cpu"
            effective_device = "cpu"
            model = xgb.XGBClassifier(**params)
            model.fit(X_train, y_train)
        fit_sec = round(time.perf_counter() - t_fit0, 2)

        # Save compact UBJSON model under data/processed/t10_aux/models/
        model_path = models_dir / f"xgb_{ds_slug}_seed{seed}.ubj"
        model.save_model(model_path)

        # Predict test probabilities on CPU to avoid device mismatch overhead
        t_pred0 = time.perf_counter()
        model.set_params(device="cpu")
        test_proba = model.predict_proba(X_test).astype(np.float32, copy=False)
        pred_sec = round(time.perf_counter() - t_pred0, 2)

        pred_path = preds_dir / f"xgb_{ds_slug}_seed{seed}_test_proba.npy"
        np.save(pred_path, test_proba)

        y_pred = np.argmax(test_proba, axis=1).astype(np.int32)
        full_metrics, cm = compute_classification_metrics(y_test, y_pred)
        cms[f"seed_{seed}"] = cm.tolist()

        # Stratified bootstrap 95% CI for Bot F1 & Macro-F1
        boot = stratified_bootstrap_f1_ci(
            y_test,
            y_pred,
            target_class_id=TARGET_CLASSES.index("Bot"),
            n_bootstrap=BOOTSTRAP_N,
            random_state=BOOTSTRAP_SEED,
        )
        boot_rows.append({"dataset": dataset_name, "seed": seed, **boot})

        # Sensitivity check: test set excluding boundary_tie_rows.parquet
        nbt_metrics, _ = compute_classification_metrics(y_test[keep_no_btie], y_pred[keep_no_btie])
        sens_per_seed.append(
            {
                "seed": seed,
                "full": full_metrics,
                "no_btie": nbt_metrics,
            }
        )

        per_seed_rows.append(
            {
                "dataset": dataset_name,
                "seed": seed,
                "device": effective_device,
                "fit_sec": fit_sec,
                "pred_sec": pred_sec,
                **full_metrics,
            }
        )

        for p, kind in ((model_path, "model_ubj"), (pred_path, "test_proba_npy")):
            manifest_rows.append(
                {
                    "dataset": dataset_name,
                    "seed": seed,
                    "kind": kind,
                    "path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "size_bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
            )

        del model, test_proba, y_pred
        gc.collect()

    # Summarize 5 seeds (mean ± std)
    metric_keys = [
        "accuracy",
        "f1_macro",
        "f1_micro",
        "f1_weighted",
        "precision_macro",
        "recall_macro",
        "mcc",
        "fpr",
    ] + [f"f1_{c.replace(' ', '_').replace('/', '_')}" for c in TARGET_CLASSES]

    summary_row: dict[str, Any] = {
        "dataset": dataset_name,
        "n_seeds": len(SEEDS),
        "n_features": len(data["feature_cols"]),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "device": effective_device,
    }
    for mk in metric_keys:
        vals = np.array([r[mk] for r in per_seed_rows], dtype=np.float64)
        mean_v = float(vals.mean())
        std_v = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        summary_row[f"{mk}_mean"] = round(mean_v, 6)
        summary_row[f"{mk}_std"] = round(std_v, 6)

    # Summarize boundary_tie sensitivity (mean across 5 seeds before/after + delta_pp)
    sens_keys = ["f1_macro", "f1_micro", "f1_weighted"] + [
        f"f1_{c.replace(' ', '_').replace('/', '_')}" for c in TARGET_CLASSES
    ]
    sens_rows: list[dict[str, Any]] = []
    for sk in sens_keys:
        bef = float(np.mean([s["full"][sk] for s in sens_per_seed]))
        aft = float(np.mean([s["no_btie"][sk] for s in sens_per_seed]))
        delta_pp = (aft - bef) * 100.0
        sens_rows.append(
            {
                "dataset": dataset_name,
                "metric": sk,
                "n_test_before": int(len(y_test)),
                "n_test_removed_btie": n_btie_test,
                "n_test_after": int(keep_no_btie.sum()),
                "before_mean_5seeds": round(bef, 6),
                "after_mean_5seeds": round(aft, 6),
                "delta_pp": round(delta_pp, 4),
            }
        )

    # Diagnostic breakdown of Bot predictions on seed 42 for time-shift explanation
    cm42 = np.array(cms["seed_42"], dtype=np.int64)
    bot_id = TARGET_CLASSES.index("Bot")
    bot_row = cm42[bot_id]
    bot_col = cm42[:, bot_id]
    bot_diag = {
        "n_test_bot": int(bot_row.sum()),
        "tp": int(bot_row[bot_id]),
        "fn": int(bot_row.sum() - bot_row[bot_id]),
        "fp": int(bot_col.sum() - bot_row[bot_id]),
        "true_bot_predicted_as": {TARGET_CLASSES[j]: int(bot_row[j]) for j in range(NUM_CLASSES) if bot_row[j] > 0},
        "false_positives_from": {
            TARGET_CLASSES[i]: int(cm42[i, bot_id])
            for i in range(NUM_CLASSES)
            if i != bot_id and cm42[i, bot_id] > 0
        },
        "seed42_precision": per_seed_rows[0]["precision_Bot"],
        "seed42_recall": per_seed_rows[0]["recall_Bot"],
        "seed42_f1": per_seed_rows[0]["f1_Bot"],
    }

    del X_train, y_train, X_test, y_test, data
    gc.collect()

    return {
        "dataset": dataset_name,
        "device": effective_device,
        "per_seed_rows": per_seed_rows,
        "summary_row": summary_row,
        "boot_rows": boot_rows,
        "sens_rows": sens_rows,
        "manifest_rows": manifest_rows,
        "confusion_matrices": cms,
        "bot_diag": bot_diag,
    }


def write_report(
    results_dir: Path,
    cic_res: dict[str, Any],
    lyc_res: dict[str, Any],
    disk_and_ram: dict[str, Any],
    artifact_hashes: dict[str, str],
) -> Path:
    def _fmt_ms(row: dict[str, Any], key: str) -> str:
        return f"{row[f'{key}_mean']*100:.2f}% ± {row[f'{key}_std']*100:.2f}%"

    def _sens_tbl(rows: list[dict[str, Any]]) -> str:
        return "\n".join(
            f"| `{r['metric']}` | {r['before_mean_5seeds']*100:.4f}% | "
            f"{r['after_mean_5seeds']*100:.4f}% | {r['delta_pp']:+.4f} pp |"
            for r in rows
        )

    c_sum = cic_res["summary_row"]
    l_sum = lyc_res["summary_row"]
    c_b42 = cic_res["boot_rows"][0]
    l_b42 = lyc_res["boot_rows"][0]
    c_bd = cic_res["bot_diag"]
    l_bd = lyc_res["bot_diag"]

    md = f"""# Báo cáo huấn luyện XGBoost baseline (5 seed) — T10 (`SHOR-11`, CHECKPOINT)

- **Thời điểm chạy**: `{now_vn_iso()}`
- **Phạm vi dữ liệu & split**:
  - Đúng **6 nhóm đích sau T06** (không Heartbleed, **chưa loại appendices** — baseline T10; loại appendices là của T15).
  - Dùng nguyên bảng chỉ mục T08 (`cic_split_indices.parquet=388253a4`, `lycos_split_indices.parquet=78796bde`), không chia lại.
  - Đặc trưng baseline T05: **70** đặc trưng CIC-IDS2017 / **73** đặc trưng LYCOS-IDS2017 (0 cột định danh/Timestamp/nhãn).
- **Cấu hình XGBoost cố định (không dùng tập test để chọn siêu tham số hay early stopping)**:
  - Phiên bản: `xgboost {xgb.__version__}`
  - Siêu tham số: `n_estimators={XGB_PARAMS['n_estimators']}`, `max_depth={XGB_PARAMS['max_depth']}`, `learning_rate={XGB_PARAMS['learning_rate']}`, `objective={XGB_PARAMS['objective']}`, `subsample={XGB_PARAMS['subsample']}`, `colsample_bytree={XGB_PARAMS['colsample_bytree']}`, `tree_method={XGB_PARAMS['tree_method']}`, `device={cic_res['device']}`, `max_bin={XGB_PARAMS['max_bin']}`, `n_jobs={XGB_PARAMS['n_jobs']}`, `early_stopping_rounds=None`.
  - Danh sách 5 seed cố định: `{SEEDS}` (lưu ý: với `subsample=1.0` và `colsample_bytree=1.0` theo mặc định ticket, `hist` cho kết quả rất ổn định/gần như tất định giữa các seed).

## 1. Kết quả 5 seed (`mean ± std`, đơn vị %)

| Bộ dữ liệu | F1 Macro | F1 Micro (=Acc) | F1 Weighted | MCC | FPR | Benign | DoS/DDoS | PortScan | Brute Force | Web Attack | Bot |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CIC-IDS2017** | **{_fmt_ms(c_sum, 'f1_macro')}** | {_fmt_ms(c_sum, 'f1_micro')} | {_fmt_ms(c_sum, 'f1_weighted')} | {_fmt_ms(c_sum, 'mcc')} | {_fmt_ms(c_sum, 'fpr')} | {_fmt_ms(c_sum, 'f1_Benign')} | {_fmt_ms(c_sum, 'f1_DoS_DDoS')} | {_fmt_ms(c_sum, 'f1_PortScan')} | {_fmt_ms(c_sum, 'f1_Brute_Force')} | {_fmt_ms(c_sum, 'f1_Web_Attack')} | **{_fmt_ms(c_sum, 'f1_Bot')}** |
| **LYCOS-IDS2017** | **{_fmt_ms(l_sum, 'f1_macro')}** | {_fmt_ms(l_sum, 'f1_micro')} | {_fmt_ms(l_sum, 'f1_weighted')} | {_fmt_ms(l_sum, 'mcc')} | {_fmt_ms(l_sum, 'fpr')} | {_fmt_ms(l_sum, 'f1_Benign')} | {_fmt_ms(l_sum, 'f1_DoS_DDoS')} | {_fmt_ms(l_sum, 'f1_PortScan')} | {_fmt_ms(l_sum, 'f1_Brute_Force')} | {_fmt_ms(l_sum, 'f1_Web_Attack')} | **{_fmt_ms(l_sum, 'f1_Bot')}** |

## 2. Bootstrap 95% CI cho F1 lớp `Bot` (Stratified Bootstrap, `n={BOOTSTRAP_N}`, `random_state={BOOTSTRAP_SEED}`)

| Bộ dữ liệu | `n_test` lớp `Bot` | Point Estimate (`Bot` F1) | 95% CI Lower | 95% CI Upper | Độ rộng CI (pp) | Macro-F1 95% CI |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **CIC-IDS2017** (seed 42) | {c_b42['n_test_target_class']:,} | **{c_b42['bot_f1_point']*100:.2f}%** | {c_b42['bot_f1_ci_lower_95']*100:.2f}% | {c_b42['bot_f1_ci_upper_95']*100:.2f}% | {(c_b42['bot_f1_ci_upper_95'] - c_b42['bot_f1_ci_lower_95'])*100:.2f} pp | `[{c_b42['macro_f1_ci_lower_95']*100:.2f}%, {c_b42['macro_f1_ci_upper_95']*100:.2f}%]` |
| **LYCOS-IDS2017** (seed 42) | {l_b42['n_test_target_class']:,} | **{l_b42['bot_f1_point']*100:.2f}%** | {l_b42['bot_f1_ci_lower_95']*100:.2f}% | {l_b42['bot_f1_ci_upper_95']*100:.2f}% | {(l_b42['bot_f1_ci_upper_95'] - l_b42['bot_f1_ci_lower_95'])*100:.2f} pp | `[{l_b42['macro_f1_ci_lower_95']*100:.2f}%, {l_b42['macro_f1_ci_upper_95']*100:.2f}%]` |

*(Kết quả bootstrap đầy đủ cho cả 5 seed lưu tại `results/T10/bot_bootstrap_ci.csv`, `sha256={artifact_hashes['bot_bootstrap_ci.csv'][:8]}`.)*

## 3. Sensitivity check `boundary_tie` (dùng `boundary_tie_rows.parquet`, `sha256=61d3a2ad`)
- Tổng `boundary_tie_rows.parquet` gồm **52,018** dòng CIC (`35,110` ở train + **`16,908`** ở test) và **0** dòng LYCOS.
- Khi loại đúng **`16,908`** dòng cùng phút biên khỏi tập test CIC (`503,991 -> 487,083` mẫu test) trên cùng 5 mô hình đã huấn luyện:

### CIC-IDS2017 (`503,991 -> 487,083` mẫu test; loại 16,908 dòng test trong 52,018 `boundary_tie_rows.parquet`)
| Chỉ số | Trước loại biên | Sau loại biên | Chênh lệch (`delta_pp`) |
| :--- | ---: | ---: | ---: |
{_sens_tbl(cic_res['sens_rows'])}

### LYCOS-IDS2017 (`367,500 -> 367,500` mẫu test; `0` dòng biên)
- `0` dòng thuộc `boundary_tie_rows.parquet` → mọi chỉ số **bất biến (`0.0000 pp`)**.

## 4. Giải thích hiện tượng dịch chuyển thời gian `CIC Bot time-shift`
- Ở `T09` (`SHOR-10`), ta phát hiện **100% TCP appendices của lớp `Bot` trên CIC-IDS2017 (`728/728` luồng)** tập trung hoàn toàn ở nửa đầu thời gian — tức **tập train (`728/1,564 = 46.55%`)**, trong khi **tập test (`0/392 = 0.00%`)** không có bất kỳ luồng appendix nào.
- Ngược lại, trên **LYCOS-IDS2017**, cả tập train (`0/588 = 0.00%`) lẫn tập test (`0/147 = 0.00%`) của lớp `Bot` đều có `0%` appendices.
- **Tác động đo được trên tập test ở T10 (seed 42)**:
  - **CIC-IDS2017 `Bot` (`n_test = 392`)**: `Precision = {c_bd['seed42_precision']*100:.2f}%`, `Recall = {c_bd['seed42_recall']*100:.2f}%`, **`F1 = {c_bd['seed42_f1']*100:.2f}%`** (`TP = {c_bd['tp']}`, `FN = {c_bd['fn']}`, `FP = {c_bd['fp']}`; phân bố dự đoán trên `Bot` thật: `{c_bd['true_bot_predicted_as']}`; báo động giả thành `Bot` từ các lớp khác: `{c_bd['false_positives_from']}`).
  - **LYCOS-IDS2017 `Bot` (`n_test = 147`)**: `Precision = {l_bd['seed42_precision']*100:.2f}%`, `Recall = {l_bd['seed42_recall']*100:.2f}%`, **`F1 = {l_bd['seed42_f1']*100:.2f}%`** (`TP = {l_bd['tp']}`, `FN = {l_bd['fn']}`, `FP = {l_bd['fp']}`; phân bố dự đoán trên `Bot` thật: `{l_bd['true_bot_predicted_as']}`; báo động giả thành `Bot`: `{l_bd['false_positives_from']}`).
- **Cơ chế ảnh hưởng**: Vì gần một nửa mẫu `Bot` huấn luyện trên CIC (`46.55%`) là các luồng teardown cực ngắn (`tot_pkts <= 4`, `ACK=1`, `PSH=0`, `<=64B`) — một phân bố hoàn toàn vắng mặt trong tập test `Bot` (`0.00%`) — mô hình cây trên CIC buộc phải chia công suất tách nút giữa hai chế độ khác hẳn nhau (luồng Bot thực `>=5` gói có `PSH=1` vs luồng appendix `2` gói `ACK=1`). Hệ quả là: (i) bất kỳ quy tắc đường tắt nào bám vào các luồng appendix `Bot` trong train đều **không khái quát được** sang tập test `Bot`, và (ii) các luồng `Benign` appendix trong test lại dễ bị kích hoạt nhầm hoặc ngược lại các luồng `Bot` thực trong test dễ bị bỏ sót sang `Benign`. Đồng thời trên LYCOS, mặc dù `Bot` không bị ô nhiễm bởi appendices (`0%`), tập test `Bot` chỉ có `147` mẫu nên vẫn cần đọc cùng khoảng tin cậy bootstrap 95% (`[{l_b42['bot_f1_ci_lower_95']*100:.2f}%, {l_b42['bot_f1_ci_upper_95']*100:.2f}%]`).

## 5. Tài nguyên, ngân sách đĩa & Hash bằng chứng
- RAM đỉnh (`PeakWorkingSetSize`): **{disk_and_ram['peak_ram_mb']} MiB**
- Dung lượng `data/processed/t10_aux/` (10 mô hình `.ubj` + 10 dự đoán test `.npy`): **{disk_and_ram['t10_aux_mb']} MiB**
- Dung lượng `results/T10/`: **{disk_and_ram['results_t10_mb']} MiB**
- `data/raw` = **{disk_and_ram['data_raw_gb']} GB**, `data/processed` = **{disk_and_ram['data_processed_gb']} GB**, tổng = **{disk_and_ram['total_data_gb']} GB** (`<= 10 GB`: `{disk_and_ram['within_10gb_budget']}`)
- Dung lượng trống ổ `D:`: **{disk_and_ram['disk_free_gb']} GB** (`>= 20 GB`: `{disk_and_ram['above_20gb_floor']}`)
- **Hash bằng chứng (`results/T10/`)**:
  - `metrics_per_seed.csv`: `{artifact_hashes['metrics_per_seed.csv'][:8]}`
  - `metrics_summary_5seeds.csv`: `{artifact_hashes['metrics_summary_5seeds.csv'][:8]}`
  - `bot_bootstrap_ci.csv`: `{artifact_hashes['bot_bootstrap_ci.csv'][:8]}`
  - `boundary_tie_sensitivity.csv`: `{artifact_hashes['boundary_tie_sensitivity.csv'][:8]}`
  - `confusion_matrices.json`: `{artifact_hashes['confusion_matrices.json'][:8]}`
  - `models_manifest.csv`: `{artifact_hashes['models_manifest.csv'][:8]}`

## 6. CHECKPOINT chờ duyệt
- Dừng tại trạng thái `In Progress` chờ người dùng duyệt bảng kết quả 5 seed, bootstrap 95% CI cho `Bot` F1, và sensitivity check `boundary_tie` trước khi chuyển `SHOR-11` sang `Done`.
"""
    rp = results_dir / "t10_report.md"
    rp.write_text(md, encoding="utf-8")
    return rp


def main() -> None:
    tmp_dir = PROJECT_ROOT / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)

    results_dir = PROJECT_ROOT / "results" / "T10"
    aux_dir = PROJECT_ROOT / "data" / "processed" / "t10_aux"
    models_dir = aux_dir / "models"
    preds_dir = aux_dir / "preds"
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    schema = json.loads((PROJECT_ROOT / "results" / "T05" / "feature_schema.json").read_text(encoding="utf-8"))

    # Load saved boundary_tie_rows.parquet (do NOT recompute)
    btie_path = PROJECT_ROOT / "data" / "processed" / "t08_split" / "boundary_tie_rows.parquet"
    btie_df = pd.read_parquet(btie_path, columns=["dataset", "row_id"])
    cic_btie_rids = set(btie_df.loc[btie_df["dataset"] == "CIC-IDS2017", "row_id"].tolist())
    lyc_btie_rids = set(btie_df.loc[btie_df["dataset"] == "LYCOS-IDS2017", "row_id"].tolist())
    del btie_df

    cic_res = _train_and_eval_dataset(
        "CIC-IDS2017",
        "cic",
        schema["CIC-IDS2017"],
        PROJECT_ROOT / "data" / "processed" / "t08_split" / "cic_split_indices.parquet",
        cic_btie_rids,
        models_dir,
        preds_dir,
    )
    lyc_res = _train_and_eval_dataset(
        "LYCOS-IDS2017",
        "lycos",
        schema["LYCOS-IDS2017"],
        PROJECT_ROOT / "data" / "processed" / "t08_split" / "lycos_split_indices.parquet",
        lyc_btie_rids,
        models_dir,
        preds_dir,
    )

    # Write CSV & JSON artifacts under results/T10/
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    p_seed = results_dir / "metrics_per_seed.csv"
    _write_csv(p_seed, cic_res["per_seed_rows"] + lyc_res["per_seed_rows"])

    p_sum = results_dir / "metrics_summary_5seeds.csv"
    _write_csv(p_sum, [cic_res["summary_row"], lyc_res["summary_row"]])

    p_boot = results_dir / "bot_bootstrap_ci.csv"
    _write_csv(p_boot, cic_res["boot_rows"] + lyc_res["boot_rows"])

    p_sens = results_dir / "boundary_tie_sensitivity.csv"
    _write_csv(p_sens, cic_res["sens_rows"] + lyc_res["sens_rows"])

    p_man = results_dir / "models_manifest.csv"
    _write_csv(p_man, cic_res["manifest_rows"] + lyc_res["manifest_rows"])

    p_cm = results_dir / "confusion_matrices.json"
    p_cm.write_text(
        json.dumps(
            {
                "labels": list(TARGET_CLASSES),
                "CIC-IDS2017": cic_res["confusion_matrices"],
                "LYCOS-IDS2017": lyc_res["confusion_matrices"],
                "bot_diagnostics": {
                    "CIC-IDS2017": cic_res["bot_diag"],
                    "LYCOS-IDS2017": lyc_res["bot_diag"],
                },
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    artifact_hashes = {
        "metrics_per_seed.csv": sha256_file(p_seed),
        "metrics_summary_5seeds.csv": sha256_file(p_sum),
        "bot_bootstrap_ci.csv": sha256_file(p_boot),
        "boundary_tie_sensitivity.csv": sha256_file(p_sens),
        "confusion_matrices.json": sha256_file(p_cm),
        "models_manifest.csv": sha256_file(p_man),
    }

    raw_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data" / "raw") / (1024**3), 3)
    proc_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data" / "processed") / (1024**3), 3)
    total_gb = round(raw_gb + proc_gb, 3)
    aux_mb = round(get_dir_size_bytes(aux_dir) / (1024**2), 2)
    res_mb = round(get_dir_size_bytes(results_dir) / (1024**2), 3)
    free_gb = get_free_gb()
    peak_ram_mb = get_peak_ram_mb()
    disk_and_ram = {
        "t10_aux_mb": aux_mb,
        "results_t10_mb": res_mb,
        "data_raw_gb": raw_gb,
        "data_processed_gb": proc_gb,
        "total_data_gb": total_gb,
        "within_10gb_budget": total_gb <= MAX_TOTAL_DATA_GB,
        "disk_free_gb": free_gb,
        "above_20gb_floor": free_gb >= MIN_FREE_DISK_GB,
        "peak_ram_mb": peak_ram_mb,
    }

    p_rep = write_report(results_dir, cic_res, lyc_res, disk_and_ram, artifact_hashes)
    artifact_hashes["t10_report.md"] = sha256_file(p_rep)
    dur_sec = round(time.perf_counter() - t0, 2)

    save_run_config(
        output_dir=results_dir,
        ticket="SHOR-11/T10",
        seed=SEEDS[0],
        params={
            "xgboost_version": xgb.__version__,
            "seeds": SEEDS,
            "hyperparameters": {**XGB_PARAMS, "effective_device_cic": cic_res["device"], "effective_device_lycos": lyc_res["device"]},
            "bootstrap": {
                "method": "stratified_exact_multinomial",
                "n_bootstrap": BOOTSTRAP_N,
                "random_state": BOOTSTRAP_SEED,
            },
            "test_used_for_tuning_or_early_stopping": False,
            "appendices_removed": False,
            "boundary_tie_file": "data/processed/t08_split/boundary_tie_rows.parquet",
        },
        extra={
            "duration_sec": dur_sec,
            "disk_and_ram": disk_and_ram,
            "cic_summary": cic_res["summary_row"],
            "lycos_summary": lyc_res["summary_row"],
            "cic_bot_ci_seed42": cic_res["boot_rows"][0],
            "lycos_bot_ci_seed42": lyc_res["boot_rows"][0],
            "artifact_hashes": artifact_hashes,
        },
    )

    print(
        json.dumps(
            {
                "duration_sec": dur_sec,
                "disk_and_ram": disk_and_ram,
                "cic_summary": cic_res["summary_row"],
                "lycos_summary": lyc_res["summary_row"],
                "cic_bot_ci_seed42": cic_res["boot_rows"][0],
                "lycos_bot_ci_seed42": lyc_res["boot_rows"][0],
                "artifact_sha256": {k: v[:8] for k, v in artifact_hashes.items()},
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
