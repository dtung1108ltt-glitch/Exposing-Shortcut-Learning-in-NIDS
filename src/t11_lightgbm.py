"""T11 (SHOR-12): Stabilized baseline LightGBM training on CIC-IDS2017 & LYCOS-IDS2017 (5 seeds 42..46).

- Uses exact finalized T08 6-class chronological split (no re-splitting, zero Heartbleed).
- Uses baseline T05 feature matrices (70 CIC / 73 LYCOS features, appendices NOT removed).
- Keeps all 4 SHOR-12 ticket hyperparameters 100% unchanged:
  num_leaves=31, learning_rate=0.05, n_estimators=400, boosting_type='gbdt'.
- Adds 3 user-approved numerical stability guards (DECISION commentId=10034 & 10035) after
  DISCREPANCY-T11-LGB-MULTICLASS-EXPLOSION (archived intact in results/T11_default_unstable/):
  reg_lambda=1.0, max_delta_step=1.0, min_sum_hessian_in_leaf=1.0.
- Stratified bootstrap 95% CI (n=1,000, random_state=42) for Bot F1 and Macro-F1.
- Boundary-tie test sensitivity check using data/processed/t08_split/boundary_tie_rows.parquet.
- Direct 3-way comparison table: XGBoost (T10) | LightGBM default unstable | LightGBM stabilized.
- Saves models (.txt) and test probabilities (.npy) under data/processed/t11_aux/ (no matrix copy).
"""

from __future__ import annotations

import csv
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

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

STABILITY_CONFIG: dict[str, Any] = {
    "reg_lambda": 1.0,
    "max_delta_step": 1.0,
    "min_sum_hessian_in_leaf": 1.0,
}

STABILITY_RATIONALE = (
    "Approved at SHOR-12 CHECKPOINT (Jira commentId=10034, 10035) to resolve "
    "DISCREPANCY-T11-LGB-MULTICLASS-EXPLOSION (results/T11_default_unstable/discrepancy_lgb_explosion.json "
    "4ba9065f): LightGBM 4.7.0 defaults (reg_lambda=0.0, max_delta_step=0.0, min_sum_hessian_in_leaf=1e-3) "
    "caused Newton-step leaf explosion up to +/-3.22e7 on 10/10 models and early overflow stops on 2/10 models. "
    "Adding reg_lambda=1.0 and min_sum_hessian_in_leaf=1.0 aligns regularization with XGBoost defaults, while "
    "max_delta_step=1.0 bounds each leaf update without altering any of the 4 ticket hyperparameters "
    "(num_leaves=31, learning_rate=0.05, n_estimators=400, boosting_type=gbdt)."
)

LGB_PARAMS: dict[str, Any] = {
    "num_leaves": 31,
    "learning_rate": 0.05,
    "n_estimators": 400,
    "boosting_type": "gbdt",
    "objective": "multiclass",
    "num_class": NUM_CLASSES,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": STABILITY_CONFIG["reg_lambda"],
    "max_delta_step": STABILITY_CONFIG["max_delta_step"],
    "min_sum_hessian_in_leaf": STABILITY_CONFIG["min_sum_hessian_in_leaf"],
    "device": "cpu",
    "n_jobs": 16,
    "force_col_wise": True,
    "deterministic": True,
    "early_stopping_rounds": None,
    "verbose": -1,
}


def _audit_booster_leaves(booster: lgb.Booster, dataset_name: str, seed: int) -> dict[str, Any]:
    """Audit tree count and leaf magnitudes on training-only booster weights."""
    df = booster.trees_to_dataframe()
    leaves = df.loc[df["split_feature"].isna(), "value"].to_numpy(dtype=np.float64)
    n_trees = int(booster.num_trees())
    expected_trees = int(LGB_PARAMS["n_estimators"] * NUM_CLASSES)
    return {
        "dataset": dataset_name,
        "seed": seed,
        "num_trees_built": n_trees,
        "expected_trees": expected_trees,
        "completed_all_rounds": n_trees == expected_trees,
        "n_leaves_total": int(len(leaves)),
        "min_leaf": round(float(np.nanmin(leaves)), 6),
        "max_leaf": round(float(np.nanmax(leaves)), 6),
        "n_abs_gt_50": int((np.abs(leaves) > 50.0).sum()),
        "n_nan": int(np.isnan(leaves).sum()),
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
    """Train 5 stabilized LightGBM models (seeds 42..46), evaluate full test & no-boundary-tie test."""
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
    leaf_audits: list[dict[str, Any]] = []
    cms: dict[str, list[list[int]]] = {}

    for seed in SEEDS:
        set_seed(seed)
        params = dict(LGB_PARAMS)
        params.pop("early_stopping_rounds")
        params["random_state"] = seed
        params["data_random_seed"] = seed
        params["feature_fraction_seed"] = seed
        params["bagging_seed"] = seed

        t_fit0 = time.perf_counter()
        model = lgb.LGBMClassifier(**params)
        model.fit(X_train, y_train)
        fit_sec = round(time.perf_counter() - t_fit0, 2)

        model_path = models_dir / f"lgb_{ds_slug}_seed{seed}.txt"
        model.booster_.save_model(str(model_path))
        leaf_audits.append(_audit_booster_leaves(model.booster_, dataset_name, seed))

        t_pred0 = time.perf_counter()
        test_proba = model.predict_proba(X_test).astype(np.float32, copy=False)
        pred_sec = round(time.perf_counter() - t_pred0, 2)

        pred_path = preds_dir / f"lgb_{ds_slug}_seed{seed}_test_proba.npy"
        np.save(pred_path, test_proba)

        y_pred = np.argmax(test_proba, axis=1).astype(np.int32)
        full_metrics, cm = compute_classification_metrics(y_test, y_pred)
        cms[f"seed_{seed}"] = cm.tolist()

        boot = stratified_bootstrap_f1_ci(
            y_test,
            y_pred,
            target_class_id=TARGET_CLASSES.index("Bot"),
            n_bootstrap=BOOTSTRAP_N,
            random_state=BOOTSTRAP_SEED,
        )
        boot_rows.append({"dataset": dataset_name, "seed": seed, **boot})

        nbt_metrics, _ = compute_classification_metrics(y_test[keep_no_btie], y_pred[keep_no_btie])
        sens_per_seed.append({"seed": seed, "full": full_metrics, "no_btie": nbt_metrics})

        per_seed_rows.append(
            {
                "dataset": dataset_name,
                "seed": seed,
                "device": LGB_PARAMS["device"],
                "fit_sec": fit_sec,
                "pred_sec": pred_sec,
                **full_metrics,
            }
        )

        for p, kind in ((model_path, "model_txt"), (pred_path, "test_proba_npy")):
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
        "device": LGB_PARAMS["device"],
    }
    for mk in metric_keys:
        vals = np.array([r[mk] for r in per_seed_rows], dtype=np.float64)
        summary_row[f"{mk}_mean"] = round(float(vals.mean()), 6)
        summary_row[f"{mk}_std"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 6)

    sens_keys = ["f1_macro", "f1_micro", "f1_weighted"] + [
        f"f1_{c.replace(' ', '_').replace('/', '_')}" for c in TARGET_CLASSES
    ]
    sens_rows: list[dict[str, Any]] = []
    for sk in sens_keys:
        bef = float(np.mean([s["full"][sk] for s in sens_per_seed]))
        aft = float(np.mean([s["no_btie"][sk] for s in sens_per_seed]))
        sens_rows.append(
            {
                "dataset": dataset_name,
                "metric": sk,
                "n_test_before": int(len(y_test)),
                "n_test_removed_btie": n_btie_test,
                "n_test_after": int(keep_no_btie.sum()),
                "before_mean_5seeds": round(bef, 6),
                "after_mean_5seeds": round(aft, 6),
                "delta_pp": round((aft - bef) * 100.0, 4),
            }
        )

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
        "per_seed_rows": per_seed_rows,
        "summary_row": summary_row,
        "boot_rows": boot_rows,
        "sens_rows": sens_rows,
        "manifest_rows": manifest_rows,
        "leaf_audits": leaf_audits,
        "confusion_matrices": cms,
        "bot_diag": bot_diag,
    }


def build_comparisons(
    lgb_cic: dict[str, Any],
    lgb_lyc: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build both 2-way (XGB vs LGB_stable) and 3-way (XGB | LGB_unstable | LGB_stable) tables."""
    with (PROJECT_ROOT / "results" / "T10" / "metrics_summary_5seeds.csv").open("r", encoding="utf-8", newline="") as f:
        xgb_sum = {r["dataset"]: r for r in csv.DictReader(f)}
    with (PROJECT_ROOT / "results" / "T10" / "bot_bootstrap_ci.csv").open("r", encoding="utf-8", newline="") as f:
        xgb_boot = {r["dataset"]: r for r in csv.DictReader(f) if int(r["seed"]) == 42}

    unst_dir = PROJECT_ROOT / "results" / "T11_default_unstable"
    with (unst_dir / "metrics_summary_5seeds.csv").open("r", encoding="utf-8", newline="") as f:
        unst_sum = {r["dataset"]: r for r in csv.DictReader(f)}
    with (unst_dir / "bot_bootstrap_ci.csv").open("r", encoding="utf-8", newline="") as f:
        unst_boot = {r["dataset"]: r for r in csv.DictReader(f) if int(r["seed"]) == 42}

    compare_metrics = [
        ("f1_macro", "higher"),
        ("f1_micro", "higher"),
        ("f1_weighted", "higher"),
        ("mcc", "higher"),
        ("fpr", "lower"),
        ("f1_Benign", "higher"),
        ("f1_DoS_DDoS", "higher"),
        ("f1_PortScan", "higher"),
        ("f1_Brute_Force", "higher"),
        ("f1_Web_Attack", "higher"),
        ("f1_Bot", "higher"),
    ]

    two_way: list[dict[str, Any]] = []
    three_way: list[dict[str, Any]] = []
    for ds_name, lgb_res in (("CIC-IDS2017", lgb_cic), ("LYCOS-IDS2017", lgb_lyc)):
        xs = xgb_sum[ds_name]
        us = unst_sum[ds_name]
        ls = lgb_res["summary_row"]
        for mk, pref in compare_metrics:
            xv, xstd = float(xs[f"{mk}_mean"]), float(xs[f"{mk}_std"])
            uv, ustd = float(us[f"{mk}_mean"]), float(us[f"{mk}_std"])
            lv, lstd = float(ls[f"{mk}_mean"]), float(ls[f"{mk}_std"])
            diff_xgb_pp = (lv - xv) * 100.0
            diff_unst_pp = (lv - uv) * 100.0
            if abs(diff_xgb_pp) < 1e-6:
                winner = "tie"
            elif (pref == "higher" and lv > xv) or (pref == "lower" and lv < xv):
                winner = "LightGBM"
            else:
                winner = "XGBoost"
            two_way.append(
                {
                    "dataset": ds_name,
                    "metric": mk,
                    "xgb_mean": round(xv, 6),
                    "xgb_std": round(xstd, 6),
                    "lgb_mean": round(lv, 6),
                    "lgb_std": round(lstd, 6),
                    "lgb_minus_xgb_pp": round(diff_xgb_pp, 4),
                    "better_model": winner,
                }
            )
            three_way.append(
                {
                    "dataset": ds_name,
                    "metric": mk,
                    "xgb_t10_mean": round(xv, 6),
                    "xgb_t10_std": round(xstd, 6),
                    "lgb_unstable_mean": round(uv, 6),
                    "lgb_unstable_std": round(ustd, 6),
                    "lgb_stable_mean": round(lv, 6),
                    "lgb_stable_std": round(lstd, 6),
                    "stable_minus_xgb_pp": round(diff_xgb_pp, 4),
                    "stable_minus_unstable_pp": round(diff_unst_pp, 4),
                    "better_xgb_vs_stable": winner,
                }
            )
        xb = xgb_boot[ds_name]
        ub = unst_boot[ds_name]
        lb = lgb_res["boot_rows"][0]
        x_ci = f"[{float(xb['bot_f1_ci_lower_95'])*100:.2f}%, {float(xb['bot_f1_ci_upper_95'])*100:.2f}%]"
        u_ci = f"[{float(ub['bot_f1_ci_lower_95'])*100:.2f}%, {float(ub['bot_f1_ci_upper_95'])*100:.2f}%]"
        l_ci = f"[{lb['bot_f1_ci_lower_95']*100:.2f}%, {lb['bot_f1_ci_upper_95']*100:.2f}%]"
        w_bot = (
            "LightGBM"
            if lb["bot_f1_point"] > float(xb["bot_f1_point"])
            else ("XGBoost" if lb["bot_f1_point"] < float(xb["bot_f1_point"]) else "tie")
        )
        two_way.append(
            {
                "dataset": ds_name,
                "metric": "bot_f1_boot95_ci",
                "xgb_mean": round(float(xb["bot_f1_point"]), 6),
                "xgb_std": x_ci,
                "lgb_mean": round(float(lb["bot_f1_point"]), 6),
                "lgb_std": l_ci,
                "lgb_minus_xgb_pp": round((lb["bot_f1_point"] - float(xb["bot_f1_point"])) * 100.0, 4),
                "better_model": w_bot,
            }
        )
        three_way.append(
            {
                "dataset": ds_name,
                "metric": "bot_f1_boot95_ci",
                "xgb_t10_mean": round(float(xb["bot_f1_point"]), 6),
                "xgb_t10_std": x_ci,
                "lgb_unstable_mean": round(float(ub["bot_f1_point"]), 6),
                "lgb_unstable_std": u_ci,
                "lgb_stable_mean": round(float(lb["bot_f1_point"]), 6),
                "lgb_stable_std": l_ci,
                "stable_minus_xgb_pp": round((lb["bot_f1_point"] - float(xb["bot_f1_point"])) * 100.0, 4),
                "stable_minus_unstable_pp": round((lb["bot_f1_point"] - float(ub["bot_f1_point"])) * 100.0, 4),
                "better_xgb_vs_stable": w_bot,
            }
        )
    return two_way, three_way


def write_report(
    results_dir: Path,
    cic_res: dict[str, Any],
    lyc_res: dict[str, Any],
    three_way: list[dict[str, Any]],
    leaf_audit_all: list[dict[str, Any]],
    pass_checks: dict[str, Any],
    dur_sec: float,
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

    def _leaf_tbl(rows: list[dict[str, Any]]) -> str:
        return "\n".join(
            f"| `{r['dataset']}` | {r['seed']} | {r['num_trees_built']:,} / {r['expected_trees']:,} | "
            f"{r['min_leaf']:+.4f} | {r['max_leaf']:+.4f} | **{r['n_abs_gt_50']}** | `{r['completed_all_rounds']}` |"
            for r in rows
        )

    def _three_tbl(ds_name: str) -> str:
        lines = []
        for r in three_way:
            if r["dataset"] != ds_name:
                continue
            if r["metric"] == "bot_f1_boot95_ci":
                lines.append(
                    f"| `Bot F1 (95% CI)` | {r['xgb_t10_mean']*100:.2f}% `{r['xgb_t10_std']}` | "
                    f"{r['lgb_unstable_mean']*100:.2f}% `{r['lgb_unstable_std']}` | "
                    f"**{r['lgb_stable_mean']*100:.2f}%** `{r['lgb_stable_std']}` | "
                    f"{r['stable_minus_xgb_pp']:+.4f} pp | {r['stable_minus_unstable_pp']:+.4f} pp | **{r['better_xgb_vs_stable']}** |"
                )
            else:
                lines.append(
                    f"| `{r['metric']}` | {r['xgb_t10_mean']*100:.2f}% ± {r['xgb_t10_std']*100:.2f}% | "
                    f"{r['lgb_unstable_mean']*100:.2f}% ± {r['lgb_unstable_std']*100:.2f}% | "
                    f"**{r['lgb_stable_mean']*100:.2f}% ± {r['lgb_stable_std']*100:.2f}%** | "
                    f"{r['stable_minus_xgb_pp']:+.4f} pp | {r['stable_minus_unstable_pp']:+.4f} pp | **{r['better_xgb_vs_stable']}** |"
                )
        return "\n".join(lines)

    t10_cfg = json.loads((PROJECT_ROOT / "results" / "T10" / "run_config.json").read_text(encoding="utf-8"))
    u11_cfg = json.loads(
        (PROJECT_ROOT / "results" / "T11_default_unstable" / "run_config.json").read_text(encoding="utf-8")
    )

    c_sum = cic_res["summary_row"]
    l_sum = lyc_res["summary_row"]
    c_b42 = cic_res["boot_rows"][0]
    l_b42 = lyc_res["boot_rows"][0]
    c_bd = cic_res["bot_diag"]
    l_bd = lyc_res["bot_diag"]

    md = f"""# Báo cáo huấn luyện LightGBM ổn định (5 seed) — T11 (`SHOR-12`, CHECKPOINT mới)

- **Thời điểm chạy**: `{now_vn_iso()}`
- **Phạm vi dữ liệu & split**:
  - Đúng **6 nhóm đích sau T06** (không Heartbleed, **chưa loại appendices** — baseline T11; loại appendices thuộc T15).
  - Dùng nguyên bảng chỉ mục T08 (`cic_split_indices.parquet=388253a4`, `lycos_split_indices.parquet=78796bde`), không chia lại.
  - Đặc trưng baseline T05: **70** đặc trưng CIC-IDS2017 / **73** đặc trưng LYCOS-IDS2017 (0 cột định danh/Timestamp/nhãn).

## 1. Sự cố số học (bản mặc định ban đầu — `DISCREPANCY-T11-LGB-MULTICLASS-EXPLOSION`)
- Ở lần chạy mặc định ban đầu (`reg_lambda=0.0`, `max_delta_step=0.0`, `min_sum_hessian_in_leaf=1e-3`), toàn bộ 10/10 mô hình LightGBM `4.7.0` bị tràn bước Newton (`min_leaf` đến `-30.69M`, `max_leaf` đến `+32.17M`, `12,023–18,716` lá `|value| > 50`), làm `LYCOS seed 42` dừng sớm ở `1,920/2,400` cây và `CIC seed 43` dừng ở `2,370/2,400` cây, kéo `F1_macro` sụp xuống `57.61% ± 19.06%` (CIC) và `60.64% ± 23.34%` (LYCOS).
- Toàn bộ 10 tệp hồ sơ sự cố đã được đóng băng nguyên trạng tại `results/T11_default_unstable/` (`shor-12-lightgbm@4c9c907`, `discrepancy_lgb_explosion.json = 4ba9065f`) trước khi chạy lại bản ổn định.

## 2. Cấu hình ổn định (đã duyệt tại Jira `commentId=10034` & `10035`)
- **4 siêu tham số của ticket giữ nguyên 100%**: `num_leaves=31`, `learning_rate=0.05`, `n_estimators=400`, `boosting_type="gbdt"` (cùng `objective="multiclass"`, `num_class=6`, `subsample=1.0`, `colsample_bytree=1.0`, `device="cpu"`, `n_jobs=16`, `force_col_wise=True`, `deterministic=True`, `early_stopping_rounds=None`, không dùng tập test để chọn siêu tham số).
- **3 tham số ổn định số học bật thêm**:
  - `reg_lambda = 1.0` (điều chuẩn L2 tương đương mặc định XGBoost)
  - `min_sum_hessian_in_leaf = 1.0` (ngưỡng Hessian tối thiểu tương đương `min_child_weight=1.0` của XGBoost)
  - `max_delta_step = 1.0` (chặn bước cập nhật lá thô `<= 1.0`, tránh tràn Newton-step trên lớp cực thiểu số `Bot`)
- **Kiểm kê ổn định lá trên 10/10 mô hình mới** (`results/T11/leaf_stability_audit.json`, `sha256={artifact_hashes['leaf_stability_audit.json'][:8]}`):

| Bộ dữ liệu | Seed | Số cây xây / yêu cầu | `min_leaf` | `max_leaf` | Số lá `\|value\| > 50` | Đủ 400 vòng? |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
{_leaf_tbl(leaf_audit_all)}

- **Xác nhận 4/4 tiêu chí PASS**:
  1. `10/10` mô hình đủ 400 vòng (`2,400` cây): **`{pass_checks['all_10_models_400_rounds']}`**
  2. `0` lá `|value| > 50` trên cả 10 mô hình: **`{pass_checks['zero_leaves_gt_50']}`** (tổng số lá `> 50` = `{pass_checks['total_leaves_gt_50']}`)
  3. `Bot` F1 bootstrap 95% CI không còn `[0.00%, 0.00%]`: **`{pass_checks['bot_ci_nonzero_both']}`**
  4. Bộ kiểm thử `pytest`: xác nhận ngay sau khi chạy `pytest -v` (yêu cầu `>= 64/64` PASS).

## 3. Kết quả LightGBM ổn định 5 seed (`mean ± std`, đơn vị %)

| Bộ dữ liệu | F1 Macro | F1 Micro (=Acc) | F1 Weighted | MCC | FPR | Benign | DoS/DDoS | PortScan | Brute Force | Web Attack | Bot |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CIC-IDS2017** | **{_fmt_ms(c_sum, 'f1_macro')}** | {_fmt_ms(c_sum, 'f1_micro')} | {_fmt_ms(c_sum, 'f1_weighted')} | {_fmt_ms(c_sum, 'mcc')} | {_fmt_ms(c_sum, 'fpr')} | {_fmt_ms(c_sum, 'f1_Benign')} | {_fmt_ms(c_sum, 'f1_DoS_DDoS')} | {_fmt_ms(c_sum, 'f1_PortScan')} | {_fmt_ms(c_sum, 'f1_Brute_Force')} | {_fmt_ms(c_sum, 'f1_Web_Attack')} | **{_fmt_ms(c_sum, 'f1_Bot')}** |
| **LYCOS-IDS2017** | **{_fmt_ms(l_sum, 'f1_macro')}** | {_fmt_ms(l_sum, 'f1_micro')} | {_fmt_ms(l_sum, 'f1_weighted')} | {_fmt_ms(l_sum, 'mcc')} | {_fmt_ms(l_sum, 'fpr')} | {_fmt_ms(l_sum, 'f1_Benign')} | {_fmt_ms(l_sum, 'f1_DoS_DDoS')} | {_fmt_ms(l_sum, 'f1_PortScan')} | {_fmt_ms(l_sum, 'f1_Brute_Force')} | {_fmt_ms(l_sum, 'f1_Web_Attack')} | **{_fmt_ms(l_sum, 'f1_Bot')}** |

## 4. Bootstrap 95% CI cho F1 lớp `Bot` (Stratified Bootstrap, `n={BOOTSTRAP_N}`, `random_state={BOOTSTRAP_SEED}`)

| Bộ dữ liệu | `n_test` lớp `Bot` | Point Estimate (`Bot` F1) | 95% CI Lower | 95% CI Upper | Độ rộng CI (pp) | Macro-F1 95% CI |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **CIC-IDS2017** (seed 42) | {c_b42['n_test_target_class']:,} | **{c_b42['bot_f1_point']*100:.2f}%** | {c_b42['bot_f1_ci_lower_95']*100:.2f}% | {c_b42['bot_f1_ci_upper_95']*100:.2f}% | {(c_b42['bot_f1_ci_upper_95'] - c_b42['bot_f1_ci_lower_95'])*100:.2f} pp | `[{c_b42['macro_f1_ci_lower_95']*100:.2f}%, {c_b42['macro_f1_ci_upper_95']*100:.2f}%]` |
| **LYCOS-IDS2017** (seed 42) | {l_b42['n_test_target_class']:,} | **{l_b42['bot_f1_point']*100:.2f}%** | {l_b42['bot_f1_ci_lower_95']*100:.2f}% | {l_b42['bot_f1_ci_upper_95']*100:.2f}% | {(l_b42['bot_f1_ci_upper_95'] - l_b42['bot_f1_ci_lower_95'])*100:.2f} pp | `[{l_b42['macro_f1_ci_lower_95']*100:.2f}%, {l_b42['macro_f1_ci_upper_95']*100:.2f}%]` |

- Chẩn đoán `Bot` (seed 42):
  - **CIC-IDS2017**: `Precision = {c_bd['seed42_precision']*100:.2f}%`, `Recall = {c_bd['seed42_recall']*100:.2f}%`, `F1 = {c_bd['seed42_f1']*100:.2f}%` (`TP={c_bd['tp']}`, `FN={c_bd['fn']}`, `FP={c_bd['fp']}`, FP nguồn: `{c_bd['false_positives_from']}`).
  - **LYCOS-IDS2017**: `Precision = {l_bd['seed42_precision']*100:.2f}%`, `Recall = {l_bd['seed42_recall']*100:.2f}%`, `F1 = {l_bd['seed42_f1']*100:.2f}%` (`TP={l_bd['tp']}`, `FN={l_bd['fn']}`, `FP={l_bd['fp']}`, FP nguồn: `{l_bd['false_positives_from']}`).

## 5. Sensitivity check `boundary_tie` (dùng `boundary_tie_rows.parquet`, `sha256=61d3a2ad`)
### CIC-IDS2017 (`503,991 -> 487,083` mẫu test; loại `16,908` dòng test trong `52,018` `boundary_tie_rows.parquet`)
| Chỉ số | Trước loại biên | Sau loại biên | Chênh lệch (`delta_pp`) |
| :--- | ---: | ---: | ---: |
{_sens_tbl(cic_res['sens_rows'])}

### LYCOS-IDS2017 (`367,500 -> 367,500` mẫu test; `0` dòng biên)
- `0` dòng thuộc `boundary_tie_rows.parquet` → mọi chỉ số **bất biến (`0.0000 pp`)**.

## 6. Bảng so sánh 3 chiều: XGBoost (`T10`) | LightGBM mặc định bị tràn (`T11_default_unstable`) | LightGBM ổn định (`T11` mới)

### CIC-IDS2017 (70 đặc trưng)
| Chỉ số | XGBoost (`T10`) | LightGBM mặc định bị tràn | LightGBM ổn định (`T11` mới) | `LGB_ổn_định - XGB` | `LGB_ổn_định - LGB_tràn` | Tốt hơn (XGB vs LGB mới) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
{_three_tbl('CIC-IDS2017')}

### LYCOS-IDS2017 (73 đặc trưng)
| Chỉ số | XGBoost (`T10`) | LightGBM mặc định bị tràn | LightGBM ổn định (`T11` mới) | `LGB_ổn_định - XGB` | `LGB_ổn_định - LGB_tràn` | Tốt hơn (XGB vs LGB mới) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
{_three_tbl('LYCOS-IDS2017')}

### Tài nguyên thực thi (3 chiều)
| Tài nguyên | XGBoost (`T10`, GPU) | LightGBM mặc định bị tràn (CPU) | LightGBM ổn định (`T11` mới, CPU) |
| :--- | ---: | ---: | ---: |
| Thời gian chạy | {t10_cfg['extra']['duration_sec']}s | {u11_cfg['extra']['duration_sec']}s | **{dur_sec}s** |
| RAM đỉnh (`PeakWorkingSetSize`) | {t10_cfg['extra']['disk_and_ram']['peak_ram_mb']} MiB | {u11_cfg['extra']['disk_and_ram']['peak_ram_mb']} MiB | **{disk_and_ram['peak_ram_mb']} MiB** |

## 7. Ngân sách đĩa & Hash bằng chứng
- Dung lượng `data/processed/t11_aux/`: **{disk_and_ram['t11_aux_mb']} MiB** (ghi đè bản phân kỳ cũ)
- Dung lượng `results/T11/`: **{disk_and_ram['results_t11_mb']} MiB** (giữ nguyên `results/T11_default_unstable/`)
- `data/raw` = **{disk_and_ram['data_raw_gb']} GB**, `data/processed` = **{disk_and_ram['data_processed_gb']} GB**, tổng = **{disk_and_ram['total_data_gb']} GB** (`<= 10 GB`: `{disk_and_ram['within_10gb_budget']}`)
- Dung lượng trống ổ `D:`: **{disk_and_ram['disk_free_gb']} GB** (`>= 20 GB`: `{disk_and_ram['above_20gb_floor']}`)
- **Hash bằng chứng (`results/T11/`)**:
  - `metrics_per_seed.csv`: `{artifact_hashes['metrics_per_seed.csv'][:8]}`
  - `metrics_summary_5seeds.csv`: `{artifact_hashes['metrics_summary_5seeds.csv'][:8]}`
  - `bot_bootstrap_ci.csv`: `{artifact_hashes['bot_bootstrap_ci.csv'][:8]}`
  - `boundary_tie_sensitivity.csv`: `{artifact_hashes['boundary_tie_sensitivity.csv'][:8]}`
  - `xgb_vs_lgb_comparison.csv`: `{artifact_hashes['xgb_vs_lgb_comparison.csv'][:8]}`
  - `three_way_comparison.csv`: `{artifact_hashes['three_way_comparison.csv'][:8]}`
  - `leaf_stability_audit.json`: `{artifact_hashes['leaf_stability_audit.json'][:8]}`
  - `confusion_matrices.json`: `{artifact_hashes['confusion_matrices.json'][:8]}`
  - `models_manifest.csv`: `{artifact_hashes['models_manifest.csv'][:8]}`

## 8. CHECKPOINT mới chờ duyệt
- Dừng tại trạng thái `In Progress` chờ người dùng duyệt bảng so sánh 3 chiều và xác nhận 4/4 tiêu chí PASS trước khi chuyển `SHOR-12` sang `Done` và giao `SHOR-13` (`T12` – CatBoost).
"""
    rp = results_dir / "t11_report.md"
    rp.write_text(md, encoding="utf-8")
    return rp


def main() -> None:
    tmp_dir = PROJECT_ROOT / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)

    results_dir = PROJECT_ROOT / "results" / "T11"
    aux_dir = PROJECT_ROOT / "data" / "processed" / "t11_aux"
    models_dir = aux_dir / "models"
    preds_dir = aux_dir / "preds"
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    schema = json.loads((PROJECT_ROOT / "results" / "T05" / "feature_schema.json").read_text(encoding="utf-8"))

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

    two_way, three_way = build_comparisons(cic_res, lyc_res)
    leaf_audit_all = cic_res["leaf_audits"] + lyc_res["leaf_audits"]
    pass_checks = {
        "all_10_models_400_rounds": all(r["completed_all_rounds"] for r in leaf_audit_all),
        "zero_leaves_gt_50": all(r["n_abs_gt_50"] == 0 for r in leaf_audit_all),
        "total_leaves_gt_50": int(sum(r["n_abs_gt_50"] for r in leaf_audit_all)),
        "bot_ci_nonzero_both": (
            cic_res["boot_rows"][0]["bot_f1_ci_upper_95"] > 0.0
            and lyc_res["boot_rows"][0]["bot_f1_ci_upper_95"] > 0.0
        ),
    }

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

    p_comp = results_dir / "xgb_vs_lgb_comparison.csv"
    _write_csv(p_comp, two_way)

    p_three = results_dir / "three_way_comparison.csv"
    _write_csv(p_three, three_way)

    p_man = results_dir / "models_manifest.csv"
    _write_csv(p_man, cic_res["manifest_rows"] + lyc_res["manifest_rows"])

    p_leaf = results_dir / "leaf_stability_audit.json"
    p_leaf.write_text(
        json.dumps(
            {
                "stability_config": STABILITY_CONFIG,
                "pass_checks": pass_checks,
                "per_model_leaf_audit": leaf_audit_all,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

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
        "xgb_vs_lgb_comparison.csv": sha256_file(p_comp),
        "three_way_comparison.csv": sha256_file(p_three),
        "leaf_stability_audit.json": sha256_file(p_leaf),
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
        "t11_aux_mb": aux_mb,
        "results_t11_mb": res_mb,
        "data_raw_gb": raw_gb,
        "data_processed_gb": proc_gb,
        "total_data_gb": total_gb,
        "within_10gb_budget": total_gb <= MAX_TOTAL_DATA_GB,
        "disk_free_gb": free_gb,
        "above_20gb_floor": free_gb >= MIN_FREE_DISK_GB,
        "peak_ram_mb": peak_ram_mb,
    }

    dur_sec = round(time.perf_counter() - t0, 2)
    p_rep = write_report(
        results_dir,
        cic_res,
        lyc_res,
        three_way,
        leaf_audit_all,
        pass_checks,
        dur_sec,
        disk_and_ram,
        artifact_hashes,
    )
    artifact_hashes["t11_report.md"] = sha256_file(p_rep)

    cfg_path = save_run_config(
        output_dir=results_dir,
        ticket="SHOR-12/T11",
        seed=SEEDS[0],
        params={
            "lightgbm_version": lgb.__version__,
            "seeds": SEEDS,
            "hyperparameters": LGB_PARAMS,
            "stability_config": STABILITY_CONFIG,
            "stability_rationale": STABILITY_RATIONALE,
            "bootstrap": {
                "method": "stratified_exact_multinomial",
                "n_bootstrap": BOOTSTRAP_N,
                "random_state": BOOTSTRAP_SEED,
            },
            "test_used_for_tuning_or_early_stopping": False,
            "appendices_removed": False,
            "boundary_tie_file": "data/processed/t08_split/boundary_tie_rows.parquet",
            "default_unstable_archive": "results/T11_default_unstable/",
        },
        extra={
            "duration_sec": dur_sec,
            "disk_and_ram": disk_and_ram,
            "pass_checks": pass_checks,
            "cic_summary": cic_res["summary_row"],
            "lycos_summary": lyc_res["summary_row"],
            "cic_bot_ci_seed42": cic_res["boot_rows"][0],
            "lycos_bot_ci_seed42": lyc_res["boot_rows"][0],
            "artifact_hashes": artifact_hashes,
        },
    )
    # Also attach top-level stability_config & stability_rationale for direct jq lookup
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_data["stability_config"] = STABILITY_CONFIG
    cfg_data["stability_rationale"] = STABILITY_RATIONALE
    cfg_path.write_text(json.dumps(cfg_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "duration_sec": dur_sec,
                "disk_and_ram": disk_and_ram,
                "pass_checks": pass_checks,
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
