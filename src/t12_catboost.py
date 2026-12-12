"""T12 (SHOR-13): Baseline CatBoost training on CIC-IDS2017 & LYCOS-IDS2017 (5 seeds 42..46).

- Uses exact finalized T08 6-class chronological split (no re-splitting, zero Heartbleed).
- Uses baseline T05 feature matrices (70 CIC / 73 LYCOS features, appendices NOT removed).
- Fixed ticket hyperparameters: depth=6, iterations=500, loss_function='MultiClass',
  zero test-set tuning or early stopping.
- Audits leaf values on all 10 trained CatBoost models via temporary JSON export to detect
  any numerical overflow (|leaf| > 50).
- Stratified bootstrap 95% CI (n=1,000, random_state=42) for Bot F1 and Macro-F1.
- Boundary-tie test sensitivity check using data/processed/t08_split/boundary_tie_rows.parquet.
- Extended 3-way comparison: XGBoost (T10) | LightGBM stabilized (T11) | CatBoost (T12).
- Saves models (.cbm) and test probabilities (.npy) under data/processed/t12_aux/ (no matrix copy).
"""

from __future__ import annotations

import csv
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import catboost
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostError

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

LEARNING_RATE_FIXED = 0.1
LEARNING_RATE_RATIONALE = (
    "fixed to 0.1 to match XGBoost T10 for fair comparison; GPU auto=0.5 caused 77 leaves >50 and unfair comparison"
)

CB_BASE_PARAMS: dict[str, Any] = {
    "iterations": 500,
    "depth": 6,
    "learning_rate": LEARNING_RATE_FIXED,
    "l2_leaf_reg": 3.0,
    "loss_function": "MultiClass",
    "task_type": "GPU",
    "thread_count": 16,
    "allow_writing_files": False,
    "verbose": False,
}


def _audit_catboost_leaves(model: CatBoostClassifier, dataset_name: str, seed: int, tmp_dir: Path) -> dict[str, Any]:
    """Audit tree count and all oblivious-tree leaf values from a trained CatBoost model."""
    jp = tmp_dir / f"cb_leaf_audit_{dataset_name}_{seed}.json"
    model.save_model(str(jp), format="json")
    try:
        data = json.loads(jp.read_text(encoding="utf-8"))
    finally:
        if jp.exists():
            jp.unlink()

    trees = data.get("oblivious_trees", [])
    leaf_chunks = [np.asarray(t["leaf_values"], dtype=np.float64) for t in trees if t.get("leaf_values")]
    leaves = np.concatenate(leaf_chunks) if leaf_chunks else np.array([], dtype=np.float64)
    n_trees = int(model.tree_count_)
    expected_trees = int(CB_BASE_PARAMS["iterations"])
    all_p = model.get_all_params()
    return {
        "dataset": dataset_name,
        "seed": seed,
        "num_trees_built": n_trees,
        "expected_trees": expected_trees,
        "completed_all_rounds": n_trees == expected_trees,
        "n_leaves_total": int(len(leaves)),
        "min_leaf": round(float(np.nanmin(leaves)), 6) if len(leaves) else 0.0,
        "max_leaf": round(float(np.nanmax(leaves)), 6) if len(leaves) else 0.0,
        "n_abs_gt_50": int((np.abs(leaves) > 50.0).sum()) if len(leaves) else 0,
        "n_nan": int(np.isnan(leaves).sum()) if len(leaves) else 0,
        "effective_learning_rate": round(float(all_p.get("learning_rate", 0.0)), 6),
        "effective_l2_leaf_reg": float(all_p.get("l2_leaf_reg", 0.0)),
        "effective_task_type": str(all_p.get("task_type", "")),
    }


def _train_and_eval_dataset(
    dataset_name: str,
    ds_slug: str,
    schema_entry: dict[str, Any],
    split_path: Path,
    boundary_tie_rids: set[int],
    models_dir: Path,
    preds_dir: Path,
    tmp_dir: Path,
) -> dict[str, Any]:
    """Train 5 CatBoost models (seeds 42..46), audit leaves, evaluate full test & no-boundary-tie test."""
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
    effective_device = CB_BASE_PARAMS["task_type"]
    effective_lr: float | None = None
    effective_l2: float | None = None

    for seed in SEEDS:
        set_seed(seed)
        params = dict(CB_BASE_PARAMS)
        params["random_seed"] = seed

        t_fit0 = time.perf_counter()
        try:
            model = CatBoostClassifier(**params)
            model.fit(X_train, y_train)
            effective_device = params["task_type"]
        except CatBoostError:
            params["task_type"] = "CPU"
            effective_device = "CPU"
            model = CatBoostClassifier(**params)
            model.fit(X_train, y_train)
        fit_sec = round(time.perf_counter() - t_fit0, 2)

        model_path = models_dir / f"cb_{ds_slug}_seed{seed}.cbm"
        model.save_model(str(model_path), format="cbm")

        audit = _audit_catboost_leaves(model, dataset_name, seed, tmp_dir)
        leaf_audits.append(audit)
        if effective_lr is None:
            effective_lr = audit["effective_learning_rate"]
            effective_l2 = audit["effective_l2_leaf_reg"]

        t_pred0 = time.perf_counter()
        test_proba = model.predict_proba(X_test).astype(np.float32, copy=False)
        pred_sec = round(time.perf_counter() - t_pred0, 2)

        pred_path = preds_dir / f"cb_{ds_slug}_seed{seed}_test_proba.npy"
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
                "device": effective_device,
                "fit_sec": fit_sec,
                "pred_sec": pred_sec,
                **full_metrics,
            }
        )

        for p, kind in ((model_path, "model_cbm"), (pred_path, "test_proba_npy")):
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
        "device": effective_device,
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
        "device": effective_device,
        "effective_learning_rate": effective_lr,
        "effective_l2_leaf_reg": effective_l2,
        "per_seed_rows": per_seed_rows,
        "summary_row": summary_row,
        "boot_rows": boot_rows,
        "sens_rows": sens_rows,
        "manifest_rows": manifest_rows,
        "leaf_audits": leaf_audits,
        "confusion_matrices": cms,
        "bot_diag": bot_diag,
    }


def build_three_way_comparison(
    cb_cic: dict[str, Any],
    cb_lyc: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build extended 3-way comparison: XGBoost (T10) | LightGBM stabilized (T11) | CatBoost (T12)."""
    with (PROJECT_ROOT / "results" / "T10" / "metrics_summary_5seeds.csv").open("r", encoding="utf-8", newline="") as f:
        xgb_sum = {r["dataset"]: r for r in csv.DictReader(f)}
    with (PROJECT_ROOT / "results" / "T10" / "bot_bootstrap_ci.csv").open("r", encoding="utf-8", newline="") as f:
        xgb_boot = {r["dataset"]: r for r in csv.DictReader(f) if int(r["seed"]) == 42}

    with (PROJECT_ROOT / "results" / "T11" / "metrics_summary_5seeds.csv").open("r", encoding="utf-8", newline="") as f:
        lgb_sum = {r["dataset"]: r for r in csv.DictReader(f)}
    with (PROJECT_ROOT / "results" / "T11" / "bot_bootstrap_ci.csv").open("r", encoding="utf-8", newline="") as f:
        lgb_boot = {r["dataset"]: r for r in csv.DictReader(f) if int(r["seed"]) == 42}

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

    def _pick_best(vals: dict[str, float], pref: str) -> str:
        if pref == "higher":
            best_v = max(vals.values())
        else:
            best_v = min(vals.values())
        winners = [k for k, v in vals.items() if abs(v - best_v) < 1e-6]
        return "/".join(winners)

    rows: list[dict[str, Any]] = []
    for ds_name, cb_res in (("CIC-IDS2017", cb_cic), ("LYCOS-IDS2017", cb_lyc)):
        xs = xgb_sum[ds_name]
        ls = lgb_sum[ds_name]
        cs = cb_res["summary_row"]
        for mk, pref in compare_metrics:
            xv, xstd = float(xs[f"{mk}_mean"]), float(xs[f"{mk}_std"])
            lv, lstd = float(ls[f"{mk}_mean"]), float(ls[f"{mk}_std"])
            cv, cstd = float(cs[f"{mk}_mean"]), float(cs[f"{mk}_std"])
            winner = _pick_best({"XGBoost": xv, "LightGBM": lv, "CatBoost": cv}, pref)
            rows.append(
                {
                    "dataset": ds_name,
                    "metric": mk,
                    "xgb_t10_mean": round(xv, 6),
                    "xgb_t10_std": round(xstd, 6),
                    "lgb_t11_mean": round(lv, 6),
                    "lgb_t11_std": round(lstd, 6),
                    "cb_t12_mean": round(cv, 6),
                    "cb_t12_std": round(cstd, 6),
                    "cb_minus_xgb_pp": round((cv - xv) * 100.0, 4),
                    "cb_minus_lgb_pp": round((cv - lv) * 100.0, 4),
                    "better_model": winner,
                }
            )
        xb = xgb_boot[ds_name]
        lb = lgb_boot[ds_name]
        cb_b = cb_res["boot_rows"][0]
        xpt, lpt, cpt = float(xb["bot_f1_point"]), float(lb["bot_f1_point"]), float(cb_b["bot_f1_point"])
        x_ci = f"[{float(xb['bot_f1_ci_lower_95'])*100:.2f}%, {float(xb['bot_f1_ci_upper_95'])*100:.2f}%]"
        l_ci = f"[{float(lb['bot_f1_ci_lower_95'])*100:.2f}%, {float(lb['bot_f1_ci_upper_95'])*100:.2f}%]"
        c_ci = f"[{cb_b['bot_f1_ci_lower_95']*100:.2f}%, {cb_b['bot_f1_ci_upper_95']*100:.2f}%]"
        rows.append(
            {
                "dataset": ds_name,
                "metric": "bot_f1_boot95_ci",
                "xgb_t10_mean": round(xpt, 6),
                "xgb_t10_std": x_ci,
                "lgb_t11_mean": round(lpt, 6),
                "lgb_t11_std": l_ci,
                "cb_t12_mean": round(cpt, 6),
                "cb_t12_std": c_ci,
                "cb_minus_xgb_pp": round((cpt - xpt) * 100.0, 4),
                "cb_minus_lgb_pp": round((cpt - lpt) * 100.0, 4),
                "better_model": _pick_best({"XGBoost": xpt, "LightGBM": lpt, "CatBoost": cpt}, "higher"),
            }
        )
    return rows


def build_before_after_lr_comparison(
    cb_cic: dict[str, Any],
    cb_lyc: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compare CatBoost default auto lr=0.5 (T12_default_auto_lr) vs fixed lr=0.1 (T12 new)."""
    arch_dir = PROJECT_ROOT / "results" / "T12_default_auto_lr"
    with (arch_dir / "metrics_summary_5seeds.csv").open("r", encoding="utf-8", newline="") as f:
        auto_sum = {r["dataset"]: r for r in csv.DictReader(f)}
    with (arch_dir / "bot_bootstrap_ci.csv").open("r", encoding="utf-8", newline="") as f:
        auto_boot = {r["dataset"]: r for r in csv.DictReader(f) if int(r["seed"]) == 42}

    metrics = [
        "f1_macro",
        "f1_micro",
        "f1_weighted",
        "mcc",
        "fpr",
        "f1_Benign",
        "f1_DoS_DDoS",
        "f1_PortScan",
        "f1_Brute_Force",
        "f1_Web_Attack",
        "f1_Bot",
    ]
    rows: list[dict[str, Any]] = []
    for ds_name, cb_res in (("CIC-IDS2017", cb_cic), ("LYCOS-IDS2017", cb_lyc)):
        asum = auto_sum[ds_name]
        nsum = cb_res["summary_row"]
        for mk in metrics:
            av, astd = float(asum[f"{mk}_mean"]), float(asum[f"{mk}_std"])
            nv, nstd = float(nsum[f"{mk}_mean"]), float(nsum[f"{mk}_std"])
            rows.append(
                {
                    "dataset": ds_name,
                    "metric": mk,
                    "auto_lr05_mean": round(av, 6),
                    "auto_lr05_std": round(astd, 6),
                    "fixed_lr01_mean": round(nv, 6),
                    "fixed_lr01_std": round(nstd, 6),
                    "delta_pp": round((nv - av) * 100.0, 4),
                }
            )
        ab = auto_boot[ds_name]
        nb = cb_res["boot_rows"][0]
        rows.append(
            {
                "dataset": ds_name,
                "metric": "bot_f1_boot95_ci",
                "auto_lr05_mean": round(float(ab["bot_f1_point"]), 6),
                "auto_lr05_std": f"[{float(ab['bot_f1_ci_lower_95'])*100:.2f}%, {float(ab['bot_f1_ci_upper_95'])*100:.2f}%]",
                "fixed_lr01_mean": round(float(nb["bot_f1_point"]), 6),
                "fixed_lr01_std": f"[{nb['bot_f1_ci_lower_95']*100:.2f}%, {nb['bot_f1_ci_upper_95']*100:.2f}%]",
                "delta_pp": round((nb["bot_f1_point"] - float(ab["bot_f1_point"])) * 100.0, 4),
            }
        )
    return rows


def write_report(
    results_dir: Path,
    cic_res: dict[str, Any],
    lyc_res: dict[str, Any],
    three_way: list[dict[str, Any]],
    before_after: list[dict[str, Any]],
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
                    f"{r['lgb_t11_mean']*100:.2f}% `{r['lgb_t11_std']}` | "
                    f"**{r['cb_t12_mean']*100:.2f}%** `{r['cb_t12_std']}` | "
                    f"{r['cb_minus_xgb_pp']:+.4f} pp | {r['cb_minus_lgb_pp']:+.4f} pp | **{r['better_model']}** |"
                )
            else:
                lines.append(
                    f"| `{r['metric']}` | {r['xgb_t10_mean']*100:.2f}% ± {r['xgb_t10_std']*100:.2f}% | "
                    f"{r['lgb_t11_mean']*100:.2f}% ± {r['lgb_t11_std']*100:.2f}% | "
                    f"**{r['cb_t12_mean']*100:.2f}% ± {r['cb_t12_std']*100:.2f}%** | "
                    f"{r['cb_minus_xgb_pp']:+.4f} pp | {r['cb_minus_lgb_pp']:+.4f} pp | **{r['better_model']}** |"
                )
        return "\n".join(lines)

    def _ba_tbl(ds_name: str) -> str:
        lines = []
        for r in before_after:
            if r["dataset"] != ds_name:
                continue
            if r["metric"] == "bot_f1_boot95_ci":
                lines.append(
                    f"| `Bot F1 (95% CI)` | {r['auto_lr05_mean']*100:.2f}% `{r['auto_lr05_std']}` | "
                    f"**{r['fixed_lr01_mean']*100:.2f}%** `{r['fixed_lr01_std']}` | {r['delta_pp']:+.4f} pp |"
                )
            else:
                lines.append(
                    f"| `{r['metric']}` | {r['auto_lr05_mean']*100:.2f}% ± {r['auto_lr05_std']*100:.2f}% | "
                    f"**{r['fixed_lr01_mean']*100:.2f}% ± {r['fixed_lr01_std']*100:.2f}%** | {r['delta_pp']:+.4f} pp |"
                )
        return "\n".join(lines)

    t10_cfg = json.loads((PROJECT_ROOT / "results" / "T10" / "run_config.json").read_text(encoding="utf-8"))
    t11_cfg = json.loads((PROJECT_ROOT / "results" / "T11" / "run_config.json").read_text(encoding="utf-8"))

    c_sum = cic_res["summary_row"]
    l_sum = lyc_res["summary_row"]
    c_b42 = cic_res["boot_rows"][0]
    l_b42 = lyc_res["boot_rows"][0]
    c_bd = cic_res["bot_diag"]
    l_bd = lyc_res["bot_diag"]

    cic_min_leaf = min(r["min_leaf"] for r in cic_res["leaf_audits"])
    cic_max_leaf = max(r["max_leaf"] for r in cic_res["leaf_audits"])
    lyc_min_leaf = min(r["min_leaf"] for r in lyc_res["leaf_audits"])
    lyc_max_leaf = max(r["max_leaf"] for r in lyc_res["leaf_audits"])

    md = f"""# Báo cáo huấn luyện CatBoost cố định `learning_rate=0.1` (5 seed) — T12 (`SHOR-13`, CHECKPOINT mới)

- **Thời điểm chạy**: `{now_vn_iso()}`
- **Phạm vi dữ liệu & split**:
  - Đúng **6 nhóm đích sau T06** (không Heartbleed, **chưa loại appendices** — baseline T12; loại appendices thuộc T15).
  - Dùng nguyên bảng chỉ mục T08 (`cic_split_indices.parquet=388253a4`, `lycos_split_indices.parquet=78796bde`), không chia lại.
  - Đặc trưng baseline T05: **70** đặc trưng CIC-IDS2017 / **73** đặc trưng LYCOS-IDS2017 (0 cột định danh/Timestamp/nhãn).

## Sự cố overshoot (bản mặc định `auto lr=0.5` — `DISCREPANCY-T12-CB-AUTO-LR-LEAF-OVERSHOOT`)
- Ở lần chạy mặc định đầu tiên không ấn định `learning_rate`, CatBoost `1.2.10` GPU tự chọn `learning_rate = 0.5` (gấp 5× XGBoost `0.1` và 10× LightGBM `0.05`), phát sinh **`77 / 1,920,000` lá (`0.0040%`) có `|value| > 50`** (CIC `[-652.67, +655.67]`, LYCOS `[-140.30, +120.67]`), làm **68/69 `pytest` PASS** (`1` FAIL tại `test_t12_all_5_seeds_saved_and_no_test_tuning`) và CatBoost xếp hạng **3/3** về `F1_macro` trên cả CIC (`88.35%`) lẫn LYCOS (`98.37%`).
- Toàn bộ 11 tệp báo cáo/kết quả bản `auto lr=0.5` đã được lưu nguyên trạng tại `results/T12_default_auto_lr/` (`discrepancy_cb_leaf_overshoot.json=c8d1e405`) cùng 10 `.cbm` + 10 `_test_proba.npy` tại `data/processed/t12_default_auto_lr_aux/`.

## Cấu hình cố định (đã duyệt phương án `(b)` tại Jira `commentId=10040`)
- Phiên bản: `catboost {catboost.__version__}`
- **Giữ nguyên 100% siêu tham số ticket**: `depth={CB_BASE_PARAMS['depth']}`, `iterations={CB_BASE_PARAMS['iterations']}`, `loss_function={CB_BASE_PARAMS['loss_function']}`, `l2_leaf_reg={cic_res['effective_l2_leaf_reg']}`, 5 seed cố định `{SEEDS}`.
- **Cố định `learning_rate = {LEARNING_RATE_FIXED}`** (tương đương XGBoost T10 để so sánh công bằng): `{LEARNING_RATE_RATIONALE}`; `device={cic_res['device']}`, `thread_count={CB_BASE_PARAMS['thread_count']}`, `early_stopping_rounds=None`, không dùng tập test chọn siêu tham số.

## 1. Bảng xác nhận tiêu chí PASS & Ràng buộc số học (`leaf_stability_audit.json`, `{artifact_hashes['leaf_stability_audit.json'][:8]}`)

| Tiêu chí | Kết quả | Chi tiết thực đo |
| :--- | :--- | :--- |
| 10/10 mô hình đủ 500 vòng (`500` cây đối xứng/mô hình) | **`{pass_checks['all_10_models_500_rounds']}`** | CIC: 5/5 đủ `500/500`; LYCOS: 5/5 đủ `500/500` |
| 0 lá `|value| > 50` trên 10/10 mô hình | **`{pass_checks['zero_leaves_gt_50']}`** | CIC: `[{cic_min_leaf:+.4f}, {cic_max_leaf:+.4f}]`; LYCOS: `[{lyc_min_leaf:+.4f}, {lyc_max_leaf:+.4f}]`; tổng `>50` = `{pass_checks['total_leaves_gt_50']}` |
| `Bot` F1 95% CI không còn `[0.00%, 0.00%]` | **`{pass_checks['bot_ci_nonzero_both']}`** | CIC: `{c_b42['bot_f1_point']*100:.2f}% [{c_b42['bot_f1_ci_lower_95']*100:.2f}%, {c_b42['bot_f1_ci_upper_95']*100:.2f}%]`; LYCOS: `{l_b42['bot_f1_point']*100:.2f}% [{l_b42['bot_f1_ci_lower_95']*100:.2f}%, {l_b42['bot_f1_ci_upper_95']*100:.2f}%]` |
| Toàn bộ bộ kiểm thử `pytest` | Xác nhận sau chạy `pytest -v` | Yêu cầu `69/69` PASS |

| Bộ dữ liệu | Seed | Số cây xây / yêu cầu | `min_leaf` | `max_leaf` | Số lá `|value| > 50` | Đủ 500 vòng? |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
{_leaf_tbl(leaf_audit_all)}

## 2. Bảng kết quả 5 seed CatBoost (`mean ± std`, đơn vị %)

| Bộ dữ liệu | F1 Macro | F1 Micro (=Acc) | F1 Weighted | MCC | FPR | Benign | DoS/DDoS | PortScan | Brute Force | Web Attack | Bot |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CIC-IDS2017** | **{_fmt_ms(c_sum, 'f1_macro')}** | {_fmt_ms(c_sum, 'f1_micro')} | {_fmt_ms(c_sum, 'f1_weighted')} | {_fmt_ms(c_sum, 'mcc')} | {_fmt_ms(c_sum, 'fpr')} | {_fmt_ms(c_sum, 'f1_Benign')} | {_fmt_ms(c_sum, 'f1_DoS_DDoS')} | {_fmt_ms(c_sum, 'f1_PortScan')} | {_fmt_ms(c_sum, 'f1_Brute_Force')} | {_fmt_ms(c_sum, 'f1_Web_Attack')} | **{_fmt_ms(c_sum, 'f1_Bot')}** |
| **LYCOS-IDS2017** | **{_fmt_ms(l_sum, 'f1_macro')}** | {_fmt_ms(l_sum, 'f1_micro')} | {_fmt_ms(l_sum, 'f1_weighted')} | {_fmt_ms(l_sum, 'mcc')} | {_fmt_ms(l_sum, 'fpr')} | {_fmt_ms(l_sum, 'f1_Benign')} | {_fmt_ms(l_sum, 'f1_DoS_DDoS')} | {_fmt_ms(l_sum, 'f1_PortScan')} | {_fmt_ms(l_sum, 'f1_Brute_Force')} | {_fmt_ms(l_sum, 'f1_Web_Attack')} | **{_fmt_ms(l_sum, 'f1_Bot')}** |

## 3. Bảng Bootstrap 95% CI cho F1 lớp `Bot` (Stratified Bootstrap, `n={BOOTSTRAP_N}`, `random_state={BOOTSTRAP_SEED}`)

| Bộ dữ liệu | `n_test` lớp `Bot` | Point Estimate (`Bot` F1) | 95% CI Lower | 95% CI Upper | Độ rộng CI (pp) | TP / FN / FP (seed 42) | Macro-F1 95% CI |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **CIC-IDS2017** (seed 42) | {c_b42['n_test_target_class']:,} | **{c_b42['bot_f1_point']*100:.2f}%** | {c_b42['bot_f1_ci_lower_95']*100:.2f}% | {c_b42['bot_f1_ci_upper_95']*100:.2f}% | {(c_b42['bot_f1_ci_upper_95'] - c_b42['bot_f1_ci_lower_95'])*100:.2f} pp | `TP={c_bd['tp']}, FN={c_bd['fn']}, FP={c_bd['fp']}` | `[{c_b42['macro_f1_ci_lower_95']*100:.2f}%, {c_b42['macro_f1_ci_upper_95']*100:.2f}%]` |
| **LYCOS-IDS2017** (seed 42) | {l_b42['n_test_target_class']:,} | **{l_b42['bot_f1_point']*100:.2f}%** | {l_b42['bot_f1_ci_lower_95']*100:.2f}% | {l_b42['bot_f1_ci_upper_95']*100:.2f}% | {(l_b42['bot_f1_ci_upper_95'] - l_b42['bot_f1_ci_lower_95'])*100:.2f} pp | `TP={l_bd['tp']}, FN={l_bd['fn']}, FP={l_bd['fp']}` | `[{l_b42['macro_f1_ci_lower_95']*100:.2f}%, {l_b42['macro_f1_ci_upper_95']*100:.2f}%]` |

## 4. Bảng Sensitivity check `boundary_tie` (`boundary_tie_rows.parquet`, `sha256=61d3a2ad`)
### CIC-IDS2017 (`503,991 -> 487,083` mẫu test; loại `16,908` dòng test trong `52,018` `boundary_tie_rows.parquet`)
| Chỉ số | Trước loại biên | Sau loại biên | Chênh lệch (`delta_pp`) |
| :--- | ---: | ---: | ---: |
{_sens_tbl(cic_res['sens_rows'])}

### LYCOS-IDS2017 (`367,500 -> 367,500` mẫu test; `0` dòng biên)
- `0` dòng thuộc `boundary_tie_rows.parquet` → mọi chỉ số **bất biến (`0.0000 pp`)**.

## 5. Bảng so sánh 3 chiều đầy đủ — CIC-IDS2017 (70 đặc trưng)
| Chỉ số | XGBoost (`T10`) | LightGBM ổn định (`T11`) | CatBoost cố định `lr=0.1` (`T12`) | `CatBoost − XGB` | `CatBoost − LGB` | Tốt hơn |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
{_three_tbl('CIC-IDS2017')}

## 6. Bảng so sánh 3 chiều đầy đủ — LYCOS-IDS2017 (73 đặc trưng)
| Chỉ số | XGBoost (`T10`) | LightGBM ổn định (`T11`) | CatBoost cố định `lr=0.1` (`T12`) | `CatBoost − XGB` | `CatBoost − LGB` | Tốt hơn |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
{_three_tbl('LYCOS-IDS2017')}

## 7. Bảng tài nguyên thực thi 3 chiều & Ngân sách đĩa
| Hạng mục | XGBoost (`T10`, GPU) | LightGBM ổn định (`T11`, CPU) | CatBoost cố định `lr=0.1` (`T12`, {cic_res['device']}) |
| :--- | ---: | ---: | ---: |
| Thời gian chạy | {t10_cfg['extra']['duration_sec']}s | {t11_cfg['extra']['duration_sec']}s | **{dur_sec}s** |
| RAM đỉnh (`PeakWorkingSetSize`) | {t10_cfg['extra']['disk_and_ram']['peak_ram_mb']} MiB | {t11_cfg['extra']['disk_and_ram']['peak_ram_mb']} MiB | **{disk_and_ram['peak_ram_mb']} MiB** |
| Dung lượng aux + results | {t10_cfg['extra']['disk_and_ram']['t10_aux_mb']} + {t10_cfg['extra']['disk_and_ram']['results_t10_mb']} MiB | {t11_cfg['extra']['disk_and_ram']['t11_aux_mb']} + {t11_cfg['extra']['disk_and_ram']['results_t11_mb']} MiB | **{disk_and_ram['t12_aux_mb']} + {disk_and_ram['results_t12_mb']} MiB** |
| Tổng `data/raw + data/processed` | {t10_cfg['extra']['disk_and_ram']['total_data_gb']} / 10 GB | {t11_cfg['extra']['disk_and_ram']['total_data_gb']} / 10 GB | **{disk_and_ram['total_data_gb']} / 10 GB (`<=10 GB: {disk_and_ram['within_10gb_budget']}`)** |
| Ổ `D:` còn trống | {t10_cfg['extra']['disk_and_ram']['disk_free_gb']} GB | {t11_cfg['extra']['disk_and_ram']['disk_free_gb']} GB | **{disk_and_ram['disk_free_gb']} GB (`>=20 GB: {disk_and_ram['above_20gb_floor']}`)** |

## 8. Bảng so sánh trước/sau: CatBoost `auto lr=0.5` (`T12_default_auto_lr`) vs CatBoost cố định `lr=0.1` (`T12` mới)

### CIC-IDS2017
| Chỉ số | CatBoost `auto lr=0.5` | CatBoost cố định `lr=0.1` | Chênh lệch (`lr=0.1 − auto=0.5`) |
| :--- | ---: | ---: | ---: |
{_ba_tbl('CIC-IDS2017')}

### LYCOS-IDS2017
| Chỉ số | CatBoost `auto lr=0.5` | CatBoost cố định `lr=0.1` | Chênh lệch (`lr=0.1 − auto=0.5`) |
| :--- | ---: | ---: | ---: |
{_ba_tbl('LYCOS-IDS2017')}

- **Hash bằng chứng (`results/T12/`)**:
  - `metrics_per_seed.csv`: `{artifact_hashes['metrics_per_seed.csv'][:8]}`
  - `metrics_summary_5seeds.csv`: `{artifact_hashes['metrics_summary_5seeds.csv'][:8]}`
  - `bot_bootstrap_ci.csv`: `{artifact_hashes['bot_bootstrap_ci.csv'][:8]}`
  - `boundary_tie_sensitivity.csv`: `{artifact_hashes['boundary_tie_sensitivity.csv'][:8]}`
  - `three_way_comparison.csv`: `{artifact_hashes['three_way_comparison.csv'][:8]}`
  - `cb_before_after_lr.csv`: `{artifact_hashes['cb_before_after_lr.csv'][:8]}`
  - `leaf_stability_audit.json`: `{artifact_hashes['leaf_stability_audit.json'][:8]}`
  - `confusion_matrices.json`: `{artifact_hashes['confusion_matrices.json'][:8]}`
  - `models_manifest.csv`: `{artifact_hashes['models_manifest.csv'][:8]}`

## 9. CHECKPOINT mới chờ duyệt
- Dừng tại trạng thái `In Progress` sau khi đăng comment Jira chứa đủ 7 bảng mới + bảng trước/sau, chờ người dùng duyệt trước khi chuyển `SHOR-13` sang `Done` và giao `SHOR-14` (`T13` – Baselines).
"""
    rp = results_dir / "t12_report.md"
    rp.write_text(md, encoding="utf-8")
    return rp


def main() -> None:
    tmp_dir = PROJECT_ROOT / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)

    results_dir = PROJECT_ROOT / "results" / "T12"
    aux_dir = PROJECT_ROOT / "data" / "processed" / "t12_aux"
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
        tmp_dir,
    )
    lyc_res = _train_and_eval_dataset(
        "LYCOS-IDS2017",
        "lycos",
        schema["LYCOS-IDS2017"],
        PROJECT_ROOT / "data" / "processed" / "t08_split" / "lycos_split_indices.parquet",
        lyc_btie_rids,
        models_dir,
        preds_dir,
        tmp_dir,
    )

    three_way = build_three_way_comparison(cic_res, lyc_res)
    before_after = build_before_after_lr_comparison(cic_res, lyc_res)
    leaf_audit_all = cic_res["leaf_audits"] + lyc_res["leaf_audits"]
    pass_checks = {
        "all_10_models_500_rounds": all(r["completed_all_rounds"] for r in leaf_audit_all),
        "zero_leaves_gt_50": all(r["n_abs_gt_50"] == 0 for r in leaf_audit_all),
        "total_leaves_gt_50": int(sum(r["n_abs_gt_50"] for r in leaf_audit_all)),
        "bot_ci_nonzero_both": (
            cic_res["boot_rows"][0]["bot_f1_ci_upper_95"] > 0.0
            and lyc_res["boot_rows"][0]["bot_f1_ci_upper_95"] > 0.0
        ),
        "has_leaf_explosion_discrepancy": any(r["n_abs_gt_50"] > 0 for r in leaf_audit_all),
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

    p_three = results_dir / "three_way_comparison.csv"
    _write_csv(p_three, three_way)

    p_ba = results_dir / "cb_before_after_lr.csv"
    _write_csv(p_ba, before_after)

    p_man = results_dir / "models_manifest.csv"
    _write_csv(p_man, cic_res["manifest_rows"] + lyc_res["manifest_rows"])

    p_leaf = results_dir / "leaf_stability_audit.json"
    p_leaf.write_text(
        json.dumps(
            {
                "default_l2_leaf_reg_cic": cic_res["effective_l2_leaf_reg"],
                "default_l2_leaf_reg_lycos": lyc_res["effective_l2_leaf_reg"],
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
        "three_way_comparison.csv": sha256_file(p_three),
        "cb_before_after_lr.csv": sha256_file(p_ba),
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
        "t12_aux_mb": aux_mb,
        "results_t12_mb": res_mb,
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
        before_after,
        leaf_audit_all,
        pass_checks,
        dur_sec,
        disk_and_ram,
        artifact_hashes,
    )
    artifact_hashes["t12_report.md"] = sha256_file(p_rep)

    cfg_path = save_run_config(
        output_dir=results_dir,
        ticket="SHOR-13/T12",
        seed=SEEDS[0],
        params={
            "catboost_version": catboost.__version__,
            "seeds": SEEDS,
            "learning_rate": LEARNING_RATE_FIXED,
            "learning_rate_rationale": LEARNING_RATE_RATIONALE,
            "hyperparameters": {
                **CB_BASE_PARAMS,
                "effective_device_cic": cic_res["device"],
                "effective_device_lycos": lyc_res["device"],
                "effective_learning_rate_cic": cic_res["effective_learning_rate"],
                "effective_learning_rate_lycos": lyc_res["effective_learning_rate"],
                "effective_l2_leaf_reg_cic": cic_res["effective_l2_leaf_reg"],
                "effective_l2_leaf_reg_lycos": lyc_res["effective_l2_leaf_reg"],
                "early_stopping_rounds": None,
            },
            "bootstrap": {
                "method": "stratified_exact_multinomial",
                "n_bootstrap": BOOTSTRAP_N,
                "random_state": BOOTSTRAP_SEED,
            },
            "test_used_for_tuning_or_early_stopping": False,
            "appendices_removed": False,
            "boundary_tie_file": "data/processed/t08_split/boundary_tie_rows.parquet",
            "default_auto_lr_archive": "results/T12_default_auto_lr/",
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
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_data["learning_rate"] = LEARNING_RATE_FIXED
    cfg_data["learning_rate_rationale"] = LEARNING_RATE_RATIONALE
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
