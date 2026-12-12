"""T11 (SHOR-12): Baseline LightGBM training on CIC-IDS2017 & LYCOS-IDS2017 (5 seeds 42..46).

- Uses exact finalized T08 6-class chronological split (no re-splitting, zero Heartbleed).
- Uses baseline T05 feature matrices (70 CIC / 73 LYCOS features, appendices NOT removed).
- Fixed hyperparameters per SHOR-12 ticket (zero test-set tuning or test-set early stopping).
- Stratified bootstrap 95% CI (n=1,000, random_state=42) for Bot F1 and Macro-F1.
- Boundary-tie test sensitivity check using data/processed/t08_split/boundary_tie_rows.parquet.
- Direct side-by-side comparison table against T10 XGBoost on identical split, seeds, and metrics.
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

LGB_PARAMS: dict[str, Any] = {
    "num_leaves": 31,
    "learning_rate": 0.05,
    "n_estimators": 400,
    "boosting_type": "gbdt",
    "objective": "multiclass",
    "num_class": NUM_CLASSES,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "device": "cpu",
    "n_jobs": 16,
    "force_col_wise": True,
    "deterministic": True,
    "early_stopping_rounds": None,
    "verbose": -1,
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
    """Train 5 LightGBM models (seeds 42..46), evaluate full test & no-boundary-tie test."""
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
        "confusion_matrices": cms,
        "bot_diag": bot_diag,
    }


def build_xgb_vs_lgb_comparison(
    lgb_cic: dict[str, Any],
    lgb_lyc: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build direct side-by-side comparison against T10 XGBoost on identical split/seeds/metrics."""
    with (PROJECT_ROOT / "results" / "T10" / "metrics_summary_5seeds.csv").open("r", encoding="utf-8", newline="") as f:
        xgb_sum = {r["dataset"]: r for r in csv.DictReader(f)}
    with (PROJECT_ROOT / "results" / "T10" / "bot_bootstrap_ci.csv").open("r", encoding="utf-8", newline="") as f:
        xgb_boot = {
            r["dataset"]: r for r in csv.DictReader(f) if int(r["seed"]) == 42
        }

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

    rows: list[dict[str, Any]] = []
    for ds_name, lgb_res in (("CIC-IDS2017", lgb_cic), ("LYCOS-IDS2017", lgb_lyc)):
        xs = xgb_sum[ds_name]
        ls = lgb_res["summary_row"]
        for mk, pref in compare_metrics:
            xv = float(xs[f"{mk}_mean"])
            xstd = float(xs[f"{mk}_std"])
            lv = float(ls[f"{mk}_mean"])
            lstd = float(ls[f"{mk}_std"])
            diff_pp = (lv - xv) * 100.0
            if abs(diff_pp) < 1e-6:
                winner = "tie"
            elif (pref == "higher" and lv > xv) or (pref == "lower" and lv < xv):
                winner = "LightGBM"
            else:
                winner = "XGBoost"
            rows.append(
                {
                    "dataset": ds_name,
                    "metric": mk,
                    "xgb_mean": round(xv, 6),
                    "xgb_std": round(xstd, 6),
                    "lgb_mean": round(lv, 6),
                    "lgb_std": round(lstd, 6),
                    "lgb_minus_xgb_pp": round(diff_pp, 4),
                    "better_model": winner,
                }
            )
        xb = xgb_boot[ds_name]
        lb = lgb_res["boot_rows"][0]
        rows.append(
            {
                "dataset": ds_name,
                "metric": "bot_f1_boot95_ci",
                "xgb_mean": round(float(xb["bot_f1_point"]), 6),
                "xgb_std": f"[{float(xb['bot_f1_ci_lower_95'])*100:.2f}%, {float(xb['bot_f1_ci_upper_95'])*100:.2f}%]",
                "lgb_mean": round(float(lb["bot_f1_point"]), 6),
                "lgb_std": f"[{lb['bot_f1_ci_lower_95']*100:.2f}%, {lb['bot_f1_ci_upper_95']*100:.2f}%]",
                "lgb_minus_xgb_pp": round((lb["bot_f1_point"] - float(xb["bot_f1_point"])) * 100.0, 4),
                "better_model": "LightGBM"
                if lb["bot_f1_point"] > float(xb["bot_f1_point"])
                else ("XGBoost" if lb["bot_f1_point"] < float(xb["bot_f1_point"]) else "tie"),
            }
        )
    return rows


def write_report(
    results_dir: Path,
    cic_res: dict[str, Any],
    lyc_res: dict[str, Any],
    comp_rows: list[dict[str, Any]],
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

    def _comp_tbl(ds_name: str) -> str:
        lines = []
        for r in comp_rows:
            if r["dataset"] != ds_name:
                continue
            if r["metric"] == "bot_f1_boot95_ci":
                lines.append(
                    f"| `Bot F1 (95% CI)` | {r['xgb_mean']*100:.2f}% `{r['xgb_std']}` | "
                    f"{r['lgb_mean']*100:.2f}% `{r['lgb_std']}` | {r['lgb_minus_xgb_pp']:+.4f} pp | **{r['better_model']}** |"
                )
            else:
                lines.append(
                    f"| `{r['metric']}` | {r['xgb_mean']*100:.4f}% ± {r['xgb_std']*100:.4f}% | "
                    f"{r['lgb_mean']*100:.4f}% ± {r['lgb_std']*100:.4f}% | {r['lgb_minus_xgb_pp']:+.4f} pp | **{r['better_model']}** |"
                )
        return "\n".join(lines)

    c_sum = cic_res["summary_row"]
    l_sum = lyc_res["summary_row"]
    c_b42 = cic_res["boot_rows"][0]
    l_b42 = lyc_res["boot_rows"][0]
    c_bd = cic_res["bot_diag"]
    l_bd = lyc_res["bot_diag"]

    md = f"""# Báo cáo huấn luyện LightGBM baseline (5 seed) — T11 (`SHOR-12`, CHECKPOINT)

- **Thời điểm chạy**: `{now_vn_iso()}`
- **Phạm vi dữ liệu & split**:
  - Đúng **6 nhóm đích sau T06** (không Heartbleed, **chưa loại appendices** — baseline T11; loại appendices thuộc T15).
  - Dùng nguyên bảng chỉ mục T08 (`cic_split_indices.parquet=388253a4`, `lycos_split_indices.parquet=78796bde`), không chia lại.
  - Đặc trưng baseline T05: **70** đặc trưng CIC-IDS2017 / **73** đặc trưng LYCOS-IDS2017 (0 cột định danh/Timestamp/nhãn).
- **Cấu hình LightGBM cố định (không dùng tập test để chọn siêu tham số hay early stopping)**:
  - Phiên bản: `lightgbm {lgb.__version__}`
  - Siêu tham số: `num_leaves={LGB_PARAMS['num_leaves']}`, `learning_rate={LGB_PARAMS['learning_rate']}`, `n_estimators={LGB_PARAMS['n_estimators']}`, `boosting_type={LGB_PARAMS['boosting_type']}`, `objective={LGB_PARAMS['objective']}`, `num_class={LGB_PARAMS['num_class']}`, `subsample={LGB_PARAMS['subsample']}`, `colsample_bytree={LGB_PARAMS['colsample_bytree']}`, `device={LGB_PARAMS['device']}`, `n_jobs={LGB_PARAMS['n_jobs']}`, `force_col_wise={LGB_PARAMS['force_col_wise']}`, `deterministic={LGB_PARAMS['deterministic']}`, `early_stopping_rounds=None`.
  - Danh sách 5 seed cố định: `{SEEDS}`.

## 1. Kết quả LightGBM 5 seed (`mean ± std`, đơn vị %)

| Bộ dữ liệu | F1 Macro | F1 Micro (=Acc) | F1 Weighted | MCC | FPR | Benign | DoS/DDoS | PortScan | Brute Force | Web Attack | Bot |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CIC-IDS2017** | **{_fmt_ms(c_sum, 'f1_macro')}** | {_fmt_ms(c_sum, 'f1_micro')} | {_fmt_ms(c_sum, 'f1_weighted')} | {_fmt_ms(c_sum, 'mcc')} | {_fmt_ms(c_sum, 'fpr')} | {_fmt_ms(c_sum, 'f1_Benign')} | {_fmt_ms(c_sum, 'f1_DoS_DDoS')} | {_fmt_ms(c_sum, 'f1_PortScan')} | {_fmt_ms(c_sum, 'f1_Brute_Force')} | {_fmt_ms(c_sum, 'f1_Web_Attack')} | **{_fmt_ms(c_sum, 'f1_Bot')}** |
| **LYCOS-IDS2017** | **{_fmt_ms(l_sum, 'f1_macro')}** | {_fmt_ms(l_sum, 'f1_micro')} | {_fmt_ms(l_sum, 'f1_weighted')} | {_fmt_ms(l_sum, 'mcc')} | {_fmt_ms(l_sum, 'fpr')} | {_fmt_ms(l_sum, 'f1_Benign')} | {_fmt_ms(l_sum, 'f1_DoS_DDoS')} | {_fmt_ms(l_sum, 'f1_PortScan')} | {_fmt_ms(l_sum, 'f1_Brute_Force')} | {_fmt_ms(l_sum, 'f1_Web_Attack')} | **{_fmt_ms(l_sum, 'f1_Bot')}** |

## 2. Bootstrap 95% CI cho F1 lớp `Bot` (Stratified Bootstrap, `n={BOOTSTRAP_N}`, `random_state={BOOTSTRAP_SEED}`)

| Bộ dữ liệu | `n_test` lớp `Bot` | Point Estimate (`Bot` F1) | 95% CI Lower | 95% CI Upper | Độ rộng CI (pp) | Macro-F1 95% CI |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **CIC-IDS2017** (seed 42) | {c_b42['n_test_target_class']:,} | **{c_b42['bot_f1_point']*100:.2f}%** | {c_b42['bot_f1_ci_lower_95']*100:.2f}% | {c_b42['bot_f1_ci_upper_95']*100:.2f}% | {(c_b42['bot_f1_ci_upper_95'] - c_b42['bot_f1_ci_lower_95'])*100:.2f} pp | `[{c_b42['macro_f1_ci_lower_95']*100:.2f}%, {c_b42['macro_f1_ci_upper_95']*100:.2f}%]` |
| **LYCOS-IDS2017** (seed 42) | {l_b42['n_test_target_class']:,} | **{l_b42['bot_f1_point']*100:.2f}%** | {l_b42['bot_f1_ci_lower_95']*100:.2f}% | {l_b42['bot_f1_ci_upper_95']*100:.2f}% | {(l_b42['bot_f1_ci_upper_95'] - l_b42['bot_f1_ci_lower_95'])*100:.2f} pp | `[{l_b42['macro_f1_ci_lower_95']*100:.2f}%, {l_b42['macro_f1_ci_upper_95']*100:.2f}%]` |

- Chẩn đoán `Bot` (seed 42):
  - **CIC-IDS2017**: `Precision = {c_bd['seed42_precision']*100:.2f}%`, `Recall = {c_bd['seed42_recall']*100:.2f}%`, `F1 = {c_bd['seed42_f1']*100:.2f}%` (`TP={c_bd['tp']}`, `FN={c_bd['fn']}`, `FP={c_bd['fp']}`, FP nguồn: `{c_bd['false_positives_from']}`).
  - **LYCOS-IDS2017**: `Precision = {l_bd['seed42_precision']*100:.2f}%`, `Recall = {l_bd['seed42_recall']*100:.2f}%`, `F1 = {l_bd['seed42_f1']*100:.2f}%` (`TP={l_bd['tp']}`, `FN={l_bd['fn']}`, `FP={l_bd['fp']}`, FP nguồn: `{l_bd['false_positives_from']}`).

## 3. Sensitivity check `boundary_tie` (dùng `boundary_tie_rows.parquet`, `sha256=61d3a2ad`)
### CIC-IDS2017 (`503,991 -> 487,083` mẫu test; loại `16,908` dòng test trong `52,018` `boundary_tie_rows.parquet`)
| Chỉ số | Trước loại biên | Sau loại biên | Chênh lệch (`delta_pp`) |
| :--- | ---: | ---: | ---: |
{_sens_tbl(cic_res['sens_rows'])}

### LYCOS-IDS2017 (`367,500 -> 367,500` mẫu test; `0` dòng biên)
- `0` dòng thuộc `boundary_tie_rows.parquet` → mọi chỉ số **bất biến (`0.0000 pp`)**.

## 4. So sánh trực tiếp XGBoost (`T10`) vs LightGBM (`T11`) trên cùng split T08, cùng 5 seed 42–46

### CIC-IDS2017 (70 đặc trưng)
| Chỉ số | XGBoost (`T10`) | LightGBM (`T11`) | `LGB - XGB` | Tốt hơn |
| :--- | ---: | ---: | ---: | :--- |
{_comp_tbl('CIC-IDS2017')}

### LYCOS-IDS2017 (73 đặc trưng)
| Chỉ số | XGBoost (`T10`) | LightGBM (`T11`) | `LGB - XGB` | Tốt hơn |
| :--- | ---: | ---: | ---: | :--- |
{_comp_tbl('LYCOS-IDS2017')}

## 5. Tài nguyên, ngân sách đĩa & Hash bằng chứng
- RAM đỉnh (`PeakWorkingSetSize`): **{disk_and_ram['peak_ram_mb']} MiB**
- Dung lượng `data/processed/t11_aux/` (10 mô hình `.txt` + 10 dự đoán test `.npy`): **{disk_and_ram['t11_aux_mb']} MiB**
- Dung lượng `results/T11/`: **{disk_and_ram['results_t11_mb']} MiB**
- `data/raw` = **{disk_and_ram['data_raw_gb']} GB**, `data/processed` = **{disk_and_ram['data_processed_gb']} GB**, tổng = **{disk_and_ram['total_data_gb']} GB** (`<= 10 GB`: `{disk_and_ram['within_10gb_budget']}`)
- Dung lượng trống ổ `D:`: **{disk_and_ram['disk_free_gb']} GB** (`>= 20 GB`: `{disk_and_ram['above_20gb_floor']}`)
- **Hash bằng chứng (`results/T11/`)**:
  - `metrics_per_seed.csv`: `{artifact_hashes['metrics_per_seed.csv'][:8]}`
  - `metrics_summary_5seeds.csv`: `{artifact_hashes['metrics_summary_5seeds.csv'][:8]}`
  - `bot_bootstrap_ci.csv`: `{artifact_hashes['bot_bootstrap_ci.csv'][:8]}`
  - `boundary_tie_sensitivity.csv`: `{artifact_hashes['boundary_tie_sensitivity.csv'][:8]}`
  - `xgb_vs_lgb_comparison.csv`: `{artifact_hashes['xgb_vs_lgb_comparison.csv'][:8]}`
  - `confusion_matrices.json`: `{artifact_hashes['confusion_matrices.json'][:8]}`
  - `models_manifest.csv`: `{artifact_hashes['models_manifest.csv'][:8]}`

## 6. CHECKPOINT chờ duyệt
- Dừng tại trạng thái `In Progress` chờ người dùng duyệt bảng kết quả 5 seed LightGBM, bootstrap 95% CI cho `Bot` F1, sensitivity `boundary_tie`, và bảng so sánh trực tiếp XGBoost vs LightGBM trước khi chuyển `SHOR-12` sang `Done`.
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

    comp_rows = build_xgb_vs_lgb_comparison(cic_res, lyc_res)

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
    _write_csv(p_comp, comp_rows)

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
        "xgb_vs_lgb_comparison.csv": sha256_file(p_comp),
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

    p_rep = write_report(results_dir, cic_res, lyc_res, comp_rows, disk_and_ram, artifact_hashes)
    artifact_hashes["t11_report.md"] = sha256_file(p_rep)
    dur_sec = round(time.perf_counter() - t0, 2)

    save_run_config(
        output_dir=results_dir,
        ticket="SHOR-12/T11",
        seed=SEEDS[0],
        params={
            "lightgbm_version": lgb.__version__,
            "seeds": SEEDS,
            "hyperparameters": LGB_PARAMS,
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
