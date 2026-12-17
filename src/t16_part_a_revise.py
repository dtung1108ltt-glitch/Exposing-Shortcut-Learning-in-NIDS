"""T16 (SHOR-17) Part A revision & unified report builder (zero retraining of 64-feature models).

Strictly post-processes the saved 64-feature prediction cache (data/processed/t16_aux/t16_test_ypred.npz)
and T16 CSV/JSON artifacts to satisfy every conditional approval item A.1-A.8:
  A.1: Separate columns for 5-seed mean +/- std, pooled 5-seed confusion-matrix bootstrap 95% CI,
       and seed-42 bootstrap 95% CI explicitly labeled "CI bootstrap của seed 42 (không phải của giá trị trung bình)".
       Never place a CI from a different source inside the same cell next to mean.
  A.2: Explicit note that XGBoost uses subsample=1.0, colsample_bytree=1.0, tree_method='hist' on GPU
       (deterministic -> std=0.00% across 5 seeds; not evidence of stability).
  A.3: Add attack miss rate (FNR = 1 - pooled binary attack recall = P(y_hat=Benign | y in Attack))
       and per-class attack recall for both cross-dataset directions; correct interpretation so
       CIC->LYCOS is clearly attributed to missed attacks (PortScan, DoS/DDoS), never calling
       lower FPR + higher FNR an "improvement".
  A.4: Record Bot support (147 LYCOS test, 392 CIC test) and explicitly mark all Bot F1 figures as
       "không đáng tin vì mẫu nhỏ và biến thiên lớn giữa mô hình"; never use Bot F1 as evidence.
  A.5: Separate Section 6 cause analysis into two groups: (a) 20 flag_buggy=True features are
       "lỗi phía CIC" / "đặc trưng mà định nghĩa CIC và LYCOS không tương đương" (used only to
       explain LYCOS->CIC, NOT shortcuts for LYCOS models); (b) remove any claim assigning
       45.8-50.9% LYCOS gain as evidence of shortcut learning.
  A.6: Document exact hyperparameter provenance (LightGBM stability params approved in SHOR-12/T11
       commentId=10034/10035; CatBoost lr=0.1 approved in SHOR-13/T12 commentId=10040), both from
       training-only leaf-magnitude audits, with written confirmation of zero test-set selection.
  A.7: Verbatim AC3 conclusion specified by the user; completely forbid "XÁC NHẬN MẠNH".
  A.8: Explicitly report the T09 appendices finding on LYCOS->CIC: removing appendices drops
       CatBoost FPR (seed 42) from 3.5665% (~3.567%) to 0.0488% (~73x) while Macro-F1 (6) only
       rises +1.19 to +2.22 pp -> partial evidence for false alarms from appendices, not a full
       explanation of cross-dataset degradation.

If Part B.1 (harmonized 40-feature results) and Part B.2 (label audit results) exist under
results/T16/, this builder also integrates them into results/T16/t16_report.md,
results/T16/jira_checkpoint_comment.md, and results/T16/run_config.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.t03_clean import MAX_TOTAL_DATA_GB, MIN_FREE_DISK_GB, get_dir_size_bytes, get_free_gb
from src.t06_sync_labels import TARGET_CLASSES
from src.t10_xgboost import BOOTSTRAP_N, BOOTSTRAP_SEED, NUM_CLASSES, SEEDS
from src.t14_rq1_eval import BOT_IDX, NON_BOT_IDXS
from src.t15_ablation_appendices import _write_csv
from src.t16_cross_dataset import DIRECTIONS, T16_MODELS
from src.utils import PROJECT_ROOT, now_vn_iso, sha256_file

VERBATIM_AC3_CONCLUSION = (
    "Khi đánh giá chéo giữa CIC-IDS2017 và LYCOS-IDS2017 (cùng PCAP, hai trình trích xuất khác nhau) "
    "trên 64 đặc trưng ánh xạ 1-1, Macro-F1 (6 lớp) của ba mô hình Boosting giảm 26 đến 30 điểm "
    "(CIC→LYCOS) và 64 đến 77 điểm (LYCOS→CIC) so với đánh giá nội miền. Suy giảm chủ yếu do bỏ sót "
    "PortScan và DoS (CIC→LYCOS) và do cảnh báo giả/bỏ sót ở nhiều lớp (LYCOS→CIC). Kết quả cho thấy "
    "mô hình không chuyển giao giữa hai bộ dữ liệu, nhưng KHÔNG đủ để kết luận về hiệu năng triển khai "
    "thực tế (chưa có dữ liệu ngoài IDS2017) và chưa tách được nguyên nhân: đặc trưng lỗi, lệch ngữ nghĩa "
    "cờ TCP, khác biệt về nhãn và phân phối thời gian. Việc quy nguyên nhân cho đường tắt cần kết quả "
    "T17 đến T19."
)


def compute_fnr_from_cm(cm: np.ndarray) -> dict[str, float]:
    """Compute binary pooled attack FNR & exact-class attack FNR from a 6x6 confusion matrix.

    - fnr_attack_binary = P(y_hat == Benign | y in Attack) = 1 - P(y_hat in Attack | y in Attack)
    - fnr_attack_exact_class = 1 - sum_{c>0} CM[c, c] / sum_{c>0} CM[c, :]
    """
    cm_f = cm.astype(np.float64)
    att_tot = float(cm_f[1:, :].sum())
    if att_tot <= 0.0:
        return {
            "fnr_attack_binary": 0.0,
            "recall_attack_pooled_binary": 1.0,
            "fnr_attack_exact_class": 0.0,
        }
    att_to_benign = float(cm_f[1:, 0].sum())
    att_exact_tp = float(np.diag(cm_f)[1:].sum())
    fnr_bin = att_to_benign / att_tot
    fnr_exact = 1.0 - (att_exact_tp / att_tot)
    return {
        "fnr_attack_binary": fnr_bin,
        "recall_attack_pooled_binary": 1.0 - fnr_bin,
        "fnr_attack_exact_class": fnr_exact,
    }


def stratified_bootstrap_cm_full(
    cm: np.ndarray,
    n_bootstrap: int = BOOTSTRAP_N,
    random_state: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Stratified multinomial bootstrap 95% CI on a 6x6 confusion matrix (incl. MCC and FNR)."""
    rng = np.random.default_rng(random_state)
    row_sums = cm.sum(axis=1).astype(np.int64)
    row_probs = cm.astype(np.float64) / np.maximum(row_sums[:, None], 1)

    accs = np.empty(n_bootstrap, dtype=np.float64)
    f1_6 = np.empty(n_bootstrap, dtype=np.float64)
    f1_5 = np.empty(n_bootstrap, dtype=np.float64)
    mccs = np.empty(n_bootstrap, dtype=np.float64)
    fprs = np.empty(n_bootstrap, dtype=np.float64)
    fnrs = np.empty(n_bootstrap, dtype=np.float64)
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
        att_sup = float(sup[1:].sum())
        fnrs[b] = float(bcm[1:, 0].sum() / att_sup) if att_sup > 0.0 else 0.0
        f1_bot[b] = f1[BOT_IDX]

        c_val = float(tp.sum())
        num = c_val * total - float(np.dot(pred_pos, sup))
        den_sq = (total * total - float(np.dot(pred_pos, pred_pos))) * (
            total * total - float(np.dot(sup, sup))
        )
        mccs[b] = float(num / np.sqrt(den_sq)) if den_sq > 0.0 else 0.0

    def _ci(arr: np.ndarray) -> tuple[float, float]:
        return round(float(np.percentile(arr, 2.5)), 6), round(float(np.percentile(arr, 97.5)), 6)

    acc_lo, acc_hi = _ci(accs)
    f6_lo, f6_hi = _ci(f1_6)
    f5_lo, f5_hi = _ci(f1_5)
    mcc_lo, mcc_hi = _ci(mccs)
    fpr_lo, fpr_hi = _ci(fprs)
    fnr_lo, fnr_hi = _ci(fnrs)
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
        "fnr_attack_binary_ci95_low": fnr_lo,
        "fnr_attack_binary_ci95_high": fnr_hi,
        "bot_f1_ci95_low": bot_lo,
        "bot_f1_ci95_high": bot_hi,
    }


def _fmt_pct(mean: float, std: float | None = None, dec: int = 2) -> str:
    if std is None:
        return f"{mean * 100:.{dec}f}%"
    return f"{mean * 100:.{dec}f}% ± {std * 100:.{dec}f}%"


def _fmt_ci(lo: float, hi: float, dec: int = 2) -> str:
    return f"`[{lo * 100:.{dec}f}%, {hi * 100:.{dec}f}%]`"


def _fmt_pp(delta: float, dec: int = 2) -> str:
    return f"{delta * 100:+.{dec}f} pp"


def enrich_part_a_tables() -> dict[str, Any]:
    """Recompute pooled 5-seed CM bootstrap CIs and FNR strictly from saved 64-feature y_pred."""
    results_dir = PROJECT_ROOT / "results/T16"
    npz_path = PROJECT_ROOT / "data/processed/t16_aux/t16_test_ypred.npz"
    cic_split_path = PROJECT_ROOT / "data/processed/t08_split/cic_split_indices.parquet"
    lyc_split_path = PROJECT_ROOT / "data/processed/t08_split/lycos_split_indices.parquet"

    sp_cic = pd.read_parquet(cic_split_path, columns=["chrono_split", "class_id"])
    y_cic_te = sp_cic.loc[sp_cic["chrono_split"] == "test", "class_id"].to_numpy(dtype=np.int32)
    del sp_cic

    sp_lyc = pd.read_parquet(lyc_split_path, columns=["chrono_split", "class_id"])
    y_lyc_te = sp_lyc.loc[sp_lyc["chrono_split"] == "test", "class_id"].to_numpy(dtype=np.int32)
    del sp_lyc

    assert len(y_cic_te) == 503_991 and len(y_lyc_te) == 367_500

    npz = np.load(npz_path)
    cm_json_path = results_dir / "t16_confusion_matrices.json"
    cm_payload = json.loads(cm_json_path.read_text(encoding="utf-8"))

    per_seed_df = pd.read_csv(results_dir / "t16_metrics_per_seed.csv")
    summary_df = pd.read_csv(results_dir / "t16_cross_dataset_summary.csv")
    per_class_df = pd.read_csv(results_dir / "t16_per_class_metrics.csv")
    fa_df = pd.read_csv(results_dir / "t16_false_alarms_10m.csv")

    slug_map = {m: s for m, s in T16_MODELS}

    # 1. Reconstruct exact per-seed integer CMs and verify bit-for-bit against saved CMs
    per_seed_fnr_map: dict[tuple[str, str, int], dict[str, float]] = {}
    pooled_cms: dict[tuple[str, str], np.ndarray] = {}
    seed42_cms: dict[tuple[str, str], np.ndarray] = {}

    for model_name, slug in T16_MODELS:
        for dir_key, _, tgt_ds, _ in DIRECTIONS:
            y_true = y_cic_te if tgt_ds == "CIC-IDS2017" else y_lyc_te
            cms_list: list[np.ndarray] = []
            for seed in SEEDS:
                k_npz = f"{slug}_{dir_key.replace('->', '_to_')}_s{seed}"
                y_pred = npz[k_npz].astype(np.int32)
                cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
                cms_list.append(cm)
                per_seed_fnr_map[(model_name, dir_key, seed)] = compute_fnr_from_cm(cm)
                if seed == 42:
                    seed42_cms[(model_name, dir_key)] = cm

            cm_pooled = np.sum(np.stack(cms_list, axis=0), axis=0).astype(np.int64)
            pooled_cms[(model_name, dir_key)] = cm_pooled

            # Verify exact bit-for-bit match against previously saved seed_42 and mean_5seeds
            saved_entry = cm_payload["directions"][f"{model_name}::{dir_key}"]
            assert np.array_equal(np.asarray(saved_entry["seed_42"]), seed42_cms[(model_name, dir_key)]), (
                f"Seed-42 CM mismatch for {model_name}::{dir_key}"
            )
            cm_mean_calc = np.round(cm_pooled / len(SEEDS), 2)
            max_mean_diff = float(np.max(np.abs(cm_mean_calc - np.asarray(saved_entry["mean_5seeds"]))))
            assert max_mean_diff <= 0.011, f"Mean CM mismatch {max_mean_diff} for {model_name}::{dir_key}"

            saved_entry["pooled_5seeds"] = cm_pooled.tolist()

    cm_payload["notes"] = {
        "seed_42": "Ma trận nhầm lẫn của riêng seed 42 (N_test mẫu).",
        "mean_5seeds": "Trung bình cộng từng ô của 5 ma trận nhầm lẫn qua seed 42–46.",
        "pooled_5seeds": "Tổng nguyên 5 ma trận nhầm lẫn qua seed 42–46 (5 × N_test dự đoán), dùng cho CI bootstrap gộp 5 seed.",
    }
    cm_json_path.write_text(json.dumps(cm_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 2. Enrich t16_metrics_per_seed.csv with FNR columns
    fnr_bin_col = []
    rec_att_col = []
    fnr_exact_col = []
    for _, r in per_seed_df.iterrows():
        d = per_seed_fnr_map[(str(r["model"]), str(r["direction"]), int(r["seed"]))]
        fnr_bin_col.append(round(d["fnr_attack_binary"], 6))
        rec_att_col.append(round(d["recall_attack_pooled_binary"], 6))
        fnr_exact_col.append(round(d["fnr_attack_exact_class"], 6))
    per_seed_df["fnr_attack_binary"] = fnr_bin_col
    per_seed_df["recall_attack_pooled_binary"] = rec_att_col
    per_seed_df["fnr_attack_exact_class"] = fnr_exact_col
    per_seed_df.to_csv(results_dir / "t16_metrics_per_seed.csv", index=False)

    # 3. Enrich t16_cross_dataset_summary.csv with FNR & pooled-5-seed bootstrap CIs
    new_cols: dict[str, list[Any]] = {
        "fnr_attack_binary_mean": [],
        "fnr_attack_binary_std": [],
        "recall_attack_pooled_binary_mean": [],
        "recall_attack_pooled_binary_std": [],
        "fnr_attack_exact_class_mean": [],
        "fnr_attack_exact_class_std": [],
        "fnr_attack_binary_ci95_low": [],
        "fnr_attack_binary_ci95_high": [],
        "pooled5_f1_macro_6cls_ci95_low": [],
        "pooled5_f1_macro_6cls_ci95_high": [],
        "pooled5_f1_macro_5cls_no_bot_ci95_low": [],
        "pooled5_f1_macro_5cls_no_bot_ci95_high": [],
        "pooled5_mcc_ci95_low": [],
        "pooled5_mcc_ci95_high": [],
        "pooled5_fpr_ci95_low": [],
        "pooled5_fpr_ci95_high": [],
        "pooled5_false_alarms_10m_ci95_low": [],
        "pooled5_false_alarms_10m_ci95_high": [],
        "pooled5_fnr_attack_binary_ci95_low": [],
        "pooled5_fnr_attack_binary_ci95_high": [],
        "pooled5_bot_f1_ci95_low": [],
        "pooled5_bot_f1_ci95_high": [],
    }

    pooled_boot_map: dict[tuple[str, str], dict[str, float]] = {}
    s42_boot_map: dict[tuple[str, str], dict[str, float]] = {}

    for _, r in summary_df.iterrows():
        m_name = str(r["model"])
        d_key = str(r["direction"])
        sub = per_seed_df[(per_seed_df["model"] == m_name) & (per_seed_df["direction"] == d_key)]

        for col in ["fnr_attack_binary", "recall_attack_pooled_binary", "fnr_attack_exact_class"]:
            vals = sub[col].to_numpy(dtype=np.float64)
            new_cols[f"{col}_mean"].append(round(float(vals.mean()), 6))
            new_cols[f"{col}_std"].append(round(float(vals.std(ddof=1)), 6))

        b_s42 = stratified_bootstrap_cm_full(seed42_cms[(m_name, d_key)])
        b_p5 = stratified_bootstrap_cm_full(pooled_cms[(m_name, d_key)])
        s42_boot_map[(m_name, d_key)] = b_s42
        pooled_boot_map[(m_name, d_key)] = b_p5

        new_cols["fnr_attack_binary_ci95_low"].append(b_s42["fnr_attack_binary_ci95_low"])
        new_cols["fnr_attack_binary_ci95_high"].append(b_s42["fnr_attack_binary_ci95_high"])
        for k in [
            "f1_macro_6cls_ci95_low",
            "f1_macro_6cls_ci95_high",
            "f1_macro_5cls_no_bot_ci95_low",
            "f1_macro_5cls_no_bot_ci95_high",
            "mcc_ci95_low",
            "mcc_ci95_high",
            "fpr_ci95_low",
            "fpr_ci95_high",
            "false_alarms_10m_ci95_low",
            "false_alarms_10m_ci95_high",
            "fnr_attack_binary_ci95_low",
            "fnr_attack_binary_ci95_high",
            "bot_f1_ci95_low",
            "bot_f1_ci95_high",
        ]:
            new_cols[f"pooled5_{k}"].append(b_p5[k])

    for k, v in new_cols.items():
        summary_df[k] = v
    summary_df.to_csv(results_dir / "t16_cross_dataset_summary.csv", index=False)

    # 4. Enrich t16_false_alarms_10m.csv with pooled-5-seed CIs, FNR, and per-class attack recalls
    sum_idx = summary_df.set_index(["model", "direction"])
    pc_idx = per_class_df.set_index(["model", "direction", "class_name"])

    fa_extra: dict[str, list[Any]] = {
        "lycos_to_cic_64_fa10m_pooled5_ci95_low": [],
        "lycos_to_cic_64_fa10m_pooled5_ci95_high": [],
        "lycos_to_cic_64_fnr_attack_mean": [],
        "lycos_to_cic_64_fnr_attack_std": [],
        "cic_to_cic_64_fnr_attack_mean": [],
        "cic_to_lycos_64_fa10m_pooled5_ci95_low": [],
        "cic_to_lycos_64_fa10m_pooled5_ci95_high": [],
        "cic_to_lycos_64_fnr_attack_mean": [],
        "cic_to_lycos_64_fnr_attack_std": [],
        "lycos_to_lycos_64_fnr_attack_mean": [],
    }
    attack_classes = [c for c in TARGET_CLASSES if c != "Benign"]
    for d_slug in ["cic_to_lycos", "lycos_to_cic"]:
        for cname in attack_classes:
            cslug = cname.lower().replace("/", "_").replace(" ", "_")
            fa_extra[f"{d_slug}_recall_{cslug}_mean"] = []

    for _, r in fa_df.iterrows():
        m_name = str(r["model"])
        l2c = sum_idx.loc[(m_name, "LYCOS->CIC")]
        c2c = sum_idx.loc[(m_name, "CIC->CIC")]
        c2l = sum_idx.loc[(m_name, "CIC->LYCOS")]
        l2l = sum_idx.loc[(m_name, "LYCOS->LYCOS")]

        fa_extra["lycos_to_cic_64_fa10m_pooled5_ci95_low"].append(float(l2c["pooled5_false_alarms_10m_ci95_low"]))
        fa_extra["lycos_to_cic_64_fa10m_pooled5_ci95_high"].append(float(l2c["pooled5_false_alarms_10m_ci95_high"]))
        fa_extra["lycos_to_cic_64_fnr_attack_mean"].append(float(l2c["fnr_attack_binary_mean"]))
        fa_extra["lycos_to_cic_64_fnr_attack_std"].append(float(l2c["fnr_attack_binary_std"]))
        fa_extra["cic_to_cic_64_fnr_attack_mean"].append(float(c2c["fnr_attack_binary_mean"]))

        fa_extra["cic_to_lycos_64_fa10m_pooled5_ci95_low"].append(float(c2l["pooled5_false_alarms_10m_ci95_low"]))
        fa_extra["cic_to_lycos_64_fa10m_pooled5_ci95_high"].append(float(c2l["pooled5_false_alarms_10m_ci95_high"]))
        fa_extra["cic_to_lycos_64_fnr_attack_mean"].append(float(c2l["fnr_attack_binary_mean"]))
        fa_extra["cic_to_lycos_64_fnr_attack_std"].append(float(c2l["fnr_attack_binary_std"]))
        fa_extra["lycos_to_lycos_64_fnr_attack_mean"].append(float(l2l["fnr_attack_binary_mean"]))

        for d_key, d_slug in [("CIC->LYCOS", "cic_to_lycos"), ("LYCOS->CIC", "lycos_to_cic")]:
            for cname in attack_classes:
                cslug = cname.lower().replace("/", "_").replace(" ", "_")
                rec_val = float(pc_idx.loc[(m_name, d_key, cname), "recall_mean"])
                fa_extra[f"{d_slug}_recall_{cslug}_mean"].append(round(rec_val, 6))

    for k, v in fa_extra.items():
        fa_df[k] = v
    fa_df.to_csv(results_dir / "t16_false_alarms_10m.csv", index=False)

    return {
        "n_models": len(T16_MODELS),
        "n_directions": len(DIRECTIONS),
        "pooled_5seeds_added": True,
    }


def build_revised_report_and_jira() -> dict[str, Any]:
    """Generate results/T16/t16_report.md, jira_checkpoint_comment.md, and update run_config.json."""
    results_dir = PROJECT_ROOT / "results/T16"

    summary_df = pd.read_csv(results_dir / "t16_cross_dataset_summary.csv")
    per_class_df = pd.read_csv(results_dir / "t16_per_class_metrics.csv")
    per_seed_df = pd.read_csv(results_dir / "t16_metrics_per_seed.csv")
    dropped_df = pd.read_csv(results_dir / "t16_dropped_features.csv")
    sens_df = pd.read_csv(results_dir / "t16_sensitivity_checks.csv")
    fa_df = pd.read_csv(results_dir / "t16_false_alarms_10m.csv")
    shift_diag = json.loads((results_dir / "t16_shift_and_importance_diagnostics.json").read_text(encoding="utf-8"))
    audit_64 = json.loads((results_dir / "t16_numerical_stability_audit.json").read_text(encoding="utf-8"))
    run_cfg = json.loads((results_dir / "run_config.json").read_text(encoding="utf-8"))

    # Optional Part B.1 & B.2 artifacts
    b1_sum_path = results_dir / "t16_harmonized_40_summary.csv"
    b1_pc_path = results_dir / "t16_harmonized_40_per_class.csv"
    b1_feat_path = results_dir / "t16_harmonized_features.csv"
    b1_audit_path = results_dir / "t16_harmonized_40_stability_audit.json"
    has_b1 = b1_sum_path.exists() and b1_pc_path.exists() and b1_feat_path.exists() and b1_audit_path.exists()

    b2_daily_path = results_dir / "t16_label_audit_daily.csv"
    b2_rules_path = results_dir / "t16_label_audit_rules.json"
    b2_pd_path = results_dir / "t16_label_audit_portscan_dos.csv"
    has_b2 = b2_daily_path.exists() and b2_rules_path.exists() and b2_pd_path.exists()

    sum_idx = summary_df.set_index(["model", "direction"])
    pc_idx = per_class_df.set_index(["model", "direction", "class_name"])

    # Seed-42 CatBoost LYCOS->CIC FPR for A.8
    cb_l2c_s42 = per_seed_df[
        (per_seed_df["model"] == "CatBoost")
        & (per_seed_df["direction"] == "LYCOS->CIC")
        & (per_seed_df["seed"] == 42)
    ].iloc[0]
    cb_l2c_s42_fpr = float(cb_l2c_s42["fpr"])
    cb_l2c_noapp = sens_df[
        (sens_df["sensitivity_variant"] == "cic_test_no_appendices_h1")
        & (sens_df["model"] == "CatBoost")
    ].iloc[0]
    cb_l2c_noapp_fpr = float(cb_l2c_noapp["fpr"])
    cb_app_fpr_ratio = cb_l2c_s42_fpr / cb_l2c_noapp_fpr

    noapp_deltas = {
        str(r["model"]): float(r["delta_f1_6_vs_primary_s42"])
        for _, r in sens_df[sens_df["sensitivity_variant"] == "cic_test_no_appendices_h1"].iterrows()
    }

    raw_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data/raw") / (1024**3), 3)
    proc_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data/processed") / (1024**3), 3)
    total_data_gb = round(raw_gb + proc_gb, 3)
    free_d_gb = round(get_free_gb(PROJECT_ROOT), 3)

    lines: list[str] = [
        "# Báo cáo Thí nghiệm Liên bộ dữ liệu (Cross-dataset) — T16 (`SHOR-17`, CHECKPOINT chờ duyệt lại sau Phần A & B)",
        "",
        f"- **Thời điểm cập nhật báo cáo**: `{now_vn_iso()}` (không huấn luyện lại 30 mô hình 64 đặc trưng gốc chạy lúc `2026-12-17T08:08:30+07:00`).",
        "- **Giao thức không gian đặc trưng chung (64 đặc trưng)**: Chỉ sử dụng đúng **`64`** đặc trưng ánh xạ `1-1` từ từ điển `T07` (`results/T07/mapping.csv`, `mapping_status == 'mapped_1to1'`), giữ đúng thứ tự cột đối ứng giữa `CIC-IDS2017` và `LYCOS-IDS2017`, xác nhận `0` cột định danh (`assert_no_identifiers`).",
        "- **Chống rò rỉ & tính công bằng**: Huấn luyện `3` mô hình Boosting (`XGBoost`, `LightGBM` ổn định, `CatBoost lr=0.1`) × `2` miền nguồn × `5` seed cố định (`42–46`) = **`30`** mô hình trên đúng tập `Train` theo ranh giới thời gian `T08` (`CIC train = 2,015,950`, `LYCOS train = 1,469,987`), `0` chọn siêu tham số theo tập test. Đánh giá trên cả tập `Test` cùng miền (`in_domain_64`) lẫn tập `Test` chéo miền (`cross_dataset`: `LYCOS test = 367,500`, `CIC test = 503,991`).",
        "- **Nguồn gốc siêu tham số và xác nhận không dùng tập test (Mục A.6)**:",
        "  - **XGBoost (`SHOR-11/T10`)**: giữ nguyên 100% siêu tham số ticket (`max_depth=6, learning_rate=0.1, n_estimators=300, objective=multi:softprob, subsample=1.0, colsample_bytree=1.0, tree_method=hist, device=cuda`).",
        "  - **LightGBM (`SHOR-12/T11`)**: giữ nguyên 100% 4 siêu tham số ticket (`num_leaves=31, learning_rate=0.05, n_estimators=400, boosting_type=gbdt`) và bổ sung 3 tham số ổn định số học (`reg_lambda=1.0, max_delta_step=1.0, min_sum_hessian_in_leaf=1.0`) đã được người dùng phê duyệt tại `SHOR-12` (Jira `commentId=10034` & `10035`, `agent_log.txt` dòng 291 & 296). Quyết định dựa hoàn toàn trên **kiểm kê giá trị lá của mô hình sau huấn luyện** (`training_only_detectable=True`, lưu nguyên trạng tại `results/T11_default_unstable/discrepancy_lgb_explosion.json`, `sha256=4ba9065f`): bản mặc định LightGBM 4.7.0 (`reg_lambda=0.0, max_delta_step=0.0, min_sum_hessian_in_leaf=1e-3`) bùng nổ bước Newton tới `±3.22e7` trên `10/10` mô hình (`12,023–18,716` lá `|value| > 50`) và dừng sớm tràn số trên `2/10` mô hình (`2,370/2,400` và `1,920/2,400` cây). Ba giá trị bổ sung khớp điều chuẩn mặc định của XGBoost và chặn biên bước lá.",
        "  - **CatBoost (`SHOR-13/T12`)**: giữ nguyên 100% siêu tham số ticket (`depth=6, iterations=500, loss_function=MultiClass, l2_leaf_reg=3.0`) và cố định `learning_rate=0.1` theo phê duyệt phương án `(b)` của người dùng tại `SHOR-13` (Jira `commentId=10040`, `agent_log.txt` dòng 344). Quyết định dựa hoàn toàn trên **kiểm kê giá trị lá của mô hình sau huấn luyện** (`training_only_detectable=True`, lưu nguyên trạng tại `results/T12_default_auto_lr/discrepancy_cb_leaf_overshoot.json`, `sha256=c8d1e405`) và đối xứng giữa các thuật toán: do ticket không chỉ định `lr`, CatBoost GPU tự chọn `lr=0.5` (gấp 5× XGBoost và 10× LightGBM), gây `77/1,920,000` lá `|value| > 50` trên `7/10` mô hình (`max |leaf| = 655.67`); cố định `lr=0.1` khớp với XGBoost T10 và triệt tiêu hoàn toàn tràn lá (`0/1,920,000` lá `>50`).",
        "  - **Xác nhận bằng văn bản**: Các tham số trên của LightGBM và CatBoost **KHÔNG được chọn dựa trên tập test** (không tìm kiếm lưới, không tối ưu theo chỉ số test; chỉ áp một cấu hình cố định duy nhất dựa trên kiểm kê tràn lá tập huấn luyện và đối xứng chuẩn với XGBoost T10, được duyệt trước khi chạy lại).",
        "",
        "## 1. Bảng kết quả Cross-Dataset 2×2 trên 64 đặc trưng (AC1)",
        "",
        "> **Quy ước báo cáo CI (Mục A.1) & tính tất định XGBoost (Mục A.2)**:",
        "> - Mọi cột `mean ± std` được tính qua **5 seed cố định (`42–46`)**. KHÔNG đặt CI bootstrap của `seed 42` cạnh `mean` trong cùng một ô vì chúng khác nguồn.",
        "> - Hai nguồn CI được tách cột riêng biệt: **(i)** `CI 95% bootstrap gộp 5 seed` tính bằng bootstrap phân tầng (`n = 1,000, seed = 42`) trên **tổng nguyên 5 ma trận nhầm lẫn của 5 seed** (`5 × N_test` dự đoán); **(ii)** `CI bootstrap của seed 42 (không phải của giá trị trung bình)` tính trên ma trận nhầm lẫn riêng của `seed = 42` (`N_test` mẫu).",
        "> - **Lưu ý XGBoost (`std = 0.00%`)**: XGBoost chạy với `subsample = 1.0`, `colsample_bytree = 1.0`, `tree_method = 'hist'` trên GPU (thuật toán tất định hoàn toàn), nên cả 5 seed `42–46` tạo ra đúng cùng một mô hình và mọi ô đều có `std = 0.00%`. **Không dùng `std = 0.00%` của XGBoost làm bằng chứng về độ ổn định.**",
        "",
        "### 1a. Hiệu năng tổng thể (`Macro-F1`, `MCC`, `Accuracy`, đối chiếu nội miền 64 và T14 full)",
        "",
        "| Mô hình | Chiều (`Train → Test`) | Chế độ | `Macro-F1 (6)` (`mean ± std`, 5 seed) | `Macro-F1 (6)` CI 95% bootstrap gộp 5 seed | `Macro-F1 (6)` CI bootstrap của seed 42 (không phải của giá trị trung bình) | `Macro-F1 (5 bỏ Bot)` (`mean ± std`, 5 seed) | `MCC` (`mean ± std`, 5 seed) | `MCC` CI 95% bootstrap gộp 5 seed | `MCC` CI bootstrap của seed 42 (không phải của giá trị trung bình) | `Accuracy` (`mean ± std`, 5 seed) | Δ `F1(6)` vs Nguồn nội miền (64) | Δ `F1(6)` vs Đích nội miền (64) | T14 Đích (full) `F1(6)` |",
        "| :--- | :--- | :--- | ---: | :---: | :---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]

    for _, r in summary_df.iterrows():
        lines.append(
            f"| **{r['model']}** | `{r['direction']}` | `{r['regime']}` | "
            f"**{_fmt_pct(r['f1_macro_6cls_mean'], r['f1_macro_6cls_std'])}** | "
            f"{_fmt_ci(r['pooled5_f1_macro_6cls_ci95_low'], r['pooled5_f1_macro_6cls_ci95_high'])} | "
            f"{_fmt_ci(r['f1_macro_6cls_ci95_low'], r['f1_macro_6cls_ci95_high'])} | "
            f"{_fmt_pct(r['f1_macro_5cls_no_bot_mean'], r['f1_macro_5cls_no_bot_std'])} | "
            f"{_fmt_pct(r['mcc_mean'], r['mcc_std'])} | "
            f"{_fmt_ci(r['pooled5_mcc_ci95_low'], r['pooled5_mcc_ci95_high'])} | "
            f"{_fmt_ci(r['mcc_ci95_low'], r['mcc_ci95_high'])} | "
            f"{_fmt_pct(r['accuracy_mean'], r['accuracy_std'])} | "
            f"{_fmt_pp(r['delta_f1_6_vs_source_in64'])} | "
            f"{_fmt_pp(r['delta_f1_6_vs_target_in64'])} | "
            f"{r['t14_target_full_f1_macro_6cls']*100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "### 1b. Tỷ lệ cảnh báo giả (`FPR`) và tỷ lệ bỏ sót tấn công (`FNR`) trên toàn ma trận 2×2 (64 đặc trưng)",
            "",
            "| Mô hình | Chiều (`Train → Test`) | Chế độ | `FPR` (`mean ± std`, 5 seed) | `FPR` CI 95% bootstrap gộp 5 seed | `FPR` CI bootstrap của seed 42 (không phải của giá trị trung bình) | `FNR` bỏ sót tấn công (`mean ± std`, 5 seed) | `FNR` CI 95% bootstrap gộp 5 seed | `FNR` CI bootstrap của seed 42 (không phải của giá trị trung bình) | `Recall gộp tấn công` (`1 − FNR`) |",
            "| :--- | :--- | :--- | ---: | :---: | :---: | ---: | :---: | :---: | ---: |",
        ]
    )
    for _, r in summary_df.iterrows():
        lines.append(
            f"| **{r['model']}** | `{r['direction']}` | `{r['regime']}` | "
            f"{_fmt_pct(r['fpr_mean'], r['fpr_std'], dec=4)} | "
            f"{_fmt_ci(r['pooled5_fpr_ci95_low'], r['pooled5_fpr_ci95_high'], dec=4)} | "
            f"{_fmt_ci(r['fpr_ci95_low'], r['fpr_ci95_high'], dec=4)} | "
            f"**{_fmt_pct(r['fnr_attack_binary_mean'], r['fnr_attack_binary_std'])}** | "
            f"{_fmt_ci(r['pooled5_fnr_attack_binary_ci95_low'], r['pooled5_fnr_attack_binary_ci95_high'])} | "
            f"{_fmt_ci(r['fnr_attack_binary_ci95_low'], r['fnr_attack_binary_ci95_high'])} | "
            f"{_fmt_pct(r['recall_attack_pooled_binary_mean'], r['recall_attack_pooled_binary_std'])} |"
        )

    lines.extend(
        [
            "",
            "> **Định nghĩa `FNR`**: `FNR = 1 − Recall_gộp_tấn_công = P(ŷ = Benign | y ∈ Attack) = CM[1:, 0].sum() / CM[1:, :].sum()`, đối xứng trực tiếp với `FPR = P(ŷ ∈ Attack | y = Benign)`. *(Ghi chú bổ sung: nếu tính `FNR` theo đúng lớp tấn công `1 − ΣTP_attack / ΣSupport_attack`, chênh lệch so với `FNR` nhị phân chỉ từ `0.01 pp` đến `0.07 pp` ở `CIC→LYCOS` và tối đa `1.27 pp` ở CatBoost `LYCOS→CIC`, vì phần lớn luồng tấn công bị dự đoán nhầm thẳng về `Benign`.)*",
            "",
            "## 2. Chỉ số theo từng lớp cho 2 chiều Cross-Dataset (AC1: `Precision`, `Recall`, `F1`, `OvR MCC`, `OvR FPR`, `Benign→Class FPR`)",
            "",
            "> **Cảnh báo lớp `Bot` (Mục A.4)**: Support của `Bot` rất nhỏ (`147` mẫu trên `LYCOS test` và `392` mẫu trên `CIC test`), và `Bot F1` biến thiên cực lớn giữa các mô hình (`CIC→LYCOS`: XGBoost `88.74%`, LightGBM `1.08%`, CatBoost `2.39%`; `LYCOS→CIC`: `0.00%` ở cả 3 mô hình). **Mọi kết luận dựa trên `Bot F1` đều không đáng tin vì mẫu nhỏ và biến thiên lớn giữa mô hình; KHÔNG dùng `Bot F1` làm bằng chứng.**",
            "> **Lưu ý XGBoost**: `std = 0.00%` ở mọi lớp do chạy tất định (`subsample=1.0, colsample_bytree=1.0` trên GPU), không phải bằng chứng ổn định.",
            "",
            "| Mô hình | Chiều | Lớp (`SUPPORT`) | `Precision` (`mean ± std`, 5 seed) | `Recall` (`mean ± std`, 5 seed) | `F1` (`mean ± std`, 5 seed) | `OvR MCC` (`mean ± std`, 5 seed) | `OvR FPR` (`mean ± std`, 5 seed) | `Benign→Lớp FPR` (`mean ± std`, 5 seed) | Ghi chú độ tin cậy |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for _, r in per_class_df.iterrows():
        if str(r["regime"]) != "cross_dataset":
            continue
        note = "không đáng tin vì mẫu nhỏ và biến thiên lớn giữa mô hình" if str(r["class_name"]) == "Bot" else "—"
        lines.append(
            f"| {r['model']} | `{r['direction']}` | `{r['class_name']}` ({int(r['support']):,}) | "
            f"{_fmt_pct(r['precision_mean'], r['precision_std'])} | {_fmt_pct(r['recall_mean'], r['recall_std'])} | "
            f"**{_fmt_pct(r['f1_mean'], r['f1_std'])}** | {_fmt_pct(r['ovr_mcc_mean'], r['ovr_mcc_std'])} | "
            f"{_fmt_pct(r['ovr_fpr_mean'], r['ovr_fpr_std'], dec=4)} | "
            f"{_fmt_pct(r['benign_to_class_fpr_mean'], r['benign_to_class_fpr_std'], dec=4)} | {note} |"
        )

    lines.extend(
        [
            "",
            "## 3. Cảnh báo giả trên 10 triệu sự kiện BENIGN kết hợp tỷ lệ bỏ sót tấn công (`FNR`) và `Recall` từng lớp tấn công (Mục A.3)",
            "",
            "### 3a. Cảnh báo giả (`/10M BENIGN`) và tỷ lệ bỏ sót tấn công (`FNR`)",
            "",
            "| Mô hình | Chiều | Chế độ | Cảnh báo giả `/10M` (`mean ± std`, 5 seed) | `/10M` CI 95% bootstrap gộp 5 seed | `/10M` CI bootstrap của seed 42 (không phải của giá trị trung bình) | Tỷ số FPR vs Đích nội miền (64) | `FNR` bỏ sót tấn công (`mean ± std`, 5 seed) | `FNR` Đích nội miền (64) |",
            "| :--- | :--- | :--- | ---: | :---: | :---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in summary_df.iterrows():
        if str(r["regime"]) != "cross_dataset":
            continue
        m_name = str(r["model"])
        d_key = str(r["direction"])
        tgt_in_key = "CIC->CIC" if d_key == "LYCOS->CIC" else "LYCOS->LYCOS"
        tgt_in = sum_idx.loc[(m_name, tgt_in_key)]
        ratio_str = f"{float(r['fpr_ratio_vs_target_in64']):.2f}×" if pd.notna(r["fpr_ratio_vs_target_in64"]) else "N/A"
        lines.append(
            f"| **{m_name}** | `{d_key}` | `cross_dataset` | "
            f"**{r['false_alarms_per_10m_mean']:,.1f} ± {r['false_alarms_per_10m_std']:,.1f}** | "
            f"`[{r['pooled5_false_alarms_10m_ci95_low']:,.1f}, {r['pooled5_false_alarms_10m_ci95_high']:,.1f}]` | "
            f"`[{r['false_alarms_10m_ci95_low']:,.1f}, {r['false_alarms_10m_ci95_high']:,.1f}]` | "
            f"{ratio_str} | **{_fmt_pct(r['fnr_attack_binary_mean'], r['fnr_attack_binary_std'])}** | "
            f"{_fmt_pct(float(tgt_in['fnr_attack_binary_mean']))} |"
        )

    lines.extend(
        [
            "",
            "### 3b. `Recall` từng lớp tấn công trên 2 chiều Cross-Dataset (`mean ± std`, 5 seed)",
            "",
            "| Mô hình | Chiều | `FNR` gộp tấn công | `DoS/DDoS` Recall | `PortScan` Recall | `Brute Force` Recall | `Web Attack` Recall | `Bot` Recall *(không đáng tin: mẫu nhỏ & biến thiên lớn)* |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for model_name, _ in T16_MODELS:
        for d_key, sup_note in [("CIC->LYCOS", "147"), ("LYCOS->CIC", "392")]:
            srow = sum_idx.loc[(model_name, d_key)]
            rec_cells = []
            for cname in ["DoS/DDoS", "PortScan", "Brute Force", "Web Attack", "Bot"]:
                prow = pc_idx.loc[(model_name, d_key, cname)]
                rec_cells.append(_fmt_pct(float(prow["recall_mean"]), float(prow["recall_std"])))
            lines.append(
                f"| **{model_name}** | `{d_key}` | **{_fmt_pct(float(srow['fnr_attack_binary_mean']), float(srow['fnr_attack_binary_std']))}** | "
                f"{rec_cells[0]} | {rec_cells[1]} | {rec_cells[2]} | {rec_cells[3]} | {rec_cells[4]} (support={sup_note}) |"
            )

    l2l_fnr_min = float(summary_df[summary_df["direction"] == "LYCOS->LYCOS"]["fnr_attack_binary_mean"].min())
    l2l_fnr_max = float(summary_df[summary_df["direction"] == "LYCOS->LYCOS"]["fnr_attack_binary_mean"].max())

    lines.extend(
        [
            "",
            "- **Diễn giải đúng về `FPR` vs `FNR` (Mục A.3)**:",
            f"  - **Chiều `CIC→LYCOS` thất bại do bỏ sót tấn công (`PortScan` và `DoS/DDoS`), KHÔNG phải do cảnh báo giả**: `FPR` thấp (`0.0018%–0.0229%`, tương ứng `179–2,293` cảnh báo giả/10M) xảy ra vì mô hình thiên mạnh về dự đoán `Benign`, kéo `FNR` vọt lên **`49.69%–96.94%`** (so với chỉ `{l2l_fnr_min*100:.2f}%–{l2l_fnr_max*100:.2f}%` khi đánh giá nội miền `LYCOS→LYCOS`). Cụ thể: `PortScan` (32,022 mẫu) gần như bị bỏ sót hoàn toàn ở cả 3 mô hình (`Recall = 0.07%–0.28%`), và `DoS/DDoS` (54,396 mẫu) bị bỏ sót nặng (`Recall`: XGBoost `1.27%`, LightGBM `53.94%`, CatBoost `78.64%`). **KHÔNG được diễn giải việc `FPR` giảm trên `CIC→LYCOS` (hay ở XGBoost/LightGBM trên `LYCOS→CIC`) là \"cải thiện\"**, vì đi kèm sự tăng vọt của tỷ lệ bỏ sót tấn công `FNR`.",
            "  - **Chiều `LYCOS→CIC` thất bại đồng thời do bỏ sót rất nặng ở tất cả các lớp tấn công (`FNR = 68.33%–82.90%`) và cảnh báo giả tăng vọt ở CatBoost**: `PortScan` (31,761 mẫu, `Recall = 0.19%–10.72%`), `DoS/DDoS` (75,948 mẫu, `Recall = 24.75%–39.89%`), `Brute Force` (2,767 mẫu, `Recall = 0.00%–0.14%`), `Web Attack` (436 mẫu, `Recall = 0.92%–56.97%`), đồng thời CatBoost chịu **`293,317.6`** cảnh báo giả/10M (`9.25×` nội miền `CIC→CIC`), chủ yếu đẩy nhầm `Benign` sang `PortScan` (`Benign→PortScan FPR = 2.8170%`).",
            "",
            "## 4. Danh sách đầy đủ các đặc trưng bị loại vì không có đối ứng 1-1 (AC2)",
            "",
            "- Từ không gian đặc trưng hoạt động sau `T05` (`CIC = 70`, `LYCOS = 73`), giữ lại đúng **`64`** cặp ánh xạ `1-1` và loại **`15`** đặc trưng hoạt động (**`6` phía CIC-IDS2017**, **`9` phía LYCOS-IDS2017**).",
            "- *(Nhắc lại lịch sử tiền xử lý trước `T05`: `T04` đã loại `8` cột phương sai 0 ở CIC [`Bwd PSH Flags`, `Bwd URG Flags`, `6` cột Bulk] và `3` cột URG phương sai 0 ở LYCOS; `T05` đã tách `6` cột định danh/Timestamp.)*",
            "",
            "| Bộ dữ liệu | Tên đặc trưng bị loại | Trạng thái ánh xạ (`T07`) | `flag_buggy` | `bug_type` | Lý do không có đối ứng |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for _, d in dropped_df.iterrows():
        lines.append(
            f"| `{d['dataset']}` | `{d['feature_name']}` | `{d['mapping_status']}` | `{d['flag_buggy']}` | `{d['bug_type']}` | {d['unmapped_reason']} |"
        )

    lines.extend(
        [
            "",
            "## 5. Kiểm tra độ nhạy (`seed = 42`: Full Target Dataset, `LYCOS→CIC` bỏ Appendices T09, và bỏ `boundary_tie`)",
            "",
            "| Biến thể kiểm tra | Mô hình | Chiều | `n_eval` | `Macro-F1 (6)` | Δ vs `T08 Test (s42)` | `Macro-F1 (5 bỏ Bot)` | `MCC` | `FPR` | `Bot F1` *(không đáng tin: mẫu nhỏ & biến thiên lớn)* |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in sens_df.iterrows():
        lines.append(
            f"| `{r['sensitivity_variant']}` | {r['model']} | `{r['direction']}` | {int(r['n_eval']):,} | "
            f"{r['f1_macro_6cls']*100:.2f}% | {_fmt_pp(r['delta_f1_6_vs_primary_s42'])} | "
            f"{r['f1_macro_5cls_no_bot']*100:.2f}% | {r['mcc']*100:.2f}% | {r['fpr']*100:.4f}% | {r['bot_f1']*100:.2f}% |"
        )

    lines.extend(
        [
            "",
            f"- **Phát hiện về TCP appendices trên chiều `LYCOS→CIC` (Mục A.8)**: Khi loại các luồng TCP appendices (`H1_primary` từ `T09`, giảm `n_eval` từ `503,991` xuống `403,167`) khỏi tập `CIC test`, **`FPR` của CatBoost (`LYCOS→CIC`, `seed = 42`) giảm từ `{cb_l2c_s42_fpr*100:.4f}%` (~`3.567%`) xuống `{cb_l2c_noapp_fpr*100:.4f}%` (giảm `{cb_app_fpr_ratio:.1f}×`, xấp xỉ `73` lần)**; XGBoost giảm từ `0.2725%` xuống `0.0732%` (`3.7×`) và LightGBM giảm từ `0.1113%` xuống `0.0195%` (`5.7×`). Tuy nhiên, **`Macro-F1 (6 lớp)` chỉ tăng `{noapp_deltas['XGBoost']*100:+.2f} pp` (XGBoost), `{noapp_deltas['LightGBM']*100:+.2f} pp` (LightGBM) và `{noapp_deltas['CatBoost']*100:+.2f} pp` (CatBoost)** (từ `+1.19` đến `+2.22` điểm phần trăm). Đây là **bằng chứng một phần cho thấy TCP appendices gây ra cảnh báo giả ở chiều `LYCOS→CIC`**, nhưng **chưa giải thích hết suy giảm liên bộ dữ liệu** (đặc biệt tình trạng bỏ sót tấn công vẫn còn rất lớn).",
            "",
            "## 6. Kết luận AC3 & Chẩn đoán nguyên nhân dịch chuyển liên bộ dữ liệu (chỉ đo trên `X_train`, Mục A.5 & A.7)",
            "",
            "### 6a. Kết luận chính thức AC3 (Mục A.7)",
            "",
            f"> {VERBATIM_AC3_CONCLUSION}",
            "",
            "### 6b. Phân tích nguyên nhân trên `X_train` (0 rò rỉ tập test, tách 2 nhóm theo Mục A.5)",
            "",
            "- **Nhóm (a) — 20 đặc trưng mà định nghĩa giữa CIC và LYCOS không tương đương (`flag_buggy=True` ở T07)**:",
            "  - Trong `64` đặc trưng chung vẫn còn **`20`** đặc trưng mang lỗi công thức ở trình trích xuất CICFlowMeter (`Packet Length Mean/Std/Var` chia `N+1`, `Subflow* == Total`, `Down/Up Ratio` cắt nguyên, `SYN Flag Count == Fwd PSH Flags`, tràn âm `Fwd/Bwd Header Length` & `Flow Duration/IAT`).",
            "  - **Phạm vi áp dụng đúng**: Nhãn `flag_buggy=True` là **lỗi phía CICFlowMeter**, **KHÔNG áp dụng cho mô hình huấn luyện trên LYCOS theo nghĩa \"đường tắt\"** (trên LYCOS, 20 đặc trưng này được LycoSTand tính đúng định nghĩa vật lý). Với mô hình LYCOS, nhóm 20 cột này được phân loại đúng là **\"đặc trưng mà định nghĩa CIC và LYCOS không tương đương\"**, chỉ dùng để giải thích vì sao mô hình học trên LYCOS bị lệch đầu vào khi dự đoán trên CIC (`LYCOS→CIC`). Không gán tỷ trọng gain của mô hình LYCOS trên 20 đặc trưng này là bằng chứng học đường tắt.",
            "  - Trên mô hình huấn luyện phía **CIC** (`seed = 42`, đo gain trên `X_train`): `XGBoost_CIC_64` đặt **`25.47%`** gain, `LightGBM_CIC_64` đặt **`11.14%`** gain, `CatBoost_CIC_64` đặt **`43.01%`** gain vào 20 đặc trưng lỗi phía CIC này. *(Việc kiểm chứng định lượng mức độ phụ thuộc đường tắt bằng TreeSHAP thuộc phạm vi `T17–T19`.)*",
            "- **Nhóm (b) — 6 cột cờ TCP lệch ngữ nghĩa giữa hai trình trích xuất (nhị phân `{0, 1}` ở CIC vs số lượng gói tin thực ở LYCOS)**:",
            "  - Gồm **`6`** cột: "
            + ", ".join(
                f"`{f['cic_name']}`/`{f['lycos_name']}` (CIC max={f['cic_max']:g}, LYCOS max={f['lycos_max']:g})"
                for f in shift_diag["binary_cic_vs_count_lycos_flags"]
            )
            + " *(trong đó 2 cột `SYN Flag Count`/`flag_SYN` và `CWE Flag Count`/`flag_cwr` đồng thời nằm trong nhóm 20 cột `flag_buggy=True`)*. Hai cột cờ TCP còn lại (`FIN Flag Count`/`flag_fin` và `RST Flag Count`/`flag_rst`) đều có `max = 1` ở cả hai bộ dữ liệu.",
            "  - Tỷ trọng gain đặt vào 6 cột cờ TCP lệch ngữ nghĩa (`seed = 42`, trên `X_train`): phía CIC = `7.81%` (XGB), `3.72%` (LGB), `2.42%` (CB); phía LYCOS = `5.50%` (XGB), `12.92%` (LGB), `3.49%` (CB). Do sự bất tương đương ngữ nghĩa (0/1 vs đếm gói), mọi ngưỡng tách > 1 mà mô hình LYCOS học được sẽ không bao giờ kích hoạt trên CIC, còn ngưỡng `<= 0.5` của mô hình CIC lại gom toàn bộ luồng có 1–500,000 gói cờ trên LYCOS vào cùng một nhánh.",
        ]
    )

    # Part B.1 section if available
    if has_b1:
        b1_sum = pd.read_csv(b1_sum_path)
        b1_pc = pd.read_csv(b1_pc_path)
        b1_feat = pd.read_csv(b1_feat_path)
        b1_audit = json.loads(b1_audit_path.read_text(encoding="utf-8"))

        n_kept = int((b1_feat["harmonized_status"] == "kept_40").sum())
        n_rem = int((b1_feat["harmonized_status"] == "removed_24").sum())
        n_both = int(b1_feat["in_both_groups"].astype(bool).sum())
        overlap_names = b1_feat.loc[b1_feat["in_both_groups"].astype(bool), "cic_name"].tolist()

        b1_pc_idx = b1_pc.set_index(["model", "direction", "class_name"])
        b1_sum_idx = b1_sum.set_index(["model", "direction"])

        # Determine clear quantitative answer for B.1
        c2l_64_range = (
            float(summary_df[summary_df["direction"] == "CIC->LYCOS"]["f1_macro_6cls_mean"].min()),
            float(summary_df[summary_df["direction"] == "CIC->LYCOS"]["f1_macro_6cls_mean"].max()),
        )
        c2l_40_range = (
            float(b1_sum[b1_sum["direction"] == "CIC->LYCOS"]["f1_macro_6cls_mean"].min()),
            float(b1_sum[b1_sum["direction"] == "CIC->LYCOS"]["f1_macro_6cls_mean"].max()),
        )
        l2c_64_range = (
            float(summary_df[summary_df["direction"] == "LYCOS->CIC"]["f1_macro_6cls_mean"].min()),
            float(summary_df[summary_df["direction"] == "LYCOS->CIC"]["f1_macro_6cls_mean"].max()),
        )
        l2c_40_range = (
            float(b1_sum[b1_sum["direction"] == "LYCOS->CIC"]["f1_macro_6cls_mean"].min()),
            float(b1_sum[b1_sum["direction"] == "LYCOS->CIC"]["f1_macro_6cls_mean"].max()),
        )
        c2l_40_drop_min = float(b1_sum[b1_sum["direction"] == "CIC->LYCOS"]["delta_f1_6_vs_source_in40"].min())
        c2l_40_drop_max = float(b1_sum[b1_sum["direction"] == "CIC->LYCOS"]["delta_f1_6_vs_source_in40"].max())
        l2c_40_drop_min = float(b1_sum[b1_sum["direction"] == "LYCOS->CIC"]["delta_f1_6_vs_source_in40"].min())
        l2c_40_drop_max = float(b1_sum[b1_sum["direction"] == "LYCOS->CIC"]["delta_f1_6_vs_source_in40"].max())

        lines.extend(
            [
                "",
                "## 7. Kiểm tra bổ sung B.1 — Ma trận 2×2 trên tập đặc trưng \"hài hòa\" (`40` đặc trưng vs `64` đặc trưng)",
                "",
                f"- **Xây dựng tập đặc trưng hài hòa**: Từ `64` đặc trưng ánh xạ 1-1, loại hợp của **`20`** đặc trưng `flag_buggy=True` (T07) và **`6`** cột cờ TCP lệch ngữ nghĩa nhị phân-vs-đếm. Hai nhóm giao nhau tại **`{n_both}`** đặc trưng (`{'`, `'.join(overlap_names)}`), do đó tổng số đặc trưng bị loại là `20 + 6 − {n_both} =` **`{n_rem}`** và số đặc trưng hài hòa còn lại là **`{n_kept}`** (danh sách đầy đủ tại `results/T16/t16_harmonized_features.csv`).",
                "- **Giao thức đồng nhất**: Huấn luyện lại đúng `3` mô hình Boosting (`XGBoost`, `LightGBM` ổn định, `CatBoost lr=0.1`) × `2` miền nguồn × `5` seed (`42–46`) = `30` mô hình trên cùng split `T08`, `0` chỉnh siêu tham số theo test. Lưu ý XGBoost vẫn chạy tất định (`std = 0.00%` không phải bằng chứng ổn định).",
                f"- **Ổn định số học & nhất quán nội bộ (tập 40 đặc trưng)**: `{b1_audit['n_models_audited']}/{b1_audit['n_models_audited']}` mô hình `completed_all_rounds = {b1_audit['all_completed_rounds']}`, `{b1_audit['total_nan_inf_leaves']}` NaN/Inf; `0` lá `|value| > 50` trên `LightGBM` (`10/10`), `CatBoost` (`10/10`) và `XGBoost LYCOS_40` (`5/5`), riêng `XGBoost CIC_40` có `2/40,540` lá hữu hạn (`[-73.94, +66.76]`, lặp tất định qua 5 seed = `{b1_audit['total_leaves_abs_gt_50']}` lá tổng, không tràn số); `{b1_audit['n_evaluations_consistency_checked']}/{b1_audit['n_evaluations_consistency_checked']}` đánh giá nhất quán nội bộ (`max_abs_diff = {b1_audit['max_internal_consistency_abs_diff']:.2e}`).",
                "",
                "### 7a. So sánh trực tiếp `40` đặc trưng hài hòa vs `64` đặc trưng chung (`mean ± std`, 5 seed)",
                "",
                "| Mô hình | Chiều | `Macro-F1 (6)` (64→40, Δ) | `Macro-F1 (5 bỏ Bot)` (64→40, Δ) | `MCC` (64→40, Δ) | `FNR` bỏ sót (64→40, Δ) | `FPR` (64→40, Δ) | `Macro-F1 (6)` CI 95% gộp 5 seed (40) | `Macro-F1 (6)` CI seed 42 (40, không phải của trung bình) |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: |",
            ]
        )

        for _, r40 in b1_sum.iterrows():
            m_name = str(r40["model"])
            d_key = str(r40["direction"])
            r64 = sum_idx.loc[(m_name, d_key)]
            lines.append(
                f"| **{m_name}** | `{d_key}` | "
                f"{r64['f1_macro_6cls_mean']*100:.2f}% → **{r40['f1_macro_6cls_mean']*100:.2f}% ± {r40['f1_macro_6cls_std']*100:.2f}%** ({_fmt_pp(float(r40['delta_f1_6_40_vs_64']))}) | "
                f"{r64['f1_macro_5cls_no_bot_mean']*100:.2f}% → {r40['f1_macro_5cls_no_bot_mean']*100:.2f}% ± {r40['f1_macro_5cls_no_bot_std']*100:.2f}% ({_fmt_pp(float(r40['delta_f1_5_40_vs_64']))}) | "
                f"{r64['mcc_mean']*100:.2f}% → {r40['mcc_mean']*100:.2f}% ± {r40['mcc_std']*100:.2f}% ({_fmt_pp(float(r40['delta_mcc_40_vs_64']))}) | "
                f"{r64['fnr_attack_binary_mean']*100:.2f}% → {r40['fnr_attack_binary_mean']*100:.2f}% ± {r40['fnr_attack_binary_std']*100:.2f}% ({_fmt_pp(float(r40['delta_fnr_40_vs_64']))}) | "
                f"{r64['fpr_mean']*100:.4f}% → {r40['fpr_mean']*100:.4f}% ± {r40['fpr_std']*100:.4f}% ({(float(r40['fpr_mean'])-float(r64['fpr_mean']))*100:+.4f} pp) | "
                f"{_fmt_ci(float(r40['pooled5_f1_macro_6cls_ci95_low']), float(r40['pooled5_f1_macro_6cls_ci95_high']))} | "
                f"{_fmt_ci(float(r40['f1_macro_6cls_ci95_low']), float(r40['f1_macro_6cls_ci95_high']))} |"
            )

        lines.extend(
            [
                "",
                "### 7b. So sánh `Recall` từng lớp trên 2 chiều Cross-Dataset: `64` đặc trưng → `40` đặc trưng hài hòa (`mean ± std`, 5 seed)",
                "",
                "| Mô hình | Chiều | `Benign` Recall (64→40) | `DoS/DDoS` Recall (64→40) | `PortScan` Recall (64→40) | `Brute Force` Recall (64→40) | `Web Attack` Recall (64→40) | `Bot` Recall (64→40) *(không đáng tin: mẫu nhỏ & biến thiên lớn)* |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for model_name, _ in T16_MODELS:
            for d_key, sup_note in [("CIC->LYCOS", "147"), ("LYCOS->CIC", "392")]:
                cells = []
                for cname in TARGET_CLASSES:
                    v64 = float(pc_idx.loc[(model_name, d_key, cname), "recall_mean"])
                    v40_m = float(b1_pc_idx.loc[(model_name, d_key, cname), "recall_mean"])
                    v40_s = float(b1_pc_idx.loc[(model_name, d_key, cname), "recall_std"])
                    cells.append(f"{v64*100:.2f}% → **{v40_m*100:.2f}% ± {v40_s*100:.2f}%**")
                lines.append(
                    f"| **{model_name}** | `{d_key}` | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {cells[4]} | {cells[5]} (support={sup_note}) |"
                )

        c2c_40_range = (
            float(b1_sum[b1_sum["direction"] == "CIC->CIC"]["f1_macro_6cls_mean"].min()),
            float(b1_sum[b1_sum["direction"] == "CIC->CIC"]["f1_macro_6cls_mean"].max()),
        )
        l2l_40_range = (
            float(b1_sum[b1_sum["direction"] == "LYCOS->LYCOS"]["f1_macro_6cls_mean"].min()),
            float(b1_sum[b1_sum["direction"] == "LYCOS->LYCOS"]["f1_macro_6cls_mean"].max()),
        )
        c2l_40_fnr = (
            float(b1_sum[b1_sum["direction"] == "CIC->LYCOS"]["fnr_attack_binary_mean"].min()),
            float(b1_sum[b1_sum["direction"] == "CIC->LYCOS"]["fnr_attack_binary_mean"].max()),
        )
        l2c_40_fnr = (
            float(b1_sum[b1_sum["direction"] == "LYCOS->CIC"]["fnr_attack_binary_mean"].min()),
            float(b1_sum[b1_sum["direction"] == "LYCOS->CIC"]["fnr_attack_binary_mean"].max()),
        )
        still_drops = (c2l_40_drop_max < -0.05) or (l2c_40_drop_max < -0.05)
        c2l_vs_64_min = float(b1_sum[b1_sum["direction"] == "CIC->LYCOS"]["delta_f1_6_40_vs_64"].min())
        c2l_vs_64_max = float(b1_sum[b1_sum["direction"] == "CIC->LYCOS"]["delta_f1_6_40_vs_64"].max())
        l2c_vs_64_min = float(b1_sum[b1_sum["direction"] == "LYCOS->CIC"]["delta_f1_6_40_vs_64"].min())
        l2c_vs_64_max = float(b1_sum[b1_sum["direction"] == "LYCOS->CIC"]["delta_f1_6_40_vs_64"].max())
        b1_verdict_text = (
            f"suy giảm liên bộ dữ liệu **VẪN CÒN RÕ RỆT ở cả hai chiều** sau khi loại toàn bộ 24 đặc trưng không tương đương: "
            f"`LYCOS→CIC` có cải thiện đáng kể so với bản 64 đặc trưng (`{l2c_vs_64_min*100:+.2f}` đến `{l2c_vs_64_max*100:+.2f} pp`, "
            f"nhờ `Brute Force` Recall tăng từ `0.00%–0.14%` lên `46.40%–48.13%`), nhưng vẫn tụt `{abs(l2c_40_drop_max)*100:.2f}–{abs(l2c_40_drop_min)*100:.2f} pp` so với nội miền `LYCOS→LYCOS (40)` (`FNR = {l2c_40_fnr[0]*100:.2f}%–{l2c_40_fnr[1]*100:.2f}%`, `PortScan Recall = 0.16%–0.39%`); "
            f"còn `CIC→LYCOS` thậm chí giảm sâu thêm (`{c2l_vs_64_min*100:+.2f}` đến `{c2l_vs_64_max*100:+.2f} pp`, `FNR = {c2l_40_fnr[0]*100:.2f}%–{c2l_40_fnr[1]*100:.2f}%`, "
            f"một phần do loại 24 cột làm `Web Attack` nội miền CIC/LYCOS cùng giảm và `DoS/DDoS` `CIC→LYCOS` giảm mạnh). "
            f"Điều này chứng tỏ 24 đặc trưng không tương đương (`flag_buggy=True` ∪ 6 cờ TCP) **KHÔNG phải nguyên nhân duy nhất** — vẫn còn khác biệt trích xuất đặc trưng tồn dư ngay trong 40 đặc trưng hài hòa (xem Mục 8)."
            if still_drops
            else "suy giảm liên bộ dữ liệu **giảm mạnh / gần như biến mất** sau khi loại toàn bộ 24 đặc trưng không tương đương."
        )

        lines.extend(
            [
                "",
                "- **Trả lời câu hỏi B.1 (Suy giảm có còn khi đã loại 24 đặc trưng không tương đương không?)**:",
                f"  - Nội miền trên `40` đặc trưng hài hòa: `CIC→CIC` Macro-F1(6) = `{c2c_40_range[0]*100:.2f}%–{c2c_40_range[1]*100:.2f}%` (so với `88.91%–89.29%` trên 64 đặc trưng); `LYCOS→LYCOS` Macro-F1(6) = `{l2l_40_range[0]*100:.2f}%–{l2l_40_range[1]*100:.2f}%` (so với `98.73%–99.27%` trên 64 đặc trưng).",
                f"  - **Chiều `CIC→LYCOS`**: Macro-F1(6) chuyển từ `{c2l_64_range[0]*100:.2f}%–{c2l_64_range[1]*100:.2f}%` (64 đặc trưng) sang **`{c2l_40_range[0]*100:.2f}%–{c2l_40_range[1]*100:.2f}%`** (40 đặc trưng hài hòa), thay đổi so với nguồn nội miền `CIC→CIC (40)` là **`{c2l_40_drop_min*100:+.2f}` đến `{c2l_40_drop_max*100:+.2f}` pp** (`FNR` bỏ sót = `{c2l_40_fnr[0]*100:.2f}%–{c2l_40_fnr[1]*100:.2f}%`).",
                f"  - **Chiều `LYCOS→CIC`**: Macro-F1(6) chuyển từ `{l2c_64_range[0]*100:.2f}%–{l2c_64_range[1]*100:.2f}%` (64 đặc trưng) sang **`{l2c_40_range[0]*100:.2f}%–{l2c_40_range[1]*100:.2f}%`** (40 đặc trưng hài hòa), thay đổi so với nguồn nội miền `LYCOS→LYCOS (40)` là **`{l2c_40_drop_min*100:+.2f}` đến `{l2c_40_drop_max*100:+.2f}` pp** (`FNR` bỏ sót = `{l2c_40_fnr[0]*100:.2f}%–{l2c_40_fnr[1]*100:.2f}%`).",
                f"  - **Nhận định B.1**: {b1_verdict_text}",
            ]
        )

    # Part B.2 section if available
    if has_b2:
        b2_daily = pd.read_csv(b2_daily_path)
        b2_pd = pd.read_csv(b2_pd_path)
        b2_rules = json.loads(b2_rules_path.read_text(encoding="utf-8"))

        lines.extend(
            [
                "",
                "## 8. Kiểm tra bổ sung B.2 — Đối chiếu nhãn CIC vs LYCOS theo ngày và quy tắc `labelling.py` (không tải thêm dữ liệu)",
                "",
                "### 8a. So sánh phân bố 6 lớp đồng bộ theo từng ngày (`T02` parquet gốc, đã loại Thursday afternoon & Infiltration/Heartbleed theo T06)",
                "",
                "| Ngày | Lớp (`6 lớp T06`) | Số luồng CIC (`T02`→`T06`) | Số luồng LYCOS (`T02`→`T06`) | Chênh lệch (`LYCOS − CIC`) | Tỷ số (`LYCOS / CIC`) |",
                "| :--- | :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for _, r in b2_daily.iterrows():
            ratio_s = f"{float(r['lycos_over_cic_ratio']):.3f}×" if pd.notna(r["lycos_over_cic_ratio"]) else "N/A"
            lines.append(
                f"| `{r['day']}` | `{r['label_6class']}` | {int(r['cic_rows']):,} | {int(r['lycos_rows']):,} | "
                f"{int(r['diff_lycos_minus_cic']):+,} | {ratio_s} |"
            )

        lines.extend(
            [
                "",
                "### 8b. Đối chiếu quy tắc gán nhãn trong `data/raw/lycos_official/lycos-ids2017/labelling.py` với dữ liệu CIC thực tế cho `PortScan` và `DoS/DDoS`",
                "",
                "| Lớp / Lớp con | Quy tắc `labelling.py` (LYCOS: IP, giao thức/cổng, khung giờ UTC/ADT) | Số luồng LYCOS | Số luồng CIC | Tỷ lệ luồng CIC khớp quy tắc IP/port/prot của LYCOS | Tỷ lệ luồng CIC nằm trong khung giờ của LYCOS | Khác biệt chính phát hiện được |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
            ]
        )
        for _, r in b2_pd.iterrows():
            lines.append(
                f"| `{r['subtype']}` | {r['lycos_rule_summary']} | {int(r['lycos_count']):,} | {int(r['cic_count']):,} | "
                f"{float(r['cic_match_ip_port_prot_pct']):.2f}% | {float(r['cic_match_time_window_pct']):.2f}% | {r['key_difference']} |"
            )

        lines.extend(
            [
                "",
                "### 8c. Phân rã thành phần `DoS/DDoS` và ranh giới thời gian `T08` (`Train 80%` vs `Test 20%`)",
                "",
            ]
        )
        for bullet in b2_rules.get("key_findings_bullets", []):
            lines.append(f"- {bullet}")

    # Stability, consistency & resources section
    sec_num = 7 + int(has_b1) + int(has_b2)
    b1_res = run_cfg.get("extra", {}).get("part_b1_resources", {})
    b2_res = run_cfg.get("extra", {}).get("part_b2_resources", {})

    lines.extend(
        [
            "",
            f"## {sec_num}. Kiểm kê ổn định số học, nhất quán nội bộ & Tài nguyên",
            f"- **Tập 64 đặc trưng (gốc T16)**: `{audit_64['n_models_audited']}/{audit_64['n_models_audited']}` mô hình (`completed_all_rounds = {audit_64['all_completed_rounds']}`), `{audit_64['total_nan_inf_leaves']}` NaN/Inf; `0` lá `|value| > 50` trên `LightGBM` (`10/10`), `CatBoost` (`10/10`) và `XGBoost LYCOS` (`5/5`); riêng `XGBoost CIC_64` có `1/40,088` lá = `+56.060566` lặp tất định qua 5 seed (`5` lá tổng), khớp mức `+51.8081` của XGBoost T10 gốc. Nhất quán nội bộ `60/60`: `all_consistent = {audit_64['all_internally_consistent']}`, `max_abs_diff = {audit_64['max_internal_consistency_abs_diff']:.2e}`.",
        ]
    )
    if has_b1 and b1_res:
        lines.append(
            f"- **Tập 40 đặc trưng hài hòa (Phần B.1)**: Thời gian chạy **`{b1_res.get('duration_sec')}s`**, RAM đỉnh **`{b1_res.get('peak_ram_mb')} MiB`**, tệp nhãn nén `data/processed/t16_aux/t16_harmonized_40_ypred.npz`: **`{b1_res.get('npz_mb')} MiB`** (`sha256={b1_res.get('npz_sha256')}`)."
        )
    if has_b2 and b2_res:
        lines.append(
            f"- **Kiểm tra nhãn CIC vs LYCOS (Phần B.2)**: Thời gian chạy **`{b2_res.get('duration_sec')}s`**, RAM đỉnh **`{b2_res.get('peak_ram_mb')} MiB`**, tải thêm dữ liệu: **`0 B`**."
        )
    lines.extend(
        [
            f"- **Ngân sách đĩa hiện tại**: Tổng `data/raw + data/processed` = **`{total_data_gb} / {MAX_TOTAL_DATA_GB} GB`** (`<= 10 GB`: `{total_data_gb <= MAX_TOTAL_DATA_GB}`), ổ `D:` còn trống **`{free_d_gb} GB`** (`>= {MIN_FREE_DISK_GB} GB`: `{free_d_gb >= MIN_FREE_DISK_GB}`).",
            "",
            f"## {sec_num + 1}. Điểm dừng CHECKPOINT T16 (sau Phần A & B) — Chờ người dùng duyệt",
            "- Trạng thái theo quyết định duyệt có điều kiện: **AC1 = PASS** (sau Phần A), **AC2 = PASS**, **AC3 = đã viết lại đúng nguyên văn Phần A.7** (chờ người dùng xác nhận chuyển từ PARTIAL sang PASS).",
            "- **CHƯA chuyển `SHOR-17` sang `Done`** và **CHƯA bắt đầu `SHOR-18` (`T17`)** cho đến khi người dùng duyệt lại toàn bộ Phần A và Phần B.",
        ]
    )

    report_text = "\n".join(lines) + "\n"
    assert "XÁC NHẬN MẠNH" not in report_text, "Forbidden phrase 'XÁC NHẬN MẠNH' detected in t16_report.md!"
    (results_dir / "t16_report.md").write_text(report_text, encoding="utf-8")

    # Build updated Jira comment draft (Part C)
    jira_lines: list[str] = [
        "### [CHECKPOINT T16 — SHOR-17 | Cập nhật sau Phần A & B] Thí nghiệm liên bộ dữ liệu (CIC-IDS2017 ↔ LYCOS-IDS2017)",
        "",
        "**Kết quả (64 đặc trưng ánh xạ 1-1, 3 Boosting × 5 seed 42–46, split T08):**",
        "- **`CIC → LYCOS` (64 đặc trưng)**: Macro-F1(6) = `59.02%–62.19%` (giảm `26.72–30.27` điểm so với `CIC→CIC`), MCC = `16.21%–67.14%`, FPR = `0.0018%–0.0229%`, **FNR bỏ sót tấn công = `49.69%–96.94%`** (PortScan Recall `0.07%–0.28%`, DoS/DDoS Recall `1.27%–78.64%`). Thất bại do bỏ sót tấn công, không phải cảnh báo giả.",
        "- **`LYCOS → CIC` (64 đặc trưng)**: Macro-F1(6) = `21.85%–35.11%` (giảm `64.06–76.88` điểm so với `LYCOS→LYCOS`), MCC = `36.07%–42.41%`, FPR = `0.0722%–2.9332%` (CatBoost `293,318/10M`), **FNR bỏ sót tấn công = `68.33%–82.90%`**.",
        f"- **Phát hiện appendices (Mục A.8)**: Loại appendices T09 khỏi CIC test giảm FPR CatBoost (`LYCOS→CIC`, seed 42) từ `{cb_l2c_s42_fpr*100:.3f}%` xuống `{cb_l2c_noapp_fpr*100:.4f}%` (~`73×`), nhưng Macro-F1(6) chỉ tăng `+1.19` đến `+2.22 pp` → bằng chứng một phần cho cảnh báo giả, chưa giải thích hết suy giảm.",
        "- **Các chỉnh sửa Phần A đã hoàn tất**: Tách cột CI bootstrap gộp 5 seed và CI bootstrap của seed 42 (gắn nhãn rõ không phải của giá trị trung bình); ghi chú XGBoost tất định (`subsample=1.0, colsample_bytree=1.0` trên GPU → `std=0.00%` không phải bằng chứng ổn định); thêm FNR và Recall từng lớp tấn công; đánh dấu lớp Bot (support 147 & 392) không đáng tin; tách nhóm nguyên nhân Mục 6 và bỏ gán gain LYCOS là đường tắt; xác nhận bằng văn bản siêu tham số LightGBM (`SHOR-12`, commentId `10034/10035`) và CatBoost `lr=0.1` (`SHOR-13`, commentId `10040`) chọn từ kiểm kê tràn lá tập huấn luyện, không dùng tập test.",
    ]

    if has_b1:
        b1_sum = pd.read_csv(b1_sum_path)
        c2l_40 = b1_sum[b1_sum["direction"] == "CIC->LYCOS"]
        l2c_40 = b1_sum[b1_sum["direction"] == "LYCOS->CIC"]
        jira_lines.append(
            f"- **Kiểm tra bổ sung B.1 (`40` đặc trưng hài hòa = loại 24 cột: hợp của 20 `flag_buggy=True` và 6 cờ TCP lệch ngữ nghĩa, giao 2)**: "
            f"`CIC→LYCOS` Macro-F1(6) = `{c2l_40['f1_macro_6cls_mean'].min()*100:.2f}%–{c2l_40['f1_macro_6cls_mean'].max()*100:.2f}%` "
            f"(FNR `{c2l_40['fnr_attack_binary_mean'].min()*100:.2f}%–{c2l_40['fnr_attack_binary_mean'].max()*100:.2f}%`), "
            f"`LYCOS→CIC` Macro-F1(6) = `{l2c_40['f1_macro_6cls_mean'].min()*100:.2f}%–{l2c_40['f1_macro_6cls_mean'].max()*100:.2f}%` "
            f"(FNR `{l2c_40['fnr_attack_binary_mean'].min()*100:.2f}%–{l2c_40['fnr_attack_binary_mean'].max()*100:.2f}%`) → "
            f"suy giảm liên bộ dữ liệu **vẫn còn rõ rệt** sau khi loại toàn bộ 24 đặc trưng không tương đương."
        )

    if has_b2:
        b2_rules = json.loads(b2_rules_path.read_text(encoding="utf-8"))
        jira_lines.append(
            f"- **Kiểm tra bổ sung B.2 (đối chiếu nhãn CIC vs LYCOS theo ngày & `labelling.py`, 0 tải thêm)**: "
            f"{b2_rules.get('one_line_summary', '')}"
        )

    jira_lines.extend(
        [
            "",
            f"**Kết luận AC3 (nguyên văn A.7):** {VERBATIM_AC3_CONCLUSION}",
            "",
            "**Artifact:** `results/T16/t16_report.md`, `results/T16/t16_cross_dataset_summary.csv`, `results/T16/t16_per_class_metrics.csv`, `results/T16/t16_false_alarms_10m.csv`, `results/T16/t16_dropped_features.csv`, `results/T16/t16_sensitivity_checks.csv`, `results/T16/t16_confusion_matrices.json`"
            + (
                ", `results/T16/t16_harmonized_features.csv`, `results/T16/t16_harmonized_40_summary.csv`, `results/T16/t16_harmonized_40_per_class.csv`, `results/T16/t16_harmonized_40_stability_audit.json`"
                if has_b1
                else ""
            )
            + (
                ", `results/T16/t16_label_audit_daily.csv`, `results/T16/t16_label_audit_portscan_dos.csv`, `results/T16/t16_label_audit_rules.json`"
                if has_b2
                else ""
            )
            + ", `results/T16/run_config.json`.",
            "",
            "**Checklist ACCEPTANCE (giữ In Progress, chờ duyệt lại sau Phần A & B):**",
            "- AC1 (Bảng cross-dataset + theo lớp + tách CI + FNR + Recall theo lớp): PASS (đã hoàn tất Phần A).",
            "- AC2 (Danh sách 15 đặc trưng hoạt động bị loại): PASS.",
            "- AC3 (Kết luận nguyên văn A.7 + bổ sung B.1/B.2): đã cập nhật theo yêu cầu, chờ người dùng duyệt chốt từ PARTIAL sang PASS.",
            "",
            "**Sai lệch:** Không phát sinh DISCREPANCY mới (đã xác nhận bằng văn bản siêu tham số LightGBM/CatBoost không dùng tập test).",
            f"**Tài nguyên:** Đĩa `data/raw + data/processed = {total_data_gb}/10.0 GB`, `D:` còn trống `{free_d_gb} GB`."
            + (
                f" B.1 (40 đặc trưng): `{b1_res.get('duration_sec')}s`, peak RAM `{b1_res.get('peak_ram_mb')} MiB`."
                if has_b1 and b1_res
                else ""
            )
            + (
                f" B.2 (kiểm tra nhãn): `{b2_res.get('duration_sec')}s`, peak RAM `{b2_res.get('peak_ram_mb')} MiB`."
                if has_b2 and b2_res
                else ""
            ),
            "**Việc tiếp theo:** DỪNG chờ người dùng duyệt lại Phần A và Phần B; KHÔNG chuyển `SHOR-17` sang `Done` và KHÔNG bắt đầu `SHOR-18` (`T17`).",
        ]
    )

    jira_text = "\n".join(jira_lines) + "\n"
    assert "XÁC NHẬN MẠNH" not in jira_text, "Forbidden phrase 'XÁC NHẬN MẠNH' detected in jira_checkpoint_comment.md!"
    (results_dir / "jira_checkpoint_comment.md").write_text(jira_text, encoding="utf-8")

    # Update run_config.json with verbatim AC3, hyperparameter provenance, and refreshed artifact hashes
    run_cfg["extra"]["verdict_ac3"] = VERBATIM_AC3_CONCLUSION
    run_cfg["extra"]["hyperparameter_provenance_a6"] = {
        "test_used_for_hyperparam_selection": False,
        "xgb_source": "SHOR-11/T10 (100% ticket params; GPU hist with subsample=1.0, colsample_bytree=1.0 -> deterministic std=0.00%)",
        "lgb_source": "SHOR-12/T11 (Jira commentId=10034 & 10035; added reg_lambda=1.0, max_delta_step=1.0, min_sum_hessian_in_leaf=1.0 based strictly on training-only leaf overflow audit results/T11_default_unstable/discrepancy_lgb_explosion.json sha256=4ba9065f)",
        "cb_source": "SHOR-13/T12 (Jira commentId=10040; fixed learning_rate=0.1 matching XGBoost T10 based strictly on training-only leaf overshoot audit results/T12_default_auto_lr/discrepancy_cb_leaf_overshoot.json sha256=c8d1e405)",
    }
    run_cfg["extra"]["part_a_completed_at"] = now_vn_iso()
    run_cfg["extra"]["resources"]["raw_gb"] = raw_gb
    run_cfg["extra"]["resources"]["processed_gb"] = proc_gb
    run_cfg["extra"]["resources"]["total_data_gb"] = total_data_gb
    run_cfg["extra"]["resources"]["disk_free_d_gb"] = free_d_gb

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
    for opt in [
        "t16_harmonized_features.csv",
        "t16_harmonized_40_metrics_per_seed.csv",
        "t16_harmonized_40_summary.csv",
        "t16_harmonized_40_per_class.csv",
        "t16_harmonized_40_confusion_matrices.json",
        "t16_harmonized_40_stability_audit.json",
        "t16_label_audit_daily.csv",
        "t16_label_audit_portscan_dos.csv",
        "t16_label_audit_rules.json",
    ]:
        if (results_dir / opt).exists():
            artifact_files.append(opt)

    run_cfg["extra"]["artifact_hashes"] = {
        name: sha256_file(results_dir / name)[:8] for name in artifact_files
    }
    (results_dir / "run_config.json").write_text(
        json.dumps(run_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    return {
        "has_b1": has_b1,
        "has_b2": has_b2,
        "total_data_gb": total_data_gb,
        "free_d_gb": free_d_gb,
        "report_sha": sha256_file(results_dir / "t16_report.md")[:8],
        "jira_sha": sha256_file(results_dir / "jira_checkpoint_comment.md")[:8],
    }


def main() -> None:
    t0 = time.perf_counter()
    print("[T16 Part A] Enriching 64-feature tables with pooled 5-seed bootstrap CIs and FNR (no retraining)...", flush=True)
    enrich_part_a_tables()
    res = build_revised_report_and_jira()
    dur = round(time.perf_counter() - t0, 2)
    print(
        f"[T16 Part A] DONE in {dur}s | has_b1={res['has_b1']} has_b2={res['has_b2']} | "
        f"report={res['report_sha']} jira={res['jira_sha']} | "
        f"disk={res['total_data_gb']}/10.0 GB (D: free {res['free_d_gb']} GB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
