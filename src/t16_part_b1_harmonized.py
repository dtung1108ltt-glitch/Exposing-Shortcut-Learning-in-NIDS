"""T16 (SHOR-17) Part B.1: Harmonized 40-feature cross-dataset 2x2 experiment.

Removes the union of:
  - 20 features with flag_buggy=True (within the 64 mapped_1to1 features of T07)
  - 6 semantically mismatched TCP flag columns (binary CIC {0,1} vs packet-count LYCOS)
Overlap = 2 features (SYN Flag Count/flag_SYN, CWE Flag Count/flag_cwr) -> union = 24 removed -> 40 kept.

Trains 3 Boosting models (XGBoost, LightGBM stabilized, CatBoost lr=0.1) x 2 source domains
x 5 fixed seeds (42..46) = 30 models (60 evaluations on exact T08 chronological splits),
zero test-set tuning, zero matrix duplication.
Compares Macro-F1 (6), Macro-F1 (5 excl. Bot), MCC, FNR, FPR, and per-class Recall directly
against the 64-feature T16 results.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.t03_clean import (
    MAX_TOTAL_DATA_GB,
    MIN_FREE_DISK_GB,
    get_dir_size_bytes,
    get_free_gb,
    get_peak_ram_mb,
)
from src.t05_drop_identifiers import assert_no_identifiers
from src.t06_sync_labels import TARGET_CLASSES
from src.t10_xgboost import BOOTSTRAP_N, BOOTSTRAP_SEED, NUM_CLASSES, SEEDS, load_split_matrices
from src.t14_rq1_eval import BOT_IDX, _metrics_from_cm
from src.t15_ablation_appendices import _check_internal_consistency, _write_csv
from src.t16_cross_dataset import (
    DIRECTIONS,
    T16_MODELS,
    _fit_predict_boosting,
    _per_class_ovr_metrics_from_cm,
)
from src.t16_part_a_revise import compute_fnr_from_cm, stratified_bootstrap_cm_full
from src.utils import PROJECT_ROOT, now_vn_iso, sha256_file


def main() -> None:
    t_start = time.perf_counter()
    results_dir = PROJECT_ROOT / "results/T16"
    aux_dir = PROJECT_ROOT / "data/processed/t16_aux"
    aux_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build harmonized 40-feature list strictly from T07 mapping + T16 train-only diagnostics
    mapping_df = pd.read_csv(PROJECT_ROOT / "results/T07/mapping.csv")
    mapped_df = mapping_df.loc[mapping_df["mapping_status"] == "mapped_1to1"].reset_index(drop=True)
    assert len(mapped_df) == 64

    diag_64 = json.loads((results_dir / "t16_shift_and_importance_diagnostics.json").read_text(encoding="utf-8"))
    bin_flag_cic_names = {str(f["cic_name"]) for f in diag_64["binary_cic_vs_count_lycos_flags"]}
    assert len(bin_flag_cic_names) == 6, f"Expected 6 binary-vs-count TCP flags, got {len(bin_flag_cic_names)}"

    feat_audit_rows: list[dict[str, Any]] = []
    kept_cic: list[str] = []
    kept_lyc: list[str] = []
    for _, r in mapped_df.iterrows():
        c_name = str(r["cic_name"])
        l_name = str(r["lycos_name"])
        is_buggy = bool(r["flag_buggy"])
        is_bin_flag = c_name in bin_flag_cic_names
        removed = is_buggy or is_bin_flag
        if not removed:
            kept_cic.append(c_name)
            kept_lyc.append(l_name)
        reason_parts = []
        if is_buggy:
            reason_parts.append(f"t07_flag_buggy({r['bug_type']})")
        if is_bin_flag:
            reason_parts.append("binary_cic_vs_count_lycos_tcp_flag")
        feat_audit_rows.append(
            {
                "cic_name": c_name,
                "lycos_name": l_name,
                "flag_buggy_20": is_buggy,
                "bug_type": str(r["bug_type"]),
                "binary_vs_count_flag_6": is_bin_flag,
                "in_both_groups": is_buggy and is_bin_flag,
                "harmonized_status": "removed_24" if removed else "kept_40",
                "removal_reason": "; ".join(reason_parts) if reason_parts else "kept_harmonized",
            }
        )

    n_buggy = sum(1 for r in feat_audit_rows if r["flag_buggy_20"])
    n_bin = sum(1 for r in feat_audit_rows if r["binary_vs_count_flag_6"])
    n_both = sum(1 for r in feat_audit_rows if r["in_both_groups"])
    n_removed = sum(1 for r in feat_audit_rows if r["harmonized_status"] == "removed_24")
    n_kept = len(kept_cic)
    assert n_buggy == 20 and n_bin == 6 and n_both == 2 and n_removed == 24 and n_kept == 40, (
        f"Unexpected counts: buggy={n_buggy}, bin={n_bin}, both={n_both}, removed={n_removed}, kept={n_kept}"
    )
    assert_no_identifiers(kept_cic)
    assert_no_identifiers(kept_lyc)
    _write_csv(results_dir / "t16_harmonized_features.csv", feat_audit_rows, list(feat_audit_rows[0].keys()))
    print(
        f"[T16 B.1] Harmonized feature space: 64 - (20 buggy U 6 tcp_flags; overlap=2 -> 24 removed) = {n_kept} features",
        flush=True,
    )

    # 2. Load 40-feature projected matrices on exact finalized T08 splits
    schema = json.loads((PROJECT_ROOT / "results/T05/feature_schema.json").read_text(encoding="utf-8"))
    cic_split_path = PROJECT_ROOT / "data/processed/t08_split/cic_split_indices.parquet"
    lyc_split_path = PROJECT_ROOT / "data/processed/t08_split/lycos_split_indices.parquet"
    bt_df = pd.read_parquet(PROJECT_ROOT / "data/processed/t08_split/boundary_tie_rows.parquet")
    cic_bt_rids = set(bt_df.loc[bt_df["dataset"] == "CIC-IDS2017", "row_id"].astype(int))
    lyc_bt_rids = set(bt_df.loc[bt_df["dataset"] == "LYCOS-IDS2017", "row_id"].astype(int))
    del bt_df

    cic_schema_40 = dict(schema["CIC-IDS2017"])
    cic_schema_40["feature_cols"] = kept_cic
    lyc_schema_40 = dict(schema["LYCOS-IDS2017"])
    lyc_schema_40["feature_cols"] = kept_lyc

    cic = load_split_matrices("CIC-IDS2017", cic_schema_40, cic_split_path, cic_bt_rids)
    lyc = load_split_matrices("LYCOS-IDS2017", lyc_schema_40, lyc_split_path, lyc_bt_rids)

    X_cic_tr, y_cic_tr = cic["X_train"], cic["y_train"]
    X_cic_te, y_cic_te = cic["X_test"], cic["y_test"]
    X_lyc_tr, y_lyc_tr = lyc["X_train"], lyc["y_train"]
    X_lyc_te, y_lyc_te = lyc["X_test"], lyc["y_test"]

    assert X_cic_tr.shape == (2_015_950, 40) and X_cic_te.shape == (503_991, 40)
    assert X_lyc_tr.shape == (1_469_987, 40) and X_lyc_te.shape == (367_500, 40)
    assert np.isfinite(X_cic_tr).all() and np.isfinite(X_cic_te).all()
    assert np.isfinite(X_lyc_tr).all() and np.isfinite(X_lyc_te).all()

    # Load 64-feature reference summary & per-class metrics for direct side-by-side deltas
    ref64_sum = pd.read_csv(results_dir / "t16_cross_dataset_summary.csv").set_index(["model", "direction"])
    ref64_pc = pd.read_csv(results_dir / "t16_per_class_metrics.csv").set_index(["model", "direction", "class_name"])

    # 3. Train 30 models (3 models x 2 sources x 5 seeds) & evaluate 2x2 matrix (60 evals)
    per_seed_rows: list[dict[str, Any]] = []
    per_seed_per_class: dict[tuple[str, str], list[dict[str, Any]]] = {}
    seed42_cms: dict[tuple[str, str], np.ndarray] = {}
    all_seed_cms: dict[tuple[str, str], list[np.ndarray]] = {}
    stability_audits: list[dict[str, Any]] = []
    consistency_audits: list[dict[str, Any]] = []
    ypred_cache: dict[str, np.ndarray] = {}

    tmp_dir = results_dir / "_tmp_b1"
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
                preds, audit, fit_sec, pred_sec, _ = _fit_predict_boosting(
                    slug=slug,
                    seed=seed,
                    X_tr=X_tr,
                    y_tr=y_tr,
                    eval_arrays=eval_arrays,
                    variant_label=f"{src_short}_40",
                    tmp_dir=tmp_dir,
                    extract_importance=False,
                )
                audit["train_dataset"] = src_ds
                stability_audits.append(audit)

                for dir_key, test_ds, regime, y_te in [
                    (f"{src_short}->{src_short}", src_ds, "in_domain_40", y_cic_te if src_short == "CIC" else y_lyc_te),
                    (f"{src_short}->{tgt_short}", tgt_ds, "cross_dataset_40", y_lyc_te if src_short == "CIC" else y_cic_te),
                ]:
                    y_pred = preds[dir_key]
                    cm = confusion_matrix(y_te, y_pred, labels=list(range(NUM_CLASSES)))
                    m = _metrics_from_cm(cm)
                    fnr_d = compute_fnr_from_cm(cm)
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
                            "n_features": 40,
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
                            "fnr_attack_binary": round(fnr_d["fnr_attack_binary"], 6),
                            "recall_attack_pooled_binary": round(fnr_d["recall_attack_pooled_binary"], 6),
                            "fnr_attack_exact_class": round(fnr_d["fnr_attack_exact_class"], 6),
                            "bot_f1": round(m["per_class_f1"][BOT_IDX], 6),
                            "fit_sec": fit_sec,
                            "pred_sec": pred_sec,
                            "internal_consistent": chk["consistent"],
                            "max_abs_diff": chk["max_abs_diff"],
                        }
                    )

                in_m = next(r for r in per_seed_rows[-2:] if r["regime"] == "in_domain_40")
                cr_m = next(r for r in per_seed_rows[-2:] if r["regime"] == "cross_dataset_40")
                print(
                    f"[T16 B.1-40] {model_name:<8} src={src_short:<5} s={seed} fit={fit_sec:>6.2f}s | "
                    f"in({in_m['direction']}) F1={in_m['f1_macro_6cls']*100:5.2f}% MCC={in_m['mcc']*100:5.2f}% | "
                    f"cross({cr_m['direction']}) F1={cr_m['f1_macro_6cls']*100:5.2f}% MCC={cr_m['mcc']*100:5.2f}% "
                    f"FNR={cr_m['fnr_attack_binary']*100:5.2f}% FPR={cr_m['fpr']*100:6.3f}%",
                    flush=True,
                )
                gc.collect()

    if tmp_dir.exists():
        for p in tmp_dir.iterdir():
            p.unlink()
        tmp_dir.rmdir()

    # 4. Save compact uint8 prediction cache
    npz_path = aux_dir / "t16_harmonized_40_ypred.npz"
    np.savez_compressed(npz_path, **ypred_cache)
    npz_sha = sha256_file(npz_path)
    npz_mb = round(npz_path.stat().st_size / (1024**2), 2)

    # 5. Aggregate 5-seed summary + pooled5 & seed42 bootstrap CIs + 40-vs-64 deltas
    per_seed_df = pd.DataFrame(per_seed_rows)
    summary_rows: list[dict[str, Any]] = []
    summary_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    cm_payload: dict[str, Any] = {"labels": list(TARGET_CLASSES), "directions": {}}

    for model_name, _ in T16_MODELS:
        for dir_key, src_ds, tgt_ds, regime_64 in DIRECTIONS:
            regime_40 = "in_domain_40" if regime_64 == "in_domain_64" else "cross_dataset_40"
            sub = per_seed_df[(per_seed_df["model"] == model_name) & (per_seed_df["direction"] == dir_key)]
            cms = all_seed_cms[(model_name, dir_key)]
            cm_pooled = np.sum(np.stack(cms, axis=0), axis=0).astype(np.int64)
            cm_mean = np.mean(np.stack(cms, axis=0), axis=0)
            cm_payload["directions"][f"{model_name}::{dir_key}"] = {
                "seed_42": seed42_cms[(model_name, dir_key)].tolist(),
                "mean_5seeds": [[round(float(v), 2) for v in row] for row in cm_mean],
                "pooled_5seeds": cm_pooled.tolist(),
            }

            b_s42 = stratified_bootstrap_cm_full(seed42_cms[(model_name, dir_key)], BOOTSTRAP_N, BOOTSTRAP_SEED)
            b_p5 = stratified_bootstrap_cm_full(cm_pooled, BOOTSTRAP_N, BOOTSTRAP_SEED)

            row: dict[str, Any] = {
                "model": model_name,
                "train_dataset": src_ds,
                "test_dataset": tgt_ds,
                "direction": dir_key,
                "regime": regime_40,
                "n_features": 40,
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
                "fnr_attack_binary",
                "recall_attack_pooled_binary",
                "fnr_attack_exact_class",
                "bot_f1",
            ]:
                vals = sub[col].to_numpy(dtype=np.float64)
                nd = 1 if col == "false_alarms_per_10m" else 6
                row[f"{col}_mean"] = round(float(vals.mean()), nd)
                row[f"{col}_std"] = round(float(vals.std(ddof=1)), nd)

            row.update(b_s42)
            for k, v in b_p5.items():
                row[f"pooled5_{k}"] = v

            r64 = ref64_sum.loc[(model_name, dir_key)]
            row["f1_macro_6cls_mean_64"] = round(float(r64["f1_macro_6cls_mean"]), 6)
            row["delta_f1_6_40_vs_64"] = round(row["f1_macro_6cls_mean"] - float(r64["f1_macro_6cls_mean"]), 6)
            row["f1_macro_5cls_no_bot_mean_64"] = round(float(r64["f1_macro_5cls_no_bot_mean"]), 6)
            row["delta_f1_5_40_vs_64"] = round(
                row["f1_macro_5cls_no_bot_mean"] - float(r64["f1_macro_5cls_no_bot_mean"]), 6
            )
            row["mcc_mean_64"] = round(float(r64["mcc_mean"]), 6)
            row["delta_mcc_40_vs_64"] = round(row["mcc_mean"] - float(r64["mcc_mean"]), 6)
            row["fnr_attack_binary_mean_64"] = round(float(r64["fnr_attack_binary_mean"]), 6)
            row["delta_fnr_40_vs_64"] = round(row["fnr_attack_binary_mean"] - float(r64["fnr_attack_binary_mean"]), 6)
            row["fpr_mean_64"] = round(float(r64["fpr_mean"]), 6)
            row["delta_fpr_40_vs_64"] = round(row["fpr_mean"] - float(r64["fpr_mean"]), 6)

            summary_rows.append(row)
            summary_lookup[(model_name, dir_key)] = row

    for row in summary_rows:
        m_name = row["model"]
        src_short = "CIC" if row["train_dataset"] == "CIC-IDS2017" else "LYCOS"
        tgt_short = "CIC" if row["test_dataset"] == "CIC-IDS2017" else "LYCOS"
        src_in = summary_lookup[(m_name, f"{src_short}->{src_short}")]
        tgt_in = summary_lookup[(m_name, f"{tgt_short}->{tgt_short}")]
        row["delta_f1_6_vs_source_in40"] = round(row["f1_macro_6cls_mean"] - src_in["f1_macro_6cls_mean"], 6)
        row["delta_f1_6_vs_target_in40"] = round(row["f1_macro_6cls_mean"] - tgt_in["f1_macro_6cls_mean"], 6)

    # 6. Per-class summary (72 rows) with side-by-side 64-feature recall/F1 comparison
    per_class_rows: list[dict[str, Any]] = []
    for model_name, _ in T16_MODELS:
        for dir_key, _, _, regime_64 in DIRECTIONS:
            regime_40 = "in_domain_40" if regime_64 == "in_domain_64" else "cross_dataset_40"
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
                r64_pc = ref64_pc.loc[(model_name, dir_key, cname)]

                per_class_rows.append(
                    {
                        "model": model_name,
                        "direction": dir_key,
                        "regime": regime_40,
                        "class_id": cid,
                        "class_name": cname,
                        "support": int(runs[0]["support"][cid]),
                        "precision_mean": p_m,
                        "precision_std": p_s,
                        "recall_mean": r_m,
                        "recall_std": r_s,
                        "recall_mean_64": round(float(r64_pc["recall_mean"]), 6),
                        "delta_recall_40_vs_64": round(r_m - float(r64_pc["recall_mean"]), 6),
                        "f1_mean": f_m,
                        "f1_std": f_s,
                        "f1_mean_64": round(float(r64_pc["f1_mean"]), 6),
                        "delta_f1_40_vs_64": round(f_m - float(r64_pc["f1_mean"]), 6),
                        "ovr_mcc_mean": mcc_m,
                        "ovr_mcc_std": mcc_s,
                        "ovr_fpr_mean": ofpr_m,
                        "ovr_fpr_std": ofpr_s,
                        "benign_to_class_fpr_mean": bfpr_m,
                        "benign_to_class_fpr_std": bfpr_s,
                    }
                )

    # 7. Stability & consistency audit
    audit_payload = {
        "n_features": 40,
        "n_models_audited": len(stability_audits),
        "all_completed_rounds": all(bool(a.get("completed_all_rounds", False)) for a in stability_audits),
        "total_nan_inf_leaves": sum(int(a.get("n_nan_inf", 0)) for a in stability_audits),
        "total_leaves_abs_gt_50": sum(int(a.get("n_abs_gt_50", 0)) for a in stability_audits),
        "n_evaluations_consistency_checked": len(consistency_audits),
        "all_internally_consistent": all(bool(c["consistent"]) for c in consistency_audits),
        "max_internal_consistency_abs_diff": max(float(c["max_abs_diff"]) for c in consistency_audits),
        "models": stability_audits,
        "consistency_checks": consistency_audits,
    }

    # 8. Write all Part B.1 artifacts
    _write_csv(results_dir / "t16_harmonized_40_metrics_per_seed.csv", per_seed_rows, list(per_seed_rows[0].keys()))
    _write_csv(results_dir / "t16_harmonized_40_summary.csv", summary_rows, list(summary_rows[0].keys()))
    _write_csv(results_dir / "t16_harmonized_40_per_class.csv", per_class_rows, list(per_class_rows[0].keys()))
    (results_dir / "t16_harmonized_40_confusion_matrices.json").write_text(
        json.dumps(cm_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (results_dir / "t16_harmonized_40_stability_audit.json").write_text(
        json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    raw_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data/raw") / (1024**3), 3)
    proc_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data/processed") / (1024**3), 3)
    total_data_gb = round(raw_gb + proc_gb, 3)
    free_d_gb = round(get_free_gb(PROJECT_ROOT), 3)
    peak_ram_mb = round(get_peak_ram_mb(), 2)
    dur_sec = round(time.perf_counter() - t_start, 2)

    # Record Part B.1 metadata into run_config.json
    cfg_path = results_dir / "run_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["extra"]["part_b1_harmonized_40"] = {
        "completed_at": now_vn_iso(),
        "n_common_before": 64,
        "n_buggy_t07": n_buggy,
        "n_binary_vs_count_tcp_flags": n_bin,
        "n_overlap": n_both,
        "overlap_features": [r["cic_name"] for r in feat_audit_rows if r["in_both_groups"]],
        "n_removed_union": n_removed,
        "n_harmonized_kept": n_kept,
        "harmonized_feature_pairs_40": list(zip(kept_cic, kept_lyc)),
        "stability_summary": {
            "n_models_audited": audit_payload["n_models_audited"],
            "all_completed_rounds": audit_payload["all_completed_rounds"],
            "total_nan_inf_leaves": audit_payload["total_nan_inf_leaves"],
            "total_leaves_abs_gt_50": audit_payload["total_leaves_abs_gt_50"],
            "all_internally_consistent": audit_payload["all_internally_consistent"],
            "max_internal_consistency_abs_diff": audit_payload["max_internal_consistency_abs_diff"],
        },
    }
    cfg["extra"]["part_b1_resources"] = {
        "duration_sec": dur_sec,
        "peak_ram_mb": peak_ram_mb,
        "npz_path": "data/processed/t16_aux/t16_harmonized_40_ypred.npz",
        "npz_sha256": npz_sha[:8],
        "npz_mb": npz_mb,
        "raw_gb": raw_gb,
        "processed_gb": proc_gb,
        "total_data_gb": total_data_gb,
        "disk_free_d_gb": free_d_gb,
    }
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"[T16 B.1] COMPLETE in {dur_sec}s | peak_ram={peak_ram_mb} MiB | npz={npz_mb} MiB ({npz_sha[:8]}) | "
        f"disk={total_data_gb}/{MAX_TOTAL_DATA_GB} GB (D: free {free_d_gb} GB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
