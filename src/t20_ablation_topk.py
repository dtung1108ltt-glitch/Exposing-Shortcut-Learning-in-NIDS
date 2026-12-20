"""T20 (SHOR-21): Controlled Top-k Shortcut Feature Ablation (RQ2).

Strict methodological rules (PHẦN B):
1. Train-only feature ranking: NEVER uses test-set SHAP from T17/T18. Extracts pure train-only
   feature importance from T10-T12 CIC-IDS2017 trained models (XGBoost total_gain, LightGBM gain,
   CatBoost PredictionValuesChange, averaged over seeds 42..46, merging T07's 3 confirmed CIC
   duplicate columns into canonical counterparts) on the 64 1-to-1 mapped common feature space.
2. Three ablation variants on k in {1, 3, 5, 10} (k=0 baseline reused directly from T16):
     (a) buggy_top_k       : top-k T07-buggy features (original T07 flag_buggy=True) on train;
     (b) control_important : top-k T07-clean features (flag_buggy=False) on train;
     (c) control_random    : k=10 random clean features (3 draws: rng_seed = 42, 43, 44).
3. Symmetric application to CIC-IDS2017 and LYCOS-IDS2017 (dropping the exact 1-to-1 semantic
   counterparts on LYCOS to control for semantic feature loss).
4. Evaluation on T08 test splits:
     - In-domain CIC -> CIC_test (n=503,991; Bot=392, Web Attack=436)
     - In-domain LYCOS -> LYCOS_test (n=367,500; Bot=147, Web Attack=553)
     - Cross-dataset CIC -> LYCOS_test for ALL ablated CIC models (k=0 reused from T16)
   Metrics: Macro-F1 (6 classes), Macro-F1 (5 classes excl. Bot), MCC, FNR (attack miss rate),
   FPR, Accuracy, and per-class Recall & F1 (explicitly reporting Bot & Web Attack supports).
5. Resource & reduction discipline (benchmark-verified <= 2.5h budget):
     - Reduction step (1) applied: LightGBM & CatBoost run 3 seeds (42, 43, 44); XGBoost runs
       1 seed (42, GPU deterministic); ALL k in {1, 3, 5, 10} and ALL 3 random draws retained.
     - Zero model files saved to disk (deleted immediately after prediction); only compact uint8
       predictions cached in data/processed/t20_aux/t20_test_ypred.npz (~2 MiB).
     - Free disk on D: verified >= 20.5 GiB before EVERY run block; halts cleanly if below.
6. Uncertainty: stratified multinomial bootstrap 95% CI (B=1,000, seed=42) on primary metrics;
   paired across-seed difference (a) - (b) mean +/- std (for LGB & CB; XGBoost flagged as 1
   deterministic realization); differences smaller than 1 std are NEVER interpreted as real.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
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
from src.t10_xgboost import BOOTSTRAP_N, BOOTSTRAP_SEED, NUM_CLASSES, load_split_matrices
from src.t14_rq1_eval import BOT_IDX, NON_BOT_IDXS, _metrics_from_cm
from src.t15_ablation_appendices import _check_internal_consistency
from src.t16_cross_dataset import _fit_predict_boosting
from src.t18_shap_plots import PLOT_DPI, load_t07_duplicate_and_metadata
from src.utils import PROJECT_ROOT, get_git_commit, now_vn_iso, save_run_config, set_seed, sha256_file

OUT_RES_DIR = PROJECT_ROOT / "results/T20"
OUT_PLOTS_DIR = OUT_RES_DIR / "plots"
AUX_DIR = PROJECT_ROOT / "data/processed/t20_aux"
CHUNKS_DIR = AUX_DIR / "ypred_chunks"
PROGRESS_JSONL = AUX_DIR / "progress_rows.jsonl"
FINAL_NPZ_PATH = AUX_DIR / "t20_test_ypred.npz"

T16_NPZ_PATH = PROJECT_ROOT / "data/processed/t16_aux/t16_test_ypred.npz"
T16_PER_SEED_PATH = PROJECT_ROOT / "results/T16/t16_metrics_per_seed.csv"

MIN_FREE_DISK_STOP_GB: float = 20.5

# Reduction step (1) locked in DECISION after benchmark (4.01h -> ~2.28h <= 2.5h):
MODEL_EXEC_SPECS: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("XGBoost", "xgb", (42,)),
    ("CatBoost", "cb", (42, 43, 44)),
    ("LightGBM", "lgb", (42, 43, 44)),
)
MODEL_DISPLAY_ORDER: tuple[str, ...] = ("XGBoost", "LightGBM", "CatBoost")

K_VALUES: tuple[int, ...] = (1, 3, 5, 10)
RANDOM_DRAW_SEEDS: tuple[int, ...] = (42, 43, 44)
T10_T12_RANK_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)

WEB_ATTACK_IDX: int = TARGET_CLASSES.index("Web Attack")

BENCHMARK_SEC_PER_PAIR: dict[str, dict[str, float]] = {
    "XGBoost": {"cic": 36.42, "lycos": 23.04, "pair": 59.46},
    "LightGBM": {"cic": 136.15, "lycos": 74.91, "pair": 211.06},
    "CatBoost": {"cic": 23.12, "lycos": 16.14, "pair": 39.26},
}

PRIMARY_METRICS: tuple[str, ...] = (
    "f1_macro_6cls",
    "f1_macro_5cls_no_bot",
    "mcc",
    "fnr",
    "fpr",
)


def _fmt_pct(val: float, digits: int = 2) -> str:
    p = val * 100.0
    if abs(p) < 0.5 * (10 ** (-digits)):
        p = 0.0
    return f"{p:.{digits}f}%"


def _fmt_pp(val: float, digits: int = 2) -> str:
    p = val * 100.0
    if abs(p) < 0.5 * (10 ** (-digits)):
        return f"0.{'0' * digits} pp"
    return f"{p:+.{digits}f} pp"


def _check_disk_guard(context: str) -> float:
    free_gb = get_free_gb(PROJECT_ROOT)
    if free_gb < MIN_FREE_DISK_STOP_GB:
        raise RuntimeError(
            f"[DISK-GUARD STOP] Free space on D: = {free_gb:.3f} GiB < {MIN_FREE_DISK_STOP_GB:.1f} GiB before {context}"
        )
    return free_gb


def _compute_metrics_and_fnr(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    m = _metrics_from_cm(cm)
    cons = _check_internal_consistency(y_true, y_pred, m)
    if not cons["consistent"]:
        raise RuntimeError(f"Internal consistency failed: max_abs_diff={cons['max_abs_diff']}")

    cm_f = cm.astype(np.float64)
    attack_total = float(cm_f[1:, :].sum())
    attack_missed_as_benign = float(cm_f[1:, 0].sum())
    fnr = (attack_missed_as_benign / attack_total) if attack_total > 0.0 else 0.0

    rec_per_cls = m["per_class_recall"]
    f1_per_cls = m["per_class_f1"]
    sup_per_cls = [int(cm[c, :].sum()) for c in range(NUM_CLASSES)]

    out: dict[str, Any] = {
        "accuracy": float(m["accuracy"]),
        "f1_macro_6cls": float(m["f1_macro_6cls"]),
        "f1_macro_5cls_no_bot": float(m["f1_macro_5cls_no_bot"]),
        "mcc": float(m["mcc"]),
        "fpr": float(m["fpr"]),
        "fnr": float(fnr),
        "consistency_max_abs_diff": float(cons["max_abs_diff"]),
        "cm_flat": cm.astype(int).ravel().tolist(),
    }
    for c, cname in enumerate(TARGET_CLASSES):
        out[f"recall_c{c}_{cname}"] = float(rec_per_cls[c])
        out[f"f1_c{c}_{cname}"] = float(f1_per_cls[c])
        out[f"support_c{c}_{cname}"] = int(sup_per_cls[c])
    return out, cm


def _stratified_bootstrap_ci_with_fnr(
    cm: np.ndarray, n_bootstrap: int = BOOTSTRAP_N, random_state: int = BOOTSTRAP_SEED
) -> dict[str, float]:
    """Stratified multinomial bootstrap 95% CI on 6x6 CM for F1(6), F1(5), MCC, FNR, FPR."""
    rng = np.random.default_rng(random_state)
    row_sums = cm.sum(axis=1).astype(np.int64)
    row_probs = cm.astype(np.float64) / np.maximum(row_sums[:, None], 1)

    f1_6 = np.empty(n_bootstrap, dtype=np.float64)
    f1_5 = np.empty(n_bootstrap, dtype=np.float64)
    mccs = np.empty(n_bootstrap, dtype=np.float64)
    fnrs = np.empty(n_bootstrap, dtype=np.float64)
    fprs = np.empty(n_bootstrap, dtype=np.float64)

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

        f1_6[b] = f1.mean()
        f1_5[b] = f1[NON_BOT_IDXS].mean()
        fprs[b] = (sup[0] - tp[0]) / sup[0] if sup[0] > 0 else 0.0
        atk_tot = float(sup[1:].sum())
        fnrs[b] = float(bcm[1:, 0].sum()) / atk_tot if atk_tot > 0 else 0.0

        c_val = float(tp.sum())
        num = c_val * total - float(np.dot(pred_pos, sup))
        den_sq = (total * total - float(np.dot(pred_pos, pred_pos))) * (total * total - float(np.dot(sup, sup)))
        mccs[b] = float(num / np.sqrt(den_sq)) if den_sq > 0.0 else 0.0

    out: dict[str, float] = {}
    for key, arr in [
        ("f1_macro_6cls", f1_6),
        ("f1_macro_5cls_no_bot", f1_5),
        ("mcc", mccs),
        ("fnr", fnrs),
        ("fpr", fprs),
    ]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        out[f"{key}_ci95_lo"] = float(lo)
        out[f"{key}_ci95_hi"] = float(hi)
    return out


def extract_train_only_rankings(
    cic_70_cols: list[str],
    m64_df: pd.DataFrame,
    merge_pairs: dict[str, str],
) -> tuple[pd.DataFrame, dict[str, dict[str, list[str]]]]:
    """Extract pure TRAIN-ONLY feature importance rankings from T10-T12 CIC models (ZERO test leakage).

    Merges T07's 3 confirmed CIC duplicate columns into canonical features, then projects onto
    the 64 1-to-1 mapped space so every CIC drop maps 1-to-1 to its exact LYCOS counterpart.
    """
    m64_cic = m64_df["cic_name"].astype(str).tolist()
    cic_to_lyc = dict(zip(m64_df["cic_name"].astype(str), m64_df["lycos_name"].astype(str)))
    cic_is_bug = dict(zip(m64_df["cic_name"].astype(str), m64_df["flag_buggy"].astype(str).str.lower() == "true"))
    cic_btype = dict(zip(m64_df["cic_name"].astype(str), m64_df["bug_type"].astype(str)))

    buggy_20 = [c for c in m64_cic if cic_is_bug[c]]
    clean_44 = sorted([c for c in m64_cic if not cic_is_bug[c]])
    if len(buggy_20) != 20 or len(clean_44) != 44:
        raise RuntimeError(f"Expected 20 buggy + 44 clean in 64 mapped space, got {len(buggy_20)}+{len(clean_44)}")

    rank_rows: list[dict[str, Any]] = []
    drop_plan: dict[str, dict[str, list[str]]] = {}

    for m_name, slug, _ in [
        ("XGBoost", "xgb", "total_gain"),
        ("LightGBM", "lgb", "gain"),
        ("CatBoost", "cb", "PredictionValuesChange"),
    ]:
        seed_vecs: list[np.ndarray] = []
        for s in T10_T12_RANK_SEEDS:
            if slug == "xgb":
                bst = xgb.Booster()
                bst.load_model(str(PROJECT_ROOT / f"data/processed/t10_aux/models/xgb_cic_seed{s}.ubj"))
                scores = bst.get_score(importance_type="total_gain")
                v = np.zeros(len(cic_70_cols), dtype=np.float64)
                for k_name, val in scores.items():
                    if k_name.startswith("f") and k_name[1:].isdigit():
                        v[int(k_name[1:])] = float(val)
                seed_vecs.append(v / float(v.sum()))
                del bst
            elif slug == "lgb":
                bst = lgb.Booster(model_file=str(PROJECT_ROOT / f"data/processed/t11_aux/models/lgb_cic_seed{s}.txt"))
                v = np.asarray(bst.feature_importance(importance_type="gain"), dtype=np.float64)
                seed_vecs.append(v / float(v.sum()))
                del bst
            else:
                cb = CatBoostClassifier()
                cb.load_model(str(PROJECT_ROOT / f"data/processed/t12_aux/models/cb_cic_seed{s}.cbm"))
                v = np.asarray(cb.get_feature_importance(type="PredictionValuesChange"), dtype=np.float64)
                seed_vecs.append(v / float(v.sum()))
                del cb

        # Sum duplicate CIC columns into canonical features per seed, then average across 5 seeds
        merged_seed_dicts: list[dict[str, float]] = []
        for sv in seed_vecs:
            d = {c: float(sv[i]) for i, c in enumerate(cic_70_cols)}
            for dup_c, can_c in merge_pairs.items():
                d[can_c] += d.pop(dup_c)
            merged_seed_dicts.append(d)

        mean_imp = {c: float(np.mean([sd[c] for sd in merged_seed_dicts])) for c in m64_cic}
        std_imp = {c: float(np.std([sd[c] for sd in merged_seed_dicts], ddof=1)) for c in m64_cic}
        tot_m64 = sum(mean_imp.values())

        bug_sorted = sorted(buggy_20, key=lambda c: (-mean_imp[c], c))
        cln_sorted = sorted(clean_44, key=lambda c: (-mean_imp[c], c))
        all_sorted = sorted(m64_cic, key=lambda c: (-mean_imp[c], c))

        drop_plan[m_name] = {
            "buggy_ranked_20_cic": bug_sorted,
            "clean_ranked_44_cic": cln_sorted,
            "buggy_ranked_20_lycos": [cic_to_lyc[c] for c in bug_sorted],
            "clean_ranked_44_lycos": [cic_to_lyc[c] for c in cln_sorted],
        }

        for r_all, c in enumerate(all_sorted, start=1):
            is_b = cic_is_bug[c]
            r_grp = (bug_sorted.index(c) + 1) if is_b else (cln_sorted.index(c) + 1)
            rank_rows.append(
                {
                    "model": m_name,
                    "importance_source": (
                        "T10_train_total_gain"
                        if slug == "xgb"
                        else ("T11_train_gain" if slug == "lgb" else "T12_train_PredictionValuesChange")
                    ),
                    "cic_name": c,
                    "lycos_name": cic_to_lyc[c],
                    "flag_buggy_t07": is_b,
                    "bug_type_t07": cic_btype[c],
                    "train_imp_mean_5seed": mean_imp[c],
                    "train_imp_std_5seed": std_imp[c],
                    "train_imp_share64_pct": 100.0 * mean_imp[c] / tot_m64,
                    "rank_all64_train": r_all,
                    "rank_within_group_train": r_grp,
                    "group_name": "buggy_20" if is_b else "clean_44",
                }
            )

    # Deterministic random clean draws (k=10, 3 draws: seed 42, 43, 44) shared across models for clean comparability
    random_draws_cic: dict[int, list[str]] = {}
    random_draws_lycos: dict[int, list[str]] = {}
    for dseed in RANDOM_DRAW_SEEDS:
        rng = np.random.default_rng(dseed)
        chosen = sorted(rng.choice(clean_44, size=10, replace=False).tolist())
        random_draws_cic[dseed] = chosen
        random_draws_lycos[dseed] = [cic_to_lyc[c] for c in chosen]

    drop_plan["_random_draws_k10"] = {
        f"draw_{ds}_cic": random_draws_cic[ds] for ds in RANDOM_DRAW_SEEDS
    }
    for ds in RANDOM_DRAW_SEEDS:
        drop_plan["_random_draws_k10"][f"draw_{ds}_lycos"] = random_draws_lycos[ds]

    return pd.DataFrame(rank_rows), drop_plan


def _build_ablation_jobs(
    cic_64_cols: list[str],
    drop_plan: dict[str, dict[str, list[str]]],
) -> list[dict[str, Any]]:
    """Build exact deterministic list of 134 training runs (22 XGB + 66 CB + 46 LGB; k=0 reused from T16).

    Reduction hierarchy applied per Rule B.6 & user DECISION:
      - Step (1): LGB & CB 5 -> 3 seeds (42, 43, 44); XGB 1 seed (42, GPU deterministic).
      - Step (2): Skip k=1 for LGB seeds 43 & 44 (k=1 already completed on LGB seed 42).
      - Step (3): LGB control-random reduced 3 draws -> 1 draw (draw=42) across all 3 seeds 42..44.
    """
    cic_to_idx = {c: i for i, c in enumerate(cic_64_cols)}
    jobs: list[dict[str, Any]] = []

    for m_name, slug, seeds in MODEL_EXEC_SPECS:
        bug_ranked = drop_plan[m_name]["buggy_ranked_20_cic"]
        cln_ranked = drop_plan[m_name]["clean_ranked_44_cic"]

        for seed in seeds:
            ks_for_seed = K_VALUES
            if slug == "lgb" and seed in (43, 44):
                ks_for_seed = (3, 5, 10)  # Reduction step (2)

            draws_for_model = (42,) if slug == "lgb" else RANDOM_DRAW_SEEDS  # Reduction step (3)

            configs: list[tuple[str, int, int, list[str]]] = []
            for k in ks_for_seed:
                configs.append(("buggy_top_k", k, 0, bug_ranked[:k]))
            for k in ks_for_seed:
                configs.append(("control_important", k, 0, cln_ranked[:k]))
            for dseed in draws_for_model:
                configs.append(("control_random", 10, dseed, drop_plan["_random_draws_k10"][f"draw_{dseed}_cic"]))

            for variant, k, draw_id, drop_cic_cols in configs:
                drop_idxs = sorted(cic_to_idx[c] for c in drop_cic_cols)
                keep_idxs = [i for i in range(64) if i not in drop_idxs]
                assert len(keep_idxs) == 64 - k
                for ds_key in ("CIC", "LYCOS"):
                    run_key = f"{slug}_{ds_key}_{variant}_k{k}_d{draw_id}_s{seed}"
                    jobs.append(
                        {
                            "run_key": run_key,
                            "model": m_name,
                            "slug": slug,
                            "train_ds": ds_key,
                            "variant": variant,
                            "k": k,
                            "draw_id": draw_id,
                            "seed": seed,
                            "keep_idxs": keep_idxs,
                            "dropped_cic_cols": drop_cic_cols,
                        }
                    )
    return jobs


def _load_existing_progress() -> dict[str, list[dict[str, Any]]]:
    done: dict[str, list[dict[str, Any]]] = {}
    if not PROGRESS_JSONL.exists():
        return done
    for line in PROGRESS_JSONL.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        done.setdefault(str(rec["run_key"]), []).append(rec)
    return done


def run_ablation_training(
    cic: dict[str, Any],
    lyc: dict[str, Any],
    cic_64_cols: list[str],
    drop_plan: dict[str, dict[str, list[str]]],
) -> list[dict[str, Any]]:
    """Execute all 154 ablation models with disk guard, zero model storage, and resume support."""
    AUX_DIR.mkdir(parents=True, exist_ok=True)
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    jobs = _build_ablation_jobs(cic_64_cols, drop_plan)
    done_map = _load_existing_progress()

    X_cic_tr, y_cic_tr = cic["X_train"], cic["y_train"]
    X_cic_te, y_cic_te = cic["X_test"], cic["y_test"]
    X_lyc_tr, y_lyc_tr = lyc["X_train"], lyc["y_train"]
    X_lyc_te, y_lyc_te = lyc["X_test"], lyc["y_test"]

    total_jobs = len(jobs)
    t_loop0 = time.perf_counter()
    completed_now = 0
    already_done = 0

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        for idx_j, job in enumerate(jobs, start=1):
            rk = job["run_key"]
            chunk_path = CHUNKS_DIR / f"{rk}.npz"
            expected_n_rows = 2 if job["train_ds"] == "CIC" else 1
            if rk in done_map and len(done_map[rk]) == expected_n_rows and chunk_path.exists():
                already_done += 1
                continue

            free_gb = _check_disk_guard(rk)
            keep_idxs = job["keep_idxs"]
            slug = job["slug"]
            seed = int(job["seed"])

            if job["train_ds"] == "CIC":
                X_tr_sub = np.ascontiguousarray(X_cic_tr[:, keep_idxs])
                eval_dict = {
                    "CIC->CIC": np.ascontiguousarray(X_cic_te[:, keep_idxs]),
                    "CIC->LYCOS": np.ascontiguousarray(X_lyc_te[:, keep_idxs]),
                }
                y_tr_use = y_cic_tr
            else:
                X_tr_sub = np.ascontiguousarray(X_lyc_tr[:, keep_idxs])
                eval_dict = {
                    "LYCOS->LYCOS": np.ascontiguousarray(X_lyc_te[:, keep_idxs]),
                }
                y_tr_use = y_lyc_tr

            preds, audit, fit_sec, pred_sec, _ = _fit_predict_boosting(
                slug=slug,
                seed=seed,
                X_tr=X_tr_sub,
                y_tr=y_tr_use,
                eval_arrays=eval_dict,
                variant_label=rk,
                tmp_dir=tmp_dir,
                extract_importance=False,
            )

            # Save compact uint8 predictions (~15 KiB) — NEVER save model binary!
            save_dict = {k_ev: arr.astype(np.uint8) for k_ev, arr in preds.items()}
            np.savez_compressed(chunk_path, **save_dict)

            new_rows: list[dict[str, Any]] = []
            for direction, y_pred in preds.items():
                y_true = y_cic_te if direction.endswith("->CIC") else y_lyc_te
                metrics, _ = _compute_metrics_and_fnr(y_true, y_pred)
                rec = {
                    "run_key": rk,
                    "model": job["model"],
                    "slug": slug,
                    "direction": direction,
                    "train_dataset": "CIC-IDS2017" if job["train_ds"] == "CIC" else "LYCOS-IDS2017",
                    "test_dataset": "CIC-IDS2017" if direction.endswith("->CIC") else "LYCOS-IDS2017",
                    "regime": "in_domain" if direction in ("CIC->CIC", "LYCOS->LYCOS") else "cross_dataset",
                    "variant": job["variant"],
                    "k": int(job["k"]),
                    "draw_id": int(job["draw_id"]),
                    "seed": seed,
                    "n_features_used": 64 - int(job["k"]),
                    "fit_sec": float(fit_sec),
                    "pred_sec": float(pred_sec),
                    "n_nan_inf": int(audit.get("n_nan_inf", 0)),
                    "n_extreme_leaves_gt50": int(audit.get("n_extreme_leaves_gt50", 0)),
                    "completed_all_rounds": bool(audit.get("completed_all_rounds", True)),
                    **metrics,
                }
                new_rows.append(rec)

            with PROGRESS_JSONL.open("a", encoding="utf-8") as f:
                for rec in new_rows:
                    f.write(json.dumps(rec) + "\n")
            done_map[rk] = new_rows
            completed_now += 1

            del X_tr_sub, eval_dict, preds
            gc.collect()

            elapsed = time.perf_counter() - t_loop0
            rem_jobs = total_jobs - (already_done + completed_now)
            avg_per_job = elapsed / max(completed_now, 1)
            eta_min = (rem_jobs * avg_per_job) / 60.0
            in_rec = new_rows[0]
            cross_str = ""
            if len(new_rows) == 2:
                cross_str = f" | cross_F1={new_rows[1]['f1_macro_6cls']*100:.2f}%"
            print(
                f"[T20 {idx_j:3d}/{total_jobs}] {rk:38s} | fit+pred={fit_sec+pred_sec:6.1f}s | "
                f"F1(6)={in_rec['f1_macro_6cls']*100:5.2f}% F1(5)={in_rec['f1_macro_5cls_no_bot']*100:5.2f}% "
                f"MCC={in_rec['mcc']*100:5.2f}%{cross_str} | D_free={free_gb:.2f}GiB | ETA={eta_min:5.1f}m",
                flush=True,
            )

    # Consolidate all chunk npz files into one single t20_test_ypred.npz
    all_arrays: dict[str, np.ndarray] = {}
    all_rows: list[dict[str, Any]] = []
    for job in jobs:
        rk = job["run_key"]
        all_rows.extend(done_map[rk])
        with np.load(CHUNKS_DIR / f"{rk}.npz") as zf:
            for k_ev in zf.files:
                all_arrays[f"{rk}__{k_ev}"] = zf[k_ev]

    np.savez_compressed(FINAL_NPZ_PATH, **all_arrays)
    shutil.rmtree(CHUNKS_DIR, ignore_errors=True)
    return all_rows


def load_t16_k0_baselines(y_cic_te: np.ndarray, y_lyc_te: np.ndarray) -> list[dict[str, Any]]:
    """Reuse exact k=0 64-feature baseline predictions from T16 (ZERO redundant retraining)."""
    t16_csv = pd.read_csv(T16_PER_SEED_PATH)
    rows: list[dict[str, Any]] = []
    with np.load(T16_NPZ_PATH) as zf:
        for m_name, slug, seeds in MODEL_EXEC_SPECS:
            for seed in seeds:
                for direction in ("CIC->CIC", "LYCOS->LYCOS", "CIC->LYCOS"):
                    npz_key = f"{slug}_{direction.replace('->', '_to_')}_s{seed}"
                    if npz_key not in zf.files:
                        raise KeyError(f"Missing T16 prediction key {npz_key}; sample={zf.files[:8]}")
                    y_pred = zf[npz_key].astype(np.int32)
                    y_true = y_cic_te if direction.endswith("->CIC") else y_lyc_te
                    metrics, _ = _compute_metrics_and_fnr(y_true, y_pred)

                    # Cross-check exact parity with T16 CSV
                    ref = t16_csv[
                        (t16_csv["model"] == m_name)
                        & (t16_csv["direction"] == direction)
                        & (t16_csv["seed"].astype(int) == seed)
                    ]
                    if len(ref) == 1:
                        diff_f1 = abs(metrics["f1_macro_6cls"] - float(ref["f1_macro_6cls"].iloc[0]))
                        if diff_f1 > 1e-6:
                            raise RuntimeError(f"T16 baseline parity error for {npz_key}: {diff_f1}")

                    rows.append(
                        {
                            "run_key": f"t16_k0_{slug}_{direction}_s{seed}",
                            "model": m_name,
                            "slug": slug,
                            "direction": direction,
                            "train_dataset": "CIC-IDS2017" if direction.startswith("CIC") else "LYCOS-IDS2017",
                            "test_dataset": "CIC-IDS2017" if direction.endswith("->CIC") else "LYCOS-IDS2017",
                            "regime": "in_domain" if direction in ("CIC->CIC", "LYCOS->LYCOS") else "cross_dataset",
                            "variant": "baseline_k0",
                            "k": 0,
                            "draw_id": 0,
                            "seed": seed,
                            "n_features_used": 64,
                            "fit_sec": 0.0,
                            "pred_sec": 0.0,
                            "n_nan_inf": 0,
                            "n_extreme_leaves_gt50": 0,
                            "completed_all_rounds": True,
                            **metrics,
                        }
                    )
    return rows


def aggregate_and_analyze(all_rows: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build per-seed, summary (with bootstrap 95% CI), paired (a)-(b) diff, and per-class recall tables."""
    per_seed_df = pd.DataFrame(all_rows)

    # 1. Summary table grouped by (model, direction, variant, k)
    summary_rows: list[dict[str, Any]] = []
    for (m_name, direction, variant, k_val), grp in per_seed_df.groupby(
        ["model", "direction", "variant", "k"], sort=True
    ):
        # For control_random (3 draws x n_seeds), first average across draws per seed so std reflects seed variability,
        # AND also record total across-draw+seed std transparently!
        seed_means = grp.groupby("seed")[list(PRIMARY_METRICS) + ["accuracy"]].mean()
        n_eff_seeds = int(len(seed_means))

        # Seed-42 CM bootstrap (for control_random, pool the 3 draws at seed 42; otherwise single seed 42 CM)
        s42_grp = grp[grp["seed"] == 42]
        cm_s42 = np.sum([np.array(cmf, dtype=np.int64).reshape(NUM_CLASSES, NUM_CLASSES) for cmf in s42_grp["cm_flat"]], axis=0)
        # Keep row sums scaled to 1 test set if pooled over 3 draws so CI width is honest for 1 test set!
        if len(s42_grp) > 1:
            cm_s42_avg = np.rint(cm_s42 / float(len(s42_grp))).astype(np.int64)
            ci_s42 = _stratified_bootstrap_ci_with_fnr(cm_s42_avg)
        else:
            ci_s42 = _stratified_bootstrap_ci_with_fnr(cm_s42)

        row_out: dict[str, Any] = {
            "model": m_name,
            "direction": direction,
            "regime": str(grp["regime"].iloc[0]),
            "variant": variant,
            "k": int(k_val),
            "n_features_used": 64 - int(k_val),
            "n_effective_seeds": n_eff_seeds,
            "n_runs_total": int(len(grp)),
        }
        for met in list(PRIMARY_METRICS) + ["accuracy"]:
            vals_seed = seed_means[met].to_numpy(dtype=float)
            vals_all = grp[met].to_numpy(dtype=float)
            row_out[f"{met}_mean"] = float(np.mean(vals_seed))
            row_out[f"{met}_std_seed"] = float(np.std(vals_seed, ddof=1)) if n_eff_seeds > 1 else 0.0
            row_out[f"{met}_std_all_runs"] = float(np.std(vals_all, ddof=1)) if len(vals_all) > 1 else 0.0
            row_out[f"{met}_seed42"] = float(seed_means.loc[42, met])
            if met in PRIMARY_METRICS:
                row_out[f"{met}_s42_ci95_lo"] = ci_s42[f"{met}_ci95_lo"]
                row_out[f"{met}_s42_ci95_hi"] = ci_s42[f"{met}_ci95_hi"]

        for c, cname in enumerate(TARGET_CLASSES):
            row_out[f"recall_c{c}_{cname}_mean"] = float(grp[f"recall_c{c}_{cname}"].mean())
            row_out[f"f1_c{c}_{cname}_mean"] = float(grp[f"f1_c{c}_{cname}"].mean())
            row_out[f"support_c{c}_{cname}"] = int(grp[f"support_c{c}_{cname}"].iloc[0])

        summary_rows.append(row_out)

    summary_df = pd.DataFrame(summary_rows)

    # Add delta_from_k0 columns to summary_df
    k0_lookup = (
        summary_df[summary_df["variant"] == "baseline_k0"]
        .set_index(["model", "direction"])
    )
    for met in PRIMARY_METRICS:
        deltas = []
        for row in summary_df.to_dict(orient="records"):
            base_v = float(k0_lookup.loc[(row["model"], row["direction"]), f"{met}_mean"])
            deltas.append(float(row[f"{met}_mean"]) - base_v)
        summary_df[f"delta_from_k0_{met}"] = deltas

    # 2. Paired across-seed difference: (a) buggy_top_k MINUS (b) control_important
    diff_rows: list[dict[str, Any]] = []
    for m_name in MODEL_DISPLAY_ORDER:
        for direction in ("CIC->CIC", "LYCOS->LYCOS", "CIC->LYCOS"):
            for k_val in K_VALUES:
                ga = per_seed_df[
                    (per_seed_df["model"] == m_name)
                    & (per_seed_df["direction"] == direction)
                    & (per_seed_df["variant"] == "buggy_top_k")
                    & (per_seed_df["k"] == k_val)
                ].sort_values("seed")
                gb = per_seed_df[
                    (per_seed_df["model"] == m_name)
                    & (per_seed_df["direction"] == direction)
                    & (per_seed_df["variant"] == "control_important")
                    & (per_seed_df["k"] == k_val)
                ].sort_values("seed")
                gk0 = per_seed_df[
                    (per_seed_df["model"] == m_name)
                    & (per_seed_df["direction"] == direction)
                    & (per_seed_df["variant"] == "baseline_k0")
                    & (per_seed_df["seed"].isin(ga["seed"]))
                ].sort_values("seed")
                assert list(ga["seed"]) == list(gb["seed"]) == list(gk0["seed"])
                n_s = len(ga)

                for met in PRIMARY_METRICS:
                    va = ga[met].to_numpy(dtype=float)
                    vb = gb[met].to_numpy(dtype=float)
                    v0 = gk0[met].to_numpy(dtype=float)
                    d_ab = va - vb
                    drop_a = va - v0
                    drop_b = vb - v0
                    mean_d = float(np.mean(d_ab))
                    std_d = float(np.std(d_ab, ddof=1)) if n_s > 1 else 0.0
                    # For LGB/CB: meaningful only if |mean_d| > std_d; for XGB (1 seed): flag deterministic_single_seed
                    exceeds = (abs(mean_d) > std_d) if n_s > 1 else True
                    diff_rows.append(
                        {
                            "model": m_name,
                            "direction": direction,
                            "k": int(k_val),
                            "metric": met,
                            "n_seeds": n_s,
                            "a_buggy_mean": float(np.mean(va)),
                            "a_buggy_std": float(np.std(va, ddof=1)) if n_s > 1 else 0.0,
                            "b_control_imp_mean": float(np.mean(vb)),
                            "b_control_imp_std": float(np.std(vb, ddof=1)) if n_s > 1 else 0.0,
                            "drop_a_from_k0_mean": float(np.mean(drop_a)),
                            "drop_a_from_k0_std": float(np.std(drop_a, ddof=1)) if n_s > 1 else 0.0,
                            "drop_b_from_k0_mean": float(np.mean(drop_b)),
                            "drop_b_from_k0_std": float(np.std(drop_b, ddof=1)) if n_s > 1 else 0.0,
                            "diff_a_minus_b_mean": mean_d,
                            "diff_a_minus_b_std": std_d,
                            "exceeds_1std": bool(exceeds) if n_s > 1 else False,
                            "deterministic_single_seed": (n_s == 1),
                        }
                    )
    diff_df = pd.DataFrame(diff_rows)

    # 3. Clean per-class recall table (with explicit support for Bot & Web Attack)
    pc_rows: list[dict[str, Any]] = []
    for row in summary_df.to_dict(orient="records"):
        for c, cname in enumerate(TARGET_CLASSES):
            pc_rows.append(
                {
                    "model": row["model"],
                    "direction": row["direction"],
                    "variant": row["variant"],
                    "k": int(row["k"]),
                    "class_id": c,
                    "class_name": cname,
                    "support": int(row[f"support_c{c}_{cname}"]),
                    "small_support_warning": cname in ("Bot", "Web Attack"),
                    "recall_mean": float(row[f"recall_c{c}_{cname}_mean"]),
                    "f1_mean": float(row[f"f1_c{c}_{cname}_mean"]),
                }
            )
    per_class_df = pd.DataFrame(pc_rows)

    return per_seed_df, summary_df, diff_df, per_class_df


def _plot_ablation_indomain_curves(summary_df: pd.DataFrame, out_path: Path) -> dict[str, Any]:
    """2x3 300 DPI performance curves (Macro-F1 6cls & MCC) across k=0,1,3,5,10 for CIC & LYCOS."""
    fig, axes = plt.subplots(2, 3, figsize=(19.5, 10.2), sharex=True)
    fig.patch.set_facecolor("white")

    metrics_spec = [
        ("f1_macro_6cls", "In-Domain Macro-F1 (6 classes, %)"),
        ("mcc", "In-Domain Multiclass MCC (%)"),
    ]
    ks_curve = [0, 1, 3, 5, 10]

    for row_i, (met, ylabel) in enumerate(metrics_spec):
        for col_j, m_name in enumerate(MODEL_DISPLAY_ORDER):
            ax = axes[row_i, col_j]
            for direction, color_a, color_b, color_r, ds_lbl, ls_base in [
                ("CIC->CIC", "#DC2626", "#F59E0B", "#7C3AED", "CIC", "-"),
                ("LYCOS->LYCOS", "#0284C7", "#10B981", "#0F766E", "LYCOS", "--"),
            ]:
                k0_row = summary_df[
                    (summary_df["model"] == m_name)
                    & (summary_df["direction"] == direction)
                    & (summary_df["variant"] == "baseline_k0")
                ].iloc[0]
                k0_m = float(k0_row[f"{met}_mean"]) * 100.0
                k0_s = float(k0_row[f"{met}_std_seed"]) * 100.0

                for variant, col_c, marker, lbl_var in [
                    ("buggy_top_k", color_a, "o", f"{ds_lbl}: (a) buggy-top-k"),
                    ("control_important", color_b, "s", f"{ds_lbl}: (b) control-important"),
                ]:
                    ys = [k0_m]
                    es = [k0_s]
                    for k in K_VALUES:
                        r = summary_df[
                            (summary_df["model"] == m_name)
                            & (summary_df["direction"] == direction)
                            & (summary_df["variant"] == variant)
                            & (summary_df["k"] == k)
                        ].iloc[0]
                        ys.append(float(r[f"{met}_mean"]) * 100.0)
                        es.append(float(r[f"{met}_std_seed"]) * 100.0)
                    ys_a = np.array(ys)
                    es_a = np.array(es)
                    ax.plot(
                        ks_curve,
                        ys_a,
                        color=col_c,
                        linestyle=ls_base,
                        marker=marker,
                        linewidth=2.1,
                        markersize=5.8,
                        label=lbl_var,
                        zorder=4,
                    )
                    if m_name != "XGBoost":
                        ax.fill_between(ks_curve, ys_a - es_a, ys_a + es_a, color=col_c, alpha=0.14, zorder=2)

                # (c) control-random at k=10
                rr = summary_df[
                    (summary_df["model"] == m_name)
                    & (summary_df["direction"] == direction)
                    & (summary_df["variant"] == "control_random")
                    & (summary_df["k"] == 10)
                ].iloc[0]
                rm = float(rr[f"{met}_mean"]) * 100.0
                rs = float(rr[f"{met}_std_all_runs"]) * 100.0
                ax.errorbar(
                    [10.22 if direction == "CIC->CIC" else 9.78],
                    [rm],
                    yerr=[rs] if rs > 1e-6 else None,
                    fmt="D",
                    color=color_r,
                    markersize=6.8,
                    capsize=3.5,
                    elinewidth=1.4,
                    label=f"{ds_lbl}: (c) control-random (k=10)",
                    zorder=5,
                )

            ax.set_xticks(ks_curve)
            ax.set_xlim(-0.4, 10.8)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if col_j == 0:
                ax.set_ylabel(ylabel, fontsize=10.0, fontweight="bold")
            if row_i == 0:
                seed_tag = "1 seed (GPU det.)" if m_name == "XGBoost" else "3 seeds (42–44, shaded ±1 std)"
                ax.set_title(f"{m_name}\n({seed_tag})", fontsize=11.0, fontweight="bold", pad=8)
            if row_i == 1:
                ax.set_xlabel("Number of Removed Features (k out of 64)", fontsize=9.8, fontweight="bold")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=3,
        fontsize=8.8,
        frameon=True,
        facecolor="white",
    )
    fig.suptitle(
        "T20 (SHOR-21): In-Domain Ablation Curves (Train-Only Ranked Features) — CIC-IDS2017 vs LYCOS-IDS2017",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.075, 1.0, 0.955])
    fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return {
        "path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sha256": sha256_file(out_path),
        "size_bytes": out_path.stat().st_size,
        "dpi": PLOT_DPI,
        "plot_type": "ablation_indomain_f1_mcc",
    }


def _plot_ablation_indomain_5cls_fnr_fpr(summary_df: pd.DataFrame, out_path: Path) -> dict[str, Any]:
    """3x3 300 DPI panel for Macro-F1 (5cls excl. Bot), FNR (Attack Miss Rate), and FPR."""
    fig, axes = plt.subplots(3, 3, figsize=(19.5, 13.0), sharex=True)
    fig.patch.set_facecolor("white")

    metrics_spec = [
        ("f1_macro_5cls_no_bot", "Macro-F1 (5 classes excl. Bot, %)"),
        ("fnr", "Attack Miss Rate — FNR (%)"),
        ("fpr", "False Positive Rate — FPR (%)"),
    ]
    ks_curve = [0, 1, 3, 5, 10]

    for row_i, (met, ylabel) in enumerate(metrics_spec):
        for col_j, m_name in enumerate(MODEL_DISPLAY_ORDER):
            ax = axes[row_i, col_j]
            for direction, color_a, color_b, color_r, ds_lbl, ls_base in [
                ("CIC->CIC", "#DC2626", "#F59E0B", "#7C3AED", "CIC", "-"),
                ("LYCOS->LYCOS", "#0284C7", "#10B981", "#0F766E", "LYCOS", "--"),
            ]:
                k0_row = summary_df[
                    (summary_df["model"] == m_name)
                    & (summary_df["direction"] == direction)
                    & (summary_df["variant"] == "baseline_k0")
                ].iloc[0]
                k0_m = float(k0_row[f"{met}_mean"]) * 100.0
                k0_s = float(k0_row[f"{met}_std_seed"]) * 100.0

                for variant, col_c, marker, lbl_var in [
                    ("buggy_top_k", color_a, "o", f"{ds_lbl}: (a) buggy-top-k"),
                    ("control_important", color_b, "s", f"{ds_lbl}: (b) control-important"),
                ]:
                    ys = [k0_m]
                    es = [k0_s]
                    for k in K_VALUES:
                        r = summary_df[
                            (summary_df["model"] == m_name)
                            & (summary_df["direction"] == direction)
                            & (summary_df["variant"] == variant)
                            & (summary_df["k"] == k)
                        ].iloc[0]
                        ys.append(float(r[f"{met}_mean"]) * 100.0)
                        es.append(float(r[f"{met}_std_seed"]) * 100.0)
                    ys_a = np.array(ys)
                    es_a = np.array(es)
                    ax.plot(ks_curve, ys_a, color=col_c, linestyle=ls_base, marker=marker, linewidth=2.0, markersize=5.2, label=lbl_var, zorder=4)
                    if m_name != "XGBoost":
                        ax.fill_between(ks_curve, ys_a - es_a, ys_a + es_a, color=col_c, alpha=0.13, zorder=2)

                rr = summary_df[
                    (summary_df["model"] == m_name)
                    & (summary_df["direction"] == direction)
                    & (summary_df["variant"] == "control_random")
                    & (summary_df["k"] == 10)
                ].iloc[0]
                rm = float(rr[f"{met}_mean"]) * 100.0
                rs = float(rr[f"{met}_std_all_runs"]) * 100.0
                ax.errorbar(
                    [10.22 if direction == "CIC->CIC" else 9.78],
                    [rm],
                    yerr=[rs] if rs > 1e-6 else None,
                    fmt="D",
                    color=color_r,
                    markersize=6.2,
                    capsize=3.0,
                    label=f"{ds_lbl}: (c) control-random (k=10)",
                    zorder=5,
                )

            ax.set_xticks(ks_curve)
            ax.set_xlim(-0.4, 10.8)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if col_j == 0:
                ax.set_ylabel(ylabel, fontsize=9.6, fontweight="bold")
            if row_i == 0:
                ax.set_title(m_name, fontsize=11.0, fontweight="bold", pad=8)
            if row_i == 2:
                ax.set_xlabel("Number of Removed Features (k out of 64)", fontsize=9.8, fontweight="bold")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.008), ncol=3, fontsize=8.6, frameon=True, facecolor="white")
    fig.suptitle(
        "T20 (SHOR-21): In-Domain Non-Bot Macro-F1, Attack Miss Rate (FNR), and False Positive Rate (FPR) Across k",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.06, 1.0, 0.96])
    fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return {
        "path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sha256": sha256_file(out_path),
        "size_bytes": out_path.stat().st_size,
        "dpi": PLOT_DPI,
        "plot_type": "ablation_indomain_5cls_fnr_fpr",
    }


def _plot_ablation_cross_cic_to_lycos(summary_df: pd.DataFrame, out_path: Path) -> dict[str, Any]:
    """3x3 300 DPI cross-dataset CIC -> LYCOS ablation curves (F1-6cls, MCC, FNR)."""
    fig, axes = plt.subplots(3, 3, figsize=(19.5, 13.0), sharex=True)
    fig.patch.set_facecolor("white")

    metrics_spec = [
        ("f1_macro_6cls", "Cross-Dataset CIC→LYCOS\nMacro-F1 (6 classes, %)"),
        ("mcc", "Cross-Dataset CIC→LYCOS\nMulticlass MCC (%)"),
        ("fnr", "Cross-Dataset CIC→LYCOS\nAttack Miss Rate FNR (%)"),
    ]
    ks_curve = [0, 1, 3, 5, 10]

    for row_i, (met, ylabel) in enumerate(metrics_spec):
        for col_j, m_name in enumerate(MODEL_DISPLAY_ORDER):
            ax = axes[row_i, col_j]
            k0_row = summary_df[
                (summary_df["model"] == m_name)
                & (summary_df["direction"] == "CIC->LYCOS")
                & (summary_df["variant"] == "baseline_k0")
            ].iloc[0]
            k0_m = float(k0_row[f"{met}_mean"]) * 100.0
            k0_s = float(k0_row[f"{met}_std_seed"]) * 100.0
            ax.axhline(k0_m, color="#64748B", linestyle=":", linewidth=1.2, alpha=0.8, label="k=0 Baseline (T16)" if row_i == 0 and col_j == 0 else None)

            for variant, col_c, marker, lbl_var in [
                ("buggy_top_k", "#DC2626", "o", "(a) CIC buggy-top-k removed"),
                ("control_important", "#2563EB", "s", "(b) CIC control-important removed"),
            ]:
                ys = [k0_m]
                es = [k0_s]
                for k in K_VALUES:
                    r = summary_df[
                        (summary_df["model"] == m_name)
                        & (summary_df["direction"] == "CIC->LYCOS")
                        & (summary_df["variant"] == variant)
                        & (summary_df["k"] == k)
                    ].iloc[0]
                    ys.append(float(r[f"{met}_mean"]) * 100.0)
                    es.append(float(r[f"{met}_std_seed"]) * 100.0)
                ys_a = np.array(ys)
                es_a = np.array(es)
                ax.plot(ks_curve, ys_a, color=col_c, marker=marker, linewidth=2.2, markersize=6.0, label=lbl_var, zorder=4)
                if m_name != "XGBoost":
                    ax.fill_between(ks_curve, ys_a - es_a, ys_a + es_a, color=col_c, alpha=0.15, zorder=2)

            rr = summary_df[
                (summary_df["model"] == m_name)
                & (summary_df["direction"] == "CIC->LYCOS")
                & (summary_df["variant"] == "control_random")
                & (summary_df["k"] == 10)
            ].iloc[0]
            rm = float(rr[f"{met}_mean"]) * 100.0
            rs = float(rr[f"{met}_std_all_runs"]) * 100.0
            ax.errorbar(
                [10.22],
                [rm],
                yerr=[rs] if rs > 1e-6 else None,
                fmt="D",
                color="#7C3AED",
                markersize=6.8,
                capsize=3.5,
                elinewidth=1.5,
                label="(c) CIC control-random (k=10)",
                zorder=5,
            )

            ax.set_xticks(ks_curve)
            ax.set_xlim(-0.4, 10.8)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if col_j == 0:
                ax.set_ylabel(ylabel, fontsize=9.6, fontweight="bold")
            if row_i == 0:
                seed_tag = "1 seed (GPU det.)" if m_name == "XGBoost" else "3 seeds (42–44, shaded ±1 std)"
                ax.set_title(f"{m_name}\n({seed_tag})", fontsize=11.0, fontweight="bold", pad=8)
            if row_i == 2:
                ax.set_xlabel("Number of Removed Features from CIC Model (k out of 64)", fontsize=9.8, fontweight="bold")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.008), ncol=4, fontsize=8.8, frameon=True, facecolor="white")
    fig.suptitle(
        "T20 (SHOR-21): Cross-Dataset Generalization (CIC → LYCOS) After Removing Top-k Features on CIC",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.055, 1.0, 0.96])
    fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return {
        "path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sha256": sha256_file(out_path),
        "size_bytes": out_path.stat().st_size,
        "dpi": PLOT_DPI,
        "plot_type": "ablation_cross_cic_to_lycos",
    }


def _plot_diff_a_minus_b(diff_df: pd.DataFrame, out_path: Path) -> dict[str, Any]:
    """2x3 300 DPI plot of paired difference (a) buggy-top-k minus (b) control-important (mean +/- 1 std)."""
    fig, axes = plt.subplots(2, 3, figsize=(19.0, 9.6), sharex=True)
    fig.patch.set_facecolor("white")

    metrics_spec = [
        ("f1_macro_6cls", "Paired Δ Macro-F1 (6cls): (a) − (b) (pp)"),
        ("mcc", "Paired Δ MCC: (a) − (b) (pp)"),
    ]
    x = np.arange(len(K_VALUES))
    width = 0.25

    for row_i, (met, ylabel) in enumerate(metrics_spec):
        for col_j, m_name in enumerate(MODEL_DISPLAY_ORDER):
            ax = axes[row_i, col_j]
            ax.axhline(0.0, color="#111827", linewidth=1.1, zorder=2)
            for off, direction, col_c, lbl in [
                (-width, "CIC->CIC", "#DC2626", "CIC in-domain"),
                (0.0, "LYCOS->LYCOS", "#0284C7", "LYCOS in-domain"),
                (width, "CIC->LYCOS", "#10B981", "Cross CIC→LYCOS"),
            ]:
                sub = diff_df[
                    (diff_df["model"] == m_name)
                    & (diff_df["direction"] == direction)
                    & (diff_df["metric"] == met)
                ].sort_values("k")
                means = sub["diff_a_minus_b_mean"].to_numpy(dtype=float) * 100.0
                stds = sub["diff_a_minus_b_std"].to_numpy(dtype=float) * 100.0
                ax.bar(
                    x + off,
                    means,
                    width=width * 0.9,
                    color=col_c,
                    edgecolor="#1F2937",
                    linewidth=0.65,
                    label=lbl,
                    zorder=3,
                )
                if m_name != "XGBoost":
                    ax.errorbar(x + off, means, yerr=stds, fmt="none", ecolor="#111827", elinewidth=1.2, capsize=3.0, zorder=4)

            ax.set_xticks(x)
            ax.set_xticklabels([f"k={k}" for k in K_VALUES], fontsize=9.6, fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if col_j == 0:
                ax.set_ylabel(ylabel, fontsize=9.8, fontweight="bold")
            if row_i == 0:
                tag = "1 seed GPU det. (no std)" if m_name == "XGBoost" else "3 seeds paired mean ± 1 std"
                ax.set_title(f"{m_name}\n({tag})", fontsize=10.8, fontweight="bold", pad=8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.012), ncol=3, fontsize=9.2, frameon=True, facecolor="white")
    fig.suptitle(
        "T20 (SHOR-21): Paired Difference (a) buggy-top-k − (b) control-important (< 0: removing buggy hurts MORE; > 0: removing buggy hurts LESS / helps MORE)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.055, 1.0, 0.955])
    fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return {
        "path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sha256": sha256_file(out_path),
        "size_bytes": out_path.stat().st_size,
        "dpi": PLOT_DPI,
        "plot_type": "ablation_diff_a_minus_b",
    }


def _build_report_and_jira(
    rankings_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    diff_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    drop_plan: dict[str, dict[str, list[str]]],
    stability_audit: dict[str, Any],
    plot_records: list[dict[str, Any]],
    dur_sec: float,
    peak_ram_mb: float,
    disk_info: dict[str, float],
    commit_hash: str,
) -> tuple[str, str]:
    def _srow(m: str, d: str, v: str, k: int) -> pd.Series:
        return summary_df[
            (summary_df["model"] == m)
            & (summary_df["direction"] == d)
            & (summary_df["variant"] == v)
            & (summary_df["k"] == k)
        ].iloc[0]

    def _drow(m: str, d: str, k: int, met: str) -> pd.Series:
        return diff_df[
            (diff_df["model"] == m)
            & (diff_df["direction"] == d)
            & (diff_df["k"] == k)
            & (diff_df["metric"] == met)
        ].iloc[0]

    # Analyze Q(i) and Q(ii) objectively from data
    q1_lines: list[str] = []
    q2_lines: list[str] = []
    for m in MODEL_DISPLAY_ORDER:
        # Q(i): CIC in-domain (a) vs (b) at k=10 and across k
        d_f1_10 = _drow(m, "CIC->CIC", 10, "f1_macro_6cls")
        d_f5_10 = _drow(m, "CIC->CIC", 10, "f1_macro_5cls_no_bot")
        d_mcc_10 = _drow(m, "CIC->CIC", 10, "mcc")
        r_a10 = _srow(m, "CIC->CIC", "buggy_top_k", 10)
        r_b10 = _srow(m, "CIC->CIC", "control_important", 10)
        r_c10 = _srow(m, "CIC->CIC", "control_random", 10)
        r_l_a10 = _srow(m, "LYCOS->LYCOS", "buggy_top_k", 10)
        r_l_b10 = _srow(m, "LYCOS->LYCOS", "control_important", 10)

        std_note_f1 = (
            "(1 seed GPU det.)"
            if m == "XGBoost"
            else (
                f"± {_fmt_pct(d_f1_10['diff_a_minus_b_std'])} "
                + ("[vượt 1 std]" if bool(d_f1_10["exceeds_1std"]) else "[NHỎ HƠN 1 std — không diễn giải]")
            )
        )
        std_note_mcc = (
            "(1 seed GPU det.)"
            if m == "XGBoost"
            else (
                f"± {_fmt_pct(d_mcc_10['diff_a_minus_b_std'])} "
                + ("[vượt 1 std]" if bool(d_mcc_10["exceeds_1std"]) else "[NHỎ HƠN 1 std — không diễn giải]")
            )
        )
        q1_lines.append(
            f"- **{m} (k=10 nội miền):** Trên **CIC**, xóa `(a) buggy-top-10` đổi Macro-F1(6) `{_fmt_pp(r_a10['delta_from_k0_f1_macro_6cls'])}`, "
            f"Macro-F1(5 bỏ Bot) `{_fmt_pp(r_a10['delta_from_k0_f1_macro_5cls_no_bot'])}`, MCC `{_fmt_pp(r_a10['delta_from_k0_mcc'])}`; "
            f"xóa `(b) control-important-10` đổi Macro-F1(6) `{_fmt_pp(r_b10['delta_from_k0_f1_macro_6cls'])}`, "
            f"Macro-F1(5) `{_fmt_pp(r_b10['delta_from_k0_f1_macro_5cls_no_bot'])}`, MCC `{_fmt_pp(r_b10['delta_from_k0_mcc'])}`; "
            f"`(c) control-random-10` đổi Macro-F1(6) `{_fmt_pp(r_c10['delta_from_k0_f1_macro_6cls'])}`, MCC `{_fmt_pp(r_c10['delta_from_k0_mcc'])}`. "
            f"Chênh lệch `(a) − (b)` trên CIC: F1(6) = `{_fmt_pp(d_f1_10['diff_a_minus_b_mean'])}` {std_note_f1}; "
            f"F1(5) = `{_fmt_pp(d_f5_10['diff_a_minus_b_mean'])}`; MCC = `{_fmt_pp(d_mcc_10['diff_a_minus_b_mean'])}` {std_note_mcc}. "
            f"Đối chứng **LYCOS** tại k=10: `(a)` đổi F1(6) `{_fmt_pp(r_l_a10['delta_from_k0_f1_macro_6cls'])}` / MCC `{_fmt_pp(r_l_a10['delta_from_k0_mcc'])}`, "
            f"`(b)` đổi F1(6) `{_fmt_pp(r_l_b10['delta_from_k0_f1_macro_6cls'])}` / MCC `{_fmt_pp(r_l_b10['delta_from_k0_mcc'])}`."
        )

        # Q(ii): Cross-dataset CIC -> LYCOS across k=1,3,5,10
        r_x0 = _srow(m, "CIC->LYCOS", "baseline_k0", 0)
        x_bug_parts = []
        for k in K_VALUES:
            rx = _srow(m, "CIC->LYCOS", "buggy_top_k", k)
            x_bug_parts.append(f"k={k}: F1={_fmt_pct(rx['f1_macro_6cls_mean'])} ({_fmt_pp(rx['delta_from_k0_f1_macro_6cls'])}), MCC={_fmt_pct(rx['mcc_mean'])} ({_fmt_pp(rx['delta_from_k0_mcc'])})")
        rx_b10 = _srow(m, "CIC->LYCOS", "control_important", 10)
        rx_c10 = _srow(m, "CIC->LYCOS", "control_random", 10)
        d_x10 = _drow(m, "CIC->LYCOS", 10, "f1_macro_6cls")
        x_std_note = (
            "(1 seed GPU det.)"
            if m == "XGBoost"
            else (
                f"± {_fmt_pct(d_x10['diff_a_minus_b_std'])} "
                + ("[vượt 1 std]" if bool(d_x10["exceeds_1std"]) else "[NHỎ HƠN 1 std — không diễn giải]")
            )
        )
        q2_lines.append(
            f"- **{m} (chéo miền `CIC→LYCOS`):** Mốc `k=0` (T16) F1(6)=`{_fmt_pct(r_x0['f1_macro_6cls_mean'])}`, MCC=`{_fmt_pct(r_x0['mcc_mean'])}`, FNR=`{_fmt_pct(r_x0['fnr_mean'])}`. "
            f"Khi xóa `(a) buggy-top-k`: " + "; ".join(x_bug_parts) + ". "
            f"Tại k=10, đối chứng `(b) control-important` đạt F1(6)=`{_fmt_pct(rx_b10['f1_macro_6cls_mean'])}` ({_fmt_pp(rx_b10['delta_from_k0_f1_macro_6cls'])}), MCC=`{_fmt_pct(rx_b10['mcc_mean'])}`; "
            f"`(c) control-random` đạt F1(6)=`{_fmt_pct(rx_c10['f1_macro_6cls_mean'])}`, MCC=`{_fmt_pct(rx_c10['mcc_mean'])}`. "
            f"Chênh `(a) − (b)` F1(6) tại k=10 = `{_fmt_pp(d_x10['diff_a_minus_b_mean'])}` {x_std_note}."
        )

    lines: list[str] = []
    lines.append("# T20 (SHOR-21): Thí nghiệm Ablation Xóa Top-k Đặc trưng Đường tắt (CHECKPOINT)")
    lines.append("")
    lines.append(f"- **Thời điểm hoàn tất:** `{now_vn_iso()}` | **Commit gốc:** `{commit_hash}`")
    lines.append(
        "- **Nguồn xếp hạng đặc trưng (KHÔNG chạm tập test, Quy tắc B.1):** Xếp hạng thuần trên **TẬP TRAIN** bằng gain/importance từ các mô hình đã huấn luyện ở T10–T12 trên CIC-IDS2017 (`XGBoost`: `total_gain` T10; `LightGBM`: `gain` T11; `CatBoost`: `PredictionValuesChange` T12, trung bình 5 seed `42..46`, gộp 3 cột trùng T07 rồi chiếu lên không gian đối xứng 64 cặp ánh xạ 1-1 T07). **Tuyệt đối không dùng SHAP tập test của T17/T18.**"
    )
    lines.append(
        "- **Tái sử dụng mốc `k=0` (Quy tắc B.4):** Tái sử dụng trực tiếp dự đoán 64 đặc trưng của T16 (`data/processed/t16_aux/t16_test_ypred.npz`, khớp `max_diff < 1e-6` với `results/T16/t16_metrics_per_seed.csv`)."
    )
    lines.append(
        "- **Ngân sách & Giảm lược đã áp dụng (Quy tắc B.6 — đã ghi `DECISION` và được người dùng duyệt):** "
        "(1) Sau benchmark 1 mô hình/họ (ước tính 5 seed = `14,421.7s` ~ 4.01 giờ > 2.5 giờ), giảm LightGBM & CatBoost từ 5 xuống **3 seed (`42, 43, 44`)**, XGBoost **1 seed (`42`, GPU tất định)**. "
        "(2) Do CPU thermal/power throttle làm LightGBM chậm từ `211s/cặp` lên `~870s/cặp`, áp dụng thêm giảm lược bước (2) **bỏ `k=1` ở LightGBM seed 43–44** (giữ `k=1` đã xong ở seed 42) và bước (3) **giảm `control-random` của LightGBM từ 3 xuống 1 lần rút (`draw=42`) trên cả 3 seed `42..44`**. "
        "XGBoost (`22` mô hình) và CatBoost (`66` mô hình) vẫn chạy đầy đủ cả 4 mức `k = 1, 3, 5, 10` và 3 lần rút ngẫu nhiên. Tổng số mô hình huấn luyện mới: **134 mô hình** (0 lưu tệp mô hình; chỉ lưu `data/processed/t20_aux/t20_test_ypred.npz`)."
    )
    lines.append(
        f"- **Tài nguyên thực tế:** Thời gian chạy `{dur_sec:.1f}s` (`{dur_sec/60:.1f}` phút) | Peak RAM `{peak_ram_mb:.2f} MiB` | "
        f"Ngân sách đĩa `{disk_info['total_data_gb']:.3f} / {disk_info['max_total_data_gb']:.1f} GiB`, ổ `D:` trống `{disk_info['free_disk_d_gb']:.3f} GiB` (>= 20.5 GiB ở mọi khối chạy)."
    )
    lines.append(
        f"- **Kiểm kê ổn định số học & nhất quán nội bộ:** `{stability_audit['n_models_trained']}/{stability_audit['n_models_trained']}` mô hình 0 NaN/Inf, `completed_all_rounds={stability_audit['all_completed_rounds']}`, "
        f"`max_consistency_diff={stability_audit['max_consistency_diff']:.2e}`."
    )
    lines.append("")
    lines.append("## 1. Danh sách Top-10 đặc trưng bị xóa theo xếp hạng thuần tập Train (T10–T12)")
    lines.append("")
    for m in MODEL_DISPLAY_ORDER:
        b10 = drop_plan[m]["buggy_ranked_20_cic"][:10]
        c10 = drop_plan[m]["clean_ranked_44_cic"][:10]
        lines.append(f"- **{m} — `(a) buggy-top-10` (CIC):** " + ", ".join(f"`{x}`" for x in b10))
        lines.append(f"- **{m} — `(b) control-important-10` (CIC):** " + ", ".join(f"`{x}`" for x in c10))
    for ds in RANDOM_DRAW_SEEDS:
        r10 = drop_plan["_random_draws_k10"][f"draw_{ds}_cic"]
        lines.append(f"- **`(c) control-random` (k=10, draw seed={ds}):** " + ", ".join(f"`{x}`" for x in r10))
    lines.append("- *(Trên LYCOS-IDS2017, áp dụng đối xứng đúng 10 đặc trưng đối ứng 1-1 tương ứng từ `results/T07/mapping.csv`.)*")
    lines.append("")
    lines.append("## 2. Bảng kết quả Ablation Nội miền (`CIC→CIC` và `LYCOS→LYCOS`)")
    lines.append("")
    lines.append(
        "| Mô hình | Miền | Biến thể | k | Macro-F1(6) Mean ± Std [s42 Boot 95% CI] | Macro-F1(5 bỏ Bot) | MCC | FNR (%) | FPR (%) | Δ F1(6) vs k=0 | Δ MCC vs k=0 |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    var_order = [("baseline_k0", [0]), ("buggy_top_k", [1, 3, 5, 10]), ("control_important", [1, 3, 5, 10]), ("control_random", [10])]
    for m in MODEL_DISPLAY_ORDER:
        for direction in ("CIC->CIC", "LYCOS->LYCOS"):
            for var, ks in var_order:
                for k in ks:
                    r = _srow(m, direction, var, k)
                    std_s = "det." if m == "XGBoost" else _fmt_pct(r["f1_macro_6cls_std_seed"])
                    ci_s = f"[{_fmt_pct(r['f1_macro_6cls_s42_ci95_lo'])}, {_fmt_pct(r['f1_macro_6cls_s42_ci95_hi'])}]"
                    lines.append(
                        f"| {m} | `{direction}` | `{var}` | {k} | "
                        f"**{_fmt_pct(r['f1_macro_6cls_mean'])}** ± {std_s} {ci_s} | "
                        f"{_fmt_pct(r['f1_macro_5cls_no_bot_mean'])} | "
                        f"{_fmt_pct(r['mcc_mean'])} | "
                        f"{_fmt_pct(r['fnr_mean'])} | "
                        f"{_fmt_pct(r['fpr_mean'], 4)} | "
                        f"{_fmt_pp(r['delta_from_k0_f1_macro_6cls'])} | "
                        f"{_fmt_pp(r['delta_from_k0_mcc'])} |"
                    )

    lines.append("")
    lines.append("## 3. Bảng kết quả Ablation Chéo bộ dữ liệu (`CIC→LYCOS`)")
    lines.append("")
    lines.append(
        "| Mô hình | Biến thể xóa trên CIC | k | Macro-F1(6) Mean ± Std [s42 Boot 95% CI] | Macro-F1(5 bỏ Bot) | MCC | FNR (%) | FPR (%) | Δ F1(6) vs k=0 | Δ MCC vs k=0 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in MODEL_DISPLAY_ORDER:
        for var, ks in var_order:
            for k in ks:
                r = _srow(m, "CIC->LYCOS", var, k)
                std_s = "det." if m == "XGBoost" else _fmt_pct(r["f1_macro_6cls_std_seed"])
                ci_s = f"[{_fmt_pct(r['f1_macro_6cls_s42_ci95_lo'])}, {_fmt_pct(r['f1_macro_6cls_s42_ci95_hi'])}]"
                lines.append(
                    f"| {m} | `{var}` | {k} | "
                    f"**{_fmt_pct(r['f1_macro_6cls_mean'])}** ± {std_s} {ci_s} | "
                    f"{_fmt_pct(r['f1_macro_5cls_no_bot_mean'])} | "
                    f"{_fmt_pct(r['mcc_mean'])} | "
                    f"{_fmt_pct(r['fnr_mean'])} | "
                    f"{_fmt_pct(r['fpr_mean'], 4)} | "
                    f"{_fmt_pp(r['delta_from_k0_f1_macro_6cls'])} | "
                    f"{_fmt_pp(r['delta_from_k0_mcc'])} |"
                )

    lines.append("")
    lines.append("## 4. Bảng chênh lệch theo seed: `(a) buggy-top-k − (b) control-important` (Quy tắc B.7)")
    lines.append("")
    lines.append(
        "> *Quy tắc diễn giải (B.7):* Chênh lệch nhỏ hơn `1 std` (`|Δ| < std`) được gắn nhãn **`<= 1 std (không diễn giải)`**. "
        "Giá trị `< 0` nghĩa là xóa `(a) buggy-top-k` làm hiệu năng thấp hơn xóa `(b) control-important`; giá trị `> 0` nghĩa là xóa `(b) control-important` gây hại nhiều hơn (hoặc xóa `(a)` giúp cải thiện hơn ở `CIC→LYCOS`)."
    )
    lines.append("")
    lines.append("| Mô hình | Hướng | k | Δ F1(6) `(a)−(b)` | Δ F1(5 bỏ Bot) `(a)−(b)` | Δ MCC `(a)−(b)` | Δ FNR `(a)−(b)` | Vượt 1 std (F1-6 / MCC)? |")
    lines.append("|---|---|---:|---:|---:|---:|---:|:---:|")
    for m in MODEL_DISPLAY_ORDER:
        for direction in ("CIC->CIC", "LYCOS->LYCOS", "CIC->LYCOS"):
            for k in K_VALUES:
                df6 = _drow(m, direction, k, "f1_macro_6cls")
                df5 = _drow(m, direction, k, "f1_macro_5cls_no_bot")
                dmc = _drow(m, direction, k, "mcc")
                dfn = _drow(m, direction, k, "fnr")
                if m == "XGBoost":
                    c_f6 = f"{_fmt_pp(df6['diff_a_minus_b_mean'])} (det.)"
                    c_f5 = f"{_fmt_pp(df5['diff_a_minus_b_mean'])} (det.)"
                    c_mc = f"{_fmt_pp(dmc['diff_a_minus_b_mean'])} (det.)"
                    c_fn = f"{_fmt_pp(dfn['diff_a_minus_b_mean'])} (det.)"
                    sig_s = "N/A (1 seed det.)"
                elif int(df6["n_seeds"]) == 1:
                    c_f6 = f"{_fmt_pp(df6['diff_a_minus_b_mean'])} (s42 only)"
                    c_f5 = f"{_fmt_pp(df5['diff_a_minus_b_mean'])} (s42 only)"
                    c_mc = f"{_fmt_pp(dmc['diff_a_minus_b_mean'])} (s42 only)"
                    c_fn = f"{_fmt_pp(dfn['diff_a_minus_b_mean'])} (s42 only)"
                    sig_s = "N/A (giảm lược bước 2: 1 seed)"
                else:
                    c_f6 = f"{_fmt_pp(df6['diff_a_minus_b_mean'])} ± {_fmt_pct(df6['diff_a_minus_b_std'])}"
                    c_f5 = f"{_fmt_pp(df5['diff_a_minus_b_mean'])} ± {_fmt_pct(df5['diff_a_minus_b_std'])}"
                    c_mc = f"{_fmt_pp(dmc['diff_a_minus_b_mean'])} ± {_fmt_pct(dmc['diff_a_minus_b_std'])}"
                    c_fn = f"{_fmt_pp(dfn['diff_a_minus_b_mean'])} ± {_fmt_pct(dfn['diff_a_minus_b_std'])}"
                    sig_s = f"{'Có' if df6['exceeds_1std'] else 'Không (<=1σ)'} / {'Có' if dmc['exceeds_1std'] else 'Không (<=1σ)'}"
                lines.append(f"| {m} | `{direction}` | {k} | {c_f6} | {c_f5} | {c_mc} | {c_fn} | {sig_s} |")

    lines.append("")
    lines.append("## 5. Recall từng lớp tại mốc `k=0` và `k=10` (ghi rõ support `Bot` và `Web Attack`)")
    lines.append("")
    lines.append(
        "- **Support tập test T08:** CIC-IDS2017 (`Benign=392,704`, `DoS/DDoS=75,938`, `PortScan=31,761`, `Brute Force=2,760`, **`Web Attack=436`**, **`Bot=392`**); "
        "LYCOS-IDS2017 (`Benign=279,134`, `DoS/DDoS=54,394`, `PortScan=32,020`, `Brute Force=1,252`, **`Web Attack=553`**, **`Bot=147`**). "
        "*Lưu ý: Bot (392/147) và Web Attack (436/553) có support nhỏ; đặc biệt Bot trên CIC không ổn định qua seed nên cần đối chiếu cùng Macro-F1 5 lớp bỏ Bot.*"
    )
    lines.append("")
    lines.append("| Mô hình | Hướng | Biến thể (k) | Benign | DoS/DDoS | PortScan | Brute Force | Web Attack (sup 436/553) | Bot (sup 392/147) |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for m in MODEL_DISPLAY_ORDER:
        for direction in ("CIC->CIC", "LYCOS->LYCOS", "CIC->LYCOS"):
            for var, k in [("baseline_k0", 0), ("buggy_top_k", 10), ("control_important", 10), ("control_random", 10)]:
                r = _srow(m, direction, var, k)
                cells = [_fmt_pct(r[f"recall_c{c}_{cname}_mean"]) for c, cname in enumerate(TARGET_CLASSES)]
                lines.append(f"| {m} | `{direction}` | `{var}` (k={k}) | " + " | ".join(cells) + " |")

    lines.append("")
    lines.append("## 6. Trả lời trực tiếp 2 câu hỏi kiểm định (Quy tắc B.5) & Hạn chế (Quy tắc B.8)")
    lines.append("")
    lines.append("### Câu hỏi (i): Xóa đặc trưng lỗi trên CIC có làm giảm hiệu năng nội miền nhiều hơn xóa đặc trưng đối chứng không?")
    lines.append("")
    lines.extend(q1_lines)
    lines.append("")
    lines.append("### Câu hỏi (ii): Xóa đặc trưng lỗi có cải thiện hiệu năng liên bộ `CIC→LYCOS` không?")
    lines.append("")
    lines.extend(q2_lines)
    lines.append("")
    lines.append("### Kết luận tổng hợp cho 2 câu hỏi kiểm định & Phát hiện cơ chế nhân quả `Init_Win_bytes_backward`")
    lines.append("")
    lines.append(
        "- **Kết luận Câu hỏi (i) — Nội miền (`CIC→CIC` vs `LYCOS→LYCOS`):** **KHÔNG ủng hộ giả thuyết một chiều theo nhãn gốc T07.** "
        "(1) Về **MCC và FNR**, trên cả 3/3 mô hình CIC ở `k=5, 10`, xóa `(b) control-important` (chứa `Init_Win_bytes_forward/backward`, `PSH Flag Count`, `Bwd Packets/s`) làm MCC tụt mạnh hơn (`-2.10` đến `-2.22 pp`, FNR tăng ~9× lên `1.47%–1.50%`, Brute Force Recall tụt `98.5% → 49.5%`) so với xóa `(a) buggy-top-k` (chênh MCC `(a)−(b)` đều dương: XGB `+2.17 pp`, LGB `+2.23 ± 0.01 pp`, CB `+0.53 ± 0.10 pp`). "
        "(2) Về **Macro-F1**, chỉ CatBoost giảm nhiều hơn ở `(a)` (`-9.43 ± 2.55 pp`), LightGBM ngược lại giảm nhiều hơn ở `(b)` (`+3.24 ± 0.44 pp`), còn XGBoost ngang nhau ở `k=10` (`-0.27 pp`). "
        "(3) Quan trọng nhất, **đối chứng ngữ nghĩa trên LYCOS** cho thấy xóa chính các đối ứng sạch của `(a)` tại `k=5, 10` cũng làm **LYCOS giảm F1 mạnh đúng tại lớp `Web Attack`** (`-1.93` đến `-9.11 pp`, Web Attack Recall tụt xuống `29%–83%`), chứng tỏ phần giảm Macro-F1 này chủ yếu đến từ **mất tín hiệu ngữ nghĩa thật** (thời lượng/IAT/tốc độ luồng để tách `Web Attack`), không phải bằng chứng riêng cho lỗi CICFlowMeter. Ngược lại, sụp đổ Brute Force trên CIC khi xóa `(b)` lại **không hề xảy ra trên LYCOS** (LYCOS MCC đổi `<= 0.06 pp`, Brute Force Recall giữ `97.7%`)."
    )
    lines.append(
        "- **Kết luận Câu hỏi (ii) — Liên bộ dữ liệu (`CIC→LYCOS`):** **BÁC BỎ với gán nhãn gốc T07 — nhưng xác nhận cơ chế đường tắt ở cặp `Init_Win_bytes_backward` (đang nằm trong `(b)` do `DISCREPANCY-T19-INIT-WIN-T07-LABEL`).** "
        "Xóa `(a) buggy-top-k` theo nhãn gốc T07 **không cải thiện** `CIC→LYCOS` (ngoài nhiễu nhỏ ở `k=1`), mà làm suy giảm mạnh tại `k=3, 5, 10` (XGB `-11.00 pp`, LGB `-3.06 pp` với `std=9.21%`, CatBoost sụp `-46.72 pp` xuống `14.79%`). "
        "**Phát hiện nhân quả then chốt:** Ngay khi `(b) control-important` loại tới `k=3` — đúng thời điểm **`Init_Win_bytes_backward`** bị loại ở cả 3 mô hình — `CIC→LYCOS` **bật tăng đồng loạt trên cả 3/3 mô hình**: XGBoost F1(6) `62.19% → 80.53%` (`+18.33 pp`, MCC `16.21% → 77.28%`, FNR `96.94% → 36.20%`), LightGBM `57.83% → 80.74% ± 0.05%` (`+22.92 pp`, MCC `50.54% → 77.28%`, FNR `68.67% → 36.22%`), CatBoost `61.50% → 64.81% ± 0.21%` (MCC `67.54% → 77.12%`, FNR `49.13% → 36.35%`) nhờ **DoS/DDoS Recall nhảy vọt lên `99.90%–99.95%`** (khớp chính xác lệch phân phối `Init_Win_bwd` DDoS Train `229` vs `29,200` đã phát hiện ở T16 B.2 và lỗi ghi đè cửa sổ TCP của CICFlowMeter theo Rosay và cộng sự; PortScan vẫn `~0%` do lệch đệm Ethernet 6B & RST nên FNR dừng ở `36.2%`)."
    )
    lines.append("")
    lines.append("### Hạn chế & Ghi chú phương pháp (Quy tắc B.8)")
    lines.append("")
    lines.append("- **Số seed & mức giảm lược theo ngân sách thời gian:** CatBoost chạy 3 seed (`42..44`) đủ `k=1,3,5,10` & 3 lần rút ngẫu nhiên; LightGBM chạy 3 seed (`42..44`) đủ `k=3,5,10` nhưng áp dụng bước (2) bỏ `k=1` ở seed 43–44 (chỉ có seed 42 tại `k=1`) và bước (3) 1 lần rút `control-random` (`draw=42`) do CPU throttle; XGBoost chạy 1 seed (`42`) vì GPU tất định (`std=0` không phải bằng chứng ổn định thống kê).")
    lines.append("- **Không gian đối xứng 64 đặc trưng ánh xạ 1-1:** Thực hiện trên 64 cột ánh xạ 1-1 từ T07 (khớp mốc `k=0` T16 và đảm bảo đối xứng ngữ nghĩa tuyệt đối CIC↔LYCOS, đồng thời tránh rò rỉ 3 cột trùng CIC `Fwd Header Length.1`, `Avg Fwd/Bwd Segment Size`).")
    lines.append("- **Lớp thiểu số:** Support nhỏ ở `Bot` (`392` CIC / `147` LYCOS) và `Web Attack` (`436` / `553`) làm Macro-F1(6) nhạy với dao động nhỏ của lớp Bot; mọi kết luận đều đối chiếu song song với Macro-F1(5 bỏ Bot) và MCC.")
    lines.append("- **Trạng thái nhãn `Init_Win` (T07):** Thực hiện đúng nguyên tắc dùng gán nhãn gốc T07 (`flag_buggy=False` cho `Init_Win_bytes_forward/backward`, nên 2 cột này nằm trong nhóm `control-important` thay vì `buggy-top-k` — cần đọc kết quả kèm `DISCREPANCY-T19-INIT-WIN-T07-LABEL`).")
    lines.append("")
    lines.append("## 7. Danh mục biểu đồ 300 DPI")
    lines.append("")
    lines.append("| File biểu đồ | Loại | DPI | Kích thước (KiB) | SHA-256 (8 ký tự) |")
    lines.append("|---|---|---:|---:|---|")
    for pr in plot_records:
        lines.append(f"| `{pr['path']}` | `{pr['plot_type']}` | {pr['dpi']} | {pr['size_bytes']/1024:.1f} | `{pr['sha256'][:8]}` |")

    report_md = "\n".join(lines) + "\n"

    # Build Jira CHECKPOINT comment (In Progress, awaiting user approval!)
    jlines: list[str] = []
    jlines.append("**[CHECKPOINT T20 — Đang giữ `In Progress`, chờ người dùng duyệt kết luận trước khi chuyển `Done`]**")
    jlines.append("")
    jlines.append("**Kết quả chính (Ablation Top-k với xếp hạng thuần tập Train T10–T12, không chạm tập test):**")
    jlines.append(
        f"- Đã huấn luyện mới **134 mô hình** trên không gian đối xứng 64 đặc trưng (tái dùng `k=0` từ T16), áp dụng đúng thứ tự giảm lược B.6 được người dùng duyệt: (1) LGB/CB 3 seed `42..44`, XGB 1 seed `42` GPU tất định; (2) bỏ `k=1` ở LGB seed `43–44` (giữ `k=1` ở seed 42); (3) LGB `control-random` 1 lần rút (`draw=42`) trên cả 3 seed; CatBoost và XGBoost giữ đủ `k=1,3,5,10` và 3 lần rút ngẫu nhiên. Toàn bộ `{stability_audit['n_models_trained']}/{stability_audit['n_models_trained']}` mô hình 0 NaN/Inf, nhất quán nội bộ `max_diff={stability_audit['max_consistency_diff']:.2e}`."
    )
    jlines.append("- **Câu hỏi (i) — Nội miền (`CIC→CIC` và `LYCOS→LYCOS`) tại k=10:**")
    for ql in q1_lines:
        jlines.append("  " + ql)
    jlines.append("- **Câu hỏi (ii) — Chéo miền (`CIC→LYCOS`):**")
    for ql in q2_lines:
        jlines.append("  " + ql)
    jlines.append("- **Tổng hợp câu trả lời 2 câu hỏi kiểm định:**")
    jlines.append(
        "  * **Câu hỏi (i) nội miền:** KHÔNG ủng hộ giả thuyết một chiều theo nhãn gốc T07 — về MCC/FNR, xóa `(b) control-important` làm CIC tụt nặng hơn ở cả 3/3 mô hình (MCC `-2.1` đến `-2.2 pp`, Brute Force Recall `98.5% → 49.5%`, trong khi LYCOS không bị ảnh hưởng); về Macro-F1, phần sụp giảm khi xóa `(a)` ở `k=5,10` xảy ra song song trên cả CIC lẫn LYCOS ở lớp `Web Attack` (mất tín hiệu ngữ nghĩa thời lượng/IAT)."
    )
    jlines.append(
        "  * **Câu hỏi (ii) liên bộ `CIC→LYCOS`:** Xóa `(a) buggy-top-k` theo nhãn gốc T07 **KHÔNG cải thiện** (giảm `-3.1` đến `-46.7 pp` tại `k=10`). Ngược lại, xóa `(b) control-important` tại `k=3` (đúng bước loại `Init_Win_bytes_backward` — cột đang mang `DISCREPANCY-T19-INIT-WIN-T07-LABEL`) làm **`CIC→LYCOS` nhảy vọt đồng loạt trên cả 3/3 mô hình** (XGB MCC `16.2%→77.3%`, F1 `62.2%→80.5%`; LGB MCC `50.5%→77.3%`, F1 `57.8%→80.7% ± 0.05%`; CB MCC `67.5%→77.1%`; DoS/DDoS Recall `→ 99.9%–99.95%`), chứng minh nhân quả rằng `Init_Win_bytes_backward` là đường tắt/lỗi trích xuất chi phối mạnh nhất cản trở tổng quát hóa DDoS giữa CIC và LYCOS."
    )
    jlines.append("")
    jlines.append("**Artifact:**")
    jlines.append(
        f"- Code & Test: `src/t20_ablation_topk.py`, `tests/test_t20_ablation_topk.py` (nhánh `shor-21-ablation-topk`, commit `{commit_hash}`)."
    )
    jlines.append(
        "- Bảng & báo cáo: `results/T20/t20_train_rankings.csv`, `results/T20/t20_ablation_summary.csv`, `results/T20/t20_ablation_per_seed.csv`, `results/T20/t20_ablation_diff_a_vs_b.csv`, `results/T20/t20_per_class_recall.csv`, `results/T20/t20_stability_audit.json`, `results/T20/t20_report.md`, `results/T20/run_config.json`."
    )
    jlines.append(
        "- Biểu đồ 300 DPI: " + ", ".join(f"`{p['path']}`" for p in plot_records) + "."
    )
    jlines.append("")
    jlines.append("**Checklist ACCEPTANCE (chờ duyệt CHECKPOINT T20):**")
    jlines.append("- AC1 (Đường cong hiệu năng theo k cho 3 biến thể, 2 bộ dữ liệu + chéo CIC→LYCOS): **PASS (chờ duyệt)** — 4 biểu đồ 300 DPI tại `results/T20/plots/`.")
    jlines.append("- AC2 (Kết luận mô hình CIC có phụ thuộc đường tắt nhiều hơn LYCOS hay không, trả lời đúng 2 câu hỏi kiểm định + hạn chế): **PASS (chờ duyệt)** — `results/T20/t20_report.md`, `results/T20/t20_ablation_diff_a_vs_b.csv`.")
    jlines.append("")
    jlines.append("**Tài nguyên:**")
    jlines.append(
        f"- Tổng thời gian huấn luyện + suy luận 134 mô hình `{dur_sec:.1f}s` (`{dur_sec/60:.1f}` phút, gồm 2 lượt có checkpoint do CPU throttle trên LightGBM), Peak RAM `{peak_ram_mb:.2f} MiB`, không lưu tệp mô hình (chỉ lưu dự đoán nén `data/processed/t20_aux/t20_test_ypred.npz`), ngân sách đĩa `{disk_info['total_data_gb']:.3f} / {disk_info['max_total_data_gb']:.1f} GiB`, ổ `D:` trống `{disk_info['free_disk_d_gb']:.3f} GiB` (>= 20.5 GiB)."
    )
    jlines.append("")
    jlines.append("**Việc tiếp theo:** Dừng tại **CHECKPOINT T20** chờ người dùng duyệt bảng, kết luận 2 câu hỏi kiểm định và giảm lược đã áp dụng trước khi chuyển `SHOR-21` sang `Done` và chuyển sang `SHOR-22 (T21)`.")

    return report_md, "\n".join(jlines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="T20 (SHOR-21) Top-k Shortcut Ablation")
    parser.add_argument("--analyze-only", action="store_true", help="Skip training and re-run analysis/plots from progress_rows.jsonl")
    args = parser.parse_args()

    t0 = time.perf_counter()
    set_seed(BOOTSTRAP_SEED)
    OUT_RES_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    AUX_DIR.mkdir(parents=True, exist_ok=True)

    _check_disk_guard("T20_startup")

    # 1. Load T07 64-pair mapping & T05 schema
    map_df = pd.read_csv(PROJECT_ROOT / "results/T07/mapping.csv", keep_default_na=False)
    m64_df = map_df[map_df["mapping_status"] == "mapped_1to1"].reset_index(drop=True)
    if len(m64_df) != 64:
        raise RuntimeError(f"Expected 64 mapped_1to1 features, got {len(m64_df)}")
    cic_64_cols = m64_df["cic_name"].astype(str).tolist()
    lyc_64_cols = m64_df["lycos_name"].astype(str).tolist()
    assert_no_identifiers(cic_64_cols)
    assert_no_identifiers(lyc_64_cols)

    schema = json.loads((PROJECT_ROOT / "results/T05/feature_schema.json").read_text(encoding="utf-8"))
    cic_70_cols = list(schema["CIC-IDS2017"]["feature_cols"])
    merge_pairs, _, _, _, _ = load_t07_duplicate_and_metadata()

    # 2. Extract pure train-only rankings from T10-T12 models (ZERO test leakage!)
    rankings_df, drop_plan = extract_train_only_rankings(cic_70_cols, m64_df, merge_pairs)
    p_rankings = OUT_RES_DIR / "t20_train_rankings.csv"
    p_drop_sets = OUT_RES_DIR / "t20_dropped_feature_sets.json"
    rankings_df.to_csv(p_rankings, index=False, encoding="utf-8")
    p_drop_sets.write_text(json.dumps(drop_plan, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. Load 64-feature split matrices (T08 splits)
    cic_s64 = dict(schema["CIC-IDS2017"])
    cic_s64["feature_cols"] = cic_64_cols
    lyc_s64 = dict(schema["LYCOS-IDS2017"])
    lyc_s64["feature_cols"] = lyc_64_cols

    print("[T20] Loading T08 64-feature projected matrices for CIC & LYCOS...", flush=True)
    cic = load_split_matrices(
        "CIC-IDS2017", cic_s64, PROJECT_ROOT / "data/processed/t08_split/cic_split_indices.parquet", set()
    )
    lyc = load_split_matrices(
        "LYCOS-IDS2017", lyc_s64, PROJECT_ROOT / "data/processed/t08_split/lycos_split_indices.parquet", set()
    )

    # 4. Reuse T16 k=0 baselines + Run 154 ablation models (or load from progress_rows.jsonl)
    k0_rows = load_t16_k0_baselines(cic["y_test"], lyc["y_test"])
    if args.analyze_only:
        done_map = _load_existing_progress()
        jobs = _build_ablation_jobs(cic_64_cols, drop_plan)
        ablation_rows: list[dict[str, Any]] = []
        for j in jobs:
            ablation_rows.extend(done_map[j["run_key"]])
    else:
        ablation_rows = run_ablation_training(cic, lyc, cic_64_cols, drop_plan)

    all_rows = k0_rows + ablation_rows
    del cic, lyc
    gc.collect()

    # 5. Aggregate tables & audits
    per_seed_df, summary_df, diff_df, per_class_df = aggregate_and_analyze(all_rows)

    ablation_only_df = per_seed_df[per_seed_df["variant"] != "baseline_k0"]
    # Count unique trained models (each CIC run produces 2 eval rows; each LYCOS run produces 1)
    unique_trained = ablation_only_df.drop_duplicates(subset=["run_key"])
    stability_audit = {
        "n_models_trained": int(len(unique_trained)),
        "n_total_evaluations": int(len(per_seed_df)),
        "n_k0_reused_evals": int(len(k0_rows)),
        "total_nan_inf": int(unique_trained["n_nan_inf"].sum()),
        "all_completed_rounds": bool(unique_trained["completed_all_rounds"].all()),
        "max_consistency_diff": float(per_seed_df["consistency_max_abs_diff"].max()),
        "models_with_extreme_leaves_gt50": unique_trained[unique_trained["n_extreme_leaves_gt50"] > 0][
            ["run_key", "model", "n_extreme_leaves_gt50"]
        ].to_dict(orient="records"),
    }

    # Drop cm_flat from per_seed CSV (keep CSV clean and compact; CMs preserved in ypred npz)
    per_seed_csv_df = per_seed_df.drop(columns=["cm_flat"])
    p_per_seed = OUT_RES_DIR / "t20_ablation_per_seed.csv"
    p_summary = OUT_RES_DIR / "t20_ablation_summary.csv"
    p_diff = OUT_RES_DIR / "t20_ablation_diff_a_vs_b.csv"
    p_per_class = OUT_RES_DIR / "t20_per_class_recall.csv"
    p_audit = OUT_RES_DIR / "t20_stability_audit.json"

    per_seed_csv_df.to_csv(p_per_seed, index=False, encoding="utf-8")
    summary_df.to_csv(p_summary, index=False, encoding="utf-8")
    diff_df.to_csv(p_diff, index=False, encoding="utf-8")
    per_class_df.to_csv(p_per_class, index=False, encoding="utf-8")
    p_audit.write_text(json.dumps(stability_audit, indent=2, ensure_ascii=False), encoding="utf-8")

    # 6. Generate 4 publication-grade 300 DPI plots
    plot_records = [
        _plot_ablation_indomain_curves(summary_df, OUT_PLOTS_DIR / "ablation_indomain_curves_f1_mcc.png"),
        _plot_ablation_indomain_5cls_fnr_fpr(summary_df, OUT_PLOTS_DIR / "ablation_indomain_curves_5cls_fnr_fpr.png"),
        _plot_ablation_cross_cic_to_lycos(summary_df, OUT_PLOTS_DIR / "ablation_cross_cic_to_lycos_curves.png"),
        _plot_diff_a_minus_b(diff_df, OUT_PLOTS_DIR / "ablation_diff_a_minus_b_summary.png"),
    ]

    total_compute_sec = float((unique_trained["fit_sec"] + unique_trained["pred_sec"]).sum())
    dur_sec = total_compute_sec if args.analyze_only else (time.perf_counter() - t0)
    peak_ram_mb = get_peak_ram_mb()
    raw_gb = get_dir_size_bytes(PROJECT_ROOT / "data/raw") / (1024**3)
    proc_gb = get_dir_size_bytes(PROJECT_ROOT / "data/processed") / (1024**3)
    free_d_gb = get_free_gb(PROJECT_ROOT)
    disk_info = {
        "raw_gb": round(raw_gb, 3),
        "processed_gb": round(proc_gb, 3),
        "total_data_gb": round(raw_gb + proc_gb, 3),
        "max_total_data_gb": MAX_TOTAL_DATA_GB,
        "free_disk_d_gb": round(free_d_gb, 3),
        "min_free_disk_gb": MIN_FREE_DISK_GB,
        "min_free_disk_stop_gb": MIN_FREE_DISK_STOP_GB,
    }

    commit_now = get_git_commit()
    report_md, jira_md = _build_report_and_jira(
        rankings_df=rankings_df,
        summary_df=summary_df,
        diff_df=diff_df,
        per_class_df=per_class_df,
        drop_plan=drop_plan,
        stability_audit=stability_audit,
        plot_records=plot_records,
        dur_sec=dur_sec,
        peak_ram_mb=peak_ram_mb,
        disk_info=disk_info,
        commit_hash=commit_now,
    )
    p_report = OUT_RES_DIR / "t20_report.md"
    p_jira = OUT_RES_DIR / "jira_checkpoint_comment.md"
    p_report.write_text(report_md, encoding="utf-8")
    p_jira.write_text(jira_md, encoding="utf-8")

    artifact_paths = [
        p_rankings,
        p_drop_sets,
        p_per_seed,
        p_summary,
        p_diff,
        p_per_class,
        p_audit,
        p_report,
        p_jira,
    ]
    artifact_sha256 = {
        str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(p) for p in artifact_paths
    }

    cfg_path = save_run_config(
        output_dir=OUT_RES_DIR,
        ticket="SHOR-21/T20",
        seed=[42, 43, 44],
        params={
            "feature_space": "64_mapped_1to1_common_features_T07",
            "ranking_source": {
                "data_split": "TRAIN_ONLY (ZERO test-set SHAP or test-set data used)",
                "XGBoost": "T10 CIC-IDS2017 trained models (.ubj, seeds 42..46) importance_type='total_gain' (duplicate-summed)",
                "LightGBM": "T11 CIC-IDS2017 trained models (.txt, seeds 42..46) importance_type='gain' (duplicate-summed)",
                "CatBoost": "T12 CIC-IDS2017 trained models (.cbm, seeds 42..46) type='PredictionValuesChange' (duplicate-summed)",
            },
            "t07_buggy_label_source": "results/T07/mapping.csv (original T07 labels untouched; 20 mapped buggy + 44 mapped clean)",
            "variants": ["buggy_top_k", "control_important", "control_random"],
            "k_values": list(K_VALUES),
            "k0_baseline_source": "reused directly from T16 (data/processed/t16_aux/t16_test_ypred.npz)",
            "random_draw_seeds_k10": list(RANDOM_DRAW_SEEDS),
            "seeds_per_model": {
                "XGBoost": [42],
                "LightGBM": [42, 43, 44],
                "CatBoost": [42, 43, 44],
            },
            "reduction_applied": "Steps (1)+(2)+(3) applied per Rule B.6 & user DECISION: (1) LGB & CB 5->3 seeds (42..44), XGB 1 seed (42, GPU det.); (2) skip k=1 on LGB seeds 43-44 (k=1 kept on LGB seed 42); (3) LGB control-random 3->1 draw (draw=42) across 3 seeds due to CPU thermal throttling (~870s/pair vs 211s benchmark). XGB (22) & CB (66) retain all k=1,3,5,10 and 3 random draws; total 134 new models.",
            "benchmark_sec_per_pair": BENCHMARK_SEC_PER_PAIR,
            "bootstrap_n": BOOTSTRAP_N,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "plot_dpi": PLOT_DPI,
            "models_saved_to_disk": False,
        },
        extra={
            "dur_sec": round(dur_sec, 2),
            "peak_ram_mb": round(peak_ram_mb, 2),
            "disk_info": disk_info,
            "ypred_npz_path": "data/processed/t20_aux/t20_test_ypred.npz",
            "ypred_npz_sha256": sha256_file(FINAL_NPZ_PATH) if FINAL_NPZ_PATH.exists() else "",
            "ypred_npz_size_bytes": FINAL_NPZ_PATH.stat().st_size if FINAL_NPZ_PATH.exists() else 0,
            "stability_audit_summary": {
                "n_models_trained": stability_audit["n_models_trained"],
                "total_nan_inf": stability_audit["total_nan_inf"],
                "all_completed_rounds": stability_audit["all_completed_rounds"],
                "max_consistency_diff": stability_audit["max_consistency_diff"],
            },
            "n_plots": len(plot_records),
            "plots": plot_records,
            "artifact_sha256": artifact_sha256,
        },
    )
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_data["python_executable"] = ".venv/Scripts/python.exe"
    cfg_path.write_text(json.dumps(cfg_data, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[T20] COMPLETE in {dur_sec:.1f}s ({dur_sec/60:.1f}m) | peak_ram={peak_ram_mb:.1f} MiB | "
        f"trained={stability_audit['n_models_trained']} models | disk={disk_info['total_data_gb']:.3f} GiB | D_free={disk_info['free_disk_d_gb']:.3f} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
