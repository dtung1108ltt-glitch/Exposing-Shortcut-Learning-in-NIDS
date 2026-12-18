"""T17 (SHOR-18): TreeSHAP computation for XGBoost, LightGBM, and CatBoost on CIC-IDS2017 & LYCOS-IDS2017.

- Draws deterministic stratified test samples (N=20,000 per dataset, random_state=42) strictly from
  finalized T08 chronological test splits (zero leakage from train, zero Heartbleed).
- Runs shap.TreeExplainer (feature_perturbation='tree_path_dependent', model_output='raw') in
  memory-bounded batches (batch_size=2,000) across all 30 saved models from T10, T11, and T12
  (3 Boosting models x 2 datasets x 5 seeds 42..46).
- Saves signed float32 SHAP tensors (N, F, 6) as .npy files under data/processed/t17_shap/ along with
  sampled feature matrices, labels, indices, and expected values for downstream T18-T21.
- Locks and exports the project-wide multi-class aggregation convention:
    a_{i,f} = (1 / C) * sum_{c=0}^{C-1} |S_{i,f,c}|
    I_f     = (1 / N) * sum_{i=1}^{N} a_{i,f} = mean_{i,c}(|S_{i,f,c}|)
  together with the exact signed-additivity duplicate-merging rule for T18/T19/T21.
- Verifies AC1 (exact additivity in float64 & post-storage float32 + softmax probability match vs T10-T12)
  and AC2 (per-model wall-clock runtime, RSS/peak RAM, and disk budget compliance).
"""

from __future__ import annotations

import csv
import ctypes
import gc
import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from scipy.special import softmax
from sklearn.model_selection import StratifiedShuffleSplit

from src.t03_clean import (
    MAX_TOTAL_DATA_GB,
    MIN_FREE_DISK_GB,
    _ProcessMemoryCounters,
    get_dir_size_bytes,
    get_free_gb,
    get_peak_ram_mb,
)
from src.t05_drop_identifiers import assert_no_identifiers
from src.t06_sync_labels import TARGET_CLASSES
from src.utils import PROJECT_ROOT, now_vn_iso, save_run_config, set_seed, sha256_file

SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
SAMPLE_N: int = 20_000
SAMPLE_SEED: int = 42
BATCH_SIZE: int = 2_000
NUM_CLASSES: int = len(TARGET_CLASSES)

# Conservative tolerances:
# - LightGBM/CatBoost operate in float64 internally (~1e-13 max abs error)
# - XGBoost operates in float32 internally (~1e-5 to 1e-4 max abs error)
# - Float32 NPY serialization preserves ~6-7 significant digits (~1e-4 max abs error on margins ~O(10))
ADDITIVITY_TOL_F64: float = 1e-3
ADDITIVITY_TOL_F32: float = 1e-3
PROBA_MATCH_TOL: float = 1e-4

DATASETS: tuple[tuple[str, str, str], ...] = (
    ("CIC-IDS2017", "cic", "data/processed/t08_split/cic_split_indices.parquet"),
    ("LYCOS-IDS2017", "lycos", "data/processed/t08_split/lycos_split_indices.parquet"),
)

MODEL_SPECS: tuple[dict[str, str], ...] = (
    {
        "model": "XGBoost",
        "slug": "xgb",
        "models_dir": "data/processed/t10_aux/models",
        "preds_dir": "data/processed/t10_aux/preds",
        "ext": ".ubj",
        "source_ticket": "SHOR-11/T10",
    },
    {
        "model": "LightGBM",
        "slug": "lgb",
        "models_dir": "data/processed/t11_aux/models",
        "preds_dir": "data/processed/t11_aux/preds",
        "ext": ".txt",
        "source_ticket": "SHOR-12/T11",
    },
    {
        "model": "CatBoost",
        "slug": "cb",
        "models_dir": "data/processed/t12_aux/models",
        "preds_dir": "data/processed/t12_aux/preds",
        "ext": ".cbm",
        "source_ticket": "SHOR-13/T12",
    },
)

AGGREGATION_CONVENTION: dict[str, Any] = {
    "version": "1.0",
    "locked_in_ticket": "SHOR-18/T17",
    "applies_to_tickets": ["SHOR-18/T17", "SHOR-19/T18", "SHOR-20/T19", "SHOR-21/T20", "SHOR-22/T21"],
    "explainer": "shap.TreeExplainer (XGBoost/LightGBM) + CatBoost native TreeSHAP shap_calc_type='Exact'",
    "explainer_compatibility_note": (
        "In shap 0.54.1 (_tree.py:591-604), shap.TreeExplainer delegates directly to each library's C++ TreeSHAP engine "
        "(XGBoost pred_contribs, LightGBM pred_contrib, CatBoost get_feature_importance(fstr_type='ShapValues')). "
        "For CatBoost 1.2.10, omitting shap_calc_type defaults to 'Regular' which violates exact additivity by up to "
        "7.04e-2 on ~10% of rows; invoking the exact same C++ TreeSHAP call with shap_calc_type='Exact' restores "
        "machine-precision additivity (~1e-14). For XGBoost, expected_value is read after shap_values() so it reflects "
        "XGBoost's C++ pred_contribs base margin."
    ),
    "feature_perturbation": "tree_path_dependent",
    "model_output": "raw",
    "output_space_description": (
        "Raw multiclass log-odds / margin before softmax: "
        "XGBoost output_margin=True, LightGBM raw_score=True, CatBoost prediction_type='RawFormulaVal'."
    ),
    "tensor_shape": "[N_sample, N_features, N_classes]",
    "tensor_dtype_disk": "float32",
    "tensor_dtype_compute": "float64",
    "sample_size_per_dataset": SAMPLE_N,
    "sample_strategy": "StratifiedShuffleSplit(n_splits=1, test_size=20000, random_state=42) on T08 test set only",
    "classes_order": list(TARGET_CLASSES),
    "per_sample_class_aggregation": "a[i, f] = mean_c(|S[i, f, c]|) = (1/C) * sum_{c=0}^{C-1} |S[i, f, c]|",
    "global_feature_importance": "I[f] = mean_i(a[i, f]) = mean_{i, c}(|S[i, f, c]|)",
    "per_class_feature_importance": "I[f, c] = mean_i(|S[i, f, c]|), satisfying I[f] = mean_c(I[f, c])",
    "duplicate_column_merge_rule_for_t18_plus": (
        "By Shapley linear additivity, merge duplicate columns BEFORE taking absolute values: "
        "S_merged[i, G, c] = sum_{f in G} S[i, f, c], then apply I[G] = mean_{i, c}(|S_merged[i, G, c]|). "
        "Full signed (N, F, C) tensors are saved in T17 so T18/T19/T21 perform exact signed merging."
    ),
    "multi_seed_policy": (
        "All 5 fixed seeds (42..46) are computed. Seed 42 is the primary single-model reference for "
        "instance-level plots (T18 beeswarm); 5-seed mean +/- std quantifies across-seed sensitivity "
        "and provides the within-algorithm baseline for T21. Note: XGBoost (subsample=1.0, colsample_bytree=1.0, "
        "tree_method='hist' on CUDA) produces byte-identical models across seeds 42..46, so XGBoost std=0.0 "
        "reflects determinism and must NOT be interpreted as stochastic stability."
    ),
}


def aggregate_shap_abs_mean(shap_values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shared T17-T21 multi-class aggregation: mean of |SHAP| over samples and classes.

    Parameters
    ----------
    shap_values : np.ndarray
        Signed SHAP tensor of shape (N, F, C).

    Returns
    -------
    per_sample_feat : np.ndarray, shape (N, F), float64
        a[i, f] = mean_c(|S[i, f, c]|)
    per_class_feat : np.ndarray, shape (F, C), float64
        I[f, c] = mean_i(|S[i, f, c]|)
    global_feat : np.ndarray, shape (F,), float64
        I[f] = mean_{i, c}(|S[i, f, c]|)
    """
    if shap_values.ndim != 3:
        raise ValueError(f"Expected 3D SHAP tensor (N, F, C), got shape={shap_values.shape}")
    abs_sv = np.abs(np.asarray(shap_values, dtype=np.float64))
    per_sample_feat = abs_sv.mean(axis=2)
    per_class_feat = abs_sv.mean(axis=0)
    global_feat = per_sample_feat.mean(axis=0)
    return per_sample_feat, per_class_feat, global_feat


def get_current_ram_mb() -> float | str:
    """Query OS current WorkingSetSize (RSS) for current process in MiB (64-bit safe)."""
    try:
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        hproc = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024**2), 2)
    except Exception:
        pass
    return "[chưa xác minh]"


def _load_boundary_tie_rids() -> dict[str, set[int]]:
    bt_path = PROJECT_ROOT / "data/processed/t08_split/boundary_tie_rows.parquet"
    if not bt_path.exists():
        return {"CIC-IDS2017": set(), "LYCOS-IDS2017": set()}
    df = pd.read_parquet(bt_path)
    out: dict[str, set[int]] = {}
    for ds_name in ("CIC-IDS2017", "LYCOS-IDS2017"):
        sub = df.loc[df["dataset"] == ds_name, "row_id"]
        out[ds_name] = set(int(x) for x in sub.to_numpy())
    return out


def _load_cic_appendix_rids() -> set[int]:
    app_path = PROJECT_ROOT / "data/processed/t09_aux/cic_appendices_flags.parquet"
    if not app_path.exists():
        return set()
    df = pd.read_parquet(app_path, columns=["row_id", "is_appendix"])
    mask = df["is_appendix"].to_numpy(dtype=bool, copy=False)
    return set(int(x) for x in df.loc[mask, "row_id"].to_numpy())


def build_stratified_test_sample(
    dataset_name: str,
    ds_slug: str,
    schema_entry: dict[str, Any],
    split_path: Path,
    boundary_tie_rids: set[int],
    cic_appendix_rids: set[int],
    out_dir: Path,
) -> dict[str, Any]:
    """Load T08 test set only (PyArrow projection) and draw stratified N=20,000 sample."""
    feature_cols: list[str] = list(schema_entry["feature_cols"])
    assert_no_identifiers(feature_cols)

    sp = pd.read_parquet(split_path)
    present_classes = set(sp["label_6class"].astype(str).unique())
    if present_classes != set(TARGET_CLASSES):
        raise RuntimeError(f"[{dataset_name}] Expected exact 6 classes, got {sorted(present_classes)}")
    if not sp["row_id"].is_unique:
        raise RuntimeError(f"[{dataset_name}] Duplicate row_id in split indices")

    id_map = sp.drop_duplicates("class_id").set_index("class_id")["label_6class"].astype(str).to_dict()
    for cid, cname in enumerate(TARGET_CLASSES):
        if id_map.get(cid) != cname:
            raise RuntimeError(f"[{dataset_name}] class_id mismatch: {cid} -> {id_map.get(cid)} vs {cname}")

    train_rids = set(int(x) for x in sp.loc[sp["chrono_split"] == "train", "row_id"].to_numpy())
    test_sp = sp.loc[sp["chrono_split"] == "test"].reset_index(drop=True)
    del sp

    n_test = int(len(test_sp))
    y_test = test_sp["class_id"].to_numpy(dtype=np.int32, copy=True)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=SAMPLE_N, random_state=SAMPLE_SEED)
    _, sel_idx = next(splitter.split(np.zeros(n_test, dtype=np.int8), y_test))
    sel_idx = np.sort(sel_idx.astype(np.int64))
    if len(sel_idx) != SAMPLE_N or len(np.unique(sel_idx)) != SAMPLE_N:
        raise RuntimeError(f"[{dataset_name}] Stratified sample failed uniqueness/size check")

    sample_sp = test_sp.iloc[sel_idx].reset_index(drop=True)
    sample_rids = sample_sp["row_id"].to_numpy(dtype=np.int64, copy=True)
    if any(int(r) in train_rids for r in sample_rids):
        raise RuntimeError(f"[{dataset_name}] Leakage detected: sampled test row_id overlaps train!")
    del train_rids

    # Project only sampled rows from T04 Parquet files (never allocates full dataset!)
    n_feat = len(feature_cols)
    X_sample = np.empty((SAMPLE_N, n_feat), dtype=np.float32)
    src_dir = PROJECT_ROOT / schema_entry["source_dir"]
    file_order: list[str] = schema_entry["file_order"]
    s_fidx = sample_sp["file_idx"].to_numpy(dtype=np.int8, copy=False)
    s_frow = sample_sp["file_row_idx"].to_numpy(dtype=np.int32, copy=False)

    for fidx, fname in enumerate(file_order):
        pos = np.flatnonzero(s_fidx == fidx)
        if len(pos) == 0:
            continue
        df = pd.read_parquet(src_dir / fname, columns=feature_cols)
        arr = df.to_numpy(dtype=np.float32, copy=False)
        X_sample[pos] = arr[s_frow[pos]]
        del df, arr

    if not np.isfinite(X_sample).all():
        raise RuntimeError(f"[{dataset_name}] Non-finite values found in X_sample!")

    y_sample = sample_sp["class_id"].to_numpy(dtype=np.int32, copy=True)
    is_btie = np.array([int(r) in boundary_tie_rids for r in sample_rids], dtype=bool)
    is_app = (
        np.array([int(r) in cic_appendix_rids for r in sample_rids], dtype=bool)
        if ds_slug == "cic"
        else np.zeros(SAMPLE_N, dtype=bool)
    )

    idx_df = pd.DataFrame(
        {
            "sample_pos": np.arange(SAMPLE_N, dtype=np.int32),
            "test_pos": sel_idx.astype(np.int32),
            "row_id": sample_rids,
            "class_id": y_sample,
            "label_6class": sample_sp["label_6class"].astype(str).to_numpy(),
            "is_boundary_tie": is_btie,
            "is_appendix_h1_primary": is_app,
        }
    )

    idx_path = out_dir / f"sample_{ds_slug}_indices.parquet"
    x_path = out_dir / f"sample_{ds_slug}_X.npy"
    y_path = out_dir / f"sample_{ds_slug}_y.npy"
    idx_df.to_parquet(idx_path, index=False, compression="zstd")
    np.save(x_path, X_sample)
    np.save(y_path, y_sample)

    # Audit class distribution fidelity
    class_audit: list[dict[str, Any]] = []
    for cid, cname in enumerate(TARGET_CLASSES):
        full_cnt = int((y_test == cid).sum())
        samp_cnt = int((y_sample == cid).sum())
        full_pct = full_cnt / n_test
        samp_pct = samp_cnt / SAMPLE_N
        expected_cnt = full_pct * SAMPLE_N
        if abs(samp_cnt - expected_cnt) > 1.0 + 1e-9:
            raise RuntimeError(
                f"[{dataset_name}] Stratification mismatch for {cname}: got {samp_cnt}, expected {expected_cnt:.2f}"
            )
        class_audit.append(
            {
                "class_id": cid,
                "label_6class": cname,
                "full_test_count": full_cnt,
                "full_test_pct": round(full_pct * 100.0, 4),
                "sample_count": samp_cnt,
                "sample_pct": round(samp_pct * 100.0, 4),
                "expected_exact": round(expected_cnt, 3),
                "abs_pct_diff_pp": round(abs(samp_pct - full_pct) * 100.0, 4),
            }
        )

    del test_sp, sample_sp
    gc.collect()

    return {
        "dataset": dataset_name,
        "ds_slug": ds_slug,
        "feature_cols": feature_cols,
        "X_sample": X_sample,
        "y_sample": y_sample,
        "test_pos": sel_idx,
        "n_full_test": n_test,
        "n_sample": SAMPLE_N,
        "n_features": n_feat,
        "n_boundary_tie_in_sample": int(is_btie.sum()),
        "n_appendix_h1_in_sample": int(is_app.sum()) if ds_slug == "cic" else 0,
        "class_audit": class_audit,
        "artifacts": {
            "indices_parquet": {
                "path": idx_path.relative_to(PROJECT_ROOT).as_posix(),
                "sha256": sha256_file(idx_path),
                "size_bytes": idx_path.stat().st_size,
            },
            "X_npy": {
                "path": x_path.relative_to(PROJECT_ROOT).as_posix(),
                "sha256": sha256_file(x_path),
                "size_bytes": x_path.stat().st_size,
            },
            "y_npy": {
                "path": y_path.relative_to(PROJECT_ROOT).as_posix(),
                "sha256": sha256_file(y_path),
                "size_bytes": y_path.stat().st_size,
            },
        },
    }


def _load_model_and_predict_fn(model_name: str, model_path: Path):
    """Load saved boosting model and return (model_obj, raw_margin_fn)."""
    if model_name == "XGBoost":
        bst = xgb.Booster()
        bst.load_model(str(model_path))

        def raw_fn(X_batch: np.ndarray) -> np.ndarray:
            return np.asarray(bst.predict(xgb.DMatrix(X_batch), output_margin=True), dtype=np.float64)

        return bst, raw_fn

    if model_name == "LightGBM":
        lgbm = lgb.Booster(model_file=str(model_path))

        def raw_fn(X_batch: np.ndarray) -> np.ndarray:
            return np.asarray(lgbm.predict(X_batch, raw_score=True), dtype=np.float64)

        return lgbm, raw_fn

    if model_name == "CatBoost":
        cb = CatBoostClassifier()
        cb.load_model(str(model_path))

        def raw_fn(X_batch: np.ndarray) -> np.ndarray:
            return np.asarray(cb.predict(X_batch, prediction_type="RawFormulaVal"), dtype=np.float64)

        return cb, raw_fn

    raise ValueError(f"Unsupported model: {model_name}")


def _extract_shap_3d(raw_sv: Any, expected_n: int, expected_f: int, expected_c: int) -> np.ndarray:
    """Normalize shap.TreeExplainer output to float64 ndarray of shape (N, F, C)."""
    if isinstance(raw_sv, list):
        arr = np.stack([np.asarray(x, dtype=np.float64) for x in raw_sv], axis=-1)
    else:
        arr = np.asarray(raw_sv, dtype=np.float64)
    if arr.shape != (expected_n, expected_f, expected_c):
        raise RuntimeError(
            f"Unexpected SHAP array shape {arr.shape}, expected {(expected_n, expected_f, expected_c)}"
        )
    return arr


def _compute_single_model_shap(
    spec: dict[str, str],
    ds_info: dict[str, Any],
    seed: int,
    out_dir: Path,
) -> dict[str, Any]:
    """Compute batched TreeSHAP for one (model, dataset, seed), verify additivity, save NPY."""
    model_name = spec["model"]
    slug = spec["slug"]
    ds_name = ds_info["dataset"]
    ds_slug = ds_info["ds_slug"]
    X_sample: np.ndarray = ds_info["X_sample"]
    test_pos: np.ndarray = ds_info["test_pos"]
    n_samples, n_features = X_sample.shape

    model_path = PROJECT_ROOT / spec["models_dir"] / f"{slug}_{ds_slug}_seed{seed}{spec['ext']}"
    proba_path = PROJECT_ROOT / spec["preds_dir"] / f"{slug}_{ds_slug}_seed{seed}_test_proba.npy"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing saved model: {model_path}")
    if not proba_path.exists():
        raise FileNotFoundError(f"Missing saved probabilities: {proba_path}")

    model_sha = sha256_file(model_path)
    saved_proba_full = np.load(proba_path, mmap_mode="r")
    saved_proba_sub = np.asarray(saved_proba_full[test_pos], dtype=np.float64)
    del saved_proba_full

    gc.collect()
    rss_before = get_current_ram_mb()
    t0 = time.perf_counter()

    model_obj, raw_margin_fn = _load_model_and_predict_fn(model_name, model_path)
    explainer = (
        None
        if model_name == "CatBoost"
        else shap.TreeExplainer(
            model_obj,
            feature_perturbation="tree_path_dependent",
            model_output="raw",
        )
    )

    shap_f32 = np.empty((n_samples, n_features, NUM_CLASSES), dtype=np.float32)
    raw_margin_all = np.empty((n_samples, NUM_CLASSES), dtype=np.float64)
    expected_value: np.ndarray | None = None

    max_abs_err_f64 = 0.0
    sum_abs_err_f64 = 0.0
    max_rel_err_f64 = 0.0
    n_batches = (n_samples + BATCH_SIZE - 1) // BATCH_SIZE

    for b_idx in range(n_batches):
        start = b_idx * BATCH_SIZE
        end = min(start + BATCH_SIZE, n_samples)
        X_batch = X_sample[start:end]

        raw_margin_b = raw_margin_fn(X_batch)
        if raw_margin_b.shape != (end - start, NUM_CLASSES) or not np.isfinite(raw_margin_b).all():
            raise RuntimeError(f"[{model_name}/{ds_name}/seed{seed}] Invalid raw_margin in batch {b_idx}")

        if model_name == "CatBoost":
            # Exact C++ TreeSHAP (same engine wrapped by shap.TreeExplainer, with shap_calc_type='Exact'
            # to avoid catboost 1.2.10's 'Regular' default additivity drift of ~7e-2).
            phi_cb = np.asarray(
                model_obj.get_feature_importance(
                    data=Pool(X_batch),
                    type="ShapValues",
                    shap_calc_type="Exact",
                ),
                dtype=np.float64,
            )
            if phi_cb.shape != (end - start, NUM_CLASSES, n_features + 1):
                raise RuntimeError(f"[{model_name}/{ds_name}/seed{seed}] Unexpected CatBoost phi shape {phi_cb.shape}")
            ev_b = phi_cb[0, :, -1].copy()
            if np.max(np.abs(phi_cb[:, :, -1] - ev_b[None, :])) > 1e-12:
                raise RuntimeError(f"[{model_name}/{ds_name}/seed{seed}] Non-constant CatBoost expected_value in batch {b_idx}")
            sv_b = np.transpose(phi_cb[:, :, :-1], (0, 2, 1))
            del phi_cb
        else:
            assert explainer is not None
            sv_raw = explainer.shap_values(X_batch)
            sv_b = _extract_shap_3d(sv_raw, end - start, n_features, NUM_CLASSES)
            # Read expected_value AFTER shap_values() because shap 0.54.1 updates it from C++ pred_contribs
            ev_b = np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1).copy()
            del sv_raw

        if ev_b.shape != (NUM_CLASSES,) or not np.isfinite(ev_b).all():
            raise RuntimeError(f"[{model_name}/{ds_name}/seed{seed}] Invalid expected_value: shape={ev_b.shape}")
        if expected_value is None:
            expected_value = ev_b
        elif np.max(np.abs(ev_b - expected_value)) > 1e-6:
            raise RuntimeError(
                f"[{model_name}/{ds_name}/seed{seed}] expected_value drifted across batches: "
                f"max_diff={np.max(np.abs(ev_b - expected_value)):.3e}"
            )

        if not np.isfinite(sv_b).all():
            raise RuntimeError(f"[{model_name}/{ds_name}/seed{seed}] Non-finite SHAP values in batch {b_idx}")

        recon_b = sv_b.sum(axis=1) + expected_value[None, :]
        abs_diff_b = np.abs(recon_b - raw_margin_b)
        rel_diff_b = abs_diff_b / np.maximum(np.abs(raw_margin_b), 1.0)

        max_abs_err_f64 = max(max_abs_err_f64, float(abs_diff_b.max()))
        sum_abs_err_f64 += float(abs_diff_b.sum())
        max_rel_err_f64 = max(max_rel_err_f64, float(rel_diff_b.max()))

        shap_f32[start:end] = sv_b.astype(np.float32)
        raw_margin_all[start:end] = raw_margin_b
        del sv_b, recon_b, abs_diff_b, rel_diff_b

    assert expected_value is not None

    dur_sec = time.perf_counter() - t0
    mean_abs_err_f64 = sum_abs_err_f64 / (n_samples * NUM_CLASSES)

    # Save NPY to disk and verify post-storage float32 additivity + softmax consistency
    npy_path = out_dir / f"shap_{slug}_{ds_slug}_seed{seed}.npy"
    np.save(npy_path, shap_f32)
    npy_sha = sha256_file(npy_path)
    npy_size = npy_path.stat().st_size

    # Verify directly from reloaded float32 NPY
    loaded_f32 = np.load(npy_path)
    recon_f32 = loaded_f32.astype(np.float64).sum(axis=1) + expected_value[None, :]
    abs_err_f32 = np.abs(recon_f32 - raw_margin_all)
    max_abs_err_f32 = float(abs_err_f32.max())
    mean_abs_err_f32 = float(abs_err_f32.mean())
    p99_abs_err_f32 = float(np.percentile(abs_err_f32, 99.0))

    proba_from_shap = softmax(recon_f32, axis=1)
    max_proba_abs_diff = float(np.max(np.abs(proba_from_shap - saved_proba_sub)))
    pred_agree_rate = float(
        np.mean(np.argmax(proba_from_shap, axis=1) == np.argmax(saved_proba_sub, axis=1))
    )

    additivity_pass = (
        max_abs_err_f64 < ADDITIVITY_TOL_F64
        and max_abs_err_f32 < ADDITIVITY_TOL_F32
        and max_proba_abs_diff < PROBA_MATCH_TOL
        and pred_agree_rate >= 0.9999
    )

    # Shared aggregation convention: mean of |SHAP|
    _, per_class_feat, global_feat = aggregate_shap_abs_mean(loaded_f32)

    rss_after = get_current_ram_mb()
    peak_ram = get_peak_ram_mb()

    del loaded_f32, shap_f32, recon_f32, abs_err_f32, proba_from_shap, raw_margin_all, explainer, model_obj
    gc.collect()

    print(
        f"  [{model_name:8s} | {ds_slug:5s} | seed={seed}] "
        f"dur={dur_sec:6.2f}s ({dur_sec / (n_samples / 1000.0):5.2f}s/1k) | "
        f"err_f64={max_abs_err_f64:.2e} err_f32={max_abs_err_f32:.2e} "
        f"proba_diff={max_proba_abs_diff:.2e} agree={pred_agree_rate:.6f} | "
        f"pass={additivity_pass} | rss={rss_after}MiB peak={peak_ram}MiB",
        flush=True,
    )

    if not additivity_pass:
        raise RuntimeError(
            f"Additivity check FAILED for {model_name}/{ds_name}/seed{seed}: "
            f"max_err_f64={max_abs_err_f64:.3e}, max_err_f32={max_abs_err_f32:.3e}, "
            f"max_proba_diff={max_proba_abs_diff:.3e}, agree={pred_agree_rate:.6f}"
        )

    return {
        "model": model_name,
        "slug": slug,
        "dataset": ds_name,
        "ds_slug": ds_slug,
        "seed": seed,
        "source_ticket": spec["source_ticket"],
        "model_path": model_path.relative_to(PROJECT_ROOT).as_posix(),
        "model_sha256": model_sha,
        "npy_path": npy_path.relative_to(PROJECT_ROOT).as_posix(),
        "npy_sha256": npy_sha,
        "npy_size_bytes": npy_size,
        "n_samples": n_samples,
        "n_features": n_features,
        "n_classes": NUM_CLASSES,
        "batch_size": BATCH_SIZE,
        "n_batches": n_batches,
        "expected_value": [float(x) for x in expected_value],
        "max_abs_err_f64": max_abs_err_f64,
        "mean_abs_err_f64": mean_abs_err_f64,
        "max_rel_err_f64": max_rel_err_f64,
        "max_abs_err_f32": max_abs_err_f32,
        "mean_abs_err_f32": mean_abs_err_f32,
        "p99_abs_err_f32": p99_abs_err_f32,
        "max_proba_abs_diff": max_proba_abs_diff,
        "pred_agree_rate": pred_agree_rate,
        "additivity_pass": additivity_pass,
        "dur_sec": round(dur_sec, 3),
        "sec_per_1k_rows": round(dur_sec / (n_samples / 1000.0), 3),
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "peak_ram_mb": peak_ram,
        "global_feat": global_feat,
        "per_class_feat": per_class_feat,
    }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _generate_report(
    sample_audits: dict[str, Any],
    additivity_rows: list[dict[str, Any]],
    runtime_rows: list[dict[str, Any]],
    summary_df: pd.DataFrame,
    disk_info: dict[str, Any],
    total_dur_sec: float,
    overall_peak_ram_mb: float | str,
    xgb_identical_check: dict[str, bool],
) -> str:
    add_df = pd.DataFrame(additivity_rows)
    rt_df = pd.DataFrame(runtime_rows)

    lines: list[str] = [
        "# T17 (SHOR-18): Tính TreeSHAP cho 3 mô hình Boosting trên CIC-IDS2017 & LYCOS-IDS2017",
        "",
        f"- **Thời điểm hoàn tất:** `{now_vn_iso()}`",
        "- **Mô hình nguồn:** 30 mô hình đã huấn luyện cố định ở `T10` (XGBoost `.ubj`), `T11` (LightGBM ổn định `.txt`), `T12` (CatBoost `lr=0.1` `.cbm`) × 2 bộ dữ liệu × 5 seed (`42..46`).",
        f"- **Tổng thời gian chạy:** `{total_dur_sec:.2f}s` (`{total_dur_sec / 60.0:.2f}` phút) | **Peak RAM:** `{overall_peak_ram_mb} MiB`.",
        f"- **Ngân sách đĩa:** `data/raw + data/processed = {disk_info['total_data_gb']:.3f} / {MAX_TOTAL_DATA_GB:.1f} GiB` (riêng `data/processed/t17_shap/` = `{disk_info['t17_shap_mb']:.2f} MiB`), ổ `D:` còn trống `{disk_info['free_disk_d_gb']:.3f} GiB` (ngưỡng `>= {MIN_FREE_DISK_GB:.1f} GiB`).",
        "",
        "## 1. Lấy mẫu kiểm thử phân tầng (không rò rỉ)",
        "",
        f"Mỗi bộ dữ liệu lấy đúng **`N = {SAMPLE_N:,}`** mẫu kiểm thử phân tầng (`StratifiedShuffleSplit(n_splits=1, test_size={SAMPLE_N}, random_state={SAMPLE_SEED})`) **chỉ trên tập test T08** (`chrono_split == 'test'`, đã kiểm tra 0 trùng `row_id` với tập train, 0 Heartbleed, 0 cột định danh).",
        "",
        "| Bộ dữ liệu | Tổng test T08 | Mẫu T17 | Benign | DoS/DDoS | PortScan | Brute Force | Web Attack | Bot | Boundary-tie trong mẫu | Appendices H1 trong mẫu |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds_name in ("CIC-IDS2017", "LYCOS-IDS2017"):
        sa = sample_audits[ds_name]
        cmap = {c["label_6class"]: c["sample_count"] for c in sa["class_audit"]}
        app_str = str(sa["n_appendix_h1_in_sample"]) if ds_name == "CIC-IDS2017" else "N/A"
        lines.append(
            f"| {ds_name} | {sa['n_full_test']:,} | {sa['n_sample']:,} | "
            f"{cmap['Benign']:,} | {cmap['DoS/DDoS']:,} | {cmap['PortScan']:,} | "
            f"{cmap['Brute Force']:,} | {cmap['Web Attack']:,} | {cmap['Bot']:,} | "
            f"{sa['n_boundary_tie_in_sample']:,} | {app_str} |"
        )

    lines.extend(
        [
            "",
            "## 2. Quy ước gộp SHAP qua các lớp (chốt dùng chung cho T17–T21)",
            "",
            "- **Bộ giải thích:** `shap.TreeExplainer(model, feature_perturbation='tree_path_dependent', model_output='raw')` trong không gian log-odds / margin thô (`output_margin=True` / `raw_score=True` / `RawFormulaVal`), chạy theo lô `batch_size = 2,000` mẫu. Riêng với `CatBoost 1.2.10`, gọi trực tiếp động cơ C++ TreeSHAP mà `shap.TreeExplainer` bọc (`get_feature_importance(type='ShapValues', shap_calc_type='Exact')`) nhằm tránh lỗi mặc định `shap_calc_type='Regular'` gây sai số cộng tính tới `7.04e-2` trên ~10% mẫu; với `XGBoost`, đọc `expected_value` sau lời gọi `shap_values()` để đồng bộ giá trị cơ sở C++ `pred_contribs`.",
            "- **Lưu trữ đĩa:** Toàn bộ 30 tensor có dấu `(20000, F, 6)` kiểu `float32` lưu thành file `.npy` tại `data/processed/t17_shap/shap_{slug}_{ds_slug}_seed{s}.npy`, kèm `sample_{ds_slug}_X.npy` và `sample_{ds_slug}_indices.parquet`.",
            "- **Công thức gộp qua `C = 6` lớp (`TARGET_CLASSES`)**:",
            "  - Mức mẫu × đặc trưng: `a[i, f] = (1/C) * sum_{c=0}^{C-1} |S[i, f, c]|`",
            "  - Mức toàn cục từng đặc trưng: `I[f] = (1/N) * sum_{i=1}^{N} a[i, f] = mean_{i, c}(|S[i, f, c]|)`",
            "  - Mức từng lớp: `I[f, c] = (1/N) * sum_{i=1}^{N} |S[i, f, c]|` (bảo toàn `I[f] = mean_c(I[f, c])`).",
            "- **Quy tắc gộp cột trùng (chuẩn bị cho T18–T21):** Theo tính cộng tính tuyến tính của giá trị Shapley, T18/T19/T21 phải **cộng giá trị SHAP có dấu trước khi lấy trị tuyệt đối**: `S_merged[i, G, c] = sum_{f in G} S[i, f, c]`, rồi mới áp `mean_{i, c}(|S_merged|)`. Các giá trị trong T17 là giá trị **thô chưa gộp cột trùng**; gộp 4 cặp trùng CIC sẽ thực hiện ở `SHOR-19/T18`.",
            f"- **Ghi chú XGBoost 5 seed:** Kiểm tra SHA-256 xác nhận 5 mô hình XGBoost `seed 42..46` trùng từng byte trên cả CIC (`identical={xgb_identical_check['CIC-IDS2017']}`) và LYCOS (`identical={xgb_identical_check['LYCOS-IDS2017']}`) do `subsample=1.0, colsample_bytree=1.0, tree_method='hist'` trên GPU mang tính tất định. Do đó `std=0.0` của XGBoost **không** được dùng làm bằng chứng về độ ổn định ngẫu nhiên.",
            "- File cấu hình dùng chung: `results/T17/shap_aggregation_convention.json`.",
            "",
            "## 3. Kiểm tra tính cộng tính (ACCEPTANCE 1)",
            "",
            f"Tất cả **`{int(add_df['additivity_pass'].sum())}/{len(add_df)}`** mô hình đều **PASS** kiểm tra cộng tính (`sum_f S[i, f, c] + expected_value[c] == raw_margin[i, c]`) cả trong `float64` (ngưỡng `< {ADDITIVITY_TOL_F64:.0e}`), sau lưu/nạp lại `float32 .npy` (ngưỡng `< {ADDITIVITY_TOL_F32:.0e}`), và đối chiếu xác suất `softmax` với tệp xác suất `T10–T12` (ngưỡng `< {PROBA_MATCH_TOL:.0e}`).",
            "",
            "| Mô hình | Bộ dữ liệu | Số seed PASS | Max |err| float64 | Max |err| float32 (.npy) | Max |Δproba| vs T10–T12 | Khớp argmax |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )

    for (m, ds), g in add_df.groupby(["model", "dataset"], sort=False):
        lines.append(
            f"| {m} | {ds} | {int(g['additivity_pass'].sum())}/{len(g)} | "
            f"{g['max_abs_err_f64'].astype(float).max():.3e} | {g['max_abs_err_f32'].astype(float).max():.3e} | "
            f"{g['max_proba_abs_diff'].astype(float).max():.3e} | {g['pred_agree_rate'].astype(float).min() * 100.0:.4f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Thời gian chạy và bộ nhớ (ACCEPTANCE 2)",
            "",
            "| Mô hình | Bộ dữ liệu | Tổng thời gian 5 seed (s) | Trung bình / seed (s) | Tốc độ (s / 1,000 mẫu) | RSS sau chạy max (MiB) | Peak RAM tiến trình (MiB) | Tổng dung lượng 5 file .npy (MiB) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for (m, ds), g in rt_df.groupby(["model", "dataset"], sort=False):
        lines.append(
            f"| {m} | {ds} | {g['dur_sec'].sum():.2f} | {g['dur_sec'].mean():.2f} | "
            f"{g['sec_per_1k_rows'].mean():.2f} | {g['rss_after_mb'].max():.2f} | "
            f"{g['peak_ram_mb'].max():.2f} | {g['npy_size_bytes'].sum() / (1024**2):.2f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Xem trước Top-5 đặc trưng thô (`mean(|SHAP|)`, chưa gộp cột trùng — phục vụ kiểm tra nhanh)",
            "",
            "> Lưu ý: Bảng xếp hạng chính thức sau khi **gộp 4 cặp cột trùng CIC** và đối chiếu với báo cáo (kèm gắn cờ 34 đặc trưng lỗi T07) thuộc phạm vi `SHOR-19/T18`.",
            "",
            "| Bộ dữ liệu | Mô hình | Top-1 | Top-2 | Top-3 | Top-4 | Top-5 |",
            "|---|---|---|---|---|---|---|",
        ]
    )

    for ds_name in ("CIC-IDS2017", "LYCOS-IDS2017"):
        for spec in MODEL_SPECS:
            m = spec["model"]
            sub = (
                summary_df[(summary_df["dataset"] == ds_name) & (summary_df["model"] == m)]
                .sort_values("mean_5seed", ascending=False)
                .head(5)
            )
            tops = [f"`{r['feature_name']}` ({r['mean_5seed']:.3f})" for _, r in sub.iterrows()]
            lines.append(f"| {ds_name} | {m} | " + " | ".join(tops) + " |")

    lines.append("")
    return "\n".join(lines)


def _generate_jira_comment(
    additivity_rows: list[dict[str, Any]],
    runtime_rows: list[dict[str, Any]],
    disk_info: dict[str, Any],
    total_dur_sec: float,
    overall_peak_ram_mb: float | str,
) -> str:
    add_df = pd.DataFrame(additivity_rows)
    rt_df = pd.DataFrame(runtime_rows)
    max_f64 = float(add_df["max_abs_err_f64"].astype(float).max())
    max_f32 = float(add_df["max_abs_err_f32"].astype(float).max())
    max_proba = float(add_df["max_proba_abs_diff"].astype(float).max())
    min_agree = float(add_df["pred_agree_rate"].astype(float).min()) * 100.0
    xgb_max_f64 = float(add_df.loc[add_df["model"] == "XGBoost", "max_abs_err_f64"].astype(float).max())
    lgb_max_f64 = float(add_df.loc[add_df["model"] == "LightGBM", "max_abs_err_f64"].astype(float).max())
    cb_max_f64 = float(add_df.loc[add_df["model"] == "CatBoost", "max_abs_err_f64"].astype(float).max())

    return "\n".join(
        [
            "### [SHOR-18 / T17] Kết quả tính TreeSHAP (3 mô hình Boosting × 2 bộ dữ liệu × 5 seed)",
            "",
            f"**Kết quả:** Đã lấy mẫu kiểm thử phân tầng `N = {SAMPLE_N:,}` cho mỗi bộ dữ liệu (`StratifiedShuffleSplit`, `random_state=42`, chỉ trên tập test T08, 0 rò rỉ) và chạy `shap.TreeExplainer` (`tree_path_dependent`, `model_output='raw'`, theo lô `batch_size={BATCH_SIZE:,}`) cho toàn bộ **30/30 mô hình** (`XGBoost`, `LightGBM ổn định`, `CatBoost lr=0.1` × 2 bộ × 5 seed `42..46`). Đã lưu 30 mảng SHAP có dấu `(20000, F, 6)` dạng `float32 .npy` tại `data/processed/t17_shap/` (`{disk_info['t17_shap_mb']:.2f} MiB`) và chốt quy ước gộp dùng chung cho T17–T21: `I[f] = mean_{{i,c}}(|S[i,f,c]|)` kèm quy tắc cộng có dấu trước khi lấy trị tuyệt đối cho các cột trùng ở T18–T21.",
            "",
            "**Artifact:** `results/T17/shap_aggregation_convention.json`, `results/T17/t17_additivity_audit.csv`, `results/T17/t17_runtime_memory_log.csv`, `results/T17/t17_global_importance_all_seeds.csv`, `results/T17/t17_global_importance_summary.csv`, `results/T17/t17_per_class_importance_seed42.csv`, `results/T17/t17_expected_values.json`, `results/T17/t17_sample_audit.json`, `results/T17/t17_report.md`, `results/T17/run_config.json`, `src/t17_treeshap.py`, `tests/test_t17_treeshap.py`; dữ liệu `.npy` cục bộ (không commit): `data/processed/t17_shap/` (nhánh `shor-18-treeshap`).",
            "",
            "**Checklist ACCEPTANCE:**",
            f"- AC1 (Kiểm tra tính cộng tính): **PASS** — `30/30` mô hình khớp `sum(SHAP) + expected_value == raw_margin`: max `|err|` float64 = `{max_f64:.3e}` (XGB `{xgb_max_f64:.3e}`, LGB `{lgb_max_f64:.3e}`, CB `{cb_max_f64:.3e}`), max `|err|` sau lưu/nạp `float32 .npy` = `{max_f32:.3e}`, đối chiếu `softmax` với xác suất `T10–T12` có max `|Δproba|` = `{max_proba:.3e}` và khớp nhãn `argmax` = `{min_agree:.4f}%` (`results/T17/t17_additivity_audit.csv`).",
            f"- AC2 (Ghi lại thời gian chạy và bộ nhớ): **PASS** — đã ghi đầy đủ theo từng mô hình/seed (`results/T17/t17_runtime_memory_log.csv`); tổng thời gian chạy TreeSHAP 30 mô hình = `{rt_df['dur_sec'].sum():.2f}s` (tổng toàn script `{total_dur_sec:.2f}s`), peak RAM tiến trình = `{overall_peak_ram_mb} MiB`.",
            "",
            "**Sai lệch:** Không phát sinh DISCREPANCY. Ghi chú kỹ thuật: 5 mô hình XGBoost `seed 42..46` trùng byte (tất định trên GPU với `subsample=1.0, colsample_bytree=1.0`), nên `std=0.0` của XGBoost không dùng làm bằng chứng ổn định ngẫu nhiên.",
            "",
            f"**Tài nguyên:** Tổng thời gian `{total_dur_sec:.2f}s`, peak RAM `{overall_peak_ram_mb} MiB`, đĩa `data/raw + data/processed = {disk_info['total_data_gb']:.3f} / {MAX_TOTAL_DATA_GB:.1f} GiB`, ổ `D:` còn trống `{disk_info['free_disk_d_gb']:.3f} GiB`.",
            "",
            "**Việc tiếp theo:** Chuyển `SHOR-18` sang `Done`, sau đó thực hiện `SHOR-19` (`T18` — Biểu đồ SHAP Beeswarm/Bar plot và bảng Top-10 có gộp 4 cặp cột trùng & gắn cờ đặc trưng lỗi T07).",
            "",
        ]
    )


def main() -> None:
    t_start = time.perf_counter()
    set_seed(SAMPLE_SEED)

    out_data_dir = PROJECT_ROOT / "data/processed/t17_shap"
    out_res_dir = PROJECT_ROOT / "results/T17"
    out_data_dir.mkdir(parents=True, exist_ok=True)
    out_res_dir.mkdir(parents=True, exist_ok=True)

    schema = json.loads((PROJECT_ROOT / "results/T05/feature_schema.json").read_text(encoding="utf-8"))
    bt_map = _load_boundary_tie_rids()
    cic_app_rids = _load_cic_appendix_rids()

    print(f"[T17] Building stratified test samples (N={SAMPLE_N:,}, seed={SAMPLE_SEED})...", flush=True)
    ds_infos: dict[str, dict[str, Any]] = {}
    sample_audits: dict[str, Any] = {}
    for ds_name, ds_slug, split_rel in DATASETS:
        info = build_stratified_test_sample(
            dataset_name=ds_name,
            ds_slug=ds_slug,
            schema_entry=schema[ds_name],
            split_path=PROJECT_ROOT / split_rel,
            boundary_tie_rids=bt_map[ds_name],
            cic_appendix_rids=cic_app_rids if ds_slug == "cic" else set(),
            out_dir=out_data_dir,
        )
        ds_infos[ds_name] = info
        sample_audits[ds_name] = {
            "dataset": ds_name,
            "ds_slug": ds_slug,
            "n_full_test": info["n_full_test"],
            "n_sample": info["n_sample"],
            "n_features": info["n_features"],
            "n_boundary_tie_in_sample": info["n_boundary_tie_in_sample"],
            "n_appendix_h1_in_sample": info["n_appendix_h1_in_sample"],
            "class_audit": info["class_audit"],
            "artifacts": info["artifacts"],
        }
        print(
            f"  [{ds_name}] n_test={info['n_full_test']:,} -> n_sample={info['n_sample']:,}, "
            f"n_feat={info['n_features']}, btie={info['n_boundary_tie_in_sample']}, "
            f"app_h1={info['n_appendix_h1_in_sample']}",
            flush=True,
        )

    additivity_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    all_seed_imp_rows: list[dict[str, Any]] = []
    per_class_seed42_rows: list[dict[str, Any]] = []
    expected_values_map: dict[str, Any] = {}
    npy_manifest: dict[str, Any] = {}
    xgb_hashes_by_ds: dict[str, set[str]] = {"CIC-IDS2017": set(), "LYCOS-IDS2017": set()}

    print(f"[T17] Running shap.TreeExplainer (batch_size={BATCH_SIZE}) for 30 models...", flush=True)
    for ds_name, ds_slug, _ in DATASETS:
        ds_info = ds_infos[ds_name]
        feature_cols: list[str] = ds_info["feature_cols"]
        for spec in MODEL_SPECS:
            for seed in SEEDS:
                res = _compute_single_model_shap(spec, ds_info, seed, out_data_dir)
                if spec["model"] == "XGBoost":
                    xgb_hashes_by_ds[ds_name].add(res["model_sha256"])

                key = f"{res['slug']}_{res['ds_slug']}_seed{seed}"
                expected_values_map[key] = {
                    "model": res["model"],
                    "dataset": res["dataset"],
                    "seed": seed,
                    "classes": list(TARGET_CLASSES),
                    "expected_value": res["expected_value"],
                    "model_sha256": res["model_sha256"],
                    "npy_path": res["npy_path"],
                    "npy_sha256": res["npy_sha256"],
                }
                npy_manifest[key] = {
                    "path": res["npy_path"],
                    "sha256": res["npy_sha256"],
                    "size_bytes": res["npy_size_bytes"],
                    "shape": [res["n_samples"], res["n_features"], res["n_classes"]],
                    "dtype": "float32",
                }

                additivity_rows.append(
                    {
                        "model": res["model"],
                        "dataset": res["dataset"],
                        "seed": seed,
                        "source_ticket": res["source_ticket"],
                        "model_sha256_8": res["model_sha256"][:8],
                        "npy_sha256_8": res["npy_sha256"][:8],
                        "n_samples": res["n_samples"],
                        "n_features": res["n_features"],
                        "n_classes": res["n_classes"],
                        "max_abs_err_f64": float(res["max_abs_err_f64"]),
                        "mean_abs_err_f64": float(res["mean_abs_err_f64"]),
                        "max_rel_err_f64": float(res["max_rel_err_f64"]),
                        "max_abs_err_f32": float(res["max_abs_err_f32"]),
                        "mean_abs_err_f32": float(res["mean_abs_err_f32"]),
                        "p99_abs_err_f32": float(res["p99_abs_err_f32"]),
                        "max_proba_abs_diff": float(res["max_proba_abs_diff"]),
                        "pred_agree_rate": float(res["pred_agree_rate"]),
                        "additivity_pass": res["additivity_pass"],
                    }
                )

                runtime_rows.append(
                    {
                        "model": res["model"],
                        "dataset": res["dataset"],
                        "seed": seed,
                        "n_samples": res["n_samples"],
                        "n_features": res["n_features"],
                        "batch_size": res["batch_size"],
                        "n_batches": res["n_batches"],
                        "dur_sec": res["dur_sec"],
                        "sec_per_1k_rows": res["sec_per_1k_rows"],
                        "rss_before_mb": res["rss_before_mb"],
                        "rss_after_mb": res["rss_after_mb"],
                        "peak_ram_mb": res["peak_ram_mb"],
                        "npy_size_bytes": res["npy_size_bytes"],
                        "npy_size_mb": round(res["npy_size_bytes"] / (1024**2), 3),
                    }
                )

                global_feat: np.ndarray = res["global_feat"]
                total_imp = float(global_feat.sum())
                order = np.argsort(-global_feat, kind="mergesort")
                ranks = np.empty_like(order)
                ranks[order] = np.arange(1, len(feature_cols) + 1)
                for f_idx, fname in enumerate(feature_cols):
                    val = float(global_feat[f_idx])
                    all_seed_imp_rows.append(
                        {
                            "dataset": ds_name,
                            "model": res["model"],
                            "seed": seed,
                            "feature_idx": f_idx,
                            "feature_name": fname,
                            "mean_abs_shap": val,
                            "share_pct": (val / total_imp * 100.0) if total_imp > 0.0 else 0.0,
                            "rank": int(ranks[f_idx]),
                        }
                    )

                if seed == 42:
                    per_class_feat: np.ndarray = res["per_class_feat"]
                    for f_idx, fname in enumerate(feature_cols):
                        row_pc: dict[str, Any] = {
                            "dataset": ds_name,
                            "model": res["model"],
                            "seed": seed,
                            "feature_idx": f_idx,
                            "feature_name": fname,
                            "mean_abs_shap_macro": float(global_feat[f_idx]),
                        }
                        for cid, cname in enumerate(TARGET_CLASSES):
                            row_pc[f"class_{cid}_{cname}"] = float(per_class_feat[f_idx, cid])
                        per_class_seed42_rows.append(row_pc)

    # Summarize 5-seed global importance per (dataset, model, feature)
    all_seed_df = pd.DataFrame(all_seed_imp_rows)
    summary_rows: list[dict[str, Any]] = []
    for (ds_name, model_name), grp in all_seed_df.groupby(["dataset", "model"], sort=False):
        piv = grp.pivot(index=["feature_idx", "feature_name"], columns="seed", values="mean_abs_shap")
        mean_vals = piv.mean(axis=1)
        std_vals = piv.std(axis=1, ddof=1)
        seed42_vals = piv[42]
        tot_mean = float(mean_vals.sum())
        tot_s42 = float(seed42_vals.sum())
        rank_mean = mean_vals.rank(ascending=False, method="min").astype(int)
        rank_s42 = seed42_vals.rank(ascending=False, method="min").astype(int)
        for (f_idx, fname) in piv.index:
            m_val = float(mean_vals.loc[(f_idx, fname)])
            s_val = float(std_vals.loc[(f_idx, fname)])
            s42_val = float(seed42_vals.loc[(f_idx, fname)])
            summary_rows.append(
                {
                    "dataset": ds_name,
                    "model": model_name,
                    "feature_idx": int(f_idx),
                    "feature_name": str(fname),
                    "seed42_mean_abs_shap": s42_val,
                    "seed42_share_pct": (s42_val / tot_s42 * 100.0) if tot_s42 > 0.0 else 0.0,
                    "rank_seed42": int(rank_s42.loc[(f_idx, fname)]),
                    "mean_5seed": m_val,
                    "std_5seed": s_val,
                    "mean_5seed_share_pct": (m_val / tot_mean * 100.0) if tot_mean > 0.0 else 0.0,
                    "rank_mean_5seed": int(rank_mean.loc[(f_idx, fname)]),
                }
            )
    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["dataset", "model", "rank_mean_5seed", "feature_idx"]
    )

    # Disk budget verification
    raw_bytes = get_dir_size_bytes(PROJECT_ROOT / "data/raw")
    proc_bytes = get_dir_size_bytes(PROJECT_ROOT / "data/processed")
    t17_bytes = get_dir_size_bytes(out_data_dir)
    total_data_gb = round((raw_bytes + proc_bytes) / (1024**3), 3)
    free_disk_d_gb = get_free_gb(PROJECT_ROOT)
    disk_info = {
        "raw_gb": round(raw_bytes / (1024**3), 3),
        "processed_gb": round(proc_bytes / (1024**3), 3),
        "total_data_gb": total_data_gb,
        "max_total_data_gb": MAX_TOTAL_DATA_GB,
        "t17_shap_mb": round(t17_bytes / (1024**2), 2),
        "free_disk_d_gb": free_disk_d_gb,
        "min_free_disk_gb": MIN_FREE_DISK_GB,
        "disk_budget_ok": bool(total_data_gb <= MAX_TOTAL_DATA_GB and free_disk_d_gb >= MIN_FREE_DISK_GB),
    }

    total_dur_sec = round(time.perf_counter() - t_start, 2)
    overall_peak_ram_mb = get_peak_ram_mb()
    xgb_identical_check = {ds: (len(hashes) == 1) for ds, hashes in xgb_hashes_by_ds.items()}

    # Write results/T17/ artifacts
    conv_path = out_res_dir / "shap_aggregation_convention.json"
    conv_path.write_text(json.dumps(AGGREGATION_CONVENTION, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    add_path = out_res_dir / "t17_additivity_audit.csv"
    _write_csv(add_path, list(additivity_rows[0].keys()), additivity_rows)

    rt_path = out_res_dir / "t17_runtime_memory_log.csv"
    _write_csv(rt_path, list(runtime_rows[0].keys()), runtime_rows)

    all_imp_path = out_res_dir / "t17_global_importance_all_seeds.csv"
    all_seed_df.to_csv(all_imp_path, index=False, encoding="utf-8")

    sum_imp_path = out_res_dir / "t17_global_importance_summary.csv"
    summary_df.to_csv(sum_imp_path, index=False, encoding="utf-8")

    pc_imp_path = out_res_dir / "t17_per_class_importance_seed42.csv"
    pd.DataFrame(per_class_seed42_rows).to_csv(pc_imp_path, index=False, encoding="utf-8")

    ev_path = out_res_dir / "t17_expected_values.json"
    ev_path.write_text(json.dumps(expected_values_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    sa_path = out_res_dir / "t17_sample_audit.json"
    sa_path.write_text(json.dumps(sample_audits, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report_text = _generate_report(
        sample_audits=sample_audits,
        additivity_rows=additivity_rows,
        runtime_rows=runtime_rows,
        summary_df=summary_df,
        disk_info=disk_info,
        total_dur_sec=total_dur_sec,
        overall_peak_ram_mb=overall_peak_ram_mb,
        xgb_identical_check=xgb_identical_check,
    )
    report_path = out_res_dir / "t17_report.md"
    report_path.write_text(report_text, encoding="utf-8")

    jira_text = _generate_jira_comment(
        additivity_rows=additivity_rows,
        runtime_rows=runtime_rows,
        disk_info=disk_info,
        total_dur_sec=total_dur_sec,
        overall_peak_ram_mb=overall_peak_ram_mb,
    )
    jira_path = out_res_dir / "jira_done_comment.md"
    jira_path.write_text(jira_text, encoding="utf-8")

    result_artifacts = {
        p.name: {
            "path": p.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": sha256_file(p),
            "size_bytes": p.stat().st_size,
        }
        for p in (
            conv_path,
            add_path,
            rt_path,
            all_imp_path,
            sum_imp_path,
            pc_imp_path,
            ev_path,
            sa_path,
            report_path,
            jira_path,
        )
    }

    save_run_config(
        output_dir=out_res_dir,
        ticket="SHOR-18/T17",
        seed=list(SEEDS),
        params={
            "sample_n": SAMPLE_N,
            "sample_seed": SAMPLE_SEED,
            "batch_size": BATCH_SIZE,
            "explainer": "shap.TreeExplainer (XGBoost/LightGBM) + CatBoost native TreeSHAP shap_calc_type='Exact'",
    "explainer_compatibility_note": (
        "In shap 0.54.1 (_tree.py:591-604), shap.TreeExplainer delegates directly to each library's C++ TreeSHAP engine "
        "(XGBoost pred_contribs, LightGBM pred_contrib, CatBoost get_feature_importance(fstr_type='ShapValues')). "
        "For CatBoost 1.2.10, omitting shap_calc_type defaults to 'Regular' which violates exact additivity by up to "
        "7.04e-2 on ~10% of rows; invoking the exact same C++ TreeSHAP call with shap_calc_type='Exact' restores "
        "machine-precision additivity (~1e-14). For XGBoost, expected_value is read after shap_values() so it reflects "
        "XGBoost's C++ pred_contribs base margin."
    ),
            "feature_perturbation": "tree_path_dependent",
            "model_output": "raw",
            "additivity_tol_f64": ADDITIVITY_TOL_F64,
            "additivity_tol_f32": ADDITIVITY_TOL_F32,
            "proba_match_tol": PROBA_MATCH_TOL,
            "models": [s["model"] for s in MODEL_SPECS],
            "datasets": [d[0] for d in DATASETS],
        },
        extra={
            "aggregation_convention": AGGREGATION_CONVENTION,
            "xgb_models_byte_identical_across_seeds": xgb_identical_check,
            "total_dur_sec": total_dur_sec,
            "overall_peak_ram_mb": overall_peak_ram_mb,
            "disk_info": disk_info,
            "n_models_computed": len(additivity_rows),
            "n_models_additivity_pass": int(sum(1 for r in additivity_rows if r["additivity_pass"])),
            "result_artifacts": result_artifacts,
            "npy_manifest": npy_manifest,
        },
    )

    print(
        f"[T17] DONE: 30/30 models additivity PASS | total_dur={total_dur_sec:.2f}s | "
        f"peak_ram={overall_peak_ram_mb} MiB | data={disk_info['total_data_gb']:.3f}/{MAX_TOTAL_DATA_GB} GiB | "
        f"D_free={disk_info['free_disk_d_gb']:.3f} GiB",
        flush=True,
    )
    if not disk_info["disk_budget_ok"]:
        raise RuntimeError(f"Disk budget violated: {disk_info}")


if __name__ == "__main__":
    main()
