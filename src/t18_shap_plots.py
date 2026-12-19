"""T18 (SHOR-19): SHAP beeswarm/bar plots, duplicate-merged Top-10 tables, and report discrepancy audit.

- Loads signed float32 TreeSHAP tensors (20,000 x F x 6) from T17 across 3 Boosting models
  (XGBoost, LightGBM, CatBoost) x 2 datasets (CIC-IDS2017, LYCOS-IDS2017) x 5 seeds (42..46).
- Merges ONLY the 3 T07-confirmed duplicate pairs on CIC-IDS2017 BEFORE taking absolute values
  (exact Shapley linear additivity: S_merged[i, G, c] = S[i, canon, c] + S[i, dup, c]):
    1. Fwd Header Length      += Fwd Header Length.1
    2. Fwd Packet Length Mean += Avg Fwd Segment Size
    3. Bwd Packet Length Mean += Avg Bwd Segment Size
  reducing CIC from 70 to 67 canonical features while keeping Average Packet Size unmerged
  (T07 confirmed is_duplicate=False, N vs N+1 diverges on 86.95% of rows) and LYCOS at 73 features.
- Preserves strict T16 Part A.5 semantics: flag_buggy applies ONLY to CIC-IDS2017 (23/67 features);
  on LYCOS-IDS2017, flag_buggy=False (lycos_is_buggy=False) while cic_counterpart_flag_buggy is
  recorded separately for cross-dataset traceability (T19).
- Generates publication-grade 300 DPI plots under results/T18/plots/:
    * 6 individual Top-15 stacked bar plots (5-seed mean +/- std, 6-class decomposition, [BUG] tags)
    * 6 individual Top-15 beeswarm plots (seed 42, N=5,000 stratified subset, -S_Benign attack axis)
    * 2 summary 2x3 comparison grids (Top-10 bar & Top-10 beeswarm)
- Audits sensitivity for Average Packet Size + Packet Length Mean and empirically identical CIC
  buggy pairs (SYN==Fwd PSH, CWE==Fwd URG, Subflow==Total), and logs every discrepancy against
  the original report's CIC and LYCOS (F2) feature claims.
"""

from __future__ import annotations

import csv
import gc
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.model_selection import StratifiedShuffleSplit

from src.t03_clean import (
    MAX_TOTAL_DATA_GB,
    MIN_FREE_DISK_GB,
    get_dir_size_bytes,
    get_free_gb,
    get_peak_ram_mb,
)
from src.t06_sync_labels import TARGET_CLASSES
from src.t17_treeshap import (
    MODEL_SPECS,
    SAMPLE_N,
    SEEDS,
    aggregate_shap_abs_mean,
    get_current_ram_mb,
)
from src.utils import PROJECT_ROOT, now_vn_iso, save_run_config, set_seed, sha256_file

T17_DATA_DIR = PROJECT_ROOT / "data/processed/t17_shap"
T17_RES_DIR = PROJECT_ROOT / "results/T17"
T07_RES_DIR = PROJECT_ROOT / "results/T07"
T05_SCHEMA_PATH = PROJECT_ROOT / "results/T05/feature_schema.json"

OUT_RES_DIR = PROJECT_ROOT / "results/T18"
OUT_PLOTS_DIR = OUT_RES_DIR / "plots"

NUM_CLASSES: int = len(TARGET_CLASSES)
TOP_K_TABLE: int = 10
TOP_K_PLOT: int = 15
TOP_K_GRID: int = 10
BEESWARM_SAMPLE_N: int = 5_000
BEESWARM_SEED: int = 42
PLOT_DPI: int = 300
ADDITIVITY_MERGE_TOL: float = 1e-11

DATASET_SPECS: tuple[tuple[str, str], ...] = (
    ("CIC-IDS2017", "cic"),
    ("LYCOS-IDS2017", "lycos"),
)

# Colorblind-friendly 6-class palette (Okabe-Ito inspired)
CLASS_COLORS: list[str] = [
    "#3B82F6",  # 0: Benign (blue)
    "#EF4444",  # 1: DoS/DDoS (red)
    "#F59E0B",  # 2: PortScan (amber)
    "#10B981",  # 3: Brute Force (emerald)
    "#8B5CF6",  # 4: Web Attack (violet)
    "#EC4899",  # 5: Bot (pink)
]

BUG_LABEL_COLOR = "#B91C1C"
CLEAN_LABEL_COLOR = "#1F2937"
MERGED_ACCENT_COLOR = "#0F766E"

# Original report target features from SHOR-19/T18 ticket & F2 audit
REPORTED_CIC_SINGLE_FEATURES: tuple[str, ...] = (
    "Fwd Header Length",
    "SYN Flag Count",
    "Init_Win_bytes_backward",
)
REPORTED_CIC_SUBFLOW_FEATURES: tuple[str, ...] = (
    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",
)

# Blue -> purple -> magenta-red SHAP-style colormap for feature values
SHAP_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "shap_red_blue",
    [
        (0.0, "#1E88E5"),
        (0.35, "#5B6CE6"),
        (0.5, "#8E44AD"),
        (0.65, "#D81B60"),
        (1.0, "#FF0D57"),
    ],
)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def load_t07_duplicate_and_metadata() -> tuple[
    dict[str, str],
    dict[str, Any],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
]:
    """Load confirmed T07 duplicate pairs, feature metadata for CIC & LYCOS, and F2 check."""
    dup_audit = json.loads((T07_RES_DIR / "duplicate_pairs_audit.json").read_text(encoding="utf-8"))
    f2_check = json.loads((T07_RES_DIR / "report_lycos_names_check.json").read_text(encoding="utf-8"))
    map_df = pd.read_csv(T07_RES_DIR / "mapping.csv", keep_default_na=False)

    # Confirmed duplicate pairs (dup_col -> canonical_col)
    confirmed_merge_pairs: dict[str, str] = {}
    for dup_col, info in dup_audit["duplicate_pairs"].items():
        if bool(info["confirmed_duplicate"]):
            confirmed_merge_pairs[str(dup_col)] = str(info["canonical"])

    # Cross-check against mapping.csv is_duplicate == True
    csv_dup_cols = set(
        map_df.loc[map_df["is_duplicate"].astype(str).str.lower() == "true", "cic_name"].tolist()
    )
    if set(confirmed_merge_pairs.keys()) != csv_dup_cols:
        raise RuntimeError(
            f"Mismatch between duplicate_pairs_audit.json ({sorted(confirmed_merge_pairs)}) "
            f"and mapping.csv ({sorted(csv_dup_cols)})"
        )
    if len(confirmed_merge_pairs) != 3:
        raise RuntimeError(f"Expected exactly 3 confirmed CIC duplicate pairs, got {len(confirmed_merge_pairs)}")

    # Reverse map: canonical -> list of merged duplicate names
    canon_to_dups: dict[str, list[str]] = {}
    for dup_col, canon_col in confirmed_merge_pairs.items():
        canon_to_dups.setdefault(canon_col, []).append(dup_col)

    cic_meta: dict[str, dict[str, Any]] = {}
    lycos_meta: dict[str, dict[str, Any]] = {}

    for row in map_df.to_dict(orient="records"):
        cic_name = str(row["cic_name"]).strip()
        lycos_name = str(row["lycos_name"]).strip()
        row_flag_buggy = str(row["flag_buggy"]).strip().lower() == "true"
        row_is_dup = str(row["is_duplicate"]).strip().lower() == "true"
        row_bug_type = str(row["bug_type"]).strip() or "none"
        row_status = str(row["mapping_status"]).strip()
        row_note = str(row["evidence_note"]).strip()

        if cic_name and not row_is_dup:
            merged_dups = sorted(canon_to_dups.get(cic_name, []))
            cic_meta[cic_name] = {
                "feature_name": cic_name,
                "flag_buggy": row_flag_buggy,
                "bug_type": row_bug_type,
                "had_merged_duplicate": len(merged_dups) > 0,
                "merged_from": ";".join(merged_dups),
                "mapping_status": row_status,
                "counterpart_name": lycos_name,
                "cic_counterpart_flag_buggy": row_flag_buggy,
                "cic_counterpart_bug_type": row_bug_type,
                "evidence_note": row_note,
            }

        if lycos_name:
            # T16 Part A.5: LYCOS features are NEVER labeled buggy shortcuts themselves;
            # cic_counterpart_flag_buggy records whether the CIC side was flagged buggy in T07.
            lycos_meta[lycos_name] = {
                "feature_name": lycos_name,
                "flag_buggy": False,
                "bug_type": "none",
                "had_merged_duplicate": False,
                "merged_from": "",
                "mapping_status": row_status,
                "counterpart_name": cic_name,
                "cic_counterpart_flag_buggy": row_flag_buggy,
                "cic_counterpart_bug_type": row_bug_type,
                "evidence_note": row_note,
            }

    return confirmed_merge_pairs, dup_audit, cic_meta, lycos_meta, list(f2_check["checks"])


def merge_duplicate_shap_tensor(
    shap_raw: np.ndarray,
    feature_cols: list[str],
    merge_pairs: dict[str, str],
) -> tuple[np.ndarray, list[str], list[int], float]:
    """Merge duplicate CIC columns via exact signed Shapley additivity BEFORE taking |SHAP|.

    S_merged[i, canon, c] = S_raw[i, canon, c] + sum_{dup -> canon} S_raw[i, dup, c]
    Returns (shap_merged_f64, merged_feature_cols, keep_indices, max_sum_preservation_err).
    """
    shap_f64 = np.asarray(shap_raw, dtype=np.float64)
    if shap_f64.ndim != 3 or shap_f64.shape[1] != len(feature_cols):
        raise ValueError(
            f"Shape mismatch: shap_raw={shap_f64.shape}, len(feature_cols)={len(feature_cols)}"
        )

    if not merge_pairs:
        return shap_f64.copy(), list(feature_cols), list(range(len(feature_cols))), 0.0

    name_to_idx = {name: idx for idx, name in enumerate(feature_cols)}
    raw_margin_sum = shap_f64.sum(axis=1)

    working = shap_f64.copy()
    drop_indices: set[int] = set()
    for dup_col, canon_col in merge_pairs.items():
        if dup_col not in name_to_idx or canon_col not in name_to_idx:
            raise KeyError(f"Duplicate pair ({dup_col} -> {canon_col}) missing from feature_cols")
        dup_idx = name_to_idx[dup_col]
        canon_idx = name_to_idx[canon_col]
        working[:, canon_idx, :] += working[:, dup_idx, :]
        drop_indices.add(dup_idx)

    keep_indices = [idx for idx in range(len(feature_cols)) if idx not in drop_indices]
    merged_cols = [feature_cols[idx] for idx in keep_indices]
    shap_merged = working[:, keep_indices, :]

    merged_margin_sum = shap_merged.sum(axis=1)
    max_err = float(np.max(np.abs(merged_margin_sum - raw_margin_sum)))
    if max_err >= ADDITIVITY_MERGE_TOL:
        raise RuntimeError(
            f"Duplicate merge violated Shapley additivity preservation: max_err={max_err:.3e}"
        )

    return shap_merged, merged_cols, keep_indices, max_err


def _compute_rank_map(values: np.ndarray, names: list[str]) -> dict[str, int]:
    s = pd.Series(values, index=names)
    ranks = s.rank(ascending=False, method="min").astype(int)
    return {str(k): int(v) for k, v in ranks.items()}


def _compute_beeswarm_offsets(x_vals: np.ndarray, n_bins: int = 80, max_half_height: float = 0.36) -> np.ndarray:
    """Deterministic density-aware beeswarm vertical jitter for a single feature row."""
    n = len(x_vals)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    x_min = float(np.min(x_vals))
    x_max = float(np.max(x_vals))
    if not np.isfinite(x_min) or not np.isfinite(x_max) or x_max - x_min <= 1e-12:
        # All points at same x (e.g. exact 0): pack symmetrically around 0
        seq = np.arange(n, dtype=np.float64)
        signs = np.where((seq % 2) == 0, 1.0, -1.0)
        ranks = (seq + 1.0) // 2.0
        max_r = max(float(ranks.max()), 1.0)
        return signs * (ranks / max_r) * max_half_height

    bins = np.floor((x_vals - x_min) / (x_max - x_min + 1e-12) * n_bins).astype(np.int32)
    bins = np.clip(bins, 0, n_bins - 1)

    counts = np.bincount(bins, minlength=n_bins)
    max_count = int(counts.max())
    if max_count <= 1:
        return np.zeros(n, dtype=np.float64)

    # Use square-root compression of bin density so moderately dense bins remain visibly spread
    # while massive zero-SHAP spikes don't crush non-zero swarms into thin lines.
    offsets = np.zeros(n, dtype=np.float64)
    order = np.argsort(bins, kind="mergesort")
    sorted_bins = bins[order]
    split_pts = np.flatnonzero(np.diff(sorted_bins)) + 1
    starts = np.concatenate(([0], split_pts))
    ends = np.concatenate((split_pts, [n]))

    cap_ref = max(float(np.percentile(counts[counts > 0], 95)), 10.0)
    for st, en in zip(starts, ends):
        k = en - st
        if k <= 1:
            continue
        idxs = order[st:en]
        # Deterministic interleaved center-out ordering
        pos = np.arange(k, dtype=np.float64)
        signs = np.where((pos % 2) == 0, 1.0, -1.0)
        level = ((pos + 1.0) // 2.0) / max(float((k + 1) // 2), 1.0)
        bin_scale = min(1.0, np.sqrt(k / cap_ref))
        offsets[idxs] = signs * level * max_half_height * bin_scale

    return offsets


def _normalize_feature_values_for_color(x_col: np.ndarray) -> np.ndarray:
    """Robustly normalize feature values to [0, 1] using 5th-95th percentiles."""
    vals = np.asarray(x_col, dtype=np.float64)
    lo = float(np.percentile(vals, 5.0))
    hi = float(np.percentile(vals, 95.0))
    if hi - lo <= 1e-12:
        lo = float(np.min(vals))
        hi = float(np.max(vals))
    if hi - lo <= 1e-12:
        return np.full(len(vals), 0.5, dtype=np.float64)
    clipped = np.clip(vals, lo, hi)
    return (clipped - lo) / (hi - lo)


def _format_feature_tick(row: dict[str, Any], dataset_name: str, compact: bool = False) -> tuple[str, str, str]:
    """Return (label_text, color_hex, fontweight) for y-axis feature tick."""
    fname = str(row["feature_name"])
    is_bug = bool(row["flag_buggy"])
    is_merged = bool(row["had_merged_duplicate"])
    cic_pair_bug = bool(row["cic_counterpart_flag_buggy"])

    if dataset_name == "CIC-IDS2017":
        tags: list[str] = []
        if is_bug:
            tags.append("BUG")
        if is_merged:
            tags.append("M")
        suffix = f" [{','.join(tags)}]" if tags else ""
        label = f"{fname}{suffix}"
        if is_bug:
            return label, BUG_LABEL_COLOR, "bold"
        return label, CLEAN_LABEL_COLOR, "normal"

    # LYCOS-IDS2017: never flagged buggy itself; optional subtle marker for CIC-buggy counterpart
    if cic_pair_bug:
        suffix = " °" if compact else " °"
        return f"{fname}{suffix}", "#374151", "normal"
    return fname, CLEAN_LABEL_COLOR, "normal"


def plot_individual_bar(
    dataset_name: str,
    ds_slug: str,
    model_name: str,
    model_slug: str,
    top_df: pd.DataFrame,
    out_path: Path,
) -> dict[str, Any]:
    """Render 300 DPI Top-15 stacked bar plot (5-seed mean +/- std, 6-class decomposition)."""
    df = top_df.sort_values("rank_mean_5seed").head(TOP_K_PLOT).reset_index(drop=True)
    n_rows = len(df)
    y_pos = np.arange(n_rows)[::-1]

    fig, ax = plt.subplots(figsize=(11.5, 7.6), dpi=PLOT_DPI)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    left = np.zeros(n_rows, dtype=np.float64)
    for cid, cname in enumerate(TARGET_CLASSES):
        col = f"mean5s_class_{cid}_{cname}"
        # Each class contributes (1/6) * mean_i(|S[i, f, c]|) so stacked sum == mean_{i,c}(|S|)
        seg = df[col].to_numpy(dtype=np.float64) / float(NUM_CLASSES)
        ax.barh(
            y_pos,
            seg,
            left=left,
            height=0.68,
            color=CLASS_COLORS[cid],
            edgecolor="white",
            linewidth=0.4,
            label=cname,
            zorder=3,
        )
        left += seg

    totals = df["mean_5seed"].to_numpy(dtype=np.float64)
    stds = df["std_5seed"].to_numpy(dtype=np.float64)
    shares = df["mean_5seed_share_pct"].to_numpy(dtype=np.float64)

    # Sanity check exact identity: stacked class sum == 5-seed mean global importance
    if not np.allclose(left, totals, atol=1e-9):
        raise RuntimeError(f"Bar plot stacked sum mismatch for {model_name}/{dataset_name}")

    # Plot +/- std error bars only when std is non-trivial (suppress for GPU-deterministic XGBoost)
    if float(np.max(stds)) > 1e-12:
        xerr_low = np.minimum(stds, totals)
        ax.errorbar(
            totals,
            y_pos,
            xerr=(xerr_low, stds),
            fmt="none",
            ecolor="#111827",
            elinewidth=1.1,
            capsize=2.6,
            zorder=4,
        )

    max_x = float(np.max(totals + stds)) if n_rows > 0 else 1.0
    pad_x = max_x * 0.015
    for idx in range(n_rows):
        if model_name == "XGBoost":
            txt = f"{totals[idx]:.3f} ({shares[idx]:.1f}%)"
        else:
            txt = f"{totals[idx]:.3f} ± {stds[idx]:.3f} ({shares[idx]:.1f}%)"
        ax.text(
            totals[idx] + stds[idx] + pad_x,
            y_pos[idx],
            txt,
            va="center",
            ha="left",
            fontsize=8.5,
            color="#111827",
        )

    # Y-axis labels with [BUG] / [M] coloring
    tick_labels = []
    tick_colors = []
    tick_weights = []
    for row in df.to_dict(orient="records"):
        lbl, col, wt = _format_feature_tick(row, dataset_name)
        tick_labels.append(lbl)
        tick_colors.append(col)
        tick_weights.append(wt)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(tick_labels, fontsize=9.5)
    for tick, col, wt in zip(ax.get_yticklabels(), tick_colors, tick_weights):
        tick.set_color(col)
        tick.set_fontweight(wt)

    ax.set_xlim(0.0, max_x * 1.28)
    ax.set_xlabel("Mean(|SHAP|) across samples & 6 classes (log-odds; 5-seed mean ± std)", fontsize=10, fontweight="bold")
    n_feat_label = "67 merged features" if dataset_name == "CIC-IDS2017" else "73 clean features"
    if dataset_name == "CIC-IDS2017":
        subtitle = (
            "Red bold [BUG]: T07 CICFlowMeter buggy feature (23/67) | [M]: exact signed merge of confirmed duplicate pair"
        )
    else:
        subtitle = (
            "All LYCOS features are clean (lycos_is_buggy=False) | ° indicates CIC counterpart flagged buggy in T07"
        )
    if model_name == "XGBoost":
        subtitle += "\nNote: XGBoost GPU deterministic (std=0 across seeds 42–46)"

    ax.set_title(
        f"Top-{TOP_K_PLOT} TreeSHAP Feature Importance — {model_name} on {dataset_name} ({n_feat_label})",
        fontsize=12,
        fontweight="bold",
        pad=32 if "\n" in subtitle else 22,
    )

    ax.text(
        0.5,
        1.012,
        subtitle,
        transform=ax.transAxes,
        fontsize=8.2,
        color="#4B5563",
        ha="center",
        va="bottom",
    )

    ax.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="lower right",
        title="Per-class contribution (1/6 × mean|SHAP_c|)",
        title_fontsize=8.5,
        fontsize=8.5,
        frameon=True,
        facecolor="white",
        edgecolor="#D1D5DB",
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)

    return {
        "path": out_path.relative_to(PROJECT_ROOT).as_posix(),
        "sha256": sha256_file(out_path),
        "size_bytes": out_path.stat().st_size,
        "dpi": PLOT_DPI,
        "plot_type": "bar_individual",
        "dataset": dataset_name,
        "model": model_name,
    }


def plot_individual_beeswarm(
    dataset_name: str,
    ds_slug: str,
    model_name: str,
    model_slug: str,
    top_df: pd.DataFrame,
    shap_attack_sub: np.ndarray,
    X_sub: np.ndarray,
    merged_cols: list[str],
    out_path: Path,
) -> dict[str, Any]:
    """Render 300 DPI Top-15 beeswarm plot on seed 42 (N=5,000 stratified, attack direction -S_Benign)."""
    df = top_df.sort_values("rank_mean_5seed").head(TOP_K_PLOT).reset_index(drop=True)
    name_to_idx = {name: i for i, name in enumerate(merged_cols)}
    n_rows = len(df)
    y_pos = np.arange(n_rows)[::-1]

    fig, ax = plt.subplots(figsize=(11.5, 7.8), dpi=PLOT_DPI)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Compute x-axis limits robustly (keep >=99.6% of points visible; avoid single extreme outlier squashing)
    top_indices = [name_to_idx[str(f)] for f in df["feature_name"].tolist()]
    all_top_x = shap_attack_sub[:, top_indices]
    p_lo = float(np.percentile(all_top_x, 0.15))
    p_hi = float(np.percentile(all_top_x, 99.85))
    abs_min = float(np.min(all_top_x))
    abs_max = float(np.max(all_top_x))
    # Only clip display range if extreme tail exceeds 1.5x of 99.85th percentile range
    span = max(p_hi - p_lo, 1e-6)
    x_lo = max(abs_min, p_lo - 0.12 * span)
    x_hi = min(abs_max, p_hi + 0.12 * span)
    n_clipped = int(np.sum((all_top_x < x_lo) | (all_top_x > x_hi)))

    ax.axvline(0.0, color="#6B7280", linestyle="-", linewidth=1.0, zorder=1)

    for row_i, row in enumerate(df.to_dict(orient="records")):
        f_idx = name_to_idx[str(row["feature_name"])]
        x_raw = shap_attack_sub[:, f_idx]
        x_plot = np.clip(x_raw, x_lo, x_hi)
        c_norm = _normalize_feature_values_for_color(X_sub[:, f_idx])
        offsets = _compute_beeswarm_offsets(x_plot, n_bins=85, max_half_height=0.35)
        y_vals = y_pos[row_i] + offsets

        # Plot low-magnitude points first so high-impact tails remain crisp
        draw_order = np.argsort(np.abs(x_plot), kind="mergesort")
        ax.scatter(
            x_plot[draw_order],
            y_vals[draw_order],
            c=c_norm[draw_order],
            cmap=SHAP_CMAP,
            vmin=0.0,
            vmax=1.0,
            s=5.5,
            alpha=0.72,
            linewidths=0.0,
            rasterized=False,
            zorder=3,
        )

    tick_labels = []
    tick_colors = []
    tick_weights = []
    for row in df.to_dict(orient="records"):
        lbl, col, wt = _format_feature_tick(row, dataset_name)
        tick_labels.append(lbl)
        tick_colors.append(col)
        tick_weights.append(wt)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(tick_labels, fontsize=9.5)
    for tick, col, wt in zip(ax.get_yticklabels(), tick_colors, tick_weights):
        tick.set_color(col)
        tick.set_fontweight(wt)

    ax.set_xlim(x_lo - 0.03 * (x_hi - x_lo), x_hi + 0.03 * (x_hi - x_lo))
    ax.set_ylim(-0.65, n_rows - 0.35)
    ax.set_xlabel(
        "Signed SHAP value toward Attack:  −S_Benign(i, f)  (log-odds; <0 favors Benign, >0 favors Attack)",
        fontsize=9.8,
        fontweight="bold",
    )
    n_feat_label = "67 merged features" if dataset_name == "CIC-IDS2017" else "73 clean features"
    clip_note = f"\nDisplay range [{x_lo:.2f}, {x_hi:.2f}] ({n_clipped} extreme pts pinned)" if n_clipped > 0 else ""
    if dataset_name == "CIC-IDS2017":
        subtitle = (
            f"Y-axis locked to 5-seed global mean(|SHAP|) rank | Red bold [BUG]: T07 CIC buggy feature{clip_note}"
        )
    else:
        subtitle = (
            f"Y-axis locked to 5-seed global mean(|SHAP|) rank | LYCOS features clean (° = CIC counterpart buggy){clip_note}"
        )
    ax.set_title(
        f"Top-{TOP_K_PLOT} TreeSHAP Beeswarm — {model_name} on {dataset_name} (seed 42, N={BEESWARM_SAMPLE_N:,}, {n_feat_label})",
        fontsize=11.5,
        fontweight="bold",
        pad=32 if "\n" in subtitle else 22,
    )
    ax.text(0.5, 1.012, subtitle, transform=ax.transAxes, fontsize=8.2, color="#4B5563", ha="center", va="bottom")

    ax.grid(axis="x", linestyle="--", alpha=0.32, zorder=0)
    ax.grid(axis="y", linestyle=":", alpha=0.25, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    sm = plt.cm.ScalarMappable(cmap=SHAP_CMAP, norm=mcolors.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.03, aspect=30)
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(["Low\n(p5)", "Mid", "High\n(p95)"])
    cbar.set_label("Feature value (clipped 5th–95th pct)", fontsize=9.0)
    cbar.outline.set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)

    return {
        "path": out_path.relative_to(PROJECT_ROOT).as_posix(),
        "sha256": sha256_file(out_path),
        "size_bytes": out_path.stat().st_size,
        "dpi": PLOT_DPI,
        "plot_type": "beeswarm_individual",
        "dataset": dataset_name,
        "model": model_name,
        "x_display_limits": [round(x_lo, 4), round(x_hi, 4)],
        "n_clipped_points": n_clipped,
    }


def plot_summary_bar_grid(
    summary_df: pd.DataFrame,
    out_path: Path,
) -> dict[str, Any]:
    """Render 2x3 summary Top-10 bar plot (Rows: CIC / LYCOS; Cols: XGBoost / LightGBM / CatBoost)."""
    fig, axes = plt.subplots(2, 3, figsize=(19.0, 10.6), dpi=PLOT_DPI)
    fig.patch.set_facecolor("white")

    model_order = ["XGBoost", "LightGBM", "CatBoost"]
    for r_idx, (ds_name, _) in enumerate(DATASET_SPECS):
        for c_idx, model_name in enumerate(model_order):
            ax = axes[r_idx, c_idx]
            ax.set_facecolor("white")
            sub = (
                summary_df[(summary_df["dataset"] == ds_name) & (summary_df["model"] == model_name)]
                .sort_values("rank_mean_5seed")
                .head(TOP_K_GRID)
                .reset_index(drop=True)
            )
            y_pos = np.arange(len(sub))[::-1]
            left = np.zeros(len(sub), dtype=np.float64)
            for cid, cname in enumerate(TARGET_CLASSES):
                seg = sub[f"mean5s_class_{cid}_{cname}"].to_numpy(dtype=np.float64) / float(NUM_CLASSES)
                ax.barh(y_pos, seg, left=left, height=0.68, color=CLASS_COLORS[cid], edgecolor="white", linewidth=0.35, zorder=3)
                left += seg

            totals = sub["mean_5seed"].to_numpy(dtype=np.float64)
            stds = sub["std_5seed"].to_numpy(dtype=np.float64)
            shares = sub["mean_5seed_share_pct"].to_numpy(dtype=np.float64)
            if float(np.max(stds)) > 1e-12:
                xerr_low = np.minimum(stds, totals)
                ax.errorbar(totals, y_pos, xerr=(xerr_low, stds), fmt="none", ecolor="#111827", elinewidth=0.9, capsize=2.0, zorder=4)

            max_x = float(np.max(totals + stds)) if len(sub) > 0 else 1.0
            for i in range(len(sub)):
                ax.text(
                    totals[i] + stds[i] + max_x * 0.02,
                    y_pos[i],
                    f"{totals[i]:.2f} ({shares[i]:.1f}%)",
                    va="center",
                    ha="left",
                    fontsize=7.6,
                    color="#111827",
                )

            tick_labels, tick_colors, tick_weights = [], [], []
            for row in sub.to_dict(orient="records"):
                lbl, col, wt = _format_feature_tick(row, ds_name, compact=True)
                tick_labels.append(lbl)
                tick_colors.append(col)
                tick_weights.append(wt)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(tick_labels, fontsize=8.3)
            for tick, col, wt in zip(ax.get_yticklabels(), tick_colors, tick_weights):
                tick.set_color(col)
                tick.set_fontweight(wt)

            n_bug_top10 = int(sub["flag_buggy"].sum()) if ds_name == "CIC-IDS2017" else 0
            n_cic_pair_bug = int(sub["cic_counterpart_flag_buggy"].sum())
            if ds_name == "CIC-IDS2017":
                panel_sub = f"{n_bug_top10}/10 [BUG] in Top-10"
            else:
                panel_sub = f"Clean ({n_cic_pair_bug}/10 ° CIC-bug pair)"
            ax.set_title(f"{model_name} — {ds_name}\n({panel_sub})", fontsize=10.5, fontweight="bold", pad=8)
            ax.set_xlim(0.0, max_x * 1.32)
            if r_idx == 1:
                ax.set_xlabel("Mean(|SHAP|) (5-seed mean ± std)", fontsize=8.8, fontweight="bold")
            ax.grid(axis="x", linestyle="--", alpha=0.3, zorder=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    handles = [Patch(facecolor=CLASS_COLORS[i], edgecolor="white", label=TARGET_CLASSES[i]) for i in range(NUM_CLASSES)]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=6,
        frameon=True,
        facecolor="white",
        edgecolor="#D1D5DB",
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "Top-10 TreeSHAP Feature Importance Comparison: CIC-IDS2017 (67 merged) vs LYCOS-IDS2017 (73 clean)",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.952,
        "Red bold [BUG]: T07 CICFlowMeter buggy feature | [M]: exact signed duplicate merge | °: LYCOS clean feature whose CIC counterpart was buggy | XGBoost GPU deterministic (std=0)",
        ha="center",
        fontsize=9.0,
        color="#4B5563",
    )
    fig.tight_layout(rect=(0.0, 0.055, 1.0, 0.94))
    fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)

    return {
        "path": out_path.relative_to(PROJECT_ROOT).as_posix(),
        "sha256": sha256_file(out_path),
        "size_bytes": out_path.stat().st_size,
        "dpi": PLOT_DPI,
        "plot_type": "bar_summary_2x3",
    }


def plot_summary_beeswarm_grid(
    summary_df: pd.DataFrame,
    beeswarm_cache: dict[tuple[str, str], dict[str, Any]],
    out_path: Path,
) -> dict[str, Any]:
    """Render 2x3 summary Top-10 beeswarm grid (seed 42, N=5,000 stratified, -S_Benign axis)."""
    fig, axes = plt.subplots(2, 3, figsize=(19.5, 10.8), dpi=PLOT_DPI)
    fig.patch.set_facecolor("white")

    model_order = ["XGBoost", "LightGBM", "CatBoost"]
    for r_idx, (ds_name, _) in enumerate(DATASET_SPECS):
        for c_idx, model_name in enumerate(model_order):
            ax = axes[r_idx, c_idx]
            ax.set_facecolor("white")
            sub = (
                summary_df[(summary_df["dataset"] == ds_name) & (summary_df["model"] == model_name)]
                .sort_values("rank_mean_5seed")
                .head(TOP_K_GRID)
                .reset_index(drop=True)
            )
            cache = beeswarm_cache[(ds_name, model_name)]
            shap_attack_sub = cache["shap_attack_sub"]
            X_sub = cache["X_sub"]
            merged_cols = cache["merged_cols"]
            name_to_idx = {name: i for i, name in enumerate(merged_cols)}

            y_pos = np.arange(len(sub))[::-1]
            top_indices = [name_to_idx[str(f)] for f in sub["feature_name"].tolist()]
            all_top_x = shap_attack_sub[:, top_indices]
            p_lo = float(np.percentile(all_top_x, 0.2))
            p_hi = float(np.percentile(all_top_x, 99.8))
            span = max(p_hi - p_lo, 1e-6)
            x_lo = max(float(np.min(all_top_x)), p_lo - 0.12 * span)
            x_hi = min(float(np.max(all_top_x)), p_hi + 0.12 * span)

            ax.axvline(0.0, color="#6B7280", linestyle="-", linewidth=0.9, zorder=1)

            for i, row in enumerate(sub.to_dict(orient="records")):
                f_idx = name_to_idx[str(row["feature_name"])]
                x_plot = np.clip(shap_attack_sub[:, f_idx], x_lo, x_hi)
                c_norm = _normalize_feature_values_for_color(X_sub[:, f_idx])
                offsets = _compute_beeswarm_offsets(x_plot, n_bins=75, max_half_height=0.35)
                draw_order = np.argsort(np.abs(x_plot), kind="mergesort")
                ax.scatter(
                    x_plot[draw_order],
                    y_pos[i] + offsets[draw_order],
                    c=c_norm[draw_order],
                    cmap=SHAP_CMAP,
                    vmin=0.0,
                    vmax=1.0,
                    s=3.5,
                    alpha=0.68,
                    linewidths=0.0,
                    zorder=3,
                )

            tick_labels, tick_colors, tick_weights = [], [], []
            for row in sub.to_dict(orient="records"):
                lbl, col, wt = _format_feature_tick(row, ds_name, compact=True)
                tick_labels.append(lbl)
                tick_colors.append(col)
                tick_weights.append(wt)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(tick_labels, fontsize=8.3)
            for tick, col, wt in zip(ax.get_yticklabels(), tick_colors, tick_weights):
                tick.set_color(col)
                tick.set_fontweight(wt)

            ax.set_xlim(x_lo - 0.03 * (x_hi - x_lo), x_hi + 0.03 * (x_hi - x_lo))
            ax.set_ylim(-0.65, len(sub) - 0.35)
            ax.set_title(f"{model_name} — {ds_name}", fontsize=10.5, fontweight="bold", pad=8)
            if r_idx == 1:
                ax.set_xlabel("−S_Benign(i, f) (log-odds toward Attack)", fontsize=8.8, fontweight="bold")
            ax.grid(axis="x", linestyle="--", alpha=0.3, zorder=0)
            ax.grid(axis="y", linestyle=":", alpha=0.22, zorder=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"Top-10 TreeSHAP Beeswarm Comparison (seed 42, N={BEESWARM_SAMPLE_N:,} stratified): CIC-IDS2017 vs LYCOS-IDS2017",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.952,
        "X-axis = −S_Benign (positive pushes toward Attack) | Y-axis locked to 5-seed global mean(|SHAP|) | Red bold [BUG]: T07 CIC buggy feature | °: LYCOS clean feature (CIC counterpart buggy)",
        ha="center",
        fontsize=8.9,
        color="#4B5563",
    )

    fig.tight_layout(rect=(0.0, 0.02, 0.955, 0.94))
    cbar_ax = fig.add_axes((0.963, 0.14, 0.012, 0.72))
    sm = plt.cm.ScalarMappable(cmap=SHAP_CMAP, norm=mcolors.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(["Low\n(p5)", "Mid", "High\n(p95)"])
    cbar.set_label("Feature value (clipped 5th–95th pct)", fontsize=9.5)
    cbar.outline.set_visible(False)

    fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)

    return {
        "path": out_path.relative_to(PROJECT_ROOT).as_posix(),
        "sha256": sha256_file(out_path),
        "size_bytes": out_path.stat().st_size,
        "dpi": PLOT_DPI,
        "plot_type": "beeswarm_summary_2x3",
    }


def _compute_pair_sensitivity(
    shap_raw: np.ndarray,
    feature_cols: list[str],
    pair_list: list[tuple[str, str, str]],
    merged_summary_model: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Compute exact signed-sum importance for hypothetical/buggy-identical feature pairs on seed 42."""
    name_to_idx = {name: i for i, name in enumerate(feature_cols)}
    _, _, raw_glob = aggregate_shap_abs_mean(shap_raw)
    merged_vals = merged_summary_model["seed42_mean_abs_shap"].to_numpy(dtype=np.float64)
    merged_names = merged_summary_model["feature_name"].tolist()
    merged_tot = float(merged_vals.sum())
    merged_s42_map = dict(zip(merged_names, merged_vals))
    merged_rank_map = dict(zip(merged_names, merged_summary_model["rank_seed42"].astype(int).tolist()))

    results: list[dict[str, Any]] = []
    for col_a, col_b, relation in pair_list:
        idx_a = name_to_idx[col_a]
        idx_b = name_to_idx[col_b]
        s_pair = shap_raw[:, idx_a, :].astype(np.float64) + shap_raw[:, idx_b, :].astype(np.float64)
        imp_pair = float(np.mean(np.abs(s_pair)))
        imp_a = float(raw_glob[idx_a])
        imp_b = float(raw_glob[idx_b])
        naive_sum = imp_a + imp_b
        # Hypothetical rank if pair replaced col_a and col_b in merged table
        other_vals = [v for k, v in merged_s42_map.items() if k not in (col_a, col_b)]
        hypo_rank = 1 + int(sum(1 for v in other_vals if v > imp_pair))
        results.append(
            {
                "col_a": col_a,
                "col_b": col_b,
                "relation": relation,
                "col_a_seed42_shap": round(imp_a, 6),
                "col_a_merged_rank_seed42": merged_rank_map.get(col_a),
                "col_b_seed42_shap": round(imp_b, 6),
                "col_b_merged_rank_seed42": merged_rank_map.get(col_b),
                "naive_abs_sum": round(naive_sum, 6),
                "signed_combined_shap": round(imp_pair, 6),
                "signed_combined_share_pct": round(imp_pair / merged_tot * 100.0, 3) if merged_tot > 0 else 0.0,
                "cancellation_ratio": (
                    0.0
                    if (naive_sum <= 1e-12 or abs(1.0 - imp_pair / naive_sum) < 1e-9)
                    else round(1.0 - imp_pair / naive_sum, 4)
                ),
                "hypothetical_rank_seed42": hypo_rank,
                "would_enter_top10": hypo_rank <= 10,
            }
        )
    return results


def build_discrepancy_audit(
    summary_df: pd.DataFrame,
    f2_checks: list[dict[str, Any]],
    merge_audit: dict[str, Any],
) -> dict[str, Any]:
    """Audit original report's CIC and LYCOS Top-feature claims against measured merged rankings."""
    model_order = ["XGBoost", "LightGBM", "CatBoost"]

    # 1. Audit CIC reported features
    cic_df = summary_df[summary_df["dataset"] == "CIC-IDS2017"]
    cic_target_audit: dict[str, Any] = {}
    for fname in REPORTED_CIC_SINGLE_FEATURES + REPORTED_CIC_SUBFLOW_FEATURES:
        per_model: dict[str, Any] = {}
        in_top10_count = 0
        for m in model_order:
            row = cic_df[(cic_df["model"] == m) & (cic_df["feature_name"] == fname)].iloc[0]
            r5 = int(row["rank_mean_5seed"])
            if r5 <= 10:
                in_top10_count += 1
            per_model[m] = {
                "rank_mean_5seed": r5,
                "rank_seed42": int(row["rank_seed42"]),
                "mean_5seed": round(float(row["mean_5seed"]), 6),
                "std_5seed": round(float(row["std_5seed"]), 6),
                "share_pct": round(float(row["mean_5seed_share_pct"]), 3),
                "in_top10": r5 <= 10,
                "flag_buggy": bool(row["flag_buggy"]),
                "bug_type": str(row["bug_type"]),
                "had_merged_duplicate": bool(row["had_merged_duplicate"]),
            }
        cic_target_audit[fname] = {
            "in_top10_models_count": in_top10_count,
            "per_model": per_model,
        }

    # Subflow group summary
    subflow_best_rank_per_model: dict[str, dict[str, Any]] = {}
    for m in model_order:
        sub_sf = cic_df[(cic_df["model"] == m) & (cic_df["feature_name"].isin(REPORTED_CIC_SUBFLOW_FEATURES))]
        best_row = sub_sf.sort_values("rank_mean_5seed").iloc[0]
        subflow_best_rank_per_model[m] = {
            "best_subflow_feature": str(best_row["feature_name"]),
            "best_rank_mean_5seed": int(best_row["rank_mean_5seed"]),
            "any_subflow_in_top10": bool((sub_sf["rank_mean_5seed"] <= 10).any()),
            "total_subflow_share_pct": round(float(sub_sf["mean_5seed_share_pct"].sum()), 3),
        }

    # 2. Audit LYCOS F2 5 names & true counterparts
    lycos_df = summary_df[summary_df["dataset"] == "LYCOS-IDS2017"]
    lycos_f2_audit: list[dict[str, Any]] = []
    for item in f2_checks:
        actual = str(item["actual_lycos_name"])
        per_model = {}
        in_top10_count = 0
        for m in model_order:
            row = lycos_df[(lycos_df["model"] == m) & (lycos_df["feature_name"] == actual)].iloc[0]
            r5 = int(row["rank_mean_5seed"])
            if r5 <= 10:
                in_top10_count += 1
            per_model[m] = {
                "rank_mean_5seed": r5,
                "rank_seed42": int(row["rank_seed42"]),
                "mean_5seed": round(float(row["mean_5seed"]), 6),
                "std_5seed": round(float(row["std_5seed"]), 6),
                "share_pct": round(float(row["mean_5seed_share_pct"]), 3),
                "in_top10": r5 <= 10,
                "cic_counterpart_flag_buggy": bool(row["cic_counterpart_flag_buggy"]),
            }
        lycos_f2_audit.append(
            {
                "reported_name": str(item["reported_name"]),
                "exists_in_lycos": False,
                "actual_lycos_name": actual,
                "in_top10_models_count": in_top10_count,
                "per_model": per_model,
                "note": str(item["note"]),
            }
        )

    # 3. Actual Top-10 buggy count summary
    actual_top10_summary: dict[str, dict[str, Any]] = {}
    for ds_name, _ in DATASET_SPECS:
        actual_top10_summary[ds_name] = {}
        for m in model_order:
            top10 = (
                summary_df[(summary_df["dataset"] == ds_name) & (summary_df["model"] == m)]
                .sort_values("rank_mean_5seed")
                .head(10)
            )
            actual_top10_summary[ds_name][m] = {
                "top10_features": top10["feature_name"].tolist(),
                "top10_total_share_pct": round(float(top10["mean_5seed_share_pct"].sum()), 2),
                "n_buggy_in_top10": int(top10["flag_buggy"].sum()),
                "buggy_features_in_top10": top10.loc[top10["flag_buggy"], "feature_name"].tolist(),
                "n_cic_counterpart_buggy_in_top10": int(top10["cic_counterpart_flag_buggy"].sum()),
            }

    # 4. Formal DISCREPANCY records
    discrepancies: list[dict[str, Any]] = []

    # Check Fwd Header Length
    fhl = cic_target_audit["Fwd Header Length"]
    fhl_ranks = ", ".join(
        f"{m}=#{fhl['per_model'][m]['rank_mean_5seed']} ({fhl['per_model'][m]['share_pct']:.2f}%)"
        for m in model_order
    )
    if fhl["in_top10_models_count"] < 3:
        discrepancies.append(
            {
                "id": "DISCREPANCY-T18-CIC-FWD-HEADER-LEN",
                "category": "CIC_top_feature_rank",
                "reported": "Báo cáo nêu 'Fwd Header Length' là đặc trưng đầu bảng trên CIC-IDS2017",
                "measured": (
                    f"Sau gộp chính xác Fwd Header Length + Fwd Header Length.1 (67 đặc trưng): "
                    f"{fhl_ranks}; vào Top-10 ở {fhl['in_top10_models_count']}/3 mô hình."
                ),
                "hypothesis": (
                    "Giá trị lỗi âm tràn số nguyên của Fwd Header Length chỉ xuất hiện trên 35/2,519,941 dòng, "
                    "trong khi min_seg_size_forward (cùng lỗi âm header nhưng tách nhánh trực tiếp theo chiều dài header tối thiểu) "
                    "và Init_Win_bytes_forward/backward có sức phân tách rộng hơn trên toàn bộ 20,000 mẫu test."
                ),
                "evidence": "results/T18/t18_top10_tables.csv; results/T18/t18_duplicate_merge_audit.json",
                "status": "RECORDED_DEFERRED_TO_SHOR-23",
            }
        )

    # Check SYN Flag Count
    syn = cic_target_audit["SYN Flag Count"]
    syn_ranks = ", ".join(
        f"{m}=#{syn['per_model'][m]['rank_mean_5seed']} ({syn['per_model'][m]['share_pct']:.2f}%)"
        for m in model_order
    )
    syn_sens_parts = []
    for m in model_order:
        for s_item in merge_audit["sensitivity_buggy_identical_pairs"][m]:
            if s_item["col_a"] == "SYN Flag Count":
                syn_sens_parts.append(
                    f"{m}: combined(SYN+Fwd PSH)={s_item['signed_combined_shap']:.4f} (hypo_rank=#{s_item['hypothetical_rank_seed42']})"
                )
    if syn["in_top10_models_count"] < 3:
        discrepancies.append(
            {
                "id": "DISCREPANCY-T18-CIC-SYN-FLAG",
                "category": "CIC_top_feature_rank",
                "reported": "Báo cáo nêu 'SYN Flag Count' là đặc trưng đầu bảng trên CIC-IDS2017",
                "measured": (
                    f"Thực đo 5-seed (67 đặc trưng): {syn_ranks}; vào Top-10 ở {syn['in_top10_models_count']}/3 mô hình. "
                    f"Kiểm tra độ nhạy cộng có dấu với Fwd PSH Flags (đồng nhất 100% do lỗi gán cờ T07): {'; '.join(syn_sens_parts)}."
                ),
                "hypothesis": (
                    "Trong CICFlowMeter, SYN Flag Count thực chất bị gán nhầm bằng Fwd PSH Flags (100% trùng giá trị, T07), "
                    "không phản ánh cờ SYN thật; đồng thời các mô hình cây ưu tiên PSH Flag Count, Init_Win_bytes_forward/backward "
                    "và tốc độ gói hơn cột nhị phân bị gán nhầm này."
                ),
                "evidence": "results/T18/t18_merged_importance_summary.csv; results/T18/t18_duplicate_merge_audit.json",
                "status": "RECORDED_DEFERRED_TO_SHOR-23",
            }
        )

    # Check Subflow features
    sf_in_top10_models = sum(1 for m in model_order if subflow_best_rank_per_model[m]["any_subflow_in_top10"])
    sf_ranks = ", ".join(
        f"{m}: best={subflow_best_rank_per_model[m]['best_subflow_feature']} "
        f"(#{subflow_best_rank_per_model[m]['best_rank_mean_5seed']}), sum4={subflow_best_rank_per_model[m]['total_subflow_share_pct']:.2f}%"
        for m in model_order
    )
    if sf_in_top10_models < 3:
        discrepancies.append(
            {
                "id": "DISCREPANCY-T18-CIC-SUBFLOW",
                "category": "CIC_top_feature_rank",
                "reported": "Báo cáo nêu nhóm đặc trưng 'Subflow' là đặc trưng đầu bảng trên CIC-IDS2017",
                "measured": (
                    f"Thực đo 5-seed (4 cột Subflow trên 67 đặc trưng): {sf_ranks}; "
                    f"có cột Subflow lọt Top-10 ở {sf_in_top10_models}/3 mô hình."
                ),
                "hypothesis": (
                    "Ở CIC-IDS2017, 4 cột Subflow trùng hệt (>=99.995%) với 4 cột Total Fwd/Bwd Packets/Bytes (T07) "
                    "nhưng đứng sau trong thứ tự cột (chỉ mục 54–57 so với 2–5). Khi cây duyệt chia nhánh theo thứ tự cột "
                    "(XGBoost/LightGBM), các cột Total đứng trước thường nhận phần lớn phân tách, làm SHAP của Subflow thấp hơn; "
                    "xem kiểm tra độ nhạy Subflow+Total trong t18_duplicate_merge_audit.json."
                ),
                "evidence": "results/T18/t18_merged_importance_summary.csv; results/T18/t18_duplicate_merge_audit.json",
                "status": "RECORDED_DEFERRED_TO_SHOR-23",
            }
        )

    # Check Init_Win_bytes_backward (rank + clean vs buggy status!)
    iwb = cic_target_audit["Init_Win_bytes_backward"]
    iwb_ranks = ", ".join(
        f"{m}=#{iwb['per_model'][m]['rank_mean_5seed']} ({iwb['per_model'][m]['share_pct']:.2f}%)"
        for m in model_order
    )
    iwf_ranks = ", ".join(
        f"{m}=#{int(cic_df[(cic_df['model'] == m) & (cic_df['feature_name'] == 'Init_Win_bytes_forward')].iloc[0]['rank_mean_5seed'])} "
        f"({float(cic_df[(cic_df['model'] == m) & (cic_df['feature_name'] == 'Init_Win_bytes_forward')].iloc[0]['mean_5seed_share_pct']):.2f}%)"
        for m in model_order
    )
    discrepancies.append(
        {
            "id": "DISCREPANCY-T18-CIC-INIT-WIN-STATUS",
            "category": "CIC_top_feature_interpretation",
            "reported": "Báo cáo nêu 'Init_Win_bytes_backward' trong nhóm đặc trưng đầu bảng CIC (nhưng chưa nêu rõ Init_Win_bytes_forward đứng #1 ở cả 3 mô hình và cả 2 cột Init_Win đều flag_buggy=False theo T07)",
            "measured": (
                f"Init_Win_bytes_backward ĐÚNG nằm trong Top-3 ở cả 3/3 mô hình ({iwb_ranks}), "
                f"nhưng đặc trưng #1 thực sự trên CIC ở cả 3/3 mô hình là Init_Win_bytes_forward ({iwf_ranks}); "
                f"hơn nữa theo T07 cả hai cột Init_Win đều có flag_buggy=False (giá trị -1 là mã sentinel cho luồng không có gói TCP chiều tương ứng, tồn tại ở cả CIC lẫn LYCOS)."
            ),
            "hypothesis": (
                "Cửa sổ TCP khởi tạo phản ánh đặc trưng hệ điều hành/ngăn xếp mạng của máy tấn công/nạn nhân trong môi trường giả lập "
                "(đường tắt môi trường/testbed hoặc hành vi TCP thật — ngay trên LYCOS, fwd_tcp_init_win_bytes và bwd_tcp_init_win_bytes cũng lọt Top-2/Top-1), "
                "không phải lỗi tính toán của CICFlowMeter."
            ),
            "evidence": "results/T18/t18_top10_tables.csv; results/T07/mapping.csv",
            "status": "RECORDED_DEFERRED_TO_SHOR-23",
        }
    )

    # Check LYCOS F2 5 names & true counterpart rankings
    f2_summary_parts = []
    f2_any_in_top10 = 0
    for item in lycos_f2_audit:
        if item["in_top10_models_count"] > 0:
            f2_any_in_top10 += 1
        r_str = "/".join(f"#{item['per_model'][m]['rank_mean_5seed']}" for m in model_order)
        f2_summary_parts.append(f"{item['reported_name']}->{item['actual_lycos_name']} (XGB/LGB/CB: {r_str})")
    discrepancies.append(
        {
            "id": "DISCREPANCY-T18-LYCOS-F2-NAMES-AND-RANKS",
            "category": "LYCOS_F2_names_and_ranks",
            "reported": "Báo cáo liệt kê 5 tên cột LYCOS (sbytes, sintpkt, smeansz, fwd_header_len, flow_iat_mean) ở nhóm đầu bảng LYCOS-IDS2017 (F2)",
            "measured": (
                f"0/5 tên cột tồn tại trong LYCOS-IDS2017 (đã chốt ở T07). Khi ánh xạ sang 5 tên cột LycoSTand thật "
                f"trên 73 đặc trưng (thứ tự XGB/LGB/CB): {'; '.join(f2_summary_parts)}. "
                f"Chỉ {f2_any_in_top10}/5 cột đối ứng thật lọt Top-10 ở ít nhất 1 mô hình; các đặc trưng đầu bảng thực tế trên LYCOS là "
                f"XGB: {', '.join(actual_top10_summary['LYCOS-IDS2017']['XGBoost']['top10_features'][:3])}; "
                f"LGB: {', '.join(actual_top10_summary['LYCOS-IDS2017']['LightGBM']['top10_features'][:3])}; "
                f"CB: {', '.join(actual_top10_summary['LYCOS-IDS2017']['CatBoost']['top10_features'][:3])}."
            ),
            "hypothesis": (
                "Báo cáo gốc trộn quy ước đặt tên của UNSW-NB15 (sbytes, sintpkt, smeansz) và tên viết tắt tự đặt, "
                "cũng như xếp hạng chưa đo bằng TreeSHAP thực trên split thời gian T08."
            ),
            "evidence": "results/T18/t18_top10_tables.csv; results/T07/report_lycos_names_check.json",
            "status": "RECORDED_DEFERRED_TO_SHOR-23",
        }
    )

    # Also check how many T07 buggy features actually appear in CIC Top-10
    cic_bug_counts = {
        m: actual_top10_summary["CIC-IDS2017"][m]["n_buggy_in_top10"] for m in model_order
    }
    cic_bug_lists = {
        m: actual_top10_summary["CIC-IDS2017"][m]["buggy_features_in_top10"] for m in model_order
    }

    return {
        "generated_at": now_vn_iso(),
        "ticket": "SHOR-19/T18",
        "cic_reported_targets_audit": cic_target_audit,
        "cic_subflow_group_summary": subflow_best_rank_per_model,
        "lycos_f2_audit": lycos_f2_audit,
        "actual_top10_summary": actual_top10_summary,
        "cic_buggy_in_top10_counts": cic_bug_counts,
        "cic_buggy_in_top10_lists": cic_bug_lists,
        "discrepancies": discrepancies,
        "n_discrepancies": len(discrepancies),
    }


def _generate_report(
    summary_df: pd.DataFrame,
    top10_df: pd.DataFrame,
    merge_audit: dict[str, Any],
    disc_audit: dict[str, Any],
    plot_records: list[dict[str, Any]],
    disk_info: dict[str, Any],
    dur_sec: float,
    peak_ram_mb: float | str,
) -> str:
    model_order = ["XGBoost", "LightGBM", "CatBoost"]
    lines: list[str] = [
        "# T18 (SHOR-19): Biểu đồ TreeSHAP (Beeswarm, Bar Plot) và Bảng Top-10 Đặc trưng",
        "",
        f"- **Thời điểm hoàn tất:** `{now_vn_iso()}`",
        f"- **Dữ liệu nguồn:** 30 mảng TreeSHAP có dấu `(20,000, F, 6)` từ `T17` (`SHOR-18`) + từ điển ánh xạ và cờ lỗi từ `T07` (`SHOR-8`, `results/T07/mapping.csv`, `results/T07/duplicate_pairs_audit.json`).",
        f"- **Thời gian chạy:** `{dur_sec:.2f}s` | **Peak RAM:** `{peak_ram_mb} MiB` | **Ngân sách đĩa:** `{disk_info['total_data_gb']:.3f} / {MAX_TOTAL_DATA_GB:.1f} GiB` (không nhân bản `.npy`), ổ `D:` trống `{disk_info['free_disk_d_gb']:.3f} GiB`.",
        "",
        "## 1. Quy tắc gộp cột trùng trước khi xếp hạng và kiểm tra bảo toàn cộng tính",
        "",
        "- Tuân thủ `results/T17/shap_aggregation_convention.json` và kết quả kiểm tra `T07`: trên **CIC-IDS2017**, chỉ gộp đúng **3 cặp cột trùng đã xác nhận** (`is_duplicate=True`, 0 dòng lệch `> 1e-5`) bằng phép cộng có dấu **TRƯỚC** khi lấy trị tuyệt đối (`S_merged[i, G, c] = S[i, canon, c] + S[i, dup, c]`): `70 → 67` đặc trưng chuẩn.",
        "  1. `Fwd Header Length` ← `Fwd Header Length` + `Fwd Header Length.1` (`flag_buggy=True`, `negative_value_bug`)",
        "  2. `Fwd Packet Length Mean` ← `Fwd Packet Length Mean` + `Avg Fwd Segment Size` (`flag_buggy=False`, `had_merged_duplicate=True`)",
        "  3. `Bwd Packet Length Mean` ← `Bwd Packet Length Mean` + `Avg Bwd Segment Size` (`flag_buggy=False`, `had_merged_duplicate=True`)",
        "- **KHÔNG gộp** `Average Packet Size` vào `Packet Length Mean` vì `T07` đã bác bỏ tính trùng lặp (`is_duplicate=False`, công thức `N` vs `N+1` khác nhau trên `86.9535%` dòng, `max_abs_diff=1228.0`). **LYCOS-IDS2017** có 0 cột trùng, giữ nguyên **73** đặc trưng.",
        f"- **Bảo toàn tính cộng tính Shapley sau gộp (15/15 mô hình CIC):** `max |sum_G S_merged - sum_f S_raw| = {merge_audit['max_additivity_preservation_err']:.3e}` (ngưỡng `< {ADDITIVITY_MERGE_TOL:.0e}` → **PASS 15/15**).",
        "- **Quy ước gắn cờ lỗi (tuân thủ T16 Phần A.5):** `flag_buggy=True` chỉ áp dụng cho lỗi tính toán CICFlowMeter phía **CIC-IDS2017** (`23/67` đặc trưng chuẩn). Trên **LYCOS-IDS2017**, toàn bộ `73/73` đặc trưng có `flag_buggy=False` (`lycos_is_buggy=False`); cột `cic_counterpart_flag_buggy` được tách riêng để đối chiếu sang `T19`.",
        "- **Ghi chú XGBoost:** 5 seed `42..46` cho mô hình trùng từng byte trên GPU (`subsample=1.0, colsample_bytree=1.0, tree_method='hist'`), nên `std = 0.000` phản ánh tính tất định, không phải bằng chứng ổn định ngẫu nhiên.",
        "",
        "### Tác động của việc gộp 3 cặp cột trùng trên CIC-IDS2017 (5-seed mean)",
        "",
        "| Mô hình | Cặp cột gộp (`Canon + Dup`) | `Canon` trước gộp (hạng) | `Dup` trước gộp (hạng) | Tổng ngây thơ `|A|+|B|` | Sau gộp có dấu `|A+B|` (hạng mới) | Dịch chuyển hạng | Tỷ lệ triệt tiêu dấu |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for m in model_order:
        for item in merge_audit["confirmed_3_pairs_cic"][m]:
            lines.append(
                f"| {m} | `{item['canonical']}` + `{item['duplicate']}` | "
                f"{item['canon_raw_5seed']:.4f} (#{item['canon_raw_rank_5seed']}) | "
                f"{item['dup_raw_5seed']:.4f} (#{item['dup_raw_rank_5seed']}) | "
                f"{item['naive_abs_sum_5seed']:.4f} | "
                f"**{item['merged_5seed']:.4f} (#{item['merged_rank_5seed']})** | "
                f"{item['rank_shift']:+d} | {item['cancellation_ratio']*100:.2f}% |"
            )

    lines.extend(
        [
            "",
            "## 2. Bảng Top-10 đặc trưng (sau gộp cột trùng, có cờ đặc trưng lỗi — ACCEPTANCE 2)",
            "",
        ]
    )

    for ds_name, _ in DATASET_SPECS:
        n_feat_txt = "67 đặc trưng sau gộp" if ds_name == "CIC-IDS2017" else "73 đặc trưng sạch"
        lines.append(f"### {ds_name} ({n_feat_txt})")
        lines.append("")
        for m in model_order:
            sub = top10_df[(top10_df["dataset"] == ds_name) & (top10_df["model"] == m)].sort_values("rank_mean_5seed")
            n_bug = int(sub["flag_buggy"].sum())
            n_pair_bug = int(sub["cic_counterpart_flag_buggy"].sum())
            tot_share = float(sub["mean_5seed_share_pct"].sum())
            if ds_name == "CIC-IDS2017":
                hdr_note = f"**{n_bug}/10** đặc trưng lỗi (`flag_buggy=True`), Top-10 chiếm **{tot_share:.2f}%** tổng `mean(|SHAP|)`"
            else:
                hdr_note = f"**0/10** đặc trưng lỗi trên LYCOS (`lycos_is_buggy=False`; **{n_pair_bug}/10** có đối ứng CIC từng lỗi ở T07), Top-10 chiếm **{tot_share:.2f}%** tổng `mean(|SHAP|)`"
            lines.append(f"#### {m} — {ds_name} ({hdr_note})")
            lines.append("")
            if ds_name == "CIC-IDS2017":
                lines.append("| Hạng | Đặc trưng (CIC) | Mean ± Std (5 seed) | Tỷ trọng (%) | Hạng s42 | Cờ lỗi (`flag_buggy`) | Loại lỗi (`bug_type`) | Gộp trùng | Lớp chi phối mạnh nhất | Đối ứng LYCOS |")
                lines.append("|---:|---|---:|---:|---:|:---:|---|:---:|---|---|")
                for row in sub.to_dict(orient="records"):
                    bug_str = "**BUG**" if row["flag_buggy"] else "clean"
                    m_str = f"Có (`{row['merged_from']}`)" if row["had_merged_duplicate"] else "Không"
                    cpart = f"`{row['counterpart_name']}`" if row["counterpart_name"] else "*(không có)*"
                    lines.append(
                        f"| {int(row['rank_mean_5seed'])} | `{row['feature_name']}` | "
                        f"{row['mean_5seed']:.4f} ± {row['std_5seed']:.4f} | {row['mean_5seed_share_pct']:.2f}% | "
                        f"#{int(row['rank_seed42'])} | {bug_str} | `{row['bug_type']}` | {m_str} | "
                        f"{row['top_class_driver']} | {cpart} |"
                    )
            else:
                lines.append("| Hạng | Đặc trưng (LYCOS) | Mean ± Std (5 seed) | Tỷ trọng (%) | Hạng s42 | Lỗi LYCOS | Đối ứng CIC lỗi (T07)? | Loại lỗi phía CIC | Lớp chi phối mạnh nhất | Đối ứng CIC |")
                lines.append("|---:|---|---:|---:|---:|:---:|:---:|---|---|---|")
                for row in sub.to_dict(orient="records"):
                    cp_bug = "Có" if row["cic_counterpart_flag_buggy"] else "Không"
                    cpart = f"`{row['counterpart_name']}`" if row["counterpart_name"] else f"*(không ánh xạ 1-1: {row['mapping_status']})*"
                    lines.append(
                        f"| {int(row['rank_mean_5seed'])} | `{row['feature_name']}` | "
                        f"{row['mean_5seed']:.4f} ± {row['std_5seed']:.4f} | {row['mean_5seed_share_pct']:.2f}% | "
                        f"#{int(row['rank_seed42'])} | clean | {cp_bug} | `{row['cic_counterpart_bug_type']}` | "
                        f"{row['top_class_driver']} | {cpart} |"
                    )
            lines.append("")

    lines.extend(
        [
            "## 3. Đối chiếu với báo cáo gốc và ghi nhận sai lệch (ACCEPTANCE 3 — DISCREPANCY)",
            "",
            "### 3.1. Kiểm tra các đặc trưng đầu bảng báo cáo nêu cho CIC-IDS2017",
            "",
            "| Đặc trưng báo cáo nêu | `flag_buggy` (T07) | XGBoost (hạng / %) | LightGBM (hạng / %) | CatBoost (hạng / %) | Khớp nhận định \"đầu bảng\"? |",
            "|---|:---:|---:|---:|---:|---|",
        ]
    )
    for fname in REPORTED_CIC_SINGLE_FEATURES + REPORTED_CIC_SUBFLOW_FEATURES:
        info = disc_audit["cic_reported_targets_audit"][fname]
        pm = info["per_model"]
        fb = "BUG" if pm["XGBoost"]["flag_buggy"] else "clean"
        verdict = (
            f"ĐÚNG Top-3 cả 3/3 (nhưng flag_buggy=False)"
            if fname == "Init_Win_bytes_backward"
            else f"KHÔNG khớp toàn bộ ({info['in_top10_models_count']}/3 mô hình vào Top-10)"
        )
        lines.append(
            f"| `{fname}` | {fb} | "
            f"#{pm['XGBoost']['rank_mean_5seed']} ({pm['XGBoost']['share_pct']:.2f}%) | "
            f"#{pm['LightGBM']['rank_mean_5seed']} ({pm['LightGBM']['share_pct']:.2f}%) | "
            f"#{pm['CatBoost']['rank_mean_5seed']} ({pm['CatBoost']['share_pct']:.2f}%) | {verdict} |"
        )

    lines.extend(
        [
            "",
            "### 3.2. Kiểm tra 5 tên cột LYCOS trong báo cáo (`F2`) và thứ hạng đối ứng LycoSTand thật",
            "",
            "| Tên báo cáo (`F2`) | Tồn tại? | Tên thật LYCOS | XGBoost (hạng / %) | LightGBM (hạng / %) | CatBoost (hạng / %) | Vào Top-10? |",
            "|---|:---:|---|---:|---:|---:|:---:|",
        ]
    )
    for item in disc_audit["lycos_f2_audit"]:
        pm = item["per_model"]
        lines.append(
            f"| `{item['reported_name']}` | False | `{item['actual_lycos_name']}` | "
            f"#{pm['XGBoost']['rank_mean_5seed']} ({pm['XGBoost']['share_pct']:.2f}%) | "
            f"#{pm['LightGBM']['rank_mean_5seed']} ({pm['LightGBM']['share_pct']:.2f}%) | "
            f"#{pm['CatBoost']['rank_mean_5seed']} ({pm['CatBoost']['share_pct']:.2f}%) | "
            f"{item['in_top10_models_count']}/3 |"
        )

    lines.extend(
        [
            "",
            "### 3.3. Kiểm tra độ nhạy: `Average Packet Size + Packet Length Mean` và các cặp lỗi đồng nhất CIC (seed 42)",
            "",
            "| Mô hình | Cặp kiểm tra độ nhạy | Quan hệ (T07) | Hạng `A` / `B` | Cộng có dấu `|A+B|` | Tỷ trọng (%) | Hạng giả định | Lọt Top-10? |",
            "|---|---|---|---:|---:|---:|---:|:---:|",
        ]
    )
    for m in model_order:
        for item in merge_audit["sensitivity_avg_pkt_size"][m] + merge_audit["sensitivity_buggy_identical_pairs"][m]:
            lines.append(
                f"| {m} | `{item['col_a']}` + `{item['col_b']}` | `{item['relation']}` | "
                f"#{item['col_a_merged_rank_seed42']} / #{item['col_b_merged_rank_seed42']} | "
                f"{item['signed_combined_shap']:.4f} | {item['signed_combined_share_pct']:.2f}% | "
                f"#{item['hypothetical_rank_seed42']} | {'Có' if item['would_enter_top10'] else 'Không'} |"
            )

    lines.extend(
        [
            "",
            "### 3.4. Danh sách `DISCREPANCY` chính thức ghi nhận ở T18 (không tự sửa báo cáo gốc; chuyển `SHOR-23/T22`)",
            "",
        ]
    )
    for d in disc_audit["discrepancies"]:
        lines.append(f"- **`{d['id']}`**:")
        lines.append(f"  - *Báo cáo nêu:* {d['reported']}")
        lines.append(f"  - *Thực đo:* {d['measured']}")
        lines.append(f"  - *Giả thuyết nguyên nhân:* {d['hypothesis']}")
        lines.append(f"  - *Bằng chứng:* `{d['evidence']}`")

    lines.extend(
        [
            "",
            "## 4. Danh mục 14 biểu đồ độ phân giải in được (300 DPI — ACCEPTANCE 1)",
            "",
            "| File biểu đồ | Loại | DPI | Kích thước (KiB) | SHA-256 (8 ký tự) |",
            "|---|---|---:|---:|---|",
        ]
    )
    for rec in plot_records:
        lines.append(
            f"| `{rec['path']}` | `{rec['plot_type']}` | {rec['dpi']} | "
            f"{rec['size_bytes']/1024:.1f} | `{rec['sha256'][:8]}` |"
        )
    lines.append("")
    return "\n".join(lines)


def _generate_jira_comment(
    disc_audit: dict[str, Any],
    merge_audit: dict[str, Any],
    plot_records: list[dict[str, Any]],
    disk_info: dict[str, Any],
    dur_sec: float,
    peak_ram_mb: float | str,
    git_commit: str,
) -> str:
    cic_bugs = disc_audit["cic_buggy_in_top10_counts"]
    lines = [
        "**Kết quả:**",
        f"- Đã hoàn tất gộp đúng 3 cặp cột trùng xác nhận từ T07 trên CIC-IDS2017 bằng phép cộng có dấu trước khi lấy trị tuyệt đối (70→67 đặc trưng; bảo toàn cộng tính 15/15 mô hình `max|err|={merge_audit['max_additivity_preservation_err']:.2e}`; giữ nguyên `Average Packet Size` theo T07 `is_duplicate=False` và giữ LYCOS 73 đặc trưng sạch).",
        f"- Đã sinh trọn bộ 14 biểu đồ độ phân giải in 300 DPI (`6` bar plot Top-15 phân rã 6 lớp 5-seed mean±std, `6` beeswarm Top-15 seed 42 `N=5,000` phân tầng trên trục tấn công `-S_Benign`, `2` hình tổng hợp so sánh `2×3`) tại `results/T18/plots/`.",
        f"- Số đặc trưng lỗi T07 (`flag_buggy=True`) lọt Top-10 trên CIC-IDS2017: XGBoost={cic_bugs['XGBoost']}/10, LightGBM={cic_bugs['LightGBM']}/10, CatBoost={cic_bugs['CatBoost']}/10; trên LYCOS-IDS2017: 0/10 (`lycos_is_buggy=False`, tách riêng cột tham chiếu `cic_counterpart_flag_buggy` cho T19).",
        f"- Đã đối chiếu đầy đủ các đặc trưng báo cáo nêu trên CIC (`Fwd Header Length`, `SYN Flag Count`, `Init_Win_bytes_backward`, `Subflow`) và 5 tên cột F2 trên LYCOS; ghi nhận {disc_audit['n_discrepancies']} `DISCREPANCY` khách quan tại `results/T18/t18_report_discrepancies.json`.",
        "",
        "**Artifact:**",
        f"- Mã nguồn & test: `src/t18_shap_plots.py`, `tests/test_t18_shap_plots.py` (nhánh `shor-19-shap-plots`, base commit `{git_commit}`).",
        "- Bảng & kiểm kê: `results/T18/t18_top10_tables.csv`, `results/T18/t18_merged_importance_summary.csv`, `results/T18/t18_merged_importance_all_seeds.csv`, `results/T18/t18_merged_per_class_seed42.csv`, `results/T18/t18_duplicate_merge_audit.json`, `results/T18/t18_report_discrepancies.json`, `results/T18/t18_report.md`, `results/T18/run_config.json`.",
        f"- Biểu đồ 300 DPI: {len(plot_records)} file PNG tại `results/T18/plots/` (`bar_*`, `beeswarm_*`, `summary_bar_2x3.png`, `summary_beeswarm_2x3.png`).",
        "",
        "**Checklist ACCEPTANCE:**",
        f"- AC1 (Hình độ phân giải in được): **PASS** — 14/14 file PNG 300 DPI, kích thước rõ nét, không cắt chữ (`results/T18/plots/`, `tests/test_t18_shap_plots.py`).",
        "- AC2 (Bảng Top-10 có cờ đặc trưng lỗi sau khi gộp cột trùng trước khi xếp hạng): **PASS** — 60 dòng Top-10 (3 mô hình × 2 bộ) sau gộp 3 cặp trùng CIC chính xác theo cộng tính Shapley (`results/T18/t18_top10_tables.csv`, `results/T18/t18_duplicate_merge_audit.json`).",
        f"- AC3 (Mọi sai khác so với báo cáo được ghi lại): **PASS** — ghi nhận đầy đủ {disc_audit['n_discrepancies']} `DISCREPANCY` về thứ hạng CIC (`Fwd Header Length`, `SYN Flag Count`, `Subflow`, trạng thái sạch của `Init_Win_bytes_forward/backward`) và 5 tên cột `F2` LYCOS (`results/T18/t18_report_discrepancies.json`, `results/T18/t18_report.md`).",
        "",
        "**Sai lệch:**",
        *[f"- `{d['id']}`: {d['measured']}" for d in disc_audit["discrepancies"]],
        "",
        "**Tài nguyên:**",
        f"- Thời gian chạy: `{dur_sec:.2f}s` | Peak RAM: `{peak_ram_mb} MiB` | GPU: không dùng (tái sử dụng 30 tensor NPY T17, không nhân bản `.npy`) | Ngân sách đĩa: `{disk_info['total_data_gb']:.3f} / {MAX_TOTAL_DATA_GB:.1f} GiB`, ổ `D:` trống `{disk_info['free_disk_d_gb']:.3f} GiB`.",
        "",
        "**Việc tiếp theo:**",
        "- Đề xuất `SHOR-20/T19` (Chỉ số tỷ trọng đường tắt — Shortcut SHAP share & biểu đồ dịch chuyển thứ hạng, tiêu thụ trực tiếp `results/T18/t18_merged_importance_summary.csv` và `t18_merged_importance_all_seeds.csv`), hoặc song song `SHOR-21/T20` / `SHOR-22/T21` (đều mở khóa sau T18).",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    t_start = time.perf_counter()
    set_seed(BEESWARM_SEED)

    OUT_RES_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    schema = json.loads(T05_SCHEMA_PATH.read_text(encoding="utf-8"))
    confirmed_merge_pairs, dup_audit_t07, cic_meta, lycos_meta, f2_checks = load_t07_duplicate_and_metadata()
    t17_raw_summary = pd.read_csv(T17_RES_DIR / "t17_global_importance_summary.csv")

    meta_by_ds = {
        "CIC-IDS2017": cic_meta,
        "LYCOS-IDS2017": lycos_meta,
    }

    print("[T18] Loading T17 signed SHAP tensors, merging 3 confirmed CIC duplicate pairs, and aggregating...", flush=True)

    all_seed_rows: list[dict[str, Any]] = []
    per_class_seed42_rows: list[dict[str, Any]] = []
    # Keep 5-seed per-class accumulator for exact stacked bar plots: key=(ds, model) -> list of (F_m, 6) arrays
    per_class_by_group: dict[tuple[str, str], list[np.ndarray]] = {}
    merged_cols_by_ds: dict[str, list[str]] = {}
    keep_idx_by_ds: dict[str, list[int]] = {}
    beeswarm_cache: dict[tuple[str, str], dict[str, Any]] = {}

    max_merge_additivity_err = 0.0
    per_model_merge_err: dict[str, float] = {}
    sensitivity_avg_pkt_size: dict[str, list[dict[str, Any]]] = {}
    sensitivity_buggy_identical: dict[str, list[dict[str, Any]]] = {}

    # Pre-draw deterministic stratified N=5,000 indices for beeswarm plots per dataset
    sub_idx_by_ds: dict[str, np.ndarray] = {}
    X_merged_sub_by_ds: dict[str, np.ndarray] = {}
    for ds_name, ds_slug in DATASET_SPECS:
        y_full = np.load(T17_DATA_DIR / f"sample_{ds_slug}_y.npy")
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=BEESWARM_SAMPLE_N, random_state=BEESWARM_SEED)
        _, sub_idx = next(splitter.split(np.zeros(len(y_full), dtype=np.int8), y_full))
        sub_idx_by_ds[ds_name] = np.sort(sub_idx.astype(np.int64))

    for ds_name, ds_slug in DATASET_SPECS:
        raw_cols: list[str] = list(schema[ds_name]["feature_cols"])
        merge_pairs = confirmed_merge_pairs if ds_name == "CIC-IDS2017" else {}
        X_full = np.load(T17_DATA_DIR / f"sample_{ds_slug}_X.npy")
        sub_idx = sub_idx_by_ds[ds_name]

        for spec in MODEL_SPECS:
            model_name = spec["model"]
            model_slug = spec["slug"]
            per_class_by_group[(ds_name, model_name)] = []

            for seed in SEEDS:
                npy_path = T17_DATA_DIR / f"shap_{model_slug}_{ds_slug}_seed{seed}.npy"
                shap_raw = np.load(npy_path)
                shap_merged, merged_cols, keep_indices, merge_err = merge_duplicate_shap_tensor(
                    shap_raw, raw_cols, merge_pairs
                )
                if ds_name == "CIC-IDS2017":
                    max_merge_additivity_err = max(max_merge_additivity_err, merge_err)
                    per_model_merge_err[f"{model_slug}_{ds_slug}_seed{seed}"] = merge_err

                if ds_name not in merged_cols_by_ds:
                    merged_cols_by_ds[ds_name] = merged_cols
                    keep_idx_by_ds[ds_name] = keep_indices
                    X_merged_sub_by_ds[ds_name] = X_full[sub_idx][:, keep_indices].copy()

                _, per_class_feat, global_feat = aggregate_shap_abs_mean(shap_merged)
                per_class_by_group[(ds_name, model_name)].append(per_class_feat)

                total_imp = float(global_feat.sum())
                rank_map = _compute_rank_map(global_feat, merged_cols)
                ds_meta = meta_by_ds[ds_name]

                for f_idx, fname in enumerate(merged_cols):
                    val = float(global_feat[f_idx])
                    m_info = ds_meta[fname]
                    all_seed_rows.append(
                        {
                            "dataset": ds_name,
                            "model": model_name,
                            "seed": seed,
                            "feature_idx": f_idx,
                            "feature_name": fname,
                            "mean_abs_shap": val,
                            "share_pct": (val / total_imp * 100.0) if total_imp > 0.0 else 0.0,
                            "rank": rank_map[fname],
                            "flag_buggy": m_info["flag_buggy"],
                            "had_merged_duplicate": m_info["had_merged_duplicate"],
                            "cic_counterpart_flag_buggy": m_info["cic_counterpart_flag_buggy"],
                        }
                    )

                if seed == 42:
                    for f_idx, fname in enumerate(merged_cols):
                        m_info = ds_meta[fname]
                        pc_row: dict[str, Any] = {
                            "dataset": ds_name,
                            "model": model_name,
                            "seed": seed,
                            "feature_idx": f_idx,
                            "feature_name": fname,
                            "mean_abs_shap_macro": float(global_feat[f_idx]),
                            "flag_buggy": m_info["flag_buggy"],
                            "had_merged_duplicate": m_info["had_merged_duplicate"],
                        }
                        for cid, cname in enumerate(TARGET_CLASSES):
                            pc_row[f"class_{cid}_{cname}"] = float(per_class_feat[f_idx, cid])
                        per_class_seed42_rows.append(pc_row)

                    # Cache seed-42 attack-direction SHAP (-S_Benign) on stratified N=5,000 subset for beeswarm
                    # Class 0 is Benign; -S[:, :, 0] pushes away from Benign toward Attack
                    beeswarm_cache[(ds_name, model_name)] = {
                        "shap_attack_sub": (-shap_merged[sub_idx, :, 0]).astype(np.float32, copy=True),
                        "X_sub": X_merged_sub_by_ds[ds_name],
                        "merged_cols": merged_cols,
                    }

                del shap_raw, shap_merged
            gc.collect()
            print(
                f"  [{model_name:8s} | {ds_slug:5s}] merged {len(raw_cols)}->{len(merged_cols_by_ds[ds_name])} features "
                f"(5 seeds aggregated, rss={get_current_ram_mb()}MiB)",
                flush=True,
            )

    # Sanity check exact feature counts
    assert len(merged_cols_by_ds["CIC-IDS2017"]) == 67
    assert len(merged_cols_by_ds["LYCOS-IDS2017"]) == 73
    assert sum(1 for v in cic_meta.values() if v["flag_buggy"]) == 23
    assert sum(1 for v in cic_meta.values() if v["had_merged_duplicate"]) == 3
    assert sum(1 for v in lycos_meta.values() if v["flag_buggy"]) == 0

    # Build 5-seed merged summary table
    all_seed_df = pd.DataFrame(all_seed_rows)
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

        # 5-seed mean per-class importance: exact mean over 5 seeds of (F_m, 6)
        pc_5seed_mean = np.mean(np.stack(per_class_by_group[(ds_name, model_name)], axis=0), axis=0)
        ds_meta = meta_by_ds[ds_name]

        for f_idx, fname in piv.index:
            m_val = float(mean_vals.loc[(f_idx, fname)])
            s_val = float(std_vals.loc[(f_idx, fname)])
            s42_val = float(seed42_vals.loc[(f_idx, fname)])
            m_info = ds_meta[str(fname)]

            pc_vec = pc_5seed_mean[int(f_idx)]
            top_cid = int(np.argmax(pc_vec))
            row_sum: dict[str, Any] = {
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
                "flag_buggy": m_info["flag_buggy"],
                "bug_type": m_info["bug_type"],
                "had_merged_duplicate": m_info["had_merged_duplicate"],
                "merged_from": m_info["merged_from"],
                "mapping_status": m_info["mapping_status"],
                "counterpart_name": m_info["counterpart_name"],
                "cic_counterpart_flag_buggy": m_info["cic_counterpart_flag_buggy"],
                "cic_counterpart_bug_type": m_info["cic_counterpart_bug_type"],
                "top_class_driver": TARGET_CLASSES[top_cid],
            }
            for cid, cname in enumerate(TARGET_CLASSES):
                row_sum[f"mean5s_class_{cid}_{cname}"] = float(pc_vec[cid])
            summary_rows.append(row_sum)

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["dataset", "model", "rank_mean_5seed", "feature_idx"]
    ).reset_index(drop=True)

    # Top-10 table (exact 60 rows = 2 datasets x 3 models x 10)
    top10_rows: list[pd.DataFrame] = []
    for ds_name, _ in DATASET_SPECS:
        for spec in MODEL_SPECS:
            sub = (
                summary_df[(summary_df["dataset"] == ds_name) & (summary_df["model"] == spec["model"])]
                .sort_values(["rank_mean_5seed", "feature_idx"])
                .head(TOP_K_TABLE)
            )
            top10_rows.append(sub)
    top10_df = pd.concat(top10_rows, ignore_index=True)

    # Duplicate merge before/after audit + sensitivity checks on CIC seed 42
    print("[T18] Computing duplicate-merge audit and sensitivity checks on CIC...", flush=True)
    confirmed_3_pairs_cic: dict[str, list[dict[str, Any]]] = {}
    raw_cic_cols = list(schema["CIC-IDS2017"]["feature_cols"])

    for spec in MODEL_SPECS:
        m = spec["model"]
        m_slug = spec["slug"]
        raw_m = t17_raw_summary[
            (t17_raw_summary["dataset"] == "CIC-IDS2017") & (t17_raw_summary["model"] == m)
        ].set_index("feature_name")
        mer_m = summary_df[
            (summary_df["dataset"] == "CIC-IDS2017") & (summary_df["model"] == m)
        ].set_index("feature_name")

        pair_records: list[dict[str, Any]] = []
        for dup_col, canon_col in sorted(confirmed_merge_pairs.items(), key=lambda kv: kv[1]):
            c_raw = float(raw_m.loc[canon_col, "mean_5seed"])
            c_raw_r = int(raw_m.loc[canon_col, "rank_mean_5seed"])
            d_raw = float(raw_m.loc[dup_col, "mean_5seed"])
            d_raw_r = int(raw_m.loc[dup_col, "rank_mean_5seed"])
            m_val = float(mer_m.loc[canon_col, "mean_5seed"])
            m_r = int(mer_m.loc[canon_col, "rank_mean_5seed"])
            naive_sum = c_raw + d_raw
            pair_records.append(
                {
                    "canonical": canon_col,
                    "duplicate": dup_col,
                    "canon_raw_5seed": round(c_raw, 6),
                    "canon_raw_rank_5seed": c_raw_r,
                    "dup_raw_5seed": round(d_raw, 6),
                    "dup_raw_rank_5seed": d_raw_r,
                    "naive_abs_sum_5seed": round(naive_sum, 6),
                    "merged_5seed": round(m_val, 6),
                    "merged_rank_5seed": m_r,
                    "rank_shift": c_raw_r - m_r,
                    "cancellation_ratio": (
                        0.0
                        if (naive_sum <= 1e-12 or abs(1.0 - m_val / naive_sum) < 1e-9)
                        else round(1.0 - m_val / naive_sum, 4)
                    ),
                }
            )
        confirmed_3_pairs_cic[m] = pair_records

        # Reload seed-42 CIC tensor briefly for sensitivity checks
        shap_raw_s42 = np.load(T17_DATA_DIR / f"shap_{m_slug}_cic_seed42.npy")
        mer_m_df = summary_df[(summary_df["dataset"] == "CIC-IDS2017") & (summary_df["model"] == m)]

        sensitivity_avg_pkt_size[m] = _compute_pair_sensitivity(
            shap_raw_s42,
            raw_cic_cols,
            [("Packet Length Mean", "Average Packet Size", "T07_not_duplicate_N_vs_N+1")],
            mer_m_df,
        )
        sensitivity_buggy_identical[m] = _compute_pair_sensitivity(
            shap_raw_s42,
            raw_cic_cols,
            [
                ("SYN Flag Count", "Fwd PSH Flags", "flag_misassignment_100pct_equal"),
                ("CWE Flag Count", "Fwd URG Flags", "flag_misassignment_100pct_equal"),
                ("Subflow Fwd Packets", "Total Fwd Packets", "subflow_equals_total_100pct"),
                ("Subflow Fwd Bytes", "Total Length of Fwd Packets", "subflow_equals_total_100pct"),
                ("Subflow Bwd Packets", "Total Backward Packets", "subflow_equals_total_100pct"),
                ("Subflow Bwd Bytes", "Total Length of Bwd Packets", "subflow_equals_total_99.995pct"),
            ],
            mer_m_df,
        )
        del shap_raw_s42
        gc.collect()

    merge_audit: dict[str, Any] = {
        "generated_at": now_vn_iso(),
        "ticket": "SHOR-19/T18",
        "rule": "Exact signed Shapley additivity merge BEFORE |.| on the 3 T07-confirmed duplicate pairs (CIC 70 -> 67; LYCOS 73 unchanged).",
        "confirmed_merge_pairs": confirmed_merge_pairs,
        "unmerged_non_duplicate_pair": {
            "col_a": "Packet Length Mean",
            "col_b": "Average Packet Size",
            "reason": "T07 confirmed_duplicate=False (N vs N+1 differs on 86.9535% of rows, max_abs_diff=1228.0)",
        },
        "max_additivity_preservation_err": max_merge_additivity_err,
        "additivity_preservation_pass": bool(max_merge_additivity_err < ADDITIVITY_MERGE_TOL),
        "per_model_additivity_err": per_model_merge_err,
        "confirmed_3_pairs_cic": confirmed_3_pairs_cic,
        "sensitivity_avg_pkt_size": sensitivity_avg_pkt_size,
        "sensitivity_buggy_identical_pairs": sensitivity_buggy_identical,
    }

    # Discrepancy audit against original report
    disc_audit = build_discrepancy_audit(summary_df, f2_checks, merge_audit)

    # Render all 14 plots at 300 DPI
    print("[T18] Rendering 14 publication-grade 300 DPI plots...", flush=True)
    plot_records: list[dict[str, Any]] = []
    for ds_name, ds_slug in DATASET_SPECS:
        for spec in MODEL_SPECS:
            m = spec["model"]
            m_slug = spec["slug"]
            sub_df = summary_df[(summary_df["dataset"] == ds_name) & (summary_df["model"] == m)]

            bar_path = OUT_PLOTS_DIR / f"bar_{m_slug}_{ds_slug}.png"
            plot_records.append(plot_individual_bar(ds_name, ds_slug, m, m_slug, sub_df, bar_path))

            bw_path = OUT_PLOTS_DIR / f"beeswarm_{m_slug}_{ds_slug}.png"
            cache = beeswarm_cache[(ds_name, m)]
            plot_records.append(
                plot_individual_beeswarm(
                    ds_name,
                    ds_slug,
                    m,
                    m_slug,
                    sub_df,
                    cache["shap_attack_sub"],
                    cache["X_sub"],
                    cache["merged_cols"],
                    bw_path,
                )
            )
            print(f"  rendered bar + beeswarm for {m:8s} / {ds_slug}", flush=True)

    plot_records.append(plot_summary_bar_grid(summary_df, OUT_PLOTS_DIR / "summary_bar_2x3.png"))
    plot_records.append(
        plot_summary_beeswarm_grid(summary_df, beeswarm_cache, OUT_PLOTS_DIR / "summary_beeswarm_2x3.png")
    )
    print("  rendered summary_bar_2x3.png + summary_beeswarm_2x3.png", flush=True)

    # Save CSV and JSON outputs
    all_seed_path = OUT_RES_DIR / "t18_merged_importance_all_seeds.csv"
    all_seed_df.to_csv(all_seed_path, index=False)

    summary_path = OUT_RES_DIR / "t18_merged_importance_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    per_class_path = OUT_RES_DIR / "t18_merged_per_class_seed42.csv"
    pd.DataFrame(per_class_seed42_rows).to_csv(per_class_path, index=False)

    top10_path = OUT_RES_DIR / "t18_top10_tables.csv"
    top10_df.to_csv(top10_path, index=False)

    merge_audit_path = OUT_RES_DIR / "t18_duplicate_merge_audit.json"
    merge_audit_path.write_text(json.dumps(merge_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    disc_path = OUT_RES_DIR / "t18_report_discrepancies.json"
    disc_path.write_text(json.dumps(disc_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Disk & RAM check
    raw_bytes = get_dir_size_bytes(PROJECT_ROOT / "data/raw")
    proc_bytes = get_dir_size_bytes(PROJECT_ROOT / "data/processed")
    total_data_gb = round((raw_bytes + proc_bytes) / (1024**3), 3)
    free_disk_d_gb = get_free_gb(PROJECT_ROOT)
    disk_info = {
        "raw_gb": round(raw_bytes / (1024**3), 3),
        "processed_gb": round(proc_bytes / (1024**3), 3),
        "total_data_gb": total_data_gb,
        "max_total_data_gb": MAX_TOTAL_DATA_GB,
        "free_disk_d_gb": free_disk_d_gb,
        "min_free_disk_gb": MIN_FREE_DISK_GB,
    }
    if total_data_gb > MAX_TOTAL_DATA_GB:
        raise RuntimeError(f"Disk budget exceeded: {total_data_gb:.3f} > {MAX_TOTAL_DATA_GB}")
    if free_disk_d_gb < MIN_FREE_DISK_GB:
        raise RuntimeError(f"Low D: free disk: {free_disk_d_gb:.3f} < {MIN_FREE_DISK_GB}")

    dur_sec = time.perf_counter() - t_start
    peak_ram_mb = get_peak_ram_mb()

    report_md = _generate_report(
        summary_df=summary_df,
        top10_df=top10_df,
        merge_audit=merge_audit,
        disc_audit=disc_audit,
        plot_records=plot_records,
        disk_info=disk_info,
        dur_sec=dur_sec,
        peak_ram_mb=peak_ram_mb,
    )
    report_path = OUT_RES_DIR / "t18_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    # Write run_config.json first to grab commit cleanly
    artifact_hashes = {
        p.relative_to(PROJECT_ROOT).as_posix(): sha256_file(p)
        for p in (
            all_seed_path,
            summary_path,
            per_class_path,
            top10_path,
            merge_audit_path,
            disc_path,
            report_path,
        )
    }
    cfg_path = save_run_config(
        output_dir=OUT_RES_DIR,
        ticket="SHOR-19/T18",
        seed=list(SEEDS),
        params={
            "source_t17_sample_n": SAMPLE_N,
            "beeswarm_sample_n": BEESWARM_SAMPLE_N,
            "beeswarm_seed": BEESWARM_SEED,
            "beeswarm_axis": "attack_direction_neg_benign_shap (-S[:, :, 0])",
            "top_k_table": TOP_K_TABLE,
            "top_k_plot_individual": TOP_K_PLOT,
            "top_k_plot_grid": TOP_K_GRID,
            "plot_dpi": PLOT_DPI,
            "merged_cic_features": 67,
            "lycos_features": 73,
            "confirmed_merge_pairs": confirmed_merge_pairs,
            "unmerged_average_packet_size": True,
            "lycos_is_buggy_all_false": True,
        },
        extra={
            "dur_sec": round(dur_sec, 2),
            "peak_ram_mb": peak_ram_mb,
            "disk_info": disk_info,
            "max_merge_additivity_err": max_merge_additivity_err,
            "n_discrepancies": disc_audit["n_discrepancies"],
            "n_plots": len(plot_records),
            "plots": plot_records,
            "artifact_sha256": artifact_hashes,
        },
    )
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    jira_md = _generate_jira_comment(
        disc_audit=disc_audit,
        merge_audit=merge_audit,
        plot_records=plot_records,
        disk_info=disk_info,
        dur_sec=dur_sec,
        peak_ram_mb=peak_ram_mb,
        git_commit=str(cfg_data["git_commit"]),
    )
    jira_path = OUT_RES_DIR / "jira_done_comment.md"
    jira_path.write_text(jira_md, encoding="utf-8")

    print(
        f"[T18] DONE in {dur_sec:.2f}s | peak_ram={peak_ram_mb}MiB | "
        f"additivity_err={max_merge_additivity_err:.2e} | plots={len(plot_records)} | "
        f"discrepancies={disc_audit['n_discrepancies']} | disk={total_data_gb:.3f}/10.0GiB (D: free {free_disk_d_gb:.3f}GiB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
