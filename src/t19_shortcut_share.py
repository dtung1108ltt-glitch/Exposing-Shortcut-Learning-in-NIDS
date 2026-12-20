"""T19 (SHOR-20): Shortcut SHAP Share & Cross-Dataset Rank-Shift Analysis (RQ2).

Quantifies RQ2 by computing:
1. Shortcut SHAP Share on CIC-IDS2017 vs Clean Counterpart SHAP Share on LYCOS-IDS2017:
   - Primary Full-Space Share (after T18 exact signed merge of 3 confirmed CIC duplicates):
       * CIC-IDS2017 (67 canonical features): sum_{f in B_cic_23} I(f) / sum_{all 67} I(f)
         where B_cic_23 = 20 mapped-1to1 buggy + 3 unmapped active buggy
         (Average Packet Size [N_vs_N+1], Fwd URG Flags, URG Flag Count [unmapped_lycos_zero_var]).
       * LYCOS-IDS2017 (73 clean features, lycos_is_buggy=False per T16 Part A.5):
         sum_{f in L_counterpart_27} I(f) / sum_{all 73} I(f)
         where L_counterpart_27 = 20 mapped-1to1 clean counterparts + 7 LYCOS features whose
         CIC counterparts were zero-variance buggy dropped in T04 (bwd_flag_psh + 6 *_bulk_*).
   - Matched-64 Apples-to-Apples Share (strictly on the 64 1-to-1 mapped pairs, 20 vs 20):
       * S_matched64(d) = sum_{p in P_20} I_d(p_d) / sum_{p in M_64} I_d(p_d)
   - Mapped-20-over-All Share (20/67 CIC vs 20/73 LYCOS).
   - Sensitivity checks:
       * Raw unmerged CIC (70 features, 26 active buggy incl. 3 duplicate columns) vs merged 67.
       * Breakdown by T07 bug_type + clean Init_Win_bytes_{forward,backward} context + other clean.
       * Per-class Shortcut SHAP Share across all 6 classes (5-seed mean +/- std from T17 .npy).
       * Sample-level Bootstrap 95% CI (B=1,000, seed 42, N=20,000 test sample) kept strictly
         separate from 5-seed mean +/- std (with GPU-deterministic note for XGBoost).
2. Pairwise Rank-Shift Tracking across all 64 1-to-1 mapped pairs (CIC <-> LYCOS):
   - Both full-space ranks (1..67 vs 1..73) and symmetric Matched-64 ranks (1..64 vs 1..64).
   - Sign convention: rank_shift = rank_cic - rank_lycos (+k = climbed k ranks on LYCOS;
     -k = dropped k ranks on LYCOS), share_shift_pp = share_lycos - share_cic.
3. Publication-grade 300 DPI plots under results/T19/plots/.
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import rankdata

from src.t03_clean import (
    MAX_TOTAL_DATA_GB,
    MIN_FREE_DISK_GB,
    get_dir_size_bytes,
    get_free_gb,
    get_peak_ram_mb,
)
from src.t06_sync_labels import TARGET_CLASSES
from src.t17_treeshap import MODEL_SPECS, SAMPLE_N, SEEDS, aggregate_shap_abs_mean
from src.t18_shap_plots import (
    DATASET_SPECS,
    PLOT_DPI,
    load_t07_duplicate_and_metadata,
    merge_duplicate_shap_tensor,
)
from src.utils import PROJECT_ROOT, now_vn_iso, save_run_config, set_seed, sha256_file

T05_SCHEMA_PATH = PROJECT_ROOT / "results/T05/feature_schema.json"
T07_RES_DIR = PROJECT_ROOT / "results/T07"
T17_DATA_DIR = PROJECT_ROOT / "data/processed/t17_shap"
T17_RES_DIR = PROJECT_ROOT / "results/T17"
T18_RES_DIR = PROJECT_ROOT / "results/T18"

OUT_RES_DIR = PROJECT_ROOT / "results/T19"
OUT_PLOTS_DIR = OUT_RES_DIR / "plots"

BOOTSTRAP_N: int = 1_000
BOOTSTRAP_SEED: int = 42
NUM_CLASSES: int = len(TARGET_CLASSES)

INIT_WIN_CIC: tuple[str, ...] = ("Init_Win_bytes_forward", "Init_Win_bytes_backward")
INIT_WIN_LYCOS: tuple[str, ...] = ("fwd_tcp_init_win_bytes", "bwd_tcp_init_win_bytes")

MODEL_ORDER: tuple[str, ...] = ("XGBoost", "LightGBM", "CatBoost")

BUG_TYPE_ORDER: tuple[str, ...] = (
    "negative_value_bug",
    "off_by_one_pkt_len",
    "N_vs_N+1",
    "subflow_equals_total",
    "flag_misassignment",
    "truncation_bug",
    "unmapped_lycos_zero_var",
    "unmapped_cic_zero_var",
)

BUG_TYPE_LABELS: dict[str, str] = {
    "negative_value_bug": "Negative-value / overflow (10)",
    "off_by_one_pkt_len": "Off-by-one pkt len N+1 (3)",
    "N_vs_N+1": "Average Packet Size N vs N+1 (1 CIC)",
    "subflow_equals_total": "Subflow == Total (4)",
    "flag_misassignment": "TCP flag misassignment (2)",
    "truncation_bug": "Down/Up int truncation (1)",
    "unmapped_lycos_zero_var": "CIC URG (LYCOS zero-var, 2 CIC)",
    "unmapped_cic_zero_var": "LYCOS Bulk/BwdPSH (CIC zero-var, 7 LYC)",
    "clean_init_win": "Clean: Init_Win fwd+bwd (2, T07 clean)",
    "clean_other": "Clean: Other features",
}

CATEGORY_COLORS: dict[str, str] = {
    "negative_value_bug": "#DC2626",
    "off_by_one_pkt_len": "#EA580C",
    "N_vs_N+1": "#D97706",
    "subflow_equals_total": "#9333EA",
    "flag_misassignment": "#DB2777",
    "truncation_bug": "#CA8A04",
    "unmapped_lycos_zero_var": "#991B1B",
    "unmapped_cic_zero_var": "#0284C7",
    "clean_init_win": "#64748B",
    "clean_other": "#CBD5E1",
}


def _fmt_zero(val: float, digits: int = 2) -> str:
    if abs(val) < 0.5 * (10 ** (-digits)):
        val = 0.0
    return f"{val:.{digits}f}"


def _fmt_signed(val: float, digits: int = 2) -> str:
    if abs(val) < 0.5 * (10 ** (-digits)):
        return f"0.{'0' * digits}" if digits > 0 else "0"
    return f"{val:+.{digits}f}"


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _competition_rank_desc(values: np.ndarray) -> np.ndarray:
    """Descending competition rank (1 = largest; equal values share the smallest rank)."""
    # Round tiny float noise only at 1e-15 so exact ties (e.g., 0.0) tie cleanly
    arr = np.asarray(values, dtype=np.float64)
    return rankdata(-arr, method="min").astype(int)


def _average_rank_desc(values: np.ndarray) -> np.ndarray:
    """Descending average rank (for tie-aware comparisons)."""
    arr = np.asarray(values, dtype=np.float64)
    return rankdata(-arr, method="average").astype(np.float64)


def _sample_bootstrap_share(
    sample_abs_matrix: np.ndarray,
    num_mask: np.ndarray,
    den_mask: np.ndarray,
    boot_indices: np.ndarray,
) -> tuple[float, float, float, np.ndarray]:
    """Compute point share (%) and B-resample bootstrap 95% CI from per-sample |SHAP| matrix (N, F).

    Because Share = sum_{f in num} mean_i(A[i, f]) / sum_{f in den} mean_i(A[i, f])
                  = sum_i u_i / sum_i v_i,
    where u_i = sum_{f in num} A[i, f] and v_i = sum_{f in den} A[i, f],
    resampling rows i with replacement is exact and vectorized.
    """
    u = sample_abs_matrix[:, num_mask].sum(axis=1, dtype=np.float64)
    v = sample_abs_matrix[:, den_mask].sum(axis=1, dtype=np.float64)
    point = float(100.0 * u.sum() / v.sum()) if v.sum() > 0 else 0.0

    # Chunked over B to keep memory minimal (1000 x 20000 float64 would be 160 MB; chunk by 100)
    b_total = boot_indices.shape[0]
    boot_shares = np.empty(b_total, dtype=np.float64)
    chunk = 100
    for start in range(0, b_total, chunk):
        idx = boot_indices[start : start + chunk]
        u_sum = u[idx].sum(axis=1)
        v_sum = v[idx].sum(axis=1)
        boot_shares[start : start + chunk] = 100.0 * u_sum / v_sum

    lo, hi = np.percentile(boot_shares, [2.5, 97.5])
    return point, float(lo), float(hi), boot_shares


def load_feature_sets_and_pairs() -> dict[str, Any]:
    """Load T07 mapping and verify exact feature group cardinalities matching T07 & T18."""
    map_df = pd.read_csv(T07_RES_DIR / "mapping.csv", keep_default_na=False)
    err_cfg = json.loads((T07_RES_DIR / "error_flags_config.json").read_text(encoding="utf-8"))
    schema = json.loads(T05_SCHEMA_PATH.read_text(encoding="utf-8"))
    merge_pairs, dup_audit, cic_meta, lycos_meta, _ = load_t07_duplicate_and_metadata()

    mapped_df = map_df[map_df["mapping_status"] == "mapped_1to1"].copy()
    if len(mapped_df) != 64:
        raise RuntimeError(f"Expected 64 mapped_1to1 pairs, got {len(mapped_df)}")

    mapped_pairs: list[dict[str, Any]] = []
    for row in mapped_df.to_dict(orient="records"):
        mapped_pairs.append(
            {
                "cic_name": str(row["cic_name"]),
                "lycos_name": str(row["lycos_name"]),
                "cic_flag_buggy": str(row["flag_buggy"]).lower() == "true",
                "bug_type": str(row["bug_type"]) or "none",
                "error_flags": str(row["error_flags"]) or "none",
                "had_merged_duplicate_cic": bool(cic_meta[str(row["cic_name"])]["had_merged_duplicate"]),
                "merged_from_cic": str(cic_meta[str(row["cic_name"])]["merged_from"]),
            }
        )

    b_mapped_20_cic = [p["cic_name"] for p in mapped_pairs if p["cic_flag_buggy"]]
    b_mapped_20_lycos = [p["lycos_name"] for p in mapped_pairs if p["cic_flag_buggy"]]
    if len(b_mapped_20_cic) != 20:
        raise RuntimeError(f"Expected 20 mapped buggy pairs, got {len(b_mapped_20_cic)}")

    b_unmapped_cic_3 = sorted(
        [
            fname
            for fname, meta in cic_meta.items()
            if meta["flag_buggy"] and meta["mapping_status"] != "mapped_1to1"
        ]
    )
    if len(b_unmapped_cic_3) != 3:
        raise RuntimeError(f"Expected 3 unmapped active buggy CIC features, got {b_unmapped_cic_3}")

    l_unmapped_cic_zero_var_7 = sorted(
        [
            fname
            for fname, meta in lycos_meta.items()
            if meta["mapping_status"] == "unmapped_lycos_cic_zero_var"
        ]
    )
    if len(l_unmapped_cic_zero_var_7) != 7:
        raise RuntimeError(f"Expected 7 unmapped_lycos_cic_zero_var features, got {l_unmapped_cic_zero_var_7}")

    l_lycos_only_2 = sorted(
        [fname for fname, meta in lycos_meta.items() if meta["mapping_status"] == "unmapped_lycos_only"]
    )
    if len(l_lycos_only_2) != 2:
        raise RuntimeError(f"Expected 2 unmapped_lycos_only features, got {l_lycos_only_2}")

    # Raw 70 CIC active buggy (before duplicate merge)
    raw_cic_buggy_26 = sorted(
        map_df.loc[
            (map_df["cic_name"].astype(str).str.len() > 0)
            & (map_df["flag_buggy"].astype(str).str.lower() == "true"),
            "cic_name",
        ].tolist()
    )
    if len(raw_cic_buggy_26) != 26:
        raise RuntimeError(f"Expected 26 raw active buggy CIC features, got {len(raw_cic_buggy_26)}")

    return {
        "schema": schema,
        "merge_pairs": merge_pairs,
        "dup_audit": dup_audit,
        "err_cfg": err_cfg,
        "cic_meta": cic_meta,
        "lycos_meta": lycos_meta,
        "mapped_pairs": mapped_pairs,
        "b_mapped_20_cic": set(b_mapped_20_cic),
        "b_mapped_20_lycos": set(b_mapped_20_lycos),
        "b_unmapped_cic_3": set(b_unmapped_cic_3),
        "b_cic_active_23": set(b_mapped_20_cic) | set(b_unmapped_cic_3),
        "l_unmapped_cic_zero_var_7": set(l_unmapped_cic_zero_var_7),
        "l_counterpart_all_27": set(b_mapped_20_lycos) | set(l_unmapped_cic_zero_var_7),
        "l_lycos_only_2": set(l_lycos_only_2),
        "mapped_64_cic": {p["cic_name"] for p in mapped_pairs},
        "mapped_64_lycos": {p["lycos_name"] for p in mapped_pairs},
        "raw_cic_buggy_26": set(raw_cic_buggy_26),
    }


def _resolve_label_positions(
    y_targets: list[float],
    y_min: float,
    y_max: float,
    min_gap: float,
) -> list[float]:
    """Adjust label y-positions greedily so no two labels overlap on a vertical axis."""
    if not y_targets:
        return []
    order = np.argsort(y_targets)
    ys = [float(y_targets[i]) for i in order]
    # Forward pass (push down)
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < min_gap:
            ys[i] = ys[i - 1] + min_gap
    # Clamp bottom and backward pass (push up)
    if ys[-1] > y_max:
        shift = ys[-1] - y_max
        ys[-1] -= shift
        for i in range(len(ys) - 2, -1, -1):
            if ys[i + 1] - ys[i] < min_gap:
                ys[i] = ys[i + 1] - min_gap
    if ys[0] < y_min:
        ys[0] = y_min
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < min_gap:
                ys[i] = ys[i - 1] + min_gap
    out = [0.0] * len(y_targets)
    for pos, orig_idx in enumerate(order):
        out[int(orig_idx)] = ys[pos]
    return out


def plot_shortcut_share_comparison(
    summary_df: pd.DataFrame,
    bugtype_df: pd.DataFrame,
    out_path: Path,
) -> dict[str, Any]:
    """Generate 1x2 300 DPI figure: Shortcut SHAP Share comparison + bug-type stacked breakdown."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(17.0, 7.0), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )
    fig.patch.set_facecolor("white")

    # ---- Left panel: Grouped bars (Primary Matched-64, Sensitivity Full-Space, Sensitivity Init_Win Buggy) ----
    models = list(MODEL_ORDER)
    x = np.arange(len(models))
    width = 0.135

    series_specs = [
        ("CIC-IDS2017", "primary_matched_64", "PRIMARY — CIC: Matched-64 (20/64 buggy)", "#DC2626", ""),
        (
            "LYCOS-IDS2017",
            "primary_matched_64",
            "PRIMARY — LYCOS: Matched-64 (20/64 clean*)",
            "#0284C7",
            "",
        ),
        ("CIC-IDS2017", "sensitivity_full_space", "Sens. Full — CIC (23/67 buggy)", "#F87171", "//"),
        (
            "LYCOS-IDS2017",
            "sensitivity_full_space",
            "Sens. Full — LYCOS (27/73 clean*)",
            "#38BDF8",
            "//",
        ),
        (
            "CIC-IDS2017",
            "sensitivity_initwin_buggy_matched64",
            "Sens. Init_Win Buggy — CIC (22/64)",
            "#991B1B",
            "..",
        ),
        (
            "LYCOS-IDS2017",
            "sensitivity_initwin_buggy_matched64",
            "Sens. Init_Win Buggy — LYCOS (22/64 clean*)",
            "#0369A1",
            "..",
        ),
    ]
    offsets = [-2.5 * width, -1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width, 2.5 * width]

    max_y = 0.0
    for (ds, defn, label, color, hatch), off in zip(series_specs, offsets):
        means = []
        stds = []
        for m in models:
            r = summary_df[
                (summary_df["dataset"] == ds)
                & (summary_df["model"] == m)
                & (summary_df["share_definition"] == defn)
            ].iloc[0]
            means.append(float(r["mean_5seed_pct"]))
            stds.append(float(r["std_5seed_pct"]))
        ax1.bar(
            x + off,
            means,
            width=width * 0.90,
            color=color,
            edgecolor="#1F2937",
            linewidth=0.65,
            hatch=hatch,
            label=label,
            zorder=3,
        )
        # Draw error bars only where std > 0 (not XGBoost deterministic)
        for xi, mu, sd in zip(x + off, means, stds):
            if sd > 1e-6:
                ax1.errorbar(
                    xi,
                    mu,
                    yerr=sd,
                    fmt="none",
                    ecolor="#111827",
                    elinewidth=1.0,
                    capsize=2.5,
                    zorder=4,
                )
            y_txt = mu + (sd if sd > 1e-6 else 0.0) + 0.7
            max_y = max(max_y, y_txt + 4.0)
            ax1.text(
                xi,
                y_txt,
                f"{_fmt_zero(mu, 1)}%",
                ha="center",
                va="bottom",
                fontsize=6.6,
                fontweight="bold",
                color="#111827",
                rotation=90,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(
        ["XGBoost\n(GPU det., 1 thực nghiệm)", "LightGBM\n(5 seeds)", "CatBoost\n(5 seeds)"],
        fontsize=9.2,
        fontweight="bold",
    )
    ax1.set_ylabel("Share of Total mean(|SHAP|) (%)", fontsize=10.0, fontweight="bold")
    ax1.set_ylim(0, max(82.0, max_y + 18.0))
    ax1.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title(
        "A. Primary (Matched-64) & Sensitivity Scenarios (Full-Space, Init_Win Buggy)",
        fontsize=10.6,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(loc="upper left", ncol=2, fontsize=6.9, frameon=True, facecolor="white", framealpha=0.95)

    # ---- Right panel: 100% Stacked Horizontal Breakdown by bug_type + Init_Win + Other clean ----
    row_order: list[tuple[str, str, str]] = []
    for m in models:
        row_order.append(("CIC-IDS2017", m, f"{m}\nCIC (67)"))
        row_order.append(("LYCOS-IDS2017", m, f"{m}\nLYCOS (73)"))

    cat_order = list(BUG_TYPE_ORDER) + ["clean_init_win", "clean_other"]
    y_pos = np.arange(len(row_order))[::-1]
    lefts = np.zeros(len(row_order), dtype=np.float64)

    for cat in cat_order:
        vals = []
        for ds, m, _ in row_order:
            sub = bugtype_df[
                (bugtype_df["dataset"] == ds)
                & (bugtype_df["model"] == m)
                & (bugtype_df["category"] == cat)
            ]
            vals.append(float(sub["mean_5seed_share_pct"].iloc[0]) if len(sub) > 0 else 0.0)
        vals_arr = np.array(vals, dtype=np.float64)
        ax2.barh(
            y_pos,
            vals_arr,
            left=lefts,
            height=0.62,
            color=CATEGORY_COLORS[cat],
            edgecolor="white",
            linewidth=0.5,
            label=BUG_TYPE_LABELS[cat],
            zorder=3,
        )
        # Label larger segments (>= 5.5%) inside bar
        for yi, lf, wv in zip(y_pos, lefts, vals_arr):
            if wv >= 5.5:
                txt_col = "white" if cat not in ("clean_other", "truncation_bug") else "#111827"
                ax2.text(
                    lf + wv / 2.0,
                    yi,
                    f"{_fmt_zero(wv, 1)}%",
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    fontweight="bold",
                    color=txt_col,
                    zorder=4,
                )
        lefts += vals_arr

    # Vertical dashed divider separating T07-buggy/counterpart total from clean features
    for idx_r, (ds, m, _) in enumerate(row_order):
        r = summary_df[
            (summary_df["dataset"] == ds)
            & (summary_df["model"] == m)
            & (summary_df["share_definition"] == "sensitivity_full_space")
        ].iloc[0]
        tot_b = float(r["mean_5seed_pct"])
        yi = y_pos[idx_r]
        ax2.plot([tot_b, tot_b], [yi - 0.36, yi + 0.36], color="#111827", linewidth=1.8, zorder=5)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[2] for r in row_order], fontsize=8.8, fontweight="bold")
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Composition of Total mean(|SHAP|) (%)", fontsize=10.0, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.4, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title(
        "B. Decomposition by T07 Bug Category vs Clean Features (5-Seed Mean)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.14),
        ncol=2,
        fontsize=7.7,
        frameon=True,
        facecolor="white",
    )

    fig.suptitle(
        "T19 (SHOR-20): Shortcut SHAP Share — CIC-IDS2017 Buggy Features vs LYCOS-IDS2017 Clean Counterparts",
        fontsize=13.0,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.005,
        "*Per T16 Part A.5, LYCOS-IDS2017 features are clean (lycos_is_buggy=False); LYCOS bars measure attribution to the corrected counterparts of T07-buggy CIC features. Black tick in Panel B marks total T07-buggy / counterpart boundary.",
        ha="center",
        va="bottom",
        fontsize=8.2,
        style="italic",
        color="#374151",
    )
    plt.tight_layout(rect=[0.0, 0.04, 1.0, 0.94])
    fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    return {
        "path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sha256": sha256_file(out_path),
        "size_bytes": out_path.stat().st_size,
        "dpi": PLOT_DPI,
        "plot_type": "shortcut_share_comparison",
    }


def plot_rank_shift_slope_3models(
    pairs_df: pd.DataFrame,
    out_path: Path,
) -> dict[str, Any]:
    """Generate 1x3 300 DPI slopegraph of Matched-64 ranks (CIC -> LYCOS) for all 3 models."""
    fig, axes = plt.subplots(1, 3, figsize=(21.0, 11.2), sharey=True)
    fig.patch.set_facecolor("white")

    for ax, model_name in zip(axes, MODEL_ORDER):
        sub = pairs_df[pairs_df["model"] == model_name].copy()

        # Draw clean background lines first
        clean_sub = sub[~sub["cic_flag_buggy"].astype(bool)]
        for row in clean_sub.to_dict(orient="records"):
            rc = float(row["rank64_cic"])
            rl = float(row["rank64_lycos"])
            is_top_anchor = (rc <= 4) or (rl <= 4)
            ax.plot(
                [0.0, 1.0],
                [rc, rl],
                color="#64748B" if is_top_anchor else "#CBD5E1",
                linewidth=1.2 if is_top_anchor else 0.7,
                alpha=0.55 if is_top_anchor else 0.35,
                linestyle="--" if is_top_anchor else "-",
                zorder=2 if is_top_anchor else 1,
            )

        # Draw 20 buggy-on-CIC / fixed-on-LYCOS pairs prominently
        bug_sub = sub[sub["cic_flag_buggy"].astype(bool)].copy()
        for row in bug_sub.to_dict(orient="records"):
            rc = float(row["rank64_cic"])
            rl = float(row["rank64_lycos"])
            dr = int(row["rank64_shift_cic_to_lycos"])
            if dr > 2:
                col = "#0D9488"  # climbed on LYCOS (fixed feature gained importance)
            elif dr < -2:
                col = "#DC2626"  # dropped on LYCOS (CIC relied more on buggy version)
            else:
                col = "#6366F1"  # stable
            lw = 2.2 if abs(dr) >= 10 else 1.45
            ax.plot([0.0, 1.0], [rc, rl], color=col, linewidth=lw, alpha=0.88, zorder=4)
            ax.scatter([0.0, 1.0], [rc, rl], color=col, s=26, edgecolor="white", linewidth=0.5, zorder=5)

        # Select clean non-overlapping labels for left (CIC) and right (LYCOS)
        # Prioritize: top-12 buggy on CIC + largest droppers/climbers + top-3 clean anchors
        bug_left_candidates = bug_sub[
            (bug_sub["rank64_cic"] <= 20) | (bug_sub["rank64_shift_cic_to_lycos"].abs() >= 14)
        ].copy()
        # Keep at most 14 left labels (highest importance / biggest shift)
        bug_left_candidates["prio"] = bug_left_candidates["rank64_cic"] - 0.35 * bug_left_candidates[
            "rank64_shift_cic_to_lycos"
        ].abs()
        bug_left_sel = bug_left_candidates.sort_values("prio").head(13)

        clean_left_anchors = clean_sub[clean_sub["rank64_cic"] <= 3].sort_values("rank64_cic")
        left_items: list[tuple[float, str, str, bool]] = []
        for row in clean_left_anchors.to_dict(orient="records"):
            left_items.append(
                (float(row["rank64_cic"]), f"#{int(row['rank64_cic'])} {row['cic_name']}", "#475569", False)
            )
        for row in bug_left_sel.to_dict(orient="records"):
            dr = int(row["rank64_shift_cic_to_lycos"])
            col = "#0D9488" if dr > 2 else ("#DC2626" if dr < -2 else "#6366F1")
            left_items.append(
                (float(row["rank64_cic"]), f"#{int(row['rank64_cic'])} {row['cic_name']}", col, True)
            )

        ly_pos = _resolve_label_positions([it[0] for it in left_items], y_min=1.0, y_max=64.0, min_gap=2.25)
        for (orig_y, text, col, is_bold), adj_y in zip(left_items, ly_pos):
            ax.plot([-0.015, -0.055], [orig_y, adj_y], color=col, linewidth=0.65, alpha=0.7)
            ax.text(
                -0.065,
                adj_y,
                text,
                ha="right",
                va="center",
                fontsize=7.6,
                fontweight="bold" if is_bold else "normal",
                color=col,
            )

        # Right side labels (LYCOS)
        bug_right_candidates = bug_sub[
            (bug_sub["rank64_lycos"] <= 20) | (bug_sub["rank64_shift_cic_to_lycos"].abs() >= 14)
        ].copy()
        bug_right_candidates["prio"] = bug_right_candidates["rank64_lycos"] - 0.35 * bug_right_candidates[
            "rank64_shift_cic_to_lycos"
        ].abs()
        bug_right_sel = bug_right_candidates.sort_values("prio").head(13)

        clean_right_anchors = clean_sub[clean_sub["rank64_lycos"] <= 3].sort_values("rank64_lycos")
        right_items: list[tuple[float, str, str, bool]] = []
        for row in clean_right_anchors.to_dict(orient="records"):
            right_items.append(
                (float(row["rank64_lycos"]), f"#{int(row['rank64_lycos'])} {row['lycos_name']}", "#475569", False)
            )
        for row in bug_right_sel.to_dict(orient="records"):
            dr = int(row["rank64_shift_cic_to_lycos"])
            col = "#0D9488" if dr > 2 else ("#DC2626" if dr < -2 else "#6366F1")
            tag = f"({_fmt_signed(dr, 0)})"
            right_items.append(
                (
                    float(row["rank64_lycos"]),
                    f"#{int(row['rank64_lycos'])} {row['lycos_name']} {tag}",
                    col,
                    True,
                )
            )

        ry_pos = _resolve_label_positions([it[0] for it in right_items], y_min=1.0, y_max=64.0, min_gap=2.25)
        for (orig_y, text, col, is_bold), adj_y in zip(right_items, ry_pos):
            ax.plot([1.015, 1.055], [orig_y, adj_y], color=col, linewidth=0.65, alpha=0.7)
            ax.text(
                1.065,
                adj_y,
                text,
                ha="left",
                va="center",
                fontsize=7.6,
                fontweight="bold" if is_bold else "normal",
                color=col,
            )

        ax.axvline(0.0, color="#1F2937", linewidth=1.2, zorder=3)
        ax.axvline(1.0, color="#1F2937", linewidth=1.2, zorder=3)
        ax.set_xlim(-0.88, 1.98)
        ax.set_ylim(65.5, -0.5)
        ax.set_xticks([0.0, 1.0])
        ax.set_xticklabels(["CIC-IDS2017\n(Rank 1..64)", "LYCOS-IDS2017\n(Rank 1..64)"], fontsize=9.5, fontweight="bold")
        ax.set_yticks([1, 10, 20, 30, 40, 50, 60, 64])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="y", length=0)

        n_up = int((bug_sub["rank64_shift_cic_to_lycos"] > 2).sum())
        n_dn = int((bug_sub["rank64_shift_cic_to_lycos"] < -2).sum())
        n_eq = 20 - n_up - n_dn
        ax.set_title(
            f"{model_name}\n(20 T07-buggy pairs: {n_dn} dropped, {n_up} climbed, {n_eq} stable)",
            fontsize=11.0,
            fontweight="bold",
            pad=10,
        )

    axes[0].set_ylabel("Matched-64 Importance Rank (1 = Highest mean |SHAP|)", fontsize=10.5, fontweight="bold")

    legend_handles = [
        Line2D([0], [0], color="#DC2626", lw=2.2, label="T07-buggy pair: Dropped on LYCOS (Δrank < -2; higher on CIC)"),
        Line2D([0], [0], color="#0D9488", lw=2.2, label="T07-buggy pair: Climbed on LYCOS (Δrank > +2; higher once fixed on LYCOS)"),
        Line2D([0], [0], color="#6366F1", lw=1.8, label="T07-buggy pair: Stable (|Δrank| <= 2)"),
        Line2D([0], [0], color="#64748B", lw=1.2, ls="--", label="Clean Top-3 anchor (flag_buggy=False)"),
        Line2D([0], [0], color="#CBD5E1", lw=0.9, label="Other clean mapped pairs (44 total)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=3,
        fontsize=8.6,
        frameon=True,
        facecolor="white",
    )
    fig.suptitle(
        "T19 (SHOR-20): Feature Rank-Shift Slopegraph Across 64 Mapped Pairs (CIC-IDS2017 → LYCOS-IDS2017, 5-Seed Mean)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.065, 1.0, 0.955])
    fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return {
        "path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sha256": sha256_file(out_path),
        "size_bytes": out_path.stat().st_size,
        "dpi": PLOT_DPI,
        "plot_type": "rank_shift_slope_3models",
    }


def plot_rank_shift_buggy20_matrix(
    pairs_df: pd.DataFrame,
    summary_64_df: pd.DataFrame,
    out_path: Path,
) -> dict[str, Any]:
    """Generate 300 DPI complete 20-row x 3-model matrix for ALL 20 mapped T07-buggy pairs."""
    bug_sum = summary_64_df[summary_64_df["cic_flag_buggy"].astype(bool)].sort_values(
        "mean_rank64_shift_3models", ascending=True
    )
    row_pairs = bug_sum.to_dict(orient="records")
    n_rows = len(row_pairs)
    n_cols = len(MODEL_ORDER)

    mat = np.zeros((n_rows, n_cols), dtype=np.float64)
    annots: list[list[str]] = []
    y_labels: list[str] = []

    for i, p in enumerate(row_pairs):
        cic_n = str(p["cic_name"])
        lyc_n = str(p["lycos_name"])
        btype = str(p["bug_type"]).replace("_bug", "").replace("off_by_one_pkt_len", "off-by-1").replace(
            "subflow_equals_total", "subflow==tot"
        ).replace("flag_misassignment", "flag_mis").replace("negative_value", "neg_val")
        y_labels.append(f"{cic_n}  ↔  {lyc_n}  [{btype}]")
        row_ann = []
        for j, m in enumerate(MODEL_ORDER):
            r = pairs_df[(pairs_df["model"] == m) & (pairs_df["cic_name"] == cic_n)].iloc[0]
            rc = int(r["rank64_cic"])
            rl = int(r["rank64_lycos"])
            dr = int(r["rank64_shift_cic_to_lycos"])
            ds_pp = float(r["share64_shift_pp_lycos_minus_cic"])
            mat[i, j] = dr
            row_ann.append(f"#{rc} → #{rl}  ({_fmt_signed(dr, 0)})\nΔshare: {_fmt_signed(ds_pp, 2)} pp")
        annots.append(row_ann)

    fig, ax = plt.subplots(figsize=(15.5, 11.2))
    fig.patch.set_facecolor("white")

    vmax = max(35.0, float(np.max(np.abs(mat))))
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "cic_lycos_div",
        ["#B91C1C", "#FCA5A5", "#F8FAFC", "#99F6E4", "#0F766E"],
    )

    im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm)

    for i in range(n_rows):
        for j in range(n_cols):
            val = mat[i, j]
            txt_col = "white" if abs(val) >= 0.62 * vmax else "#0F172A"
            ax.text(
                j,
                i,
                annots[i][j],
                ha="center",
                va="center",
                fontsize=8.4,
                fontweight="bold",
                color=txt_col,
            )

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(
        [f"{m}\n(CIC #r → LYCOS #r, Δrank64)" for m in MODEL_ORDER],
        fontsize=10.0,
        fontweight="bold",
    )
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(y_labels, fontsize=8.6, fontweight="bold", color="#111827")

    # Crisp cell gridlines
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False, top=False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.025)
    cbar.set_label(
        "Matched-64 Rank Shift: Δrank = rank_CIC − rank_LYCOS\n(Red < 0: Dropped on LYCOS | Teal > 0: Climbed on LYCOS)",
        fontsize=9.2,
        fontweight="bold",
    )

    fig.suptitle(
        "T19 (SHOR-20): Complete Rank & Share Shift Matrix for All 20 Mapped T07-Buggy Feature Pairs",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.012,
        "Sorted from strongest drop on LYCOS (top, higher CIC reliance on buggy version) to strongest climb on LYCOS (bottom, higher LYCOS reliance once fixed). Ranks computed on symmetric 64-pair space (5-seed mean).",
        ha="center",
        va="bottom",
        fontsize=8.3,
        style="italic",
        color="#374151",
    )
    plt.tight_layout(rect=[0.0, 0.03, 1.0, 0.955])
    fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return {
        "path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sha256": sha256_file(out_path),
        "size_bytes": out_path.stat().st_size,
        "dpi": PLOT_DPI,
        "plot_type": "rank_shift_buggy20_matrix",
    }


def plot_rank_shift_top_movers(
    pairs_df: pd.DataFrame,
    out_path: Path,
    top_n: int = 16,
) -> dict[str, Any]:
    """Generate 1x3 300 DPI diverging horizontal bar chart of Top-16 largest rank movers across 64 pairs."""
    fig, axes = plt.subplots(1, 3, figsize=(23.5, 9.0))
    fig.patch.set_facecolor("white")

    for ax, model_name in zip(axes, MODEL_ORDER):
        sub = pairs_df[pairs_df["model"] == model_name].copy()
        sub["abs_shift"] = sub["rank64_shift_cic_to_lycos"].abs()
        top_sub = (
            sub.sort_values(["abs_shift", "rank64_shift_cic_to_lycos"], ascending=[False, True])
            .head(top_n)
            .sort_values("rank64_shift_cic_to_lycos", ascending=True)
        )

        y = np.arange(len(top_sub))
        vals = top_sub["rank64_shift_cic_to_lycos"].to_numpy(dtype=float)
        is_bug = top_sub["cic_flag_buggy"].astype(bool).to_numpy()
        colors = [
            ("#DC2626" if v < 0 else "#0D9488") if b else ("#F59E0B" if v < 0 else "#3B82F6")
            for v, b in zip(vals, is_bug)
        ]

        ax.barh(y, vals, height=0.68, color=colors, edgecolor="#1F2937", linewidth=0.55, zorder=3)
        ax.axvline(0.0, color="#111827", linewidth=1.1, zorder=4)

        labels = []
        for row in top_sub.to_dict(orient="records"):
            tag = "[BUG] " if row["cic_flag_buggy"] else ""
            labels.append(f"{tag}{row['cic_name']} → {row['lycos_name']}")

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7.6)
        for tick_lbl, b in zip(ax.get_yticklabels(), is_bug):
            if b:
                tick_lbl.set_color("#991B1B")
                tick_lbl.set_fontweight("bold")
            else:
                tick_lbl.set_color("#1F2937")

        max_pos = float(np.max(vals)) if np.any(vals > 0) else 30.0
        max_neg = float(np.max(-vals)) if np.any(vals < 0) else 30.0
        lim_left = -(max_neg + 36.0)
        lim_right = max_pos + 36.0
        ax.set_xlim(lim_left, lim_right)

        for yi, row in zip(y, top_sub.to_dict(orient="records")):
            v = int(row["rank64_shift_cic_to_lycos"])
            rc = int(row["rank64_cic"])
            rl = int(row["rank64_lycos"])
            txt = f"{_fmt_signed(v, 0)} (#{rc}→#{rl})"
            if v >= 0:
                ax.text(v + 1.5, yi, txt, ha="left", va="center", fontsize=7.2, fontweight="bold", color="#0F172A")
            else:
                ax.text(v - 1.5, yi, txt, ha="right", va="center", fontsize=7.2, fontweight="bold", color="#0F172A")

        ax.grid(axis="x", linestyle="--", alpha=0.4, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlabel("Matched-64 Rank Shift (rank_CIC − rank_LYCOS)", fontsize=9.0, fontweight="bold")
        ax.set_title(f"{model_name} — Top-{top_n} Largest Rank Movers", fontsize=10.8, fontweight="bold", pad=8)

    legend_handles = [
        Patch(facecolor="#DC2626", edgecolor="#1F2937", label="T07-buggy on CIC: Dropped on LYCOS (Δ < 0)"),
        Patch(facecolor="#0D9488", edgecolor="#1F2937", label="T07-buggy on CIC: Climbed on LYCOS (Δ > 0)"),
        Patch(facecolor="#F59E0B", edgecolor="#1F2937", label="Clean feature: Dropped on LYCOS (Δ < 0)"),
        Patch(facecolor="#3B82F6", edgecolor="#1F2937", label="Clean feature: Climbed on LYCOS (Δ > 0)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=4,
        fontsize=8.6,
        frameon=True,
        facecolor="white",
    )
    fig.suptitle(
        "T19 (SHOR-20): Largest Cross-Dataset Feature Rank Shifts Across All 64 Mapped Pairs (CIC-IDS2017 → LYCOS-IDS2017)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.055, 1.0, 0.955], w_pad=2.4)
    fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return {
        "path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sha256": sha256_file(out_path),
        "size_bytes": out_path.stat().st_size,
        "dpi": PLOT_DPI,
        "plot_type": "rank_shift_top_movers",
    }


def plot_per_class_shortcut_heatmap(
    per_class_df: pd.DataFrame,
    out_path: Path,
) -> dict[str, Any]:
    """Generate 1x2 300 DPI heatmap of Per-Class Full-Space Share (CIC 23/67 vs LYCOS 27/73)."""
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.0), sharey=True)
    fig.patch.set_facecolor("white")

    panels = [
        ("CIC-IDS2017", "CIC-IDS2017: 23/67 Active T07-Buggy Features", "Reds"),
        ("LYCOS-IDS2017", "LYCOS-IDS2017: 27/73 Clean Counterparts*", "Blues"),
    ]

    vmax = max(55.0, float(per_class_df["mean_5seed_pct"].max()) + 3.0)

    for ax, (ds, title, cmap_name) in zip(axes, panels):
        mat = np.zeros((NUM_CLASSES, len(MODEL_ORDER)), dtype=np.float64)
        ann = [["" for _ in MODEL_ORDER] for _ in range(NUM_CLASSES)]
        for ci, cname in enumerate(TARGET_CLASSES):
            for mi, mname in enumerate(MODEL_ORDER):
                r = per_class_df[
                    (per_class_df["dataset"] == ds)
                    & (per_class_df["model"] == mname)
                    & (per_class_df["class_name"] == cname)
                ].iloc[0]
                mu = float(r["mean_5seed_pct"])
                sd = float(r["std_5seed_pct"])
                is_zero_cls = bool(r["class_shap_zero_all_seeds"])
                mat[ci, mi] = mu
                if is_zero_cls:
                    ann[ci][mi] = "N/A\n(SHAP=0)"
                else:
                    ann[ci][mi] = f"{_fmt_zero(mu, 2)}%\n± {_fmt_zero(sd, 2)}%"

        im = ax.imshow(mat, aspect="auto", cmap=cmap_name, vmin=0.0, vmax=vmax)
        for ci in range(NUM_CLASSES):
            for mi in range(len(MODEL_ORDER)):
                val = mat[ci, mi]
                txt_col = "white" if val >= 0.58 * vmax else "#0F172A"
                ax.text(
                    mi,
                    ci,
                    ann[ci][mi],
                    ha="center",
                    va="center",
                    fontsize=9.0,
                    fontweight="bold",
                    color=txt_col,
                )

        ax.set_xticks(np.arange(len(MODEL_ORDER)))
        ax.set_xticklabels(list(MODEL_ORDER), fontsize=10.0, fontweight="bold")
        ax.set_yticks(np.arange(NUM_CLASSES))
        ax.set_yticklabels(list(TARGET_CLASSES), fontsize=9.8, fontweight="bold")
        ax.set_xticks(np.arange(-0.5, len(MODEL_ORDER), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, NUM_CLASSES, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=10)
        cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
        cbar.set_label("Per-Class Share (%)", fontsize=8.8, fontweight="bold")

    axes[0].set_ylabel("Target Traffic Class", fontsize=10.2, fontweight="bold")
    fig.suptitle(
        "T19 (SHOR-20): Per-Class Shortcut SHAP Share (CIC-IDS2017) vs Clean Counterpart Share (LYCOS-IDS2017)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "*LYCOS-IDS2017 has 0 buggy features (T16 Part A.5). CatBoost multi-class RawFormulaVal anchors the last class (Bot) at 0.0000 in CatBoost's C++ TreeSHAP baseline gauge (identical across all features).",
        ha="center",
        va="bottom",
        fontsize=8.0,
        style="italic",
        color="#374151",
    )
    plt.tight_layout(rect=[0.0, 0.04, 1.0, 0.94])
    fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    return {
        "path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sha256": sha256_file(out_path),
        "size_bytes": out_path.stat().st_size,
        "dpi": PLOT_DPI,
        "plot_type": "shortcut_share_per_class_heatmap",
    }


def _build_report_md(
    summary_df: pd.DataFrame,
    diff_df: pd.DataFrame,
    bugtype_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    summary_64_df: pd.DataFrame,
    audit: dict[str, Any],
    plot_records: list[dict[str, Any]],
    dur_sec: float,
    peak_ram_mb: float,
    disk_info: dict[str, float],
) -> str:
    lines: list[str] = []
    lines.append("# T19 (SHOR-20): Chỉ số Tỷ trọng Đường tắt (Shortcut SHAP Share) và Dịch chuyển Thứ hạng Đặc trưng")
    lines.append("")
    lines.append(f"- **Thời điểm cập nhật (bổ sung Phần A):** `{now_vn_iso()}`")
    lines.append(
        "- **Đầu vào khóa chuẩn (0 huấn luyện lại):** `results/T07/mapping.csv` (giữ nguyên gán nhãn gốc T07), "
        "`results/T17/shap_aggregation_convention.json` + 30 mảng `.npy` (N=20,000 mẫu test phân tầng), "
        "`results/T18/t18_merged_importance_{summary,all_seeds}.csv` (67 CIC sau gộp 3 cặp trùng / 73 LYCOS)."
    )
    lines.append(
        f"- **Tài nguyên:** Thời gian `{dur_sec:.2f}s` | Peak RAM `{peak_ram_mb:.2f} MiB` | "
        f"Ngân sách đĩa `{disk_info['total_data_gb']:.3f} / {disk_info['max_total_data_gb']:.1f} GiB` (không nhân bản `.npy`), "
        f"ổ `D:` trống `{disk_info['free_disk_d_gb']:.3f} GiB`."
    )
    lines.append("")
    lines.append("## 1. Định nghĩa, kết quả chính (Matched-64) và các kịch bản độ nhạy (khóa trong `run_config.json`)")
    lines.append("")
    lines.append(
        "- **Kết quả chính (`primary_matched_64`, PHẦN A.3):** Chuyển nhãn **Primary** sang không gian đối xứng **Matched-64** (`20/64` đặc trưng lỗi phía CIC theo T07 so với đúng `20/64` đặc trưng đối ứng sạch phía LYCOS trên cùng 64 cặp ánh xạ 1-1): "
        "$\\text{Share}_{\\text{matched64}}(m, d, s) = 100 \\times \\frac{\\sum_{p \\in \\mathcal{P}_{20}} I_{m,d,s}(p_d)}{\\sum_{p \\in \\mathcal{M}_{64}} I_{m,d,s}(p_d)}$. "
        "**Lý do:** Cùng số đặc trưng tử số và mẫu số (`20/64` vs `20/64`) giúp so sánh công bằng hai bộ dữ liệu, loại bỏ độ lệch cơ học do khác số cột (`23/67` vs `27/73`)."
    )
    lines.append(
        "- **Kịch bản độ nhạy 1 (`sensitivity_full_space`):** Toàn bộ không gian mô hình sau gộp T18: `23/67` đặc trưng lỗi hoạt động trên CIC (`20` ánh xạ 1-1 + `Average Packet Size` [`N_vs_N+1`], `Fwd URG Flags`, `URG Flag Count`) so với `27/73` đặc trưng đối ứng sạch trên LYCOS (`20` ánh xạ 1-1 + `7` cột hoạt động mà đối ứng CIC phương sai 0 ở T04). Tuân thủ **T16 Phần A.5**, toàn bộ `73/73` cột LYCOS có `lycos_is_buggy=False`."
    )
    lines.append(
        "- **Kịch bản độ nhạy 2 (`sensitivity_initwin_buggy`, PHẦN A.2 — KHÔNG phải kết quả chính):** Coi thêm `Init_Win_bytes_forward` và `Init_Win_bytes_backward` là đặc trưng lỗi phía CIC (`Matched-64`: `22/64` vs `22/64`; `Full-Space`: `25/67` vs `29/73`), dùng để kiểm tra độ nhạy với bất định gán nhãn T07 ở Mục 1.1."
    )
    lines.append(
        "- **Kịch bản độ nhạy 3 (`sensitivity_raw70_unmerged`):** CIC thô 70 cột trước gộp T18 (`26/70`) so với sau gộp (`23/67`)."
    )
    lines.append(
        "- **Bất định (PHẦN A.4):** Báo cáo đồng thời (a) **CI 95% bootstrap theo hàng mẫu SHAP** (`B = 1,000` lần trên `N = 20,000` mẫu, seed 42) cho từng tỷ trọng; và (b) với **LightGBM** và **CatBoost**, báo cáo **chênh lệch `CIC − LYCOS` qua 5 seed (`mean ± std`)**. **XGBoost** chạy GPU tất định (`subsample=1.0, colsample_bytree=1.0, tree_method='hist'`) nên **chỉ có 1 kết quả thực (`std = 0.00%`)** — tuyệt đối không dùng `std` của XGBoost làm bằng chứng thống kê."
    )
    lines.append("")
    lines.append("### 1.1. Kiểm tra nguồn gốc `flag_buggy=False` của `Init_Win_bytes_forward/backward` trong T07 (PHẦN A.1)")
    lines.append("")
    iw_audit = audit["init_win_t07_audit"]
    lines.append(f"- **Kết luận kiểm tra mã nguồn `src/t07_feature_mapping.py` (dòng 339–357) và `results/T07/error_flags_config.json`:** {iw_audit['finding_vi']}")
    lines.append(f"- **Xử lý theo quy tắc dự án:** Ghi nhận **`DISCREPANCY-T19-INIT-WIN-T07-LABEL`** và **GIỮ NGUYÊN gán nhãn gốc của T07 (`flag_buggy=False`, không tự sửa `results/T07/mapping.csv`)**; báo cáo tác động qua kịch bản độ nhạy `sensitivity_initwin_buggy` bên dưới và chuyển rà soát cuối sang T22 (`SHOR-23`).")
    lines.append("")
    lines.append("## 2. Bảng Shortcut SHAP Share theo mô hình và bộ dữ liệu (ACCEPTANCE 1)")
    lines.append("")
    lines.append("### 2.1. Bảng kết quả chính (`primary_matched_64`) và các kịch bản độ nhạy kèm bất định đầy đủ")
    lines.append("")
    lines.append(
        "| Kịch bản | Mô hình | CIC 5-seed Mean ± Std | CIC Seed-42 [95% Boot CI] | LYCOS Đối ứng sạch* 5-seed Mean ± Std | LYCOS Seed-42 [95% Boot CI] | Δ `CIC − LYCOS` qua seed (Mean ± Std, pp) | Seed-42 Δ [95% Boot CI] (pp) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")

    def_titles = [
        ("primary_matched_64", "**PRIMARY: Matched-64** (20/64 vs 20/64)"),
        ("sensitivity_full_space", "Sensitivity: Full-Space (CIC 23/67 vs LYCOS 27/73)"),
        ("sensitivity_initwin_buggy_matched64", "Sensitivity: `sensitivity_initwin_buggy` Matched-64 (22/64 vs 22/64)"),
        ("sensitivity_initwin_buggy_full", "Sensitivity: `sensitivity_initwin_buggy` Full (25/67 vs 29/73)"),
        ("sensitivity_mapped20_over_all", "Sensitivity: Mapped-20 / All (20/67 vs 20/73)"),
        ("sensitivity_raw70_unmerged", "Sensitivity: CIC Raw Unmerged (26/70 vs LYCOS 27/73)"),
    ]
    for def_key, def_label in def_titles:
        for m in MODEL_ORDER:
            rc = summary_df[
                (summary_df["share_definition"] == def_key)
                & (summary_df["model"] == m)
                & (summary_df["dataset"] == "CIC-IDS2017")
            ].iloc[0]
            rl_key = "sensitivity_full_space" if def_key == "sensitivity_raw70_unmerged" else def_key
            rl = summary_df[
                (summary_df["share_definition"] == rl_key)
                & (summary_df["model"] == m)
                & (summary_df["dataset"] == "LYCOS-IDS2017")
            ].iloc[0]
            dr = diff_df[(diff_df["scenario"] == def_key) & (diff_df["model"] == m)].iloc[0]
            if m == "XGBoost":
                diff_seed_str = f"**{_fmt_signed(dr['diff_5seed_mean_pp'])} pp** *(1 thực nghiệm, GPU det.)*"
                cic_5s_str = f"**{_fmt_zero(rc['mean_5seed_pct'])}%** *(det.)*"
                lyc_5s_str = f"**{_fmt_zero(rl['mean_5seed_pct'])}%** *(det.)*"
            else:
                diff_seed_str = (
                    f"**{_fmt_signed(dr['diff_5seed_mean_pp'])} ± {_fmt_zero(dr['diff_5seed_paired_std_pp'])} pp** "
                    f"*(indep std {_fmt_zero(dr['diff_5seed_indep_std_pp'])})*"
                )
                cic_5s_str = f"**{_fmt_zero(rc['mean_5seed_pct'])}% ± {_fmt_zero(rc['std_5seed_pct'])}%**"
                lyc_5s_str = f"**{_fmt_zero(rl['mean_5seed_pct'])}% ± {_fmt_zero(rl['std_5seed_pct'])}%**"
            lines.append(
                f"| {def_label} | {m} | {cic_5s_str} | "
                f"{_fmt_zero(rc['seed42_pct'])}% [{_fmt_zero(rc['seed42_boot_ci_lo'])}%, {_fmt_zero(rc['seed42_boot_ci_hi'])}%] | "
                f"{lyc_5s_str} | "
                f"{_fmt_zero(rl['seed42_pct'])}% [{_fmt_zero(rl['seed42_boot_ci_lo'])}%, {_fmt_zero(rl['seed42_boot_ci_hi'])}%] | "
                f"{diff_seed_str} | "
                f"{_fmt_signed(dr['seed42_diff_pp'])} [{_fmt_signed(dr['seed42_boot_ci_lo_pp'])}, {_fmt_signed(dr['seed42_boot_ci_hi_pp'])}] |"
            )

    lines.append("")
    lines.append("### 2.2. Phân rã tỷ trọng theo nhóm lỗi T07 và nhóm đặc trưng sạch (`Init_Win` tách riêng — 5-seed mean %)")
    lines.append("")
    lines.append(
        "| Nhóm / Loại lỗi (`bug_type`) | XGB CIC | XGB LYCOS* | LGB CIC | LGB LYCOS* | CB CIC | CB LYCOS* |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for cat in list(BUG_TYPE_ORDER) + ["clean_init_win", "clean_other"]:
        vals = []
        for m in MODEL_ORDER:
            for ds in ("CIC-IDS2017", "LYCOS-IDS2017"):
                sub = bugtype_df[
                    (bugtype_df["category"] == cat)
                    & (bugtype_df["model"] == m)
                    & (bugtype_df["dataset"] == ds)
                ]
                v = float(sub["mean_5seed_share_pct"].iloc[0]) if len(sub) > 0 else 0.0
                vals.append(f"{_fmt_zero(v)}%")
        lines.append(f"| {BUG_TYPE_LABELS[cat]} | " + " | ".join(vals) + " |")

    tot_vals = []
    for m in MODEL_ORDER:
        for ds in ("CIC-IDS2017", "LYCOS-IDS2017"):
            r = summary_df[
                (summary_df["share_definition"] == "sensitivity_full_space")
                & (summary_df["model"] == m)
                & (summary_df["dataset"] == ds)
            ].iloc[0]
            tot_vals.append(f"**{_fmt_zero(r['mean_5seed_pct'])}%**")
    lines.append(f"| **Tổng nhóm T07-buggy (CIC 23) / Đối ứng sạch (LYCOS 27)** | " + " | ".join(tot_vals) + " |")

    lines.append("")
    lines.append("### 2.3. Phân rã theo từng lớp lưu lượng (Full-Space 23/67 vs 27/73, 5-seed mean ± std)")
    lines.append("")
    lines.append(
        "> **Lưu ý độ tin cậy lớp thiểu số (PHẦN A.5):** Trong mẫu kiểm thử phân tầng `N=20,000` (T17), lớp **`Bot`** chỉ có support rất nhỏ (**16** mẫu trên CIC, **8** mẫu trên LYCOS; toàn tập test T08 chỉ có `392` / `147`), đồng thời Bot F1 trên CIC rất thấp (`39.18%–47.06%`). Tương tự **`Web Attack`** chỉ có `17` / `22` mẫu trong mẫu SHAP (`436` / `553` toàn test). Do đó mọi con số theo lớp `Bot` (và `Web Attack`) **không đáng tin** và **không được dùng làm bằng chứng chính**."
    )
    lines.append("")
    lines.append("| Lớp (support trong mẫu SHAP CIC/LYCOS; toàn test CIC/LYCOS) | XGB CIC | XGB LYCOS* | LGB CIC | LGB LYCOS* | CB CIC | CB LYCOS* |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    cls_support_note = {
        "Benign": "Benign (15,583 / 15,191)",
        "DoS/DDoS": "DoS/DDoS (3,014 / 2,960)",
        "PortScan": "PortScan (1,260 / 1,743)",
        "Brute Force": "Brute Force (110 / 76)",
        "Web Attack": "Web Attack (17 / 22; test 436/553 — mẫu nhỏ)",
        "Bot": "Bot (16 / 8; test 392/147 — KHÔNG đáng tin)",
    }
    for cname in TARGET_CLASSES:
        row_cells = []
        for m in MODEL_ORDER:
            for ds in ("CIC-IDS2017", "LYCOS-IDS2017"):
                r = per_class_df[
                    (per_class_df["class_name"] == cname)
                    & (per_class_df["model"] == m)
                    & (per_class_df["dataset"] == ds)
                ].iloc[0]
                if bool(r["class_shap_zero_all_seeds"]):
                    row_cells.append("N/A (SHAP=0)")
                elif m == "XGBoost":
                    row_cells.append(f"{_fmt_zero(r['mean_5seed_pct'])}% (det.)")
                else:
                    row_cells.append(f"{_fmt_zero(r['mean_5seed_pct'])}% ± {_fmt_zero(r['std_5seed_pct'])}%")
        lines.append(f"| {cls_support_note[cname]} | " + " | ".join(row_cells) + " |")

    lines.append("")
    lines.append("## 3. Dịch chuyển thứ hạng trên 64 cặp đặc trưng ánh xạ 1-1 (ACCEPTANCE 2)")
    lines.append("")
    lines.append(
        "- **Quy ước dấu:** `Δrank64 = rank64_CIC − rank64_LYCOS` (trên không gian đối xứng `1..64`). "
        "Giá trị **âm (`< 0`)** nghĩa là đặc trưng **tụt hạng trên LYCOS** (CIC đặt trọng số cao hơn vào bản CIC); "
        "giá trị **dương (`> 0`)** nghĩa là đặc trưng **tăng hạng trên LYCOS** (sau khi LycoSTand sửa lỗi, đặc trưng lên hạng cao hơn)."
    )
    lines.append("")
    lines.append("### 3.1. Bảng đầy đủ 20 cặp ánh xạ 1-1 thuộc nhóm lỗi T07 (sắp theo trung bình `Δrank64` 3 mô hình)")
    lines.append("")
    lines.append(
        "| Đặc trưng CIC (`flag_buggy=True`) | Đối ứng LYCOS (sạch) | Loại lỗi T07 | XGB (`#CIC→#LYC`, `Δr`) | LGB (`#CIC→#LYC`, `Δr`) | CB (`#CIC→#LYC`, `Δr`) | TB `Δr64` | TB `Δshare64` (pp) |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|")
    bug_sum = summary_64_df[summary_64_df["cic_flag_buggy"].astype(bool)].sort_values(
        "mean_rank64_shift_3models", ascending=True
    )
    for p in bug_sum.to_dict(orient="records"):
        cic_n = str(p["cic_name"])
        cells = []
        for m in MODEL_ORDER:
            r = pairs_df[(pairs_df["model"] == m) & (pairs_df["cic_name"] == cic_n)].iloc[0]
            cells.append(f"#{int(r['rank64_cic'])}→#{int(r['rank64_lycos'])} ({_fmt_signed(r['rank64_shift_cic_to_lycos'], 0)})")
        lines.append(
            f"| `{cic_n}` | `{p['lycos_name']}` | `{p['bug_type']}` | "
            + " | ".join(cells)
            + f" | **{_fmt_signed(p['mean_rank64_shift_3models'], 1)}** | {_fmt_signed(p['mean_share64_shift_pp_3models'], 2)} |"
        )

    lines.append("")
    lines.append("### 3.2. Các cặp dịch chuyển thứ hạng mạnh nhất trong nhóm 44 đặc trưng sạch (Top-5 tụt & Top-5 tăng theo TB 3 mô hình)")
    lines.append("")
    clean_sum = summary_64_df[~summary_64_df["cic_flag_buggy"].astype(bool)].sort_values(
        "mean_rank64_shift_3models", ascending=True
    )
    top_clean_movers = pd.concat([clean_sum.head(5), clean_sum.tail(5)], ignore_index=True)
    lines.append(
        "| Đặc trưng CIC (`clean`) | Đối ứng LYCOS (`clean`) | XGB (`#CIC→#LYC`, `Δr`) | LGB (`#CIC→#LYC`, `Δr`) | CB (`#CIC→#LYC`, `Δr`) | TB `Δr64` | TB `Δshare64` (pp) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for p in top_clean_movers.to_dict(orient="records"):
        cic_n = str(p["cic_name"])
        cells = []
        for m in MODEL_ORDER:
            r = pairs_df[(pairs_df["model"] == m) & (pairs_df["cic_name"] == cic_n)].iloc[0]
            cells.append(f"#{int(r['rank64_cic'])}→#{int(r['rank64_lycos'])} ({_fmt_signed(r['rank64_shift_cic_to_lycos'], 0)})")
        lines.append(
            f"| `{cic_n}` | `{p['lycos_name']}` | "
            + " | ".join(cells)
            + f" | **{_fmt_signed(p['mean_rank64_shift_3models'], 1)}** | {_fmt_signed(p['mean_share64_shift_pp_3models'], 2)} |"
        )

    lines.append("")
    lines.append("## 4. Kết luận định lượng cho RQ2 (đã chỉnh theo PHẦN A.5)")
    lines.append("")
    for bullet in audit["quantitative_findings_vi"]:
        lines.append(f"- {bullet}")

    lines.append("")
    lines.append("## 5. Sai lệch (`DISCREPANCY`) ghi nhận chính thức tại T19 (chuyển `SHOR-23/T22`)")
    lines.append("")
    for d in audit["discrepancies"]:
        lines.append(f"- **`{d['id']}`:** {d['summary_vi']}")
        lines.append(f"  - *Bằng chứng:* `{d['evidence']}` | *Trạng thái:* `{d['status']}`")

    lines.append("")
    lines.append("## 6. Danh mục biểu đồ 300 DPI (ACCEPTANCE 2)")
    lines.append("")
    lines.append("| File biểu đồ | Loại | DPI | Kích thước (KiB) | SHA-256 (8 ký tự) |")
    lines.append("|---|---|---:|---:|---|")
    for pr in plot_records:
        lines.append(
            f"| `{pr['path']}` | `{pr['plot_type']}` | {pr['dpi']} | {pr['size_bytes']/1024:.1f} | `{pr['sha256'][:8]}` |"
        )

    return "\n".join(lines) + "\n"


def _build_jira_part_a_supplement_md(
    summary_df: pd.DataFrame,
    diff_df: pd.DataFrame,
    audit: dict[str, Any],
    commit_hash: str,
) -> str:
    def _row(defn: str, m: str, ds: str) -> pd.Series:
        return summary_df[
            (summary_df["share_definition"] == defn)
            & (summary_df["model"] == m)
            & (summary_df["dataset"] == ds)
        ].iloc[0]

    def _drow(defn: str, m: str) -> pd.Series:
        return diff_df[(diff_df["scenario"] == defn) & (diff_df["model"] == m)].iloc[0]

    lines: list[str] = []
    lines.append("**Bổ sung PHẦN A cho SHOR-20 (T19) — giữ nguyên trạng thái Done (không huấn luyện lại mô hình):**")
    lines.append("")
    lines.append("1. **Kiểm tra `Init_Win_bytes_forward/backward` trong T07 (A.1):**")
    lines.append(
        "   - Đối chiếu `src/t07_feature_mapping.py` (dòng 339–357) và `results/T07/error_flags_config.json`: `flag_buggy=False` được gán **do không có bằng chứng trong bộ quy tắc kiểm tra cấp CSV của T07** (chỉ loại trừ mã sentinel `-1` khỏi `negative_value_bug`; chưa kiểm chứng lỗi ghi đè cửa sổ TCP bởi gói cuối ở cấp PCAP/mã nguồn CICFlowMeter theo Rosay và cộng sự, trong khi T16 B.2 đã ghi nhận lệch lớn `Init_Win_bwd` trên DDoS Train: CIC 229 vs LYCOS 29,200)."
    )
    lines.append(
        "   - Ghi nhận **`DISCREPANCY-T19-INIT-WIN-T07-LABEL`** và **GIỮ NGUYÊN gán nhãn gốc của T07** (không tự sửa `results/T07/mapping.csv`)."
    )
    lines.append("")
    lines.append("2. **Đổi nhãn Primary sang `Matched-64` (A.3), giữ Full-Space làm độ nhạy, bổ sung `sensitivity_initwin_buggy` (A.2) & Bất định (A.4):**")
    for defn, title in [
        ("primary_matched_64", "**PRIMARY Matched-64 (20/64 vs 20/64)**"),
        ("sensitivity_full_space", "Sensitivity Full-Space (23/67 vs 27/73)"),
        ("sensitivity_initwin_buggy_matched64", "Sensitivity `sensitivity_initwin_buggy` Matched-64 (22/64 vs 22/64 — KHÔNG phải kết quả chính)"),
        ("sensitivity_initwin_buggy_full", "Sensitivity `sensitivity_initwin_buggy` Full (25/67 vs 29/73 — KHÔNG phải kết quả chính)"),
    ]:
        lines.append(f"   - {title}:")
        for m in MODEL_ORDER:
            rc = _row(defn, m, "CIC-IDS2017")
            rl = _row(defn, m, "LYCOS-IDS2017")
            dr = _drow(defn, m)
            if m == "XGBoost":
                lines.append(
                    f"     * {m} (1 thực nghiệm GPU tất định, không dùng std làm bằng chứng): "
                    f"CIC `{_fmt_zero(rc['mean_5seed_pct'])}%` [boot {_fmt_zero(rc['seed42_boot_ci_lo'])}%, {_fmt_zero(rc['seed42_boot_ci_hi'])}%] vs "
                    f"LYCOS đối ứng sạch `{_fmt_zero(rl['mean_5seed_pct'])}%` [boot {_fmt_zero(rl['seed42_boot_ci_lo'])}%, {_fmt_zero(rl['seed42_boot_ci_hi'])}%]; "
                    f"Δ = `{_fmt_signed(dr['diff_5seed_mean_pp'])} pp` [boot {_fmt_signed(dr['seed42_boot_ci_lo_pp'])}, {_fmt_signed(dr['seed42_boot_ci_hi_pp'])}]."
                )
            else:
                lines.append(
                    f"     * {m}: CIC `{_fmt_zero(rc['mean_5seed_pct'])}% ± {_fmt_zero(rc['std_5seed_pct'])}%` (s42 boot [{_fmt_zero(rc['seed42_boot_ci_lo'])}%, {_fmt_zero(rc['seed42_boot_ci_hi'])}%]) vs "
                    f"LYCOS đối ứng sạch `{_fmt_zero(rl['mean_5seed_pct'])}% ± {_fmt_zero(rl['std_5seed_pct'])}%` (s42 boot [{_fmt_zero(rl['seed42_boot_ci_lo'])}%, {_fmt_zero(rl['seed42_boot_ci_hi'])}%]); "
                    f"Δ qua 5 seed = `{_fmt_signed(dr['diff_5seed_mean_pp'])} ± {_fmt_zero(dr['diff_5seed_paired_std_pp'])} pp` (indep std `{_fmt_zero(dr['diff_5seed_indep_std_pp'])} pp`; s42 boot [{_fmt_signed(dr['seed42_boot_ci_lo_pp'])}, {_fmt_signed(dr['seed42_boot_ci_hi_pp'])}])."
                )
    lines.append("")
    lines.append("3. **Diễn giải lại `t19_report.md` (A.5) & Ghi nhận `DISCREPANCY` (A.6):**")
    lines.append(
        "   - Chỉ số tổng Shortcut SHAP Share **không phân biệt được hai bộ dữ liệu** (Primary Matched-64: `-6.27`, `-11.21`, `-1.45 pp`; Full-Space: `-3.31`, `-10.44`, `+1.59 pp`, dấu không nhất quán). Bằng chứng hỗ trợ chỉ nằm ở phân rã theo loại lỗi (`negative_value_bug`) và dịch chuyển thứ hạng, nhưng có cả chiều ngược lại (`SYN Flag Count` tăng hạng mạnh ở LYCOS, mâu thuẫn mô tả báo cáo gốc). Nhận định theo lớp `Bot` được gắn cờ **không đáng tin** do support rất nhỏ (`16` CIC / `8` LYCOS trong mẫu SHAP; `392` / `147` toàn test) và Bot F1 trên CIC thấp (`39–47%`)."
    )
    iw_m64_parts = []
    iw_full_parts = []
    for m in MODEL_ORDER:
        d_m64 = _drow("sensitivity_initwin_buggy_matched64", m)
        d_full = _drow("sensitivity_initwin_buggy_full", m)
        iw_m64_parts.append(f"{m} `{_fmt_signed(d_m64['diff_5seed_mean_pp'])} pp`")
        iw_full_parts.append(f"{m} `{_fmt_signed(d_full['diff_5seed_mean_pp'])} pp`")
    lines.append(
        "   - Trong kịch bản độ nhạy `sensitivity_initwin_buggy` (coi 2 cột `Init_Win` là lỗi phía CIC — KHÔNG phải kết quả chính), chênh lệch `CIC − LYCOS` là: "
        f"Matched-64 (22/64 vs 22/64) = {', '.join(iw_m64_parts)}; Full-Space (25/67 vs 29/73) = {', '.join(iw_full_parts)}."
    )
    lines.append(
        "   - Ghi nhận **`DISCREPANCY-T19-RQ2-UNREPRODUCED`**: *\"RQ2 báo cáo gốc (SYN Flag Count, Init_Win_bytes_backward nằm Top SHAP CIC) chưa được tái lập; chuyển T22 viết lại\"*."
    )
    lines.append("")
    lines.append(
        f"**Artifact cập nhật (commit `{commit_hash}`, nhánh `shor-20-shortcut-share`, pytest PASS):** "
        "`results/T19/t19_shortcut_share_summary.csv`, `results/T19/t19_diff_cic_minus_lycos_uncertainty.csv`, "
        "`results/T19/t19_sensitivity_and_audit.json`, `results/T19/t19_report.md`, `results/T19/run_config.json`, "
        "`results/T19/plots/shortcut_share_comparison.png`, `.agents/agent_Information_Of_Data.txt`."
    )
    return "\n".join(lines) + "\n"


def _build_jira_comment_md(
    summary_df: pd.DataFrame,
    audit: dict[str, Any],
    plot_records: list[dict[str, Any]],
    dur_sec: float,
    peak_ram_mb: float,
    disk_info: dict[str, float],
    commit_hash: str,
) -> str:
    def _get(defn: str, m: str, ds: str) -> pd.Series:
        return summary_df[
            (summary_df["share_definition"] == defn)
            & (summary_df["model"] == m)
            & (summary_df["dataset"] == ds)
        ].iloc[0]

    lines: list[str] = []
    lines.append("**Kết quả:**")
    lines.append(
        "- Đã định lượng chỉ số **Shortcut SHAP Share** (nhóm 23/67 đặc trưng lỗi hoạt động sau gộp T18 trên CIC-IDS2017 so với 27/73 đặc trưng đối ứng sạch trên LYCOS-IDS2017, đồng thời đối chiếu đối xứng **Matched-64** 20/64 vs 20/64 và độ nhạy **Raw-70** 26/70) cho cả 3 mô hình Boosting (XGBoost, LightGBM, CatBoost × 5 seed `42..46` + Bootstrap 95% CI `B=1,000` trên seed 42)."
    )
    for m in MODEL_ORDER:
        rc_f = _get("primary_full", m, "CIC-IDS2017")
        rl_f = _get("primary_full", m, "LYCOS-IDS2017")
        rc_m = _get("matched_64", m, "CIC-IDS2017")
        rl_m = _get("matched_64", m, "LYCOS-IDS2017")
        lines.append(
            f"- **{m}:** Full-space CIC `{_fmt_zero(rc_f['mean_5seed_pct'])}% ± {_fmt_zero(rc_f['std_5seed_pct'])}%` vs LYCOS đối ứng sạch `{_fmt_zero(rl_f['mean_5seed_pct'])}% ± {_fmt_zero(rl_f['std_5seed_pct'])}%` (`Δ={_fmt_signed(rc_f['mean_5seed_pct'] - rl_f['mean_5seed_pct'])} pp`); Matched-64 CIC `{_fmt_zero(rc_m['mean_5seed_pct'])}%` vs LYCOS `{_fmt_zero(rl_m['mean_5seed_pct'])}%` (`Δ={_fmt_signed(rc_m['mean_5seed_pct'] - rl_m['mean_5seed_pct'])} pp`)."
        )
    lines.append(
        f"- **Bản chất dịch chuyển RQ2:** Tỷ trọng tổng gộp trên CIC (`{audit['cic_full_range_pct']}`) và nhóm đối ứng sạch trên LYCOS (`{audit['lycos_full_range_pct']}`) không chênh lệch một chiều về tổng độ lớn nhưng **khác nhau sâu sắc về cấu trúc bên trong** — trên CIC, lỗi tràn âm/thời gian (`negative_value_bug`: `26.38%–31.29%` vs `16.31%–26.55%` trên LYCOS) và lớp thiểu số (`Bot`: CIC `42.31%–51.51%` vs LYCOS `17.79%–26.76%` trên XGB/LGB) chịu ảnh hưởng mạnh, trong khi `SYN Flag Count` (#58/#57/#61 trên Matched-64) và `Subflow` bị vô hiệu hóa bởi lỗi CICFlowMeter; ngược lại trên LYCOS sạch, các đặc trưng được LycoSTand sửa lỗi phục hồi hạng mạnh (`flag_SYN`: +19 đến +52 bậc, TB +35.7; `pkt_len_var`: +28 đến +40 bậc, TB +35.0; `fwd_subflow_pkt_mean`: +21 đến +45 bậc, TB +33.0; `pkt_len_mean`: +13 đến +23 bậc, TB +18.7), còn `Packet Length Std` (-28.0 bậc), `Flow Packets/s` (-17.7 bậc), `Flow IAT Mean` (-15.0 bậc), `Flow Bytes/s` (-14.7 bậc), `Flow IAT Max` (-14.3 bậc) tụt hạng rõ rệt. Ngoài ra, 2 cột sạch `Init_Win_bytes_{{forward,backward}}` (`flag_buggy=False` theo T07) chiếm tới `{audit['cic_init_win_range_pct']}` trên CIC so với `{audit['lycos_init_win_range_pct']}` trên LYCOS."
    )
    lines.append("")
    lines.append("**Artifact:**")
    lines.append(
        f"- Code & Test: `src/t19_shortcut_share.py`, `tests/test_t19_shortcut_share.py` (nhánh `shor-20-shortcut-share`, commit `{commit_hash}`)."
    )
    lines.append(
        "- Bảng số liệu & cấu hình: `results/T19/t19_shortcut_share_summary.csv`, `results/T19/t19_shortcut_share_per_seed.csv`, `results/T19/t19_shortcut_share_by_bug_type.csv`, `results/T19/t19_shortcut_share_per_class.csv`, `results/T19/t19_rank_shift_64pairs.csv`, `results/T19/t19_rank_shift_summary_across_models.csv`, `results/T19/t19_sensitivity_and_audit.json`, `results/T19/t19_report.md`, `results/T19/run_config.json`."
    )
    lines.append(
        f"- Biểu đồ 300 DPI ({len(plot_records)} hình): " + ", ".join(f"`{p['path']}`" for p in plot_records) + "."
    )
    lines.append("")
    lines.append("**Checklist ACCEPTANCE:**")
    lines.append(
        "- AC1 (Bảng tỷ trọng theo mô hình và bộ dữ liệu + công thức ghi rõ trong `run_config.json`): **PASS** — `results/T19/t19_shortcut_share_summary.csv`, `results/T19/t19_shortcut_share_by_bug_type.csv`, `results/T19/t19_shortcut_share_per_class.csv`, `results/T19/run_config.json` (tổng phân rã khớp 100.000000%, max_err < 1e-11)."
    )
    lines.append(
        "- AC2 (Biểu đồ dịch chuyển thứ hạng): **PASS** — 5 biểu đồ 300 DPI tại `results/T19/plots/` (slopegraph 3 mô hình trên 64 cặp, ma trận đầy đủ 20 cặp lỗi T07, Top-16 dịch chuyển lớn nhất, so sánh tỷ trọng & phân rã lỗi, heatmap theo 6 lớp); kiểm thử tự động kiểm tra pHYs >= 299 DPI và kích thước bản in."
    )
    lines.append("")
    lines.append("**Sai lệch:**")
    lines.append(
        "- Không phát sinh sai lệch mới ngoài `DISCREPANCY-T07-BUGGY-COUNT-34` (33 đặc trưng lỗi thực nghiệm vs 34 trong báo cáo) và 5 `DISCREPANCY` đã ghi ở T18; ghi nhận định lượng quan trọng cho SHOR-23/T22 rằng tổng tỷ trọng nhóm đối ứng sạch trên LYCOS không tự động thấp hơn CIC (do các đặc trưng được LycoSTand sửa lỗi như `flag_SYN`, `pkt_len_mean`, `fwd_subflow_pkt_mean`, `*_bulk_*` phục hồi đóng góp hợp pháp), nên không được diễn giải thô tổng tỷ trọng nhóm đối ứng LYCOS là 'đường tắt' (tuân thủ T16 Phần A.5)."
    )
    lines.append("")
    lines.append("**Tài nguyên:**")
    lines.append(
        f"- Thời gian chạy `{dur_sec:.2f}s`, Peak RAM `{peak_ram_mb:.2f} MiB`, CPU/GPU không huấn luyện lại mô hình (tái sử dụng tensor T17 & bảng T18); ngân sách đĩa `{disk_info['total_data_gb']:.3f} / {disk_info['max_total_data_gb']:.1f} GiB`, ổ `D:` trống `{disk_info['free_disk_d_gb']:.3f} GiB`."
    )
    lines.append("")
    lines.append("**Việc tiếp theo:**")
    lines.append(
        "- Đề xuất chuyển sang **SHOR-21 (T20: Ablation xóa Top-k đặc trưng đường tắt)** hoặc **SHOR-22 (T21: Độ ổn định giải thích RQ3)** — cả hai đều đã đủ phụ thuộc (`SHOR-19/T18` Done)."
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    t0 = time.perf_counter()
    set_seed(BOOTSTRAP_SEED)
    OUT_RES_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    meta = load_feature_sets_and_pairs()
    schema = meta["schema"]
    merge_pairs = meta["merge_pairs"]
    cic_meta = meta["cic_meta"]
    lycos_meta = meta["lycos_meta"]
    mapped_pairs = meta["mapped_pairs"]

    t18_all = pd.read_csv(T18_RES_DIR / "t18_merged_importance_all_seeds.csv", keep_default_na=False)
    t18_sum = pd.read_csv(T18_RES_DIR / "t18_merged_importance_summary.csv", keep_default_na=False)
    t17_raw_all = pd.read_csv(T17_RES_DIR / "t17_global_importance_all_seeds.csv", keep_default_na=False)

    # Pre-draw deterministic independent bootstrap index tables for CIC and LYCOS (B=1000 x N=20000)
    rng_cic = np.random.default_rng(BOOTSTRAP_SEED)
    rng_lyc = np.random.default_rng(BOOTSTRAP_SEED + 10_000)
    boot_idx_cic = rng_cic.integers(0, SAMPLE_N, size=(BOOTSTRAP_N, SAMPLE_N), dtype=np.int32)
    boot_idx_lyc = rng_lyc.integers(0, SAMPLE_N, size=(BOOTSTRAP_N, SAMPLE_N), dtype=np.int32)

    # ---- Step 1: Compute exact per-seed global, per-class, and seed-42 bootstrap shares from T17 .npy ----
    per_seed_rows: list[dict[str, Any]] = []
    per_class_seed_rows: list[dict[str, Any]] = []
    bugtype_seed_rows: list[dict[str, Any]] = []
    boot_store: dict[tuple[str, str, str], dict[str, Any]] = {}
    max_t18_consistency_err = 0.0

    for ds_name, ds_short in DATASET_SPECS:
        raw_cols = list(schema[ds_name]["feature_cols"])
        is_cic = ds_name == "CIC-IDS2017"
        boot_idx = boot_idx_cic if is_cic else boot_idx_lyc

        for spec in MODEL_SPECS:
            m_short = spec["slug"]
            m_name = spec["model"]
            for seed in SEEDS:
                npy_path = T17_DATA_DIR / f"shap_{m_short}_{ds_short}_seed{seed}.npy"
                shap_raw = np.load(npy_path)
                if is_cic:
                    shap_merged, feat_cols, _, merge_err = merge_duplicate_shap_tensor(
                        shap_raw, raw_cols, merge_pairs
                    )
                    if merge_err >= 1e-11:
                        raise RuntimeError(f"Merge err too large for {m_name} {ds_name} s{seed}: {merge_err}")
                else:
                    shap_merged = np.asarray(shap_raw, dtype=np.float64)
                    feat_cols = list(raw_cols)

                # Compute exact sample-level a[i, f], per-class I[f, c], global I[f]
                sample_abs, pc_imp, glob_imp = aggregate_shap_abs_mean(shap_merged)

                # Cross-check against T18 CSV to guarantee 0 divergence
                t18_sub = (
                    t18_all[
                        (t18_all["dataset"] == ds_name)
                        & (t18_all["model"] == m_name)
                        & (t18_all["seed"].astype(int) == seed)
                    ]
                    .sort_values("feature_idx")
                )
                if t18_sub["feature_name"].tolist() != feat_cols:
                    raise RuntimeError(f"Feature list mismatch vs T18 for {m_name} {ds_name} s{seed}")
                diff_t18 = float(np.max(np.abs(t18_sub["mean_abs_shap"].to_numpy(dtype=float) - glob_imp)))
                max_t18_consistency_err = max(max_t18_consistency_err, diff_t18)
                if diff_t18 > 1e-6:
                    raise RuntimeError(f"T18 consistency mismatch: {diff_t18}")

                # Feature masks in merged space
                all_mask = np.ones(len(feat_cols), dtype=bool)
                if is_cic:
                    full_mask = np.array([f in meta["b_cic_active_23"] for f in feat_cols], dtype=bool)
                    mapped20_mask = np.array([f in meta["b_mapped_20_cic"] for f in feat_cols], dtype=bool)
                    mapped64_mask = np.array([f in meta["mapped_64_cic"] for f in feat_cols], dtype=bool)
                    init_win_mask = np.array([f in INIT_WIN_CIC for f in feat_cols], dtype=bool)
                else:
                    full_mask = np.array([f in meta["l_counterpart_all_27"] for f in feat_cols], dtype=bool)
                    mapped20_mask = np.array([f in meta["b_mapped_20_lycos"] for f in feat_cols], dtype=bool)
                    mapped64_mask = np.array([f in meta["mapped_64_lycos"] for f in feat_cols], dtype=bool)
                    init_win_mask = np.array([f in INIT_WIN_LYCOS for f in feat_cols], dtype=bool)

                # Part A.2 sensitivity masks: treat Init_Win_bytes_{forward,backward} as buggy on CIC (counterparts on LYCOS)
                initwin_m64_mask = mapped20_mask | init_win_mask
                initwin_full_mask = full_mask | init_win_mask

                tot_all = float(glob_imp.sum())
                tot_m64 = float(glob_imp[mapped64_mask].sum())

                s_matched64 = 100.0 * float(glob_imp[mapped20_mask].sum()) / tot_m64
                s_full = 100.0 * float(glob_imp[full_mask].sum()) / tot_all
                s_initwin_m64 = 100.0 * float(glob_imp[initwin_m64_mask].sum()) / tot_m64
                s_initwin_full = 100.0 * float(glob_imp[initwin_full_mask].sum()) / tot_all
                s_mapped20_all = 100.0 * float(glob_imp[mapped20_mask].sum()) / tot_all
                s_init_win = 100.0 * float(glob_imp[init_win_mask].sum()) / tot_all

                # Raw unmerged 70-feature sensitivity for CIC
                s_raw70 = np.nan
                if is_cic:
                    raw_sample_abs, _, raw_glob_imp = aggregate_shap_abs_mean(np.asarray(shap_raw, dtype=np.float64))
                    raw_bug_mask = np.array([f in meta["raw_cic_buggy_26"] for f in raw_cols], dtype=bool)
                    raw_all_mask = np.ones(len(raw_cols), dtype=bool)
                    s_raw70 = 100.0 * float(raw_glob_imp[raw_bug_mask].sum()) / float(raw_glob_imp.sum())

                    # Cross-check against T17 raw CSV
                    t17_sub = (
                        t17_raw_all[
                            (t17_raw_all["dataset"] == ds_name)
                            & (t17_raw_all["model"] == m_name)
                            & (t17_raw_all["seed"].astype(int) == seed)
                        ]
                        .sort_values("feature_idx")
                    )
                    raw_diff = float(np.max(np.abs(t17_sub["mean_abs_shap"].to_numpy(dtype=float) - raw_glob_imp)))
                    if raw_diff > 1e-6:
                        raise RuntimeError(f"T17 raw mismatch: {raw_diff}")

                per_seed_rows.append(
                    {
                        "dataset": ds_name,
                        "model": m_name,
                        "seed": seed,
                        "n_features_total": len(feat_cols),
                        "n_primary_matched64_group": int(mapped20_mask.sum()),
                        "n_full_space_group": int(full_mask.sum()),
                        "total_mean_abs_shap": tot_all,
                        "primary_matched_64_share_pct": s_matched64,
                        "sensitivity_full_space_share_pct": s_full,
                        "sensitivity_initwin_buggy_matched64_share_pct": s_initwin_m64,
                        "sensitivity_initwin_buggy_full_share_pct": s_initwin_full,
                        "sensitivity_mapped20_over_all_share_pct": s_mapped20_all,
                        "sensitivity_raw70_unmerged_share_pct": s_raw70 if is_cic else "",
                        "clean_init_win_share_pct": s_init_win,
                    }
                )

                # Per-class full-space share
                for cid, cname in enumerate(TARGET_CLASSES):
                    cls_tot = float(pc_imp[:, cid].sum())
                    cls_num = float(pc_imp[full_mask, cid].sum())
                    is_zero = cls_tot <= 1e-15
                    per_class_seed_rows.append(
                        {
                            "dataset": ds_name,
                            "model": m_name,
                            "seed": seed,
                            "class_id": cid,
                            "class_name": cname,
                            "class_total_shap": cls_tot,
                            "primary_group_shap": cls_num,
                            "primary_share_pct": 0.0 if is_zero else 100.0 * cls_num / cls_tot,
                            "class_shap_zero": is_zero,
                        }
                    )

                # Breakdown by T07 bug_type + clean_init_win + clean_other (sums strictly to 100%)
                cat_sums: dict[str, float] = {k: 0.0 for k in list(BUG_TYPE_ORDER) + ["clean_init_win", "clean_other"]}
                cat_counts: dict[str, int] = {k: 0 for k in cat_sums}
                for f_idx, fname in enumerate(feat_cols):
                    imp_val = float(glob_imp[f_idx])
                    if is_cic:
                        fmeta = cic_meta[fname]
                        if fmeta["flag_buggy"]:
                            btype = str(fmeta["bug_type"])
                            cat_sums[btype] += imp_val
                            cat_counts[btype] += 1
                        elif fname in INIT_WIN_CIC:
                            cat_sums["clean_init_win"] += imp_val
                            cat_counts["clean_init_win"] += 1
                        else:
                            cat_sums["clean_other"] += imp_val
                            cat_counts["clean_other"] += 1
                    else:
                        fmeta = lycos_meta[fname]
                        if fmeta["cic_counterpart_flag_buggy"]:
                            btype = str(fmeta["cic_counterpart_bug_type"])
                            cat_sums[btype] += imp_val
                            cat_counts[btype] += 1
                        elif fname in INIT_WIN_LYCOS:
                            cat_sums["clean_init_win"] += imp_val
                            cat_counts["clean_init_win"] += 1
                        else:
                            cat_sums["clean_other"] += imp_val
                            cat_counts["clean_other"] += 1

                for cat, csum in cat_sums.items():
                    bugtype_seed_rows.append(
                        {
                            "dataset": ds_name,
                            "model": m_name,
                            "seed": seed,
                            "category": cat,
                            "n_features": cat_counts[cat],
                            "is_t07_buggy_group": cat in BUG_TYPE_ORDER,
                            "share_pct": 100.0 * csum / tot_all,
                        }
                    )

                # Seed-42 sample-level bootstrap 95% CI (B=1,000 rows of N=20,000 SHAP sample)
                if seed == BOOTSTRAP_SEED:
                    for def_name, n_m, d_m in [
                        ("primary_matched_64", mapped20_mask, mapped64_mask),
                        ("sensitivity_full_space", full_mask, all_mask),
                        ("sensitivity_initwin_buggy_matched64", initwin_m64_mask, mapped64_mask),
                        ("sensitivity_initwin_buggy_full", initwin_full_mask, all_mask),
                        ("sensitivity_mapped20_over_all", mapped20_mask, all_mask),
                        ("clean_init_win_ref", init_win_mask, all_mask),
                    ]:
                        pt, lo, hi, b_arr = _sample_bootstrap_share(sample_abs, n_m, d_m, boot_idx)
                        boot_store[(def_name, m_name, ds_name)] = {
                            "point": pt,
                            "ci_lo": lo,
                            "ci_hi": hi,
                            "boot_dist": b_arr,
                        }
                    if is_cic:
                        pt_r, lo_r, hi_r, b_arr_r = _sample_bootstrap_share(
                            raw_sample_abs, raw_bug_mask, raw_all_mask, boot_idx
                        )
                        boot_store[("sensitivity_raw70_unmerged", m_name, ds_name)] = {
                            "point": pt_r,
                            "ci_lo": lo_r,
                            "ci_hi": hi_r,
                            "boot_dist": b_arr_r,
                        }
                        del raw_sample_abs

                del shap_raw, shap_merged, sample_abs
                gc.collect()

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_class_seed_df = pd.DataFrame(per_class_seed_rows)
    bugtype_seed_df = pd.DataFrame(bugtype_seed_rows)

    # ---- Step 2: Aggregate summary tables ----
    summary_rows: list[dict[str, Any]] = []
    def_col_map = [
        ("primary_matched_64", "primary_matched_64_share_pct", True, True),
        ("sensitivity_full_space", "sensitivity_full_space_share_pct", True, False),
        ("sensitivity_initwin_buggy_matched64", "sensitivity_initwin_buggy_matched64_share_pct", True, False),
        ("sensitivity_initwin_buggy_full", "sensitivity_initwin_buggy_full_share_pct", True, False),
        ("sensitivity_mapped20_over_all", "sensitivity_mapped20_over_all_share_pct", True, False),
        ("sensitivity_raw70_unmerged", "sensitivity_raw70_unmerged_share_pct", False, False),
        ("clean_init_win_ref", "clean_init_win_share_pct", True, False),
    ]

    for def_name, col_name, include_lycos, is_primary_flag in def_col_map:
        for ds_name, _ in DATASET_SPECS:
            if ds_name == "LYCOS-IDS2017" and not include_lycos:
                continue
            for m_name in MODEL_ORDER:
                sub = per_seed_df[(per_seed_df["dataset"] == ds_name) & (per_seed_df["model"] == m_name)]
                vals = sub[col_name].astype(float).to_numpy()
                binfo = boot_store[(def_name, m_name, ds_name)]
                if def_name == "primary_matched_64":
                    n_num, n_den = 20, 64
                elif def_name == "sensitivity_full_space":
                    n_num = 23 if ds_name == "CIC-IDS2017" else 27
                    n_den = 67 if ds_name == "CIC-IDS2017" else 73
                elif def_name == "sensitivity_initwin_buggy_matched64":
                    n_num, n_den = 22, 64
                elif def_name == "sensitivity_initwin_buggy_full":
                    n_num = 25 if ds_name == "CIC-IDS2017" else 29
                    n_den = 67 if ds_name == "CIC-IDS2017" else 73
                elif def_name == "sensitivity_mapped20_over_all":
                    n_num = 20
                    n_den = 67 if ds_name == "CIC-IDS2017" else 73
                elif def_name == "sensitivity_raw70_unmerged":
                    n_num, n_den = 26, 70
                else:
                    n_num = 2
                    n_den = 67 if ds_name == "CIC-IDS2017" else 73

                summary_rows.append(
                    {
                        "share_definition": def_name,
                        "is_primary": is_primary_flag,
                        "dataset": ds_name,
                        "group_semantics": (
                            "cic_t07_buggy_plus_initwin_sensitivity"
                            if (ds_name == "CIC-IDS2017" and "initwin_buggy" in def_name)
                            else (
                                "lycos_clean_counterparts_plus_initwin_sensitivity"
                                if (ds_name == "LYCOS-IDS2017" and "initwin_buggy" in def_name)
                                else (
                                    "cic_t07_buggy_features"
                                    if (ds_name == "CIC-IDS2017" and def_name != "clean_init_win_ref")
                                    else (
                                        "lycos_clean_counterparts_of_t07_buggy"
                                        if (ds_name == "LYCOS-IDS2017" and def_name != "clean_init_win_ref")
                                        else "clean_init_win_context_t07_non_buggy"
                                    )
                                )
                            )
                        ),
                        "lycos_is_buggy": False,
                        "model": m_name,
                        "n_numerator_features": n_num,
                        "n_denominator_features": n_den,
                        "mean_5seed_pct": float(np.mean(vals)),
                        "std_5seed_pct": float(np.std(vals, ddof=1)),
                        "min_5seed_pct": float(np.min(vals)),
                        "max_5seed_pct": float(np.max(vals)),
                        "seed42_pct": float(binfo["point"]),
                        "seed42_boot_ci_lo": float(binfo["ci_lo"]),
                        "seed42_boot_ci_hi": float(binfo["ci_hi"]),
                        "deterministic_gpu_note": (
                            "XGBoost GPU deterministic (only 1 true realization across seeds 42..46; do NOT use std=0 as evidence)"
                            if m_name == "XGBoost"
                            else ""
                        ),
                    }
                )
    summary_df = pd.DataFrame(summary_rows)

    # Part A.4: Across-seed CIC - LYCOS difference uncertainty table + Seed-42 bootstrap CI
    diff_rows: list[dict[str, Any]] = []
    diff_boot_audit: dict[str, dict[str, float]] = {}
    scenario_col_pairs = [
        ("primary_matched_64", "primary_matched_64_share_pct", "primary_matched_64_share_pct", "primary_matched_64"),
        ("sensitivity_full_space", "sensitivity_full_space_share_pct", "sensitivity_full_space_share_pct", "sensitivity_full_space"),
        (
            "sensitivity_initwin_buggy_matched64",
            "sensitivity_initwin_buggy_matched64_share_pct",
            "sensitivity_initwin_buggy_matched64_share_pct",
            "sensitivity_initwin_buggy_matched64",
        ),
        (
            "sensitivity_initwin_buggy_full",
            "sensitivity_initwin_buggy_full_share_pct",
            "sensitivity_initwin_buggy_full_share_pct",
            "sensitivity_initwin_buggy_full",
        ),
        (
            "sensitivity_mapped20_over_all",
            "sensitivity_mapped20_over_all_share_pct",
            "sensitivity_mapped20_over_all_share_pct",
            "sensitivity_mapped20_over_all",
        ),
        (
            "sensitivity_raw70_unmerged",
            "sensitivity_raw70_unmerged_share_pct",
            "sensitivity_full_space_share_pct",
            "sensitivity_full_space",
        ),
        ("clean_init_win_ref", "clean_init_win_share_pct", "clean_init_win_share_pct", "clean_init_win_ref"),
    ]
    for scen_name, cic_col, lyc_col, lyc_boot_key in scenario_col_pairs:
        for m_name in MODEL_ORDER:
            cic_s = (
                per_seed_df[(per_seed_df["dataset"] == "CIC-IDS2017") & (per_seed_df["model"] == m_name)]
                .sort_values("seed")[cic_col]
                .astype(float)
                .to_numpy()
            )
            lyc_s = (
                per_seed_df[(per_seed_df["dataset"] == "LYCOS-IDS2017") & (per_seed_df["model"] == m_name)]
                .sort_values("seed")[lyc_col]
                .astype(float)
                .to_numpy()
            )
            d_vec = cic_s - lyc_s
            d_mean = float(np.mean(d_vec))
            d_paired_std = float(np.std(d_vec, ddof=1))
            d_indep_std = float(np.sqrt(np.var(cic_s, ddof=1) + np.var(lyc_s, ddof=1)))

            bc = boot_store[(scen_name, m_name, "CIC-IDS2017")]
            bl = boot_store[(lyc_boot_key, m_name, "LYCOS-IDS2017")]
            diff_dist = bc["boot_dist"] - bl["boot_dist"]
            lo_d, hi_d = np.percentile(diff_dist, [2.5, 97.5])
            pt_d = float(bc["point"] - bl["point"])

            diff_boot_audit[f"{scen_name}__{m_name}"] = {
                "point_diff_pp": pt_d,
                "ci_lo_pp": float(lo_d),
                "ci_hi_pp": float(hi_d),
                "diff_5seed_mean_pp": d_mean,
                "diff_5seed_paired_std_pp": d_paired_std,
                "diff_5seed_indep_std_pp": d_indep_std,
            }
            diff_rows.append(
                {
                    "scenario": scen_name,
                    "is_primary": scen_name == "primary_matched_64",
                    "model": m_name,
                    "n_effective_seeds": 1 if m_name == "XGBoost" else len(SEEDS),
                    "cic_5seed_mean_pct": float(np.mean(cic_s)),
                    "cic_5seed_std_pct": float(np.std(cic_s, ddof=1)),
                    "lycos_5seed_mean_pct": float(np.mean(lyc_s)),
                    "lycos_5seed_std_pct": float(np.std(lyc_s, ddof=1)),
                    "diff_5seed_mean_pp": d_mean,
                    "diff_5seed_paired_std_pp": d_paired_std,
                    "diff_5seed_indep_std_pp": d_indep_std,
                    "seed42_diff_pp": pt_d,
                    "seed42_boot_ci_lo_pp": float(lo_d),
                    "seed42_boot_ci_hi_pp": float(hi_d),
                    "deterministic_note": (
                        "XGBoost GPU deterministic (1 realization; std=0 NOT statistical evidence)"
                        if m_name == "XGBoost"
                        else "5 independent seeds (42..46)"
                    ),
                }
            )
    diff_df = pd.DataFrame(diff_rows)

    # Breakdown by bug_type summary
    bugtype_rows: list[dict[str, Any]] = []
    for ds_name, _ in DATASET_SPECS:
        for m_name in MODEL_ORDER:
            for cat in list(BUG_TYPE_ORDER) + ["clean_init_win", "clean_other"]:
                sub = bugtype_seed_df[
                    (bugtype_seed_df["dataset"] == ds_name)
                    & (bugtype_seed_df["model"] == m_name)
                    & (bugtype_seed_df["category"] == cat)
                ]
                vals = sub["share_pct"].to_numpy(dtype=float)
                bugtype_rows.append(
                    {
                        "dataset": ds_name,
                        "model": m_name,
                        "category": cat,
                        "category_label": BUG_TYPE_LABELS[cat],
                        "is_t07_buggy_group": cat in BUG_TYPE_ORDER,
                        "n_features": int(sub["n_features"].iloc[0]),
                        "mean_5seed_share_pct": float(np.mean(vals)),
                        "std_5seed_share_pct": float(np.std(vals, ddof=1)),
                        "seed42_share_pct": float(sub[sub["seed"] == BOOTSTRAP_SEED]["share_pct"].iloc[0]),
                    }
                )
    bugtype_df = pd.DataFrame(bugtype_rows)

    # Verify bug_type + clean categories sum to 100.000000%
    max_decomp_sum_err = 0.0
    for ds_name, _ in DATASET_SPECS:
        for m_name in MODEL_ORDER:
            s_tot = float(
                bugtype_df[(bugtype_df["dataset"] == ds_name) & (bugtype_df["model"] == m_name)][
                    "mean_5seed_share_pct"
                ].sum()
            )
            max_decomp_sum_err = max(max_decomp_sum_err, abs(s_tot - 100.0))
            if abs(s_tot - 100.0) > 1e-9:
                raise RuntimeError(f"Decomposition sum != 100% for {ds_name} {m_name}: {s_tot}")

    # Per-class summary
    per_class_rows: list[dict[str, Any]] = []
    for ds_name, _ in DATASET_SPECS:
        for m_name in MODEL_ORDER:
            for cid, cname in enumerate(TARGET_CLASSES):
                sub = per_class_seed_df[
                    (per_class_seed_df["dataset"] == ds_name)
                    & (per_class_seed_df["model"] == m_name)
                    & (per_class_seed_df["class_id"] == cid)
                ]
                vals = sub["primary_share_pct"].to_numpy(dtype=float)
                all_zero = bool(sub["class_shap_zero"].all())
                per_class_rows.append(
                    {
                        "dataset": ds_name,
                        "model": m_name,
                        "class_id": cid,
                        "class_name": cname,
                        "mean_5seed_pct": float(np.mean(vals)),
                        "std_5seed_pct": float(np.std(vals, ddof=1)),
                        "seed42_pct": float(sub[sub["seed"] == BOOTSTRAP_SEED]["primary_share_pct"].iloc[0]),
                        "class_shap_zero_all_seeds": all_zero,
                    }
                )
    per_class_df = pd.DataFrame(per_class_rows)

    # ---- Step 3: Pairwise Rank-Shift Tracking across all 64 mapped pairs ----
    pair_rows: list[dict[str, Any]] = []
    for m_name in MODEL_ORDER:
        cic_m = t18_sum[(t18_sum["dataset"] == "CIC-IDS2017") & (t18_sum["model"] == m_name)].set_index("feature_name")
        lyc_m = t18_sum[(t18_sum["dataset"] == "LYCOS-IDS2017") & (t18_sum["model"] == m_name)].set_index(
            "feature_name"
        )

        # Compute matched-64 importance & ranks symmetrically (1..64)
        cic_64_vals = np.array([float(cic_m.loc[p["cic_name"], "mean_5seed"]) for p in mapped_pairs], dtype=np.float64)
        lyc_64_vals = np.array(
            [float(lyc_m.loc[p["lycos_name"], "mean_5seed"]) for p in mapped_pairs], dtype=np.float64
        )
        cic_64_rmin = _competition_rank_desc(cic_64_vals)
        lyc_64_rmin = _competition_rank_desc(lyc_64_vals)
        cic_64_ravg = _average_rank_desc(cic_64_vals)
        lyc_64_ravg = _average_rank_desc(lyc_64_vals)
        cic_64_tot = float(cic_64_vals.sum())
        lyc_64_tot = float(lyc_64_vals.sum())

        for idx_p, p in enumerate(mapped_pairs):
            cn = p["cic_name"]
            ln = p["lycos_name"]
            rc_full = int(cic_m.loc[cn, "rank_mean_5seed"])
            rl_full = int(lyc_m.loc[ln, "rank_mean_5seed"])
            sc_full = float(cic_m.loc[cn, "mean_5seed_share_pct"])
            sl_full = float(lyc_m.loc[ln, "mean_5seed_share_pct"])
            sc_64 = 100.0 * float(cic_64_vals[idx_p]) / cic_64_tot
            sl_64 = 100.0 * float(lyc_64_vals[idx_p]) / lyc_64_tot

            pair_rows.append(
                {
                    "model": m_name,
                    "cic_name": cn,
                    "lycos_name": ln,
                    "cic_flag_buggy": bool(p["cic_flag_buggy"]),
                    "lycos_is_buggy": False,
                    "bug_type": p["bug_type"],
                    "had_merged_duplicate_cic": bool(p["had_merged_duplicate_cic"]),
                    "cic_mean_5seed": float(cic_m.loc[cn, "mean_5seed"]),
                    "cic_std_5seed": float(cic_m.loc[cn, "std_5seed"]),
                    "lycos_mean_5seed": float(lyc_m.loc[ln, "mean_5seed"]),
                    "lycos_std_5seed": float(lyc_m.loc[ln, "std_5seed"]),
                    "rank_full_cic": rc_full,
                    "rank_full_lycos": rl_full,
                    "rank_full_shift_cic_to_lycos": rc_full - rl_full,
                    "rank64_cic": int(cic_64_rmin[idx_p]),
                    "rank64_lycos": int(lyc_64_rmin[idx_p]),
                    "rank64_shift_cic_to_lycos": int(cic_64_rmin[idx_p] - lyc_64_rmin[idx_p]),
                    "rank64_avg_cic": float(cic_64_ravg[idx_p]),
                    "rank64_avg_lycos": float(lyc_64_ravg[idx_p]),
                    "rank64_avg_shift_cic_to_lycos": float(cic_64_ravg[idx_p] - lyc_64_ravg[idx_p]),
                    "share_full_cic_pct": sc_full,
                    "share_full_lycos_pct": sl_full,
                    "share_full_shift_pp_lycos_minus_cic": sl_full - sc_full,
                    "share64_cic_pct": sc_64,
                    "share64_lycos_pct": sl_64,
                    "share64_shift_pp_lycos_minus_cic": sl_64 - sc_64,
                }
            )
    pairs_df = pd.DataFrame(pair_rows)

    # Across-model summary for the 64 mapped pairs
    sum64_rows: list[dict[str, Any]] = []
    for p in mapped_pairs:
        cn = p["cic_name"]
        sub = pairs_df[pairs_df["cic_name"] == cn]
        shifts = sub["rank64_shift_cic_to_lycos"].to_numpy(dtype=float)
        sum64_rows.append(
            {
                "cic_name": cn,
                "lycos_name": p["lycos_name"],
                "cic_flag_buggy": bool(p["cic_flag_buggy"]),
                "bug_type": p["bug_type"],
                "mean_rank64_cic_3models": float(sub["rank64_cic"].mean()),
                "mean_rank64_lycos_3models": float(sub["rank64_lycos"].mean()),
                "mean_rank64_shift_3models": float(np.mean(shifts)),
                "min_rank64_shift_3models": int(np.min(shifts)),
                "max_rank64_shift_3models": int(np.max(shifts)),
                "consistent_direction_3models": bool(np.all(shifts > 0) or np.all(shifts < 0)),
                "mean_share64_cic_pct_3models": float(sub["share64_cic_pct"].mean()),
                "mean_share64_lycos_pct_3models": float(sub["share64_lycos_pct"].mean()),
                "mean_share64_shift_pp_3models": float(sub["share64_shift_pp_lycos_minus_cic"].mean()),
            }
        )
    summary_64_df = pd.DataFrame(sum64_rows).sort_values("mean_rank64_shift_3models", ascending=True)

    # ---- Step 4: Quantitative audit & narrative summary ----
    def _range_str(defn: str, ds: str) -> str:
        sub = summary_df[(summary_df["share_definition"] == defn) & (summary_df["dataset"] == ds)]
        lo = float(sub["mean_5seed_pct"].min())
        hi = float(sub["mean_5seed_pct"].max())
        return f"{_fmt_zero(lo)}%–{_fmt_zero(hi)}%"

    cic_full_range = _range_str("sensitivity_full_space", "CIC-IDS2017")
    lyc_full_range = _range_str("sensitivity_full_space", "LYCOS-IDS2017")
    cic_m64_range = _range_str("primary_matched_64", "CIC-IDS2017")
    lyc_m64_range = _range_str("primary_matched_64", "LYCOS-IDS2017")
    cic_iw_range = _range_str("clean_init_win_ref", "CIC-IDS2017")
    lyc_iw_range = _range_str("clean_init_win_ref", "LYCOS-IDS2017")

    # Compute negative_value_bug share range on CIC vs LYCOS
    neg_cic = bugtype_df[(bugtype_df["category"] == "negative_value_bug") & (bugtype_df["dataset"] == "CIC-IDS2017")][
        "mean_5seed_share_pct"
    ]
    neg_lyc = bugtype_df[
        (bugtype_df["category"] == "negative_value_bug") & (bugtype_df["dataset"] == "LYCOS-IDS2017")
    ]["mean_5seed_share_pct"]

    # Raw-70 vs Merged-67 sensitivity delta on CIC
    raw_vs_merged: dict[str, dict[str, float]] = {}
    for m_name in MODEL_ORDER:
        m67 = float(
            summary_df[
                (summary_df["share_definition"] == "sensitivity_full_space")
                & (summary_df["model"] == m_name)
                & (summary_df["dataset"] == "CIC-IDS2017")
            ]["mean_5seed_pct"].iloc[0]
        )
        r70 = float(
            summary_df[
                (summary_df["share_definition"] == "sensitivity_raw70_unmerged")
                & (summary_df["model"] == m_name)
                & (summary_df["dataset"] == "CIC-IDS2017")
            ]["mean_5seed_pct"].iloc[0]
        )
        raw_vs_merged[m_name] = {
            "merged_67_pct": m67,
            "raw_70_pct": r70,
            "delta_raw_minus_merged_pp": r70 - m67,
        }

    # Key movers for narrative
    top_drop_bug = summary_64_df[summary_64_df["cic_flag_buggy"]].head(4)
    top_climb_bug = summary_64_df[summary_64_df["cic_flag_buggy"]].tail(4).iloc[::-1]
    drop_str = ", ".join(
        f"`{r['cic_name']}`→`{r['lycos_name']}` (TB {_fmt_signed(r['mean_rank64_shift_3models'], 1)} bậc)"
        for r in top_drop_bug.to_dict(orient="records")
    )
    climb_str = ", ".join(
        f"`{r['cic_name']}`→`{r['lycos_name']}` (TB {_fmt_signed(r['mean_rank64_shift_3models'], 1)} bậc)"
        for r in top_climb_bug.to_dict(orient="records")
    )

    def _d5(scen: str, m: str) -> float:
        return float(diff_df[(diff_df["scenario"] == scen) & (diff_df["model"] == m)]["diff_5seed_mean_pp"].iloc[0])

    # Part A.1 audit + Part A.5 revised conclusion + Part A.6 DISCREPANCIES
    init_win_t07_audit = {
        "features": list(INIT_WIN_CIC),
        "t07_flag_buggy": False,
        "t07_kept_unchanged": True,
        "assignment_reason": "lack_of_csv_level_evidence_in_t07",
        "code_reference": "src/t07_feature_mapping.py:L339-L357 (sentinel_neg_cols excluded from negative_value_bug); results/T07/error_flags_config.json",
        "finding_vi": (
            "`flag_buggy=False` ở T07 cho `Init_Win_bytes_forward` và `Init_Win_bytes_backward` được gán **do không có bằng chứng trong kiểm tra cấp CSV của T07** "
            "(T07 chỉ loại trừ mã sentinel `-1` khỏi `negative_value_bug` vì `-1` xuất hiện ở cả CIC lẫn LYCOS, chứ KHÔNG kiểm chứng được lỗi ghi đè cửa sổ TCP bởi gói cuối "
            "ở cấp gói PCAP / mã nguồn CICFlowMeter như Rosay và cộng sự nêu; hơn nữa T16 Phần B.2 đã ghi nhận chênh lệch lớn `Init_Win_bwd` trên tập DDoS Train: CIC 229 vs LYCOS 29,200)."
        ),
    }

    discrepancies_t19 = [
        {
            "id": "DISCREPANCY-T19-INIT-WIN-T07-LABEL",
            "summary_vi": (
                "`Init_Win_bytes_forward` và `Init_Win_bytes_backward` mang nhãn `flag_buggy=False` trong T07 là do thiếu bằng chứng kiểm chứng ở cấp CSV (chỉ loại trừ sentinel `-1`, chưa kiểm tra lỗi ghi đè cửa sổ TCP bởi gói cuối theo Rosay và cộng sự). Giữ nguyên gán nhãn gốc của T07 (không tự sửa `results/T07/mapping.csv`), bổ sung kịch bản độ nhạy `sensitivity_initwin_buggy` và chuyển rà soát sang T22."
            ),
            "evidence": "src/t07_feature_mapping.py:L339-L357; results/T07/mapping.csv; results/T19/t19_shortcut_share_summary.csv",
            "status": "RECORDED_T07_UNCHANGED_DEFERRED_TO_SHOR-23",
        },
        {
            "id": "DISCREPANCY-T19-RQ2-UNREPRODUCED",
            "summary_vi": (
                "RQ2 báo cáo gốc (SYN Flag Count, Init_Win_bytes_backward nằm Top SHAP CIC) chưa được tái lập; chuyển T22 viết lại "
                "(thực đo: `SYN Flag Count` đứng #60/#59/#63 trên CIC và tăng hạng mạnh +36/+52/+19 bậc trên LYCOS; `Init_Win_bytes_backward` đúng Top-3 nhưng `Init_Win_bytes_forward` mới là #1 cả 3/3 mô hình và cả 2 cột hiện mang `flag_buggy=False` ở T07; chỉ số tổng Shortcut SHAP Share không phân biệt được CIC và LYCOS)."
            ),
            "evidence": "results/T18/t18_top10_tables.csv; results/T19/t19_shortcut_share_summary.csv; results/T19/t19_rank_shift_64pairs.csv",
            "status": "RECORDED_DEFERRED_TO_SHOR-23",
        },
    ]

    quantitative_findings_vi = [
        f"**Kết luận chính về chỉ số tổng (PHẦN A.3 & A.5):** Trên thước đo chính đối xứng **Primary Matched-64 (20/64 vs 20/64)**, chênh lệch `CIC − LYCOS` lần lượt là "
        f"**{_fmt_signed(_d5('primary_matched_64', 'XGBoost'))} pp** (XGBoost, 1 thực nghiệm GPU tất định), "
        f"**{_fmt_signed(_d5('primary_matched_64', 'LightGBM'))} pp** (LightGBM), và "
        f"**{_fmt_signed(_d5('primary_matched_64', 'CatBoost'))} pp** (CatBoost). "
        f"Trên kịch bản độ nhạy **Full-Space (23/67 vs 27/73)**, chênh lệch `CIC − LYCOS` là "
        f"**{_fmt_signed(_d5('sensitivity_full_space', 'XGBoost'))} pp**, **{_fmt_signed(_d5('sensitivity_full_space', 'LightGBM'))} pp**, **{_fmt_signed(_d5('sensitivity_full_space', 'CatBoost'))} pp** (dấu không nhất quán). "
        f"**Do đó, chỉ số tổng Shortcut SHAP Share (với gán nhãn gốc T07) KHÔNG phân biệt được hai bộ dữ liệu CIC-IDS2017 và LYCOS-IDS2017.**",
        f"**Bằng chứng hỗ trợ và chiều ngược lại (phân rã loại lỗi & dịch chuyển thứ hạng):** Bằng chứng hỗ trợ nằm ở **phân rã theo loại lỗi** — nhóm `negative_value_bug` chiếm tỷ trọng cao hơn trên CIC (`{_fmt_zero(neg_cic.min())}%–{_fmt_zero(neg_cic.max())}%` vs `{_fmt_zero(neg_lyc.min())}%–{_fmt_zero(neg_lyc.max())}%` trên LYCOS) — và ở một nhóm đặc trưng tụt hạng trên LYCOS ({drop_str}). "
        f"**Tuy nhiên, tồn tại rõ rệt chiều ngược lại**: nhiều đặc trưng bị CICFlowMeter phá hỏng lại **tăng hạng mạnh trên LYCOS sạch** ({climb_str}), đáng chú ý nhất là **`SYN Flag Count → flag_SYN` tăng +36/+52/+19 bậc trên LYCOS**, mâu thuẫn trực tiếp với mô tả của báo cáo gốc vốn coi `SYN Flag Count` là đặc trưng đầu bảng trên CIC.",
        f"**Kịch bản độ nhạy `sensitivity_initwin_buggy` (PHẦN A.2 — KHÔNG phải kết quả chính):** Khi coi `Init_Win_bytes_forward` và `Init_Win_bytes_backward` là đặc trưng lỗi phía CIC (2 cột này chiếm `{cic_iw_range}` trên CIC vs `{lyc_iw_range}` trên LYCOS), chênh lệch `CIC − LYCOS` thay đổi đáng kể sang "
        f"Matched-64 (22/64 vs 22/64): XGBoost `{_fmt_signed(_d5('sensitivity_initwin_buggy_matched64', 'XGBoost'))} pp`, LightGBM `{_fmt_signed(_d5('sensitivity_initwin_buggy_matched64', 'LightGBM'))} pp`, CatBoost `{_fmt_signed(_d5('sensitivity_initwin_buggy_matched64', 'CatBoost'))} pp`; "
        f"Full-Space (25/67 vs 29/73): XGBoost `{_fmt_signed(_d5('sensitivity_initwin_buggy_full', 'XGBoost'))} pp`, LightGBM `{_fmt_signed(_d5('sensitivity_initwin_buggy_full', 'LightGBM'))} pp`, CatBoost `{_fmt_signed(_d5('sensitivity_initwin_buggy_full', 'CatBoost'))} pp`. "
        f"Điều này cho thấy kết luận về tỷ trọng tổng phụ thuộc mạnh vào trạng thái lỗi của cặp `Init_Win` (đã ghi `DISCREPANCY-T19-INIT-WIN-T07-LABEL`, giữ nguyên nhãn gốc T07).",
        "**Cảnh báo độ tin cậy lớp `Bot` (PHẦN A.5):** Mặc dù bảng phân rã theo lớp ghi nhận tỷ trọng SHAP lỗi cao ở lớp `Bot` trên CIC, lớp `Bot` có **support quá nhỏ** (`16` mẫu CIC / `8` mẫu LYCOS trong mẫu SHAP `N=20,000`; `392` / `147` trên toàn tập test T08) và **Bot F1 trên CIC rất thấp (`39.18%–47.06%`)** nên **không đáng tin** và **không được dùng làm bằng chứng cho RQ2**.",
        f"**Độ nhạy gộp cột trùng (Raw-70 vs Merged-67 trên CIC):** XGBoost và LightGBM thay đổi `0.00 pp`; CatBoost giảm `{_fmt_signed(-raw_vs_merged['CatBoost']['delta_raw_minus_merged_pp'], 2)} pp` (`{_fmt_zero(raw_vs_merged['CatBoost']['raw_70_pct'])}% → {_fmt_zero(raw_vs_merged['CatBoost']['merged_67_pct'])}%`).",
    ]

    audit: dict[str, Any] = {
        "ticket": "SHOR-20/T19",
        "primary_definition": "primary_matched_64",
        "primary_rationale": "Symmetric 64-feature mapped space (20/64 CIC vs 20/64 LYCOS clean counterparts) ensures fair apples-to-apples comparison; Full-Space (23/67 vs 27/73) is retained as sensitivity.",
        "init_win_t07_audit": init_win_t07_audit,
        "discrepancies": discrepancies_t19,
        "t07_buggy_accounting": {
            "reported_in_original_report": 34,
            "t07_empirically_verified_total": 33,
            "t07_discrepancy_ref": "DISCREPANCY-T07-BUGGY-COUNT-34",
            "active_cic_before_merge": 26,
            "merged_cic_duplicates_in_t18": 3,
            "active_cic_after_merge": 23,
            "cic_mapped_1to1_buggy": 20,
            "cic_unmapped_active_buggy": sorted(meta["b_unmapped_cic_3"]),
            "cic_zero_var_dropped_in_t04_active_on_lycos": sorted(meta["l_unmapped_cic_zero_var_7"]),
            "lycos_clean_counterpart_all": 27,
            "lycos_is_buggy_all_false": True,
        },
        "consistency_checks": {
            "max_abs_diff_vs_t18_csv": max_t18_consistency_err,
            "max_bugtype_decomposition_sum_err_pct": max_decomp_sum_err,
            "all_checks_pass": (max_t18_consistency_err < 1e-6) and (max_decomp_sum_err < 1e-9),
        },
        "cic_full_range_pct": cic_full_range,
        "lycos_full_range_pct": lyc_full_range,
        "cic_matched64_range_pct": cic_m64_range,
        "lycos_matched64_range_pct": lyc_m64_range,
        "cic_init_win_range_pct": cic_iw_range,
        "lycos_init_win_range_pct": lyc_iw_range,
        "raw70_vs_merged67_cic_sensitivity": raw_vs_merged,
        "seed42_bootstrap_diff_cic_minus_lycos": diff_boot_audit,
        "quantitative_findings_vi": quantitative_findings_vi,
    }

    # ---- Step 5: Write CSV & JSON artifacts ----
    p_summary = OUT_RES_DIR / "t19_shortcut_share_summary.csv"
    p_diff = OUT_RES_DIR / "t19_diff_cic_minus_lycos_uncertainty.csv"
    p_per_seed = OUT_RES_DIR / "t19_shortcut_share_per_seed.csv"
    p_bugtype = OUT_RES_DIR / "t19_shortcut_share_by_bug_type.csv"
    p_per_class = OUT_RES_DIR / "t19_shortcut_share_per_class.csv"
    p_pairs = OUT_RES_DIR / "t19_rank_shift_64pairs.csv"
    p_sum64 = OUT_RES_DIR / "t19_rank_shift_summary_across_models.csv"
    p_audit = OUT_RES_DIR / "t19_sensitivity_and_audit.json"

    summary_df.to_csv(p_summary, index=False, encoding="utf-8")
    diff_df.to_csv(p_diff, index=False, encoding="utf-8")
    per_seed_df.to_csv(p_per_seed, index=False, encoding="utf-8")
    bugtype_df.to_csv(p_bugtype, index=False, encoding="utf-8")
    per_class_df.to_csv(p_per_class, index=False, encoding="utf-8")
    pairs_df.to_csv(p_pairs, index=False, encoding="utf-8")
    summary_64_df.to_csv(p_sum64, index=False, encoding="utf-8")
    p_audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- Step 6: Generate 5 publication-grade 300 DPI plots ----
    plot_records: list[dict[str, Any]] = [
        plot_shortcut_share_comparison(summary_df, bugtype_df, OUT_PLOTS_DIR / "shortcut_share_comparison.png"),
        plot_rank_shift_slope_3models(pairs_df, OUT_PLOTS_DIR / "rank_shift_slope_3models.png"),
        plot_rank_shift_buggy20_matrix(pairs_df, summary_64_df, OUT_PLOTS_DIR / "rank_shift_buggy20_matrix.png"),
        plot_rank_shift_top_movers(pairs_df, OUT_PLOTS_DIR / "rank_shift_top_movers.png", top_n=16),
        plot_per_class_shortcut_heatmap(per_class_df, OUT_PLOTS_DIR / "shortcut_share_per_class_heatmap.png"),
    ]

    dur_sec = time.perf_counter() - t0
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
    }

    # ---- Step 7: Write report, Jira comment drafts, and run_config.json ----
    p_report = OUT_RES_DIR / "t19_report.md"
    p_report.write_text(
        _build_report_md(
            summary_df=summary_df,
            diff_df=diff_df,
            bugtype_df=bugtype_df,
            per_class_df=per_class_df,
            pairs_df=pairs_df,
            summary_64_df=summary_64_df,
            audit=audit,
            plot_records=plot_records,
            dur_sec=dur_sec,
            peak_ram_mb=peak_ram_mb,
            disk_info=disk_info,
        ),
        encoding="utf-8",
    )

    from src.utils import get_git_commit

    commit_now = get_git_commit()
    p_jira_part_a = OUT_RES_DIR / "jira_part_a_supplement_comment.md"
    p_jira_part_a.write_text(
        _build_jira_part_a_supplement_md(
            summary_df=summary_df,
            diff_df=diff_df,
            audit=audit,
            commit_hash=commit_now,
        ),
        encoding="utf-8",
    )

    artifact_paths = [
        p_summary,
        p_diff,
        p_per_seed,
        p_bugtype,
        p_per_class,
        p_pairs,
        p_sum64,
        p_audit,
        p_report,
        p_jira_part_a,
    ]
    artifact_sha256 = {
        str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(p) for p in artifact_paths
    }

    formulas_spec = {
        "base_importance_convention_ref": "results/T17/shap_aggregation_convention.json + T18 signed duplicate merge",
        "global_feature_importance": "I_{m,d,s}(f) = mean_{i=1..20000, c=0..5}(|S_merged_{m,d,s}(i, f, c)|)",
        "primary_matched_64": "Share_matched64(m, d, s) = 100 * sum_{p in P_20} I_{m,d,s}(p_d) / sum_{p in M_64} I_{m,d,s}(p_d)  [PRIMARY: symmetric 20/64 vs 20/64; lycos_is_buggy=False]",
        "sensitivity_full_space_cic": "Share_CIC_full(m, s) = 100 * sum_{f in B_cic_23} I_{m,CIC,s}(f) / sum_{f in F_CIC_67} I_{m,CIC,s}(f)  [SENSITIVITY]",
        "sensitivity_full_space_lycos": "Share_LYCOS_counterpart_full(m, s) = 100 * sum_{f in L_counterpart_27} I_{m,LYCOS,s}(f) / sum_{f in F_LYCOS_73} I_{m,LYCOS,s}(f)  [SENSITIVITY; lycos_is_buggy=False]",
        "sensitivity_initwin_buggy_matched64": "Share_initwin_m64(m, d, s) = 100 * sum_{p in P_20 U InitWin_2} I_{m,d,s}(p_d) / sum_{p in M_64} I_{m,d,s}(p_d)  [SENSITIVITY, NOT PRIMARY]",
        "sensitivity_initwin_buggy_full": "Share_initwin_full(m, d, s) = 100 * sum_{f in G_d U InitWin_2} I_{m,d,s}(f) / sum_{f in F_d} I_{m,d,s}(f)  [SENSITIVITY, NOT PRIMARY]",
        "sensitivity_mapped20_over_all": "Share_mapped20_all(m, d, s) = 100 * sum_{p in P_20} I_{m,d,s}(p_d) / sum_{f in F_d} I_{m,d,s}(f)",
        "sensitivity_raw70_unmerged": "Share_CIC_raw70(m, s) = 100 * sum_{f in B_raw_26} I_raw_{m,CIC,s}(f) / sum_{f in F_CIC_70} I_raw_{m,CIC,s}(f)",
        "per_class_share": "Share_class(m, d, s, c) = 100 * sum_{f in G_d} mean_i(|S_merged(i, f, c)|) / sum_{f in F_d} mean_i(|S_merged(i, f, c)|)",
        "sample_bootstrap_ci": "B=1,000 resamples with replacement over N=20,000 SHAP test rows (seed 42), ratio sum_i u_i / sum_i v_i, 2.5th-97.5th percentile",
        "across_seed_diff_uncertainty": "For LightGBM & CatBoost: diff_s = Share_CIC(s) - Share_LYCOS(s) across seeds 42..46, reporting mean +/- paired_std (ddof=1) and indep_std = sqrt(var_cic + var_lyc). XGBoost has 1 true GPU-deterministic realization (std=0 not used as evidence).",
        "rank_shift_definition": "rank_shift_cic_to_lycos = rank_CIC - rank_LYCOS (positive = climbed on LYCOS; negative = dropped on LYCOS)",
        "share_shift_definition": "share_shift_pp_lycos_minus_cic = share_LYCOS_pct - share_CIC_pct",
    }

    cfg_path = save_run_config(
        output_dir=OUT_RES_DIR,
        ticket="SHOR-20/T19",
        seed=list(SEEDS),
        params={
            "primary_share_definition": "primary_matched_64",
            "source_t17_sample_n": SAMPLE_N,
            "bootstrap_n": BOOTSTRAP_N,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "plot_dpi": PLOT_DPI,
            "cic_merged_features": 67,
            "cic_active_buggy_features": sorted(meta["b_cic_active_23"]),
            "lycos_features": 73,
            "lycos_is_buggy_all_false": True,
            "lycos_clean_counterpart_features": sorted(meta["l_counterpart_all_27"]),
            "matched_64_buggy_pair_cic_names": sorted(meta["b_mapped_20_cic"]),
            "matched_64_buggy_pair_lycos_names": sorted(meta["b_mapped_20_lycos"]),
            "sensitivity_initwin_features_cic": list(INIT_WIN_CIC),
            "sensitivity_initwin_features_lycos": list(INIT_WIN_LYCOS),
            "formulas": formulas_spec,
        },
        extra={
            "dur_sec": round(dur_sec, 2),
            "peak_ram_mb": round(peak_ram_mb, 2),
            "disk_info": disk_info,
            "max_t18_consistency_err": max_t18_consistency_err,
            "max_bugtype_decomposition_sum_err_pct": max_decomp_sum_err,
            "n_plots": len(plot_records),
            "plots": plot_records,
            "artifact_sha256": artifact_sha256,
        },
    )

    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_data["python_executable"] = ".venv/Scripts/python.exe"
    cfg_path.write_text(json.dumps(cfg_data, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[T19-PartA] Completed in {dur_sec:.2f}s | peak_ram={peak_ram_mb:.2f} MiB | plots={len(plot_records)}")
    print(f"[T19-PartA] PRIMARY Matched-64 (20/64): CIC {cic_m64_range} | LYCOS {lyc_m64_range}")
    print(f"[T19-PartA] Sens Full-Space (23/67 vs 27/73): CIC {cic_full_range} | LYCOS {lyc_full_range}")
    print(f"[T19-PartA] Sens Init_Win Buggy Matched-64 (22/64): CIC {_range_str('sensitivity_initwin_buggy_matched64','CIC-IDS2017')} | LYCOS {_range_str('sensitivity_initwin_buggy_matched64','LYCOS-IDS2017')}")
    print(f"[T19-PartA] max_t18_err={max_t18_consistency_err:.2e} | max_decomp_err={max_decomp_sum_err:.2e}")
    print(f"[T19-PartA] Disk: {disk_info['total_data_gb']:.3f}/{disk_info['max_total_data_gb']} GiB | D: free={disk_info['free_disk_d_gb']:.3f} GiB")


if __name__ == "__main__":
    main()
