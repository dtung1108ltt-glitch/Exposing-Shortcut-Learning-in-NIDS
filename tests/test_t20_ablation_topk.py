"""Automated verification tests for T20 (SHOR-21): Controlled Top-k Shortcut Feature Ablation."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd

from src.t03_clean import MAX_TOTAL_DATA_GB, MIN_FREE_DISK_GB, get_dir_size_bytes, get_free_gb
from src.t06_sync_labels import TARGET_CLASSES
from src.t18_shap_plots import PLOT_DPI
from src.t20_ablation_topk import (
    K_VALUES,
    MIN_FREE_DISK_STOP_GB,
    MODEL_DISPLAY_ORDER,
    PRIMARY_METRICS,
)
from src.utils import PROJECT_ROOT

T20_RES = PROJECT_ROOT / "results/T20"
T20_PLOTS = T20_RES / "plots"
T20_NPZ = PROJECT_ROOT / "data/processed/t20_aux/t20_test_ypred.npz"


def _read_png_dimensions_and_dpi(path: Path) -> tuple[int, int, float, float]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {path}"
    pos = 8
    width = height = 0
    dpi_x = dpi_y = 0.0
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        cdata = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height = struct.unpack(">II", cdata[:8])
        elif ctype == b"pHYs":
            ppu_x, ppu_y, unit = struct.unpack(">IIB", cdata[:9])
            if unit == 1:
                dpi_x = ppu_x * 0.0254
                dpi_y = ppu_y * 0.0254
        elif ctype == b"IEND":
            break
    return width, height, dpi_x, dpi_y


def test_t20_artifacts_train_only_ranking_and_config() -> None:
    expected_files = [
        "t20_train_rankings.csv",
        "t20_dropped_feature_sets.json",
        "t20_ablation_per_seed.csv",
        "t20_ablation_summary.csv",
        "t20_ablation_diff_a_vs_b.csv",
        "t20_per_class_recall.csv",
        "t20_stability_audit.json",
        "t20_report.md",
        "jira_checkpoint_comment.md",
        "run_config.json",
    ]
    for name in expected_files:
        p = T20_RES / name
        assert p.exists() and p.is_file() and p.stat().st_size > 0, f"Missing T20 artifact: {name}"

    assert T20_NPZ.exists() and T20_NPZ.stat().st_size > 100_000

    cfg = json.loads((T20_RES / "run_config.json").read_text(encoding="utf-8"))
    cfg_txt = json.dumps(cfg)
    assert "C:\\Users" not in cfg_txt
    assert "D:\\" not in str(cfg.get("python_executable", ""))
    assert cfg["params"]["models_saved_to_disk"] is False
    assert "TRAIN_ONLY" in cfg["params"]["ranking_source"]["data_split"]
    assert cfg["params"]["plot_dpi"] == PLOT_DPI

    # Verify NO saved model binary files inside data/processed/t20_aux/
    aux_dir = PROJECT_ROOT / "data/processed/t20_aux"
    for ext in ("*.ubj", "*.txt", "*.cbm", "*.joblib", "*.pkl"):
        assert list(aux_dir.rglob(ext)) == [], f"Forbidden model file found in t20_aux: {ext}"

    # Verify train-only rankings cover all 64 mapped features x 3 models = 192 rows
    rk_df = pd.read_csv(T20_RES / "t20_train_rankings.csv", keep_default_na=False)
    assert len(rk_df) == 64 * 3
    for m in MODEL_DISPLAY_ORDER:
        sub = rk_df[rk_df["model"] == m]
        assert len(sub) == 64
        assert int(sub["flag_buggy_t07"].astype(bool).sum()) == 20
        assert np.isclose(float(sub["train_imp_share64_pct"].sum()), 100.0, atol=1e-9)
        assert not sub["importance_source"].str.contains("SHAP|test", case=False).any()


def test_t20_ablation_tables_stability_and_t16_parity() -> None:
    per_seed = pd.read_csv(T20_RES / "t20_ablation_per_seed.csv", keep_default_na=False)
    summary = pd.read_csv(T20_RES / "t20_ablation_summary.csv", keep_default_na=False)
    diff_df = pd.read_csv(T20_RES / "t20_ablation_diff_a_vs_b.csv", keep_default_na=False)
    pc_df = pd.read_csv(T20_RES / "t20_per_class_recall.csv", keep_default_na=False)
    audit = json.loads((T20_RES / "t20_stability_audit.json").read_text(encoding="utf-8"))

    # 134 newly trained models (22 XGB + 66 CB + 46 LGB) + 21 reused T16 k=0 evals
    assert audit["n_models_trained"] == 134
    assert audit["total_nan_inf"] == 0
    assert audit["all_completed_rounds"] is True
    assert audit["max_consistency_diff"] < 1e-12

    # Summary must have exact 3 models x 3 directions x (1 baseline + 4 buggy + 4 ctrl_imp + 1 ctrl_rand) = 90 rows
    assert len(summary) == 3 * 3 * 10

    # Paired diff table: 3 models x 3 directions x 4 k values x 5 primary metrics = 180 rows
    assert len(diff_df) == 3 * 3 * len(K_VALUES) * len(PRIMARY_METRICS)

    # Verify bootstrap 95% CI ordering on all 90 summary rows
    for met in PRIMARY_METRICS:
        assert (summary[f"{met}_s42_ci95_lo"] <= summary[f"{met}_s42_ci95_hi"]).all()
        assert ((summary[f"{met}_mean"] >= 0.0) & (summary[f"{met}_mean"] <= 1.0)).all()

    # Verify T16 k=0 parity (exact match with results/T16/t16_metrics_per_seed.csv)
    t16_ps = pd.read_csv(PROJECT_ROOT / "results/T16/t16_metrics_per_seed.csv")
    k0_t20 = per_seed[per_seed["variant"] == "baseline_k0"]
    assert len(k0_t20) == 21  # (1 XGB + 3 LGB + 3 CB) x 3 directions
    for row in k0_t20.to_dict(orient="records"):
        ref = t16_ps[
            (t16_ps["model"] == row["model"])
            & (t16_ps["direction"] == row["direction"])
            & (t16_ps["seed"].astype(int) == int(row["seed"]))
        ].iloc[0]
        assert np.isclose(float(row["f1_macro_6cls"]), float(ref["f1_macro_6cls"]), atol=1e-6)
        assert np.isclose(float(row["mcc"]), float(ref["mcc"]), atol=1e-6)
        assert np.isclose(float(row["fnr"]), float(ref["fnr_attack_binary"]), atol=1e-6)

    # Per-class table has exact 90 x 6 = 540 rows with Bot & Web Attack supports flagged
    assert len(pc_df) == 90 * len(TARGET_CLASSES)
    assert set(pc_df.loc[pc_df["small_support_warning"].astype(bool), "class_name"]) == {"Bot", "Web Attack"}
    cic_bot = pc_df[(pc_df["direction"] == "CIC->CIC") & (pc_df["class_name"] == "Bot")]["support"].unique().tolist()
    lyc_bot = pc_df[(pc_df["direction"] == "LYCOS->LYCOS") & (pc_df["class_name"] == "Bot")]["support"].unique().tolist()
    assert cic_bot == [392] and lyc_bot == [147]

    # Paired diff arithmetic check: diff_a_minus_b_mean == a_buggy_mean - b_control_imp_mean
    assert np.allclose(
        diff_df["diff_a_minus_b_mean"].to_numpy(dtype=float),
        diff_df["a_buggy_mean"].to_numpy(dtype=float) - diff_df["b_control_imp_mean"].to_numpy(dtype=float),
        atol=1e-12,
    )


def test_t20_plots_300dpi_report_and_disk_budget() -> None:
    expected_plots = [
        "ablation_indomain_curves_f1_mcc.png",
        "ablation_indomain_curves_5cls_fnr_fpr.png",
        "ablation_cross_cic_to_lycos_curves.png",
        "ablation_diff_a_minus_b_summary.png",
    ]
    for fname in expected_plots:
        p = T20_PLOTS / fname
        assert p.exists() and p.stat().st_size > 100_000, f"Missing or tiny plot: {fname}"
        w, h, dpi_x, dpi_y = _read_png_dimensions_and_dpi(p)
        assert dpi_x >= 299.0 and dpi_y >= 299.0, f"{fname} DPI too low: {dpi_x:.1f}x{dpi_y:.1f}"
        assert w >= 3500 and h >= 2000, f"{fname} dimensions too small: {w}x{h}"

    report_txt = (T20_RES / "t20_report.md").read_text(encoding="utf-8")
    jira_txt = (T20_RES / "jira_checkpoint_comment.md").read_text(encoding="utf-8")
    assert "-0.00%" not in report_txt
    assert "-0.00%" not in jira_txt
    assert "Câu hỏi (i)" in report_txt and "Câu hỏi (ii)" in report_txt
    assert "Init_Win_bytes_backward" in report_txt
    assert "CHECKPOINT T20" in jira_txt

    raw_b = get_dir_size_bytes(PROJECT_ROOT / "data/raw")
    proc_b = get_dir_size_bytes(PROJECT_ROOT / "data/processed")
    total_gb = (raw_b + proc_b) / (1024**3)
    free_d = get_free_gb(PROJECT_ROOT)
    assert total_gb <= MAX_TOTAL_DATA_GB, f"Data budget exceeded: {total_gb:.3f} GiB"
    assert free_d >= MIN_FREE_DISK_STOP_GB, f"Free D: below stop threshold: {free_d:.3f} GiB"
    assert free_d >= MIN_FREE_DISK_GB
