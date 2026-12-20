"""Automated verification tests for T19 (SHOR-20): Shortcut SHAP share (incl. Part A) & cross-dataset rank shift."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd

from src.t03_clean import MAX_TOTAL_DATA_GB, MIN_FREE_DISK_GB, get_dir_size_bytes, get_free_gb
from src.t06_sync_labels import TARGET_CLASSES
from src.t17_treeshap import SEEDS
from src.t18_shap_plots import PLOT_DPI
from src.t19_shortcut_share import (
    INIT_WIN_CIC,
    INIT_WIN_LYCOS,
    MODEL_ORDER,
    load_feature_sets_and_pairs,
)
from src.utils import PROJECT_ROOT

T17_RES = PROJECT_ROOT / "results/T17"
T18_RES = PROJECT_ROOT / "results/T18"
T19_RES = PROJECT_ROOT / "results/T19"
T19_PLOTS = T19_RES / "plots"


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


def test_t19_artifacts_and_run_config_formulas() -> None:
    expected_files = [
        "t19_shortcut_share_summary.csv",
        "t19_diff_cic_minus_lycos_uncertainty.csv",
        "t19_shortcut_share_per_seed.csv",
        "t19_shortcut_share_by_bug_type.csv",
        "t19_shortcut_share_per_class.csv",
        "t19_rank_shift_64pairs.csv",
        "t19_rank_shift_summary_across_models.csv",
        "t19_sensitivity_and_audit.json",
        "t19_report.md",
        "jira_part_a_supplement_comment.md",
        "run_config.json",
    ]
    for name in expected_files:
        p = T19_RES / name
        assert p.exists() and p.is_file() and p.stat().st_size > 0, f"Missing T19 artifact: {name}"

    cfg = json.loads((T19_RES / "run_config.json").read_text(encoding="utf-8"))
    cfg_txt = json.dumps(cfg)
    assert "C:\\Users" not in cfg_txt
    assert "D:\\" not in str(cfg.get("python_executable", ""))
    assert cfg["params"]["primary_share_definition"] == "primary_matched_64"
    assert cfg["params"]["plot_dpi"] == PLOT_DPI
    assert cfg["params"]["cic_merged_features"] == 67
    assert cfg["params"]["lycos_features"] == 73
    assert cfg["params"]["lycos_is_buggy_all_false"] is True
    assert len(cfg["params"]["cic_active_buggy_features"]) == 23
    assert len(cfg["params"]["lycos_clean_counterpart_features"]) == 27
    formulas = cfg["params"]["formulas"]
    for req_key in [
        "primary_matched_64",
        "sensitivity_full_space_cic",
        "sensitivity_full_space_lycos",
        "sensitivity_initwin_buggy_matched64",
        "sensitivity_initwin_buggy_full",
        "sensitivity_raw70_unmerged",
        "rank_shift_definition",
        "sample_bootstrap_ci",
        "across_seed_diff_uncertainty",
    ]:
        assert req_key in formulas and len(str(formulas[req_key])) > 10

    report_txt = (T19_RES / "t19_report.md").read_text(encoding="utf-8")
    part_a_txt = (T19_RES / "jira_part_a_supplement_comment.md").read_text(encoding="utf-8")
    assert "-0.00%" not in report_txt
    assert "-0.00%" not in part_a_txt
    # Part A.5 & A.6 compliance checks
    assert "tỷ trọng đường tắt giảm khi sang LYCOS" not in report_txt
    assert "DISCREPANCY-T19-INIT-WIN-T07-LABEL" in report_txt
    assert "DISCREPANCY-T19-RQ2-UNREPRODUCED" in report_txt
    assert "RQ2 báo cáo gốc (SYN Flag Count, Init_Win_bytes_backward nằm Top SHAP CIC) chưa được tái lập; chuyển T22 viết lại" in report_txt
    assert "không đáng tin" in report_txt.lower()

    # Part A.1: verify T07 mapping.csv was NOT modified (Init_Win still flag_buggy=False)
    t07_map = pd.read_csv(PROJECT_ROOT / "results/T07/mapping.csv", keep_default_na=False)
    for col in INIT_WIN_CIC:
        r = t07_map[t07_map["cic_name"] == col].iloc[0]
        assert str(r["flag_buggy"]).lower() == "false"


def test_t19_ac1_independent_shortcut_share_verification() -> None:
    meta = load_feature_sets_and_pairs()
    t18_all = pd.read_csv(T18_RES / "t18_merged_importance_all_seeds.csv", keep_default_na=False)
    t17_raw = pd.read_csv(T17_RES / "t17_global_importance_all_seeds.csv", keep_default_na=False)
    sum_df = pd.read_csv(T19_RES / "t19_shortcut_share_summary.csv", keep_default_na=False)
    diff_df = pd.read_csv(T19_RES / "t19_diff_cic_minus_lycos_uncertainty.csv", keep_default_na=False)
    seed_df = pd.read_csv(T19_RES / "t19_shortcut_share_per_seed.csv", keep_default_na=False)
    bt_df = pd.read_csv(T19_RES / "t19_shortcut_share_by_bug_type.csv", keep_default_na=False)
    pc_df = pd.read_csv(T19_RES / "t19_shortcut_share_per_class.csv", keep_default_na=False)
    audit = json.loads((T19_RES / "t19_sensitivity_and_audit.json").read_text(encoding="utf-8"))

    assert len(seed_df) == 30
    assert len(pc_df) == 36
    assert len(diff_df) == 7 * 3
    assert audit["primary_definition"] == "primary_matched_64"
    assert audit["init_win_t07_audit"]["t07_kept_unchanged"] is True
    assert audit["consistency_checks"]["all_checks_pass"] is True
    assert audit["consistency_checks"]["max_abs_diff_vs_t18_csv"] < 1e-6

    # Strict T16 Part A.5 compliance: lycos_is_buggy must always be False
    assert not bool(sum_df["lycos_is_buggy"].astype(bool).any())
    # Primary label strictly on primary_matched_64 only
    assert set(sum_df.loc[sum_df["is_primary"].astype(bool), "share_definition"]) == {"primary_matched_64"}

    # Independently recompute Primary Matched-64, Sensitivity Full-Space, Init_Win Buggy, Mapped-20/All, Raw-70
    for ds_name in ("CIC-IDS2017", "LYCOS-IDS2017"):
        is_cic = ds_name == "CIC-IDS2017"
        full_set = meta["b_cic_active_23"] if is_cic else meta["l_counterpart_all_27"]
        mapped20_set = meta["b_mapped_20_cic"] if is_cic else meta["b_mapped_20_lycos"]
        mapped64_set = meta["mapped_64_cic"] if is_cic else meta["mapped_64_lycos"]
        iw_set = set(INIT_WIN_CIC) if is_cic else set(INIT_WIN_LYCOS)

        for m in MODEL_ORDER:
            m64_vals, full_vals, iw_m64_vals, iw_full_vals, m20_vals, r70_vals = [], [], [], [], [], []
            for s in SEEDS:
                sub = t18_all[
                    (t18_all["dataset"] == ds_name)
                    & (t18_all["model"] == m)
                    & (t18_all["seed"].astype(int) == s)
                ]
                tot = float(sub["mean_abs_shap"].sum())
                tot64 = float(sub[sub["feature_name"].isin(mapped64_set)]["mean_abs_shap"].sum())
                m64_vals.append(100.0 * float(sub[sub["feature_name"].isin(mapped20_set)]["mean_abs_shap"].sum()) / tot64)
                full_vals.append(100.0 * float(sub[sub["feature_name"].isin(full_set)]["mean_abs_shap"].sum()) / tot)
                iw_m64_vals.append(100.0 * float(sub[sub["feature_name"].isin(mapped20_set | iw_set)]["mean_abs_shap"].sum()) / tot64)
                iw_full_vals.append(100.0 * float(sub[sub["feature_name"].isin(full_set | iw_set)]["mean_abs_shap"].sum()) / tot)
                m20_vals.append(100.0 * float(sub[sub["feature_name"].isin(mapped20_set)]["mean_abs_shap"].sum()) / tot)

                if is_cic:
                    rsub = t17_raw[
                        (t17_raw["dataset"] == ds_name)
                        & (t17_raw["model"] == m)
                        & (t17_raw["seed"].astype(int) == s)
                    ]
                    r70_vals.append(
                        100.0
                        * float(rsub[rsub["feature_name"].isin(meta["raw_cic_buggy_26"])]["mean_abs_shap"].sum())
                        / float(rsub["mean_abs_shap"].sum())
                    )

            for defn, vals in [
                ("primary_matched_64", m64_vals),
                ("sensitivity_full_space", full_vals),
                ("sensitivity_initwin_buggy_matched64", iw_m64_vals),
                ("sensitivity_initwin_buggy_full", iw_full_vals),
                ("sensitivity_mapped20_over_all", m20_vals),
            ]:
                row = sum_df[
                    (sum_df["share_definition"] == defn)
                    & (sum_df["dataset"] == ds_name)
                    & (sum_df["model"] == m)
                ].iloc[0]
                assert np.isclose(float(row["mean_5seed_pct"]), float(np.mean(vals)), atol=1e-7)
                assert np.isclose(float(row["std_5seed_pct"]), float(np.std(vals, ddof=1)), atol=1e-7)
                assert float(row["seed42_boot_ci_lo"]) <= float(row["seed42_pct"]) <= float(row["seed42_boot_ci_hi"])

            if is_cic:
                row_r = sum_df[
                    (sum_df["share_definition"] == "sensitivity_raw70_unmerged")
                    & (sum_df["dataset"] == ds_name)
                    & (sum_df["model"] == m)
                ].iloc[0]
                assert np.isclose(float(row_r["mean_5seed_pct"]), float(np.mean(r70_vals)), atol=1e-6)

            btsub = bt_df[(bt_df["dataset"] == ds_name) & (bt_df["model"] == m)]
            assert np.isclose(float(btsub["mean_5seed_share_pct"].sum()), 100.0, atol=1e-9)
            bug_sum = float(btsub[btsub["is_t07_buggy_group"].astype(bool)]["mean_5seed_share_pct"].sum())
            assert np.isclose(bug_sum, float(np.mean(full_vals)), atol=1e-7)

            pcsub = pc_df[(pc_df["dataset"] == ds_name) & (pc_df["model"] == m)]
            assert set(pcsub["class_name"]) == set(TARGET_CLASSES)
            assert ((pcsub["mean_5seed_pct"] >= 0.0) & (pcsub["mean_5seed_pct"] <= 100.0)).all()
            if m == "CatBoost":
                bot_row = pcsub[pcsub["class_name"] == "Bot"].iloc[0]
                assert bool(bot_row["class_shap_zero_all_seeds"]) is True

    # Part A.4: verify uncertainty table for LGB & CB across-seed diff std > 0 and XGB n_effective_seeds == 1
    for scen in ("primary_matched_64", "sensitivity_full_space", "sensitivity_initwin_buggy_matched64"):
        for m in MODEL_ORDER:
            r = diff_df[(diff_df["scenario"] == scen) & (diff_df["model"] == m)].iloc[0]
            assert float(r["seed42_boot_ci_lo_pp"]) <= float(r["seed42_diff_pp"]) <= float(r["seed42_boot_ci_hi_pp"])
            if m == "XGBoost":
                assert int(r["n_effective_seeds"]) == 1
                assert float(r["diff_5seed_paired_std_pp"]) == 0.0
            else:
                assert int(r["n_effective_seeds"]) == 5
                assert float(r["diff_5seed_paired_std_pp"]) > 0.0
                assert float(r["diff_5seed_indep_std_pp"]) > 0.0


def test_t19_ac2_rank_shifts_and_300dpi_plots() -> None:
    pairs_df = pd.read_csv(T19_RES / "t19_rank_shift_64pairs.csv", keep_default_na=False)
    sum64_df = pd.read_csv(T19_RES / "t19_rank_shift_summary_across_models.csv", keep_default_na=False)

    assert len(pairs_df) == 64 * 3
    assert len(sum64_df) == 64
    assert int(sum64_df["cic_flag_buggy"].astype(bool).sum()) == 20
    assert not bool(pairs_df["lycos_is_buggy"].astype(bool).any())

    assert np.array_equal(
        pairs_df["rank_full_shift_cic_to_lycos"].to_numpy(dtype=int),
        pairs_df["rank_full_cic"].to_numpy(dtype=int) - pairs_df["rank_full_lycos"].to_numpy(dtype=int),
    )
    assert np.array_equal(
        pairs_df["rank64_shift_cic_to_lycos"].to_numpy(dtype=int),
        pairs_df["rank64_cic"].to_numpy(dtype=int) - pairs_df["rank64_lycos"].to_numpy(dtype=int),
    )
    assert np.allclose(
        pairs_df["share64_shift_pp_lycos_minus_cic"].to_numpy(dtype=float),
        pairs_df["share64_lycos_pct"].to_numpy(dtype=float) - pairs_df["share64_cic_pct"].to_numpy(dtype=float),
        atol=1e-10,
    )
    for m in MODEL_ORDER:
        sub = pairs_df[pairs_df["model"] == m]
        assert len(sub) == 64
        assert np.isclose(float(sub["share64_cic_pct"].sum()), 100.0, atol=1e-9)
        assert np.isclose(float(sub["share64_lycos_pct"].sum()), 100.0, atol=1e-9)

    expected_plots = [
        "shortcut_share_comparison.png",
        "rank_shift_slope_3models.png",
        "rank_shift_buggy20_matrix.png",
        "rank_shift_top_movers.png",
        "shortcut_share_per_class_heatmap.png",
    ]
    for fname in expected_plots:
        p = T19_PLOTS / fname
        assert p.exists() and p.stat().st_size > 100_000, f"Missing or tiny plot: {fname}"
        w, h, dpi_x, dpi_y = _read_png_dimensions_and_dpi(p)
        assert dpi_x >= 299.0 and dpi_y >= 299.0, f"{fname} DPI too low: {dpi_x:.1f}x{dpi_y:.1f}"
        assert w >= 3500 and h >= 1500, f"{fname} dimensions too small: {w}x{h}"

    raw_b = get_dir_size_bytes(PROJECT_ROOT / "data/raw")
    proc_b = get_dir_size_bytes(PROJECT_ROOT / "data/processed")
    total_gb = (raw_b + proc_b) / (1024**3)
    free_d = get_free_gb(PROJECT_ROOT)
    assert total_gb <= MAX_TOTAL_DATA_GB, f"Data budget exceeded: {total_gb:.3f} GiB"
    assert free_d >= MIN_FREE_DISK_GB, f"Free D: below threshold: {free_d:.3f} GiB"
