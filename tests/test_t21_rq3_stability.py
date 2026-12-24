"""Automated verification tests for T21 (SHOR-22): Explanation stability (RQ3)."""

from __future__ import annotations

import itertools
import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.t03_clean import MAX_TOTAL_DATA_GB, MIN_FREE_DISK_GB, get_dir_size_bytes, get_free_gb
from src.t06_sync_labels import TARGET_CLASSES
from src.t17_treeshap import SEEDS
from src.t18_shap_plots import PLOT_DPI
from src.t19_shortcut_share import MODEL_ORDER
from src.t21_rq3_stability import (
    MODEL_PAIRS,
    PAIR_LABELS,
    REPORT_INVALID_JACCARD_VALUES,
    is_valid_jaccard_topk,
)
from src.utils import PROJECT_ROOT

T18_RES = PROJECT_ROOT / "results/T18"
T21_RES = PROJECT_ROOT / "results/T21"
T21_PLOTS = T21_RES / "plots"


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


def test_t21_artifacts_run_config_and_f4_proof() -> None:
    expected_files = [
        "t21_rq3_pairwise_summary.csv",
        "t21_rq3_pairwise_per_seed.csv",
        "t21_rq3_intra_model_seeds.csv",
        "t21_rq3_intra_model_summary.csv",
        "t21_rq3_sensitivity.csv",
        "t21_rq3_per_class.csv",
        "t21_rq3_audit_and_f4.json",
        "t21_report.md",
        "jira_done_comment.md",
        "run_config.json",
    ]
    for name in expected_files:
        p = T21_RES / name
        assert p.exists() and p.is_file() and p.stat().st_size > 0, f"Missing T21 artifact: {name}"

    cfg = json.loads((T21_RES / "run_config.json").read_text(encoding="utf-8"))
    cfg_txt = json.dumps(cfg)
    assert "C:\\Users" not in cfg_txt
    assert "D:\\" not in str(cfg.get("python_executable", ""))
    assert cfg["params"]["bootstrap_n"] == 1000
    assert cfg["params"]["jaccard_top_k_primary"] == 10
    assert cfg["params"]["plot_dpi"] == PLOT_DPI

    audit = json.loads((T21_RES / "t21_rq3_audit_and_f4.json").read_text(encoding="utf-8"))
    assert audit["consistency_checks"]["max_abs_diff_vs_t18_csv"] < 1e-12
    assert audit["consistency_checks"]["all_single_ranking_jaccard_top10_valid"] is True
    assert audit["consistency_checks"]["all_bootstrap_jaccard_top10_valid"] is True
    assert audit["consistency_checks"]["total_bootstrap_jaccard_checks"] == 6 * 1000
    assert audit["consistency_checks"]["top10_boundary_ties_detected"] == 0
    assert audit["f4_mathematical_proof"]["f4_status"] == "CLOSED_CONFIRMED_INVALID"

    # AC1: mathematically verify 0.50, 0.75, 0.85 are NOT valid k/(20-k) Top-10 Jaccard values
    for inv in REPORT_INVALID_JACCARD_VALUES:
        ok, _ = is_valid_jaccard_topk(inv, k=10)
        assert ok is False
        assert audit["f4_mathematical_proof"]["report_dagger_values_check"][f"{inv:.2f}"]["is_valid_top10_jaccard"] is False

    report_txt = (T21_RES / "t21_report.md").read_text(encoding="utf-8")
    assert "-0.0000" not in report_txt
    assert "DISCREPANCY-T21-F4-INVALID-JACCARD" in report_txt


def test_t21_ac1_ac2_ac3_independent_recomputation_and_valid_jaccard() -> None:
    t18_sum = pd.read_csv(T18_RES / "t18_merged_importance_summary.csv", keep_default_na=False)
    t18_all = pd.read_csv(T18_RES / "t18_merged_importance_all_seeds.csv", keep_default_na=False)

    sum_df = pd.read_csv(T21_RES / "t21_rq3_pairwise_summary.csv", keep_default_na=False)
    seed_df = pd.read_csv(T21_RES / "t21_rq3_pairwise_per_seed.csv", keep_default_na=False)
    intra_pairs = pd.read_csv(T21_RES / "t21_rq3_intra_model_seeds.csv", keep_default_na=False)
    intra_sum = pd.read_csv(T21_RES / "t21_rq3_intra_model_summary.csv", keep_default_na=False)
    sens_df = pd.read_csv(T21_RES / "t21_rq3_sensitivity.csv", keep_default_na=False)
    pc_df = pd.read_csv(T21_RES / "t21_rq3_per_class.csv", keep_default_na=False)

    # Row count checks
    assert len(sum_df) == 6 + 2 + 4  # 6 pairs + 2 dataset means + 4 LYCOS-CIC deltas
    assert len(seed_df) == 2 * 3 * 25
    assert len(intra_pairs) == 2 * 3 * 10
    assert len(intra_sum) == 2 * 3
    assert len(pc_df) == 2 * len(TARGET_CLASSES) * 3

    # AC2: strictly verify EVERY single-ranking Jaccard@Top-10 == k / (20 - k)
    for _, r in sum_df[sum_df["row_type"] == "pair"].iterrows():
        j = float(r["jaccard_top10"])
        k = int(r["overlap_k_top10"])
        u = int(r["union_size_top10"])
        assert u == 20 - k
        ok, m = is_valid_jaccard_topk(j, k=10)
        assert ok and m == k and np.isclose(j, k / (20 - k), atol=1e-12)
        assert -1.0 <= float(r["spearman_boot_ci_lo"]) <= float(r["spearman_boot_ci_hi"]) <= 1.0
        assert 0.0 <= float(r["jaccard_boot_ci_lo"]) <= float(r["jaccard_boot_ci_hi"]) <= 1.0

    for _, r in seed_df.iterrows():
        j = float(r["jaccard_top10"])
        k = int(r["overlap_k_top10"])
        ok, m = is_valid_jaccard_topk(j, k=10)
        assert ok and m == k and int(r["union_size_top10"]) == 20 - k

    for _, r in intra_pairs.iterrows():
        j = float(r["jaccard_top10"])
        k = int(r["overlap_k_top10"])
        ok, m = is_valid_jaccard_topk(j, k=10)
        assert ok and m == k and int(r["union_size_top10"]) == 20 - k

    for _, r in sens_df[sens_df["pair_label"] != "Mean (3 pairs)"].iterrows():
        ok5, _ = is_valid_jaccard_topk(float(r["jaccard_top5"]), k=5)
        ok10, _ = is_valid_jaccard_topk(float(r["jaccard_top10"]), k=10)
        ok15, _ = is_valid_jaccard_topk(float(r["jaccard_top15"]), k=15)
        assert ok5 and ok10 and ok15

    # Independent recomputation of all 6 primary pairs from T18 summary CSV
    for ds_name in ("CIC-IDS2017", "LYCOS-IDS2017"):
        for m_a, m_b in MODEL_PAIRS:
            sa = t18_sum[(t18_sum["dataset"] == ds_name) & (t18_sum["model"] == m_a)].sort_values("feature_name")
            sb = t18_sum[(t18_sum["dataset"] == ds_name) & (t18_sum["model"] == m_b)].sort_values("feature_name")
            assert list(sa["feature_name"]) == list(sb["feature_name"])
            rho_ref = float(spearmanr(sa["mean_5seed"].to_numpy(float), sb["mean_5seed"].to_numpy(float)).statistic)
            top_a = set(sa.sort_values(["mean_5seed", "feature_name"], ascending=[False, True]).head(10)["feature_name"])
            top_b = set(sb.sort_values(["mean_5seed", "feature_name"], ascending=[False, True]).head(10)["feature_name"])
            k_ref = len(top_a & top_b)
            j_ref = k_ref / (20 - k_ref)

            row = sum_df[
                (sum_df["row_type"] == "pair")
                & (sum_df["dataset"] == ds_name)
                & (sum_df["pair_label"] == PAIR_LABELS[(m_a, m_b)])
            ].iloc[0]
            assert np.isclose(float(row["spearman_rho"]), rho_ref, atol=1e-12)
            assert np.isclose(float(row["jaccard_top10"]), j_ref, atol=1e-12)
            assert int(row["overlap_k_top10"]) == k_ref

    # Independent verification of intra-model 10 seed pairs & XGBoost GPU determinism flag
    for ds_name in ("CIC-IDS2017", "LYCOS-IDS2017"):
        for m in MODEL_ORDER:
            r_in = intra_sum[(intra_sum["dataset"] == ds_name) & (intra_sum["model"] == m)].iloc[0]
            if m == "XGBoost":
                assert bool(r_in["is_gpu_deterministic"]) is True
                assert np.isclose(float(r_in["spearman_mean"]), 1.0, atol=1e-12)
                assert np.isclose(float(r_in["jaccard_mean"]), 1.0, atol=1e-12)
            else:
                assert bool(r_in["is_gpu_deterministic"]) is False
                rhos_ref = []
                for s1, s2 in itertools.combinations(SEEDS, 2):
                    v1 = t18_all[(t18_all["dataset"] == ds_name) & (t18_all["model"] == m) & (t18_all["seed"].astype(int) == s1)].sort_values("feature_name")
                    v2 = t18_all[(t18_all["dataset"] == ds_name) & (t18_all["model"] == m) & (t18_all["seed"].astype(int) == s2)].sort_values("feature_name")
                    rhos_ref.append(float(spearmanr(v1["mean_abs_shap"].to_numpy(float), v2["mean_abs_shap"].to_numpy(float)).statistic))
                assert np.isclose(float(r_in["spearman_mean"]), float(np.mean(rhos_ref)), atol=1e-12)

    # CatBoost Bot class all-zero SHAP properly flagged as undefined_constant_zero
    cb_bot = pc_df[(pc_df["class_name"] == "Bot") & ((pc_df["model_a"] == "CatBoost") | (pc_df["model_b"] == "CatBoost"))]
    assert len(cb_bot) == 4
    assert bool(cb_bot["undefined_constant_zero"].astype(bool).all())


def test_t21_plots_300dpi_and_disk_budget() -> None:
    expected_plots = [
        "rq3_stability_comparison_cic_vs_lycos.png",
        "rq3_inter_vs_intra_stability_matrix.png",
        "rq3_top10_overlap_and_rank_scatter.png",
        "rq3_bootstrap_distributions_and_sensitivity.png",
    ]
    for fname in expected_plots:
        p = T21_PLOTS / fname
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
