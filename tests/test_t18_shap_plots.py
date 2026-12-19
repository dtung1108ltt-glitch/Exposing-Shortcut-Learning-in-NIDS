"""Automated verification tests for T18 (SHOR-19): SHAP plots, duplicate-merged Top-10, and discrepancies."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd

from src.t03_clean import MAX_TOTAL_DATA_GB, MIN_FREE_DISK_GB, get_dir_size_bytes, get_free_gb
from src.t06_sync_labels import TARGET_CLASSES
from src.t17_treeshap import SEEDS, aggregate_shap_abs_mean
from src.t18_shap_plots import (
    ADDITIVITY_MERGE_TOL,
    PLOT_DPI,
    REPORTED_CIC_SINGLE_FEATURES,
    REPORTED_CIC_SUBFLOW_FEATURES,
    load_t07_duplicate_and_metadata,
    merge_duplicate_shap_tensor,
)
from src.utils import PROJECT_ROOT

T18_RES = PROJECT_ROOT / "results/T18"
T18_PLOTS = T18_RES / "plots"
T17_DATA = PROJECT_ROOT / "data/processed/t17_shap"
EXPECTED_MODELS = {"XGBoost", "LightGBM", "CatBoost"}
EXPECTED_DATASETS = {"CIC-IDS2017", "LYCOS-IDS2017"}


def _read_png_dimensions_and_dpi(path: Path) -> tuple[int, int, float, float]:
    """Parse PNG IHDR dimensions and pHYs DPI without external dependencies."""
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
            if unit == 1:  # pixels per meter
                dpi_x = ppu_x * 0.0254
                dpi_y = ppu_y * 0.0254
        elif ctype == b"IEND":
            break
    return width, height, dpi_x, dpi_y


def test_t18_artifacts_and_run_config_exist() -> None:
    expected_files = [
        "t18_merged_importance_all_seeds.csv",
        "t18_merged_importance_summary.csv",
        "t18_merged_per_class_seed42.csv",
        "t18_top10_tables.csv",
        "t18_duplicate_merge_audit.json",
        "t18_report_discrepancies.json",
        "t18_report.md",
        "jira_done_comment.md",
        "run_config.json",
    ]
    for name in expected_files:
        p = T18_RES / name
        assert p.exists() and p.is_file() and p.stat().st_size > 0, f"Missing T18 artifact: {name}"

    cfg = json.loads((T18_RES / "run_config.json").read_text(encoding="utf-8"))
    cfg_txt = json.dumps(cfg)
    assert "C:\\Users" not in cfg_txt
    assert "D:\\" not in str(cfg.get("python_executable", ""))
    assert cfg["params"]["plot_dpi"] == PLOT_DPI
    assert cfg["params"]["merged_cic_features"] == 67
    assert cfg["params"]["lycos_features"] == 73
    assert cfg["params"]["lycos_is_buggy_all_false"] is True


def test_t18_ac1_plots_300dpi_print_resolution() -> None:
    expected_plots = [
        "bar_xgb_cic.png",
        "bar_lgb_cic.png",
        "bar_cb_cic.png",
        "bar_xgb_lycos.png",
        "bar_lgb_lycos.png",
        "bar_cb_lycos.png",
        "beeswarm_xgb_cic.png",
        "beeswarm_lgb_cic.png",
        "beeswarm_cb_cic.png",
        "beeswarm_xgb_lycos.png",
        "beeswarm_lgb_lycos.png",
        "beeswarm_cb_lycos.png",
        "summary_bar_2x3.png",
        "summary_beeswarm_2x3.png",
    ]
    for fname in expected_plots:
        p = T18_PLOTS / fname
        assert p.exists() and p.stat().st_size > 50_000, f"Missing or tiny plot: {fname}"
        w, h, dpi_x, dpi_y = _read_png_dimensions_and_dpi(p)
        assert dpi_x >= 299.0 and dpi_y >= 299.0, f"{fname} DPI too low: {dpi_x:.1f}x{dpi_y:.1f}"
        if fname.startswith("summary_"):
            assert w >= 4500 and h >= 2500, f"{fname} summary dimensions too small: {w}x{h}"
        else:
            assert w >= 2500 and h >= 1800, f"{fname} individual dimensions too small: {w}x{h}"


def test_t18_ac2_duplicate_merge_and_top10_flags() -> None:
    summary_df = pd.read_csv(T18_RES / "t18_merged_importance_summary.csv", keep_default_na=False)
    all_seed_df = pd.read_csv(T18_RES / "t18_merged_importance_all_seeds.csv", keep_default_na=False)
    pc_df = pd.read_csv(T18_RES / "t18_merged_per_class_seed42.csv", keep_default_na=False)
    top10_df = pd.read_csv(T18_RES / "t18_top10_tables.csv", keep_default_na=False)
    merge_audit = json.loads((T18_RES / "t18_duplicate_merge_audit.json").read_text(encoding="utf-8"))

    # Exact row counts: 3 models x (67 CIC + 73 LYCOS) = 420 summary, x5 seeds = 2,100 all_seeds
    assert len(summary_df) == 3 * (67 + 73)
    assert len(all_seed_df) == 3 * len(SEEDS) * (67 + 73)
    assert len(pc_df) == 3 * (67 + 73)
    assert len(top10_df) == 60

    # Exact additivity preservation across all 15 CIC models
    assert merge_audit["additivity_preservation_pass"] is True
    assert float(merge_audit["max_additivity_preservation_err"]) < ADDITIVITY_MERGE_TOL
    assert len(merge_audit["per_model_additivity_err"]) == 15

    # Exact feature sets and flag separation (CIC 23/67 buggy, 3/67 merged; LYCOS 0/73 buggy, 0/73 merged)
    dropped_dups = {"Fwd Header Length.1", "Avg Fwd Segment Size", "Avg Bwd Segment Size"}
    merged_canons = {"Fwd Header Length", "Fwd Packet Length Mean", "Bwd Packet Length Mean"}
    for m in EXPECTED_MODELS:
        cic_m = summary_df[(summary_df["dataset"] == "CIC-IDS2017") & (summary_df["model"] == m)]
        lyc_m = summary_df[(summary_df["dataset"] == "LYCOS-IDS2017") & (summary_df["model"] == m)]
        assert len(cic_m) == 67
        assert len(lyc_m) == 73
        assert dropped_dups.isdisjoint(set(cic_m["feature_name"]))
        assert "Average Packet Size" in set(cic_m["feature_name"])
        assert "Packet Length Mean" in set(cic_m["feature_name"])
        assert int(cic_m["flag_buggy"].astype(bool).sum()) == 23
        assert set(cic_m.loc[cic_m["had_merged_duplicate"].astype(bool), "feature_name"]) == merged_canons
        assert int(lyc_m["flag_buggy"].astype(bool).sum()) == 0
        assert int(lyc_m["had_merged_duplicate"].astype(bool).sum()) == 0
        # Stacked class sum must equal exact 5-seed mean global importance
        pc_cols = [f"mean5s_class_{cid}_{cname}" for cid, cname in enumerate(TARGET_CLASSES)]
        assert np.allclose(cic_m[pc_cols].to_numpy(dtype=float).mean(axis=1), cic_m["mean_5seed"].to_numpy(dtype=float), atol=1e-9)
        assert np.allclose(lyc_m[pc_cols].to_numpy(dtype=float).mean(axis=1), lyc_m["mean_5seed"].to_numpy(dtype=float), atol=1e-9)

    # Top-10 completeness & ordering per (dataset, model)
    for ds in EXPECTED_DATASETS:
        for m in EXPECTED_MODELS:
            sub = top10_df[(top10_df["dataset"] == ds) & (top10_df["model"] == m)]
            assert len(sub) == 10
            assert list(sub["rank_mean_5seed"].astype(int)) == list(range(1, 11))
            vals = sub["mean_5seed"].to_numpy(dtype=float)
            assert np.all(np.diff(vals) <= 1e-12)
            if ds == "LYCOS-IDS2017":
                assert int(sub["flag_buggy"].astype(bool).sum()) == 0

    # Independent verification of exact signed merge on CatBoost CIC seed 42 (where duplicates split SHAP!)
    schema = json.loads((PROJECT_ROOT / "results/T05/feature_schema.json").read_text(encoding="utf-8"))
    merge_pairs, _, _, _, _ = load_t07_duplicate_and_metadata()
    raw_cb = np.load(T17_DATA / "shap_cb_cic_seed42.npy")
    raw_cols = list(schema["CIC-IDS2017"]["feature_cols"])
    _, _, raw_glob = aggregate_shap_abs_mean(raw_cb)
    merged_cb, merged_cols, _, merge_err = merge_duplicate_shap_tensor(raw_cb, raw_cols, merge_pairs)
    assert merge_err < ADDITIVITY_MERGE_TOL
    _, merged_pc, merged_glob = aggregate_shap_abs_mean(merged_cb)

    cb_sum = (
        summary_df[(summary_df["dataset"] == "CIC-IDS2017") & (summary_df["model"] == "CatBoost")]
        .sort_values("feature_idx")
    )
    assert cb_sum["feature_name"].tolist() == merged_cols
    assert np.allclose(cb_sum["seed42_mean_abs_shap"].to_numpy(dtype=float), merged_glob, atol=1e-7)

    # Triangle inequality check: |S_canon + S_dup| <= |S_canon| + |S_dup|
    raw_idx = {c: i for i, c in enumerate(raw_cols)}
    mer_idx = {c: i for i, c in enumerate(merged_cols)}
    for dup_c, can_c in merge_pairs.items():
        assert merged_glob[mer_idx[can_c]] <= raw_glob[raw_idx[can_c]] + raw_glob[raw_idx[dup_c]] + 1e-12

    cb_pc = (
        pc_df[(pc_df["dataset"] == "CIC-IDS2017") & (pc_df["model"] == "CatBoost")]
        .sort_values("feature_idx")
    )
    assert np.allclose(cb_pc["mean_abs_shap_macro"].to_numpy(dtype=float), merged_glob, atol=1e-7)
    for cid, cname in enumerate(TARGET_CLASSES):
        assert np.allclose(cb_pc[f"class_{cid}_{cname}"].to_numpy(dtype=float), merged_pc[:, cid], atol=1e-7)


def test_t18_ac3_report_discrepancies_and_disk_budget() -> None:
    disc = json.loads((T18_RES / "t18_report_discrepancies.json").read_text(encoding="utf-8"))
    report_txt = (T18_RES / "t18_report.md").read_text(encoding="utf-8")
    jira_txt = (T18_RES / "jira_done_comment.md").read_text(encoding="utf-8")

    # All CIC reported targets & LYCOS F2 5 names audited
    for fname in REPORTED_CIC_SINGLE_FEATURES + REPORTED_CIC_SUBFLOW_FEATURES:
        assert fname in disc["cic_reported_targets_audit"]
    f2_reported = {item["reported_name"] for item in disc["lycos_f2_audit"]}
    assert f2_reported == {"sbytes", "sintpkt", "smeansz", "fwd_header_len", "flow_iat_mean"}

    assert disc["n_discrepancies"] >= 4
    for d in disc["discrepancies"]:
        assert d["status"] == "RECORDED_DEFERRED_TO_SHOR-23"
        assert d["id"] in report_txt
        assert d["id"] in jira_txt

    assert "-0.00%" not in report_txt

    # Disk budget compliance (no duplicated .npy created in T18)
    raw_b = get_dir_size_bytes(PROJECT_ROOT / "data/raw")
    proc_b = get_dir_size_bytes(PROJECT_ROOT / "data/processed")
    total_gb = (raw_b + proc_b) / (1024**3)
    free_d = get_free_gb(PROJECT_ROOT)
    assert total_gb <= MAX_TOTAL_DATA_GB, f"Data budget exceeded: {total_gb:.3f} GiB"
    assert free_d >= MIN_FREE_DISK_GB, f"Free D: below threshold: {free_d:.3f} GiB"
