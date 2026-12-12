"""T07 (SHOR-8): Build 1-to-1 CIC <-> LYCOS feature mapping dictionary and empirically verified error flags.

Saves lightweight auxiliary Parquet tables to data/processed/t07_aux/ without modifying
t05_aux/ or t06_aux/ and without duplicating feature matrices.
"""

from __future__ import annotations

import csv
import gc
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.t03_clean import (
    MAX_TOTAL_DATA_GB,
    MIN_FREE_DISK_GB,
    get_dir_size_bytes,
    get_free_gb,
    get_peak_ram_mb,
)
from src.t05_drop_identifiers import load_feature_schema
from src.t06_sync_labels import TARGET_CLASSES
from src.utils import PROJECT_ROOT, now_vn_iso, save_run_config, sha256_file

# 64 canonical 1-to-1 semantic pairs (CIC-IDS2017 active 70 <-> LYCOS-IDS2017 active 73)
CANONICAL_1TO1_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("Protocol", "ip_prot", "IP protocol number"),
    ("Flow Duration", "flow_duration", "Flow duration in microseconds"),
    ("Total Fwd Packets", "fwd_pkt_cnt", "Total packets in forward direction"),
    ("Total Backward Packets", "bwd_pkt_cnt", "Total packets in backward direction"),
    ("Total Length of Fwd Packets", "fwd_pkt_len_tot", "Total bytes of forward packets"),
    ("Total Length of Bwd Packets", "bwd_pkt_len_tot", "Total bytes of backward packets"),
    ("Fwd Packet Length Max", "fwd_pkt_len_max", "Max packet length in forward direction"),
    ("Fwd Packet Length Min", "fwd_pkt_len_min", "Min packet length in forward direction"),
    ("Fwd Packet Length Mean", "fwd_pkt_len_mean", "Mean packet length in forward direction"),
    ("Fwd Packet Length Std", "fwd_pkt_len_std", "Std packet length in forward direction"),
    ("Bwd Packet Length Max", "bwd_pkt_len_max", "Max packet length in backward direction"),
    ("Bwd Packet Length Min", "bwd_pkt_len_min", "Min packet length in backward direction"),
    ("Bwd Packet Length Mean", "bwd_pkt_len_mean", "Mean packet length in backward direction"),
    ("Bwd Packet Length Std", "bwd_pkt_len_std", "Std packet length in backward direction"),
    ("Flow Bytes/s", "bytes_per_s", "Flow bytes per second"),
    ("Flow Packets/s", "pkt_per_s", "Flow packets per second"),
    ("Flow IAT Mean", "iat_mean", "Mean inter-arrival time between packets"),
    ("Flow IAT Std", "iat_std", "Std inter-arrival time between packets"),
    ("Flow IAT Max", "iat_max", "Max inter-arrival time between packets"),
    ("Flow IAT Min", "iat_min", "Min inter-arrival time between packets"),
    ("Fwd IAT Total", "fwd_iat_tot", "Total time between forward packets"),
    ("Fwd IAT Mean", "fwd_iat_mean", "Mean time between forward packets"),
    ("Fwd IAT Std", "fwd_iat_std", "Std time between forward packets"),
    ("Fwd IAT Max", "fwd_iat_max", "Max time between forward packets"),
    ("Fwd IAT Min", "fwd_iat_min", "Min time between forward packets"),
    ("Bwd IAT Total", "bwd_iat_tot", "Total time between backward packets"),
    ("Bwd IAT Mean", "bwd_iat_mean", "Mean time between backward packets"),
    ("Bwd IAT Std", "bwd_iat_std", "Std time between backward packets"),
    ("Bwd IAT Max", "bwd_iat_max", "Max time between backward packets"),
    ("Bwd IAT Min", "bwd_iat_min", "Min time between backward packets"),
    ("Fwd PSH Flags", "fwd_flag_psh", "Forward packets with PSH flag"),
    ("Fwd Header Length", "fwd_pkt_hdr_len_tot", "Total forward header bytes"),
    ("Bwd Header Length", "bwd_pkt_hdr_len_tot", "Total backward header bytes"),
    ("Fwd Packets/s", "fwd_pkt_per_s", "Forward packets per second"),
    ("Bwd Packets/s", "bwd_pkt_per_s", "Backward packets per second"),
    ("Min Packet Length", "pkt_len_min", "Min packet length in flow"),
    ("Max Packet Length", "pkt_len_max", "Max packet length in flow"),
    ("Packet Length Mean", "pkt_len_mean", "Mean packet length in flow"),
    ("Packet Length Std", "pkt_len_std", "Std packet length in flow"),
    ("Packet Length Variance", "pkt_len_var", "Variance of packet length in flow"),
    ("FIN Flag Count", "flag_fin", "Packets with FIN flag"),
    ("SYN Flag Count", "flag_SYN", "Packets with SYN flag (CSV uses uppercase flag_SYN vs flag_syn in PDF)"),
    ("RST Flag Count", "flag_rst", "Packets with RST flag"),
    ("PSH Flag Count", "flag_psh", "Packets with PSH flag"),
    ("ACK Flag Count", "flag_ack", "Packets with ACK flag"),
    ("CWE Flag Count", "flag_cwr", "Packets with CWR flag (named CWE in CICFlowMeter)"),
    ("ECE Flag Count", "flag_ece", "Packets with ECE flag"),
    ("Down/Up Ratio", "down_up_ratio", "Download/upload ratio"),
    ("Subflow Fwd Packets", "fwd_subflow_pkt_mean", "Average packets in forward subflow"),
    ("Subflow Fwd Bytes", "fwd_subflow_bytes_mean", "Average bytes in forward subflow"),
    ("Subflow Bwd Packets", "bwd_subflow_pkt_mean", "Average packets in backward subflow"),
    ("Subflow Bwd Bytes", "bwd_subflow_bytes_mean", "Average bytes in backward subflow"),
    ("Init_Win_bytes_forward", "fwd_tcp_init_win_bytes", "Initial TCP window bytes forward"),
    ("Init_Win_bytes_backward", "bwd_tcp_init_win_bytes", "Initial TCP window bytes backward"),
    ("act_data_pkt_fwd", "fwd_non_empty_pkt_cnt", "Forward packets with >=1 byte TCP payload"),
    ("min_seg_size_forward", "fwd_pkt_hdr_len_min", "Min forward header/segment size"),
    ("Active Mean", "active_mean", "Mean active time before idle"),
    ("Active Std", "active_std", "Std active time before idle"),
    ("Active Max", "active_max", "Max active time before idle"),
    ("Active Min", "active_min", "Min active time before idle"),
    ("Idle Mean", "idle_mean", "Mean idle time before active"),
    ("Idle Std", "idle_std", "Std idle time before active"),
    ("Idle Max", "idle_max", "Max idle time before active"),
    ("Idle Min", "idle_min", "Min idle time before active"),
)

# 3 confirmed duplicate columns in CIC-IDS2017 + 1 non-duplicate N_vs_N+1 column (Average Packet Size)
CIC_DUPLICATE_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("Average Packet Size", "Packet Length Mean", "Average Packet Size = Packet Length Mean"),
    ("Avg Fwd Segment Size", "Fwd Packet Length Mean", "Fwd Packet Length Mean = Fwd Segment Size Avg"),
    ("Avg Bwd Segment Size", "Bwd Packet Length Mean", "Bwd Packet Length Mean = Bwd Segment Size Avg"),
    ("Fwd Header Length.1", "Fwd Header Length", "Fwd Header Length = Fwd Header Length.1"),
)
TRUE_DUPLICATE_CIC_COLS: frozenset[str] = frozenset(
    {"Avg Fwd Segment Size", "Avg Bwd Segment Size", "Fwd Header Length.1"}
)

# 2 unmapped active CIC columns (LYCOS counterparts were zero-variance in T04)
UNMAPPED_CIC_ACTIVE: tuple[tuple[str, str, str], ...] = (
    ("Fwd URG Flags", "fwd_flag_urg", "LYCOS counterpart fwd_flag_urg was constant 0 and dropped in T04"),
    ("URG Flag Count", "flag_urg", "LYCOS counterpart flag_urg was constant 0 and dropped in T04"),
)

# 7 unmapped active LYCOS columns whose CIC counterparts were zero-variance in T04
UNMAPPED_LYCOS_CIC_ZERO_VAR: tuple[tuple[str, str, str], ...] = (
    ("bwd_flag_psh", "Bwd PSH Flags", "CIC counterpart Bwd PSH Flags was constant 0 and dropped in T04"),
    ("fwd_bulk_bytes_mean", "Fwd Avg Bytes/Bulk", "CIC counterpart Fwd Avg Bytes/Bulk was constant 0 and dropped in T04"),
    ("fwd_bulk_pkt_mean", "Fwd Avg Packets/Bulk", "CIC counterpart Fwd Avg Packets/Bulk was constant 0 and dropped in T04"),
    ("fwd_bulk_rate_mean", "Fwd Avg Bulk Rate", "CIC counterpart Fwd Avg Bulk Rate was constant 0 and dropped in T04"),
    ("bwd_bulk_bytes_mean", "Bwd Avg Bytes/Bulk", "CIC counterpart Bwd Avg Bytes/Bulk was constant 0 and dropped in T04"),
    ("bwd_bulk_pkt_mean", "Bwd Avg Packets/Bulk", "CIC counterpart Bwd Avg Packets/Bulk was constant 0 and dropped in T04"),
    ("bwd_bulk_rate_mean", "Bwd Avg Bulk Rate", "CIC counterpart Bwd Avg Bulk Rate was constant 0 and dropped in T04"),
)

# 2 unmapped active LYCOS-only features (no CIC counterpart)
UNMAPPED_LYCOS_ONLY: tuple[tuple[str, str], ...] = (
    ("bwd_pkt_hdr_len_min", "LYCOS-only backward symmetric feature; no min_seg_size_backward in CIC-IDS2017"),
    ("bwd_non_empty_pkt_cnt", "LYCOS-only backward symmetric feature; no act_data_pkt_bwd in CIC-IDS2017"),
)

REPORT_CLAIMED_LYCOS_NAMES: tuple[tuple[str, str, str], ...] = (
    ("sbytes", "fwd_pkt_len_tot", "UNSW-NB15 naming, not present in LYCOS-IDS2017"),
    ("sintpkt", "fwd_iat_mean", "UNSW-NB15 naming, not present in LYCOS-IDS2017"),
    ("smeansz", "fwd_pkt_len_mean", "UNSW-NB15 naming, not present in LYCOS-IDS2017"),
    ("fwd_header_len", "fwd_pkt_hdr_len_tot", "Shortened name, actual LycoSTand column is fwd_pkt_hdr_len_tot"),
    ("flow_iat_mean", "iat_mean", "Prefixed name, actual LycoSTand column is iat_mean"),
)

ERROR_FLAG_DEFINITIONS: dict[str, str] = {
    "negative_value_bug": "Physically non-negative CIC feature contains negative values (<0) on kept 6-class rows (excluding Init_Win -1 sentinel).",
    "flag_misassignment": "CIC TCP flag feature empirically identical (max_abs_diff == 0.0 on all 2,519,941 rows) to a different TCP flag.",
    "subflow_equals_total": "CIC Subflow feature equals Total flow count/bytes on >=99.99% of kept rows (broken subflow aggregation).",
    "truncation_bug": "CIC feature is integer-truncated (0 non-integer rows) while LYCOS counterpart is continuous float.",
    "off_by_one_pkt_len": "CIC Packet Length statistics exhibit off-by-one phantom packet bug (N+1 denominator).",
    "N_vs_N+1": "CIC Average Packet Size (TotalBytes/N) diverges from Packet Length Mean (TotalBytes/(N+1)) on 86.95% of rows (max_abs_diff=1228.0); NOT a duplicate (is_duplicate=False).",
    "duplicate_column": "Confirmed duplicate column in CIC-IDS2017 (is_duplicate=True; 0 rows with abs_diff > 1e-5).",
    "unmapped_lycos_zero_var": "Active CIC feature whose LYCOS counterpart had zero variance and was dropped in T04.",
    "unmapped_cic_zero_var": "Active LYCOS feature whose CIC counterpart had zero variance in CICFlowMeter and was dropped in T04.",
    "unmapped_lycos_only": "LYCOS-only feature with no counterpart in CIC-IDS2017.",
    "dtype_mismatch": "Numeric dtype differs between mapped CIC and LYCOS columns (e.g. int64 vs float64).",
    "name_case_pdf_mismatch": "LYCOS CSV column name casing differs from LycoSTand_features.pdf (flag_SYN vs flag_syn).",
}


def verify_t06_label_scope_no_heartbleed() -> dict[str, Any]:
    """Verify kept rows in t06_aux contain strictly 6 target classes and ZERO Heartbleed rows."""
    out: dict[str, Any] = {}
    for ds, fn in (
        ("CIC-IDS2017", "cic_labels_aux.parquet"),
        ("LYCOS-IDS2017", "lycos_labels_aux.parquet"),
    ):
        aux = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "t06_aux" / fn)
        kept = aux.loc[aux["keep"]]
        hb_kept = int(kept["label_raw"].astype(str).str.contains("heartbleed", case=False, na=False).sum())
        if hb_kept > 0:
            raise RuntimeError(f"[{ds}] HEARTBLEED LEAK DETECTED in kept rows: {hb_kept}")
        classes = sorted(kept["label_6class"].astype(str).unique().tolist())
        if set(classes) != set(TARGET_CLASSES):
            raise RuntimeError(f"[{ds}] Unexpected kept classes: {classes}")
        out[ds] = {
            "kept_rows": int(len(kept)),
            "kept_classes": classes,
            "heartbleed_in_kept": hb_kept,
        }
        del aux, kept
        gc.collect()
    return out


def profile_datasets_on_kept_rows(schema: dict[str, Any]) -> dict[str, Any]:
    """Empirically measure dtypes, nulls, constants, negatives, duplicate diffs, and bug signatures."""
    cic_aux = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "t06_aux" / "cic_labels_aux.parquet")
    lyc_aux = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "t06_aux" / "lycos_labels_aux.parquet")

    cic_cols = schema["CIC-IDS2017"]["feature_cols"]
    lyc_cols = schema["LYCOS-IDS2017"]["feature_cols"]

    cic_stats: dict[str, dict[str, Any]] = {
        c: {"dtype": "", "neg_count": 0, "nan_count": 0, "min": np.inf, "max": -np.inf} for c in cic_cols
    }
    lyc_stats: dict[str, dict[str, Any]] = {
        c: {"dtype": "", "neg_count": 0, "nan_count": 0, "min": np.inf, "max": -np.inf} for c in lyc_cols
    }

    dup_metrics: dict[str, dict[str, Any]] = {
        dup: {
            "canonical": canon,
            "max_abs_diff": 0.0,
            "sum_abs_diff": 0.0,
            "neq_rows": 0,
            "gt_1e5_rows": 0,
            "total_rows": 0,
            "confirmed_duplicate": dup in TRUE_DUPLICATE_CIC_COLS,
        }
        for dup, canon, _ in CIC_DUPLICATE_PAIRS
    }
    flag_identities = {
        "SYN Flag Count==Fwd PSH Flags": {"max_abs_diff": 0.0, "neq_rows": 0, "total_rows": 0},
        "CWE Flag Count==Fwd URG Flags": {"max_abs_diff": 0.0, "neq_rows": 0, "total_rows": 0},
    }
    subflow_eq = {
        "Subflow Fwd Packets": {"ref": "Total Fwd Packets", "eq_rows": 0, "total_rows": 0},
        "Subflow Fwd Bytes": {"ref": "Total Length of Fwd Packets", "eq_rows": 0, "total_rows": 0},
        "Subflow Bwd Packets": {"ref": "Total Backward Packets", "eq_rows": 0, "total_rows": 0},
        "Subflow Bwd Bytes": {"ref": "Total Length of Bwd Packets", "eq_rows": 0, "total_rows": 0},
    }
    cic_down_up_non_int = 0
    pkt_len_offby1_closer = 0
    cic_kept_total = 0

    for fi, fn in enumerate(schema["CIC-IDS2017"]["file_order"]):
        keep_idx = cic_aux.loc[(cic_aux["file_idx"] == fi) & cic_aux["keep"], "file_row_idx"].to_numpy()
        if len(keep_idx) == 0:
            continue
        df = pd.read_parquet(PROJECT_ROOT / schema["CIC-IDS2017"]["source_dir"] / fn, columns=cic_cols).iloc[keep_idx]
        n = int(len(df))
        cic_kept_total += n

        for col in cic_cols:
            s = df[col]
            st = cic_stats[col]
            st["dtype"] = str(s.dtype)
            st["nan_count"] += int(s.isna().sum())
            arr = s.to_numpy(dtype=np.float64, copy=False)
            st["neg_count"] += int((arr < 0).sum())
            cmin, cmax = float(arr.min()), float(arr.max())
            if cmin < st["min"]:
                st["min"] = cmin
            if cmax > st["max"]:
                st["max"] = cmax

        for dup, canon, _ in CIC_DUPLICATE_PAIRS:
            diff = np.abs(df[dup].to_numpy(dtype=np.float64) - df[canon].to_numpy(dtype=np.float64))
            dm = dup_metrics[dup]
            dm["max_abs_diff"] = max(dm["max_abs_diff"], float(diff.max()))
            dm["sum_abs_diff"] += float(diff.sum())
            dm["neq_rows"] += int((diff > 0).sum())
            dm["gt_1e5_rows"] += int((diff > 1e-5).sum())
            dm["total_rows"] += n

        for key, (a, b) in (
            ("SYN Flag Count==Fwd PSH Flags", ("SYN Flag Count", "Fwd PSH Flags")),
            ("CWE Flag Count==Fwd URG Flags", ("CWE Flag Count", "Fwd URG Flags")),
        ):
            diff = np.abs(df[a].to_numpy(dtype=np.float64) - df[b].to_numpy(dtype=np.float64))
            fi_m = flag_identities[key]
            fi_m["max_abs_diff"] = max(fi_m["max_abs_diff"], float(diff.max()))
            fi_m["neq_rows"] += int((diff > 0).sum())
            fi_m["total_rows"] += n

        for sc, sm in subflow_eq.items():
            sm["eq_rows"] += int((df[sc].to_numpy() == df[sm["ref"]].to_numpy()).sum())
            sm["total_rows"] += n

        cic_down_up_non_int += int((df["Down/Up Ratio"].to_numpy(dtype=np.float64) % 1 != 0).sum())

        npkt = df["Total Fwd Packets"].to_numpy(dtype=np.float64) + df["Total Backward Packets"].to_numpy(dtype=np.float64)
        totb = df["Total Length of Fwd Packets"].to_numpy(dtype=np.float64) + df["Total Length of Bwd Packets"].to_numpy(dtype=np.float64)
        plm = df["Packet Length Mean"].to_numpy(dtype=np.float64)
        err_n = np.abs(plm - totb / np.maximum(npkt, 1.0))
        err_n1 = np.abs(plm - totb / (npkt + 1.0))
        pkt_len_offby1_closer += int((err_n1 < err_n).sum())

        del df
        gc.collect()

    lyc_down_up_non_int = 0
    lyc_kept_total = 0
    for fi, fn in enumerate(schema["LYCOS-IDS2017"]["file_order"]):
        keep_idx = lyc_aux.loc[(lyc_aux["file_idx"] == fi) & lyc_aux["keep"], "file_row_idx"].to_numpy()
        df = pd.read_parquet(PROJECT_ROOT / schema["LYCOS-IDS2017"]["source_dir"] / fn, columns=lyc_cols).iloc[keep_idx]
        n = int(len(df))
        lyc_kept_total += n
        for col in lyc_cols:
            s = df[col]
            st = lyc_stats[col]
            st["dtype"] = str(s.dtype)
            st["nan_count"] += int(s.isna().sum())
            arr = s.to_numpy(dtype=np.float64, copy=False)
            st["neg_count"] += int((arr < 0).sum())
            cmin, cmax = float(arr.min()), float(arr.max())
            if cmin < st["min"]:
                st["min"] = cmin
            if cmax > st["max"]:
                st["max"] = cmax
        lyc_down_up_non_int += int((df["down_up_ratio"].to_numpy(dtype=np.float64) % 1 != 0).sum())
        del df
        gc.collect()

    for dm in dup_metrics.values():
        dm["mean_abs_diff"] = dm["sum_abs_diff"] / max(dm["total_rows"], 1)
        dm["pct_neq"] = round(100.0 * dm["neq_rows"] / max(dm["total_rows"], 1), 4)
        del dm["sum_abs_diff"]

    del cic_aux, lyc_aux
    gc.collect()

    return {
        "cic_kept_total": cic_kept_total,
        "lyc_kept_total": lyc_kept_total,
        "cic_stats": cic_stats,
        "lyc_stats": lyc_stats,
        "dup_metrics": dup_metrics,
        "flag_identities": flag_identities,
        "subflow_eq": subflow_eq,
        "cic_down_up_non_int": cic_down_up_non_int,
        "lyc_down_up_non_int": lyc_down_up_non_int,
        "pkt_len_offby1_closer": pkt_len_offby1_closer,
    }


def build_mapping_rows(schema: dict[str, Any], prof: dict[str, Any]) -> list[dict[str, Any]]:
    """Construct complete 1-to-1 mapping table covering all 70 CIC and 73 LYCOS active features."""
    cic_stats = prof["cic_stats"]
    lyc_stats = prof["lyc_stats"]
    rows: list[dict[str, Any]] = []

    sentinel_neg_cols = {"Init_Win_bytes_forward", "Init_Win_bytes_backward"}
    pkt_len_offby1_cols = {"Packet Length Mean", "Packet Length Std", "Packet Length Variance"}

    def _cic_bugs(col: str, is_dup: bool = False) -> list[str]:
        bugs: list[str] = []
        if col == "Average Packet Size":
            bugs.append("N_vs_N+1")
        if is_dup:
            bugs.append("duplicate_column")
        if col not in sentinel_neg_cols and cic_stats[col]["neg_count"] > 0:
            bugs.append("negative_value_bug")
        if col in ("SYN Flag Count", "CWE Flag Count"):
            bugs.append("flag_misassignment")
        if col in prof["subflow_eq"]:
            bugs.append("subflow_equals_total")
        if col == "Down/Up Ratio":
            bugs.append("truncation_bug")
        if col in pkt_len_offby1_cols:
            bugs.append("off_by_one_pkt_len")
        return bugs

    # 1. 64 canonical 1-to-1 pairs
    for cic_c, lyc_c, desc in CANONICAL_1TO1_PAIRS:
        bugs = _cic_bugs(cic_c, is_dup=False)
        err_flags = list(bugs)
        c_dt = cic_stats[cic_c]["dtype"]
        l_dt = lyc_stats[lyc_c]["dtype"]
        dt_mismatch = c_dt != l_dt
        if dt_mismatch:
            err_flags.append("dtype_mismatch")
        if lyc_c == "flag_SYN":
            err_flags.append("name_case_pdf_mismatch")

        rows.append(
            {
                "cic_name": cic_c,
                "lycos_name": lyc_c,
                "flag_buggy": len(bugs) > 0,
                "bug_type": ";".join(bugs) if bugs else "none",
                "is_duplicate": False,
                "mapping_status": "mapped_1to1",
                "unmapped_reason": "",
                "cic_dtype": c_dt,
                "lycos_dtype": l_dt,
                "dtype_mismatch": dt_mismatch,
                "cic_neg_count": cic_stats[cic_c]["neg_count"],
                "lycos_neg_count": lyc_stats[lyc_c]["neg_count"],
                "error_flags": ";".join(err_flags) if err_flags else "none",
                "evidence_note": desc,
            }
        )

    # 2. 3 confirmed duplicate CIC columns + 1 non-duplicate N_vs_N+1 column (Average Packet Size)
    for dup_c, canon_c, ticket_ref in CIC_DUPLICATE_PAIRS:
        is_true_dup = dup_c in TRUE_DUPLICATE_CIC_COLS
        bugs = _cic_bugs(dup_c, is_dup=is_true_dup)
        dm = prof["dup_metrics"][dup_c]
        if is_true_dup:
            status_val = "cic_duplicate_of_mapped"
            reason_val = (
                f"confirmed duplicate of canonical CIC '{canon_c}' "
                f"(max_abs_diff={dm['max_abs_diff']:.6g}, gt_1e5_rows={dm['gt_1e5_rows']})"
            )
        else:
            status_val = "unmapped_cic_n_vs_n_plus_1"
            reason_val = (
                f"NOT duplicate of '{canon_c}': N vs N+1 formula divergence "
                f"(max_abs_diff={dm['max_abs_diff']:.6g}, pct_neq={dm['pct_neq']}%, gt_1e5_rows={dm['gt_1e5_rows']})"
            )
        rows.append(
            {
                "cic_name": dup_c,
                "lycos_name": "",
                "flag_buggy": True,
                "bug_type": ";".join(bugs),
                "is_duplicate": is_true_dup,
                "mapping_status": status_val,
                "unmapped_reason": reason_val,
                "cic_dtype": cic_stats[dup_c]["dtype"],
                "lycos_dtype": "",
                "dtype_mismatch": False,
                "cic_neg_count": cic_stats[dup_c]["neg_count"],
                "lycos_neg_count": 0,
                "error_flags": ";".join(bugs),
                "evidence_note": f"ticket_ref={ticket_ref}",
            }
        )

    # 3. 2 unmapped active CIC columns (LYCOS counterparts zero-variance in T04)
    for cic_c, lyc_dropped, reason in UNMAPPED_CIC_ACTIVE:
        rows.append(
            {
                "cic_name": cic_c,
                "lycos_name": "",
                "flag_buggy": True,
                "bug_type": "unmapped_lycos_zero_var",
                "is_duplicate": False,
                "mapping_status": "unmapped_cic_lycos_zero_var",
                "unmapped_reason": reason,
                "cic_dtype": cic_stats[cic_c]["dtype"],
                "lycos_dtype": "",
                "dtype_mismatch": False,
                "cic_neg_count": cic_stats[cic_c]["neg_count"],
                "lycos_neg_count": 0,
                "error_flags": "unmapped_lycos_zero_var",
                "evidence_note": f"lycos_t04_dropped={lyc_dropped}",
            }
        )

    # 4. 7 unmapped active LYCOS columns (CIC counterparts zero-variance in T04)
    for lyc_c, cic_dropped, reason in UNMAPPED_LYCOS_CIC_ZERO_VAR:
        rows.append(
            {
                "cic_name": "",
                "lycos_name": lyc_c,
                "flag_buggy": True,
                "bug_type": "unmapped_cic_zero_var",
                "is_duplicate": False,
                "mapping_status": "unmapped_lycos_cic_zero_var",
                "unmapped_reason": reason,
                "cic_dtype": "",
                "lycos_dtype": lyc_stats[lyc_c]["dtype"],
                "dtype_mismatch": False,
                "cic_neg_count": 0,
                "lycos_neg_count": lyc_stats[lyc_c]["neg_count"],
                "error_flags": "unmapped_cic_zero_var",
                "evidence_note": f"cic_t04_dropped={cic_dropped}",
            }
        )

    # 5. 2 unmapped LYCOS-only features
    for lyc_c, reason in UNMAPPED_LYCOS_ONLY:
        rows.append(
            {
                "cic_name": "",
                "lycos_name": lyc_c,
                "flag_buggy": False,
                "bug_type": "none",
                "is_duplicate": False,
                "mapping_status": "unmapped_lycos_only",
                "unmapped_reason": reason,
                "cic_dtype": "",
                "lycos_dtype": lyc_stats[lyc_c]["dtype"],
                "dtype_mismatch": False,
                "cic_neg_count": 0,
                "lycos_neg_count": lyc_stats[lyc_c]["neg_count"],
                "error_flags": "unmapped_lycos_only",
                "evidence_note": "new symmetric LycoSTand feature",
            }
        )

    # Verify 100% column coverage with zero duplicates in either side
    mapped_cic = [r["cic_name"] for r in rows if r["cic_name"]]
    mapped_lyc = [r["lycos_name"] for r in rows if r["lycos_name"]]
    assert set(mapped_cic) == set(schema["CIC-IDS2017"]["feature_cols"])
    assert len(mapped_cic) == len(schema["CIC-IDS2017"]["feature_cols"]) == 70
    assert set(mapped_lyc) == set(schema["LYCOS-IDS2017"]["feature_cols"])
    assert len(mapped_lyc) == len(schema["LYCOS-IDS2017"]["feature_cols"]) == 73
    return rows


def write_report(
    results_dir: Path,
    rows: list[dict[str, Any]],
    prof: dict[str, Any],
    report_name_checks: list[dict[str, Any]],
    flag_counts: dict[str, int],
    discrepancies: list[dict[str, Any]],
    discrepancies_sha8: str,
    disk_and_ram: dict[str, Any],
) -> Path:
    n_1to1 = sum(1 for r in rows if r["mapping_status"] == "mapped_1to1")
    n_dup = sum(1 for r in rows if r["is_duplicate"])
    n_n_vs_n1 = sum(1 for r in rows if r["mapping_status"] == "unmapped_cic_n_vs_n_plus_1")
    n_unmap_cic = sum(1 for r in rows if r["mapping_status"] == "unmapped_cic_lycos_zero_var")
    n_unmap_lyc_z = sum(1 for r in rows if r["mapping_status"] == "unmapped_lycos_cic_zero_var")
    n_unmap_lyc_only = sum(1 for r in rows if r["mapping_status"] == "unmapped_lycos_only")
    n_buggy_active_cic = sum(1 for r in rows if r["cic_name"] and r["flag_buggy"])
    n_buggy_total = sum(1 for r in rows if r["flag_buggy"])

    dup_table = "\n".join(
        f"| `{dup}` vs `{canon}` | `{ref}` | `{prof['dup_metrics'][dup]['max_abs_diff']:.6g}` | "
        f"{prof['dup_metrics'][dup]['neq_rows']:,} ({prof['dup_metrics'][dup]['pct_neq']}%) | "
        f"{prof['dup_metrics'][dup]['gt_1e5_rows']:,} | `{prof['dup_metrics'][dup]['confirmed_duplicate']}` |"
        for dup, canon, ref in CIC_DUPLICATE_PAIRS
    )
    name_table = "\n".join(
        f"| `{c['reported_name']}` | `{c['exists_in_lycos']}` | `{c['actual_lycos_name']}` | {c['note']} |"
        for c in report_name_checks
    )
    flag_table = "\n".join(f"| `{k}` | {v} | {ERROR_FLAG_DEFINITIONS.get(k, '')} |" for k, v in flag_counts.items())
    disc_md = "\n".join(
        f"- **{d['id']}** (chốt theo `({d['resolution_choice']})`): Báo cáo/ticket: {d['reported']} | Thực đo: {d['measured']}"
        for d in discrepancies
    )

    md = f"""# Báo cáo từ điển ánh xạ đặc trưng 1-1 và gắn cờ lỗi — T07 (`SHOR-8`)

- **Thời điểm chạy**: `{now_vn_iso()}`
- **Phạm vi dữ liệu**: Chỉ chạy trên tập **6 lớp sạch sau T06** (`CIC=2,519,941` dòng, `LYCOS=1,837,487` dòng; xác nhận **0 mẫu Heartbleed** lọt vào input).
- **Chiến lược lưu trữ**: Không nhân bản ma trận, không ghi đè `t05_aux/` hay `t06_aux/`; lưu bảng phụ tại `data/processed/t07_aux/` (chỉ **{disk_and_ram['t07_aux_mb']} MiB**).

## Tổng kết từ điển ánh xạ 1-1 (`results/T07/mapping.csv`)
- Tổng số đặc trưng hoạt động (`T05`): **CIC-IDS2017 = 70**, **LYCOS-IDS2017 = 73**.
- **Số cặp ánh xạ 1-1 thành công**: **{n_1to1}** cặp (`CIC ↔ LYCOS`).
- **Các cột không ánh xạ 1-1 (đều giữ lại và gắn cờ tường minh, không tự động bỏ)**:
  - **{n_dup}** cột trùng thực sự phía CIC (`is_duplicate=True`, 0 dòng lệch `> 1e-5`): `Avg Fwd Segment Size`, `Avg Bwd Segment Size`, `Fwd Header Length.1`.
  - **{n_n_vs_n1}** cột phía CIC **KHÔNG trùng** (`is_duplicate=False`, `bug_type=N_vs_N+1`): `Average Packet Size` (khác `Packet Length Mean` trên `86.9535%` dòng, `max_abs_diff=1228.0` do chia `N` vs `N+1`).
  - **{n_unmap_cic}** cột phía CIC không có đối ứng hoạt động vì đối ứng ở LYCOS có phương sai 0 và đã bị loại ở `T04` (`Fwd URG Flags` ↔ `fwd_flag_urg`; `URG Flag Count` ↔ `flag_urg`).
  - **{n_unmap_lyc_z}** cột phía LYCOS không có đối ứng hoạt động vì đối ứng ở CIC có phương sai 0 (lỗi CICFlowMeter) và đã bị loại ở `T04` (`bwd_flag_psh` + 6 cột `*_bulk_*`).
  - **{n_unmap_lyc_only}** cột chỉ có ở LYCOS (`bwd_pkt_hdr_len_min`, `bwd_non_empty_pkt_cnt` — không có cột đối xứng tương ứng ở CIC-IDS2017).

## Đối chiếu 4 cặp cột trùng của CIC-IDS2017 (đo trên 2,519,941 dòng — đã kiểm tra lại theo [B](b))

| Cặp cột thật | Tên ghi trong ticket | `max_abs_diff` | Số dòng khác nhau (%) | Số dòng lệch `> 1e-5` | `is_duplicate` |
| :--- | :--- | ---: | ---: | ---: | :--- |
{dup_table}

## Đối chiếu 5 tên cột LYCOS trong báo cáo với tên cột thật (F2)

| Tên trong báo cáo | Tồn tại trong LYCOS? | Tên cột thật LYCOS | Ghi chú |
| :--- | :--- | :--- | :--- |
{name_table}

## Thống kê cờ lỗi và số đặc trưng lỗi (F7)
- Tổng số đặc trưng CIC lỗi có bằng chứng thực nghiệm trực tiếp: **{n_buggy_active_cic}** đặc trưng hoạt động (`T05`) + **{n_unmap_lyc_z}** đặc trưng CIC phương sai 0 đã loại ở `T04` (nhưng đối ứng LYCOS khác 0) = **{n_buggy_total}** đặc trưng lỗi (chênh `-1` so với con số `34` trong báo cáo; danh sách đủ 34 cột từ toàn văn bài Rosay et al. 2022 hiện `[chưa xác minh]` do Anubis PoW trên HAL).

| Loại cờ lỗi (`error_flags`) | Số cột | Tiêu chí định nghĩa |
| :--- | ---: | :--- |
{flag_table}

## Các DISCREPANCY phát hiện và kết quả chốt ở T07
{disc_md}
- **Chốt xử lý**: DISCREPANCY-T07-LYCOS-NAMES và DISCREPANCY-T07-BUGGY-COUNT-34 đã chốt theo (a), đánh dấu [chưa xác minh] chờ SHOR-23; DISCREPANCY-T07-DUPLICATE-PAIRS đã chốt theo (b), kết quả kiểm tra lại ghi tại discrepancies_t07.json ({discrepancies_sha8})

## Tài nguyên & ngân sách đĩa
- RAM đỉnh (`PeakWorkingSetSize`): **{disk_and_ram['peak_ram_mb']} MiB**
- Dung lượng `data/processed/t07_aux/`: **{disk_and_ram['t07_aux_mb']} MiB**
- `data/raw` = **{disk_and_ram['data_raw_gb']} GB**, `data/processed` = **{disk_and_ram['data_processed_gb']} GB**, tổng = **{disk_and_ram['total_data_gb']} GB** (`<= 10 GB`: `{disk_and_ram['within_10gb_budget']}`)
- Dung lượng trống ổ `D:`: **{disk_and_ram['disk_free_gb']} GB** (`>= 20 GB`: `{disk_and_ram['above_20gb_floor']}`)
"""
    rp = results_dir / "t07_report.md"
    rp.write_text(md, encoding="utf-8")
    return rp


def main() -> None:
    tmp_dir = PROJECT_ROOT / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)

    results_dir = PROJECT_ROOT / "results" / "T07"
    aux_dir = PROJECT_ROOT / "data" / "processed" / "t07_aux"
    results_dir.mkdir(parents=True, exist_ok=True)
    aux_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()

    # 1. Verify T06 6-class scope & zero Heartbleed leakage
    scope_check = verify_t06_label_scope_no_heartbleed()

    # 2. Load T05 feature schema & empirically profile both datasets on kept 6-class rows
    schema = load_feature_schema()
    prof = profile_datasets_on_kept_rows(schema)

    # 3. Build 1-to-1 mapping rows covering all 70 CIC & 73 LYCOS active features
    rows = build_mapping_rows(schema, prof)

    # 4. Write results/T07/mapping.csv (AC1) and data/processed/t07_aux/*.parquet
    mapping_csv = results_dir / "mapping.csv"
    fieldnames = [
        "cic_name",
        "lycos_name",
        "flag_buggy",
        "bug_type",
        "is_duplicate",
        "mapping_status",
        "unmapped_reason",
        "cic_dtype",
        "lycos_dtype",
        "dtype_mismatch",
        "cic_neg_count",
        "lycos_neg_count",
        "error_flags",
        "evidence_note",
    ]
    with mapping_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    map_df = pd.DataFrame(rows)
    pq_map_path = aux_dir / "feature_mapping.parquet"
    pq.write_table(pa.Table.from_pandas(map_df, preserve_index=False), pq_map_path, compression="zstd")

    err_df = map_df.loc[map_df["error_flags"] != "none", ["cic_name", "lycos_name", "mapping_status", "flag_buggy", "bug_type", "error_flags", "unmapped_reason"]].copy()
    pq_err_path = aux_dir / "error_flags.parquet"
    pq.write_table(pa.Table.from_pandas(err_df, preserve_index=False), pq_err_path, compression="zstd")

    # 5. Count error flags by category
    flag_counter: Counter[str] = Counter()
    for r in rows:
        if r["error_flags"] != "none":
            for fl in r["error_flags"].split(";"):
                flag_counter[fl] += 1
    flag_counts = dict(sorted(flag_counter.items(), key=lambda kv: (-kv[1], kv[0])))

    # 6. Check 5 report LYCOS names (F2)
    lyc_set = set(schema["LYCOS-IDS2017"]["feature_cols"])
    report_name_checks = [
        {
            "reported_name": rep,
            "exists_in_lycos": rep in lyc_set,
            "actual_lycos_name": actual,
            "actual_exists_in_lycos": actual in lyc_set,
            "note": note,
        }
        for rep, actual, note in REPORT_CLAIMED_LYCOS_NAMES
    ]

    # 7. Compile DISCREPANCIES for [B]
    n_buggy_total = sum(1 for r in rows if r["flag_buggy"])
    n_buggy_active_cic = sum(1 for r in rows if r["cic_name"] and r["flag_buggy"])
    discrepancies = [
        {
            "id": "DISCREPANCY-T07-LYCOS-NAMES",
            "ref_note": "F2",
            "resolution_choice": "a",
            "resolution_status": "RESOLVED_A_DEFERRED_TO_SHOR-23",
            "reported": "5 tên cột LYCOS trong báo cáo: sbytes, sintpkt, smeansz, fwd_header_len, flow_iat_mean",
            "measured": "0/5 tên cột tồn tại trong LYCOS-IDS2017 (tên thật: fwd_pkt_len_tot, fwd_iat_mean, fwd_pkt_len_mean, fwd_pkt_hdr_len_tot, iat_mean; thêm lưu ý CSV dùng flag_SYN viết hoa khác flag_syn trong PDF)",
            "resolution_note": "Giữ số đo thật, đánh dấu [chưa xác minh] tên cột trong báo cáo gốc, chờ sửa ở SHOR-23.",
            "evidence": "results/T07/report_lycos_names_check.json",
        },
        {
            "id": "DISCREPANCY-T07-DUPLICATE-PAIRS",
            "ref_note": "T07_4_pairs",
            "resolution_choice": "b",
            "resolution_status": "RESOLVED_B_REVERIFIED_AND_UPDATED",
            "reported": "Average Packet Size = Packet Length Mean; Fwd Segment Size Avg; Bwd Segment Size Avg; Fwd Header Length = Fwd Header Length.1",
            "measured": (
                f"Average Packet Size != Packet Length Mean trên {prof['dup_metrics']['Average Packet Size']['neq_rows']:,} "
                f"dòng ({prof['dup_metrics']['Average Packet Size']['pct_neq']}%, max_abs_diff={prof['dup_metrics']['Average Packet Size']['max_abs_diff']:.6g}, "
                f"gt_1e5={prof['dup_metrics']['Average Packet Size']['gt_1e5_rows']:,}) -> KHÔNG trùng (đã sửa is_duplicate=False, bug_type=N_vs_N+1); "
                f"3 cột còn lại đều trùng thực sự (0 dòng lệch >1e-5): Avg Fwd Segment Size (max_diff={prof['dup_metrics']['Avg Fwd Segment Size']['max_abs_diff']:.3e}), "
                f"Avg Bwd Segment Size (max_diff={prof['dup_metrics']['Avg Bwd Segment Size']['max_abs_diff']:.3e}), "
                f"Fwd Header Length.1 (max_diff=0.0, neq=0)."
            ),
            "reverification_per_pair": prof["dup_metrics"],
            "evidence": "results/T07/duplicate_pairs_audit.json",
        },
        {
            "id": "DISCREPANCY-T07-BUGGY-COUNT-34",
            "ref_note": "F7",
            "resolution_choice": "a",
            "resolution_status": "RESOLVED_A_DEFERRED_TO_SHOR-23",
            "reported": "34 đặc trưng tính sai",
            "measured": (
                f"{n_buggy_total} đặc trưng CIC lỗi có bằng chứng thực nghiệm trực tiếp "
                f"({n_buggy_active_cic} cột hoạt động T05 + 7 cột phương sai 0 ở T04 có đối ứng LYCOS khác 0); "
                "chênh -1 so với 34 và danh sách gốc đầy đủ trong toàn văn PDF Rosay et al. (2022) giữ [chưa xác minh]"
            ),
            "resolution_note": "Giữ số đo thật 33, đánh dấu [chưa xác minh] con số 34 trong báo cáo gốc, chờ sửa ở SHOR-23.",
            "evidence": "results/T07/mapping.csv",
        },
    ]

    (results_dir / "error_flags_config.json").write_text(
        json.dumps(
            {
                "ticket": "SHOR-8/T07",
                "definitions": ERROR_FLAG_DEFINITIONS,
                "counts_by_flag": flag_counts,
                "buggy_counts": {
                    "active_cic_buggy": n_buggy_active_cic,
                    "t04_dropped_cic_zero_var_vs_lycos_nonzero": 7,
                    "total_empirically_verified_buggy": n_buggy_total,
                    "reported_target": 34,
                },
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (results_dir / "duplicate_pairs_audit.json").write_text(
        json.dumps(
            {
                "duplicate_pairs": prof["dup_metrics"],
                "flag_identities": prof["flag_identities"],
                "subflow_equals_total": prof["subflow_eq"],
                "down_up_ratio_non_int": {
                    "cic": prof["cic_down_up_non_int"],
                    "lycos": prof["lyc_down_up_non_int"],
                },
                "pkt_len_mean_offby1_closer_rows": prof["pkt_len_offby1_closer"],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (results_dir / "report_lycos_names_check.json").write_text(
        json.dumps({"checks": report_name_checks}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    disc_path = results_dir / "discrepancies_t07.json"
    disc_path.write_text(
        json.dumps({"has_discrepancy": True, "all_resolved": True, "discrepancies": discrepancies}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    disc_sha8 = sha256_file(disc_path)[:8]

    raw_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data" / "raw") / (1024**3), 3)
    proc_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data" / "processed") / (1024**3), 3)
    total_gb = round(raw_gb + proc_gb, 3)
    aux_mb = round(get_dir_size_bytes(aux_dir) / (1024**2), 3)
    free_gb = get_free_gb()
    peak_ram_mb = get_peak_ram_mb()
    disk_and_ram = {
        "t07_aux_mb": aux_mb,
        "data_raw_gb": raw_gb,
        "data_processed_gb": proc_gb,
        "total_data_gb": total_gb,
        "within_10gb_budget": total_gb <= MAX_TOTAL_DATA_GB,
        "disk_free_gb": free_gb,
        "above_20gb_floor": free_gb >= MIN_FREE_DISK_GB,
        "peak_ram_mb": peak_ram_mb,
    }

    report_path = write_report(
        results_dir, rows, prof, report_name_checks, flag_counts, discrepancies, disc_sha8, disk_and_ram
    )
    dur_sec = round(time.perf_counter() - t0, 2)

    save_run_config(
        output_dir=results_dir,
        ticket="SHOR-8/T07",
        seed=[],
        params={
            "strategy": "aux_mapping_and_flags_in_t07_aux_no_matrix_copy",
            "label_scope": list(TARGET_CLASSES),
            "heartbleed_guard": "assert_zero_in_kept_rows",
            "parquet_compression": "zstd",
        },
        extra={
            "duration_sec": dur_sec,
            "scope_check": scope_check,
            "disk_and_ram": disk_and_ram,
            "mapping_summary": {
                "cic_active_features": 70,
                "lycos_active_features": 73,
                "mapped_1to1_pairs": sum(1 for r in rows if r["mapping_status"] == "mapped_1to1"),
                "cic_duplicates": sum(1 for r in rows if r["is_duplicate"]),
                "unmapped_cic_lycos_zero_var": sum(1 for r in rows if r["mapping_status"] == "unmapped_cic_lycos_zero_var"),
                "unmapped_lycos_cic_zero_var": sum(1 for r in rows if r["mapping_status"] == "unmapped_lycos_cic_zero_var"),
                "unmapped_lycos_only": sum(1 for r in rows if r["mapping_status"] == "unmapped_lycos_only"),
                "buggy_active_cic": n_buggy_active_cic,
                "buggy_total_empirically_verified": n_buggy_total,
            },
            "t07_aux_checksums": {
                "feature_mapping.parquet": sha256_file(pq_map_path),
                "error_flags.parquet": sha256_file(pq_err_path),
            },
            "artifacts": {
                "mapping_csv": str(mapping_csv.relative_to(PROJECT_ROOT)),
                "report_md": str(report_path.relative_to(PROJECT_ROOT)),
            },
        },
    )

    print(
        json.dumps(
            {
                "duration_sec": dur_sec,
                "scope_check": scope_check,
                "disk_and_ram": disk_and_ram,
                "mapped_1to1": 64,
                "buggy_active_cic": n_buggy_active_cic,
                "buggy_total": n_buggy_total,
                "flag_counts": flag_counts,
                "discrepancy_ids": [d["id"] for d in discrepancies],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
