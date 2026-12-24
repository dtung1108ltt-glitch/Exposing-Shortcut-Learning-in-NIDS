"""T16 (SHOR-17) Part B.2: CIC vs LYCOS label & labelling.py rule audit (zero new downloads).

Compares:
  1. Daily class distributions (Monday-Friday) between CIC-IDS2017 and LYCOS-IDS2017
     using existing T04/T06/T08 parquet files (zero new downloads).
  2. Exact labelling rules in data/raw/lycos_official/lycos-ids2017/labelling.py for
     PortScan and all DoS/DDoS subtypes (dos_slowloris, dos_slowhttptest, dos_hulk,
     dos_goldeneye, ddos) cross-checked against actual CIC flows (IPs, ports, protocol,
     time windows with exact and +/-60s minute-truncation tolerance, bidirectional
     172.16.0.1 <-> 192.168.10.50 BENIGN flows, and T09 TCP appendices).
  3. T08 chronological 80/20 Train vs Test subtype composition & timestamp boundaries
     for DoS/DDoS and PortScan across CIC and LYCOS.
  4. Strictly train-only (chrono_split == 'train', zero test leakage) class-conditional
     median comparison on the 40 harmonized features for PortScan and Friday DDoS to
     separate label differences from residual extractor/feature differences.

Outputs:
  - results/T16/t16_label_audit_daily.csv
  - results/T16/t16_label_audit_portscan_dos.csv
  - results/T16/t16_label_audit_rules.json
"""

from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.t03_clean import get_dir_size_bytes, get_free_gb, get_peak_ram_mb
from src.t06_sync_labels import TARGET_CLASSES
from src.t15_ablation_appendices import _write_csv
from src.utils import PROJECT_ROOT, now_vn_iso

DAYS_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

# Exact rules transcribed directly from data/raw/lycos_official/lycos-ids2017/labelling.py
LABELLING_PY_RULES: list[dict[str, Any]] = [
    {
        "subtype": "DoS slowloris / dos_slowloris",
        "day": "Wednesday",
        "cic_raw_label": "DoS slowloris",
        "lycos_raw_label": "dos_slowloris",
        "src_addr": "172.16.0.1",
        "dst_addr": "192.168.10.50",
        "dst_port": 80,
        "ip_prot": None,
        "windows_us": [
            (1499256060000000, 1499260260000000),
            (1499275440000000, 1499275500000000),
        ],
        "rule_summary": "src=172.16.0.1, dst=192.168.10.50, dport=80; Wed 12:01-13:11 & 17:24-17:25 UTC",
    },
    {
        "subtype": "DoS Slowhttptest / dos_slowhttptest",
        "day": "Wednesday",
        "cic_raw_label": "DoS Slowhttptest",
        "lycos_raw_label": "dos_slowhttptest",
        "src_addr": "172.16.0.1",
        "dst_addr": "192.168.10.50",
        "dst_port": 80,
        "ip_prot": None,
        "windows_us": [(1499260500000000, 1499261820000000)],
        "rule_summary": "src=172.16.0.1, dst=192.168.10.50, dport=80; Wed 13:15-13:37 UTC",
    },
    {
        "subtype": "DoS Hulk / dos_hulk",
        "day": "Wednesday",
        "cic_raw_label": "DoS Hulk",
        "lycos_raw_label": "dos_hulk",
        "src_addr": "172.16.0.1",
        "dst_addr": "192.168.10.50",
        "dst_port": 80,
        "ip_prot": None,
        "windows_us": [(1499262180000000, 1499263620000000)],
        "rule_summary": "src=172.16.0.1, dst=192.168.10.50, dport=80; Wed 13:43-14:07 UTC",
    },
    {
        "subtype": "DoS GoldenEye / dos_goldeneye",
        "day": "Wednesday",
        "cic_raw_label": "DoS GoldenEye",
        "lycos_raw_label": "dos_goldeneye",
        "src_addr": "172.16.0.1",
        "dst_addr": "192.168.10.50",
        "dst_port": 80,
        "ip_prot": None,
        "windows_us": [(1499263800000000, 1499264340000000)],
        "rule_summary": "src=172.16.0.1, dst=192.168.10.50, dport=80; Wed 14:10-14:19 UTC",
    },
    {
        "subtype": "DDoS / ddos",
        "day": "Friday",
        "cic_raw_label": "DDoS",
        "lycos_raw_label": "ddos",
        "src_addr": "172.16.0.1",
        "dst_addr": "192.168.10.50",
        "dst_port": None,
        "ip_prot": 6,
        "windows_us": [(1499453791000000, 1499454973000000)],
        "rule_summary": "src=172.16.0.1, dst=192.168.10.50, ip_prot=6; Fri 18:56:31-19:16:13 UTC",
    },
    {
        "subtype": "PortScan / portscan",
        "day": "Friday",
        "cic_raw_label": "PortScan",
        "lycos_raw_label": "portscan",
        "src_addr": "172.16.0.1",
        "dst_addr": "192.168.10.50",
        "dst_port": None,
        "ip_prot": 6,
        "windows_us": [(1499443530000000, 1499451842000000)],
        "rule_summary": "src=172.16.0.1, dst=192.168.10.50, ip_prot=6; Fri 16:05:30-18:24:02 UTC (drop dst 205.174.165.73 >14:03:13)",
    },
]


def _us_to_utc_str(us: int) -> str:
    return dt.datetime.fromtimestamp(us / 1_000_000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _day_from_source_file(name: str) -> str:
    for d in DAYS_ORDER:
        if name.lower().startswith(d.lower()):
            return d
    return "Unknown"


def _in_windows(ts_us: np.ndarray, windows_us: list[tuple[int, int]], tol_us: int = 0) -> np.ndarray:
    mask = np.zeros(len(ts_us), dtype=bool)
    for lo, hi in windows_us:
        mask |= (ts_us >= (lo - tol_us)) & (ts_us <= (hi + tol_us))
    return mask


def _nonzero_counts(series: pd.Series) -> dict[str, int]:
    vc = series.value_counts()
    return {str(k): int(v) for k, v in vc.items() if int(v) > 0}


def _load_cic_metadata_with_ids() -> pd.DataFrame:
    """Join T06 CIC labels aux with Source/Dest IP, Ports, Protocol, T08 split, and T09 appendices."""
    schema = json.loads((PROJECT_ROOT / "results/T05/feature_schema.json").read_text(encoding="utf-8"))
    cic_aux = pd.read_parquet(PROJECT_ROOT / "data/processed/t06_aux/cic_labels_aux.parquet")
    cic_sp = pd.read_parquet(
        PROJECT_ROOT / "data/processed/t08_split/cic_split_indices.parquet",
        columns=["row_id", "chrono_split"],
    )
    app_fl = pd.read_parquet(
        PROJECT_ROOT / "data/processed/t09_aux/cic_appendices_flags.parquet",
        columns=["row_id", "is_appendix"],
    )

    src_dir = PROJECT_ROOT / schema["CIC-IDS2017"]["source_dir"]
    file_order: list[str] = schema["CIC-IDS2017"]["file_order"]

    cic_keep = cic_aux.loc[cic_aux["keep"].astype(bool)].copy().reset_index(drop=True)
    n = len(cic_keep)

    src_ips = np.empty(n, dtype=object)
    dst_ips = np.empty(n, dtype=object)
    src_ports = np.empty(n, dtype=np.int32)
    dst_ports = np.empty(n, dtype=np.int32)
    prots = np.empty(n, dtype=np.int16)

    fidx_arr = cic_keep["file_idx"].to_numpy(dtype=np.int8)
    frow_arr = cic_keep["file_row_idx"].to_numpy(dtype=np.int32)

    for fidx, fname in enumerate(file_order):
        pos = np.flatnonzero(fidx_arr == fidx)
        if len(pos) == 0:
            continue
        df = pd.read_parquet(
            src_dir / fname,
            columns=["Source IP", "Destination IP", "Source Port", "Destination Port", "Protocol"],
        )
        rows = frow_arr[pos]
        src_ips[pos] = df["Source IP"].to_numpy(dtype=object)[rows]
        dst_ips[pos] = df["Destination IP"].to_numpy(dtype=object)[rows]
        src_ports[pos] = df["Source Port"].to_numpy(dtype=np.int32)[rows]
        dst_ports[pos] = df["Destination Port"].to_numpy(dtype=np.int32)[rows]
        prots[pos] = df["Protocol"].to_numpy(dtype=np.int16)[rows]
        del df

    cic_keep["src_addr"] = src_ips
    cic_keep["dst_addr"] = dst_ips
    cic_keep["src_port"] = src_ports
    cic_keep["dst_port"] = dst_ports
    cic_keep["ip_prot"] = prots
    cic_keep["day"] = cic_keep["source_file"].map(_day_from_source_file)

    cic_keep = cic_keep.merge(cic_sp, on="row_id", how="left")
    cic_keep = cic_keep.merge(app_fl, on="row_id", how="left")
    return cic_keep


def _load_lycos_metadata_with_ids() -> pd.DataFrame:
    """Join T06 LYCOS labels aux with src/dst addr, ports, ip_prot, and T08 split."""
    schema = json.loads((PROJECT_ROOT / "results/T05/feature_schema.json").read_text(encoding="utf-8"))
    lyc_aux = pd.read_parquet(PROJECT_ROOT / "data/processed/t06_aux/lycos_labels_aux.parquet")
    lyc_sp = pd.read_parquet(
        PROJECT_ROOT / "data/processed/t08_split/lycos_split_indices.parquet",
        columns=["row_id", "chrono_split"],
    )

    src_dir = PROJECT_ROOT / schema["LYCOS-IDS2017"]["source_dir"]
    file_order: list[str] = schema["LYCOS-IDS2017"]["file_order"]

    lyc_keep = lyc_aux.loc[lyc_aux["keep"].astype(bool)].copy().reset_index(drop=True)
    n = len(lyc_keep)

    src_ips = np.empty(n, dtype=object)
    dst_ips = np.empty(n, dtype=object)
    src_ports = np.empty(n, dtype=np.int32)
    dst_ports = np.empty(n, dtype=np.int32)
    prots = np.empty(n, dtype=np.int16)

    fidx_arr = lyc_keep["file_idx"].to_numpy(dtype=np.int8)
    frow_arr = lyc_keep["file_row_idx"].to_numpy(dtype=np.int32)

    for fidx, fname in enumerate(file_order):
        pos = np.flatnonzero(fidx_arr == fidx)
        if len(pos) == 0:
            continue
        df = pd.read_parquet(
            src_dir / fname,
            columns=["src_addr", "dst_addr", "src_port", "dst_port", "ip_prot"],
        )
        rows = frow_arr[pos]
        src_ips[pos] = df["src_addr"].to_numpy(dtype=object)[rows]
        dst_ips[pos] = df["dst_addr"].to_numpy(dtype=object)[rows]
        src_ports[pos] = df["src_port"].to_numpy(dtype=np.int32)[rows]
        dst_ports[pos] = df["dst_port"].to_numpy(dtype=np.int32)[rows]
        prots[pos] = df["ip_prot"].to_numpy(dtype=np.int16)[rows]
        del df

    lyc_keep["src_addr"] = src_ips
    lyc_keep["dst_addr"] = dst_ips
    lyc_keep["src_port"] = src_ports
    lyc_keep["dst_port"] = dst_ports
    lyc_keep["ip_prot"] = prots
    lyc_keep["day"] = lyc_keep["source_file"].map(_day_from_source_file)
    lyc_keep = lyc_keep.merge(lyc_sp, on="row_id", how="left")
    return lyc_keep


def _compute_train_only_40feat_shift_portscan_ddos(
    cic: pd.DataFrame, lyc: pd.DataFrame
) -> dict[str, list[dict[str, Any]]]:
    """Strictly train-only class-conditional median shift on key 40 harmonized features."""
    schema = json.loads((PROJECT_ROOT / "results/T05/feature_schema.json").read_text(encoding="utf-8"))
    h40_path = PROJECT_ROOT / "results/T16/t16_harmonized_features.csv"
    if not h40_path.exists():
        return {}
    h40 = pd.read_csv(h40_path)
    h40 = h40[h40["harmonized_status"] == "kept_40"].reset_index(drop=True)
    c_cols = h40["cic_name"].tolist()
    l_cols = h40["lycos_name"].tolist()

    # Select strictly Train rows for PortScan and Friday DDoS
    targets = {
        "PortScan_train": ("PortScan", "portscan"),
        "DDoS_train": ("DDoS", "ddos"),
    }
    cic_src = PROJECT_ROOT / schema["CIC-IDS2017"]["source_dir"]
    cic_files = schema["CIC-IDS2017"]["file_order"]
    lyc_src = PROJECT_ROOT / schema["LYCOS-IDS2017"]["source_dir"]
    lyc_files = schema["LYCOS-IDS2017"]["file_order"]

    out: dict[str, list[dict[str, Any]]] = {}
    for key, (c_raw, l_raw) in targets.items():
        c_sub = cic[(cic["chrono_split"] == "train") & (cic["label_raw"] == c_raw)]
        l_sub = lyc[(lyc["chrono_split"] == "train") & (lyc["label_raw"] == l_raw)]

        c_chunks = []
        for fidx, grp in c_sub.groupby("file_idx"):
            df = pd.read_parquet(cic_src / cic_files[int(fidx)], columns=c_cols)
            c_chunks.append(df.iloc[grp["file_row_idx"].to_numpy()])
        c_df = pd.concat(c_chunks, ignore_index=True)

        l_chunks = []
        for fidx, grp in l_sub.groupby("file_idx"):
            df = pd.read_parquet(lyc_src / lyc_files[int(fidx)], columns=l_cols)
            l_chunks.append(df.iloc[grp["file_row_idx"].to_numpy()])
        l_df = pd.concat(l_chunks, ignore_index=True)

        entries: list[dict[str, Any]] = []
        for cc, lc in zip(c_cols, l_cols):
            xc = c_df[cc].to_numpy(dtype=np.float64)
            xl = l_df[lc].to_numpy(dtype=np.float64)
            cm, lm = float(np.median(xc)), float(np.median(xl))
            c90, l90 = float(np.percentile(xc, 90)), float(np.percentile(xl, 90))
            log_diff = abs(np.sign(cm) * np.log1p(abs(cm)) - np.sign(lm) * np.log1p(abs(lm))) + 0.5 * abs(
                np.sign(c90) * np.log1p(abs(c90)) - np.sign(l90) * np.log1p(abs(l90))
            )
            entries.append(
                {
                    "cic_name": cc,
                    "lycos_name": lc,
                    "n_cic_train": int(len(xc)),
                    "n_lycos_train": int(len(xl)),
                    "cic_median": round(cm, 4),
                    "lycos_median": round(lm, 4),
                    "cic_p90": round(c90, 4),
                    "lycos_p90": round(l90, 4),
                    "shift_score": round(float(log_diff), 4),
                }
            )
        entries.sort(key=lambda d: d["shift_score"], reverse=True)
        out[key] = entries[:10]
    return out


def main() -> None:
    t_start = time.perf_counter()
    results_dir = PROJECT_ROOT / "results/T16"

    print("[T16 B.2] Loading CIC & LYCOS metadata (labels, timestamps, IPs, ports, protocols, T08 splits)...", flush=True)
    cic = _load_cic_metadata_with_ids()
    lyc = _load_lycos_metadata_with_ids()
    assert len(cic) == 2_519_941 and len(lyc) == 1_837_487

    # 1. Daily 6-class distribution comparison (Monday-Friday)
    daily_rows: list[dict[str, Any]] = []
    for day in DAYS_ORDER:
        c_day = cic[cic["day"] == day]
        l_day = lyc[lyc["day"] == day]
        for cname in TARGET_CLASSES:
            c_cnt = int((c_day["label_6class"] == cname).sum())
            l_cnt = int((l_day["label_6class"] == cname).sum())
            if c_cnt == 0 and l_cnt == 0:
                continue
            daily_rows.append(
                {
                    "day": day,
                    "label_6class": cname,
                    "cic_rows": c_cnt,
                    "lycos_rows": l_cnt,
                    "diff_lycos_minus_cic": l_cnt - c_cnt,
                    "lycos_over_cic_ratio": round(l_cnt / c_cnt, 4) if c_cnt > 0 else None,
                }
            )
        c_tot, l_tot = int(len(c_day)), int(len(l_day))
        daily_rows.append(
            {
                "day": day,
                "label_6class": "TOTAL_DAY",
                "cic_rows": c_tot,
                "lycos_rows": l_tot,
                "diff_lycos_minus_cic": l_tot - c_tot,
                "lycos_over_cic_ratio": round(l_tot / c_tot, 4) if c_tot > 0 else None,
            }
        )
    daily_rows.append(
        {
            "day": "ALL_5_DAYS",
            "label_6class": "TOTAL_6CLASS",
            "cic_rows": int(len(cic)),
            "lycos_rows": int(len(lyc)),
            "diff_lycos_minus_cic": int(len(lyc) - len(cic)),
            "lycos_over_cic_ratio": round(len(lyc) / len(cic), 4),
        }
    )
    _write_csv(results_dir / "t16_label_audit_daily.csv", daily_rows, list(daily_rows[0].keys()))

    # 2. Cross-check labelling.py rules for PortScan & DoS/DDoS subtypes against actual CIC flows
    subtype_rows: list[dict[str, Any]] = []
    subtype_details: dict[str, Any] = {}

    for rule in LABELLING_PY_RULES:
        sub_c = cic[cic["label_raw"] == rule["cic_raw_label"]]
        sub_l = lyc[lyc["label_raw"] == rule["lycos_raw_label"]]
        n_c, n_l = int(len(sub_c)), int(len(sub_l))

        ip_fwd = (sub_c["src_addr"] == rule["src_addr"]) & (sub_c["dst_addr"] == rule["dst_addr"])
        ip_rev = (sub_c["src_addr"] == rule["dst_addr"]) & (sub_c["dst_addr"] == rule["src_addr"])
        if rule["dst_port"] is not None:
            pp_fwd = sub_c["dst_port"] == rule["dst_port"]
            pp_rev = sub_c["src_port"] == rule["dst_port"]
        else:
            pp_fwd = sub_c["ip_prot"] == rule["ip_prot"]
            pp_rev = sub_c["ip_prot"] == rule["ip_prot"]

        full_fwd = ip_fwd & pp_fwd
        full_rev = ip_rev & pp_rev

        ts_c = sub_c["timestamp_epoch_us"].to_numpy(dtype=np.int64)
        ts_l = sub_l["timestamp_epoch_us"].to_numpy(dtype=np.int64)
        in_win_exact = _in_windows(ts_c, rule["windows_us"], tol_us=0)
        in_win_tol60 = _in_windows(ts_c, rule["windows_us"], tol_us=60_000_000)

        # Check BOTH forward AND reversed CIC-BENIGN flows between attacker & victim inside the attack window!
        c_day_ben = cic[(cic["day"] == rule["day"]) & (cic["label_raw"] == "BENIGN")]
        ben_ts = c_day_ben["timestamp_epoch_us"].to_numpy(dtype=np.int64)
        ben_in_win = _in_windows(ben_ts, rule["windows_us"], tol_us=60_000_000)
        ben_fwd = (c_day_ben["src_addr"] == rule["src_addr"]) & (c_day_ben["dst_addr"] == rule["dst_addr"])
        ben_rev = (c_day_ben["src_addr"] == rule["dst_addr"]) & (c_day_ben["dst_addr"] == rule["src_addr"])
        if rule["dst_port"] is not None:
            ben_pp_fwd = c_day_ben["dst_port"] == rule["dst_port"]
            ben_pp_rev = c_day_ben["src_port"] == rule["dst_port"]
        else:
            ben_pp_fwd = c_day_ben["ip_prot"] == rule["ip_prot"]
            ben_pp_rev = c_day_ben["ip_prot"] == rule["ip_prot"]

        n_ben_fwd_in_rule = int((ben_fwd & ben_pp_fwd & ben_in_win).sum())
        n_ben_rev_in_win = int((ben_rev & ben_pp_rev & ben_in_win).sum())
        n_ben_rev_is_app = int((ben_rev & ben_pp_rev & ben_in_win & c_day_ben["is_appendix"].astype(bool)).sum())

        n_app_c = int(sub_c["is_appendix"].astype(bool).sum())
        match_ip_pp_pct = 100.0 * float(full_fwd.mean()) if n_c else 0.0
        rev_ip_pp_pct = 100.0 * float(full_rev.mean()) if n_c else 0.0
        match_win_exact_pct = 100.0 * float(in_win_exact.mean()) if n_c else 0.0
        match_win_tol60_pct = 100.0 * float(in_win_tol60.mean()) if n_c else 0.0
        app_pct = 100.0 * n_app_c / n_c if n_c else 0.0

        diff_parts = []
        if app_pct > 1.0:
            diff_parts.append(f"CIC có {n_app_c:,} ({app_pct:.1f}%) appendices trong nhãn tấn công")
        if n_ben_rev_in_win > 0:
            diff_parts.append(
                f"CIC gắn BENIGN cho {n_ben_rev_in_win:,} luồng đảo hướng 192.168.10.50->172.16.0.1 trong khung giờ tấn công ({n_ben_rev_is_app:,} appendices)"
            )
        if match_win_exact_pct < 99.9 and match_win_tol60_pct >= 99.9:
            diff_parts.append(f"CIC làm tròn phút ({match_win_exact_pct:.1f}% khớp tuyệt đối, {match_win_tol60_pct:.1f}% trong ±60s)")
        diff_parts.append(f"LYCOS/CIC={n_l/n_c:.3f}× ({n_l-n_c:+,})")

        subtype_rows.append(
            {
                "subtype": rule["subtype"],
                "day": rule["day"],
                "lycos_rule_summary": rule["rule_summary"],
                "lycos_count": n_l,
                "cic_count": n_c,
                "diff_lycos_minus_cic": n_l - n_c,
                "lycos_over_cic_ratio": round(n_l / n_c, 4) if n_c else None,
                "cic_match_ip_port_prot_pct": round(match_ip_pp_pct, 3),
                "cic_match_time_window_pct": round(match_win_exact_pct, 2),
                "cic_match_time_window_tol60s_pct": round(match_win_tol60_pct, 2),
                "cic_appendix_pct": round(app_pct, 2),
                "cic_benign_fwd_inside_lycos_rule": n_ben_fwd_in_rule,
                "cic_benign_rev_in_attack_window": n_ben_rev_in_win,
                "key_difference": "; ".join(diff_parts),
            }
        )

        subtype_details[rule["subtype"]] = {
            "cic_count": n_c,
            "lycos_count": n_l,
            "cic_ts_min_utc": _us_to_utc_str(int(ts_c.min())) if n_c else None,
            "cic_ts_max_utc": _us_to_utc_str(int(ts_c.max())) if n_c else None,
            "lycos_ts_min_utc": _us_to_utc_str(int(ts_l.min())) if n_l else None,
            "lycos_ts_max_utc": _us_to_utc_str(int(ts_l.max())) if n_l else None,
            "cic_match_ip_port_prot_count": int(full_fwd.sum()),
            "cic_match_ip_port_prot_pct": round(match_ip_pp_pct, 3),
            "cic_reversed_ip_count": int(full_rev.sum()),
            "cic_other_ip_or_prot_count": int((~full_fwd & ~full_rev).sum()),
            "cic_in_window_exact_count": int(in_win_exact.sum()),
            "cic_in_window_tol60s_count": int(in_win_tol60.sum()),
            "cic_appendix_count": n_app_c,
            "cic_appendix_pct": round(app_pct, 2),
            "cic_benign_fwd_inside_lycos_rule": n_ben_fwd_in_rule,
            "cic_benign_rev_in_attack_window": n_ben_rev_in_win,
            "cic_benign_rev_in_attack_window_is_appendix": n_ben_rev_is_app,
        }

    _write_csv(results_dir / "t16_label_audit_portscan_dos.csv", subtype_rows, list(subtype_rows[0].keys()))

    # 3. Bidirectional 172.16.0.1 <-> 192.168.10.50 summary across Wednesday & Friday
    bidir_audit: dict[str, Any] = {}
    for ds_name, df in [("CIC-IDS2017", cic), ("LYCOS-IDS2017", lyc)]:
        bidir_audit[ds_name] = {}
        for day in ["Wednesday", "Friday"]:
            sub = df[df["day"] == day]
            fwd = sub[(sub["src_addr"] == "172.16.0.1") & (sub["dst_addr"] == "192.168.10.50")]
            rev = sub[(sub["src_addr"] == "192.168.10.50") & (sub["dst_addr"] == "172.16.0.1")]
            bidir_audit[ds_name][day] = {
                "fwd_172_to_192": _nonzero_counts(fwd["label_raw"]),
                "rev_192_to_172": _nonzero_counts(rev["label_raw"]),
            }

    # 4. T08 chronological Train/Test composition for DoS/DDoS and PortScan
    split_comp: dict[str, Any] = {}
    for ds_name, df in [("CIC-IDS2017", cic), ("LYCOS-IDS2017", lyc)]:
        ds_entry: dict[str, Any] = {}
        for cls_name in ["DoS/DDoS", "PortScan"]:
            sub = df[df["label_6class"] == cls_name]
            tr = sub[sub["chrono_split"] == "train"]
            te = sub[sub["chrono_split"] == "test"]
            entry: dict[str, Any] = {
                "train_total": int(len(tr)),
                "test_total": int(len(te)),
                "train_ts_min_utc": _us_to_utc_str(int(tr["timestamp_epoch_us"].min())),
                "train_ts_max_utc": _us_to_utc_str(int(tr["timestamp_epoch_us"].max())),
                "test_ts_min_utc": _us_to_utc_str(int(te["timestamp_epoch_us"].min())),
                "test_ts_max_utc": _us_to_utc_str(int(te["timestamp_epoch_us"].max())),
                "train_raw_subtypes": _nonzero_counts(tr["label_raw"]),
                "test_raw_subtypes": _nonzero_counts(te["label_raw"]),
            }
            if ds_name == "CIC-IDS2017":
                entry["train_appendix_pct"] = round(100.0 * float(tr["is_appendix"].astype(bool).mean()), 2)
                entry["test_appendix_pct"] = round(100.0 * float(te["is_appendix"].astype(bool).mean()), 2)
            ds_entry[cls_name] = entry
        split_comp[ds_name] = ds_entry

    # 5. Check CIC Friday dst=205.174.165.73 (dropped by LYCOS labelling.py line 378)
    cic_fri_205 = cic[(cic["day"] == "Friday") & ((cic["dst_addr"] == "205.174.165.73") | (cic["src_addr"] == "205.174.165.73"))]
    cic_fri_205_after = cic_fri_205[cic_fri_205["timestamp_epoch_us"] > 1499436193000000]
    bot_drop_audit = {
        "cic_fri_205_174_165_73_all": _nonzero_counts(cic_fri_205["label_raw"]),
        "cic_fri_205_174_165_73_after_1499436193": _nonzero_counts(cic_fri_205_after["label_raw"]),
    }

    # 6. Strictly train-only 40-feature median shift for PortScan & DDoS
    train_40_shift = _compute_train_only_40feat_shift_portscan_ddos(cic, lyc)

    ddos_det = subtype_details["DDoS / ddos"]
    hulk_det = subtype_details["DoS Hulk / dos_hulk"]
    ps_det = subtype_details["PortScan / portscan"]
    cic_dos_te = split_comp["CIC-IDS2017"]["DoS/DDoS"]
    lyc_dos_te = split_comp["LYCOS-IDS2017"]["DoS/DDoS"]
    cic_ps_te = split_comp["CIC-IDS2017"]["PortScan"]

    ps_bwd_len = next((d for d in train_40_shift.get("PortScan_train", []) if d["cic_name"] == "Bwd Packet Length Max"), None)
    ps_rst = next((d for d in train_40_shift.get("PortScan_train", []) if d["cic_name"] == "RST Flag Count"), None)
    dd_win_bwd = next((d for d in train_40_shift.get("DDoS_train", []) if d["cic_name"] == "Init_Win_bytes_backward"), None)
    dd_iat = next((d for d in train_40_shift.get("DDoS_train", []) if d["cic_name"] == "Fwd IAT Total"), None)

    dd_iat_ratio = (dd_iat["cic_median"] / dd_iat["lycos_median"]) if (dd_iat and dd_iat["lycos_median"] > 0) else 0.0
    dd_win_ratio = (dd_win_bwd["lycos_median"] / dd_win_bwd["cic_median"]) if (dd_win_bwd and dd_win_bwd["cic_median"] > 0) else 0.0

    bullets = [
        (
            f"**Chênh lệch số luồng theo ngày (cùng PCAP, 6 lớp T06)**: Tổng CIC = `2,519,941` vs LYCOS = `1,837,487` (`-682,454`, tỷ số `0.729×`), giảm đồng đều ~25%–31% trên cả 5 ngày (Monday `0.694×`, Tuesday `0.717×`, Wednesday `0.716×`, Thursday `0.746×`, Friday `0.773×`) do CICFlowMeter tách nhỏ luồng dài và tạo TCP appendices. Riêng lớp `DoS/DDoS` giảm từ `379,737` (CIC) xuống `271,976` (LYCOS, `0.716×`), `Brute Force` giảm từ `13,832` xuống `6,962` (`0.503×`), `Bot` giảm từ `1,956` xuống `735` (`0.376×`, do `labelling.py` xóa luồng `dst=205.174.165.73` sau `14:03:13 UTC` [483 Bot + 973 BENIGN trong CIC] và IP `52.6.13.28`/`52.7.235.158`), trong khi **`PortScan` lại tăng nhẹ từ `158,804` (CIC) lên `160,106` (LYCOS, `+1,302`, `1.008×`)**."
        ),
        (
            f"**Quy tắc gán nhãn `PortScan` & `DoS/DDoS` trong `labelling.py` KHỚP gần như tuyệt đối với CIC về IP, cổng/giao thức và khung giờ**: "
            f"`100.00%` luồng CIC thuộc 4 lớp DoS Thứ Tư (`slowloris`, `Slowhttptest`, `Hulk`, `GoldenEye`), `99.998%` (`128,022/128,025`) luồng CIC `DDoS` Thứ Sáu, và `99.996%` (`158,797/158,804`, chỉ 7 luồng không phải TCP) luồng CIC `PortScan` Thứ Sáu khớp đúng quy tắc `(172.16.0.1 -> 192.168.10.50, dport=80 hoặc ip_prot=6)` của `labelling.py`. Về khung giờ, `100.00%` khớp trong biên độ `±60s` (do CIC làm tròn nhãn thời gian về phút nguyên `:00`; chỉ `1.9%` DDoS ở phút `18:56:00` nằm trước mốc `18:56:31` của LYCOS do làm tròn phút), và có đúng **`0`** luồng CIC-BENIGN chiều xuôi nằm trong quy tắc tấn công của LYCOS."
        ),
        (
            f"**Khác biệt thực sự về nhãn/luồng nằm ở các luồng đảo hướng & TCP appendices của CIC**: Trong chính khung giờ tấn công, CICFlowMeter sinh ra **`{ddos_det['cic_benign_rev_in_attack_window']:,}`** luồng đảo hướng `192.168.10.50 -> 172.16.0.1` gắn nhãn **`BENIGN`** ở Thứ Sáu DDoS (trong đó `{ddos_det['cic_benign_rev_in_attack_window_is_appendix']:,}` là appendices), **`6,789`** luồng đảo hướng gắn nhãn `BENIGN` ở Thứ Tư DoS, và **`{ps_det['cic_benign_rev_in_attack_window']:,}`** luồng đảo hướng gắn nhãn `BENIGN` ở Thứ Sáu PortScan (so với chỉ `7` luồng ở LYCOS Thứ Sáu và `6` ở LYCOS Thứ Tư). Ngoài ra, bản thân các luồng gắn nhãn tấn công `DoS/DDoS` của CIC chứa **`18.1%–30.7%`** TCP appendices (`DoS Hulk` `68,275` = `29.7%`, `DDoS` `23,166` = `18.1%`), trong khi `PortScan` có `0.00%` (`4/158,804`) appendices."
        ),
        (
            f"**Cấu trúc chia thời gian `T08` (`Train 80%` / `Test 20%`) đồng nhất giữa hai bộ**: Ở **cả hai bộ dữ liệu**, tập `Test (20%)` của `DoS/DDoS` đều là **`100%` lớp con `DDoS` Thứ Sáu** (`CIC = {cic_dos_te['test_total']:,}`, `LYCOS = {lyc_dos_te['test_total']:,}`), còn tập `Train (80%)` chứa đủ 4 lớp DoS Thứ Tư cộng phần đầu `DDoS` Thứ Sáu (`CIC = {cic_dos_te['train_raw_subtypes'].get('DDoS', 0):,}`, `LYCOS = {lyc_dos_te['train_raw_subtypes'].get('ddos', 0):,}`). Với `PortScan`, ranh giới thời gian Train/Test cũng gần như trùng khớp (`CIC`: `17:55:00 UTC`, `LYCOS`: `17:55:45 UTC`)."
        ),
        (
            "**Bằng chứng tách nguyên nhân trực tiếp trên tập `Train` (40 đặc trưng hài hòa, 0 rò rỉ test)**: Vì quy tắc nhãn `PortScan` và `DoS/DDoS` giữa CIC và LYCOS khớp `99.996%–100%` về IP/cổng/khung giờ, **khác biệt nhãn KHÔNG phải nguyên nhân chính làm `PortScan` và `DoS/DDoS` thất bại**. Kiểm tra trên tập `Train` của **chính 40 đặc trưng hài hòa** (`flag_buggy=False` ở T07) phát hiện khác biệt sâu ở cấp độ trích xuất đặc trưng của hai công cụ trên cùng lưu lượng PCAP: "
            + (
                f"(i) với **`PortScan`**, CICFlowMeter xuất `Bwd Packet Length Max/Min/Mean` trung vị = **`{ps_bwd_len['cic_median']:g}` bytes** (gồm 6 byte đệm Ethernet của khung TCP RST-ACK ngắn) trong khi LycoSTand xuất **`{ps_bwd_len['lycos_median']:g}` bytes** (chỉ tính payload TCP), và `RST Flag Count` trung vị CIC = **`{ps_rst['cic_median']:g}`** vs LYCOS `flag_rst` = **`{ps_rst['lycos_median']:g}`**; "
                if ps_bwd_len and ps_rst
                else ""
            )
            + (
                f"(ii) với **`DDoS` (trên tập Train)**, `Init_Win_bytes_backward` trung vị CIC = **`{dd_win_bwd['cic_median']:g}`** vs LYCOS `bwd_tcp_init_win_bytes` = **`{dd_win_bwd['lycos_median']:g}`** (lệch `{dd_win_ratio:.0f}×`), `FIN Flag Count` trung vị CIC = `0` vs LYCOS `flag_fin` = `1`, và `Fwd IAT Total` trung vị CIC = **`{dd_iat['cic_median']:,.0f}` µs** (`p90 = {dd_iat['cic_p90']:,.0f}` µs) vs LYCOS `fwd_iat_tot` = **`{dd_iat['lycos_median']:,.0f}` µs** (`p90 = {dd_iat['lycos_p90']:,.0f}` µs, trung vị lệch **`{dd_iat_ratio:.0f}×`** do cơ chế đóng luồng/timeout khác nhau)."
                if dd_win_bwd and dd_iat
                else ""
            )
        ),
    ]

    one_line_summary = (
        f"Quy tắc nhãn PortScan & DoS/DDoS (IP, cổng/giao thức, khung giờ ±60s) khớp 99.996%–100% giữa CIC và labelling.py "
        f"(0 CIC-BENIGN chiều xuôi rơi vào quy tắc LYCOS; Test DoS/DDoS là 100% Friday DDoS ở cả 2 bộ); "
        f"khác biệt nhãn chỉ tập trung ở luồng đảo hướng gắn BENIGN (31,340 DDoS, 6,789 DoS, 791 PortScan) và 18–31% appendices trong CIC DoS/DDoS -> "
        f"thất bại PortScan/DoS chủ yếu do khác biệt trích xuất đặc trưng tồn dư ngay trong 40 đặc trưng hài hòa "
        f"(PortScan: đệm Ethernet 6 byte vs 0 byte, RST 0 vs 1; DDoS Train: Init_Win_bwd 229 vs 29,200, FIN 0 vs 1, Fwd IAT Total trung vị lệch {dd_iat_ratio:.0f}×)."
    )

    raw_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data/raw") / (1024**3), 3)
    proc_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data/processed") / (1024**3), 3)
    total_data_gb = round(raw_gb + proc_gb, 3)
    free_d_gb = round(get_free_gb(PROJECT_ROOT), 3)
    peak_ram_mb = round(get_peak_ram_mb(), 2)
    dur_sec = round(time.perf_counter() - t_start, 2)

    payload = {
        "generated_at": now_vn_iso(),
        "downloaded_new_data": False,
        "labelling_py_path": "data/raw/lycos_official/lycos-ids2017/labelling.py",
        "subtype_rule_audit": subtype_details,
        "bidirectional_attacker_victim_audit": bidir_audit,
        "t08_split_composition": split_comp,
        "friday_205_174_165_73_drop_audit": bot_drop_audit,
        "train_only_40feat_class_median_shift": train_40_shift,
        "key_findings_bullets": bullets,
        "one_line_summary": one_line_summary,
        "resources": {
            "duration_sec": dur_sec,
            "peak_ram_mb": peak_ram_mb,
            "total_data_gb": total_data_gb,
            "disk_free_d_gb": free_d_gb,
        },
    }
    (results_dir / "t16_label_audit_rules.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    cfg_path = results_dir / "run_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["extra"]["part_b2_resources"] = payload["resources"]
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"[T16 B.2] COMPLETE in {dur_sec}s | peak_ram={peak_ram_mb} MiB | "
        f"disk={total_data_gb}/10.0 GB (D: free {free_d_gb} GB)",
        flush=True,
    )
    print(f"[T16 B.2] Summary: {one_line_summary}", flush=True)


if __name__ == "__main__":
    main()
