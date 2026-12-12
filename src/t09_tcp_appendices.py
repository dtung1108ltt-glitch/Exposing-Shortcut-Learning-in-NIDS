"""T09 (SHOR-10): CSV-based TCP appendices heuristic analysis on CIC-IDS2017 & LYCOS-IDS2017.

Operates strictly on the finalized T08 6-class train/test split indices (no re-splitting,
zero Heartbleed, no matrix duplication) and reuses boundary_tie_rows.parquet for
sensitivity checks. Stores lightweight flag tables under data/processed/t09_aux/.
"""

from __future__ import annotations

import csv
import gc
import json
import os
import time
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
from src.t06_sync_labels import TARGET_CLASSES
from src.utils import PROJECT_ROOT, now_vn_iso, save_run_config, set_seed, sha256_file

SEED = 42
MAX_APPENDIX_PKTS = 4
MAX_APPENDIX_BYTES = 64
WELL_KNOWN_PORT_MAX = 1024

CIC_COLS = {
    "prot": "Protocol",
    "fwd_pkt": "Total Fwd Packets",
    "bwd_pkt": "Total Backward Packets",
    "fwd_bytes": "Total Length of Fwd Packets",
    "bwd_bytes": "Total Length of Bwd Packets",
    "fin": "FIN Flag Count",
    "syn": "SYN Flag Count",
    "rst": "RST Flag Count",
    "psh": "PSH Flag Count",
    "ack": "ACK Flag Count",
    "act_data_fwd": "act_data_pkt_fwd",
    "dur": "Flow Duration",
    "src_port": "Source Port",
    "dst_port": "Destination Port",
}

LYCOS_COLS = {
    "prot": "ip_prot",
    "fwd_pkt": "fwd_pkt_cnt",
    "bwd_pkt": "bwd_pkt_cnt",
    "fwd_bytes": "fwd_pkt_len_tot",
    "bwd_bytes": "bwd_pkt_len_tot",
    "fin": "flag_fin",
    "syn": "flag_SYN",
    "rst": "flag_rst",
    "psh": "flag_psh",
    "ack": "flag_ack",
    "act_data_fwd": "fwd_non_empty_pkt_cnt",
    "dur": "flow_duration",
    "src_port": "src_port",
    "dst_port": "dst_port",
}


def build_heuristic_config() -> dict[str, Any]:
    """Return formal, versioned CSV-only TCP appendices heuristic specification."""
    return {
        "heuristic_id": "H1_primary_csv_tcp_teardown_v1",
        "selected_as_primary": "H1_primary_csv_tcp_teardown_v1",
        "sensitivity_variants": [
            "H1_zero_data",
            "H1_strict_zero_bytes",
            "H1_reversed_port",
        ],
        "selection_rationale": (
            "Approved at SHOR-10 CHECKPOINT: H1_primary_csv_tcp_teardown_v1 (tot_bytes <= 64) captures both "
            "0-byte teardown frames and CICFlowMeter 6B/packet Ethernet-padded / short TLS close_notify appendices "
            "(23.89% ALL / 36.93% TCP on CIC; 0.07% ALL / 0.14% TCP on LYCOS). H1_zero_data (25.57% TCP) and "
            "the other variants are retained for T15 sensitivity checks. Unknown flows (27,694 CIC = 1.10%) are "
            "kept in T15 primary removal with a separate sensitivity check removing unknown flows."
        ),
        "scope": "CSV flow-level approximation without PCAP (per T02 CHECKPOINT decision C)",
        "target_classes": list(TARGET_CLASSES),
        "heartbleed_excluded": True,
        "split_source": "data/processed/t08_split/",
        "boundary_tie_source": "data/processed/t08_split/boundary_tie_rows.parquet",
        "primary_rule": {
            "description": (
                "Short non-PSH, non-RST TCP teardown/residual flows (<=4 total packets, <=64 total payload bytes "
                "covering 0-byte frames, 6B/packet Ethernet padding counted by CICFlowMeter, and short TLS close_notify) "
                "carrying FIN or ACK flags. On LYCOS-IDS2017 where flag_SYN is valid, additionally require flag_SYN == 0 "
                "so legitimate 4-packet SYN/SYN-ACK/ACK/FIN zero-payload handshakes are not misflagged."
            ),
            "common_conditions": {
                "is_tcp": "Protocol == 6 (CIC) / ip_prot == 6 (LYCOS)",
                "max_total_packets": MAX_APPENDIX_PKTS,
                "max_total_payload_bytes": MAX_APPENDIX_BYTES,
                "rst_flag_zero": True,
                "psh_flag_zero": True,
                "fin_or_ack_nonzero": True,
            },
            "dataset_specific": {
                "CIC-IDS2017": {
                    "require_syn_zero": False,
                    "reason": (
                        "T07 empirically proved CIC 'SYN Flag Count' == 'Fwd PSH Flags' on 100% of 2,519,941 rows "
                        "(CICFlowMeter flag_misassignment bug); therefore SYN cannot be used to filter CIC flows."
                    ),
                },
                "LYCOS-IDS2017": {
                    "require_syn_zero": True,
                    "reason": (
                        "LycoSTand computes true TCP SYN count in 'flag_SYN'; genuine post-FIN teardown appendices "
                        "begin without a SYN handshake (flag_SYN == 0)."
                    ),
                },
            },
        },
        "unknown_classification": {
            "unknown_protocol_0": "Transport protocol == 0 (HOPOPT / unparsed in CSV); TCP status cannot be verified.",
            "unknown_ambiguous_tcp": (
                "TCP flow matching short non-PSH/non-RST FIN|ACK pattern (<=4 packets; plus flag_SYN == 0 on LYCOS) "
                "but carrying >64 payload bytes; without PCAP packet sequence/payload inspection, cannot definitively "
                "separate trailing split-flow appendix from a legitimate tiny TCP transfer."
            ),
        },
        "diagnostic_subflags": {
            "is_reversed_port": f"(Source Port < {WELL_KNOWN_PORT_MAX}) AND (Destination Port >= {WELL_KNOWN_PORT_MAX})",
            "H1_zero_data": "H1_primary AND (act_data_pkt_fwd == 0 / fwd_non_empty_pkt_cnt == 0)",
            "H1_strict_zero_bytes": "H1_primary AND (total_bytes == 0)",
            "H1_reversed_port": "H1_primary AND is_reversed_port",
            "H1_lycos_no_syn_guard": "Exact CIC H1_primary rule applied to LYCOS without flag_SYN == 0 guard",
        },
        "limitations": [
            "CSV-only approximation (no PCAP): cannot observe TCP sequence/ACK numbers, packet order, or raw payload bytes.",
            "CICFlowMeter bug: 'SYN Flag Count' equals 'Fwd PSH Flags' (T07), so CIC cannot distinguish 4-packet zero-payload SYN/FIN handshakes from pure teardown appendices using SYN.",
            "CICFlowMeter Ethernet padding: 0-payload TCP ACK/FIN frames may appear as 6B per packet (12B/18B/24B total), motivating the <=64B threshold and causing >64B short ACK/FIN flows to be marked unknown.",
            "Reversed port (src_port < 1024 & dst_port >= 1024) captures server-initiated Benign appendices but misses client-initiated appendices in Brute Force, Bot, DoS/DDoS, and Web Attack.",
        ],
    }


def _evaluate_dataset(
    dataset_name: str,
    schema_entry: dict[str, Any],
    split_path: Path,
    boundary_tie_rids: set[int],
    cols_map: dict[str, str],
    out_aux_path: Path,
) -> dict[str, Any]:
    """Run CSV heuristic file-by-file using T08 split indices without duplicating matrices."""
    sp = pd.read_parquet(split_path)
    n_total = int(len(sp))

    # Guard: strictly 6 classes, zero Heartbleed, exact unique row_id
    present_classes = set(sp["label_6class"].astype(str).unique())
    if present_classes != set(TARGET_CLASSES):
        raise RuntimeError(f"[{dataset_name}] Expected exact 6 classes, got {sorted(present_classes)}")
    if "Heartbleed" in present_classes or "heartbleed" in present_classes:
        raise RuntimeError(f"[{dataset_name}] Heartbleed leaked into T08 split!")
    if not sp["row_id"].is_unique:
        raise RuntimeError(f"[{dataset_name}] Duplicate row_id in T08 split")

    src_dir = PROJECT_ROOT / schema_entry["source_dir"]
    file_order: list[str] = schema_entry["file_order"]
    needed_cols = list(cols_map.values())
    is_lycos = dataset_name == "LYCOS-IDS2017"

    # Pre-allocate output arrays aligned to sp row order
    is_tcp = np.zeros(n_total, dtype=bool)
    is_prot0 = np.zeros(n_total, dtype=bool)
    is_appendix = np.zeros(n_total, dtype=bool)
    is_unknown_ambig = np.zeros(n_total, dtype=bool)
    is_rev_port = np.zeros(n_total, dtype=bool)
    v_zero_data = np.zeros(n_total, dtype=bool)
    v_zero_bytes = np.zeros(n_total, dtype=bool)
    v_rev_port = np.zeros(n_total, dtype=bool)
    v_no_syn_guard = np.zeros(n_total, dtype=bool)

    fidx_all = sp["file_idx"].to_numpy(dtype=np.int8, copy=False)
    frow_all = sp["file_row_idx"].to_numpy(dtype=np.int32, copy=False)

    for fidx, fname in enumerate(file_order):
        pos = np.flatnonzero(fidx_all == fidx)
        if len(pos) == 0:
            continue
        df = pd.read_parquet(src_dir / fname, columns=needed_cols)
        sub = df.iloc[frow_all[pos]]
        del df

        prot = sub[cols_map["prot"]].to_numpy(dtype=np.int64, copy=False)
        fwd_pkt = sub[cols_map["fwd_pkt"]].to_numpy(dtype=np.int64, copy=False)
        bwd_pkt = sub[cols_map["bwd_pkt"]].to_numpy(dtype=np.int64, copy=False)
        fwd_bytes = sub[cols_map["fwd_bytes"]].to_numpy(dtype=np.float64, copy=False)
        bwd_bytes = sub[cols_map["bwd_bytes"]].to_numpy(dtype=np.float64, copy=False)
        fin = sub[cols_map["fin"]].to_numpy(dtype=np.int64, copy=False)
        syn = sub[cols_map["syn"]].to_numpy(dtype=np.int64, copy=False)
        rst = sub[cols_map["rst"]].to_numpy(dtype=np.int64, copy=False)
        psh = sub[cols_map["psh"]].to_numpy(dtype=np.int64, copy=False)
        ack = sub[cols_map["ack"]].to_numpy(dtype=np.int64, copy=False)
        act_fwd = sub[cols_map["act_data_fwd"]].to_numpy(dtype=np.int64, copy=False)
        src_p = sub[cols_map["src_port"]].to_numpy(dtype=np.int64, copy=False)
        dst_p = sub[cols_map["dst_port"]].to_numpy(dtype=np.int64, copy=False)
        del sub

        tcp_m = prot == 6
        prot0_m = prot == 0
        tot_pkts = fwd_pkt + bwd_pkt
        tot_bytes = fwd_bytes + bwd_bytes
        rev_m = (src_p < WELL_KNOWN_PORT_MAX) & (dst_p >= WELL_KNOWN_PORT_MAX)

        base_teardown = (
            tcp_m
            & (tot_pkts <= MAX_APPENDIX_PKTS)
            & (rst == 0)
            & (psh == 0)
            & ((fin > 0) | (ack > 0))
        )
        syn_guard = (syn == 0) if is_lycos else np.ones(len(pos), dtype=bool)
        guarded_teardown = base_teardown & syn_guard

        app_m = guarded_teardown & (tot_bytes <= MAX_APPENDIX_BYTES)
        ambig_m = guarded_teardown & (tot_bytes > MAX_APPENDIX_BYTES)

        is_tcp[pos] = tcp_m
        is_prot0[pos] = prot0_m
        is_appendix[pos] = app_m
        is_unknown_ambig[pos] = ambig_m
        is_rev_port[pos] = rev_m

        v_zero_data[pos] = app_m & (act_fwd == 0)
        v_zero_bytes[pos] = app_m & (tot_bytes == 0)
        v_rev_port[pos] = app_m & rev_m
        v_no_syn_guard[pos] = base_teardown & (tot_bytes <= MAX_APPENDIX_BYTES)

    gc.collect()

    is_unknown = is_prot0 | is_unknown_ambig
    assert not np.any(is_appendix & is_unknown), "Overlap between appendix and unknown!"

    status = np.full(n_total, "non_appendix", dtype=object)
    status[is_appendix] = "appendix"
    status[is_unknown] = "unknown"

    unknown_reason = np.full(n_total, "none", dtype=object)
    unknown_reason[is_prot0] = "unknown_protocol_0"
    unknown_reason[is_unknown_ambig] = "unknown_ambiguous_tcp"

    rid_arr = sp["row_id"].to_numpy(dtype=np.int64, copy=False)
    is_btie = np.isin(rid_arr, list(boundary_tie_rids)) if boundary_tie_rids else np.zeros(n_total, dtype=bool)

    # Save lightweight auxiliary flag Parquet under data/processed/t09_aux/
    aux_df = pd.DataFrame(
        {
            "row_id": rid_arr,
            "file_idx": fidx_all,
            "file_row_idx": frow_all,
            "class_id": sp["class_id"].to_numpy(dtype=np.int8, copy=False),
            "label_6class": sp["label_6class"],
            "chrono_split": sp["chrono_split"],
            "is_tcp": is_tcp,
            "appendix_status": pd.Categorical(status, categories=["non_appendix", "appendix", "unknown"]),
            "unknown_reason": pd.Categorical(
                unknown_reason,
                categories=["none", "unknown_protocol_0", "unknown_ambiguous_tcp"],
            ),
            "is_appendix": is_appendix,
            "is_reversed_port": is_rev_port,
            "is_boundary_tie": is_btie,
        }
    )
    out_aux_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(aux_df, preserve_index=False), out_aux_path, compression="zstd")
    assert int(pq.ParquetFile(out_aux_path).metadata.num_rows) == n_total
    aux_sha = sha256_file(out_aux_path)
    aux_size = out_aux_path.stat().st_size

    # Aggregate statistics across splits and classes
    lbl_arr = sp["label_6class"].astype(str).to_numpy()
    spl_arr = sp["chrono_split"].astype(str).to_numpy()

    def _agg(mask: np.ndarray, split_label: str, cls_label: str) -> dict[str, Any]:
        tot = int(mask.sum())
        tcp_n = int((mask & is_tcp).sum())
        app_n = int((mask & is_appendix).sum())
        unk_n = int((mask & is_unknown).sum())
        unk_p0 = int((mask & is_prot0).sum())
        unk_amb = int((mask & is_unknown_ambig).sum())
        non_n = tot - app_n - unk_n
        rev_app = int((mask & is_appendix & is_rev_port).sum())
        return {
            "dataset": dataset_name,
            "split": split_label,
            "class": cls_label,
            "total_flows": tot,
            "tcp_flows": tcp_n,
            "tcp_pct_all": round(100.0 * tcp_n / tot, 4) if tot else 0.0,
            "appendix_n": app_n,
            "appendix_pct_all": round(100.0 * app_n / tot, 4) if tot else 0.0,
            "appendix_pct_tcp": round(100.0 * app_n / tcp_n, 4) if tcp_n else 0.0,
            "unknown_n": unk_n,
            "unknown_protocol_0_n": unk_p0,
            "unknown_ambiguous_tcp_n": unk_amb,
            "unknown_pct_all": round(100.0 * unk_n / tot, 4) if tot else 0.0,
            "non_appendix_n": non_n,
            "reversed_port_appendix_n": rev_app,
            "remaining_if_removed_n": tot - app_n,
        }

    split_masks: list[tuple[str, np.ndarray]] = [
        ("overall", np.ones(n_total, dtype=bool)),
        ("train", spl_arr == "train"),
        ("test", spl_arr == "test"),
        ("overall_no_boundary_tie", ~is_btie),
        ("train_no_boundary_tie", (spl_arr == "train") & (~is_btie)),
        ("test_no_boundary_tie", (spl_arr == "test") & (~is_btie)),
    ]

    by_class_rows: list[dict[str, Any]] = []
    for s_name, s_mask in split_masks:
        by_class_rows.append(_agg(s_mask, s_name, "ALL"))
        for cls_name in TARGET_CLASSES:
            by_class_rows.append(_agg(s_mask & (lbl_arr == cls_name), s_name, cls_name))

    # Variant comparison on overall / train / test
    variants_spec = [
        ("H1_primary", is_appendix),
        ("H1_zero_data", v_zero_data),
        ("H1_strict_zero_bytes", v_zero_bytes),
        ("H1_reversed_port", v_rev_port),
        ("H1_lycos_no_syn_guard", v_no_syn_guard),
    ]
    variant_rows: list[dict[str, Any]] = []
    for v_name, v_mask in variants_spec:
        for s_name, s_mask in (("overall", np.ones(n_total, dtype=bool)), ("train", spl_arr == "train"), ("test", spl_arr == "test")):
            tot = int(s_mask.sum())
            tcp_n = int((s_mask & is_tcp).sum())
            cnt = int((s_mask & v_mask).sum())
            variant_rows.append(
                {
                    "dataset": dataset_name,
                    "variant": v_name,
                    "split": s_name,
                    "total_flows": tot,
                    "tcp_flows": tcp_n,
                    "flagged_n": cnt,
                    "pct_all": round(100.0 * cnt / tot, 4) if tot else 0.0,
                    "pct_tcp": round(100.0 * cnt / tcp_n, 4) if tcp_n else 0.0,
                }
            )

    # Test-set class impact table
    test_mask = spl_arr == "test"
    test_tot = int(test_mask.sum())
    test_rem_tot = int((test_mask & (~is_appendix)).sum())
    impact_rows: list[dict[str, Any]] = []
    for cls_name in TARGET_CLASSES:
        cm = test_mask & (lbl_arr == cls_name)
        orig_n = int(cm.sum())
        app_n = int((cm & is_appendix).sum())
        unk_n = int((cm & is_unknown).sum())
        rem_n = orig_n - app_n
        impact_rows.append(
            {
                "dataset": dataset_name,
                "class": cls_name,
                "test_original_n": orig_n,
                "test_original_share_pct": round(100.0 * orig_n / test_tot, 4),
                "test_appendix_n": app_n,
                "test_appendix_pct_of_class": round(100.0 * app_n / orig_n, 4) if orig_n else 0.0,
                "test_unknown_n": unk_n,
                "test_remaining_n": rem_n,
                "test_remaining_share_pct": round(100.0 * rem_n / test_rem_tot, 4) if test_rem_tot else 0.0,
                "share_shift_pp": round((100.0 * rem_n / test_rem_tot) - (100.0 * orig_n / test_tot), 4)
                if test_rem_tot
                else 0.0,
            }
        )

    del aux_df, sp
    gc.collect()

    return {
        "dataset": dataset_name,
        "aux_path": str(out_aux_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "aux_sha256": aux_sha,
        "aux_size_bytes": aux_size,
        "total_rows": n_total,
        "boundary_tie_matched": int(is_btie.sum()),
        "by_class_rows": by_class_rows,
        "variant_rows": variant_rows,
        "impact_rows": impact_rows,
    }


def write_report(
    results_dir: Path,
    cic_res: dict[str, Any],
    lyc_res: dict[str, Any],
    disk_and_ram: dict[str, Any],
    artifact_hashes: dict[str, str],
) -> Path:
    def _lookup(rows: list[dict[str, Any]], split: str, cls: str) -> dict[str, Any]:
        for r in rows:
            if r["split"] == split and r["class"] == cls:
                return r
        raise KeyError((split, cls))

    def _class_tbl(rows: list[dict[str, Any]]) -> str:
        lines = []
        for cls in ["ALL", *TARGET_CLASSES]:
            ov = _lookup(rows, "overall", cls)
            tr = _lookup(rows, "train", cls)
            te = _lookup(rows, "test", cls)
            lines.append(
                f"| `{cls}` | {ov['total_flows']:,} | {ov['tcp_flows']:,} | "
                f"**{ov['appendix_n']:,}** | {ov['appendix_pct_all']:.2f}% / {ov['appendix_pct_tcp']:.2f}% | "
                f"{tr['appendix_pct_all']:.2f}% / {tr['appendix_pct_tcp']:.2f}% | "
                f"{te['appendix_pct_all']:.2f}% / {te['appendix_pct_tcp']:.2f}% | "
                f"{ov['unknown_n']:,} ({ov['unknown_pct_all']:.2f}%) |"
            )
        return "\n".join(lines)

    def _impact_tbl(rows: list[dict[str, Any]]) -> str:
        return "\n".join(
            f"| `{r['class']}` | {r['test_original_n']:,} ({r['test_original_share_pct']:.2f}%) | "
            f"{r['test_appendix_n']:,} ({r['test_appendix_pct_of_class']:.2f}%) | "
            f"{r['test_unknown_n']:,} | **{r['test_remaining_n']:,}** ({r['test_remaining_share_pct']:.2f}%) | "
            f"{r['share_shift_pp']:+.2f} pp |"
            for r in rows
        )

    def _var_tbl(rows: list[dict[str, Any]]) -> str:
        lines = []
        for r in rows:
            if r["split"] != "overall":
                continue
            lines.append(
                f"| `{r['dataset']}` | `{r['variant']}` | {r['flagged_n']:,} | "
                f"**{r['pct_all']:.2f}%** | **{r['pct_tcp']:.2f}%** |"
            )
        return "\n".join(lines)

    cic_ov = _lookup(cic_res["by_class_rows"], "overall", "ALL")
    cic_nbt = _lookup(cic_res["by_class_rows"], "overall_no_boundary_tie", "ALL")
    cic_te = _lookup(cic_res["by_class_rows"], "test", "ALL")
    cic_te_nbt = _lookup(cic_res["by_class_rows"], "test_no_boundary_tie", "ALL")
    lyc_ov = _lookup(lyc_res["by_class_rows"], "overall", "ALL")
    cic_bf = _lookup(cic_res["by_class_rows"], "overall", "Brute Force")
    cic_bot = _lookup(cic_res["by_class_rows"], "overall", "Bot")
    cic_bot_tr = _lookup(cic_res["by_class_rows"], "train", "Bot")
    cic_dos = _lookup(cic_res["by_class_rows"], "overall", "DoS/DDoS")
    cic_ben = _lookup(cic_res["by_class_rows"], "overall", "Benign")
    cic_zd = next(r for r in cic_res["variant_rows"] if r["variant"] == "H1_zero_data" and r["split"] == "overall")
    cic_bot_te = next(r for r in cic_res["impact_rows"] if r["class"] == "Bot")
    lyc_bot_te = next(r for r in lyc_res["impact_rows"] if r["class"] == "Bot")

    md = f"""# Báo cáo phân tích TCP appendices bằng heuristic trên CSV — T09 (`SHOR-10`, CHECKPOINT)

- **Thời điểm chạy**: `{now_vn_iso()}`
- **Phạm vi dữ liệu & split**: Chạy đúng trên **6 nhóm đích sau T06** và **cùng tập train/test đã chốt ở T08** (`data/processed/t08_split/`, không chia lại, 0 mẫu Heartbleed).
  - CIC-IDS2017: `{cic_res['total_rows']:,}` dòng (khớp `boundary_tie_rows.parquet`: `{cic_res['boundary_tie_matched']:,}` dòng).
  - LYCOS-IDS2017: `{lyc_res['total_rows']:,}` dòng (khớp `boundary_tie_rows.parquet`: `{lyc_res['boundary_tie_matched']:,}` dòng).
- **Chiến lược lưu trữ (không nhân bản ma trận)**: lưu bảng cờ chỉ mục nén `zstd` tại `data/processed/t09_aux/` (**{disk_and_ram['t09_aux_mb']} MiB**), không ghi đè `t05_aux/`–`t08_split/`.
  - `{cic_res['aux_path']}` (`sha256={cic_res['aux_sha256'][:8]}`, full `{cic_res['aux_sha256']}`).
  - `{lyc_res['aux_path']}` (`sha256={lyc_res['aux_sha256'][:8]}`, full `{lyc_res['aux_sha256']}`).

## 1. Định nghĩa Heuristic TCP appendices (`H1_primary_csv_tcp_teardown_v1`) và giới hạn CSV
- **File cấu hình**: `results/T09/heuristic_config.json` (`sha256={artifact_hashes['heuristic_config.json'][:8]}`).
- **Cơ chế mạng**: CICFlowMeter kết thúc luồng TCP ngay khi gặp gói `FIN` đầu tiên, khiến các gói đóng kết nối còn lại (`ACK`, `FIN/ACK`, hoặc bản tin đóng TLS ngắn kèm đệm Ethernet 6 byte/gói) bị tách thành các luồng dư cực ngắn (*TCP appendices*).
- **Tiêu chí gắn cờ `appendix` (`H1_primary`)**:
  1. Giao thức TCP (`Protocol == 6` trên CIC / `ip_prot == 6` trên LYCOS).
  2. Luồng cực ngắn: `tot_pkts = fwd_pkts + bwd_pkts <= 4`.
  3. Tổng payload nhỏ: `tot_bytes = fwd_bytes + bwd_bytes <= 64` (bao phủ 0 byte, Ethernet padding `6/12/18/24B` bị CICFlowMeter tính nhầm vào độ dài gói, và bản tin `TLS close_notify` ngắn `31–43B`).
  4. Cờ TCP đóng/xác nhận thuần: `RST == 0`, `PSH == 0`, và `(FIN > 0 OR ACK > 0)`.
  5. **Khác biệt có chủ đích theo lỗi T07**: Trên **LYCOS-IDS2017** yêu cầu thêm `flag_SYN == 0` (vì LycoSTand tính đúng cờ SYN nên loại được các phiên bắt tay 4 gói `SYN/SYN-ACK/ACK/FIN` hợp lệ không có payload). Trên **CIC-IDS2017** không thể dùng `SYN Flag Count == 0` vì T07 đã chứng minh `SYN Flag Count == Fwd PSH Flags` trên 100% dòng.
- **Phân loại `unknown` (không xác định được từ CSV)**:
  - `unknown_protocol_0`: `Protocol == 0` (không xác định được giao thức tầng vận chuyển).
  - `unknown_ambiguous_tcp`: luồng TCP thỏa mẫu ngắn `<=4` gói, `RST == 0`, `PSH == 0`, `(FIN > 0 OR ACK > 0)` (và `flag_SYN == 0` trên LYCOS) nhưng `tot_bytes > 64` — không thể khẳng định là appendix hay giao dịch nhỏ hợp lệ nếu không có PCAP.
- **Giới hạn bắt buộc nêu rõ**: Heuristic chỉ dùng thống kê luồng CSV (không đọc PCAP), nên không nhìn thấy chuỗi gói tin, số thứ tự TCP (SEQ/ACK) hay payload thực; đồng thời chịu giới hạn mất cờ SYN thật của CICFlowMeter.

## 2. Chốt mẫu số so với mốc 25,9% và 50% trong báo cáo
- **Đối chiếu mốc `25,9%`**:
  - Trên **CIC-IDS2017** (6 lớp sạch T08), `H1_primary` gắn cờ **`{cic_ov['appendix_n']:,}`** luồng:
    - Tỷ lệ trên **toàn bộ luồng (ALL)**: **`{cic_ov['appendix_pct_all']:.2f}%`** (chênh `{cic_ov['appendix_pct_all'] - 25.9:+.2f}` điểm % so với `25,9%`).
    - Tỷ lệ trên **số luồng TCP (`Protocol == 6`)**: **`{cic_ov['appendix_pct_tcp']:.2f}%`** (cao hơn `25,9%` là `{cic_ov['appendix_pct_tcp'] - 25.9:+.2f}` điểm %).
  - Dưới biến thể chặt `H1_zero_data` (`act_data_pkt_fwd == 0`), tỷ lệ trên **TCP** là **`{cic_zd['pct_tcp']:.2f}%`** (`{cic_zd['flagged_n']:,}/{cic_zd['tcp_flows']:,}`, chênh `{cic_zd['pct_tcp'] - 25.9:+.2f}` điểm % so với `25,9%`) và trên **ALL** là **`{cic_zd['pct_all']:.2f}%`** (chi tiết ở bảng nhạy cảm mục 4).
  - **Kết luận chốt mẫu số (`F1`, cần duyệt ở CHECKPOINT)**: Tỷ lệ phụ thuộc trực tiếp vào cả định nghĩa heuristic lẫn mẫu số: `H1_primary` cho **`{cic_ov['appendix_pct_all']:.2f}%` ALL** (sát `25,9%` trên toàn bộ dữ liệu) và **`{cic_ov['appendix_pct_tcp']:.2f}%` TCP**, trong khi `H1_zero_data` cho **`{cic_zd['pct_tcp']:.2f}%` TCP** (sát `25,9%` trên riêng luồng TCP) và **`{cic_zd['pct_all']:.2f}%` ALL**. Vì chưa đọc được toàn văn PDF Rosay et al. (2022) do Anubis PoW và chỉ dùng heuristic CSV (không có PCAP), định nghĩa mẫu số gốc của con số `25,9%` trong bài Rosay giữ ghi chú `[chưa xác minh]`, và dự án báo cáo tường minh **cả hai mẫu số (ALL và TCP)** để loại bỏ sự mập mờ của báo cáo gốc (`F1`).
- **Đối chiếu mốc `50%` theo lớp trên CIC-IDS2017**:
  - **`Brute Force`**: **`{cic_bf['appendix_pct_tcp']:.2f}%`** (`{cic_bf['appendix_n']:,}/{cic_bf['tcp_flows']:,}` TCP) — khớp sát mốc **~50%**.
  - **`Bot`**: **`{cic_bot['appendix_pct_tcp']:.2f}%`** (`{cic_bot['appendix_n']:,}/{cic_bot['tcp_flows']:,}` TCP) — tiệm cận **~50%**.
  - **`Benign` (TCP)**: **`{cic_ben['appendix_pct_tcp']:.2f}%`** (`{cic_ben['appendix_n']:,}/{cic_ben['tcp_flows']:,}` TCP; `{cic_ben['appendix_pct_all']:.2f}%` trên toàn bộ Benign gồm cả UDP).
  - **`DoS/DDoS`**: **`{cic_dos['appendix_pct_tcp']:.2f}%`** (`{cic_dos['appendix_n']:,}/{cic_dos['tcp_flows']:,}` TCP).
- **Đối chiếu LYCOS-IDS2017**: Chỉ **`{lyc_ov['appendix_n']:,}`** luồng bị gắn cờ (`{lyc_ov['appendix_pct_all']:.3f}%` ALL / `{lyc_ov['appendix_pct_tcp']:.3f}%` TCP), xác nhận LycoSTand đã gần như triệt tiêu hoàn toàn lỗi TCP appendices của CICFlowMeter.

## 3. Bảng tỷ lệ TCP appendices theo lớp và theo tập train/test (`H1_primary`)

### CIC-IDS2017 (`{cic_res['total_rows']:,}` dòng)
| Lớp | Tổng luồng | Luồng TCP | Appendices (Tổng) | Tổng (% ALL / % TCP) | Train (% ALL / % TCP) | Test (% ALL / % TCP) | Unknown (% ALL) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{_class_tbl(cic_res['by_class_rows'])}

### LYCOS-IDS2017 (`{lyc_res['total_rows']:,}` dòng)
| Lớp | Tổng luồng | Luồng TCP | Appendices (Tổng) | Tổng (% ALL / % TCP) | Train (% ALL / % TCP) | Test (% ALL / % TCP) | Unknown (% ALL) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{_class_tbl(lyc_res['by_class_rows'])}

## 4. So sánh các biến thể heuristic (Overall)
| Bộ dữ liệu | Biến thể | Số luồng gắn cờ | % trên ALL | % trên TCP |
| :--- | :--- | ---: | ---: | ---: |
{_var_tbl(cic_res['variant_rows'] + lyc_res['variant_rows'])}

## 5. Kiểm tra độ nhạy khi loại luồng trùng phút biên (`boundary_tie_rows.parquet`, `61d3a2ad`)
- Trên **CIC-IDS2017** (loại đúng `{cic_res['boundary_tie_matched']:,}` dòng từ `boundary_tie_rows.parquet`, không tính lại):
  - Overall: `{cic_ov['appendix_pct_all']:.2f}%` ALL / `{cic_ov['appendix_pct_tcp']:.2f}%` TCP → sau loại biên: **`{cic_nbt['appendix_pct_all']:.2f}%` ALL / `{cic_nbt['appendix_pct_tcp']:.2f}%` TCP** (chênh `{cic_nbt['appendix_pct_all'] - cic_ov['appendix_pct_all']:+.2f}` pp ALL).
  - Test: `{cic_te['appendix_pct_all']:.2f}%` ALL / `{cic_te['appendix_pct_tcp']:.2f}%` TCP → sau loại biên: **`{cic_te_nbt['appendix_pct_all']:.2f}%` ALL / `{cic_te_nbt['appendix_pct_tcp']:.2f}%` TCP** (chênh `{cic_te_nbt['appendix_pct_all'] - cic_te['appendix_pct_all']:+.2f}` pp ALL).
- Trên **LYCOS-IDS2017**: `0` dòng `boundary_tie`, kết quả bất biến 100%.

## 6. Ảnh hưởng tới phân bố tập Test (đặc biệt lớp thiểu số `Bot`)
> **Lưu ý**: T09 chỉ gắn cờ và thống kê (không xóa dữ liệu của T08/T10). Bảng dưới đây lượng hóa ảnh hưởng dự kiến khi **T15 (`SHOR-16`)** loại các luồng `appendix` khỏi tập kiểm thử.

### CIC-IDS2017 Test (`503,991` dòng)
| Lớp | Test gốc (tỷ trọng) | Bị gắn cờ appendix (% lớp) | Unknown | Còn lại nếu loại (tỷ trọng mới) | Dịch chuyển tỷ trọng |
| :--- | ---: | ---: | ---: | ---: | ---: |
{_impact_tbl(cic_res['impact_rows'])}

### LYCOS-IDS2017 Test (`367,500` dòng)
| Lớp | Test gốc (tỷ trọng) | Bị gắn cờ appendix (% lớp) | Unknown | Còn lại nếu loại (tỷ trọng mới) | Dịch chuyển tỷ trọng |
| :--- | ---: | ---: | ---: | ---: | ---: |
{_impact_tbl(lyc_res['impact_rows'])}

- **Tác động lên lớp thiểu số `Bot`**:
  - **LYCOS-IDS2017 `Bot` (`147` mẫu test)**: bị gắn cờ **`{lyc_bot_te['test_appendix_n']}`** mẫu (`{lyc_bot_te['test_appendix_pct_of_class']:.2f}%`), `unknown = {lyc_bot_te['test_unknown_n']}` → **KHÔNG ảnh hưởng, giữ nguyên `147/147` mẫu test** (và `0/588` trên tập train).
  - **CIC-IDS2017 `Bot` (`392` mẫu test)**: bị gắn cờ **`{cic_bot_te['test_appendix_n']}`** mẫu (`{cic_bot_te['test_appendix_pct_of_class']:.2f}%`), `unknown = {cic_bot_te['test_unknown_n']}` → **KHÔNG ảnh hưởng tập test (`392/392` giữ nguyên)**; tuy nhiên trên **tập train** có tới **`{cic_bot_tr['appendix_n']:,}/{cic_bot_tr['total_flows']:,}` (`{cic_bot_tr['appendix_pct_all']:.2f}%`)** mẫu `Bot` bị gắn cờ appendix.
  - **Rủi ro dịch chuyển thời gian CIC Bot (`CIC Bot time-shift`)**: 100% appendices của lớp `Bot` trên CIC-IDS2017 (`{cic_bot_tr['appendix_n']:,}/{cic_bot['appendix_n']:,}` luồng) tập trung hoàn toàn ở nửa đầu thời gian (train **46.55%** / test **0.00%**). Nếu mô hình học lối tắt nhận diện `Bot` dựa trên đặc trưng của các luồng appendix cực ngắn ở tập train, hiệu năng tổng quát hóa trên tập test (nơi 0% là appendix) có thể suy giảm mạnh; **đề xuất T10 (`SHOR-11`) giải thích rõ hiện tượng này khi báo cáo F1 lớp `Bot`**.

## 7. Tài nguyên, ngân sách đĩa & Hash bằng chứng
- RAM đỉnh (`PeakWorkingSetSize`): **{disk_and_ram['peak_ram_mb']} MiB**
- Dung lượng `data/processed/t09_aux/`: **{disk_and_ram['t09_aux_mb']} MiB**
- `data/raw` = **{disk_and_ram['data_raw_gb']} GB**, `data/processed` = **{disk_and_ram['data_processed_gb']} GB**, tổng = **{disk_and_ram['total_data_gb']} GB** (`<= 10 GB`: `{disk_and_ram['within_10gb_budget']}`)
- Dung lượng trống ổ `D:`: **{disk_and_ram['disk_free_gb']} GB** (`>= 20 GB`: `{disk_and_ram['above_20gb_floor']}`)
- **Hash bằng chứng**:
  - `results/T09/heuristic_config.json`: `{artifact_hashes['heuristic_config.json'][:8]}`
  - `results/T09/appendices_by_class.csv`: `{artifact_hashes['appendices_by_class.csv'][:8]}`
  - `results/T09/heuristic_variants_comparison.csv`: `{artifact_hashes['heuristic_variants_comparison.csv'][:8]}`
  - `results/T09/test_class_impact.csv`: `{artifact_hashes['test_class_impact.csv'][:8]}`
  - `data/processed/t09_aux/cic_appendices_flags.parquet`: `{cic_res['aux_sha256'][:8]}`
  - `data/processed/t09_aux/lycos_appendices_flags.parquet`: `{lyc_res['aux_sha256'][:8]}`

## 8. Chốt CHECKPOINT T09
- H1_primary được chốt làm định nghĩa chính cho T09/T15; H1_zero_data là sensitivity check ở T15; unknown (27,694 dòng CIC) giữ lại ở T15 kèm sensitivity check riêng
- Trường `selected_as_primary = "H1_primary_csv_tcp_teardown_v1"` và `sensitivity_variants = ["H1_zero_data", "H1_strict_zero_bytes", "H1_reversed_port"]` kèm lý do chốt đã được ghi vào `results/T09/heuristic_config.json` (`sha256={artifact_hashes['heuristic_config.json'][:8]}`).
- Đã ghi nhận rủi ro dịch chuyển thời gian `CIC Bot` (100% appendices ở nửa đầu thời gian, train 46.55% / test 0.00%) và chuyển giao yêu cầu phân tích ảnh hưởng lên F1 lớp `Bot` cho `SHOR-11` (`T10`).
"""
    rp = results_dir / "t09_report.md"
    rp.write_text(md, encoding="utf-8")
    return rp


def main() -> None:
    tmp_dir = PROJECT_ROOT / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)
    set_seed(SEED)

    results_dir = PROJECT_ROOT / "results" / "T09"
    aux_dir = PROJECT_ROOT / "data" / "processed" / "t09_aux"
    results_dir.mkdir(parents=True, exist_ok=True)
    aux_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    schema = json.loads((PROJECT_ROOT / "results" / "T05" / "feature_schema.json").read_text(encoding="utf-8"))

    # Load saved boundary_tie_rows.parquet (do NOT recompute)
    btie_path = PROJECT_ROOT / "data" / "processed" / "t08_split" / "boundary_tie_rows.parquet"
    btie_df = pd.read_parquet(btie_path, columns=["dataset", "row_id"])
    cic_btie_rids = set(btie_df.loc[btie_df["dataset"] == "CIC-IDS2017", "row_id"].tolist())
    lyc_btie_rids = set(btie_df.loc[btie_df["dataset"] == "LYCOS-IDS2017", "row_id"].tolist())
    del btie_df

    cfg_obj = build_heuristic_config()
    cfg_path = results_dir / "heuristic_config.json"
    cfg_path.write_text(json.dumps(cfg_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    cic_res = _evaluate_dataset(
        "CIC-IDS2017",
        schema["CIC-IDS2017"],
        PROJECT_ROOT / "data" / "processed" / "t08_split" / "cic_split_indices.parquet",
        cic_btie_rids,
        CIC_COLS,
        aux_dir / "cic_appendices_flags.parquet",
    )
    lyc_res = _evaluate_dataset(
        "LYCOS-IDS2017",
        schema["LYCOS-IDS2017"],
        PROJECT_ROOT / "data" / "processed" / "t08_split" / "lycos_split_indices.parquet",
        lyc_btie_rids,
        LYCOS_COLS,
        aux_dir / "lycos_appendices_flags.parquet",
    )

    # Write CSV outputs
    by_cls_path = results_dir / "appendices_by_class.csv"
    by_cls_fields = list(cic_res["by_class_rows"][0].keys())
    with by_cls_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=by_cls_fields)
        w.writeheader()
        for r in cic_res["by_class_rows"] + lyc_res["by_class_rows"]:
            w.writerow(r)

    var_path = results_dir / "heuristic_variants_comparison.csv"
    var_fields = list(cic_res["variant_rows"][0].keys())
    with var_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=var_fields)
        w.writeheader()
        for r in cic_res["variant_rows"] + lyc_res["variant_rows"]:
            w.writerow(r)

    imp_path = results_dir / "test_class_impact.csv"
    imp_fields = list(cic_res["impact_rows"][0].keys())
    with imp_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=imp_fields)
        w.writeheader()
        for r in cic_res["impact_rows"] + lyc_res["impact_rows"]:
            w.writerow(r)

    artifact_hashes = {
        "heuristic_config.json": sha256_file(cfg_path),
        "appendices_by_class.csv": sha256_file(by_cls_path),
        "heuristic_variants_comparison.csv": sha256_file(var_path),
        "test_class_impact.csv": sha256_file(imp_path),
    }

    raw_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data" / "raw") / (1024**3), 3)
    proc_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data" / "processed") / (1024**3), 3)
    total_gb = round(raw_gb + proc_gb, 3)
    aux_mb = round(get_dir_size_bytes(aux_dir) / (1024**2), 2)
    free_gb = get_free_gb()
    peak_ram_mb = get_peak_ram_mb()
    disk_and_ram = {
        "t09_aux_mb": aux_mb,
        "data_raw_gb": raw_gb,
        "data_processed_gb": proc_gb,
        "total_data_gb": total_gb,
        "within_10gb_budget": total_gb <= MAX_TOTAL_DATA_GB,
        "disk_free_gb": free_gb,
        "above_20gb_floor": free_gb >= MIN_FREE_DISK_GB,
        "peak_ram_mb": peak_ram_mb,
    }

    report_path = write_report(results_dir, cic_res, lyc_res, disk_and_ram, artifact_hashes)
    artifact_hashes["t09_report.md"] = sha256_file(report_path)
    dur_sec = round(time.perf_counter() - t0, 2)

    cic_ov = next(r for r in cic_res["by_class_rows"] if r["split"] == "overall" and r["class"] == "ALL")
    lyc_ov = next(r for r in lyc_res["by_class_rows"] if r["split"] == "overall" and r["class"] == "ALL")

    save_run_config(
        output_dir=results_dir,
        ticket="SHOR-10/T09",
        seed=SEED,
        params={
            "heuristic_id": cfg_obj["heuristic_id"],
            "max_total_packets": MAX_APPENDIX_PKTS,
            "max_total_payload_bytes": MAX_APPENDIX_BYTES,
            "well_known_port_max": WELL_KNOWN_PORT_MAX,
            "lycos_require_syn_zero": True,
            "cic_require_syn_zero": False,
            "strategy": "lightweight_flag_parquet_in_t09_aux_no_matrix_copy",
            "parquet_compression": "zstd",
        },
        extra={
            "duration_sec": dur_sec,
            "disk_and_ram": disk_and_ram,
            "cic_overall": cic_ov,
            "lycos_overall": lyc_ov,
            "aux_files": {
                "cic": {"path": cic_res["aux_path"], "sha256": cic_res["aux_sha256"], "size_bytes": cic_res["aux_size_bytes"]},
                "lycos": {"path": lyc_res["aux_path"], "sha256": lyc_res["aux_sha256"], "size_bytes": lyc_res["aux_size_bytes"]},
            },
            "artifact_hashes": artifact_hashes,
        },
    )

    print(
        json.dumps(
            {
                "duration_sec": dur_sec,
                "disk_and_ram": disk_and_ram,
                "cic_overall": cic_ov,
                "lycos_overall": lyc_ov,
                "aux_sha256": {
                    "cic": cic_res["aux_sha256"][:8],
                    "lycos": lyc_res["aux_sha256"][:8],
                },
                "artifact_sha256": {k: v[:8] for k, v in artifact_hashes.items()},
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
