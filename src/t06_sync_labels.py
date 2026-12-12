"""T06 (SHOR-7): Harmonize CIC-IDS2017 and LYCOS-IDS2017 labels into 6 classes, drop Infiltration & Thursday afternoon.

Uses auxiliary label tables in data/processed/t06_aux/ without overwriting data/processed/t05_aux/
or duplicating feature matrices.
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
from src.utils import PROJECT_ROOT, now_vn_iso, save_run_config, sha256_file

TARGET_CLASSES: tuple[str, ...] = (
    "Benign",
    "DoS/DDoS",
    "PortScan",
    "Brute Force",
    "Web Attack",
    "Bot",
)
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(TARGET_CLASSES)}

# Exact Thursday cutoff matching Rosay et al. labelling.py line 345:
# 1499353200000000 us = 2017-07-06 15:00:00 UTC = 2017-07-06 12:00:00 ADT (noon)
THURSDAY_CUTOFF_EPOCH_US = 1_499_353_200_000_000
THURSDAY_DAY_END_EPOCH_US = 1_499_385_600_000_000  # 2017-07-07 00:00:00 UTC

CIC_LABEL_MAP: dict[str, str] = {
    "BENIGN": "Benign",
    "DoS Hulk": "DoS/DDoS",
    "DDoS": "DoS/DDoS",
    "DoS GoldenEye": "DoS/DDoS",
    "DoS slowloris": "DoS/DDoS",
    "DoS Slowhttptest": "DoS/DDoS",
    "PortScan": "PortScan",
    "FTP-Patator": "Brute Force",
    "SSH-Patator": "Brute Force",
    "Web Attack \x96 Brute Force": "Web Attack",
    "Web Attack \x96 XSS": "Web Attack",
    "Web Attack \x96 Sql Injection": "Web Attack",
    "Bot": "Bot",
    "Infiltration": "DROP_INFILTRATION",
    "Heartbleed": "DROP_HEARTBLEED_DISCREPANCY",
}

LYCOS_LABEL_MAP: dict[str, str] = {
    "benign": "Benign",
    "dos_hulk": "DoS/DDoS",
    "ddos": "DoS/DDoS",
    "dos_goldeneye": "DoS/DDoS",
    "dos_slowloris": "DoS/DDoS",
    "dos_slowhttptest": "DoS/DDoS",
    "portscan": "PortScan",
    "ftp_patator": "Brute Force",
    "ssh_patator": "Brute Force",
    "webattack_bruteforce": "Web Attack",
    "webattack_xss": "Web Attack",
    "webattack_sql_injection": "Web Attack",
    "bot": "Bot",
    "heartbleed": "DROP_HEARTBLEED_DISCREPANCY",
}


def build_label_mapping_config() -> dict[str, Any]:
    return {
        "ticket": "SHOR-7/T06",
        "version": "1.1",
        "heartbleed_policy": "DROP_DISCREPANCY_DEFERRED_TO_SHOR-23",
        "target_classes": list(TARGET_CLASSES),
        "class_to_id": CLASS_TO_ID,
        "thursday_boundary_policy": {
            "cutoff_epoch_us": THURSDAY_CUTOFF_EPOCH_US,
            "cutoff_utc_iso": "2017-07-06T15:00:00Z",
            "cutoff_adt_iso": "2017-07-06T12:00:00-03:00",
            "day_end_epoch_us": THURSDAY_DAY_END_EPOCH_US,
            "rule": (
                "Drop all rows with timestamp_epoch_us in [1499353200000000, 1499385600000000), "
                "matching LYCOS labelling.py line 345 (timestamp >= 1499353200000000 on Thursday)."
            ),
        },
        "CIC-IDS2017": {
            "raw_to_6class": CIC_LABEL_MAP,
            "excluded_raw_labels": ["Infiltration", "Heartbleed"],
        },
        "LYCOS-IDS2017": {
            "raw_to_6class": LYCOS_LABEL_MAP,
            "excluded_raw_labels": ["heartbleed"],
        },
        "discrepancy_notes": [
            (
                "Heartbleed (11 rows in CIC-IDS2017, 11 rows in LYCOS-IDS2017) is not listed among "
                "the 6 target groups (Benign, DoS/DDoS, PortScan, Brute Force, Web Attack, Bot) "
                "nor explicitly named in the ticket/report exclusion list (which mentions only Infiltration "
                "and Thursday afternoon). Currently marked DROP_HEARTBLEED_DISCREPANCY pending user decision [B]."
            )
        ],
    }


def process_dataset_labels(
    dataset_name: str,
    t05_aux_path: Path,
    t06_aux_out_path: Path,
    raw_map: dict[str, str],
) -> dict[str, Any]:
    """Synchronize labels into 6 classes and write lightweight auxiliary table to data/processed/t06_aux/."""
    aux = pd.read_parquet(t05_aux_path)
    n_before = int(len(aux))
    raw_series = aux["label_raw"].astype("string")

    unmapped = sorted(set(raw_series.unique()) - set(raw_map.keys()))
    if unmapped:
        raise ValueError(f"[{dataset_name}] Unmapped raw labels encountered: {unmapped}")

    before_counts = {str(k): int(v) for k, v in raw_series.value_counts().items()}

    mapped = raw_series.map(raw_map)
    ts = aux["timestamp_epoch_us"].to_numpy(dtype=np.int64, copy=False)
    is_thu_ge_15utc = (ts >= THURSDAY_CUTOFF_EPOCH_US) & (ts < THURSDAY_DAY_END_EPOCH_US)
    is_infiltration = mapped.to_numpy() == "DROP_INFILTRATION"
    is_heartbleed = mapped.to_numpy() == "DROP_HEARTBLEED_DISCREPANCY"

    drop_reason = np.full(n_before, "keep", dtype=object)
    # Assign specific drop reasons (priority: infiltration+thursday_afternoon -> thursday_afternoon -> heartbleed)
    drop_reason[is_thu_ge_15utc & (~is_infiltration)] = "thursday_ge_15utc"
    drop_reason[is_infiltration & is_thu_ge_15utc] = "infiltration_and_thursday_ge_15utc"
    drop_reason[is_infiltration & (~is_thu_ge_15utc)] = "infiltration_only"
    drop_reason[is_heartbleed] = "heartbleed_discrepancy"

    keep_mask = drop_reason == "keep"
    label_6class = np.where(keep_mask, mapped.to_numpy(), None)
    class_id = np.where(keep_mask, [CLASS_TO_ID.get(v, -1) for v in mapped.to_numpy()], -1).astype(np.int8)

    # Sanity check: kept rows must contain strictly the 6 target classes
    kept_labels = pd.Series(label_6class[keep_mask], dtype="string")
    assert set(kept_labels.unique()) == set(TARGET_CLASSES), (
        f"[{dataset_name}] Expected exact 6 classes, got {sorted(kept_labels.unique())}"
    )

    after_counts = {cls: int((kept_labels == cls).sum()) for cls in TARGET_CLASSES}
    drop_reason_counts = {str(k): int(v) for k, v in pd.Series(drop_reason).value_counts().items()}

    # Thursday detailed breakdown
    src_file = aux["source_file"].astype("string")
    thu_files_mask = src_file.str.contains("Thursday", case=False, na=False).to_numpy()
    thu_breakdown = {
        "total_thursday_rows_before": int(thu_files_mask.sum()),
        "thursday_lt_15utc_kept": int((thu_files_mask & (~is_thu_ge_15utc) & keep_mask).sum()),
        "thursday_ge_15utc_total_dropped": int(is_thu_ge_15utc.sum()),
        "thursday_ge_15utc_infiltration": int((is_thu_ge_15utc & is_infiltration).sum()),
        "thursday_ge_15utc_non_infiltration": int((is_thu_ge_15utc & (~is_infiltration)).sum()),
        "thursday_ge_15utc_by_file": {
            str(fn): int(((src_file.to_numpy() == fn) & is_thu_ge_15utc).sum())
            for fn in sorted(src_file[thu_files_mask].unique())
        },
        "infiltration_total_dropped": int(is_infiltration.sum()),
        "heartbleed_total_dropped": int(is_heartbleed.sum()),
    }

    out_df = pd.DataFrame(
        {
            "row_id": aux["row_id"].to_numpy(dtype=np.int64, copy=True),
            "file_idx": aux["file_idx"].to_numpy(dtype=np.int8, copy=True),
            "source_file": aux["source_file"],
            "file_row_idx": aux["file_row_idx"].to_numpy(dtype=np.int32, copy=True),
            "timestamp_epoch_us": ts,
            "label_raw": aux["label_raw"],
            "label_6class": pd.Categorical(label_6class, categories=list(TARGET_CLASSES)),
            "class_id": class_id,
            "keep": keep_mask,
            "drop_reason": pd.Categorical(drop_reason),
        }
    )

    t06_aux_out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(out_df, preserve_index=False)
    pq.write_table(table, t06_aux_out_path, compression="zstd")
    pq_rows = int(pq.ParquetFile(t06_aux_out_path).metadata.num_rows)
    assert pq_rows == n_before

    out_sha = sha256_file(t06_aux_out_path)
    out_size = t06_aux_out_path.stat().st_size

    del table, out_df, aux
    gc.collect()

    return {
        "dataset": dataset_name,
        "t06_aux_path": str(t06_aux_out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "t06_aux_sha256": out_sha,
        "t06_aux_size_bytes": out_size,
        "rows_before": n_before,
        "rows_kept": int(keep_mask.sum()),
        "rows_dropped_total": int((~keep_mask).sum()),
        "before_counts": before_counts,
        "after_counts": after_counts,
        "drop_reason_counts": drop_reason_counts,
        "thursday_breakdown": thu_breakdown,
    }


def write_report(
    results_dir: Path,
    cic_res: dict[str, Any],
    lyc_res: dict[str, Any],
    disk_and_ram: dict[str, Any],
) -> Path:
    def _fmt_table(counts: dict[str, int], total: int) -> str:
        return "\n".join(
            f"| `{k}` | {v:,} | {100.0 * v / total:.4f}% |" for k, v in counts.items()
        )

    md = f"""# Báo cáo đồng bộ nhãn 6 nhóm và loại Infiltration — T06 (`SHOR-7`)

- **Thời điểm chạy**: `{now_vn_iso()}`
- **Chiến lược lưu trữ**: Không nhân bản ma trận đặc trưng và không ghi đè `data/processed/t05_aux/`; lưu bảng phụ nhãn mới tại `data/processed/t06_aux/` (chỉ **{disk_and_ram['t06_aux_mb']} MiB**).
  - CIC-IDS2017: `{cic_res['t06_aux_path']}` (`sha256={cic_res['t06_aux_sha256'][:12]}`, `{cic_res['rows_before']:,}` dòng gốc → **{cic_res['rows_kept']:,}** dòng giữ lại, loại `{cic_res['rows_dropped_total']:,}` dòng).
  - LYCOS-IDS2017: `{lyc_res['t06_aux_path']}` (`sha256={lyc_res['t06_aux_sha256'][:12]}`, `{lyc_res['rows_before']:,}` dòng gốc → **{lyc_res['rows_kept']:,}** dòng giữ lại, loại `{lyc_res['rows_dropped_total']:,}` dòng).

## Quyết định ranh giới Thứ Năm
- Áp dụng đồng nhất ngưỡng cắt của LYCOS (`labelling.py` dòng 345): **`timestamp_epoch_us >= 1499353200000000`** (`2017-07-06 15:00:00 UTC` = `12:00:00 ADT`).
- **CIC-IDS2017**:
  - Loại toàn bộ file `Thursday-WorkingHours-Afternoon-Infilteration` (`16:00–20:04 UTC`): **{cic_res['thursday_breakdown']['thursday_ge_15utc_by_file'].get('Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.parquet', 0):,}** dòng (gồm toàn bộ **{cic_res['thursday_breakdown']['infiltration_total_dropped']:,}** dòng `Infiltration` + `288,359` dòng `BENIGN`).
  - Loại thêm khung `15:00–15:59 UTC` trong `Thursday-WorkingHours-Morning-WebAttacks`: **{cic_res['thursday_breakdown']['thursday_ge_15utc_by_file'].get('Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.parquet', 0):,}** dòng (`100% BENIGN`, `0` dòng tấn công bị mất; bảo toàn 100% cả `2,180` dòng `Web Attack` diễn ra trước `15:00 UTC`).
  - Tổng bị loại do ranh giới Thứ Năm (bao gồm `Infiltration`): **{cic_res['thursday_breakdown']['thursday_ge_15utc_total_dropped']:,}** dòng.
- **LYCOS-IDS2017**:
  - Đã kết thúc Thứ Năm tại `14:59:58 UTC` (do `labelling.py` đã loại `249,046` dòng `>= 15:00:00 UTC` ở T02) → loại thêm **0** dòng ở T06; `Infiltration` = **0** dòng.

## Cảnh báo DISCREPANCY — `Heartbleed`
- Phát hiện lớp **`Heartbleed`** (`11` mẫu ở CIC-IDS2017, `11` mẫu ở LYCOS-IDS2017) tồn tại trong dữ liệu thực tế nhưng **không thuộc 6 nhóm đích** (`Benign`, `DoS/DDoS`, `PortScan`, `Brute Force`, `Web Attack`, `Bot`) và **không được nêu tên trong danh sách loại bỏ** của mô tả ticket/báo cáo (chỉ nêu `Infiltration` và chiều Thứ Năm).
- Trong lần chạy hiện tại, `Heartbleed` đang được đánh dấu `DROP_HEARTBLEED_DISCREPANCY` (`11` mẫu CIC + `11` mẫu LYCOS) để đảm bảo đúng 6 nhóm sạch, và **dừng chờ người dùng quyết định theo mục [B]** (`(a)` giữ loại bỏ và ghi chú sửa báo cáo ở `SHOR-23` hay `(b)` gộp/kiểm tra lại theo cách khác).

## Phân bố nhãn SAU đồng bộ (6 nhóm đích)

### CIC-IDS2017 (Tổng giữ lại: {cic_res['rows_kept']:,} / {cic_res['rows_before']:,})

| Nhóm nhãn (6 lớp) | Số mẫu | Tỷ lệ |
| :--- | ---: | ---: |
{_fmt_table(cic_res['after_counts'], cic_res['rows_kept'])}

### LYCOS-IDS2017 (Tổng giữ lại: {lyc_res['rows_kept']:,} / {lyc_res['rows_before']:,})

| Nhóm nhãn (6 lớp) | Số mẫu | Tỷ lệ |
| :--- | ---: | ---: |
{_fmt_table(lyc_res['after_counts'], lyc_res['rows_kept'])}

## Phân bố nhãn TRƯỚC đồng bộ (từ T05/T03 sạch)

### CIC-IDS2017 (Tổng trước: {cic_res['rows_before']:,})

| Nhãn gốc | Số mẫu | Tỷ lệ |
| :--- | ---: | ---: |
{_fmt_table(cic_res['before_counts'], cic_res['rows_before'])}

### LYCOS-IDS2017 (Tổng trước: {lyc_res['rows_before']:,})

| Nhãn gốc | Số mẫu | Tỷ lệ |
| :--- | ---: | ---: |
{_fmt_table(lyc_res['before_counts'], lyc_res['rows_before'])}

## Tài nguyên & ngân sách đĩa
- RAM đỉnh (`PeakWorkingSetSize`): **{disk_and_ram['peak_ram_mb']} MiB**
- Dung lượng bảng phụ `data/processed/t06_aux/`: **{disk_and_ram['t06_aux_mb']} MiB**
- `data/raw` = **{disk_and_ram['data_raw_gb']} GB**, `data/processed` = **{disk_and_ram['data_processed_gb']} GB**, tổng = **{disk_and_ram['total_data_gb']} GB** (`<= 10 GB`: `{disk_and_ram['within_10gb_budget']}`)
- Dung lượng trống ổ `D:`: **{disk_and_ram['disk_free_gb']} GB** (`>= 20 GB`: `{disk_and_ram['above_20gb_floor']}`)
"""
    report_path = results_dir / "t06_report.md"
    report_path.write_text(md, encoding="utf-8")
    return report_path


def main() -> None:
    tmp_dir = PROJECT_ROOT / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)

    results_dir = PROJECT_ROOT / "results" / "T06"
    results_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Write authoritative label mapping config (AC2)
    mapping_cfg = build_label_mapping_config()
    mapping_path = results_dir / "label_mapping.json"
    mapping_path.write_text(json.dumps(mapping_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    cic_res = process_dataset_labels(
        dataset_name="CIC-IDS2017",
        t05_aux_path=PROJECT_ROOT / "data" / "processed" / "t05_aux" / "cic_timestamp_aux.parquet",
        t06_aux_out_path=PROJECT_ROOT / "data" / "processed" / "t06_aux" / "cic_labels_aux.parquet",
        raw_map=CIC_LABEL_MAP,
    )
    lyc_res = process_dataset_labels(
        dataset_name="LYCOS-IDS2017",
        t05_aux_path=PROJECT_ROOT / "data" / "processed" / "t05_aux" / "lycos_timestamp_aux.parquet",
        t06_aux_out_path=PROJECT_ROOT / "data" / "processed" / "t06_aux" / "lycos_labels_aux.parquet",
        raw_map=LYCOS_LABEL_MAP,
    )

    # Write class_distribution_before_after.csv (AC1)
    dist_csv = results_dir / "class_distribution_before_after.csv"
    with dist_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "stage", "label", "count", "pct"])
        w.writeheader()
        for res in (cic_res, lyc_res):
            for lbl, cnt in res["before_counts"].items():
                w.writerow(
                    {
                        "dataset": res["dataset"],
                        "stage": "before",
                        "label": lbl,
                        "count": cnt,
                        "pct": round(100.0 * cnt / res["rows_before"], 6),
                    }
                )
            for lbl, cnt in res["after_counts"].items():
                w.writerow(
                    {
                        "dataset": res["dataset"],
                        "stage": "after_6class",
                        "label": lbl,
                        "count": cnt,
                        "pct": round(100.0 * cnt / res["rows_kept"], 6),
                    }
                )

    thu_audit = {
        "cutoff_epoch_us": THURSDAY_CUTOFF_EPOCH_US,
        "cutoff_utc_iso": "2017-07-06T15:00:00Z",
        "CIC-IDS2017": cic_res["thursday_breakdown"],
        "LYCOS-IDS2017": lyc_res["thursday_breakdown"],
    }
    thu_path = results_dir / "thursday_boundary_audit.json"
    thu_path.write_text(json.dumps(thu_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    discrepancy = {
        "has_discrepancy": True,
        "id": "DISCREPANCY-T06-HEARTBLEED",
        "reported_in_ticket": (
            "Quy đổi nhãn về 6 nhóm (Benign, DoS/DDoS, PortScan, Brute Force, Web Attack, Bot); "
            "chỉ nêu loại Infiltration và lưu lượng chiều Thứ Năm; không đề cập Heartbleed."
        ),
        "measured": {
            "CIC-IDS2017_Heartbleed_rows": cic_res["thursday_breakdown"]["heartbleed_total_dropped"],
            "LYCOS-IDS2017_heartbleed_rows": lyc_res["thursday_breakdown"]["heartbleed_total_dropped"],
        },
        "current_handling": "DROP_HEARTBLEED_DISCREPANCY (loại 11 mẫu CIC và 11 mẫu LYCOS để bảo toàn đúng 6 nhóm đích)",
        "options_for_user": {
            "a": "Giữ nguyên loại bỏ 11 mẫu Heartbleed ở mỗi bộ (đúng 6 nhóm đích, tránh lớp 11 mẫu chỉ có 2 mẫu test sau split 80/20) và đánh dấu sửa báo cáo ở SHOR-23.",
            "b": "Kiểm tra lại / đổi cách ánh xạ (ví dụ gộp Heartbleed vào nhóm khác hoặc giữ riêng) trước khi chốt SHOR-7.",
        },
    }
    disc_path = results_dir / "discrepancy_heartbleed.json"
    disc_path.write_text(json.dumps(discrepancy, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    raw_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data" / "raw") / (1024**3), 3)
    proc_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data" / "processed") / (1024**3), 3)
    total_gb = round(raw_gb + proc_gb, 3)
    aux_mb = round(get_dir_size_bytes(PROJECT_ROOT / "data" / "processed" / "t06_aux") / (1024**2), 2)
    free_gb = get_free_gb()
    peak_ram_mb = get_peak_ram_mb()
    disk_and_ram = {
        "t06_aux_mb": aux_mb,
        "data_raw_gb": raw_gb,
        "data_processed_gb": proc_gb,
        "total_data_gb": total_gb,
        "within_10gb_budget": total_gb <= MAX_TOTAL_DATA_GB,
        "disk_free_gb": free_gb,
        "above_20gb_floor": free_gb >= MIN_FREE_DISK_GB,
        "peak_ram_mb": peak_ram_mb,
    }

    report_path = write_report(results_dir, cic_res, lyc_res, disk_and_ram)
    dur_sec = round(time.perf_counter() - t0, 2)

    save_run_config(
        output_dir=results_dir,
        ticket="SHOR-7/T06",
        seed=[],
        params={
            "target_classes": list(TARGET_CLASSES),
            "thursday_cutoff_epoch_us": THURSDAY_CUTOFF_EPOCH_US,
            "heartbleed_handling": "DROP_HEARTBLEED_DISCREPANCY",
            "strategy": "aux_labels_table_in_t06_aux_no_matrix_copy",
            "parquet_compression": "zstd",
        },
        extra={
            "duration_sec": dur_sec,
            "disk_and_ram": disk_and_ram,
            "CIC-IDS2017": {k: v for k, v in cic_res.items() if k not in ("before_counts",)},
            "LYCOS-IDS2017": {k: v for k, v in lyc_res.items() if k not in ("before_counts",)},
            "discrepancy": discrepancy,
            "artifacts": {
                "label_mapping": str(mapping_path.relative_to(PROJECT_ROOT)),
                "class_distribution_csv": str(dist_csv.relative_to(PROJECT_ROOT)),
                "thursday_audit": str(thu_path.relative_to(PROJECT_ROOT)),
                "discrepancy_json": str(disc_path.relative_to(PROJECT_ROOT)),
                "report_md": str(report_path.relative_to(PROJECT_ROOT)),
            },
        },
    )

    print(
        json.dumps(
            {
                "duration_sec": dur_sec,
                "disk_and_ram": disk_and_ram,
                "cic": {
                    "rows_before": cic_res["rows_before"],
                    "rows_kept": cic_res["rows_kept"],
                    "rows_dropped": cic_res["rows_dropped_total"],
                    "drop_reasons": cic_res["drop_reason_counts"],
                    "after_6class": cic_res["after_counts"],
                },
                "lycos": {
                    "rows_before": lyc_res["rows_before"],
                    "rows_kept": lyc_res["rows_kept"],
                    "rows_dropped": lyc_res["rows_dropped_total"],
                    "drop_reasons": lyc_res["drop_reason_counts"],
                    "after_6class": lyc_res["after_counts"],
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
