"""T08 (SHOR-9): Intra-class Chronological 80/20 split + 5-Fold StratifiedKFold reference + leakage audit.

Stores lightweight row-index Parquet tables under data/processed/t08_split/ without duplicating
feature matrices or modifying t05_aux/, t06_aux/, or t07_aux/.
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
from sklearn.model_selection import StratifiedKFold

from src.t03_clean import (
    MAX_TOTAL_DATA_GB,
    MIN_FREE_DISK_GB,
    get_dir_size_bytes,
    get_free_gb,
    get_peak_ram_mb,
)
from src.t06_sync_labels import TARGET_CLASSES
from src.utils import PROJECT_ROOT, now_vn_iso, save_run_config, set_seed, sha256_file

PRIMARY_TRAIN_FRAC = 0.80
CV5_SEED = 42
CV5_N_SPLITS = 5


def build_dataset_split(
    dataset_name: str,
    t06_aux_path: Path,
    out_split_path: Path,
) -> dict[str, Any]:
    """Build Intra-class Chronological 80/20 split and 5-Fold StratifiedKFold on kept 6-class rows."""
    aux = pd.read_parquet(t06_aux_path)
    kept = aux.loc[aux["keep"]].copy()
    del aux
    gc.collect()

    # Guard: strictly 6 classes, zero Heartbleed, zero duplicate row_ids
    hb_cnt = int(kept["label_raw"].astype(str).str.contains("heartbleed", case=False, na=False).sum())
    if hb_cnt > 0:
        raise RuntimeError(f"[{dataset_name}] Heartbleed leaked into kept rows: {hb_cnt}")
    present_classes = set(kept["label_6class"].astype(str).unique())
    if present_classes != set(TARGET_CLASSES):
        raise RuntimeError(f"[{dataset_name}] Expected exact 6 classes, got {sorted(present_classes)}")
    if not kept["row_id"].is_unique:
        raise RuntimeError(f"[{dataset_name}] Duplicate row_id in kept rows")

    # Sort deterministically by row_id before assigning splits
    kept = kept.sort_values("row_id", kind="mergesort").reset_index(drop=True)
    n_total = int(len(kept))

    # 1. Intra-class Chronological 80/20 split (primary)
    chrono_split = np.full(n_total, "", dtype=object)
    per_class_rows: list[dict[str, Any]] = []
    boundary_tie_pos_list: list[np.ndarray] = []

    ts_arr = kept["timestamp_epoch_us"].to_numpy(dtype=np.int64, copy=False)
    rid_arr = kept["row_id"].to_numpy(dtype=np.int64, copy=False)
    lbl_arr = kept["label_6class"].astype(str).to_numpy()

    for cls_name in TARGET_CLASSES:
        cls_pos = np.flatnonzero(lbl_arr == cls_name)
        n_cls = int(len(cls_pos))
        # Deterministic lexicographical sort by (timestamp_epoch_us, row_id)
        order = np.lexsort((rid_arr[cls_pos], ts_arr[cls_pos]))
        sorted_pos = cls_pos[order]

        cut = int(np.floor(PRIMARY_TRAIN_FRAC * n_cls))
        train_pos = sorted_pos[:cut]
        test_pos = sorted_pos[cut:]

        chrono_split[train_pos] = "train"
        chrono_split[test_pos] = "test"

        max_train_ts = int(ts_arr[train_pos].max())
        min_test_ts = int(ts_arr[test_pos].min())
        min_train_ts = int(ts_arr[train_pos].min())
        max_test_ts = int(ts_arr[test_pos].max())

        assert max_train_ts <= min_test_ts, (
            f"[{dataset_name}:{cls_name}] Temporal leakage: max_train={max_train_ts} > min_test={min_test_ts}"
        )

        # Boundary tie check (rows sharing exact cutoff timestamp)
        is_tie = max_train_ts == min_test_ts
        tie_train = int((ts_arr[train_pos] == max_train_ts).sum()) if is_tie else 0
        tie_test = int((ts_arr[test_pos] == min_test_ts).sum()) if is_tie else 0
        if is_tie:
            tie_train_pos = train_pos[ts_arr[train_pos] == max_train_ts]
            tie_test_pos = test_pos[ts_arr[test_pos] == min_test_ts]
            boundary_tie_pos_list.append(np.concatenate([tie_train_pos, tie_test_pos]))

        per_class_rows.append(
            {
                "dataset": dataset_name,
                "class": cls_name,
                "total": n_cls,
                "train_n": int(len(train_pos)),
                "test_n": int(len(test_pos)),
                "train_pct": round(100.0 * len(train_pos) / n_cls, 4),
                "test_pct": round(100.0 * len(test_pos) / n_cls, 4),
                "min_train_utc": str(pd.to_datetime(min_train_ts, unit="us")),
                "max_train_utc": str(pd.to_datetime(max_train_ts, unit="us")),
                "min_test_utc": str(pd.to_datetime(min_test_ts, unit="us")),
                "max_test_utc": str(pd.to_datetime(max_test_ts, unit="us")),
                "max_train_epoch_us": max_train_ts,
                "min_test_epoch_us": min_test_ts,
                "gap_sec": round((min_test_ts - max_train_ts) / 1e6, 3),
                "max_train_le_min_test": max_train_ts <= min_test_ts,
                "strict_lt": max_train_ts < min_test_ts,
                "boundary_tie_train": tie_train,
                "boundary_tie_test": tie_test,
            }
        )

    assert (chrono_split != "").all()

    # Disjointness / zero-overlap audit
    train_mask = chrono_split == "train"
    test_mask = chrono_split == "test"
    train_rids = set(rid_arr[train_mask].tolist())
    test_rids = set(rid_arr[test_mask].tolist())
    rid_overlap = len(train_rids & test_rids)
    assert rid_overlap == 0, f"[{dataset_name}] row_id overlap={rid_overlap}"

    fidx_arr = kept["file_idx"].to_numpy(dtype=np.int8, copy=False)
    frow_arr = kept["file_row_idx"].to_numpy(dtype=np.int32, copy=False)
    train_pairs = set(zip(fidx_arr[train_mask].tolist(), frow_arr[train_mask].tolist()))
    test_pairs = set(zip(fidx_arr[test_mask].tolist(), frow_arr[test_mask].tolist()))
    pair_overlap = len(train_pairs & test_pairs)
    assert pair_overlap == 0, f"[{dataset_name}] (file_idx, file_row_idx) overlap={pair_overlap}"
    del train_rids, test_rids, train_pairs, test_pairs

    # 2. 5-Fold StratifiedKFold (counterpart/reference only)
    skf = StratifiedKFold(n_splits=CV5_N_SPLITS, shuffle=True, random_state=CV5_SEED)
    cv5_fold = np.full(n_total, -1, dtype=np.int8)
    y_ids = kept["class_id"].to_numpy(dtype=np.int8, copy=False)
    for fold_idx, (_, val_idx) in enumerate(skf.split(np.zeros(n_total, dtype=np.int8), y_ids)):
        cv5_fold[val_idx] = fold_idx
    assert (cv5_fold >= 0).all() and (cv5_fold < CV5_N_SPLITS).all()

    cv5_rows: list[dict[str, Any]] = []
    for fold_idx in range(CV5_N_SPLITS):
        fmask = cv5_fold == fold_idx
        for cls_name in TARGET_CLASSES:
            cv5_rows.append(
                {
                    "dataset": dataset_name,
                    "fold": fold_idx,
                    "class": cls_name,
                    "val_n": int((fmask & (lbl_arr == cls_name)).sum()),
                }
            )

    # 3. Write lightweight index Parquet
    out_df = pd.DataFrame(
        {
            "row_id": rid_arr,
            "file_idx": fidx_arr,
            "file_row_idx": frow_arr,
            "timestamp_epoch_us": ts_arr,
            "class_id": y_ids,
            "label_6class": kept["label_6class"],
            "chrono_split": pd.Categorical(chrono_split, categories=["train", "test"]),
            "cv5_fold": cv5_fold,
        }
    )
    out_split_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), out_split_path, compression="zstd")
    pq_rows = int(pq.ParquetFile(out_split_path).metadata.num_rows)
    assert pq_rows == n_total

    out_sha = sha256_file(out_split_path)
    out_size = out_split_path.stat().st_size

    # Extract lightweight boundary-tie index DataFrame (no feature matrix duplication)
    if boundary_tie_pos_list:
        tie_pos = np.sort(np.concatenate(boundary_tie_pos_list))
        tie_df = pd.DataFrame(
            {
                "dataset": pd.Series([dataset_name] * len(tie_pos), dtype="string"),
                "row_id": rid_arr[tie_pos],
                "file_idx": fidx_arr[tie_pos],
                "file_row_idx": frow_arr[tie_pos],
                "timestamp_epoch_us": ts_arr[tie_pos],
                "class_id": y_ids[tie_pos],
                "label_6class": kept["label_6class"].iloc[tie_pos].reset_index(drop=True),
                "chrono_split": pd.Categorical(chrono_split[tie_pos], categories=["train", "test"]),
            }
        )
    else:
        tie_df = pd.DataFrame(
            {
                "dataset": pd.Series([], dtype="string"),
                "row_id": np.array([], dtype=np.int64),
                "file_idx": np.array([], dtype=np.int8),
                "file_row_idx": np.array([], dtype=np.int32),
                "timestamp_epoch_us": np.array([], dtype=np.int64),
                "class_id": np.array([], dtype=np.int8),
                "label_6class": pd.Categorical([], categories=TARGET_CLASSES),
                "chrono_split": pd.Categorical([], categories=["train", "test"]),
            }
        )

    del out_df, kept
    gc.collect()

    return {
        "dataset": dataset_name,
        "split_path": str(out_split_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "split_sha256": out_sha,
        "split_size_bytes": out_size,
        "total_rows": n_total,
        "train_total": int(train_mask.sum()),
        "test_total": int(test_mask.sum()),
        "row_id_overlap": rid_overlap,
        "file_row_pair_overlap": pair_overlap,
        "all_classes_temporal_valid": all(r["max_train_le_min_test"] for r in per_class_rows),
        "minority_test_counts": {
            r["class"]: r["test_n"] for r in per_class_rows if r["class"] in ("Bot", "Web Attack", "Brute Force")
        },
        "per_class_rows": per_class_rows,
        "cv5_rows": cv5_rows,
        "boundary_tie_df": tie_df,
    }


def write_report(
    results_dir: Path,
    cic_res: dict[str, Any],
    lyc_res: dict[str, Any],
    boundary_tie_meta: dict[str, Any],
    disk_and_ram: dict[str, Any],
) -> Path:
    def _tbl(rows: list[dict[str, Any]]) -> str:
        return "\n".join(
            f"| `{r['class']}` | {r['total']:,} | {r['train_n']:,} | **{r['test_n']:,}** | "
            f"`{r['max_train_utc']}` | `{r['min_test_utc']}` | {r['gap_sec']:,.1f}s | "
            f"`{r['max_train_le_min_test']}` | {r['boundary_tie_train']:,} / {r['boundary_tie_test']:,} |"
            for r in rows
        )

    md = f"""# Báo cáo chia dữ liệu theo thời gian và kiểm tra rò rỉ — T08 (`SHOR-9`)

- **Thời điểm chạy**: `{now_vn_iso()}`
- **Quy ước chia tập (đã chốt CHECKPOINT)**:
  - **Split chính**: Intra-class Chronological Split **80/20** (sắp xếp tăng dần ổn định theo `(timestamp_epoch_us, row_id)` từng lớp trong 6 nhóm sạch sau T06, `cut = floor(0.8 * n_class)`).
  - **Split đối chứng**: 5-Fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` lưu cùng bảng chỉ mục (`cv5_fold ∈ 0..4`, chỉ dùng đối chứng).
- **Chiến lược lưu trữ (không nhân bản ma trận)**: chỉ lưu bảng chỉ mục tại `data/processed/t08_split/` (tổng chỉ **{disk_and_ram['t08_split_mb']} MiB**), không chạm `t05_aux/`, `t06_aux/`, `t07_aux/`.
  - CIC-IDS2017: `{cic_res['split_path']}` (`sha256={cic_res['split_sha256'][:12]}`, train={cic_res['train_total']:,}, test={cic_res['test_total']:,}).
  - LYCOS-IDS2017: `{lyc_res['split_path']}` (`sha256={lyc_res['split_sha256'][:12]}`, train={lyc_res['train_total']:,}, test={lyc_res['test_total']:,}).
  - Danh sách chỉ mục các luồng cùng phút biên (`boundary_tie`): `{boundary_tie_meta['path']}` (`sha256={boundary_tie_meta['sha256']}`, rút gọn `{boundary_tie_meta['sha256'][:8]}`, tổng **{boundary_tie_meta['total_rows']:,}** dòng = {boundary_tie_meta['train_rows']:,} train + {boundary_tie_meta['test_rows']:,} test trên CIC; 0 dòng trên LYCOS; kích thước {boundary_tie_meta['size_kb']} KiB).

## Kiểm tra chống rò rỉ (Leakage Audit)
- **Trùng `row_id` giữa train và test**: CIC = **{cic_res['row_id_overlap']}**, LYCOS = **{lyc_res['row_id_overlap']}** (PASS).
- **Trùng cặp `(file_idx, file_row_idx)`**: CIC = **{cic_res['file_row_pair_overlap']}**, LYCOS = **{lyc_res['file_row_pair_overlap']}** (PASS).
- **`max(Timestamp train) <= min(Timestamp test)` trên mọi lớp (6/6)**: CIC = **`{cic_res['all_classes_temporal_valid']}`**, LYCOS = **`{lyc_res['all_classes_temporal_valid']}`** (PASS).
- **Cảnh báo lớp thiểu số ở tập test & đề xuất đánh giá**:
  - **CIC-IDS2017**: `Bot` = **{cic_res['minority_test_counts']['Bot']:,}** mẫu test, `Web Attack` = **{cic_res['minority_test_counts']['Web Attack']:,}** mẫu test, `Brute Force` = **{cic_res['minority_test_counts']['Brute Force']:,}** mẫu test.
  - **LYCOS-IDS2017**: `Bot` = **{lyc_res['minority_test_counts']['Bot']:,}** mẫu test, `Web Attack` = **{lyc_res['minority_test_counts']['Web Attack']:,}** mẫu test, `Brute Force` = **{lyc_res['minority_test_counts']['Brute Force']:,}** mẫu test.
  - **Rủi ro lớp thiểu số (`LYCOS Bot = 147` mẫu test)**: Lớp `Bot` trên LYCOS chỉ còn **147** mẫu ở tập test nên ước lượng điểm F1 dễ có phương sai lớn; **đề xuất ở T10 (`SHOR-11`) và các ticket đánh giá báo cáo confidence interval (khoảng tin cậy 95% bằng bootstrap) cho F1 lớp `Bot` thay vì chỉ báo cáo ước lượng điểm**.

## Bảng chi tiết Intra-class Chronological 80/20 — CIC-IDS2017 ({cic_res['total_rows']:,} dòng)

| Lớp | Tổng | Train (80%) | Test (20%) | `max(Timestamp train)` (UTC) | `min(Timestamp test)` (UTC) | Khoảng cách | `max<=min` | Trùng biên (train/test) |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: | :--- | ---: |
{_tbl(cic_res['per_class_rows'])}

## Bảng chi tiết Intra-class Chronological 80/20 — LYCOS-IDS2017 ({lyc_res['total_rows']:,} dòng)

| Lớp | Tổng | Train (80%) | Test (20%) | `max(Timestamp train)` (UTC) | `min(Timestamp test)` (UTC) | Khoảng cách | `max<=min` | Trùng biên (train/test) |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: | :--- | ---: |
{_tbl(lyc_res['per_class_rows'])}

## Ghi chú về trùng mốc thời gian biên (`boundary_tie`) và chốt CHECKPOINT
- CIC có boundary_tie do Timestamp độ phân giải 1 phút; đã thỏa max(train) <= min(test) nhưng không strict <; sẽ báo cáo sensitivity check ở T10/T11 (loại luồng cùng phút biên) để đánh giá ảnh hưởng rò rỉ tinh vi
- Danh sách `row_id` các luồng cùng phút biên đã được lưu chỉ mục (không nhân bản ma trận) tại `{boundary_tie_meta['path']}` (`sha256={boundary_tie_meta['sha256']}`, `{boundary_tie_meta['total_rows']:,}` dòng trên CIC, `0` dòng trên LYCOS) để các bước sensitivity check sau dùng trực tiếp, không tính lại.
- Trên **LYCOS-IDS2017**, `timestamp` có độ phân giải **1 microsecond**, tách nghiêm ngặt `max(train) < min(test)` trên cả 6/6 lớp (`0` dòng trùng biên).
- **Quyết định CHECKPOINT**: Người dùng đã duyệt giữ nguyên phân chia `floor(0.8 * n_class)` cho cả hai bộ dữ liệu, chấp nhận `LYCOS Bot = 147` mẫu test và `boundary_tie` trên CIC thỏa `max(train) <= min(test)`.

## Tài nguyên & ngân sách đĩa
- RAM đỉnh (`PeakWorkingSetSize`): **{disk_and_ram['peak_ram_mb']} MiB**
- Dung lượng `data/processed/t08_split/`: **{disk_and_ram['t08_split_mb']} MiB**
- `data/raw` = **{disk_and_ram['data_raw_gb']} GB**, `data/processed` = **{disk_and_ram['data_processed_gb']} GB**, tổng = **{disk_and_ram['total_data_gb']} GB** (`<= 10 GB`: `{disk_and_ram['within_10gb_budget']}`)
- Dung lượng trống ổ `D:`: **{disk_and_ram['disk_free_gb']} GB** (`>= 20 GB`: `{disk_and_ram['above_20gb_floor']}`)
"""
    rp = results_dir / "t08_report.md"
    rp.write_text(md, encoding="utf-8")
    return rp


def main() -> None:
    tmp_dir = PROJECT_ROOT / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)
    set_seed(CV5_SEED)

    results_dir = PROJECT_ROOT / "results" / "T08"
    split_dir = PROJECT_ROOT / "data" / "processed" / "t08_split"
    results_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    cic_res = build_dataset_split(
        "CIC-IDS2017",
        PROJECT_ROOT / "data" / "processed" / "t06_aux" / "cic_labels_aux.parquet",
        split_dir / "cic_split_indices.parquet",
    )
    lyc_res = build_dataset_split(
        "LYCOS-IDS2017",
        PROJECT_ROOT / "data" / "processed" / "t06_aux" / "lycos_labels_aux.parquet",
        split_dir / "lycos_split_indices.parquet",
    )

    # Write split_summary.csv
    summary_csv = results_dir / "split_summary.csv"
    s_fields = [
        "dataset",
        "class",
        "total",
        "train_n",
        "test_n",
        "train_pct",
        "test_pct",
        "min_train_utc",
        "max_train_utc",
        "min_test_utc",
        "max_test_utc",
        "max_train_epoch_us",
        "min_test_epoch_us",
        "gap_sec",
        "max_train_le_min_test",
        "strict_lt",
        "boundary_tie_train",
        "boundary_tie_test",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=s_fields)
        w.writeheader()
        for r in cic_res["per_class_rows"] + lyc_res["per_class_rows"]:
            w.writerow(r)

    # Write cv5_fold_summary.csv
    cv5_csv = results_dir / "cv5_fold_summary.csv"
    with cv5_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "fold", "class", "val_n"])
        w.writeheader()
        for r in cic_res["cv5_rows"] + lyc_res["cv5_rows"]:
            w.writerow(r)

    # Write boundary_tie_rows.parquet (lightweight row_id index, no feature matrix copy)
    tie_all = pd.concat(
        [cic_res.pop("boundary_tie_df"), lyc_res.pop("boundary_tie_df")],
        ignore_index=True,
    )
    tie_path = split_dir / "boundary_tie_rows.parquet"
    pq.write_table(pa.Table.from_pandas(tie_all, preserve_index=False), tie_path, compression="zstd")
    tie_sha = sha256_file(tie_path)
    tie_size_bytes = tie_path.stat().st_size
    boundary_tie_meta = {
        "path": str(tie_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sha256": tie_sha,
        "size_bytes": tie_size_bytes,
        "size_kb": round(tie_size_bytes / 1024, 2),
        "total_rows": int(len(tie_all)),
        "train_rows": int((tie_all["chrono_split"] == "train").sum()),
        "test_rows": int((tie_all["chrono_split"] == "test").sum()),
        "by_dataset": {
            ds: int((tie_all["dataset"] == ds).sum()) for ds in ("CIC-IDS2017", "LYCOS-IDS2017")
        },
        "by_class_cic": {
            cls: {
                "train": int(((tie_all["dataset"] == "CIC-IDS2017") & (tie_all["label_6class"] == cls) & (tie_all["chrono_split"] == "train")).sum()),
                "test": int(((tie_all["dataset"] == "CIC-IDS2017") & (tie_all["label_6class"] == cls) & (tie_all["chrono_split"] == "test")).sum()),
            }
            for cls in TARGET_CLASSES
        },
    }
    del tie_all
    gc.collect()

    # Write leakage_audit.json
    leakage = {
        "CIC-IDS2017": {k: v for k, v in cic_res.items() if k not in ("cv5_rows",)},
        "LYCOS-IDS2017": {k: v for k, v in lyc_res.items() if k not in ("cv5_rows",)},
        "boundary_tie_rows": boundary_tie_meta,
    }
    leak_path = results_dir / "leakage_audit.json"
    leak_path.write_text(json.dumps(leakage, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    raw_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data" / "raw") / (1024**3), 3)
    proc_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data" / "processed") / (1024**3), 3)
    total_gb = round(raw_gb + proc_gb, 3)
    split_mb = round(get_dir_size_bytes(split_dir) / (1024**2), 2)
    free_gb = get_free_gb()
    peak_ram_mb = get_peak_ram_mb()
    disk_and_ram = {
        "t08_split_mb": split_mb,
        "data_raw_gb": raw_gb,
        "data_processed_gb": proc_gb,
        "total_data_gb": total_gb,
        "within_10gb_budget": total_gb <= MAX_TOTAL_DATA_GB,
        "disk_free_gb": free_gb,
        "above_20gb_floor": free_gb >= MIN_FREE_DISK_GB,
        "peak_ram_mb": peak_ram_mb,
    }

    report_path = write_report(results_dir, cic_res, lyc_res, boundary_tie_meta, disk_and_ram)
    dur_sec = round(time.perf_counter() - t0, 2)

    save_run_config(
        output_dir=results_dir,
        ticket="SHOR-9/T08",
        seed=CV5_SEED,
        params={
            "primary_split": "intra_class_chronological_80_20",
            "train_frac": PRIMARY_TRAIN_FRAC,
            "sort_keys": ["timestamp_epoch_us", "row_id"],
            "reference_split": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
            "strategy": "lightweight_index_parquet_in_t08_split_no_matrix_copy",
            "parquet_compression": "zstd",
        },
        extra={
            "duration_sec": dur_sec,
            "disk_and_ram": disk_and_ram,
            "boundary_tie_rows": boundary_tie_meta,
            "cic_summary": {
                "total_rows": cic_res["total_rows"],
                "train_total": cic_res["train_total"],
                "test_total": cic_res["test_total"],
                "row_id_overlap": cic_res["row_id_overlap"],
                "all_classes_temporal_valid": cic_res["all_classes_temporal_valid"],
                "minority_test_counts": cic_res["minority_test_counts"],
                "split_sha256": cic_res["split_sha256"],
            },
            "lycos_summary": {
                "total_rows": lyc_res["total_rows"],
                "train_total": lyc_res["train_total"],
                "test_total": lyc_res["test_total"],
                "row_id_overlap": lyc_res["row_id_overlap"],
                "all_classes_temporal_valid": lyc_res["all_classes_temporal_valid"],
                "minority_test_counts": lyc_res["minority_test_counts"],
                "split_sha256": lyc_res["split_sha256"],
            },
            "artifacts": {
                "split_summary_csv": str(summary_csv.relative_to(PROJECT_ROOT)),
                "cv5_fold_summary_csv": str(cv5_csv.relative_to(PROJECT_ROOT)),
                "leakage_audit_json": str(leak_path.relative_to(PROJECT_ROOT)),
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
                    "train": cic_res["train_total"],
                    "test": cic_res["test_total"],
                    "overlap": cic_res["row_id_overlap"],
                    "temporal_ok": cic_res["all_classes_temporal_valid"],
                    "minority_test": cic_res["minority_test_counts"],
                },
                "lycos": {
                    "train": lyc_res["train_total"],
                    "test": lyc_res["test_total"],
                    "overlap": lyc_res["row_id_overlap"],
                    "temporal_ok": lyc_res["all_classes_temporal_valid"],
                    "minority_test": lyc_res["minority_test_counts"],
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
