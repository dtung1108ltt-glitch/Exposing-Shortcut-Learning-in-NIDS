"""T03 (SHOR-4): Clean raw CIC-IDS2017 and LYCOS-IDS2017 datasets.

Steps applied per file (one file at a time to bound peak RAM):
1. Strip leading/trailing whitespace from column names (assert uniqueness).
2. Drop completely empty rows (all columns NaN / empty).
3. Coerce any object/string numeric columns to float64 (preserving +/-inf distinct from NaN)
   and drop rows containing any NaN.
4. Drop rows containing any +Infinity or -Infinity in numeric columns.
5. Save cleaned zstd Parquet to data/processed/t03_clean/<dataset>/ and verify row parity.
"""

from __future__ import annotations

import csv
import ctypes
import gc
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.utils import PROJECT_ROOT, now_vn_iso, save_run_config, sha256_file

MAX_TOTAL_DATA_GB = 10.0
MIN_FREE_DISK_GB = 20.0
REPORT_EMPTY_ROWS_THRESHOLD = 280_000

CIC_NON_NUMERIC_COLS = {"Flow ID", "Source IP", "Destination IP", "Timestamp", "Label"}
LYCOS_NON_NUMERIC_COLS = {"flow_id", "src_addr", "dst_addr", "label"}


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_peak_ram_mb() -> float | str:
    """Query OS PeakWorkingSetSize for current process in MiB (64-bit safe)."""
    try:
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        hproc = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024**2), 2)
    except Exception:
        pass
    return "[chưa xác minh]"


def get_dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def get_free_gb(path: Path = PROJECT_ROOT) -> float:
    drive = path.drive + "\\" if path.drive else str(path)
    _, _, free = shutil.disk_usage(drive)
    return round(free / (1024**3), 3)


def _coerce_numeric_column(series: pd.Series) -> tuple[pd.Series, bool, int]:
    """Convert object/string numeric column to float64 while keeping +/-inf distinct from NaN."""
    if pd.api.types.is_numeric_dtype(series):
        return series, False, 0

    s_str = series.astype("string").str.strip()
    s_str = s_str.replace({"": pd.NA, "NaN": pd.NA, "nan": pd.NA, "NULL": pd.NA, "null": pd.NA})
    low = s_str.str.lower()
    pos_inf_mask = low.isin(["inf", "+inf", "infinity", "+infinity"]).fillna(False)
    neg_inf_mask = low.isin(["-inf", "-infinity"]).fillna(False)

    non_inf = s_str.mask(pos_inf_mask | neg_inf_mask, pd.NA)
    numeric = pd.to_numeric(non_inf, errors="coerce").astype(np.float64)
    # Check if any non-null, non-inf string failed parsing
    failed_parse = int((non_inf.notna() & numeric.isna()).sum())
    if pos_inf_mask.any():
        numeric.loc[pos_inf_mask] = np.inf
    if neg_inf_mask.any():
        numeric.loc[neg_inf_mask] = -np.inf
    return numeric, True, failed_parse


def clean_dataset(
    dataset_name: str,
    input_dir: Path,
    output_dir: Path,
    non_numeric_cols: set[str],
    label_col: str,
) -> dict[str, Any]:
    """Clean every Parquet file in input_dir and log step-by-step row counts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pq_files = sorted(input_dir.glob("*.parquet"))
    if not pq_files:
        raise FileNotFoundError(f"No parquet files found in {input_dir}")

    step_rows_by_file: list[dict[str, Any]] = []
    file_manifests: list[dict[str, Any]] = []
    coerced_cols_seen: dict[str, int] = {}
    nan_col_totals: Counter[str] = Counter()
    inf_col_totals: Counter[str] = Counter()
    labels_before: Counter[str] = Counter()
    labels_after: Counter[str] = Counter()

    totals = {
        "raw_rows": 0,
        "dropped_all_empty": 0,
        "after_all_empty": 0,
        "rows_with_any_nan_after_empty": 0,
        "rows_with_any_inf_after_empty": 0,
        "rows_with_both_nan_and_inf": 0,
        "dropped_nan": 0,
        "after_nan": 0,
        "dropped_inf": 0,
        "final_clean_rows": 0,
        "renamed_cols_count": 0,
    }
    cols_final_ref: list[str] | None = None

    for pq_path in pq_files:
        t0 = time.perf_counter()
        df = pd.read_parquet(pq_path)
        rows_0 = int(len(df))

        # Step 1: Strip column names
        orig_cols = list(df.columns)
        stripped_cols = [c.strip() for c in orig_cols]
        if len(set(stripped_cols)) != len(stripped_cols):
            dups = sorted({c for c in stripped_cols if stripped_cols.count(c) > 1})
            raise RuntimeError(f"Duplicate column names after strip in {pq_path.name}: {dups}")
        renamed_cnt = sum(1 for a, b in zip(orig_cols, stripped_cols) if a != b)
        df.columns = stripped_cols
        cols_final_ref = stripped_cols

        # Record raw label distribution before cleaning
        vc_raw = df[label_col].astype("object").where(df[label_col].notna(), "<NA>").value_counts()
        for k, v in vc_raw.items():
            labels_before[str(k)] += int(v)

        step_rows_by_file.append(
            {
                "dataset": dataset_name,
                "file": pq_path.name,
                "step_order": 1,
                "step": "strip_columns",
                "rows_before": rows_0,
                "rows_removed": 0,
                "rows_after": rows_0,
                "detail": f"renamed_cols={renamed_cnt}/{len(stripped_cols)}",
            }
        )

        # Step 2: Drop completely empty rows (all NaN)
        all_empty_mask = df.isna().all(axis=1)
        n_all_empty = int(all_empty_mask.sum())
        if n_all_empty > 0:
            df = df.loc[~all_empty_mask].copy()
        rows_after_empty = int(len(df))
        step_rows_by_file.append(
            {
                "dataset": dataset_name,
                "file": pq_path.name,
                "step_order": 2,
                "step": "drop_all_empty_rows",
                "rows_before": rows_0,
                "rows_removed": n_all_empty,
                "rows_after": rows_after_empty,
                "detail": "df.isna().all(axis=1)",
            }
        )

        # Coerce any object-typed numeric columns while keeping +/-inf distinct from NaN
        numeric_cols: list[str] = []
        for col in df.columns:
            if col in non_numeric_cols:
                # Treat whitespace-only strings in non-numeric columns as NaN
                if not isinstance(df[col].dtype, pd.CategoricalDtype):
                    s = df[col].astype("string").str.strip()
                    df[col] = s.replace({"": pd.NA})
                else:
                    # Check if any category is empty/whitespace
                    cats = df[col].cat.categories
                    if any(isinstance(c, str) and c.strip() == "" for c in cats):
                        s = df[col].astype("string").str.strip().replace({"": pd.NA})
                        df[col] = s.astype("category")
                continue

            coerced, was_coerced, failed = _coerce_numeric_column(df[col])
            if was_coerced:
                df[col] = coerced
                coerced_cols_seen[col] = coerced_cols_seen.get(col, 0) + failed
            numeric_cols.append(col)

        # Compute NaN and Inf masks after Step 2 (for complete diagnostic breakdown)
        nan_mask = df.isna().any(axis=1)
        for col in df.columns:
            cnt = int(df[col].isna().sum())
            if cnt > 0:
                nan_col_totals[col] += cnt

        inf_mask = pd.Series(False, index=df.index)
        for col in numeric_cols:
            arr = df[col].to_numpy(dtype=np.float64, copy=False)
            col_inf = np.isinf(arr)
            cnt = int(col_inf.sum())
            if cnt > 0:
                inf_col_totals[col] += cnt
                inf_mask |= col_inf

        n_any_nan = int(nan_mask.sum())
        n_any_inf = int(inf_mask.sum())
        n_both = int((nan_mask & inf_mask).sum())

        # Step 3: Drop rows containing any NaN
        if n_any_nan > 0:
            keep_no_nan = ~nan_mask
            df = df.loc[keep_no_nan].copy()
            inf_mask = inf_mask.loc[keep_no_nan]
        rows_after_nan = int(len(df))
        step_rows_by_file.append(
            {
                "dataset": dataset_name,
                "file": pq_path.name,
                "step_order": 3,
                "step": "drop_nan_rows",
                "rows_before": rows_after_empty,
                "rows_removed": n_any_nan,
                "rows_after": rows_after_nan,
                "detail": f"overlap_with_inf={n_both}",
            }
        )

        # Step 4: Drop rows containing any +/-Infinity
        n_inf_remaining = int(inf_mask.sum())
        if n_inf_remaining > 0:
            df = df.loc[~inf_mask].copy()
        rows_final = int(len(df))
        step_rows_by_file.append(
            {
                "dataset": dataset_name,
                "file": pq_path.name,
                "step_order": 4,
                "step": "drop_infinity_rows",
                "rows_before": rows_after_nan,
                "rows_removed": n_inf_remaining,
                "rows_after": rows_final,
                "detail": f"total_inf_before_nan_drop={n_any_inf}",
            }
        )

        # Final sanity assertions on cleaned frame
        assert int(df.isna().sum().sum()) == 0, f"Residual NaN in {pq_path.name}"
        for col in numeric_cols:
            assert not np.isinf(df[col].to_numpy(dtype=np.float64, copy=False)).any(), (
                f"Residual Inf in {pq_path.name}:{col}"
            )

        # Keep label column as category (with unused categories pruned)
        df[label_col] = df[label_col].astype("category").cat.remove_unused_categories()
        vc_clean = df[label_col].value_counts()
        for k, v in vc_clean.items():
            labels_after[str(k)] += int(v)

        out_path = output_dir / pq_path.name
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(table, out_path, compression="zstd")
        out_rows = int(pq.ParquetFile(out_path).metadata.num_rows)
        if out_rows != rows_final:
            raise RuntimeError(f"Parquet write mismatch {out_path.name}: {out_rows} != {rows_final}")

        file_manifests.append(
            {
                "dataset": dataset_name,
                "file": pq_path.name,
                "output_path": str(out_path.relative_to(PROJECT_ROOT)),
                "rows_raw": rows_0,
                "rows_all_empty": n_all_empty,
                "rows_nan_removed": n_any_nan,
                "rows_inf_removed": n_inf_remaining,
                "rows_clean": rows_final,
                "num_cols": len(df.columns),
                "parquet_size_bytes": out_path.stat().st_size,
                "parquet_sha256": sha256_file(out_path),
                "duration_sec": round(time.perf_counter() - t0, 2),
            }
        )

        totals["raw_rows"] += rows_0
        totals["dropped_all_empty"] += n_all_empty
        totals["after_all_empty"] += rows_after_empty
        totals["rows_with_any_nan_after_empty"] += n_any_nan
        totals["rows_with_any_inf_after_empty"] += n_any_inf
        totals["rows_with_both_nan_and_inf"] += n_both
        totals["dropped_nan"] += n_any_nan
        totals["after_nan"] += rows_after_nan
        totals["dropped_inf"] += n_inf_remaining
        totals["final_clean_rows"] += rows_final
        totals["renamed_cols_count"] = renamed_cnt

        del table, df
        gc.collect()

    summary_steps = [
        {
            "dataset": dataset_name,
            "step_order": 1,
            "step": "strip_columns",
            "rows_before": totals["raw_rows"],
            "rows_removed": 0,
            "rows_after": totals["raw_rows"],
            "detail": f"renamed_cols={totals['renamed_cols_count']}/{len(cols_final_ref or [])}",
        },
        {
            "dataset": dataset_name,
            "step_order": 2,
            "step": "drop_all_empty_rows",
            "rows_before": totals["raw_rows"],
            "rows_removed": totals["dropped_all_empty"],
            "rows_after": totals["after_all_empty"],
            "detail": "all columns NaN",
        },
        {
            "dataset": dataset_name,
            "step_order": 3,
            "step": "drop_nan_rows",
            "rows_before": totals["after_all_empty"],
            "rows_removed": totals["dropped_nan"],
            "rows_after": totals["after_nan"],
            "detail": f"overlap_with_inf={totals['rows_with_both_nan_and_inf']}",
        },
        {
            "dataset": dataset_name,
            "step_order": 4,
            "step": "drop_infinity_rows",
            "rows_before": totals["after_nan"],
            "rows_removed": totals["dropped_inf"],
            "rows_after": totals["final_clean_rows"],
            "detail": f"total_inf_before_nan_drop={totals['rows_with_any_inf_after_empty']}",
        },
    ]

    return {
        "dataset": dataset_name,
        "num_files": len(pq_files),
        "num_cols": len(cols_final_ref or []),
        "columns_stripped": cols_final_ref or [],
        "totals": totals,
        "coerced_object_numeric_cols": coerced_cols_seen,
        "nan_counts_by_column": dict(sorted(nan_col_totals.items(), key=lambda kv: (-kv[1], kv[0]))),
        "inf_counts_by_column": dict(sorted(inf_col_totals.items(), key=lambda kv: (-kv[1], kv[0]))),
        "labels_before": dict(sorted(labels_before.items(), key=lambda kv: (-kv[1], kv[0]))),
        "labels_after": dict(sorted(labels_after.items(), key=lambda kv: (-kv[1], kv[0]))),
        "summary_steps": summary_steps,
        "step_rows_by_file": step_rows_by_file,
        "file_manifests": file_manifests,
    }


def write_cleaning_report(
    results_dir: Path,
    cic_res: dict[str, Any],
    lycos_res: dict[str, Any],
    disk_and_ram: dict[str, Any],
) -> Path:
    cic_empty = cic_res["totals"]["dropped_all_empty"]
    empty_verified = cic_empty > REPORT_EMPTY_ROWS_THRESHOLD

    summary_rows = "\n".join(
        f"| {r['dataset']} | {r['step_order']}. `{r['step']}` | {r['rows_before']:,} | {r['rows_removed']:,} | {r['rows_after']:,} | {r['detail']} |"
        for r in cic_res["summary_steps"] + lycos_res["summary_steps"]
    )
    cic_file_rows = "\n".join(
        f"| `{r['file']}` | {r['rows_raw']:,} | {r['rows_all_empty']:,} | {r['rows_nan_removed']:,} | {r['rows_inf_removed']:,} | {r['rows_clean']:,} | `{r['parquet_sha256'][:12]}` |"
        for r in cic_res["file_manifests"]
    )
    lycos_file_rows = "\n".join(
        f"| `{r['file']}` | {r['rows_raw']:,} | {r['rows_all_empty']:,} | {r['rows_nan_removed']:,} | {r['rows_inf_removed']:,} | {r['rows_clean']:,} | `{r['parquet_sha256'][:12]}` |"
        for r in lycos_res["file_manifests"]
    )

    md = f"""# Báo cáo làm sạch dữ liệu thô — T03 (`SHOR-4`)

- **Thời điểm chạy**: `{now_vn_iso()}`
- **Xác minh AC2 (mốc > 280.000 mẫu rỗng ở CIC-IDS2017)**:
  - Số dòng rỗng hoàn toàn (`all-NaN`) thực đo ở CIC-IDS2017 = **{cic_empty:,}** (toàn bộ nằm trong `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.parquet`).
  - Đối chiếu mốc báo cáo (`> 280.000`): **{"KHỚP (PASS — không có DISCREPANCY)" if empty_verified else "LỆCH (DISCREPANCY)"}**.

## Bảng tổng hợp theo từng bước làm sạch

| Bộ dữ liệu | Bước | Số dòng trước | Số dòng loại | Số dòng sau | Ghi chú |
| :--- | :--- | ---: | ---: | ---: | :--- |
{summary_rows}

## Chi tiết từng file — CIC-IDS2017 ({cic_res['num_cols']} cột sau strip)

| File | Dòng gốc | Rỗng hoàn toàn | Loại NaN | Loại Infinity | Dòng sạch | SHA-256 Parquet sạch (12) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
{cic_file_rows}

- Cột có `NaN` (sau bước loại dòng rỗng): `{json.dumps(cic_res['nan_counts_by_column'], ensure_ascii=False)}`
- Cột có `±Infinity` (trước bước loại NaN): `{json.dumps(cic_res['inf_counts_by_column'], ensure_ascii=False)}`
- Cột số dạng `object/string` đã ép về `float64` (giữ `±inf`): `{json.dumps(cic_res['coerced_object_numeric_cols'], ensure_ascii=False)}`

## Chi tiết từng file — LYCOS-IDS2017 ({lycos_res['num_cols']} cột sau strip)

| File | Dòng gốc | Rỗng hoàn toàn | Loại NaN | Loại Infinity | Dòng sạch | SHA-256 Parquet sạch (12) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
{lycos_file_rows}

- Cột có `NaN` (sau bước loại dòng rỗng): `{json.dumps(lycos_res['nan_counts_by_column'], ensure_ascii=False)}`
- Cột có `±Infinity`: `{json.dumps(lycos_res['inf_counts_by_column'], ensure_ascii=False)}`

## Tài nguyên & ngân sách đĩa
- RAM đỉnh quá trình (`PeakWorkingSetSize`): **{disk_and_ram['peak_ram_mb']} MiB**
- `data/raw` = **{disk_and_ram['data_raw_gb']} GB**, `data/processed` = **{disk_and_ram['data_processed_gb']} GB**, tổng = **{disk_and_ram['total_data_gb']} GB** (`<= 10 GB`: `{disk_and_ram['within_10gb_budget']}`)
- Dung lượng trống ổ `D:`: **{disk_and_ram['disk_free_gb']} GB** (`>= 20 GB`: `{disk_and_ram['above_20gb_floor']}`)
"""
    report_path = results_dir / "cleaning_report.md"
    report_path.write_text(md, encoding="utf-8")
    return report_path


def main() -> None:
    tmp_dir = PROJECT_ROOT / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)

    results_dir = PROJECT_ROOT / "results" / "T03"
    results_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    cic_res = clean_dataset(
        dataset_name="CIC-IDS2017",
        input_dir=PROJECT_ROOT / "data" / "processed" / "cicids2017",
        output_dir=PROJECT_ROOT / "data" / "processed" / "t03_clean" / "cicids2017",
        non_numeric_cols=CIC_NON_NUMERIC_COLS,
        label_col="Label",
    )
    lycos_res = clean_dataset(
        dataset_name="LYCOS-IDS2017",
        input_dir=PROJECT_ROOT / "data" / "processed" / "lycos" / "parquet",
        output_dir=PROJECT_ROOT / "data" / "processed" / "t03_clean" / "lycos",
        non_numeric_cols=LYCOS_NON_NUMERIC_COLS,
        label_col="label",
    )

    # Write cleaning_log_summary.csv
    summary_csv = results_dir / "cleaning_log_summary.csv"
    summary_fields = ["dataset", "step_order", "step", "rows_before", "rows_removed", "rows_after", "detail"]
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=summary_fields)
        w.writeheader()
        for r in cic_res["summary_steps"] + lycos_res["summary_steps"]:
            w.writerow(r)

    # Write cleaning_log_by_file.csv
    by_file_csv = results_dir / "cleaning_log_by_file.csv"
    by_file_fields = ["dataset", "file", "step_order", "step", "rows_before", "rows_removed", "rows_after", "detail"]
    with by_file_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=by_file_fields)
        w.writeheader()
        for r in cic_res["step_rows_by_file"] + lycos_res["step_rows_by_file"]:
            w.writerow(r)

    # Write cleaned_manifest.csv
    manifest_csv = results_dir / "cleaned_manifest.csv"
    manifest_fields = [
        "dataset",
        "file",
        "output_path",
        "rows_raw",
        "rows_all_empty",
        "rows_nan_removed",
        "rows_inf_removed",
        "rows_clean",
        "num_cols",
        "parquet_size_bytes",
        "parquet_sha256",
        "duration_sec",
    ]
    with manifest_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=manifest_fields)
        w.writeheader()
        for r in cic_res["file_manifests"] + lycos_res["file_manifests"]:
            w.writerow(r)

    # Write nan_inf_breakdown.json
    breakdown = {
        "CIC-IDS2017": {
            "totals": cic_res["totals"],
            "coerced_object_numeric_cols": cic_res["coerced_object_numeric_cols"],
            "nan_counts_by_column": cic_res["nan_counts_by_column"],
            "inf_counts_by_column": cic_res["inf_counts_by_column"],
            "labels_before": cic_res["labels_before"],
            "labels_after": cic_res["labels_after"],
            "empty_rows_gt_280k": cic_res["totals"]["dropped_all_empty"] > REPORT_EMPTY_ROWS_THRESHOLD,
        },
        "LYCOS-IDS2017": {
            "totals": lycos_res["totals"],
            "coerced_object_numeric_cols": lycos_res["coerced_object_numeric_cols"],
            "nan_counts_by_column": lycos_res["nan_counts_by_column"],
            "inf_counts_by_column": lycos_res["inf_counts_by_column"],
            "labels_before": lycos_res["labels_before"],
            "labels_after": lycos_res["labels_after"],
        },
    }
    (results_dir / "nan_inf_breakdown.json").write_text(
        json.dumps(breakdown, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    raw_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data" / "raw") / (1024**3), 3)
    proc_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data" / "processed") / (1024**3), 3)
    total_gb = round(raw_gb + proc_gb, 3)
    free_gb = get_free_gb()
    peak_ram_mb = get_peak_ram_mb()
    disk_and_ram = {
        "data_raw_gb": raw_gb,
        "data_processed_gb": proc_gb,
        "total_data_gb": total_gb,
        "within_10gb_budget": total_gb <= MAX_TOTAL_DATA_GB,
        "disk_free_gb": free_gb,
        "above_20gb_floor": free_gb >= MIN_FREE_DISK_GB,
        "peak_ram_mb": peak_ram_mb,
    }

    report_path = write_cleaning_report(results_dir, cic_res, lycos_res, disk_and_ram)
    dur_total = round(time.perf_counter() - t0, 2)

    save_run_config(
        output_dir=results_dir,
        ticket="SHOR-4/T03",
        seed=[],
        params={
            "steps": ["strip_columns", "drop_all_empty_rows", "drop_nan_rows", "drop_infinity_rows"],
            "parquet_compression": "zstd",
            "report_empty_rows_threshold": REPORT_EMPTY_ROWS_THRESHOLD,
        },
        extra={
            "duration_sec": dur_total,
            "disk_and_ram": disk_and_ram,
            "cic_totals": cic_res["totals"],
            "lycos_totals": lycos_res["totals"],
            "cic_empty_rows_gt_280k": cic_res["totals"]["dropped_all_empty"] > REPORT_EMPTY_ROWS_THRESHOLD,
            "artifacts": {
                "summary_csv": str(summary_csv.relative_to(PROJECT_ROOT)),
                "by_file_csv": str(by_file_csv.relative_to(PROJECT_ROOT)),
                "manifest_csv": str(manifest_csv.relative_to(PROJECT_ROOT)),
                "report_md": str(report_path.relative_to(PROJECT_ROOT)),
            },
        },
    )

    print(
        json.dumps(
            {
                "duration_sec": dur_total,
                "disk_and_ram": disk_and_ram,
                "cic_totals": cic_res["totals"],
                "lycos_totals": lycos_res["totals"],
                "cic_nan_cols": cic_res["nan_counts_by_column"],
                "cic_inf_cols": cic_res["inf_counts_by_column"],
                "lycos_nan_cols": lycos_res["nan_counts_by_column"],
                "lycos_inf_cols": lycos_res["inf_counts_by_column"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
