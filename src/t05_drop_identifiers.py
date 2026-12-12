"""T05 (SHOR-6): Separate identifier & Timestamp columns from feature matrix X without duplicating matrices.

Outputs:
- results/T05/feature_schema.json: authoritative list of feature columns X, excluded identifiers, and file order.
- data/processed/t05_aux/cic_timestamp_aux.parquet & lycos_timestamp_aux.parquet: lightweight row index + Timestamp + raw label tables.
- Leak-proof loader helpers (`assert_no_identifiers`, `load_feature_matrix_file`, `load_timestamp_aux`).
"""

from __future__ import annotations

import gc
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Iterable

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

CIC_IDENTIFIER_COLS: tuple[str, ...] = (
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Timestamp",
)
CIC_LABEL_COL = "Label"

LYCOS_IDENTIFIER_COLS: tuple[str, ...] = (
    "flow_id",
    "src_addr",
    "src_port",
    "dst_addr",
    "dst_port",
    "timestamp",
)
LYCOS_LABEL_COL = "label"

ALL_FORBIDDEN_EXACT: frozenset[str] = frozenset(
    c.lower()
    for c in (*CIC_IDENTIFIER_COLS, CIC_LABEL_COL, *LYCOS_IDENTIFIER_COLS, LYCOS_LABEL_COL)
)

# Pattern guard catching identifier/timestamp/label names while permitting legitimate protocol cols (Protocol, ip_prot)
FORBIDDEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^flow[\s_]?id$", re.I),
    re.compile(r"(source|destination|src|dst)[\s_]?(ip|addr|port)", re.I),
    re.compile(r"^timestamp$", re.I),
    re.compile(r"^label$", re.I),
)


def assert_no_identifiers(columns: Iterable[str], dataset: str = "") -> None:
    """Raise ValueError if any identifier, timestamp, or label column is present in X columns."""
    offending: list[str] = []
    for col in columns:
        low = col.strip().lower()
        if low in ALL_FORBIDDEN_EXACT or any(pat.search(col.strip()) for pat in FORBIDDEN_PATTERNS):
            offending.append(col)
    if offending:
        prefix = f"[{dataset}] " if dataset else ""
        raise ValueError(f"{prefix}Forbidden identifier/timestamp/label columns found in X: {offending}")


def load_feature_schema(schema_path: Path | None = None) -> dict[str, Any]:
    path = schema_path or (PROJECT_ROOT / "results" / "T05" / "feature_schema.json")
    return json.loads(path.read_text(encoding="utf-8"))


def load_feature_matrix_file(
    dataset: str,
    file_idx: int,
    feature_cols: list[str] | None = None,
    schema_path: Path | None = None,
) -> pd.DataFrame:
    """Load feature matrix X for one daily file via PyArrow column projection, enforcing zero identifiers."""
    schema = load_feature_schema(schema_path)
    ds_cfg = schema[dataset]
    cols = feature_cols if feature_cols is not None else ds_cfg["feature_cols"]
    assert_no_identifiers(cols, dataset=dataset)
    source_dir = PROJECT_ROOT / ds_cfg["source_dir"]
    fname = ds_cfg["file_order"][file_idx]
    df = pd.read_parquet(source_dir / fname, columns=cols)
    assert_no_identifiers(df.columns, dataset=dataset)
    return df


def load_timestamp_aux(dataset: str, schema_path: Path | None = None) -> pd.DataFrame:
    """Load lightweight auxiliary Timestamp & row-index table for chronological sorting."""
    schema = load_feature_schema(schema_path)
    aux_path = PROJECT_ROOT / schema[dataset]["timestamp_aux_path"]
    return pd.read_parquet(aux_path)


def _parse_cic_timestamp_to_utc_epoch_us(ts_series: pd.Series) -> tuple[np.ndarray, dict[str, Any]]:
    """Parse CIC-IDS2017 12-hour ADT Timestamp strings into UTC int64 epoch microseconds."""
    dt = pd.to_datetime(ts_series, dayfirst=True, format="mixed")
    if dt.isna().any():
        raise ValueError(f"Unparseable CIC Timestamps: {int(dt.isna().sum())}")

    hours = dt.dt.hour
    unique_hours = sorted(int(h) for h in hours.unique())
    unexpected = [h for h in unique_hours if h not in {1, 2, 3, 4, 5, 8, 9, 10, 11, 12}]
    if unexpected:
        raise ValueError(f"Unexpected CIC hour values outside {{1..5, 8..12}}: {unexpected}")

    # Afternoon working hours 1..5 -> 13..17 (add 12h); convert ADT (UTC-3) -> UTC (add 3h)
    pm_mask = hours <= 5
    dt_24h_adt = dt + pd.to_timedelta(np.where(pm_mask, 12, 0), unit="h")
    dt_utc = dt_24h_adt + pd.to_timedelta(3, unit="h")
    # Convert datetime64[us] cleanly to int64 microseconds since Unix epoch
    dt_us = dt_utc.astype("datetime64[us]")
    epoch_us = dt_us.astype("int64").to_numpy(copy=True)

    return epoch_us, {
        "raw_unique_hours": unique_hours,
        "pm_rows_adjusted_plus_12h": int(pm_mask.sum()),
        "utc_min_iso": str(dt_utc.min()),
        "utc_max_iso": str(dt_utc.max()),
        "epoch_us_min": int(epoch_us.min()),
        "epoch_us_max": int(epoch_us.max()),
    }


def build_dataset_t05_aux(
    dataset_name: str,
    source_dir: Path,
    aux_out_path: Path,
    id_cols: tuple[str, ...],
    timestamp_col: str,
    label_col: str,
    is_cic: bool,
) -> dict[str, Any]:
    """Build column schema & lightweight Timestamp auxiliary Parquet without copying feature matrices."""
    pq_files = sorted(source_dir.glob("*.parquet"))
    if not pq_files:
        raise FileNotFoundError(f"No parquet files in {source_dir}")

    # Inspect schema from first file and verify identical schema across all files
    all_cols_ref = pq.ParquetFile(pq_files[0]).schema_arrow.names
    for p in pq_files[1:]:
        cols_p = pq.ParquetFile(p).schema_arrow.names
        if cols_p != all_cols_ref:
            raise RuntimeError(f"Schema mismatch in {p.name}")

    missing_ids = [c for c in id_cols if c not in all_cols_ref]
    if missing_ids:
        raise RuntimeError(f"Missing expected identifier columns in {dataset_name}: {missing_ids}")
    if label_col not in all_cols_ref:
        raise RuntimeError(f"Missing label column {label_col} in {dataset_name}")

    excluded_set = set(id_cols) | {label_col}
    feature_cols = [c for c in all_cols_ref if c not in excluded_set]
    assert_no_identifiers(feature_cols, dataset=dataset_name)

    aux_chunks: list[pd.DataFrame] = []
    per_file_ts_audit: list[dict[str, Any]] = []
    global_offset = 0

    for file_idx, p in enumerate(pq_files):
        sub = pd.read_parquet(p, columns=[timestamp_col, label_col])
        n = int(len(sub))
        if is_cic:
            epoch_us, ts_meta = _parse_cic_timestamp_to_utc_epoch_us(sub[timestamp_col])
            ts_raw = sub[timestamp_col].astype("string")
        else:
            epoch_us = sub[timestamp_col].to_numpy(dtype=np.int64, copy=True)
            ts_raw = pd.Series(epoch_us, dtype="int64")
            dt_utc = pd.to_datetime(epoch_us, unit="us")
            ts_meta = {
                "utc_min_iso": str(dt_utc.min()),
                "utc_max_iso": str(dt_utc.max()),
                "epoch_us_min": int(epoch_us.min()),
                "epoch_us_max": int(epoch_us.max()),
            }

        chunk = pd.DataFrame(
            {
                "row_id": np.arange(global_offset, global_offset + n, dtype=np.int64),
                "file_idx": np.full(n, file_idx, dtype=np.int8),
                "source_file": pd.Categorical([p.name] * n, categories=[f.name for f in pq_files]),
                "file_row_idx": np.arange(0, n, dtype=np.int32),
                "timestamp_raw": ts_raw.to_numpy(),
                "timestamp_epoch_us": epoch_us,
                "label_raw": sub[label_col].astype("object").to_numpy(),
            }
        )
        aux_chunks.append(chunk)
        per_file_ts_audit.append(
            {
                "file_idx": file_idx,
                "file": p.name,
                "rows": n,
                "row_id_start": global_offset,
                "row_id_end": global_offset + n - 1,
                **ts_meta,
            }
        )
        global_offset += n
        del sub
        gc.collect()

    aux_df = pd.concat(aux_chunks, ignore_index=True)
    aux_df["source_file"] = aux_df["source_file"].astype("category")
    aux_df["label_raw"] = aux_df["label_raw"].astype("category")
    if is_cic:
        aux_df["timestamp_raw"] = aux_df["timestamp_raw"].astype("string")

    aux_out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(aux_df, preserve_index=False)
    pq.write_table(table, aux_out_path, compression="zstd")
    pq_rows = int(pq.ParquetFile(aux_out_path).metadata.num_rows)
    assert pq_rows == global_offset

    aux_sha = sha256_file(aux_out_path)
    aux_size = aux_out_path.stat().st_size

    del table, aux_df, aux_chunks
    gc.collect()

    return {
        "schema_entry": {
            "dataset": dataset_name,
            "source_dir": str(source_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "timestamp_aux_path": str(aux_out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "timestamp_aux_sha256": aux_sha,
            "timestamp_aux_size_bytes": aux_size,
            "file_order": [p.name for p in pq_files],
            "total_rows": global_offset,
            "total_cols_in_source": len(all_cols_ref),
            "excluded_identifier_cols": list(id_cols),
            "label_col": label_col,
            "feature_cols": feature_cols,
            "num_feature_cols": len(feature_cols),
        },
        "timestamp_audit": {
            "dataset": dataset_name,
            "total_rows": global_offset,
            "global_epoch_us_min": min(r["epoch_us_min"] for r in per_file_ts_audit),
            "global_epoch_us_max": max(r["epoch_us_max"] for r in per_file_ts_audit),
            "files": per_file_ts_audit,
        },
    }


def write_report(
    results_dir: Path,
    schema: dict[str, Any],
    ts_audit: dict[str, Any],
    disk_and_ram: dict[str, Any],
) -> Path:
    cic_s = schema["CIC-IDS2017"]
    lyc_s = schema["LYCOS-IDS2017"]

    cic_ts_rows = "\n".join(
        f"| `{r['file']}` | {r['rows']:,} | `{r['utc_min_iso']}` | `{r['utc_max_iso']}` | {r['pm_rows_adjusted_plus_12h']:,} |"
        for r in ts_audit["CIC-IDS2017"]["files"]
    )
    lyc_ts_rows = "\n".join(
        f"| `{r['file']}` | {r['rows']:,} | `{r['utc_min_iso']}` | `{r['utc_max_iso']}` |"
        for r in ts_audit["LYCOS-IDS2017"]["files"]
    )

    md = f"""# Báo cáo tách định danh và lưu bảng phụ Timestamp — T05 (`SHOR-6`)

- **Thời điểm chạy**: `{now_vn_iso()}`
- **Chiến lược lưu trữ (không nhân bản ma trận đặc trưng)**:
  - Đọc trực tiếp các cột đặc trưng `X` từ `data/processed/t04_no_zero_var/` qua PyArrow column projection theo `results/T05/feature_schema.json` và hàm bảo vệ `assert_no_identifiers()`.
  - Lưu bảng phụ nhẹ chứa `row_id`, `file_idx`, `source_file`, `file_row_idx`, `timestamp_raw`, `timestamp_epoch_us`, `label_raw` tại `data/processed/t05_aux/` (tổng chỉ **{disk_and_ram['t05_aux_mb']} MiB**).

## Tóm tắt tách cột

| Bộ dữ liệu | Cột nguồn (T04) | Cột định danh & Timestamp bị tách (6) | Cột nhãn (1) | Số đặc trưng `X` đưa vào mô hình | Bảng phụ Timestamp |
| :--- | ---: | :--- | :--- | ---: | :--- |
| CIC-IDS2017 | {cic_s['total_cols_in_source']} | `{", ".join(cic_s['excluded_identifier_cols'])}` | `{cic_s['label_col']}` | **{cic_s['num_feature_cols']}** | `{cic_s['timestamp_aux_path']}` (`{cic_s['timestamp_aux_sha256'][:12]}`) |
| LYCOS-IDS2017 | {lyc_s['total_cols_in_source']} | `{", ".join(lyc_s['excluded_identifier_cols'])}` | `{lyc_s['label_col']}` | **{lyc_s['num_feature_cols']}** | `{lyc_s['timestamp_aux_path']}` (`{lyc_s['timestamp_aux_sha256'][:12]}`) |

## Kiểm tra chuẩn hóa Timestamp (phục vụ sắp xếp thời gian T08)

### CIC-IDS2017 (quy đổi 12h ADT → 24h UTC: giờ `1..5` cộng `+12h`, `ADT → UTC` cộng `+3h`)

| File | Số dòng | Min (UTC) | Max (UTC) | Dòng chiều cộng `+12h` |
| :--- | ---: | :--- | :--- | ---: |
{cic_ts_rows}

### LYCOS-IDS2017 (Unix epoch microseconds gốc)

| File | Số dòng | Min (UTC) | Max (UTC) |
| :--- | ---: | :--- | :--- |
{lyc_ts_rows}

## Tài nguyên & ngân sách đĩa
- RAM đỉnh (`PeakWorkingSetSize`): **{disk_and_ram['peak_ram_mb']} MiB**
- Dung lượng bảng phụ `data/processed/t05_aux/`: **{disk_and_ram['t05_aux_mb']} MiB**
- `data/raw` = **{disk_and_ram['data_raw_gb']} GB**, `data/processed` = **{disk_and_ram['data_processed_gb']} GB**, tổng = **{disk_and_ram['total_data_gb']} GB** (`<= 10 GB`: `{disk_and_ram['within_10gb_budget']}`)
- Dung lượng trống ổ `D:`: **{disk_and_ram['disk_free_gb']} GB** (`>= 20 GB`: `{disk_and_ram['above_20gb_floor']}`)
"""
    report_path = results_dir / "t05_report.md"
    report_path.write_text(md, encoding="utf-8")
    return report_path


def main() -> None:
    tmp_dir = PROJECT_ROOT / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)

    results_dir = PROJECT_ROOT / "results" / "T05"
    results_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    cic_res = build_dataset_t05_aux(
        dataset_name="CIC-IDS2017",
        source_dir=PROJECT_ROOT / "data" / "processed" / "t04_no_zero_var" / "cicids2017",
        aux_out_path=PROJECT_ROOT / "data" / "processed" / "t05_aux" / "cic_timestamp_aux.parquet",
        id_cols=CIC_IDENTIFIER_COLS,
        timestamp_col="Timestamp",
        label_col=CIC_LABEL_COL,
        is_cic=True,
    )
    lycos_res = build_dataset_t05_aux(
        dataset_name="LYCOS-IDS2017",
        source_dir=PROJECT_ROOT / "data" / "processed" / "t04_no_zero_var" / "lycos",
        aux_out_path=PROJECT_ROOT / "data" / "processed" / "t05_aux" / "lycos_timestamp_aux.parquet",
        id_cols=LYCOS_IDENTIFIER_COLS,
        timestamp_col="timestamp",
        label_col=LYCOS_LABEL_COL,
        is_cic=False,
    )

    schema = {
        "CIC-IDS2017": cic_res["schema_entry"],
        "LYCOS-IDS2017": lycos_res["schema_entry"],
    }
    schema_path = results_dir / "feature_schema.json"
    schema_path.write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ts_audit = {
        "CIC-IDS2017": cic_res["timestamp_audit"],
        "LYCOS-IDS2017": lycos_res["timestamp_audit"],
    }
    ts_audit_path = results_dir / "timestamp_audit.json"
    ts_audit_path.write_text(json.dumps(ts_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    raw_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data" / "raw") / (1024**3), 3)
    proc_gb = round(get_dir_size_bytes(PROJECT_ROOT / "data" / "processed") / (1024**3), 3)
    total_gb = round(raw_gb + proc_gb, 3)
    aux_mb = round(get_dir_size_bytes(PROJECT_ROOT / "data" / "processed" / "t05_aux") / (1024**2), 2)
    free_gb = get_free_gb()
    peak_ram_mb = get_peak_ram_mb()
    disk_and_ram = {
        "t05_aux_mb": aux_mb,
        "data_raw_gb": raw_gb,
        "data_processed_gb": proc_gb,
        "total_data_gb": total_gb,
        "within_10gb_budget": total_gb <= MAX_TOTAL_DATA_GB,
        "disk_free_gb": free_gb,
        "above_20gb_floor": free_gb >= MIN_FREE_DISK_GB,
        "peak_ram_mb": peak_ram_mb,
    }

    report_path = write_report(results_dir, schema, ts_audit, disk_and_ram)
    dur_sec = round(time.perf_counter() - t0, 2)

    save_run_config(
        output_dir=results_dir,
        ticket="SHOR-6/T05",
        seed=[],
        params={
            "strategy": "aux_timestamp_table_plus_column_projection_no_matrix_duplication",
            "cic_excluded_cols": list(CIC_IDENTIFIER_COLS),
            "lycos_excluded_cols": list(LYCOS_IDENTIFIER_COLS),
            "cic_timestamp_normalization": "12h_ADT_to_24h_UTC_(hours_1_to_5_plus_12h_then_plus_3h)",
            "parquet_compression": "zstd",
        },
        extra={
            "duration_sec": dur_sec,
            "disk_and_ram": disk_and_ram,
            "cic_feature_count": cic_res["schema_entry"]["num_feature_cols"],
            "lycos_feature_count": lycos_res["schema_entry"]["num_feature_cols"],
            "artifacts": {
                "feature_schema": str(schema_path.relative_to(PROJECT_ROOT)),
                "timestamp_audit": str(ts_audit_path.relative_to(PROJECT_ROOT)),
                "report_md": str(report_path.relative_to(PROJECT_ROOT)),
            },
        },
    )

    print(
        json.dumps(
            {
                "duration_sec": dur_sec,
                "disk_and_ram": disk_and_ram,
                "cic_features": cic_res["schema_entry"]["num_feature_cols"],
                "cic_excluded": cic_res["schema_entry"]["excluded_identifier_cols"],
                "lycos_features": lycos_res["schema_entry"]["num_feature_cols"],
                "lycos_excluded": lycos_res["schema_entry"]["excluded_identifier_cols"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
