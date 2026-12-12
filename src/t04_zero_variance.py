"""T04 (SHOR-5): Compute global variance for every column and drop zero-variance features.

Uses Chan's numerically stable parallel variance algorithm plus exact global min/max across
daily Parquet files (one file in memory at a time) for CIC-IDS2017 and LYCOS-IDS2017.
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
    CIC_NON_NUMERIC_COLS,
    LYCOS_NON_NUMERIC_COLS,
    MAX_TOTAL_DATA_GB,
    MIN_FREE_DISK_GB,
    get_dir_size_bytes,
    get_free_gb,
    get_peak_ram_mb,
)
from src.utils import PROJECT_ROOT, now_vn_iso, save_run_config, sha256_file


def _combine_chan(
    n_a: int, mean_a: float, m2_a: float, n_b: int, mean_b: float, m2_b: float
) -> tuple[int, float, float]:
    """Numerically stable parallel variance update (Chan et al., 1979)."""
    if n_a == 0:
        return n_b, mean_b, m2_b
    if n_b == 0:
        return n_a, mean_a, m2_a
    n = n_a + n_b
    delta = mean_b - mean_a
    mean = mean_a + delta * (n_b / n)
    m2 = m2_a + m2_b + (delta * delta) * (n_a * n_b / n)
    return n, mean, m2


def compute_dataset_variances(
    dataset_name: str,
    input_dir: Path,
    non_numeric_cols: set[str],
) -> dict[str, Any]:
    """Compute exact global variance & min/max for every numeric column across all files."""
    pq_files = sorted(input_dir.glob("*.parquet"))
    if not pq_files:
        raise FileNotFoundError(f"No parquet files in {input_dir}")

    stats: dict[str, dict[str, Any]] = {}
    non_num_uniques: dict[str, set[str]] = {}
    cols_order: list[str] | None = None
    total_rows = 0

    for pq_path in pq_files:
        df = pd.read_parquet(pq_path)
        n_b = int(len(df))
        total_rows += n_b
        if cols_order is None:
            cols_order = list(df.columns)

        for col in df.columns:
            if col in non_numeric_cols:
                u = non_num_uniques.setdefault(col, set())
                # Keep bounded unique tracking (we only need to know if nunique <= 1)
                if len(u) < 5:
                    for val in df[col].dropna().unique()[:5]:
                        u.add(str(val))
                continue

            arr = df[col].to_numpy(dtype=np.float64, copy=False)
            mean_b = float(np.mean(arr))
            m2_b = float(np.sum((arr - mean_b) ** 2))
            min_b = float(np.min(arr))
            max_b = float(np.max(arr))

            if col not in stats:
                stats[col] = {
                    "n": n_b,
                    "mean": mean_b,
                    "m2": m2_b,
                    "min": min_b,
                    "max": max_b,
                }
            else:
                st = stats[col]
                n_new, mean_new, m2_new = _combine_chan(
                    st["n"], st["mean"], st["m2"], n_b, mean_b, m2_b
                )
                st["n"] = n_new
                st["mean"] = mean_new
                st["m2"] = m2_new
                if min_b < st["min"]:
                    st["min"] = min_b
                if max_b > st["max"]:
                    st["max"] = max_b

        del df
        gc.collect()

    assert cols_order is not None
    rows: list[dict[str, Any]] = []
    zero_var_cols: list[str] = []

    for col in cols_order:
        if col in non_numeric_cols:
            u_cnt = len(non_num_uniques.get(col, set()))
            rows.append(
                {
                    "dataset": dataset_name,
                    "column": col,
                    "kind": "non_numeric",
                    "n": total_rows,
                    "min": "",
                    "max": "",
                    "mean": "",
                    "var_ddof0": "",
                    "var_ddof1": "",
                    "is_zero_variance": u_cnt <= 1,
                    "constant_value": next(iter(non_num_uniques[col])) if u_cnt == 1 else "",
                }
            )
            continue

        st = stats[col]
        var0 = st["m2"] / st["n"] if st["n"] > 0 else 0.0
        var1 = st["m2"] / (st["n"] - 1) if st["n"] > 1 else 0.0
        is_const = st["min"] == st["max"]
        if is_const:
            var0 = 0.0
            var1 = 0.0
            zero_var_cols.append(col)
        elif var0 == 0.0:
            zero_var_cols.append(col)

        rows.append(
            {
                "dataset": dataset_name,
                "column": col,
                "kind": "numeric",
                "n": st["n"],
                "min": st["min"],
                "max": st["max"],
                "mean": st["mean"],
                "var_ddof0": var0,
                "var_ddof1": var1,
                "is_zero_variance": is_const or (var0 == 0.0),
                "constant_value": st["min"] if is_const else "",
            }
        )

    return {
        "dataset": dataset_name,
        "total_rows": total_rows,
        "num_cols_before": len(cols_order),
        "zero_var_cols": zero_var_cols,
        "num_zero_var": len(zero_var_cols),
        "num_cols_after": len(cols_order) - len(zero_var_cols),
        "column_rows": rows,
    }


def drop_zero_var_and_verify(
    dataset_name: str,
    input_dir: Path,
    output_dir: Path,
    drop_cols: list[str],
    non_numeric_cols: set[str],
) -> dict[str, Any]:
    """Drop zero-variance columns, write zstd Parquet, and verify zero remaining constant columns."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pq_files = sorted(input_dir.glob("*.parquet"))
    manifests: list[dict[str, Any]] = []

    for pq_path in pq_files:
        df = pd.read_parquet(pq_path)
        rows_before = int(len(df))
        cols_before = int(len(df.columns))
        df_out = df.drop(columns=drop_cols)
        rows_after = int(len(df_out))
        cols_after = int(len(df_out.columns))
        assert rows_before == rows_after
        assert cols_after == cols_before - len(drop_cols)

        out_path = output_dir / pq_path.name
        table = pa.Table.from_pandas(df_out, preserve_index=False)
        pq.write_table(table, out_path, compression="zstd")
        pq_rows = int(pq.ParquetFile(out_path).metadata.num_rows)
        assert pq_rows == rows_after

        manifests.append(
            {
                "dataset": dataset_name,
                "file": pq_path.name,
                "output_path": str(out_path.relative_to(PROJECT_ROOT)),
                "rows": rows_after,
                "cols_before": cols_before,
                "cols_dropped": len(drop_cols),
                "cols_after": cols_after,
                "parquet_size_bytes": out_path.stat().st_size,
                "parquet_sha256": sha256_file(out_path),
            }
        )
        del table, df_out, df
        gc.collect()

    # Re-scan output directory to prove zero remaining zero-variance columns
    post_check = compute_dataset_variances(dataset_name, output_dir, non_numeric_cols)
    if post_check["num_zero_var"] != 0:
        raise RuntimeError(
            f"Residual zero-variance columns in {dataset_name}: {post_check['zero_var_cols']}"
        )

    return {
        "file_manifests": manifests,
        "post_check_zero_var_count": post_check["num_zero_var"],
        "post_check_total_rows": post_check["total_rows"],
        "post_check_num_cols": post_check["num_cols_before"],
    }


def evaluate_report_match(cic_zero: list[str], lycos_zero: list[str]) -> dict[str, Any]:
    """Compare measured zero-variance columns against report claims (8 CIC; 3 URG LYCOS)."""
    cic_bulk = [c for c in cic_zero if "bulk" in c.lower()]
    cic_exact_match = (
        len(cic_zero) == 8
        and "Bwd PSH Flags" in cic_zero
        and "Bwd URG Flags" in cic_zero
        and len(cic_bulk) == 6
    )

    lycos_urg = [c for c in lycos_zero if "urg" in c.lower()]
    lycos_exact_match = len(lycos_zero) == 3 and len(lycos_urg) == 3

    discrepancies: list[dict[str, Any]] = []
    if not cic_exact_match:
        discrepancies.append(
            {
                "dataset": "CIC-IDS2017",
                "reported": "8 cột (Bwd PSH Flags, Bwd URG Flags, 6 cột Bulk)",
                "measured": f"{len(cic_zero)} cột: {cic_zero}",
            }
        )
    if not lycos_exact_match:
        discrepancies.append(
            {
                "dataset": "LYCOS-IDS2017",
                "reported": "3 cột URG",
                "measured": f"{len(lycos_zero)} cột: {lycos_zero}",
            }
        )

    return {
        "cic_matches_report": cic_exact_match,
        "lycos_matches_report": lycos_exact_match,
        "has_discrepancy": len(discrepancies) > 0,
        "discrepancies": discrepancies,
    }


def write_report(
    results_dir: Path,
    cic_var: dict[str, Any],
    lycos_var: dict[str, Any],
    cic_post: dict[str, Any],
    lycos_post: dict[str, Any],
    match_eval: dict[str, Any],
    disk_and_ram: dict[str, Any],
) -> Path:
    cic_rows_md = "\n".join(
        f"| `{r['column']}` | `{r['constant_value']}` | `{r['var_ddof0']}` | `{r['var_ddof1']}` |"
        for r in cic_var["column_rows"]
        if r["is_zero_variance"]
    )
    lycos_rows_md = "\n".join(
        f"| `{r['column']}` | `{r['constant_value']}` | `{r['var_ddof0']}` | `{r['var_ddof1']}` |"
        for r in lycos_var["column_rows"]
        if r["is_zero_variance"]
    )

    disc_block = (
        "Không có sai lệch so với báo cáo."
        if not match_eval["has_discrepancy"]
        else "\n".join(
            f"- **DISCREPANCY ({d['dataset']})**: Báo cáo: {d['reported']} | Thực đo: {d['measured']}"
            for d in match_eval["discrepancies"]
        )
    )

    md = f"""# Báo cáo loại đặc trưng phương sai bằng 0 — T04 (`SHOR-5`)

- **Thời điểm chạy**: `{now_vn_iso()}`
- **Đối chiếu báo cáo**:
  - CIC-IDS2017: thực đo **{cic_var['num_zero_var']}** cột phương sai 0 (báo cáo: 8 cột — `Bwd PSH Flags`, `Bwd URG Flags`, 6 cột Bulk) → khớp: `{match_eval['cic_matches_report']}`.
  - LYCOS-IDS2017: thực đo **{lycos_var['num_zero_var']}** cột phương sai 0 (báo cáo: 3 cột URG) → khớp: `{match_eval['lycos_matches_report']}`.
  - Ghi chú chênh lệch:
{disc_block}

## Danh sách cột phương sai bằng 0 — CIC-IDS2017 ({cic_var['num_cols_before']} → {cic_var['num_cols_after']} cột, {cic_var['total_rows']:,} dòng)

| Cột bị loại | Giá trị hằng | Phương sai (`ddof=0`) | Phương sai (`ddof=1`) |
| :--- | ---: | ---: | ---: |
{cic_rows_md}

- Kiểm tra lại sau khi loại (`data/processed/t04_no_zero_var/cicids2017/`): còn **{cic_post['post_check_zero_var_count']}** cột phương sai 0 ({cic_post['post_check_num_cols']} cột, {cic_post['post_check_total_rows']:,} dòng).

## Danh sách cột phương sai bằng 0 — LYCOS-IDS2017 ({lycos_var['num_cols_before']} → {lycos_var['num_cols_after']} cột, {lycos_var['total_rows']:,} dòng)

| Cột bị loại | Giá trị hằng | Phương sai (`ddof=0`) | Phương sai (`ddof=1`) |
| :--- | ---: | ---: | ---: |
{lycos_rows_md}

- Kiểm tra lại sau khi loại (`data/processed/t04_no_zero_var/lycos/`): còn **{lycos_post['post_check_zero_var_count']}** cột phương sai 0 ({lycos_post['post_check_num_cols']} cột, {lycos_post['post_check_total_rows']:,} dòng).

## Tài nguyên & ngân sách đĩa
- RAM đỉnh (`PeakWorkingSetSize`): **{disk_and_ram['peak_ram_mb']} MiB**
- `data/raw` = **{disk_and_ram['data_raw_gb']} GB**, `data/processed` = **{disk_and_ram['data_processed_gb']} GB**, tổng = **{disk_and_ram['total_data_gb']} GB** (`<= 10 GB`: `{disk_and_ram['within_10gb_budget']}`)
- Dung lượng trống ổ `D:`: **{disk_and_ram['disk_free_gb']} GB** (`>= 20 GB`: `{disk_and_ram['above_20gb_floor']}`)
"""
    report_path = results_dir / "zero_variance_report.md"
    report_path.write_text(md, encoding="utf-8")
    return report_path


def main() -> None:
    tmp_dir = PROJECT_ROOT / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)

    results_dir = PROJECT_ROOT / "results" / "T04"
    results_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    cic_in = PROJECT_ROOT / "data" / "processed" / "t03_clean" / "cicids2017"
    lycos_in = PROJECT_ROOT / "data" / "processed" / "t03_clean" / "lycos"
    cic_out = PROJECT_ROOT / "data" / "processed" / "t04_no_zero_var" / "cicids2017"
    lycos_out = PROJECT_ROOT / "data" / "processed" / "t04_no_zero_var" / "lycos"

    cic_var = compute_dataset_variances("CIC-IDS2017", cic_in, CIC_NON_NUMERIC_COLS)
    lycos_var = compute_dataset_variances("LYCOS-IDS2017", lycos_in, LYCOS_NON_NUMERIC_COLS)

    var_fields = [
        "dataset",
        "column",
        "kind",
        "n",
        "min",
        "max",
        "mean",
        "var_ddof0",
        "var_ddof1",
        "is_zero_variance",
        "constant_value",
    ]
    for fname, res in (("column_variance_cic.csv", cic_var), ("column_variance_lycos.csv", lycos_var)):
        with (results_dir / fname).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=var_fields)
            w.writeheader()
            for r in res["column_rows"]:
                w.writerow(r)

    cic_post = drop_zero_var_and_verify(
        "CIC-IDS2017", cic_in, cic_out, cic_var["zero_var_cols"], CIC_NON_NUMERIC_COLS
    )
    lycos_post = drop_zero_var_and_verify(
        "LYCOS-IDS2017", lycos_in, lycos_out, lycos_var["zero_var_cols"], LYCOS_NON_NUMERIC_COLS
    )

    manifest_path = results_dir / "t04_manifest.csv"
    m_fields = [
        "dataset",
        "file",
        "output_path",
        "rows",
        "cols_before",
        "cols_dropped",
        "cols_after",
        "parquet_size_bytes",
        "parquet_sha256",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=m_fields)
        w.writeheader()
        for r in cic_post["file_manifests"] + lycos_post["file_manifests"]:
            w.writerow(r)

    match_eval = evaluate_report_match(cic_var["zero_var_cols"], lycos_var["zero_var_cols"])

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

    summary = {
        "timestamp": now_vn_iso(),
        "duration_sec": round(time.perf_counter() - t0, 2),
        "CIC-IDS2017": {
            "total_rows": cic_var["total_rows"],
            "cols_before": cic_var["num_cols_before"],
            "cols_dropped": cic_var["num_zero_var"],
            "cols_after": cic_var["num_cols_after"],
            "zero_var_cols": cic_var["zero_var_cols"],
            "post_check_zero_var_count": cic_post["post_check_zero_var_count"],
        },
        "LYCOS-IDS2017": {
            "total_rows": lycos_var["total_rows"],
            "cols_before": lycos_var["num_cols_before"],
            "cols_dropped": lycos_var["num_zero_var"],
            "cols_after": lycos_var["num_cols_after"],
            "zero_var_cols": lycos_var["zero_var_cols"],
            "post_check_zero_var_count": lycos_post["post_check_zero_var_count"],
        },
        "report_comparison": match_eval,
        "disk_and_ram": disk_and_ram,
    }
    (results_dir / "zero_variance_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    report_path = write_report(
        results_dir, cic_var, lycos_var, cic_post, lycos_post, match_eval, disk_and_ram
    )

    save_run_config(
        output_dir=results_dir,
        ticket="SHOR-5/T04",
        seed=[],
        params={
            "variance_method": "Chan_parallel_variance_plus_global_min_eq_max",
            "parquet_compression": "zstd",
        },
        extra={
            "duration_sec": summary["duration_sec"],
            "disk_and_ram": disk_and_ram,
            "CIC-IDS2017": summary["CIC-IDS2017"],
            "LYCOS-IDS2017": summary["LYCOS-IDS2017"],
            "report_comparison": match_eval,
            "artifacts": {
                "cic_var_csv": "results/T04/column_variance_cic.csv",
                "lycos_var_csv": "results/T04/column_variance_lycos.csv",
                "summary_json": "results/T04/zero_variance_summary.json",
                "manifest_csv": "results/T04/t04_manifest.csv",
                "report_md": str(report_path.relative_to(PROJECT_ROOT)),
            },
        },
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
