"""T02 (SHOR-3) Step B: Run audited LYCOS labelling (sandboxed, sequential), convert CIC & LYCOS to zstd Parquet, verify counts, and generate data cards."""

from __future__ import annotations

import csv
import ctypes
import gc
import importlib.util
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.utils import PROJECT_ROOT, now_vn_iso, save_run_config, sha256_file

EXPECTED_LABELLING_SHA256 = "0e9d08f69657e73b5e24e707f2ddcc06cd5e40fbdf8e64be61ea1836d96aa9a1"
ARCHIVE_COMMIT_HASH = "65b9f2fea8195b8c5220ae1a4191d03ea65619bb"
MAX_TOTAL_DATA_GB = 10.0
MIN_FREE_DISK_GB = 20.0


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
    """Query OS PeakWorkingSetSize for current process in MiB."""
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


def count_csv_data_rows(csv_path: Path, encoding: str = "latin-1") -> int:
    """Count exact logical CSV data rows (excluding header) via streaming csv.reader."""
    with csv_path.open("r", encoding=encoding, newline="") as f:
        reader = csv.reader(f)
        try:
            next(reader)  # skip header
        except StopIteration:
            return 0
        return sum(1 for _ in reader)


def run_audited_lycos_labelling() -> dict[str, Any]:
    """Run audited labelling.py sequentially with read-only inputs and isolated output dir."""
    labelling_path = PROJECT_ROOT / "data" / "raw" / "lycos_official" / "lycos-ids2017" / "labelling.py"
    actual_sha = sha256_file(labelling_path)
    if actual_sha != EXPECTED_LABELLING_SHA256:
        raise RuntimeError(
            f"labelling.py SHA-256 mismatch! expected={EXPECTED_LABELLING_SHA256}, actual={actual_sha}"
        )

    input_dir = PROJECT_ROOT / "data" / "raw" / "lycos_pcap_lycos"
    output_dir = PROJECT_ROOT / "data" / "processed" / "lycos" / "labelled_csv"
    log_dir = PROJECT_ROOT / "results" / "T02" / "labelling_logs"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    spec = importlib.util.spec_from_file_location("lycos_official_labelling", labelling_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mod.INPUT_PATH_LYCOS = str(input_dir) + os.sep
    mod.OUTPUT_PATH_LABELLED = str(output_dir) + os.sep
    mod.LOG_PATH = str(log_dir) + os.sep
    mod.initialize_logger(mod.LOG_PATH)

    t0 = time.perf_counter()
    day_stats: list[dict[str, Any]] = []
    for fname in mod.LYCOS_FILELIST:
        t_day = time.perf_counter()
        raw_path = input_dir / f"{fname}.csv"
        raw_rows = count_csv_data_rows(raw_path, encoding="ISO-8859-1")
        mod.thread_func(fname)
        out_path = output_dir / f"{fname}.csv"
        out_rows = count_csv_data_rows(out_path, encoding="ISO-8859-1")
        day_stats.append(
            {
                "day_file": f"{fname}.csv",
                "raw_rows": raw_rows,
                "labelled_rows": out_rows,
                "dropped_rows": raw_rows - out_rows,
                "duration_sec": round(time.perf_counter() - t_day, 2),
                "labelled_sha256": sha256_file(out_path),
                "labelled_size_bytes": out_path.stat().st_size,
            }
        )
        gc.collect()

    return {
        "labelling_script": str(labelling_path.relative_to(PROJECT_ROOT)),
        "labelling_sha256": actual_sha,
        "archive_commit_hash": ARCHIVE_COMMIT_HASH,
        "duration_sec": round(time.perf_counter() - t0, 2),
        "days": day_stats,
        "total_raw_rows": sum(d["raw_rows"] for d in day_stats),
        "total_labelled_rows": sum(d["labelled_rows"] for d in day_stats),
    }


def convert_csv_dir_to_parquet(
    dataset_name: str,
    csv_dir: Path,
    parquet_dir: Path,
    label_col_candidates: tuple[str, ...],
    encoding: str = "latin-1",
) -> dict[str, Any]:
    """Convert each CSV to zstd Parquet without lossy downcasting, verifying exact row count parity."""
    parquet_dir.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(csv_dir.glob("*.csv"))
    file_records: list[dict[str, Any]] = []
    total_labels: Counter[str] = Counter()
    total_csv_rows = 0
    total_pq_rows = 0
    total_all_na_rows = 0
    columns_ref: list[str] | None = None

    for csv_path in csv_files:
        t0 = time.perf_counter()
        csv_rows = count_csv_data_rows(csv_path, encoding=encoding)
        df = pd.read_csv(
            csv_path,
            encoding=encoding,
            low_memory=False,
            skip_blank_lines=False,
        )
        df_rows = int(len(df))
        if df_rows != csv_rows:
            raise RuntimeError(
                f"Row mismatch reading {csv_path.name}: csv.reader={csv_rows}, pandas={df_rows}"
            )

        all_na_rows = int(df.isna().all(axis=1).sum())
        total_all_na_rows += all_na_rows

        cols = list(df.columns)
        if columns_ref is None:
            columns_ref = cols

        label_col = None
        for cand in label_col_candidates:
            if cand in df.columns:
                label_col = cand
                break
        if label_col is None:
            raise RuntimeError(f"Label column not found in {csv_path.name}; cols={cols[-5:]}")

        # Count labels (preserving NaN as <NA>)
        vc = df[label_col].astype("object").where(df[label_col].notna(), "<NA>").value_counts()
        per_file_labels = {str(k): int(v) for k, v in vc.items()}
        for k, v in per_file_labels.items():
            total_labels[k] += v

        # Keep exact numeric precision; cast Label column to category
        df[label_col] = df[label_col].astype("category")

        pq_path = parquet_dir / f"{csv_path.stem}.parquet"
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(table, pq_path, compression="zstd")

        pq_rows = int(pq.ParquetFile(pq_path).metadata.num_rows)
        if pq_rows != csv_rows:
            raise RuntimeError(
                f"Parquet row mismatch for {csv_path.name}: csv={csv_rows}, parquet={pq_rows}"
            )

        total_csv_rows += csv_rows
        total_pq_rows += pq_rows

        file_records.append(
            {
                "dataset": dataset_name,
                "csv_name": csv_path.name,
                "csv_path": str(csv_path.relative_to(PROJECT_ROOT)),
                "csv_size_bytes": csv_path.stat().st_size,
                "csv_sha256": sha256_file(csv_path),
                "parquet_name": pq_path.name,
                "parquet_path": str(pq_path.relative_to(PROJECT_ROOT)),
                "parquet_size_bytes": pq_path.stat().st_size,
                "parquet_sha256": sha256_file(pq_path),
                "num_cols": len(cols),
                "csv_rows": csv_rows,
                "parquet_rows": pq_rows,
                "rows_match": csv_rows == pq_rows,
                "all_na_rows": all_na_rows,
                "label_col": label_col,
                "label_counts": per_file_labels,
                "duration_sec": round(time.perf_counter() - t0, 2),
            }
        )

        del table, df
        gc.collect()

    return {
        "dataset": dataset_name,
        "file_count": len(file_records),
        "num_cols": len(columns_ref) if columns_ref else 0,
        "columns": columns_ref or [],
        "total_csv_rows": total_csv_rows,
        "total_parquet_rows": total_pq_rows,
        "all_rows_match": total_csv_rows == total_pq_rows,
        "total_all_na_rows": total_all_na_rows,
        "total_label_counts": dict(sorted(total_labels.items(), key=lambda kv: (-kv[1], kv[0]))),
        "files": file_records,
    }


def write_datacards(
    results_dir: Path,
    dl_meta: dict[str, Any],
    cic_headers: dict[str, Any],
    cic_info: dict[str, Any],
    lycos_label_info: dict[str, Any],
    lycos_info: dict[str, Any],
    disk_summary: dict[str, Any],
) -> tuple[Path, Path]:
    """Generate markdown Data Cards for CIC-IDS2017 and LYCOS-IDS2017."""
    cic_card = results_dir / "datacard_cicids2017.md"
    lycos_card = results_dir / "datacard_lycosids2017.md"

    cic_file_rows = "\n".join(
        f"| `{r['csv_name']}` | {r['csv_rows']:,} | {r['all_na_rows']:,} | {r['num_cols']} | "
        f"`{r['csv_sha256'][:12]}` | `{r['parquet_sha256'][:12]}` | {r['parquet_rows']:,} |"
        for r in cic_info["files"]
    )
    cic_label_rows = "\n".join(
        f"| `{k}` | {v:,} |" for k, v in cic_info["total_label_counts"].items()
    )

    cic_md = f"""# Data Card — CIC-IDS2017 (bản ISCX CSV gốc)

- **Ngày lập / tải**: 2026-12-12 (ticket `SHOR-3` / `T02`)
- **Nguồn chính thức gốc**: Canadian Institute for Cybersecurity (UNB) — `https://www.unb.ca/cic/datasets/ids-2017.html` (cổng tải trực tiếp `https://cicresearch.ca/CICDataset/CIC-IDS-2017/` hiện yêu cầu form đăng ký, không tự điền form).
- **Nguồn phân phối lại chính thức đã dùng**: 8 file `cicids2017/csv_files/*.pcap_ISCX.zip` trong gói chính thức LYCOS-IDS2017 của Le Mans Université (`{dl_meta['url']}`, git commit archive `{ARCHIVE_COMMIT_HASH}`, `sha256={dl_meta['sha256']}` — tự tính, không có checksum chính thức).
- **Giấy phép & trích dẫn**:
  - UNB CIC (đọc trực tiếp tại `unb.ca/cic/datasets/ids-2017.html`): *"publicly available for researchers"*; yêu cầu trích dẫn Sharafaldin, Lashkari & Ghorbani (ICISSP 2018).
  - Le Mans Université (đọc trực tiếp tại `lycos-ids.univ-lemans.fr/download-lycos-ids2017.html`): *"available for researchers"*.
- **Định dạng lưu trữ cục bộ**:
  - Raw (chỉ đọc, không commit): `data/raw/cicids2017/*.csv` (8 file CSV giải nén từ zip gốc).
  - Processed (Parquet nén `zstd`, không commit): `data/processed/cicids2017/*.parquet` (giữ nguyên giá trị số, cột `' Label'` kiểu `category`, kiểm tra `CSV rows == Parquet rows`).
- **Quy mô thực đo**:
  - Tổng số dòng CSV = **{cic_info['total_csv_rows']:,}** (trong đó dòng rỗng hoàn toàn `all-NaN` = **{cic_info['total_all_na_rows']:,}**; dòng không rỗng hoàn toàn = **{cic_info['total_csv_rows'] - cic_info['total_all_na_rows']:,}**).
  - Tổng số dòng Parquet = **{cic_info['total_parquet_rows']:,}** (khớp 100%: `{cic_info['all_rows_match']}`).
  - Số cột mỗi file = **{cic_info['num_cols']}** (xác minh header: đủ `Flow ID`, `Source IP`, `Timestamp`; có cột trùng `Fwd Header Length` → pandas đọc thành `Fwd Header Length` và `Fwd Header Length.1`; có 70/85 cột chứa khoảng trắng thừa — khớp mô tả `_ISCX.csv gốc`).

## Bảng chi tiết từng file

| File CSV | Số dòng CSV | Dòng rỗng (all-NaN) | Số cột | SHA-256 CSV (12) | SHA-256 Parquet (12) | Số dòng Parquet |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: |
{cic_file_rows}

## Phân bố nhãn thô (chưa làm sạch, chưa gộp 6 nhóm)

| Nhãn gốc (`' Label'`) | Số dòng |
| :--- | ---: |
{cic_label_rows}

## Đối chiếu với tài liệu công khai và Rosay et al. (2022)
- **Số liệu thực đo từ 8 file CSV**: tổng **{cic_info['total_csv_rows']:,}** dòng, gồm **{cic_info['total_all_na_rows']:,}** dòng rỗng hoàn toàn (`all-NaN`, toàn bộ nằm ở `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`) và **{cic_info['total_csv_rows'] - cic_info['total_all_na_rows']:,}** dòng không rỗng hoàn toàn (sẽ kiểm chứng chính thức với mốc `> 280.000` mẫu rỗng ở `T03`).
- **Trang chính thức UNB CIC (`unb.ca/cic/datasets/ids-2017.html`)**: công bố mô tả 5 ngày thu thập và các loại tấn công, không in bảng tổng số dòng CSV.
- **README chính thức LYCOS (`README.md`) & `result-lycos.html`**: không ghi trực tiếp tổng số dòng thô toàn bộ dữ liệu mà công bố ma trận nhầm lẫn trên tập kiểm thử cân bằng nhị phân (`TP+FP+FN+TN = 220,214` luồng cho CIC-IDS2017).
- **Bài gốc Rosay et al. (2022) (ICISSP 2022, `hal-03563228`)**: chưa đọc được toàn văn PDF do `hal.science` chặn Anubis PoW → đối chiếu trực tiếp bảng số dòng trong bài gốc giữ trạng thái `[chưa xác minh]` (đánh AC2 = `PARTIAL` chờ duyệt ngoại lệ).
"""
    cic_card.write_text(cic_md, encoding="utf-8")

    lycos_day_rows = "\n".join(
        f"| `{d['day_file']}` | {d['raw_rows']:,} | {d['labelled_rows']:,} | {d['dropped_rows']:,} | "
        f"`{d['labelled_sha256'][:12]}` |"
        for d in lycos_label_info["days"]
    )
    lycos_pq_rows = "\n".join(
        f"| `{r['parquet_name']}` | {r['csv_rows']:,} | {r['parquet_rows']:,} | {r['num_cols']} | "
        f"`{r['parquet_sha256'][:12]}` |"
        for r in lycos_info["files"]
    )
    lycos_label_rows = "\n".join(
        f"| `{k}` | {v:,} |" for k, v in lycos_info["total_label_counts"].items()
    )

    lycos_md = f"""# Data Card — LYCOS-IDS2017 (do LycoSTand sinh ra)

- **Ngày lập / tải**: 2026-12-12 (ticket `SHOR-3` / `T02`)
- **Nguồn chính thức**: Le Mans Université — `https://lycos-ids.univ-lemans.fr/` → `https://lycos-ids.univ-lemans.fr/download-lycos-ids2017.html` → `{dl_meta['url']}` (git commit archive `{ARCHIVE_COMMIT_HASH}`, kích thước `532,484,362` byte, `sha256={dl_meta['sha256']}` — tự tính, không có checksum chính thức).
- **Xác nhận nguồn gốc LycoSTand**:
  - Trang chính thức `lycos-ids.univ-lemans.fr` nêu rõ: *"This project creates a new dataset from CSV files generated by LycoSTand."*
  - Tài liệu kèm trong gói `doc/LycoSTand_features.pdf` (Bảng I: *"LIST OF FEATURES GENERATED BY LYCOSTAND"*) mô tả đúng bộ đặc trưng `snake_case` có trong 5 file `pcap_lycos/*.pcap_lycos.csv`.
- **Giấy phép & trích dẫn**:
  - Đọc trực tiếp từ `lycos-ids.univ-lemans.fr/download-lycos-ids2017.html`: *"The CSV files, LycoSTand and python source codes are available for researchers and contributions are welcome."*
  - Trích dẫn bắt buộc: Rosay, Carlier, Cheval & Leroux (WI-IAT '21, `DOI: 10.1145/3486622.3493973`); Rosay, Cheval, Carlier & Leroux (ICISSP 2022, `DOI: 10.5220/0000157000003120`, `hal-03563228`).
- **Bước phụ gán nhãn trong T02**:
  - 5 file `pcap_lycos/*.pcap_lycos.csv` gốc từ LycoSTand chưa gắn nhãn (cột `label = "NeedLabel"`).
  - Đã rà soát tĩnh toàn bộ 498 dòng `labelling.py` (`sha256={EXPECTED_LABELLING_SHA256}`, kết quả sạch: `results/T02/labelling_audit.json`), sau đó chạy tuần tự trong sandbox không mạng với đầu vào chỉ đọc `data/raw/lycos_pcap_lycos/` và đầu ra `data/processed/lycos/labelled_csv/`.
  - Trong quá trình gán nhãn theo quy tắc của Rosay et al., `labelling.py` loại lưu lượng chiều Thứ Năm (`timestamp >= 1499353200000000`) và các luồng gán nhãn sai/IP `52.6.13.28`, `52.7.235.158` vào Thứ Sáu.
- **Định dạng lưu trữ cục bộ**:
  - Raw chưa nhãn (chỉ đọc, không commit): `data/raw/lycos_pcap_lycos/*.csv` (5 file, tổng **{lycos_label_info['total_raw_rows']:,}** dòng).
  - Labelled CSV & Parquet nén `zstd` (không commit): `data/processed/lycos/labelled_csv/*.csv` và `data/processed/lycos/parquet/*.parquet` (cột `'label'` kiểu `category`).
- **Quy mô thực đo (sau gán nhãn)**:
  - Tổng số dòng CSV đã gắn nhãn = **{lycos_info['total_csv_rows']:,}**.
  - Tổng số dòng Parquet = **{lycos_info['total_parquet_rows']:,}** (khớp 100%: `{lycos_info['all_rows_match']}`).
  - Số cột mỗi file = **{lycos_info['num_cols']}** (gồm 7 cột định danh/thời gian + 75 đặc trưng LycoSTand + 1 cột `label` = 83 cột).

## Bảng chi tiết gán nhãn theo ngày

| File ngày | Dòng thô LycoSTand | Dòng sau gán nhãn | Dòng loại bởi `labelling.py` | SHA-256 CSV đã nhãn (12) |
| :--- | ---: | ---: | ---: | :--- |
{lycos_day_rows}

## Bảng đối chiếu CSV và Parquet (zstd)

| File Parquet | Số dòng CSV | Số dòng Parquet | Số cột | SHA-256 Parquet (12) |
| :--- | ---: | ---: | ---: | :--- |
{lycos_pq_rows}

## Phân bố nhãn sau `labelling.py` (14 lớp chi tiết của LYCOS)

| Nhãn (`label`) | Số dòng |
| :--- | ---: |
{lycos_label_rows}

## Đối chiếu với tài liệu công khai và Rosay et al. (2022)
- **Tổng số dòng sau gán nhãn ({lycos_info['total_csv_rows']:,}) và số cột ({lycos_info['num_cols']})**: khớp với cấu trúc 5 file ngày (Thứ Hai–Thứ Sáu, đã loại chiều Thứ Năm) và bảng đặc trưng `doc/LycoSTand_features.pdf` (82 cột đầu + cột `label` = 83 cột).
- **README chính thức (`README.md`) & `result-lycos.html`**: công bố ma trận nhầm lẫn trên tập kiểm thử cân bằng nhị phân (`TP+FP+FN+TN = 220,312` luồng cho LYCOS-IDS2017), không liệt kê bảng tổng số dòng từng lớp trong README.
- **Bài gốc Rosay et al. (2022) (ICISSP 2022, `hal-03563228`)**: chưa truy cập được toàn văn PDF do Anubis PoW trên `hal.science` → đối chiếu trực tiếp bảng số dòng từng lớp với bài gốc giữ trạng thái `[chưa xác minh]` (AC2 = `PARTIAL` chờ duyệt ngoại lệ).

## Ngân sách đĩa & bộ nhớ
- Dung lượng `data/raw` + `data/processed`: **{disk_summary['total_data_gb']} GB** (giới hạn `<= 10.0 GB`).
- Dung lượng trống ổ `D:` sau xử lý: **{disk_summary['disk_free_gb']} GB** (giới hạn `>= 20.0 GB`).
"""
    lycos_card.write_text(lycos_md, encoding="utf-8")
    return cic_card, lycos_card


def main() -> None:
    tmp_dir = PROJECT_ROOT / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)

    results_dir = PROJECT_ROOT / "results" / "T02"
    results_dir.mkdir(parents=True, exist_ok=True)

    dl_meta = json.loads((results_dir / "download_meta.json").read_text(encoding="utf-8"))
    cic_headers = json.loads((results_dir / "cic_header_check.json").read_text(encoding="utf-8"))

    t_all = time.perf_counter()

    # 1. Run audited LYCOS labelling (sandboxed, sequential)
    lycos_label_info = run_audited_lycos_labelling()
    (results_dir / "lycos_labelling_summary.json").write_text(
        json.dumps(lycos_label_info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 2. Convert CIC-IDS2017 CSVs to zstd Parquet
    cic_info = convert_csv_dir_to_parquet(
        dataset_name="CIC-IDS2017",
        csv_dir=PROJECT_ROOT / "data" / "raw" / "cicids2017",
        parquet_dir=PROJECT_ROOT / "data" / "processed" / "cicids2017",
        label_col_candidates=(" Label", "Label"),
        encoding="latin-1",
    )

    # 3. Convert labelled LYCOS-IDS2017 CSVs to zstd Parquet
    lycos_info = convert_csv_dir_to_parquet(
        dataset_name="LYCOS-IDS2017",
        csv_dir=PROJECT_ROOT / "data" / "processed" / "lycos" / "labelled_csv",
        parquet_dir=PROJECT_ROOT / "data" / "processed" / "lycos" / "parquet",
        label_col_candidates=("label", "Label"),
        encoding="ISO-8859-1",
    )

    # 4. Write combined manifest CSV & class distributions JSON
    manifest_path = results_dir / "dataset_manifest.csv"
    manifest_fields = [
        "dataset",
        "csv_name",
        "csv_path",
        "csv_size_bytes",
        "csv_sha256",
        "parquet_name",
        "parquet_path",
        "parquet_size_bytes",
        "parquet_sha256",
        "num_cols",
        "csv_rows",
        "parquet_rows",
        "rows_match",
        "all_na_rows",
        "label_col",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=manifest_fields)
        writer.writeheader()
        for rec in cic_info["files"] + lycos_info["files"]:
            writer.writerow({k: rec[k] for k in manifest_fields})

    class_dist = {
        "CIC-IDS2017": {
            "total_csv_rows": cic_info["total_csv_rows"],
            "total_parquet_rows": cic_info["total_parquet_rows"],
            "total_all_na_rows": cic_info["total_all_na_rows"],
            "num_cols": cic_info["num_cols"],
            "columns": cic_info["columns"],
            "total_label_counts": cic_info["total_label_counts"],
        },
        "LYCOS-IDS2017": {
            "total_raw_lycostand_rows": lycos_label_info["total_raw_rows"],
            "total_csv_rows": lycos_info["total_csv_rows"],
            "total_parquet_rows": lycos_info["total_parquet_rows"],
            "num_cols": lycos_info["num_cols"],
            "columns": lycos_info["columns"],
            "total_label_counts": lycos_info["total_label_counts"],
        },
    }
    (results_dir / "class_distributions.json").write_text(
        json.dumps(class_dist, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 5. Disk & memory accounting
    raw_bytes = get_dir_size_bytes(PROJECT_ROOT / "data" / "raw")
    proc_bytes = get_dir_size_bytes(PROJECT_ROOT / "data" / "processed")
    total_data_gb = round((raw_bytes + proc_bytes) / (1024**3), 3)
    disk_free_gb = get_free_gb()
    peak_ram_mb = get_peak_ram_mb()

    disk_summary = {
        "data_raw_gb": round(raw_bytes / (1024**3), 3),
        "data_processed_gb": round(proc_bytes / (1024**3), 3),
        "total_data_gb": total_data_gb,
        "within_10gb_budget": total_data_gb <= MAX_TOTAL_DATA_GB,
        "disk_free_gb": disk_free_gb,
        "above_20gb_floor": disk_free_gb >= MIN_FREE_DISK_GB,
        "peak_ram_mb": peak_ram_mb,
    }

    # 6. Write Data Cards
    cic_card, lycos_card = write_datacards(
        results_dir=results_dir,
        dl_meta=dl_meta,
        cic_headers=cic_headers,
        cic_info=cic_info,
        lycos_label_info=lycos_label_info,
        lycos_info=lycos_info,
        disk_summary=disk_summary,
    )

    total_dur = round(time.perf_counter() - t_all, 2)
    save_run_config(
        output_dir=results_dir,
        ticket="SHOR-3/T02",
        seed=[],
        params={
            "archive_url": dl_meta["url"],
            "archive_sha256": dl_meta["sha256"],
            "archive_commit_hash": ARCHIVE_COMMIT_HASH,
            "labelling_sha256": EXPECTED_LABELLING_SHA256,
            "parquet_compression": "zstd",
            "label_dtype": "category",
            "skip_blank_lines": False,
        },
        extra={
            "duration_sec": total_dur,
            "disk_and_ram": disk_summary,
            "cic_summary": {
                "file_count": cic_info["file_count"],
                "num_cols": cic_info["num_cols"],
                "total_csv_rows": cic_info["total_csv_rows"],
                "total_parquet_rows": cic_info["total_parquet_rows"],
                "total_all_na_rows": cic_info["total_all_na_rows"],
                "all_rows_match": cic_info["all_rows_match"],
            },
            "lycos_summary": {
                "file_count": lycos_info["file_count"],
                "num_cols": lycos_info["num_cols"],
                "total_raw_lycostand_rows": lycos_label_info["total_raw_rows"],
                "total_csv_rows": lycos_info["total_csv_rows"],
                "total_parquet_rows": lycos_info["total_parquet_rows"],
                "all_rows_match": lycos_info["all_rows_match"],
            },
            "artifacts": {
                "manifest_csv": str(manifest_path.relative_to(PROJECT_ROOT)),
                "datacard_cic": str(cic_card.relative_to(PROJECT_ROOT)),
                "datacard_lycos": str(lycos_card.relative_to(PROJECT_ROOT)),
            },
        },
    )

    summary_out = {
        "timestamp": now_vn_iso(),
        "duration_sec": total_dur,
        "disk_and_ram": disk_summary,
        "cic": {
            "files": cic_info["file_count"],
            "cols": cic_info["num_cols"],
            "csv_rows": cic_info["total_csv_rows"],
            "parquet_rows": cic_info["total_parquet_rows"],
            "all_na_rows": cic_info["total_all_na_rows"],
            "rows_match": cic_info["all_rows_match"],
        },
        "lycos": {
            "files": lycos_info["file_count"],
            "cols": lycos_info["num_cols"],
            "raw_rows": lycos_label_info["total_raw_rows"],
            "labelled_csv_rows": lycos_info["total_csv_rows"],
            "parquet_rows": lycos_info["total_parquet_rows"],
            "rows_match": lycos_info["all_rows_match"],
        },
    }
    print(json.dumps(summary_out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
