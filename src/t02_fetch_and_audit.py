"""T02 (SHOR-3) Step A: Safe download, zip-slip verification, CIC header check, and static audit of labelling.py.

Never executes any code from downloaded archives.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any

from src.utils import PROJECT_ROOT, now_vn_iso, sha256_file

OFFICIAL_ARCHIVE_URL = "https://maupiti-git.univ-lemans.fr/lycos/lycos-ids2017/archive/master.zip"
MIN_FREE_GB_AFTER_DOWNLOAD = 20.0
MAX_TOTAL_EXTRACT_BYTES = 6 * (1024**3)  # 6 GB hard cap

ALLOWED_OUTER_PATTERNS = (
    "/cicids2017/csv_files/",
    "/pcap_lycos/",
    "/labelling.py",
    "/readme",
    "/doc/",
)


def configure_temp_on_d() -> Path:
    """Keep TMP/TEMP inside workspace on D: drive."""
    tmp_dir = PROJECT_ROOT / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)
    return tmp_dir


def get_free_gb(path: Path = PROJECT_ROOT) -> float:
    drive = path.drive + "\\" if path.drive else str(path)
    _, _, free = shutil.disk_usage(drive)
    return free / (1024**3)


def check_remote_size_bytes(url: str) -> int | None:
    proc = subprocess.run(
        ["curl.exe", "-sI", "--max-time", "30", url],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        if line.lower().startswith("content-length:"):
            val = line.split(":", 1)[1].strip()
            if val.isdigit():
                return int(val)
    return None


def download_archive(url: str, dest: Path) -> dict[str, Any]:
    """Download archive after checking disk budget (>= 20 GB free remaining)."""
    free_before_gb = get_free_gb()
    remote_bytes = check_remote_size_bytes(url)
    expected_gb = (remote_bytes / (1024**3)) if remote_bytes else 0.6

    if dest.exists() and remote_bytes and dest.stat().st_size == remote_bytes:
        return {
            "status": "reused_existing",
            "url": url,
            "path": str(dest),
            "size_bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "free_before_gb": round(free_before_gb, 3),
            "free_after_gb": round(get_free_gb(), 3),
            "duration_sec": 0.0,
            "checksum_note": "tự tính, không có checksum chính thức",
        }

    if free_before_gb - expected_gb < MIN_FREE_GB_AFTER_DOWNLOAD:
        raise RuntimeError(
            f"Disk budget violated: free_before={free_before_gb:.2f}GB, "
            f"download={expected_gb:.2f}GB, min_required_after={MIN_FREE_GB_AFTER_DOWNLOAD}GB"
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = configure_temp_on_d() / (dest.name + ".part")
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["curl.exe", "-fSL", "--retry", "2", "--max-time", "900", "-o", str(tmp_dest), url],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    dur = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"Download failed (exit={proc.returncode}): {proc.stderr.strip()}")

    shutil.move(str(tmp_dest), str(dest))
    free_after_gb = get_free_gb()
    if free_after_gb < MIN_FREE_GB_AFTER_DOWNLOAD:
        raise RuntimeError(
            f"Disk budget violated after download: free_after={free_after_gb:.2f}GB < {MIN_FREE_GB_AFTER_DOWNLOAD}GB"
        )

    return {
        "status": "downloaded",
        "url": url,
        "path": str(dest),
        "size_bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "free_before_gb": round(free_before_gb, 3),
        "free_after_gb": round(free_after_gb, 3),
        "duration_sec": dur,
        "checksum_note": "tự tính, không có checksum chính thức",
    }


def validate_zip_members(zf: zipfile.ZipFile, max_bytes: int = MAX_TOTAL_EXTRACT_BYTES) -> dict[str, Any]:
    """Validate zip against zip-slip (absolute paths or '..') and total uncompressed size."""
    members: list[dict[str, Any]] = []
    total_uncompressed = 0
    for info in zf.infolist():
        name = info.filename
        norm = name.replace("\\", "/")
        parts = [p for p in norm.split("/") if p]
        if (
            norm.startswith("/")
            or re.match(r"^[A-Za-z]:", norm)
            or ".." in parts
        ):
            raise ValueError(f"Unsafe zip member path detected (zip-slip): {name}")
        total_uncompressed += info.file_size
        members.append(
            {
                "filename": name,
                "compress_size": info.compress_size,
                "file_size": info.file_size,
                "is_dir": info.is_dir(),
            }
        )
    if total_uncompressed > max_bytes:
        raise ValueError(
            f"Zip uncompressed size {total_uncompressed} bytes exceeds limit {max_bytes} bytes"
        )
    comment = zf.comment.decode("utf-8", errors="replace").strip() if zf.comment else ""
    return {
        "member_count": len(members),
        "total_uncompressed_bytes": total_uncompressed,
        "zip_comment": comment,
        "members": members,
    }


def _is_allowed_outer_member(filename: str) -> bool:
    norm = "/" + filename.replace("\\", "/").lstrip("/")
    low = norm.lower()
    if any(pat in low for pat in ALLOWED_OUTER_PATTERNS):
        return True
    if low.endswith("readme.txt") or low.endswith("readme.md"):
        return True
    return False


def safe_extract_outer(archive_path: Path, extract_root: Path, results_dir: Path) -> dict[str, Any]:
    """Validate and selectively extract allowed files from the official LYCOS archive."""
    with zipfile.ZipFile(archive_path, "r") as zf:
        audit = validate_zip_members(zf, MAX_TOTAL_EXTRACT_BYTES)
        manifest_path = results_dir / "outer_zip_manifest.csv"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["filename", "compress_size", "file_size", "is_dir", "selected"]
            )
            writer.writeheader()
            extracted_files: list[str] = []
            selected_uncompressed = 0
            for m in audit["members"]:
                selected = (not m["is_dir"]) and _is_allowed_outer_member(m["filename"])
                writer.writerow({**m, "selected": selected})
                if selected:
                    selected_uncompressed += m["file_size"]
                    target = (extract_root / m["filename"]).resolve()
                    if not target.is_relative_to(extract_root.resolve()):
                        raise ValueError(f"Target escapes extract_root: {target}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(m["filename"], "r") as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst, length=1024 * 1024)
                    extracted_files.append(str(target.relative_to(PROJECT_ROOT)))

    return {
        "zip_comment": audit["zip_comment"],
        "outer_member_count": audit["member_count"],
        "outer_total_uncompressed_bytes": audit["total_uncompressed_bytes"],
        "selected_count": len(extracted_files),
        "selected_uncompressed_bytes": selected_uncompressed,
        "manifest_csv": str(manifest_path.relative_to(PROJECT_ROOT)),
        "extracted_files": extracted_files,
    }


def safe_extract_inner_zips(
    zip_dir: Path,
    dest_dir: Path,
    cumulative_budget_bytes: int,
) -> dict[str, Any]:
    """Validate and extract inner daily .zip files into dest_dir with cumulative size check."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_files = sorted(zip_dir.glob("*.zip"))
    records: list[dict[str, Any]] = []
    total_extracted = 0

    for zp in zip_files:
        with zipfile.ZipFile(zp, "r") as zf:
            audit = validate_zip_members(zf, cumulative_budget_bytes - total_extracted)
            total_extracted += audit["total_uncompressed_bytes"]
            if total_extracted > cumulative_budget_bytes:
                raise ValueError(
                    f"Cumulative extracted size {total_extracted} exceeds budget {cumulative_budget_bytes}"
                )
            inner_csvs: list[dict[str, Any]] = []
            for m in audit["members"]:
                if m["is_dir"]:
                    continue
                base_name = Path(m["filename"]).name
                target = (dest_dir / base_name).resolve()
                if not target.is_relative_to(dest_dir.resolve()):
                    raise ValueError(f"Inner target escapes dest_dir: {target}")
                with zf.open(m["filename"], "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                inner_csvs.append(
                    {
                        "csv_name": base_name,
                        "csv_path": str(target.relative_to(PROJECT_ROOT)),
                        "size_bytes": target.stat().st_size,
                        "sha256": sha256_file(target),
                    }
                )
            records.append(
                {
                    "zip_name": zp.name,
                    "zip_path": str(zp.relative_to(PROJECT_ROOT)),
                    "zip_size_bytes": zp.stat().st_size,
                    "zip_sha256": sha256_file(zp),
                    "extracted_csvs": inner_csvs,
                }
            )
    return {
        "zip_count": len(zip_files),
        "total_extracted_bytes": total_extracted,
        "records": records,
    }


def check_cic_headers(cic_csv_dir: Path) -> dict[str, Any]:
    """Read raw headers of every CIC-IDS2017 CSV and verify Timestamp, Flow ID, Source IP, etc."""
    csv_files = sorted(cic_csv_dir.glob("*.csv"))
    file_reports: list[dict[str, Any]] = []
    all_have_timestamp = True
    all_have_flow_id = True
    all_have_source_ip = True
    any_whitespace = False
    any_dup_fwd_hdr = False

    for p in csv_files:
        raw_bytes = p.open("rb").readline()
        try:
            header_line = raw_bytes.decode("utf-8-sig").rstrip("\r\n")
            enc = "utf-8-sig"
        except UnicodeDecodeError:
            header_line = raw_bytes.decode("latin-1").rstrip("\r\n")
            enc = "latin-1"

        raw_cols = next(csv.reader([header_line]))
        stripped_cols = [c.strip() for c in raw_cols]
        ws_cols = [c for c in raw_cols if c != c.strip()]
        dup_names = sorted({c for c in stripped_cols if stripped_cols.count(c) > 1})
        has_fwd_hdr_dup = (
            ("Fwd Header Length.1" in stripped_cols)
            or (stripped_cols.count("Fwd Header Length") > 1)
        )
        has_ts = "Timestamp" in stripped_cols
        has_fid = "Flow ID" in stripped_cols
        has_sip = "Source IP" in stripped_cols

        all_have_timestamp &= has_ts
        all_have_flow_id &= has_fid
        all_have_source_ip &= has_sip
        any_whitespace |= len(ws_cols) > 0
        any_dup_fwd_hdr |= has_fwd_hdr_dup

        file_reports.append(
            {
                "file": p.name,
                "encoding_header": enc,
                "num_cols": len(raw_cols),
                "has_timestamp": has_ts,
                "has_flow_id": has_fid,
                "has_source_ip": has_sip,
                "has_fwd_header_len_dup": has_fwd_hdr_dup,
                "duplicate_stripped_cols": dup_names,
                "whitespace_col_count": len(ws_cols),
                "whitespace_col_examples": ws_cols[:5],
                "first_10_raw_cols": raw_cols[:10],
                "last_5_raw_cols": raw_cols[-5:],
            }
        )

    return {
        "csv_count": len(csv_files),
        "all_have_timestamp": all_have_timestamp,
        "all_have_flow_id": all_have_flow_id,
        "all_have_source_ip": all_have_source_ip,
        "any_whitespace_in_headers": any_whitespace,
        "any_fwd_header_len_duplicate": any_dup_fwd_hdr,
        "files": file_reports,
    }


def static_audit_python_file(py_path: Path) -> dict[str, Any]:
    """Perform static AST & regex security audit without executing the target script."""
    source = py_path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(source, filename=str(py_path))

    imports: list[str] = []
    calls: list[dict[str, Any]] = []
    suspicious_calls: list[dict[str, Any]] = []
    file_io_calls: list[dict[str, Any]] = []
    string_literals: list[str] = []

    suspect_names = {
        "eval",
        "exec",
        "compile",
        "__import__",
        "system",
        "popen",
        "Popen",
        "run",
        "call",
        "check_call",
        "check_output",
        "urlopen",
        "urlretrieve",
        "socket",
        "connect",
        "remove",
        "unlink",
        "rmtree",
    }
    io_names = {
        "open",
        "read_csv",
        "to_csv",
        "FileHandler",
        "mkdir",
        "makedirs",
        "glob",
        "listdir",
    }

    def _call_name(node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            return f"{_call_name(node.value)}.{node.attr}"
        return type(node).__name__

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                imports.append(f"{mod}.{alias.name}")
        elif isinstance(node, ast.Call):
            cname = _call_name(node.func)
            leaf = cname.split(".")[-1]
            rec = {"line": node.lineno, "call": cname}
            calls.append(rec)
            if leaf in suspect_names or any(
                k in cname.lower() for k in ("urllib", "requests", "http", "subprocess", "socket")
            ):
                suspicious_calls.append(rec)
            if leaf in io_names:
                file_io_calls.append(rec)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if any(tok in val for tok in ("/", "\\", ".csv", ".log", "http://", "https://", "..")):
                string_literals.append(val)

    return {
        "file": str(py_path.relative_to(PROJECT_ROOT)),
        "size_bytes": py_path.stat().st_size,
        "sha256": sha256_file(py_path),
        "line_count": len(source.splitlines()),
        "imports": sorted(set(imports)),
        "suspicious_calls": suspicious_calls,
        "file_io_calls": file_io_calls,
        "path_or_url_literals": sorted(set(string_literals)),
        "is_clean_by_ast": len(suspicious_calls) == 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="T02 safe download, zip check, header check, static audit.")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results" / "T02")
    parser.add_argument("--download-only", action="store_true", help="Only verify disk budget and download archive.")
    parser.add_argument("--extract-and-audit-only", action="store_true", help="Only extract, check headers, and statically audit.")
    args = parser.parse_args()

    configure_temp_on_d()
    args.results_dir.mkdir(parents=True, exist_ok=True)

    archive_path = PROJECT_ROOT / "data" / "raw" / "lycos-ids2017-master.zip"
    dl_meta_path = args.results_dir / "download_meta.json"

    if not args.extract_and_audit_only:
        dl_info = download_archive(OFFICIAL_ARCHIVE_URL, archive_path)
        dl_meta_path.write_text(json.dumps(dl_info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if args.download_only:
            print(json.dumps(dl_info, indent=2, ensure_ascii=False))
            return
    else:
        if not archive_path.exists():
            raise FileNotFoundError(f"Archive not found: {archive_path}")
        if dl_meta_path.exists():
            dl_info = json.loads(dl_meta_path.read_text(encoding="utf-8"))
        else:
            dl_info = {
                "status": "local_archive",
                "url": OFFICIAL_ARCHIVE_URL,
                "path": str(archive_path),
                "size_bytes": archive_path.stat().st_size,
                "sha256": sha256_file(archive_path),
                "checksum_note": "tự tính, không có checksum chính thức",
            }

    extract_outer_dir = PROJECT_ROOT / "data" / "raw" / "lycos_official"
    outer_info = safe_extract_outer(archive_path, extract_outer_dir, args.results_dir)

    repo_root = extract_outer_dir / "lycos-ids2017"
    if not repo_root.exists():
        subdirs = [p for p in extract_outer_dir.iterdir() if p.is_dir()]
        repo_root = subdirs[0] if subdirs else extract_outer_dir

    remaining_budget = MAX_TOTAL_EXTRACT_BYTES - outer_info["selected_uncompressed_bytes"]
    cic_extract = safe_extract_inner_zips(
        repo_root / "cicids2017" / "csv_files",
        PROJECT_ROOT / "data" / "raw" / "cicids2017",
        remaining_budget,
    )
    remaining_budget -= cic_extract["total_extracted_bytes"]
    lycos_extract = safe_extract_inner_zips(
        repo_root / "pcap_lycos",
        PROJECT_ROOT / "data" / "raw" / "lycos_pcap_lycos",
        remaining_budget,
    )

    (args.results_dir / "raw_files_checksums.json").write_text(
        json.dumps(
            {
                "outer_archive": dl_info,
                "cic_inner_extract": cic_extract,
                "lycos_inner_extract": lycos_extract,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    cic_headers = check_cic_headers(PROJECT_ROOT / "data" / "raw" / "cicids2017")
    (args.results_dir / "cic_header_check.json").write_text(
        json.dumps(cic_headers, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    labelling_path = repo_root / "labelling.py"
    audit_result = static_audit_python_file(labelling_path)
    audit_result["archive_zip_comment"] = outer_info["zip_comment"]
    (args.results_dir / "labelling_audit.json").write_text(
        json.dumps(audit_result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    summary = {
        "timestamp": now_vn_iso(),
        "download": dl_info,
        "outer_extract": {k: v for k, v in outer_info.items() if k != "extracted_files"},
        "cic_inner_extract": {
            "zip_count": cic_extract["zip_count"],
            "total_extracted_bytes": cic_extract["total_extracted_bytes"],
        },
        "lycos_inner_extract": {
            "zip_count": lycos_extract["zip_count"],
            "total_extracted_bytes": lycos_extract["total_extracted_bytes"],
        },
        "disk_free_after_extract_gb": round(get_free_gb(), 3),
        "cic_header_summary": {k: v for k, v in cic_headers.items() if k != "files"},
        "labelling_audit_summary": {
            "sha256": audit_result["sha256"],
            "imports": audit_result["imports"],
            "suspicious_calls": audit_result["suspicious_calls"],
            "is_clean_by_ast": audit_result["is_clean_by_ast"],
            "archive_zip_comment": audit_result["archive_zip_comment"],
        },
    }
    (args.results_dir / "fetch_and_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
