"""Shared reproducibility, environment logging, and path utilities for ShortcutLens."""

from __future__ import annotations

import ctypes
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXED_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
TZ_VN = timezone(timedelta(hours=7))

REQUIRED_DIRS: tuple[str, ...] = (
    "data/raw",
    "data/processed",
    "results",
    "notebooks",
    "src",
    "tests",
)

REQUIRED_PACKAGES: tuple[tuple[str, str], ...] = (
    ("xgboost", "xgboost"),
    ("lightgbm", "lightgbm"),
    ("catboost", "catboost"),
    ("shap", "shap"),
    ("scikit-learn", "sklearn"),
    ("pandas", "pandas"),
    ("pyarrow", "pyarrow"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("matplotlib", "matplotlib"),
)


def now_vn_iso() -> str:
    """Return current timestamp in +07:00 ISO-8601 format."""
    return datetime.now(TZ_VN).isoformat(timespec="seconds")


def set_seed(seed: int) -> dict[str, Any]:
    """Set deterministic seeds for Python stdlib and NumPy."""
    if not isinstance(seed, int):
        raise TypeError(f"seed must be int, got {type(seed).__name__}")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    return {
        "seed": seed,
        "pythonhashseed": os.environ["PYTHONHASHSEED"],
    }


def ensure_project_dirs(root: Path = PROJECT_ROOT) -> list[Path]:
    """Ensure required project directories exist."""
    created_or_existing: list[Path] = []
    for rel in REQUIRED_DIRS:
        path = root / rel
        path.mkdir(parents=True, exist_ok=True)
        created_or_existing.append(path)
    return created_or_existing


def _run_quiet(cmd: list[str], cwd: Path = PROJECT_ROOT) -> str | None:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            out = proc.stdout.strip()
            return out if out else None
    except Exception:
        return None
    return None


def get_git_commit(root: Path = PROJECT_ROOT) -> str:
    """Return short git HEAD commit hash or '[chưa xác minh]'."""
    return _run_quiet(["git", "rev-parse", "--short", "HEAD"], cwd=root) or "[chưa xác minh]"


def get_git_branch(root: Path = PROJECT_ROOT) -> str:
    """Return active git branch name or '[chưa xác minh]'."""
    return _run_quiet(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root) or "[chưa xác minh]"


def get_library_versions() -> dict[str, str]:
    """Import required packages and return their installed versions."""
    versions: dict[str, str] = {}
    for dist_name, import_name in REQUIRED_PACKAGES:
        mod = importlib.import_module(import_name)
        ver = getattr(mod, "__version__", None)
        if not ver:
            ver = importlib.metadata.version(dist_name)
        versions[dist_name] = str(ver)
    return versions


def _get_total_ram_gb() -> float | str:
    try:
        if platform.system() == "Windows":
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_uint32),
                    ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 2)
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return round((pages * page_size) / (1024**3), 2)
    except Exception:
        pass
    return "[chưa xác minh]"


def get_hardware_info() -> dict[str, Any]:
    """Collect CPU, RAM, and GPU information without external dependencies."""
    gpu = _run_quiet(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
    )
    return {
        "cpu": platform.processor() or platform.machine(),
        "logical_cores": os.cpu_count(),
        "ram_gb": _get_total_ram_gb(),
        "gpu": gpu if gpu else "none",
    }


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_relative_python_executable(root: Path = PROJECT_ROOT) -> str:
    """Return a project-relative Python executable path (e.g. '.venv/Scripts/python.exe') without leaking absolute local paths."""
    exe = Path(sys.executable).resolve()
    try:
        return exe.relative_to(root.resolve()).as_posix()
    except ValueError:
        return exe.name


def save_run_config(
    output_dir: Path,
    ticket: str,
    seed: int | list[int],
    params: dict[str, Any],
    extra: dict[str, Any] | None = None,
    filename: str = "run_config.json",
) -> Path:
    """Write standardized run_config.json recording seed, params, commit, and environment."""
    output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "timestamp": now_vn_iso(),
        "ticket": ticket,
        "seed": seed,
        "git_commit": get_git_commit(),
        "git_branch": get_git_branch(),
        "python_version": platform.python_version(),
        "python_executable": get_relative_python_executable(),
        "platform": platform.platform(),
        "hardware": get_hardware_info(),
        "libraries": get_library_versions(),
        "params": params,
    }
    if extra:
        payload["extra"] = extra

    out_path = output_dir / filename
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path
