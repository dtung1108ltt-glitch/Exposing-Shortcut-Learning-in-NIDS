"""Basic tests for SHOR-2 / T01 environment, directory layout, and seed reproducibility."""

from __future__ import annotations

import json
from pathlib import Path

from src.t01_setup import run_sample_pipeline
from src.utils import (
    FIXED_SEEDS,
    PROJECT_ROOT,
    REQUIRED_DIRS,
    REQUIRED_PACKAGES,
    get_library_versions,
    set_seed,
)


def test_required_directories_exist() -> None:
    for rel in REQUIRED_DIRS:
        assert (PROJECT_ROOT / rel).is_dir(), f"Missing required directory: {rel}"


def test_required_libraries_importable() -> None:
    versions = get_library_versions()
    expected = {pkg for pkg, _ in REQUIRED_PACKAGES}
    assert set(versions.keys()) == expected
    for pkg, ver in versions.items():
        assert ver and len(ver) > 0, f"Empty version for {pkg}"


def test_fixed_seed_reproducibility(tmp_path: Path) -> None:
    assert FIXED_SEEDS == (42, 43, 44, 45, 46)
    seed_info = set_seed(42)
    assert seed_info["seed"] == 42

    res1 = run_sample_pipeline(seed=42, output_dir=tmp_path / "run1", run_name="sample_run")
    res2 = run_sample_pipeline(seed=42, output_dir=tmp_path / "run2", run_name="sample_run")

    csv1 = Path(res1["csv_path"]).read_bytes()
    csv2 = Path(res2["csv_path"]).read_bytes()
    assert csv1 == csv2, "Outputs with identical fixed seed must be byte-for-byte identical"
    assert res1["csv_sha256"] == res2["csv_sha256"]


def test_run_config_contains_required_metadata(tmp_path: Path) -> None:
    res = run_sample_pipeline(seed=42, output_dir=tmp_path / "cfg", run_name="sample_run")
    cfg = json.loads(Path(res["config_path"]).read_text(encoding="utf-8"))
    for key in (
        "timestamp",
        "ticket",
        "seed",
        "git_commit",
        "python_version",
        "python_executable",
        "libraries",
        "hardware",
        "params",
    ):
        assert key in cfg, f"Missing key in run_config.json: {key}"
    py_exe = str(cfg["python_executable"])
    assert not Path(py_exe).is_absolute(), f"run_config.json must not record absolute path: {py_exe}"
    assert ":" not in py_exe and "Users" not in py_exe, f"Absolute or user path leaked in run_config.json: {py_exe}"
    assert ".venv" in py_exe or py_exe.lower().startswith("python")
    assert cfg["seed"] == 42
    assert cfg["ticket"] == "SHOR-2/T01"
