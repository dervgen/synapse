# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PR-M98-05 (NEG-M98-05) regression tests: orphan root configs, uv workspace lock, and CI hygiene."""

from __future__ import annotations

import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_neg_m98_05_orphan_cpp_bazel_configs_removed() -> None:
    """Zero-C++ synapse repo must not retain orphan C++/Bazel root config files."""
    for name in (".bazelversion", ".bazelignore", ".clang-format", ".clang-tidy", "CPPLINT.cfg"):
        assert not (REPO_ROOT / name).exists(), f"Orphan root config still exists: {name}"


def test_neg_m98_05_pyproject_workspace_and_lock_parity() -> None:
    """Root pyproject declares uv workspace including python/ (dervgen-serving) and matches uv.lock."""
    pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    serving_pyproj = tomllib.loads(
        (REPO_ROOT / "python" / "pyproject.toml").read_text(encoding="utf-8")
    )

    dev_deps = pyproj["project"]["optional-dependencies"]["dev"]
    assert not any("pybind11" in dep for dep in dev_deps), "Unused pybind11 still in dev deps"

    ws_members = pyproj.get("tool", {}).get("uv", {}).get("workspace", {}).get("members", [])
    assert "python" in ws_members, "python/ (dervgen-serving) must be a uv workspace member"

    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    pkgs = {p["name"]: p["version"] for p in lock.get("package", [])}
    assert pkgs.get("synapse") == pyproj["project"]["version"]
    assert pkgs.get("dervgen-serving") == serving_pyproj["project"]["version"]


def test_neg_m98_05_ci_workflow_has_no_deleted_paths_and_runs_all_guards() -> None:
    """ci.yml must not reference deleted tools/data-inspector and must run all static gates."""
    ci_txt = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "tools/data-inspector" not in ci_txt
    assert "electron-inspector" not in ci_txt
    for required_cmd in (
        "ruff format --check",
        "sync_ruff_ssot.py --check",
        "architecture_hygiene_guard.py --check",
        "mypy --strict python/synapse python/dervgen_serving tools/",
        "import_dag_guard.py --check",
        "wire_guard.py --check",
        "uv lock --check",
    ):
        assert required_cmd in ci_txt, f"ci.yml missing required check: {required_cmd}"
