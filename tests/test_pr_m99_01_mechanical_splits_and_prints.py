# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PR-M99-01 (NEG-M99-01) regression tests: mechanical split ban, zero library prints & exemptions."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_neg_m99_01_zero_mechanical_split_files_under_python() -> None:
    """No part_N.py, _core_N.py, _runner_N.py, or _v2a_stageN.py files may exist under python/."""
    py_root = REPO_ROOT / "python"
    offenders = [
        str(p.relative_to(REPO_ROOT))
        for p in sorted(py_root.rglob("*.py"))
        if p.name.startswith("part_")
        or ("_core_" in p.name and p.stem[-1].isdigit())
        or ("_runner_" in p.name and p.stem[-1].isdigit())
        or p.name.startswith("_v2a_stage")
    ]
    assert offenders == [], f"Mechanical split files remain: {offenders}"


def test_neg_m99_01_hygiene_guard_rejects_mechanical_split_filenames() -> None:
    """architecture_hygiene_guard must reject synthetic part_1.py / _core_4.py / _runner_5.py."""
    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import architecture_hygiene_guard as ahg

    for bad_path in (
        "python/synapse/foo/part_1.py",
        "python/synapse/morph/_controller_core_4.py",
        "python/synapse/morph/_benchmarks_runner_5.py",
        "python/synapse/pipeline/_v2a_stage1.py",
    ):
        v = ahg._scan_security_and_spdx(REPO_ROOT, bad_path, "x = 1\n")
        assert any(item.rule_id == "ARCH-MECH-SPLIT" for item in v), (bad_path, v)

    ok_v = ahg._scan_security_and_spdx(
        REPO_ROOT, "python/synapse/morph/_controller_engine.py", "x = 1\n"
    )
    assert not any(item.rule_id == "ARCH-MECH-SPLIT" for item in ok_v)


def test_neg_m99_01_pyproject_removed_7_mechanical_exemptions() -> None:
    """The 7 mechanical-split Ruff per-file-ignores must be permanently removed from pyproject.toml."""
    pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    ignores = pyproj.get("tool", {}).get("ruff", {}).get("lint", {}).get("per-file-ignores", {})
    for banned_glob in (
        "python/synapse/pipeline/_verification/*",
        "python/synapse/bench/_staging/*",
        "python/synapse/bench/_motion_runner/*",
        "python/synapse/bench/_colab_*.py",
        "python/synapse/bench/colab_nightly.py",
        "python/synapse/mocap/_gdrive/*",
        "python/dervgen_serving/_parity/*",
    ):
        assert banned_glob not in ignores, f"Stale exemption still in pyproject.toml: {banned_glob}"
