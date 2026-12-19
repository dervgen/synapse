# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Negative contract tests for PR-M108-02 (NEG-M108-02)."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path
from typing import Any

from tools.architecture_hygiene_guard import run_hygiene_guard

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_neg_m108_02_manifest_reports_reject_nan_and_invalid_tier(tmp_path: Path) -> None:
    """_check_baselines must reject NaN and invalid provenance_tier in data/manifests/."""
    manifests = tmp_path / "data" / "manifests"
    manifests.mkdir(parents=True)
    (manifests / "sample_report.json").write_text(
        '{"provenance_tier": "Tier-C", "score": NaN}', encoding="utf-8"
    )
    (manifests / "sample_status.json").write_text(
        '{"provenance_tier": "Tier-FAKE", "ok": true}', encoding="utf-8"
    )
    exit_code, payload = run_hygiene_guard(repo_root=tmp_path)
    assert exit_code == 10
    codes = {(v["path"], v["rule_id"]) for v in payload["violations"]}
    assert ("data/manifests/sample_report.json", "BASELINE-RFC8259") in codes
    assert ("data/manifests/sample_status.json", "BASELINE-PROVENANCE-TIER") in codes


def test_neg_m108_02_strict_markers_rejects_undeclared_marker(tmp_path: Path) -> None:
    """pyproject.toml --strict-markers must fail collection on undeclared pytest markers."""
    bad_test = tmp_path / "test_bad_marker.py"
    bad_test.write_text(
        "import pytest\n\n@pytest.mark.undeclared_marker_neg_m108_02\ndef test_x():\n    assert True\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(_REPO_ROOT / "pyproject.toml"),
            str(bad_test),
            "-q",
        ],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode != 0
    combined = proc.stdout + proc.stderr
    assert "undeclared_marker_neg_m108_02" in combined


def test_run_face_tex_bench_defaults_to_v2() -> None:
    """scripts/run_face_tex_bench.py must default --version to 'v2'."""
    scripts_dir = str(_REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    runner: Any = importlib.import_module("run_face_tex_bench")
    args = runner.parse_args([])
    assert args.version == "v2"
