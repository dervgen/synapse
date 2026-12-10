# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for PR-M96-02: scripts/verify_cross_repo_contracts.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from scripts.verify_cross_repo_contracts import run_verification

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_single_repo_mode_skips_missing_siblings_with_exit_0(tmp_path: Path) -> None:
    code, report = run_verification(siblings_root=tmp_path, require_siblings=False)
    assert code == 0
    assert report["summary"]["skipped"] == 11
    assert report["summary"]["failed"] == 0


def test_require_siblings_fails_closed_with_exit_20(tmp_path: Path) -> None:
    code, report = run_verification(siblings_root=tmp_path, require_siblings=True)
    assert code == 20
    assert report["status"] == "missing_siblings"
    assert "agent_fix_hint" in report


def test_drift_detection_returns_exit_10(tmp_path: Path) -> None:
    # Create a drifted aether style header (wrong version 1.0.0 instead of 2.1.0)
    style_hdr = tmp_path / "aether" / "style" / "include" / "aether" / "style" / "style_types.h"
    style_hdr.parent.mkdir(parents=True, exist_ok=True)
    style_hdr.write_text(
        'inline constexpr std::string_view kCurrentSchemaVersion = "1.0.0";\n'
        'inline constexpr std::string_view kCanonicalWorkingColorspace = "sRGB";\n',
        encoding="utf-8",
    )
    code, report = run_verification(siblings_root=tmp_path, require_siblings=False)
    assert code == 10
    assert report["status"] == "drift_detected"
    style_chk = next(c for c in report["checks"] if c["check_id"] == "aether_style")
    assert style_chk["status"] == "failed"
    assert len(style_chk["errors"]) >= 2


def test_cli_json_stdout_is_pure_json(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "verify_cross_repo_contracts.py"),
            "--siblings-root",
            str(tmp_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    parsed = json.loads(proc.stdout)
    assert parsed["exit_code"] == 0
    assert parsed["summary"]["total"] == 11
