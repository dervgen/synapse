"""Tests for PR-M96-05: Synapse v8.0.0 VS-1..VS-4 vertical slice signoff verifier & report."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "verify_v8_vertical_slices.py"
REPORT_PATH = REPO_ROOT / "data" / "manifests" / "v8_l3_signoff_report.json"


def test_verify_v8_vertical_slices_cli_runs_cleanly_json(tmp_path: Path) -> None:
    out_path = tmp_path / "vs_report.json"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--out", str(out_path), "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    payload = json.loads(proc.stdout)
    assert payload["provenance_tier"] == "Tier-C"
    assert payload["is_mock"] is False
    assert payload["is_synthetic_fixture"] is False
    assert payload["all_l2_checks_passed"] is True
    assert payload["overall_readiness_level"] == "L2"

    slice_ids = [s["slice_id"] for s in payload["slices"]]
    assert slice_ids == ["VS-1", "VS-2", "VS-3", "VS-4"]
    for s in payload["slices"]:
        assert s["passed"] is True
        assert s["readiness_level"] == "L2"
        assert len(s["l3_remaining_prerequisites"]) >= 2

    assert out_path.is_file()
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["slices"] == payload["slices"]


def test_committed_v8_l3_signoff_report_is_honest_and_strict_json() -> None:
    assert REPORT_PATH.is_file(), f"Missing signoff report at {REPORT_PATH}"
    raw = REPORT_PATH.read_text(encoding="utf-8")
    assert "NaN" not in raw
    assert "Infinity" not in raw
    data = json.loads(raw)

    assert data["provenance_tier"] == "Tier-C"
    assert data["overall_readiness_level"] == "L2"
    assert data["all_l2_checks_passed"] is True
    assert data["sibling_contracts"]["status"] == "ok"
    assert len(data["sibling_contracts"]["checks"]) == 6
    assert all(v == "passed" for v in data["sibling_contracts"]["checks"].values())

    by_id = {s["slice_id"]: s for s in data["slices"]}
    assert set(by_id) == {"VS-1", "VS-2", "VS-3", "VS-4"}
    assert by_id["VS-1"]["checks"]["face_pbr_anatomical_masks"] >= 5
    assert by_id["VS-2"]["checks"]["humanoid_joint_count"] == 65
    assert by_id["VS-2"]["checks"]["arkit52_morph_target_count"] == 52
    assert by_id["VS-3"]["checks"]["clip_model_id"] == "clip-vit-base-patch32"
    assert by_id["VS-3"]["checks"]["dinov2_model_id"] == "dinov2-vitb14"
    assert by_id["VS-4"]["checks"]["fgpp_channels"] == 15
    assert by_id["VS-4"]["checks"]["fgpp_bytes_per_pixel"] == 34
    assert by_id["VS-4"]["checks"]["gpu_tier_g_honesty_manifest"] in (
        "pending_colab_gpu_session",
        "verified_l4_tier_g_core",
    )
