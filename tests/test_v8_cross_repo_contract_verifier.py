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


def test_foundary_serving_43_bidirectional_guard_and_neg_227_05(tmp_path: Path) -> None:
    """PLAN-0227 PR-227-06 / TEST-227-04 / NEG-227-05: 43/43 foundary <-> synapse parity."""
    from dervgen_serving.schemas import SERVING_SERVICES
    from synapse.recon.face_tex.gnm_model import GNM_HEAD_SHA256

    recipes_path = tmp_path / "foundary" / "internal" / "service" / "serving_recipes.go"
    recipes_path.parent.mkdir(parents=True, exist_ok=True)

    # Construct a complete mock serving_recipes.go covering all canonical SERVING_SERVICES
    # (normalizing the documented `delight_open` -> `open_delight` alias).
    canonical = sorted({"open_delight" if s == "delight_open" else s for s in SERVING_SERVICES})
    entries = "\n".join(
        f'    newPyTorchContainerRecipe("{svc}", "d", "r", r, 4, "a", "MIT", true),'
        for svc in canonical
    )
    base_go = (
        "package service\n"
        "const (\n"
        '    servingModuleServer     = "dervgen_serving.server"\n'
        '    servingContainerPort    = "8080"\n'
        f'    gnmHeadNpzSHA256        = "{GNM_HEAD_SHA256}"\n'
        ")\n"
        "var servingRecipeCatalog = []ServingRecipe{\n"
        f"{entries}\n"
        "}\n"
    )
    recipes_path.write_text(base_go, encoding="utf-8")

    code_ok, rep_ok = run_verification(siblings_root=tmp_path, require_siblings=False)
    assert code_ok == 0
    chk_ok = next(c for c in rep_ok["checks"] if c["check_id"] == "foundary_serving")
    assert chk_ok["status"] == "passed"
    assert chk_ok["details"]["synapse_service_count"] == 43
    assert chk_ok["details"]["foundary_container_recipe_count"] == len(canonical)

    # NEG-227-05: Deleting nonverbal_audio_synth from foundary serving_recipes.go MUST FAIL (exit 10).
    missing_go = base_go.replace(
        '    newPyTorchContainerRecipe("nonverbal_audio_synth", "d", "r", r, 4, "a", "MIT", true),\n',
        "",
    )
    recipes_path.write_text(missing_go, encoding="utf-8")
    code_miss, rep_miss = run_verification(siblings_root=tmp_path, require_siblings=False)
    assert code_miss == 10
    chk_miss = next(c for c in rep_miss["checks"] if c["check_id"] == "foundary_serving")
    assert chk_miss["status"] == "failed"
    assert any("nonverbal_audio_synth" in err for err in chk_miss["errors"])

    # Extra unregistered container service in foundary MUST ALSO FAIL (bidirectional equality).
    extra_go = base_go.replace(
        "}\n",
        '    newPyTorchContainerRecipe("phantom_unregistered_svc", "d", "r", r, 4, "a", "MIT", true),\n}\n',
    )
    recipes_path.write_text(extra_go, encoding="utf-8")
    code_extra, rep_extra = run_verification(siblings_root=tmp_path, require_siblings=False)
    assert code_extra == 10
    chk_extra = next(c for c in rep_extra["checks"] if c["check_id"] == "foundary_serving")
    assert chk_extra["status"] == "failed"
    assert any("phantom_unregistered_svc" in err for err in chk_extra["errors"])
