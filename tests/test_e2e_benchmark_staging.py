"""Tests for PLAN-0141 PR-141-07: E2E-ReconRig-Bench registry v1.1.0, SPDX filter, anti-contamination."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synapse.errors import AssetNotFoundError  # noqa: E402

from scripts.prepare_benchmark_assets import (  # noqa: E402
    ALLOWED_TIER_GIT_SPDX,
    check_anti_contamination,
    load_benchmarks_registry,
    stage_e2e_recon_rig_bench,
    validate_spdx_tier_git_eligibility,
)


def test_benchmarks_json_v1_1_drive_ssot_v2_and_camera_rig() -> None:
    """Registry v1.1.0 declares Drive SSOT V2.1 path, e2e_camera_rig_v1, and SPDX metadata."""
    reg = load_benchmarks_registry()
    assert reg["version"] == "1.1.0"
    assert (
        reg["storage_contract"]["drive_ssot_v2_root"] == "data/3d/evaluations/e2e-recon-rig-bench"
    )

    rig = reg["e2e_camera_rig"]
    assert rig["schema_version"] == "e2e_camera_rig_v1"
    assert rig["views"] == 8
    assert rig["azimuth_step_deg"] == 45.0
    assert rig["width"] == 512 and rig["height"] == 512

    e2e_datasets = [d for d in reg["datasets"] if d.get("tier") == "e2e_recon_rig"]
    buckets = {d.get("suite_bucket") for d in e2e_datasets}
    assert {"E1", "E2", "E3", "E4", "E2_PRIVATE_NC"}.issubset(buckets)

    for ds in reg["datasets"]:
        assert "license_id" in ds
        assert "spdx_tier" in ds
        assert "allowed_in_tier_git" in ds
        assert "encryption" in ds
        if ds["allowed_in_tier_git"]:
            assert ds["license_id"] in ALLOWED_TIER_GIT_SPDX


def test_spdx_filter_rejects_mixamo_and_non_commercial_for_tier_git() -> None:
    """SPDX gate strictly rejects Mixamo/CC-BY-NC datasets when targeting Tier-Git."""
    reg = load_benchmarks_registry()
    by_id = {d["id"]: d for d in reg["datasets"]}

    # Permissive E2 humanoid passes
    validate_spdx_tier_git_eligibility(by_id["e2e_humanoid_rig_e2"], target_tier="tier_git")

    # Mixamo NC & ChronoMagic CC-BY-NC rejected for Tier-Git
    with pytest.raises(ValueError, match="ERR_SPDX_TIER_GIT_FORBIDDEN"):
        validate_spdx_tier_git_eligibility(
            by_id["e2e_mixamo_drive_only_nc"], target_tier="tier_git"
        )
    with pytest.raises(ValueError, match="ERR_SPDX_TIER_GIT_FORBIDDEN"):
        validate_spdx_tier_git_eligibility(by_id["chronomagic_physics_50"], target_tier="tier_git")

    # Drive-only tier permits NC supplement
    validate_spdx_tier_git_eligibility(by_id["e2e_mixamo_drive_only_nc"], target_tier="tier_drive")


def test_anti_contamination_blocks_training_hash_collision() -> None:
    """Anti-contamination guard rejects any eval asset colliding with training SHA-256 blocklist."""
    h1 = hashlib.sha256(b"eval-mesh-unique").hexdigest()
    h2 = hashlib.sha256(b"leaked-train-mesh").hexdigest()

    check_anti_contamination({"E1/ok.glb": h1}, {h2})
    with pytest.raises(ValueError, match="ERR_EVAL_TRAIN_CONTAMINATION"):
        check_anti_contamination({"E1/ok.glb": h1, "E2/leaked.glb": h2}, {h2})


def test_stage_e2e_recon_rig_bench_smoke_and_fail_closed(tmp_path: Path) -> None:
    """Staging succeeds with --allow-synthetic-smoke, filters NC in tier_git_only, and fails closed without source."""
    # Fail closed when source missing and smoke off
    with pytest.raises(AssetNotFoundError):
        stage_e2e_recon_rig_bench(tmp_path / "fail_closed", source_root=tmp_path / "missing")

    # Tier-Git-only synthetic smoke stages E1..E4 permissive buckets and excludes E2_PRIVATE_NC
    target_dir = tmp_path / "staged"
    manifest = stage_e2e_recon_rig_bench(
        target_dir,
        tier_git_only=True,
        allow_synthetic_smoke=True,
    )
    assert manifest["camera_rig_version"] == "e2e_camera_rig_v1"
    assert (target_dir / "e2e_recon_rig" / "e2e_camera_rig_v1.json").is_file()
    buckets = {a["suite_bucket"] for a in manifest["assets"]}
    assert buckets == {"E1", "E2", "E3", "E4"}
    assert all(a["allowed_in_tier_git"] for a in manifest["assets"])
    assert all(len(a["sha256"]) == 64 for a in manifest["assets"])
