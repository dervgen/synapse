"""Unit & negative tests for RFC 0105 PR-160-12 Five-Track QuadForge QLoRA Recipes."""

from __future__ import annotations

import math

import pytest
from synapse.errors import ContractValidationError
from synapse.training.quadforge_tracks import (
    QUADFORGE_TRACK_RECIPES,
    QuadForgeTrackId,
    QuadForgeTrackTrainer,
    compute_focal_bce_seam_loss,
    compute_four_rosy_loss,
    validate_anchor_mix_ratio,
)


def test_all_five_tracks_are_commercial_safe_and_fit_24gb_vram() -> None:
    assert set(QUADFORGE_TRACK_RECIPES.keys()) == {"a1", "a2", "b", "c_jev", "r", "u"}
    trainer = QuadForgeTrackTrainer()
    tracks: tuple[QuadForgeTrackId, ...] = ("a1", "a2", "b", "c_jev", "r", "u")
    for tid in tracks:
        plan = trainer.prepare_run_plan(
            tid,
            anchor_count=35,
            synthetic_count=65,
            target_tier="Tier-C",
            vram_budget_gb=24.0,
        )
        assert plan.fits_vram_budget is True
        assert plan.anchor_mix_ratio == pytest.approx(0.35)


def test_neg_105_01_forbids_meshanything_v2_in_tier_c_and_neg_105_07_enforces_anchor_ratio() -> (
    None
):
    trainer = QuadForgeTrackTrainer()

    # NEG-105-01: MeshAnything V2 is forbidden in Tier-C commercial training.
    with pytest.raises(ContractValidationError, match="NEG-105-01"):
        trainer.prepare_run_plan(
            "a1",
            anchor_count=40,
            synthetic_count=60,
            target_tier="Tier-C",
            base_model_override="buaacyw/MeshAnythingV2",
        )

    # Allowed strictly in Tier-R research-only isolation.
    research_plan = trainer.prepare_run_plan(
        "a1",
        anchor_count=40,
        synthetic_count=60,
        target_tier="Tier-R",
        base_model_override="buaacyw/MeshAnythingV2",
    )
    assert research_plan.target_tier == "Tier-R"

    # NEG-105-07: < 30% ground-truth anchor mix ratio must be rejected.
    with pytest.raises(ContractValidationError, match="NEG-105-07"):
        validate_anchor_mix_ratio(anchor_count=20, synthetic_count=80)
    assert validate_anchor_mix_ratio(anchor_count=30, synthetic_count=70) == pytest.approx(0.30)


def test_four_rosy_90deg_invariance_and_track_u_focal_seam_loss() -> None:
    # 0 deg and 90 deg (pi/2) have identical 4-RoSy field -> loss == 0; 45 deg (pi/4) -> loss == 2.0
    assert compute_four_rosy_loss([0.0, math.pi / 2.0], [0.0, 0.0]) == pytest.approx(0.0, abs=1e-9)
    assert compute_four_rosy_loss([math.pi / 4.0], [0.0]) == pytest.approx(2.0, abs=1e-9)

    good_seam = compute_focal_bce_seam_loss([4.0, -4.0], [1.0, 0.0])
    bad_seam = compute_focal_bce_seam_loss([-4.0, 4.0], [1.0, 0.0])
    assert good_seam < 0.01
    assert bad_seam > 3.0
