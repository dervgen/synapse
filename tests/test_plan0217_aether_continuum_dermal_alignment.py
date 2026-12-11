# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PLAN-0217 PR-217-04 alignment tests for SYN-RFC-0083 Sub-Pipelines B/C vs aether@0.18.5."""

from __future__ import annotations

import numpy as np
import pytest
from synapse.errors import ExitCode, PhysicsSolverError
from synapse.recon.gravity_dermal import (
    GRAVITY_STANDING_MPS2,
    MAX_BARE_SKIN_FALSE_MAKEUP_PCT,
    MAX_GRAVITY_REPLAY_RMSE_MM,
    GravityInversionConfig,
    MakeupDecoupleConfig,
    build_soft_tissue_phantom_tet_mesh,
    decouple_makeup_layers,
    invert_gravity_rest_pose,
    solve_forward_static_equilibrium,
    synthesize_face_makeup_probe,
)
from synapse.recon.gravity_dermal.contracts import AETHER_CONTINUUM_DERMAL_WIRE_VERSION
from synapse.recon.muscle_detail.contracts import TissueZoneId


def test_aether_0185_gravity_dermal_contract_alignment() -> None:
    """SYN-RFC-0083 sub-pipelines B/C align with aether@0.18.5 GravityFreeRestPoseIR & MakeupIR."""
    assert AETHER_CONTINUUM_DERMAL_WIRE_VERSION == "0.18.5"
    assert MAX_GRAVITY_REPLAY_RMSE_MM == 0.6
    assert MAX_BARE_SKIN_FALSE_MAKEUP_PCT == 3.0


def test_neg_217_01_skip_gravity_inversion_causes_double_sag_gt_06mm() -> None:
    """NEG-217-01: applying 1g directly to a standing scan causes double-sag RMSE > 0.6 mm."""
    true_rest, tets, fixed_mask, zone_ids = build_soft_tissue_phantom_tet_mesh(
        TissueZoneId.kBreastMammary
    )
    cfg = GravityInversionConfig(character_id="plan0217_hero", omega=0.75, max_iterations=20)
    scan_1g, _, _ = solve_forward_static_equilibrium(
        true_rest, tets, fixed_mask, zone_ids, GRAVITY_STANDING_MPS2, cfg
    )
    pack = invert_gravity_rest_pose(scan_1g, tets, fixed_mask, zone_ids, cfg)
    assert pack.passed is True
    assert pack.standing_replay_rmse_mm <= MAX_GRAVITY_REPLAY_RMSE_MM
    assert pack.min_jacobian_det > 0.0

    # Mutation NEG-217-01: skip gravity-free inversion and apply 1g directly to standing scan.
    naive_deformed, _, _ = solve_forward_static_equilibrium(
        scan_1g, tets, fixed_mask, zone_ids, GRAVITY_STANDING_MPS2, cfg
    )
    double_sag_rmse_mm = (
        float(np.sqrt(np.mean(np.sum((naive_deformed - scan_1g) ** 2, axis=1)))) * 1000.0
    )
    assert double_sag_rmse_mm > MAX_GRAVITY_REPLAY_RMSE_MM


def test_neg_217_07_inverted_tet_fails_closed_exit_62() -> None:
    """NEG-217-07: inverted tetrahedron must fail closed with Exit 62 (never emit NaN)."""
    rest, tets, fixed_mask, zone_ids = build_soft_tissue_phantom_tet_mesh(TissueZoneId.kCheekLip)
    bad_tets = tets.copy()
    bad_tets[0, 2], bad_tets[0, 3] = bad_tets[0, 3], bad_tets[0, 2]
    with pytest.raises(PhysicsSolverError) as exc_info:
        invert_gravity_rest_pose(rest, bad_tets, fixed_mask, zone_ids)
    assert exc_info.value.exit_code == ExitCode.PHYSICS_SOLVER_FAILURE
    assert int(exc_info.value.exit_code) == 62


def test_g217_makeup_decouple_fitzpatrick_fairness_all_six_tones() -> None:
    """Bare-skin false makeup across Fitzpatrick I-VI stays strictly < 3%."""
    for fitz in range(1, 7):
        img, lip_m, eye_m, fnd_m, ref_m = synthesize_face_makeup_probe(
            fitz, apply_makeup=False, size=64, seed=42
        )
        cfg = MakeupDecoupleConfig(character_id=f"plan0217_fp{fitz}", fitzpatrick_type=fitz)
        pack = decouple_makeup_layers(
            img,
            lip_mask=lip_m,
            eye_mask=eye_m,
            foundation_mask=fnd_m,
            bare_ref_mask=ref_m,
            config=cfg,
            expect_bare_skin=True,
            raise_on_quality_fail=True,
        )
        assert pack.passed is True
        assert pack.total_makeup_coverage_pct < MAX_BARE_SKIN_FALSE_MAKEUP_PCT
