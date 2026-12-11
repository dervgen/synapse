# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for SYN-RFC-0083 gravity-free rest pose FEM inversion (NEG-AV83-03 & NEG-AV83-04)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from synapse.errors import ExitCode, PhysicsSolverError
from synapse.recon.gravity_dermal import (
    GRAVITY_STANDING_MPS2,
    MAX_GRAVITY_REPLAY_RMSE_MM,
    MAX_GRAVITY_VOLUME_DRIFT_PCT,
    GravityFreeRestPosePack,
    GravityInversionConfig,
    build_soft_tissue_phantom_tet_mesh,
    invert_gravity_rest_pose,
    solve_forward_static_equilibrium,
)
from synapse.recon.muscle_detail.contracts import TissueZoneId


@pytest.mark.parametrize(
    "zone_id",
    [
        TissueZoneId.kCheekLip,
        TissueZoneId.kTorsoAbdomen,
        TissueZoneId.kBreastMammary,
        TissueZoneId.kGluteal,
    ],
)
def test_neg_av83_03_and_04_gravity_inversion_roundtrip_and_postures(
    zone_id: TissueZoneId,
) -> None:
    """Standing 1g scan inverts to rest pose with RMSE <= 0.6 mm and valid supine/lateral drift."""
    true_rest, tets, fixed_mask, zone_ids = build_soft_tissue_phantom_tet_mesh(zone_id)
    cfg = GravityInversionConfig(
        character_id=f"phantom_{zone_id.name}", omega=0.75, max_iterations=20
    )

    # Simulate observed 1g standing scan from true gravity-free rest geometry
    scan_1g, stand_vol_drift, min_det = solve_forward_static_equilibrium(
        true_rest, tets, fixed_mask, zone_ids, GRAVITY_STANDING_MPS2, cfg
    )
    assert min_det > 0.0
    assert stand_vol_drift < MAX_GRAVITY_VOLUME_DRIFT_PCT
    # Free nodes visibly sagged along -Y under 1g standing gravity
    assert float(np.mean(scan_1g[~fixed_mask, 1] - true_rest[~fixed_mask, 1])) < -1e-4

    pack = invert_gravity_rest_pose(
        scan_1g, tets, fixed_mask, zone_ids, cfg, raise_on_quality_fail=True
    )
    assert pack.passed is True
    assert pack.converged is True
    assert pack.standing_replay_rmse_mm <= MAX_GRAVITY_REPLAY_RMSE_MM
    assert pack.min_jacobian_det > 0.0

    # Recovered rest pose must be very close to ground-truth gravity-free rest pose
    rest_err_mm = (
        float(np.sqrt(np.mean(np.sum((pack.rest_positions - true_rest) ** 2, axis=1)))) * 1000.0
    )
    assert rest_err_mm <= 0.6

    by_posture = {p.posture: p for p in pack.posture_checks}
    assert set(by_posture.keys()) == {"standing", "supine", "lateral"}
    for name in ("supine", "lateral"):
        chk = by_posture[name]
        assert chk.passed is True
        assert chk.gravity_alignment_dot > 0.5
        assert chk.volume_drift_pct < MAX_GRAVITY_VOLUME_DRIFT_PCT
        assert chk.min_jacobian_det > 0.0


def test_neg_av83_03_inverted_tet_triggers_exit_62() -> None:
    """NEG-AV83-03: inverted tetrahedron must fail immediately with PhysicsSolverError (Exit 62)."""
    rest, tets, fixed_mask, zone_ids = build_soft_tissue_phantom_tet_mesh(TissueZoneId.kCheekLip)
    bad_tets = tets.copy()
    # Swap two vertices on tet 0 to invert its signed volume
    bad_tets[0, 2], bad_tets[0, 3] = bad_tets[0, 3], bad_tets[0, 2]

    with pytest.raises(PhysicsSolverError) as exc_info:
        invert_gravity_rest_pose(rest, bad_tets, fixed_mask, zone_ids)
    assert exc_info.value.exit_code == ExitCode.PHYSICS_SOLVER_FAILURE


def test_gravity_rest_pose_pack_npz_roundtrip(tmp_path: Path) -> None:
    """GravityFreeRestPosePack persists and reloads cleanly without pickle."""
    rest, tets, fixed_mask, zone_ids = build_soft_tissue_phantom_tet_mesh(TissueZoneId.kThigh)
    scan_1g, _, _ = solve_forward_static_equilibrium(
        rest, tets, fixed_mask, zone_ids, GRAVITY_STANDING_MPS2
    )
    pack = invert_gravity_rest_pose(scan_1g, tets, fixed_mask, zone_ids)
    out = pack.save_npz(tmp_path / "rest_pose.npz")
    reloaded = GravityFreeRestPosePack.load_npz(out)
    assert reloaded.passed is True
    assert np.allclose(reloaded.rest_positions, pack.rest_positions, atol=1e-9)
