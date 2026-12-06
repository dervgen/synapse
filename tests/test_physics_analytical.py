"""Unit tests for PR-RL11: Tier-2 Humanoid53 recovery, kinematics, and Y-up ZMP analytical physics."""

from __future__ import annotations

import numpy as np
import pytest
from synapse.errors import BackendUnavailableError, ExitCode
from synapse.physics import (
    HUMANOID16_JOINTS,
    AnalyticalPhysicsEvaluator,
    Humanoid53SkeletonFitter,
    KinematicValidator,
    PhysicsEvaluationConfig,
)
from synapse.render_core.procedural import generate_humanoid_proxy
from synapse.rl.reward_model import CompositeRewardModel
from synapse.rl.schemas import CompositeRewardConfig


def _standing_skeleton_seq(num_t: int = 8) -> np.ndarray:
    """Create a physically valid 16-joint standing humanoid sequence (Y-up meters)."""
    base = np.array(
        [
            [0.0, 0.90, 0.0],  # 0 pelvis
            [0.0, 1.22, 0.0],  # 1 torso
            [0.0, 1.52, 0.0],  # 2 neck
            [0.0, 1.70, 0.0],  # 3 head
            [-0.23, 1.42, 0.0],  # 4 left_upper_arm
            [-0.25, 1.15, 0.0],  # 5 left_forearm
            [-0.26, 0.95, 0.05],  # 6 left_hand
            [0.23, 1.42, 0.0],  # 7 right_upper_arm
            [0.25, 1.15, 0.0],  # 8 right_forearm
            [0.26, 0.95, 0.05],  # 9 right_hand
            [-0.10, 0.62, 0.0],  # 10 left_thigh
            [-0.10, 0.28, 0.02],  # 11 left_shin
            [-0.10, 0.02, 0.05],  # 12 left_foot
            [0.10, 0.62, 0.0],  # 13 right_thigh
            [0.10, 0.28, 0.02],  # 14 right_shin
            [0.10, 0.02, 0.05],  # 15 right_foot
        ],
        dtype=np.float64,
    )
    return np.broadcast_to(base[np.newaxis, :, :], (num_t, 16, 3)).copy()


def test_humanoid53_skeleton_recovery_and_smplx_opt_in() -> None:
    verts, _, bone_indices = generate_humanoid_proxy(target_vertices=1600)
    verts_seq = np.stack([verts, verts], axis=0)

    fitter = Humanoid53SkeletonFitter()
    skel_tagged = fitter.fit_from_vertices(verts_seq, bone_indices=bone_indices)
    assert skel_tagged.joint_names == list(HUMANOID16_JOINTS)
    assert skel_tagged.fitter_backend == "humanoid53_apache2"
    assert len(skel_tagged.joint_positions) == 2
    assert len(skel_tagged.joint_positions[0]) == 16
    assert skel_tagged.bone_lengths_m["pelvis->torso"] > 0.1

    # Unlabeled vertex fallback
    skel_unlabeled = fitter.fit_from_vertices(verts_seq)
    assert len(skel_unlabeled.joint_positions[0]) == 16

    # Opt-in SMPL-X fails closed when env var is unset
    with pytest.raises(BackendUnavailableError) as exc_info:
        fitter.fit_external_smplx(verts_seq)
    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE


def test_kinematic_validator_invariance_and_anomalies() -> None:
    seq = _standing_skeleton_seq(6)
    fitter = Humanoid53SkeletonFitter()
    kv = KinematicValidator()

    clean = kv.validate(fitter.fit_from_keypoints(seq))
    assert clean.passed
    assert clean.bone_length_drift_pct == pytest.approx(0.0)
    assert clean.foot_sliding_cm == pytest.approx(0.0)
    assert not clean.joint_limit_violations

    # Rigid SE(3) rotation + translation preserves bone drift and angle validity
    theta = 0.7
    rot = np.array(
        [
            [np.cos(theta), 0.0, np.sin(theta)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta), 0.0, np.cos(theta)],
        ],
        dtype=np.float64,
    )
    seq_rot = (seq @ rot.T) + np.array([2.5, 0.0, -1.3])
    rot_res = kv.validate(fitter.fit_from_keypoints(seq_rot))
    assert rot_res.bone_length_drift_pct == pytest.approx(0.0, abs=1e-4)
    assert not rot_res.joint_limit_violations

    # Bone stretching + stance foot sliding triggers failure
    bad = seq.copy()
    bad[-1, 12, 0] -= 0.15  # 15 cm foot slip & stretched shin
    bad_res = kv.validate(fitter.fit_from_keypoints(bad))
    assert not bad_res.passed
    assert bad_res.bone_length_drift_pct > 2.0
    assert bad_res.foot_sliding_cm >= 2.5


def test_analytical_physics_yup_zmp_penetration_and_reward_wiring() -> None:
    cfg = PhysicsEvaluationConfig(
        frame_rate=24.0,
        ground_y_m=0.0,
        zmp_margin_min_m=0.0,
        max_penetration_depth_cm=2.0,
    )
    evaluator = AnalyticalPhysicsEvaluator(cfg)

    clean_seq = _standing_skeleton_seq(8)
    clean_res = evaluator.evaluate(skeleton=clean_seq)
    assert clean_res.passed
    assert clean_res.backend == "analytical"
    assert clean_res.zmp_margin_m > 0.05
    assert clean_res.penetration_depth_cm == 0.0

    # Large lateral CoM acceleration in Y-up X direction drives ZMP outside support hull
    unstable_seq = clean_seq.copy()
    for t in range(8):
        # Quadratic horizontal acceleration while feet stay anchored -> ZMP falls behind!
        shift_x = 0.08 * (t * t)
        unstable_seq[t, :10, 0] += shift_x
    unstable_res = evaluator.evaluate(skeleton=unstable_seq)
    assert unstable_res.zmp_margin_m < 0.0
    assert not unstable_res.passed

    # Sub-ground penetration check
    sunk_verts = np.array(
        [[[0.0, -0.08, 0.0], [0.1, 0.5, 0.0], [-0.1, 1.5, 0.0]]],
        dtype=np.float64,
    )
    pen_res = evaluator.evaluate(vertices_seq=sunk_verts)
    assert pen_res.penetration_depth_cm == pytest.approx(8.0, abs=1e-4)
    assert not pen_res.passed

    # CompositeRewardModel Layer 2 integration via skeleton input
    rm = CompositeRewardModel(CompositeRewardConfig(mode="hard_veto"))
    bd = rm.evaluate(
        {
            "skeleton": clean_seq,
            "metrics": {
                "chamfer_mm": 1.0,
                "neural_score": 0.9,
                # L0 topology keys so skeleton-only candidate passes L0 gate
                "non_manifold_edges": 0.0,
                "degenerate_faces": 0.0,
                "self_intersections": 0.0,
                "finite_ratio": 1.0,
            },
        }
    )
    assert bd.layer0_passed
    assert "zmp_margin_m" in bd.metrics
    assert bd.layer2_physics > 0.6
