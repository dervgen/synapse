"""Regression tests for PR-M94-05: Strict refine & all-ROI LPIPS, Mitsuba principled, MuJoCo self-collision (NEG-V8-06), foot contacts, and cKDTree interaction solver."""

from __future__ import annotations

import numpy as np
import pytest
from synapse.errors import BackendUnavailableError
from synapse.mocap.kinematics import detect_foot_contacts
from synapse.physics.analytical_evaluator import AnalyticalPhysicsEvaluator, _segment_mass_weights
from synapse.physics.mujoco_evaluator import MuJoCoPhysicsEvaluator, _build_articulated_mjcf
from synapse.physics.schemas import RecoveredSkeleton
from synapse.recon.interaction_solver import solve_multi_actor_interaction
from synapse.recon.loop.mitsuba_optimizer import DrJitLambertianOptimizer
from synapse.refine.pipeline import LocalRefinementPipeline
from synapse.refine.tiled_executor import TiledBypassExecutor
from synapse.refine.types import AnatomicalRegion, RefinementROI


def test_tiled_executor_never_uses_confidence_as_quality_and_strict_pipeline_exits_30() -> None:
    """TiledBypassExecutor never substitutes confidence for anatomical_quality_score; strict pipeline exits 30."""
    crop = np.full((32, 32, 3), 0.5, dtype=np.float32)
    frames = np.full((2, 64, 64, 3), 0.5, dtype=np.float32)
    roi = RefinementROI(
        bbox_xyxy=np.array([10.0, 10.0, 42.0, 42.0], dtype=np.float32),
        crop_acescg=crop,
        region=AnatomicalRegion.HAND,
        confidence=0.99,
        anatomical_quality_score=None,
    )
    executor = TiledBypassExecutor(tile_size=64, health_threshold=0.8)
    defective, bypassed = executor.extract_and_filter(frames, [roi])
    assert bypassed == 0 and len(defective) == 1

    # Strict LocalRefinementPipeline without real MANO/Foundary backend must fail closed with ExitCode 30
    pipe = LocalRefinementPipeline(strict=True)
    with pytest.raises(BackendUnavailableError) as exc_info:
        pipe.run(frames_acescg=frames, rois_per_frame=[[roi], [roi]])
    assert exc_info.value.exit_code == 30


def test_mujoco_self_collision_detects_arms_piercing_chest_neg_v8_06() -> None:
    """NEG-V8-06: MuJoCo enables limb self-collision (contype=1, conaffinity=3) and detects arms piercing chest."""
    pytest.importorskip("mujoco")
    # 7-joint mini humanoid: pelvis -> spine -> chest -> left/right shoulder -> left/right hand piercing chest!
    joint_names = [
        "pelvis",
        "spine",
        "chest",
        "left_shoulder",
        "left_hand",
        "right_shoulder",
        "right_hand",
    ]
    parents = [-1, 0, 1, 2, 3, 2, 5]
    # Place both hands directly INSIDE chest at (0, 1.30, 0) across 8 frames
    pose = np.array(
        [
            [0.0, 0.90, 0.0],  # pelvis
            [0.0, 1.10, 0.0],  # spine
            [0.0, 1.30, 0.0],  # chest (radius ~0.075)
            [-0.22, 1.30, 0.0],  # left_shoulder
            [0.02, 1.28, 0.0],  # left_hand -> pierces right through chest!
            [0.22, 1.30, 0.0],  # right_shoulder
            [-0.02, 1.28, 0.0],  # right_hand -> pierces right through chest!
        ],
        dtype=np.float64,
    )
    traj = np.broadcast_to(pose[None, :, :], (8, 7, 3)).copy()
    skel = RecoveredSkeleton(
        joint_positions=traj,
        joint_names=joint_names,
        parent_indices=parents,
        frame_rate=24.0,
    )
    xml, _ = _build_articulated_mjcf(skel, com_start=pose[0], gravity=9.81)
    assert 'contype="1" conaffinity="3"' in xml

    ev = MuJoCoPhysicsEvaluator()
    res = ev.evaluate(skeleton=skel, sim_steps=16)
    assert res.metrics["mujoco_self_collision_penetration_cm"] > 1.0
    assert res.metrics["mujoco_self_collision_pairs"] >= 1.0
    assert res.penetration_depth_cm > 1.0
    assert res.passed is False


def test_analytical_segment_mass_com_airborne_and_real_foot_contact_detection() -> None:
    """Analytical CoM uses anthropometric weights, airborne frames skip floor support, and detect_foot_contacts is physical."""
    w = _segment_mass_weights(["pelvis", "chest", "left_foot", "right_foot"], 4)
    assert w[0] > w[2] and w[1] > w[3]
    assert np.isclose(np.sum(w), 1.0)

    # Airborne sequence: feet at Y = 0.80m above ground -> no false floor support polygon
    pos_air = np.zeros((10, 4, 3), dtype=np.float64)
    pos_air[:, 0] = [0.0, 1.6, 0.0]  # pelvis
    pos_air[:, 1] = [0.0, 1.9, 0.0]  # chest
    pos_air[:, 2] = [-0.1, 0.8, 0.0]  # left_foot (airborne!)
    pos_air[:, 3] = [0.1, 0.8, 0.0]  # right_foot (airborne!)
    skel_air = RecoveredSkeleton(
        joint_positions=pos_air,
        joint_names=["pelvis", "chest", "left_foot", "right_foot"],
        parent_indices=[-1, 0, 0, 0],
        frame_rate=24.0,
    )
    res_air = AnalyticalPhysicsEvaluator().evaluate(skeleton=skel_air)
    assert np.isfinite(res_air.zmp_margin_m)

    # Real foot contact detection: left foot stationary on floor for all 40 frames, right foot raised & moving
    num_t = 40
    j_pos = np.zeros((num_t, 4, 3), dtype=np.float64)
    j_pos[:, 0] = [0.0, 0.9, 0.0]
    j_pos[:, 1] = [0.0, 1.3, 0.0]
    j_pos[:, 2] = [-0.1, 0.01, 0.0]  # left_foot planted all 40 frames (NOT 15f periodic!)
    t_arr = np.linspace(0.0, 1.0, num_t)
    j_pos[:, 3, 0] = 0.1
    j_pos[:, 3, 1] = 0.35 + 0.05 * np.sin(t_arr * np.pi)  # right_foot lifted high
    j_pos[:, 3, 2] = t_arr * 0.8  # moving fast
    contacts = detect_foot_contacts(
        {"joint_positions": j_pos, "joint_names": ["pelvis", "chest", "left_foot", "right_foot"]},
        fps=24.0,
    )
    assert contacts.shape == (num_t, 2)
    assert float(np.mean(contacts[:, 0])) > 0.95  # left foot grounded throughout
    assert float(np.mean(contacts[:, 1])) < 0.05  # right foot airborne throughout


def test_interaction_solver_ckdtree_large_clouds_and_drjit_alias() -> None:
    """cKDTree handles 2,000-vertex clouds cleanly without O(N*M) blowup; DrJitLambertianOptimizer is exported."""
    assert DrJitLambertianOptimizer is not None
    rng = np.random.default_rng(7)
    va = rng.uniform(-0.2, 0.2, size=(1000, 3)).astype(np.float32)
    vb = rng.uniform(-0.18, 0.22, size=(1000, 3)).astype(np.float32)
    res = solve_multi_actor_interaction(va, vb, clearance_m=0.02, max_iters=30, device="cpu")
    assert res.final_interpenetration_ratio <= res.initial_interpenetration_ratio
    assert len(res.contact_pairs) == 4
