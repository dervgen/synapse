"""Tests for complex martial arts, boxing, and Tai Chi mocap profiles & Tier E scenes."""

from __future__ import annotations

import math

import numpy as np
from synapse.metrics.motion_fidelity import (
    compute_acceleration_jitter,
    evaluate_motion_fidelity,
)
from synapse.mocap.bvh_loader import synthesize_classic_motion_gt
from synapse.mocap.motion_extract import (
    SMPL22_JOINT_NAMES,
    SMPL22_PARENTS,
    SMPL22_REST_LOCAL_POSITIONS_M,
)
from synapse.mocap.retargeting import (
    SkeletonRigSpec,
    build_retarget_config,
    retarget_motion_to_rig,
)


def _make_neg_z_rig() -> SkeletonRigSpec:
    rest = np.asarray(SMPL22_REST_LOCAL_POSITIONS_M, dtype=np.float32).copy()
    rest[:, 0] = -rest[:, 0]
    rest[:, 2] = -rest[:, 2]
    rots = np.zeros((len(SMPL22_JOINT_NAMES), 4), dtype=np.float32)
    rots[:, 3] = 1.0
    return SkeletonRigSpec(
        convention="mixamo_neg_z",
        joint_names=SMPL22_JOINT_NAMES,
        parent_indices=SMPL22_PARENTS,
        rest_local_positions=rest,
        rest_local_rotations_xyzw=rots,
    )


def test_boxing_profile_preserves_high_speed_punch_extension() -> None:
    kin = synthesize_classic_motion_gt("boxing_combo", num_frames=72, fps=30.0)
    rig = _make_neg_z_rig()
    rt_box = retarget_motion_to_rig(
        kin, rig, config=build_retarget_config("boxing"), backend="python_oracle"
    )
    rt_slow = retarget_motion_to_rig(
        kin, rig, config=build_retarget_config("taichi"), backend="python_oracle"
    )

    # Measure peak left/right wrist linear speed (m/s)
    def _peak_wrist_speed(jp: np.ndarray) -> float:
        vel = np.linalg.norm(jp[1:, [20, 21]] - jp[:-1, [20, 21]], axis=-1) * 30.0
        return float(np.max(vel))

    raw_peak = _peak_wrist_speed(kin.joint_positions)
    box_peak = _peak_wrist_speed(rt_box.kinematics.joint_positions)
    slow_peak = _peak_wrist_speed(rt_slow.kinematics.joint_positions)

    assert raw_peak > 3.0  # Real snappy punch speed
    assert box_peak > slow_peak  # Boxing profile preserves punch crispness better than slow filter
    assert box_peak >= raw_peak * 0.80
    assert rt_box.max_bone_length_drift_m < 1e-4


def test_wushu_360_airborne_spinning_kick_continuity_and_zero_false_contact() -> None:
    kin = synthesize_classic_motion_gt("wushu_spinning_kick", num_frames=72, fps=30.0)
    # Airborne frames must have zero foot contacts and lifted pelvis
    airborne_mask = kin.foot_contacts.sum(axis=-1) == 0.0
    assert int(np.sum(airborne_mask)) >= 12
    assert float(np.max(kin.joint_positions[airborne_mask, 0, 1])) > 1.25

    rig = _make_neg_z_rig()
    rt = retarget_motion_to_rig(
        kin, rig, config=build_retarget_config("martial_arts"), backend="python_oracle"
    )
    assert rt.kinematics.joint_rotations_xyzw is not None
    q = rt.kinematics.joint_rotations_xyzw
    min_dot = float(np.min(np.sum(q[1:] * q[:-1], axis=-1)))
    # Strict hemisphere continuity across full 360-deg spin (no SLERP flips!)
    assert min_dot >= -1e-4
    assert rt.max_bone_length_drift_m < 1e-4
    # Peak airborne pelvis height preserved
    assert float(np.max(rt.kinematics.joint_positions[:, 0, 1])) > 1.20


def test_taichi_cloud_hands_smoothness_and_golden_rooster_single_leg_balance() -> None:
    kin = synthesize_classic_motion_gt("taichi_cloud_hands", num_frames=90, fps=30.0)
    rig = _make_neg_z_rig()
    rt = retarget_motion_to_rig(
        kin, rig, config=build_retarget_config("taichi"), backend="python_oracle"
    )

    # Golden Rooster single-leg phase (last 20 frames): left foot planted, right knee lifted high
    jp = rt.kinematics.joint_positions
    l_ankle_y = float(np.mean(jp[-15:, 7, 1]))
    r_knee_y = float(np.max(jp[-15:, 5, 1]))
    assert r_knee_y - l_ankle_y > 0.55  # Clearly lifted knee above planted support ankle

    _, rms_jerk = compute_acceleration_jitter(jp, fps=30.0)
    assert math.isfinite(rms_jerk) and rms_jerk < 200.0
    rep = evaluate_motion_fidelity(
        jp,
        fps=30.0,
        foot_sliding_cm=float(rt.kinematics.clamped_foot_slip_cm_s),
        retargeted_joints_3d=jp,
        retargeted_quats_xyzw=rt.kinematics.joint_rotations_xyzw,
        max_bone_length_drift_mm=rt.max_bone_length_drift_m * 1000.0,
    )
    assert rep.gates_passed is True
