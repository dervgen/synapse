"""Unit tests for MotionBench-v1 metrics, manifest contracts, and regression gates (PR 1)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
from synapse.bench.motion_bench import (
    ClipEvalOutcome,
    MotionBenchClip,
    MotionBenchGatePolicy,
    MotionBenchManifest,
    MotionBenchScorecard,
    compare_scorecard_to_baseline,
)
from synapse.bench.motion_report import render_motion_bench_html
from synapse.metrics.motion_fidelity import (
    check_retarget_orientation_sanity,
    compute_gait_phase_correlation,
    compute_joint_geodesic_error_deg,
    compute_motion_composite_score,
    compute_motion_matrix_rotation_errors,
    compute_mpjpe_pelvis_rigid,
    compute_per_region_pa_mpjpe,
    compute_swing_lift_preservation,
    compute_world_trajectory_errors,
    evaluate_motion_fidelity,
    matrices_to_quats_xyzw,
    quats_xyzw_to_matrices,
)
from synapse.recon.motion_extract import SMPL22_PARENTS, _synthesize_oracle_motion


def test_mpjpe_pelvis_rigid_is_rotation_invariant_but_detects_scale_error() -> None:
    kin, _ = _synthesize_oracle_motion(24, 30.0, 640, 360)
    gt = kin.joint_positions.astype(np.float64)

    # Rotate +73 deg around Y and translate root -> exact 0.0 mm rigid MPJPE, scale = 1.0
    ang = math.radians(73.0)
    rot_y = np.array(
        [[math.cos(ang), 0.0, math.sin(ang)], [0.0, 1.0, 0.0], [-math.sin(ang), 0.0, math.cos(ang)]]
    )
    pred_rot = gt @ rot_y.T + np.array([1.2, -0.3, 2.5])
    mpjpe_mm, pose_scale, frame_scale = compute_mpjpe_pelvis_rigid(pred_rot, gt)
    assert mpjpe_mm == pytest.approx(0.0, abs=1e-4)
    assert pose_scale == pytest.approx(1.0, abs=1e-4)
    assert frame_scale == pytest.approx(1.0, abs=1e-4)

    # Oversize predicted skeleton by 1.5x -> pelvis-rigid MPJPE catches scale error (no cheating!)
    pred_scaled = gt * 1.5
    mpjpe_scaled_mm, pose_scale_s, frame_scale_s = compute_mpjpe_pelvis_rigid(pred_scaled, gt)
    assert mpjpe_scaled_mm > 150.0
    assert pose_scale_s == pytest.approx(1.0 / 1.5, abs=1e-3)
    assert frame_scale_s == pytest.approx(1.0 / 1.5, abs=1e-3)


def test_per_region_pa_mpjpe_isolates_lower_body_error() -> None:
    kin, _ = _synthesize_oracle_motion(16, 30.0, 640, 360)
    gt = kin.joint_positions.astype(np.float64)
    pred = gt.copy()
    # Perturb only left/right ankles (7, 8) by 20 cm
    pred[:, [7, 8], 2] += 0.20
    regions = compute_per_region_pa_mpjpe(pred, gt)
    assert regions["lower_body"] > regions["upper_body"] * 2.0
    assert regions["lower_body"] > 40.0


def test_joint_geodesic_error_handles_sign_equivalence_and_exact_angles() -> None:
    q_gt = np.zeros((10, 22, 4), dtype=np.float32)
    q_gt[..., 3] = 1.0
    # Antipodal sign flip (-q == q in SO(3)) -> exact 0 deg
    assert compute_joint_geodesic_error_deg(-q_gt, q_gt) == pytest.approx(0.0, abs=1e-4)

    # Pure 90-degree rotation around X on every joint -> exact 90 deg
    q_90 = np.zeros_like(q_gt)
    q_90[..., 0] = math.sin(math.pi / 4.0)
    q_90[..., 3] = math.cos(math.pi / 4.0)
    assert compute_joint_geodesic_error_deg(q_90, q_gt) == pytest.approx(90.0, abs=1e-3)


def test_gait_phase_correlation_and_swing_lift_preservation() -> None:
    kin, _ = _synthesize_oracle_motion(48, 30.0, 640, 360)
    gt = kin.joint_positions.astype(np.float64)

    # Rotated 90 deg around Y -> gait phase correlation must stay near 1.0
    rot_90 = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    gait_same = compute_gait_phase_correlation(gt @ rot_90.T, gt)
    assert gait_same["ankle_z_corr_mean"] > 0.99
    assert gait_same["knee_angle_corr_mean"] > 0.99

    # Swing-lift preservation catches Laplacian-flattened swing arc
    raw = np.zeros((45, 9, 3), dtype=np.float64)
    contacts = np.zeros((45, 2), dtype=np.float32)
    contacts[:15, 0] = 1.0
    contacts[30:, 0] = 1.0
    for f in range(15, 30):
        u = (f - 15) / 14.0
        raw[f, 7, 1] = 0.16 * math.sin(u * math.pi)
    assert compute_swing_lift_preservation(raw, raw, contacts) == pytest.approx(1.0, abs=1e-4)
    flattened = raw.copy()
    flattened[15:30, 7, 1] *= 0.30
    assert compute_swing_lift_preservation(raw, flattened, contacts) < 0.35


def test_retarget_orientation_sanity_detects_arm_flip_and_facing_inversion() -> None:
    kin, _ = _synthesize_oracle_motion(16, 30.0, 640, 360)
    src = kin.joint_positions.astype(np.float64)
    assert kin.joint_rotations_xyzw is not None

    ok = check_retarget_orientation_sanity(src, src, kin.joint_rotations_xyzw)
    assert ok["retarget_facing_cos"] > 0.99
    assert ok["retarget_arm_inversion_rate"] == pytest.approx(0.0)
    assert ok["quat_hemisphere_min_dot"] >= 0.0

    # Simulate Bug 1: facing flipped 180 deg & elbows flipped overhead (+Y above shoulders)
    bad = src.copy()
    bad[:, :, 0] = -bad[:, :, 0]
    bad[:, :, 2] = -bad[:, :, 2]
    bad[:, 18, 1] = bad[:, 16, 1] + 0.25
    bad[:, 19, 1] = bad[:, 17, 1] + 0.25
    res_bad = check_retarget_orientation_sanity(src, bad, kin.joint_rotations_xyzw)
    assert res_bad["retarget_facing_cos"] < -0.95
    assert res_bad["retarget_arm_inversion_rate"] == pytest.approx(1.0)


def test_manifest_roundtrip_selection_and_sha256_verification(tmp_path: Path) -> None:
    vid = tmp_path / "clips" / "a01.mp4"
    vid.parent.mkdir(parents=True, exist_ok=True)
    vid.write_bytes(b"fake-mp4-bytes-a01")
    sha = hashlib.sha256(vid.read_bytes()).hexdigest()
    gt_npz = tmp_path / "gt" / "a01_gt.npz"
    gt_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(gt_npz, joint_positions=np.zeros((10, 22, 3), dtype=np.float32))

    manifest = MotionBenchManifest(
        version="1.0.0",
        drive_root="gdrive:dervgen/data/benchmarks/motion_bench_v1",
        default_renderer="fulgur",
        clips=(
            MotionBenchClip(
                clip_id="A01",
                name="gt_soldier_walk_static",
                tier="tier_a_gt",
                source_type="3d_render_gt",
                character_rig="Soldier.glb",
                camera_mode="static",
                frame_count=60,
                fps=30.0,
                video_relpath="clips/a01.mp4",
                video_sha256=sha,
                gt_skeleton_relpath="gt/a01_gt.npz",
                has_3d_gt=True,
                is_walking_gait=True,
                suites=("fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all"),
            ),
            MotionBenchClip(
                clip_id="C02",
                name="mocap_cmu_squat_reach",
                tier="tier_c_mocap_gt",
                source_type="classic_mocap_gt",
                character_rig="Michelle.glb",
                camera_mode="static",
                frame_count=72,
                fps=30.0,
                suites=("cpu-replay", "gpu-weekly-all"),
            ),
        ),
    )
    m_path = manifest.to_json(tmp_path / "manifest_v1.json")
    loaded = MotionBenchManifest.from_json(m_path)
    assert loaded.default_renderer == "fulgur"
    assert len(loaded.select_clips("fast")) == 1
    assert len(loaded.select_clips("gpu-nightly")) == 1
    assert len(loaded.select_clips("gpu-weekly-all")) == 2
    assert loaded.verify_local_assets(tmp_path, suite_mode="gpu-nightly") == []

    # Corrupt file -> SHA256 mismatch caught deterministically
    vid.write_bytes(b"corrupted-bytes")
    errs = loaded.verify_local_assets(tmp_path, suite_mode="gpu-nightly")
    assert len(errs) == 1
    assert "sha256 mismatch" in errs[0]


def test_scorecard_hard_gates_and_baseline_delta_regression() -> None:
    kin, _ = _synthesize_oracle_motion(30, 30.0, 640, 360)
    gt = kin.joint_positions
    assert kin.joint_rotations_xyzw is not None

    clip = MotionBenchClip(
        clip_id="A01",
        name="gt_soldier_walk_static",
        tier="tier_a_gt",
        source_type="3d_render_gt",
        character_rig="Soldier.glb",
        camera_mode="static",
        frame_count=30,
        fps=30.0,
        has_3d_gt=True,
        is_walking_gait=True,
    )
    policy = MotionBenchGatePolicy()

    rep_clean = evaluate_motion_fidelity(
        gt,
        fps=30.0,
        foot_sliding_cm=0.12,
        gt_joints_3d=gt,
        pred_quats_xyzw=kin.joint_rotations_xyzw,
        gt_quats_xyzw=kin.joint_rotations_xyzw,
        retargeted_joints_3d=gt,
        retargeted_quats_xyzw=kin.joint_rotations_xyzw,
        max_bone_length_drift_mm=0.0,
    )
    assert rep_clean.composite_score is not None and rep_clean.composite_score >= 95.0
    assert compute_motion_composite_score(rep_clean) >= 95.0

    sc = MotionBenchScorecard(
        manifest_version="1.0.0",
        suite_mode="gpu-nightly",
        backend="gvhmr",
        renderer="fulgur",
        git_sha="f02cfbd",
        timestamp_utc="2026-12-06T12:00:00Z",
        outcomes=[
            ClipEvalOutcome(
                clip_id=clip.clip_id,
                clip_name=clip.name,
                tier=clip.tier,
                report=rep_clean,
                hard_violations=policy.evaluate_clip_hard_gates(rep_clean, clip),
            )
        ],
    )
    sc.recompute_aggregates()
    assert sc.passed is True

    # Compare against identical baseline -> exit 0
    cmp_ok = compare_scorecard_to_baseline(sc, sc.aggregate_metrics, policy=policy)
    assert cmp_ok.passed is True
    assert cmp_ok.exit_code == 0

    # Inject a PA-MPJPE regression (+6 mm > +3 mm tolerance) -> strictly exit 40!
    base_strict = dict(sc.aggregate_metrics)
    base_strict["pa_mpjpe_mm"] = -6.0  # makes current 0.0 look +6.0 worse than baseline
    cmp_reg = compare_scorecard_to_baseline(sc, base_strict, policy=policy)
    assert cmp_reg.passed is False
    assert cmp_reg.exit_code == 40
    assert any("pa_mpjpe_mm" in r for r in cmp_reg.delta_regressions)

    # Inject Hard Gate violation (foot sliding 0.8 cm/s > 0.3 cm/s) -> exit 40!
    rep_slip = evaluate_motion_fidelity(gt, fps=30.0, foot_sliding_cm=0.8, gt_joints_3d=gt)
    hard_v = policy.evaluate_clip_hard_gates(rep_slip, clip)
    assert any("foot_sliding_cm" in msg for msg in hard_v)


def test_world_trajectory_errors_world_frame_invariant_and_detects_drift() -> None:
    kin, _ = _synthesize_oracle_motion(60, 30.0, 640, 360)
    gt = kin.joint_positions.astype(np.float64)

    # Arbitrary world yaw (+55 deg) and origin shift (+3m, 0, -2m): WA-MPJPE / W-MPJPE-first / RTE == 0!
    ang = math.radians(55.0)
    rot_y = np.array(
        [[math.cos(ang), 0.0, math.sin(ang)], [0.0, 1.0, 0.0], [-math.sin(ang), 0.0, math.cos(ang)]]
    )
    pred_shifted = gt @ rot_y.T + np.array([3.0, 0.0, -2.0])
    w_ok = compute_world_trajectory_errors(pred_shifted, gt)
    assert w_ok["wa_mpjpe_mm"] == pytest.approx(0.0, abs=1e-3)
    assert w_ok["w_mpjpe_first_mm"] == pytest.approx(0.0, abs=1e-3)
    assert w_ok["rte_pct"] is not None and w_ok["rte_pct"] == pytest.approx(0.0, abs=1e-3)

    # Progressive linear world drift (0 -> 0.5m along X): W-MPJPE-first catches full drift (>150mm),
    # while WA-MPJPE catches residual heading/body mismatch (>25mm) and RTE% catches root drift.
    pred_drift = gt.copy()
    pred_drift[:, :, 0] += np.linspace(0.0, 0.50, gt.shape[0])[:, None]
    w_bad = compute_world_trajectory_errors(pred_drift, gt)
    assert w_bad["wa_mpjpe_mm"] is not None and w_bad["wa_mpjpe_mm"] > 25.0
    assert w_bad["w_mpjpe_first_mm"] is not None and w_bad["w_mpjpe_first_mm"] > 150.0
    assert w_bad["rte_pct"] is not None and w_bad["rte_pct"] > 0.5

    # Walking-speed scale error (0.5x world path speed): WA-MPJPE cannot absorb speed error (>200mm)
    pred_slow = gt.copy()
    root_delta = gt[:, 0:1, :] - gt[0:1, 0:1, :]
    pred_slow -= 0.5 * root_delta
    w_slow = compute_world_trajectory_errors(pred_slow, gt)
    assert w_slow["wa_mpjpe_mm"] is not None and w_slow["wa_mpjpe_mm"] > 200.0
    assert w_slow["rte_pct"] is not None and w_slow["rte_pct"] > 10.0


def test_motion_matrix_rotation_errors_so3_se3_and_root_local_split() -> None:
    kin, _ = _synthesize_oracle_motion(24, 30.0, 640, 360)
    assert kin.joint_rotations_xyzw is not None
    q_gt = kin.joint_rotations_xyzw.astype(np.float64)
    r_gt = quats_xyzw_to_matrices(q_gt)
    assert np.allclose(quats_xyzw_to_matrices(matrices_to_quats_xyzw(r_gt)), r_gt, atol=1e-10)

    # Apply constant 90-deg global yaw offset ONLY to root (joint 0):
    # local_joint_geodesic, root_rot_err_deg, global_bone_geodesic, angular_vel_err must ALL stay ~0!
    r_yaw = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    r_pred = r_gt.copy()
    r_pred[:, 0] = r_yaw[None, :, :] @ r_pred[:, 0]

    # Wrap as 4x4 SE(3) homogeneous motion matrices to test direct 4x4 input support
    se3_pred = np.broadcast_to(np.eye(4), (*r_pred.shape[:2], 4, 4)).copy()
    se3_pred[..., :3, :3] = r_pred
    se3_gt = np.broadcast_to(np.eye(4), (*r_gt.shape[:2], 4, 4)).copy()
    se3_gt[..., :3, :3] = r_gt

    res = compute_motion_matrix_rotation_errors(
        se3_pred, se3_gt, parent_indices=SMPL22_PARENTS, fps=30.0
    )
    assert res["local_joint_geodesic_err_deg"] == pytest.approx(0.0, abs=1e-4)
    assert res["root_rot_err_deg"] == pytest.approx(0.0, abs=1e-4)
    assert res["global_bone_geodesic_err_deg"] == pytest.approx(0.0, abs=1e-4)
    assert res["angular_vel_err_deg_s"] == pytest.approx(0.0, abs=1e-4)

    # Perturb joint 4 (left_knee) by 20 deg around X -> caught in local & FK-global & angular vel
    ang = math.radians(20.0)
    r_x20 = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(ang), -math.sin(ang)], [0.0, math.sin(ang), math.cos(ang)]]
    )
    r_bad = r_gt.copy()
    r_bad[12:, 4] = r_bad[12:, 4] @ r_x20
    res_bad = compute_motion_matrix_rotation_errors(
        r_bad, r_gt, parent_indices=SMPL22_PARENTS, fps=30.0
    )
    assert res_bad["local_joint_geodesic_err_deg"] is not None
    assert res_bad["local_joint_geodesic_err_deg"] > 0.4
    assert res_bad["global_bone_geodesic_err_deg"] is not None
    assert res_bad["global_bone_geodesic_err_deg"] > res_bad["local_joint_geodesic_err_deg"]
    assert res_bad["angular_vel_err_deg_s"] is not None and res_bad["angular_vel_err_deg_s"] > 0.5


def test_rms_jerk_gate_is_enforced_and_radar_marks_missing_axes_na() -> None:
    kin, _ = _synthesize_oracle_motion(20, 30.0, 640, 360)
    jittery = kin.joint_positions.astype(np.float64).copy()
    # Inject high-frequency alternating spike -> massive RMS jerk (> 250 m/s^3)
    jittery[::2] += 0.05
    rep = evaluate_motion_fidelity(jittery, fps=30.0, gt_joints_3d=kin.joint_positions)
    clip = MotionBenchClip(
        clip_id="A01",
        name="jitter_test",
        tier="tier_a_gt",
        source_type="3d_render_gt",
        character_rig="Soldier.glb",
        camera_mode="static",
        frame_count=20,
        fps=30.0,
        has_3d_gt=True,
    )
    policy = MotionBenchGatePolicy()
    violations = policy.evaluate_clip_hard_gates(rep, clip)
    assert any("rms_jerk_mps3" in msg for msg in violations)

    # Radar chart must show Reprojection (N/A) instead of faking 85 when unmeasured!
    sc = MotionBenchScorecard(
        manifest_version="1.0.0",
        suite_mode="fast",
        backend="gvhmr",
        renderer="fulgur",
        git_sha="test123",
        timestamp_utc="2026-12-07T00:00:00Z",
        outcomes=[
            ClipEvalOutcome(clip_id="A01", clip_name="jitter_test", tier="tier_a_gt", report=rep)
        ],
    )
    sc.recompute_aggregates()
    html_text = render_motion_bench_html(sc)
    assert "Reprojection (N/A)" in html_text
    assert "Reprojection (85)" not in html_text
