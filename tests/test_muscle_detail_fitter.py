# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for muscle ingestion, LBS residual stripping, LM fiber fitting, RBF PSD & NEG-MR06."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from synapse.errors import AssetNotFoundError, ExitCode, PhysicsSolverError
from synapse.mocap._fk_math import _quat_axis_angle_xyzw
from synapse.recon.muscle_detail import (
    MAX_VOLUME_DRIFT_PCT,
    FiberFitConfig,
    MuscleFiberSpec,
    PoseMeshObservation,
    SecondarySpringBoneSpec,
    TissueZoneId,
    bin_video_keyframes,
    build_canonical_spring_bones,
    build_humanoid_rest_skeleton,
    compute_contour_iou_gain,
    compute_lbs_mesh,
    compute_signed_mesh_volume,
    deform_vertices_multi_fiber,
    extract_pose_space_rbf_targets,
    fit_dataset_muscle_and_tissue,
    fit_muscle_fibers_lm,
    identify_soft_tissue_compliance_from_video,
    ingest_action_video_observations,
    ingest_dual_pose_observations,
    load_pose_mesh_file,
    strip_lbs_residual,
    verify_spring_physics_stability,
)


def _make_upper_arm_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight closed cylinder positioned along left upper arm (0.18..0.44, 1.44, 0)."""
    o = np.array([0.18, 1.44, 0.0], dtype=np.float64)
    ins = np.array([0.44, 1.44, 0.0], dtype=np.float64)
    axis = ins - o
    radius = 0.052
    n_rings, n_seg = 18, 24
    verts: list[np.ndarray] = []
    for r in range(n_rings):
        t = r / float(n_rings - 1)
        c = o + t * axis
        for s in range(n_seg):
            ang = 2.0 * math.pi * s / float(n_seg)
            verts.append(c + np.array([0.0, radius * math.cos(ang), radius * math.sin(ang)]))
    c0, c1 = len(verts), len(verts) + 1
    verts.append(o.copy())
    verts.append(ins.copy())

    faces: list[tuple[int, int, int]] = []
    for r in range(n_rings - 1):
        for s in range(n_seg):
            sn = (s + 1) % n_seg
            a, b = r * n_seg + s, r * n_seg + sn
            c, d = (r + 1) * n_seg + s, (r + 1) * n_seg + sn
            faces.append((a, c, b))
            faces.append((b, c, d))
    top_off = (n_rings - 1) * n_seg
    for s in range(n_seg):
        sn = (s + 1) % n_seg
        faces.append((c0, s, sn))
        faces.append((c1, top_off + sn, top_off + s))
    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    if compute_signed_mesh_volume(v_arr, f_arr) < 0.0:
        f_arr = f_arr[:, [0, 2, 1]]
    return v_arr, f_arr


def _identity_quats(n_joints: int = 65) -> np.ndarray:
    q = np.zeros((n_joints, 4), dtype=np.float64)
    q[:, 3] = 1.0
    return q


def test_lbs_stripping_and_video_keyframe_binning() -> None:
    """strip_lbs_residual isolates pure non-rigid muscle bulge after skeletal elbow flexion."""
    rest_v, faces = _make_upper_arm_mesh()
    j_pos, parents, _ = build_humanoid_rest_skeleton()
    q_flex = _identity_quats(len(parents))
    q_flex[11] = _quat_axis_angle_xyzw((0.0, 0.0, 1.0), 1.45)

    lbs_v = compute_lbs_mesh(rest_v, j_pos, parents, q_flex)
    gt_bulge = np.zeros_like(rest_v)
    gt_bulge[:, 2] = 0.008 * np.sin(np.pi * np.clip((rest_v[:, 0] - 0.18) / 0.26, 0.0, 1.0))
    obs_v = lbs_v + gt_bulge

    delta_v, lbs_recovered = strip_lbs_residual(rest_v, obs_v, j_pos, parents, q_flex)
    assert float(np.max(np.abs(lbs_recovered - lbs_v))) < 1e-10
    assert float(np.max(np.abs(delta_v - gt_bulge))) < 1e-10

    # Action video binning across 8 frames with ramping elbow angle
    frames: list[PoseMeshObservation] = []
    for idx, angle in enumerate([0.05, 0.12, 0.35, 0.70, 1.10, 1.42, 1.50, 0.20]):
        qf = _identity_quats(len(parents))
        qf[11] = _quat_axis_angle_xyzw((0.0, 0.0, 1.0), angle)
        vf = compute_lbs_mesh(rest_v, j_pos, parents, qf) + (angle / 1.5) * gt_bulge
        frames.append(
            PoseMeshObservation(
                pose_label="video_frame",
                frame_index=idx,
                vertices=vf,
                faces=faces,
                joint_rotations_xyzw=qf,
            )
        )
    relaxed_b, flexed_b = bin_video_keyframes(frames, [11])
    assert any(f.frame_index == 0 for f in relaxed_b)
    assert any(f.frame_index == 6 for f in flexed_b)

    ds = ingest_action_video_observations(frames, [11])
    assert ds.joint_flexion_angles_rad[11] > 1.35
    assert float(np.max(np.linalg.norm(ds.lbs_residuals_flexed, axis=-1))) > 0.005


def test_lm_fiber_fitter_recovers_synthetic_ground_truth_and_rbf_psd() -> None:
    """LM solver recovers ground-truth biceps bulge & radius (< 0.5 mm error, NEG-MR01/03 pass)."""
    rest_v, faces = _make_upper_arm_mesh()
    gt_fiber = MuscleFiberSpec(
        name="biceps_brachii_l",
        driver_joint_index=11,
        driver_axis=2,
        zone_id=TissueZoneId.kUpperArmBicep,
        origin_local=(0.19, 1.44, 0.015),
        insertion_local=(0.43, 1.44, 0.015),
        preferred_bulge_dir=(0.0, 0.25, 0.968),
        max_radial_bulge_mm=13.5,
        influence_radius_mm=78.0,
    )
    gt_deformed, _ = deform_vertices_multi_fiber(
        rest_v,
        [gt_fiber],
        [1.0],
        isovolumetric_compensation=True,
        faces=faces,
        dtype=np.float64,
    )
    target_delta = gt_deformed - rest_v

    # Start from perturbed initial guess (bulge off by 6.5 mm, radius off by 20 mm)
    init_fiber = gt_fiber.model_copy(
        update={
            "max_radial_bulge_mm": 7.0,
            "influence_radius_mm": 58.0,
        }
    )
    cfg = FiberFitConfig(
        max_iterations=25,
        fit_endpoint_offsets=False,
        isovolumetric_compensation=True,
    )
    fitted, pred_v, _tens, mean_err_mm, drift_pct, iters = fit_muscle_fibers_lm(
        rest_v,
        target_delta,
        [init_fiber],
        [1.0],
        faces=faces,
        config=cfg,
    )
    assert iters >= 1
    assert abs(fitted[0].max_radial_bulge_mm - gt_fiber.max_radial_bulge_mm) < 0.8
    assert abs(fitted[0].influence_radius_mm - gt_fiber.influence_radius_mm) < 4.0
    assert mean_err_mm < 0.5
    assert drift_pct <= MAX_VOLUME_DRIFT_PCT

    iou_gain = compute_contour_iou_gain(rest_v, gt_deformed, pred_v)
    assert iou_gain > 0.0

    # Inject localized nonlinear corrective residual and verify RBF PSD target extraction
    nonlinear = np.zeros_like(rest_v)
    nonlinear[:12, 1] = 0.0025  # 2.5 mm crease residual
    q_flex = _identity_quats(65)
    q_flex[11] = _quat_axis_angle_xyzw((0.0, 0.0, 1.0), 1.4)
    rbfs = extract_pose_space_rbf_targets(nonlinear, q_flex, fitted, min_residual_mm=0.25)
    assert len(rbfs) == 1
    assert rbfs[0].driver_bone_index == 11
    assert len(rbfs[0].sparse_vertex_deltas_mm) == 12


def test_video_second_order_soft_tissue_compliance_identification_and_fallback() -> None:
    """Video decay envelope recovers (omega_n, zeta) for mammary/gluteal zones + BMI fallback."""
    fps = 120.0
    t = np.arange(180, dtype=np.float64) / fps
    # Synthetic underdamped oscillations:
    # kBreastMammary: omega_n = 11.0 rad/s (k=121), zeta = 0.25
    # kGluteal:       omega_n = 15.0 rad/s (k=225), zeta = 0.40
    wn_b, z_b = 11.0, 0.25
    wd_b = wn_b * math.sqrt(1.0 - z_b * z_b)
    traj_b = np.zeros((t.size, 3), dtype=np.float64)
    traj_b[:, 1] = 0.03 * np.exp(-z_b * wn_b * t) * np.cos(wd_b * t)

    wn_g, z_g = 15.0, 0.40
    wd_g = wn_g * math.sqrt(1.0 - z_g * z_g)
    traj_g = np.zeros((t.size, 3), dtype=np.float64)
    traj_g[:, 2] = 0.025 * np.exp(-z_g * wn_g * t) * np.cos(wd_g * t)

    zones, springs = identify_soft_tissue_compliance_from_video(
        {
            TissueZoneId.kBreastMammary: traj_b,
            TissueZoneId.kGluteal: traj_g,
        },
        fps=fps,
    )
    breast_sp = next(s for s in springs if s.zone_id == TissueZoneId.kBreastMammary)
    glute_sp = next(s for s in springs if s.zone_id == TissueZoneId.kGluteal)
    assert abs(math.sqrt(breast_sp.stiffness) - wn_b) < 1.2
    assert abs(breast_sp.damping_ratio - z_b) < 0.08
    assert abs(math.sqrt(glute_sp.stiffness) - wn_g) < 1.5
    assert abs(glute_sp.damping_ratio - z_g) < 0.10
    assert len(zones) == 11

    # Fallback without video uses BMI/body_profile priors smoothly
    z_lean, _ = identify_soft_tissue_compliance_from_video({}, body_profile="athletic", bmi=20.0)
    z_soft, _ = identify_soft_tissue_compliance_from_video(
        {}, body_profile="high_adipose", bmi=31.0
    )
    comp_lean = next(
        z for z in z_lean if z.zone_id == TissueZoneId.kTorsoAbdomen
    ).deviatoric_compliance
    comp_soft = next(
        z for z in z_soft if z.zone_id == TissueZoneId.kTorsoAbdomen
    ).deviatoric_compliance
    assert comp_soft > comp_lean


def test_neg_mr06_spring_physics_stability_and_exit_62_fault_injection() -> None:
    """Canonical springs pass 60-step 120 Hz stability; diverging stiffness raises exit 62."""
    for profile in ("athletic", "average", "high_adipose"):
        springs = build_canonical_spring_bones(profile)
        assert verify_spring_physics_stability(springs, num_steps=60, hz=120.0) is True

    # Fault injection: stiffness far above Courant limit (k * dt^2 >> 4) -> numerical blowup
    unstable = SecondarySpringBoneSpec(
        name="explosive_spring",
        stiffness=500000.0,
        damping_ratio=0.05,
    )
    with pytest.raises(PhysicsSolverError) as exc_info:
        verify_spring_physics_stability([unstable], num_steps=60, hz=120.0)
    assert exc_info.value.exit_code == ExitCode.PHYSICS_SOLVER_FAILURE
    assert int(exc_info.value.exit_code) == 62

    # Invalid step rate -> exit 62
    with pytest.raises(PhysicsSolverError) as exc_hz:
        verify_spring_physics_stability(build_canonical_spring_bones("average"), hz=0.0)
    assert exc_hz.value.exit_code == ExitCode.PHYSICS_SOLVER_FAILURE


def test_fit_dataset_end_to_end_and_missing_file_exit_20(tmp_path: Path) -> None:
    """Dataset-level fitter completes cleanly and missing pose file raises exit code 20."""
    rest_v, faces = _make_upper_arm_mesh()
    q_rest = _identity_quats(65)
    q_flex = _identity_quats(65)
    q_flex[11] = _quat_axis_angle_xyzw((0.0, 0.0, 1.0), 1.50)

    j_pos, parents, _ = build_humanoid_rest_skeleton()
    lbs_flex = compute_lbs_mesh(rest_v, j_pos, parents, q_flex)
    gt_fiber = MuscleFiberSpec(
        name="biceps_brachii_l",
        driver_joint_index=11,
        driver_axis=2,
        origin_local=(0.19, 1.44, 0.015),
        insertion_local=(0.43, 1.44, 0.015),
        preferred_bulge_dir=(0.0, 0.30, 0.95),
        max_radial_bulge_mm=12.0,
        influence_radius_mm=72.0,
    )
    obs_flex, _ = deform_vertices_multi_fiber(
        lbs_flex, [gt_fiber], [1.0], isovolumetric_compensation=True, faces=faces, dtype=np.float64
    )
    ds = ingest_dual_pose_observations(
        PoseMeshObservation("relaxed", 0, rest_v, faces, q_rest),
        PoseMeshObservation("flexed", 1, obs_flex, faces, q_flex),
    )
    res = fit_dataset_muscle_and_tissue(
        ds,
        initial_fibers=[gt_fiber.model_copy(update={"max_radial_bulge_mm": 6.0})],
        config=FiberFitConfig(max_iterations=20, fit_endpoint_offsets=False),
    )
    assert res.physics_stable is True
    assert res.volume_drift_pct <= MAX_VOLUME_DRIFT_PCT
    assert res.contour_iou_gain > 0.0
    assert res.mean_radial_error_mm < 0.8

    with pytest.raises(AssetNotFoundError) as exc_miss:
        load_pose_mesh_file(f"{tmp_path}/does_not_exist.json")
    assert exc_miss.value.exit_code == ExitCode.RESOURCE_MISSING
