"""Video-to-3D human motion fidelity & dual-renderer parity evaluation metrics.

Supports both ground-truth 3D evaluation (W-MPJPE, pelvis-rigid MPJPE, PA-MPJPE,
per-region PA-MPJPE, SO(3) joint rotation geodesic error, scale accuracy, gait
phase correlation, swing-lift preservation) and unannotated/real/generative video
closed-loop metrics (2D keypoint reprojection PCK@0.05, silhouette IoU,
acceleration/jerk jitter, retargeting orientation sanity, and real-time Fulgur
vs offline Caelum cross-renderer parity).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from synapse.metrics._motion_fidelity_core import (
    MotionFidelityReport,
    compute_gait_phase_correlation,
    compute_motion_matrix_rotation_errors,
    compute_mpjpe_and_pa_mpjpe,
    compute_mpjpe_pelvis_rigid,
    compute_per_region_pa_mpjpe,
    compute_reprojection_pck,
    compute_world_trajectory_errors,
)


def compute_swing_lift_preservation(
    raw_3d: np.ndarray,
    solved_3d: np.ndarray,
    foot_contacts: np.ndarray,
    *,
    left_ankle_idx: int = 7,
    right_ankle_idx: int = 8,
) -> float:
    """Measure fraction of swing-phase vertical foot lift preserved after Zero-Slip IK.

    Detects destructive Laplacian over-smoothing that flattens swing trajectories.
    Returns ``1.0`` when swing lift matches raw trajectory or no swing lift exists.
    """
    raw = np.asarray(raw_3d, dtype=np.float64)
    sol = np.asarray(solved_3d, dtype=np.float64)
    contacts = np.asarray(foot_contacts, dtype=np.float64)
    n = min(raw.shape[0], sol.shape[0], contacts.shape[0])
    if n < 3:
        return 1.0

    ratios: list[float] = []
    for foot_i, j_idx in enumerate((left_ankle_idx, right_ankle_idx)):
        if j_idx >= raw.shape[1] or j_idx >= sol.shape[1] or foot_i >= contacts.shape[1]:
            continue
        swing = contacts[:n, foot_i] < 0.5
        if int(np.sum(swing)) < 3:
            continue
        raw_y = raw[:n, j_idx, 1]
        sol_y = sol[:n, j_idx, 1]
        base_raw = float(np.min(raw_y))
        base_sol = float(np.min(sol_y))
        raw_lift = float(np.max(raw_y[swing]) - base_raw)
        sol_lift = float(np.max(sol_y[swing]) - base_sol)
        if raw_lift > 0.05:
            ratios.append(float(np.clip(sol_lift / raw_lift, 0.0, 1.5)))
    return float(np.mean(ratios)) if ratios else 1.0


def check_retarget_orientation_sanity(
    src_joints_3d: np.ndarray,
    retargeted_joints_3d: np.ndarray,
    retargeted_quats_xyzw: np.ndarray | None = None,
    *,
    src_joint_indices: dict[str, int] | None = None,
    tgt_joint_indices: dict[str, int] | None = None,
) -> dict[str, float]:
    """Verify retargeted rig facing direction, non-inverted arms, and quaternion continuity."""
    src = np.asarray(src_joints_3d, dtype=np.float64)
    tgt = np.asarray(retargeted_joints_3d, dtype=np.float64)
    n = min(src.shape[0], tgt.shape[0])

    s_map = src_joint_indices or {
        "left_hip": 1,
        "right_hip": 2,
        "left_shoulder": 16,
        "right_shoulder": 17,
        "left_elbow": 18,
        "right_elbow": 19,
    }
    t_map = tgt_joint_indices or s_map

    facing_cos = 1.0
    if (
        n > 0
        and max(s_map["left_hip"], s_map["right_hip"]) < src.shape[1]
        and max(t_map["left_hip"], t_map["right_hip"]) < tgt.shape[1]
    ):
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        cos_vals: list[float] = []
        for f in range(n):
            sf = np.cross(src[f, s_map["left_hip"]] - src[f, s_map["right_hip"]], up)
            tf = np.cross(tgt[f, t_map["left_hip"]] - tgt[f, t_map["right_hip"]], up)
            sf[1] = 0.0
            tf[1] = 0.0
            ns = float(np.linalg.norm(sf))
            nt = float(np.linalg.norm(tf))
            if ns > 1e-4 and nt > 1e-4:
                cos_vals.append(float(np.clip(np.dot(sf, tf) / (ns * nt), -1.0, 1.0)))
        if cos_vals:
            facing_cos = float(np.mean(cos_vals))

    inv_checks = 0
    inv_hits = 0
    arm_pairs = (("left_shoulder", "left_elbow"), ("right_shoulder", "right_elbow"))
    for sh_k, el_k in arm_pairs:
        if (
            sh_k in s_map
            and el_k in s_map
            and sh_k in t_map
            and el_k in t_map
            and max(s_map[sh_k], s_map[el_k]) < src.shape[1]
            and max(t_map[sh_k], t_map[el_k]) < tgt.shape[1]
        ):
            for f in range(n):
                s_dy = float(src[f, s_map[el_k], 1] - src[f, s_map[sh_k], 1])
                t_dy = float(tgt[f, t_map[el_k], 1] - tgt[f, t_map[sh_k], 1])
                if s_dy < -0.08:
                    inv_checks += 1
                    if t_dy > 0.02:
                        inv_hits += 1
    arm_inversion_rate = float(inv_hits / inv_checks) if inv_checks > 0 else 0.0

    min_dot = 1.0
    if retargeted_quats_xyzw is not None:
        q = np.asarray(retargeted_quats_xyzw, dtype=np.float64)
        if q.ndim == 3 and q.shape[0] >= 2:
            qn = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
            dots = np.sum(qn[1:] * qn[:-1], axis=-1)
            min_dot = float(np.min(dots))

    return {
        "retarget_facing_cos": facing_cos,
        "retarget_arm_inversion_rate": arm_inversion_rate,
        "quat_hemisphere_min_dot": min_dot,
    }


def compute_acceleration_jitter(
    joints_3d: np.ndarray,
    *,
    fps: float = 30.0,
) -> tuple[float, float]:
    """Compute mean joint acceleration ($m/s^2$) and RMS jerk ($m/s^3$)."""
    jp = np.asarray(joints_3d, dtype=np.float64)
    dt = 1.0 / max(float(fps), 1.0)
    if jp.ndim != 3 or jp.shape[0] < 3:
        return 0.0, 0.0
    acc = (jp[2:] - 2.0 * jp[1:-1] + jp[:-2]) / (dt * dt)
    mean_acc = float(np.mean(np.linalg.norm(acc, axis=-1)))
    if jp.shape[0] < 4:
        return mean_acc, 0.0
    jerk = (jp[3:] - 3.0 * jp[2:-1] + 3.0 * jp[1:-2] - jp[:-3]) / (dt * dt * dt)
    rms_jerk = float(np.sqrt(np.mean(np.sum(jerk * jerk, axis=-1))))
    return mean_acc, rms_jerk


def compute_cross_renderer_parity(
    realtime_masks: np.ndarray,
    offline_masks: np.ndarray,
    *,
    realtime_2d: np.ndarray | None = None,
    offline_2d: np.ndarray | None = None,
) -> tuple[float, float | None]:
    """Measure silhouette IoU and optional 2D keypoint pixel diff between Fulgur and Caelum."""
    m1 = np.asarray(realtime_masks) > 0.5
    m2 = np.asarray(offline_masks) > 0.5
    inter = np.sum(np.logical_and(m1, m2), axis=(-2, -1)).astype(np.float64)
    union = np.sum(np.logical_or(m1, m2), axis=(-2, -1)).astype(np.float64)
    iou = float(np.mean(np.where(union > 0.0, inter / np.maximum(union, 1.0), 1.0)))

    kpt_diff: float | None = None
    if realtime_2d is not None and offline_2d is not None:
        kpt_diff = float(
            np.mean(
                np.linalg.norm(
                    np.asarray(realtime_2d, dtype=np.float64)
                    - np.asarray(offline_2d, dtype=np.float64),
                    axis=-1,
                )
            )
        )
    return iou, kpt_diff


def compute_motion_composite_score(report: MotionFidelityReport) -> float:
    """Compute weighted 0-100 MotionBench Composite Score across available pillars.

    Weights (renormalized over available pillars):
      - 35% 3D accuracy (PA-MPJPE, pelvis-rigid MPJPE, geodesic error, scale)
      - 25% Dynamics & gait (foot sliding, gait correlation, swing preservation, jerk)
      - 20% Reprojection / silhouette visual consistency
      - 20% Retargeting & dual-renderer engineering integrity
    """

    def _lower_score(val: float, ideal: float, ceiling: float) -> float:
        if val <= ideal:
            return 100.0
        if val >= ceiling:
            return 0.0
        return 100.0 * (ceiling - val) / max(ceiling - ideal, 1e-8)

    def _higher_score(val: float, floor: float, ideal: float) -> float:
        if val >= ideal:
            return 100.0
        if val <= floor:
            return 0.0
        return 100.0 * (val - floor) / max(ideal - floor, 1e-8)

    pillar_scores: list[tuple[float, float]] = []

    # Pillar 1: 3D geometric, world-trajectory & SO(3) matrix accuracy (35%)
    p1_items: list[float] = []
    if report.pa_mpjpe_mm is not None:
        p1_items.append(_lower_score(report.pa_mpjpe_mm, 30.0, 120.0))
    if report.mpjpe_pelvis_rigid_mm is not None:
        p1_items.append(_lower_score(report.mpjpe_pelvis_rigid_mm, 40.0, 150.0))
    if report.wa_mpjpe_mm is not None:
        p1_items.append(_lower_score(report.wa_mpjpe_mm, 45.0, 220.0))
    if report.local_joint_geodesic_err_deg is not None:
        p1_items.append(_lower_score(report.local_joint_geodesic_err_deg, 6.0, 35.0))
    elif report.joint_geodesic_err_deg is not None:
        p1_items.append(_lower_score(report.joint_geodesic_err_deg, 8.0, 45.0))
    if report.root_rot_err_deg is not None:
        p1_items.append(_lower_score(report.root_rot_err_deg, 6.0, 35.0))
    if report.scale_abs_err is not None:
        p1_items.append(_lower_score(report.scale_abs_err, 0.02, 0.25))
    if p1_items:
        pillar_scores.append((0.35, float(np.mean(p1_items))))

    # Pillar 2: Dynamics & gait (25%)
    p2_items: list[float] = [
        _lower_score(report.foot_sliding_cm, 0.15, 2.0),
        _lower_score(report.rms_jerk_mps3, 120.0, 800.0),
    ]
    if report.gait_ankle_z_corr is not None:
        p2_items.append(_higher_score(report.gait_ankle_z_corr, 0.60, 0.99))
    if report.gait_knee_angle_corr is not None:
        p2_items.append(_higher_score(report.gait_knee_angle_corr, 0.50, 0.97))
    if report.swing_lift_preservation is not None:
        p2_items.append(_higher_score(min(report.swing_lift_preservation, 1.0), 0.50, 0.95))
    pillar_scores.append((0.25, float(np.mean(p2_items))))

    # Pillar 3: Visual reprojection & silhouette (20%)
    p3_items: list[float] = []
    if report.reprojection_pck_05 is not None:
        p3_items.append(_higher_score(report.reprojection_pck_05, 0.60, 0.96))
    if report.silhouette_iou_mean is not None:
        p3_items.append(_higher_score(report.silhouette_iou_mean, 0.55, 0.92))
    if p3_items:
        pillar_scores.append((0.20, float(np.mean(p3_items))))

    # Pillar 4: Retargeting & dual-renderer parity (20%)
    p4_items: list[float] = [
        _lower_score(report.max_bone_length_drift_mm, 0.01, 2.0),
    ]
    if report.retarget_facing_cos is not None:
        p4_items.append(_higher_score(report.retarget_facing_cos, 0.50, 0.99))
    if report.retarget_arm_inversion_rate is not None:
        p4_items.append(_lower_score(report.retarget_arm_inversion_rate, 0.0, 0.10))
    if report.cross_renderer_iou is not None:
        p4_items.append(_higher_score(report.cross_renderer_iou, 0.80, 0.98))
    pillar_scores.append((0.20, float(np.mean(p4_items))))

    w_sum = sum(w for w, _ in pillar_scores)
    if w_sum <= 1e-9:
        return 0.0
    score = sum(w * s for w, s in pillar_scores) / w_sum
    return float(max(0.0, min(100.0, score)))


def evaluate_motion_fidelity(
    pred_joints_3d: np.ndarray,
    *,
    fps: float = 30.0,
    foot_sliding_cm: float = 0.0,
    gt_joints_3d: np.ndarray | None = None,
    pred_quats_xyzw: np.ndarray | None = None,
    gt_quats_xyzw: np.ndarray | None = None,
    pred_rot_matrices: np.ndarray | None = None,
    gt_rot_matrices: np.ndarray | None = None,
    parent_indices: Sequence[int] | None = None,
    world_chunk_size: int = 100,
    raw_joints_3d: np.ndarray | None = None,
    foot_contacts: np.ndarray | None = None,
    retargeted_joints_3d: np.ndarray | None = None,
    retargeted_quats_xyzw: np.ndarray | None = None,
    max_bone_length_drift_mm: float = 0.0,
    pred_2d: np.ndarray | None = None,
    ref_2d: np.ndarray | None = None,
    pred_masks: np.ndarray | None = None,
    ref_masks: np.ndarray | None = None,
    realtime_masks: np.ndarray | None = None,
    offline_masks: np.ndarray | None = None,
    max_foot_slide_cm: float = 0.5,
    max_pa_mpjpe_mm: float | None = None,
    max_mpjpe_pelvis_rigid_mm: float | None = None,
    max_bone_drift_mm: float = 0.1,
    min_reproj_pck: float = 0.85,
    min_cross_renderer_iou: float = 0.95,
    min_retarget_facing_cos: float = 0.95,
) -> MotionFidelityReport:
    """Evaluate all available motion extraction, retargeting & dual-renderer parity gates."""
    jp = np.asarray(pred_joints_3d, dtype=np.float64)
    t_count = int(jp.shape[0]) if jp.ndim == 3 else 0
    mean_acc, rms_jerk = compute_acceleration_jitter(jp, fps=fps)

    w_mpjpe = wa_mpjpe = w_mpjpe_first = rte_pct = mpjpe = pa_mpjpe = None
    mpjpe_rigid = per_frame_scale = scale_err = None
    pa_lower = pa_upper = pa_torso = None
    gait_ankle_corr = gait_knee_corr = None
    if gt_joints_3d is not None:
        gt = np.asarray(gt_joints_3d, dtype=np.float64)
        w_mpjpe, mpjpe, pa_mpjpe = compute_mpjpe_and_pa_mpjpe(jp, gt)
        world_errs = compute_world_trajectory_errors(jp, gt, chunk_size=world_chunk_size)
        wa_mpjpe = world_errs["wa_mpjpe_mm"]
        w_mpjpe_first = world_errs["w_mpjpe_first_mm"]
        rte_pct = world_errs["rte_pct"]
        mpjpe_rigid, _, per_frame_scale = compute_mpjpe_pelvis_rigid(jp, gt)
        scale_err = abs(per_frame_scale - 1.0)
        regions = compute_per_region_pa_mpjpe(jp, gt)
        pa_lower = regions["lower_body"]
        pa_upper = regions["upper_body"]
        pa_torso = regions["torso"]
        if jp.shape[1] >= 9 and gt.shape[1] >= 9 and t_count >= 3:
            gait = compute_gait_phase_correlation(jp, gt)
            gait_ankle_corr = gait["ankle_z_corr_mean"]
            gait_knee_corr = gait["knee_angle_corr_mean"]

    geodesic_deg: float | None = None
    local_geodesic_deg: float | None = None
    root_rot_deg: float | None = None
    global_bone_deg: float | None = None
    ang_vel_deg_s: float | None = None
    pred_rot_src = pred_rot_matrices if pred_rot_matrices is not None else pred_quats_xyzw
    gt_rot_src = gt_rot_matrices if gt_rot_matrices is not None else gt_quats_xyzw
    if pred_rot_src is not None and gt_rot_src is not None:
        rot_metrics = compute_motion_matrix_rotation_errors(
            pred_rot_src,
            gt_rot_src,
            parent_indices=parent_indices,
            fps=fps,
        )
        geodesic_deg = rot_metrics["joint_geodesic_err_deg"]
        local_geodesic_deg = rot_metrics["local_joint_geodesic_err_deg"]
        root_rot_deg = rot_metrics["root_rot_err_deg"]
        global_bone_deg = rot_metrics["global_bone_geodesic_err_deg"]
        ang_vel_deg_s = rot_metrics["angular_vel_err_deg_s"]

    swing_pres: float | None = None
    if raw_joints_3d is not None and foot_contacts is not None:
        swing_pres = compute_swing_lift_preservation(raw_joints_3d, jp, foot_contacts)

    rt_facing_cos: float | None = None
    rt_arm_inv: float | None = None
    q_min_dot: float | None = None
    if retargeted_joints_3d is not None:
        sanity = check_retarget_orientation_sanity(jp, retargeted_joints_3d, retargeted_quats_xyzw)
        rt_facing_cos = sanity["retarget_facing_cos"]
        rt_arm_inv = sanity["retarget_arm_inversion_rate"]
        q_min_dot = sanity["quat_hemisphere_min_dot"]
    elif retargeted_quats_xyzw is not None:
        q = np.asarray(retargeted_quats_xyzw, dtype=np.float64)
        if q.ndim == 3 and q.shape[0] >= 2:
            qn = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
            q_min_dot = float(np.min(np.sum(qn[1:] * qn[:-1], axis=-1)))

    pck = rmse_px = None
    if pred_2d is not None and ref_2d is not None:
        pck, rmse_px = compute_reprojection_pck(pred_2d, ref_2d)

    sil_iou: float | None = None
    if pred_masks is not None and ref_masks is not None:
        sil_iou, _ = compute_cross_renderer_parity(pred_masks, ref_masks)

    cr_iou: float | None = None
    cr_kpt: float | None = None
    if realtime_masks is not None and offline_masks is not None:
        cr_iou, cr_kpt = compute_cross_renderer_parity(realtime_masks, offline_masks)

    violations: list[str] = []
    if not math.isfinite(float(foot_sliding_cm)) or float(foot_sliding_cm) > max_foot_slide_cm:
        violations.append(f"foot_sliding_cm={foot_sliding_cm:.3f} > {max_foot_slide_cm:.3f}")
    if float(max_bone_length_drift_mm) > max_bone_drift_mm:
        violations.append(
            f"max_bone_length_drift_mm={max_bone_length_drift_mm:.4f} > {max_bone_drift_mm:.4f}"
        )
    if max_pa_mpjpe_mm is not None and pa_mpjpe is not None and pa_mpjpe > max_pa_mpjpe_mm:
        violations.append(f"pa_mpjpe_mm={pa_mpjpe:.2f} > {max_pa_mpjpe_mm:.2f}")
    if (
        max_mpjpe_pelvis_rigid_mm is not None
        and mpjpe_rigid is not None
        and mpjpe_rigid > max_mpjpe_pelvis_rigid_mm
    ):
        violations.append(
            f"mpjpe_pelvis_rigid_mm={mpjpe_rigid:.2f} > {max_mpjpe_pelvis_rigid_mm:.2f}"
        )
    if pck is not None and pck < min_reproj_pck:
        violations.append(f"reprojection_pck_05={pck:.3f} < {min_reproj_pck:.3f}")
    if cr_iou is not None and cr_iou < min_cross_renderer_iou:
        violations.append(f"cross_renderer_iou={cr_iou:.3f} < {min_cross_renderer_iou:.3f}")
    if rt_facing_cos is not None and rt_facing_cos < min_retarget_facing_cos:
        violations.append(
            f"retarget_facing_cos={rt_facing_cos:.4f} < {min_retarget_facing_cos:.4f}"
        )
    if rt_arm_inv is not None and rt_arm_inv > 0.0:
        violations.append(f"retarget_arm_inversion_rate={rt_arm_inv:.4f} > 0.0")
    if q_min_dot is not None and q_min_dot < -1e-4:
        violations.append(f"quat_hemisphere_min_dot={q_min_dot:.4f} < -0.0001")

    base_report = MotionFidelityReport(
        frame_count=t_count,
        reprojection_pck_05=pck,
        reprojection_rmse_px=rmse_px,
        silhouette_iou_mean=sil_iou,
        w_mpjpe_mm=w_mpjpe,
        wa_mpjpe_mm=wa_mpjpe,
        w_mpjpe_first_mm=w_mpjpe_first,
        rte_pct=rte_pct,
        mpjpe_mm=mpjpe,
        mpjpe_pelvis_rigid_mm=mpjpe_rigid,
        pa_mpjpe_mm=pa_mpjpe,
        pa_mpjpe_lower_body_mm=pa_lower,
        pa_mpjpe_upper_body_mm=pa_upper,
        pa_mpjpe_torso_mm=pa_torso,
        joint_geodesic_err_deg=geodesic_deg,
        local_joint_geodesic_err_deg=local_geodesic_deg,
        root_rot_err_deg=root_rot_deg,
        global_bone_geodesic_err_deg=global_bone_deg,
        angular_vel_err_deg_s=ang_vel_deg_s,
        per_frame_scale_mean=per_frame_scale,
        scale_abs_err=scale_err,
        gait_ankle_z_corr=gait_ankle_corr,
        gait_knee_angle_corr=gait_knee_corr,
        swing_lift_preservation=swing_pres,
        mean_accel_mps2=mean_acc,
        rms_jerk_mps3=rms_jerk,
        foot_sliding_cm=float(foot_sliding_cm),
        max_bone_length_drift_mm=float(max_bone_length_drift_mm),
        retarget_facing_cos=rt_facing_cos,
        retarget_arm_inversion_rate=rt_arm_inv,
        quat_hemisphere_min_dot=q_min_dot,
        cross_renderer_iou=cr_iou,
        cross_renderer_kpt_diff_px=cr_kpt,
        gates_passed=len(violations) == 0,
        gate_violations=violations,
    )
    score = compute_motion_composite_score(base_report)
    return MotionFidelityReport(
        frame_count=base_report.frame_count,
        reprojection_pck_05=base_report.reprojection_pck_05,
        reprojection_rmse_px=base_report.reprojection_rmse_px,
        silhouette_iou_mean=base_report.silhouette_iou_mean,
        w_mpjpe_mm=base_report.w_mpjpe_mm,
        wa_mpjpe_mm=base_report.wa_mpjpe_mm,
        w_mpjpe_first_mm=base_report.w_mpjpe_first_mm,
        rte_pct=base_report.rte_pct,
        mpjpe_mm=base_report.mpjpe_mm,
        mpjpe_pelvis_rigid_mm=base_report.mpjpe_pelvis_rigid_mm,
        pa_mpjpe_mm=base_report.pa_mpjpe_mm,
        pa_mpjpe_lower_body_mm=base_report.pa_mpjpe_lower_body_mm,
        pa_mpjpe_upper_body_mm=base_report.pa_mpjpe_upper_body_mm,
        pa_mpjpe_torso_mm=base_report.pa_mpjpe_torso_mm,
        joint_geodesic_err_deg=base_report.joint_geodesic_err_deg,
        local_joint_geodesic_err_deg=base_report.local_joint_geodesic_err_deg,
        root_rot_err_deg=base_report.root_rot_err_deg,
        global_bone_geodesic_err_deg=base_report.global_bone_geodesic_err_deg,
        angular_vel_err_deg_s=base_report.angular_vel_err_deg_s,
        per_frame_scale_mean=base_report.per_frame_scale_mean,
        scale_abs_err=base_report.scale_abs_err,
        gait_ankle_z_corr=base_report.gait_ankle_z_corr,
        gait_knee_angle_corr=base_report.gait_knee_angle_corr,
        swing_lift_preservation=base_report.swing_lift_preservation,
        mean_accel_mps2=base_report.mean_accel_mps2,
        rms_jerk_mps3=base_report.rms_jerk_mps3,
        foot_sliding_cm=base_report.foot_sliding_cm,
        max_bone_length_drift_mm=base_report.max_bone_length_drift_mm,
        retarget_facing_cos=base_report.retarget_facing_cos,
        retarget_arm_inversion_rate=base_report.retarget_arm_inversion_rate,
        quat_hemisphere_min_dot=base_report.quat_hemisphere_min_dot,
        cross_renderer_iou=base_report.cross_renderer_iou,
        cross_renderer_kpt_diff_px=base_report.cross_renderer_kpt_diff_px,
        composite_score=score,
        gates_passed=base_report.gates_passed,
        gate_violations=base_report.gate_violations,
    )


def _hungarian_min_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy exact Hungarian minimum-cost assignment for small multi-person cost matrices."""
    cost = np.asarray(cost_matrix, dtype=np.float64)
    m, n = cost.shape
    if m == 0 or n == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)
    transposed = False
    if m > n:
        cost = cost.T
        m, n = cost.shape
        transposed = True

    u = np.zeros(m + 1, dtype=np.float64)
    v = np.zeros(n + 1, dtype=np.float64)
    p = np.zeros(n + 1, dtype=np.int64)
    way = np.zeros(n + 1, dtype=np.int64)
    for i in range(1, m + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf, dtype=np.float64)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = float("inf")
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = float(cost[i0 - 1, j - 1]) - float(u[i0]) - float(v[j])
                    if cur < float(minv[j]):
                        minv[j] = cur
                        way[j] = j0
                    if float(minv[j]) < delta:
                        delta = float(minv[j])
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[int(p[j])] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if int(p[j0]) == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col = np.full(m, -1, dtype=np.int64)
    for j in range(1, n + 1):
        if int(p[j]) > 0:
            row_to_col[int(p[j]) - 1] = j - 1
    rows = np.arange(m, dtype=np.int64)
    if transposed:
        order = np.argsort(row_to_col)
        return row_to_col[order], rows[order]
    return rows, row_to_col


@dataclass(frozen=True)
class MultiPersonTrackMetrics:
    """Per-matched-person fidelity breakdown inside a multi-person scene."""

    pred_index: int
    gt_index: int
    pa_mpjpe_mm: float
    mpjpe_pelvis_rigid_mm: float
    mpjpe_mm: float
    mean_accel_mps2: float
    foot_sliding_cm: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pred_index": int(self.pred_index),
            "gt_index": int(self.gt_index),
            "pa_mpjpe_mm": round(self.pa_mpjpe_mm, 2),
            "mpjpe_pelvis_rigid_mm": round(self.mpjpe_pelvis_rigid_mm, 2),
            "mpjpe_mm": round(self.mpjpe_mm, 2),
            "mean_accel_mps2": round(self.mean_accel_mps2, 4),
            "foot_sliding_cm": round(self.foot_sliding_cm, 4),
        }


@dataclass(frozen=True)
class MultiPersonFidelityReport:
    """Consolidated multi-person (2P / 3P+) motion capture accuracy & identity report."""

    frame_count: int
    gt_count: int
    detected_count: int
    matched_count: int
    track_completeness: float
    id_switch_count: int
    mean_pa_mpjpe_mm: float | None = None
    mean_mpjpe_pelvis_rigid_mm: float | None = None
    mean_accel_mps2: float = 0.0
    mean_foot_sliding_cm: float = 0.0
    rel_pair_dist_err_mm: float | None = None
    inter_person_penetration_rate: float = 0.0
    per_person: list[MultiPersonTrackMetrics] = field(default_factory=list)
    gates_passed: bool = True
    gate_violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        def _r(val: float | None, nd: int) -> float | None:
            return round(float(val), nd) if val is not None else None

        return {
            "frame_count": int(self.frame_count),
            "gt_count": int(self.gt_count),
            "detected_count": int(self.detected_count),
            "matched_count": int(self.matched_count),
            "track_completeness": round(self.track_completeness, 4),
            "id_switch_count": int(self.id_switch_count),
            "mean_pa_mpjpe_mm": _r(self.mean_pa_mpjpe_mm, 2),
            "mean_mpjpe_pelvis_rigid_mm": _r(self.mean_mpjpe_pelvis_rigid_mm, 2),
            "mean_accel_mps2": round(self.mean_accel_mps2, 4),
            "mean_foot_sliding_cm": round(self.mean_foot_sliding_cm, 4),
            "rel_pair_dist_err_mm": _r(self.rel_pair_dist_err_mm, 2),
            "inter_person_penetration_rate": round(self.inter_person_penetration_rate, 4),
            "per_person": [p.to_dict() for p in self.per_person],
            "gates_passed": bool(self.gates_passed),
            "gate_violations": list(self.gate_violations),
        }
