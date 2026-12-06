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
from itertools import permutations
from typing import Any

import numpy as np

# Canonical SMPL-22 joint index buckets for per-region error attribution.
SMPL22_REGION_INDICES: dict[str, tuple[int, ...]] = {
    "lower_body": (1, 2, 4, 5, 7, 8, 10, 11),
    "upper_body": (13, 14, 16, 17, 18, 19, 20, 21),
    "torso": (0, 3, 6, 9, 12, 15),
}


@dataclass(frozen=True)
class MotionFidelityReport:
    """Consolidated motion accuracy, dynamics, retargeting, and cross-renderer metrics."""

    frame_count: int
    reprojection_pck_05: float | None = None
    reprojection_rmse_px: float | None = None
    silhouette_iou_mean: float | None = None
    w_mpjpe_mm: float | None = None
    mpjpe_mm: float | None = None
    mpjpe_pelvis_rigid_mm: float | None = None
    pa_mpjpe_mm: float | None = None
    pa_mpjpe_lower_body_mm: float | None = None
    pa_mpjpe_upper_body_mm: float | None = None
    pa_mpjpe_torso_mm: float | None = None
    joint_geodesic_err_deg: float | None = None
    per_frame_scale_mean: float | None = None
    scale_abs_err: float | None = None
    gait_ankle_z_corr: float | None = None
    gait_knee_angle_corr: float | None = None
    swing_lift_preservation: float | None = None
    mean_accel_mps2: float = 0.0
    rms_jerk_mps3: float = 0.0
    foot_sliding_cm: float = 0.0
    max_bone_length_drift_mm: float = 0.0
    retarget_facing_cos: float | None = None
    retarget_arm_inversion_rate: float | None = None
    quat_hemisphere_min_dot: float | None = None
    cross_renderer_iou: float | None = None
    cross_renderer_kpt_diff_px: float | None = None
    composite_score: float | None = None
    gates_passed: bool = True
    gate_violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into JSON-compatible dictionary."""

        def _r(val: float | None, ndigits: int) -> float | None:
            return round(float(val), ndigits) if val is not None else None

        return {
            "frame_count": self.frame_count,
            "reprojection_pck_05": _r(self.reprojection_pck_05, 4),
            "reprojection_rmse_px": _r(self.reprojection_rmse_px, 3),
            "silhouette_iou_mean": _r(self.silhouette_iou_mean, 4),
            "w_mpjpe_mm": _r(self.w_mpjpe_mm, 2),
            "mpjpe_mm": _r(self.mpjpe_mm, 2),
            "mpjpe_pelvis_rigid_mm": _r(self.mpjpe_pelvis_rigid_mm, 2),
            "pa_mpjpe_mm": _r(self.pa_mpjpe_mm, 2),
            "pa_mpjpe_lower_body_mm": _r(self.pa_mpjpe_lower_body_mm, 2),
            "pa_mpjpe_upper_body_mm": _r(self.pa_mpjpe_upper_body_mm, 2),
            "pa_mpjpe_torso_mm": _r(self.pa_mpjpe_torso_mm, 2),
            "joint_geodesic_err_deg": _r(self.joint_geodesic_err_deg, 3),
            "per_frame_scale_mean": _r(self.per_frame_scale_mean, 4),
            "scale_abs_err": _r(self.scale_abs_err, 4),
            "gait_ankle_z_corr": _r(self.gait_ankle_z_corr, 4),
            "gait_knee_angle_corr": _r(self.gait_knee_angle_corr, 4),
            "swing_lift_preservation": _r(self.swing_lift_preservation, 4),
            "mean_accel_mps2": round(self.mean_accel_mps2, 4),
            "rms_jerk_mps3": round(self.rms_jerk_mps3, 4),
            "foot_sliding_cm": round(self.foot_sliding_cm, 4),
            "max_bone_length_drift_mm": round(self.max_bone_length_drift_mm, 4),
            "retarget_facing_cos": _r(self.retarget_facing_cos, 4),
            "retarget_arm_inversion_rate": _r(self.retarget_arm_inversion_rate, 4),
            "quat_hemisphere_min_dot": _r(self.quat_hemisphere_min_dot, 4),
            "cross_renderer_iou": _r(self.cross_renderer_iou, 4),
            "cross_renderer_kpt_diff_px": _r(self.cross_renderer_kpt_diff_px, 3),
            "composite_score": _r(self.composite_score, 2),
            "gates_passed": self.gates_passed,
            "gate_violations": list(self.gate_violations),
        }


def _kabsch_rotation(src_pts: np.ndarray, tgt_pts: np.ndarray) -> np.ndarray:
    """Compute optimal proper 3D rotation matrix ``R`` minimizing ``||src @ R.T - tgt||_F``."""
    cov = src_pts.T @ tgt_pts
    u, _, vt = np.linalg.svd(cov)
    rot = vt.T @ u.T
    if float(np.linalg.det(rot)) < 0.0:
        vt[-1, :] *= -1.0
        rot = vt.T @ u.T
    return np.asarray(rot, dtype=np.float64)


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Pearson correlation coefficient safely for constant/short signals."""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    n = min(x.size, y.size)
    if n < 2:
        return 0.0
    x = x[:n] - float(np.mean(x[:n]))
    y = y[:n] - float(np.mean(y[:n]))
    nx = float(np.linalg.norm(x))
    ny = float(np.linalg.norm(y))
    if nx < 1e-8 or ny < 1e-8:
        return 1.0 if (nx < 1e-8 and ny < 1e-8) else 0.0
    return float(np.clip(np.dot(x, y) / (nx * ny), -1.0, 1.0))


def project_joints_to_2d(
    joints_3d: np.ndarray,
    intrinsics: dict[str, float],
    w2c_transforms: np.ndarray,
    *,
    y_up_opengl_camera: bool = True,
) -> np.ndarray:
    """Project world-space ``(T, J, 3)`` joints to ``(T, J, 2)`` pixel coordinates."""
    pts = np.asarray(joints_3d, dtype=np.float64)
    mats = np.asarray(w2c_transforms, dtype=np.float64)
    t_count, j_count, _ = pts.shape
    fx = float(intrinsics.get("fx", 1000.0))
    fy = float(intrinsics.get("fy", fx))
    cx = float(intrinsics.get("cx", 960.0))
    cy = float(intrinsics.get("cy", 540.0))

    out = np.zeros((t_count, j_count, 2), dtype=np.float32)
    for t in range(t_count):
        m = mats[min(t, mats.shape[0] - 1)]
        rot = m[:3, :3]
        trans = m[:3, 3]
        p_cam = pts[t] @ rot.T + trans[None, :]
        if y_up_opengl_camera:
            # OpenGL / OpenUSD camera looks along -Z with +Y up
            depth = np.maximum(-p_cam[:, 2], 1e-4)
            u = fx * (p_cam[:, 0] / depth) + cx
            v = cy - fy * (p_cam[:, 1] / depth)
        else:
            # OpenCV camera looks along +Z with +Y down
            depth = np.maximum(p_cam[:, 2], 1e-4)
            u = fx * (p_cam[:, 0] / depth) + cx
            v = fy * (p_cam[:, 1] / depth) + cy
        out[t, :, 0] = u.astype(np.float32)
        out[t, :, 1] = v.astype(np.float32)
    return out


def compute_reprojection_pck(
    pred_2d: np.ndarray,
    ref_2d: np.ndarray,
    *,
    threshold_ratio: float = 0.05,
    scale_px: float | None = None,
    confidence: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute PCK@threshold_ratio and pixel RMSE between ``(T, J, 2)`` 2D keypoints."""
    p = np.asarray(pred_2d, dtype=np.float64)
    r = np.asarray(ref_2d, dtype=np.float64)
    dists = np.linalg.norm(p - r, axis=-1)  # (T, J)
    if scale_px is None or scale_px <= 0.0:
        span_x = np.ptp(r[..., 0], axis=-1)
        span_y = np.ptp(r[..., 1], axis=-1)
        bbox_diag = np.maximum(np.hypot(span_x, span_y), 16.0)
        thr = (bbox_diag * float(threshold_ratio))[:, None]
    else:
        thr = np.full_like(dists, float(scale_px) * float(threshold_ratio))

    if confidence is not None:
        mask = np.asarray(confidence, dtype=np.float64) >= 0.3
        if not np.any(mask):
            return 0.0, float("inf")
        pck = float(np.mean(dists[mask] <= thr[mask]))
        rmse = float(np.sqrt(np.mean(dists[mask] ** 2)))
        return pck, rmse

    pck = float(np.mean(dists <= thr))
    rmse = float(np.sqrt(np.mean(dists**2)))
    return pck, rmse


def compute_mpjpe_and_pa_mpjpe(
    pred_3d: np.ndarray,
    gt_3d: np.ndarray,
    *,
    root_index: int = 0,
) -> tuple[float, float, float]:
    """Compute ``(W-MPJPE_mm, MPJPE_mm, PA-MPJPE_mm)`` for ``(T, J, 3)`` joint trajectories."""
    p = np.asarray(pred_3d, dtype=np.float64)
    g = np.asarray(gt_3d, dtype=np.float64)
    w_mpjpe = float(np.mean(np.linalg.norm(p - g, axis=-1)) * 1000.0)

    p_rel = p - p[:, root_index : root_index + 1, :]
    g_rel = g - g[:, root_index : root_index + 1, :]
    mpjpe = float(np.mean(np.linalg.norm(p_rel - g_rel, axis=-1)) * 1000.0)

    pa_errs: list[float] = []
    for t in range(p.shape[0]):
        x = p[t] - np.mean(p[t], axis=0, keepdims=True)
        y = g[t] - np.mean(g[t], axis=0, keepdims=True)
        rot = _kabsch_rotation(x, y)
        denom = float(np.sum(x * x))
        scale = float(np.sum((x @ rot.T) * y) / denom) if denom > 1e-12 else 1.0
        x_aligned = scale * (x @ rot.T)
        pa_errs.append(float(np.mean(np.linalg.norm(x_aligned - y, axis=-1)) * 1000.0))
    pa_mpjpe = float(np.mean(pa_errs)) if pa_errs else 0.0
    return w_mpjpe, mpjpe, pa_mpjpe


def compute_mpjpe_pelvis_rigid(
    pred_3d: np.ndarray,
    gt_3d: np.ndarray,
    *,
    root_index: int = 0,
) -> tuple[float, float, float]:
    """Compute pelvis-centered sequence-rigid MPJPE (mm) without scale rescaling.

    Aligns pelvis-centered ``pred`` onto ``gt`` with a single sequence-wide rigid
    rotation ``R`` (no scale cheating) so camera-vs-world yaw conventions do not
    penalize pose fidelity while preserving true metric bone-scale errors.

    Returns:
        ``(mpjpe_pelvis_rigid_mm, pose_scale_factor, per_frame_scale_mean)``.
    """
    p = np.asarray(pred_3d, dtype=np.float64)
    g = np.asarray(gt_3d, dtype=np.float64)
    n = min(p.shape[0], g.shape[0])
    if n < 1:
        return 0.0, 1.0, 1.0
    p = p[:n]
    g = g[:n]

    p_rel = p - p[:, root_index : root_index + 1, :]
    g_rel = g - g[:, root_index : root_index + 1, :]
    xp = p_rel.reshape(-1, 3)
    yp = g_rel.reshape(-1, 3)
    rot_seq = _kabsch_rotation(xp, yp)
    p_rigid = p_rel @ rot_seq.T
    mpjpe_rigid_mm = float(np.mean(np.linalg.norm(p_rigid - g_rel, axis=-1)) * 1000.0)

    denom_seq = float(np.sum(xp * xp))
    pose_scale = float(np.sum((xp @ rot_seq.T) * yp) / denom_seq) if denom_seq > 1e-12 else 1.0

    scales: list[float] = []
    for t in range(n):
        xt = p[t] - np.mean(p[t], axis=0, keepdims=True)
        yt = g[t] - np.mean(g[t], axis=0, keepdims=True)
        rt = _kabsch_rotation(xt, yt)
        dt = float(np.sum(xt * xt))
        scales.append(float(np.sum((xt @ rt.T) * yt) / dt) if dt > 1e-12 else 1.0)
    per_frame_scale_mean = float(np.mean(scales)) if scales else 1.0
    return mpjpe_rigid_mm, pose_scale, per_frame_scale_mean


def compute_per_region_pa_mpjpe(
    pred_3d: np.ndarray,
    gt_3d: np.ndarray,
    *,
    region_indices: dict[str, tuple[int, ...]] | None = None,
) -> dict[str, float]:
    """Compute Procrustes-aligned MPJPE (mm) bucketed by anatomical region."""
    p = np.asarray(pred_3d, dtype=np.float64)
    g = np.asarray(gt_3d, dtype=np.float64)
    n = min(p.shape[0], g.shape[0])
    if n < 1:
        return {"all": 0.0, "lower_body": 0.0, "upper_body": 0.0, "torso": 0.0}
    p = p[:n]
    g = g[:n]
    j_count = min(p.shape[1], g.shape[1])

    per_joint_err = np.zeros((n, j_count), dtype=np.float64)
    for t in range(n):
        xt = p[t, :j_count] - np.mean(p[t, :j_count], axis=0, keepdims=True)
        yt = g[t, :j_count] - np.mean(g[t, :j_count], axis=0, keepdims=True)
        rt = _kabsch_rotation(xt, yt)
        dt = float(np.sum(xt * xt))
        sc = float(np.sum((xt @ rt.T) * yt) / dt) if dt > 1e-12 else 1.0
        x_al = sc * (xt @ rt.T)
        per_joint_err[t] = np.linalg.norm(x_al - yt, axis=-1) * 1000.0

    regions = region_indices or SMPL22_REGION_INDICES
    out: dict[str, float] = {"all": float(np.mean(per_joint_err))}
    for name, idxs in regions.items():
        valid = [idx for idx in idxs if 0 <= idx < j_count]
        out[name] = float(np.mean(per_joint_err[:, valid])) if valid else out["all"]
    return out


def compute_joint_geodesic_error_deg(
    pred_quats_xyzw: np.ndarray,
    gt_quats_xyzw: np.ndarray,
) -> float:
    """Compute mean SO(3) geodesic rotation angle error (degrees) over ``(T, J, 4)``."""
    qp = np.asarray(pred_quats_xyzw, dtype=np.float64)
    qg = np.asarray(gt_quats_xyzw, dtype=np.float64)
    n = min(qp.shape[0], qg.shape[0])
    j = min(qp.shape[1], qg.shape[1])
    if n < 1 or j < 1:
        return 0.0
    qp = qp[:n, :j, :4]
    qg = qg[:n, :j, :4]
    qp = qp / np.maximum(np.linalg.norm(qp, axis=-1, keepdims=True), 1e-12)
    qg = qg / np.maximum(np.linalg.norm(qg, axis=-1, keepdims=True), 1e-12)
    abs_dot = np.clip(np.abs(np.sum(qp * qg, axis=-1)), 0.0, 1.0)
    angles_rad = 2.0 * np.arccos(abs_dot)
    return float(np.mean(np.degrees(angles_rad)))


def compute_gait_phase_correlation(
    pred_3d: np.ndarray,
    gt_3d: np.ndarray,
    *,
    root_index: int = 0,
    left_leg_indices: tuple[int, int, int] = (1, 4, 7),
    right_leg_indices: tuple[int, int, int] = (2, 5, 8),
) -> dict[str, float]:
    """Compute bilateral gait stride-Z and knee-flexion Pearson correlations against GT."""
    p = np.asarray(pred_3d, dtype=np.float64)
    g = np.asarray(gt_3d, dtype=np.float64)
    n = min(p.shape[0], g.shape[0])
    j_count = min(p.shape[1], g.shape[1])
    max_req = max(*left_leg_indices, *right_leg_indices, root_index)
    if n < 3 or j_count <= max_req:
        return {
            "left_ankle_z_corr": 0.0,
            "right_ankle_z_corr": 0.0,
            "ankle_z_corr_mean": 0.0,
            "left_knee_angle_corr": 0.0,
            "right_knee_angle_corr": 0.0,
            "knee_angle_corr_mean": 0.0,
        }
    p = p[:n]
    g = g[:n]

    p_rel = p - p[:, root_index : root_index + 1, :]
    g_rel = g - g[:, root_index : root_index + 1, :]
    rot_seq = _kabsch_rotation(p_rel.reshape(-1, 3), g_rel.reshape(-1, 3))
    p_aligned = p_rel @ rot_seq.T

    lh, lk, la = left_leg_indices
    rh, rk, ra = right_leg_indices

    def _knee_angle(arr: np.ndarray, i_h: int, i_k: int, i_a: int) -> np.ndarray:
        v1 = arr[:, i_h] - arr[:, i_k]
        v2 = arr[:, i_a] - arr[:, i_k]
        denom = np.maximum(np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1), 1e-8)
        cos_v = np.clip(np.sum(v1 * v2, axis=-1) / denom, -1.0, 1.0)
        return np.asarray(np.degrees(np.arccos(cos_v)), dtype=np.float64)

    # Project ankle horizontal stride onto dominant GT ankle swing axis in XZ so metric is yaw-invariant
    def _ankle_axis_corr(idx: int) -> float:
        g_xz = g_rel[:, idx, [0, 2]]
        p_xz = p_aligned[:, idx, [0, 2]]
        g_c = g_xz - np.mean(g_xz, axis=0, keepdims=True)
        if float(np.linalg.norm(g_c)) < 1e-6:
            return _safe_pearson(p_aligned[:, idx, 2], g_rel[:, idx, 2])
        _, _, vt = np.linalg.svd(g_c, full_matrices=False)
        axis = vt[0]
        return _safe_pearson(p_xz @ axis, g_xz @ axis)

    la_corr = _ankle_axis_corr(la)
    ra_corr = _ankle_axis_corr(ra)
    lk_corr = _safe_pearson(_knee_angle(p, lh, lk, la), _knee_angle(g, lh, lk, la))
    rk_corr = _safe_pearson(_knee_angle(p, rh, rk, ra), _knee_angle(g, rh, rk, ra))
    return {
        "left_ankle_z_corr": la_corr,
        "right_ankle_z_corr": ra_corr,
        "ankle_z_corr_mean": 0.5 * (la_corr + ra_corr),
        "left_knee_angle_corr": lk_corr,
        "right_knee_angle_corr": rk_corr,
        "knee_angle_corr_mean": 0.5 * (lk_corr + rk_corr),
    }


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
        if raw_lift > 0.02:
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

    # Pillar 1: 3D geometric accuracy (35%)
    p1_items: list[float] = []
    if report.pa_mpjpe_mm is not None:
        p1_items.append(_lower_score(report.pa_mpjpe_mm, 30.0, 120.0))
    if report.mpjpe_pelvis_rigid_mm is not None:
        p1_items.append(_lower_score(report.mpjpe_pelvis_rigid_mm, 40.0, 150.0))
    if report.joint_geodesic_err_deg is not None:
        p1_items.append(_lower_score(report.joint_geodesic_err_deg, 8.0, 45.0))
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

    w_mpjpe = mpjpe = pa_mpjpe = None
    mpjpe_rigid = per_frame_scale = scale_err = None
    pa_lower = pa_upper = pa_torso = None
    gait_ankle_corr = gait_knee_corr = None
    if gt_joints_3d is not None:
        gt = np.asarray(gt_joints_3d, dtype=np.float64)
        w_mpjpe, mpjpe, pa_mpjpe = compute_mpjpe_and_pa_mpjpe(jp, gt)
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
    if pred_quats_xyzw is not None and gt_quats_xyzw is not None:
        geodesic_deg = compute_joint_geodesic_error_deg(pred_quats_xyzw, gt_quats_xyzw)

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
        mpjpe_mm=mpjpe,
        mpjpe_pelvis_rigid_mm=mpjpe_rigid,
        pa_mpjpe_mm=pa_mpjpe,
        pa_mpjpe_lower_body_mm=pa_lower,
        pa_mpjpe_upper_body_mm=pa_upper,
        pa_mpjpe_torso_mm=pa_torso,
        joint_geodesic_err_deg=geodesic_deg,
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
        mpjpe_mm=base_report.mpjpe_mm,
        mpjpe_pelvis_rigid_mm=base_report.mpjpe_pelvis_rigid_mm,
        pa_mpjpe_mm=base_report.pa_mpjpe_mm,
        pa_mpjpe_lower_body_mm=base_report.pa_mpjpe_lower_body_mm,
        pa_mpjpe_upper_body_mm=base_report.pa_mpjpe_upper_body_mm,
        pa_mpjpe_torso_mm=base_report.pa_mpjpe_torso_mm,
        joint_geodesic_err_deg=base_report.joint_geodesic_err_deg,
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


def match_multi_person_tracks(
    pred_positions: Sequence[np.ndarray],
    gt_positions: Sequence[np.ndarray],
    *,
    root_index: int = 0,
    switch_margin_m: float = 0.08,
) -> tuple[list[tuple[int, int]], int]:
    """Optimally match predicted 3D person tracks to GT tracks and count frame-level ID switches.

    Finds the best global rigid alignment ``(R_scene, t_scene)`` + track matching between
    ``pred_positions`` (list of ``(T, J, 3)``) and ``gt_positions`` (list of ``(T, J, 3)``),
    then checks per-frame nearest GT assignment to detect mid-clip identity swaps (IDSW).
    """
    kp = len(pred_positions)
    kg = len(gt_positions)
    if kp == 0 or kg == 0:
        return [], 0

    t_count = min(
        min(int(np.asarray(p).shape[0]) for p in pred_positions),
        min(int(np.asarray(g).shape[0]) for g in gt_positions),
    )
    if t_count < 1:
        return [], 0

    p_roots = np.stack(
        [np.asarray(p, dtype=np.float64)[:t_count, root_index, :] for p in pred_positions],
        axis=0,
    )  # (Kp, T, 3)
    g_roots = np.stack(
        [np.asarray(g, dtype=np.float64)[:t_count, root_index, :] for g in gt_positions],
        axis=0,
    )  # (Kg, T, 3)

    m = min(kp, kg)
    best_pairs: list[tuple[int, int]] = []
    best_rot = np.eye(3, dtype=np.float64)
    best_cp = np.zeros(3, dtype=np.float64)
    best_cg = np.zeros(3, dtype=np.float64)

    if kp <= 4 and kg <= 4:
        # Exact global search over all K! matchings with shared rigid scene alignment
        best_cost = float("inf")
        if kp <= kg:
            for perm in permutations(range(kg), kp):
                pairs = [(pi, gi) for pi, gi in enumerate(perm)]
                xp = np.concatenate([p_roots[pi] for pi, _ in pairs], axis=0)
                yg = np.concatenate([g_roots[gi] for _, gi in pairs], axis=0)
                cp = np.mean(xp, axis=0)
                cg = np.mean(yg, axis=0)
                rot = _kabsch_rotation(xp - cp, yg - cg)
                err = float(np.mean(np.linalg.norm((xp - cp) @ rot.T - (yg - cg), axis=-1)))
                if err < best_cost:
                    best_cost = err
                    best_pairs = pairs
                    best_rot = rot
                    best_cp = cp
                    best_cg = cg
        else:
            for perm in permutations(range(kp), kg):
                pairs = [(pi, gi) for gi, pi in enumerate(perm)]
                xp = np.concatenate([p_roots[pi] for pi, _ in pairs], axis=0)
                yg = np.concatenate([g_roots[gi] for _, gi in pairs], axis=0)
                cp = np.mean(xp, axis=0)
                cg = np.mean(yg, axis=0)
                rot = _kabsch_rotation(xp - cp, yg - cg)
                err = float(np.mean(np.linalg.norm((xp - cp) @ rot.T - (yg - cg), axis=-1)))
                if err < best_cost:
                    best_cost = err
                    best_pairs = pairs
                    best_rot = rot
                    best_cp = cp
                    best_cg = cg
    else:
        # Hungarian on scene-centered mean root positions
        cp = np.mean(p_roots, axis=(0, 1))
        cg = np.mean(g_roots, axis=(0, 1))
        cost_mat = np.zeros((kp, kg), dtype=np.float64)
        for pi in range(kp):
            for gi in range(kg):
                cost_mat[pi, gi] = float(
                    np.mean(np.linalg.norm((p_roots[pi] - cp) - (g_roots[gi] - cg), axis=-1))
                )
        rows, cols = _hungarian_min_assignment(cost_mat)
        best_pairs = [(int(r), int(c)) for r, c in zip(rows.tolist(), cols.tolist(), strict=True)]
        xp = np.concatenate([p_roots[pi] for pi, _ in best_pairs], axis=0)
        yg = np.concatenate([g_roots[gi] for _, gi in best_pairs], axis=0)
        best_cp = np.mean(xp, axis=0)
        best_cg = np.mean(yg, axis=0)
        best_rot = _kabsch_rotation(xp - best_cp, yg - best_cg)

    best_pairs.sort(key=lambda item: item[0])

    # Align all predicted root trajectories into GT scene frame using the shared rigid transform
    p_aligned = (p_roots - best_cp[None, None, :]) @ best_rot.T + best_cg[None, None, :]

    # Count frame-level ID switches via per-frame Hungarian assignment with hysteresis margin
    id_switches = 0
    if m >= 2 and t_count >= 2:
        prev_assign: dict[int, int] = {}
        for t in range(t_count):
            dmat = np.linalg.norm(
                p_aligned[:, t, :][:, None, :] - g_roots[:, t, :][None, :, :],
                axis=-1,
            )  # (Kp, Kg)
            rows, cols = _hungarian_min_assignment(dmat)
            curr_assign = {
                int(r): int(c) for r, c in zip(rows.tolist(), cols.tolist(), strict=True)
            }
            if t > 0:
                for pi, new_gi in curr_assign.items():
                    old_gi = prev_assign.get(pi)
                    if old_gi is not None and new_gi != old_gi:
                        # Only count switch if new GT is strictly closer by margin
                        if float(dmat[pi, new_gi]) + switch_margin_m < float(dmat[pi, old_gi]):
                            id_switches += 1
                            prev_assign[pi] = new_gi
                    elif old_gi is None:
                        prev_assign[pi] = new_gi
            else:
                prev_assign = dict(curr_assign)

    return best_pairs, id_switches


def evaluate_multi_person_fidelity(
    pred_positions: Sequence[np.ndarray],
    gt_positions: Sequence[np.ndarray],
    *,
    fps: float = 30.0,
    pred_foot_sliding_cm: Sequence[float] | None = None,
    min_torso_separation_m: float = 0.35,
    min_track_completeness: float = 0.90,
    max_id_switches: int = 0,
    max_penetration_rate: float = 0.05,
    max_pa_mpjpe_mm: float | None = None,
    max_rel_pair_dist_err_mm: float | None = None,
) -> MultiPersonFidelityReport:
    """Evaluate multi-person (2P / 3P+) 3D motion fidelity, spatial layout, and identity stability."""
    kp = len(pred_positions)
    kg = len(gt_positions)
    t_count = 0
    if kp > 0 and kg > 0:
        t_count = min(
            min(int(np.asarray(p).shape[0]) for p in pred_positions),
            min(int(np.asarray(g).shape[0]) for g in gt_positions),
        )
    elif kp > 0:
        t_count = min(int(np.asarray(p).shape[0]) for p in pred_positions)
    elif kg > 0:
        t_count = min(int(np.asarray(g).shape[0]) for g in gt_positions)

    pairs, idsw = match_multi_person_tracks(pred_positions, gt_positions)
    matched = len(pairs)
    completeness = float(matched / kg) if kg > 0 else (1.0 if kp == 0 else 0.0)

    per_person: list[MultiPersonTrackMetrics] = []
    for pi, gi in pairs:
        p = np.asarray(pred_positions[pi], dtype=np.float64)[:t_count]
        g = np.asarray(gt_positions[gi], dtype=np.float64)[:t_count]
        j_min = min(p.shape[1], g.shape[1])
        p_j = p[:, :j_min, :]
        g_j = g[:, :j_min, :]
        _, mpjpe_mm, pa_mm = compute_mpjpe_and_pa_mpjpe(p_j, g_j)
        rigid_mm, _, _ = compute_mpjpe_pelvis_rigid(p_j, g_j)
        mean_acc, _ = compute_acceleration_jitter(p_j, fps=fps)
        f_slide = (
            float(pred_foot_sliding_cm[pi])
            if pred_foot_sliding_cm is not None and pi < len(pred_foot_sliding_cm)
            else 0.0
        )
        per_person.append(
            MultiPersonTrackMetrics(
                pred_index=pi,
                gt_index=gi,
                pa_mpjpe_mm=pa_mm,
                mpjpe_pelvis_rigid_mm=rigid_mm,
                mpjpe_mm=mpjpe_mm,
                mean_accel_mps2=mean_acc,
                foot_sliding_cm=f_slide,
            )
        )

    mean_pa = float(np.mean([m.pa_mpjpe_mm for m in per_person])) if per_person else None
    mean_rigid = (
        float(np.mean([m.mpjpe_pelvis_rigid_mm for m in per_person])) if per_person else None
    )
    mean_acc_all = float(np.mean([m.mean_accel_mps2 for m in per_person])) if per_person else 0.0
    mean_slide_all = float(np.mean([m.foot_sliding_cm for m in per_person])) if per_person else 0.0

    # Relative pairwise 3D pelvis distance error across all matched person pairs
    rel_pair_err_mm: float | None = None
    if matched >= 2 and t_count >= 1:
        pair_errs: list[float] = []
        for idx_a in range(matched):
            pi_a, gi_a = pairs[idx_a]
            pa = np.asarray(pred_positions[pi_a], dtype=np.float64)[:t_count, 0, :]
            ga = np.asarray(gt_positions[gi_a], dtype=np.float64)[:t_count, 0, :]
            for idx_b in range(idx_a + 1, matched):
                pi_b, gi_b = pairs[idx_b]
                pb = np.asarray(pred_positions[pi_b], dtype=np.float64)[:t_count, 0, :]
                gb = np.asarray(gt_positions[gi_b], dtype=np.float64)[:t_count, 0, :]
                d_pred = np.linalg.norm(pa - pb, axis=-1)
                d_gt = np.linalg.norm(ga - gb, axis=-1)
                pair_errs.append(float(np.mean(np.abs(d_pred - d_gt)) * 1000.0))
        rel_pair_err_mm = float(np.mean(pair_errs)) if pair_errs else None

    # Inter-person XZ torso penetration rate across all predicted person pairs
    pen_rate = 0.0
    if kp >= 2 and t_count >= 1:
        total_checks = 0
        pen_hits = 0
        for i in range(kp):
            pi_arr = np.asarray(pred_positions[i], dtype=np.float64)[:t_count]
            sp_i = min(6, pi_arr.shape[1] - 1)
            ci = 0.5 * (pi_arr[:, 0, [0, 2]] + pi_arr[:, sp_i, [0, 2]])
            for j in range(i + 1, kp):
                pj_arr = np.asarray(pred_positions[j], dtype=np.float64)[:t_count]
                sp_j = min(6, pj_arr.shape[1] - 1)
                cj = 0.5 * (pj_arr[:, 0, [0, 2]] + pj_arr[:, sp_j, [0, 2]])
                dists = np.linalg.norm(ci - cj, axis=-1)
                pen_hits += int(np.sum(dists < min_torso_separation_m))
                total_checks += t_count
        pen_rate = float(pen_hits / total_checks) if total_checks > 0 else 0.0

    violations: list[str] = []
    if idsw > max_id_switches:
        violations.append(f"id_switch_count={idsw} > {max_id_switches}")
    if completeness < min_track_completeness:
        violations.append(f"track_completeness={completeness:.3f} < {min_track_completeness:.3f}")
    if pen_rate > max_penetration_rate:
        violations.append(
            f"inter_person_penetration_rate={pen_rate:.4f} > {max_penetration_rate:.4f}"
        )
    if max_pa_mpjpe_mm is not None and mean_pa is not None and mean_pa > max_pa_mpjpe_mm:
        violations.append(f"mean_pa_mpjpe_mm={mean_pa:.2f} > {max_pa_mpjpe_mm:.2f}")
    if (
        max_rel_pair_dist_err_mm is not None
        and rel_pair_err_mm is not None
        and rel_pair_err_mm > max_rel_pair_dist_err_mm
    ):
        violations.append(
            f"rel_pair_dist_err_mm={rel_pair_err_mm:.2f} > {max_rel_pair_dist_err_mm:.2f}"
        )

    return MultiPersonFidelityReport(
        frame_count=t_count,
        gt_count=kg,
        detected_count=kp,
        matched_count=matched,
        track_completeness=completeness,
        id_switch_count=idsw,
        mean_pa_mpjpe_mm=mean_pa,
        mean_mpjpe_pelvis_rigid_mm=mean_rigid,
        mean_accel_mps2=mean_acc_all,
        mean_foot_sliding_cm=mean_slide_all,
        rel_pair_dist_err_mm=rel_pair_err_mm,
        inter_person_penetration_rate=pen_rate,
        per_person=per_person,
        gates_passed=len(violations) == 0,
        gate_violations=violations,
    )


__all__ = [
    "SMPL22_REGION_INDICES",
    "MotionFidelityReport",
    "MultiPersonFidelityReport",
    "MultiPersonTrackMetrics",
    "check_retarget_orientation_sanity",
    "compute_acceleration_jitter",
    "compute_cross_renderer_parity",
    "compute_gait_phase_correlation",
    "compute_joint_geodesic_error_deg",
    "compute_motion_composite_score",
    "compute_mpjpe_and_pa_mpjpe",
    "compute_mpjpe_pelvis_rigid",
    "compute_per_region_pa_mpjpe",
    "compute_reprojection_pck",
    "compute_swing_lift_preservation",
    "evaluate_motion_fidelity",
    "evaluate_multi_person_fidelity",
    "match_multi_person_tracks",
    "project_joints_to_2d",
]
