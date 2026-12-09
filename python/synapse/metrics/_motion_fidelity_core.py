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
    wa_mpjpe_mm: float | None = None
    w_mpjpe_first_mm: float | None = None
    rte_pct: float | None = None
    mpjpe_mm: float | None = None
    mpjpe_pelvis_rigid_mm: float | None = None
    pa_mpjpe_mm: float | None = None
    pa_mpjpe_lower_body_mm: float | None = None
    pa_mpjpe_upper_body_mm: float | None = None
    pa_mpjpe_torso_mm: float | None = None
    joint_geodesic_err_deg: float | None = None
    local_joint_geodesic_err_deg: float | None = None
    root_rot_err_deg: float | None = None
    global_bone_geodesic_err_deg: float | None = None
    angular_vel_err_deg_s: float | None = None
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
    ssae_score: float | None = None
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
            "wa_mpjpe_mm": _r(self.wa_mpjpe_mm, 2),
            "w_mpjpe_first_mm": _r(self.w_mpjpe_first_mm, 2),
            "rte_pct": _r(self.rte_pct, 3),
            "mpjpe_mm": _r(self.mpjpe_mm, 2),
            "mpjpe_pelvis_rigid_mm": _r(self.mpjpe_pelvis_rigid_mm, 2),
            "pa_mpjpe_mm": _r(self.pa_mpjpe_mm, 2),
            "pa_mpjpe_lower_body_mm": _r(self.pa_mpjpe_lower_body_mm, 2),
            "pa_mpjpe_upper_body_mm": _r(self.pa_mpjpe_upper_body_mm, 2),
            "pa_mpjpe_torso_mm": _r(self.pa_mpjpe_torso_mm, 2),
            "joint_geodesic_err_deg": _r(self.joint_geodesic_err_deg, 3),
            "local_joint_geodesic_err_deg": _r(self.local_joint_geodesic_err_deg, 3),
            "root_rot_err_deg": _r(self.root_rot_err_deg, 3),
            "global_bone_geodesic_err_deg": _r(self.global_bone_geodesic_err_deg, 3),
            "angular_vel_err_deg_s": _r(self.angular_vel_err_deg_s, 3),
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
            "ssae_score": _r(self.ssae_score, 2),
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


def quats_xyzw_to_matrices(quats_xyzw: np.ndarray) -> np.ndarray:
    """Convert ``(..., 4)`` unit quaternions ``(x, y, z, w)`` to ``(..., 3, 3)`` SO(3) matrices."""
    q = np.asarray(quats_xyzw, dtype=np.float64)
    if q.ndim < 1 or q.shape[-1] != 4:
        raise ValueError(f"Expected quaternion array with last dim 4, got shape {q.shape}.")
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    qn = np.where(norms > 1e-12, q / np.maximum(norms, 1e-12), np.array([0.0, 0.0, 0.0, 1.0]))
    x, y, z, w = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    xw, yw, zw = x * w, y * w, z * w

    out = np.empty((*q.shape[:-1], 3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    out[..., 0, 1] = 2.0 * (xy - zw)
    out[..., 0, 2] = 2.0 * (xz + yw)
    out[..., 1, 0] = 2.0 * (xy + zw)
    out[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    out[..., 1, 2] = 2.0 * (yz - xw)
    out[..., 2, 0] = 2.0 * (xz - yw)
    out[..., 2, 1] = 2.0 * (yz + xw)
    out[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return out


def matrices_to_quats_xyzw(matrices: np.ndarray) -> np.ndarray:
    """Convert ``(..., 3, 3)`` SO(3) or ``(..., 4, 4)`` SE(3) arrays to ``(..., 4)`` xyzw quats."""
    arr = np.asarray(matrices, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-2:] not in ((3, 3), (4, 4)):
        raise ValueError(f"Expected (..., 3, 3) or (..., 4, 4) matrices, got shape {arr.shape}.")
    rot = arr[..., :3, :3]
    lead = rot.shape[:-2]
    flat = rot.reshape(-1, 3, 3)
    out = np.empty((flat.shape[0], 4), dtype=np.float64)

    for i in range(flat.shape[0]):
        m = flat[i]
        tr = float(m[0, 0] + m[1, 1] + m[2, 2])
        if tr > 0.0:
            s = math.sqrt(max(tr + 1.0, 1e-15)) * 2.0
            w = 0.25 * s
            x = (m[2, 1] - m[1, 2]) / s
            y = (m[0, 2] - m[2, 0]) / s
            z = (m[1, 0] - m[0, 1]) / s
        elif m[0, 0] >= m[1, 1] and m[0, 0] >= m[2, 2]:
            s = math.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-15)) * 2.0
            w = (m[2, 1] - m[1, 2]) / s
            x = 0.25 * s
            y = (m[0, 1] + m[1, 0]) / s
            z = (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] >= m[2, 2]:
            s = math.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-15)) * 2.0
            w = (m[0, 2] - m[2, 0]) / s
            x = (m[0, 1] + m[1, 0]) / s
            y = 0.25 * s
            z = (m[1, 2] + m[2, 1]) / s
        else:
            s = math.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-15)) * 2.0
            w = (m[1, 0] - m[0, 1]) / s
            x = (m[0, 2] + m[2, 0]) / s
            y = (m[1, 2] + m[2, 1]) / s
            z = 0.25 * s
        q = np.array([x, y, z, w], dtype=np.float64)
        n = float(np.linalg.norm(q))
        out[i] = q / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return out.reshape(*lead, 4)


def _as_so3_matrices(rots: np.ndarray) -> np.ndarray:
    """Normalize ``(T, J, 4)`` quats, ``(T, J, 3, 3)`` SO(3), or ``(T, J, 4, 4)`` SE(3) to ``(T, J, 3, 3)``."""
    arr = np.asarray(rots, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[-1] == 4:
        return quats_xyzw_to_matrices(arr)
    if arr.ndim == 4 and arr.shape[-2:] in ((3, 3), (4, 4)):
        return np.asarray(arr[..., :3, :3], dtype=np.float64)
    raise ValueError(
        f"Expected rotation array of shape (T, J, 4), (T, J, 3, 3), or (T, J, 4, 4), got {arr.shape}."
    )


def _so3_geodesic_angles_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> np.ndarray:
    """Compute elementwise SO(3) geodesic angles (degrees) between ``(..., 3, 3)`` matrices."""
    trace = np.sum(rot_a * rot_b, axis=(-2, -1))
    cos_val = np.clip(0.5 * (trace - 1.0), -1.0, 1.0)
    return np.asarray(np.degrees(np.arccos(cos_val)), dtype=np.float64)


def _project_so3(mat3: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto the nearest proper rotation matrix in SO(3)."""
    u, _, vt = np.linalg.svd(mat3)
    rot = u @ vt
    if float(np.linalg.det(rot)) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    return np.asarray(rot, dtype=np.float64)


def compute_fk_global_rotations(
    local_rots: np.ndarray,
    parent_indices: Sequence[int],
) -> np.ndarray:
    """Accumulate local ``(T, J, 3, 3)`` (or quat/SE3) rotations along ``parent_indices`` into global SO(3)."""
    local_m = _as_so3_matrices(local_rots)
    t_count, j_count = local_m.shape[:2]
    glob = np.zeros((t_count, j_count, 3, 3), dtype=np.float64)
    computed = [False] * j_count

    def _resolve(idx: int, stack: set[int]) -> np.ndarray:
        if computed[idx]:
            return glob[:, idx]
        p = int(parent_indices[idx]) if idx < len(parent_indices) else -1
        if p < 0 or p >= j_count or p == idx or p in stack:
            glob[:, idx] = local_m[:, idx]
        else:
            stack.add(idx)
            p_rot = _resolve(p, stack)
            stack.remove(idx)
            glob[:, idx] = p_rot @ local_m[:, idx]
        computed[idx] = True
        return glob[:, idx]

    for j in range(j_count):
        _resolve(j, set())
    return glob


def compute_world_trajectory_errors(
    pred_3d: np.ndarray,
    gt_3d: np.ndarray,
    *,
    chunk_size: int = 100,
    root_index: int = 0,
    min_path_len_m: float = 0.25,
) -> dict[str, float | None]:
    """Compute world-grounded trajectory metrics (GVHMR / WHAM / EMDB standard).

    Returns:
      - ``wa_mpjpe_mm``: Whole-chunk rigid SE(3)-aligned MPJPE (no scale cheating).
      - ``w_mpjpe_first_mm``: First-2-frame rigid SE(3)-aligned MPJPE (world drift).
      - ``rte_pct``: Sequence-rigid-aligned Root Translation Error (% of GT path length),
        or ``None`` for in-place motions with total root path < ``min_path_len_m``.
    """
    p = np.asarray(pred_3d, dtype=np.float64)
    g = np.asarray(gt_3d, dtype=np.float64)
    n = min(p.shape[0], g.shape[0])
    j_count = min(p.shape[1], g.shape[1]) if (p.ndim == 3 and g.ndim == 3) else 0
    if n < 1 or j_count < 1:
        return {"wa_mpjpe_mm": 0.0, "w_mpjpe_first_mm": 0.0, "rte_pct": None}

    p = p[:n, :j_count, :]
    g = g[:n, :j_count, :]

    step = max(int(chunk_size), 2)
    chunks: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(start + step, n)
        if chunks and (end - start) < 2:
            prev_s, _ = chunks[-1]
            chunks[-1] = (prev_s, end)
        else:
            chunks.append((start, end))
        start = end

    wa_errs: list[float] = []
    w_first_errs: list[float] = []
    for s, e in chunks:
        pc = p[s:e]
        gc = g[s:e]
        xp = pc.reshape(-1, 3)
        yg = gc.reshape(-1, 3)
        cp = np.mean(xp, axis=0)
        cg = np.mean(yg, axis=0)
        rot_wa = _kabsch_rotation(xp - cp, yg - cg)
        p_wa = (pc - cp) @ rot_wa.T + cg
        wa_errs.append(float(np.mean(np.linalg.norm(p_wa - gc, axis=-1)) * 1000.0))

        init_k = min(2, e - s)
        xp0 = pc[:init_k].reshape(-1, 3)
        yg0 = gc[:init_k].reshape(-1, 3)
        cp0 = np.mean(xp0, axis=0)
        cg0 = np.mean(yg0, axis=0)
        rot_w = _kabsch_rotation(xp0 - cp0, yg0 - cg0)
        p_w = (pc - cp0) @ rot_w.T + cg0
        w_first_errs.append(float(np.mean(np.linalg.norm(p_w - gc, axis=-1)) * 1000.0))

    rte_pct: float | None = None
    if n >= 2 and 0 <= root_index < j_count:
        g_root = g[:, root_index, :]
        path_len = float(np.sum(np.linalg.norm(g_root[1:] - g_root[:-1], axis=-1)))
        if path_len >= min_path_len_m:
            xp_all = p.reshape(-1, 3)
            yg_all = g.reshape(-1, 3)
            cp_all = np.mean(xp_all, axis=0)
            cg_all = np.mean(yg_all, axis=0)
            rot_all = _kabsch_rotation(xp_all - cp_all, yg_all - cg_all)
            p_root_al = (p[:, root_index, :] - cp_all) @ rot_all.T + cg_all
            mean_root_err_m = float(np.mean(np.linalg.norm(p_root_al - g_root, axis=-1)))
            rte_pct = 100.0 * mean_root_err_m / path_len

    return {
        "wa_mpjpe_mm": float(np.mean(wa_errs)),
        "w_mpjpe_first_mm": float(np.mean(w_first_errs)),
        "rte_pct": rte_pct,
    }


def compute_motion_matrix_rotation_errors(
    pred_rots: np.ndarray,
    gt_rots: np.ndarray,
    *,
    parent_indices: Sequence[int] | None = None,
    fps: float = 30.0,
) -> dict[str, float | None]:
    """Evaluate SO(3)/SE(3) motion matrices separated into local, root, FK-global, and angular velocity.

    Accepts ``(T, J, 4)`` xyzw quaternions, ``(T, J, 3, 3)`` rotation matrices, or
    ``(T, J, 4, 4)`` homogeneous transform matrices.
    """
    rp_all = _as_so3_matrices(pred_rots)
    rg_all = _as_so3_matrices(gt_rots)
    n = min(rp_all.shape[0], rg_all.shape[0])
    j = min(rp_all.shape[1], rg_all.shape[1])
    if n < 1 or j < 1:
        return {
            "joint_geodesic_err_deg": 0.0,
            "local_joint_geodesic_err_deg": 0.0,
            "root_rot_err_deg": 0.0,
            "global_bone_geodesic_err_deg": None,
            "angular_vel_err_deg_s": None,
        }
    rp = rp_all[:n, :j]
    rg = rg_all[:n, :j]

    all_deg = _so3_geodesic_angles_deg(rp, rg)
    joint_geo = float(np.mean(all_deg))
    local_geo = float(np.mean(all_deg[:, 1:])) if j > 1 else joint_geo

    # Optimal constant world-frame offset R_offset aligning root orientation sequence: R_offset @ Rp0 ~= Rg0
    m_root = np.sum(rg[:, 0] @ rp[:, 0].swapaxes(-1, -2), axis=0)
    r_offset = _project_so3(m_root)
    rp_root_al = r_offset[None, :, :] @ rp[:, 0]
    root_err_deg = float(np.mean(_so3_geodesic_angles_deg(rp_root_al, rg[:, 0])))

    global_bone_deg: float | None = None
    if parent_indices is not None and len(parent_indices) >= j:
        gp = compute_fk_global_rotations(rp, parent_indices[:j])
        gg = compute_fk_global_rotations(rg, parent_indices[:j])
        gp_al = r_offset[None, None, :, :] @ gp
        global_bone_deg = float(np.mean(_so3_geodesic_angles_deg(gp_al, gg)))

    ang_vel_err: float | None = None
    if n >= 2:
        drp = rp[:-1].swapaxes(-1, -2) @ rp[1:]
        drg = rg[:-1].swapaxes(-1, -2) @ rg[1:]
        rel_deg = _so3_geodesic_angles_deg(drp, drg)
        ang_vel_err = float(np.mean(rel_deg) * max(float(fps), 1.0))

    return {
        "joint_geodesic_err_deg": joint_geo,
        "local_joint_geodesic_err_deg": local_geo,
        "root_rot_err_deg": root_err_deg,
        "global_bone_geodesic_err_deg": global_bone_deg,
        "angular_vel_err_deg_s": ang_vel_err,
    }


def compute_joint_geodesic_error_deg(
    pred_quats_xyzw: np.ndarray,
    gt_quats_xyzw: np.ndarray,
) -> float:
    """Compute mean SO(3) geodesic rotation angle error (degrees) over ``(T, J, 4)`` or ``(T, J, 3, 3)``."""
    arr_p = np.asarray(pred_quats_xyzw, dtype=np.float64)
    arr_g = np.asarray(gt_quats_xyzw, dtype=np.float64)
    if arr_p.ndim == 4 or arr_g.ndim == 4:
        res = compute_motion_matrix_rotation_errors(arr_p, arr_g)
        return float(res["joint_geodesic_err_deg"] or 0.0)
    n = min(arr_p.shape[0], arr_g.shape[0])
    j = min(arr_p.shape[1], arr_g.shape[1])
    if n < 1 or j < 1:
        return 0.0
    qp = arr_p[:n, :j, :4]
    qg = arr_g[:n, :j, :4]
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
