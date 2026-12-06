"""Video-to-3D human motion fidelity & dual-renderer parity evaluation metrics.

Supports both E0 synthetic ground-truth evaluation (W-MPJPE, MPJPE, PA-MPJPE,
joint rotation geodesic error) and E1-E4 unannotated generated-video closed-loop
metrics (2D keypoint reprojection PCK@0.05, silhouette IoU, acceleration/jerk
jitter, and real-time Fulgur vs offline Caelum cross-renderer parity).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MotionFidelityReport:
    """Consolidated motion accuracy and cross-renderer alignment metrics."""

    frame_count: int
    reprojection_pck_05: float | None = None
    reprojection_rmse_px: float | None = None
    silhouette_iou_mean: float | None = None
    w_mpjpe_mm: float | None = None
    mpjpe_mm: float | None = None
    pa_mpjpe_mm: float | None = None
    mean_accel_mps2: float = 0.0
    rms_jerk_mps3: float = 0.0
    foot_sliding_cm: float = 0.0
    cross_renderer_iou: float | None = None
    cross_renderer_kpt_diff_px: float | None = None
    gates_passed: bool = True
    gate_violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into JSON-compatible dictionary."""
        return {
            "frame_count": self.frame_count,
            "reprojection_pck_05": (
                round(self.reprojection_pck_05, 4) if self.reprojection_pck_05 is not None else None
            ),
            "reprojection_rmse_px": (
                round(self.reprojection_rmse_px, 3)
                if self.reprojection_rmse_px is not None
                else None
            ),
            "silhouette_iou_mean": (
                round(self.silhouette_iou_mean, 4) if self.silhouette_iou_mean is not None else None
            ),
            "w_mpjpe_mm": round(self.w_mpjpe_mm, 2) if self.w_mpjpe_mm is not None else None,
            "mpjpe_mm": round(self.mpjpe_mm, 2) if self.mpjpe_mm is not None else None,
            "pa_mpjpe_mm": round(self.pa_mpjpe_mm, 2) if self.pa_mpjpe_mm is not None else None,
            "mean_accel_mps2": round(self.mean_accel_mps2, 4),
            "rms_jerk_mps3": round(self.rms_jerk_mps3, 4),
            "foot_sliding_cm": round(self.foot_sliding_cm, 4),
            "cross_renderer_iou": (
                round(self.cross_renderer_iou, 4) if self.cross_renderer_iou is not None else None
            ),
            "cross_renderer_kpt_diff_px": (
                round(self.cross_renderer_kpt_diff_px, 3)
                if self.cross_renderer_kpt_diff_px is not None
                else None
            ),
            "gates_passed": self.gates_passed,
            "gate_violations": list(self.gate_violations),
        }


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
        cov = x.T @ y
        u, _, vt = np.linalg.svd(cov)
        rot = vt.T @ u.T
        if np.linalg.det(rot) < 0.0:
            vt[-1, :] *= -1.0
            rot = vt.T @ u.T
        denom = float(np.sum(x * x))
        scale = float(np.sum((x @ rot.T) * y) / denom) if denom > 1e-12 else 1.0
        x_aligned = scale * (x @ rot.T)
        pa_errs.append(float(np.mean(np.linalg.norm(x_aligned - y, axis=-1)) * 1000.0))
    pa_mpjpe = float(np.mean(pa_errs)) if pa_errs else 0.0
    return w_mpjpe, mpjpe, pa_mpjpe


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


def evaluate_motion_fidelity(
    pred_joints_3d: np.ndarray,
    *,
    fps: float = 30.0,
    foot_sliding_cm: float = 0.0,
    gt_joints_3d: np.ndarray | None = None,
    pred_2d: np.ndarray | None = None,
    ref_2d: np.ndarray | None = None,
    pred_masks: np.ndarray | None = None,
    ref_masks: np.ndarray | None = None,
    realtime_masks: np.ndarray | None = None,
    offline_masks: np.ndarray | None = None,
    max_foot_slide_cm: float = 0.5,
    min_reproj_pck: float = 0.85,
    min_cross_renderer_iou: float = 0.95,
) -> MotionFidelityReport:
    """Evaluate all available motion extraction & dual-renderer parity gates."""
    jp = np.asarray(pred_joints_3d, dtype=np.float64)
    t_count = int(jp.shape[0]) if jp.ndim == 3 else 0
    mean_acc, rms_jerk = compute_acceleration_jitter(jp, fps=fps)

    w_mpjpe = mpjpe = pa_mpjpe = None
    if gt_joints_3d is not None:
        w_mpjpe, mpjpe, pa_mpjpe = compute_mpjpe_and_pa_mpjpe(jp, gt_joints_3d)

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
    if float(foot_sliding_cm) > max_foot_slide_cm:
        violations.append(f"foot_sliding_cm={foot_sliding_cm:.3f} > {max_foot_slide_cm:.3f}")
    if pck is not None and pck < min_reproj_pck:
        violations.append(f"reprojection_pck_05={pck:.3f} < {min_reproj_pck:.3f}")
    if cr_iou is not None and cr_iou < min_cross_renderer_iou:
        violations.append(f"cross_renderer_iou={cr_iou:.3f} < {min_cross_renderer_iou:.3f}")

    return MotionFidelityReport(
        frame_count=t_count,
        reprojection_pck_05=pck,
        reprojection_rmse_px=rmse_px,
        silhouette_iou_mean=sil_iou,
        w_mpjpe_mm=w_mpjpe,
        mpjpe_mm=mpjpe,
        pa_mpjpe_mm=pa_mpjpe,
        mean_accel_mps2=mean_acc,
        rms_jerk_mps3=rms_jerk,
        foot_sliding_cm=float(foot_sliding_cm),
        cross_renderer_iou=cr_iou,
        cross_renderer_kpt_diff_px=cr_kpt,
        gates_passed=len(violations) == 0,
        gate_violations=violations,
    )


__all__ = [
    "MotionFidelityReport",
    "compute_acceleration_jitter",
    "compute_cross_renderer_parity",
    "compute_mpjpe_and_pa_mpjpe",
    "compute_reprojection_pck",
    "evaluate_motion_fidelity",
    "project_joints_to_2d",
]
