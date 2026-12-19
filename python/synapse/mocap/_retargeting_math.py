"""Quaternion and SO(3) tangent-space smoothing utilities for skeleton retargeting."""

from __future__ import annotations

import math

import numpy as np


def _q_norm(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    safe = np.where(n > 1e-12, n, 1.0)
    out = q / safe
    zero_mask = (n <= 1e-12)[..., 0]
    if np.any(zero_mask):
        out = out.copy()
        out[zero_mask] = np.array([0.0, 0.0, 0.0, 1.0], dtype=out.dtype)
    return out


def _q_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=-1,
    )


def _q_conj(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., :3] = -out[..., :3]
    return out


def _q_rot_vec(q_xyzw: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3-vector *v* by unit quaternion ``(x, y, z, w)``."""
    qv = np.asarray(q_xyzw[:3], dtype=np.float64)
    qw = float(q_xyzw[3])
    vv = np.asarray(v, dtype=np.float64)
    t_v = 2.0 * np.cross(qv, vv)
    return vv + qw * t_v + np.cross(qv, t_v)


def _quat_yaw_xyzw(angle_rad: float) -> np.ndarray:
    """Unit quaternion ``(x, y, z, w)`` for right-handed Y-up yaw rotation."""
    half = 0.5 * float(angle_rad)
    return np.array([0.0, math.sin(half), 0.0, math.cos(half)], dtype=np.float64)


def _compute_world_rest_positions(
    parent_indices: list[int] | tuple[int, ...],
    rest_local_positions: np.ndarray,
    rest_local_rotations_xyzw: np.ndarray | None = None,
) -> np.ndarray:
    """Compute world-space rest joint positions ``(J, 3)`` respecting parent rest rotations."""
    j_count = len(parent_indices)
    if rest_local_rotations_xyzw is None:
        rots = np.zeros((j_count, 4), dtype=np.float64)
        rots[:, 3] = 1.0
    else:
        rots = np.asarray(rest_local_rotations_xyzw, dtype=np.float64)
    world_r = _compute_world_rest_rotations(parent_indices, rots)
    w_pos = np.zeros((j_count, 3), dtype=np.float64)
    done = [False] * j_count

    def _wp(j: int, depth: int = 0) -> np.ndarray:
        if done[j] or depth > j_count:
            return np.asarray(w_pos[j], dtype=np.float64)
        p = int(parent_indices[j])
        lp = np.asarray(rest_local_positions[j], dtype=np.float64)
        w_pos[j] = lp if p < 0 else (_wp(p, depth + 1) + _q_rot_vec(world_r[p], lp))
        done[j] = True
        return np.asarray(w_pos[j], dtype=np.float64)

    for j in range(j_count):
        _wp(j)
    return w_pos


def _q_log_so3(q: np.ndarray) -> np.ndarray:
    """Log map from unit quaternion ``(..., 4)`` (xyzw) to axis-angle ``(..., 3)``."""
    qn = _q_norm(np.asarray(q, dtype=np.float64))
    # Enforce w >= 0 shortest arc
    sign = np.where(qn[..., 3:4] < 0.0, -1.0, 1.0)
    qn = qn * sign
    v = qn[..., :3]
    w = np.clip(qn[..., 3:4], -1.0, 1.0)
    v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
    small = v_norm < 1e-8
    angle = 2.0 * np.arctan2(v_norm, np.maximum(w, 1e-12))
    scale = np.where(small, 2.0, angle / np.where(small, 1.0, v_norm))
    return v * scale


def _q_exp_so3(aa: np.ndarray) -> np.ndarray:
    """Exp map from axis-angle ``(..., 3)`` to unit quaternion ``(..., 4)`` (xyzw)."""
    arr = np.asarray(aa, dtype=np.float64)
    ang = np.linalg.norm(arr, axis=-1, keepdims=True)
    half = 0.5 * ang
    small = ang < 1e-8
    scale = np.where(small, 0.5 - (ang * ang) / 48.0, np.sin(half) / np.where(small, 1.0, ang))
    return _q_norm(np.concatenate([arr * scale, np.cos(half)], axis=-1))


def enforce_quaternion_hemisphere_continuity(quats_xyzw: np.ndarray) -> np.ndarray:
    """Ensure ``dot(q[t], q[t-1]) >= 0`` across time for every joint to prevent SLERP flips."""
    q = _q_norm(np.asarray(quats_xyzw, dtype=np.float64)).copy()
    if q.ndim != 3 or q.shape[0] < 2:
        return q.astype(np.float32)
    for t in range(1, q.shape[0]):
        dots = np.sum(q[t] * q[t - 1], axis=-1)
        flip = dots < 0.0
        if np.any(flip):
            q[t, flip] = -q[t, flip]
    return q.astype(np.float32)


def smooth_so3_rotations_zero_phase(
    quats_xyzw: np.ndarray,
    *,
    fps: float = 30.0,
    sigma_frames: float = 1.0,
    max_angular_velocity_rad_s: float = 18.0,
) -> np.ndarray:
    """Apply angular-velocity outlier clamping + zero-phase Gaussian smoothing in SO(3) log space."""
    q = enforce_quaternion_hemisphere_continuity(quats_xyzw).astype(np.float64)
    t_count = int(q.shape[0])
    if t_count < 3:
        return q.astype(np.float32)

    dt = 1.0 / max(float(fps), 1.0)
    max_step = max(0.05, float(max_angular_velocity_rad_s) * dt)

    # 1. Clamp single-frame angular-velocity spikes (AI video glitch protection)
    for t in range(1, t_count):
        q_rel = _q_mul(_q_conj(q[t - 1]), q[t])
        aa = _q_log_so3(q_rel)
        mag = np.linalg.norm(aa, axis=-1, keepdims=True)
        over = mag > max_step
        if np.any(over):
            aa_clamped = np.where(over, aa * (max_step / np.maximum(mag, 1e-12)), aa)
            q[t] = _q_norm(_q_mul(q[t - 1], _q_exp_so3(aa_clamped)))

    if sigma_frames <= 1e-4:
        return enforce_quaternion_hemisphere_continuity(q)

    # 2. Zero-phase Gaussian kernel in tangent space around each frame's reference quaternion
    radius = max(1, math.ceil(2.5 * sigma_frames))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 * (offsets / sigma_frames) ** 2)
    weights = weights / np.sum(weights)

    q_out = np.empty_like(q)
    for t in range(t_count):
        q_ref = q[t]
        q_ref_inv = _q_conj(q_ref)
        acc_tangent = np.zeros((q.shape[1], 3), dtype=np.float64)
        for k, off in enumerate(offsets.tolist()):
            idx = max(0, min(t_count - 1, t + int(off)))
            q_delta = _q_mul(q_ref_inv, q[idx])
            acc_tangent += float(weights[k]) * _q_log_so3(q_delta)
        q_out[t] = _q_norm(_q_mul(q_ref, _q_exp_so3(acc_tangent)))

    return enforce_quaternion_hemisphere_continuity(q_out)


def _compute_world_rest_rotations(
    parent_indices: tuple[int, ...] | list[int],
    rest_local_rots_xyzw: np.ndarray,
) -> np.ndarray:
    """Compute world-space rest rotations ``(J, 4)`` in topological order."""
    j_count = len(parent_indices)
    world_r = np.zeros((j_count, 4), dtype=np.float64)
    world_r[:, 3] = 1.0
    computed = [False] * j_count

    def _resolve(j: int, depth: int = 0) -> np.ndarray:
        if computed[j] or depth > j_count:
            return np.asarray(world_r[j], dtype=np.float64)
        p = int(parent_indices[j])
        ql = _q_norm(np.asarray(rest_local_rots_xyzw[j], dtype=np.float64))
        world_r[j] = ql if p < 0 else _q_norm(_q_mul(_resolve(p, depth + 1), ql))
        computed[j] = True
        return np.asarray(world_r[j], dtype=np.float64)

    for j in range(j_count):
        _resolve(j)
    return world_r
