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


def _quat_to_rot3(q_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = _q_norm(np.asarray(q_xyzw, dtype=np.float64))
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rot3_to_quat_xyzw(r_mat: np.ndarray) -> np.ndarray:
    u_m, _, vt_m = np.linalg.svd(r_mat)
    r_so3 = u_m @ vt_m
    if float(np.linalg.det(r_so3)) < 0.0:
        u_m[:, -1] *= -1.0
        r_so3 = u_m @ vt_m
    tr = float(r_so3[0, 0] + r_so3[1, 1] + r_so3[2, 2])
    if tr > 0.0:
        s = math.sqrt(max(tr + 1.0, 1e-12)) * 2.0
        q_out = np.array(
            [
                (r_so3[2, 1] - r_so3[1, 2]) / s,
                (r_so3[0, 2] - r_so3[2, 0]) / s,
                (r_so3[1, 0] - r_so3[0, 1]) / s,
                0.25 * s,
            ],
            dtype=np.float64,
        )
    elif r_so3[0, 0] > r_so3[1, 1] and r_so3[0, 0] > r_so3[2, 2]:
        s = math.sqrt(max(1.0 + r_so3[0, 0] - r_so3[1, 1] - r_so3[2, 2], 1e-12)) * 2.0
        q_out = np.array(
            [
                0.25 * s,
                (r_so3[0, 1] + r_so3[1, 0]) / s,
                (r_so3[0, 2] + r_so3[2, 0]) / s,
                (r_so3[2, 1] - r_so3[1, 2]) / s,
            ],
            dtype=np.float64,
        )
    elif r_so3[1, 1] > r_so3[2, 2]:
        s = math.sqrt(max(1.0 + r_so3[1, 1] - r_so3[0, 0] - r_so3[2, 2], 1e-12)) * 2.0
        q_out = np.array(
            [
                (r_so3[0, 1] + r_so3[1, 0]) / s,
                0.25 * s,
                (r_so3[1, 2] + r_so3[2, 1]) / s,
                (r_so3[0, 2] - r_so3[2, 0]) / s,
            ],
            dtype=np.float64,
        )
    else:
        s = math.sqrt(max(1.0 + r_so3[2, 2] - r_so3[0, 0] - r_so3[1, 1], 1e-12)) * 2.0
        q_out = np.array(
            [
                (r_so3[0, 2] + r_so3[2, 0]) / s,
                (r_so3[1, 2] + r_so3[2, 1]) / s,
                0.25 * s,
                (r_so3[1, 0] - r_so3[0, 1]) / s,
            ],
            dtype=np.float64,
        )
    return _q_norm(q_out)


def _apply_armature_ancestors_to_rest(
    nodes: list[dict[str, object]],
    ancestors: list[int],
    root_j: int,
    rest_pos: np.ndarray,
    rest_rot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, float]:
    """Accumulate signed Armature scale, rotation, and reflection onto rest pose."""
    arm_lin3 = np.eye(3, dtype=np.float64)
    arm_scale_vec = np.ones(3, dtype=np.float64)
    arm_rot = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    has_matrix_ancestor = False
    for anc_id in reversed(ancestors):
        anc_nd = nodes[anc_id]
        if "matrix" in anc_nd:
            has_matrix_ancestor = True
            m_anc = np.asarray(anc_nd["matrix"], dtype=np.float64).reshape(4, 4).T
            arm_lin3 = arm_lin3 @ m_anc[:3, :3]
        else:
            r_anc = np.eye(3, dtype=np.float64)
            s_anc = np.ones(3, dtype=np.float64)
            if "rotation" in anc_nd:
                rq = _q_norm(np.asarray(anc_nd["rotation"], dtype=np.float64)[:4])
                r_anc = _quat_to_rot3(rq)
                arm_rot = _q_norm(_q_mul(arm_rot, rq))
            if "scale" in anc_nd:
                s_raw = np.asarray(anc_nd["scale"], dtype=np.float64)[:3]
                if bool(np.all(np.isfinite(s_raw))) and float(np.max(np.abs(s_raw))) > 1e-8:
                    s_anc = s_raw
                    arm_scale_vec = arm_scale_vec * s_anc
            arm_lin3 = arm_lin3 @ (r_anc * s_anc[None, :])

    det_lin = float(np.linalg.det(arm_lin3))
    arm_det_sign = -1.0 if det_lin < 0.0 else 1.0
    if has_matrix_ancestor:
        col_norms = np.linalg.norm(arm_lin3, axis=0)
        arm_scale_vec = np.where(col_norms > 1e-8, col_norms, 1.0)
        if arm_det_sign < 0.0:
            arm_scale_vec[0] = -arm_scale_vec[0]
        denom = np.where(np.abs(arm_scale_vec) > 1e-8, arm_scale_vec, 1.0)[None, :]
        arm_rot = _rot3_to_quat_xyzw(arm_lin3 / denom)
    elif arm_det_sign < 0.0:
        arm_rot = _q_norm(arm_rot)

    scale_mag = float(np.mean(np.abs(arm_scale_vec)))
    arm_scale = (scale_mag if scale_mag > 1e-6 else 1.0) * arm_det_sign

    rest_pos_f64 = rest_pos.astype(np.float64)
    if arm_det_sign < 0.0 or not np.allclose(arm_scale_vec, arm_scale_vec[0], rtol=1e-4, atol=1e-6):
        rest_pos_world = rest_pos_f64 * arm_scale_vec[None, :]
        rest_pos_world[root_j] = arm_lin3 @ rest_pos_f64[root_j]
        out_pos = rest_pos_world.astype(np.float32)
    else:
        out_pos = (rest_pos_f64 * abs(arm_scale)).astype(np.float32)
        out_pos[root_j] = _q_rot_vec(arm_rot, out_pos[root_j].astype(np.float64)).astype(np.float32)

    out_rot = rest_rot.copy()
    if arm_det_sign < 0.0:
        s_signs = np.where(arm_scale_vec < 0.0, -1.0, 1.0)
        q_root = out_rot[root_j].astype(np.float64)
        q_conj_refl = np.array(
            [
                arm_det_sign * s_signs[0] * q_root[0],
                arm_det_sign * s_signs[1] * q_root[1],
                arm_det_sign * s_signs[2] * q_root[2],
                q_root[3],
            ],
            dtype=np.float64,
        )
        out_rot[root_j] = _q_norm(_q_mul(arm_rot, q_conj_refl)).astype(np.float32)
    else:
        out_rot[root_j] = _q_norm(_q_mul(arm_rot, out_rot[root_j].astype(np.float64))).astype(
            np.float32
        )
    return out_pos, out_rot, arm_scale, arm_rot, arm_scale_vec, arm_det_sign
