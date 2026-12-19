"""Quaternion rotation recovery and foot contact detection helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from synapse.mocap._fk_math import _quat_mul_xyzw


def _quat_normalize_xyzw(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return arr / n


def _quat_conj_xyzw(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def _quat_from_two_vectors_xyzw(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Minimal-arc unit quaternion ``(x, y, z, w)`` rotating unit *v_from* onto *v_to*."""
    u = np.asarray(v_from, dtype=np.float64)
    v = np.asarray(v_to, dtype=np.float64)
    un = float(np.linalg.norm(u))
    vn = float(np.linalg.norm(v))
    if un < 1e-10 or vn < 1e-10:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    u = u / un
    v = v / vn
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 0.999999:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if dot < -0.999999:
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(u, ortho))) > 0.9:
            ortho = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        axis = np.cross(u, ortho)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        return np.array([axis[0], axis[1], axis[2], 0.0], dtype=np.float64)
    cross = np.cross(u, v)
    q = np.array([cross[0], cross[1], cross[2], 1.0 + dot], dtype=np.float64)
    return _quat_normalize_xyzw(q)


def recover_two_bone_local_rotations(
    orig_hip_pos: np.ndarray,
    orig_knee_pos: np.ndarray,
    orig_ankle_pos: np.ndarray,
    new_hip_pos: np.ndarray,
    new_knee_pos: np.ndarray,
    new_ankle_pos: np.ndarray,
    parent_world_rot_xyzw: np.ndarray,
    orig_hip_local_rot_xyzw: np.ndarray,
    orig_knee_local_rot_xyzw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Recover updated hip & knee local quaternions ``(x, y, z, w)`` matching IK positions.

    Applies minimal-arc world-space delta rotations so forward kinematics reproduces
    ``(new_knee_pos, new_ankle_pos)`` while preserving original limb axial twist.
    """
    p_w = _quat_normalize_xyzw(parent_world_rot_xyzw)
    q_h_loc = _quat_normalize_xyzw(orig_hip_local_rot_xyzw)
    q_k_loc = _quat_normalize_xyzw(orig_knee_local_rot_xyzw)

    w_hip_old = _quat_mul_xyzw(p_w, q_h_loc)
    w_knee_old = _quat_mul_xyzw(w_hip_old, q_k_loc)

    # 1. Thigh world delta: (orig_knee - orig_hip) -> (new_knee - new_hip)
    d_thigh = _quat_from_two_vectors_xyzw(
        np.asarray(orig_knee_pos, dtype=np.float64) - np.asarray(orig_hip_pos, dtype=np.float64),
        np.asarray(new_knee_pos, dtype=np.float64) - np.asarray(new_hip_pos, dtype=np.float64),
    )
    w_hip_new = _quat_normalize_xyzw(_quat_mul_xyzw(d_thigh, w_hip_old))
    q_hip_new = _quat_normalize_xyzw(_quat_mul_xyzw(_quat_conj_xyzw(p_w), w_hip_new))

    # 2. Shin vector after hip update, then world delta to (new_ankle - new_knee)
    orig_shin_vec = np.asarray(orig_ankle_pos, dtype=np.float64) - np.asarray(
        orig_knee_pos, dtype=np.float64
    )
    # Rotate orig_shin_vec by d_thigh to find where shin points before knee adjustment
    qv = d_thigh[:3]
    qw = float(d_thigh[3])
    t_vec = 2.0 * np.cross(qv, orig_shin_vec)
    shin_after_hip = orig_shin_vec + qw * t_vec + np.cross(qv, t_vec)

    d_shin = _quat_from_two_vectors_xyzw(
        shin_after_hip,
        np.asarray(new_ankle_pos, dtype=np.float64) - np.asarray(new_knee_pos, dtype=np.float64),
    )
    w_knee_after_hip = _quat_mul_xyzw(d_thigh, w_knee_old)
    w_knee_new = _quat_normalize_xyzw(_quat_mul_xyzw(d_shin, w_knee_after_hip))
    q_knee_new = _quat_normalize_xyzw(_quat_mul_xyzw(_quat_conj_xyzw(w_hip_new), w_knee_new))

    if float(np.dot(q_hip_new, q_h_loc)) < 0.0:
        q_hip_new = -q_hip_new
    if float(np.dot(q_knee_new, q_k_loc)) < 0.0:
        q_knee_new = -q_knee_new
    return q_hip_new.astype(np.float32), q_knee_new.astype(np.float32)


def detect_foot_contacts(
    skeleton_data: Any,
    *,
    fps: float = 24.0,
    height_threshold_m: float = 0.06,
    speed_threshold_m_s: float = 0.15,
) -> np.ndarray:
    """Detect real per-frame ``(T, 2)`` left/right foot contacts from foot height + speed."""
    if isinstance(skeleton_data, dict):
        raw_pos = skeleton_data.get("joint_positions")
        j_indices = skeleton_data.get("joint_indices") or {}
        joint_names = skeleton_data.get("joint_names") or []
    else:
        raw_pos = getattr(skeleton_data, "joint_positions", skeleton_data)
        j_indices = getattr(skeleton_data, "joint_indices", None) or {}
        joint_names = getattr(skeleton_data, "joint_names", None) or []

    pos = np.asarray(raw_pos, dtype=np.float64)
    if pos.ndim != 3 or pos.shape[0] == 0 or pos.shape[1] == 0:
        return np.zeros((0, 2), dtype=np.float32)

    num_t, num_j, _ = pos.shape
    l_idx: int | None = None
    r_idx: int | None = None

    if isinstance(j_indices, dict):
        for k in ("left_ankle", "left_foot", "l_foot", "l_ankle"):
            if k in j_indices:
                l_idx = int(j_indices[k])
                break
        for k in ("right_ankle", "right_foot", "r_foot", "r_ankle"):
            if k in j_indices:
                r_idx = int(j_indices[k])
                break

    if (l_idx is None or r_idx is None) and joint_names:
        for idx, name in enumerate(joint_names):
            low = str(name).lower()
            if (
                l_idx is None
                and ("foot" in low or "ankle" in low)
                and ("left" in low or low.startswith("l_"))
            ):
                l_idx = idx
            elif (
                r_idx is None
                and ("foot" in low or "ankle" in low)
                and ("right" in low or low.startswith("r_"))
            ):
                r_idx = idx

    if l_idx is None or r_idx is None:
        if num_j >= 12:
            l_idx = l_idx if l_idx is not None else 10
            r_idx = r_idx if r_idx is not None else 11
        elif num_j >= 2:
            y_means = np.mean(pos[:, :, 1], axis=0)
            lowest = np.argsort(y_means)[:2]
            l_idx = int(lowest[0])
            r_idx = int(lowest[1])
        else:
            l_idx = 0
            r_idx = 0

    l_idx = max(0, min(num_j - 1, l_idx))
    r_idx = max(0, min(num_j - 1, r_idx))
    feet = np.stack([pos[:, l_idx, :], pos[:, r_idx, :]], axis=1)  # (T, 2, 3)

    ground_y = float(np.percentile(feet[:, :, 1], 5.0))
    heights = feet[:, :, 1] - ground_y

    dt = 1.0 / max(float(fps), 1e-6)
    speeds = np.zeros((num_t, 2), dtype=np.float64)
    if num_t >= 2:
        vel = np.linalg.norm(feet[1:] - feet[:-1], axis=-1) / dt
        speeds[1:] = vel
        speeds[0] = vel[0]

    contacts: np.ndarray = (
        (heights <= float(height_threshold_m)) & (speeds <= float(speed_threshold_m_s))
    ).astype(np.float32)
    return contacts
