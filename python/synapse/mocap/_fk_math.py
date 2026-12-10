# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Leaf quaternion & forward-kinematics math helpers (breaks ``mocap.{kinematics,motion_extract}`` cycle)."""

from __future__ import annotations

import math

import numpy as np


def _quat_axis_angle_xyzw(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    """Build unit quaternion ``(x, y, z, w)`` from axis and angle."""
    ax = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(ax))
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    u = ax / n
    half = 0.5 * float(angle_rad)
    s = math.sin(half)
    c = math.cos(half)
    return np.array([u[0] * s, u[1] * s, u[2] * s, c], dtype=np.float32)


def _quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product for ``(x, y, z, w)`` quaternions."""
    x1, y1, z1, w1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    x2, y2, z2, w2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def _quat_rotate_vec(q_xyzw: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3-vector *v* by unit quaternion ``(x, y, z, w)``."""
    qv = np.asarray(q_xyzw[:3], dtype=np.float64)
    qw = float(q_xyzw[3])
    vv = np.asarray(v, dtype=np.float64)
    t = 2.0 * np.cross(qv, vv)
    return vv + qw * t + np.cross(qv, t)


def forward_kinematics_positions(
    root_translations: np.ndarray,
    joint_rotations_xyzw: np.ndarray,
    parent_indices: list[int] | tuple[int, ...],
    rest_local_positions: np.ndarray,
) -> np.ndarray:
    """Compute world-space joint positions ``(T, J, 3)`` via forward kinematics."""
    rt = np.asarray(root_translations, dtype=np.float64)
    rots = np.asarray(joint_rotations_xyzw, dtype=np.float64)
    rest = np.asarray(rest_local_positions, dtype=np.float64)
    t_count, j_count, _ = rots.shape
    world_pos = np.zeros((t_count, j_count, 3), dtype=np.float64)
    world_rot = np.zeros((t_count, j_count, 4), dtype=np.float64)
    world_rot[..., 3] = 1.0

    for t in range(t_count):
        for j in range(j_count):
            p = int(parent_indices[j])
            q_loc = rots[t, j]
            q_norm = float(np.linalg.norm(q_loc))
            q_loc = (q_loc / q_norm) if q_norm > 1e-8 else np.array([0.0, 0.0, 0.0, 1.0])
            if p < 0:
                world_pos[t, j] = rt[t]
                world_rot[t, j] = q_loc
            else:
                world_pos[t, j] = world_pos[t, p] + _quat_rotate_vec(world_rot[t, p], rest[j])
                world_rot[t, j] = _quat_mul_xyzw(world_rot[t, p], q_loc)
    return world_pos.astype(np.float32)


def _infer_leg_joint_indices(name_to_idx: dict[str, int]) -> dict[str, int] | None:
    """Resolve pelvis and bilateral leg joint indices across SMPL22 / Humanoid65 / Mixamo naming."""

    def _pick(*cands: str) -> int | None:
        for c in cands:
            if c in name_to_idx:
                return name_to_idx[c]
            low = c.lower()
            for k, v in name_to_idx.items():
                if k.lower().endswith(low):
                    return v
        return None

    pelvis = _pick("pelvis", "hips")
    l_hip = _pick("left_hip", "thigh_l", "leftupleg")
    l_knee = _pick("left_knee", "shin_l", "leftleg")
    l_foot = _pick("left_ankle", "ankle_l", "leftfoot", "left_foot")
    r_hip = _pick("right_hip", "thigh_r", "rightupleg")
    r_knee = _pick("right_knee", "shin_r", "rightleg")
    r_foot = _pick("right_ankle", "ankle_r", "rightfoot", "right_foot")
    req = (pelvis, l_hip, l_knee, l_foot, r_hip, r_knee, r_foot)
    if any(v is None for v in req):
        return None
    keys = ("pelvis", "left_hip", "left_knee", "left_foot", "right_hip", "right_knee", "right_foot")
    out: dict[str, int] = {k: int(v) for k, v in zip(keys, req, strict=True) if v is not None}
    l_toe = _pick("left_foot", "toe_base_l", "lefttoebase")
    r_toe = _pick("right_foot", "toe_base_r", "righttoebase")
    if l_toe is not None and l_toe != out["left_foot"]:
        out["left_toe"] = int(l_toe)
    if r_toe is not None and r_toe != out["right_foot"]:
        out["right_toe"] = int(r_toe)
    return out


__all__ = [
    "_infer_leg_joint_indices",
    "_quat_axis_angle_xyzw",
    "_quat_mul_xyzw",
    "_quat_rotate_vec",
    "forward_kinematics_positions",
]
