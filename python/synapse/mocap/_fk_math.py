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


def topological_joint_order(parent_indices: list[int] | tuple[int, ...]) -> list[int]:
    """Return a deterministic topological ordering of joints (parents before children).

    Preserves the original index order whenever ``parent_indices`` is already
    topological, and handles arbitrary out-of-order glTF/BVH hierarchies safely.
    """
    n = len(parent_indices)
    in_degree = [0] * n
    children: list[list[int]] = [[] for _ in range(n)]
    for j, p_raw in enumerate(parent_indices):
        p = int(p_raw)
        if 0 <= p < n and p != j:
            children[p].append(j)
            in_degree[j] += 1

    ready = [j for j in range(n) if in_degree[j] == 0]
    order: list[int] = []
    visited = [False] * n
    while ready:
        # Pick smallest original index among ready joints to preserve canonical order.
        ready.sort()
        curr = ready.pop(0)
        if visited[curr]:
            continue
        visited[curr] = True
        order.append(curr)
        for ch in children[curr]:
            in_degree[ch] -= 1
            if in_degree[ch] <= 0 and not visited[ch]:
                ready.append(ch)

    if len(order) < n:
        # Cycle fallback: append any remaining joints in deterministic index order.
        for j in range(n):
            if not visited[j]:
                order.append(j)
    return order


def forward_kinematics_positions(
    root_translations: np.ndarray,
    joint_rotations_xyzw: np.ndarray,
    parent_indices: list[int] | tuple[int, ...],
    rest_local_positions: np.ndarray,
) -> np.ndarray:
    """Compute world-space joint positions ``(T, J, 3)`` via topologically ordered FK."""
    rt = np.asarray(root_translations, dtype=np.float64)
    rots = np.asarray(joint_rotations_xyzw, dtype=np.float64)
    rest = np.asarray(rest_local_positions, dtype=np.float64)
    t_count, j_count, _ = rots.shape
    world_pos = np.zeros((t_count, j_count, 3), dtype=np.float64)
    world_rot = np.zeros((t_count, j_count, 4), dtype=np.float64)
    world_rot[..., 3] = 1.0
    topo_order = topological_joint_order(parent_indices)

    for t in range(t_count):
        for j in topo_order:
            p = int(parent_indices[j])
            q_loc = rots[t, j]
            q_norm = float(np.linalg.norm(q_loc))
            q_loc = (q_loc / q_norm) if q_norm > 1e-8 else np.array([0.0, 0.0, 0.0, 1.0])
            if p < 0 or p >= j_count or p == j:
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


def _extract_proper_rotation_so3(mat3: np.ndarray) -> np.ndarray:
    """Extract the closest proper SO(3) rotation (``det == +1``) via SVD polar decomposition."""
    m = np.asarray(mat3, dtype=np.float64).reshape(3, 3)
    if not bool(np.all(np.isfinite(m))):
        return np.eye(3, dtype=np.float64)
    u_m, _, vt_m = np.linalg.svd(m)
    rot = u_m @ vt_m
    if float(np.linalg.det(rot)) < 0.0:
        u_m[:, -1] *= -1.0
        rot = u_m @ vt_m
    return np.asarray(rot, dtype=np.float64)


def _mat3_to_q(m: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation (or linear) matrix to unit ``(x, y, z, w)`` quaternion (det-safe)."""
    m_arr = np.asarray(m, dtype=np.float64).reshape(3, 3)
    if (
        float(np.linalg.det(m_arr)) < 0.5
        or float(np.linalg.norm(m_arr.T @ m_arr - np.eye(3))) > 1e-4
    ):
        m_arr = _extract_proper_rotation_so3(m_arr)
    tr = float(m_arr[0, 0] + m_arr[1, 1] + m_arr[2, 2])
    if tr > 0.0:
        s = math.sqrt(max(tr + 1.0, 1e-12)) * 2.0
        q = np.array(
            [
                (m_arr[2, 1] - m_arr[1, 2]) / s,
                (m_arr[0, 2] - m_arr[2, 0]) / s,
                (m_arr[1, 0] - m_arr[0, 1]) / s,
                0.25 * s,
            ],
            dtype=np.float64,
        )
    elif m_arr[0, 0] > m_arr[1, 1] and m_arr[0, 0] > m_arr[2, 2]:
        s = math.sqrt(max(1.0 + m_arr[0, 0] - m_arr[1, 1] - m_arr[2, 2], 1e-12)) * 2.0
        q = np.array(
            [
                0.25 * s,
                (m_arr[0, 1] + m_arr[1, 0]) / s,
                (m_arr[0, 2] + m_arr[2, 0]) / s,
                (m_arr[2, 1] - m_arr[1, 2]) / s,
            ],
            dtype=np.float64,
        )
    elif m_arr[1, 1] > m_arr[2, 2]:
        s = math.sqrt(max(1.0 + m_arr[1, 1] - m_arr[0, 0] - m_arr[2, 2], 1e-12)) * 2.0
        q = np.array(
            [
                (m_arr[0, 1] + m_arr[1, 0]) / s,
                0.25 * s,
                (m_arr[1, 2] + m_arr[2, 1]) / s,
                (m_arr[0, 2] - m_arr[2, 0]) / s,
            ],
            dtype=np.float64,
        )
    else:
        s = math.sqrt(max(1.0 + m_arr[2, 2] - m_arr[0, 0] - m_arr[1, 1], 1e-12)) * 2.0
        q = np.array(
            [
                (m_arr[0, 2] + m_arr[2, 0]) / s,
                (m_arr[1, 2] + m_arr[2, 1]) / s,
                0.25 * s,
                (m_arr[1, 0] - m_arr[0, 1]) / s,
            ],
            dtype=np.float64,
        )
    n = float(np.linalg.norm(q))
    return (q / n) if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


__all__ = [
    "_extract_proper_rotation_so3",
    "_infer_leg_joint_indices",
    "_mat3_to_q",
    "_quat_axis_angle_xyzw",
    "_quat_mul_xyzw",
    "_quat_rotate_vec",
    "forward_kinematics_positions",
    "topological_joint_order",
]
