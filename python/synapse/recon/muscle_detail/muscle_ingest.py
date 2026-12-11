# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Dual-pose & monocular action-video ingestion with vectorized LBS residual stripping."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.mocap._fk_math import _quat_mul_xyzw, _quat_rotate_vec
from synapse.mocap.rig_spec import HUMANOID_SKELETON_SPEC
from synapse.recon.muscle_detail.contracts import TissueZoneId


@dataclass(frozen=True)
class PoseMeshObservation:
    """Single observed pose frame (dual-pose relaxed/flexed or action-video keyframe)."""

    pose_label: Literal["relaxed", "flexed", "video_frame"]
    frame_index: int
    vertices: np.ndarray  # (N, 3) meters
    faces: np.ndarray  # (M, 3) int32/int64
    joint_rotations_xyzw: np.ndarray  # (J, 4) local quaternions (x, y, z, w)
    root_translation: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    skin_joints: np.ndarray | None = None  # (N, K) int
    skin_weights: np.ndarray | None = None  # (N, K) float
    delit_uv_rgb: np.ndarray | None = None  # (H, W, 3) float32 in [0, 1]
    silhouette_mask: np.ndarray | None = None  # (H, W) bool/float


@dataclass(frozen=True)
class IngestedMuscleDataset:
    """Normalized observation bundle ready for fiber/RBF/tissue fitting and subdermal baking."""

    rest_vertices: np.ndarray  # (N, 3)
    faces: np.ndarray  # (M, 3)
    rest_joint_positions: np.ndarray  # (J, 3) world bind positions
    parent_indices: tuple[int, ...]
    relaxed_obs: PoseMeshObservation
    flexed_obs: PoseMeshObservation
    lbs_flexed_vertices: np.ndarray  # (N, 3) LBS(V_rest, q_flexed)
    lbs_residuals_flexed: np.ndarray  # (N, 3) delta_v = V_flexed - LBS(V_rest, q_flexed)
    joint_flexion_angles_rad: dict[int, float]
    video_frames: tuple[PoseMeshObservation, ...] = ()
    soft_tissue_trajectories: dict[TissueZoneId, np.ndarray] = field(default_factory=dict)
    fps: float = 30.0


def build_humanoid_rest_skeleton() -> tuple[np.ndarray, tuple[int, ...], np.ndarray]:
    """Compute world rest joint positions, parent indices, and local offsets for 65-bone spec."""
    n_joints = len(HUMANOID_SKELETON_SPEC)
    parents: list[int] = []
    local_offsets = np.zeros((n_joints, 3), dtype=np.float64)
    world_pos = np.zeros((n_joints, 3), dtype=np.float64)
    for j, (_name, p_idx, offset) in enumerate(HUMANOID_SKELETON_SPEC):
        parents.append(int(p_idx))
        local_offsets[j] = np.asarray(offset, dtype=np.float64)
        if p_idx < 0:
            world_pos[j] = local_offsets[j]
        else:
            world_pos[j] = world_pos[p_idx] + local_offsets[j]
    return world_pos, tuple(parents), local_offsets


def quat_geodesic_angle_rad(q_xyzw: np.ndarray) -> float:
    """Compute rotation angle (rad) from identity for an ``(x, y, z, w)`` quaternion."""
    q = np.asarray(q_xyzw, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        return 0.0
    w = abs(float(q[3]) / norm)
    return float(2.0 * math.acos(min(1.0, max(0.0, w))))


def _quats_xyzw_to_rotmats(quats: np.ndarray) -> np.ndarray:
    """Vectorized conversion of ``(J, 4)`` ``(x, y, z, w)`` quaternions to ``(J, 3, 3)`` matrices."""
    q = np.asarray(quats, dtype=np.float64)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-12, q / np.maximum(norms, 1e-12), np.array([0.0, 0.0, 0.0, 1.0]))
    x, y, z, w = safe[:, 0], safe[:, 1], safe[:, 2], safe[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    mats = np.empty((safe.shape[0], 3, 3), dtype=np.float64)
    mats[:, 0, 0] = 1.0 - 2.0 * (yy + zz)
    mats[:, 0, 1] = 2.0 * (xy - wz)
    mats[:, 0, 2] = 2.0 * (xz + wy)
    mats[:, 1, 0] = 2.0 * (xy + wz)
    mats[:, 1, 1] = 1.0 - 2.0 * (xx + zz)
    mats[:, 1, 2] = 2.0 * (yz - wx)
    mats[:, 2, 0] = 2.0 * (xz - wy)
    mats[:, 2, 1] = 2.0 * (yz + wx)
    mats[:, 2, 2] = 1.0 - 2.0 * (xx + yy)
    return mats


def _compute_fk_world_transforms(
    rest_local_offsets: np.ndarray,
    parent_indices: Sequence[int],
    joint_rotations_xyzw: np.ndarray,
    root_translation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world joint rotations ``(J, 3, 3)`` and positions ``(J, 3)`` for a single pose."""
    j_count = len(parent_indices)
    world_quats = np.zeros((j_count, 4), dtype=np.float64)
    world_quats[:, 3] = 1.0
    world_pos = np.zeros((j_count, 3), dtype=np.float64)
    rots = np.asarray(joint_rotations_xyzw, dtype=np.float64)
    rt = np.asarray(root_translation, dtype=np.float64).reshape(3)

    for j in range(j_count):
        p = int(parent_indices[j])
        q_loc = rots[j] if j < rots.shape[0] else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        q_norm = float(np.linalg.norm(q_loc))
        q_loc = (q_loc / q_norm) if q_norm > 1e-8 else np.array([0.0, 0.0, 0.0, 1.0])
        if p < 0:
            world_pos[j] = rest_local_offsets[j] + rt
            world_quats[j] = q_loc
        else:
            world_pos[j] = world_pos[p] + _quat_rotate_vec(world_quats[p], rest_local_offsets[j])
            world_quats[j] = _quat_mul_xyzw(world_quats[p], q_loc)

    return _quats_xyzw_to_rotmats(world_quats), world_pos


def compute_auto_skin_weights(
    rest_vertices: np.ndarray,
    rest_joint_positions: np.ndarray,
    *,
    k_nearest: int = 4,
    sigma_m: float = 0.12,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute smooth distance-based top-K LBS skinning indices & weights (vectorized)."""
    verts = np.asarray(rest_vertices, dtype=np.float64)
    joints = np.asarray(rest_joint_positions, dtype=np.float64)
    j_count = joints.shape[0]
    k = max(1, min(k_nearest, j_count))
    # (N, J) squared Euclidean distance matrix
    diff = verts[:, None, :] - joints[None, :, :]
    dist_sq = np.sum(diff * diff, axis=-1)
    idx = np.argpartition(dist_sq, kth=k - 1, axis=1)[:, :k]
    d_sel = np.take_along_axis(dist_sq, idx, axis=1)
    inv_2s2 = 1.0 / max(2.0 * sigma_m * sigma_m, 1e-6)
    logits = -d_sel * inv_2s2
    logits -= np.max(logits, axis=1, keepdims=True)
    w = np.exp(logits)
    w /= np.maximum(np.sum(w, axis=1, keepdims=True), 1e-12)
    return idx.astype(np.int64), w.astype(np.float64)


def compute_lbs_mesh(
    rest_vertices: np.ndarray,
    rest_joint_positions: np.ndarray,
    parent_indices: Sequence[int],
    joint_rotations_xyzw: np.ndarray,
    *,
    root_translation: np.ndarray | None = None,
    skin_joints: np.ndarray | None = None,
    skin_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Apply vectorized Linear Blend Skinning ``LBS(V_rest, q_t)`` (zero per-vertex Python loops)."""
    verts = np.asarray(rest_vertices, dtype=np.float64)
    joints_rest = np.asarray(rest_joint_positions, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ContractValidationError(
            f"rest_vertices must have shape (N, 3), got {verts.shape}.",
            agent_fix_hint="Supply rest_vertices with shape (N, 3).",
        )
    j_count = joints_rest.shape[0]
    if len(parent_indices) != j_count:
        raise ContractValidationError(
            f"parent_indices length ({len(parent_indices)}) != joint count ({j_count}).",
            agent_fix_hint="Align parent_indices with rest_joint_positions.",
        )

    local_offsets = np.zeros_like(joints_rest)
    for j, p in enumerate(parent_indices):
        local_offsets[j] = joints_rest[j] if p < 0 else (joints_rest[j] - joints_rest[p])

    rt = (
        np.zeros(3, dtype=np.float64)
        if root_translation is None
        else np.asarray(root_translation, dtype=np.float64).reshape(3)
    )
    rot_world, pos_world = _compute_fk_world_transforms(
        local_offsets, parent_indices, joint_rotations_xyzw, rt
    )

    # Relative bone transform from bind pose: v' = R_j @ (v - rest_j) + pos_world_j
    bone_t = pos_world - np.einsum("jik,jk->ji", rot_world, joints_rest)  # (J, 3)

    if skin_joints is None or skin_weights is None:
        sj, sw = compute_auto_skin_weights(verts, joints_rest)
    else:
        sj = np.asarray(skin_joints, dtype=np.int64)
        sw = np.asarray(skin_weights, dtype=np.float64)
        w_sum = np.sum(sw, axis=1, keepdims=True)
        sw = sw / np.maximum(w_sum, 1e-12)

    # Blend per-vertex 3x3 rotation and translation across K bone influences
    r_blend = np.einsum("nk,nkij->nij", sw, rot_world[sj])  # (N, 3, 3)
    t_blend = np.einsum("nk,nki->ni", sw, bone_t[sj])  # (N, 3)
    deformed = np.einsum("nij,nj->ni", r_blend, verts) + t_blend
    return np.asarray(deformed, dtype=np.float64)


def strip_lbs_residual(
    rest_vertices: np.ndarray,
    obs_vertices: np.ndarray,
    rest_joint_positions: np.ndarray,
    parent_indices: Sequence[int],
    joint_rotations_xyzw: np.ndarray,
    *,
    root_translation: np.ndarray | None = None,
    skin_joints: np.ndarray | None = None,
    skin_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute non-rigid residual ``delta_v = V_obs - LBS(V_rest, q_t)`` and LBS baseline."""
    obs = np.asarray(obs_vertices, dtype=np.float64)
    rest = np.asarray(rest_vertices, dtype=np.float64)
    if obs.shape != rest.shape:
        raise ContractValidationError(
            f"Observed mesh shape {obs.shape} != rest mesh shape {rest.shape}.",
            agent_fix_hint="Provide topology-matched relaxed/rest and flexed/observed vertices.",
        )
    lbs_v = compute_lbs_mesh(
        rest,
        rest_joint_positions,
        parent_indices,
        joint_rotations_xyzw,
        root_translation=root_translation,
        skin_joints=skin_joints,
        skin_weights=skin_weights,
    )
    delta_v = obs - lbs_v
    return delta_v.astype(np.float64), lbs_v.astype(np.float64)


def bin_video_keyframes(
    frames: Sequence[PoseMeshObservation],
    driver_joint_indices: Sequence[int],
    *,
    low_quantile: float = 0.25,
    high_quantile: float = 0.75,
) -> tuple[list[PoseMeshObservation], list[PoseMeshObservation]]:
    """Bin action-video keyframes into relaxed (low-flexion) vs peak-flexed buckets."""
    if not frames:
        raise ContractValidationError(
            "Cannot bin empty video frame sequence.",
            agent_fix_hint="Provide at least 2 PoseMeshObservation frames.",
        )
    if len(frames) == 1:
        return [frames[0]], [frames[0]]

    scores = np.zeros(len(frames), dtype=np.float64)
    for idx, frame in enumerate(frames):
        rots = np.asarray(frame.joint_rotations_xyzw, dtype=np.float64)
        total_ang = 0.0
        for j in driver_joint_indices:
            if 0 <= int(j) < rots.shape[0]:
                total_ang += quat_geodesic_angle_rad(rots[int(j)])
        scores[idx] = total_ang

    lo_thr = float(np.quantile(scores, low_quantile))
    hi_thr = float(np.quantile(scores, high_quantile))
    relaxed = [f for f, s in zip(frames, scores, strict=True) if s <= lo_thr]
    flexed = [f for f, s in zip(frames, scores, strict=True) if s >= hi_thr]
    if not relaxed:
        relaxed = [frames[int(np.argmin(scores))]]
    if not flexed:
        flexed = [frames[int(np.argmax(scores))]]
    return relaxed, flexed


def load_pose_mesh_file(
    path: str | Path,
    *,
    pose_label: Literal["relaxed", "flexed", "video_frame"] = "relaxed",
    frame_index: int = 0,
) -> PoseMeshObservation:
    """Load a ``PoseMeshObservation`` from ``.json`` or ``.npz`` (fail-closed exit 20 if missing)."""
    p = Path(path)
    if not p.is_file():
        raise AssetNotFoundError(
            f"Pose mesh input file not found: {p}",
            agent_fix_hint="Verify --relaxed / --flexed mesh path exists on disk.",
        )
    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as data:
            verts = np.asarray(data["vertices"], dtype=np.float64)
            faces = np.asarray(data["faces"], dtype=np.int64)
            rots = (
                np.asarray(data["joint_rotations_xyzw"], dtype=np.float64)
                if "joint_rotations_xyzw" in data
                else np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (len(HUMANOID_SKELETON_SPEC), 1))
            )
            rt = (
                np.asarray(data["root_translation"], dtype=np.float64)
                if "root_translation" in data
                else np.zeros(3, dtype=np.float64)
            )
            sj = np.asarray(data["skin_joints"], dtype=np.int64) if "skin_joints" in data else None
            sw = (
                np.asarray(data["skin_weights"], dtype=np.float64)
                if "skin_weights" in data
                else None
            )
            uv = (
                np.asarray(data["delit_uv_rgb"], dtype=np.float32)
                if "delit_uv_rgb" in data
                else None
            )
        return PoseMeshObservation(
            pose_label=pose_label,
            frame_index=frame_index,
            vertices=verts,
            faces=faces,
            joint_rotations_xyzw=rots,
            root_translation=rt,
            skin_joints=sj,
            skin_weights=sw,
            delit_uv_rgb=uv,
        )

    raw: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    verts = np.asarray(raw["vertices"], dtype=np.float64)
    faces = np.asarray(raw["faces"], dtype=np.int64)
    rots = (
        np.asarray(raw["joint_rotations_xyzw"], dtype=np.float64)
        if "joint_rotations_xyzw" in raw
        else np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (len(HUMANOID_SKELETON_SPEC), 1))
    )
    rt = np.asarray(raw.get("root_translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    return PoseMeshObservation(
        pose_label=pose_label,
        frame_index=frame_index,
        vertices=verts,
        faces=faces,
        joint_rotations_xyzw=rots,
        root_translation=rt,
    )


def ingest_dual_pose_observations(
    relaxed_obs: PoseMeshObservation,
    flexed_obs: PoseMeshObservation,
    *,
    rest_joint_positions: np.ndarray | None = None,
    parent_indices: Sequence[int] | None = None,
    soft_tissue_trajectories: dict[TissueZoneId, np.ndarray] | None = None,
    fps: float = 30.0,
) -> IngestedMuscleDataset:
    """Ingest relaxed + flexed pose pair and strip LBS rigid-skeleton motion."""
    if rest_joint_positions is None or parent_indices is None:
        default_pos, default_parents, _ = build_humanoid_rest_skeleton()
        j_pos = (
            default_pos
            if rest_joint_positions is None
            else np.asarray(rest_joint_positions, dtype=np.float64)
        )
        p_idx = default_parents if parent_indices is None else tuple(int(p) for p in parent_indices)
    else:
        j_pos = np.asarray(rest_joint_positions, dtype=np.float64)
        p_idx = tuple(int(p) for p in parent_indices)

    delta_v, lbs_v = strip_lbs_residual(
        relaxed_obs.vertices,
        flexed_obs.vertices,
        j_pos,
        p_idx,
        flexed_obs.joint_rotations_xyzw,
        root_translation=flexed_obs.root_translation,
        skin_joints=flexed_obs.skin_joints
        if flexed_obs.skin_joints is not None
        else relaxed_obs.skin_joints,
        skin_weights=flexed_obs.skin_weights
        if flexed_obs.skin_weights is not None
        else relaxed_obs.skin_weights,
    )
    angles: dict[int, float] = {}
    rots = np.asarray(flexed_obs.joint_rotations_xyzw, dtype=np.float64)
    for j in range(rots.shape[0]):
        angles[j] = quat_geodesic_angle_rad(rots[j])

    return IngestedMuscleDataset(
        rest_vertices=np.asarray(relaxed_obs.vertices, dtype=np.float64),
        faces=np.asarray(relaxed_obs.faces, dtype=np.int64),
        rest_joint_positions=j_pos,
        parent_indices=p_idx,
        relaxed_obs=relaxed_obs,
        flexed_obs=flexed_obs,
        lbs_flexed_vertices=lbs_v,
        lbs_residuals_flexed=delta_v,
        joint_flexion_angles_rad=angles,
        soft_tissue_trajectories=dict(soft_tissue_trajectories or {}),
        fps=float(fps),
    )


def ingest_action_video_observations(
    frames: Sequence[PoseMeshObservation],
    driver_joint_indices: Sequence[int],
    *,
    rest_joint_positions: np.ndarray | None = None,
    parent_indices: Sequence[int] | None = None,
    soft_tissue_trajectories: dict[TissueZoneId, np.ndarray] | None = None,
    fps: float = 30.0,
) -> IngestedMuscleDataset:
    """Ingest monocular action-video keyframes, bin relaxed vs peak-flexed, and strip LBS."""
    relaxed_bucket, flexed_bucket = bin_video_keyframes(frames, driver_joint_indices)
    # Pick minimum-flexion representative and peak-flexion representative
    relaxed_rep = relaxed_bucket[0]
    flexed_rep = flexed_bucket[-1]
    ds = ingest_dual_pose_observations(
        relaxed_rep,
        flexed_rep,
        rest_joint_positions=rest_joint_positions,
        parent_indices=parent_indices,
        soft_tissue_trajectories=soft_tissue_trajectories,
        fps=fps,
    )
    return IngestedMuscleDataset(
        rest_vertices=ds.rest_vertices,
        faces=ds.faces,
        rest_joint_positions=ds.rest_joint_positions,
        parent_indices=ds.parent_indices,
        relaxed_obs=ds.relaxed_obs,
        flexed_obs=ds.flexed_obs,
        lbs_flexed_vertices=ds.lbs_flexed_vertices,
        lbs_residuals_flexed=ds.lbs_residuals_flexed,
        joint_flexion_angles_rad=ds.joint_flexion_angles_rad,
        video_frames=tuple(frames),
        soft_tissue_trajectories=ds.soft_tissue_trajectories,
        fps=float(fps),
    )


__all__ = [
    "IngestedMuscleDataset",
    "PoseMeshObservation",
    "bin_video_keyframes",
    "build_humanoid_rest_skeleton",
    "compute_auto_skin_weights",
    "compute_lbs_mesh",
    "ingest_action_video_observations",
    "ingest_dual_pose_observations",
    "load_pose_mesh_file",
    "quat_geodesic_angle_rad",
    "strip_lbs_residual",
]
