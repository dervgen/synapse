"""Canonical AssetIR conversion & FMDB v3 (``FMD3``) mocap exporter (PLAN-0253 PR-253-04).

Converts ``synapse`` :class:`~synapse.mocap.retargeting.SkeletonRigSpec` and
:class:`~synapse.mocap.types.MocapKinematics` to canonical ``@aether//asset_ir`` JSON schemas
and exports deterministic ``.fmdb`` v3 binaries validated directly by
``fulgur::animation::MotionDatabaseMultiIndex``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bridge.fulgur_anim_bridge import (
    cook_fmdb_v3_corpus_via_fulgur,
    cook_fmdb_v3_via_fulgur,
    validate_fmdb_v3_via_fulgur,
)
from synapse.errors import ContractValidationError
from synapse.mocap.motion_extract import forward_kinematics_positions
from synapse.mocap.types import MocapKinematics

__all__ = [
    "RETARGET_CHAIN_MODE_FK_ROTATION",
    "RETARGET_CHAIN_MODE_FK_TRANSLATION_SCALE",
    "RETARGET_CHAIN_MODE_TWO_BONE_IK_CONTACT_LOCK",
    "animation_ir_to_mocap_kinematics",
    "build_retarget_profile_ir",
    "export_mocap_corpus_to_fmdb_v3",
    "export_mocap_to_fmdb_v3",
    "mocap_kinematics_to_animation_ir",
    "skeleton_rig_to_ir",
    "validate_fmdb_v3_file",
]


# Canonical aether::asset_ir::RetargetChainModeIR enum values (R253R-01).
RETARGET_CHAIN_MODE_FK_ROTATION: int = 0
RETARGET_CHAIN_MODE_FK_TRANSLATION_SCALE: int = 1
RETARGET_CHAIN_MODE_TWO_BONE_IK_CONTACT_LOCK: int = 2


def skeleton_rig_to_ir(rig: Any) -> dict[str, Any]:
    """Serialize :class:`SkeletonRigSpec` into canonical ``aether::asset_ir::SkeletonIR`` JSON."""
    bones: list[dict[str, Any]] = []
    rest_pos = np.asarray(rig.rest_local_positions, dtype=np.float64)
    rest_rot = np.asarray(rig.rest_local_rotations_xyzw, dtype=np.float64)
    for i, name in enumerate(rig.joint_names):
        p = rest_pos[i]
        q = rest_rot[i]
        norm = float(np.linalg.norm(q))
        q = q / norm if norm > 1e-08 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        bones.append(
            {
                "name": str(name),
                "parentIndex": int(rig.parent_indices[i]),
                "position": [float(p[0]), float(p[1]), float(p[2])],
                "rotation": [float(q[0]), float(q[1]), float(q[2]), float(q[3])],
                "scale": [1.0, 1.0, 1.0],
            }
        )
    return {
        "schemaVersion": 1,
        "bones": bones,
    }


def mocap_kinematics_to_animation_ir(
    kin: MocapKinematics,
    *,
    clip_name: str = "mocap_clip",
    looping: bool = False,
) -> dict[str, Any]:
    """Serialize :class:`MocapKinematics` into canonical ``aether::asset_ir::AnimationIR`` JSON."""
    fps = float(kin.fps) if kin.fps > 0.0 else 30.0
    t_count = int(kin.frame_count)
    if t_count < 2:
        raise ContractValidationError(
            "MocapKinematics must have at least 2 frames for AnimationIR."
        )
    timestamps = [float(f) / fps for f in range(t_count)]
    duration = timestamps[-1]

    rots = np.asarray(kin.joint_rotations_xyzw, dtype=np.float64)
    root_t = np.asarray(kin.root_translations, dtype=np.float64)
    rest_pos = np.asarray(kin.rest_local_positions, dtype=np.float64)
    channels: list[dict[str, Any]] = []

    for j, name in enumerate(kin.joint_names):
        # Translation channel: root uses animated root_translations, child bones preserve rest local pos.
        if j == 0:
            t_vals = root_t.reshape(-1).tolist()
        else:
            t_vals = np.broadcast_to(rest_pos[j], (t_count, 3)).reshape(-1).tolist()
        channels.append(
            {
                "targetBone": str(name),
                "property": "translation",
                "interpolation": 0,
                "timestamps": timestamps,
                "values": [float(v) for v in t_vals],
            }
        )
        # Rotation channel (XYZW normalized).
        q_seq = rots[:, j, :].copy()
        norms = np.linalg.norm(q_seq, axis=-1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        q_seq = q_seq / norms
        channels.append(
            {
                "targetBone": str(name),
                "property": "rotation",
                "interpolation": 0,
                "timestamps": timestamps,
                "values": [float(v) for v in q_seq.reshape(-1).tolist()],
            }
        )

    out_ir: dict[str, Any] = {
        "schemaVersion": 1,
        "name": str(clip_name),
        "duration": float(duration),
        "ticksPerSecond": float(fps),
        "looping": bool(looping),
        "channels": channels,
    }
    if kin.foot_contacts is not None:
        fc = np.asarray(kin.foot_contacts, dtype=np.float64)
        if fc.ndim == 2 and fc.shape[0] == t_count and fc.shape[1] >= 1:
            dt = 1.0 / fps
            limbs: list[list[dict[str, Any]]] = []
            for li in range(fc.shape[1]):
                intervals: list[dict[str, Any]] = []
                f = 0
                while f < t_count:
                    planted = bool(fc[f, li] >= 0.5)
                    start_f = f
                    while f < t_count and bool(fc[f, li] >= 0.5) == planted:
                        f += 1
                    t0 = float(start_f) * dt
                    t1 = min(float(f) * dt, duration)
                    if t1 > t0:
                        intervals.append(
                            {
                                "startTime": t0,
                                "endTime": t1,
                                "planted": planted,
                            }
                        )
                limbs.append(intervals)
            out_ir["contactTrack"] = {"limbs": limbs}
    return out_ir


def animation_ir_to_mocap_kinematics(
    anim_ir: dict[str, Any],
    target_rig: Any,
    *,
    fps: float = 30.0,
    foot_contacts: np.ndarray | None = None,
) -> MocapKinematics:
    """Reconstruct :class:`MocapKinematics` from canonical ``AnimationIR`` JSON returned by C++."""
    channels = anim_ir.get("channels", [])
    name_to_idx = {str(n): i for i, n in enumerate(target_rig.joint_names)}
    t_count = 0
    for ch in channels:
        ts = ch.get("timestamps", [])
        if len(ts) > t_count:
            t_count = len(ts)
    if t_count < 1:
        raise ContractValidationError("Retargeted AnimationIR contains zero keyframes.")

    tgt_j = len(target_rig.joint_names)
    rots = np.broadcast_to(
        np.asarray(target_rig.rest_local_rotations_xyzw, dtype=np.float32)[None, :, :],
        (t_count, tgt_j, 4),
    ).copy()
    root_t = np.broadcast_to(
        np.asarray(target_rig.rest_local_positions[0], dtype=np.float32)[None, :],
        (t_count, 3),
    ).copy()

    for ch in channels:
        bone = str(ch.get("targetBone", ""))
        prop = str(ch.get("property", ""))
        j_idx = name_to_idx.get(bone)
        if j_idx is None:
            continue
        vals = np.asarray(ch.get("values", []), dtype=np.float32)
        ts = ch.get("timestamps", [])
        n_keys = len(ts)
        if n_keys == 0:
            continue
        if prop == "rotation" and vals.size == n_keys * 4:
            q = vals.reshape(n_keys, 4)
            if n_keys == t_count:
                rots[:, j_idx, :] = q
            else:
                rots[:, j_idx, :] = q[0]
        elif prop == "translation" and j_idx == 0 and vals.size == n_keys * 3:
            p = vals.reshape(n_keys, 3)
            if n_keys == t_count:
                root_t[:, :] = p
            else:
                root_t[:, :] = p[0]

    parents = list(target_rig.parent_indices)
    world_pos = forward_kinematics_positions(
        root_t,
        rots,
        parents,
        target_rig.rest_local_positions,
    )
    if foot_contacts is None:
        fc = np.zeros((t_count, 2), dtype=np.float32)
    else:
        fc = np.asarray(foot_contacts, dtype=np.float32).copy()

    return MocapKinematics(
        frame_count=t_count,
        joint_names=list(target_rig.joint_names),
        joint_positions=world_pos,
        foot_contacts=fc,
        joint_rotations_xyzw=rots,
        root_translations=root_t,
        parent_indices=parents,
        rest_local_positions=np.asarray(target_rig.rest_local_positions, dtype=np.float32).copy(),
        fps=float(fps),
        skeleton_convention=str(target_rig.convention),
    )


def build_retarget_profile_ir(
    src_rig: Any,
    dst_rig: Any,
    *,
    mapped_pairs: dict[str, str],
    name: str = "synapse_retarget_profile",
    lock_foot_contacts: bool = True,
) -> dict[str, Any]:
    """Construct a validated ``RetargetProfileIR`` JSON dict from matched bone pairs."""
    if not mapped_pairs:
        raise ContractValidationError("Cannot build RetargetProfileIR with empty mapped_pairs.")

    src_pelvis = str(src_rig.joint_names[0])
    dst_pelvis = mapped_pairs.get(src_pelvis, str(dst_rig.joint_names[0]))

    used_src: set[str] = {src_pelvis}
    used_dst: set[str] = {dst_pelvis}
    chains: list[dict[str, Any]] = []

    def _try_add_chain(
        chain_id: str,
        src_candidates: list[str],
        *,
        mode: int,
        ik_weight: float = 0.0,
    ) -> None:
        s_bones: list[str] = []
        t_bones: list[str] = []
        for sb in src_candidates:
            tb = mapped_pairs.get(sb)
            if tb is None or sb in used_src or tb in used_dst:
                continue
            s_bones.append(sb)
            t_bones.append(tb)
            used_src.add(sb)
            used_dst.add(tb)
        if s_bones:
            effective_mode = mode
            effective_ik_weight = ik_weight
            if effective_mode == RETARGET_CHAIN_MODE_TWO_BONE_IK_CONTACT_LOCK and (
                len(s_bones) < 3 or len(t_bones) < 3
            ):
                # Two-bone IK requires at least 3 joints (hip, knee, ankle); partial rigs without
                # ankle/foot joints fall back cleanly to FK rotation while full 3-bone legs keep
                # mode = 2 (`R253R-01`).
                effective_mode = RETARGET_CHAIN_MODE_FK_ROTATION
                effective_ik_weight = 0.0
            chains.append(
                {
                    "chain_id": chain_id,
                    "source_bones": s_bones,
                    "target_bones": t_bones,
                    "mode": effective_mode,
                    "rotation_alpha": 1.0,
                    "translation_scale_override": 0.0,
                    "ik_contact_weight": effective_ik_weight,
                }
            )

    # Group standard anatomical chains first (legs use TwoBoneIkContactLock mode = 2, R253R-01).
    _try_add_chain(
        "spine",
        ["spine1", "spine2", "spine3", "neck", "head"],
        mode=RETARGET_CHAIN_MODE_FK_ROTATION,
    )
    _try_add_chain(
        "left_leg",
        ["left_hip", "left_knee", "left_ankle"],
        mode=RETARGET_CHAIN_MODE_TWO_BONE_IK_CONTACT_LOCK,
        ik_weight=1.0,
    )
    _try_add_chain(
        "right_leg",
        ["right_hip", "right_knee", "right_ankle"],
        mode=RETARGET_CHAIN_MODE_TWO_BONE_IK_CONTACT_LOCK,
        ik_weight=1.0,
    )
    _try_add_chain(
        "left_arm",
        ["left_collar", "left_shoulder", "left_elbow", "left_wrist"],
        mode=RETARGET_CHAIN_MODE_FK_ROTATION,
    )
    _try_add_chain(
        "right_arm",
        ["right_collar", "right_shoulder", "right_elbow", "right_wrist"],
        mode=RETARGET_CHAIN_MODE_FK_ROTATION,
    )

    # Include any remaining mapped bones as individual FK chains (preserving uniqueness).
    for sb, tb in mapped_pairs.items():
        if sb not in used_src and tb not in used_dst:
            used_src.add(sb)
            used_dst.add(tb)
            chains.append(
                {
                    "chain_id": f"fk_{sb}",
                    "source_bones": [sb],
                    "target_bones": [tb],
                    "mode": 0,
                    "rotation_alpha": 1.0,
                    "translation_scale_override": 0.0,
                    "ik_contact_weight": 0.0,
                }
            )

    if not chains:
        raise ContractValidationError(
            "RetargetProfileIR requires at least one non-pelvis bone chain."
        )

    return {
        "schema_version": 1,
        "name": str(name),
        "source_pelvis_bone": src_pelvis,
        "target_pelvis_bone": dst_pelvis,
        "lock_foot_contacts": bool(lock_foot_contacts),
        "chains": chains,
    }


def export_mocap_to_fmdb_v3(
    kin: MocapKinematics,
    rig: Any,
    output_path: Path | str,
    *,
    database_name: str = "mocap",
    sample_rate_hz: float = 30.0,
    clip_name: str = "mocap_clip",
) -> dict[str, Any]:
    """Export mocap kinematics to canonical ``.fmdb`` v3 (``FMD3``) and validate via ``fulgur``."""
    skel_ir = skeleton_rig_to_ir(rig)
    clip_ir = mocap_kinematics_to_animation_ir(kin, clip_name=clip_name)
    blob = cook_fmdb_v3_via_fulgur(
        skel_ir,
        clip_ir,
        database_name=database_name,
        sample_rate_hz=sample_rate_hz,
    )
    db_count, entry_count = validate_fmdb_v3_via_fulgur(blob)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(blob)
    return {
        "path": str(out_p),
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "database_count": db_count,
        "entry_count": entry_count,
        "magic": blob[:4].decode("ascii", errors="replace"),
    }


def validate_fmdb_v3_file(path: Path | str) -> tuple[int, int]:
    """Read an ``.fmdb`` v3 file from disk and validate through ``fulgur::MotionDatabaseMultiIndex``."""
    p = Path(path)
    if not p.is_file():
        raise ContractValidationError(f"FMDB v3 file not found: {p}")
    return validate_fmdb_v3_via_fulgur(p.read_bytes())


def export_mocap_corpus_to_fmdb_v3(
    clips: list[tuple[str, MocapKinematics]],
    rig: Any,
    output_path: Path | str,
    *,
    database_name: str = "cmu_corpus",
    sample_rate_hz: float = 30.0,
) -> dict[str, Any]:
    """Export a multi-clip mocap corpus into ONE unified canonical ``.fmdb`` v3 file (R253R-08)."""
    if not clips:
        raise ContractValidationError("export_mocap_corpus_to_fmdb_v3 requires >= 1 clip.")
    skel_ir = skeleton_rig_to_ir(rig)
    clip_irs = [mocap_kinematics_to_animation_ir(k, clip_name=name) for name, k in clips]
    blob = cook_fmdb_v3_corpus_via_fulgur(
        skel_ir,
        clip_irs,
        database_name=database_name,
        sample_rate_hz=sample_rate_hz,
    )
    db_count, entry_count = validate_fmdb_v3_via_fulgur(blob)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(blob)
    return {
        "path": str(out_p),
        "bytes": len(blob),
        "clip_count": len(clips),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "database_count": db_count,
        "entry_count": entry_count,
        "magic": blob[:4].decode("ascii", errors="replace"),
    }
