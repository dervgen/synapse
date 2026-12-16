"""Cross-topology 3D skeleton retargeting, SO(3) dynamics polish, and GLB rig introspection.

Maps world-grounded motion capture skeletons (SMPL-22 / SMPL-X / MHR) onto target
production rigs (DervGen 65-bone ``HUMANOID_SKELETON_SPEC``, Mixamo 49/65-bone Hero
characters, or any rigged ``.glb``) using coordinate-frame-invariant global rotational
deltas, leg-length proportion root scaling, zero-phase SO(3) tangent smoothing, and
post-retarget zero-slip foot IK rotation recovery.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.io.glb import parse_glb_chunks
from synapse.mocap.kinematics import apply_zero_slip_ik_with_rotations
from synapse.mocap.motion_extract import forward_kinematics_positions
from synapse.mocap.rig_spec import HUMANOID_SKELETON_SPEC
from synapse.mocap.types import MocapKinematics


@dataclass(frozen=True)
class SkeletonRigSpec:
    """Rest-pose hierarchical skeleton specification extracted from a rig or GLB."""

    convention: str
    joint_names: tuple[str, ...]
    parent_indices: tuple[int, ...]
    rest_local_positions: np.ndarray  # (J, 3) float32 in world-scale metres
    rest_local_rotations_xyzw: np.ndarray  # (J, 4) float32
    node_indices: tuple[int, ...] = ()  # Optional glTF node indices per joint
    armature_scale: float = 1.0  # Uniform scale of non-joint ancestor Armature node(s)
    armature_rotation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True)
class RetargetConfig:
    """Configuration for cross-topology skeleton retargeting and dynamics polish."""

    scale_root_by_leg_ratio: bool = True
    ground_align_floor_y: float = 0.0
    smooth_sigma_frames: float = 1.0
    max_angular_velocity_rad_s: float = 18.0
    apply_zero_slip_ik: bool = True
    strict_slip_gate: bool = False
    max_foot_slide_cm: float = 0.5


RetargetProfileName = Literal["standard", "boxing", "martial_arts", "taichi"]

RETARGET_PROFILES: dict[RetargetProfileName, dict[str, Any]] = {
    "standard": {
        "smooth_sigma_frames": 1.0,
        "max_angular_velocity_rad_s": 18.0,
        "apply_zero_slip_ik": True,
    },
    "boxing": {
        "smooth_sigma_frames": 0.45,
        "max_angular_velocity_rad_s": 34.0,
        "apply_zero_slip_ik": True,
    },
    "martial_arts": {
        "smooth_sigma_frames": 0.5,
        "max_angular_velocity_rad_s": 36.0,
        "apply_zero_slip_ik": True,
    },
    "taichi": {
        "smooth_sigma_frames": 1.6,
        "max_angular_velocity_rad_s": 12.0,
        "apply_zero_slip_ik": True,
    },
}


def build_retarget_config(
    profile: RetargetProfileName = "standard",
    **overrides: Any,
) -> RetargetConfig:
    """Construct a dynamics-tuned :class:`RetargetConfig` for *profile*."""
    params = dict(RETARGET_PROFILES[profile])
    params.update(overrides)
    return RetargetConfig(**params)


@dataclass
class RetargetResult:
    """Result of retargeting source motion onto a target skeleton rig."""

    kinematics: MocapKinematics
    target_rig: SkeletonRigSpec
    mapped_joint_pairs: dict[str, str] = field(default_factory=dict)
    leg_scale_ratio: float = 1.0
    max_bone_length_drift_m: float = 0.0
    telemetry: dict[str, Any] = field(default_factory=dict)


# Canonical alias groups mapping SMPL-22 joint names to normalized tokens across
# DervGen 65-bone, Mixamo (mixamorig:*), Humanoid17, and standard DCC skeletons.
SMPL22_CANONICAL_ALIASES: dict[str, tuple[str, ...]] = {
    "pelvis": ("pelvis", "hips", "root", "bip01pelvis"),
    "spine1": ("spine01", "spine", "torso"),
    "spine2": ("spine02", "spine1"),
    "spine3": ("spine03", "spine2", "chest", "upperchest"),
    "neck": ("neck", "neck01"),
    "head": ("head",),
    "left_collar": ("claviclel", "leftshoulder", "lclavicle"),
    "right_collar": ("clavicler", "rightshoulder", "rclavicle"),
    "left_shoulder": ("upperarml", "leftarm", "leftupperarm", "lupperarm"),
    "right_shoulder": ("upperarmr", "rightarm", "rightupperarm", "rupperarm"),
    "left_elbow": ("forearml", "leftforearm", "leftlowerarm", "lforearm"),
    "right_elbow": ("forearmr", "rightforearm", "rightlowerarm", "rforearm"),
    "left_wrist": ("handl", "lefthand", "lhand"),
    "right_wrist": ("handr", "righthand", "rhand"),
    "left_hip": ("thighl", "leftupleg", "leftupperleg", "leftthigh", "lthigh"),
    "right_hip": ("thighr", "rightupleg", "rightupperleg", "rightthigh", "rthigh"),
    "left_knee": ("shinl", "leftleg", "leftlowerleg", "calfl", "leftshin", "lshin"),
    "right_knee": ("shinr", "rightleg", "rightlowerleg", "calfr", "rightshin", "rshin"),
    "left_ankle": ("anklel", "leftfoot", "footl", "lfoot"),
    "right_ankle": ("ankler", "rightfoot", "footr", "rfoot"),
    "left_foot": ("toebasel", "lefttoebase", "balll", "ltoebase"),
    "right_foot": ("toebaser", "righttoebase", "ballr", "rtoebase"),
}


def normalize_bone_name(raw_name: str) -> str:
    """Strip common DCC prefixes (``mixamorig:``, ``Bip01_``) and lowercase alphanumeric."""
    s = raw_name.strip()
    if ":" in s:
        s = s.rsplit(":", 1)[-1]
    for prefix in ("mixamorig_", "mixamorig", "bip01_", "bip01"):
        if s.lower().startswith(prefix) and len(s) > len(prefix):
            s = s[len(prefix) :]
            break
    return "".join(ch for ch in s.lower() if ch.isalnum())


def build_humanoid65_rig_spec() -> SkeletonRigSpec:
    """Return the canonical DervGen 65-bone :class:`SkeletonRigSpec`."""
    names = tuple(name for name, _, _ in HUMANOID_SKELETON_SPEC)
    parents = tuple(int(p) for _, p, _ in HUMANOID_SKELETON_SPEC)
    pos = np.asarray([p for _, _, p in HUMANOID_SKELETON_SPEC], dtype=np.float32)
    rots = np.zeros((len(names), 4), dtype=np.float32)
    rots[:, 3] = 1.0
    return SkeletonRigSpec(
        convention="humanoid65",
        joint_names=names,
        parent_indices=parents,
        rest_local_positions=pos,
        rest_local_rotations_xyzw=rots,
    )


def extract_glb_skeleton_spec(glb_path: str | Path) -> SkeletonRigSpec:
    """Parse rest-pose skeleton hierarchy directly from a binary glTF 2.0 ``.glb`` file."""
    p = Path(glb_path)
    if not p.is_file():
        raise AssetNotFoundError(
            f"GLB asset not found: {p}",
            agent_fix_hint="Provide a valid rigged .glb character file.",
        )
    doc, _ = parse_glb_chunks(p)

    skins = doc.get("skins") or []
    nodes = doc.get("nodes") or []
    if not skins:
        raise ContractValidationError(
            f"GLB asset '{p.name}' contains no glTF skin / skeleton.",
            agent_fix_hint="Select a rigged character GLB (e.g. Michelle.glb, Soldier.glb, or Hero GLB).",
        )
    skin = skins[0]
    joint_node_ids: list[int] = [int(j) for j in skin.get("joints") or []]
    if not joint_node_ids:
        raise ContractValidationError(f"GLB skin[0] in '{p.name}' has zero joints.")

    # Build node -> parent map from glTF scene node children lists
    node_parent: dict[int, int] = {}
    for n_idx, nd in enumerate(nodes):
        for child_id in nd.get("children") or []:
            node_parent[int(child_id)] = n_idx

    node_to_joint = {nid: j_idx for j_idx, nid in enumerate(joint_node_ids)}
    names: list[str] = []
    parents: list[int] = []
    rest_pos = np.zeros((len(joint_node_ids), 3), dtype=np.float32)
    rest_rot = np.zeros((len(joint_node_ids), 4), dtype=np.float32)
    rest_rot[:, 3] = 1.0

    for j_idx, nid in enumerate(joint_node_ids):
        nd = nodes[nid]
        names.append(str(nd.get("name") or f"joint_{j_idx:02d}"))
        # Walk up node parents until we hit another joint in the skin or root
        p_nid = node_parent.get(nid, -1)
        p_j = -1
        steps = 0
        while p_nid >= 0 and steps < 64:
            if p_nid in node_to_joint:
                p_j = node_to_joint[p_nid]
                break
            p_nid = node_parent.get(p_nid, -1)
            steps += 1
        parents.append(p_j)

        if "translation" in nd:
            rest_pos[j_idx] = np.asarray(nd["translation"], dtype=np.float32)[:3]
        elif "matrix" in nd:
            mat = np.asarray(nd["matrix"], dtype=np.float32).reshape(4, 4)
            rest_pos[j_idx] = mat[3, :3]
        if "rotation" in nd:
            q = np.asarray(nd["rotation"], dtype=np.float32)[:4]
            qn = float(np.linalg.norm(q))
            rest_rot[j_idx] = (
                (q / qn) if qn > 1e-8 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            )

    # Accumulate uniform scale & rotation from non-joint ancestor Armature nodes (e.g. Mixamo 0.01 cm->m & -90deg X)
    root_j = next((i for i, p_i in enumerate(parents) if p_i < 0), 0)
    ancestors: list[int] = []
    cur_anc = node_parent.get(joint_node_ids[root_j], -1)
    steps = 0
    while cur_anc >= 0 and steps < 64:
        ancestors.append(cur_anc)
        cur_anc = node_parent.get(cur_anc, -1)
        steps += 1
    arm_scale = 1.0
    arm_rot = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    for anc_id in reversed(ancestors):
        anc_nd = nodes[anc_id]
        if "scale" in anc_nd:
            s_vec = np.asarray(anc_nd["scale"], dtype=np.float64)[:3]
            s_mean = float(np.mean(np.abs(s_vec)))
            if s_mean > 1e-6:
                arm_scale *= s_mean
        if "rotation" in anc_nd:
            rq = _q_norm(np.asarray(anc_nd["rotation"], dtype=np.float64)[:4])
            arm_rot = _q_norm(_q_mul(arm_rot, rq))

    # Convert rest_local_positions into world metres and rotate root rest offset into Y-up world space
    rest_pos = (rest_pos * np.float32(arm_scale)).astype(np.float32)
    # Apply armature rotation to root joint rest orientation & root rest position
    # so retargeting & Zero-Slip IK operate purely in Y-up world metres.
    r_qv = arm_rot[:3]
    r_qw = float(arm_rot[3])
    rp_v = rest_pos[root_j].astype(np.float64)
    t_tmp = 2.0 * np.cross(r_qv, rp_v)
    rest_pos[root_j] = (rp_v + r_qw * t_tmp + np.cross(r_qv, t_tmp)).astype(np.float32)
    rest_rot[root_j] = _q_norm(_q_mul(arm_rot, rest_rot[root_j].astype(np.float64))).astype(
        np.float32
    )

    is_mixamo = any("mixamorig" in n.lower() for n in names)
    conv = f"mixamo{len(names)}" if is_mixamo else f"glb_rig_{len(names)}"
    return SkeletonRigSpec(
        convention=conv,
        joint_names=tuple(names),
        parent_indices=tuple(parents),
        rest_local_positions=rest_pos,
        rest_local_rotations_xyzw=rest_rot,
        node_indices=tuple(joint_node_ids),
        armature_scale=float(arm_scale),
        armature_rotation_xyzw=(
            float(arm_rot[0]),
            float(arm_rot[1]),
            float(arm_rot[2]),
            float(arm_rot[3]),
        ),
    )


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


def _estimate_rest_forward_yaw(
    joint_names: list[str] | tuple[str, ...],
    parent_indices: list[int] | tuple[int, ...],
    rest_local_positions: np.ndarray,
    rest_local_rotations_xyzw: np.ndarray | None = None,
) -> float | None:
    """Estimate character rest-pose horizontal forward yaw (radians; ``+Z`` = 0, ``-Z`` = ±pi).

    Uses bilateral ``(left - right) x +Y`` from hips and shoulders in Y-up world rest space
    so retargeting automatically aligns rigs whose bind pose faces ``-Z`` (e.g. Mixamo
    ``Soldier.glb``) or ``±X`` onto canonical ``+Z`` SMPL source space.
    """
    norm_map = {normalize_bone_name(n): i for i, n in enumerate(joint_names)}

    def _find(canon_key: str) -> int | None:
        cands = (normalize_bone_name(canon_key), *SMPL22_CANONICAL_ALIASES[canon_key])
        for al in cands:
            if al in norm_map:
                return norm_map[al]
        return None

    w_pos = _compute_world_rest_positions(
        parent_indices, rest_local_positions, rest_local_rotations_xyzw
    )
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    fwd_accum = np.zeros(3, dtype=np.float64)
    pair_count = 0
    for left_k, right_k in (("left_hip", "right_hip"), ("left_shoulder", "right_shoulder")):
        il = _find(left_k)
        ir = _find(right_k)
        if il is None or ir is None:
            continue
        v_left = w_pos[il] - w_pos[ir]
        v_left[1] = 0.0
        n_left = float(np.linalg.norm(v_left))
        if n_left > 0.04:
            fwd_i = np.cross(v_left / n_left, up)
            fwd_i[1] = 0.0
            n_fwd = float(np.linalg.norm(fwd_i))
            if n_fwd > 1e-4:
                fwd_accum += fwd_i / n_fwd
                pair_count += 1
    if pair_count == 0:
        return None
    n_tot = float(np.linalg.norm(fwd_accum))
    if n_tot < 1e-4:
        return None
    fwd = fwd_accum / n_tot
    return float(math.atan2(float(fwd[0]), float(fwd[2])))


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


def _build_source_to_target_map(
    src_names: list[str],
    tgt_names: tuple[str, ...],
) -> dict[int, int]:
    """Match target joint index -> source joint index using canonical alias tables."""
    src_norm_to_idx = {normalize_bone_name(n): i for i, n in enumerate(src_names)}
    tgt_norm_to_idx = {normalize_bone_name(n): i for i, n in enumerate(tgt_names)}

    tgt_to_src: dict[int, int] = {}
    # 1. Exact normalized match
    for norm_t, t_idx in tgt_norm_to_idx.items():
        if norm_t in src_norm_to_idx:
            tgt_to_src[t_idx] = src_norm_to_idx[norm_t]

    # 2. Canonical SMPL-22 alias match (handles Mixamo / DervGen 65-bone / Humanoid17)
    for canonical_src, aliases in SMPL22_CANONICAL_ALIASES.items():
        s_idx = src_norm_to_idx.get(normalize_bone_name(canonical_src))
        if s_idx is None:
            for al in aliases:
                if al in src_norm_to_idx:
                    s_idx = src_norm_to_idx[al]
                    break
        if s_idx is None:
            continue
        for al in aliases:
            t_match = tgt_norm_to_idx.get(al)
            if t_match is not None and t_match not in tgt_to_src:
                tgt_to_src[t_match] = s_idx
                break

    # Ensure root maps to root if unmatched
    if 0 not in tgt_to_src and len(src_names) > 0:
        tgt_to_src[0] = 0
    return tgt_to_src


def _estimate_leg_length(
    joint_names: list[str] | tuple[str, ...],
    parent_indices: list[int] | tuple[int, ...],
    rest_local_positions: np.ndarray,
    rest_local_rotations_xyzw: np.ndarray | None = None,
) -> float:
    """Estimate nominal single-leg length (hip->knee + knee->ankle) in metres."""
    norm_map = {normalize_bone_name(n): i for i, n in enumerate(joint_names)}

    def _find(canon_key: str) -> int | None:
        cands = (normalize_bone_name(canon_key), *SMPL22_CANONICAL_ALIASES[canon_key])
        for al in cands:
            if al in norm_map:
                return norm_map[al]
        return None

    w_pos = _compute_world_rest_positions(
        parent_indices, rest_local_positions, rest_local_rotations_xyzw
    )

    lengths: list[float] = []
    for hip_k, knee_k, ankle_k in (
        ("left_hip", "left_knee", "left_ankle"),
        ("right_hip", "right_knee", "right_ankle"),
    ):
        ih = _find(hip_k)
        ik = _find(knee_k)
        ia = _find(ankle_k)
        if ih is not None and ik is not None and ia is not None:
            l1 = float(np.linalg.norm(w_pos[ik] - w_pos[ih]))
            l2 = float(np.linalg.norm(w_pos[ia] - w_pos[ik]))
            if l1 + l2 > 0.15:
                lengths.append(l1 + l2)
    return float(np.mean(lengths)) if lengths else 0.81


def retarget_motion_to_rig(
    source: MocapKinematics,
    target_rig: SkeletonRigSpec,
    *,
    config: RetargetConfig | None = None,
    backend: Literal["fulgur", "python_oracle"] = "fulgur",
) -> RetargetResult:
    """Retarget a source :class:`MocapKinematics` sequence onto *target_rig*.

    Defaults to canonical C++ ``fulgur::ProfileIKRetargeter`` (``backend="fulgur"``,
    ``RFC 0147 DEC-0147-01`` / ``PLAN-0260 PR-260-02`` / ``NEG-260-01``), which fails closed
    with :class:`BackendUnavailableError` when ``libfulgur_anim_c`` is unavailable rather than
    silently falling back to ``python_oracle``. ``backend="python_oracle"`` is retained strictly
    as an explicit offline reference oracle for unit tests.
    """
    cfg = config or RetargetConfig()
    if backend == "fulgur":
        return retarget_motion_with_fulgur_profile(
            source,
            target_rig,
            lock_foot_contacts=cfg.apply_zero_slip_ik,
        )
    if backend != "python_oracle":
        raise ContractValidationError(
            f"Unsupported retarget backend {backend!r}; expected 'fulgur' or 'python_oracle'.",
            agent_fix_hint="Use default backend='fulgur' for production or explicit 'python_oracle' in reference tests.",
        )
    if source.joint_rotations_xyzw is None:
        raise ContractValidationError(
            "Source MocapKinematics lacks joint_rotations_xyzw required for retargeting.",
            agent_fix_hint="Run extract_video_motion() with a backend producing local joint quaternions.",
        )

    src_rots = np.asarray(source.joint_rotations_xyzw, dtype=np.float64)
    t_count, src_j, _ = src_rots.shape
    src_parents = (
        list(source.parent_indices)
        if len(source.parent_indices) == src_j
        else [-1, *list(range(src_j - 1))]
    )
    src_rest_rot = np.zeros((src_j, 4), dtype=np.float64)
    src_rest_rot[:, 3] = 1.0
    src_w_rest = _compute_world_rest_rotations(src_parents, src_rest_rot)

    tgt_j = len(target_rig.joint_names)
    tgt_parents = list(target_rig.parent_indices)
    tgt_w_rest = _compute_world_rest_rotations(tgt_parents, target_rig.rest_local_rotations_xyzw)

    # Align target rest-pose facing yaw onto source rest-pose facing yaw (+Z for SMPL-22).
    # Without this canonical alignment, rigs whose rest pose faces -Z (e.g. Soldier.glb)
    # experience 180-deg yaw inversion and overhead arm flips when applying SMPL world deltas.
    src_rest_yaw = (
        _estimate_rest_forward_yaw(
            source.joint_names, src_parents, source.rest_local_positions, src_rest_rot
        )
        if source.rest_local_positions is not None
        else 0.0
    )
    tgt_rest_yaw = _estimate_rest_forward_yaw(
        target_rig.joint_names,
        tgt_parents,
        target_rig.rest_local_positions,
        target_rig.rest_local_rotations_xyzw,
    )
    align_yaw = (
        math.atan2(
            math.sin((src_rest_yaw if src_rest_yaw is not None else 0.0) - tgt_rest_yaw),
            math.cos((src_rest_yaw if src_rest_yaw is not None else 0.0) - tgt_rest_yaw),
        )
        if tgt_rest_yaw is not None
        else 0.0
    )
    q_align_inv = (
        _quat_yaw_xyzw(align_yaw)
        if abs(align_yaw) > 1e-4
        else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    )
    tgt_w_rest_aligned = _q_norm(_q_mul(q_align_inv[None, :], tgt_w_rest))

    tgt_to_src = _build_source_to_target_map(source.joint_names, target_rig.joint_names)
    mapped_names = {
        target_rig.joint_names[t_i]: source.joint_names[s_i] for t_i, s_i in tgt_to_src.items()
    }

    # Compute source world rotational deltas per frame: delta_W_src[t, j] = W_src(t, j) * W_src_rest(j)^-1
    src_w_rot = np.zeros((t_count, src_j, 4), dtype=np.float64)
    src_w_rot[..., 3] = 1.0
    for f in range(t_count):
        for j in range(src_j):
            p = src_parents[j]
            ql = _q_norm(src_rots[f, j])
            src_w_rot[f, j] = ql if p < 0 else _q_norm(_q_mul(src_w_rot[f, p], ql))
    src_delta_w = _q_norm(_q_mul(src_w_rot, _q_conj(src_w_rest)[None, :, :]))

    # Transfer deltas to target rig world rotations, then convert to target local rotations
    tgt_w_rot = np.zeros((t_count, tgt_j, 4), dtype=np.float64)
    tgt_local_rot = np.zeros((t_count, tgt_j, 4), dtype=np.float64)

    # Topological order via iterative parent depth
    order = sorted(range(tgt_j), key=lambda idx: _joint_depth(idx, tgt_parents))
    for f in range(t_count):
        tgt_delta_by_j = np.zeros((tgt_j, 4), dtype=np.float64)
        tgt_delta_by_j[:, 3] = 1.0
        for j in order:
            p = tgt_parents[j]
            if j in tgt_to_src:
                delta_w = src_delta_w[f, tgt_to_src[j]]
            elif p >= 0:
                delta_w = tgt_delta_by_j[p]
            else:
                delta_w = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            tgt_delta_by_j[j] = delta_w
            tgt_w_rot[f, j] = _q_norm(_q_mul(delta_w, tgt_w_rest_aligned[j]))
            if p < 0:
                tgt_local_rot[f, j] = tgt_w_rot[f, j]
            else:
                tgt_local_rot[f, j] = _q_norm(_q_mul(_q_conj(tgt_w_rot[f, p]), tgt_w_rot[f, j]))

    # Enforce hemisphere continuity + zero-phase SO(3) dynamics polish
    polished_rots = smooth_so3_rotations_zero_phase(
        tgt_local_rot,
        fps=float(source.fps),
        sigma_frames=float(cfg.smooth_sigma_frames),
        max_angular_velocity_rad_s=float(cfg.max_angular_velocity_rad_s),
    )

    # Proportion-aware root translation scaling
    src_leg = (
        _estimate_leg_length(
            source.joint_names, src_parents, source.rest_local_positions, src_rest_rot
        )
        if source.rest_local_positions is not None
        else 0.81
    )
    tgt_leg = _estimate_leg_length(
        target_rig.joint_names,
        tgt_parents,
        target_rig.rest_local_positions,
        target_rig.rest_local_rotations_xyzw,
    )
    leg_ratio = (
        float(np.clip(tgt_leg / max(src_leg, 0.1), 0.4, 2.5))
        if cfg.scale_root_by_leg_ratio
        else 1.0
    )

    if source.root_translations is not None:
        src_rt = np.asarray(source.root_translations, dtype=np.float64)
    elif np.asarray(source.joint_positions).ndim == 3 and source.joint_positions.shape[1] > 0:
        src_rt = np.asarray(source.joint_positions[:, 0, :], dtype=np.float64)
    else:
        src_rt = np.zeros((t_count, 3), dtype=np.float64)

    tgt_rest_root = np.asarray(target_rig.rest_local_positions[0], dtype=np.float64)
    tgt_rt = np.empty_like(src_rt)
    tgt_rt[:, 0] = src_rt[:, 0] * leg_ratio
    tgt_rt[:, 2] = src_rt[:, 2] * leg_ratio
    # Preserve relative vertical pelvis oscillation scaled by leg ratio around target rest height
    src_y0 = float(src_rt[0, 1]) if t_count > 0 else 0.92
    tgt_rt[:, 1] = tgt_rest_root[1] + (src_rt[:, 1] - src_y0) * leg_ratio

    # Forward kinematics on target skeleton
    tgt_world_pos = forward_kinematics_positions(
        tgt_rt.astype(np.float32),
        polished_rots,
        tgt_parents,
        target_rig.rest_local_positions,
    )

    # Floor alignment so lowest foot rests cleanly at ground_align_floor_y
    foot_idxs = [
        i
        for i, name in enumerate(target_rig.joint_names)
        if any(tok in normalize_bone_name(name) for tok in ("foot", "ankle", "toe", "ball", "heel"))
    ]
    if foot_idxs:
        min_foot_y = float(np.min(tgt_world_pos[:, foot_idxs, 1]))
        y_offset = float(cfg.ground_align_floor_y) - min_foot_y
        tgt_rt[:, 1] += y_offset
        tgt_world_pos[:, :, 1] += y_offset

    out_kin = MocapKinematics(
        frame_count=t_count,
        joint_names=list(target_rig.joint_names),
        joint_positions=tgt_world_pos,
        foot_contacts=np.asarray(source.foot_contacts, dtype=np.float32).copy(),
        joint_rotations_xyzw=polished_rots,
        root_translations=tgt_rt.astype(np.float32),
        parent_indices=tgt_parents,
        rest_local_positions=target_rig.rest_local_positions.copy(),
        fps=float(source.fps),
        skeleton_convention=target_rig.convention,
        smpl_betas=source.smpl_betas.copy() if source.smpl_betas is not None else None,
    )

    # Post-retarget Zero-Slip Foot IK with local rotation recovery
    if cfg.apply_zero_slip_ik:
        out_kin = apply_zero_slip_ik_with_rotations(
            out_kin,
            strict_slip_gate=cfg.strict_slip_gate,
            max_foot_slide_cm=cfg.max_foot_slide_cm,
        )

    # Verify strict bone-length invariance across all frames
    max_drift = _measure_max_bone_length_drift(out_kin.joint_positions, tgt_parents)

    return RetargetResult(
        kinematics=out_kin,
        target_rig=target_rig,
        mapped_joint_pairs=mapped_names,
        leg_scale_ratio=leg_ratio,
        max_bone_length_drift_m=max_drift,
        telemetry={
            "mapped_joint_count": len(mapped_names),
            "target_joint_count": tgt_j,
            "leg_scale_ratio": round(leg_ratio, 4),
            "rest_facing_alignment_deg": round(math.degrees(align_yaw), 2),
            "max_bone_length_drift_m": round(max_drift, 6),
            "clamped_foot_slip_cm_s": round(out_kin.clamped_foot_slip_cm_s, 4),
        },
    )


def _joint_depth(j_idx: int, parents: list[int]) -> int:
    depth = 0
    cur = int(parents[j_idx])
    while cur >= 0 and depth < len(parents):
        depth += 1
        cur = int(parents[cur])
    return depth


def _measure_max_bone_length_drift(
    joint_positions: np.ndarray,
    parents: list[int],
) -> float:
    """Measure peak bone-length standard deviation (metres) across frames."""
    jp = np.asarray(joint_positions, dtype=np.float64)
    if jp.ndim != 3 or jp.shape[0] < 2:
        return 0.0
    max_drift = 0.0
    for j, p in enumerate(parents):
        if p < 0 or p >= jp.shape[1]:
            continue
        lengths = np.linalg.norm(jp[:, j, :] - jp[:, p, :], axis=-1)
        drift = float(np.max(lengths) - np.min(lengths))
        if drift > max_drift:
            max_drift = drift
    return max_drift


def _source_rig_from_kinematics(source: MocapKinematics) -> SkeletonRigSpec:
    """Build a canonical :class:`SkeletonRigSpec` for a source :class:`MocapKinematics`."""
    n = len(source.joint_names)
    rest_rot = np.zeros((n, 4), dtype=np.float32)
    rest_rot[:, 3] = 1.0
    return SkeletonRigSpec(
        convention=str(source.skeleton_convention),
        joint_names=tuple(source.joint_names),
        parent_indices=tuple(int(p) for p in source.parent_indices),
        rest_local_positions=np.asarray(source.rest_local_positions, dtype=np.float32).copy(),
        rest_local_rotations_xyzw=rest_rot,
    )


def retarget_motion_with_fulgur_profile(
    source: MocapKinematics,
    target_rig: SkeletonRigSpec,
    *,
    source_rig: SkeletonRigSpec | None = None,
    profile_ir: dict[str, Any] | None = None,
    clip_name: str = "mocap_clip",
    lock_foot_contacts: bool = True,
) -> RetargetResult:
    """Retarget *source* onto *target_rig* via canonical C++ ``fulgur::ProfileIKRetargeter``.

    Strictly Fail-Closed (``NEG-253-03``): raises :class:`BackendUnavailableError` when
    ``libfulgur_anim_c`` is unavailable rather than approximating in Python.
    """
    from synapse.bridge.fulgur_anim_bridge import retarget_clip_via_fulgur_profile
    from synapse.mocap.fmdb_exporter import (
        animation_ir_to_mocap_kinematics,
        build_retarget_profile_ir,
        mocap_kinematics_to_animation_ir,
        skeleton_rig_to_ir,
    )

    src_rig = source_rig if source_rig is not None else _source_rig_from_kinematics(source)
    tgt_to_src = _build_source_to_target_map(list(src_rig.joint_names), target_rig.joint_names)
    mapped_pairs: dict[str, str] = {}
    used_tgt: set[str] = set()
    for t_idx, s_idx in sorted(tgt_to_src.items()):
        s_name = str(src_rig.joint_names[s_idx])
        t_name = str(target_rig.joint_names[t_idx])
        if s_name not in mapped_pairs and t_name not in used_tgt:
            mapped_pairs[s_name] = t_name
            used_tgt.add(t_name)
    prof = (
        profile_ir
        if profile_ir is not None
        else build_retarget_profile_ir(
            src_rig,
            target_rig,
            mapped_pairs=mapped_pairs,
            lock_foot_contacts=lock_foot_contacts,
        )
    )
    src_skel_ir = skeleton_rig_to_ir(src_rig)
    dst_skel_ir = skeleton_rig_to_ir(target_rig)
    src_clip_ir = mocap_kinematics_to_animation_ir(source, clip_name=clip_name)

    out_clip_ir = retarget_clip_via_fulgur_profile(
        src_skel_ir,
        dst_skel_ir,
        src_clip_ir,
        prof,
    )
    out_kin = animation_ir_to_mocap_kinematics(
        out_clip_ir,
        target_rig,
        fps=float(source.fps),
        foot_contacts=source.foot_contacts,
    )
    max_drift = _measure_max_bone_length_drift(
        out_kin.joint_positions,
        list(target_rig.parent_indices),
    )
    src_pelvis_y = float(src_rig.rest_local_positions[0, 1])
    dst_pelvis_y = float(target_rig.rest_local_positions[0, 1])
    ratio = dst_pelvis_y / src_pelvis_y if src_pelvis_y > 1e-4 else 1.0

    return RetargetResult(
        kinematics=out_kin,
        target_rig=target_rig,
        mapped_joint_pairs=mapped_pairs,
        leg_scale_ratio=ratio,
        max_bone_length_drift_m=max_drift,
        telemetry={
            "solver_backend": "fulgur_cpp_ik_retargeter",
            "mapped_joint_count": len(mapped_pairs),
            "target_joint_count": len(target_rig.joint_names),
            "leg_scale_ratio": round(ratio, 4),
            "max_bone_length_drift_m": round(max_drift, 6),
        },
    )


__all__ = [
    "RETARGET_PROFILES",
    "SMPL22_CANONICAL_ALIASES",
    "RetargetConfig",
    "RetargetProfileName",
    "RetargetResult",
    "SkeletonRigSpec",
    "build_humanoid65_rig_spec",
    "build_retarget_config",
    "enforce_quaternion_hemisphere_continuity",
    "extract_glb_skeleton_spec",
    "normalize_bone_name",
    "retarget_motion_to_rig",
    "retarget_motion_with_fulgur_profile",
    "smooth_so3_rotations_zero_phase",
]
