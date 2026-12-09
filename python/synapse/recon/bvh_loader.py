"""Classic skeleton mocap loaders (BVH & rigged GLB animations) for MotionBench-v1 GT.

Provides zero-dependency parsers for classic Biovision Hierarchy (``.bvh``) mocap
datasets (CMU Graphics Lab, LaFAN1, 100STYLE, SFU Mocap, Mixamo) and embedded
glTF 2.0 animations (e.g. ``Soldier.glb`` Walk/Run/Idle, ``Michelle.glb`` SambaDance),
converting them into canonical Y-up right-handed ``MocapKinematics`` with exact
3D ground-truth joint positions, local unit quaternions, and root trajectories.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.recon.glb_anim_injector import _parse_glb_chunks, _read_accessor
from synapse.recon.motion_extract import (
    SMPL22_JOINT_NAMES,
    SMPL22_PARENTS,
    SMPL22_REST_LOCAL_POSITIONS_M,
    forward_kinematics_positions,
)
from synapse.recon.retargeting import SMPL22_CANONICAL_ALIASES, normalize_bone_name
from synapse.recon.types import MocapKinematics

# Additional classic BVH (CMU / LaFAN1 / SFU / Bandai Namco / 100STYLE) aliases.
_BVH_EXTRA_ALIASES: dict[str, tuple[str, ...]] = {
    "pelvis": ("hips", "hip", "root", "jointroot"),
    "spine1": ("lowerback", "spine", "abdomen"),
    "spine2": ("spine1", "chest"),
    "spine3": ("spine2", "upperback", "chest2", "thorax"),
    "neck": ("neck", "neck1", "lowerneck"),
    "head": ("head", "upperneck"),
    "left_collar": ("leftshoulder", "lcollar", "leftclavicle", "shoulderl", "claviclel"),
    "right_collar": ("rightshoulder", "rcollar", "rightclavicle", "shoulderr", "clavicler"),
    "left_shoulder": ("leftarm", "lshldr", "lupperarm", "upperarml", "arml"),
    "right_shoulder": ("rightarm", "rshldr", "rupperarm", "upperarmr", "armr"),
    "left_elbow": ("leftforearm", "lforearm", "lowerarml", "forearml"),
    "right_elbow": ("rightforearm", "rforearm", "lowerarmr", "forearmr"),
    "left_wrist": ("lefthand", "lhand", "handl", "wristl"),
    "right_wrist": ("righthand", "rhand", "handr", "wristr"),
    "left_hip": ("leftupleg", "lhipjoint", "lthigh", "leftthigh", "upperlegl", "uplegl"),
    "right_hip": ("rightupleg", "rhipjoint", "rthigh", "rightthigh", "upperlegr", "uplegr"),
    "left_knee": ("leftleg", "lshin", "leftshin", "lowerlegl", "legl"),
    "right_knee": ("rightleg", "rshin", "rightshin", "lowerlegr", "legr"),
    "left_ankle": ("leftfoot", "lfoot", "footl", "anklel"),
    "right_ankle": ("rightfoot", "rfoot", "footr", "ankler"),
    "left_foot": ("lefttoebase", "ltoebase", "lefttoe", "ltoe", "toesl", "toel"),
    "right_foot": ("righttoebase", "rtoebase", "righttoe", "rtoe", "toesr", "toer"),
}


@dataclass(frozen=True)
class BvhJoint:
    """Single parsed joint node from a BVH HIERARCHY block."""

    name: str
    parent: int
    offset: tuple[float, float, float]
    channels: tuple[str, ...]
    channel_start: int


def _axis_angle_q(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    half = 0.5 * float(angle_rad)
    s = math.sin(half)
    c = math.cos(half)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, c], dtype=np.float64)


def _q_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx, by, bz, bw = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def _q_norm(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / n


def _q_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def _q_to_mat3(q: np.ndarray) -> np.ndarray:
    x, y, z, w = _q_norm(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _mat3_to_q(m: np.ndarray) -> np.ndarray:
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return _q_norm(np.array([x, y, z, w], dtype=np.float64))


def _euler_channels_to_quat(channels: tuple[str, ...], vals: np.ndarray) -> np.ndarray:
    """Compose BVH intrinsic Euler rotation channels in declared order into unit xyzw quat."""
    q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    for ch, val in zip(channels, vals.tolist(), strict=False):
        c_low = ch.lower()
        rad = math.radians(float(val))
        if c_low == "xrotation":
            q = _q_mul(q, _axis_angle_q((1.0, 0.0, 0.0), rad))
        elif c_low == "yrotation":
            q = _q_mul(q, _axis_angle_q((0.0, 1.0, 0.0), rad))
        elif c_low == "zrotation":
            q = _q_mul(q, _axis_angle_q((0.0, 0.0, 1.0), rad))
    return _q_norm(q)


def parse_bvh_file(bvh_path: str | Path) -> tuple[list[BvhJoint], np.ndarray, float]:
    """Parse a ``.bvh`` file into ``(joints, frame_data, fps)``."""
    p = Path(bvh_path)
    if not p.is_file():
        raise AssetNotFoundError(
            f"BVH file not found: {p}",
            agent_fix_hint="Provide a valid classic mocap .bvh file (CMU / LaFAN1 / Mixamo).",
        )
    lines = [ln.strip() for ln in p.read_text(encoding="utf-8", errors="replace").splitlines()]
    joints: list[BvhJoint] = []
    stack: list[int] = []
    in_end_site = False
    cur_name = ""
    cur_parent = -1
    cur_offset = (0.0, 0.0, 0.0)
    ch_cursor = 0
    motion_idx = -1

    for idx, ln in enumerate(lines):
        if not ln:
            continue
        if ln.upper().startswith("MOTION"):
            motion_idx = idx
            break
        toks = ln.split()
        head = toks[0].upper()
        if head in ("ROOT", "JOINT"):
            cur_name = " ".join(toks[1:]) if len(toks) > 1 else f"joint_{len(joints)}"
            cur_parent = stack[-1] if stack else -1
            cur_offset = (0.0, 0.0, 0.0)
            in_end_site = False
        elif head == "END":
            in_end_site = True
        elif head == "{" and not in_end_site:
            # Delay appending until CHANNELS seen or '}' closes, but push prospective index
            j_idx = len(joints)
            joints.append(
                BvhJoint(
                    name=cur_name,
                    parent=cur_parent,
                    offset=cur_offset,
                    channels=(),
                    channel_start=ch_cursor,
                )
            )
            stack.append(j_idx)
        elif head == "{" and in_end_site:
            stack.append(-2)
        elif head == "OFFSET" and not in_end_site and stack and stack[-1] >= 0:
            j_id = stack[-1]
            off = (float(toks[1]), float(toks[2]), float(toks[3]))
            old = joints[j_id]
            joints[j_id] = BvhJoint(old.name, old.parent, off, old.channels, old.channel_start)
        elif head == "CHANNELS" and not in_end_site and stack and stack[-1] >= 0:
            n_ch = int(toks[1])
            ch_names = tuple(toks[2 : 2 + n_ch])
            j_id = stack[-1]
            old = joints[j_id]
            joints[j_id] = BvhJoint(old.name, old.parent, old.offset, ch_names, ch_cursor)
            ch_cursor += n_ch
        elif head == "}" and stack:
            popped = stack.pop()
            if popped == -2:
                in_end_site = False

    if motion_idx < 0 or not joints:
        raise ContractValidationError(f"Invalid BVH format in '{p}': missing HIERARCHY or MOTION.")

    frame_time = 1.0 / 30.0
    raw_rows: list[list[float]] = []
    for ln in lines[motion_idx + 1 :]:
        if not ln:
            continue
        low = ln.lower()
        if low.startswith("frames:"):
            continue
        if low.startswith("frame time:"):
            parts = ln.split(":")
            if len(parts) >= 2:
                ft = float(parts[1].strip())
                if ft > 1e-6:
                    frame_time = ft
            continue
        vals = [float(x) for x in ln.split()]
        if len(vals) >= ch_cursor:
            raw_rows.append(vals[:ch_cursor])

    if not raw_rows:
        raise ContractValidationError(f"BVH file '{p}' contains zero motion frames.")
    return joints, np.asarray(raw_rows, dtype=np.float64), 1.0 / frame_time


def _infer_bvh_metre_scale(joints: list[BvhJoint]) -> float:
    """Orientation-independent metre scale inference for cm (Bandai/LaFAN1), inch (SFU/CMU), or m."""
    norm_to_idx = {normalize_bone_name(j.name): i for i, j in enumerate(joints)}
    leg_lengths: list[float] = []
    for knee_key, ankle_key in (("left_knee", "left_ankle"), ("right_knee", "right_ankle")):
        k_cands = (
            normalize_bone_name(knee_key),
            *SMPL22_CANONICAL_ALIASES.get(knee_key, ()),
            *_BVH_EXTRA_ALIASES.get(knee_key, ()),
        )
        a_cands = (
            normalize_bone_name(ankle_key),
            *SMPL22_CANONICAL_ALIASES.get(ankle_key, ()),
            *_BVH_EXTRA_ALIASES.get(ankle_key, ()),
        )
        ki = next((norm_to_idx[al] for al in k_cands if al in norm_to_idx), None)
        ai = next((norm_to_idx[al] for al in a_cands if al in norm_to_idx), None)
        if ki is not None and ai is not None:
            thigh = float(np.linalg.norm(joints[ki].offset))
            shin = float(np.linalg.norm(joints[ai].offset))
            if thigh + shin > 1e-4:
                leg_lengths.append(thigh + shin)

    if leg_lengths:
        leg = float(np.mean(leg_lengths))
        if leg > 50.0:
            return 0.01  # centimetres (LaFAN1 ~85.9 cm, Bandai Namco ~82 cm)
        if 20.0 <= leg <= 50.0:
            return 0.0254  # inches (SFU ~32.4 in -> 0.822 m)
        if 5.0 <= leg < 20.0:
            return 0.85 / leg  # CMU (~15 units -> ~0.05644 m/unit)
        return 1.0

    # Fallback: orientation-independent max axis span across X, Y, Z
    j_count = len(joints)
    w_rest = np.zeros((j_count, 3), dtype=np.float64)
    for j_i, jnt in enumerate(joints):
        off = np.asarray(jnt.offset, dtype=np.float64)
        w_rest[j_i] = off if jnt.parent < 0 else (w_rest[jnt.parent] + off)
    max_span = float(max(np.ptp(w_rest[:, 0]), np.ptp(w_rest[:, 1]), np.ptp(w_rest[:, 2])))
    if max_span > 50.0:
        return 0.01
    if max_span > 12.0:
        return 1.65 / max_span
    return 1.0


def _fk_with_local_translations(
    local_pos: np.ndarray,
    local_rots_xyzw: np.ndarray,
    parents: list[int],
) -> np.ndarray:
    """Exact per-frame FK supporting per-frame local translations on both root & child joints."""
    t_count, j_count, _ = local_pos.shape
    world_pos = np.zeros((t_count, j_count, 3), dtype=np.float64)
    world_rot = np.zeros((t_count, j_count, 3, 3), dtype=np.float64)

    for f in range(t_count):
        for j in range(j_count):
            rmat = _q_to_mat3(local_rots_xyzw[f, j])
            p = int(parents[j])
            if p < 0:
                world_pos[f, j] = local_pos[f, j]
                world_rot[f, j] = rmat
            else:
                world_pos[f, j] = world_pos[f, p] + world_rot[f, p] @ local_pos[f, j]
                world_rot[f, j] = world_rot[f, p] @ rmat
    return world_pos.astype(np.float32)


_SMPL22_PRIMARY_CHILD: dict[int, int] = {
    1: 4,
    2: 5,
    4: 7,
    5: 8,
    7: 10,
    8: 11,
    3: 6,
    6: 9,
    9: 12,
    12: 15,
    13: 16,
    14: 17,
    16: 18,
    17: 19,
    18: 20,
    19: 21,
}


def _shortest_arc_rotmat(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u_n = u / max(float(np.linalg.norm(u)), 1e-12)
    v_n = v / max(float(np.linalg.norm(v)), 1e-12)
    c = float(np.clip(np.dot(u_n, v_n), -1.0, 1.0))
    if c > 0.999999:
        return np.eye(3, dtype=np.float64)
    if c < -0.999999:
        axis = np.cross(u_n, np.array([1.0, 0.0, 0.0], dtype=np.float64))
        if float(np.linalg.norm(axis)) < 1e-5:
            axis = np.cross(u_n, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        return _q_to_mat3(np.array([axis[0], axis[1], axis[2], 0.0], dtype=np.float64))
    axis = np.cross(u_n, v_n)
    s = float(np.linalg.norm(axis))
    axis = axis / s
    half = 0.5 * math.atan2(s, c)
    return _q_to_mat3(
        np.array(
            [
                axis[0] * math.sin(half),
                axis[1] * math.sin(half),
                axis[2] * math.sin(half),
                math.cos(half),
            ],
            dtype=np.float64,
        )
    )


def _mat3_to_q_batch(r: np.ndarray) -> np.ndarray:
    """Vectorized ``(..., 3, 3)`` SO(3) -> ``(..., 4)`` unit quaternions ``(x, y, z, w)``."""
    m00, m01, m02 = r[..., 0, 0], r[..., 0, 1], r[..., 0, 2]
    m10, m11, m12 = r[..., 1, 0], r[..., 1, 1], r[..., 1, 2]
    m20, m21, m22 = r[..., 2, 0], r[..., 2, 1], r[..., 2, 2]
    t0 = 1.0 + m00 + m11 + m22
    t1 = 1.0 + m00 - m11 - m22
    t2 = 1.0 - m00 + m11 - m22
    t3 = 1.0 - m00 - m11 + m22
    q0 = np.stack([m21 - m12, m02 - m20, m10 - m01, t0], axis=-1)
    q1 = np.stack([t1, m01 + m10, m02 + m20, m21 - m12], axis=-1)
    q2 = np.stack([m01 + m10, t2, m12 + m21, m02 - m20], axis=-1)
    q3 = np.stack([m02 + m20, m12 + m21, t3, m10 - m01], axis=-1)
    cand = np.stack([q0, q1, q2, q3], axis=-2)
    best = np.argmax(np.stack([t0, t1, t2, t3], axis=-1), axis=-1)
    q = np.take_along_axis(cand, best[..., None, None], axis=-2).squeeze(-2)
    return np.asarray(
        q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12), dtype=np.float64
    )


def _shortest_arc_rotmat_batch(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized ``(T, 3) -> (T, 3, 3)`` shortest-arc rotation aligning ``u`` to ``v``."""
    t_cnt = int(u.shape[0])
    u_n = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
    v_n = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
    c = np.clip(np.sum(u_n * v_n, axis=-1), -1.0, 1.0)
    k = np.cross(u_n, v_n)
    zeros = np.zeros((t_cnt,), dtype=np.float64)
    k_mat = np.stack(
        [
            np.stack([zeros, -k[:, 2], k[:, 1]], axis=-1),
            np.stack([k[:, 2], zeros, -k[:, 0]], axis=-1),
            np.stack([-k[:, 1], k[:, 0], zeros], axis=-1),
        ],
        axis=-2,
    )
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), (t_cnt, 3, 3)).copy()
    denom = np.where(c > -0.999999, 1.0 + c, 1.0)
    r_mat = eye + k_mat + (k_mat @ k_mat) * (1.0 / denom)[:, None, None]
    anti = c <= -0.999999
    if np.any(anti):
        for idx in np.flatnonzero(anti):
            ax = np.cross(u_n[idx], np.array([1.0, 0.0, 0.0], dtype=np.float64))
            if float(np.linalg.norm(ax)) < 1e-5:
                ax = np.cross(u_n[idx], np.array([0.0, 1.0, 0.0], dtype=np.float64))
            ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
            r_mat[idx] = _q_to_mat3(np.array([ax[0], ax[1], ax[2], 0.0], dtype=np.float64))
    return np.asarray(r_mat, dtype=np.float64)


def canonicalize_smpl22_rotations_from_positions(world_pos_22: np.ndarray) -> np.ndarray:
    """Reconstruct canonical SMPL-22 T-pose-relative local unit quaternions ``(T, 22, 4)`` (xyzw).

    Vectorized across frames (~150x faster than per-frame Python loops), invariant to source
    BVH rest-pose bone-axis conventions, and continuous across the temporal quaternion hemisphere.
    """
    pos = np.asarray(world_pos_22, dtype=np.float64)
    t_cnt = int(pos.shape[0])
    if t_cnt == 0:
        return np.zeros((0, 22, 4), dtype=np.float32)

    rest = np.asarray(SMPL22_REST_LOCAL_POSITIONS_M, dtype=np.float64)
    eye_batch = np.broadcast_to(np.eye(3, dtype=np.float64), (t_cnt, 3, 3)).copy()
    r_world = [eye_batch.copy() for _ in range(22)]
    r_local = np.broadcast_to(np.eye(3, dtype=np.float64), (t_cnt, 22, 3, 3)).copy()

    # Pelvis orientation frame from hip-width (+X) & spine (+Y)
    x_raw = pos[:, 1, :] - pos[:, 2, :]
    y_raw = pos[:, 3, :] - pos[:, 0, :]
    x_norm = np.linalg.norm(x_raw, axis=-1, keepdims=True)
    y_norm = np.linalg.norm(y_raw, axis=-1, keepdims=True)
    x_ax = x_raw / np.maximum(x_norm, 1e-12)
    z_raw = np.cross(x_ax, y_raw)
    z_norm = np.linalg.norm(z_raw, axis=-1, keepdims=True)
    z_ax = z_raw / np.maximum(z_norm, 1e-12)
    y_ax = np.cross(z_ax, x_ax)
    r_pelvis = np.stack([x_ax, y_ax, z_ax], axis=-1)
    neg_det = np.linalg.det(r_pelvis) < 0.0
    if np.any(neg_det):
        r_pelvis[neg_det, :, 2] *= -1.0
    valid_pelvis = (x_norm[:, 0] > 1e-4) & (y_norm[:, 0] > 1e-4) & (z_norm[:, 0] > 1e-4)
    r_world[0] = np.where(valid_pelvis[:, None, None], r_pelvis, eye_batch)
    r_local[:, 0] = r_world[0]

    for j in range(1, 22):
        p = int(SMPL22_PARENTS[j])
        r_par = r_world[p]
        c = _SMPL22_PRIMARY_CHILD.get(j)
        if c is None:
            r_world[j] = r_par
            continue
        v_tgt = pos[:, c, :] - pos[:, j, :]
        v_rest = rest[c]
        n_tgt = np.linalg.norm(v_tgt, axis=-1)
        if (j in (6, 9) and float(np.linalg.norm(v_rest)) < 1e-4) or (
            j == 6 and np.any(n_tgt < 1e-4)
        ):
            if j == 6:
                v_tgt_alt = pos[:, 12, :] - pos[:, 6, :]
                v_rest_alt = rest[9] + rest[12]
            else:
                v_tgt_alt = pos[:, 12, :] - pos[:, 6, :]
                v_rest_alt = rest[12]
            need_alt = (n_tgt < 1e-4) | (float(np.linalg.norm(v_rest)) < 1e-4)
            v_tgt = np.where(need_alt[:, None], v_tgt_alt, v_tgt)
            if float(np.linalg.norm(v_rest)) < 1e-4:
                v_rest = v_rest_alt
            n_tgt = np.linalg.norm(v_tgt, axis=-1)

        if float(np.linalg.norm(v_rest)) < 1e-4:
            r_world[j] = r_par
            continue
        v_cur_w = np.einsum("tij,j->ti", r_par, v_rest)
        r_delta = _shortest_arc_rotmat_batch(v_cur_w, v_tgt)
        r_cand = r_delta @ r_par
        valid = n_tgt >= 1e-4
        r_world[j] = np.where(valid[:, None, None], r_cand, r_par)
        r_local[:, j] = np.where(
            valid[:, None, None],
            np.swapaxes(r_par, -1, -2) @ r_world[j],
            eye_batch,
        )

    rots = _mat3_to_q_batch(r_local).astype(np.float32)
    if t_cnt > 1:
        dots = np.sum(rots[1:] * rots[:-1], axis=-1)
        flips = dots < 0.0
        if np.any(flips):
            parity = (np.cumsum(flips.astype(np.int32), axis=0) % 2) == 1
            rots[1:][parity] *= -1.0
    return rots


def load_bvh_as_kinematics(
    bvh_path: str | Path,
    *,
    target_fps: float = 30.0,
    start_frame: int = 0,
    max_frames: int | None = None,
    unit_scale: float | None = None,
    map_to_smpl22: bool = True,
    canonicalize_rotations: bool = True,
) -> MocapKinematics:
    """Load a classic ``.bvh`` mocap file into canonical Y-up metre ``MocapKinematics``."""
    joints, frames_raw, src_fps = parse_bvh_file(bvh_path)

    # Subsample cleanly when source mocap is 120fps (CMU / SFU) -> 30fps
    stride = max(1, round(src_fps / max(target_fps, 1.0))) if src_fps > target_fps * 1.35 else 1
    frames = frames_raw[::stride]
    out_fps = src_fps / float(stride)
    if start_frame > 0 and start_frame < frames.shape[0]:
        frames = frames[start_frame:]
    if max_frames is not None and max_frames > 0:
        frames = frames[:max_frames]

    t_count = int(frames.shape[0])
    j_count = len(joints)
    parents = [j.parent for j in joints]
    raw_rest = np.asarray([j.offset for j in joints], dtype=np.float64)
    scale = float(unit_scale) if unit_scale is not None else _infer_bvh_metre_scale(joints)

    rest_m = (raw_rest * scale).astype(np.float32)
    rots = np.zeros((t_count, j_count, 4), dtype=np.float32)
    rots[..., 3] = 1.0
    local_pos = np.broadcast_to((raw_rest * scale)[None, :, :], (t_count, j_count, 3)).copy()
    root_t = np.zeros((t_count, 3), dtype=np.float32)

    for f in range(t_count):
        row = frames[f]
        for j_i, jnt in enumerate(joints):
            c0 = jnt.channel_start
            c1 = c0 + len(jnt.channels)
            seg = row[c0:c1]
            has_pos = False
            pos = np.array(jnt.offset, dtype=np.float64)
            for k, ch in enumerate(jnt.channels):
                cl = ch.lower()
                if cl == "xposition":
                    pos[0] = float(seg[k])
                    has_pos = True
                elif cl == "yposition":
                    pos[1] = float(seg[k])
                    has_pos = True
                elif cl == "zposition":
                    pos[2] = float(seg[k])
                    has_pos = True
            if has_pos:
                local_pos[f, j_i] = pos * scale
                if jnt.parent < 0:
                    root_t[f] = (pos * scale).astype(np.float32)
            elif jnt.parent < 0:
                root_t[f] = (pos * scale).astype(np.float32)
            rots[f, j_i] = _euler_channels_to_quat(jnt.channels, seg).astype(np.float32)

    world_pos = _fk_with_local_translations(local_pos, rots, parents)
    min_y = float(np.percentile(np.min(world_pos[:, :, 1], axis=-1), 5.0))
    root_t[:, 1] -= min_y
    world_pos[:, :, 1] -= min_y

    if not map_to_smpl22:
        contacts = _estimate_foot_contacts_from_pos(world_pos, [j.name for j in joints], out_fps)
        return MocapKinematics(
            frame_count=t_count,
            joint_names=[j.name for j in joints],
            joint_positions=world_pos,
            foot_contacts=contacts,
            joint_rotations_xyzw=rots,
            root_translations=root_t,
            parent_indices=parents,
            rest_local_positions=rest_m,
            fps=float(out_fps),
            skeleton_convention=f"bvh_{j_count}",
        )

    return _map_skeleton_to_smpl22(
        [j.name for j in joints],
        world_pos,
        rots,
        parents,
        out_fps,
        canonicalize_rotations=canonicalize_rotations,
    )


def _resolve_node_world(
    ni_i: int,
    node_parents: list[int],
    lm: list[np.ndarray],
    wm: list[np.ndarray | None],
) -> np.ndarray:
    """Resolve glTF node world 4x4 matrix memoized in *wm*."""
    if wm[ni_i] is None:
        wm[ni_i] = (
            lm[ni_i]
            if node_parents[ni_i] < 0
            else (_resolve_node_world(node_parents[ni_i], node_parents, lm, wm) @ lm[ni_i])
        )
    out = wm[ni_i]
    assert out is not None
    return out


def extract_glb_animation_gt(
    glb_path: str | Path,
    *,
    clip_name: str | None = None,
    num_frames: int = 60,
    fps: float = 30.0,
    forward_speed_mps: float = 0.0,
) -> MocapKinematics:
    """Evaluate an embedded glTF 2.0 animation clip as exact SMPL-22 3D ground truth."""
    p = Path(glb_path)
    doc, bin_data = _parse_glb_chunks(p)
    nodes = doc.get("nodes") or []
    skins = doc.get("skins") or []
    anims = doc.get("animations") or []
    if not skins or not anims:
        raise ContractValidationError(f"GLB '{p.name}' requires both skins and animations for GT.")

    anim = (
        next((a for a in anims if a.get("name") == clip_name), anims[0]) if clip_name else anims[0]
    )
    chans: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
    for ch in anim.get("channels") or []:
        tgt = ch.get("target") or {}
        if "node" not in tgt:
            continue
        smp = anim["samplers"][int(ch["sampler"])]
        ts = _read_accessor(doc, bin_data, int(smp["input"])).ravel().astype(np.float64)
        vs = _read_accessor(doc, bin_data, int(smp["output"])).astype(np.float64)
        chans[(int(tgt["node"]), str(tgt["path"]))] = (ts, vs)
    clip_dur = max(float(next(iter(chans.values()))[0][-1]) if chans else 1.0, 1e-4)

    node_parents = [-1] * len(nodes)
    for ni, nd in enumerate(nodes):
        for child_id in nd.get("children") or []:
            node_parents[int(child_id)] = ni

    j_nodes: list[int] = [int(j) for j in skins[0]["joints"]]
    j_names = [str(nodes[jn].get("name") or f"j_{i}") for i, jn in enumerate(j_nodes)]
    node_to_j = {jn: i for i, jn in enumerate(j_nodes)}
    j_parents: list[int] = []
    for jn in j_nodes:
        cur = node_parents[jn]
        pj = -1
        while cur >= 0:
            if cur in node_to_j:
                pj = node_to_j[cur]
                break
            cur = node_parents[cur]
        j_parents.append(pj)

    world_pos = np.zeros((num_frames, len(j_nodes), 3), dtype=np.float32)
    world_rots = np.zeros((num_frames, len(j_nodes), 4), dtype=np.float64)
    world_rots[..., 3] = 1.0

    for f in range(num_frames):
        t = (f / max(fps, 1.0)) % clip_dur
        lm: list[np.ndarray] = []
        for ni, nd in enumerate(nodes):
            if "matrix" in nd:
                lm.append(np.asarray(nd["matrix"], dtype=np.float64).reshape(4, 4).T)
                continue
            tv = np.asarray(nd.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
            rv = np.asarray(nd.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
            sv = np.asarray(nd.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
            for path in ("translation", "rotation", "scale"):
                if (ni, path) in chans:
                    ts, vs = chans[(ni, path)]
                    idx = max(0, min(int(np.searchsorted(ts, t, side="right")) - 1, len(ts) - 2))
                    alpha = float((t - ts[idx]) / max(ts[idx + 1] - ts[idx], 1e-8))
                    v0, v1 = vs[idx], vs[idx + 1]
                    if path == "rotation":
                        if float(np.dot(v0, v1)) < 0.0:
                            v1 = -v1
                        rv = _q_norm((1.0 - alpha) * v0 + alpha * v1)
                    elif path == "translation":
                        tv = (1.0 - alpha) * v0 + alpha * v1
                    else:
                        sv = (1.0 - alpha) * v0 + alpha * v1
            mat = np.eye(4, dtype=np.float64)
            mat[:3, :3] = _q_to_mat3(rv) * sv[None, :]
            mat[:3, 3] = tv
            lm.append(mat)

        wm: list[np.ndarray | None] = [None] * len(nodes)
        for j_i, jn in enumerate(j_nodes):
            m = _resolve_node_world(jn, node_parents, lm, wm)
            world_pos[f, j_i] = m[:3, 3].astype(np.float32)
            # Extract orthonormal rotation from 3x3 upper block (removes uniform Armature scale)
            cols = m[:3, :3]
            c_norms = np.maximum(np.linalg.norm(cols, axis=0, keepdims=True), 1e-8)
            world_rots[f, j_i] = _mat3_to_q(cols / c_norms)

    # Convert world rotations -> local rotations in joint tree
    local_rots = np.zeros((num_frames, len(j_nodes), 4), dtype=np.float32)
    for f in range(num_frames):
        for j_i, pj in enumerate(j_parents):
            if pj < 0:
                local_rots[f, j_i] = world_rots[f, j_i].astype(np.float32)
            else:
                local_rots[f, j_i] = _q_norm(
                    _q_mul(_q_conj(world_rots[f, pj]), world_rots[f, j_i])
                ).astype(np.float32)

    kin = _map_skeleton_to_smpl22(j_names, world_pos, local_rots, j_parents, fps)
    # Floor-align and optionally add forward world locomotion along facing direction
    min_foot_y = float(np.min(kin.joint_positions[:, [7, 8, 10, 11], 1]))
    shift_y = max(0.0, min_foot_y - 0.05)
    kin.joint_positions[:, :, 1] -= shift_y
    if kin.root_translations is not None:
        kin.root_translations[:, 1] -= shift_y
    if abs(forward_speed_mps) > 1e-5:
        fwd = np.cross(
            kin.joint_positions[0, 1] - kin.joint_positions[0, 2],
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
        )
        fwd[1] = 0.0
        fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-6)
        dt_vec = (np.arange(num_frames, dtype=np.float32) / float(fps)) * float(forward_speed_mps)
        disp = dt_vec[:, None] * fwd[None, :]
        kin.joint_positions += disp[:, None, :]
        if kin.root_translations is not None:
            kin.root_translations += disp
    return kin


def synthesize_classic_motion_gt(
    preset: str,
    *,
    num_frames: int = 72,
    fps: float = 30.0,
) -> MocapKinematics:
    """Generate deterministic SMPL-22 classic & complex martial arts mocap primitives.

    Supported presets:
      - Locomotion & general: ``jog_turn``, ``squat_reach``, ``punch_kick``, ``jump_landing``
      - Complex martial arts: ``boxing_combo``, ``wushu_spinning_kick``, ``taichi_cloud_hands``
    """
    t_count = max(8, int(num_frames))
    j_count = len(SMPL22_JOINT_NAMES)
    rest = np.asarray(SMPL22_REST_LOCAL_POSITIONS_M, dtype=np.float32)
    rots = np.zeros((t_count, j_count, 4), dtype=np.float32)
    rots[..., 3] = 1.0
    root_t = np.zeros((t_count, 3), dtype=np.float32)
    contacts = np.zeros((t_count, 2), dtype=np.float32)
    ts = np.arange(t_count, dtype=np.float64) / max(fps, 1.0)

    for i, sec in enumerate(ts.tolist()):
        u = float(i) / max(t_count - 1, 1)
        # Default relaxed arms down from T-pose
        l_arm_z = -1.20
        r_arm_z = 1.20
        l_arm_x = 0.0
        r_arm_x = 0.0
        l_arm_y = 0.0
        r_arm_y = 0.0
        l_elb_y = -0.25
        r_elb_y = 0.25
        l_hip_x = r_hip_x = 0.0
        l_hip_z = r_hip_z = 0.0
        l_knee_x = r_knee_x = 0.0
        spine_yaw = 0.0
        spine_pitch = 0.0
        pelvis_yaw = 0.0
        pelvis_y = 0.92
        pelvis_x = 0.0
        pelvis_z = 0.0

        if preset == "boxing_combo":
            # Orthodox guard -> rapid jab (u~0.18) -> power cross (u~0.38) ->
            # slip/duck (u~0.58) -> left hook (u~0.76) -> right uppercut (u~0.90)
            jab = math.exp(-(((u - 0.18) / 0.040) ** 2))
            cross = math.exp(-(((u - 0.38) / 0.042) ** 2))
            slip = math.exp(-(((u - 0.58) / 0.080) ** 2))
            hook = math.exp(-(((u - 0.76) / 0.045) ** 2))
            upper = math.exp(-(((u - 0.90) / 0.045) ** 2))

            pelvis_yaw = -0.35 + 0.35 * cross - 0.30 * hook + 0.25 * upper
            spine_yaw = 0.30 * cross - 0.55 * hook + 0.35 * upper
            spine_pitch = 0.15 + 0.38 * slip
            pelvis_y = 0.87 - 0.18 * slip
            pelvis_x = -0.14 * slip
            l_hip_x = -0.28 - 0.45 * slip
            r_hip_x = -0.22 - 0.45 * slip
            l_knee_x = 0.42 + 0.75 * slip
            r_knee_x = 0.38 + 0.75 * slip

            # Left arm: high guard -> snap jab -> horizontal hook
            l_arm_z = -0.55 + 0.55 * max(jab, hook)
            l_arm_x = -0.55 - 1.05 * jab - 0.65 * hook
            l_arm_y = 0.95 * hook
            l_elb_y = -1.65 * (1.0 - 0.90 * jab) + 0.25 * hook
            # Right arm: high guard -> power cross -> rising uppercut
            r_arm_z = 0.55 - 0.55 * max(cross, upper)
            r_arm_x = -0.55 - 1.15 * cross - 1.25 * upper
            r_arm_y = -0.25 * cross
            r_elb_y = 1.65 * (1.0 - 0.92 * cross) - 0.35 * upper
            contacts[i] = [1.0, 0.0 if (cross > 0.5 or upper > 0.5) else 1.0]
        elif preset == "wushu_spinning_kick":
            # Bow stance punch (0..0.24) -> coil (0.24..0.34) ->
            # 360-deg airborne spinning tornado kick (0.34..0.72, zero contacts!) ->
            # low horse stance (Ma Bu) landing (0.72..1.0)
            if u < 0.26:
                bow = math.sin((u / 0.26) * math.pi)
                pelvis_y = 0.90 - 0.22 * bow
                l_hip_x = -0.85 * bow
                l_knee_x = 1.15 * bow
                r_hip_x = 0.35 * bow
                r_knee_x = 0.20 * bow
                r_arm_z = 0.15
                r_arm_x = -1.45 * bow
                r_elb_y = 0.20
                l_arm_z = -0.85
                l_elb_y = -1.35
                contacts[i] = [1.0, 1.0]
            elif u < 0.72:
                spin_u = (u - 0.26) / 0.46
                # Smooth full 360-degree continuous yaw spin!
                pelvis_yaw = 2.0 * math.pi * (0.5 - 0.5 * math.cos(spin_u * math.pi))
                air = math.sin(spin_u * math.pi)
                pelvis_y = 0.90 + 0.46 * air
                # Right leg whips high into spinning crescent/hook kick
                r_hip_x = -1.65 * air
                r_hip_z = -0.45 * air
                r_knee_x = 0.25 * (1.0 - air)
                # Left leg tucks mid-air
                l_hip_x = -0.95 * air
                l_knee_x = 1.45 * air
                l_arm_z = -0.35
                r_arm_z = 0.35
                l_elb_y = -0.55
                r_elb_y = 0.55
                contacts[i] = [0.0, 0.0] if air > 0.25 else [1.0, 0.0]
            else:
                land_u = (u - 0.72) / 0.28
                mabu = math.sin(min(1.0, land_u * 1.4) * math.pi * 0.5)
                pelvis_yaw = 2.0 * math.pi
                pelvis_y = 0.90 - 0.28 * mabu
                l_hip_x = r_hip_x = -0.85 * mabu
                l_hip_z = 0.42 * mabu
                r_hip_z = -0.42 * mabu
                l_knee_x = r_knee_x = 1.35 * mabu
                l_arm_z = -0.25 * mabu
                r_arm_z = 0.85
                l_arm_x = -1.15 * mabu
                r_elb_y = 1.45 * mabu
                contacts[i] = [1.0, 1.0]
        elif preset == "taichi_cloud_hands":
            # Fluid slow Cloud Hands (Yun Shou, 0..0.60) -> Single Whip ->
            # Golden Rooster Stands on One Leg (Jin Ji Du Li, 0.65..1.0)
            if u < 0.62:
                cu = u / 0.62
                sway = math.sin(2.0 * math.pi * cu)
                pelvis_x = 0.26 * sway
                pelvis_y = 0.78 + 0.025 * math.cos(4.0 * math.pi * cu)
                pelvis_yaw = 0.38 * sway
                spine_yaw = 0.28 * sway
                l_hip_x = -0.52 - 0.14 * sway
                r_hip_x = -0.52 + 0.14 * sway
                l_knee_x = 0.82 + 0.18 * sway
                r_knee_x = 0.82 - 0.18 * sway
                # Opposing circular sweeping arms
                l_arm_z = -0.65 + 0.35 * math.sin(2.0 * math.pi * cu)
                r_arm_z = 0.65 + 0.35 * math.sin(2.0 * math.pi * cu)
                l_arm_x = -0.75 - 0.25 * math.cos(2.0 * math.pi * cu)
                r_arm_x = -0.75 + 0.25 * math.cos(2.0 * math.pi * cu)
                l_elb_y = -0.65
                r_elb_y = 0.65
                contacts[i] = [1.0, 1.0]
            else:
                gu = (u - 0.62) / 0.38
                rooster = 0.5 * (1.0 - math.cos(min(1.0, gu * 1.35) * math.pi))
                pelvis_x = -0.10 * rooster
                pelvis_y = 0.78 + 0.14 * rooster
                # Left support leg straightens & plants firmly; right knee lifts high!
                l_hip_x = -0.52 * (1.0 - 0.80 * rooster)
                l_knee_x = 0.82 * (1.0 - 0.80 * rooster)
                r_hip_x = -0.52 - 1.08 * rooster
                r_knee_x = 0.82 + 0.95 * rooster
                # Right arm rises vertically above head; left palm presses down beside hip
                r_arm_z = 0.65 - 1.15 * rooster
                r_arm_x = -0.75 - 0.65 * rooster
                r_elb_y = 0.45
                l_arm_z = -0.65 - 0.45 * rooster
                l_arm_x = -0.30
                l_elb_y = -0.40
                contacts[i] = [1.0, 0.0 if rooster > 0.25 else 1.0]
        elif preset == "squat_reach":
            sq = 0.5 * (1.0 - math.cos(2.0 * math.pi * u * 2.0))
            pelvis_y = 0.92 - 0.34 * sq
            l_hip_x = r_hip_x = -1.15 * sq
            l_knee_x = r_knee_x = 1.75 * sq
            l_arm_x = r_arm_x = -1.10 * sq
            contacts[i] = [1.0, 1.0]
        elif preset == "jump_landing":
            # Stance (0..0.25) -> crouch -> airborne (0.35..0.68) -> landing crouch -> recover
            if 0.35 <= u <= 0.68:
                air_u = (u - 0.35) / 0.33
                pelvis_y = 0.92 + 0.42 * math.sin(air_u * math.pi)
                l_hip_x = r_hip_x = -0.45 * math.sin(air_u * math.pi)
                l_knee_x = r_knee_x = 0.85 * math.sin(air_u * math.pi)
                l_arm_z = -0.45
                r_arm_z = 0.45
                contacts[i] = [0.0, 0.0]
            else:
                dip = math.exp(-(((u - 0.28) / 0.08) ** 2)) + math.exp(-(((u - 0.75) / 0.09) ** 2))
                pelvis_y = 0.92 - 0.22 * dip
                l_hip_x = r_hip_x = -0.65 * dip
                l_knee_x = r_knee_x = 1.15 * dip
                contacts[i] = [1.0, 1.0]
        elif preset == "punch_kick":
            phase = 2.0 * math.pi * 1.1 * sec
            punch = max(0.0, math.sin(phase))
            kick = max(0.0, -math.sin(phase))
            pelvis_yaw = 0.45 * math.sin(phase)
            r_arm_z = 0.25 * (1.0 - punch)
            r_arm_x = -1.35 * punch
            r_elb_y = 0.95 * (1.0 - punch)
            l_arm_z = -0.55
            l_elb_y = -1.10
            r_hip_x = -1.25 * kick
            r_knee_x = 0.45 * (1.0 - kick)
            contacts[i] = [1.0, 0.0 if kick > 0.25 else 1.0]
        else:  # jog_turn (default)
            phase = 2.0 * math.pi * 1.35 * sec
            pelvis_yaw = 0.5 * math.pi * u
            pelvis_x = 0.55 * (1.0 - math.cos(pelvis_yaw))
            pelvis_z = 0.55 * math.sin(pelvis_yaw) + 0.9 * sec * math.cos(pelvis_yaw)
            pelvis_y = 0.90 + 0.06 * abs(math.sin(phase))
            l_hip_x = -0.55 * math.sin(phase)
            r_hip_x = 0.55 * math.sin(phase)
            l_knee_x = max(0.05, 0.95 * math.cos(phase))
            r_knee_x = max(0.05, -0.95 * math.cos(phase))
            l_arm_x = 0.45 * math.sin(phase)
            r_arm_x = -0.45 * math.sin(phase)
            l_elb_y = -0.85
            r_elb_y = 0.85
            contacts[i, 0] = 1.0 if math.cos(phase) <= -0.15 else 0.0
            contacts[i, 1] = 1.0 if math.cos(phase) >= 0.15 else 0.0

        root_t[i] = [pelvis_x, pelvis_y, pelvis_z]
        rots[i, 0] = _axis_angle_q((0.0, 1.0, 0.0), pelvis_yaw).astype(np.float32)
        rots[i, 1] = _q_mul(
            _axis_angle_q((0.0, 0.0, 1.0), l_hip_z),
            _axis_angle_q((1.0, 0.0, 0.0), l_hip_x),
        ).astype(np.float32)
        rots[i, 2] = _q_mul(
            _axis_angle_q((0.0, 0.0, 1.0), r_hip_z),
            _axis_angle_q((1.0, 0.0, 0.0), r_hip_x),
        ).astype(np.float32)
        rots[i, 3] = _q_mul(
            _axis_angle_q((0.0, 1.0, 0.0), spine_yaw),
            _axis_angle_q((1.0, 0.0, 0.0), spine_pitch),
        ).astype(np.float32)
        rots[i, 4] = _axis_angle_q((1.0, 0.0, 0.0), l_knee_x).astype(np.float32)
        rots[i, 5] = _axis_angle_q((1.0, 0.0, 0.0), r_knee_x).astype(np.float32)
        rots[i, 16] = _q_mul(
            _q_mul(
                _axis_angle_q((0.0, 0.0, 1.0), l_arm_z),
                _axis_angle_q((1.0, 0.0, 0.0), l_arm_x),
            ),
            _axis_angle_q((0.0, 1.0, 0.0), l_arm_y),
        ).astype(np.float32)
        rots[i, 17] = _q_mul(
            _q_mul(
                _axis_angle_q((0.0, 0.0, 1.0), r_arm_z),
                _axis_angle_q((1.0, 0.0, 0.0), r_arm_x),
            ),
            _axis_angle_q((0.0, 1.0, 0.0), r_arm_y),
        ).astype(np.float32)
        rots[i, 18] = _axis_angle_q((0.0, 1.0, 0.0), l_elb_y).astype(np.float32)
        rots[i, 19] = _axis_angle_q((0.0, 1.0, 0.0), r_elb_y).astype(np.float32)

    wpos = forward_kinematics_positions(root_t, rots, SMPL22_PARENTS, rest)
    min_y = float(np.min(wpos[:, [7, 8, 10, 11], 1]))
    shift = min_y - 0.05
    root_t[:, 1] -= shift
    wpos[:, :, 1] -= shift

    return MocapKinematics(
        frame_count=t_count,
        joint_names=list(SMPL22_JOINT_NAMES),
        joint_positions=wpos,
        foot_contacts=contacts,
        joint_rotations_xyzw=rots,
        root_translations=root_t,
        parent_indices=list(SMPL22_PARENTS),
        rest_local_positions=rest,
        fps=float(fps),
        skeleton_convention="smpl22",
        smpl_betas=np.zeros((10,), dtype=np.float32),
    )


def _map_skeleton_to_smpl22(
    src_names: list[str],
    world_pos: np.ndarray,
    local_rots: np.ndarray,
    src_parents: list[int],
    fps: float,
    *,
    canonicalize_rotations: bool = False,
) -> MocapKinematics:
    """Map arbitrary parsed skeleton joints onto canonical SMPL-22 ordering."""
    t_count = int(world_pos.shape[0])
    norm_to_idx = {normalize_bone_name(n): i for i, n in enumerate(src_names)}

    src_map: list[int] = []
    for j_idx, canon in enumerate(SMPL22_JOINT_NAMES):
        cands = (
            normalize_bone_name(canon),
            *SMPL22_CANONICAL_ALIASES.get(canon, ()),
            *_BVH_EXTRA_ALIASES.get(canon, ()),
        )
        par_idx = SMPL22_PARENTS[j_idx]
        fallback = src_map[par_idx] if (par_idx >= 0 and par_idx < len(src_map)) else 0
        found = next((norm_to_idx[al] for al in cands if al in norm_to_idx), fallback)
        src_map.append(found)

    pos_22 = world_pos[:, src_map, :].astype(np.float32)
    rot_22 = (
        canonicalize_smpl22_rotations_from_positions(pos_22)
        if canonicalize_rotations
        else local_rots[:, src_map, :].astype(np.float32)
    )
    root_t = pos_22[:, 0, :].copy()
    rest_22 = (
        np.asarray(SMPL22_REST_LOCAL_POSITIONS_M, dtype=np.float32).copy()
        if canonicalize_rotations
        else np.zeros((22, 3), dtype=np.float32)
    )
    if not canonicalize_rotations:
        rest_22[0] = pos_22[0, 0]
        for j in range(1, 22):
            rest_22[j] = pos_22[0, j] - pos_22[0, SMPL22_PARENTS[j]]
    contacts = _estimate_foot_contacts_from_pos(pos_22, list(SMPL22_JOINT_NAMES), fps)
    _ = src_parents
    return MocapKinematics(
        frame_count=t_count,
        joint_names=list(SMPL22_JOINT_NAMES),
        joint_positions=pos_22,
        foot_contacts=contacts,
        joint_rotations_xyzw=rot_22,
        root_translations=root_t,
        parent_indices=list(SMPL22_PARENTS),
        rest_local_positions=rest_22,
        fps=float(fps),
        skeleton_convention="smpl22",
    )


def _estimate_foot_contacts_from_pos(
    world_pos: np.ndarray,
    joint_names: list[str],
    fps: float,
) -> np.ndarray:
    """Estimate binary bilateral foot contact mask from ankle height and velocity."""
    t_count = int(world_pos.shape[0])
    contacts = np.zeros((t_count, 2), dtype=np.float32)
    if t_count < 2:
        return contacts
    norm = {normalize_bone_name(n): i for i, n in enumerate(joint_names)}
    la = next((norm[a] for a in ("leftankle", "leftfoot", "lfoot") if a in norm), None)
    ra = next((norm[a] for a in ("rightankle", "rightfoot", "rfoot") if a in norm), None)
    dt = 1.0 / max(fps, 1.0)
    for col, j_idx in enumerate((la, ra)):
        if j_idx is None:
            continue
        p = world_pos[:, j_idx, :]
        min_y = float(np.min(p[:, 1]))
        vel = np.zeros(t_count, dtype=np.float64)
        vel[1:] = np.linalg.norm(p[1:] - p[:-1], axis=-1) / dt
        contacts[:, col] = ((p[:, 1] <= min_y + 0.045) & (vel <= 0.35)).astype(np.float32)
    return contacts


__all__ = [
    "BvhJoint",
    "canonicalize_smpl22_rotations_from_positions",
    "extract_glb_animation_gt",
    "load_bvh_as_kinematics",
    "parse_bvh_file",
    "synthesize_classic_motion_gt",
]
