"""Lazy-imported optional MuJoCo rigid/articulated physics evaluator (SYN-RFC-0070 M68).

Strictly lazy-imports ``mujoco`` (``synapse[physics]`` extra):
  - Raises ``BackendUnavailableError`` (ExitCode 30) when ``mujoco`` is absent.
  - Raises ``PhysicsSolverError`` (ExitCode 62) when MJCF compilation fails or
    solver state diverges to NaN/Inf.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from synapse.errors import BackendUnavailableError, PhysicsSolverError
from synapse.physics.analytical_evaluator import AnalyticalPhysicsEvaluator
from synapse.physics.schemas import (
    PhysicsEvaluationConfig,
    PhysicsEvaluationResult,
    RecoveredSkeleton,
)
from synapse.physics.skeleton_recovery import Humanoid53SkeletonFitter

__all__ = [
    "MuJoCoPhysicsEvaluator",
]


def _sanitize_mjcf_name(raw: str, idx: int) -> str:
    """Return a unique, XML-safe identifier for an MJCF body or joint."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw).strip("_") or "joint"
    return f"j{idx}_{cleaned}"


def _body_mass_and_radius(joint_name: str, is_root: bool) -> tuple[float, float]:
    """Return heuristic inertial mass (kg) and collision capsule radius (m)."""
    low = joint_name.lower()
    if is_root or "pelvis" in low or "root" in low:
        return 14.0, 0.06
    if "torso" in low or "spine" in low or "chest" in low:
        return 16.0, 0.065
    if "head" in low:
        return 4.5, 0.075
    if "foot" in low or "ankle" in low or "hand" in low or "wrist" in low:
        return 1.5, 0.015
    return 3.5, 0.028


def _build_articulated_mjcf(
    skel_obj: RecoveredSkeleton | None,
    com_start: np.ndarray,
    gravity: float,
    ground_y_m: float = 0.0,
) -> tuple[str, int]:
    """Build a Y-up articulated humanoid MJCF world with floor contact and posture springs."""
    if (
        skel_obj is None
        or len(skel_obj.joint_positions) == 0
        or len(skel_obj.joint_positions[0]) == 0
    ):
        cx, cy, cz = (
            float(com_start[0]),
            float(max(ground_y_m + 0.1, com_start[1])),
            float(com_start[2]),
        )
        xml = (
            '<mujoco model="synapse_humanoid_eval">\n'
            f'  <option gravity="0 {-gravity:.4f} 0" timestep="0.002" integrator="implicitfast"/>\n'
            "  <worldbody>\n"
            f'    <geom name="floor" type="plane" pos="0 {ground_y_m:.4f} 0" zaxis="0 1 0"'
            ' size="10 10 0.1" contype="2" conaffinity="1" condim="3" friction="0.8 0.005 0.0001"/>\n'
            f'    <body name="pelvis_com" pos="{cx:.5f} {cy:.5f} {cz:.5f}">\n'
            '      <joint type="free" name="root_free"/>\n'
            '      <inertial pos="0 0 0" mass="65.0" diaginertia="1.5 1.5 1.5"/>\n'
            '      <geom type="capsule" size="0.12 0.25" contype="1" conaffinity="2"/>\n'
            "    </body>\n"
            "  </worldbody>\n"
            "</mujoco>"
        )
        return xml, 1

    p0 = np.asarray(skel_obj.joint_positions[0], dtype=np.float64)
    num_j = int(p0.shape[0])
    names = list(skel_obj.joint_names)
    if len(names) < num_j:
        names.extend(f"joint_{i}" for i in range(len(names), num_j))
    parents = list(skel_obj.parent_indices)
    if len(parents) < num_j:
        parents.extend(-1 for _ in range(len(parents), num_j))

    children: dict[int, list[int]] = {i: [] for i in range(num_j)}
    roots: list[int] = []
    for idx in range(num_j):
        p_idx = int(parents[idx])
        if p_idx < 0 or p_idx >= num_j or p_idx == idx:
            roots.append(idx)
        else:
            children[p_idx].append(idx)
    if not roots:
        roots = [0]

    visited: set[int] = set()
    body_count = 0
    lines: list[str] = [
        '<mujoco model="synapse_articulated_humanoid_eval">',
        f'  <option gravity="0 {-gravity:.4f} 0" timestep="0.002" integrator="implicitfast"/>',
        "  <worldbody>",
        (
            f'    <geom name="floor" type="plane" pos="0 {ground_y_m:.4f} 0" zaxis="0 1 0"'
            ' size="10 10 0.1" contype="2" conaffinity="1" condim="3" friction="0.8 0.005 0.0001"/>'
        ),
    ]

    def _emit_body(j_idx: int, parent_idx: int | None, indent: int) -> None:
        nonlocal body_count
        if j_idx in visited:
            return
        visited.add(j_idx)
        body_count += 1
        pad = " " * indent
        bname = _sanitize_mjcf_name(names[j_idx], j_idx)
        is_root = parent_idx is None
        mass, radius = _body_mass_and_radius(names[j_idx], is_root)
        inertia = max(0.01, mass * 0.012)

        if is_root:
            pos = p0[j_idx]
            lines.append(f'{pad}<body name="{bname}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}">')
            lines.append(f'{pad}  <joint type="free" name="{bname}_free"/>')
            lines.append(
                f'{pad}  <inertial pos="0 0 0" mass="{mass:.3f}" '
                f'diaginertia="{inertia:.4f} {inertia:.4f} {inertia:.4f}"/>'
            )
            lines.append(
                f'{pad}  <geom name="{bname}_geom" type="sphere" size="{radius:.4f}" '
                'contype="1" conaffinity="3"/>'
            )
        else:
            assert parent_idx is not None
            offset = p0[j_idx] - p0[parent_idx]
            seg_len = float(np.linalg.norm(offset))
            lines.append(
                f'{pad}<body name="{bname}" pos="{offset[0]:.5f} {offset[1]:.5f} {offset[2]:.5f}">'
            )
            lines.append(
                f'{pad}  <joint type="ball" name="{bname}_ball" '
                'stiffness="35.0" damping="6.0" armature="0.02"/>'
            )
            lines.append(
                f'{pad}  <inertial pos="0 0 0" mass="{mass:.3f}" '
                f'diaginertia="{inertia:.4f} {inertia:.4f} {inertia:.4f}"/>'
            )
            if seg_len >= 1e-3:
                # Start capsule 15% away from parent joint to avoid artificial
                # overlap at the shared parent socket while preserving full limb collision.
                s_off = -0.85 * offset
                lines.append(
                    f'{pad}  <geom name="{bname}_geom" type="capsule" '
                    f'fromto="{s_off[0]:.5f} {s_off[1]:.5f} {s_off[2]:.5f} 0 0 0" '
                    f'size="{radius:.4f}" contype="1" conaffinity="3"/>'
                )
            else:
                lines.append(
                    f'{pad}  <geom name="{bname}_geom" type="sphere" size="{radius:.4f}" '
                    'contype="1" conaffinity="3"/>'
                )

        for c_idx in children.get(j_idx, []):
            _emit_body(c_idx, j_idx, indent + 2)
        lines.append(f"{pad}</body>")

    for r_idx in roots:
        _emit_body(r_idx, None, 4)

    lines.append("  </worldbody>")
    # Exclude direct sibling bodies attached to the same parent joint (and
    # grandparent-grandchild socket contacts) while keeping all non-adjacent
    # limb-to-torso / limb-to-limb self-collisions active.
    exclude_pairs: list[tuple[str, str]] = []
    for p_idx, child_list in children.items():
        for i in range(len(child_list)):
            bi = _sanitize_mjcf_name(names[child_list[i]], child_list[i])
            for k in range(i + 1, len(child_list)):
                bk = _sanitize_mjcf_name(names[child_list[k]], child_list[k])
                exclude_pairs.append((bi, bk))
        gp = int(parents[p_idx]) if 0 <= p_idx < len(parents) else -1
        if 0 <= gp < num_j and gp != p_idx:
            bgp = _sanitize_mjcf_name(names[gp], gp)
            for c_idx in child_list:
                bc = _sanitize_mjcf_name(names[c_idx], c_idx)
                exclude_pairs.append((bgp, bc))
    if exclude_pairs:
        lines.append("  <contact>")
        for b1, b2 in exclude_pairs:
            lines.append(f'    <exclude body1="{b1}" body2="{b2}"/>')
        lines.append("  </contact>")
    lines.append("</mujoco>")
    return "\n".join(lines), max(1, body_count)


def _segment_segment_distance(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> float:
    """Exact minimum Euclidean distance between two 3D line segments [p1, q1] and [p2, q2]."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))
    if a <= 1e-12 and e <= 1e-12:
        return float(np.linalg.norm(r))
    if a <= 1e-12:
        s = 0.0
        t = float(np.clip(f / e, 0.0, 1.0))
    else:
        c = float(np.dot(d1, r))
        if e <= 1e-12:
            t = 0.0
            s = float(np.clip(-c / a, 0.0, 1.0))
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0)) if denom > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t = 1.0
                s = float(np.clip((b - c) / a, 0.0, 1.0))
    c1 = p1 + d1 * s
    c2 = p2 + d2 * t
    return float(np.linalg.norm(c1 - c2))


def _detect_multiframe_limb_self_collision(
    skel_obj: RecoveredSkeleton | None,
) -> tuple[float, int]:
    """Detect non-adjacent limb-capsule self-collisions across all sequence frames."""
    if skel_obj is None or len(skel_obj.joint_positions) == 0:
        return 0.0, 0
    pos = np.asarray(skel_obj.joint_positions, dtype=np.float64)
    num_t, num_j = int(pos.shape[0]), int(pos.shape[1])
    names = list(skel_obj.joint_names)
    if len(names) < num_j:
        names.extend(f"joint_{i}" for i in range(len(names), num_j))
    parents = list(skel_obj.parent_indices)
    if len(parents) < num_j:
        parents.extend(-1 for _ in range(len(parents), num_j))

    # Build capsule segments (child_idx, parent_idx, radius)
    segs: list[tuple[int, int, float]] = []
    for j in range(num_j):
        p = int(parents[j])
        is_root = p < 0 or p >= num_j or p == j
        _, rad = _body_mass_and_radius(names[j], is_root)
        segs.append((j, j if is_root else p, rad))

    max_pen_m = 0.0
    pen_pairs = 0
    for t in range(num_t):
        pts = pos[t]
        for i in range(len(segs)):
            ci, pi, ri = segs[i]
            p_start_i = pts[pi] + 0.15 * (pts[ci] - pts[pi])
            gp_i = int(parents[pi]) if 0 <= pi < num_j else -1
            for k in range(i + 1, len(segs)):
                ck, pk, rk = segs[k]
                gp_k = int(parents[pk]) if 0 <= pk < num_j else -1
                # Skip adjacent, sibling-at-same-joint, and grandparent-child capsules
                if ci in (ck, pk) or pi in (ck, pk) or gp_i == ck or gp_k == ci:
                    continue
                p_start_k = pts[pk] + 0.15 * (pts[ck] - pts[pk])
                dist = _segment_segment_distance(p_start_i, pts[ci], p_start_k, pts[ck])
                pen = (ri + rk) - dist
                if pen > 1e-4:
                    pen_pairs += 1
                    if pen > max_pen_m:
                        max_pen_m = pen
    return float(max_pen_m * 100.0), int(pen_pairs)


class MuJoCoPhysicsEvaluator:
    """High-precision MuJoCo physics evaluator (requires optional ``synapse[physics]``)."""

    def __init__(self, config: PhysicsEvaluationConfig | None = None) -> None:
        self.config = config or PhysicsEvaluationConfig()
        self._analytical = AnalyticalPhysicsEvaluator(self.config)
        self._fitter = Humanoid53SkeletonFitter(frame_rate=self.config.frame_rate)

    @staticmethod
    def _import_mujoco() -> Any:
        try:
            import mujoco

            return mujoco
        except ImportError as exc:
            raise BackendUnavailableError(
                f"MuJoCo physics evaluator requires optional 'mujoco' package: {exc}",
                agent_fix_hint="Install optional physics extra via 'pip install synapse[physics]' or use AnalyticalPhysicsEvaluator.",
            ) from exc

    def _resolve_skeleton(
        self,
        *,
        skeleton: RecoveredSkeleton | np.ndarray | None,
        vertices_seq: np.ndarray | None,
        bone_indices: dict[str, list[int]] | None,
    ) -> RecoveredSkeleton | None:
        if isinstance(skeleton, RecoveredSkeleton):
            return skeleton
        if skeleton is not None:
            return self._fitter.fit_from_keypoints(np.asarray(skeleton, dtype=np.float64))
        if vertices_seq is not None:
            return self._fitter.fit_from_vertices(
                np.asarray(vertices_seq, dtype=np.float64),
                bone_indices=bone_indices,
            )
        return None

    def evaluate(
        self,
        *,
        skeleton: RecoveredSkeleton | np.ndarray | None = None,
        vertices_seq: np.ndarray | None = None,
        bone_indices: dict[str, list[int]] | None = None,
        mjcf_xml: str | None = None,
        sim_steps: int = 20,
    ) -> PhysicsEvaluationResult:
        """Run analytical + articulated MuJoCo contact/dynamics verification.

        Raises:
            BackendUnavailableError: (ExitCode 30) if ``mujoco`` is not installed.
            PhysicsSolverError: (ExitCode 62) if model build fails or simulation diverges.
        """
        mujoco = self._import_mujoco()

        skel_obj = self._resolve_skeleton(
            skeleton=skeleton,
            vertices_seq=vertices_seq,
            bone_indices=bone_indices,
        )
        base_res = self._analytical.evaluate(
            skeleton=skel_obj if skel_obj is not None else skeleton,
            vertices_seq=vertices_seq,
            bone_indices=bone_indices,
        )
        com_traj = np.asarray(base_res.com_trajectory, dtype=np.float64)
        com0 = com_traj[0] if len(com_traj) > 0 else np.array([0.0, 0.9, 0.0], dtype=np.float64)

        if mjcf_xml is not None:
            xml = mjcf_xml
            body_count = 1
        else:
            xml, body_count = _build_articulated_mjcf(
                skel_obj,
                com0,
                self.config.gravity_m_s2,
                ground_y_m=self.config.ground_y_m,
            )

        n_steps = max(1, int(sim_steps))
        qacc_norms: list[float] = []
        qacc_rms_vals: list[float] = []
        com_drifts: list[float] = []
        mj_self_collision_pen_cm = 0.0
        mj_self_collision_pairs = 0
        tracked_frames = 0

        try:
            model = mujoco.MjModel.from_xml_string(xml)
            data = mujoco.MjData(model)
            model_nbody = getattr(model, "nbody", None)
            if isinstance(model_nbody, int) and model_nbody > 1:
                body_count = max(body_count, model_nbody - 1)

            floor_geom_id = -1
            if callable(getattr(mujoco, "mj_name2id", None)) and hasattr(mujoco, "mjtObj"):
                try:
                    floor_geom_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
                except Exception:
                    floor_geom_id = -1

            # Initialize translational velocity from recovered CoM sequence if available
            dt_clip = 1.0 / max(
                float(
                    (skel_obj.frame_rate if skel_obj is not None else None)
                    or self.config.frame_rate
                ),
                1e-6,
            )
            if (
                mjcf_xml is None
                and skel_obj is not None
                and len(com_traj) >= 2
                and isinstance(getattr(data, "qvel", None), np.ndarray)
                and len(data.qvel) >= 3
            ):
                data.qvel[:3] = (com_traj[1] - com_traj[0]) / dt_clip

            if callable(getattr(mujoco, "mj_forward", None)):
                mujoco.mj_forward(model, data)

            init_qpos = np.asarray(data.qpos, dtype=np.float64)
            init_root = init_qpos[:3].copy() if init_qpos.size >= 3 else com0.copy()
            has_subtree_com = (
                isinstance(getattr(data, "subtree_com", None), np.ndarray)
                and data.subtree_com.ndim == 2
                and data.subtree_com.shape[0] > 0
            )
            init_com = (
                np.asarray(data.subtree_com[0], dtype=np.float64).copy()
                if has_subtree_com
                else init_root
            )

            # Multi-frame PD trajectory tracking + live MuJoCo body-to-body self-collision scan
            kp_root = 45.0
            kd_root = 8.0
            n_frames_seq = len(com_traj) if (mjcf_xml is None and len(com_traj) > 0) else 0
            total_steps = max(n_steps, min(n_frames_seq * 4, 200)) if n_frames_seq > 1 else n_steps

            for step_i in range(total_steps):
                target_com_step = (
                    init_com
                    + (
                        com_traj[
                            min(n_frames_seq - 1, (step_i * n_frames_seq) // max(total_steps, 1))
                        ]
                        - com0
                    )
                    if n_frames_seq > 1
                    else init_com
                )
                if (
                    n_frames_seq > 1
                    and isinstance(getattr(data, "qpos", None), np.ndarray)
                    and len(data.qpos) >= 3
                    and isinstance(getattr(data, "qvel", None), np.ndarray)
                    and len(data.qvel) >= 3
                    and isinstance(getattr(data, "qfrc_applied", None), np.ndarray)
                    and len(data.qfrc_applied) >= 3
                ):
                    f_idx = min(n_frames_seq - 1, (step_i * n_frames_seq) // max(total_steps, 1))
                    tracked_frames = max(tracked_frames, f_idx + 1)
                    target_pos = com_traj[f_idx]
                    target_vel = (
                        com_traj[min(n_frames_seq - 1, f_idx + 1)] - com_traj[f_idx]
                    ) / dt_clip
                    pos_err = target_pos - np.asarray(data.qpos[:3], dtype=np.float64)
                    vel_err = target_vel - np.asarray(data.qvel[:3], dtype=np.float64)
                    data.qfrc_applied[:3] = kp_root * pos_err + kd_root * vel_err

                mujoco.mj_step(model, data)

                # Inspect real MuJoCo contacts for body-to-body self-collision (excluding floor)
                ncon = int(getattr(data, "ncon", 0) or 0)
                contacts_arr = getattr(data, "contact", None)
                if ncon > 0 and contacts_arr is not None:
                    for c_i in range(ncon):
                        c_obj = contacts_arr[c_i]
                        g1 = int(getattr(c_obj, "geom1", -1))
                        g2 = int(getattr(c_obj, "geom2", -1))
                        dist_c = float(getattr(c_obj, "dist", 0.0))
                        if (
                            g1 != floor_geom_id
                            and g2 != floor_geom_id
                            and g1 != g2
                            and dist_c < -1e-4
                        ):
                            mj_self_collision_pairs += 1
                            mj_self_collision_pen_cm = max(
                                mj_self_collision_pen_cm, -dist_c * 100.0
                            )

                qacc = np.asarray(data.qacc, dtype=np.float64)
                qpos = np.asarray(data.qpos, dtype=np.float64)
                if not (np.all(np.isfinite(qacc)) and np.all(np.isfinite(qpos))):
                    raise PhysicsSolverError(
                        "MuJoCo solver produced non-finite qacc/qpos instability.",
                        agent_fix_hint="Reduce simulation timestep or verify non-degenerate initial body geometry.",
                    )
                qacc_norms.append(float(np.linalg.norm(qacc)))
                qacc_rms_vals.append(float(np.sqrt(np.mean(qacc * qacc))) if qacc.size > 0 else 0.0)
                cur_com = (
                    np.asarray(data.subtree_com[0], dtype=np.float64)
                    if has_subtree_com
                    else (qpos[:3] if qpos.size >= 3 else init_com)
                )
                com_drifts.append(float(np.linalg.norm(cur_com - target_com_step)))
        except PhysicsSolverError:
            raise
        except Exception as exc:
            raise PhysicsSolverError(
                f"MuJoCo simulation failed: {exc}",
                agent_fix_hint="Check MJCF XML definition or solver constraints.",
            ) from exc

        # Multi-frame capsule self-collision cross-check across all input skeleton frames
        seq_self_pen_cm, seq_self_pairs = _detect_multiframe_limb_self_collision(skel_obj)
        total_self_pen_cm = max(mj_self_collision_pen_cm, seq_self_pen_cm)
        total_self_pairs = max(mj_self_collision_pairs, seq_self_pairs)

        mean_qacc_norm = float(np.mean(qacc_norms)) if qacc_norms else 0.0
        mean_qacc_rms = float(np.mean(qacc_rms_vals)) if qacc_rms_vals else 0.0
        final_qacc_norm = qacc_norms[-1] if qacc_norms else 0.0
        max_com_drift = float(max(com_drifts)) if com_drifts else 0.0
        if not (
            math.isfinite(final_qacc_norm)
            and math.isfinite(mean_qacc_norm)
            and math.isfinite(max_com_drift)
        ):
            raise PhysicsSolverError(
                "MuJoCo final dynamic residual is non-finite.",
                agent_fix_hint="Verify initial contact clearances.",
            )

        g = max(float(self.config.gravity_m_s2), 1e-3)
        excess_acc = max(0.0, mean_qacc_rms - 2.0 * g) / g
        s_acc = 1.0 / (1.0 + 0.5 * excess_acc)
        s_drift = 1.0 / (1.0 + (max_com_drift / 0.25))
        mj_score = float(np.clip(0.5 * s_acc + 0.5 * s_drift, 0.0, 1.0))

        combined_score = float(np.clip(0.65 * base_res.physics_score + 0.35 * mj_score, 0.0, 1.0))
        failure_reasons = list(base_res.failure_reasons)
        passed = bool(base_res.passed)
        if any("Unphysical floating/levitating" in r for r in failure_reasons):
            mj_score = 0.0
            combined_score = 0.0
            passed = False
        if mj_score < 0.35:
            passed = False
            failure_reasons.append(
                f"MuJoCo dynamic instability: score={mj_score:.3f} < 0.35 "
                f"(com_drift={max_com_drift:.3f}m, mean_qacc={mean_qacc_norm:.2f})."
            )
        if total_self_pen_cm > float(self.config.max_penetration_depth_cm):
            passed = False
            pen_excess = total_self_pen_cm - float(self.config.max_penetration_depth_cm)
            pen_factor = 1.0 / (
                1.0 + pen_excess / max(float(self.config.max_penetration_depth_cm), 0.5)
            )
            combined_score = float(np.clip(combined_score * pen_factor * 0.5, 0.0, 0.49))
            failure_reasons.append(
                f"MuJoCo limb self-collision detected: penetration={total_self_pen_cm:.2f}cm "
                f"> {self.config.max_penetration_depth_cm:.2f}cm ({total_self_pairs} contact pair(s))."
            )

        metrics = dict(base_res.metrics)
        metrics["mujoco_qacc_norm"] = round(final_qacc_norm, 6)
        metrics["mujoco_mean_qacc_norm"] = round(mean_qacc_norm, 6)
        metrics["mujoco_qacc_rms"] = round(mean_qacc_rms, 6)
        metrics["mujoco_com_drift_m"] = round(max_com_drift, 6)
        metrics["mujoco_stability_score"] = round(mj_score, 6)
        metrics["mujoco_articulated_bodies"] = float(body_count)
        metrics["mujoco_tracked_frames"] = float(tracked_frames)
        metrics["mujoco_self_collision_penetration_cm"] = round(total_self_pen_cm, 6)
        metrics["mujoco_self_collision_pairs"] = float(total_self_pairs)
        metrics["physics_score"] = round(combined_score, 6)

        eff_pen_cm = max(float(base_res.penetration_depth_cm), total_self_pen_cm)
        eff_pen_pairs = max(int(base_res.penetration_pair_count), total_self_pairs)

        return base_res.model_copy(
            update={
                "backend": "mujoco",
                "passed": passed,
                "physics_score": round(combined_score, 6),
                "penetration_depth_cm": round(eff_pen_cm, 6),
                "penetration_pair_count": eff_pen_pairs,
                "failure_reasons": failure_reasons,
                "metrics": metrics,
            }
        )
