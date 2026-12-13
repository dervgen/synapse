"""Zero-MuJoCo Analytical Physics Evaluator in Y-up convention (SYN-RFC-0070 M68).

Evaluates:
  - Right-handed Y-up Zero-Moment Point (ZMP) stability margin against stance
    XZ foot support hull:
        p_zmp_x = x_com - ((y_com - y_floor) / (g + ddy_com)) * ddx_com
        p_zmp_z = z_com - ((y_com - y_floor) / (g + ddy_com)) * ddz_com
  - Continuous mesh / body-segment interpenetration depth (cm) via KDTree/BVH
    proximity and ground-plane penetration
  - Foot stance skating velocity (cm/s) and continuous ``physics_score`` in [0, 1]
"""

from __future__ import annotations

import math

import numpy as np

from synapse.physics.kinematic_validator import KinematicValidator
from synapse.physics.schemas import (
    PhysicsEvaluationConfig,
    PhysicsEvaluationResult,
    RecoveredSkeleton,
)
from synapse.physics.skeleton_recovery import Humanoid53SkeletonFitter

__all__ = [
    "AnalyticalPhysicsEvaluator",
]


def _min_distance_point_to_2d_hull(pt_xz: np.ndarray, hull_pts_xz: np.ndarray) -> float:
    """Compute signed distance (m) from 2D point *pt_xz* to convex/expanded support polygon.

    Positive inside support polygon, negative outside.
    """
    n = len(hull_pts_xz)
    if n == 0:
        return 0.0
    if n == 1:
        # Distance from circle center
        return -float(np.linalg.norm(pt_xz - hull_pts_xz[0]))
    if n == 2:
        a, b = hull_pts_xz[0], hull_pts_xz[1]
        ab = b - a
        ab_len_sq = float(np.dot(ab, ab))
        if ab_len_sq < 1e-12:
            return -float(np.linalg.norm(pt_xz - a))
        t = max(0.0, min(1.0, float(np.dot(pt_xz - a, ab) / ab_len_sq)))
        proj = a + t * ab
        return -float(np.linalg.norm(pt_xz - proj))

    # Andrew's monotone chain convex hull in 2D
    pts_sorted = hull_pts_xz[np.lexsort((hull_pts_xz[:, 1], hull_pts_xz[:, 0]))]

    def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[np.ndarray] = []
    for p in pts_sorted:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 1e-12:
            lower.pop()
        lower.append(p)
    upper: list[np.ndarray] = []
    for p in pts_sorted[::-1]:
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 1e-12:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        center = np.mean(hull_pts_xz, axis=0)
        return -float(np.linalg.norm(pt_xz - center))

    # Signed edge distances (positive inward for CCW hull)
    signed_dists: list[float] = []
    m = len(hull)
    min_seg_dist = float("inf")
    all_inside = True
    for i in range(m):
        p1, p2 = hull[i], hull[(i + 1) % m]
        edge = p2 - p1
        edge_len = float(np.linalg.norm(edge))
        if edge_len < 1e-12:
            continue
        # For CCW hull, inward normal is (-dy, dx) / len
        inward = np.array([-edge[1], edge[0]], dtype=np.float64) / edge_len
        sd = float(np.dot(pt_xz - p1, inward))
        signed_dists.append(sd)
        if sd < 0.0:
            all_inside = False
        t = max(0.0, min(1.0, float(np.dot(pt_xz - p1, edge) / (edge_len * edge_len))))
        seg_d = float(np.linalg.norm(pt_xz - (p1 + t * edge)))
        min_seg_dist = min(min_seg_dist, seg_d)

    if all_inside and signed_dists:
        return float(min(signed_dists))
    return -float(min_seg_dist)


def _compute_continuous_penetration_cm(
    vertices_seq: np.ndarray,
    *,
    ground_y_m: float,
    env_points: np.ndarray | None = None,
    bone_indices: dict[str, list[int]] | None = None,
) -> tuple[float, int]:
    """Compute continuous interpenetration depth in cm against floor, env, or non-adjacent limbs."""
    pen_depth_m = 0.0
    pair_count = 0

    # 1. Floor penetration (Y < ground_y)
    min_y = float(np.min(vertices_seq[:, :, 1]))
    if min_y < ground_y_m:
        pen_depth_m = max(pen_depth_m, float(ground_y_m - min_y))
        pair_count += int(np.sum(vertices_seq[:, :, 1] < ground_y_m))

    # 2. Environment collision / proximity overlap if env surface supplied
    if env_points is not None and len(env_points) > 0:
        env = np.asarray(env_points, dtype=np.float64)
        sample_v = vertices_seq.reshape(-1, 3)
        try:
            from scipy.spatial import cKDTree

            tree = cKDTree(env)
            dists, _ = tree.query(sample_v)
        except ImportError:
            diff = sample_v[:512, np.newaxis, :] - env[np.newaxis, :512, :]
            dists = np.sqrt(np.sum(diff * diff, axis=-1).min(axis=1))
        overlap_thresh = 0.005  # 5mm skin clearance threshold
        penetrating = dists < overlap_thresh
        if np.any(penetrating):
            pen_depth_m = max(pen_depth_m, float(np.max(overlap_thresh - dists[penetrating])))
            pair_count += int(np.sum(penetrating))

    # 3. Non-adjacent humanoid limb vs torso penetration when bone_indices provided
    if bone_indices:
        torso_idxs = bone_indices.get("torso", [])
        limb_keys = ("left_hand", "right_hand", "left_foot", "right_foot")
        if torso_idxs:
            for frame_idx in range(vertices_seq.shape[0]):
                # PR-FIX-08: Per-frame torso AABB (was: frame-0 only → false
                # positive on rigid translation).
                t_pts = vertices_seq[frame_idx, torso_idxs, :]
                t_min = np.min(t_pts, axis=0)
                t_max = np.max(t_pts, axis=0)
                for l_key in limb_keys:
                    l_idxs = bone_indices.get(l_key, [])
                    if not l_idxs:
                        continue
                    l_pts = vertices_seq[frame_idx, l_idxs, :]
                    inside = np.all((l_pts > t_min + 0.02) & (l_pts < t_max - 0.02), axis=-1)
                    if np.any(inside):
                        center = 0.5 * (t_min + t_max)
                        half_ext = 0.5 * (t_max - t_min)
                        margin = np.min(half_ext - np.abs(l_pts[inside] - center), axis=-1)
                        pen_depth_m = max(pen_depth_m, float(np.max(margin)))
                        pair_count += int(np.sum(inside))

    return round(pen_depth_m * 100.0, 6), pair_count


def _segment_mass_weights(joint_names: list[str], num_joints: int) -> np.ndarray:
    """Anthropometric (Winter/Dempster) segment-mass weights normalized over present joints."""
    weights = np.ones((num_joints,), dtype=np.float64)
    for i in range(num_joints):
        low = joint_names[i].lower() if i < len(joint_names) else ""
        if any(tok in low for tok in ("pelvis", "hips", "root")):
            weights[i] = 0.142
        elif any(tok in low for tok in ("spine", "chest", "torso", "trunk")):
            weights[i] = 0.120
        elif any(tok in low for tok in ("head", "neck")):
            weights[i] = 0.081
        elif any(tok in low for tok in ("thigh", "hip", "upper_leg")):
            weights[i] = 0.100
        elif any(tok in low for tok in ("shin", "calf", "knee", "lower_leg")):
            weights[i] = 0.0465
        elif any(tok in low for tok in ("foot", "ankle", "toe")):
            weights[i] = 0.0145
        elif any(tok in low for tok in ("shoulder", "upper_arm", "arm")):
            weights[i] = 0.028
        elif any(tok in low for tok in ("elbow", "forearm", "wrist", "hand")):
            weights[i] = 0.016
        else:
            weights[i] = 0.025
    total = float(np.sum(weights))
    return weights / max(total, 1e-12)


class AnalyticalPhysicsEvaluator:
    """Analytical Y-up physics evaluator computing ZMP, CoM, penetration, and skating."""

    def __init__(self, config: PhysicsEvaluationConfig | None = None) -> None:
        self.config = config or PhysicsEvaluationConfig()
        self._fitter = Humanoid53SkeletonFitter(frame_rate=self.config.frame_rate)
        self._kinematic = KinematicValidator(self.config)

    def evaluate(
        self,
        *,
        skeleton: RecoveredSkeleton | np.ndarray | None = None,
        vertices_seq: np.ndarray | None = None,
        bone_indices: dict[str, list[int]] | None = None,
        env_points: np.ndarray | None = None,
    ) -> PhysicsEvaluationResult:
        """Evaluate Y-up physics plausibility from skeleton and/or vertex trajectory."""
        skel_obj: RecoveredSkeleton
        if isinstance(skeleton, RecoveredSkeleton):
            skel_obj = skeleton
        elif skeleton is not None:
            skel_obj = self._fitter.fit_from_keypoints(np.asarray(skeleton, dtype=np.float64))
        elif vertices_seq is not None:
            skel_obj = self._fitter.fit_from_vertices(
                np.asarray(vertices_seq, dtype=np.float64),
                bone_indices=bone_indices,
            )
        else:
            return PhysicsEvaluationResult(
                passed=False,
                physics_score=0.0,
                backend="analytical",
                failure_reasons=["Empty physics input: provide either skeleton or vertices_seq."],
            )

        kin_res = self._kinematic.validate(skel_obj)
        joints = np.asarray(skel_obj.joint_positions, dtype=np.float64)
        num_t = int(joints.shape[0])
        dt = 1.0 / max(float(skel_obj.frame_rate or self.config.frame_rate), 1e-6)

        # Anthropometric segment-mass weighted CoM in Y-up coordinates (PR-M94-05)
        mass_w = _segment_mass_weights(list(skel_obj.joint_names), int(joints.shape[1]))
        com = np.tensordot(joints, mass_w, axes=([1], [0]))  # [T, 3] in Y-up
        if num_t >= 3:
            acc = np.zeros_like(com)
            acc[1:-1] = (com[2:] - 2.0 * com[1:-1] + com[:-2]) / (dt * dt)
            acc[0] = acc[1]
            acc[-1] = acc[-2]
        elif num_t == 2:
            acc = np.zeros_like(com)
        else:
            acc = np.zeros_like(com)

        name_to_idx = {n: i for i, n in enumerate(skel_obj.joint_names)}
        foot_idxs = [
            i for n, i in name_to_idx.items() if "foot" in n.lower() or "ankle" in n.lower()
        ]
        if not foot_idxs and joints.shape[1] >= 2:
            # Lowest-Y two joints act as support feet if unnamed custom skeleton
            y_means = np.mean(joints[:, :, 1], axis=0)
            foot_idxs = [int(i) for i in np.argsort(y_means)[:2]]

        y_floor = float(self.config.ground_y_m)
        g = float(self.config.gravity_m_s2)
        min_denom = float(self.config.min_airborne_denom_m_s2)
        zmp_margins: list[float] = []
        skating_vels: list[float] = []

        airborne_frames = 0
        for t in range(num_t):
            h_com = max(0.05, float(com[t, 1] - y_floor))
            denom = max(min_denom, g + float(acc[t, 1]))
            zmp_x = float(com[t, 0] - (h_com / denom) * float(acc[t, 0]))
            zmp_z = float(com[t, 2] - (h_com / denom) * float(acc[t, 2]))
            zmp_xz = np.array([zmp_x, zmp_z], dtype=np.float64)

            if foot_idxs:
                feet_t = joints[t, foot_idxs, :]
                contact_mask = feet_t[:, 1] <= (y_floor + self.config.foot_contact_height_m)
                if not np.any(contact_mask):
                    # Airborne frame: do NOT project airborne feet as a fake floor support polygon!
                    airborne_frames += 1
                    continue
                active_feet = feet_t[contact_mask]
                # Expand each grounded foot center by +/- support radius into convex polygon corners
                r = float(self.config.foot_support_radius_m)
                hull_pts = []
                for f_pos in active_feet:
                    fx, fz = float(f_pos[0]), float(f_pos[2])
                    hull_pts.extend(
                        [
                            [fx - r, fz - r],
                            [fx + r, fz - r],
                            [fx + r, fz + r],
                            [fx - r, fz + r],
                        ]
                    )
                margin_t = _min_distance_point_to_2d_hull(
                    zmp_xz, np.asarray(hull_pts, dtype=np.float64)
                )
                zmp_margins.append(margin_t)

                if t > 0:
                    for f_idx in foot_idxs:
                        if joints[t, f_idx, 1] <= (
                            y_floor + self.config.foot_contact_height_m
                        ) and joints[t - 1, f_idx, 1] <= (
                            y_floor + self.config.foot_contact_height_m
                        ):
                            dx = float(joints[t, f_idx, 0] - joints[t - 1, f_idx, 0])
                            dz = float(joints[t, f_idx, 2] - joints[t - 1, f_idx, 2])
                            skating_vels.append(math.hypot(dx, dz) / dt * 100.0)

        zmp_margin = float(min(zmp_margins)) if zmp_margins else 0.0
        skating_vel = float(max(skating_vels)) if skating_vels else 0.0
        unphysical_levitation = False
        if foot_idxs and num_t > 0:
            # Build per-frame airborne mask (no foot within contact height of ground)
            airborne_mask = np.array(
                [
                    all(
                        joints[t, f_idx, 1] > (y_floor + self.config.foot_contact_height_m)
                        for f_idx in foot_idxs
                    )
                    for t in range(num_t)
                ],
                dtype=bool,
            )
            if airborne_frames == num_t:
                mean_ay = float(np.mean(acc[:, 1])) if num_t >= 3 else 0.0
                if num_t < 3 or mean_ay > -0.5 * g:
                    unphysical_levitation = True
                    min_foot_clearance = float(np.min(joints[:, foot_idxs, 1]) - y_floor)
                    zmp_margin = -max(min_foot_clearance, 0.05)
            else:
                # Detect sustained partial-horizon hover (e.g., 1 grounded frame + 99 hovering frames):
                # any contiguous airborne run >= max(5 frames, 0.25s) with mean vertical accel > -0.5*g
                min_hover_frames = max(5, round(0.25 / max(dt, 1e-4)))
                run_start = -1
                for t in range(num_t + 1):
                    is_air = bool(airborne_mask[t]) if t < num_t else False
                    if is_air and run_start < 0:
                        run_start = t
                    elif not is_air and run_start >= 0:
                        run_len = t - run_start
                        if run_len >= min_hover_frames:
                            seg_ay = float(np.mean(acc[run_start:t, 1]))
                            if seg_ay > -0.5 * g:
                                unphysical_levitation = True
                                seg_clear = float(
                                    np.min(joints[run_start:t, foot_idxs, 1]) - y_floor
                                )
                                zmp_margin = min(zmp_margin, -max(seg_clear, 0.05))
                                break
                        run_start = -1

        pen_cm = 0.0
        pen_pairs = 0
        if vertices_seq is not None:
            v_arr = np.asarray(vertices_seq, dtype=np.float64)
            if v_arr.ndim == 2:
                v_arr = v_arr[np.newaxis, :, :]
            pen_cm, pen_pairs = _compute_continuous_penetration_cm(
                v_arr,
                ground_y_m=y_floor,
                env_points=env_points,
                bone_indices=bone_indices,
            )
        else:
            # Check skeletal foot/joint penetration below ground plane
            min_joint_y = float(np.min(joints[:, :, 1]))
            if min_joint_y < y_floor:
                pen_cm = round((y_floor - min_joint_y) * 100.0, 6)
                pen_pairs = int(np.sum(joints[:, :, 1] < y_floor))

        failure_reasons: list[str] = []
        if unphysical_levitation:
            failure_reasons.append(
                f"Unphysical floating/levitating pose: zero ground contact across all {num_t} frame(s)."
            )
        if zmp_margin < self.config.zmp_margin_min_m:
            failure_reasons.append(
                f"ZMP instability: margin={zmp_margin:.4f}m < min={self.config.zmp_margin_min_m:.4f}m."
            )
        if pen_cm > self.config.max_penetration_depth_cm:
            failure_reasons.append(
                f"Penetration depth {pen_cm:.2f}cm > max {self.config.max_penetration_depth_cm:.2f}cm."
            )
        if not kin_res.passed:
            if kin_res.bone_length_drift_pct > self.config.max_bone_length_drift_pct:
                failure_reasons.append(
                    f"Bone length drift {kin_res.bone_length_drift_pct:.2f}% > {self.config.max_bone_length_drift_pct:.2f}%."
                )
            if kin_res.foot_sliding_cm > self.config.max_foot_sliding_cm:
                failure_reasons.append(
                    f"Foot sliding {kin_res.foot_sliding_cm:.2f}cm > {self.config.max_foot_sliding_cm:.2f}cm."
                )
            if kin_res.max_angular_velocity_rad_s > self.config.max_angular_velocity_rad_s:
                failure_reasons.append(
                    f"Angular velocity {kin_res.max_angular_velocity_rad_s:.2f} rad/s > "
                    f"max {self.config.max_angular_velocity_rad_s:.2f} rad/s."
                )
            failure_reasons.extend(kin_res.joint_limit_violations)

        # Smooth physics quality score in [0, 1]
        s_zmp = 0.5 + 0.5 * math.tanh((zmp_margin - self.config.zmp_margin_min_m) * 8.0)
        s_pen = 1.0 / (1.0 + (pen_cm / max(self.config.max_penetration_depth_cm, 1e-3)))
        s_slip = 1.0 / (
            1.0 + (kin_res.foot_sliding_cm / max(self.config.max_foot_sliding_cm, 1e-3))
        )
        s_bone = 1.0 / (
            1.0 + (kin_res.bone_length_drift_pct / max(self.config.max_bone_length_drift_pct, 1e-3))
        )
        s_ang_limit = (
            1.0
            if not kin_res.joint_limit_violations
            else max(0.2, 1.0 - 0.25 * len(kin_res.joint_limit_violations))
        )
        ang_vel_excess = max(
            0.0, kin_res.max_angular_velocity_rad_s - self.config.max_angular_velocity_rad_s
        )
        s_ang_vel = 1.0 / (
            1.0 + (ang_vel_excess / max(self.config.max_angular_velocity_rad_s, 1e-3))
        )
        s_ang = min(s_ang_limit, s_ang_vel)
        score = float(
            np.clip(
                0.30 * s_zmp + 0.25 * s_pen + 0.25 * s_slip + 0.10 * s_bone + 0.10 * s_ang, 0.0, 1.0
            )
        )
        if unphysical_levitation:
            score = 0.0

        metrics = {
            "zmp_margin_m": round(zmp_margin, 6),
            "zmp_margin": round(zmp_margin, 6),
            "penetration_depth_cm": pen_cm,
            "skating_velocity_cm_s": round(skating_vel, 6),
            "foot_sliding_cm": kin_res.foot_sliding_cm,
            "bone_length_drift_pct": kin_res.bone_length_drift_pct,
            "max_angular_velocity_rad_s": kin_res.max_angular_velocity_rad_s,
            "physics_score": round(score, 6),
        }

        return PhysicsEvaluationResult(
            passed=len(failure_reasons) == 0,
            physics_score=round(score, 6),
            zmp_margin_m=round(zmp_margin, 6),
            com_trajectory=com.tolist(),
            penetration_depth_cm=pen_cm,
            penetration_pair_count=pen_pairs,
            skating_velocity_cm_s=round(skating_vel, 6),
            foot_sliding_cm=kin_res.foot_sliding_cm,
            kinematic_result=kin_res,
            backend="analytical",
            failure_reasons=failure_reasons,
            metrics=metrics,
        )
