"""Kinematic validator checking bone stability, angular limits, velocities, and foot slip."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from synapse.metrics.roundtrip import foot_sliding_cm
from synapse.physics.schemas import (
    JointLimitRule,
    KinematicValidationResult,
    PhysicsEvaluationConfig,
    RecoveredSkeleton,
)

__all__ = [
    "DEFAULT_JOINT_LIMIT_RULES",
    "KinematicValidator",
]

DEFAULT_JOINT_LIMIT_RULES: tuple[JointLimitRule, ...] = (
    JointLimitRule(
        triplet_names=("left_thigh", "left_shin", "left_foot"),
        min_angle_deg=25.0,
        max_angle_deg=180.0,
    ),
    JointLimitRule(
        triplet_names=("right_thigh", "right_shin", "right_foot"),
        min_angle_deg=25.0,
        max_angle_deg=180.0,
    ),
    JointLimitRule(
        triplet_names=("left_upper_arm", "left_forearm", "left_hand"),
        min_angle_deg=20.0,
        max_angle_deg=180.0,
    ),
    JointLimitRule(
        triplet_names=("right_upper_arm", "right_forearm", "right_hand"),
        min_angle_deg=20.0,
        max_angle_deg=180.0,
    ),
)


class KinematicValidator:
    """Validate skeleton motion consistency in right-handed Y-up coordinates."""

    def __init__(
        self,
        config: PhysicsEvaluationConfig | None = None,
        joint_rules: Sequence[JointLimitRule] | None = None,
    ) -> None:
        self.config = config or PhysicsEvaluationConfig()
        self.joint_rules = tuple(joint_rules or DEFAULT_JOINT_LIMIT_RULES)

    def validate(
        self,
        skeleton: RecoveredSkeleton | np.ndarray,
        *,
        joint_names: Sequence[str] | None = None,
        parent_indices: Sequence[int] | None = None,
    ) -> KinematicValidationResult:
        """Compute bone drift %, angular velocity, joint limits, and foot stance slip."""
        if isinstance(skeleton, RecoveredSkeleton):
            joints = np.asarray(skeleton.joint_positions, dtype=np.float64)
            names = list(skeleton.joint_names)
            parents = list(skeleton.parent_indices)
            fps = float(skeleton.frame_rate or self.config.frame_rate)
        else:
            joints = np.asarray(skeleton, dtype=np.float64)
            if joints.ndim == 2:
                joints = joints[np.newaxis, :, :]
            num_j = int(joints.shape[1]) if joints.ndim >= 2 else 0
            names = (
                list(joint_names)
                if joint_names is not None
                else [f"joint_{i:02d}" for i in range(num_j)]
            )
            parents = (
                list(parent_indices)
                if parent_indices is not None
                else [-1, *list(range(max(0, num_j - 1)))]
            )
            fps = float(self.config.frame_rate)

        num_t, num_j, _ = joints.shape
        dt = 1.0 / max(fps, 1e-6)

        # 1. Bone length drift % (invariant to global rigid transforms)
        drift_pcts: list[float] = []
        bone_vectors: list[np.ndarray] = []
        for idx, p_idx in enumerate(parents):
            if p_idx < 0 or p_idx >= num_j:
                continue
            vecs = joints[:, idx, :] - joints[:, p_idx, :]
            lens = np.linalg.norm(vecs, axis=-1)
            med = float(np.median(lens))
            if med > 1e-6:
                rel_dev = np.max(np.abs(lens - med)) / med * 100.0
                drift_pcts.append(float(rel_dev))
            if num_t >= 2:
                norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
                bone_vectors.append(vecs / np.maximum(norms, 1e-8))

        bone_drift_pct = float(max(drift_pcts)) if drift_pcts else 0.0

        # 2. Max angular velocity rad/s across bone orientation transitions
        max_ang_vel = 0.0
        if num_t >= 2 and bone_vectors:
            for b_vecs in bone_vectors:
                dots = np.sum(b_vecs[1:] * b_vecs[:-1], axis=-1)
                dots = np.clip(dots, -1.0, 1.0)
                angles = np.arccos(dots)
                max_ang_vel = max(max_ang_vel, float(np.max(angles) / dt))

        # 3. Joint angle limits (hinge/flexion interior angle at middle joint)
        name_to_idx = {n: i for i, n in enumerate(names)}
        violations: list[str] = []
        for rule in self.joint_rules:
            a_n, b_n, c_n = rule.triplet_names
            if a_n not in name_to_idx or b_n not in name_to_idx or c_n not in name_to_idx:
                continue
            ia, ib, ic = name_to_idx[a_n], name_to_idx[b_n], name_to_idx[c_n]
            v1 = joints[:, ia, :] - joints[:, ib, :]
            v2 = joints[:, ic, :] - joints[:, ib, :]
            n1 = np.linalg.norm(v1, axis=-1)
            n2 = np.linalg.norm(v2, axis=-1)
            valid = (n1 > 1e-6) & (n2 > 1e-6)
            if not np.any(valid):
                continue
            cos_theta = np.sum(v1[valid] * v2[valid], axis=-1) / (n1[valid] * n2[valid])
            deg = np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0)))
            min_obs = float(np.min(deg))
            max_obs = float(np.max(deg))
            if min_obs < rule.min_angle_deg or max_obs > rule.max_angle_deg:
                violations.append(
                    f"{a_n}-{b_n}-{c_n}: angle_deg in [{min_obs:.1f}, {max_obs:.1f}] outside "
                    f"[{rule.min_angle_deg:.1f}, {rule.max_angle_deg:.1f}]"
                )

        # 4. Foot stance contact and sliding (Y-up!)
        foot_idxs = [
            i for n, i in name_to_idx.items() if "foot" in n.lower() or "ankle" in n.lower()
        ]
        contact_frames: list[int] = []
        slip_cm = 0.0
        if foot_idxs and num_t >= 2:
            foot_pts = joints[:, foot_idxs, :]  # [T, F, 3]
            y_thresh = float(self.config.ground_y_m + self.config.foot_contact_height_m)
            # Contact mask shape [T, F] where foot Y <= ground_y + threshold
            in_contact = foot_pts[:, :, 1] <= y_thresh
            contact_frames = [int(t) for t in range(num_t) if bool(np.any(in_contact[t]))]
            slips: list[float] = []
            for f_local in range(foot_pts.shape[1]):
                slips.append(
                    foot_sliding_cm(
                        foot_pts[:, f_local, :],
                        in_contact[:, f_local],
                    )
                )
            slip_cm = float(max(slips)) if slips else 0.0

        passed = (
            bone_drift_pct <= self.config.max_bone_length_drift_pct
            and max_ang_vel <= self.config.max_angular_velocity_rad_s
            and len(violations) <= self.config.max_joint_limit_violations
            and slip_cm <= self.config.max_foot_sliding_cm
        )

        return KinematicValidationResult(
            passed=passed,
            bone_length_drift_pct=round(bone_drift_pct, 6),
            max_angular_velocity_rad_s=round(max_ang_vel, 6),
            joint_limit_violations=violations,
            foot_sliding_cm=round(slip_cm, 6),
            contact_frames=contact_frames,
            details={"num_frames": num_t, "num_joints": num_j},
        )
