"""Pydantic schemas for Tier-2 physics, skeleton recovery, and Y-up kinematic evaluation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

__all__ = [
    "JointLimitRule",
    "KinematicValidationResult",
    "PhysicsEvaluationConfig",
    "PhysicsEvaluationResult",
    "RecoveredSkeleton",
]


class JointLimitRule(BaseModel):
    """Anatomical hinge/flexion angle range (degrees) defined across 3-joint triplets."""

    triplet_names: tuple[str, str, str]
    min_angle_deg: float = Field(default=15.0, ge=0.0, le=180.0)
    max_angle_deg: float = Field(default=180.0, ge=0.0, le=180.0)


class RecoveredSkeleton(BaseModel):
    """Recovered articulated 3D joint trajectory ``[T, J, 3]`` in Y-up meters."""

    joint_positions: list[list[list[float]]]
    joint_names: list[str]
    parent_indices: list[int]
    bone_lengths_m: dict[str, float] = Field(default_factory=dict)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    fitter_backend: Literal["humanoid53_apache2", "external_smplx"] = "humanoid53_apache2"
    frame_rate: float = Field(default=24.0, gt=0.0)


class KinematicValidationResult(BaseModel):
    """Kinematic consistency & anatomical plausibility report."""

    passed: bool
    bone_length_drift_pct: float = Field(default=0.0, ge=0.0)
    max_angular_velocity_rad_s: float = Field(default=0.0, ge=0.0)
    joint_limit_violations: list[str] = Field(default_factory=list)
    foot_sliding_cm: float = Field(default=0.0, ge=0.0)
    contact_frames: list[int] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class PhysicsEvaluationConfig(BaseModel):
    """Thresholds & Y-up physical parameters for motion plausibility evaluation."""

    gravity_m_s2: float = Field(default=9.81, gt=0.0)
    frame_rate: float = Field(default=24.0, gt=0.0)
    ground_y_m: float = 0.0
    foot_contact_height_m: float = Field(default=0.06, gt=0.0)
    foot_support_radius_m: float = Field(default=0.14, gt=0.0)
    zmp_margin_min_m: float = -0.02
    max_penetration_depth_cm: float = Field(default=2.0, ge=0.0)
    max_foot_sliding_cm: float = Field(default=1.5, ge=0.0)
    max_bone_length_drift_pct: float = Field(default=2.0, ge=0.0)
    max_angular_velocity_rad_s: float = Field(default=25.0, gt=0.0)
    max_joint_limit_violations: int = Field(default=0, ge=0)
    min_airborne_denom_m_s2: float = Field(default=0.5, gt=0.0)


class PhysicsEvaluationResult(BaseModel):
    """Unified output of analytical or MuJoCo physics evaluation."""

    passed: bool
    physics_score: float = Field(ge=0.0, le=1.0)
    zmp_margin_m: float = 0.0
    com_trajectory: list[list[float]] = Field(default_factory=list)
    penetration_depth_cm: float = Field(default=0.0, ge=0.0)
    penetration_pair_count: int = Field(default=0, ge=0)
    skating_velocity_cm_s: float = Field(default=0.0, ge=0.0)
    foot_sliding_cm: float = Field(default=0.0, ge=0.0)
    kinematic_result: KinematicValidationResult | None = None
    backend: Literal["analytical", "mujoco"] = "analytical"
    failure_reasons: list[str] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
