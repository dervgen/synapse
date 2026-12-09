"""MotionBench-v1 dataset manifest, regression gate policy, and baseline comparator.

Provides versioned manifest schemas, SHA256 asset verification, Hard Gate +
Regression Delta Gate evaluation, and multi-algorithm leaderboard aggregation
for Video-to-3D Human Motion Extraction & Dual-Renderer Nightly Builds.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.metrics.motion_fidelity import MotionFidelityReport, MultiPersonFidelityReport

if TYPE_CHECKING:
    from synapse.recon.mocap_library import MocapLibraryClient
    from synapse.recon.types import CameraTrajectory, MocapKinematics

COMMERCIAL_MOTION_SPDX_ALLOWLIST: frozenset[str] = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "CC0-1.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "CC-BY-4.0",
    }
)
_NON_COMMERCIAL_LICENSE_TOKENS: tuple[str, ...] = (
    "NC",
    "NON-COMMERCIAL",
    "NONCOMMERCIAL",
    "ACADEMIC",
    "RESEARCH",
    "MIXAMO",
    "PROPRIETARY",
    "UNVERIFIED",
    "GPL",
    "AGPL",
    "LGPL",
    "COMMUNITY",
    "HY-MOTION",
)


_NON_COMMERCIAL_RIG_TOKENS: tuple[str, ...] = (
    "soldier.glb",
    "michelle.glb",
    "mixamo",
)


def is_mixamo_character_rig(character_rig: str) -> bool:
    """Return True if *character_rig* references an Adobe Mixamo rig (Soldier/Michelle/Mixamo)."""
    low = character_rig.strip().lower()
    return bool(low) and any(tok in low for tok in _NON_COMMERCIAL_RIG_TOKENS)


def is_commercial_motion_license(license_spdx: str) -> bool:
    """Return True iff *license_spdx* is an explicitly verified commercial-permissive license."""
    normalized = license_spdx.strip()
    if not normalized:
        return False
    upper = normalized.upper()
    if any(tok in upper for tok in _NON_COMMERCIAL_LICENSE_TOKENS):
        return False
    return normalized in COMMERCIAL_MOTION_SPDX_ALLOWLIST


MotionBenchTier = Literal[
    "tier_a_gt",
    "tier_b_real",
    "tier_c_mocap_gt",
    "tier_d_adversarial",
    "tier_e_complex",
    "tier_f_multi_person",
    "tier_g_open_real_gt",
    "tier_h_t2m_roundtrip",
]
MotionBenchSuiteMode = Literal["fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all"]
MotionBenchRenderer = Literal["fulgur", "caelum", "both"]
MotionBenchModality = Literal["video", "skeleton_only"]
ExternalVeoSlotStatus = Literal["external_pending", "available"]
MetricDirection = Literal["lower_is_better", "higher_is_better"]

# Canonical tracked metrics with optimization direction & default delta tolerance.
TRACKED_MOTION_METRICS: dict[str, tuple[MetricDirection, float]] = {
    "pa_mpjpe_mm": ("lower_is_better", 3.0),
    "mpjpe_pelvis_rigid_mm": ("lower_is_better", 4.0),
    "w_mpjpe_mm": ("lower_is_better", 15.0),
    "wa_mpjpe_mm": ("lower_is_better", 8.0),
    "w_mpjpe_first_mm": ("lower_is_better", 15.0),
    "rte_pct": ("lower_is_better", 0.5),
    "pa_mpjpe_lower_body_mm": ("lower_is_better", 3.5),
    "pa_mpjpe_upper_body_mm": ("lower_is_better", 4.0),
    "joint_geodesic_err_deg": ("lower_is_better", 1.5),
    "local_joint_geodesic_err_deg": ("lower_is_better", 1.5),
    "root_rot_err_deg": ("lower_is_better", 1.5),
    "global_bone_geodesic_err_deg": ("lower_is_better", 2.0),
    "angular_vel_err_deg_s": ("lower_is_better", 10.0),
    "scale_abs_err": ("lower_is_better", 0.02),
    "gait_ankle_z_corr": ("higher_is_better", 0.02),
    "gait_knee_angle_corr": ("higher_is_better", 0.04),
    "foot_sliding_cm": ("lower_is_better", 0.05),
    "swing_lift_preservation": ("higher_is_better", 0.05),
    "rms_jerk_mps3": ("lower_is_better", 35.0),
    "max_bone_length_drift_mm": ("lower_is_better", 0.02),
    "reprojection_pck_05": ("higher_is_better", 0.02),
    "reprojection_rmse_px": ("lower_is_better", 2.0),
    "silhouette_iou_mean": ("higher_is_better", 0.02),
    "retarget_facing_cos": ("higher_is_better", 0.02),
    "retarget_arm_inversion_rate": ("lower_is_better", 0.0),
    "cross_renderer_iou": ("higher_is_better", 0.01),
    "ssae_score": ("higher_is_better", 3.0),
    "composite_score": ("higher_is_better", 2.0),
}


@dataclass(frozen=True)
class MotionBenchClip:
    """Declarative specification of one benchmark clip in MotionBench-v1."""

    clip_id: str
    name: str
    tier: MotionBenchTier
    source_type: Literal[
        "3d_render_gt",
        "classic_mocap_gt",
        "open_benchmark_gt",
        "real_video",
        "generative_video",
        "adversarial",
        "text_to_motion",
    ]
    character_rig: str
    camera_mode: Literal["static", "moving", "auto"]
    frame_count: int
    fps: float
    video_relpath: str = ""
    video_sha256: str = ""
    gt_skeleton_relpath: str = ""
    gt_camera_relpath: str = ""
    replay_npz_relpath: str = ""
    gt_format: str = "synapse_npz"
    camera_convention: Literal["opengl_y_up", "opencv_y_down"] = "opengl_y_up"
    modality: MotionBenchModality = "video"
    person_count: int = 1
    has_3d_gt: bool = False
    has_world_translation: bool = False
    is_walking_gait: bool = False
    suites: tuple[str, ...] = ("gpu-weekly-all", "cpu-replay")
    tags: tuple[str, ...] = ()
    license: str = "Apache-2.0"
    commercial_allowed: bool = False

    def __post_init__(self) -> None:
        if self.modality not in ("video", "skeleton_only"):
            raise ContractValidationError(
                f"MotionBenchClip '{self.clip_id}' has invalid modality {self.modality!r}.",
                agent_fix_hint="Set 'modality' to 'video' or 'skeleton_only'.",
            )
        if not self.license.strip():
            raise ContractValidationError(
                f"MotionBenchClip '{self.clip_id}' must declare a non-empty license.",
                agent_fix_hint="Populate 'license' with a valid SPDX or provenance identifier.",
            )
        if self.commercial_allowed and not is_commercial_motion_license(self.license):
            raise ContractValidationError(
                f"MotionBenchClip '{self.clip_id}' declares commercial_allowed=True "
                f"with non-permissive license {self.license!r} (NEG-M89-01).",
                agent_fix_hint=(
                    "Set commercial_allowed=False for NC/Academic/Mixamo/unverified clips, "
                    "or use a verified permissive SPDX license (Apache-2.0/MIT/CC0-1.0/CC-BY-4.0)."
                ),
            )
        if self.commercial_allowed and is_mixamo_character_rig(self.character_rig):
            raise ContractValidationError(
                f"MotionBenchClip '{self.clip_id}' declares commercial_allowed=True "
                f"while referencing Mixamo character_rig {self.character_rig!r} (NEG-M89-01).",
                agent_fix_hint=(
                    "Set license='Adobe-Mixamo-ToS' and commercial_allowed=False for Mixamo rigs, "
                    "or switch to a commercial-safe procedural rig (e.g., humanoid_53)."
                ),
            )

    @property
    def license_spdx(self) -> str:
        """Canonical SPDX / provenance license identifier for this clip."""
        return self.license

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "name": self.name,
            "tier": self.tier,
            "source_type": self.source_type,
            "character_rig": self.character_rig,
            "camera_mode": self.camera_mode,
            "frame_count": self.frame_count,
            "fps": self.fps,
            "video_relpath": self.video_relpath,
            "video_sha256": self.video_sha256,
            "gt_skeleton_relpath": self.gt_skeleton_relpath,
            "gt_camera_relpath": self.gt_camera_relpath,
            "replay_npz_relpath": self.replay_npz_relpath,
            "gt_format": self.gt_format,
            "camera_convention": self.camera_convention,
            "modality": self.modality,
            "person_count": self.person_count,
            "has_3d_gt": self.has_3d_gt,
            "has_world_translation": self.has_world_translation,
            "is_walking_gait": self.is_walking_gait,
            "suites": list(self.suites),
            "tags": list(self.tags),
            "license": self.license,
            "commercial_allowed": self.commercial_allowed,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MotionBenchClip:
        cam_conv_raw = str(raw.get("camera_convention", "opengl_y_up"))
        cam_conv: Literal["opengl_y_up", "opencv_y_down"] = (
            "opencv_y_down" if cam_conv_raw == "opencv_y_down" else "opengl_y_up"
        )
        modality_raw = str(raw.get("modality", "video"))
        if modality_raw not in ("video", "skeleton_only"):
            raise ContractValidationError(
                f"MotionBenchClip '{raw.get('clip_id', '<unknown>')}' has invalid "
                f"modality {modality_raw!r}; expected 'video' or 'skeleton_only'.",
                agent_fix_hint="Set 'modality' to 'video' or 'skeleton_only'.",
            )
        modality: MotionBenchModality = (
            "skeleton_only" if modality_raw == "skeleton_only" else "video"
        )
        license_raw = raw.get("license")
        if license_raw is None:
            license_raw = raw.get("license_spdx", "Apache-2.0")
        license_str = str(license_raw).strip()
        if "commercial_allowed" in raw:
            raw_comm = raw["commercial_allowed"]
            if not isinstance(raw_comm, bool):
                raise ContractValidationError(
                    f"MotionBenchClip '{raw.get('clip_id', '<unknown>')}' field "
                    f"'commercial_allowed' must be a boolean, got {type(raw_comm).__name__}."
                )
            commercial_allowed = raw_comm
        else:
            commercial_allowed = False
        return cls(
            clip_id=str(raw["clip_id"]),
            name=str(raw["name"]),
            tier=raw["tier"],
            source_type=raw["source_type"],
            character_rig=str(raw.get("character_rig", "Soldier.glb")),
            camera_mode=raw.get("camera_mode", "static"),
            frame_count=int(raw.get("frame_count", 60)),
            fps=float(raw.get("fps", 30.0)),
            video_relpath=str(raw.get("video_relpath", "")),
            video_sha256=str(raw.get("video_sha256", "")),
            gt_skeleton_relpath=str(raw.get("gt_skeleton_relpath", "")),
            gt_camera_relpath=str(raw.get("gt_camera_relpath", "")),
            replay_npz_relpath=str(raw.get("replay_npz_relpath", "")),
            gt_format=str(raw.get("gt_format", "synapse_npz")),
            camera_convention=cam_conv,
            modality=modality,
            person_count=int(raw.get("person_count", 1)),
            has_3d_gt=bool(raw.get("has_3d_gt", False)),
            has_world_translation=bool(raw.get("has_world_translation", False)),
            is_walking_gait=bool(raw.get("is_walking_gait", False)),
            suites=tuple(str(s) for s in raw.get("suites", ("gpu-weekly-all", "cpu-replay"))),
            tags=tuple(str(t) for t in raw.get("tags", ())),
            license=license_str,
            commercial_allowed=commercial_allowed,
        )


@dataclass(frozen=True)
class MotionBenchGatePolicy:
    """Hard correctness thresholds & regression delta tolerances for Nightly gates."""

    max_pa_mpjpe_mm: float = 60.0
    max_mpjpe_pelvis_rigid_mm: float = 75.0
    max_w_mpjpe_mm: float = 180.0
    max_wa_mpjpe_mm: float = 120.0
    max_w_mpjpe_first_mm: float = 180.0
    max_rte_pct: float = 6.0
    max_pa_mpjpe_lower_body_mm: float = 58.0
    max_pa_mpjpe_upper_body_mm: float = 68.0
    max_joint_geodesic_err_deg: float = 18.0
    max_local_joint_geodesic_err_deg: float = 15.0
    max_root_rot_err_deg: float = 15.0
    max_angular_vel_err_deg_s: float = 90.0
    max_scale_abs_err: float = 0.08
    min_gait_ankle_z_corr: float = 0.92
    min_gait_knee_angle_corr: float = 0.85
    max_foot_sliding_cm: float = 0.30
    min_swing_lift_preservation: float = 0.85
    max_rms_jerk_mps3: float = 3500.0
    max_bone_length_drift_mm: float = 0.10
    min_reprojection_pck_05: float = 0.85
    max_reprojection_rmse_px: float = 18.0
    min_silhouette_iou: float = 0.78
    min_retarget_facing_cos: float = 0.95
    max_retarget_arm_inversion_rate: float = 0.0
    min_quat_hemisphere_dot: float = -1e-4
    min_cross_renderer_iou: float = 0.95
    delta_tolerances: dict[str, float] = field(
        default_factory=lambda: {k: tol for k, (_, tol) in TRACKED_MOTION_METRICS.items()}
    )

    def evaluate_clip_hard_gates(
        self,
        report: MotionFidelityReport,
        clip: MotionBenchClip,
    ) -> list[str]:
        """Return list of Hard Gate violation strings for one evaluated clip."""
        v: list[str] = []
        if report.pa_mpjpe_mm is not None and report.pa_mpjpe_mm > self.max_pa_mpjpe_mm:
            v.append(
                f"{clip.clip_id}: pa_mpjpe_mm={report.pa_mpjpe_mm:.2f} > {self.max_pa_mpjpe_mm:.2f}"
            )
        if (
            report.mpjpe_pelvis_rigid_mm is not None
            and report.mpjpe_pelvis_rigid_mm > self.max_mpjpe_pelvis_rigid_mm
        ):
            v.append(
                f"{clip.clip_id}: mpjpe_pelvis_rigid_mm={report.mpjpe_pelvis_rigid_mm:.2f} > "
                f"{self.max_mpjpe_pelvis_rigid_mm:.2f}"
            )
        if clip.has_world_translation:
            if report.wa_mpjpe_mm is not None:
                if report.wa_mpjpe_mm > self.max_wa_mpjpe_mm:
                    v.append(
                        f"{clip.clip_id}: wa_mpjpe_mm={report.wa_mpjpe_mm:.2f} > "
                        f"{self.max_wa_mpjpe_mm:.2f}"
                    )
            elif report.w_mpjpe_mm is not None and report.w_mpjpe_mm > self.max_w_mpjpe_mm:
                v.append(
                    f"{clip.clip_id}: w_mpjpe_mm={report.w_mpjpe_mm:.2f} > {self.max_w_mpjpe_mm:.2f}"
                )
            if (
                report.w_mpjpe_first_mm is not None
                and report.w_mpjpe_first_mm > self.max_w_mpjpe_first_mm
            ):
                v.append(
                    f"{clip.clip_id}: w_mpjpe_first_mm={report.w_mpjpe_first_mm:.2f} > "
                    f"{self.max_w_mpjpe_first_mm:.2f}"
                )
            if report.rte_pct is not None and report.rte_pct > self.max_rte_pct:
                v.append(f"{clip.clip_id}: rte_pct={report.rte_pct:.2f} > {self.max_rte_pct:.2f}")
        if (
            report.pa_mpjpe_lower_body_mm is not None
            and report.pa_mpjpe_lower_body_mm > self.max_pa_mpjpe_lower_body_mm
        ):
            v.append(
                f"{clip.clip_id}: pa_mpjpe_lower_body_mm={report.pa_mpjpe_lower_body_mm:.2f} > "
                f"{self.max_pa_mpjpe_lower_body_mm:.2f}"
            )
        if (
            report.pa_mpjpe_upper_body_mm is not None
            and report.pa_mpjpe_upper_body_mm > self.max_pa_mpjpe_upper_body_mm
        ):
            v.append(
                f"{clip.clip_id}: pa_mpjpe_upper_body_mm={report.pa_mpjpe_upper_body_mm:.2f} > "
                f"{self.max_pa_mpjpe_upper_body_mm:.2f}"
            )
        if report.local_joint_geodesic_err_deg is not None:
            if report.local_joint_geodesic_err_deg > self.max_local_joint_geodesic_err_deg:
                v.append(
                    f"{clip.clip_id}: local_joint_geodesic_err_deg="
                    f"{report.local_joint_geodesic_err_deg:.2f} > "
                    f"{self.max_local_joint_geodesic_err_deg:.2f}"
                )
        elif (
            report.joint_geodesic_err_deg is not None
            and report.joint_geodesic_err_deg > self.max_joint_geodesic_err_deg
        ):
            v.append(
                f"{clip.clip_id}: joint_geodesic_err_deg={report.joint_geodesic_err_deg:.2f} > "
                f"{self.max_joint_geodesic_err_deg:.2f}"
            )
        if (
            report.root_rot_err_deg is not None
            and report.root_rot_err_deg > self.max_root_rot_err_deg
        ):
            v.append(
                f"{clip.clip_id}: root_rot_err_deg={report.root_rot_err_deg:.2f} > "
                f"{self.max_root_rot_err_deg:.2f}"
            )
        if (
            report.angular_vel_err_deg_s is not None
            and report.angular_vel_err_deg_s > self.max_angular_vel_err_deg_s
        ):
            v.append(
                f"{clip.clip_id}: angular_vel_err_deg_s={report.angular_vel_err_deg_s:.2f} > "
                f"{self.max_angular_vel_err_deg_s:.2f}"
            )
        if report.scale_abs_err is not None and report.scale_abs_err > self.max_scale_abs_err:
            v.append(
                f"{clip.clip_id}: scale_abs_err={report.scale_abs_err:.4f} > {self.max_scale_abs_err:.4f}"
            )
        if clip.is_walking_gait:
            if (
                report.gait_ankle_z_corr is not None
                and report.gait_ankle_z_corr < self.min_gait_ankle_z_corr
            ):
                v.append(
                    f"{clip.clip_id}: gait_ankle_z_corr={report.gait_ankle_z_corr:.4f} < "
                    f"{self.min_gait_ankle_z_corr:.4f}"
                )
            if (
                report.gait_knee_angle_corr is not None
                and report.gait_knee_angle_corr < self.min_gait_knee_angle_corr
            ):
                v.append(
                    f"{clip.clip_id}: gait_knee_angle_corr={report.gait_knee_angle_corr:.4f} < "
                    f"{self.min_gait_knee_angle_corr:.4f}"
                )
        if report.foot_sliding_cm > self.max_foot_sliding_cm:
            v.append(
                f"{clip.clip_id}: foot_sliding_cm={report.foot_sliding_cm:.4f} > "
                f"{self.max_foot_sliding_cm:.4f}"
            )
        if (
            report.swing_lift_preservation is not None
            and report.swing_lift_preservation < self.min_swing_lift_preservation
        ):
            v.append(
                f"{clip.clip_id}: swing_lift_preservation={report.swing_lift_preservation:.4f} < "
                f"{self.min_swing_lift_preservation:.4f}"
            )
        if report.rms_jerk_mps3 > self.max_rms_jerk_mps3:
            v.append(
                f"{clip.clip_id}: rms_jerk_mps3={report.rms_jerk_mps3:.2f} > "
                f"{self.max_rms_jerk_mps3:.2f}"
            )
        if report.max_bone_length_drift_mm > self.max_bone_length_drift_mm:
            v.append(
                f"{clip.clip_id}: max_bone_length_drift_mm={report.max_bone_length_drift_mm:.4f} > "
                f"{self.max_bone_length_drift_mm:.4f}"
            )
        if (
            report.reprojection_pck_05 is not None
            and report.reprojection_pck_05 < self.min_reprojection_pck_05
        ):
            v.append(
                f"{clip.clip_id}: reprojection_pck_05={report.reprojection_pck_05:.4f} < "
                f"{self.min_reprojection_pck_05:.4f}"
            )
        if (
            report.reprojection_rmse_px is not None
            and report.reprojection_rmse_px > self.max_reprojection_rmse_px
        ):
            v.append(
                f"{clip.clip_id}: reprojection_rmse_px={report.reprojection_rmse_px:.2f} > "
                f"{self.max_reprojection_rmse_px:.2f}"
            )
        if (
            report.silhouette_iou_mean is not None
            and report.silhouette_iou_mean < self.min_silhouette_iou
        ):
            v.append(
                f"{clip.clip_id}: silhouette_iou_mean={report.silhouette_iou_mean:.4f} < "
                f"{self.min_silhouette_iou:.4f}"
            )
        if (
            report.retarget_facing_cos is not None
            and report.retarget_facing_cos < self.min_retarget_facing_cos
        ):
            v.append(
                f"{clip.clip_id}: retarget_facing_cos={report.retarget_facing_cos:.4f} < "
                f"{self.min_retarget_facing_cos:.4f}"
            )
        if (
            report.retarget_arm_inversion_rate is not None
            and report.retarget_arm_inversion_rate > self.max_retarget_arm_inversion_rate
        ):
            v.append(
                f"{clip.clip_id}: retarget_arm_inversion_rate="
                f"{report.retarget_arm_inversion_rate:.4f} > {self.max_retarget_arm_inversion_rate:.4f}"
            )
        if (
            report.quat_hemisphere_min_dot is not None
            and report.quat_hemisphere_min_dot < self.min_quat_hemisphere_dot
        ):
            v.append(
                f"{clip.clip_id}: quat_hemisphere_min_dot={report.quat_hemisphere_min_dot:.4f} < "
                f"{self.min_quat_hemisphere_dot:.4f}"
            )
        if (
            report.cross_renderer_iou is not None
            and report.cross_renderer_iou < self.min_cross_renderer_iou
        ):
            v.append(
                f"{clip.clip_id}: cross_renderer_iou={report.cross_renderer_iou:.4f} < "
                f"{self.min_cross_renderer_iou:.4f}"
            )
        return v


@dataclass(frozen=True)
class OptionalExternalVeoSlot:
    """Optional external Veo 3 / Google Flow generative clip slot tracked in manifest."""

    slot_id: str
    prompt_bank: str = "benchmarks/motion_bench/google_flow_prompts.yaml"
    camera_mode: Literal["static", "moving", "auto"] = "static"
    status: ExternalVeoSlotStatus = "external_pending"
    video_relpath: str = ""
    video_sha256: str = ""
    license: str = "External-Veo3-Pending"
    commercial_allowed: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "prompt_bank": self.prompt_bank,
            "camera_mode": self.camera_mode,
            "status": self.status,
            "video_relpath": self.video_relpath,
            "video_sha256": self.video_sha256,
            "license": self.license,
            "commercial_allowed": self.commercial_allowed,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> OptionalExternalVeoSlot:
        status_raw = str(raw.get("status", "external_pending"))
        if status_raw not in ("external_pending", "available"):
            raise ContractValidationError(
                f"OptionalExternalVeoSlot '{raw.get('slot_id', '<unknown>')}' has invalid "
                f"status {status_raw!r}; expected 'external_pending' or 'available'."
            )
        status: ExternalVeoSlotStatus = (
            "available" if status_raw == "available" else "external_pending"
        )
        cam_raw = str(raw.get("camera_mode", "static"))
        cam_mode: Literal["static", "moving", "auto"] = (
            "moving" if cam_raw == "moving" else ("auto" if cam_raw == "auto" else "static")
        )
        return cls(
            slot_id=str(raw["slot_id"]),
            prompt_bank=str(
                raw.get("prompt_bank", "benchmarks/motion_bench/google_flow_prompts.yaml")
            ),
            camera_mode=cam_mode,
            status=status,
            video_relpath=str(raw.get("video_relpath", "")),
            video_sha256=str(raw.get("video_sha256", "")),
            license=str(raw.get("license", "External-Veo3-Pending")),
            commercial_allowed=bool(raw.get("commercial_allowed", False)),
            notes=str(raw.get("notes", "")),
        )


@dataclass(frozen=True)
class MotionBenchManifest:
    """Versioned catalog of MotionBench clips and Drive storage location."""

    version: str
    drive_root: str
    default_renderer: MotionBenchRenderer
    clips: tuple[MotionBenchClip, ...]
    optional_external_veo_slots: tuple[OptionalExternalVeoSlot, ...] = ()

    def select_clips(
        self,
        suite_mode: MotionBenchSuiteMode = "gpu-weekly-all",
        *,
        commercial_only: bool = False,
    ) -> list[MotionBenchClip]:
        """Filter manifest clips belonging to *suite_mode* and optional commercial policy."""
        if suite_mode == "gpu-weekly-all":
            selected = list(self.clips)
        else:
            selected = [c for c in self.clips if suite_mode in c.suites]
        if commercial_only:
            selected = [
                c
                for c in selected
                if c.commercial_allowed
                and is_commercial_motion_license(c.license)
                and not is_mixamo_character_rig(c.character_rig)
            ]
        return selected

    def verify_local_assets(
        self,
        data_root: str | Path,
        *,
        suite_mode: MotionBenchSuiteMode = "gpu-weekly-all",
        require_video: bool = True,
        require_video_sha256: bool = False,
        require_skeleton_replay: bool = True,
    ) -> list[str]:
        """Verify required asset files exist and match declared SHA256 digests."""
        root = Path(data_root)
        errors: list[str] = []
        for clip in self.select_clips(suite_mode):
            if clip.modality == "skeleton_only":
                if require_skeleton_replay:
                    if not clip.replay_npz_relpath:
                        errors.append(
                            f"{clip.clip_id}: skeleton_only clip missing replay_npz_relpath"
                        )
                    else:
                        rp = root / clip.replay_npz_relpath
                        if not rp.is_file() or rp.stat().st_size == 0:
                            errors.append(f"{clip.clip_id}: missing skeleton replay '{rp}'")
            elif require_video and clip.video_relpath:
                vp = root / clip.video_relpath
                if not vp.is_file() or vp.stat().st_size == 0:
                    errors.append(f"{clip.clip_id}: missing video '{vp}'")
                elif clip.video_sha256:
                    actual = _sha256_file(vp)
                    if actual.lower() != clip.video_sha256.lower():
                        errors.append(
                            f"{clip.clip_id}: sha256 mismatch for '{vp}' "
                            f"(expected={clip.video_sha256[:12]} actual={actual[:12]})"
                        )
                elif require_video_sha256:
                    errors.append(f"{clip.clip_id}: empty video_sha256 for '{vp}'")
            if clip.has_3d_gt and clip.gt_skeleton_relpath:
                gp = root / clip.gt_skeleton_relpath
                if not gp.is_file():
                    errors.append(f"{clip.clip_id}: missing GT skeleton '{gp}'")
        return errors

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "version": self.version,
            "drive_root": self.drive_root,
            "default_renderer": self.default_renderer,
            "clip_count": len(self.clips),
            "clips": [c.to_dict() for c in self.clips],
        }
        if self.optional_external_veo_slots:
            payload["optional_external_veo_slots"] = [
                s.to_dict() for s in self.optional_external_veo_slots
            ]
        return payload

    def to_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def from_json(cls, path: str | Path) -> MotionBenchManifest:
        p = Path(path)
        if not p.is_file():
            raise AssetNotFoundError(
                f"MotionBench manifest not found: {p}",
                agent_fix_hint="Generate or check out benchmarks/motion_bench/manifest_v1.json.",
            )
        raw = json.loads(p.read_text(encoding="utf-8"))
        clips_raw = raw.get("clips")
        if not isinstance(clips_raw, list) or not clips_raw:
            raise ContractValidationError(
                f"MotionBench manifest '{p}' must contain a non-empty 'clips' list."
            )
        slots_raw = raw.get("optional_external_veo_slots", [])
        if not isinstance(slots_raw, list):
            raise ContractValidationError(
                f"MotionBench manifest '{p}' field 'optional_external_veo_slots' must be a list."
            )
        return cls(
            version=str(raw.get("version", "1.0.0")),
            drive_root=str(raw.get("drive_root", "gdrive:dervgen/data/benchmarks/motion_bench_v1")),
            default_renderer=raw.get("default_renderer", "fulgur"),
            clips=tuple(MotionBenchClip.from_dict(c) for c in clips_raw),
            optional_external_veo_slots=tuple(
                OptionalExternalVeoSlot.from_dict(s) for s in slots_raw
            ),
        )


@dataclass
class ClipEvalOutcome:
    """Evaluation outcome for a single clip and backend."""

    clip_id: str
    clip_name: str
    tier: MotionBenchTier
    report: MotionFidelityReport
    extract_sec_per_60f: float | None = None
    peak_vram_gb: float | None = None
    hard_violations: list[str] = field(default_factory=list)
    usd_glb_contract_pass: bool = True
    multi_person_report: MultiPersonFidelityReport | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "clip_id": self.clip_id,
            "clip_name": self.clip_name,
            "tier": self.tier,
            "report": self.report.to_dict(),
            "extract_sec_per_60f": (
                round(self.extract_sec_per_60f, 2) if self.extract_sec_per_60f is not None else None
            ),
            "peak_vram_gb": (
                round(self.peak_vram_gb, 3) if self.peak_vram_gb is not None else None
            ),
            "usd_glb_contract_pass": self.usd_glb_contract_pass,
            "hard_violations": list(self.hard_violations),
            "passed": len(self.hard_violations) == 0 and self.usd_glb_contract_pass,
        }
        if self.multi_person_report is not None:
            payload["multi_person_report"] = self.multi_person_report.to_dict()
        return payload


@dataclass
class MotionBenchScorecard:
    """Aggregated MotionBench run scorecard across all evaluated clips."""

    manifest_version: str
    suite_mode: MotionBenchSuiteMode
    backend: str
    renderer: MotionBenchRenderer
    git_sha: str
    timestamp_utc: str
    outcomes: list[ClipEvalOutcome] = field(default_factory=list)
    aggregate_metrics: dict[str, float] = field(default_factory=dict)
    tier_scores: dict[str, float] = field(default_factory=dict)
    hard_violations: list[str] = field(default_factory=list)

    def recompute_aggregates(self) -> None:
        """Compute mean tracked metrics, per-tier scores, and combined hard violations."""
        buckets: dict[str, list[float]] = {}
        tier_buckets: dict[str, list[float]] = {}
        all_violations: list[str] = []

        for out in self.outcomes:
            all_violations.extend(out.hard_violations)
            if not out.usd_glb_contract_pass:
                all_violations.append(f"{out.clip_id}: usd_glb_contract_pass=False")
            d = out.report.to_dict()
            for key in TRACKED_MOTION_METRICS:
                val = d.get(key)
                if isinstance(val, (int, float)):
                    buckets.setdefault(key, []).append(float(val))
            if out.report.composite_score is not None:
                tier_buckets.setdefault(out.tier, []).append(float(out.report.composite_score))

        self.aggregate_metrics = {
            k: round(float(np.mean(vals)), 4) for k, vals in buckets.items() if vals
        }
        self.tier_scores = {
            t: round(float(np.mean(vals)), 2) for t, vals in tier_buckets.items() if vals
        }
        self.hard_violations = all_violations

    @property
    def passed(self) -> bool:
        return len(self.hard_violations) == 0 and len(self.outcomes) > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": self.manifest_version,
            "suite_mode": self.suite_mode,
            "backend": self.backend,
            "renderer": self.renderer,
            "git_sha": self.git_sha,
            "timestamp_utc": self.timestamp_utc,
            "clip_count": len(self.outcomes),
            "passed": self.passed,
            "aggregate_metrics": dict(self.aggregate_metrics),
            "tier_scores": dict(self.tier_scores),
            "hard_violations": list(self.hard_violations),
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


@dataclass(frozen=True)
class BaselineDeltaItem:
    """Metric delta between current run and pinned baseline."""

    metric: str
    direction: MetricDirection
    baseline: float
    current: float
    delta: float
    tolerance: float
    status: Literal["improved", "stable", "regressed"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "direction": self.direction,
            "baseline": round(self.baseline, 4),
            "current": round(self.current, 4),
            "delta": round(self.delta, 4),
            "tolerance": round(self.tolerance, 4),
            "status": self.status,
        }


@dataclass(frozen=True)
class BaselineComparisonResult:
    """Combined Hard Gate + Baseline Regression Delta verdict."""

    passed: bool
    exit_code: int
    hard_violations: list[str]
    delta_regressions: list[str]
    items: list[BaselineDeltaItem]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "exit_code": self.exit_code,
            "hard_violations": list(self.hard_violations),
            "delta_regressions": list(self.delta_regressions),
            "items": [i.to_dict() for i in self.items],
        }


def compare_scorecard_to_baseline(
    scorecard: MotionBenchScorecard,
    baseline_metrics: dict[str, float] | None,
    *,
    policy: MotionBenchGatePolicy | None = None,
) -> BaselineComparisonResult:
    """Evaluate Hard Gates + regression deltas against *baseline_metrics*.

    Returns exit code ``0`` when all gates pass or ``40`` (QualityGateError) on
    any Hard Gate violation or regression exceeding tolerance.
    """
    pol = policy or MotionBenchGatePolicy()
    items: list[BaselineDeltaItem] = []
    regressions: list[str] = []

    if baseline_metrics:
        for metric, (direction, default_tol) in TRACKED_MOTION_METRICS.items():
            if metric not in scorecard.aggregate_metrics or metric not in baseline_metrics:
                continue
            curr = float(scorecard.aggregate_metrics[metric])
            base = float(baseline_metrics[metric])
            delta = curr - base
            tol = float(pol.delta_tolerances.get(metric, default_tol))

            if direction == "lower_is_better":
                if delta > tol + 1e-12:
                    status: Literal["improved", "stable", "regressed"] = "regressed"
                    regressions.append(
                        f"{metric}: {base:.4f} -> {curr:.4f} (+{delta:.4f} > tol +{tol:.4f})"
                    )
                elif delta < -max(tol * 0.25, 1e-6):
                    status = "improved"
                else:
                    status = "stable"
            else:
                if delta < -(tol + 1e-12):
                    status = "regressed"
                    regressions.append(
                        f"{metric}: {base:.4f} -> {curr:.4f} ({delta:.4f} < -tol -{tol:.4f})"
                    )
                elif delta > max(tol * 0.25, 1e-6):
                    status = "improved"
                else:
                    status = "stable"

            items.append(
                BaselineDeltaItem(
                    metric=metric,
                    direction=direction,
                    baseline=base,
                    current=curr,
                    delta=delta,
                    tolerance=tol,
                    status=status,
                )
            )

    passed = (
        len(scorecard.hard_violations) == 0
        and len(regressions) == 0
        and len(scorecard.outcomes) > 0
    )
    return BaselineComparisonResult(
        passed=passed,
        exit_code=0 if passed else 40,
        hard_violations=list(scorecard.hard_violations),
        delta_regressions=regressions,
        items=items,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_studio_camera_trajectory(
    gt_kin: MocapKinematics,
    *,
    width: int = 640,
    height: int = 360,
    fov_deg: float = 42.0,
    yaw_deg: float = 25.0,
    orbit_deg: float = 0.0,
) -> CameraTrajectory:
    """Build deterministic Y-up studio camera trajectory facing the character's front-3/4."""
    from synapse.recon.types import CameraExtrinsics, CameraTrajectory

    jp = np.asarray(gt_kin.joint_positions, dtype=np.float64)
    n_frames = int(gt_kin.frame_count)
    fwd = np.cross(jp[0, 1] - jp[0, 2], np.array([0.0, 1.0, 0.0]))
    fwd[1] = 0.0
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-6)
    right = np.cross(np.array([0.0, 1.0, 0.0]), fwd)
    right = right / max(float(np.linalg.norm(right)), 1e-6)

    pelvis_center = np.mean(jp[:, 0, :], axis=0)
    target = np.array([float(pelvis_center[0]), 0.92, float(pelvis_center[2])], dtype=np.float64)
    fy = 0.5 * float(height) / math.tan(math.radians(fov_deg) * 0.5)

    extrinsics: list[CameraExtrinsics] = []
    for f in range(n_frames):
        u = float(f) / max(n_frames - 1, 1)
        ang = math.radians(yaw_deg + orbit_deg * (u - 0.5))
        c_dir = math.cos(ang) * fwd + math.sin(ang) * right
        eye = target + 3.65 * c_dir + np.array([0.0, 0.28, 0.0], dtype=np.float64)
        z_axis = eye - target
        z_axis /= max(float(np.linalg.norm(z_axis)), 1e-8)
        x_axis = np.cross(np.array([0.0, 1.0, 0.0]), z_axis)
        x_axis /= max(float(np.linalg.norm(x_axis)), 1e-8)
        y_axis = np.cross(z_axis, x_axis)
        r_wc = np.stack([x_axis, y_axis, z_axis], axis=0)
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = r_wc.astype(np.float32)
        w2c[:3, 3] = (-r_wc @ eye).astype(np.float32)
        extrinsics.append(
            CameraExtrinsics(
                frame=f,
                transform=w2c,
                position=eye.astype(np.float32),
                rotation_matrix=r_wc.T.astype(np.float32),
                yaw_rad=float(ang),
            )
        )

    return CameraTrajectory(
        frame_count=n_frames,
        intrinsics={
            "fx": float(fy),
            "fy": float(fy),
            "cx": float(width) * 0.5,
            "cy": float(height) * 0.5,
            "width": float(width),
            "height": float(height),
        },
        extrinsics=extrinsics,
        metric_scale=1.0,
        ground_plane_normal=np.array([0.0, 1.0, 0.0], dtype=np.float32),
        ground_height_m=0.0,
        reprojection_error_px=0.0,
    )


def stage_eval_subset_as_manifest(
    subset_manifest_path: str | Path,
    *,
    output_dir: str | Path,
    gdrive_library: MocapLibraryClient,
    eval_tier: str | None = "nightly-8",
    commercial_only: bool = False,
    max_frames: int = 90,
    width: int = 640,
    height: int = 360,
    default_renderer: MotionBenchRenderer = "fulgur",
    selected_ids: set[str] | None = None,
) -> tuple[MotionBenchManifest, list[dict[str, Any]]]:
    """Pull curated subset clips via ``MocapLibraryClient`` and stage as ``MotionBenchManifest``."""
    from synapse.recon.mocap_library import load_eval_subset_entries
    from synapse.recon.multi_person import MultiPersonMotionResult
    from synapse.recon.types import MocapKinematics

    entries = load_eval_subset_entries(
        subset_manifest_path,
        eval_tier=eval_tier,
        commercial_only=commercial_only,
    )
    if selected_ids:
        entries = [e for e in entries if e.clip_id in selected_ids]

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    clips: list[MotionBenchClip] = []
    summaries: list[dict[str, Any]] = []

    for entry in entries:
        is_comm = bool(entry.commercial_allowed and is_commercial_motion_license(entry.license))
        rig = "humanoid_53" if is_comm else "Soldier.glb"
        if entry.person_count >= 2:
            tier: MotionBenchTier = "tier_f_multi_person"
        elif entry.category in ("boxing", "martial_arts", "taichi"):
            tier = "tier_e_complex"
        else:
            tier = "tier_c_mocap_gt"

        suites: tuple[str, ...] = (
            ("fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all")
            if (eval_tier or "").lower().startswith("nightly")
            else ("cpu-replay", "gpu-weekly-all")
        )

        if entry.person_count >= 2:
            mp_dir = out_root / "gt" / entry.clip_id
            summary_p = mp_dir / "multi_person_summary.json"
            if summary_p.is_file():
                mp_res = MultiPersonMotionResult.from_dir(mp_dir)
                staged_from = "local_cache"
            else:
                mp_res = gdrive_library.load_multi_person_clip(
                    entry.clip_id,
                    max_frames=max_frames,
                    peak_window=True,
                    entry=entry,
                )
                mp_res.camera = build_studio_camera_trajectory(
                    mp_res.persons[0].motion,
                    width=width,
                    height=height,
                )
                mp_res.to_dir(mp_dir)
                staged_from = f"gdrive_library:{entry.shard_relpath or entry.smpl22_npz_relpath}"
            n_frames = int(mp_res.frame_count)
            fps = float(mp_res.fps)
            gt_rel = f"gt/{entry.clip_id}/multi_person_summary.json"
            cam_rel = f"gt/{entry.clip_id}/camera_trajectory.json"
            replay_rel = gt_rel
        else:
            gt_rel = f"gt/{entry.clip_id}_gt_22.npz"
            cam_rel = f"gt/{entry.clip_id}_camera.json"
            replay_rel = f"replay/{entry.clip_id}_replay.npz"
            gt_p = out_root / gt_rel
            cam_p = out_root / cam_rel
            rep_p = out_root / replay_rel
            if gt_p.is_file() and cam_p.is_file() and rep_p.is_file():
                gt_kin = MocapKinematics.from_npz(gt_p)
                staged_from = "local_cache"
            else:
                gt_kin = gdrive_library.load_clip(
                    entry.clip_id,
                    max_frames=max_frames,
                    peak_window=True,
                    entry=entry,
                )
                cam_traj = build_studio_camera_trajectory(gt_kin, width=width, height=height)
                gt_kin.to_npz(gt_p)
                gt_kin.to_npz(rep_p)
                cam_p.parent.mkdir(parents=True, exist_ok=True)
                cam_p.write_text(json.dumps(cam_traj.to_dict(), indent=2), encoding="utf-8")
                staged_from = f"gdrive_library:{entry.shard_relpath or entry.smpl22_npz_relpath}"
            n_frames = int(gt_kin.frame_count)
            fps = float(gt_kin.fps)

        mb_clip = MotionBenchClip(
            clip_id=entry.clip_id,
            name=f"{entry.source}_{entry.category}_{entry.clip_id}"[:80],
            tier=tier,
            source_type="classic_mocap_gt",
            character_rig=rig,
            camera_mode="static",
            frame_count=n_frames,
            fps=fps,
            gt_skeleton_relpath=gt_rel,
            gt_camera_relpath=cam_rel,
            replay_npz_relpath=replay_rel,
            gt_format="synapse_npz",
            camera_convention="opengl_y_up",
            modality="skeleton_only",
            person_count=entry.person_count,
            has_3d_gt=True,
            has_world_translation=True,
            is_walking_gait=False,
            suites=suites,
            tags=tuple(sorted(set(entry.tags) | {entry.source, entry.category})),
            license=entry.license,
            commercial_allowed=is_comm,
        )
        clips.append(mb_clip)
        summaries.append(
            {
                "clip_id": entry.clip_id,
                "source": entry.source,
                "person_count": entry.person_count,
                "frames": n_frames,
                "staged_from": staged_from,
            }
        )

    manifest = MotionBenchManifest(
        version="1.1.0-subset",
        drive_root=gdrive_library.remote_uri,
        default_renderer=default_renderer,
        clips=tuple(clips),
    )
    manifest.to_json(out_root / "manifest_subset.json")
    return manifest, summaries


__all__ = [
    "COMMERCIAL_MOTION_SPDX_ALLOWLIST",
    "TRACKED_MOTION_METRICS",
    "BaselineComparisonResult",
    "BaselineDeltaItem",
    "ClipEvalOutcome",
    "ExternalVeoSlotStatus",
    "MetricDirection",
    "MotionBenchClip",
    "MotionBenchGatePolicy",
    "MotionBenchManifest",
    "MotionBenchModality",
    "MotionBenchRenderer",
    "MotionBenchScorecard",
    "MotionBenchSuiteMode",
    "MotionBenchTier",
    "OptionalExternalVeoSlot",
    "build_studio_camera_trajectory",
    "compare_scorecard_to_baseline",
    "is_commercial_motion_license",
    "is_mixamo_character_rig",
    "stage_eval_subset_as_manifest",
]
