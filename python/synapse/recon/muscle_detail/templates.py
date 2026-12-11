# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""16 canonical visible dynamic muscle group templates & UV vascular/sulcus bands (SYN-RFC-0081 §2.1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from synapse.mocap.rig_spec import HUMANOID_SKELETON_SPEC
from synapse.recon.muscle_detail.contracts import (
    ANATOMICAL_BULGE_CEILINGS_MM,
    ApparelSupportLevel,
    MuscleFiberSpec,
    SecondarySpringBoneSpec,
    TissueZoneId,
    TissueZoneSpec,
    default_tissue_zone_spec,
)

BodyProfile = Literal["athletic", "average", "high_adipose"]

HUMANOID_BONE_NAME_TO_INDEX: dict[str, int] = {
    name: idx for idx, (name, _parent, _offset) in enumerate(HUMANOID_SKELETON_SPEC)
}


@dataclass(frozen=True)
class MuscleGroupTemplate:
    """Canonical bilateral muscle group definition anchored to ``HUMANOID_SKELETON_SPEC``."""

    group_id: str
    zone_id: TissueZoneId
    driver_bone_pattern: str
    driver_axis: int
    origin_local_l: tuple[float, float, float]
    insertion_local_l: tuple[float, float, float]
    preferred_bulge_dir_l: tuple[float, float, float]
    activation_start_rad: float
    activation_full_rad: float
    default_max_radial_bulge_mm: float
    bulge_ceiling_mm: float
    default_influence_radius_mm: float
    uv_vascular_rect_l: tuple[float, float, float, float] | None = None
    uv_sulcus_rect_l: tuple[float, float, float, float] | None = None


# 16 canonical visible dynamic muscle groups (SYN-RFC-0081 §2.1); bilateral l/r yields 32 fibers.
CANONICAL_MUSCLE_GROUP_TEMPLATES: tuple[MuscleGroupTemplate, ...] = (
    # Upper limb & shoulder/back (6 groups)
    MuscleGroupTemplate(
        group_id="biceps_brachii",
        zone_id=TissueZoneId.kUpperArmBicep,
        driver_bone_pattern="forearm_{side}",
        driver_axis=2,
        origin_local_l=(0.18, 1.44, 0.02),
        insertion_local_l=(0.42, 1.44, 0.02),
        preferred_bulge_dir_l=(0.0, 0.35, 0.94),
        activation_start_rad=0.15,
        activation_full_rad=1.55,
        default_max_radial_bulge_mm=10.5,
        bulge_ceiling_mm=ANATOMICAL_BULGE_CEILINGS_MM["biceps_brachii"],
        default_influence_radius_mm=62.0,
        uv_vascular_rect_l=(0.10, 0.14, 0.26, 0.34),
        uv_sulcus_rect_l=(0.08, 0.12, 0.28, 0.36),
    ),
    MuscleGroupTemplate(
        group_id="triceps_brachii",
        zone_id=TissueZoneId.kUpperArmBicep,
        driver_bone_pattern="forearm_{side}",
        driver_axis=2,
        origin_local_l=(0.18, 1.43, -0.03),
        insertion_local_l=(0.42, 1.43, -0.02),
        preferred_bulge_dir_l=(0.0, -0.35, -0.94),
        activation_start_rad=0.10,
        activation_full_rad=1.35,
        default_max_radial_bulge_mm=9.0,
        bulge_ceiling_mm=ANATOMICAL_BULGE_CEILINGS_MM["triceps_brachii"],
        default_influence_radius_mm=60.0,
        uv_vascular_rect_l=None,
        uv_sulcus_rect_l=(0.10, 0.36, 0.26, 0.48),
    ),
    MuscleGroupTemplate(
        group_id="deltoid_lateral",
        zone_id=TissueZoneId.kShoulderDeltoid,
        driver_bone_pattern="upper_arm_{side}",
        driver_axis=2,
        origin_local_l=(0.14, 1.48, 0.0),
        insertion_local_l=(0.28, 1.44, 0.0),
        preferred_bulge_dir_l=(0.82, 0.50, 0.27),
        activation_start_rad=0.12,
        activation_full_rad=1.45,
        default_max_radial_bulge_mm=8.5,
        bulge_ceiling_mm=ANATOMICAL_BULGE_CEILINGS_MM["deltoid_lateral"],
        default_influence_radius_mm=70.0,
        uv_vascular_rect_l=None,
        uv_sulcus_rect_l=(0.06, 0.06, 0.22, 0.18),
    ),
    MuscleGroupTemplate(
        group_id="forearm_brachioradialis",
        zone_id=TissueZoneId.kForearm,
        driver_bone_pattern="forearm_{side}",
        driver_axis=2,
        origin_local_l=(0.44, 1.44, 0.01),
        insertion_local_l=(0.66, 1.44, 0.01),
        preferred_bulge_dir_l=(0.0, 0.65, 0.76),
        activation_start_rad=0.15,
        activation_full_rad=1.40,
        default_max_radial_bulge_mm=4.8,
        bulge_ceiling_mm=ANATOMICAL_BULGE_CEILINGS_MM["forearm_brachioradialis"],
        default_influence_radius_mm=42.0,
        uv_vascular_rect_l=(0.28, 0.12, 0.48, 0.36),
        uv_sulcus_rect_l=(0.28, 0.14, 0.46, 0.34),
    ),
    MuscleGroupTemplate(
        group_id="trapezius_upper",
        zone_id=TissueZoneId.kNeckTrapezius,
        driver_bone_pattern="clavicle_{side}",
        driver_axis=2,
        origin_local_l=(0.02, 1.54, -0.04),
        insertion_local_l=(0.15, 1.46, -0.02),
        preferred_bulge_dir_l=(0.35, 0.75, -0.56),
        activation_start_rad=0.08,
        activation_full_rad=0.85,
        default_max_radial_bulge_mm=7.5,
        bulge_ceiling_mm=ANATOMICAL_BULGE_CEILINGS_MM["trapezius_upper"],
        default_influence_radius_mm=75.0,
        uv_vascular_rect_l=None,
        uv_sulcus_rect_l=(0.34, 0.02, 0.48, 0.10),
    ),
    MuscleGroupTemplate(
        group_id="latissimus_dorsi",
        zone_id=TissueZoneId.kTorsoAbdomen,
        driver_bone_pattern="upper_arm_{side}",
        driver_axis=0,
        origin_local_l=(0.05, 1.12, -0.09),
        insertion_local_l=(0.16, 1.38, -0.06),
        preferred_bulge_dir_l=(0.55, 0.10, -0.83),
        activation_start_rad=0.12,
        activation_full_rad=1.30,
        default_max_radial_bulge_mm=9.0,
        bulge_ceiling_mm=ANATOMICAL_BULGE_CEILINGS_MM["latissimus_dorsi"],
        default_influence_radius_mm=95.0,
        uv_vascular_rect_l=None,
        uv_sulcus_rect_l=(0.52, 0.38, 0.70, 0.56),
    ),
    # Torso (4 groups incl. serratus_anterior)
    MuscleGroupTemplate(
        group_id="pectoralis_major",
        zone_id=TissueZoneId.kTorsoAbdomen,
        driver_bone_pattern="upper_arm_{side}",
        driver_axis=1,
        origin_local_l=(0.02, 1.36, 0.11),
        insertion_local_l=(0.18, 1.40, 0.06),
        preferred_bulge_dir_l=(0.25, 0.10, 0.96),
        activation_start_rad=0.10,
        activation_full_rad=1.20,
        default_max_radial_bulge_mm=10.0,
        bulge_ceiling_mm=ANATOMICAL_BULGE_CEILINGS_MM["pectoralis_major"],
        default_influence_radius_mm=90.0,
        uv_vascular_rect_l=None,
        uv_sulcus_rect_l=(0.50, 0.12, 0.70, 0.28),
    ),
    MuscleGroupTemplate(
        group_id="rectus_abdominis",
        zone_id=TissueZoneId.kTorsoAbdomen,
        driver_bone_pattern="spine_02",
        driver_axis=0,
        origin_local_l=(0.04, 0.96, 0.11),
        insertion_local_l=(0.04, 1.28, 0.11),
        preferred_bulge_dir_l=(0.10, 0.0, 0.995),
        activation_start_rad=0.08,
        activation_full_rad=0.90,
        default_max_radial_bulge_mm=6.5,
        bulge_ceiling_mm=ANATOMICAL_BULGE_CEILINGS_MM["rectus_abdominis"],
        default_influence_radius_mm=65.0,
        uv_vascular_rect_l=None,
        uv_sulcus_rect_l=(0.52, 0.28, 0.66, 0.50),
    ),
    MuscleGroupTemplate(
        group_id="external_oblique",
        zone_id=TissueZoneId.kTorsoAbdomen,
        driver_bone_pattern="spine_01",
        driver_axis=1,
        origin_local_l=(0.12, 0.98, 0.05),
        insertion_local_l=(0.14, 1.24, 0.04),
        preferred_bulge_dir_l=(0.78, 0.0, 0.62),
        activation_start_rad=0.10,
        activation_full_rad=0.95,
        default_max_radial_bulge_mm=5.5,
        bulge_ceiling_mm=ANATOMICAL_BULGE_CEILINGS_MM["external_oblique"],
        default_influence_radius_mm=75.0,
        uv_vascular_rect_l=None,
        uv_sulcus_rect_l=(0.66, 0.30, 0.78, 0.50),
    ),
    MuscleGroupTemplate(
        group_id="serratus_anterior",
        zone_id=TissueZoneId.kTorsoAbdomen,
        driver_bone_pattern="chest",
        driver_axis=1,
        origin_local_l=(0.13, 1.24, 0.04),
        insertion_local_l=(0.16, 1.36, 0.01),
        preferred_bulge_dir_l=(0.86, 0.05, 0.50),
        activation_start_rad=0.10,
        activation_full_rad=1.05,
        default_max_radial_bulge_mm=4.2,
        bulge_ceiling_mm=ANATOMICAL_BULGE_CEILINGS_MM["serratus_anterior"],
        default_influence_radius_mm=58.0,
        uv_vascular_rect_l=None,
        uv_sulcus_rect_l=(0.68, 0.20, 0.80, 0.32),
    ),
    # Lower limb & neck (6 groups incl. tibialis_anterior)
    MuscleGroupTemplate(
        group_id="quadriceps_rectus",
        zone_id=TissueZoneId.kThigh,
        driver_bone_pattern="shin_{side}",
        driver_axis=0,
        origin_local_l=(0.10, 0.84, 0.06),
        insertion_local_l=(0.10, 0.48, 0.05),
        preferred_bulge_dir_l=(0.0, 0.05, 0.998),
        activation_start_rad=0.15,
        activation_full_rad=1.65,
        default_max_radial_bulge_mm=13.0,
        bulge_ceiling_mm=ANATOMICAL_BULGE_CEILINGS_MM["quadriceps_rectus"],
        default_influence_radius_mm=88.0,
        uv_vascular_rect_l=None,
        uv_sulcus_rect_l=(0.10, 0.54, 0.34, 0.78),
    ),
    MuscleGroupTemplate(
        group_id="hamstring_biceps",
        zone_id=TissueZoneId.kThigh,
        driver_bone_pattern="shin_{side}",
        driver_axis=0,
        origin_local_l=(0.10, 0.82, -0.06),
        insertion_local_l=(0.10, 0.48, -0.05),
        preferred_bulge_dir_l=(0.0, 0.05, -0.998),
        activation_start_rad=0.15,
        activation_full_rad=1.60,
        default_max_radial_bulge_mm=10.5,
        bulge_ceiling_mm=ANATOMICAL_BULGE_CEILINGS_MM["hamstring_biceps"],
        default_influence_radius_mm=82.0,
        uv_vascular_rect_l=None,
        uv_sulcus_rect_l=(0.36, 0.54, 0.54, 0.78),
    ),
    MuscleGroupTemplate(
        group_id="gastrocnemius_calf",
        zone_id=TissueZoneId.kCalf,
        driver_bone_pattern="ankle_{side}",
        driver_axis=0,
        origin_local_l=(0.10, 0.44, -0.04),
        insertion_local_l=(0.10, 0.18, -0.03),
        preferred_bulge_dir_l=(0.0, 0.05, -0.998),
        activation_start_rad=0.10,
        activation_full_rad=1.05,
        default_max_radial_bulge_mm=9.5,
        bulge_ceiling_mm=ANATOMICAL_BULGE_CEILINGS_MM["gastrocnemius_calf"],
        default_influence_radius_mm=62.0,
        uv_vascular_rect_l=(0.56, 0.58, 0.74, 0.82),
        uv_sulcus_rect_l=(0.56, 0.58, 0.74, 0.82),
    ),
    MuscleGroupTemplate(
        group_id="tibialis_anterior",
        zone_id=TissueZoneId.kCalf,
        driver_bone_pattern="ankle_{side}",
        driver_axis=0,
        origin_local_l=(0.11, 0.42, 0.04),
        insertion_local_l=(0.10, 0.14, 0.04),
        preferred_bulge_dir_l=(0.20, 0.0, 0.98),
        activation_start_rad=0.08,
        activation_full_rad=0.85,
        default_max_radial_bulge_mm=4.8,
        bulge_ceiling_mm=ANATOMICAL_BULGE_CEILINGS_MM["tibialis_anterior"],
        default_influence_radius_mm=44.0,
        uv_vascular_rect_l=(0.74, 0.62, 0.90, 0.88),
        uv_sulcus_rect_l=(0.74, 0.62, 0.88, 0.84),
    ),
    MuscleGroupTemplate(
        group_id="gluteus_maximus",
        zone_id=TissueZoneId.kGluteal,
        driver_bone_pattern="thigh_{side}",
        driver_axis=0,
        origin_local_l=(0.09, 0.96, -0.09),
        insertion_local_l=(0.11, 0.80, -0.08),
        preferred_bulge_dir_l=(0.22, -0.05, -0.97),
        activation_start_rad=0.10,
        activation_full_rad=1.20,
        default_max_radial_bulge_mm=11.5,
        bulge_ceiling_mm=ANATOMICAL_BULGE_CEILINGS_MM["gluteus_maximus"],
        default_influence_radius_mm=105.0,
        uv_vascular_rect_l=None,
        uv_sulcus_rect_l=(0.76, 0.36, 0.94, 0.54),
    ),
    MuscleGroupTemplate(
        group_id="sternocleidomastoid",
        zone_id=TissueZoneId.kNeckTrapezius,
        driver_bone_pattern="head",
        driver_axis=1,
        origin_local_l=(0.02, 1.46, 0.05),
        insertion_local_l=(0.05, 1.58, 0.01),
        preferred_bulge_dir_l=(0.62, 0.0, 0.78),
        activation_start_rad=0.10,
        activation_full_rad=0.90,
        default_max_radial_bulge_mm=3.5,
        bulge_ceiling_mm=ANATOMICAL_BULGE_CEILINGS_MM["sternocleidomastoid"],
        default_influence_radius_mm=32.0,
        uv_vascular_rect_l=(0.78, 0.04, 0.94, 0.18),
        uv_sulcus_rect_l=(0.78, 0.04, 0.94, 0.18),
    ),
)

CANONICAL_MUSCLE_GROUP_MAP: dict[str, MuscleGroupTemplate] = {
    tpl.group_id: tpl for tpl in CANONICAL_MUSCLE_GROUP_TEMPLATES
}

# Supplementary vascular/tendon UV bands (dorsum of hand & foot) per SYN-RFC-0081 §2.2.
EXTRA_VASCULAR_UV_BANDS: tuple[tuple[float, float, float, float], ...] = (
    (0.04, 0.82, 0.22, 0.96),  # hand dorsum
    (0.24, 0.82, 0.42, 0.96),  # foot dorsum
)

_PROFILE_BULGE_SCALE: dict[BodyProfile, float] = {
    "athletic": 1.35,
    "average": 1.0,
    "high_adipose": 0.65,
}

_PROFILE_TISSUE_SCALE: dict[BodyProfile, tuple[float, float]] = {
    # (thickness_scale, deviatoric_compliance_scale)
    "athletic": (0.72, 0.68),
    "average": (1.0, 1.0),
    "high_adipose": (1.42, 1.55),
}


def _mirror_vec_x(
    vec: tuple[float, float, float], side: Literal["l", "r"]
) -> tuple[float, float, float]:
    if side == "l":
        return vec
    return (-vec[0], vec[1], vec[2])


def resolve_driver_joint_index(bone_pattern: str, side: Literal["l", "r"]) -> int:
    """Resolve *bone_pattern* to its canonical 65-bone ``HUMANOID_SKELETON_SPEC`` index."""
    bone_name = bone_pattern.format(side=side)
    if bone_name not in HUMANOID_BONE_NAME_TO_INDEX:
        raise KeyError(f"Bone '{bone_name}' not found in 65-bone HUMANOID_SKELETON_SPEC.")
    return HUMANOID_BONE_NAME_TO_INDEX[bone_name]


def build_canonical_muscle_fibers(
    body_profile: BodyProfile = "average",
    groups: Sequence[str] | None = None,
    sides: Sequence[Literal["l", "r"]] = ("l", "r"),
) -> list[MuscleFiberSpec]:
    """Instantiate bilateral ``MuscleFiberSpec`` list across all 16 (or selected) canonical groups."""
    scale = _PROFILE_BULGE_SCALE[body_profile]
    selected = (
        [CANONICAL_MUSCLE_GROUP_MAP[g] for g in groups]
        if groups is not None
        else list(CANONICAL_MUSCLE_GROUP_TEMPLATES)
    )
    fibers: list[MuscleFiberSpec] = []
    for tpl in selected:
        for side in sides:
            bulge = min(tpl.default_max_radial_bulge_mm * scale, tpl.bulge_ceiling_mm)
            fibers.append(
                MuscleFiberSpec(
                    name=f"{tpl.group_id}_{side}",
                    muscle_group=tpl.group_id,
                    driver_joint_index=resolve_driver_joint_index(tpl.driver_bone_pattern, side),
                    driver_axis=tpl.driver_axis,
                    zone_id=tpl.zone_id,
                    origin_local=_mirror_vec_x(tpl.origin_local_l, side),
                    insertion_local=_mirror_vec_x(tpl.insertion_local_l, side),
                    preferred_bulge_dir=_mirror_vec_x(tpl.preferred_bulge_dir_l, side),
                    activation_start_rad=tpl.activation_start_rad,
                    activation_full_rad=tpl.activation_full_rad,
                    max_radial_bulge_mm=round(bulge, 4),
                    influence_radius_mm=tpl.default_influence_radius_mm,
                )
            )
    return fibers


def build_canonical_tissue_zones(
    body_profile: BodyProfile = "average",
    bmi: float | None = None,
) -> list[TissueZoneSpec]:
    """Build all 11 canonical ``TissueZoneSpec`` entries modulated by *body_profile* or *bmi*."""
    thick_scale, comp_scale = _PROFILE_TISSUE_SCALE[body_profile]
    if bmi is not None:
        bmi_ratio = max(0.65, min(1.85, float(bmi) / 22.5))
        thick_scale *= bmi_ratio
        comp_scale *= bmi_ratio**1.15
    zones: list[TissueZoneSpec] = []
    for z in TissueZoneId:
        base = default_tissue_zone_spec(z)
        zones.append(
            base.model_copy(
                update={
                    "thickness_mm": round(min(180.0, max(4.0, base.thickness_mm * thick_scale)), 3),
                    "deviatoric_compliance": round(
                        max(1e-4, base.deviatoric_compliance * comp_scale), 6
                    ),
                }
            )
        )
    return zones


def build_canonical_spring_bones(
    body_profile: BodyProfile = "average",
    support_level: ApparelSupportLevel = ApparelSupportLevel.kUnsupported,
) -> list[SecondarySpringBoneSpec]:
    """Return canonical secondary soft-tissue spring bones for mammary, gluteal, thigh, & abdomen."""
    stiff_mult = {"athletic": 1.35, "average": 1.0, "high_adipose": 0.68}[body_profile]
    damp_mult = {"athletic": 1.15, "average": 1.0, "high_adipose": 0.85}[body_profile]
    chest_idx = HUMANOID_BONE_NAME_TO_INDEX["chest"]
    pelvis_idx = HUMANOID_BONE_NAME_TO_INDEX["pelvis"]
    spine1_idx = HUMANOID_BONE_NAME_TO_INDEX["spine_01"]
    thigh_l_idx = HUMANOID_BONE_NAME_TO_INDEX["thigh_l"]
    thigh_r_idx = HUMANOID_BONE_NAME_TO_INDEX["thigh_r"]
    return [
        SecondarySpringBoneSpec(
            name="breast_l",
            parent_bone_index=chest_idx,
            bone_index=chest_idx,
            zone_id=TissueZoneId.kBreastMammary,
            support_level=support_level,
            local_rest_dir=(0.15, -0.10, 0.98),
            rest_length_m=0.09,
            stiffness=round(115.0 * stiff_mult, 3),
            damping_ratio=round(0.42 * damp_mult, 4),
        ),
        SecondarySpringBoneSpec(
            name="breast_r",
            parent_bone_index=chest_idx,
            bone_index=chest_idx,
            zone_id=TissueZoneId.kBreastMammary,
            support_level=support_level,
            local_rest_dir=(-0.15, -0.10, 0.98),
            rest_length_m=0.09,
            stiffness=round(115.0 * stiff_mult, 3),
            damping_ratio=round(0.42 * damp_mult, 4),
        ),
        SecondarySpringBoneSpec(
            name="glute_l",
            parent_bone_index=pelvis_idx,
            bone_index=thigh_l_idx,
            zone_id=TissueZoneId.kGluteal,
            support_level=support_level,
            local_rest_dir=(0.20, -0.15, -0.96),
            rest_length_m=0.10,
            stiffness=round(150.0 * stiff_mult, 3),
            damping_ratio=round(0.48 * damp_mult, 4),
        ),
        SecondarySpringBoneSpec(
            name="glute_r",
            parent_bone_index=pelvis_idx,
            bone_index=thigh_r_idx,
            zone_id=TissueZoneId.kGluteal,
            support_level=support_level,
            local_rest_dir=(-0.20, -0.15, -0.96),
            rest_length_m=0.10,
            stiffness=round(150.0 * stiff_mult, 3),
            damping_ratio=round(0.48 * damp_mult, 4),
        ),
        SecondarySpringBoneSpec(
            name="thigh_soft_l",
            parent_bone_index=thigh_l_idx,
            bone_index=thigh_l_idx,
            zone_id=TissueZoneId.kThigh,
            support_level=support_level,
            local_rest_dir=(0.0, -0.10, 0.995),
            rest_length_m=0.11,
            stiffness=round(190.0 * stiff_mult, 3),
            damping_ratio=round(0.52 * damp_mult, 4),
        ),
        SecondarySpringBoneSpec(
            name="abdomen_soft",
            parent_bone_index=spine1_idx,
            bone_index=spine1_idx,
            zone_id=TissueZoneId.kTorsoAbdomen,
            support_level=support_level,
            local_rest_dir=(0.0, -0.05, 0.998),
            rest_length_m=0.10,
            stiffness=round(165.0 * stiff_mult, 3),
            damping_ratio=round(0.50 * damp_mult, 4),
        ),
    ]


def _rasterize_uv_rects(
    height: int,
    width: int,
    rects: Sequence[tuple[float, float, float, float]],
) -> np.ndarray:
    """Vectorized rasterization of normalized ``[u0, v0, u1, v1]`` UV band rectangles."""
    mask = np.zeros((height, width), dtype=np.float32)
    if height <= 0 or width <= 0 or not rects:
        return mask
    u = (np.arange(width, dtype=np.float32) + 0.5) / float(width)
    v = (np.arange(height, dtype=np.float32) + 0.5) / float(height)
    uu, vv = np.meshgrid(u, v)
    for u0, v0, u1, v1 in rects:
        inside = (uu >= u0) & (uu <= u1) & (vv >= v0) & (vv <= v1)
        mask = np.where(inside, 1.0, mask)
    return mask.astype(np.float32)


def build_uv_vascular_band_mask(
    height: int,
    width: int,
    groups: Sequence[str] | None = None,
    include_extremities: bool = True,
) -> np.ndarray:
    """Build pure-NumPy ``(H, W)`` float32 mask of legal anatomical vascular/tendon UV bands."""
    selected = (
        [CANONICAL_MUSCLE_GROUP_MAP[g] for g in groups]
        if groups is not None
        else list(CANONICAL_MUSCLE_GROUP_TEMPLATES)
    )
    rects: list[tuple[float, float, float, float]] = [
        tpl.uv_vascular_rect_l for tpl in selected if tpl.uv_vascular_rect_l is not None
    ]
    if include_extremities:
        rects.extend(EXTRA_VASCULAR_UV_BANDS)
    return _rasterize_uv_rects(height, width, rects)


def build_uv_sulcus_band_mask(
    height: int,
    width: int,
    groups: Sequence[str] | None = None,
) -> np.ndarray:
    """Build pure-NumPy ``(H, W)`` float32 mask of inter-muscular sulcus boundary UV bands."""
    selected = (
        [CANONICAL_MUSCLE_GROUP_MAP[g] for g in groups]
        if groups is not None
        else list(CANONICAL_MUSCLE_GROUP_TEMPLATES)
    )
    rects = [tpl.uv_sulcus_rect_l for tpl in selected if tpl.uv_sulcus_rect_l is not None]
    return _rasterize_uv_rects(height, width, rects)


__all__ = [
    "CANONICAL_MUSCLE_GROUP_MAP",
    "CANONICAL_MUSCLE_GROUP_TEMPLATES",
    "EXTRA_VASCULAR_UV_BANDS",
    "HUMANOID_BONE_NAME_TO_INDEX",
    "BodyProfile",
    "MuscleGroupTemplate",
    "build_canonical_muscle_fibers",
    "build_canonical_spring_bones",
    "build_canonical_tissue_zones",
    "build_uv_sulcus_band_mask",
    "build_uv_vascular_band_mask",
    "resolve_driver_joint_index",
]
