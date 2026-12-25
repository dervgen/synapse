# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Layer 2.5 Pydantic contracts mirroring ``aether::asset_ir::muscle_tissue_ir.h`` & RFC 0131 §3.3."""

from __future__ import annotations

import math
from enum import IntEnum
from typing import Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    ValidationError,
    model_serializer,
    model_validator,
)
from pydantic.alias_generators import to_camel

from synapse.errors import ContractValidationError

MUSCLE_TISSUE_IR_VERSION: int = 1
MUSCLE_SURFACE_DETAIL_IR_VERSION: int = 1
MAX_GPU_MUSCLE_FIBERS: int = 64
MAX_VOLUME_DRIFT_PCT: float = 3.0
MAX_VEIN_HEIGHT_MM: float = 1.2
MAX_SULCUS_STRENGTH: float = 0.5
MIN_TAUT_ROUGHNESS_DELTA: float = -0.12
MAX_SWEAT_COAT_BOOST: float = 0.35
MAX_FITZPATRICK_F1_SPREAD: float = 0.08
DEFAULT_FALLBACK_BULGE_CEILING_MM: float = 22.0

# NEG-MR02 anatomical bulge ceilings (mm) for all 16 canonical visible dynamic muscle groups.
ANATOMICAL_BULGE_CEILINGS_MM: dict[str, float] = {
    "biceps_brachii": 18.0,
    "triceps_brachii": 16.0,
    "deltoid_lateral": 15.0,
    "forearm_brachioradialis": 8.0,
    "trapezius_upper": 14.0,
    "latissimus_dorsi": 16.0,
    "pectoralis_major": 18.0,
    "rectus_abdominis": 12.0,
    "external_oblique": 10.0,
    "quadriceps_rectus": 22.0,
    "hamstring_biceps": 18.0,
    "gastrocnemius_calf": 16.0,
    "gluteus_maximus": 20.0,
    "sternocleidomastoid": 6.0,
    "serratus_anterior": 8.0,
    "tibialis_anterior": 9.0,
}


class TissueZoneId(IntEnum):
    """Standardized 11 anatomical soft-tissue zones mirroring ``aether::asset_ir::TissueZoneId``."""

    kCheekLip = 0  # noqa: N815
    kNeckTrapezius = 1  # noqa: N815
    kShoulderDeltoid = 2  # noqa: N815
    kUpperArmBicep = 3  # noqa: N815
    kForearm = 4  # noqa: N815
    kTorsoAbdomen = 5  # noqa: N815
    kThigh = 6  # noqa: N815
    kCalf = 7  # noqa: N815
    kBreastMammary = 8  # noqa: N815
    kGluteal = 9  # noqa: N815
    kCreatureSoftMass = 10  # noqa: N815


class ApparelSupportLevel(IntEnum):
    """External garment/equipment support tiers mirroring ``aether::asset_ir::ApparelSupportLevel``."""

    kUnsupported = 0  # noqa: N815
    kLightSupport = 1  # noqa: N815
    kMediumSupport = 2  # noqa: N815
    kHighCompression = 3  # noqa: N815
    kRigidArmor = 4  # noqa: N815


_SUPPORT_SCALES: dict[ApparelSupportLevel, tuple[float, float]] = {
    ApparelSupportLevel.kUnsupported: (1.0, 1.0),
    ApparelSupportLevel.kLightSupport: (1.8, 0.75),
    ApparelSupportLevel.kMediumSupport: (3.2, 0.50),
    ApparelSupportLevel.kHighCompression: (6.5, 0.28),
    ApparelSupportLevel.kRigidArmor: (25.0, 0.05),
}

# SSOT table matching aether::asset_ir::default_tissue_zone_spec() verbatim:
# (thickness_mm, vol_comp, dev_comp, poisson, visco_tau_ms, fascia_mu, max_slide_mm, blanch_ms, flush_ms)
_DEFAULT_TISSUE_ZONE_TABLE: dict[TissueZoneId, tuple[float, ...]] = {
    TissueZoneId.kCheekLip: (11.0, 0.00045, 0.0035, 0.46, 120.0, 0.42, 5.0, 350.0, 2200.0),
    TissueZoneId.kNeckTrapezius: (18.0, 0.00050, 0.0040, 0.47, 150.0, 0.36, 6.0, 400.0, 2500.0),
    TissueZoneId.kShoulderDeltoid: (22.0, 0.00040, 0.0032, 0.47, 135.0, 0.34, 5.5, 400.0, 2500.0),
    TissueZoneId.kUpperArmBicep: (24.0, 0.00040, 0.0030, 0.475, 140.0, 0.35, 6.0, 400.0, 2500.0),
    TissueZoneId.kForearm: (14.0, 0.00038, 0.0028, 0.47, 115.0, 0.28, 4.0, 400.0, 2500.0),
    TissueZoneId.kTorsoAbdomen: (28.0, 0.00060, 0.0052, 0.48, 185.0, 0.45, 7.5, 400.0, 2500.0),
    TissueZoneId.kThigh: (40.0, 0.00055, 0.0046, 0.485, 200.0, 0.40, 7.5, 400.0, 2500.0),
    TissueZoneId.kCalf: (20.0, 0.00038, 0.0029, 0.47, 130.0, 0.30, 4.5, 400.0, 2500.0),
    TissueZoneId.kBreastMammary: (55.0, 0.00065, 0.0085, 0.485, 210.0, 0.50, 8.0, 400.0, 2500.0),
    TissueZoneId.kGluteal: (48.0, 0.00060, 0.0068, 0.485, 195.0, 0.44, 7.5, 400.0, 2500.0),
    TissueZoneId.kCreatureSoftMass: (75.0, 0.00070, 0.0110, 0.485, 240.0, 0.55, 8.0, 400.0, 2500.0),
}


def apparel_support_stiffness_scale(level: ApparelSupportLevel) -> float:
    """Return stiffness multiplier (> 0) for *level* (mirror of ``muscle_tissue_ir.h``)."""
    return _SUPPORT_SCALES.get(ApparelSupportLevel(int(level)), (1.0, 1.0))[0]


def apparel_support_travel_scale(level: ApparelSupportLevel) -> float:
    """Return amplitude travel scale in ``(0, 1]`` for *level* (mirror of ``muscle_tissue_ir.h``)."""
    return _SUPPORT_SCALES.get(ApparelSupportLevel(int(level)), (1.0, 1.0))[1]


def _ensure_finite_vec(values: tuple[float, ...], label: str) -> None:
    for idx, val in enumerate(values):
        if not math.isfinite(val):
            raise ValueError(f"{label}[{idx}] must be finite, got {val!r}.")


def infer_muscle_group(name: str, explicit_group: str = "") -> str:
    """Resolve canonical muscle group key from *explicit_group* or fiber *name*."""
    if explicit_group.strip():
        return explicit_group.strip().lower()
    raw = name.strip().lower()
    for suffix in ("_l", "_r", "_left", "_right"):
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)]
            break
    if raw in ANATOMICAL_BULGE_CEILINGS_MM:
        return raw
    for key in ANATOMICAL_BULGE_CEILINGS_MM:
        if raw.startswith(key) or key.startswith(raw):
            return key
    for token, group in (
        ("bicep", "biceps_brachii"),
        ("tricep", "triceps_brachii"),
        ("deltoid", "deltoid_lateral"),
        ("forearm", "forearm_brachioradialis"),
        ("brachioradialis", "forearm_brachioradialis"),
        ("quad", "quadriceps_rectus"),
        ("sterno", "sternocleidomastoid"),
        ("scm", "sternocleidomastoid"),
    ):
        if token in raw:
            return group
    return raw


def anatomical_bulge_ceiling_mm(fiber_name: str, muscle_group: str = "") -> float:
    """Return the ``NEG-MR02`` anatomical radial bulge ceiling (mm) for a fiber."""
    return ANATOMICAL_BULGE_CEILINGS_MM.get(
        infer_muscle_group(fiber_name, muscle_group), DEFAULT_FALLBACK_BULGE_CEILING_MM
    )


class _AetherWireModel(BaseModel):
    """Base Pydantic model providing bidirectional camelCase/snake_case Aether wire JSON."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    def to_aether_wire_dict(self) -> dict[str, Any]:
        return self.model_dump(by_alias=True, mode="json", exclude_none=True)

    @classmethod
    def from_aether_wire_dict(cls, data: dict[str, Any]) -> Self:
        return cls.model_validate(data)


class TissueZoneSpec(_AetherWireModel):
    """Physical mechanics & capillary recovery parameters mirroring ``aether::asset_ir::TissueZoneSpec``."""

    zone_id: TissueZoneId = TissueZoneId.kCheekLip
    thickness_mm: float = Field(default=12.0, gt=0.0, le=200.0)
    volume_compliance: float = Field(default=0.0005, gt=0.0)
    deviatoric_compliance: float = Field(default=0.004, gt=0.0)
    poisson_ratio: float = Field(default=0.47, ge=0.45, le=0.49)
    viscoelastic_tau_ms: float = Field(default=140.0, gt=0.0)
    fascia_slide_mu: float = Field(default=0.35, ge=0.0, le=1.0)
    max_skin_slide_mm: float = Field(default=6.0, ge=2.0, le=8.0)
    blanch_tau_ms: float = Field(default=400.0, gt=0.0)
    flush_tau_ms: float = Field(default=2500.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_finite(self) -> TissueZoneSpec:
        vals = (
            self.thickness_mm,
            self.volume_compliance,
            self.deviatoric_compliance,
            self.poisson_ratio,
            self.viscoelastic_tau_ms,
            self.fascia_slide_mu,
            self.max_skin_slide_mm,
            self.blanch_tau_ms,
            self.flush_tau_ms,
        )
        if not all(math.isfinite(float(v)) for v in vals):
            raise ValueError("All TissueZoneSpec float fields must be finite.")
        return self


def default_tissue_zone_spec(zone: TissueZoneId) -> TissueZoneSpec:
    """Return canonical SSOT ``TissueZoneSpec`` matching ``aether::asset_ir::default_tissue_zone_spec``."""
    z = TissueZoneId(int(zone))
    t, vc, dc, pr, vt, fm, ms, bt, ft = _DEFAULT_TISSUE_ZONE_TABLE[z]
    return TissueZoneSpec(
        zone_id=z,
        thickness_mm=t,
        volume_compliance=vc,
        deviatoric_compliance=dc,
        poisson_ratio=pr,
        viscoelastic_tau_ms=vt,
        fascia_slide_mu=fm,
        max_skin_slide_mm=ms,
        blanch_tau_ms=bt,
        flush_tau_ms=ft,
    )


def apply_apparel_support(base: TissueZoneSpec, level: ApparelSupportLevel) -> TissueZoneSpec:
    """Modulate *base* ``TissueZoneSpec`` by garment compression while preserving valid bounds."""
    k_scale = apparel_support_stiffness_scale(level)
    t_scale = apparel_support_travel_scale(level)
    return base.model_copy(
        update={
            "deviatoric_compliance": base.deviatoric_compliance / k_scale,
            "max_skin_slide_mm": max(2.0, min(8.0, base.max_skin_slide_mm * t_scale)),
        }
    )


class MuscleFiberSpec(_AetherWireModel):
    """Pose-space isovolumetric muscle contraction & bulge primitive (``NEG-MR02`` enforced)."""

    name: str = Field(..., min_length=1)
    muscle_group: str = ""
    driver_joint_index: int = Field(default=0, ge=0, le=102)
    driver_axis: int = Field(default=0, ge=0, le=2)
    zone_id: TissueZoneId = TissueZoneId.kUpperArmBicep
    origin_local: tuple[float, float, float] = (0.0, 0.0, 0.0)
    insertion_local: tuple[float, float, float] = (0.0, 0.0, 0.0)
    preferred_bulge_dir: tuple[float, float, float] = (0.0, 0.0, 1.0)
    activation_start_rad: float = 0.15
    activation_full_rad: float = 1.40
    max_radial_bulge_mm: float = Field(default=4.5, ge=0.0)
    influence_radius_mm: float = Field(default=65.0, gt=0.0, le=400.0)
    bulge_gain: float = Field(default=1.0, ge=0.0, le=4.0)
    falloff_power: float = Field(default=1.5, ge=0.25, le=8.0)

    @model_validator(mode="after")
    def _validate_fiber(self) -> MuscleFiberSpec:
        _ensure_finite_vec(self.origin_local, "origin_local")
        _ensure_finite_vec(self.insertion_local, "insertion_local")
        _ensure_finite_vec(self.preferred_bulge_dir, "preferred_bulge_dir")
        scalars = (
            self.activation_start_rad,
            self.activation_full_rad,
            self.max_radial_bulge_mm,
            self.influence_radius_mm,
            self.bulge_gain,
            self.falloff_power,
        )
        if not all(math.isfinite(float(v)) for v in scalars):
            raise ValueError("All MuscleFiberSpec scalar fields must be finite.")
        if self.activation_full_rad <= self.activation_start_rad + 1e-4:
            raise ValueError("activation_full_rad must exceed activation_start_rad.")
        if not self.muscle_group:
            self.muscle_group = infer_muscle_group(self.name)
        ceiling = anatomical_bulge_ceiling_mm(self.name, self.muscle_group)
        if self.max_radial_bulge_mm > ceiling:
            raise ContractValidationError(
                f"NEG-MR02 violation for '{self.name}' ({self.muscle_group}): "
                f"{self.max_radial_bulge_mm:.2f} mm > {ceiling:.2f} mm ceiling.",
                agent_fix_hint=f"Clamp max_radial_bulge_mm for '{self.muscle_group}' <= {ceiling:.2f} mm.",
            )
        return self


def validate_muscle_fiber_envelope(
    fiber_name: str,
    max_radial_bulge_mm: float,
    muscle_group: str = "",
) -> None:
    """Explicit ``NEG-MR02`` guard raising :class:`ContractValidationError` (exit 10) on overshoot."""
    if not math.isfinite(max_radial_bulge_mm) or max_radial_bulge_mm < 0.0:
        raise ContractValidationError(
            f"NEG-MR02 invalid bulge for '{fiber_name}': {max_radial_bulge_mm!r} mm.",
            agent_fix_hint="Provide finite non-negative max_radial_bulge_mm.",
        )
    ceiling = anatomical_bulge_ceiling_mm(fiber_name, muscle_group)
    if max_radial_bulge_mm > ceiling:
        group = infer_muscle_group(fiber_name, muscle_group)
        raise ContractValidationError(
            f"NEG-MR02 violation for '{fiber_name}' (group={group}): "
            f"{max_radial_bulge_mm:.2f} mm > {ceiling:.2f} mm ceiling.",
            agent_fix_hint=f"Clamp max_radial_bulge_mm for '{group}' to <= {ceiling:.2f} mm.",
            details={"fiber": fiber_name, "group": group, "ceiling_mm": ceiling},
        )


class PoseSpaceRbfTargetSpec(_AetherWireModel):
    """Quaternion geodesic Gaussian RBF corrective driver mirroring ``aether@0.55`` ``xyzw``.

    Python attributes use ``reference_quat_xyzw`` (matching ``aether._native.asset_ir``),
    while the Aether wire JSON boundary bridges ``"referenceQuatWxyz"`` (``[w, x, y, z]``,
    matching ``aether/asset_ir/src/serialization_vfx_sim.cc``) and also accepts
    ``"referenceQuatXyzw"`` on input.
    """

    name: str = Field(..., min_length=1)
    driver_bone_index: int = Field(default=0, ge=0, le=102)
    target_index: int = Field(default=0, ge=0)
    reference_quat_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    gaussian_radius_rad: float = Field(default=0.75, gt=1e-4)
    activation_threshold: float = Field(default=0.02, ge=0.0, lt=1.0)
    attack_tau_sec: float = Field(default=0.04, ge=0.0)
    release_tau_sec: float = Field(default=0.14, ge=0.0)
    stiffness_boost_gain: float = Field(default=3.5, ge=0.0)
    sparse_vertex_deltas_mm: list[tuple[int, float, float, float]] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _bridge_wire_quat_input(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        has_xyzw = "reference_quat_xyzw" in data or "referenceQuatXyzw" in data
        if not has_xyzw and ("referenceQuatWxyz" in data or "reference_quat_wxyz" in data):
            wxyz_raw = data.get("referenceQuatWxyz", data.get("reference_quat_wxyz"))
            if not isinstance(wxyz_raw, (list, tuple)) or len(wxyz_raw) != 4:
                raise ValueError("referenceQuatWxyz must be a 4-element [w, x, y, z] quaternion.")
            w, x, y, z = wxyz_raw
            out = dict(data)
            out.pop("referenceQuatWxyz", None)
            out.pop("reference_quat_wxyz", None)
            out["reference_quat_xyzw"] = (x, y, z, w)
            return out
        return data

    @model_serializer(mode="wrap")
    def _serialize_rbf_wire(
        self,
        handler: SerializerFunctionWrapHandler,
        info: SerializationInfo,
    ) -> dict[str, Any]:
        dumped = dict(handler(self))
        if info.by_alias:
            dumped.pop("referenceQuatXyzw", None)
            x, y, z, w = self.reference_quat_xyzw
            dumped["referenceQuatWxyz"] = [float(w), float(x), float(y), float(z)]
        return dumped

    @model_validator(mode="after")
    def _validate_rbf(self) -> PoseSpaceRbfTargetSpec:
        _ensure_finite_vec(self.reference_quat_xyzw, "reference_quat_xyzw")
        if sum(c * c for c in self.reference_quat_xyzw) <= 1e-6:
            raise ValueError("reference_quat_xyzw must be a non-zero quaternion.")
        vals = (
            self.gaussian_radius_rad,
            self.activation_threshold,
            self.attack_tau_sec,
            self.release_tau_sec,
            self.stiffness_boost_gain,
        )
        if not all(math.isfinite(float(v)) for v in vals):
            raise ValueError("All PoseSpaceRbfTargetSpec float fields must be finite.")
        return self


class SecondarySpringBoneSpec(_AetherWireModel):
    """3D local-space secondary spring-damper bone descriptor mirroring ``muscle_tissue_ir.h``."""

    name: str = Field(..., min_length=1)
    parent_bone_index: int = Field(default=0, ge=0, le=102)
    bone_index: int = Field(default=0, ge=0, le=102)
    zone_id: TissueZoneId = TissueZoneId.kBreastMammary
    support_level: ApparelSupportLevel = ApparelSupportLevel.kUnsupported
    local_rest_dir: tuple[float, float, float] = (0.0, 0.0, 1.0)
    rest_length_m: float = Field(default=0.09, gt=1e-4)
    stiffness: float = Field(default=120.0, gt=0.0)
    damping_ratio: float = Field(default=0.42, ge=0.0)
    gravity_scale: float = Field(default=0.65, ge=0.0)
    inertia_scale: float = Field(default=0.85, ge=0.0)
    max_accel_m_s2: float = Field(default=35.0, gt=0.0)
    max_cone_angle_rad: float = Field(default=0.42, ge=0.0)
    ellipsoid_limit_pos_m: tuple[float, float, float] = (0.03, 0.035, 0.035)
    ellipsoid_limit_neg_m: tuple[float, float, float] = (0.03, 0.045, 0.012)

    @model_validator(mode="after")
    def _validate_spring(self) -> SecondarySpringBoneSpec:
        _ensure_finite_vec(self.local_rest_dir, "local_rest_dir")
        _ensure_finite_vec(self.ellipsoid_limit_pos_m, "ellipsoid_limit_pos_m")
        _ensure_finite_vec(self.ellipsoid_limit_neg_m, "ellipsoid_limit_neg_m")
        if sum(v * v for v in self.local_rest_dir) <= 1e-6:
            raise ValueError("local_rest_dir must be a non-zero 3-vector.")
        if any(v < 0.0 for v in (*self.ellipsoid_limit_pos_m, *self.ellipsoid_limit_neg_m)):
            raise ValueError("ellipsoid_limit_{pos,neg}_m components must be >= 0.")
        vals = (
            self.rest_length_m,
            self.stiffness,
            self.damping_ratio,
            self.gravity_scale,
            self.inertia_scale,
            self.max_accel_m_s2,
            self.max_cone_angle_rad,
        )
        if not all(math.isfinite(float(v)) for v in vals):
            raise ValueError("All SecondarySpringBoneSpec float fields must be finite.")
        return self


class MuscleSurfaceDetailSpec(_AetherWireModel):
    """Subdermal vein, sulcus AO, and skin-tension roughness IR mirroring RFC 0131 §3.3."""

    schema_version: int = Field(default=MUSCLE_SURFACE_DETAIL_IR_VERSION, ge=1, le=1)
    vein_displacement_map: str = ""
    vein_max_height_mm: float = Field(default=0.8, ge=0.0, le=MAX_VEIN_HEIGHT_MM)
    sulcus_ao_map: str = ""
    sulcus_strength: float = Field(default=0.25, ge=0.0, le=MAX_SULCUS_STRENGTH)
    taut_roughness_delta_map: str = ""
    taut_roughness_delta: float = Field(default=-0.06, ge=MIN_TAUT_ROUGHNESS_DELTA, le=0.0)
    sweat_coat_boost: float = Field(default=0.10, ge=0.0, le=MAX_SWEAT_COAT_BOOST)
    vascular_band_mask_map: str = ""

    @model_validator(mode="after")
    def _validate_surface_detail(self) -> MuscleSurfaceDetailSpec:
        vals = (
            self.vein_max_height_mm,
            self.sulcus_strength,
            self.taut_roughness_delta,
            self.sweat_coat_boost,
        )
        if not all(math.isfinite(float(v)) for v in vals):
            raise ValueError("All MuscleSurfaceDetailSpec float fields must be finite.")
        return self


class MuscleTissueIRBundle(_AetherWireModel):
    """Complete personalized muscle, soft-tissue, RBF PSD, and surface detail IR bundle."""

    schema_version: int = Field(default=MUSCLE_TISSUE_IR_VERSION, ge=1, le=1)
    character_id: str = Field(default="unnamed_character", min_length=1)
    skeleton_spec: str = "HUMANOID_65"
    tissue_zones: list[TissueZoneSpec] = Field(default_factory=list)
    muscle_fibers: list[MuscleFiberSpec] = Field(default_factory=list)
    rbf_targets: list[PoseSpaceRbfTargetSpec] = Field(default_factory=list)
    spring_bones: list[SecondarySpringBoneSpec] = Field(default_factory=list)
    surface_detail: MuscleSurfaceDetailSpec | None = None
    source_model_id: str = "analytical_inverse_muscle_v1"
    license_spdx: str = "Apache-2.0"

    @model_validator(mode="after")
    def _validate_bundle(self) -> MuscleTissueIRBundle:
        if len(self.muscle_fibers) > MAX_GPU_MUSCLE_FIBERS:
            raise ValueError(
                f"muscle_fibers count ({len(self.muscle_fibers)}) > {MAX_GPU_MUSCLE_FIBERS}."
            )
        return self

    @classmethod
    def from_aether_wire_dict(cls, data: dict[str, Any]) -> MuscleTissueIRBundle:
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            raise ContractValidationError(
                f"Invalid MuscleTissueIRBundle wire payload: {exc}",
                agent_fix_hint="Verify MuscleTissueIRBundle fields conform to muscle_tissue_ir.h and NEG-MR02.",
            ) from exc


__all__ = [
    "ANATOMICAL_BULGE_CEILINGS_MM",
    "DEFAULT_FALLBACK_BULGE_CEILING_MM",
    "MAX_FITZPATRICK_F1_SPREAD",
    "MAX_GPU_MUSCLE_FIBERS",
    "MAX_SULCUS_STRENGTH",
    "MAX_SWEAT_COAT_BOOST",
    "MAX_VEIN_HEIGHT_MM",
    "MAX_VOLUME_DRIFT_PCT",
    "MIN_TAUT_ROUGHNESS_DELTA",
    "MUSCLE_SURFACE_DETAIL_IR_VERSION",
    "MUSCLE_TISSUE_IR_VERSION",
    "ApparelSupportLevel",
    "MuscleFiberSpec",
    "MuscleSurfaceDetailSpec",
    "MuscleTissueIRBundle",
    "PoseSpaceRbfTargetSpec",
    "SecondarySpringBoneSpec",
    "TissueZoneId",
    "TissueZoneSpec",
    "anatomical_bulge_ceiling_mm",
    "apparel_support_stiffness_scale",
    "apparel_support_travel_scale",
    "apply_apparel_support",
    "default_tissue_zone_spec",
    "infer_muscle_group",
    "validate_muscle_fiber_envelope",
]
