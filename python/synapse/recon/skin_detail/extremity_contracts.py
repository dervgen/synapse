# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Layer 2.5 Pydantic v2 contracts for SYN-RFC-0080 (ExtremitySkinRecon-v1).

Extends the SYN-RFC-0079 v1 wrinkle bank to full 5-finger hands, fingernails/toenails
(``kNailKeratin``), and foot/ankle/plantar/heel anatomy while remaining 100% compatible
with ``schema_version == 1`` and validating all bone names against the authoritative
103-bone ``CINEMA_FULL_BODY_SKELETON_SPEC`` in ``synapse.mocap.rig_spec``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from synapse.errors import ContractValidationError
from synapse.mocap.rig_spec import CINEMA_FULL_BODY_SKELETON_SPEC
from synapse.recon.skin_detail.contracts import (
    HAND_SKIN_WRINKLE_REGIONS,
    MAX_SKIN_WRINKLE_GAIN,
    WrinkleDriverMode,
)

EXTREMITY_SKIN_BANK_IR_VERSION: int = 2
MAX_EXTREMITY_MASK_ATLASES: int = 8
MAX_EXTREMITY_BINDINGS: int = 32
MAX_HAND_DISPLACEMENT_MM: float = 2.0
MAX_FACE_DISPLACEMENT_MM: float = 2.5
MAX_THIN_FOLD_DISPLACEMENT_MM: float = 2.5
MAX_FOOT_ANKLE_DISPLACEMENT_MM: float = 3.0
MAX_ELBOW_KNEE_DISPLACEMENT_MM: float = 3.5
MAX_NAIL_RIDGE_MM: float = 0.25
DEFAULT_COMPRESS_STRAIN_SCALE: float = 0.18
MAX_HIGH_ELASTIC_COMPRESS_STRAIN_SCALE: float = 0.60

ExtremityDomain = Literal["hand_full", "foot_ankle", "elbow_knee"]

ExtremitySkinRegion = Literal[
    # v1 SkinWrinkleRegion (SYN-RFC-0079)
    "face_brow",
    "face_crows_feet",
    "face_nasolabial",
    "face_forehead",
    "face_glabella",
    "face_bunny_lines",
    "face_marionette",
    "face_perioral_radial",
    "face_tear_trough",
    "hand_dorsal_mcp",
    "hand_dorsal_pip",
    "hand_dorsal_dip",
    "hand_palmar_flexion",
    "hand_thenar",
    "hand_hypothenar",
    "wrist_flexion",
    "elbow_inner_crease",
    "elbow_outer_fold",
    "knee_posterior",
    "knee_patellar",
    "neck_platysma",
    # SYN-RFC-0080 5-finger hand regions
    "hand_thumb_cmc",
    "hand_thumb_mcp",
    "hand_thumb_ip",
    "hand_index_mcp",
    "hand_index_pip",
    "hand_index_dip",
    "hand_middle_mcp",
    "hand_middle_pip",
    "hand_middle_dip",
    "hand_ring_mcp",
    "hand_ring_pip",
    "hand_ring_dip",
    "hand_pinky_mcp",
    "hand_pinky_pip",
    "hand_pinky_dip",
    "hand_nail_cuticle",
    # SYN-RFC-0080 foot & ankle regions
    "ankle_anterior_crease",
    "ankle_achilles_fold",
    "ankle_malleolus_stretch",
    "foot_dorsum_tendon",
    "foot_toe_mtp",
    "foot_toe_ip",
    "foot_plantar_arch",
    "foot_heel_callus",
    # RFC 0131 §3.1/§3.4 specialized high-elastic thin skin & mucocutaneous junction (60..62)
    "areolar_nodular",
    "high_elastic_thin_fold",
    "mucosal_cutaneous_junction",
]

SPECIALIZED_THIN_FOLD_REGIONS: frozenset[str] = frozenset(
    {
        "areolar_nodular",
        "high_elastic_thin_fold",
        "mucosal_cutaneous_junction",
    }
)

FULL_HAND_FINGER_JOINT_REGIONS: frozenset[str] = frozenset(
    {
        "hand_thumb_cmc",
        "hand_thumb_mcp",
        "hand_thumb_ip",
        "hand_index_mcp",
        "hand_index_pip",
        "hand_index_dip",
        "hand_middle_mcp",
        "hand_middle_pip",
        "hand_middle_dip",
        "hand_ring_mcp",
        "hand_ring_pip",
        "hand_ring_dip",
        "hand_pinky_mcp",
        "hand_pinky_pip",
        "hand_pinky_dip",
    }
)

FULL_HAND_EXTREMITY_REGIONS: frozenset[str] = (
    FULL_HAND_FINGER_JOINT_REGIONS | HAND_SKIN_WRINKLE_REGIONS | frozenset({"hand_nail_cuticle"})
)

FOOT_ANKLE_EXTREMITY_REGIONS: frozenset[str] = frozenset(
    {
        "ankle_anterior_crease",
        "ankle_achilles_fold",
        "ankle_malleolus_stretch",
        "foot_dorsum_tendon",
        "foot_toe_mtp",
        "foot_toe_ip",
        "foot_plantar_arch",
        "foot_heel_callus",
    }
)

ELBOW_KNEE_EXTREMITY_REGIONS: frozenset[str] = frozenset(
    {
        "wrist_flexion",
        "elbow_inner_crease",
        "elbow_outer_fold",
        "knee_posterior",
        "knee_patellar",
    }
)

CINEMA_SKELETON_BONE_NAMES: frozenset[str] = frozenset(
    bone_name for bone_name, _, _ in CINEMA_FULL_BODY_SKELETON_SPEC
)

_EXTERNAL_GENERATIVE_KEYWORDS: tuple[str, ...] = (
    "external_generative",
    "nano_banana",
    "gemini_image",
    "midjourney",
    "flux",
    "sdxl",
    "dalle",
)


def domain_displacement_ceiling_mm(domain: ExtremityDomain) -> float:
    """Return the physical displacement safety ceiling (mm) per ``NEG-EX06``."""
    if domain == "hand_full":
        return MAX_HAND_DISPLACEMENT_MM
    if domain == "foot_ankle":
        return MAX_FOOT_ANKLE_DISPLACEMENT_MM
    return MAX_ELBOW_KNEE_DISPLACEMENT_MM


class NailPBRSubPackSpec(BaseModel):
    """Fingernail / toenail PBR sub-pack aligned with ``aether::MaterialCategory::kNailKeratin``."""

    material_category: Literal["kNailKeratin"] = "kNailKeratin"
    nail_albedo_map: str = ""
    nail_free_edge_thickness_map: str = ""
    nail_micro_normal_map: str = ""
    cuticle_ao_cavity_map: str = ""
    ridge_max_mm: float = Field(default=0.18, ge=0.0)
    free_edge_translucency: float = Field(default=0.45, ge=0.0, le=1.0)
    lunula_intensity: float = Field(default=0.25, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_nail_ridge(self) -> NailPBRSubPackSpec:
        if not math.isfinite(self.ridge_max_mm) or self.ridge_max_mm > MAX_NAIL_RIDGE_MM:
            raise ValueError(
                f"NEG-EX06 violation: nail ridge_max_mm={self.ridge_max_mm} exceeds "
                f"physical ceiling {MAX_NAIL_RIDGE_MM} mm."
            )
        return self

    def to_aether_wire_dict(self) -> dict[str, Any]:
        return {
            "materialCategory": self.material_category,
            "nailAlbedoMap": self.nail_albedo_map,
            "nailFreeEdgeThicknessMap": self.nail_free_edge_thickness_map,
            "nailMicroNormalMap": self.nail_micro_normal_map,
            "cuticleAoCavityMap": self.cuticle_ao_cavity_map,
            "ridgeMaxMm": self.ridge_max_mm,
            "freeEdgeTranslucency": self.free_edge_translucency,
            "lunulaIntensity": self.lunula_intensity,
        }

    @classmethod
    def from_aether_wire_dict(cls, data: dict[str, Any]) -> NailPBRSubPackSpec:
        return cls(
            material_category=data.get("materialCategory", "kNailKeratin"),
            nail_albedo_map=str(data.get("nailAlbedoMap", "")),
            nail_free_edge_thickness_map=str(data.get("nailFreeEdgeThicknessMap", "")),
            nail_micro_normal_map=str(data.get("nailMicroNormalMap", "")),
            cuticle_ao_cavity_map=str(data.get("cuticleAoCavityMap", "")),
            ridge_max_mm=float(data.get("ridgeMaxMm", 0.18)),
            free_edge_translucency=float(data.get("freeEdgeTranslucency", 0.45)),
            lunula_intensity=float(data.get("lunulaIntensity", 0.25)),
        )


class ExtremityReferenceProvenance(BaseModel):
    """Commercial provenance & anti-distillation lock enforcing ``NEG-EX07``."""

    source_kind: str = Field(default="internal_capture", min_length=1)
    is_external_generative: bool = False
    training_allowed: bool = False
    provider_name: str = ""
    license_spdx: str = ""

    @model_validator(mode="after")
    def _validate_provenance_lock(self) -> ExtremityReferenceProvenance:
        lower_kind = self.source_kind.lower()
        looks_external = self.is_external_generative or any(
            token in lower_kind for token in _EXTERNAL_GENERATIVE_KEYWORDS
        )
        if looks_external and self.training_allowed:
            raise ValueError(
                "NEG-EX07 violation: external generative reference plate MUST set "
                "training_allowed=False (distillation/re-training prohibited)."
            )
        return self

    def to_aether_wire_dict(self) -> dict[str, Any]:
        return {
            "sourceKind": self.source_kind,
            "isExternalGenerative": self.is_external_generative,
            "trainingAllowed": self.training_allowed,
            "providerName": self.provider_name,
            "licenseSpdx": self.license_spdx,
        }

    @classmethod
    def from_aether_wire_dict(cls, data: dict[str, Any]) -> ExtremityReferenceProvenance:
        return cls(
            source_kind=str(data.get("sourceKind", "internal_capture")),
            is_external_generative=bool(data.get("isExternalGenerative", False)),
            training_allowed=bool(data.get("trainingAllowed", False)),
            provider_name=str(data.get("providerName", "")),
            license_spdx=str(data.get("licenseSpdx", "")),
        )


class ExtremityWrinkleBindingSpec(BaseModel):
    """Single extremity skeletal joint-to-wrinkle-mask binding aligned with RFC 0131."""

    region: ExtremitySkinRegion = "hand_index_pip"
    bone_name: str = Field(..., min_length=1)
    rotation_axis: int = Field(default=0, ge=0, le=2)
    rest_angle_deg: float = 0.0
    full_compress_deg: float = 85.0
    full_stretch_deg: float = -15.0
    mask_channel: int = Field(default=0, ge=0, le=3)
    mask_atlas_index: int = Field(default=0, ge=0, le=MAX_EXTREMITY_MASK_ATLASES - 1)
    compress_gain: float = Field(default=1.0, ge=0.0, le=MAX_SKIN_WRINKLE_GAIN)
    stretch_gain: float = Field(default=1.0, ge=0.0, le=MAX_SKIN_WRINKLE_GAIN)
    driver_mode: WrinkleDriverMode = "hybrid_max"
    compress_strain_scale: float = Field(
        default=DEFAULT_COMPRESS_STRAIN_SCALE,
        gt=0.0,
        le=MAX_HIGH_ELASTIC_COMPRESS_STRAIN_SCALE,
    )

    @model_validator(mode="after")
    def _validate_angles(self) -> ExtremityWrinkleBindingSpec:
        if not (
            math.isfinite(self.rest_angle_deg)
            and math.isfinite(self.full_compress_deg)
            and math.isfinite(self.full_stretch_deg)
            and math.isfinite(self.compress_strain_scale)
        ):
            raise ValueError(
                "Extremity joint wrinkle angles and compress_strain_scale must be finite."
            )
        if abs(self.full_compress_deg - self.rest_angle_deg) < 1.0:
            raise ValueError("full_compress_deg must differ from rest_angle_deg by >= 1 deg.")
        if abs(self.rest_angle_deg - self.full_stretch_deg) < 1.0:
            raise ValueError("full_stretch_deg must differ from rest_angle_deg by >= 1 deg.")
        return self

    def to_aether_wire_dict(self) -> dict[str, Any]:
        return {
            "region": self.region,
            "boneName": self.bone_name,
            "rotationAxis": self.rotation_axis,
            "restAngleDeg": self.rest_angle_deg,
            "fullCompressDeg": self.full_compress_deg,
            "fullStretchDeg": self.full_stretch_deg,
            "maskChannel": self.mask_channel,
            "maskAtlasIndex": self.mask_atlas_index,
            "compressGain": self.compress_gain,
            "stretchGain": self.stretch_gain,
            "driverMode": self.driver_mode,
            "compressStrainScale": self.compress_strain_scale,
        }

    @classmethod
    def from_aether_wire_dict(cls, data: dict[str, Any]) -> ExtremityWrinkleBindingSpec:
        return cls(
            region=data["region"],
            bone_name=str(data["boneName"]),
            rotation_axis=int(data.get("rotationAxis", 0)),
            rest_angle_deg=float(data.get("restAngleDeg", 0.0)),
            full_compress_deg=float(data.get("fullCompressDeg", 85.0)),
            full_stretch_deg=float(data.get("fullStretchDeg", -15.0)),
            mask_channel=int(data.get("maskChannel", 0)),
            mask_atlas_index=int(data.get("maskAtlasIndex", 0)),
            compress_gain=float(data.get("compressGain", 1.0)),
            stretch_gain=float(data.get("stretchGain", 1.0)),
            driver_mode=data.get("driverMode", "hybrid_max"),
            compress_strain_scale=float(
                data.get("compressStrainScale", DEFAULT_COMPRESS_STRAIN_SCALE)
            ),
        )


class ExtremityWrinkleBankSpec(BaseModel):
    """Extremity dual-state skin & nail bank IR v2 (backward-compatible with schema v1)."""

    schema_version: Literal[1, 2] = 2
    anatomical_domain: ExtremityDomain = "hand_full"
    side: Literal["l", "r"] = "l"
    compress_normal_map: str = ""
    stretch_normal_map: str = ""
    compress_cavity_map: str = ""
    micro_pore_normal_map: str = ""
    base_normal_map: str = ""
    displacement_map: str = ""
    delit_albedo_map: str = ""
    roughness_map: str = ""
    fuzz_mask_map: str = ""
    micro_pore_tiling: float = Field(default=24.0, gt=0.0)
    micro_pore_strength: float = Field(default=0.35, ge=0.0, le=1.0)
    displacement_max_mm: float = Field(default=1.6, ge=0.0)
    region_mask_maps: list[str] = Field(default_factory=list)
    bindings: list[ExtremityWrinkleBindingSpec] = Field(default_factory=list)
    nail_subpack: NailPBRSubPackSpec | None = None
    provenance: ExtremityReferenceProvenance = Field(default_factory=ExtremityReferenceProvenance)

    @model_validator(mode="after")
    def _validate_bank(self) -> ExtremityWrinkleBankSpec:
        if len(self.region_mask_maps) > MAX_EXTREMITY_MASK_ATLASES:
            raise ValueError(
                f"At most {MAX_EXTREMITY_MASK_ATLASES} RGBA region_mask_maps are supported."
            )
        if len(self.bindings) > MAX_EXTREMITY_BINDINGS:
            raise ValueError(
                f"At most {MAX_EXTREMITY_BINDINGS} extremity wrinkle bindings are supported."
            )

        used_slots: set[tuple[int, int]] = set()
        atlas_count = len(self.region_mask_maps)
        all_hand = bool(self.bindings)
        all_foot = bool(self.bindings)
        has_thin_fold = False
        for b in self.bindings:
            if atlas_count > 0 and b.mask_atlas_index >= atlas_count:
                raise ValueError(
                    f"Binding '{b.bone_name}' mask_atlas_index={b.mask_atlas_index} "
                    f"exceeds region_mask_maps count ({atlas_count})."
                )
            slot = (b.mask_atlas_index, b.mask_channel)
            if slot in used_slots:
                raise ValueError(
                    f"Duplicate mask slot (atlas={b.mask_atlas_index}, channel={b.mask_channel})."
                )
            used_slots.add(slot)
            if b.region not in FULL_HAND_EXTREMITY_REGIONS:
                all_hand = False
            if b.region not in FOOT_ANKLE_EXTREMITY_REGIONS:
                all_foot = False
            if b.region in SPECIALIZED_THIN_FOLD_REGIONS:
                has_thin_fold = True

        ceiling = domain_displacement_ceiling_mm(self.anatomical_domain)
        if all_hand:
            ceiling = min(ceiling, MAX_HAND_DISPLACEMENT_MM)
        elif all_foot:
            ceiling = min(ceiling, MAX_FOOT_ANKLE_DISPLACEMENT_MM)
        if has_thin_fold:
            ceiling = min(ceiling, MAX_THIN_FOLD_DISPLACEMENT_MM)

        if not math.isfinite(self.displacement_max_mm) or self.displacement_max_mm > ceiling:
            raise ValueError(
                f"NEG-EX06 violation: displacement_max_mm={self.displacement_max_mm} "
                f"exceeds physical ceiling {ceiling} mm for domain='{self.anatomical_domain}'."
            )
        return self

    def to_aether_wire_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schemaVersion": self.schema_version,
            "anatomicalDomain": self.anatomical_domain,
            "side": self.side,
            "compressNormalMap": self.compress_normal_map,
            "stretchNormalMap": self.stretch_normal_map,
            "compressCavityMap": self.compress_cavity_map,
            "microPoreNormalMap": self.micro_pore_normal_map,
            "baseNormalMap": self.base_normal_map,
            "displacementMap": self.displacement_map,
            "delitAlbedoMap": self.delit_albedo_map,
            "roughnessMap": self.roughness_map,
            "fuzzMaskMap": self.fuzz_mask_map,
            "microPoreTiling": self.micro_pore_tiling,
            "microPoreStrength": self.micro_pore_strength,
            "displacementMaxMm": self.displacement_max_mm,
            "regionMaskMaps": list(self.region_mask_maps),
            "bindings": [b.to_aether_wire_dict() for b in self.bindings],
            "provenance": self.provenance.to_aether_wire_dict(),
        }
        if self.nail_subpack is not None:
            payload["nailSubPack"] = self.nail_subpack.to_aether_wire_dict()
        return payload

    @classmethod
    def from_aether_wire_dict(cls, data: dict[str, Any]) -> ExtremityWrinkleBankSpec:
        raw_version = int(data.get("schemaVersion", EXTREMITY_SKIN_BANK_IR_VERSION))
        version: Literal[1, 2] = 1 if raw_version == 1 else 2
        nail_raw = data.get("nailSubPack")
        prov_raw = data.get("provenance")
        return cls(
            schema_version=version,
            anatomical_domain=data.get("anatomicalDomain", "hand_full"),
            side=data.get("side", "l"),
            compress_normal_map=str(data.get("compressNormalMap", "")),
            stretch_normal_map=str(data.get("stretchNormalMap", "")),
            compress_cavity_map=str(data.get("compressCavityMap", "")),
            micro_pore_normal_map=str(data.get("microPoreNormalMap", "")),
            base_normal_map=str(data.get("baseNormalMap", "")),
            displacement_map=str(data.get("displacementMap", "")),
            delit_albedo_map=str(data.get("delitAlbedoMap", "")),
            roughness_map=str(data.get("roughnessMap", "")),
            fuzz_mask_map=str(data.get("fuzzMaskMap", "")),
            micro_pore_tiling=float(data.get("microPoreTiling", 24.0)),
            micro_pore_strength=float(data.get("microPoreStrength", 0.35)),
            displacement_max_mm=float(data.get("displacementMaxMm", 1.6)),
            region_mask_maps=[str(x) for x in data.get("regionMaskMaps", [])],
            bindings=[
                ExtremityWrinkleBindingSpec.from_aether_wire_dict(item)
                for item in data.get("bindings", [])
            ],
            nail_subpack=(
                NailPBRSubPackSpec.from_aether_wire_dict(nail_raw)
                if isinstance(nail_raw, dict)
                else None
            ),
            provenance=(
                ExtremityReferenceProvenance.from_aether_wire_dict(prov_raw)
                if isinstance(prov_raw, dict)
                else ExtremityReferenceProvenance()
            ),
        )


def validate_bones_in_cinema_skeleton(
    bindings: Sequence[ExtremityWrinkleBindingSpec],
) -> None:
    """Assert every binding's ``bone_name`` exists in ``CINEMA_FULL_BODY_SKELETON_SPEC``."""
    unknown = [b.bone_name for b in bindings if b.bone_name not in CINEMA_SKELETON_BONE_NAMES]
    if unknown:
        raise ContractValidationError(
            f"Extremity wrinkle binding(s) reference unknown bone(s) outside 103-bone "
            f"CINEMA_FULL_BODY_SKELETON_SPEC: {unknown}.",
            agent_fix_hint=(
                "Use exact snake_case bone names from synapse.mocap.rig_spec."
                "CINEMA_FULL_BODY_SKELETON_SPEC (e.g. thumb_01_l, toe_hallux_01_l)."
            ),
        )


def default_full_hand_wrinkle_bindings(
    side: Literal["l", "r"] = "l",
) -> list[ExtremityWrinkleBindingSpec]:
    """Return canonical 5-finger + palm/thenar/hypothenar/cuticle hand bindings (19 slots, 5 atlases)."""
    specs: list[tuple[ExtremitySkinRegion, str, float, float, float, float, WrinkleDriverMode]] = [
        ("hand_thumb_cmc", f"thumb_01_{side}", 55.0, -25.0, 1.15, 0.95, "hybrid_max"),
        ("hand_thumb_mcp", f"thumb_02_{side}", 65.0, -15.0, 1.20, 0.95, "hybrid_max"),
        ("hand_thumb_ip", f"thumb_03_{side}", 80.0, -15.0, 1.15, 0.90, "hybrid_max"),
        ("hand_index_mcp", f"index_01_{side}", 85.0, -20.0, 1.10, 0.95, "hybrid_max"),
        ("hand_index_pip", f"index_02_{side}", 95.0, -10.0, 1.25, 1.00, "hybrid_max"),
        ("hand_index_dip", f"index_03_{side}", 75.0, -10.0, 1.10, 0.90, "hybrid_max"),
        ("hand_middle_mcp", f"middle_01_{side}", 85.0, -20.0, 1.10, 0.95, "hybrid_max"),
        ("hand_middle_pip", f"middle_02_{side}", 95.0, -10.0, 1.25, 1.00, "hybrid_max"),
        ("hand_middle_dip", f"middle_03_{side}", 75.0, -10.0, 1.10, 0.90, "hybrid_max"),
        ("hand_ring_mcp", f"ring_01_{side}", 85.0, -20.0, 1.10, 0.95, "hybrid_max"),
        ("hand_ring_pip", f"ring_02_{side}", 95.0, -10.0, 1.20, 0.95, "hybrid_max"),
        ("hand_ring_dip", f"ring_03_{side}", 75.0, -10.0, 1.10, 0.90, "hybrid_max"),
        ("hand_pinky_mcp", f"pinky_01_{side}", 85.0, -20.0, 1.05, 0.95, "hybrid_max"),
        ("hand_pinky_pip", f"pinky_02_{side}", 95.0, -10.0, 1.20, 0.95, "hybrid_max"),
        ("hand_pinky_dip", f"pinky_03_{side}", 75.0, -10.0, 1.05, 0.90, "hybrid_max"),
        ("hand_palmar_flexion", f"hand_{side}", 70.0, -25.0, 1.30, 0.85, "edge_strain"),
        ("hand_thenar", f"thumb_01_{side}", 50.0, -20.0, 1.15, 0.90, "edge_strain"),
        ("hand_hypothenar", f"hand_{side}", 55.0, -15.0, 1.10, 0.90, "edge_strain"),
        ("hand_nail_cuticle", f"middle_03_{side}", 65.0, -10.0, 0.85, 0.85, "edge_strain"),
    ]
    bindings = [
        ExtremityWrinkleBindingSpec(
            region=region,
            bone_name=bone_name,
            rotation_axis=0,
            rest_angle_deg=0.0,
            full_compress_deg=comp_deg,
            full_stretch_deg=str_deg,
            mask_channel=idx % 4,
            mask_atlas_index=idx // 4,
            compress_gain=comp_gain,
            stretch_gain=str_gain,
            driver_mode=driver,
        )
        for idx, (region, bone_name, comp_deg, str_deg, comp_gain, str_gain, driver) in enumerate(
            specs
        )
    ]
    validate_bones_in_cinema_skeleton(bindings)
    return bindings


def default_foot_ankle_wrinkle_bindings(
    side: Literal["l", "r"] = "l",
) -> list[ExtremityWrinkleBindingSpec]:
    """Return canonical foot/ankle + 5-toe MTP/IP bindings (16 slots, 4 atlases)."""
    specs: list[tuple[ExtremitySkinRegion, str, float, float, float, float, WrinkleDriverMode]] = [
        ("ankle_anterior_crease", f"ankle_{side}", 25.0, -45.0, 1.25, 0.95, "hybrid_max"),
        ("ankle_achilles_fold", f"ankle_{side}", 45.0, -25.0, 1.20, 1.00, "hybrid_max"),
        ("ankle_malleolus_stretch", f"foot_{side}", 35.0, -30.0, 0.95, 1.15, "edge_strain"),
        ("foot_dorsum_tendon", f"foot_{side}", 30.0, -35.0, 1.00, 1.15, "edge_strain"),
        ("foot_plantar_arch", f"ball_{side}", 40.0, -25.0, 1.15, 0.95, "edge_strain"),
        ("foot_heel_callus", f"heel_{side}", 35.0, -20.0, 1.05, 0.90, "edge_strain"),
        ("foot_toe_mtp", f"toe_hallux_01_{side}", 55.0, -30.0, 1.20, 1.00, "hybrid_max"),
        ("foot_toe_mtp", f"toe_index_01_{side}", 55.0, -30.0, 1.15, 0.95, "hybrid_max"),
        ("foot_toe_mtp", f"toe_middle_01_{side}", 55.0, -30.0, 1.15, 0.95, "hybrid_max"),
        ("foot_toe_mtp", f"toe_ring_01_{side}", 50.0, -25.0, 1.10, 0.95, "hybrid_max"),
        ("foot_toe_mtp", f"toe_pinky_01_{side}", 45.0, -25.0, 1.05, 0.90, "hybrid_max"),
        ("foot_toe_ip", f"toe_hallux_02_{side}", 60.0, -15.0, 1.15, 0.90, "hybrid_max"),
        ("foot_toe_ip", f"toe_index_02_{side}", 60.0, -15.0, 1.10, 0.90, "hybrid_max"),
        ("foot_toe_ip", f"toe_middle_02_{side}", 60.0, -15.0, 1.10, 0.90, "hybrid_max"),
        ("foot_toe_ip", f"toe_ring_02_{side}", 55.0, -15.0, 1.05, 0.90, "hybrid_max"),
        ("foot_toe_ip", f"toe_pinky_02_{side}", 50.0, -15.0, 1.00, 0.90, "hybrid_max"),
    ]
    bindings = [
        ExtremityWrinkleBindingSpec(
            region=region,
            bone_name=bone_name,
            rotation_axis=0,
            rest_angle_deg=0.0,
            full_compress_deg=comp_deg,
            full_stretch_deg=str_deg,
            mask_channel=idx % 4,
            mask_atlas_index=idx // 4,
            compress_gain=comp_gain,
            stretch_gain=str_gain,
            driver_mode=driver,
        )
        for idx, (region, bone_name, comp_deg, str_deg, comp_gain, str_gain, driver) in enumerate(
            specs
        )
    ]
    validate_bones_in_cinema_skeleton(bindings)
    return bindings
