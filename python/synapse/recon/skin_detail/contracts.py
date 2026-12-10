# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Layer 2.5 Python Pydantic contracts mirroring Layer 0 ``aether`` ``SkinWrinkleBankIR``."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

SKIN_WRINKLE_BANK_IR_VERSION: int = 1
MAX_SKIN_WRINKLE_MASK_ATLASES: int = 4
MAX_SKIN_WRINKLE_BINDINGS: int = 16
MAX_HAND_SKIN_DISPLACEMENT_MM: float = 2.0
MAX_BODY_SKIN_DISPLACEMENT_MM: float = 3.5
MAX_SKIN_WRINKLE_GAIN: float = 2.0

SkinWrinkleRegion = Literal[
    "face_brow",
    "face_crows_feet",
    "face_nasolabial",
    "face_forehead",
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
]

HAND_SKIN_WRINKLE_REGIONS: frozenset[str] = frozenset(
    {
        "hand_dorsal_mcp",
        "hand_dorsal_pip",
        "hand_dorsal_dip",
        "hand_palmar_flexion",
        "hand_thenar",
        "hand_hypothenar",
    }
)

WrinkleDriverMode = Literal["joint_angle", "edge_strain", "hybrid_max"]


class JointWrinkleBindingSpec(BaseModel):
    """Single skeletal joint-to-wrinkle-mask binding aligned with ``aether::asset_ir``."""

    region: SkinWrinkleRegion = "hand_dorsal_pip"
    bone_name: str = Field(..., min_length=1)
    rotation_axis: int = Field(default=0, ge=0, le=2)
    rest_angle_deg: float = 0.0
    full_compress_deg: float = 85.0
    full_stretch_deg: float = -15.0
    mask_channel: int = Field(default=0, ge=0, le=3)
    mask_atlas_index: int = Field(default=0, ge=0, le=MAX_SKIN_WRINKLE_MASK_ATLASES - 1)
    compress_gain: float = Field(default=1.0, ge=0.0, le=MAX_SKIN_WRINKLE_GAIN)
    stretch_gain: float = Field(default=1.0, ge=0.0, le=MAX_SKIN_WRINKLE_GAIN)
    driver_mode: WrinkleDriverMode = "hybrid_max"

    @model_validator(mode="after")
    def _validate_angles(self) -> JointWrinkleBindingSpec:
        if not (
            math.isfinite(self.rest_angle_deg)
            and math.isfinite(self.full_compress_deg)
            and math.isfinite(self.full_stretch_deg)
        ):
            raise ValueError("Joint wrinkle angles must be finite.")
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
        }

    @classmethod
    def from_aether_wire_dict(cls, data: dict[str, Any]) -> JointWrinkleBindingSpec:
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
        )


class SkinWrinkleBankSpec(BaseModel):
    """Complete dual-state (compress + stretch) skin wrinkle bank SSOT mirror."""

    schema_version: int = Field(default=SKIN_WRINKLE_BANK_IR_VERSION, ge=1, le=1)
    compress_normal_map: str = ""
    stretch_normal_map: str = ""
    compress_cavity_map: str = ""
    micro_pore_normal_map: str = ""
    base_normal_map: str = ""
    displacement_map: str = ""
    delit_albedo_map: str = ""
    micro_pore_tiling: float = Field(default=24.0, gt=0.0)
    micro_pore_strength: float = Field(default=0.35, ge=0.0, le=1.0)
    displacement_max_mm: float = Field(default=1.6, ge=0.0)
    region_mask_maps: list[str] = Field(default_factory=list)
    bindings: list[JointWrinkleBindingSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_bank(self) -> SkinWrinkleBankSpec:
        if len(self.region_mask_maps) > MAX_SKIN_WRINKLE_MASK_ATLASES:
            raise ValueError(
                f"At most {MAX_SKIN_WRINKLE_MASK_ATLASES} RGBA region_mask_maps are supported."
            )
        if len(self.bindings) > MAX_SKIN_WRINKLE_BINDINGS:
            raise ValueError(
                f"At most {MAX_SKIN_WRINKLE_BINDINGS} joint wrinkle bindings are supported."
            )
        has_hand = False
        has_non_hand = False
        used_slots: set[tuple[int, int]] = set()
        atlas_count = len(self.region_mask_maps)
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
            if b.region in HAND_SKIN_WRINKLE_REGIONS:
                has_hand = True
            else:
                has_non_hand = True

        ceiling = (
            MAX_HAND_SKIN_DISPLACEMENT_MM
            if (has_hand and not has_non_hand)
            else MAX_BODY_SKIN_DISPLACEMENT_MM
        )
        if not math.isfinite(self.displacement_max_mm) or self.displacement_max_mm > ceiling:
            raise ValueError(
                f"NEG-SW07 violation: displacement_max_mm={self.displacement_max_mm} "
                f"exceeds physical ceiling {ceiling} mm."
            )
        return self

    def to_aether_wire_dict(self) -> dict[str, Any]:
        return {
            "schemaVersion": self.schema_version,
            "compressNormalMap": self.compress_normal_map,
            "stretchNormalMap": self.stretch_normal_map,
            "compressCavityMap": self.compress_cavity_map,
            "microPoreNormalMap": self.micro_pore_normal_map,
            "microPoreTiling": self.micro_pore_tiling,
            "microPoreStrength": self.micro_pore_strength,
            "displacementMaxMm": self.displacement_max_mm,
            "regionMaskMaps": list(self.region_mask_maps),
            "bindings": [b.to_aether_wire_dict() for b in self.bindings],
        }

    @classmethod
    def from_aether_wire_dict(cls, data: dict[str, Any]) -> SkinWrinkleBankSpec:
        return cls(
            schema_version=int(data.get("schemaVersion", SKIN_WRINKLE_BANK_IR_VERSION)),
            compress_normal_map=str(data.get("compressNormalMap", "")),
            stretch_normal_map=str(data.get("stretchNormalMap", "")),
            compress_cavity_map=str(data.get("compressCavityMap", "")),
            micro_pore_normal_map=str(data.get("microPoreNormalMap", "")),
            micro_pore_tiling=float(data.get("microPoreTiling", 24.0)),
            micro_pore_strength=float(data.get("microPoreStrength", 0.35)),
            displacement_max_mm=float(data.get("displacementMaxMm", 1.6)),
            region_mask_maps=[str(x) for x in data.get("regionMaskMaps", [])],
            bindings=[
                JointWrinkleBindingSpec.from_aether_wire_dict(item)
                for item in data.get("bindings", [])
            ],
        )


def default_hand_wrinkle_bindings(side: Literal["l", "r"] = "l") -> list[JointWrinkleBindingSpec]:
    """Return canonical 4-channel hand joint bindings (MCP/PIP/DIP/Palmar)."""
    return [
        JointWrinkleBindingSpec(
            region="hand_dorsal_mcp",
            bone_name=f"index_01_{side}",
            rotation_axis=0,
            rest_angle_deg=0.0,
            full_compress_deg=85.0,
            full_stretch_deg=-20.0,
            mask_channel=0,
            mask_atlas_index=0,
            compress_gain=1.1,
            stretch_gain=0.95,
            driver_mode="hybrid_max",
        ),
        JointWrinkleBindingSpec(
            region="hand_dorsal_pip",
            bone_name=f"index_02_{side}",
            rotation_axis=0,
            rest_angle_deg=0.0,
            full_compress_deg=95.0,
            full_stretch_deg=-10.0,
            mask_channel=1,
            mask_atlas_index=0,
            compress_gain=1.25,
            stretch_gain=1.0,
            driver_mode="hybrid_max",
        ),
        JointWrinkleBindingSpec(
            region="hand_dorsal_dip",
            bone_name=f"index_03_{side}",
            rotation_axis=0,
            rest_angle_deg=0.0,
            full_compress_deg=75.0,
            full_stretch_deg=-10.0,
            mask_channel=2,
            mask_atlas_index=0,
            compress_gain=1.1,
            stretch_gain=0.9,
            driver_mode="hybrid_max",
        ),
        JointWrinkleBindingSpec(
            region="hand_palmar_flexion",
            bone_name=f"hand_{side}",
            rotation_axis=0,
            rest_angle_deg=0.0,
            full_compress_deg=70.0,
            full_stretch_deg=-25.0,
            mask_channel=3,
            mask_atlas_index=0,
            compress_gain=1.3,
            stretch_gain=0.85,
            driver_mode="edge_strain",
        ),
    ]


def default_body_wrinkle_bindings(side: Literal["l", "r"] = "l") -> list[JointWrinkleBindingSpec]:
    """Return canonical 4-channel limb/body joint bindings (elbow/knee/wrist/neck)."""
    return [
        JointWrinkleBindingSpec(
            region="elbow_inner_crease",
            bone_name=f"lowerarm_{side}",
            rotation_axis=0,
            rest_angle_deg=0.0,
            full_compress_deg=120.0,
            full_stretch_deg=-10.0,
            mask_channel=0,
            mask_atlas_index=0,
            compress_gain=1.15,
            stretch_gain=0.9,
            driver_mode="hybrid_max",
        ),
        JointWrinkleBindingSpec(
            region="knee_posterior",
            bone_name=f"calf_{side}",
            rotation_axis=0,
            rest_angle_deg=0.0,
            full_compress_deg=125.0,
            full_stretch_deg=-5.0,
            mask_channel=1,
            mask_atlas_index=0,
            compress_gain=1.2,
            stretch_gain=0.9,
            driver_mode="hybrid_max",
        ),
        JointWrinkleBindingSpec(
            region="wrist_flexion",
            bone_name=f"hand_{side}",
            rotation_axis=0,
            rest_angle_deg=0.0,
            full_compress_deg=75.0,
            full_stretch_deg=-45.0,
            mask_channel=2,
            mask_atlas_index=0,
            compress_gain=1.1,
            stretch_gain=0.95,
            driver_mode="hybrid_max",
        ),
        JointWrinkleBindingSpec(
            region="neck_platysma",
            bone_name="neck_01",
            rotation_axis=0,
            rest_angle_deg=0.0,
            full_compress_deg=40.0,
            full_stretch_deg=-35.0,
            mask_channel=3,
            mask_atlas_index=0,
            compress_gain=1.0,
            stretch_gain=1.0,
            driver_mode="edge_strain",
        ),
    ]
