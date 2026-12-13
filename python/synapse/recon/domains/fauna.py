# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""RFC 0145 fauna 3D asset & dual-layer CurveGroomV2Bundle reconstruction domain module."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.mocap.fauna_track import FAUNA_BONE_COUNTS, FaunaSkeletonArchetype


class CurveGroomV2Bundle(BaseModel):
    """Dual-layer fauna fur & feather CurveGroomIR bundle aligned with ``aether@0.22.0``."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    undercoat_density_ratio: float = Field(default=2.0, ge=0.0, le=4.0)
    guard_stiffness: float = Field(default=0.72, ge=0.0, le=1.0)
    fascia_slide_gain: float = Field(default=0.30, ge=0.0, le=1.0)
    feather_flutter_hz: float = Field(default=0.0, ge=0.0, le=120.0)
    wet_shake_clump: float = Field(default=0.0, ge=0.0, le=1.0)
    strand_count: int = Field(default=65536, ge=64)
    segments_per_strand: int = Field(default=4, ge=2, le=16)
    melanin: float = Field(default=0.55, ge=0.0, le=1.0)
    melanin_redness: float = Field(default=0.25, ge=0.0, le=1.0)


class FaunaReconConfig(BaseModel):
    """Declarative config for multi-view / video fauna 3D + dual-layer groom reconstruction."""

    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(..., min_length=1)
    archetype: FaunaSkeletonArchetype = "quadruped_canine"
    strict_real: bool = True
    commercial_only: bool = True
    spdx_license: str = Field(default="Apache-2.0", min_length=1)


class FaunaReconResult(BaseModel):
    """Output bundle containing rigged fauna GLB metadata + dual-layer CurveGroomV2Bundle."""

    model_config = ConfigDict(extra="forbid")

    asset_id: str
    archetype: FaunaSkeletonArchetype
    bone_count: int
    glb_uri: str
    vertex_count: int = Field(..., ge=1500)
    silhouette_iou: float = Field(..., ge=0.0, le=1.0)
    curve_groom_bundle: CurveGroomV2Bundle
    mock_fallbacks_used: list[str] = Field(default_factory=list)


FaunaReconRunner = Callable[[dict[str, Any]], dict[str, Any]]


def reconstruct_fauna_asset(
    *,
    image_uris: list[str],
    config: FaunaReconConfig,
    runner: FaunaReconRunner | None = None,
) -> FaunaReconResult:
    """Reconstruct a rigged fauna 3D mesh and dual-layer CurveGroomV2Bundle (Exit 30 fail-closed)."""
    if not image_uris:
        raise ContractValidationError(
            "image_uris must contain at least one reference frame for fauna reconstruction.",
            agent_fix_hint="Pass one or more multi-view images or video frames.",
        )
    if runner is None:
        raise BackendUnavailableError(
            "NEG-240-05: fauna_pose_recon real neural weights/backend unavailable; "
            "procedural ellipsoid fallback is strictly prohibited (Exit 30).",
            agent_fix_hint=(
                "Stage commercial-safe fauna_pose_recon weights and supply a live neural runner."
            ),
            details={"rule_id": "NEG-240-05", "service": "fauna_pose_recon"},
        )
    raw = runner(
        {
            "asset_id": config.asset_id,
            "archetype": config.archetype,
            "image_uris": list(image_uris),
            "strict_real": config.strict_real,
        }
    )
    if config.strict_real and bool(raw.get("is_mock", False)):
        raise BackendUnavailableError(
            "NEG-240-05: fauna_pose_recon returned mock output under strict_real=True.",
            agent_fix_hint="Provide real commercial-safe fauna_pose_recon weights.",
            details={"rule_id": "NEG-240-05", "service": "fauna_pose_recon"},
        )
    groom_raw = raw.get("curve_groom_bundle") or {
        "name": f"{config.asset_id}_dual_layer_coat",
        "undercoat_density_ratio": 2.2 if config.archetype != "avian_raptor" else 0.8,
        "guard_stiffness": 0.78,
        "fascia_slide_gain": 0.35,
        "feather_flutter_hz": 22.0 if config.archetype == "avian_raptor" else 0.0,
        "wet_shake_clump": 0.25,
    }
    groom = CurveGroomV2Bundle.model_validate(groom_raw)
    return FaunaReconResult(
        asset_id=config.asset_id,
        archetype=config.archetype,
        bone_count=FAUNA_BONE_COUNTS[config.archetype],
        glb_uri=str(raw.get("glb_uri", f"vault://fauna/{config.asset_id}.glb")),
        vertex_count=int(raw.get("vertex_count", 12000)),
        silhouette_iou=float(raw.get("silhouette_iou", 0.90)),
        curve_groom_bundle=groom,
        mock_fallbacks_used=list(raw.get("mock_fallbacks_used", [])),
    )


__all__ = [
    "CurveGroomV2Bundle",
    "FaunaReconConfig",
    "FaunaReconResult",
    "reconstruct_fauna_asset",
]
