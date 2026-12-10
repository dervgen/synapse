# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Core data contracts, exit codes, and error types for RFC 0124 OmniMorph-Forge.

Aligns with:
- ``DESIGN-0124-01 §1, §3, §4`` (MorphTargetSpec, NormalizedTargetPack, OmniDiffReport)
- ``DESIGN-0124-03 §3`` (deterministic exit codes 0/10/20/30/40/50)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from synapse.errors import ExitCode, SynapseError

__all__ = [
    "EXIT_BACKEND_UNAVAILABLE",
    "EXIT_BUDGET_CIRCUIT_BREAKER",
    "EXIT_CONFLICT_OR_GATE_ABORT",
    "EXIT_CONTRACT_OR_SPDX_VIOLATION",
    "EXIT_INTERNAL_ERROR",
    "EXIT_OK",
    "AssetCategory",
    "DonorAssetMetadata",
    "DualLevelFreezeSpec",
    "EvalLicenseLane",
    "ImageInspectionSignal",
    "ImageReference",
    "IntentLayer",
    "MeshInspectionSignal",
    "ModelReference",
    "MorphTargetSpec",
    "NormalizedTargetPack",
    "OmniDiffReport",
    "OmniMorphExitError",
    "RegionConfidence",
    "SourceProvenance",
    "SpatialDiffHotspot",
    "TextDeltaConstraint",
    "TopologySwitchHint",
    "UsableSignal",
    "ViewHint",
]

# Deterministic exit codes aligned with RFC 0116 & RFC 0124 (DESIGN-0124-03 §3).
# Note: in CLI quality-gate evaluations (--slice0 / --benchmark), gate failures return
# ExitCode.CIRCUIT_BREAKER (40); EXIT_CONFLICT_OR_GATE_ABORT (20) denotes missing spec/asset
# or irreconcilable AbortConflict (ExitCode.RESOURCE_MISSING); EXIT_INTERNAL_ERROR (50) maps
# to ExitCode.NOT_IMPLEMENTED in Synapse CLI exit-code parity.
EXIT_OK: int = int(ExitCode.OK)
EXIT_CONTRACT_OR_SPDX_VIOLATION: int = int(ExitCode.CONTRACT_ERROR)
EXIT_CONFLICT_OR_GATE_ABORT: int = int(ExitCode.RESOURCE_MISSING)
EXIT_BACKEND_UNAVAILABLE: int = int(ExitCode.BACKEND_UNAVAILABLE)
EXIT_BUDGET_CIRCUIT_BREAKER: int = int(ExitCode.CIRCUIT_BREAKER)
EXIT_INTERNAL_ERROR: int = int(ExitCode.NOT_IMPLEMENTED)

AssetCategory = Literal[
    "axisymmetric_prop",
    "rigid_prop",
    "character_face",
    "character_hand",
    "character_foot",
    "character_hair",
    "character_fullbody",
]
SourceProvenance = Literal[
    "studio_scan",
    "real_photo",
    "curated_asset",
    "ai_generated",
    "unknown",
]
EvalLicenseLane = Literal["commercial", "research_eval"]
ViewHint = Literal["front", "three_quarter", "side_70", "profile_90", "top", "back", "auto"]
IntentLayer = Literal["auto", "rest_shape", "pose_expr", "appearance", "mixed"]
UsableSignal = Literal["full_surface", "coarse_envelope_only", "contour_only", "ignore"]
TopologySwitchHint = Literal[
    "homeomorphic_morph",
    "revolve_reprofile",
    "faceted_remodel",
    "groom_rebuild",
]


def _to_synapse_exit_code(code: int) -> ExitCode:
    """Map numeric RFC 0124 exit code onto :class:`synapse.errors.ExitCode`."""
    mapping: dict[int, ExitCode] = {
        EXIT_OK: ExitCode.OK,
        EXIT_CONTRACT_OR_SPDX_VIOLATION: ExitCode.CONTRACT_ERROR,
        EXIT_CONFLICT_OR_GATE_ABORT: ExitCode.RESOURCE_MISSING,
        EXIT_BACKEND_UNAVAILABLE: ExitCode.BACKEND_UNAVAILABLE,
        EXIT_BUDGET_CIRCUIT_BREAKER: ExitCode.CIRCUIT_BREAKER,
        EXIT_INTERNAL_ERROR: ExitCode.NOT_IMPLEMENTED,
    }
    return mapping.get(code, ExitCode.CONTRACT_ERROR)


class OmniMorphExitError(SynapseError):
    """Structured RFC 0124 error carrying deterministic exit code and diagnostics.

    Inherits from :class:`synapse.errors.SynapseError` (which is an ``Exception``)
    so callers can inspect ``err.exit_code`` (exact ``int`` in ``{10, 20, 30, 40, 50}``)
    and ``err.diagnostics`` (structured JSON-serializable metadata).
    """

    def __init__(
        self,
        message: str,
        *,
        exit_code: int = EXIT_CONTRACT_OR_SPDX_VIOLATION,
        diagnostics: dict[str, Any] | None = None,
        agent_fix_hint: str = "",
    ) -> None:
        diag = dict(diagnostics) if diagnostics is not None else {}
        super().__init__(
            message,
            exit_code=_to_synapse_exit_code(exit_code),
            agent_fix_hint=agent_fix_hint,
            details=diag,
        )
        self.exit_code_int: int = int(exit_code)
        self.diagnostics: dict[str, Any] = diag

    def to_dict(self) -> dict[str, Any]:
        """Serialize error with exact RFC 0124 exit code and structured diagnostics."""
        payload = self.to_json_dict()
        payload["exit_code"] = self.exit_code_int
        payload["diagnostics"] = dict(self.diagnostics)
        return payload


@dataclass(frozen=True)
class ModelReference:
    """3D model reference input (curated asset, studio scan, or AI-generated coarse mesh)."""

    mesh_uri: str
    provenance: SourceProvenance = "unknown"
    trust_prior: float = 0.85  # ai_generated defaults to 0.45 during sanitization


@dataclass(frozen=True)
class ImageReference:
    """2D image reference input (single photo, multi-view portrait, or AI-generated image)."""

    image_uri: str
    view_hint: ViewHint = "auto"
    provenance: SourceProvenance = "unknown"
    foreground_mask_uri: str | None = None
    trust_prior: float = 0.80  # ai_generated defaults to 0.50 during sanitization


@dataclass(frozen=True)
class TextDeltaConstraint:
    """Natural language delta prompt plus structured target/frozen region & intent layer."""

    raw_prompt: str
    target_regions: tuple[str, ...] = ()
    frozen_regions: tuple[str, ...] = ()
    intent_layer: IntentLayer = "auto"


@dataclass(frozen=True)
class MorphTargetSpec:
    """Multi-modal morph target specification (DESIGN-0124-01 §1)."""

    task_id: str
    category: AssetCategory
    base_asset_uri: str | None = None
    model_refs: tuple[ModelReference, ...] = ()
    image_refs: tuple[ImageReference, ...] = ()
    text_constraint: TextDeltaConstraint | None = None
    commercial_only: bool = True


@dataclass(frozen=True)
class RegionConfidence:
    """Per-region sanitized signal confidence & defect diagnostics (ConfidenceMap entry)."""

    region_id: str
    confidence: float
    defect_flags: tuple[str, ...] = ()
    usable_signal: UsableSignal = "full_surface"


@dataclass(frozen=True)
class NormalizedTargetPack:
    """Sanitized Phase 0 output consumed by Phase 1-4 routing & diff engines."""

    task_id: str
    category: AssetCategory
    license_lane: EvalLicenseLane
    resolved_base_uri: str
    canonical_camera_poses: tuple[dict[str, object], ...]
    sanitized_masks_uri: tuple[str, ...]
    extracted_3d_envelope_uri: str | None
    region_confidences: tuple[RegionConfidence, ...]
    frozen_scope_paths: tuple[str, ...]
    frozen_region_ids: tuple[str, ...]
    conflict_warnings: tuple[str, ...]
    abort_recommended: bool = False
    abort_reason: str = ""


@dataclass(frozen=True)
class SpatialDiffHotspot:
    """Actionable spatial difference hotspot explaining 'where does it look different?'."""

    region_id: str
    severity: float
    metric_name: str
    value: float
    bbox_xywh: tuple[float, float, float, float] | None = None
    remediation_hint: str = ""


@dataclass(frozen=True)
class OmniDiffReport:
    """Unified Phase 2 differential report across glassware/rigid props & character anatomy."""

    # 1. v1.1 silhouette & axisymmetric profile fields
    silhouette_iou: float
    contour_chamfer_norm: float
    radial_profile_deltas: tuple[dict[str, float], ...]
    landmark_deltas: dict[str, float]
    topology_switch_hint: TopologySwitchHint
    # 2. v1.2/v1.3 state-disentangled diff, dual-lane 3-view ID & spatial hotspots
    license_lane: EvalLicenseLane
    rest_shape_delta_norm: float
    pose_expr_delta_norm: float
    frozen_vertex_max_disp_mm: float
    uv_albedo_frozen_delta_e00: float
    per_region_scores: dict[str, float]
    hotspots: tuple[SpatialDiffHotspot, ...]
    view_pair_cos: dict[str, float] | None = None
    profile_90_silhouette_iou: float | None = None
    joint_ba_visible_reproj_px: float | None = None


@dataclass(frozen=True)
class MeshInspectionSignal:
    """Pre-check geometry inspection signal for a 3D ModelReference."""

    mesh_uri: str
    region_id: str = "global"
    connected_component_count: int = 1
    has_floating_components: bool = False
    is_manifold: bool = True
    has_inner_wall: bool = True
    min_dual_wall_clearance_mm: float = 2.0
    fused_digits_detected: bool = False
    digit_count: int | None = None


@dataclass(frozen=True)
class ImageInspectionSignal:
    """Pre-check visual/anatomical inspection signal for an ImageReference."""

    image_uri: str
    region_id: str = "global"
    detected_finger_count: int | None = None
    palm_chirality_sign: float | None = None
    expected_chirality_sign: float | None = None
    multiview_ba_reproj_px: float | None = None
    is_primary_view: bool = False
    camera_pose: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class DonorAssetMetadata:
    """SPDX and provenance metadata for a base or donor template asset."""

    donor_id: str
    uri: str
    license_id: str = "CC0-1.0"
    cosine_similarity: float = 1.0
    research_only: bool = False


@dataclass(frozen=True)
class DualLevelFreezeSpec:
    """Compiled DualLevelFreezeContract (tecton path locks + vertex mask locks)."""

    frozen_scope_paths: tuple[str, ...]
    frozen_region_ids: tuple[str, ...]
    transition_buffer_warnings: tuple[str, ...] = ()
    max_frozen_vertex_disp_mm: float = 0.05
