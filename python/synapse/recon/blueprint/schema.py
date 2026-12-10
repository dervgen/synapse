# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Declarative schemas for SYN-RFC-0077 2D wireframe blueprint & multi-part assembly packs.

Tier-2 ``synapse.recon.blueprint`` schema definitions mirrored with
``@aether//asset_ir`` and ``@dervgen/forgekit-asset-ir`` conventions:
- Socket naming matches ``forgekit-mesh-core`` ``normalizeSocketName`` (``socket_<stem>``).
- Enforces ``NEG-BP03`` anti-distillation provenance (``training_allowed=False`` for web/NB3).
- Enforces ``NEG-BP06`` non-watertight hair isolation (hair parts cannot use boolean skin merge).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.models.decontam import WEB_ANTI_DISTILLATION_PROVENANCE

BlueprintAxis = Literal["X", "Y", "Z"]
BlueprintDomainCategory = Literal[
    "generic_rigid",
    "body_skin",
    "limb_organic",
    "hand_detail",
    "head_detail",
    "hair_groom",
    "hair_clumps",
    "apparel",
    "footwear",
    "jewelry",
    "rigid_prop",
]
BlueprintTopologyPolicy = Literal["strict", "open_surface_allowed", "curve_bundle"]
BlueprintGrowthEngine = Literal[
    "slice_sdf_512",
    "slice_triplanar_512",
    "quad_loft",
    "hair_groom_pack",
    "mirror_clone",
]
OrthoViewId = Literal[
    "front",
    "back",
    "left",
    "right",
    "side",
    "top",
    "bottom",
    "dorsal",
    "palmar",
    "iso_45",
]
SliceOrderMode = Literal["bottom_to_top_ltr", "top_to_bottom_ltr"]
SocketKind = Literal["open_boundary_ring", "surface_patch", "rigid_mount"]
AssemblyConnectorMode = Literal[
    "seam_loop_bridge",
    "sdf_smooth_union",
    "scalp_surface_attach",
    "rigid_socket_mount",
]
GuideSemanticChannel = Literal["sharp_crease", "edge_loop", "uv_seam", "base_wire"]
SkinFitzpatrickType = Literal["I", "II", "III", "IV", "V", "VI"]

HAIR_DOMAIN_CATEGORIES: frozenset[str] = frozenset({"hair_groom", "hair_clumps"})
BOOLEAN_SKIN_CONNECTORS: frozenset[str] = frozenset({"seam_loop_bridge", "sdf_smooth_union"})


def normalize_socket_name(name: str) -> str:
    """Normalize socket name to canonical ``socket_<stem>`` matching ``forgekit-mesh-core``."""
    cleaned = name.strip().lower().replace(" ", "_")
    if not cleaned:
        raise ValueError("Socket name must be non-empty.")
    if cleaned.startswith("socket_"):
        return cleaned
    if cleaned.endswith("_socket") and len(cleaned) > len("_socket"):
        return f"socket_{cleaned[:-7]}"
    return f"socket_{cleaned}"


def _is_anti_distillation_source(source: str) -> bool:
    norm = source.strip().lower()
    if norm in WEB_ANTI_DISTILLATION_PROVENANCE:
        return True
    return any(tok in norm for tok in ("nano_banana", "gemini", "ai_generated_web"))


class BlueprintProvenance(BaseModel):
    """Source provenance & compliance contract enforcing ``NEG-BP03``."""

    source: str = Field(default="nano_banana_3_web", min_length=1)
    generator_ui: str = Field(default="google_ai_studio_web", min_length=1)
    training_allowed: bool = False
    commercial_eval_allowed: bool = True
    simhash64: str = ""
    created_date: str = ""

    @model_validator(mode="after")
    def _enforce_anti_distillation(self) -> BlueprintProvenance:
        if _is_anti_distillation_source(self.source) and self.training_allowed:
            raise ValueError(
                f"NEG-BP03 violation: source={self.source!r} requires training_allowed=False."
            )
        return self


class CalibrationFrameSpec(BaseModel):
    """Alignment frame metadata around orthographic and contact-sheet views."""

    present: bool = True
    margin_ratio: float = Field(default=0.10, ge=0.0, le=0.35)
    frame_rgb: tuple[int, int, int] = (204, 204, 204)
    color_tolerance: int = Field(default=32, ge=4, le=80)


class ColorLegendSpec(BaseModel):
    """Canonical 4-color HSV separation thresholds for semantic topology guide overlays."""

    min_saturation: float = Field(default=0.45, ge=0.15, le=0.95)
    min_value: float = Field(default=0.20, ge=0.05, le=0.80)
    dark_wire_max_value: float = Field(default=0.45, ge=0.10, le=0.80)
    dark_wire_max_saturation: float = Field(default=0.35, ge=0.05, le=0.70)


class OrthoViewSpec(BaseModel):
    """Single orthographic hidden-line wireframe reference image entry."""

    view_id: OrthoViewId
    relpath: str = Field(..., min_length=1)
    sha256: str = ""
    resolution_tier: Literal["2k", "4k"] | None = None


class SliceSheetSpec(BaseModel):
    """Contact sheet (e.g. 4x4 or 8x8) of sequential orthographic cross-section slices."""

    relpath: str = Field(..., min_length=1)
    axis: BlueprintAxis = "Y"
    grid_rows: int = Field(default=4, ge=1, le=16)
    grid_cols: int = Field(default=4, ge=1, le=16)
    order: SliceOrderMode = "bottom_to_top_ltr"
    t_range: tuple[float, float] = (0.03, 0.97)
    divider_px: int = Field(default=4, ge=0, le=32)
    cell_margin_px: int = Field(default=4, ge=0, le=64)
    sha256: str = ""
    resolution_tier: Literal["2k", "4k"] | None = None

    @field_validator("t_range")
    @classmethod
    def _validate_t_range(cls, value: tuple[float, float]) -> tuple[float, float]:
        t0, t1 = float(value[0]), float(value[1])
        if not (0.0 <= t0 < t1 <= 1.0):
            raise ValueError(f"SliceSheetSpec.t_range must satisfy 0 <= t0 < t1 <= 1, got {value}.")
        return (t0, t1)

    @property
    def num_cells(self) -> int:
        return self.grid_rows * self.grid_cols


class GuideOverlaySpec(BaseModel):
    """Pixel-locked 4-color semantic retopology guide image bound to an orthographic view."""

    view_id: OrthoViewId
    relpath: str = Field(..., min_length=1)
    sha256: str = ""


class DualPoseDetailReferenceSpec(BaseModel):
    """Dual-pose macro skin detail plate specification (SYN-RFC-0079 / PR-SW03)."""

    mode: Literal["dual_pose_macro_plates"] = "dual_pose_macro_plates"
    source_kind: str = Field(default="nano_banana_3_detail_sheet", min_length=1)
    training_allowed: bool = False
    neutral_plates: dict[str, str] = Field(..., min_length=1)
    flexed_plates: dict[str, str] = Field(..., min_length=1)
    skin_fitzpatrick_type: SkinFitzpatrickType = "III"
    anatomical_landmarks_json: str = ""

    @model_validator(mode="after")
    def _enforce_neg_sw06_and_paths(self) -> DualPoseDetailReferenceSpec:
        if _is_anti_distillation_source(self.source_kind) and self.training_allowed:
            raise ValueError(
                f"NEG-SW06/NEG-BP03 violation: detail_reference source_kind={self.source_kind!r} "
                "requires training_allowed=False."
            )
        for group_name, mapping in (
            ("neutral_plates", self.neutral_plates),
            ("flexed_plates", self.flexed_plates),
        ):
            for key, relpath in mapping.items():
                if not key.strip() or not relpath.strip():
                    raise ValueError(
                        f"detail_reference.{group_name} entries must have non-empty key & relpath."
                    )
        return self


class InterfaceSocketSpec(BaseModel):
    """Part interface socket aligned with ``forgekit-mesh-core`` ``MeshSocket``."""

    socket_name: str = Field(..., min_length=1)
    kind: SocketKind = "open_boundary_ring"
    axis: BlueprintAxis = "Y"
    ring_vertex_count: int = Field(default=24, ge=4, le=128)
    radius_m: float = Field(default=0.04, gt=0.0, le=5.0)
    local_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    local_normal: tuple[float, float, float] = (0.0, 1.0, 0.0)

    @field_validator("socket_name")
    @classmethod
    def _norm_socket(cls, value: str) -> str:
        return normalize_socket_name(value)


class BlueprintPartManifestV1(BaseModel):
    """Canonical single-part blueprint contract (``wireframe_blueprint_pack.v1``)."""

    schema_version: Literal["wireframe_blueprint_pack.v1"] = "wireframe_blueprint_pack.v1"
    part_id: str = Field(..., min_length=1)
    domain_category: BlueprintDomainCategory = "generic_rigid"
    topology_policy: BlueprintTopologyPolicy = "strict"
    growth_engine: BlueprintGrowthEngine = "slice_sdf_512"
    local_axis: BlueprintAxis = "Y"
    metric_bbox_m: tuple[float, float, float] = (0.20, 0.20, 0.20)
    projection_mode: Literal["orthographic", "weak_perspective"] = "orthographic"
    calibration_frame: CalibrationFrameSpec = Field(default_factory=CalibrationFrameSpec)
    color_legend: ColorLegendSpec = Field(default_factory=ColorLegendSpec)
    ortho_views: list[OrthoViewSpec] = Field(default_factory=list)
    slice_sheets: list[SliceSheetSpec] = Field(default_factory=list)
    guides: list[GuideOverlaySpec] = Field(default_factory=list)
    sockets: list[InterfaceSocketSpec] = Field(default_factory=list)
    detail_reference: DualPoseDetailReferenceSpec | None = None
    training_allowed: bool | None = None
    provenance: BlueprintProvenance = Field(default_factory=BlueprintProvenance)

    @field_validator("metric_bbox_m")
    @classmethod
    def _positive_bbox(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        if any(dim <= 0.0 or dim > 50.0 for dim in value):
            raise ValueError(f"metric_bbox_m dimensions must be in (0, 50] m, got {value}.")
        return value

    @model_validator(mode="after")
    def _validate_part_semantics(self) -> BlueprintPartManifestV1:
        if self.training_allowed is True:
            if _is_anti_distillation_source(self.provenance.source):
                raise ValueError(
                    f"NEG-BP03 violation: flat training_allowed=True forbidden for "
                    f"source={self.provenance.source!r}."
                )
            self.provenance = self.provenance.model_copy(update={"training_allowed": True})
        elif self.training_allowed is False:
            self.provenance = self.provenance.model_copy(update={"training_allowed": False})
        else:
            self.training_allowed = self.provenance.training_allowed
        if self.domain_category == "hair_groom" and self.topology_policy == "strict":
            raise ValueError(
                "NEG-BP06 violation: domain_category='hair_groom' cannot use watertight 'strict' "
                "topology_policy (use 'curve_bundle' or 'open_surface_allowed')."
            )
        view_ids = {v.view_id for v in self.ortho_views}
        for guide in self.guides:
            if view_ids and guide.view_id not in view_ids:
                raise ValueError(
                    f"Guide overlay view_id={guide.view_id!r} has no matching ortho_view in "
                    f"{sorted(view_ids)}."
                )
        if self.detail_reference is not None:
            if self.detail_reference.training_allowed and self.training_allowed is False:
                raise ValueError(
                    "NEG-SW06 violation: detail_reference.training_allowed cannot be True "
                    "when manifest training_allowed is False."
                )
            for sheet in self.slice_sheets:
                if sheet.num_cells > 512:
                    raise ValueError(
                        f"NEG-SW01 violation: slice sheet cells ({sheet.num_cells}) exceed 512."
                    )
        return self


class AssemblyPartRef(BaseModel):
    """Part entry inside an ``assembly_blueprint.v1`` manifest."""

    part_id: str = Field(..., min_length=1)
    manifest_relpath: str = ""
    domain_category: BlueprintDomainCategory = "generic_rigid"
    growth_engine: BlueprintGrowthEngine = "slice_sdf_512"
    wearable_slot: str = "BodySkin"
    metric_bbox_m: tuple[float, float, float] | None = None
    mirror_source_part_id: str = ""
    mirror_axis: BlueprintAxis = "X"

    @model_validator(mode="after")
    def _validate_source_binding(self) -> AssemblyPartRef:
        if self.growth_engine == "mirror_clone":
            if not self.mirror_source_part_id.strip():
                raise ValueError(
                    f"Mirror part '{self.part_id}' requires non-empty mirror_source_part_id."
                )
        elif not self.manifest_relpath.strip():
            raise ValueError(
                f"Part '{self.part_id}' with engine '{self.growth_engine}' requires manifest_relpath."
            )
        return self


class AssemblyConnectionSpec(BaseModel):
    """Connector pairing two parts via normalized interface sockets."""

    connector_id: str = Field(..., min_length=1)
    parent_part_id: str = Field(..., min_length=1)
    parent_socket: str = Field(..., min_length=1)
    child_part_id: str = Field(..., min_length=1)
    child_socket: str = Field(..., min_length=1)
    mode: AssemblyConnectorMode = "seam_loop_bridge"
    ring_vertex_count: int = Field(default=24, ge=0, le=128)
    blend_radius_mm: float = Field(default=8.0, ge=0.0, le=100.0)

    @field_validator("parent_socket", "child_socket")
    @classmethod
    def _norm_sockets(cls, value: str) -> str:
        return normalize_socket_name(value)


class AssemblyBlueprintV1(BaseModel):
    """Multi-part modular assembly manifest (``assembly_blueprint.v1``)."""

    schema_version: Literal["assembly_blueprint.v1"] = "assembly_blueprint.v1"
    assembly_id: str = Field(..., min_length=1)
    training_allowed: bool | None = None
    provenance: BlueprintProvenance = Field(default_factory=BlueprintProvenance)
    macro_ref_views: list[OrthoViewSpec] = Field(default_factory=list)
    parts: list[AssemblyPartRef] = Field(..., min_length=1)
    connections: list[AssemblyConnectionSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_assembly_graph(self) -> AssemblyBlueprintV1:
        if self.training_allowed is True:
            if _is_anti_distillation_source(self.provenance.source):
                raise ValueError(
                    f"NEG-BP03 violation: flat training_allowed=True forbidden for "
                    f"assembly '{self.assembly_id}' (source={self.provenance.source!r})."
                )
            self.provenance = self.provenance.model_copy(update={"training_allowed": True})
        elif self.training_allowed is False:
            self.provenance = self.provenance.model_copy(update={"training_allowed": False})
        else:
            self.training_allowed = self.provenance.training_allowed

        part_map: dict[str, AssemblyPartRef] = {}
        for part in self.parts:
            if part.part_id in part_map:
                raise ValueError(f"Duplicate part_id '{part.part_id}' in assembly manifest.")
            part_map[part.part_id] = part

        for part in self.parts:
            if part.growth_engine == "mirror_clone":
                if part.mirror_source_part_id not in part_map:
                    raise ValueError(
                        f"Mirror part '{part.part_id}' references unknown mirror_source_part_id "
                        f"'{part.mirror_source_part_id}'."
                    )
                if part.mirror_source_part_id == part.part_id:
                    raise ValueError(f"Mirror part '{part.part_id}' cannot mirror itself.")

        seen_connector_ids: set[str] = set()
        for conn in self.connections:
            if conn.connector_id in seen_connector_ids:
                raise ValueError(
                    f"Duplicate connector_id '{conn.connector_id}' in assembly manifest."
                )
            seen_connector_ids.add(conn.connector_id)
            if conn.parent_part_id not in part_map:
                raise ValueError(
                    f"Connection '{conn.connector_id}' references unknown parent_part_id "
                    f"'{conn.parent_part_id}'."
                )
            if conn.child_part_id not in part_map:
                raise ValueError(
                    f"Connection '{conn.connector_id}' references unknown child_part_id "
                    f"'{conn.child_part_id}'."
                )
            if conn.parent_part_id == conn.child_part_id:
                raise ValueError(f"Connection '{conn.connector_id}' cannot self-connect.")
            parent = part_map[conn.parent_part_id]
            child = part_map[conn.child_part_id]
            involves_hair = (
                parent.domain_category in HAIR_DOMAIN_CATEGORIES
                or child.domain_category in HAIR_DOMAIN_CATEGORIES
                or parent.wearable_slot == "HairScalp"
                or child.wearable_slot == "HairScalp"
            )
            if involves_hair and conn.mode in BOOLEAN_SKIN_CONNECTORS:
                raise ValueError(
                    f"NEG-BP06 violation: connection '{conn.connector_id}' involves hair part "
                    f"('{parent.part_id}' <-> '{child.part_id}') and MUST NOT use boolean skin "
                    f"merge mode '{conn.mode}' (use 'scalp_surface_attach' or 'rigid_socket_mount')."
                )
        return self


class TopologyGuideCurve3D(BaseModel):
    """3D surface-projected retopology guide polyline (``guides.v1.json``)."""

    model_config = ConfigDict(populate_by_name=True)

    curve_id: str = Field(..., min_length=1)
    channel: GuideSemanticChannel
    source_view_id: OrthoViewId
    points_xyz: list[tuple[float, float, float]] = Field(..., min_length=2)
    closed: bool = Field(default=False, validation_alias=AliasChoices("closed", "is_closed"))
    weight: float = Field(default=1.0, gt=0.0, le=10.0)

    @property
    def is_closed(self) -> bool:
        """Cross-repo alias aligned with ``@dervgen/forgekit-asset-ir`` ``GuideCurve3DIR.isClosed``."""
        return self.closed


class TopologyGuideBundleV1(BaseModel):
    """Serialized 3D topology guide bundle consumed by ``@aether//geo`` & ``forgekit``."""

    schema_version: Literal["blueprint_guides.v1"] = "blueprint_guides.v1"
    part_id: str = Field(..., min_length=1)
    curves: list[TopologyGuideCurve3D] = Field(default_factory=list)
    symmetry_axis: BlueprintAxis | None = "X"


def _read_json_file(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise AssetNotFoundError(
            f"Blueprint manifest not found: {path}",
            agent_fix_hint=(
                "Provide a directory containing 'part_manifest.v1.json' or "
                "'assembly_blueprint.v1.json', or pass the manifest file directly."
            ),
        )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ContractValidationError(
            f"Malformed JSON in blueprint manifest '{path}': {exc}",
            agent_fix_hint="Fix JSON syntax errors in the blueprint manifest.",
        ) from exc
    if not isinstance(raw, dict):
        raise ContractValidationError(
            f"Blueprint manifest '{path}' must be a JSON object.",
            agent_fix_hint="Wrap the blueprint manifest payload in a top-level JSON object.",
        )
    return raw


def load_part_manifest(path: Path) -> tuple[BlueprintPartManifestV1, Path]:
    """Load and validate a ``wireframe_blueprint_pack.v1`` manifest from file or directory."""
    target = path / "part_manifest.v1.json" if path.is_dir() else path
    raw = _read_json_file(target)
    try:
        manifest = BlueprintPartManifestV1.model_validate(raw)
    except ValidationError as exc:
        raise ContractValidationError(
            f"Invalid BlueprintPartManifestV1 in '{target}': {exc}",
            agent_fix_hint=(
                "Ensure schema_version='wireframe_blueprint_pack.v1', training_allowed=false "
                "(NEG-BP03), positive metric_bbox_m, and valid socket/view references."
            ),
        ) from exc
    return manifest, target.parent


def load_assembly_blueprint(path: Path) -> tuple[AssemblyBlueprintV1, Path]:
    """Load and validate an ``assembly_blueprint.v1`` manifest from file or directory."""
    target = path / "assembly_blueprint.v1.json" if path.is_dir() else path
    raw = _read_json_file(target)
    try:
        manifest = AssemblyBlueprintV1.model_validate(raw)
    except ValidationError as exc:
        raise ContractValidationError(
            f"Invalid AssemblyBlueprintV1 in '{target}': {exc}",
            agent_fix_hint=(
                "Ensure schema_version='assembly_blueprint.v1', training_allowed=false (NEG-BP03), "
                "valid part references, and hair parts use 'scalp_surface_attach' (NEG-BP06)."
            ),
        ) from exc
    return manifest, target.parent


__all__ = [
    "BOOLEAN_SKIN_CONNECTORS",
    "HAIR_DOMAIN_CATEGORIES",
    "AssemblyBlueprintV1",
    "AssemblyConnectionSpec",
    "AssemblyConnectorMode",
    "AssemblyPartRef",
    "BlueprintAxis",
    "BlueprintDomainCategory",
    "BlueprintGrowthEngine",
    "BlueprintPartManifestV1",
    "BlueprintProvenance",
    "BlueprintTopologyPolicy",
    "CalibrationFrameSpec",
    "ColorLegendSpec",
    "GuideOverlaySpec",
    "GuideSemanticChannel",
    "InterfaceSocketSpec",
    "OrthoViewId",
    "OrthoViewSpec",
    "SliceOrderMode",
    "SliceSheetSpec",
    "SocketKind",
    "TopologyGuideBundleV1",
    "TopologyGuideCurve3D",
    "load_assembly_blueprint",
    "load_part_manifest",
    "normalize_socket_name",
]
