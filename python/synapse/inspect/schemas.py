"""InspectionReport v2.0 Pydantic schemas.

Defines the wire-format for 3D asset quality inspection reports,
per-defect annotations with macro-camera metadata, and camera poses
used during automated inspection sweeps.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator

DefectCategory = Literal[
    # Base 6 appearance & geometry probes
    "mesh_crumple",
    "texture_stretch",
    "seam_tearing",
    "floating_debris",
    "anatomical_distortion",
    "plastic_shading",
    # RFC 0105/0106 +7 Quad / Rig / UV structural probes
    "quad_pinch_or_bowtie",
    "quad_spiral_loop",
    "quad_joint_pole",
    "quad_semantic_flow_mismatch",
    "rig_joint_collapse_or_candy_wrapper",
    "rig_clipping_self_penetration",
    "uv_checker_distortion_or_mip_bleed",
]

SuggestedAction = Literal[
    "accept",
    "auto_remesh",
    "auto_inpaint_texture",
    "manual_hitl",
    "mesh_edit_quad_flow",
    "re_cut_uv_seam",
    "adjust_rig_weights",
]

ViewMode = Literal[
    "ref_rgb",
    "global_4view_grid",
    "clay_normal",
    "wireframe_overlay",
    "zebra_subd1",
    "stress_pose_grid",
    "uv_checker_render",
    "macro_roi",
]


class CameraPose(BaseModel):
    """Camera pose used during inspection evaluation.

    Attributes
    ----------
    position:
        3D world-space camera position ``[x, y, z]``.
    rotation:
        Rotation encoded as a 9-element column-major 3x3 matrix
        **or** a 4-element quaternion ``[x, y, z, w]``.
    fov_deg:
        Vertical field of view in degrees.
    resolution:
        Output image resolution ``(width, height)``.
    """

    position: list[float] = Field(
        ...,
        min_length=3,
        max_length=3,
    )
    rotation: list[float] = Field(
        ...,
        min_length=4,
        max_length=9,
    )
    fov_deg: float = Field(..., gt=0.0, le=180.0)
    resolution: tuple[int, int] = (512, 512)

    @field_validator("rotation")
    @classmethod
    def _validate_rotation_length(cls, v: list[float]) -> list[float]:
        """Ensure rotation is exactly length 4 (quaternion) or 9 (3x3 matrix) and quaternions are normalized."""
        if len(v) not in (4, 9):
            raise ValueError(
                f"rotation must be length 4 (quaternion) or 9 (3x3 matrix); got length {len(v)}."
            )
        if len(v) == 4:
            norm = math.sqrt(sum(x * x for x in v))
            if norm < 1e-12:
                raise ValueError("Quaternion rotation norm must be positive.")
            return [float(x / norm) for x in v]
        return v


class DefectAnnotation3D(BaseModel):
    """Single defect annotation on a 3D asset.

    Attributes
    ----------
    defect_id:
        Unique identifier for this defect instance.
    category:
        Defect taxonomy category.
    severity:
        Severity score in ``[0, 1]``.
    confidence:
        Detection confidence in ``[0, 1]``.
    center_3d:
        3D world position of the defect centre ``[x, y, z]``.
    bounding_radius_m:
        Approximate bounding sphere radius in metres.
    affected_vertices_count:
        Number of mesh vertices affected by this defect.
    macro_camera:
        Optional close-up camera pose for macro inspection.
    macro_crop_uri:
        Optional URI to a cropped macro image of the defect.
    suggested_action:
        Recommended remediation action.
    """

    defect_id: str
    category: DefectCategory
    severity: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    center_3d: list[float] = Field(
        ...,
        min_length=3,
        max_length=3,
    )
    bounding_radius_m: float = Field(..., ge=0.0)
    affected_vertices_count: int = Field(..., ge=0)
    macro_camera: CameraPose | None = None
    macro_crop_uri: str | None = None
    suggested_action: SuggestedAction = "accept"


class InspectionReportV1(BaseModel):
    """InspectionReport v1.0 — legacy quality inspection output schema."""

    schema_version: str = "1.0.0"
    asset_id: str
    asset_name: str
    inspection_timestamp: str
    overall_quality_score: float = Field(..., ge=0.0, le=1.0)
    defects: list[DefectAnnotation3D] = Field(default_factory=list)
    requires_hitl: bool = False
    camera_poses_evaluated: list[CameraPose] = Field(
        default_factory=list,
    )
    metrics_summary: dict[str, float] = Field(default_factory=dict)


class InspectionReport(BaseModel):
    """InspectionReport v2.0 — top-level quality inspection output.

    Attributes
    ----------
    schema_version:
        Report schema version string.
    asset_id:
        Unique identifier for the inspected asset.
    asset_name:
        Human-readable asset name.
    inspection_timestamp:
        ISO-8601 timestamp of the inspection run.
    overall_quality_score:
        Aggregate quality score in ``[0, 1]``.
    defects:
        List of detected defect annotations.
    requires_hitl:
        Whether the asset requires human-in-the-loop review.
    camera_poses_evaluated:
        Camera poses used during the inspection sweep.
    metrics_summary:
        Key-value summary of computed quality metrics.
    """

    schema_version: Literal["2.0.0", "2.1.0"] = "2.0.0"
    asset_id: str
    asset_name: str
    inspection_timestamp: str
    overall_quality_score: float = Field(..., ge=0.0, le=1.0)
    defects: list[DefectAnnotation3D] = Field(default_factory=list)
    requires_hitl: bool = False
    camera_poses_evaluated: list[CameraPose] = Field(
        default_factory=list,
    )
    metrics_summary: dict[str, float] = Field(default_factory=dict)
    probe_severities: dict[str, float] = Field(default_factory=dict)
    probe_temperatures: dict[str, float] = Field(default_factory=dict)
    production_eligible: bool = True


class CalibrationProfileV1(BaseModel):
    """Per-probe temperature calibration artifact exported from ``val_calib`` (RFC 0106)."""

    schema_version: Literal["jev_calibration_v1"] = "jev_calibration_v1"
    model_id: str
    val_calib_sha256: str
    ece_10bin: float = Field(..., ge=0.0, le=1.0)
    macro_auroc: float = Field(..., ge=0.0, le=1.0)
    probe_temperatures: dict[str, float] = Field(default_factory=dict)
    fallback_priors: dict[str, bool] = Field(default_factory=dict)

    @field_validator("probe_temperatures")
    @classmethod
    def _validate_temperatures(cls, v: dict[str, float]) -> dict[str, float]:
        for k, temp in v.items():
            if not math.isfinite(temp) or temp < 0.3 or temp > 5.0:
                raise ValueError(
                    f"Calibration temperature for probe '{k}' must be finite in [0.3, 5.0]; got {temp}"
                )
        return v


class GeometricValidationResult(BaseModel):
    """Tier 0 geometric topology validation result.

    Produced by ``validate_mesh_geometry()`` as the first-pass
    deterministic gate before any neural or rendering evaluation.

    Attributes
    ----------
    is_manifold:
        Whether mesh is a valid 2-manifold.
    is_watertight:
        Whether mesh is strictly watertight (closed).
    num_vertices:
        Total vertex count.
    num_faces:
        Total face count.
    degenerate_face_indices:
        Indices of faces flagged as degenerate.
    self_intersecting_pairs:
        Pairs of non-adjacent face indices that geometrically intersect.
    num_connected_components:
        Number of connected components in the mesh.
    floating_island_face_indices:
        Face indices belonging to floating islands (pruned components).
    passed:
        Whether all Tier 0 gates passed.
    failure_reasons:
        Human-readable descriptions of each failed gate.
    """

    is_manifold: bool = Field(..., description="Whether mesh is a valid 2-manifold")
    is_watertight: bool = Field(
        ...,
        description="Whether mesh is strictly watertight (closed)",
    )
    num_vertices: int = Field(..., ge=0)
    num_faces: int = Field(..., ge=0)
    degenerate_face_indices: list[int] = Field(default_factory=list)
    self_intersecting_pairs: list[tuple[int, int]] = Field(default_factory=list)
    num_connected_components: int = Field(default=1, ge=0)
    floating_island_face_indices: list[int] = Field(default_factory=list)
    passed: bool = Field(..., description="Whether all Tier 0 gates passed")
    failure_reasons: list[str] = Field(default_factory=list)
