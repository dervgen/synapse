"""Tier-0 shared rendering primitives for Synapse.

Extracted from ``synapse.bench`` to eliminate reverse dependencies from
non-bench packages (``models``, ``rsi``, ``inspect``, ``generators``)
back into the top-level evaluation suite.

This package may only import from: ``synapse.errors``, ``synapse.telemetry``,
``synapse.fgpp``, standard library, and ``numpy``.
"""

from synapse.bridge.backend import MockVgBackend, VgBackend
from synapse.render_core.camera import CameraTrajectoryType, generate_cameras

# Camera mathematics SSOT (look-at, projection, pose conversion).
from synapse.render_core.camera_math import (
    look_at,
    look_at_rotation,
    perspective_projection,
    pose_from_view_matrix,
    quat_to_matrix,
    view_matrix_from_pose,
)
from synapse.render_core.color_eotf import (
    linear_rgb_to_rec709_luminance,
    linear_to_srgb,
    linear_to_srgb_scalar,
    srgb_to_linear,
    srgb_to_linear_scalar,
    srgb_to_rec709_luminance,
    srgb_u8_rec709_luminance_scalar,
)
from synapse.render_core.conditions import (
    CROSS_CONDITIONS,
    RENDERING_CONDITION_FACTORS,
    SINGLE_FACTOR_CONDITIONS,
    ConditionLevel,
    Conditions,
)
from synapse.render_core.coord_bridge import (
    CANONICAL_COORDINATE_CONVENTION,
    CoordConvention,
    CoordConventionMismatchError,
    blender_zup_to_canonical,
    canonical_to_blender_zup,
    canonical_w2c_to_opencv,
    convert_w2c_between_conventions,
    get_blender_zup_to_canonical_basis,
    get_opencv_to_canonical_basis,
    is_right_handed_basis,
    normalize_coord_convention,
    opencv_w2c_to_canonical,
    require_coord_convention,
    to_aether_preset,
    with_coord_system,
)
from synapse.render_core.mesh import MeshData, compact_mesh_vertices, load_obj
from synapse.render_core.morphology import (
    binary_dilation,
    binary_erosion,
    circular_structuring_element,
)

# Re-export pyramid primitives used by composite/blend and refine/fusion.
from synapse.render_core.ortho_clay import (
    ORTHO_VIEW_AXES,
    rasterize_2d_points_scanline_silhouette,
    rasterize_normalized_uv_rects,
    rasterize_ortho_silhouette_mask,
    rasterize_turntable_shaded_depth,
)
from synapse.render_core.procedural import (
    ProceduralMesh,
    ProceduralMeshType,
    generate_humanoid_proxy,
    generate_procedural_mesh,
)
from synapse.render_core.provenance_guard import (
    SOFTWARE_CLAY_PROVENANCE,
    SOFTWARE_PREVIEW_FIDELITIES,
    assert_real_pbr_for_perceptual_judge,
    tag_software_clay_meta,
)
from synapse.render_core.pyramid import (
    build_gaussian_pyramid,
    build_laplacian_pyramid,
    downsample2x,
    gaussian_kernel_1d,
    reconstruct_laplacian_pyramid,
    separable_gaussian,
    upsample2x,
)
from synapse.render_core.rasterizer import SoftwareRasterizer, entity_hash

__all__ = [
    "CANONICAL_COORDINATE_CONVENTION",
    "CROSS_CONDITIONS",
    "ORTHO_VIEW_AXES",
    "RENDERING_CONDITION_FACTORS",
    "SINGLE_FACTOR_CONDITIONS",
    "SOFTWARE_CLAY_PROVENANCE",
    "SOFTWARE_PREVIEW_FIDELITIES",
    "CameraTrajectoryType",
    "ConditionLevel",
    "Conditions",
    "CoordConvention",
    "CoordConventionMismatchError",
    "MeshData",
    "MockVgBackend",
    "ProceduralMesh",
    "ProceduralMeshType",
    "SoftwareRasterizer",
    "VgBackend",
    "assert_real_pbr_for_perceptual_judge",
    "binary_dilation",
    "binary_erosion",
    "blender_zup_to_canonical",
    "build_gaussian_pyramid",
    "build_laplacian_pyramid",
    "canonical_to_blender_zup",
    "canonical_w2c_to_opencv",
    "circular_structuring_element",
    "compact_mesh_vertices",
    "convert_w2c_between_conventions",
    "downsample2x",
    "entity_hash",
    "gaussian_kernel_1d",
    "generate_cameras",
    "generate_humanoid_proxy",
    "generate_procedural_mesh",
    "get_blender_zup_to_canonical_basis",
    "get_opencv_to_canonical_basis",
    "is_right_handed_basis",
    "linear_rgb_to_rec709_luminance",
    "linear_to_srgb",
    "linear_to_srgb_scalar",
    "load_obj",
    "look_at",
    "look_at_rotation",
    "normalize_coord_convention",
    "opencv_w2c_to_canonical",
    "perspective_projection",
    "pose_from_view_matrix",
    "quat_to_matrix",
    "rasterize_2d_points_scanline_silhouette",
    "rasterize_normalized_uv_rects",
    "rasterize_ortho_silhouette_mask",
    "rasterize_turntable_shaded_depth",
    "reconstruct_laplacian_pyramid",
    "require_coord_convention",
    "separable_gaussian",
    "srgb_to_linear",
    "srgb_to_linear_scalar",
    "srgb_to_rec709_luminance",
    "srgb_u8_rec709_luminance_scalar",
    "tag_software_clay_meta",
    "to_aether_preset",
    "upsample2x",
    "view_matrix_from_pose",
    "with_coord_system",
]
