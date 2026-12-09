"""Composable digital human GLB export and wardrobe manifest builder (RFC 0093 PR-125-06).

Thin facade re-exporting cohesive submodules (split in PLAN-M74 Wave 3):
- ``_human_rig``: 65-bone skeleton, ARKit52 blendshapes, wearable taxonomy, materials & templates
- ``_human_glb_io``: PNG encoding, GLB binary export, morph target attachment & inspection
- ``_human_mrf_pipeline``: multi-view MRF part decomposition, accessories & video pipeline
"""

from __future__ import annotations

from synapse.recon._human_glb_io import (
    _append_morph_accessors_for_primitive as _append_morph_accessors_for_primitive,
)
from synapse.recon._human_glb_io import (
    _apply_texture_paths as _apply_texture_paths,
)
from synapse.recon._human_glb_io import (
    _array_to_uint8_image as _array_to_uint8_image,
)
from synapse.recon._human_glb_io import (
    _attach_glb_morph_targets as _attach_glb_morph_targets,
)
from synapse.recon._human_glb_io import (
    _attach_targets_to_mesh as _attach_targets_to_mesh,
)
from synapse.recon._human_glb_io import (
    _check_primitive_morph_count_match as _check_primitive_morph_count_match,
)
from synapse.recon._human_glb_io import (
    _decode_json_field as _decode_json_field,
)
from synapse.recon._human_glb_io import (
    _export_scene_ir_payload as _export_scene_ir_payload,
)
from synapse.recon._human_glb_io import (
    _read_primitive_positions_f32 as _read_primitive_positions_f32,
)
from synapse.recon._human_glb_io import (
    _slice_morph_deltas_for_primitive as _slice_morph_deltas_for_primitive,
)
from synapse.recon._human_glb_io import (
    _validate_scene_ir_skinning as _validate_scene_ir_skinning,
)
from synapse.recon._human_glb_io import (
    _write_png_stdlib as _write_png_stdlib,
)
from synapse.recon._human_glb_io import (
    ensure_pbr_png_textures as ensure_pbr_png_textures,
)
from synapse.recon._human_glb_io import (
    export_composable_human_glb as export_composable_human_glb,
)
from synapse.recon._human_glb_io import (
    export_gnm_head_glb as export_gnm_head_glb,
)
from synapse.recon._human_glb_io import (
    export_recon_dir_or_file_to_glb as export_recon_dir_or_file_to_glb,
)
from synapse.recon._human_glb_io import (
    inspect_glb_summary as inspect_glb_summary,
)
from synapse.recon._human_materials import (
    MATERIAL_CATEGORY_NAMES as MATERIAL_CATEGORY_NAMES,
)
from synapse.recon._human_materials import (
    _compute_toksvig_and_wrinkle_from_normals as _compute_toksvig_and_wrinkle_from_normals,
)
from synapse.recon._human_materials import (
    build_gnm_udim_material_descriptors as build_gnm_udim_material_descriptors,
)
from synapse.recon._human_materials import (
    build_material_descriptor_for_slot as build_material_descriptor_for_slot,
)
from synapse.recon._human_materials import (
    generate_manifold_body_skin_template as generate_manifold_body_skin_template,
)
from synapse.recon._human_materials import (
    resolve_lateral_wearable_slot as resolve_lateral_wearable_slot,
)
from synapse.recon._human_mrf_pipeline import (
    _build_views_from_camera_trajectory as _build_views_from_camera_trajectory,
)
from synapse.recon._human_mrf_pipeline import (
    _extract_part_arrays as _extract_part_arrays,
)
from synapse.recon._human_mrf_pipeline import (
    decompose_human_mesh_mrf as decompose_human_mesh_mrf,
)
from synapse.recon._human_mrf_pipeline import (
    extract_human_parsing_priors as extract_human_parsing_priors,
)
from synapse.recon._human_mrf_pipeline import (
    process_small_accessories as process_small_accessories,
)
from synapse.recon._human_mrf_pipeline import (
    run_composable_human_video_pipeline as run_composable_human_video_pipeline,
)
from synapse.recon._human_rig import (
    ARKIT52_BLENDSHAPE_NAMES as ARKIT52_BLENDSHAPE_NAMES,
)
from synapse.recon._human_rig import (
    HUMANOID_SKELETON_SPEC as HUMANOID_SKELETON_SPEC,
)
from synapse.recon._human_rig import (
    WEARABLE_PART_LABEL_MAP as WEARABLE_PART_LABEL_MAP,
)
from synapse.recon._human_rig import (
    WEARABLE_SLOT_DEFAULTS as WEARABLE_SLOT_DEFAULTS,
)
from synapse.recon._human_rig import (
    ComposableHumanExportReport as ComposableHumanExportReport,
)
from synapse.recon._human_rig import (
    _append_foot_ik_walk_channels as _append_foot_ik_walk_channels,
)
from synapse.recon._human_rig import (
    _build_wearable_manifest as _build_wearable_manifest,
)
from synapse.recon._human_rig import (
    _normalize_triangles_and_normals as _normalize_triangles_and_normals,
)
from synapse.recon._human_rig import (
    _validate_skinning_inputs as _validate_skinning_inputs,
)
from synapse.recon._human_rig import (
    build_arkit52_morph_targets as build_arkit52_morph_targets,
)
from synapse.recon._human_rig import (
    build_default_humanoid_skeleton as build_default_humanoid_skeleton,
)
from synapse.recon._human_rig import (
    build_walk_animation_clip as build_walk_animation_clip,
)
from synapse.recon._human_rig import (
    compute_rigid_humanoid_skinning as compute_rigid_humanoid_skinning,
)
from synapse.recon._human_rig import (
    partition_humanoid_submeshes_vectorized as partition_humanoid_submeshes_vectorized,
)
from synapse.recon.human_motion_fusion import (
    NeckHeadBlendConfig as NeckHeadBlendConfig,
)
from synapse.recon.human_motion_fusion import (
    WoodenTemplateAsset as WoodenTemplateAsset,
)
from synapse.recon.human_motion_fusion import (
    blend_neck_head_kinematics as blend_neck_head_kinematics,
)
from synapse.recon.human_motion_fusion import (
    export_body_with_gnm_head_glb as export_body_with_gnm_head_glb,
)
from synapse.recon.human_motion_fusion import (
    export_hymotion_composable_glb as export_hymotion_composable_glb,
)
from synapse.recon.human_motion_fusion import (
    load_external_wooden_template as load_external_wooden_template,
)

__all__ = [
    "ARKIT52_BLENDSHAPE_NAMES",
    "HUMANOID_SKELETON_SPEC",
    "MATERIAL_CATEGORY_NAMES",
    "WEARABLE_PART_LABEL_MAP",
    "WEARABLE_SLOT_DEFAULTS",
    "ComposableHumanExportReport",
    "NeckHeadBlendConfig",
    "WoodenTemplateAsset",
    "blend_neck_head_kinematics",
    "build_arkit52_morph_targets",
    "build_default_humanoid_skeleton",
    "build_material_descriptor_for_slot",
    "build_walk_animation_clip",
    "compute_rigid_humanoid_skinning",
    "decompose_human_mesh_mrf",
    "ensure_pbr_png_textures",
    "export_body_with_gnm_head_glb",
    "export_composable_human_glb",
    "export_hymotion_composable_glb",
    "export_recon_dir_or_file_to_glb",
    "extract_human_parsing_priors",
    "generate_manifold_body_skin_template",
    "inspect_glb_summary",
    "load_external_wooden_template",
    "partition_humanoid_submeshes_vectorized",
    "process_small_accessories",
    "resolve_lateral_wearable_slot",
    "run_composable_human_video_pipeline",
]
