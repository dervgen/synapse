"""FaceTexBench-v2 ablation runner & Track B evaluator facade (decomposed in PR-M95-03)."""

from __future__ import annotations

from synapse.bench._face_tex_delta import (
    compute_ablation_delta_matrix as compute_ablation_delta_matrix,
)
from synapse.bench._face_tex_delta import (
    evaluate_fitzpatrick_fairness_gate as evaluate_fitzpatrick_fairness_gate,
)
from synapse.bench._face_tex_delta import (
    evaluate_track_b_real_capture as evaluate_track_b_real_capture,
)
from synapse.bench._face_tex_manifest import (
    _UV_TRANSFER_LUT_CACHE as _UV_TRANSFER_LUT_CACHE,
)
from synapse.bench._face_tex_manifest import (
    ALL_STAGE_RECIPES as ALL_STAGE_RECIPES,
)
from synapse.bench._face_tex_manifest import (
    DEFAULT_STAGE_RECIPES as DEFAULT_STAGE_RECIPES,
)
from synapse.bench._face_tex_manifest import (
    FaceTexBenchAssetV2 as FaceTexBenchAssetV2,
)
from synapse.bench._face_tex_manifest import (
    FaceTexBenchManifestV2 as FaceTexBenchManifestV2,
)
from synapse.bench._face_tex_manifest import (
    FaceTexTierV2 as FaceTexTierV2,
)
from synapse.bench._face_tex_manifest import (
    FaceTexTrack as FaceTexTrack,
)
from synapse.bench._face_tex_manifest import (
    StageRecipeId as StageRecipeId,
)
from synapse.bench._face_tex_manifest import (
    StageRecipeSpec as StageRecipeSpec,
)
from synapse.bench._face_tex_manifest import (
    _align_pack_to_target_template as _align_pack_to_target_template,
)
from synapse.bench._face_tex_manifest import (
    _get_cached_transfer_luts as _get_cached_transfer_luts,
)
from synapse.bench._face_tex_manifest import (
    _hard_stitch_uv as _hard_stitch_uv,
)
from synapse.bench._face_tex_manifest import (
    _normalize_track_filter as _normalize_track_filter,
)
from synapse.bench._face_tex_manifest import (
    _parse_simple_recipes_yaml as _parse_simple_recipes_yaml,
)
from synapse.bench._face_tex_manifest import (
    load_stage_recipes_yaml as load_stage_recipes_yaml,
)
from synapse.bench._face_tex_stage_runner import (
    FaceTexAblationCell as FaceTexAblationCell,
)
from synapse.bench._face_tex_stage_runner import (
    _load_real_capture_image_linear as _load_real_capture_image_linear,
)
from synapse.bench._face_tex_stage_runner import (
    _load_real_occlusion_mask as _load_real_occlusion_mask,
)
from synapse.bench._face_tex_stage_runner import (
    _resize_rgb_nearest_or_pil as _resize_rgb_nearest_or_pil,
)
from synapse.bench._face_tex_stage_runner import (
    _run_stage_configured_reconstruction as _run_stage_configured_reconstruction,
)
from synapse.bench._face_tex_stage_runner import (
    run_stage_recipe_on_bundle as run_stage_recipe_on_bundle,
)
from synapse.bench._face_tex_stage_runner import (
    split_track_b_holdout_views as split_track_b_holdout_views,
)
from synapse.bench._face_tex_track_b import (
    _compute_b2_cross_view_albedo_consistency as _compute_b2_cross_view_albedo_consistency,
)
from synapse.bench._face_tex_track_b import (
    _load_real_capture_video_frames as _load_real_capture_video_frames,
)
from synapse.bench._face_tex_track_b import (
    _resolve_verified_track_b_files as _resolve_verified_track_b_files,
)
from synapse.bench.face_tex_bench import ALLOWED_FACE_TEX_BENCH_SPDX as ALLOWED_FACE_TEX_BENCH_SPDX
from synapse.bench.face_tex_bench import FaceTexBenchSuiteMode as FaceTexBenchSuiteMode
from synapse.bench.face_tex_bench import FaceTexGatePolicy as FaceTexGatePolicy
from synapse.bench.face_tex_bench import FaceTexVerificationIssue as FaceTexVerificationIssue
from synapse.bench.face_tex_bench import FaceTexVerificationReport as FaceTexVerificationReport
from synapse.bench.face_tex_bench import _sha256_file as _sha256_file
from synapse.bench.face_tex_bench import _validate_safe_relpath as _validate_safe_relpath
from synapse.bench.face_tex_bench import is_dummy_simhash64 as is_dummy_simhash64
from synapse.bench.face_tex_bench import (
    validate_face_tex_legal_tier as validate_face_tex_legal_tier,
)
from synapse.bench.face_tex_rig import EVAL_LIGHT_SUITES as EVAL_LIGHT_SUITES
from synapse.bench.face_tex_rig import FaceBenchmarkBundle as FaceBenchmarkBundle
from synapse.bench.face_tex_rig import FaceCameraRigPreset as FaceCameraRigPreset
from synapse.bench.face_tex_rig import FaceCameraView as FaceCameraView
from synapse.bench.face_tex_rig import FaceRendererBackend as FaceRendererBackend
from synapse.bench.face_tex_rig import SynthesizedHeadGT as SynthesizedHeadGT
from synapse.bench.face_tex_rig import build_face_camera_rig as build_face_camera_rig
from synapse.bench.face_tex_rig import build_frame_hints_from_views as build_frame_hints_from_views
from synapse.bench.face_tex_rig import build_gt_facial_head as build_gt_facial_head
from synapse.bench.face_tex_rig import (
    compute_fitted_mesh_silhouette_iou as compute_fitted_mesh_silhouette_iou,
)
from synapse.bench.face_tex_rig import render_face_benchmark_bundle as render_face_benchmark_bundle
from synapse.bench.face_tex_rig import render_textured_head_view as render_textured_head_view
from synapse.bench.face_tex_rig import shade_head_gbuffer as shade_head_gbuffer
from synapse.errors import AssetNotFoundError as AssetNotFoundError
from synapse.errors import BackendUnavailableError as BackendUnavailableError
from synapse.errors import ContractValidationError as ContractValidationError
from synapse.metrics.face_texture import FaceTexMetricsReport as FaceTexMetricsReport
from synapse.metrics.face_texture import compute_eye_glint_residual as compute_eye_glint_residual
from synapse.metrics.face_texture import (
    compute_face_roi_photometric_metrics as compute_face_roi_photometric_metrics,
)
from synapse.metrics.face_texture import (
    compute_face_tex_pillar_scores as compute_face_tex_pillar_scores,
)
from synapse.metrics.face_texture import (
    compute_fitzpatrick_fairness_spread as compute_fitzpatrick_fairness_spread,
)
from synapse.metrics.face_texture import compute_identity_similarity as compute_identity_similarity
from synapse.metrics.face_texture import (
    compute_light_flip_invariance as compute_light_flip_invariance,
)
from synapse.metrics.face_texture import compute_lpips_feature_proxy as compute_lpips_feature_proxy
from synapse.metrics.face_texture import compute_relight_flip_proxy as compute_relight_flip_proxy
from synapse.metrics.face_texture import (
    compute_skin_physical_plausibility as compute_skin_physical_plausibility,
)
from synapse.metrics.face_texture import compute_specular_leak_ratio as compute_specular_leak_ratio
from synapse.metrics.face_texture import (
    compute_sss_backlight_consistency as compute_sss_backlight_consistency,
)
from synapse.metrics.face_texture import (
    compute_uv_channel_gt_metrics as compute_uv_channel_gt_metrics,
)
from synapse.metrics.face_texture import (
    compute_uv_seam_discontinuity as compute_uv_seam_discontinuity,
)
from synapse.metrics.face_texture import compute_wrinkle_correlation as compute_wrinkle_correlation
from synapse.recon.face_tex.delight_pbr import (
    build_prior_dynamic_wrinkles as build_prior_dynamic_wrinkles,
)
from synapse.recon.face_tex.delight_pbr import (
    complete_occluded_uv_classical as complete_occluded_uv_classical,
)
from synapse.recon.face_tex.delight_pbr import (
    decompose_skin_pbr_classical as decompose_skin_pbr_classical,
)
from synapse.recon.face_tex.delight_pbr import (
    delight_facial_uv_analytical as delight_facial_uv_analytical,
)
from synapse.recon.face_tex.delight_pbr import extract_eye_iris_subpack as extract_eye_iris_subpack
from synapse.recon.face_tex.delight_pbr import (
    extract_video_dynamic_wrinkles as extract_video_dynamic_wrinkles,
)
from synapse.recon.face_tex.fitting import (
    select_fitting_backend_for_config as select_fitting_backend_for_config,
)
from synapse.recon.face_tex.ingest import FrameHint as FrameHint
from synapse.recon.face_tex.ingest import ingest_facial_inputs as ingest_facial_inputs
from synapse.recon.face_tex.packager import dilate_uv_gutter as dilate_uv_gutter
from synapse.recon.face_tex.packager import transfer_facial_pbr_pack as transfer_facial_pbr_pack
from synapse.recon.face_tex.packager import validate_facial_pbr_pack as validate_facial_pbr_pack
from synapse.recon.face_tex.schemas import FACE_TEX_RECIPE_SPECS as FACE_TEX_RECIPE_SPECS
from synapse.recon.face_tex.schemas import CanonicalUVSpace as CanonicalUVSpace
from synapse.recon.face_tex.schemas import DynamicWrinkleBank as DynamicWrinkleBank
from synapse.recon.face_tex.schemas import FaceInputModality as FaceInputModality
from synapse.recon.face_tex.schemas import FaceTexConfig as FaceTexConfig
from synapse.recon.face_tex.schemas import FaceTexRecipe as FaceTexRecipe
from synapse.recon.face_tex.schemas import FacialPBRPack as FacialPBRPack
from synapse.recon.face_tex.topology import UVTransferLUT as UVTransferLUT
from synapse.recon.face_tex.topology import (
    build_anatomical_region_masks as build_anatomical_region_masks,
)
from synapse.recon.face_tex.topology import (
    build_canonical_head_template as build_canonical_head_template,
)
from synapse.recon.face_tex.topology import build_uv_transfer_lut as build_uv_transfer_lut
from synapse.recon.face_tex.topology import (
    transfer_scalar_or_color_map as transfer_scalar_or_color_map,
)
from synapse.recon.face_tex.topology import (
    transfer_tangent_normal_map as transfer_tangent_normal_map,
)
from synapse.recon.face_tex.uv_bake import bake_multiview_facial_uv as bake_multiview_facial_uv
from synapse.recon.face_tex.uv_bake import rasterize_uv_geometry as rasterize_uv_geometry
from synapse.recon.face_tex.uv_bake import super_resolve_video_uv as super_resolve_video_uv
from synapse.style.aces_color import srgb_to_linear as srgb_to_linear
