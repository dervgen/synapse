"""Offline-vs-HTTP Serving parity & CUDA VRAM LRU suite (sunk from scripts/ in PR-M95-05)."""

from __future__ import annotations

from dervgen_serving._parity.part_1 import (
    _EXACT_MATCH_PSNR_DB as _EXACT_MATCH_PSNR_DB,
)
from dervgen_serving._parity.part_1 import (
    DIFFUSION_RENDERER_MIN_PSNR_DB as DIFFUSION_RENDERER_MIN_PSNR_DB,
)
from dervgen_serving._parity.part_1 import (
    DINOV2_MIN_COSINE as DINOV2_MIN_COSINE,
)
from dervgen_serving._parity.part_1 import (
    MOTION_MAX_ERROR_RAD as MOTION_MAX_ERROR_RAD,
)
from dervgen_serving._parity.part_1 import (
    PARITY_SERVICE_SPECS as PARITY_SERVICE_SPECS,
)
from dervgen_serving._parity.part_1 import (
    PARITY_SPEC_BY_ID as PARITY_SPEC_BY_ID,
)
from dervgen_serving._parity.part_1 import (
    REPO_ROOT as REPO_ROOT,
)
from dervgen_serving._parity.part_1 import (
    REQUIRED_AOV_CHANNELS as REQUIRED_AOV_CHANNELS,
)
from dervgen_serving._parity.part_1 import (
    SAM2_MIN_IOU as SAM2_MIN_IOU,
)
from dervgen_serving._parity.part_1 import (
    TRELLIS2_MAX_CHAMFER_M as TRELLIS2_MAX_CHAMFER_M,
)
from dervgen_serving._parity.part_1 import (
    TRELLIS2_MAX_CHAMFER_MM as TRELLIS2_MAX_CHAMFER_MM,
)
from dervgen_serving._parity.part_1 import (
    TRELLIS2_MAX_VERTEX_REL_DELTA as TRELLIS2_MAX_VERTEX_REL_DELTA,
)
from dervgen_serving._parity.part_1 import (
    VRAM_MAX_DRIFT_MIB as VRAM_MAX_DRIFT_MIB,
)
from dervgen_serving._parity.part_1 import (
    AovParityResult as AovParityResult,
)
from dervgen_serving._parity.part_1 import (
    EmbeddingParityResult as EmbeddingParityResult,
)
from dervgen_serving._parity.part_1 import (
    MaskParityResult as MaskParityResult,
)
from dervgen_serving._parity.part_1 import (
    MeshParityResult as MeshParityResult,
)
from dervgen_serving._parity.part_1 import (
    MotionParityResult as MotionParityResult,
)
from dervgen_serving._parity.part_1 import (
    ParityServiceSpec as ParityServiceSpec,
)
from dervgen_serving._parity.part_1 import (
    VramLeakEvaluation as VramLeakEvaluation,
)
from dervgen_serving._parity.part_1 import (
    _aov_data_range as _aov_data_range,
)
from dervgen_serving._parity.part_1 import (
    _axis_angle_to_rotmat as _axis_angle_to_rotmat,
)
from dervgen_serving._parity.part_1 import (
    _binarize_mask as _binarize_mask,
)
from dervgen_serving._parity.part_1 import (
    _joint_rotation_errors_rad as _joint_rotation_errors_rad,
)
from dervgen_serving._parity.part_1 import (
    _lookup_aov as _lookup_aov,
)
from dervgen_serving._parity.part_1 import (
    _nearest_neighbor_distances as _nearest_neighbor_distances,
)
from dervgen_serving._parity.part_1 import (
    _so3_geodesic_angle_rad as _so3_geodesic_angle_rad,
)
from dervgen_serving._parity.part_1 import (
    compute_aov_psnr_db as compute_aov_psnr_db,
)
from dervgen_serving._parity.part_1 import (
    compute_cosine_similarity as compute_cosine_similarity,
)
from dervgen_serving._parity.part_1 import (
    compute_mask_iou as compute_mask_iou,
)
from dervgen_serving._parity.part_1 import (
    compute_mesh_parity_metrics as compute_mesh_parity_metrics,
)
from dervgen_serving._parity.part_2 import (
    _CUDA_OOM_INDICATORS as _CUDA_OOM_INDICATORS,
)
from dervgen_serving._parity.part_2 import (
    LoopbackServerHandle as LoopbackServerHandle,
)
from dervgen_serving._parity.part_2 import (
    _assert_non_mock_http_response as _assert_non_mock_http_response,
)
from dervgen_serving._parity.part_2 import (
    _extract_motion_parity_components as _extract_motion_parity_components,
)
from dervgen_serving._parity.part_2 import (
    _is_cuda_oom_http_error as _is_cuda_oom_http_error,
)
from dervgen_serving._parity.part_2 import (
    _make_probe_rgb_frame as _make_probe_rgb_frame,
)
from dervgen_serving._parity.part_2 import (
    _make_probe_video_clip as _make_probe_video_clip,
)
from dervgen_serving._parity.part_2 import (
    _run_real_sam2_parity as _run_real_sam2_parity,
)
from dervgen_serving._parity.part_2 import (
    _seed_everything as _seed_everything,
)
from dervgen_serving._parity.part_2 import (
    compute_motion_parity_error as compute_motion_parity_error,
)
from dervgen_serving._parity.part_2 import (
    evaluate_vram_leak_drift as evaluate_vram_leak_drift,
)
from dervgen_serving._parity.part_2 import (
    http_get_json as http_get_json,
)
from dervgen_serving._parity.part_2 import (
    http_post_json as http_post_json,
)
from dervgen_serving._parity.part_2 import (
    pick_free_port as pick_free_port,
)
from dervgen_serving._parity.part_2 import (
    probe_cuda_runtime as probe_cuda_runtime,
)
from dervgen_serving._parity.part_2 import (
    run_loopback_serving_server as run_loopback_serving_server,
)
from dervgen_serving._parity.part_3 import (
    _drain_unpinned_vram_slots as _drain_unpinned_vram_slots,
)
from dervgen_serving._parity.part_3 import (
    _resolve_active_service_from_candidates as _resolve_active_service_from_candidates,
)
from dervgen_serving._parity.part_3 import (
    _run_real_diffusion_renderer_parity as _run_real_diffusion_renderer_parity,
)
from dervgen_serving._parity.part_3 import (
    _run_real_dinov2_parity as _run_real_dinov2_parity,
)
from dervgen_serving._parity.part_3 import (
    _run_real_motion_parity as _run_real_motion_parity,
)
from dervgen_serving._parity.part_3 import (
    _run_real_trellis2_parity as _run_real_trellis2_parity,
)
from dervgen_serving._parity.part_3 import (
    run_cuda_vram_lru_stress as run_cuda_vram_lru_stress,
)
from dervgen_serving._parity.part_4 import (
    _build_arg_parser as _build_arg_parser,
)
from dervgen_serving._parity.part_4 import (
    _run_dry_run_suite as _run_dry_run_suite,
)
from dervgen_serving._parity.part_4 import (
    _sanitize_json_value as _sanitize_json_value,
)
from dervgen_serving._parity.part_4 import (
    _write_report_file as _write_report_file,
)
from dervgen_serving._parity.part_4 import (
    main as main,
)
from dervgen_serving._parity.part_4 import (
    run_serving_parity_suite as run_serving_parity_suite,
)
