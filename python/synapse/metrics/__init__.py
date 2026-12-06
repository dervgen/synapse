"""synapse.metrics — Cross-modal temporal, fidelity, image quality, and style metrics.

4-pillar, 16-metric core evaluation suite plus standard image quality metrics
(PSNR, SSIM, CIEDE2000, LPIPS) and 3-tier quality gate profiles.

Pillars:
    temporal          Temporal consistency (warp error, flicker, FVD)
    fgpp_fidelity     FGPP channel fidelity (depth, normals, flow, IoU)
    image_quality     Frame/multi-view perceptual quality (PSNR, SSIM, CIEDE2000, LPIPS)
    roundtrip         Roundtrip geometry & appearance (Chamfer, F-score,
                      volume, skeleton, albedo)
    style_consistency Style alignment (border ring, light, tone, histogram)
    profiles          3-tier gate profiles and evaluation logic
"""

from __future__ import annotations

from synapse.metrics.attribution import (
    TriDomainAttributionResult,
    TriDomainTrack,
    attribute_tridomain_failure_to_track,
    compute_delta_attribution,
)
from synapse.metrics.edge_flow import (
    compute_edge_flow_cosine,
    compute_surface_reconstruction_metrics,
    evaluate_quad_flow_metrics,
)
from synapse.metrics.fgpp_fidelity import (
    depth_rmse_m,
    flow_endpoint_error_px,
    normal_angular_error_deg,
    scale_invariant_depth_error,
    silhouette_iou,
)
from synapse.metrics.image_quality import (
    ciede2000,
    compare_hdr_frames,
    error_heatmap,
    flip_error,
    lpips,
    psnr_db,
    ssim,
    tiled_psnr,
    validate_output_non_degenerate,
)
from synapse.metrics.motion_fidelity import (
    MotionFidelityReport,
    compute_acceleration_jitter,
    compute_cross_renderer_parity,
    compute_mpjpe_and_pa_mpjpe,
    compute_reprojection_pck,
    evaluate_motion_fidelity,
    project_joints_to_2d,
)
from synapse.metrics.perceptual import (
    dino_cosine_sim,
    identity_embedding_sim,
    lpips_vgg,
    patch_lpips,
)
from synapse.metrics.profiles import (
    METRIC_ALIASES,
    RSI_PROMOTION,
    RSI_PROMOTION_TARGET,
    TRACK_A_ASSET,
    TRACK_B_VIDEO,
    GateProfileName,
    GateVerdict,
    GateViolation,
    evaluate_gate,
    evaluate_metrics_gate,
    get_profile_thresholds,
)
from synapse.metrics.rigging import (
    bake_static_posed_mesh,
    canonicalize_humanoid_bone_name,
    evaluate_skeleton_metrics,
    evaluate_skin_weight_metrics,
    evaluate_stress_pose_metrics,
    run_anima_rig_eval,
)
from synapse.metrics.roundtrip import (
    add_s_norm,
    albedo_delta_e00,
    bone_length_drift_pct,
    chamfer_mm,
    f_score_1mm,
    f_score_5mm,
    foot_sliding_cm,
    hausdorff_mm,
    reprojection_error_px,
    volume_breathing_pct,
    watertight_pct,
)
from synapse.metrics.style_consistency import (
    border_ring_ciede2000,
    histogram_intersection,
    light_dir_error_deg,
    tone_curve_rmse,
)
from synapse.metrics.temporal import (
    FVDResult,
    compute_fvd_from_videos,
    flicker_score,
    fvd_feature_distance,
    temporal_warp_error,
)

__all__ = [
    # profiles
    "GateProfileName",
    "GateVerdict",
    "GateViolation",
    "METRIC_ALIASES",
    "TRACK_B_VIDEO",
    "TRACK_A_ASSET",
    "RSI_PROMOTION",
    "RSI_PROMOTION_TARGET",
    "evaluate_gate",
    "evaluate_metrics_gate",
    "get_profile_thresholds",
    # temporal
    "temporal_warp_error",
    "flicker_score",
    "fvd_feature_distance",
    "FVDResult",
    "compute_fvd_from_videos",
    # fgpp_fidelity
    "depth_rmse_m",
    "scale_invariant_depth_error",
    "normal_angular_error_deg",
    "flow_endpoint_error_px",
    "silhouette_iou",
    # image_quality
    "psnr_db",
    "ssim",
    "ciede2000",
    "lpips",
    "flip_error",
    "tiled_psnr",
    "error_heatmap",
    "compare_hdr_frames",
    "validate_output_non_degenerate",
    # roundtrip
    "add_s_norm",
    "chamfer_mm",
    "f_score_1mm",
    "f_score_5mm",
    "hausdorff_mm",
    "watertight_pct",
    "volume_breathing_pct",
    "foot_sliding_cm",
    "bone_length_drift_pct",
    "albedo_delta_e00",
    "reprojection_error_px",
    # perceptual
    "dino_cosine_sim",
    "identity_embedding_sim",
    "lpips_vgg",
    "patch_lpips",
    # style_consistency
    "border_ring_ciede2000",
    "histogram_intersection",
    "light_dir_error_deg",
    "tone_curve_rmse",
    # attribution (PLAN-0160 PR-160-10)
    "TriDomainAttributionResult",
    "TriDomainTrack",
    "attribute_tridomain_failure_to_track",
    "compute_delta_attribution",
    # edge_flow (PLAN-0141 PR-141-05)
    "compute_edge_flow_cosine",
    "evaluate_quad_flow_metrics",
    "compute_surface_reconstruction_metrics",
    # rigging (PLAN-0141 PR-141-05)
    "canonicalize_humanoid_bone_name",
    "evaluate_skeleton_metrics",
    "evaluate_skin_weight_metrics",
    "evaluate_stress_pose_metrics",
    "bake_static_posed_mesh",
    "run_anima_rig_eval",
    # motion_fidelity
    "MotionFidelityReport",
    "compute_acceleration_jitter",
    "compute_cross_renderer_parity",
    "compute_mpjpe_and_pa_mpjpe",
    "compute_reprojection_pck",
    "evaluate_motion_fidelity",
    "project_joints_to_2d",
]
