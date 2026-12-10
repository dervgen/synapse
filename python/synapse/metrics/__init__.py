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
from synapse.metrics.blueprint_fidelity import (
    BlueprintFidelityScorecard,
    compute_blueprint_fidelity_metrics,
    compute_finger_separation_score,
    compute_ortho_silhouette_iou,
    compute_slice_section_iou,
    rasterize_mesh_ortho_mask,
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
    SMPL22_REGION_INDICES,
    MotionFidelityReport,
    MultiPersonFidelityReport,
    MultiPersonTrackMetrics,
    check_retarget_orientation_sanity,
    compute_acceleration_jitter,
    compute_cross_renderer_parity,
    compute_fk_global_rotations,
    compute_gait_phase_correlation,
    compute_joint_geodesic_error_deg,
    compute_motion_composite_score,
    compute_motion_matrix_rotation_errors,
    compute_mpjpe_and_pa_mpjpe,
    compute_mpjpe_pelvis_rigid,
    compute_per_region_pa_mpjpe,
    compute_reprojection_pck,
    compute_swing_lift_preservation,
    compute_world_trajectory_errors,
    evaluate_motion_fidelity,
    evaluate_multi_person_fidelity,
    match_multi_person_tracks,
    matrices_to_quats_xyzw,
    project_joints_to_2d,
    quats_xyzw_to_matrices,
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
    "METRIC_ALIASES",
    "RSI_PROMOTION",
    "RSI_PROMOTION_TARGET",
    # motion_fidelity
    "SMPL22_REGION_INDICES",
    "TRACK_A_ASSET",
    "TRACK_B_VIDEO",
    "BlueprintFidelityScorecard",
    "FVDResult",
    # profiles
    "GateProfileName",
    "GateVerdict",
    "GateViolation",
    "MotionFidelityReport",
    "MultiPersonFidelityReport",
    "MultiPersonTrackMetrics",
    # attribution (PLAN-0160 PR-160-10)
    "TriDomainAttributionResult",
    "TriDomainTrack",
    # roundtrip
    "add_s_norm",
    "albedo_delta_e00",
    "attribute_tridomain_failure_to_track",
    "bake_static_posed_mesh",
    "bone_length_drift_pct",
    # style_consistency
    "border_ring_ciede2000",
    # rigging (PLAN-0141 PR-141-05)
    "canonicalize_humanoid_bone_name",
    "chamfer_mm",
    "check_retarget_orientation_sanity",
    "ciede2000",
    "compare_hdr_frames",
    "compute_acceleration_jitter",
    "compute_blueprint_fidelity_metrics",
    "compute_cross_renderer_parity",
    "compute_delta_attribution",
    # edge_flow (PLAN-0141 PR-141-05)
    "compute_edge_flow_cosine",
    "compute_finger_separation_score",
    "compute_fk_global_rotations",
    "compute_fvd_from_videos",
    "compute_gait_phase_correlation",
    "compute_joint_geodesic_error_deg",
    "compute_motion_composite_score",
    "compute_motion_matrix_rotation_errors",
    "compute_mpjpe_and_pa_mpjpe",
    "compute_mpjpe_pelvis_rigid",
    "compute_ortho_silhouette_iou",
    "compute_per_region_pa_mpjpe",
    "compute_reprojection_pck",
    "compute_slice_section_iou",
    "compute_surface_reconstruction_metrics",
    "compute_swing_lift_preservation",
    "compute_world_trajectory_errors",
    # fgpp_fidelity
    "depth_rmse_m",
    # perceptual
    "dino_cosine_sim",
    "error_heatmap",
    "evaluate_gate",
    "evaluate_metrics_gate",
    "evaluate_motion_fidelity",
    "evaluate_multi_person_fidelity",
    "evaluate_quad_flow_metrics",
    "evaluate_skeleton_metrics",
    "evaluate_skin_weight_metrics",
    "evaluate_stress_pose_metrics",
    "f_score_1mm",
    "f_score_5mm",
    "flicker_score",
    "flip_error",
    "flow_endpoint_error_px",
    "foot_sliding_cm",
    "fvd_feature_distance",
    "get_profile_thresholds",
    "hausdorff_mm",
    "histogram_intersection",
    "identity_embedding_sim",
    "light_dir_error_deg",
    "lpips",
    "lpips_vgg",
    "match_multi_person_tracks",
    "matrices_to_quats_xyzw",
    "normal_angular_error_deg",
    "patch_lpips",
    "project_joints_to_2d",
    # image_quality
    "psnr_db",
    "quats_xyzw_to_matrices",
    "rasterize_mesh_ortho_mask",
    "reprojection_error_px",
    "run_anima_rig_eval",
    "scale_invariant_depth_error",
    "silhouette_iou",
    "ssim",
    # temporal
    "temporal_warp_error",
    "tiled_psnr",
    "tone_curve_rmse",
    "validate_output_non_degenerate",
    "volume_breathing_pct",
    "watertight_pct",
]
