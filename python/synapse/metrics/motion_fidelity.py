"""Motion fidelity & multi-person metrics facade (decomposed in PR-M95-03)."""

from __future__ import annotations

from synapse.metrics._motion_fidelity_core import (
    SMPL22_REGION_INDICES as SMPL22_REGION_INDICES,
)
from synapse.metrics._motion_fidelity_core import (
    MotionFidelityReport as MotionFidelityReport,
)
from synapse.metrics._motion_fidelity_core import (
    _as_so3_matrices as _as_so3_matrices,
)
from synapse.metrics._motion_fidelity_core import (
    _kabsch_rotation as _kabsch_rotation,
)
from synapse.metrics._motion_fidelity_core import (
    _project_so3 as _project_so3,
)
from synapse.metrics._motion_fidelity_core import (
    _safe_pearson as _safe_pearson,
)
from synapse.metrics._motion_fidelity_core import (
    _so3_geodesic_angles_deg as _so3_geodesic_angles_deg,
)
from synapse.metrics._motion_fidelity_core import (
    compute_fk_global_rotations as compute_fk_global_rotations,
)
from synapse.metrics._motion_fidelity_core import (
    compute_gait_phase_correlation as compute_gait_phase_correlation,
)
from synapse.metrics._motion_fidelity_core import (
    compute_joint_geodesic_error_deg as compute_joint_geodesic_error_deg,
)
from synapse.metrics._motion_fidelity_core import (
    compute_motion_matrix_rotation_errors as compute_motion_matrix_rotation_errors,
)
from synapse.metrics._motion_fidelity_core import (
    compute_mpjpe_and_pa_mpjpe as compute_mpjpe_and_pa_mpjpe,
)
from synapse.metrics._motion_fidelity_core import (
    compute_mpjpe_pelvis_rigid as compute_mpjpe_pelvis_rigid,
)
from synapse.metrics._motion_fidelity_core import (
    compute_per_region_pa_mpjpe as compute_per_region_pa_mpjpe,
)
from synapse.metrics._motion_fidelity_core import (
    compute_reprojection_pck as compute_reprojection_pck,
)
from synapse.metrics._motion_fidelity_core import (
    compute_world_trajectory_errors as compute_world_trajectory_errors,
)
from synapse.metrics._motion_fidelity_core import (
    matrices_to_quats_xyzw as matrices_to_quats_xyzw,
)
from synapse.metrics._motion_fidelity_core import (
    project_joints_to_2d as project_joints_to_2d,
)
from synapse.metrics._motion_fidelity_core import (
    quats_xyzw_to_matrices as quats_xyzw_to_matrices,
)
from synapse.metrics._motion_fidelity_eval import (
    MultiPersonFidelityReport as MultiPersonFidelityReport,
)
from synapse.metrics._motion_fidelity_eval import (
    MultiPersonTrackMetrics as MultiPersonTrackMetrics,
)
from synapse.metrics._motion_fidelity_eval import (
    _hungarian_min_assignment as _hungarian_min_assignment,
)
from synapse.metrics._motion_fidelity_eval import (
    check_retarget_orientation_sanity as check_retarget_orientation_sanity,
)
from synapse.metrics._motion_fidelity_eval import (
    compute_acceleration_jitter as compute_acceleration_jitter,
)
from synapse.metrics._motion_fidelity_eval import (
    compute_cross_renderer_parity as compute_cross_renderer_parity,
)
from synapse.metrics._motion_fidelity_eval import (
    compute_motion_composite_score as compute_motion_composite_score,
)
from synapse.metrics._motion_fidelity_eval import (
    compute_swing_lift_preservation as compute_swing_lift_preservation,
)
from synapse.metrics._motion_fidelity_eval import (
    evaluate_motion_fidelity as evaluate_motion_fidelity,
)
from synapse.metrics._motion_fidelity_multi import (
    evaluate_multi_person_fidelity as evaluate_multi_person_fidelity,
)
from synapse.metrics._motion_fidelity_multi import (
    match_multi_person_tracks as match_multi_person_tracks,
)
from synapse.metrics.dynamic_4d import (
    compute_dynamic_cloth_penetration_mm as compute_dynamic_cloth_penetration_mm,
)
from synapse.metrics.dynamic_4d import (
    compute_dynamic_cloth_penetration_stats as compute_dynamic_cloth_penetration_stats,
)
from synapse.metrics.dynamic_4d import (
    compute_hair_temporal_flicker_score as compute_hair_temporal_flicker_score,
)
from synapse.metrics.dynamic_4d import (
    compute_multi_subject_clearance_err_mm as compute_multi_subject_clearance_err_mm,
)
from synapse.metrics.dynamic_4d import (
    compute_viseme_jaw_consistency as compute_viseme_jaw_consistency,
)
