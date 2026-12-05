"""Unit tests for RFC 0105 / 0106 PR-160-10 Tier-1 Delta & Tri-Domain Failure Attribution."""

from __future__ import annotations

from synapse.metrics import (
    attribute_tridomain_failure_to_track,
    compute_delta_attribution,
)
from synapse.metrics.attribution import compute_delta_attribution as tier1_delta_attr
from synapse.pipeline.recon_e2e_eval import compute_delta_attribution as pipeline_delta_attr


def test_compute_delta_attribution_reexport_identity_and_math() -> None:
    assert compute_delta_attribution is tier1_delta_attr
    assert pipeline_delta_attr is tier1_delta_attr

    res = compute_delta_attribution(
        {"stage2_retopo": 0.90, "stage3_bake": None, "stage4_rig": 0.55},
        {"stage2_retopo": 0.95, "stage3_bake": None, "stage4_rig": 0.85},
    )
    assert res["dominant_bottleneck_stage"] == "stage4_rig"
    assert res["stage_deficits"]["stage3_bake"] is None
    assert res["stage_deficits"]["stage4_rig"] == 0.45
    assert res["oracle_injection_deltas"]["stage4_rig"] == 0.30


def test_distinguishes_topology_caused_vs_weight_caused_skinning_failure() -> None:
    # Scenario 1: Stage 4 rig collapses because a pole sits on the joint & stage2_gt oracle lifts rig by +0.35
    topo_caused = attribute_tridomain_failure_to_track(
        {"stage2_retopo": 0.72, "stage3_bake": 0.88, "stage4_rig": 0.48, "stage5_visual": 0.80},
        oracle_injected_scores={"stage4_rig": 0.83},
        quad_diag_metrics={"pole_on_deform_zone_count": 2.0, "dual_diagonal_diff_p95": 0.14},
    )
    assert topo_caused.target_track == "Track A/B"
    assert topo_caused.root_cause == "topology_caused_skinning_collapse"

    # Scenario 2: Quad topology is super clean, zero poles on joints, but skin weights are corrupted -> Track R
    weight_caused = attribute_tridomain_failure_to_track(
        {"stage2_retopo": 0.93, "stage3_bake": 0.91, "stage4_rig": 0.46, "stage5_visual": 0.85},
        oracle_injected_scores={"stage4_rig": 0.48},
        quad_diag_metrics={
            "quad_score_total": 0.93,
            "pole_on_deform_zone_count": 0.0,
            "spiral_ring_count": 0.0,
            "dual_diagonal_diff_p95": 0.02,
        },
        rig_metrics={"skin_weight_error": 0.42, "stress_pose_collapse": 0.38},
    )
    assert weight_caused.target_track == "Track R"
    assert weight_caused.root_cause == "skin_weight_or_rig_binding_error"


def test_routes_uv_seam_failure_to_track_u_and_jev_drift_to_track_j() -> None:
    uv_fail = attribute_tridomain_failure_to_track(
        {"stage2_retopo": 0.92, "stage3_bake": 0.52, "stage4_rig": 0.89, "stage5_visual": 0.82},
        uv_metrics={"uv_stretch_p95": 4.2, "uv_seam_bleed": 0.28},
    )
    assert uv_fail.target_track == "Track U"
    assert uv_fail.root_cause == "uv_seam_or_stretch_defect"

    jev_drift = attribute_tridomain_failure_to_track(
        {"stage2_retopo": 0.91, "stage3_bake": 0.90, "stage4_rig": 0.88, "stage5_visual": 0.62},
        jev_metrics={"calibration_ece": 0.09, "critic_disagreement_std": 0.12},
    )
    assert jev_drift.target_track == "Track J"
    assert jev_drift.root_cause == "visual_jev_calibration_or_critic_drift"

    healthy = attribute_tridomain_failure_to_track(
        {"stage2_retopo": 0.95, "stage3_bake": 0.94, "stage4_rig": 0.93, "stage5_visual": 0.92},
        jev_metrics={"calibration_ece": 0.02},
    )
    assert healthy.target_track == "none"
    assert healthy.dominant_stage is None
