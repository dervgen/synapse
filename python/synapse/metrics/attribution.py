"""RFC 0105 / 0106 (PLAN-0160 PR-160-10): Tier-1 Delta & Tri-Domain Failure Attribution.

Sinks pure-math `compute_delta_attribution` from Tier 4 `synapse.pipeline.recon_e2e_eval`
down to Tier 1 `synapse.metrics.attribution` so Tier 2/3 modules (`inspect`, `rl`, `rsi`,
`training`) can invoke delta and tri-domain failure attribution without upward DAG edges
(`R1056-F05` / `tools/import_dag_guard.py`).

Also provides `attribute_tridomain_failure_to_track`, which separates:
- Topology-caused skinning collapse (poles on deformation zone / spirals / dual-diagonal
  asymmetry / high `stage2_gt` oracle lift) -> `"Track A/B"`
- Weight-caused skinning failure (clean quads, bad skin weights/rig binding) -> `"Track R"`
- UV seam / stretch / bake failure -> `"Track U"`
- Visual-JEV calibration / critic drift (`calibration_ece > 0.05`) -> `"Track J"`
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "TriDomainAttributionResult",
    "TriDomainTrack",
    "attribute_tridomain_failure_to_track",
    "compute_delta_attribution",
]

TriDomainTrack = Literal["Track A/B", "Track R", "Track U", "Track J", "none"]


def compute_delta_attribution(
    stage_scores: Mapping[str, float | None],
    oracle_injected_scores: Mapping[str, float | None] | None = None,
) -> dict[str, Any]:
    """Compute per-stage deficit and optional oracle-injection lift for bottleneck attribution."""
    stage_deficits: dict[str, float | None] = {}
    measured: list[tuple[str, float]] = []
    for stage_name, score in stage_scores.items():
        if score is None:
            stage_deficits[stage_name] = None
        else:
            deficit = max(0.0, 1.0 - float(score))
            stage_deficits[stage_name] = round(deficit, 6)
            measured.append((stage_name, deficit))

    dominant: str | None = None
    if measured:
        measured.sort(key=lambda kv: kv[1], reverse=True)
        dominant = measured[0][0] if measured[0][1] > 1e-6 else None

    injection_deltas: dict[str, float | None] | None = None
    if oracle_injected_scores is not None:
        injection_deltas = {}
        for stage_name, base_val in stage_scores.items():
            inj_val = oracle_injected_scores.get(stage_name)
            if base_val is None or inj_val is None:
                injection_deltas[stage_name] = None
            else:
                injection_deltas[stage_name] = round(float(inj_val) - float(base_val), 6)

    return {
        "stage_deficits": stage_deficits,
        "dominant_bottleneck_stage": dominant,
        "oracle_injection_deltas": injection_deltas,
    }


@dataclass(frozen=True)
class TriDomainAttributionResult:
    """Structured routing verdict assigning a tri-domain failure to one RSI training track."""

    target_track: TriDomainTrack
    root_cause: str
    dominant_stage: str | None
    confidence: float
    evidence: dict[str, Any]
    delta_attribution: dict[str, Any]


def attribute_tridomain_failure_to_track(
    stage_scores: Mapping[str, float | None],
    *,
    oracle_injected_scores: Mapping[str, float | None] | None = None,
    quad_diag_metrics: Mapping[str, float] | None = None,
    rig_metrics: Mapping[str, float] | None = None,
    uv_metrics: Mapping[str, float] | None = None,
    jev_metrics: Mapping[str, float] | None = None,
    pass_threshold: float = 0.70,
) -> TriDomainAttributionResult:
    """Attribute a Stage 1->5 failure to Track A/B (Quad), Track R (Rig), Track U (UV), or Track J (Jev).

    Explicitly separates topology-caused skinning collapse (routed to `Track A/B`) from
    skin-weight binding defects on clean quad topology (routed to `Track R`).
    """
    delta = compute_delta_attribution(stage_scores, oracle_injected_scores)
    dominant = delta["dominant_bottleneck_stage"]
    deltas_map: dict[str, float | None] = delta["oracle_injection_deltas"] or {}

    quad_m = dict(quad_diag_metrics or {})
    rig_m = dict(rig_metrics or {})
    uv_m = dict(uv_metrics or {})
    jev_m = dict(jev_metrics or {})

    # Check if Visual-JEV calibration or critic disagreement drifted while physical stages pass.
    phys_scores: list[float] = []
    for k in ("stage1_recon", "stage2_retopo", "stage3_bake", "stage4_rig"):
        val = stage_scores.get(k)
        if val is not None:
            phys_scores.append(float(val))
    phys_all_pass = bool(phys_scores) and all(s >= pass_threshold for s in phys_scores)
    jev_ece = float(jev_m.get("calibration_ece", 0.0))
    jev_disagree = float(jev_m.get("critic_disagreement_std", 0.0))
    if phys_all_pass and (jev_ece > 0.05 or jev_disagree > 0.25):
        return TriDomainAttributionResult(
            target_track="Track J",
            root_cause="visual_jev_calibration_or_critic_drift",
            dominant_stage=dominant or "stage5_visual",
            confidence=0.92,
            evidence={
                "calibration_ece": jev_ece,
                "critic_disagreement_std": jev_disagree,
                "physical_stages_passed": True,
            },
            delta_attribution=delta,
        )

    # Check whether any stage actually failed below pass_threshold or has severe domain violations.
    stage2_sc = stage_scores.get("stage2_retopo")
    stage3_sc = stage_scores.get("stage3_bake")
    stage4_sc = stage_scores.get("stage4_rig")

    topology_defect_signals = (
        float(quad_m.get("pole_on_deform_zone_count", 0.0)) > 0.0
        or float(quad_m.get("spiral_ring_count", 0.0)) > 0.0
        or float(quad_m.get("dual_diagonal_diff_p95", 0.0)) > 0.08
        or ("quad_score_total" in quad_m and float(quad_m["quad_score_total"]) < pass_threshold)
    )
    uv_defect_signals = (
        float(uv_m.get("uv_stretch_p95", 1.0)) > 2.5
        or float(uv_m.get("uv_seam_bleed", 0.0)) > 0.15
        or float(uv_m.get("flipped_uv_ratio", 0.0)) > 0.0
    )
    rig_weight_signals = (
        float(rig_m.get("skin_weight_error", 0.0)) > 0.15
        or float(rig_m.get("bone_length_drift_pct", 0.0)) > 5.0
        or float(rig_m.get("stress_pose_collapse", 0.0)) > 0.25
    )

    # Case A: Stage 4 (Rigging / Stress-Pose) is the dominant failure or failed below threshold.
    if dominant == "stage4_rig" or (stage4_sc is not None and stage4_sc < pass_threshold):
        rig_oracle_lift = deltas_map.get("stage4_rig")
        topo_caused_by_oracle = rig_oracle_lift is not None and rig_oracle_lift >= 0.15
        topo_score_low = stage2_sc is not None and stage2_sc < pass_threshold
        if topo_caused_by_oracle or topology_defect_signals or topo_score_low:
            return TriDomainAttributionResult(
                target_track="Track A/B",
                root_cause="topology_caused_skinning_collapse",
                dominant_stage="stage4_rig",
                confidence=0.90 if topo_caused_by_oracle else 0.84,
                evidence={
                    "stage4_rig_oracle_lift": rig_oracle_lift,
                    "topology_defect_signals": topology_defect_signals,
                    "stage2_retopo_score": stage2_sc,
                    "quad_diag_metrics": quad_m,
                },
                delta_attribution=delta,
            )
        return TriDomainAttributionResult(
            target_track="Track R",
            root_cause="skin_weight_or_rig_binding_error",
            dominant_stage="stage4_rig",
            confidence=0.88 if rig_weight_signals else 0.78,
            evidence={
                "stage4_rig_score": stage4_sc,
                "stage2_retopo_score": stage2_sc,
                "rig_metrics": rig_m,
            },
            delta_attribution=delta,
        )

    # Case B: Stage 3 (UV / Bake) dominates or exhibits UV seam/stretch failure.
    if (
        dominant == "stage3_bake"
        or (stage3_sc is not None and stage3_sc < pass_threshold)
        or uv_defect_signals
    ):
        return TriDomainAttributionResult(
            target_track="Track U",
            root_cause="uv_seam_or_stretch_defect",
            dominant_stage="stage3_bake",
            confidence=0.86,
            evidence={
                "stage3_bake_score": stage3_sc,
                "uv_metrics": uv_m,
            },
            delta_attribution=delta,
        )

    # Case C: Stage 2 (Retopo / EdgeFlow) dominates or topology signals fail.
    if (
        dominant == "stage2_retopo"
        or (stage2_sc is not None and stage2_sc < pass_threshold)
        or topology_defect_signals
    ):
        return TriDomainAttributionResult(
            target_track="Track A/B",
            root_cause="quad_topology_or_edge_flow_defect",
            dominant_stage="stage2_retopo",
            confidence=0.88,
            evidence={
                "stage2_retopo_score": stage2_sc,
                "quad_diag_metrics": quad_m,
            },
            delta_attribution=delta,
        )

    # Case D: Stage 5 Visual fails while physical stages pass -> Track J / visual appearance.
    stage5_sc = stage_scores.get("stage5_visual")
    if dominant == "stage5_visual" and stage5_sc is not None and stage5_sc < pass_threshold:
        return TriDomainAttributionResult(
            target_track="Track J",
            root_cause="visual_appearance_or_critic_defect",
            dominant_stage="stage5_visual",
            confidence=0.80,
            evidence={"stage5_visual_score": stage5_sc, "jev_metrics": jev_m},
            delta_attribution=delta,
        )

    # Case E: Healthy across all measured stages.
    return TriDomainAttributionResult(
        target_track="none",
        root_cause="all_measured_stages_healthy",
        dominant_stage=None,
        confidence=1.0,
        evidence={"measured_stage_count": sum(1 for v in stage_scores.values() if v is not None)},
        delta_attribution=delta,
    )
