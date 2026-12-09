"""Phase 3-4 Five-Route Transactional Orchestrator & Domain Gate Evaluator (RFC 0124 v1.3).

Implements ``DESIGN-0124-03 §1-3`` and ``PLAN-0192 PR-192-12``:
- ``OmniMorphController`` state machine with deterministic exit codes ``0/10/20/30/40/50``
- Five-route dispatch (``M1-A``, ``M1-B``, ``M1-C``, ``M1-D``, ``M2``) with automatic escalation
  guarded by ``NEG-124-07`` (strictly blocks ``M2`` when AI defect confidence is ``0.0``)
- Transactional execution adapter (``ForgeKitRouteExecutor`` protocol + deterministic in-process
  ``SimulatedForgeKitExecutor``) enforcing ``DualLevelFreezeContract``, ``<= 2`` active domain
  profiles per phase (``<= 3`` LRU), and zero net-new MCP tools (``157`` manifest cap)
- Tier 0 (topology/anatomy/dual-wall/hand/foot/hair ``isOpenSurface``) -> Tier 1 (silhouette IoU,
  ``r_true(y)``, pose-bracketed 3-view ID, visible BA, AU decoupling, dual-domain freeze silence)
  -> Tier 2 (``caelum-core`` ``SimCachePin`` + ``thin_walled=false`` + ``medium_priority`` +
  ``B=256`` microsurface + non-overriding ``FaceJevCritic``)
- Circuit breakers (``NEG-124-05``): ``max_iterations <= 8``, ``max_wall_clock_sec <= 900.0``,
  and rollback/abort after 2 consecutive non-improving iterations -> ``ExitCode 40``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from synapse.morph._controller_gates import (
    FORGEKIT_MANIFEST_TOOL_COUNT,
    MAX_ACTIVE_DOMAIN_PROFILES,
    DomainEvalProfile,
    DualLevelFreezeContract,
    MorphDomainGateReport,
    Tier0AnatomyReport,
    Tier2OpticalReport,
    TxStepOutcome,
    _compute_primary_metric_score,
)
from synapse.morph.schemas import (
    NormalizedTargetPack,
    SpatialDiffHotspot,
    TopologySwitchHint,
)


def evaluate_domain_gates(
    profile: DomainEvalProfile,
    *,
    pack: NormalizedTargetPack,
    outcome: TxStepOutcome,
    freeze_contract: DualLevelFreezeContract,
    allow_preview_tier2: bool = False,
) -> MorphDomainGateReport:
    """Evaluate Tier 0, Tier 1, and Tier 2 gates (``G124-01..12`` & ``NEG-124-01..10``)."""
    t0_viol: list[str] = []
    t1_viol: list[str] = []
    t2_viol: list[str] = []
    redlines: list[str] = []
    gates: dict[str, bool] = {}

    t0 = outcome.tier0
    t2 = outcome.tier2
    verdict = outcome.diff_verdict
    report = verdict.report

    # ---- Global negative redlines & G124-06 / G124-12 ----
    if outcome.raw_rgb_uncalibrated_bypass:
        t0_viol.append("NEG-124-01: uncalibrated raw RGB bypass attempted")
        redlines.append("NEG-124-01")

    if outcome.vlm_override_attempted:
        t0_viol.append("NEG-124-03: VLM attempted to bypass Tier 0 physics/anatomy gate")
        redlines.append("NEG-124-03")

    if outcome.frozen_scope_violated:
        t0_viol.append(
            f"NEG-124-08: DualLevelFreezeContract path lock violated "
            f"({outcome.frozen_scope_violation_path or 'unknown_scope'})"
        )
        redlines.append("NEG-124-08")

    g124_06_ok = True
    if not outcome.command_group_reversible:
        t0_viol.append("G124-06: CommandGroupIR transaction is not reversible")
        g124_06_ok = False
    if outcome.manifest_tool_count != FORGEKIT_MANIFEST_TOOL_COUNT:
        t0_viol.append(
            f"G124-06 / NEG-124-08: forgekit manifest tool count={outcome.manifest_tool_count} "
            f"!= {FORGEKIT_MANIFEST_TOOL_COUNT}"
        )
        redlines.append("NEG-124-08")
        g124_06_ok = False
    if len(outcome.active_profiles) > MAX_ACTIVE_DOMAIN_PROFILES:
        t0_viol.append(
            f"G124-06: active domain profiles={len(outcome.active_profiles)} > "
            f"{MAX_ACTIVE_DOMAIN_PROFILES}"
        )
        g124_06_ok = False
    if outcome.frozen_scope_violated:
        g124_06_ok = False
    gates["G124-06"] = g124_06_ok

    g124_12_ok = (len(pack.region_confidences) > 0) and (not pack.abort_recommended)
    if not g124_12_ok:
        t1_viol.append("G124-12: ReferenceSanitizer ConfidenceMap missing or abort recommended")
    gates["G124-12"] = g124_12_ok

    # ---- Tier 0: Domain topology, dual-wall, and anatomy ----
    if t0.degenerate_face_count > 0:
        t0_viol.append(f"degenerate_face_count={t0.degenerate_face_count} > 0")
    if t0.isolated_vertex_count > 0:
        t0_viol.append(f"isolated_vertex_count={t0.isolated_vertex_count} > 0")
    if t0.negative_jacobian_count > 0:
        t0_viol.append(f"negative_jacobian_count={t0.negative_jacobian_count} > 0")

    if profile == "character_hair":
        # NEG-124-09: Exempt valid open Hair Cards / CurveGroomIR from closed watertight check
        if not t0.is_manifold and not t0.is_open_surface:
            t0_viol.append("non_manifold mesh without is_open_surface=True exemption")
    elif not t0.is_manifold:
        t0_viol.append("is_manifold=False (watertight manifold required)")

    if profile in ("glassware", "rigid_prop"):
        g124_01_ok = (
            t0.is_manifold
            and t0.degenerate_face_count == 0
            and t0.isolated_vertex_count == 0
            and t0.negative_jacobian_count == 0
        )
        if t0.min_dual_wall_clearance_mm is not None and t0.min_dual_wall_clearance_mm < 1.2:
            t0_viol.append(
                f"G124-01: min_dual_wall_clearance_mm={t0.min_dual_wall_clearance_mm:.3f} < 1.2"
            )
            g124_01_ok = False
        if not t0.monotonic_profile_warp_valid:
            t0_viol.append(
                "NEG-124-04: non-monotonic profile_warp targetYNorm rejected (g'(y)<0.15)"
            )
            redlines.append("NEG-124-04")
            g124_01_ok = False
        if t0.unconstrained_axisymmetric_sculpt:
            t0_viol.append("NEG-124-04: unconstrained asymmetric sculpt on axisymmetric asset")
            redlines.append("NEG-124-04")
            g124_01_ok = False
        gates["G124-01"] = g124_01_ok

    elif profile == "character_face":
        g124_07_ok = True
        if t0.loop_guard_5pole_count > 0:
            t0_viol.append(f"G124-07: loop_guard_5pole_count={t0.loop_guard_5pole_count} > 0")
            g124_07_ok = False
        if t0.quad_ratio < 0.92:
            t0_viol.append(f"G124-07: quad_ratio={t0.quad_ratio:.3f} < 0.92")
            g124_07_ok = False
        if t0.cornea_clearance_mm is not None and not (0.10 <= t0.cornea_clearance_mm <= 0.30):
            t0_viol.append(
                f"G124-07: cornea_clearance_mm={t0.cornea_clearance_mm:.3f} outside [0.10, 0.30]"
            )
            g124_07_ok = False
        if t0.oral_cavity_leak_count > 0:
            t0_viol.append(f"G124-07: oral_cavity_leak_count={t0.oral_cavity_leak_count} > 0")
            g124_07_ok = False
        gates["G124-07"] = g124_07_ok

    elif profile == "character_hand":
        g124_09_ok = True
        if t0.finger_count is not None and t0.finger_count != 5:
            t0_viol.append(f"G124-09 / NEG-124-07: finger_count={t0.finger_count} != 5")
            redlines.append("NEG-124-07")
            g124_09_ok = False
        if not t0.hand_chirality_valid:
            t0_viol.append("G124-09 / NEG-124-07: invalid 3D palm chirality")
            redlines.append("NEG-124-07")
            g124_09_ok = False
        if t0.inter_finger_clearance_mm is not None and t0.inter_finger_clearance_mm < 1.2:
            t0_viol.append(
                f"G124-09: inter_finger_clearance_mm={t0.inter_finger_clearance_mm:.3f} < 1.2"
            )
            g124_09_ok = False
        if t0.nail_pin_floating_count > 0:
            t0_viol.append(f"G124-09: nail_pin_floating_count={t0.nail_pin_floating_count} > 0")
            g124_09_ok = False
        gates["G124-09"] = g124_09_ok

    elif profile == "character_foot":
        g124_10_ok = True
        if (
            t0.foot_three_point_ground_err_mm is not None
            and t0.foot_three_point_ground_err_mm >= 1.0
        ):
            t0_viol.append(
                f"G124-10: foot_three_point_ground_err_mm="
                f"{t0.foot_three_point_ground_err_mm:.3f} >= 1.0"
            )
            g124_10_ok = False
        if t0.toe_clearance_mm is not None and t0.toe_clearance_mm <= 0.8:
            t0_viol.append(f"G124-10: toe_clearance_mm={t0.toe_clearance_mm:.3f} <= 0.8")
            g124_10_ok = False
        if t0.shoe_last_clearance_mm is not None and t0.shoe_last_clearance_mm < 1.5:
            t0_viol.append(f"G124-10: shoe_last_clearance_mm={t0.shoe_last_clearance_mm:.3f} < 1.5")
            g124_10_ok = False
        if not t0.anima_morph_audit_passed:
            t0_viol.append("G124-10: anima_rig_eval --profile=morph_audit failed")
            g124_10_ok = False
        gates["G124-10"] = g124_10_ok

    elif profile == "character_hair":
        g124_11_ok = True
        if not t0.is_manifold and not t0.is_open_surface:
            g124_11_ok = False
        if t0.hair_sdf_head_min_mm is not None and t0.hair_sdf_head_min_mm < 1.0:
            t0_viol.append(f"G124-11: hair_sdf_head_min_mm={t0.hair_sdf_head_min_mm:.3f} < 1.0")
            g124_11_ok = False
        if t0.hair_root_offset_mm is not None and t0.hair_root_offset_mm > 0.2:
            t0_viol.append(f"G124-11: hair_root_offset_mm={t0.hair_root_offset_mm:.3f} > 0.2")
            g124_11_ok = False
        if not t0.hair_uv_root_to_tip_monotonic:
            t0_viol.append("G124-11: hair card UV root(V=0)->tip(V=1) not monotonic")
            g124_11_ok = False
        if t0.hair_uv_min_jacobian_det <= 0.0:
            t0_viol.append(f"G124-11: hair_uv_min_jacobian_det={t0.hair_uv_min_jacobian_det} <= 0")
            g124_11_ok = False
        gates["G124-11"] = g124_11_ok

    # ---- Tier 1: Silhouette, profile, 3-view ID, BA, AU, freeze silence ----
    for hv in verdict.hard_violations:
        t1_viol.append(hv)

    if outcome.route_id == "M1-C" and outcome.rest_mesh_modified:
        t1_viol.append("NEG-124-06: pose/expression statically welded into rest mesh during M1-C")
        redlines.append("NEG-124-06")

    if report.frozen_vertex_max_disp_mm > freeze_contract.max_frozen_vertex_disp_mm + 1e-9:
        t1_viol.append(
            f"NEG-124-08: frozen_vertex_max_disp_mm={report.frozen_vertex_max_disp_mm:.4f} > "
            f"{freeze_contract.max_frozen_vertex_disp_mm:.4f}"
        )
        redlines.append("NEG-124-08")

    if profile in ("glassware", "rigid_prop"):
        g124_02_ok = (report.silhouette_iou >= 0.94) and (report.contour_chamfer_norm <= 0.015)
        if report.silhouette_iou < 0.94 and not any("silhouette_iou" in v for v in t1_viol):
            t1_viol.append(f"G124-02: silhouette_iou={report.silhouette_iou:.4f} < 0.94")
        if report.contour_chamfer_norm > 0.015 and not any(
            "contour_chamfer_norm" in v for v in t1_viol
        ):
            t1_viol.append(
                f"G124-02: contour_chamfer_norm={report.contour_chamfer_norm:.5f} > 0.015"
            )
        gates["G124-02"] = g124_02_ok

    if profile == "glassware":
        g124_03_ok = True
        if verdict.radial_profile_rmse is not None and verdict.radial_profile_rmse > 0.03:
            if not any("radial_profile_rmse" in v for v in t1_viol):
                t1_viol.append(
                    f"G124-03: radial_profile_rmse={verdict.radial_profile_rmse:.4f} > 0.03"
                )
            g124_03_ok = False
        for k, delta in report.landmark_deltas.items():
            if abs(delta) >= 0.03:
                g124_03_ok = False
                if not any(f"landmark_delta[{k}]" in v for v in t1_viol):
                    t1_viol.append(f"G124-03: landmark_delta[{k}]={delta:+.4f} >= 0.03")
        gates["G124-03"] = g124_03_ok

        g124_04_ok = True
        if outcome.turntable_roundness_err_pct is not None and (
            outcome.turntable_roundness_err_pct >= 2.0
        ):
            t1_viol.append(
                f"G124-04 / NEG-124-04: turntable_roundness_err_pct="
                f"{outcome.turntable_roundness_err_pct:.2f}% >= 2.0%"
            )
            redlines.append("NEG-124-04")
            g124_04_ok = False
        gates["G124-04"] = g124_04_ok

    if profile == "character_face":
        g124_08_ok = (len(t1_viol) == 0) and (t2.jev_cleanliness_score >= 0.65)
        gates["G124-08"] = g124_08_ok

    # ---- Tier 2: Studio PT optical parity (caelum-core) + B=256 + FaceJevCritic ----
    g124_05_ok = True
    backend_norm = t2.renderer_backend.strip().lower()
    if backend_norm != "caelum-core" and not (
        allow_preview_tier2 and backend_norm == "cpu_preview_rasterizer"
    ):
        t2_viol.append(
            f"G124-05 / NEG-124-02: renderer_backend={t2.renderer_backend!r} != 'caelum-core'"
        )
        redlines.append("NEG-124-02")
        g124_05_ok = False
    if len(t2.sim_cache_pin_sha256.strip()) < 16:
        t2_viol.append("G124-05: missing valid SimCachePin(sha256)")
        g124_05_ok = False
    if profile == "glassware":
        if t2.thin_walled:
            t2_viol.append("G124-05 / NEG-124-02: glassware requires thin_walled=False")
            redlines.append("NEG-124-02")
            g124_05_ok = False
        if t2.medium_priority <= 0:
            t2_viol.append(
                f"G124-05: glassware requires positive medium_priority, got {t2.medium_priority}"
            )
            g124_05_ok = False
        if t2.roughness_p95 is not None and t2.roughness_p95 > 0.15:
            t2_viol.append(
                f"G124-05: polished glassware roughness_p95={t2.roughness_p95:.3f} > 0.15"
            )
            g124_05_ok = False
    if t2.lpips > 0.14:
        t2_viol.append(f"G124-05: LPIPS={t2.lpips:.4f} > 0.14")
        g124_05_ok = False
    if t2.ssim < 0.85:
        t2_viol.append(f"G124-05: SSIM={t2.ssim:.4f} < 0.85")
        g124_05_ok = False
    if not t2.microsurface_b256_passed:
        t2_viol.append("G124-05: AssetMicrosurfaceQualityReport (B=256) failed")
        g124_05_ok = False
    if t2.jev_broken_mesh_defects > 0:
        t2_viol.append(
            f"G124-05: JevCritic detected {t2.jev_broken_mesh_defects} broken mesh defects"
        )
        g124_05_ok = False
    if profile == "character_face" and t2.jev_cleanliness_score < 0.65:
        t2_viol.append(f"G124-08: FaceJevCritic cleanliness={t2.jev_cleanliness_score:.3f} < 0.65")
        g124_05_ok = False
    gates["G124-05"] = g124_05_ok

    # NEG-124-10: Perfect FaceJevCritic=1.0 NEVER overrides failed Tier 0 or Tier 1 hard gates
    tier0_passed = len(t0_viol) == 0
    tier1_passed = len(t1_viol) == 0
    tier2_passed = len(t2_viol) == 0
    if (not tier0_passed or not tier1_passed) and t2.jev_cleanliness_score >= 0.99:
        redlines.append("NEG-124-10")

    overall_passed = tier0_passed and tier1_passed and tier2_passed
    if profile == "character_face":
        gates["G124-08"] = tier1_passed and (t2.jev_cleanliness_score >= 0.65)

    # Deduplicate redlines preserving order
    dedup_redlines = tuple(dict.fromkeys(redlines))

    return MorphDomainGateReport(
        profile=profile,
        tier0_passed=tier0_passed,
        tier1_passed=tier1_passed,
        tier2_passed=tier2_passed,
        overall_passed=overall_passed,
        gate_results=gates,
        tier0_violations=tuple(t0_viol),
        tier1_violations=tuple(t1_viol),
        tier2_violations=tuple(t2_viol),
        negative_redline_hits=dedup_redlines,
        primary_metric_score=_compute_primary_metric_score(profile, outcome),
    )


@dataclass(frozen=True)
class SimulatedStepPlan:
    """Declarative step outcome specification for :class:`SimulatedForgeKitExecutor`."""

    silhouette_iou: float = 0.97
    contour_chamfer_norm: float = 0.008
    radial_profile_rmse: float | None = None
    landmark_deltas: dict[str, float] = field(default_factory=dict)
    topology_switch_hint: TopologySwitchHint = "homeomorphic_morph"
    rest_shape_delta_norm: float = 0.02
    pose_expr_delta_norm: float = 0.0
    frozen_vertex_max_disp_mm: float = 0.0
    uv_albedo_frozen_delta_e00: float = 0.35
    view_pair_cos: dict[str, float] | None = None
    profile_90_silhouette_iou: float | None = None
    joint_ba_visible_reproj_px: float | None = None
    au_passed: bool = True
    au_target_err: float = 0.04
    au_crosstalk_err: float = 0.02
    hard_violations: tuple[str, ...] = ()
    hotspots: tuple[SpatialDiffHotspot, ...] = ()
    tier0: Tier0AnatomyReport = field(default_factory=Tier0AnatomyReport)
    tier2: Tier2OpticalReport = field(default_factory=Tier2OpticalReport)
    turntable_roundness_err_pct: float | None = None
    rest_mesh_modified: bool = False
    frozen_scope_violated: bool = False
    frozen_scope_violation_path: str = ""
    raw_rgb_uncalibrated_bypass: bool = False
    vlm_override_attempted: bool = False
    profile_warp_eval_ms: float | None = None
    command_group_reversible: bool = True
    manifest_tool_count: int = FORGEKIT_MANIFEST_TOOL_COUNT
    active_profiles_override: tuple[str, ...] | None = None
