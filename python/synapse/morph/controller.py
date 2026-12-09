# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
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

import hashlib
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from synapse.inspect.face_jev_critic import (
    FaceJevAuditReport,
    FaceJevCritic,
    FaceJevObservation,
    MockFaceJevTransport,
)
from synapse.metrics.face_texture import FaceTexMetricsReport
from synapse.morph.attribution import (
    DualDomainFreezeResult,
    ExpressionAuDecouplingResult,
    PoseBracketedIdResult,
    VisibilityBaResult,
)
from synapse.morph.diff_engine import OmniDiffGateVerdict
from synapse.morph.sanitizer import (
    ReferenceSanitizer,
    compile_dual_level_freeze,
)
from synapse.morph.schemas import (
    EXIT_BACKEND_UNAVAILABLE,
    EXIT_BUDGET_CIRCUIT_BREAKER,
    EXIT_CONFLICT_OR_GATE_ABORT,
    EXIT_CONTRACT_OR_SPDX_VIOLATION,
    EXIT_INTERNAL_ERROR,
    EXIT_OK,
    AssetCategory,
    DonorAssetMetadata,
    DualLevelFreezeSpec,
    EvalLicenseLane,
    ImageInspectionSignal,
    MeshInspectionSignal,
    MorphTargetSpec,
    NormalizedTargetPack,
    OmniDiffReport,
    OmniMorphExitError,
    SpatialDiffHotspot,
    TopologySwitchHint,
)

__all__ = [
    "FORGEKIT_MANIFEST_TOOL_COUNT",
    "LRU_PROFILE_CAP",
    "MAX_ACTIVE_DOMAIN_PROFILES",
    "MAX_CONSECUTIVE_NON_IMPROVING",
    "MAX_ITERATIONS_HARD_CAP",
    "MAX_WALL_CLOCK_SEC_HARD_CAP",
    "ROUTE_ACTIVE_PROFILES",
    "ROUTE_MCP_TOOLS",
    "DomainEvalProfile",
    "DomainGateReport",
    "DualLevelFreezeContract",
    "DualLevelFreezeSpec",
    "ForgeKitRouteExecutor",
    "IterationRecord",
    "MorphRouteId",
    "MorphRunResult",
    "MorphRunStatus",
    "OmniMorphController",
    "SimulatedForgeKitExecutor",
    "SimulatedStepPlan",
    "Tier0AnatomyReport",
    "Tier2OpticalReport",
    "TxStepOutcome",
    "category_to_eval_profile",
    "evaluate_domain_gates",
]

MorphRouteId = Literal["M1-A", "M1-B", "M1-C", "M1-D", "M2"]
DomainEvalProfile = Literal[
    "glassware",
    "rigid_prop",
    "character_face",
    "character_hand",
    "character_foot",
    "character_hair",
]
MorphRunStatus = Literal[
    "ok",
    "aborted_contract",
    "aborted_conflict",
    "aborted_backend",
    "aborted_budget",
    "internal_error",
]

# Hard architecture & circuit-breaker caps (DESIGN-0124-03 §1-3, NEG-124-05)
MAX_ITERATIONS_HARD_CAP: int = 8
MAX_WALL_CLOCK_SEC_HARD_CAP: float = 900.0
MAX_CONSECUTIVE_NON_IMPROVING: int = 2
MAX_ACTIVE_DOMAIN_PROFILES: int = 2
LRU_PROFILE_CAP: int = 3
FORGEKIT_MANIFEST_TOOL_COUNT: int = 157

# DESIGN-0124-03 §1.3: <= 2 active domain profiles per route, zero net-new MCP tools
ROUTE_ACTIVE_PROFILES: dict[MorphRouteId, tuple[str, ...]] = {
    "M1-A": ("procedural", "modeling"),
    "M1-B": ("modeling", "rigging_animation"),
    "M1-C": ("rigging_animation",),
    "M1-D": ("modeling",),
    "M2": ("modeling", "sandbox_script"),
}

ROUTE_MCP_TOOLS: dict[MorphRouteId, tuple[str, ...]] = {
    "M1-A": (
        "mesh_modifier_stack_edit",
        "mesh_modifier_evaluate",
        "mesh_validate",
        "forge_call_profile_tool",
    ),
    "M1-B": (
        "mesh_deform_nonlinear",
        "surface_pin_reproject",
        "mesh_validate",
        "forge_call_profile_tool",
    ),
    "M1-C": (
        "asset_rig_test_pose",
        "anim_keyframe_batch",
        "forge_call_profile_tool",
    ),
    "M1-D": (
        "mesh_sculpt_deform",
        "mesh_validate",
        "forge_call_profile_tool",
    ),
    "M2": (
        "forge_run_geometry_script",
        "mesh_apply_guided_quad_retopo",
        "mesh_bevel",
        "mesh_subdivide_catmull_clark",
        "forge_call_profile_tool",
    ),
}

_ESCALATION_HINTS: frozenset[TopologySwitchHint] = frozenset(
    {"revolve_reprofile", "faceted_remodel", "groom_rebuild"}
)


def category_to_eval_profile(category: AssetCategory) -> DomainEvalProfile:
    """Map an RFC 0124 :data:`AssetCategory` to its :data:`DomainEvalProfile`."""
    mapping: dict[AssetCategory, DomainEvalProfile] = {
        "axisymmetric_prop": "glassware",
        "rigid_prop": "rigid_prop",
        "character_face": "character_face",
        "character_hand": "character_hand",
        "character_foot": "character_foot",
        "character_hair": "character_hair",
        "character_fullbody": "character_face",
    }
    return mapping[category]


@dataclass(frozen=True)
class DualLevelFreezeContract:
    """Runtime transactional freeze contract passed to ``tx_open_group`` (DESIGN-0124-03 §1.1)."""

    group_label: str
    path_locks: tuple[str, ...]
    vertex_mask_locks: dict[str, str]
    max_frozen_vertex_disp_mm: float = 0.05
    max_iterations: int = MAX_ITERATIONS_HARD_CAP
    max_wall_clock_sec: float = MAX_WALL_CLOCK_SEC_HARD_CAP
    rollback_on_invariant_fail: bool = True

    @classmethod
    def from_spec(
        cls,
        *,
        task_id: str,
        route_id: MorphRouteId,
        iteration: int,
        freeze_spec: DualLevelFreezeSpec,
        max_iterations: int = MAX_ITERATIONS_HARD_CAP,
        max_wall_clock_sec: float = MAX_WALL_CLOCK_SEC_HARD_CAP,
    ) -> DualLevelFreezeContract:
        mask_locks: dict[str, str] = {}
        for region_id in freeze_spec.frozen_region_ids:
            digest = hashlib.sha256(f"{task_id}:{region_id}".encode()).hexdigest()[:16]
            mask_locks[region_id] = f"bitset://sha256/{digest}"
        return cls(
            group_label=f"omnimorph:{task_id}:{route_id}:iter{iteration}",
            path_locks=freeze_spec.frozen_scope_paths,
            vertex_mask_locks=mask_locks,
            max_frozen_vertex_disp_mm=freeze_spec.max_frozen_vertex_disp_mm,
            max_iterations=max_iterations,
            max_wall_clock_sec=max_wall_clock_sec,
            rollback_on_invariant_fail=True,
        )


@dataclass(frozen=True)
class Tier0AnatomyReport:
    """Tier 0 geometry, topology, dual-wall, and character anatomy invariant measurements."""

    is_manifold: bool = True
    is_open_surface: bool = False
    degenerate_face_count: int = 0
    isolated_vertex_count: int = 0
    negative_jacobian_count: int = 0
    min_dual_wall_clearance_mm: float | None = None
    # Face anatomy (G124-07)
    loop_guard_5pole_count: int = 0
    quad_ratio: float = 1.0
    cornea_clearance_mm: float | None = None
    oral_cavity_leak_count: int = 0
    # Hand anatomy (G124-09)
    finger_count: int | None = None
    hand_chirality_valid: bool = True
    inter_finger_clearance_mm: float | None = None
    nail_pin_floating_count: int = 0
    # Foot anatomy (G124-10)
    foot_three_point_ground_err_mm: float | None = None
    toe_clearance_mm: float | None = None
    shoe_last_clearance_mm: float | None = None
    anima_morph_audit_passed: bool = True
    # Hair anatomy (G124-11)
    hair_sdf_head_min_mm: float | None = None
    hair_root_offset_mm: float | None = None
    hair_uv_root_to_tip_monotonic: bool = True
    hair_uv_min_jacobian_det: float = 1.0
    # Glassware profile_warp & symmetry guards (NEG-124-04)
    monotonic_profile_warp_valid: bool = True
    unconstrained_axisymmetric_sculpt: bool = False


@dataclass(frozen=True)
class Tier2OpticalReport:
    """Tier 2 studio path-tracing optical parity & microsurface quality measurements (G124-05)."""

    renderer_backend: str = "caelum-core"
    sim_cache_pin_sha256: str = "a" * 64
    thin_walled: bool = False
    medium_priority: int = 20
    lpips: float = 0.08
    ssim: float = 0.92
    microsurface_b256_passed: bool = True
    roughness_p95: float | None = None
    jev_cleanliness_score: float = 0.95
    jev_broken_mesh_defects: int = 0


@dataclass(frozen=True)
class TxStepOutcome:
    """Structured outcome returned by :class:`ForgeKitRouteExecutor` for one route iteration."""

    tx_group_id: str
    route_id: MorphRouteId
    active_profiles: tuple[str, ...]
    tools_invoked: tuple[str, ...]
    tier0: Tier0AnatomyReport
    diff_verdict: OmniDiffGateVerdict
    tier2: Tier2OpticalReport
    turntable_roundness_err_pct: float | None = None
    rest_mesh_modified: bool = False
    frozen_scope_violated: bool = False
    frozen_scope_violation_path: str = ""
    raw_rgb_uncalibrated_bypass: bool = False
    vlm_override_attempted: bool = False
    profile_warp_eval_ms: float | None = None
    command_group_reversible: bool = True
    manifest_tool_count: int = FORGEKIT_MANIFEST_TOOL_COUNT


@dataclass(frozen=True)
class DomainGateReport:
    """Structured Tier 0 / Tier 1 / Tier 2 gate evaluation verdict for one iteration."""

    profile: DomainEvalProfile
    tier0_passed: bool
    tier1_passed: bool
    tier2_passed: bool
    overall_passed: bool
    gate_results: dict[str, bool]
    tier0_violations: tuple[str, ...]
    tier1_violations: tuple[str, ...]
    tier2_violations: tuple[str, ...]
    negative_redline_hits: tuple[str, ...]
    primary_metric_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "tier0_passed": self.tier0_passed,
            "tier1_passed": self.tier1_passed,
            "tier2_passed": self.tier2_passed,
            "overall_passed": self.overall_passed,
            "gate_results": dict(self.gate_results),
            "tier0_violations": list(self.tier0_violations),
            "tier1_violations": list(self.tier1_violations),
            "tier2_violations": list(self.tier2_violations),
            "negative_redline_hits": list(self.negative_redline_hits),
            "primary_metric_score": self.primary_metric_score,
        }


@dataclass(frozen=True)
class IterationRecord:
    """Audit record for a single transactional morph iteration."""

    iteration: int
    route_id: MorphRouteId
    tx_group_id: str
    active_profiles: tuple[str, ...]
    primary_metric_score: float
    gate_report: DomainGateReport
    diff_report: OmniDiffReport
    hotspots: tuple[SpatialDiffHotspot, ...]
    committed: bool
    rolled_back: bool
    escalated_to_route: MorphRouteId | None = None
    elapsed_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "route_id": self.route_id,
            "tx_group_id": self.tx_group_id,
            "active_profiles": list(self.active_profiles),
            "primary_metric_score": self.primary_metric_score,
            "gate_report": self.gate_report.to_dict(),
            "silhouette_iou": self.diff_report.silhouette_iou,
            "contour_chamfer_norm": self.diff_report.contour_chamfer_norm,
            "topology_switch_hint": self.diff_report.topology_switch_hint,
            "frozen_vertex_max_disp_mm": self.diff_report.frozen_vertex_max_disp_mm,
            "uv_albedo_frozen_delta_e00": self.diff_report.uv_albedo_frozen_delta_e00,
            "hotspots": [
                {
                    "region_id": h.region_id,
                    "severity": h.severity,
                    "metric_name": h.metric_name,
                    "value": h.value,
                    "remediation_hint": h.remediation_hint,
                }
                for h in self.hotspots
            ],
            "committed": self.committed,
            "rolled_back": self.rolled_back,
            "escalated_to_route": self.escalated_to_route,
            "elapsed_sec": round(self.elapsed_sec, 4),
        }


@dataclass(frozen=True)
class MorphRunResult:
    """Final structured result of an ``OmniMorphController.run(...)`` execution."""

    task_id: str
    category: AssetCategory
    license_lane: EvalLicenseLane
    exit_code: int
    status: MorphRunStatus
    resolved_base_uri: str
    selected_initial_route: MorphRouteId
    final_route: MorphRouteId
    freeze_spec: DualLevelFreezeSpec
    iterations: tuple[IterationRecord, ...]
    final_gate_report: DomainGateReport | None
    final_diff_report: OmniDiffReport | None
    diagnostic_hotspots: tuple[SpatialDiffHotspot, ...]
    rolled_back_to_base: bool
    committed_tx_group_id: str | None
    total_wall_clock_sec: float
    conflict_warnings: tuple[str, ...]
    message: str
    m2_escalation_blocked_by_ai_defect: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "category": self.category,
            "license_lane": self.license_lane,
            "exit_code": self.exit_code,
            "status": self.status,
            "resolved_base_uri": self.resolved_base_uri,
            "selected_initial_route": self.selected_initial_route,
            "final_route": self.final_route,
            "freeze_spec": {
                "frozen_scope_paths": list(self.freeze_spec.frozen_scope_paths),
                "frozen_region_ids": list(self.freeze_spec.frozen_region_ids),
                "max_frozen_vertex_disp_mm": self.freeze_spec.max_frozen_vertex_disp_mm,
                "transition_buffer_warnings": list(self.freeze_spec.transition_buffer_warnings),
            },
            "iteration_count": len(self.iterations),
            "iterations": [rec.to_dict() for rec in self.iterations],
            "final_gate_report": (
                self.final_gate_report.to_dict() if self.final_gate_report is not None else None
            ),
            "diagnostic_hotspots": [
                {
                    "region_id": h.region_id,
                    "severity": h.severity,
                    "metric_name": h.metric_name,
                    "value": h.value,
                    "remediation_hint": h.remediation_hint,
                }
                for h in self.diagnostic_hotspots
            ],
            "rolled_back_to_base": self.rolled_back_to_base,
            "committed_tx_group_id": self.committed_tx_group_id,
            "total_wall_clock_sec": round(self.total_wall_clock_sec, 4),
            "conflict_warnings": list(self.conflict_warnings),
            "m2_escalation_blocked_by_ai_defect": self.m2_escalation_blocked_by_ai_defect,
            "message": self.message,
        }


class ForgeKitRouteExecutor(Protocol):
    """Transactional execution adapter between ``OmniMorphController`` and ForgeKit MCP."""

    def check_backend_health(self) -> None:
        """Raise ``OmniMorphExitError(30)`` if ``foundary`` or ``:8086`` worker is unreachable."""

    def tx_open_group(
        self,
        group_label: str,
        freeze_contract: DualLevelFreezeContract,
    ) -> str:
        """Open a reversible ``CommandGroupIR`` transaction enforcing ``DualLevelFreezeContract``."""

    def execute_route_step(
        self,
        *,
        tx_group_id: str,
        route_id: MorphRouteId,
        iteration: int,
        pack: NormalizedTargetPack,
        spec: MorphTargetSpec,
        freeze_contract: DualLevelFreezeContract,
        prev_hotspots: tuple[SpatialDiffHotspot, ...],
    ) -> TxStepOutcome:
        """Execute one route step and return Tier 0/1/2 observations."""

    def tx_commit_group(
        self,
        tx_group_id: str,
        freeze_contract: DualLevelFreezeContract,
        outcome: TxStepOutcome,
    ) -> None:
        """Validate freeze invariants and commit the transaction."""

    def tx_rollback_group(self, tx_group_id: str, reason: str) -> None:
        """Roll back the transaction to restore the base asset."""


def _compute_primary_metric_score(
    profile: DomainEvalProfile,
    outcome: TxStepOutcome,
) -> float:
    """Compute a unified higher-is-better primary metric scalar in ``[0, 1]`` for convergence tracking."""
    report = outcome.diff_verdict.report
    if profile in ("glassware", "rigid_prop"):
        sil = max(0.0, min(1.0, float(report.silhouette_iou)))
        rmse = outcome.diff_verdict.radial_profile_rmse
        prof_score = max(0.0, 1.0 - (float(rmse) / 0.10)) if rmse is not None else sil
        opt = max(0.0, min(1.0, 0.5 * outcome.tier2.ssim + 0.5 * (1.0 - outcome.tier2.lpips)))
        return round(0.45 * sil + 0.35 * prof_score + 0.20 * opt, 5)

    if profile == "character_face":
        if report.view_pair_cos:
            id_avg = sum(report.view_pair_cos.values()) / max(len(report.view_pair_cos), 1)
        else:
            id_avg = float(report.silhouette_iou)
        opt = max(0.0, min(1.0, 0.5 * outcome.tier2.ssim + 0.5 * (1.0 - outcome.tier2.lpips)))
        freeze_pen = min(0.25, report.frozen_vertex_max_disp_mm * 2.0)
        return round(max(0.0, min(1.0, 0.65 * id_avg + 0.35 * opt - freeze_pen)), 5)

    # Hand / foot / hair
    sil = max(0.0, min(1.0, float(report.silhouette_iou)))
    opt = max(0.0, min(1.0, 0.5 * outcome.tier2.ssim + 0.5 * (1.0 - outcome.tier2.lpips)))
    return round(0.60 * sil + 0.40 * opt, 5)


def evaluate_domain_gates(
    profile: DomainEvalProfile,
    *,
    pack: NormalizedTargetPack,
    outcome: TxStepOutcome,
    freeze_contract: DualLevelFreezeContract,
    allow_preview_tier2: bool = False,
) -> DomainGateReport:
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

    return DomainGateReport(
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


# ---------------------------------------------------------------------------
# Deterministic In-Process Simulation Executor (for Tier-1 CI, Slice-0 & Benchmarks)
# ---------------------------------------------------------------------------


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


class SimulatedForgeKitExecutor:
    """Deterministic in-process transactional executor implementing :class:`ForgeKitRouteExecutor`.

    Supports:
    - Exact ``tx_open_group`` / ``tx_commit_group`` / ``tx_rollback_group`` ledger tracking
    - Strict ``<= 2`` active domain profiles & ``<= 3`` LRU profile eviction tracking
    - Per-iteration or per-route scripted outcomes via ``step_plans`` / ``route_plans``
    - Backend unavailability injection (``backend_available=False`` -> ExitCode 30)
    - Unexpected internal exception injection (``raise_internal_error=True`` -> ExitCode 50)
    """

    def __init__(
        self,
        *,
        step_plans: Sequence[SimulatedStepPlan] = (),
        route_plans: Mapping[MorphRouteId, SimulatedStepPlan] | None = None,
        backend_available: bool = True,
        unavailable_service: str = "foundary:sam2",
        raise_internal_error: bool = False,
        base_asset_state: str = "base_v0",
    ) -> None:
        self._step_plans: tuple[SimulatedStepPlan, ...] = tuple(step_plans)
        self._route_plans: dict[MorphRouteId, SimulatedStepPlan] = (
            dict(route_plans) if route_plans is not None else {}
        )
        self.backend_available: bool = backend_available
        self.unavailable_service: str = unavailable_service
        self.raise_internal_error: bool = raise_internal_error
        self.asset_state: str = base_asset_state
        self._base_asset_state: str = base_asset_state
        self.open_groups: list[str] = []
        self.committed_groups: list[str] = []
        self.rolled_back_groups: list[tuple[str, str]] = []
        self.lru_profiles: deque[str] = deque(maxlen=LRU_PROFILE_CAP)
        self.max_concurrent_profiles_seen: int = 0
        self._tx_seq: int = 0

    def check_backend_health(self) -> None:
        if not self.backend_available:
            raise OmniMorphExitError(
                f"Backend service unreachable: {self.unavailable_service}",
                exit_code=EXIT_BACKEND_UNAVAILABLE,
                diagnostics={"unavailable_service": self.unavailable_service},
                agent_fix_hint=(
                    "Verify foundary serving endpoint or :8086 aether_geo_worker health "
                    "before retrying."
                ),
            )

    def tx_open_group(
        self,
        group_label: str,
        freeze_contract: DualLevelFreezeContract,
    ) -> str:
        self._tx_seq += 1
        tx_id = f"tx-{self._tx_seq:04d}-{group_label}"
        self.open_groups.append(tx_id)
        return tx_id

    def _default_plan_for_category(
        self,
        category: AssetCategory,
        route_id: MorphRouteId,
        license_lane: EvalLicenseLane,
    ) -> SimulatedStepPlan:
        if category == "axisymmetric_prop":
            return SimulatedStepPlan(
                silhouette_iou=0.972,
                contour_chamfer_norm=0.007,
                radial_profile_rmse=0.012,
                landmark_deltas={
                    "base": 0.0,
                    "stem_bottom": 0.005,
                    "stem_top": -0.006,
                    "max_belly": 0.008,
                    "rim": 0.0,
                },
                turntable_roundness_err_pct=0.85,
                profile_warp_eval_ms=1.4,
                tier0=Tier0AnatomyReport(
                    is_manifold=True,
                    min_dual_wall_clearance_mm=1.65,
                    monotonic_profile_warp_valid=True,
                ),
                tier2=Tier2OpticalReport(
                    renderer_backend="caelum-core",
                    thin_walled=False,
                    medium_priority=20,
                    lpips=0.075,
                    ssim=0.935,
                    roughness_p95=0.08,
                ),
            )
        if category == "rigid_prop":
            return SimulatedStepPlan(
                silhouette_iou=0.965,
                contour_chamfer_norm=0.009,
                tier0=Tier0AnatomyReport(is_manifold=True, min_dual_wall_clearance_mm=1.8),
                tier2=Tier2OpticalReport(lpips=0.085, ssim=0.92),
            )
        if category in ("character_face", "character_fullbody"):
            view_cos = (
                {"0_35": 0.86, "35_70": 0.79, "0_70": 0.74}
                if license_lane == "commercial"
                else {"0_35": 0.81, "35_70": 0.73, "0_70": 0.66}
            )
            return SimulatedStepPlan(
                silhouette_iou=0.97,
                contour_chamfer_norm=0.008,
                frozen_vertex_max_disp_mm=0.0 if route_id == "M1-C" else 0.02,
                uv_albedo_frozen_delta_e00=0.42,
                view_pair_cos=view_cos,
                profile_90_silhouette_iou=0.962,
                joint_ba_visible_reproj_px=1.35,
                tier0=Tier0AnatomyReport(
                    is_manifold=True,
                    loop_guard_5pole_count=0,
                    quad_ratio=0.965,
                    cornea_clearance_mm=0.20,
                    oral_cavity_leak_count=0,
                ),
                tier2=Tier2OpticalReport(
                    lpips=0.09,
                    ssim=0.92,
                    jev_cleanliness_score=0.91,
                ),
            )
        if category == "character_hand":
            return SimulatedStepPlan(
                silhouette_iou=0.96,
                contour_chamfer_norm=0.010,
                frozen_vertex_max_disp_mm=0.0 if route_id == "M1-C" else 0.02,
                tier0=Tier0AnatomyReport(
                    is_manifold=True,
                    finger_count=5,
                    hand_chirality_valid=True,
                    inter_finger_clearance_mm=1.55,
                    nail_pin_floating_count=0,
                ),
                tier2=Tier2OpticalReport(lpips=0.095, ssim=0.91),
            )
        if category == "character_foot":
            return SimulatedStepPlan(
                silhouette_iou=0.962,
                contour_chamfer_norm=0.010,
                tier0=Tier0AnatomyReport(
                    is_manifold=True,
                    foot_three_point_ground_err_mm=0.42,
                    toe_clearance_mm=1.15,
                    shoe_last_clearance_mm=1.85,
                    anima_morph_audit_passed=True,
                ),
                tier2=Tier2OpticalReport(lpips=0.09, ssim=0.915),
            )
        # character_hair
        return SimulatedStepPlan(
            silhouette_iou=0.955,
            contour_chamfer_norm=0.011,
            tier0=Tier0AnatomyReport(
                is_manifold=False,
                is_open_surface=True,
                hair_sdf_head_min_mm=1.45,
                hair_root_offset_mm=0.09,
                hair_uv_root_to_tip_monotonic=True,
                hair_uv_min_jacobian_det=0.65,
            ),
            tier2=Tier2OpticalReport(lpips=0.10, ssim=0.905),
        )

    def _select_plan(
        self,
        *,
        route_id: MorphRouteId,
        iteration: int,
        category: AssetCategory,
        license_lane: EvalLicenseLane,
    ) -> SimulatedStepPlan:
        if route_id in self._route_plans:
            return self._route_plans[route_id]
        if self._step_plans:
            idx = min(iteration - 1, len(self._step_plans) - 1)
            return self._step_plans[idx]
        return self._default_plan_for_category(category, route_id, license_lane)

    def execute_route_step(
        self,
        *,
        tx_group_id: str,
        route_id: MorphRouteId,
        iteration: int,
        pack: NormalizedTargetPack,
        spec: MorphTargetSpec,
        freeze_contract: DualLevelFreezeContract,
        prev_hotspots: tuple[SpatialDiffHotspot, ...],
    ) -> TxStepOutcome:
        if self.raise_internal_error:
            raise RuntimeError("Simulated unexpected internal solver crash")

        plan = self._select_plan(
            route_id=route_id,
            iteration=iteration,
            category=spec.category,
            license_lane=pack.license_lane,
        )
        active_profiles = (
            plan.active_profiles_override
            if plan.active_profiles_override is not None
            else ROUTE_ACTIVE_PROFILES[route_id]
        )
        self.max_concurrent_profiles_seen = max(
            self.max_concurrent_profiles_seen,
            len(active_profiles),
        )
        for prof in active_profiles:
            if prof in self.lru_profiles:
                self.lru_profiles.remove(prof)
            self.lru_profiles.append(prof)

        self.asset_state = f"mutated:{tx_group_id}"

        hard_viols = list(plan.hard_violations)
        if (
            plan.view_pair_cos is not None
            and spec.category in ("character_face", "character_fullbody")
            and not any("view_pair_cos" in v for v in hard_viols)
        ):
            from synapse.morph.attribution import evaluate_pose_bracketed_3view_identity

            pose_res = evaluate_pose_bracketed_3view_identity(
                plan.view_pair_cos,
                license_lane=pack.license_lane,
            )
            hard_viols.extend(pose_res.violations)
        else:
            pose_res = None

        if plan.joint_ba_visible_reproj_px is not None and plan.joint_ba_visible_reproj_px > 2.5:
            hard_viols.append(
                f"joint_ba_visible_reproj_px={plan.joint_ba_visible_reproj_px:.2f} > 2.5"
            )
        if plan.profile_90_silhouette_iou is not None and plan.profile_90_silhouette_iou < 0.93:
            hard_viols.append(
                f"profile_90_silhouette_iou={plan.profile_90_silhouette_iou:.4f} < 0.93"
            )
        if not plan.au_passed:
            hard_viols.append(
                f"au_decoupling_failed(target={plan.au_target_err:.3f}, "
                f"crosstalk={plan.au_crosstalk_err:.3f})"
            )
        if plan.uv_albedo_frozen_delta_e00 > 1.5:
            hard_viols.append(
                f"uv_albedo_frozen_delta_e00={plan.uv_albedo_frozen_delta_e00:.3f} > 1.50"
            )

        diff_report = OmniDiffReport(
            silhouette_iou=round(plan.silhouette_iou, 4),
            contour_chamfer_norm=round(plan.contour_chamfer_norm, 5),
            radial_profile_deltas=(),
            landmark_deltas=dict(plan.landmark_deltas),
            topology_switch_hint=plan.topology_switch_hint,
            license_lane=pack.license_lane,
            rest_shape_delta_norm=plan.rest_shape_delta_norm,
            pose_expr_delta_norm=plan.pose_expr_delta_norm,
            frozen_vertex_max_disp_mm=plan.frozen_vertex_max_disp_mm,
            uv_albedo_frozen_delta_e00=plan.uv_albedo_frozen_delta_e00,
            per_region_scores={},
            hotspots=plan.hotspots,
            view_pair_cos=dict(plan.view_pair_cos) if plan.view_pair_cos is not None else None,
            profile_90_silhouette_iou=plan.profile_90_silhouette_iou,
            joint_ba_visible_reproj_px=plan.joint_ba_visible_reproj_px,
        )

        # Build deterministic FaceJevAuditReport when face category
        jev_report: FaceJevAuditReport | None = None
        if spec.category in ("character_face", "character_fullbody"):
            critic = FaceJevCritic(transport=MockFaceJevTransport({}))
            jev_report = critic.audit(
                FaceJevObservation(asset_id=spec.task_id, metrics=FaceTexMetricsReport())
            )

        au_res = ExpressionAuDecouplingResult(
            target_au_err=plan.au_target_err,
            crosstalk_au_err=plan.au_crosstalk_err,
            per_au_errors={},
            passed=plan.au_passed,
            violations=(),
        )
        ba_res = (
            VisibilityBaResult(
                joint_ba_visible_reproj_px=plan.joint_ba_visible_reproj_px,
                per_view_visible_reproj_px=(
                    plan.joint_ba_visible_reproj_px,
                    plan.joint_ba_visible_reproj_px,
                    plan.joint_ba_visible_reproj_px,
                ),
                visible_landmark_count=48,
                occluded_landmark_count=12,
                passed=plan.joint_ba_visible_reproj_px <= 2.5,
                violations=(),
            )
            if plan.joint_ba_visible_reproj_px is not None
            else None
        )
        freeze_res = DualDomainFreezeResult(
            frozen_vertex_max_disp_mm=plan.frozen_vertex_max_disp_mm,
            uv_albedo_frozen_delta_e00=plan.uv_albedo_frozen_delta_e00,
            transition_patch_lpips=0.05,
            passed=(
                plan.frozen_vertex_max_disp_mm <= freeze_contract.max_frozen_vertex_disp_mm + 1e-9
                and plan.uv_albedo_frozen_delta_e00 <= 1.5
            ),
            violations=(),
        )

        verdict = OmniDiffGateVerdict(
            report=diff_report,
            passed=(len(hard_viols) == 0),
            hard_violations=tuple(hard_viols),
            combined_violations=tuple(hard_viols),
            radial_profile_rmse=plan.radial_profile_rmse,
            pose_id_result=pose_res if isinstance(pose_res, PoseBracketedIdResult) else None,
            ba_result=ba_res,
            au_result=au_res,
            freeze_result=freeze_res,
            jev_report=jev_report,
        )

        return TxStepOutcome(
            tx_group_id=tx_group_id,
            route_id=route_id,
            active_profiles=active_profiles,
            tools_invoked=ROUTE_MCP_TOOLS[route_id],
            tier0=plan.tier0,
            diff_verdict=verdict,
            tier2=plan.tier2,
            turntable_roundness_err_pct=plan.turntable_roundness_err_pct,
            rest_mesh_modified=plan.rest_mesh_modified,
            frozen_scope_violated=plan.frozen_scope_violated,
            frozen_scope_violation_path=plan.frozen_scope_violation_path,
            raw_rgb_uncalibrated_bypass=plan.raw_rgb_uncalibrated_bypass,
            vlm_override_attempted=plan.vlm_override_attempted,
            profile_warp_eval_ms=plan.profile_warp_eval_ms,
            command_group_reversible=plan.command_group_reversible,
            manifest_tool_count=plan.manifest_tool_count,
        )

    def tx_commit_group(
        self,
        tx_group_id: str,
        freeze_contract: DualLevelFreezeContract,
        outcome: TxStepOutcome,
    ) -> None:
        if outcome.frozen_scope_violated:
            raise OmniMorphExitError(
                f"ERR_FROZEN_SCOPE_VIOLATION on {tx_group_id}: "
                f"{outcome.frozen_scope_violation_path}",
                exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                diagnostics={"tx_group_id": tx_group_id, "rule_id": "NEG-124-08"},
            )
        disp = outcome.diff_verdict.report.frozen_vertex_max_disp_mm
        if disp > freeze_contract.max_frozen_vertex_disp_mm + 1e-9:
            raise OmniMorphExitError(
                f"Frozen vertex mask displacement {disp:.4f} mm exceeded limit "
                f"{freeze_contract.max_frozen_vertex_disp_mm:.4f} mm on {tx_group_id}.",
                exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                diagnostics={"tx_group_id": tx_group_id, "rule_id": "NEG-124-08"},
            )
        self.committed_groups.append(tx_group_id)

    def tx_rollback_group(self, tx_group_id: str, reason: str) -> None:
        self.rolled_back_groups.append((tx_group_id, reason))
        self.asset_state = self._base_asset_state


# ---------------------------------------------------------------------------
# OmniMorphController — Five-Route Transactional State Machine
# ---------------------------------------------------------------------------


class OmniMorphController:
    """RFC 0124 five-route transactional orchestrator (``DESIGN-0124-03 §3``)."""

    def __init__(
        self,
        *,
        sanitizer: ReferenceSanitizer | None = None,
        executor: ForgeKitRouteExecutor | None = None,
        max_iterations: int = MAX_ITERATIONS_HARD_CAP,
        max_wall_clock_sec: float = MAX_WALL_CLOCK_SEC_HARD_CAP,
        clock: Callable[[], float] | None = None,
        allow_preview_tier2: bool = False,
    ) -> None:
        self.sanitizer: ReferenceSanitizer = sanitizer or ReferenceSanitizer()
        self.executor: ForgeKitRouteExecutor = executor or SimulatedForgeKitExecutor()
        self.max_iterations: int = int(max_iterations)
        self.max_wall_clock_sec: float = float(max_wall_clock_sec)
        self._clock: Callable[[], float] = clock or time.monotonic
        self.allow_preview_tier2: bool = bool(allow_preview_tier2)

    @staticmethod
    def select_initial_route(spec: MorphTargetSpec) -> MorphRouteId:
        """Select initial morph route (``M1-A/B/C/D``) from category and intent layer."""
        if spec.text_constraint is not None and spec.text_constraint.intent_layer == "pose_expr":
            return "M1-C"
        if spec.category in ("axisymmetric_prop", "rigid_prop"):
            return "M1-A"
        if spec.category == "character_hair":
            return "M1-D"
        return "M1-B"

    @staticmethod
    def has_zero_confidence_ai_defect(pack: NormalizedTargetPack) -> bool:
        """Return True if any sanitized region carries ``confidence == 0.0`` or ``ignore``."""
        return any(
            rc.confidence <= 0.0 or rc.usable_signal == "ignore" for rc in pack.region_confidences
        )

    def _validate_budgets(self) -> None:
        if self.max_iterations <= 0 or self.max_iterations > MAX_ITERATIONS_HARD_CAP:
            raise OmniMorphExitError(
                f"max_iterations={self.max_iterations} violates RFC 0124 hard cap "
                f"[1, {MAX_ITERATIONS_HARD_CAP}] (NEG-124-05).",
                exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                diagnostics={"max_iterations": self.max_iterations, "rule_id": "NEG-124-05"},
                agent_fix_hint=f"Set max_iterations between 1 and {MAX_ITERATIONS_HARD_CAP}.",
            )
        if self.max_wall_clock_sec <= 0.0 or self.max_wall_clock_sec > MAX_WALL_CLOCK_SEC_HARD_CAP:
            raise OmniMorphExitError(
                f"max_wall_clock_sec={self.max_wall_clock_sec} violates RFC 0124 hard cap "
                f"(0, {MAX_WALL_CLOCK_SEC_HARD_CAP}] s (NEG-124-05).",
                exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                diagnostics={
                    "max_wall_clock_sec": self.max_wall_clock_sec,
                    "rule_id": "NEG-124-05",
                },
                agent_fix_hint=(
                    f"Set max_wall_clock_sec <= {MAX_WALL_CLOCK_SEC_HARD_CAP:.0f} seconds."
                ),
            )

    def run(
        self,
        spec: MorphTargetSpec,
        *,
        requested_models: Sequence[str] = (),
        requested_uv_spaces: Sequence[str] = (),
        donor: DonorAssetMetadata | None = None,
        mesh_signals: Mapping[str, MeshInspectionSignal] | None = None,
        image_signals: Mapping[str, ImageInspectionSignal] | None = None,
        multiview_ba_reproj_px: float | None = None,
        primary_view_uri: str | None = None,
    ) -> MorphRunResult:
        """Execute the full Phase 0 -> Phase 4 transactional morph loop.

        Never leaks raw exceptions; always maps terminal states onto the exact RFC 0124
        deterministic exit codes ``0 / 10 / 20 / 30 / 40 / 50``.
        """
        t0 = self._clock()
        initial_route = self.select_initial_route(spec)
        freeze_spec = compile_dual_level_freeze(spec.text_constraint, category=spec.category)
        active_tx_id: str | None = None
        lane: EvalLicenseLane = "commercial" if spec.commercial_only else "research_eval"
        resolved_base_uri = spec.base_asset_uri or (
            donor.uri if donor is not None else f"donor-pool://unresolved/{spec.category}"
        )
        warnings: list[str] = list(freeze_spec.transition_buffer_warnings)
        iterations: list[IterationRecord] = []
        current_route: MorphRouteId = initial_route
        last_gate_report: DomainGateReport | None = None
        last_diff_report: OmniDiffReport | None = None
        last_hotspots: tuple[SpatialDiffHotspot, ...] = ()
        m2_blocked_by_ai = False

        try:
            # 0. Budget contract validation
            self._validate_budgets()

            # 1. Phase 0: SanitizeAndAlign (ExitCode 10 on SPDX/contract, ExitCode 20 on AbortConflict)
            pack = self.sanitizer.sanitize(
                spec,
                requested_models=requested_models,
                requested_uv_spaces=requested_uv_spaces,
                donor=donor,
                mesh_signals=mesh_signals,
                image_signals=image_signals,
                multiview_ba_reproj_px=multiview_ba_reproj_px,
                primary_view_uri=primary_view_uri,
                raise_on_abort=False,
            )
            lane = pack.license_lane
            resolved_base_uri = pack.resolved_base_uri
            warnings = list(pack.conflict_warnings)

            if pack.abort_recommended:
                return MorphRunResult(
                    task_id=spec.task_id,
                    category=spec.category,
                    license_lane=lane,
                    exit_code=EXIT_CONFLICT_OR_GATE_ABORT,
                    status="aborted_conflict",
                    resolved_base_uri=resolved_base_uri,
                    selected_initial_route=initial_route,
                    final_route=current_route,
                    freeze_spec=freeze_spec,
                    iterations=(),
                    final_gate_report=None,
                    final_diff_report=None,
                    diagnostic_hotspots=(),
                    rolled_back_to_base=True,
                    committed_tx_group_id=None,
                    total_wall_clock_sec=max(0.0, self._clock() - t0),
                    conflict_warnings=tuple(warnings),
                    message=f"AbortConflict in Phase 0: {pack.abort_reason}",
                )

            # 2. Backend availability check (ExitCode 30 fail-closed)
            self.executor.check_backend_health()

            # 3. Iterative transactional execution loop (Tier 0 -> Tier 1 -> Tier 2)
            eval_profile = category_to_eval_profile(spec.category)
            best_score: float | None = None
            non_improving_streak = 0

            for it in range(1, self.max_iterations + 1):
                elapsed = max(0.0, self._clock() - t0)
                if elapsed >= self.max_wall_clock_sec:
                    return MorphRunResult(
                        task_id=spec.task_id,
                        category=spec.category,
                        license_lane=lane,
                        exit_code=EXIT_BUDGET_CIRCUIT_BREAKER,
                        status="aborted_budget",
                        resolved_base_uri=resolved_base_uri,
                        selected_initial_route=initial_route,
                        final_route=current_route,
                        freeze_spec=freeze_spec,
                        iterations=tuple(iterations),
                        final_gate_report=last_gate_report,
                        final_diff_report=last_diff_report,
                        diagnostic_hotspots=last_hotspots,
                        rolled_back_to_base=True,
                        committed_tx_group_id=None,
                        total_wall_clock_sec=elapsed,
                        conflict_warnings=tuple(warnings),
                        m2_escalation_blocked_by_ai_defect=m2_blocked_by_ai,
                        message=(
                            f"Wall-clock circuit breaker tripped before iteration {it}: "
                            f"{elapsed:.2f}s >= {self.max_wall_clock_sec:.1f}s (NEG-124-05)."
                        ),
                    )

                freeze_contract = DualLevelFreezeContract.from_spec(
                    task_id=spec.task_id,
                    route_id=current_route,
                    iteration=it,
                    freeze_spec=freeze_spec,
                    max_iterations=self.max_iterations,
                    max_wall_clock_sec=self.max_wall_clock_sec,
                )

                active_tx_id = self.executor.tx_open_group(
                    freeze_contract.group_label,
                    freeze_contract,
                )
                outcome = self.executor.execute_route_step(
                    tx_group_id=active_tx_id,
                    route_id=current_route,
                    iteration=it,
                    pack=pack,
                    spec=spec,
                    freeze_contract=freeze_contract,
                    prev_hotspots=last_hotspots,
                )

                gate_report = evaluate_domain_gates(
                    eval_profile,
                    pack=pack,
                    outcome=outcome,
                    freeze_contract=freeze_contract,
                    allow_preview_tier2=self.allow_preview_tier2,
                )
                last_gate_report = gate_report
                last_diff_report = outcome.diff_verdict.report
                last_hotspots = outcome.diff_verdict.report.hotspots
                iter_elapsed = max(0.0, self._clock() - t0)

                # Hard contract / DualLevelFreeze / NEG-124-01 violations fail closed with Exit 10
                is_freeze_or_contract_breach = (
                    outcome.frozen_scope_violated
                    or outcome.raw_rgb_uncalibrated_bypass
                    or (
                        outcome.route_id == "M1-C"
                        and outcome.rest_mesh_modified
                        and any(p.endswith("/rest_positions") for p in freeze_contract.path_locks)
                    )
                )
                if is_freeze_or_contract_breach:
                    self.executor.tx_rollback_group(
                        active_tx_id,
                        reason="DualLevelFreezeContract or NEG-124-01 violation",
                    )
                    iterations.append(
                        IterationRecord(
                            iteration=it,
                            route_id=current_route,
                            tx_group_id=active_tx_id,
                            active_profiles=outcome.active_profiles,
                            primary_metric_score=gate_report.primary_metric_score,
                            gate_report=gate_report,
                            diff_report=outcome.diff_verdict.report,
                            hotspots=last_hotspots,
                            committed=False,
                            rolled_back=True,
                            elapsed_sec=iter_elapsed,
                        )
                    )
                    active_tx_id = None
                    return MorphRunResult(
                        task_id=spec.task_id,
                        category=spec.category,
                        license_lane=lane,
                        exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                        status="aborted_contract",
                        resolved_base_uri=resolved_base_uri,
                        selected_initial_route=initial_route,
                        final_route=current_route,
                        freeze_spec=freeze_spec,
                        iterations=tuple(iterations),
                        final_gate_report=gate_report,
                        final_diff_report=outcome.diff_verdict.report,
                        diagnostic_hotspots=last_hotspots,
                        rolled_back_to_base=True,
                        committed_tx_group_id=None,
                        total_wall_clock_sec=iter_elapsed,
                        conflict_warnings=tuple(warnings),
                        m2_escalation_blocked_by_ai_defect=m2_blocked_by_ai,
                        message=(
                            "Contract/Freeze violation detected; transaction rolled back "
                            f"(redlines={list(gate_report.negative_redline_hits)})."
                        ),
                    )

                if gate_report.overall_passed:
                    self.executor.tx_commit_group(active_tx_id, freeze_contract, outcome)
                    committed_id = active_tx_id
                    active_tx_id = None
                    iterations.append(
                        IterationRecord(
                            iteration=it,
                            route_id=current_route,
                            tx_group_id=committed_id,
                            active_profiles=outcome.active_profiles,
                            primary_metric_score=gate_report.primary_metric_score,
                            gate_report=gate_report,
                            diff_report=outcome.diff_verdict.report,
                            hotspots=last_hotspots,
                            committed=True,
                            rolled_back=False,
                            elapsed_sec=iter_elapsed,
                        )
                    )
                    return MorphRunResult(
                        task_id=spec.task_id,
                        category=spec.category,
                        license_lane=lane,
                        exit_code=EXIT_OK,
                        status="ok",
                        resolved_base_uri=resolved_base_uri,
                        selected_initial_route=initial_route,
                        final_route=current_route,
                        freeze_spec=freeze_spec,
                        iterations=tuple(iterations),
                        final_gate_report=gate_report,
                        final_diff_report=outcome.diff_verdict.report,
                        diagnostic_hotspots=last_hotspots,
                        rolled_back_to_base=False,
                        committed_tx_group_id=committed_id,
                        total_wall_clock_sec=iter_elapsed,
                        conflict_warnings=tuple(warnings),
                        m2_escalation_blocked_by_ai_defect=m2_blocked_by_ai,
                        message=(
                            f"All Tier 0/1/2 domain gates passed on iteration {it} via "
                            f"route {current_route}."
                        ),
                    )

                # Failed gates -> rollback transaction immediately
                self.executor.tx_rollback_group(
                    active_tx_id,
                    reason=(
                        f"Gate failure at iter {it}: t0={len(gate_report.tier0_violations)}, "
                        f"t1={len(gate_report.tier1_violations)}, "
                        f"t2={len(gate_report.tier2_violations)}"
                    ),
                )
                rolled_tx_id = active_tx_id
                active_tx_id = None

                # Track monotonic primary-metric improvement
                score = gate_report.primary_metric_score
                if best_score is None or score > best_score + 1e-4:
                    best_score = score
                    non_improving_streak = 0
                else:
                    non_improving_streak += 1

                # Decide automatic M1 -> M2 escalation guarded by NEG-124-07
                escalated_to: MorphRouteId | None = None
                topo_hint = outcome.diff_verdict.report.topology_switch_hint
                if current_route != "M2" and topo_hint in _ESCALATION_HINTS:
                    if self.has_zero_confidence_ai_defect(pack):
                        m2_blocked_by_ai = True
                        warnings.append(
                            f"NEG-124-07: blocked M2 escalation ({topo_hint}) because sanitized "
                            "reference contains AI defect region with confidence=0.0."
                        )
                    else:
                        escalated_to = "M2"

                iterations.append(
                    IterationRecord(
                        iteration=it,
                        route_id=current_route,
                        tx_group_id=rolled_tx_id,
                        active_profiles=outcome.active_profiles,
                        primary_metric_score=score,
                        gate_report=gate_report,
                        diff_report=outcome.diff_verdict.report,
                        hotspots=last_hotspots,
                        committed=False,
                        rolled_back=True,
                        escalated_to_route=escalated_to,
                        elapsed_sec=iter_elapsed,
                    )
                )

                if escalated_to is not None:
                    current_route = escalated_to

                # Circuit breaker checks (NEG-124-05 -> ExitCode 40)
                if iter_elapsed >= self.max_wall_clock_sec:
                    return MorphRunResult(
                        task_id=spec.task_id,
                        category=spec.category,
                        license_lane=lane,
                        exit_code=EXIT_BUDGET_CIRCUIT_BREAKER,
                        status="aborted_budget",
                        resolved_base_uri=resolved_base_uri,
                        selected_initial_route=initial_route,
                        final_route=current_route,
                        freeze_spec=freeze_spec,
                        iterations=tuple(iterations),
                        final_gate_report=gate_report,
                        final_diff_report=outcome.diff_verdict.report,
                        diagnostic_hotspots=last_hotspots,
                        rolled_back_to_base=True,
                        committed_tx_group_id=None,
                        total_wall_clock_sec=iter_elapsed,
                        conflict_warnings=tuple(warnings),
                        m2_escalation_blocked_by_ai_defect=m2_blocked_by_ai,
                        message=(
                            f"Wall-clock circuit breaker tripped after iteration {it}: "
                            f"{iter_elapsed:.2f}s >= {self.max_wall_clock_sec:.1f}s (NEG-124-05)."
                        ),
                    )

                if non_improving_streak >= MAX_CONSECUTIVE_NON_IMPROVING:
                    return MorphRunResult(
                        task_id=spec.task_id,
                        category=spec.category,
                        license_lane=lane,
                        exit_code=EXIT_BUDGET_CIRCUIT_BREAKER,
                        status="aborted_budget",
                        resolved_base_uri=resolved_base_uri,
                        selected_initial_route=initial_route,
                        final_route=current_route,
                        freeze_spec=freeze_spec,
                        iterations=tuple(iterations),
                        final_gate_report=gate_report,
                        final_diff_report=outcome.diff_verdict.report,
                        diagnostic_hotspots=last_hotspots,
                        rolled_back_to_base=True,
                        committed_tx_group_id=None,
                        total_wall_clock_sec=iter_elapsed,
                        conflict_warnings=tuple(warnings),
                        m2_escalation_blocked_by_ai_defect=m2_blocked_by_ai,
                        message=(
                            f"Circuit breaker tripped after {non_improving_streak} consecutive "
                            f"iterations without monotonic primary-metric improvement (NEG-124-05)."
                        ),
                    )

            # Reached max_iterations without passing all gates -> ExitCode 40
            total_elapsed = max(0.0, self._clock() - t0)
            return MorphRunResult(
                task_id=spec.task_id,
                category=spec.category,
                license_lane=lane,
                exit_code=EXIT_BUDGET_CIRCUIT_BREAKER,
                status="aborted_budget",
                resolved_base_uri=resolved_base_uri,
                selected_initial_route=initial_route,
                final_route=current_route,
                freeze_spec=freeze_spec,
                iterations=tuple(iterations),
                final_gate_report=last_gate_report,
                final_diff_report=last_diff_report,
                diagnostic_hotspots=last_hotspots,
                rolled_back_to_base=True,
                committed_tx_group_id=None,
                total_wall_clock_sec=total_elapsed,
                conflict_warnings=tuple(warnings),
                m2_escalation_blocked_by_ai_defect=m2_blocked_by_ai,
                message=(
                    f"Iteration budget exhausted ({self.max_iterations}/{self.max_iterations}); "
                    "base asset safely rolled back (NEG-124-05)."
                ),
            )

        except OmniMorphExitError as exc:
            if active_tx_id is not None:
                self.executor.tx_rollback_group(active_tx_id, reason=str(exc))
            code = exc.exit_code_int
            status_map: dict[int, MorphRunStatus] = {
                EXIT_CONTRACT_OR_SPDX_VIOLATION: "aborted_contract",
                EXIT_CONFLICT_OR_GATE_ABORT: "aborted_conflict",
                EXIT_BACKEND_UNAVAILABLE: "aborted_backend",
                EXIT_BUDGET_CIRCUIT_BREAKER: "aborted_budget",
                EXIT_INTERNAL_ERROR: "internal_error",
            }
            return MorphRunResult(
                task_id=spec.task_id,
                category=spec.category,
                license_lane=lane,
                exit_code=code,
                status=status_map.get(code, "aborted_contract"),
                resolved_base_uri=resolved_base_uri,
                selected_initial_route=initial_route,
                final_route=current_route,
                freeze_spec=freeze_spec,
                iterations=tuple(iterations),
                final_gate_report=last_gate_report,
                final_diff_report=last_diff_report,
                diagnostic_hotspots=last_hotspots,
                rolled_back_to_base=True,
                committed_tx_group_id=None,
                total_wall_clock_sec=max(0.0, self._clock() - t0),
                conflict_warnings=tuple(warnings),
                m2_escalation_blocked_by_ai_defect=m2_blocked_by_ai,
                message=str(exc),
            )
        except Exception as exc:
            if active_tx_id is not None:
                self.executor.tx_rollback_group(active_tx_id, reason=f"internal_error: {exc}")
            return MorphRunResult(
                task_id=spec.task_id,
                category=spec.category,
                license_lane=lane,
                exit_code=EXIT_INTERNAL_ERROR,
                status="internal_error",
                resolved_base_uri=resolved_base_uri,
                selected_initial_route=initial_route,
                final_route=current_route,
                freeze_spec=freeze_spec,
                iterations=tuple(iterations),
                final_gate_report=last_gate_report,
                final_diff_report=last_diff_report,
                diagnostic_hotspots=last_hotspots,
                rolled_back_to_base=True,
                committed_tx_group_id=None,
                total_wall_clock_sec=max(0.0, self._clock() - t0),
                conflict_warnings=tuple(warnings),
                m2_escalation_blocked_by_ai_defect=m2_blocked_by_ai,
                message=f"Unexpected internal error: {type(exc).__name__}: {exc}",
            )
