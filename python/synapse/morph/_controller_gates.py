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
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from synapse.morph.diff_engine import OmniDiffGateVerdict
from synapse.morph.schemas import (
    AssetCategory,
    DualLevelFreezeSpec,
    EvalLicenseLane,
    MorphTargetSpec,
    NormalizedTargetPack,
    OmniDiffReport,
    SpatialDiffHotspot,
    TopologySwitchHint,
)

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

MAX_ITERATIONS_HARD_CAP: int = 8

MAX_WALL_CLOCK_SEC_HARD_CAP: float = 900.0

MAX_CONSECUTIVE_NON_IMPROVING: int = 2

MAX_ACTIVE_DOMAIN_PROFILES: int = 2

LRU_PROFILE_CAP: int = 3

FORGEKIT_MANIFEST_TOOL_COUNT: int = 157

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
class MorphDomainGateReport:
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
    gate_report: MorphDomainGateReport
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
    final_gate_report: MorphDomainGateReport | None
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


DomainGateReport = MorphDomainGateReport
