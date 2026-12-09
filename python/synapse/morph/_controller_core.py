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

from collections import deque
from collections.abc import Mapping, Sequence

from synapse.inspect.face_jev_critic import (
    FaceJevAuditReport,
    FaceJevCritic,
    FaceJevObservation,
    MockFaceJevTransport,
)
from synapse.metrics.face_texture import FaceTexMetricsReport
from synapse.morph._controller_gates import (
    LRU_PROFILE_CAP,
    ROUTE_ACTIVE_PROFILES,
    ROUTE_MCP_TOOLS,
    DualLevelFreezeContract,
    MorphRouteId,
    Tier0AnatomyReport,
    Tier2OpticalReport,
    TxStepOutcome,
)
from synapse.morph._controller_sim import (
    SimulatedStepPlan,
)
from synapse.morph.attribution import (
    DualDomainFreezeResult,
    ExpressionAuDecouplingResult,
    PoseBracketedIdResult,
    VisibilityBaResult,
)
from synapse.morph.diff_engine import OmniDiffGateVerdict
from synapse.morph.schemas import (
    EXIT_BACKEND_UNAVAILABLE,
    EXIT_CONTRACT_OR_SPDX_VIOLATION,
    AssetCategory,
    EvalLicenseLane,
    MorphTargetSpec,
    NormalizedTargetPack,
    OmniDiffReport,
    OmniMorphExitError,
    SpatialDiffHotspot,
)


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
