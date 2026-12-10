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

import time
from collections.abc import Callable, Mapping, Sequence

from synapse.morph._controller_core import (
    SimulatedForgeKitExecutor,
)
from synapse.morph._controller_gates import (
    _ESCALATION_HINTS,
    MAX_CONSECUTIVE_NON_IMPROVING,
    MAX_ITERATIONS_HARD_CAP,
    MAX_WALL_CLOCK_SEC_HARD_CAP,
    DualLevelFreezeContract,
    ForgeKitRouteExecutor,
    IterationRecord,
    MorphDomainGateReport,
    MorphRouteId,
    MorphRunResult,
    MorphRunStatus,
    category_to_eval_profile,
)
from synapse.morph._controller_sim import (
    evaluate_domain_gates,
)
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
    DonorAssetMetadata,
    EvalLicenseLane,
    ImageInspectionSignal,
    MeshInspectionSignal,
    MorphTargetSpec,
    NormalizedTargetPack,
    OmniDiffReport,
    OmniMorphExitError,
    SpatialDiffHotspot,
)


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
        last_gate_report: MorphDomainGateReport | None = None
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
