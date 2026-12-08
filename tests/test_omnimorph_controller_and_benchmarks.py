# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Comprehensive tests for RFC 0124 Phase 3-4: OmniMorphController, CLI, Slice-0 & 46 Benchmarks.

Covers PLAN-0192 PR-192-12:
- Full ``OmniMorphController`` state machine & all 6 deterministic exit codes (0/10/20/30/40/50)
- Route dispatch & automatic M1 <-> M2 escalation guarded by ``NEG-124-07``
- All 10 negative-mutation red-light assertions (``NEG-124-01..10`` -> 10/10 red)
- ``run_slice0_pilots()`` (``S0-1..6`` all PASS with concrete numerical readouts)
- All 46 golden benchmark cases (12 Glassware + 16 Face-Expr-3View + 18 Character-Morph)
- ``synapse morph`` CLI subcommand exit codes (0, 10, 20, 30, 40, 50), ``--dry-run``,
  ``--slice0``, ``--benchmark``, ``--out``, and ``--help``
"""

from __future__ import annotations

import json
import sys
from io import StringIO
from pathlib import Path
from typing import Any

from synapse.cli import main_synapse
from synapse.morph import (
    BENCHMARK_SUITE_NAMES,
    EXIT_BACKEND_UNAVAILABLE,
    EXIT_BUDGET_CIRCUIT_BREAKER,
    EXIT_CONFLICT_OR_GATE_ABORT,
    EXIT_CONTRACT_OR_SPDX_VIOLATION,
    EXIT_INTERNAL_ERROR,
    EXIT_OK,
    EXPECTED_CASE_COUNTS,
    FORGEKIT_MANIFEST_TOOL_COUNT,
    LRU_PROFILE_CAP,
    MAX_ACTIVE_DOMAIN_PROFILES,
    TIER_GIT_MAX_MIB,
    DonorAssetMetadata,
    ImageInspectionSignal,
    ImageReference,
    MorphTargetSpec,
    OmniMorphController,
    SimulatedForgeKitExecutor,
    SimulatedStepPlan,
    SpatialDiffHotspot,
    TextDeltaConstraint,
    Tier0AnatomyReport,
    Tier2OpticalReport,
    build_rfc0124_benchmark_catalog,
    run_benchmark_suite,
    run_slice0_pilots,
)


def _capture_cli(args: list[str]) -> tuple[int, str, str]:
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = buf_out = StringIO()
    sys.stderr = buf_err = StringIO()
    try:
        code = main_synapse(args)
    except SystemExit as exc:
        code = int(exc.code) if exc.code is not None else 0
    finally:
        sys.stdout, sys.stderr = old_out, old_err
    return code, buf_out.getvalue(), buf_err.getvalue()


def _glass_spec(task_id: str = "test-glass") -> MorphTargetSpec:
    return MorphTargetSpec(
        task_id=task_id,
        category="axisymmetric_prop",
        base_asset_uri="vault://glassware/bordeaux_master.glb",
        image_refs=(
            ImageReference(
                image_uri="file:///ref/flute.png",
                view_hint="front",
                provenance="real_photo",
                foreground_mask_uri="file:///ref/flute_mask.png",
            ),
        ),
        text_constraint=TextDeltaConstraint(
            raw_prompt="Morph Bordeaux glass into slender flute",
            target_regions=("bowl", "stem"),
            intent_layer="rest_shape",
        ),
        commercial_only=True,
    )


def _face_m1c_spec(task_id: str = "test-face-m1c") -> MorphTargetSpec:
    return MorphTargetSpec(
        task_id=task_id,
        category="character_face",
        base_asset_uri="vault://heads/dervgen_head_v1.glb",
        image_refs=(
            ImageReference(
                image_uri="file:///ref/f0.png", view_hint="front", provenance="studio_scan"
            ),
            ImageReference(
                image_uri="file:///ref/f35.png",
                view_hint="three_quarter",
                provenance="studio_scan",
            ),
            ImageReference(
                image_uri="file:///ref/f70.png", view_hint="side_70", provenance="studio_scan"
            ),
        ),
        text_constraint=TextDeltaConstraint(
            raw_prompt="Lift mouth corners +15%, freeze eyes and cheeks",
            target_regions=("mouth",),
            frozen_regions=("eyes", "cheeks"),
            intent_layer="pose_expr",
        ),
        commercial_only=True,
    )


# ---------------------------------------------------------------------------
# 1. OmniMorphController State Machine & All 6 Exit Codes (0/10/20/30/40/50)
# ---------------------------------------------------------------------------


class TestOmniMorphControllerStateMachine:
    """Verify full controller state machine, route escalation, LRU caps, and all 6 exit codes."""

    def test_exit_0_m1a_convergence_and_profile_lru_caps(self) -> None:
        executor = SimulatedForgeKitExecutor()
        ctrl = OmniMorphController(executor=executor)
        res = ctrl.run(_glass_spec())

        assert res.exit_code == EXIT_OK
        assert res.status == "ok"
        assert res.selected_initial_route == "M1-A"
        assert res.final_route == "M1-A"
        assert res.committed_tx_group_id is not None
        assert res.rolled_back_to_base is False
        assert len(res.iterations) == 1
        assert res.iterations[0].committed is True
        assert executor.max_concurrent_profiles_seen <= MAX_ACTIVE_DOMAIN_PROFILES
        assert len(executor.lru_profiles) <= LRU_PROFILE_CAP

    def test_auto_escalation_m1a_to_m2_on_faceted_remodel(self) -> None:
        executor = SimulatedForgeKitExecutor(
            route_plans={
                "M1-A": SimulatedStepPlan(
                    silhouette_iou=0.80,
                    contour_chamfer_norm=0.032,
                    radial_profile_rmse=0.095,
                    topology_switch_hint="faceted_remodel",
                    hotspots=(
                        SpatialDiffHotspot(
                            region_id="bowl",
                            severity=0.82,
                            metric_name="profile_delta",
                            value=0.095,
                            remediation_hint="Escalate M1-A -> M2 faceted_remodel.",
                        ),
                    ),
                    tier0=Tier0AnatomyReport(is_manifold=True, min_dual_wall_clearance_mm=1.8),
                    tier2=Tier2OpticalReport(lpips=0.17, ssim=0.81, roughness_p95=0.10),
                ),
                "M2": SimulatedStepPlan(
                    silhouette_iou=0.968,
                    contour_chamfer_norm=0.008,
                    radial_profile_rmse=0.014,
                    turntable_roundness_err_pct=0.9,
                    tier0=Tier0AnatomyReport(is_manifold=True, min_dual_wall_clearance_mm=2.1),
                    tier2=Tier2OpticalReport(lpips=0.08, ssim=0.93, roughness_p95=0.09),
                ),
            }
        )
        ctrl = OmniMorphController(executor=executor)
        res = ctrl.run(_glass_spec("test-escalate-m2"))

        assert res.exit_code == EXIT_OK
        assert res.selected_initial_route == "M1-A"
        assert res.final_route == "M2"
        assert len(res.iterations) == 2
        assert res.iterations[0].rolled_back is True
        assert res.iterations[0].escalated_to_route == "M2"
        assert res.iterations[1].committed is True
        assert executor.max_concurrent_profiles_seen <= MAX_ACTIVE_DOMAIN_PROFILES
        assert len(executor.lru_profiles) <= LRU_PROFILE_CAP

    def test_exit_10_spdx_violation_and_invalid_budgets(self) -> None:
        ctrl = OmniMorphController()
        res_spdx = ctrl.run(
            _face_m1c_spec(),
            requested_models=("sam2", "arcface_r100"),
            requested_uv_spaces=("flame_2023",),
        )
        assert res_spdx.exit_code == EXIT_CONTRACT_OR_SPDX_VIOLATION
        assert res_spdx.status == "aborted_contract"
        assert res_spdx.rolled_back_to_base is True

        # Hard budget caps (>8 iterations or >900s) fail closed with ExitCode 10
        res_bad_iter = OmniMorphController(max_iterations=12).run(_glass_spec())
        assert res_bad_iter.exit_code == EXIT_CONTRACT_OR_SPDX_VIOLATION
        res_bad_time = OmniMorphController(max_wall_clock_sec=1200.0).run(_glass_spec())
        assert res_bad_time.exit_code == EXIT_CONTRACT_OR_SPDX_VIOLATION

    def test_exit_20_irreconcilable_abort_conflict(self) -> None:
        ctrl = OmniMorphController()
        res = ctrl.run(_face_m1c_spec(), multiview_ba_reproj_px=12.4)
        assert res.exit_code == EXIT_CONFLICT_OR_GATE_ABORT
        assert res.status == "aborted_conflict"
        assert res.rolled_back_to_base is True
        assert len(res.iterations) == 0

    def test_exit_30_backend_unavailable_fails_closed(self) -> None:
        executor = SimulatedForgeKitExecutor(
            backend_available=False,
            unavailable_service="aether_geo_worker:8086",
        )
        ctrl = OmniMorphController(executor=executor)
        res = ctrl.run(_glass_spec())
        assert res.exit_code == EXIT_BACKEND_UNAVAILABLE
        assert res.status == "aborted_backend"
        assert res.rolled_back_to_base is True
        assert executor.asset_state == "base_v0"

    def test_exit_40_stagnation_2_consecutive_non_improving_iterations(self) -> None:
        # Iter 1 sets best_score; iter 2 and iter 3 fail to improve -> trips circuit breaker at iter 3
        stagnant_plan = SimulatedStepPlan(
            silhouette_iou=0.82,
            contour_chamfer_norm=0.028,
            radial_profile_rmse=0.065,
            hotspots=(
                SpatialDiffHotspot(
                    region_id="stem",
                    severity=0.65,
                    metric_name="profile_delta",
                    value=0.065,
                    remediation_hint="Refine stem knot height.",
                ),
            ),
            tier0=Tier0AnatomyReport(is_manifold=True, min_dual_wall_clearance_mm=1.5),
            tier2=Tier2OpticalReport(lpips=0.16, ssim=0.81, roughness_p95=0.09),
        )
        executor = SimulatedForgeKitExecutor(step_plans=(stagnant_plan,))
        ctrl = OmniMorphController(executor=executor, max_iterations=8)
        res = ctrl.run(_glass_spec("test-stagnate"))

        assert res.exit_code == EXIT_BUDGET_CIRCUIT_BREAKER
        assert res.status == "aborted_budget"
        assert res.rolled_back_to_base is True
        assert len(res.iterations) == 3
        assert len(res.diagnostic_hotspots) >= 1
        assert res.diagnostic_hotspots[0].region_id == "stem"
        assert executor.asset_state == "base_v0"

    def test_exit_40_max_iterations_8_exhausted_despite_small_monotonic_gains(self) -> None:
        plans = tuple(
            SimulatedStepPlan(
                silhouette_iou=0.80 + 0.01 * i,  # improves each round but stays < 0.94
                contour_chamfer_norm=0.025,
                radial_profile_rmse=0.055 - 0.002 * i,
                tier0=Tier0AnatomyReport(is_manifold=True, min_dual_wall_clearance_mm=1.5),
                tier2=Tier2OpticalReport(lpips=0.15, ssim=0.82, roughness_p95=0.10),
            )
            for i in range(8)
        )
        executor = SimulatedForgeKitExecutor(step_plans=plans)
        ctrl = OmniMorphController(executor=executor, max_iterations=8)
        res = ctrl.run(_glass_spec("test-max-8-iters"))

        assert res.exit_code == EXIT_BUDGET_CIRCUIT_BREAKER
        assert len(res.iterations) == 8
        assert res.rolled_back_to_base is True
        assert executor.asset_state == "base_v0"

    def test_exit_40_wall_clock_900s_circuit_breaker(self) -> None:
        ticks = iter([0.0, 100.0, 905.0, 906.0])
        executor = SimulatedForgeKitExecutor(
            step_plans=(
                SimulatedStepPlan(
                    silhouette_iou=0.85,
                    radial_profile_rmse=0.05,
                    tier0=Tier0AnatomyReport(is_manifold=True, min_dual_wall_clearance_mm=1.5),
                ),
            )
        )
        ctrl = OmniMorphController(
            executor=executor,
            max_iterations=8,
            max_wall_clock_sec=900.0,
            clock=lambda: next(ticks),
        )
        res = ctrl.run(_glass_spec("test-wall-clock"))
        assert res.exit_code == EXIT_BUDGET_CIRCUIT_BREAKER
        assert res.rolled_back_to_base is True
        assert res.total_wall_clock_sec >= 900.0

    def test_exit_50_unexpected_internal_error_rolls_back_safely(self) -> None:
        executor = SimulatedForgeKitExecutor(raise_internal_error=True)
        ctrl = OmniMorphController(executor=executor)
        res = ctrl.run(_glass_spec("test-internal-err"))

        assert res.exit_code == EXIT_INTERNAL_ERROR
        assert res.status == "internal_error"
        assert res.rolled_back_to_base is True
        assert len(executor.rolled_back_groups) == 1
        assert executor.asset_state == "base_v0"


# ---------------------------------------------------------------------------
# 2. All 10 Negative-Mutation Red-Light Assertions (NEG-124-01..10)
# ---------------------------------------------------------------------------


class TestNegativeRedlinesNEG124:
    """Explicit 10/10 red-light verification for NEG-124-01 through NEG-124-10."""

    def test_neg_124_01_uncalibrated_raw_rgb_bypass_red(self) -> None:
        executor = SimulatedForgeKitExecutor(
            step_plans=(SimulatedStepPlan(raw_rgb_uncalibrated_bypass=True),)
        )
        res = OmniMorphController(executor=executor).run(_glass_spec())
        assert res.exit_code == EXIT_CONTRACT_OR_SPDX_VIOLATION
        assert res.final_gate_report is not None
        assert "NEG-124-01" in res.final_gate_report.negative_redline_hits

    def test_neg_124_02_preview_renderer_or_thin_walled_glass_red(self) -> None:
        executor = SimulatedForgeKitExecutor(
            step_plans=(
                SimulatedStepPlan(
                    silhouette_iou=0.97,
                    radial_profile_rmse=0.012,
                    tier0=Tier0AnatomyReport(is_manifold=True, min_dual_wall_clearance_mm=1.5),
                    tier2=Tier2OpticalReport(renderer_backend="preview", thin_walled=True),
                ),
            )
        )
        res = OmniMorphController(executor=executor, max_iterations=2).run(_glass_spec())
        assert res.exit_code != EXIT_OK
        assert res.rolled_back_to_base is True
        assert res.final_gate_report is not None
        assert res.final_gate_report.tier2_passed is False
        assert "NEG-124-02" in res.final_gate_report.negative_redline_hits

    def test_neg_124_03_vlm_cannot_bypass_tier0_physics_anatomy_gate(self) -> None:
        executor = SimulatedForgeKitExecutor(
            step_plans=(
                SimulatedStepPlan(
                    vlm_override_attempted=True,
                    tier0=Tier0AnatomyReport(
                        is_manifold=True,
                        loop_guard_5pole_count=2,
                        cornea_clearance_mm=0.02,  # eyelid clip
                    ),
                    tier2=Tier2OpticalReport(jev_cleanliness_score=1.0),
                ),
            )
        )
        res = OmniMorphController(executor=executor, max_iterations=2).run(_face_m1c_spec())
        assert res.exit_code != EXIT_OK
        assert res.final_gate_report is not None
        assert res.final_gate_report.tier0_passed is False
        assert "NEG-124-03" in res.final_gate_report.negative_redline_hits

    def test_neg_124_04_non_monotonic_profile_warp_and_asymmetric_sculpt_red(self) -> None:
        executor = SimulatedForgeKitExecutor(
            step_plans=(
                SimulatedStepPlan(
                    turntable_roundness_err_pct=3.8,
                    tier0=Tier0AnatomyReport(
                        is_manifold=True,
                        min_dual_wall_clearance_mm=1.5,
                        monotonic_profile_warp_valid=False,
                        unconstrained_axisymmetric_sculpt=True,
                    ),
                ),
            )
        )
        res = OmniMorphController(executor=executor, max_iterations=2).run(_glass_spec())
        assert res.exit_code != EXIT_OK
        assert res.final_gate_report is not None
        assert res.final_gate_report.tier0_passed is False
        assert "NEG-124-04" in res.final_gate_report.negative_redline_hits

    def test_neg_124_05_circuit_breaker_enforced(self) -> None:
        # Stagnation trips ExitCode 40 well before infinite looping
        bad_plan = SimulatedStepPlan(
            silhouette_iou=0.80,
            radial_profile_rmse=0.07,
            tier0=Tier0AnatomyReport(is_manifold=True, min_dual_wall_clearance_mm=1.5),
        )
        res = OmniMorphController(
            executor=SimulatedForgeKitExecutor(step_plans=(bad_plan,)),
            max_iterations=8,
        ).run(_glass_spec())
        assert res.exit_code == EXIT_BUDGET_CIRCUIT_BREAKER
        assert res.rolled_back_to_base is True

    def test_neg_124_06_pose_expr_welded_into_rest_mesh_red(self) -> None:
        executor = SimulatedForgeKitExecutor(
            step_plans=(
                SimulatedStepPlan(
                    rest_mesh_modified=True,
                    frozen_vertex_max_disp_mm=1.2,
                    tier0=Tier0AnatomyReport(
                        is_manifold=True,
                        loop_guard_5pole_count=0,
                        quad_ratio=0.97,
                        cornea_clearance_mm=0.20,
                    ),
                ),
            )
        )
        res = OmniMorphController(executor=executor).run(_face_m1c_spec())
        assert res.exit_code == EXIT_CONTRACT_OR_SPDX_VIOLATION
        assert res.rolled_back_to_base is True
        assert res.final_gate_report is not None
        assert "NEG-124-06" in res.final_gate_report.negative_redline_hits

    def test_neg_124_07_ai_defect_confidence_zero_strictly_blocks_m2_escalation(self) -> None:
        # Supply two views: one valid high-trust photo + one AI 6-finger view (confidence=0.0)
        # Global mean confidence is ~0.45 (>= 0.35), target_region has a valid view, so Phase 0
        # does not abort globally — yet M2 escalation MUST be strictly blocked by NEG-124-07!
        spec = MorphTargetSpec(
            task_id="test-neg-07-m2-block",
            category="axisymmetric_prop",
            base_asset_uri="vault://glassware/bordeaux_master.glb",
            image_refs=(
                ImageReference(
                    image_uri="file:///ref/real_clean.png",
                    view_hint="front",
                    provenance="real_photo",
                    trust_prior=0.92,
                ),
                ImageReference(
                    image_uri="file:///ref/ai_corrupt_side.png",
                    view_hint="side_70",
                    provenance="ai_generated",
                    trust_prior=0.50,
                ),
            ),
            text_constraint=TextDeltaConstraint(
                raw_prompt="Reprofile glass bowl",
                target_regions=("bowl",),
                intent_layer="rest_shape",
            ),
            commercial_only=True,
        )
        signals = {
            "file:///ref/real_clean.png": ImageInspectionSignal(
                image_uri="file:///ref/real_clean.png",
                region_id="bowl",
            ),
            "file:///ref/ai_corrupt_side.png": ImageInspectionSignal(
                image_uri="file:///ref/ai_corrupt_side.png",
                region_id="side_hand_prop",
                detected_finger_count=6,  # forces confidence=0.0 & usable_signal="ignore"
            ),
        }
        executor = SimulatedForgeKitExecutor(
            route_plans={
                "M1-A": SimulatedStepPlan(
                    silhouette_iou=0.80,
                    radial_profile_rmse=0.09,
                    topology_switch_hint="revolve_reprofile",
                    tier0=Tier0AnatomyReport(is_manifold=True, min_dual_wall_clearance_mm=1.5),
                ),
                "M2": SimulatedStepPlan(
                    silhouette_iou=0.98,
                    radial_profile_rmse=0.01,
                    tier0=Tier0AnatomyReport(is_manifold=True, min_dual_wall_clearance_mm=1.5),
                ),
            }
        )
        res = OmniMorphController(executor=executor, max_iterations=4).run(
            spec,
            image_signals=signals,
        )
        assert res.exit_code == EXIT_BUDGET_CIRCUIT_BREAKER
        assert res.m2_escalation_blocked_by_ai_defect is True
        assert res.final_route == "M1-A"
        assert all(it.route_id != "M2" for it in res.iterations)
        assert any("NEG-124-07" in w for w in res.conflict_warnings)

    def test_neg_124_08_freeze_breach_and_158th_mcp_tool_red(self) -> None:
        # 1) Path lock breach -> ExitCode 10
        exec_freeze = SimulatedForgeKitExecutor(
            step_plans=(
                SimulatedStepPlan(
                    frozen_scope_violated=True,
                    frozen_scope_violation_path="/regions/eyes/rest_positions",
                ),
            )
        )
        res_freeze = OmniMorphController(executor=exec_freeze).run(_face_m1c_spec())
        assert res_freeze.exit_code == EXIT_CONTRACT_OR_SPDX_VIOLATION
        assert res_freeze.final_gate_report is not None
        assert "NEG-124-08" in res_freeze.final_gate_report.negative_redline_hits

        # 2) Manifest tool count == 158 (violates zero net-new tools) -> Tier 0 fail
        exec_158 = SimulatedForgeKitExecutor(
            step_plans=(
                SimulatedStepPlan(
                    manifest_tool_count=FORGEKIT_MANIFEST_TOOL_COUNT + 1,
                    tier0=Tier0AnatomyReport(is_manifold=True, min_dual_wall_clearance_mm=1.5),
                ),
            )
        )
        res_158 = OmniMorphController(executor=exec_158, max_iterations=2).run(_glass_spec())
        assert res_158.exit_code != EXIT_OK
        assert res_158.final_gate_report is not None
        assert res_158.final_gate_report.gate_results["G124-06"] is False

    def test_neg_124_09_open_hair_cards_exempted_while_sdf_penetration_blocked(self) -> None:
        hair_spec = MorphTargetSpec(
            task_id="test-hair-open",
            category="character_hair",
            base_asset_uri="vault://hair/cards_v1.glb",
            image_refs=(
                ImageReference(
                    image_uri="file:///ref/hair.png", view_hint="front", provenance="studio_scan"
                ),
            ),
            commercial_only=True,
        )
        # Legal open Hair Cards (is_manifold=False, is_open_surface=True) MUST PASS
        res_ok = OmniMorphController().run(hair_spec)
        assert res_ok.exit_code == EXIT_OK
        assert res_ok.final_route == "M1-D"
        assert res_ok.final_gate_report is not None
        assert res_ok.final_gate_report.gate_results["G124-11"] is True

        # Hair penetrating head (SDF_head < 1.0 mm) MUST FAIL
        exec_bad = SimulatedForgeKitExecutor(
            step_plans=(
                SimulatedStepPlan(
                    tier0=Tier0AnatomyReport(
                        is_manifold=False,
                        is_open_surface=True,
                        hair_sdf_head_min_mm=-0.5,
                        hair_root_offset_mm=0.1,
                    ),
                ),
            )
        )
        res_bad = OmniMorphController(executor=exec_bad, max_iterations=2).run(hair_spec)
        assert res_bad.exit_code != EXIT_OK
        assert res_bad.final_gate_report is not None
        assert res_bad.final_gate_report.gate_results["G124-11"] is False

    def test_neg_124_10_perfect_jev_critic_never_overrides_failed_hard_gates(self) -> None:
        executor = SimulatedForgeKitExecutor(
            step_plans=(
                SimulatedStepPlan(
                    view_pair_cos={"0_35": 0.62, "35_70": 0.55, "0_70": 0.50},
                    au_passed=False,
                    au_target_err=0.28,
                    au_crosstalk_err=0.19,
                    tier0=Tier0AnatomyReport(
                        is_manifold=True,
                        loop_guard_5pole_count=0,
                        quad_ratio=0.97,
                        cornea_clearance_mm=0.20,
                    ),
                    tier2=Tier2OpticalReport(
                        lpips=0.06,
                        ssim=0.95,
                        jev_cleanliness_score=1.0,  # perfect score must NOT override!
                    ),
                ),
            )
        )
        res = OmniMorphController(executor=executor, max_iterations=2).run(_face_m1c_spec())
        assert res.exit_code != EXIT_OK
        assert res.rolled_back_to_base is True
        assert res.final_gate_report is not None
        assert res.final_gate_report.tier1_passed is False
        assert res.final_gate_report.overall_passed is False
        assert "NEG-124-10" in res.final_gate_report.negative_redline_hits


# ---------------------------------------------------------------------------
# 3. Slice-0 Dual Pilots (S0-1..6) & 46-Case Golden Benchmarks
# ---------------------------------------------------------------------------


class TestSlice0AndBenchmarks:
    """Verify Slice-0 S0-1..6 all PASS and full 46-case benchmark suites meet all thresholds."""

    def test_slice0_pilots_s0_1_to_s0_6_all_pass(self) -> None:
        report = run_slice0_pilots()
        assert report.all_passed is True
        assert len(report.checks) == 6
        check_ids = [c.check_id for c in report.checks]
        assert check_ids == ["S0-1", "S0-2", "S0-3", "S0-4", "S0-5", "S0-6"]
        for chk in report.checks:
            assert chk.passed is True, f"{chk.check_id} failed: {chk.summary}"

        # Concrete numerical checks
        c_map = {c.check_id: c for c in report.checks}
        assert c_map["S0-1"].metrics["forgekit_manifest_tool_count"] == 157
        assert c_map["S0-2"].metrics["calib_mode"] == "dual_ellipse"
        assert c_map["S0-2"].metrics["radial_profile_rmse"] <= 0.03
        assert c_map["S0-2"].metrics["min_dual_wall_clearance_mm"] >= 1.2
        assert c_map["S0-3"].metrics["thin_walled"] is False
        assert c_map["S0-3"].metrics["lpips"] <= 0.14
        assert c_map["S0-4"].metrics["rest_positions_locked"] is True
        assert c_map["S0-4"].metrics["frozen_vertex_max_disp_mm"] == 0.0
        assert c_map["S0-5"].metrics["top1_region"] == "nose"
        assert c_map["S0-5"].metrics["commercial_spdx_violation_exit_code"] == 10
        assert c_map["S0-6"].metrics["red_light_catch_rate"] == 1.0

    def test_46_case_benchmark_catalog_and_suite_run(self) -> None:
        catalog = build_rfc0124_benchmark_catalog()
        assert len(catalog) == 46
        for s_name in BENCHMARK_SUITE_NAMES:
            count = sum(1 for c in catalog if c.suite == s_name)
            assert count == EXPECTED_CASE_COUNTS[s_name]

        report = run_benchmark_suite()
        assert report.total_cases == 46
        assert report.passed_cases == 46
        assert report.all_passed is True
        assert report.all_pii_free is True
        assert report.spdx_partition_valid is True
        assert report.tier_git_budget_ok is True
        assert report.total_tier_git_size_mib <= TIER_GIT_MAX_MIB

        glass = report.suite_summaries["Glassware-Morph-Bench"]
        assert glass.total_cases == 12
        assert glass.passed_cases == 12
        assert glass.pass_at_1_rate >= 0.80  # 10/12 on iter 1, 2/12 escalate M1-A->M2 in 2 iters

        face = report.suite_summaries["Face-Expr-3View-Bench"]
        assert face.total_cases == 16
        assert face.passed_cases == 16
        assert face.all_pii_free is True
        assert face.permissive_count == 15
        assert face.research_only_count == 1
        assert face.attribution_top2_recall is not None
        assert face.attribution_top2_recall >= 0.85

        char = report.suite_summaries["Character-Morph-Bench"]
        assert char.total_cases == 18
        assert char.passed_cases == 18
        assert char.negative_cases == 5
        assert char.negative_blocked_rate == 1.0


# ---------------------------------------------------------------------------
# 4. synapse morph CLI Exit Codes (0, 10, 20, 30, 40, 50) & Options
# ---------------------------------------------------------------------------


class TestSynapseMorphCLI:
    """Verify ``synapse morph`` CLI subcommand across all modes and exit codes."""

    def test_morph_help_exits_0(self) -> None:
        code, out, _err = _capture_cli(["morph", "--help"])
        assert code == 0
        assert "--spec" in out
        assert "--slice0" in out
        assert "--benchmark" in out
        assert "--dry-run" in out

    def test_morph_no_flags_exits_10(self) -> None:
        code, out, _err = _capture_cli(["--json", "morph"])
        assert code == EXIT_CONTRACT_OR_SPDX_VIOLATION
        data = json.loads(out)
        assert data["exit_code"] == 10

    def test_morph_slice0_and_benchmark_cli(self, tmp_path: Path) -> None:
        s0_out = tmp_path / "slice0.json"
        code, out, _err = _capture_cli(["--json", "morph", "--slice0", "--out", str(s0_out)])
        assert code == EXIT_OK
        data = json.loads(out)
        assert data["all_passed"] is True
        assert data["passed_count"] == 6
        assert s0_out.is_file()

        bench_out = tmp_path / "bench.json"
        code_b, out_b, _err_b = _capture_cli(
            ["--json", "morph", "--benchmark", "--out", str(bench_out)]
        )
        assert code_b == EXIT_OK
        data_b = json.loads(out_b)
        assert data_b["total_cases"] == 46
        assert data_b["passed_cases"] == 46
        assert data_b["all_passed"] is True
        assert bench_out.is_file()

    def test_morph_spec_cli_exit_codes_0_10_20_30_40_50_and_dry_run(self, tmp_path: Path) -> None:
        def _write_spec(name: str, payload: dict[str, Any]) -> Path:
            p = tmp_path / f"{name}.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            return p

        # Exit 0 (normal + dry-run)
        ok_spec = _write_spec(
            "ok",
            {
                "task_id": "cli-glass-ok",
                "category": "axisymmetric_prop",
                "base_asset_uri": "vault://glassware/bordeaux.glb",
                "image_refs": [{"image_uri": "file:///flute.png", "provenance": "real_photo"}],
                "commercial_only": True,
            },
        )
        report_out = tmp_path / "ok_report.json"
        c0, out0, _ = _capture_cli(
            ["--json", "morph", "--spec", str(ok_spec), "--out", str(report_out), "--simulate"]
        )
        assert c0 == EXIT_OK
        assert json.loads(out0)["exit_code"] == 0
        assert report_out.is_file()

        c_dry, out_dry, _ = _capture_cli(["--json", "morph", "--spec", str(ok_spec), "--dry-run"])
        assert c_dry == EXIT_OK
        assert json.loads(out_dry)["mode"] == "dry_run"

        # Exit 10 (commercial SPDX violation)
        spdx_spec = _write_spec(
            "spdx_bad",
            {
                "task_id": "cli-spdx-bad",
                "category": "character_face",
                "base_asset_uri": "vault://heads/base.glb",
                "image_refs": [{"image_uri": "file:///front.png", "provenance": "studio_scan"}],
                "commercial_only": True,
                "requested_models": ["arcface_r100"],
            },
        )
        c10, out10, _ = _capture_cli(["--json", "morph", "--spec", str(spdx_spec)])
        assert c10 == EXIT_CONTRACT_OR_SPDX_VIOLATION
        assert json.loads(out10)["exit_code"] == 10

        # Exit 20 (AbortConflict on BA > 8px)
        conflict_spec = _write_spec(
            "conflict",
            {
                "task_id": "cli-conflict",
                "category": "character_face",
                "base_asset_uri": "vault://heads/base.glb",
                "image_refs": [
                    {"image_uri": "file:///f0.png", "view_hint": "front"},
                    {"image_uri": "file:///f70.png", "view_hint": "side_70"},
                ],
                "multiview_ba_reproj_px": 14.2,
                "commercial_only": True,
            },
        )
        c20, out20, _ = _capture_cli(["--json", "morph", "--spec", str(conflict_spec)])
        assert c20 == EXIT_CONFLICT_OR_GATE_ABORT
        assert json.loads(out20)["exit_code"] == 20

        # Exit 30 (backend unavailable)
        backend_spec = _write_spec(
            "backend_down",
            {
                "task_id": "cli-backend-down",
                "category": "axisymmetric_prop",
                "base_asset_uri": "vault://glassware/bordeaux.glb",
                "image_refs": [{"image_uri": "file:///flute.png"}],
                "simulation": {"backend_available": False},
            },
        )
        c30, out30, _ = _capture_cli(["--json", "morph", "--spec", str(backend_spec)])
        assert c30 == EXIT_BACKEND_UNAVAILABLE
        assert json.loads(out30)["exit_code"] == 30

        # Exit 40 (budget/stagnation circuit breaker)
        budget_spec = _write_spec(
            "budget_trip",
            {
                "task_id": "cli-budget-trip",
                "category": "axisymmetric_prop",
                "base_asset_uri": "vault://glassware/bordeaux.glb",
                "image_refs": [{"image_uri": "file:///flute.png"}],
                "simulation": {
                    "step_plans": [
                        {
                            "silhouette_iou": 0.78,
                            "radial_profile_rmse": 0.08,
                            "tier0": {"is_manifold": True, "min_dual_wall_clearance_mm": 1.5},
                        }
                    ]
                },
            },
        )
        c40, out40, _ = _capture_cli(["--json", "morph", "--spec", str(budget_spec)])
        assert c40 == EXIT_BUDGET_CIRCUIT_BREAKER
        assert json.loads(out40)["exit_code"] == 40

        # Exit 50 (internal error)
        err50_spec = _write_spec(
            "err50",
            {
                "task_id": "cli-internal-err",
                "category": "axisymmetric_prop",
                "base_asset_uri": "vault://glassware/bordeaux.glb",
                "image_refs": [{"image_uri": "file:///flute.png"}],
                "simulation": {"raise_internal_error": True},
            },
        )
        c50, out50, _ = _capture_cli(["--json", "morph", "--spec", str(err50_spec)])
        assert c50 == EXIT_INTERNAL_ERROR
        assert json.loads(out50)["exit_code"] == 50

    def test_donor_metadata_research_only_blocked_on_commercial_lane(self) -> None:
        ctrl = OmniMorphController()
        res = ctrl.run(
            _face_m1c_spec("test-research-donor"),
            donor=DonorAssetMetadata(
                donor_id="ten24_scan",
                uri="vault://donors/ten24.glb",
                license_id="CC-BY-NC-4.0",
                research_only=True,
            ),
        )
        assert res.exit_code == EXIT_CONTRACT_OR_SPDX_VIOLATION
