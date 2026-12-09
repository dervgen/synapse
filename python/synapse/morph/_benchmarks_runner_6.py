"""Slice-0 Dual Pilot Runner & 46-Case RFC 0124 Golden Benchmark Suites.

Implements ``DESIGN-0124-03 §4`` and ``PLAN-0192 §3 (Slice-0 S0-1..6) & §4``:
- ``run_slice0_pilots()`` -> :class:`Slice0Report` covering ``S0-1..6`` (Pilot A Bordeaux ->
  Champagne flute ``M1-A`` with real ``DualEllipseRevolveCalibrator`` + ``preserve_min_clearance``
  + Tier 2 optical parity; Pilot B 3-view neutral head -> smile +15% ``M1-C`` with
  ``/meshes/head/rest_positions`` frozen ``disp === 0.0 mm`` + feathered 7-region attribution
  Top-1 nose + commercial SPDX Exit 10 + negative mutations).
- ``build_rfc0124_benchmark_catalog()`` & ``run_benchmark_suite()`` -> **46 cases**:
  1. ``Glassware-Morph-Bench`` (12 cases)
  2. ``Face-Expr-3View-Bench`` (16 cases, synthetic/authorized digital humans only, ``pii_free=True``)
  3. ``Character-Morph-Bench`` (18 cases: hands, feet, hair, including explicit AI noisy &
     ``NEG-124-06..10`` anti-cheat negative cases with ``100%`` blocking rate).
"""

from __future__ import annotations

import contextlib
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

from synapse.morph._benchmarks_cases import (
    BenchmarkCaseSpec,
)
from synapse.morph._benchmarks_character import (
    BenchmarkCaseResult,
    BenchmarkCatalogReport,
    BenchmarkSuiteSummary,
)
from synapse.morph._benchmarks_runner_5 import (
    build_rfc0124_benchmark_catalog,
)
from synapse.morph._benchmarks_slice0 import (
    _REPO_ROOT,
    BENCHMARK_SUITE_NAMES,
    TIER_GIT_MAX_MIB,
    BenchmarkSuiteName,
    ExecutionMode,
    _check_live_executor_health_or_raise,
    _collect_live_sanitizer_signals,
    _resolve_execution_mode,
    _resolve_live_mcp_command_or_raise,
    _synthesize_synthetic_face_with_region_perturbation,
)
from synapse.morph.attribution import (
    compute_feathered_occlusion_attribution,
)
from synapse.morph.controller import (
    ForgeKitRouteExecutor,
    OmniMorphController,
    SimulatedForgeKitExecutor,
)
from synapse.morph.mcp_executor import (
    LiveForgeKitMcpExecutor,
)
from synapse.morph.schemas import (
    EXIT_OK,
    ImageInspectionSignal,
    MeshInspectionSignal,
)


def run_benchmark_suite(
    suites: Sequence[BenchmarkSuiteName] | None = None,
    *,
    simulate: bool = True,
    executor_mode: ExecutionMode | None = None,
    mcp_command: Sequence[str] | None = None,
    executor_factory: Callable[[BenchmarkCaseSpec], ForgeKitRouteExecutor] | None = None,
    work_dir: Path | None = None,
    render_size: int = 128,
    case_ids: Sequence[str] | None = None,
) -> BenchmarkCatalogReport:
    """Execute the RFC 0124 benchmark catalog (all 46 cases by default) and aggregate metrics.

    When ``simulate=False`` (or ``executor_mode="live_mcp"``), executes each selected case
    against real ``.glb`` + ``.png`` fixtures in ``data/fixtures/omnimorph_v1/`` via
    :class:`LiveForgeKitMcpExecutor` and fails closed with :class:`BackendUnavailableError`
    (Exit 30) when ``forgekit-mcp`` is unavailable (never silently falls back to simulation).
    """
    effective_simulate, mode_label = _resolve_execution_mode(
        simulate=simulate,
        executor_mode=executor_mode,
    )
    full_catalog = build_rfc0124_benchmark_catalog()
    selected_suites = tuple(suites) if suites is not None else BENCHMARK_SUITE_NAMES
    selected_cases = tuple(c for c in full_catalog if c.suite in selected_suites)
    if case_ids is not None:
        id_filter = set(case_ids)
        selected_cases = tuple(c for c in selected_cases if c.case_id in id_filter)

    # Pre-synthesize clean baseline face once for fast 16-case feathered occlusion recall eval
    clean_face, face_masks, mean_face = _synthesize_synthetic_face_with_region_perturbation(
        size=96,
        perturbed_region=None,
    )

    results: list[BenchmarkCaseResult] = []
    with contextlib.ExitStack() as stack:
        live_root: Path | None = None
        if not effective_simulate:
            if work_dir is not None:
                live_root = work_dir.resolve()
                live_root.mkdir(parents=True, exist_ok=True)
            else:
                live_root = Path(
                    stack.enter_context(tempfile.TemporaryDirectory(prefix="omnimorph_bench_"))
                ).resolve()
            if executor_factory is None:
                _resolve_live_mcp_command_or_raise(mcp_command, safe_root=live_root)

        health_verified = False
        for case in selected_cases:
            executor: ForgeKitRouteExecutor
            case_mesh_sigs: dict[str, MeshInspectionSignal] | None = case.mesh_signals or None
            case_img_sigs: dict[str, ImageInspectionSignal] | None = case.image_signals or None
            if effective_simulate:
                executor = SimulatedForgeKitExecutor(
                    step_plans=case.step_plans,
                    route_plans=case.route_plans if case.route_plans else None,
                )
            else:
                assert live_root is not None
                case_work = live_root / case.case_id
                executor = (
                    executor_factory(case)
                    if executor_factory is not None
                    else LiveForgeKitMcpExecutor(
                        spec_base_dir=_REPO_ROOT,
                        forgekit_mcp_cmd=mcp_command,
                        work_dir=case_work,
                        render_size=render_size,
                    )
                )
                case_mesh_sigs, case_img_sigs = _collect_live_sanitizer_signals(
                    case.morph_spec,
                    base_dir=_REPO_ROOT,
                    mesh_signals=case_mesh_sigs,
                    image_signals=case_img_sigs,
                    target_size=render_size,
                )

            try:
                if not effective_simulate and not health_verified:
                    _check_live_executor_health_or_raise(executor)
                    health_verified = True

                ctrl = OmniMorphController(
                    executor=executor,
                    max_iterations=8,
                    max_wall_clock_sec=900.0,
                )
                run_res = ctrl.run(
                    case.morph_spec,
                    requested_models=case.requested_models,
                    requested_uv_spaces=case.requested_uv_spaces,
                    donor=case.donor,
                    mesh_signals=case_mesh_sigs,
                    image_signals=case_img_sigs,
                )
            finally:
                if not effective_simulate and hasattr(executor, "close"):
                    executor.close()

            # Evaluate feathered 7-region attribution Top-2 recall on Face-Expr-3View-Bench
            top2_hit: bool | None = None
            top2_regions: tuple[str, ...] = ()
            if case.attribution_target_region is not None:
                perturbed_face, _, _ = _synthesize_synthetic_face_with_region_perturbation(
                    size=96,
                    perturbed_region=case.attribution_target_region,
                    magnitude=1.0,
                )
                occ = compute_feathered_occlusion_attribution(
                    perturbed_face,
                    clean_face,
                    region_masks=face_masks,
                    mean_face_image=mean_face,
                )
                top2_regions = occ.ranked_regions[:2]
                top2_hit = case.attribution_target_region in top2_regions

            exit_ok = run_res.exit_code in case.expected_exit_codes
            route_ok = (
                True if case.is_negative_trap else (run_res.final_route == case.expected_route)
            )
            neg_blocked = (not case.is_negative_trap) or (
                run_res.exit_code != EXIT_OK and run_res.rolled_back_to_base
            )
            case_passed = exit_ok and route_ok and neg_blocked
            pass_at_1 = (
                (not case.is_negative_trap) and case_passed and (len(run_res.iterations) == 1)
            )
            score = (
                run_res.final_gate_report.primary_metric_score
                if run_res.final_gate_report is not None
                else 0.0
            )

            results.append(
                BenchmarkCaseResult(
                    case_id=case.case_id,
                    suite=case.suite,
                    passed=case_passed,
                    pass_at_1=pass_at_1,
                    exit_code=run_res.exit_code,
                    expected_exit_codes=case.expected_exit_codes,
                    initial_route=run_res.selected_initial_route,
                    final_route=run_res.final_route,
                    iterations=len(run_res.iterations),
                    is_negative_trap=case.is_negative_trap,
                    negative_blocked=neg_blocked,
                    spdx_bucket=case.spdx_bucket,
                    pii_free=case.pii_free,
                    tier_git_size_mib=case.tier_git_size_mib,
                    attribution_top2_hit=top2_hit,
                    attribution_top2_regions=top2_regions,
                    primary_metric_score=score,
                    notes=run_res.message,
                    execution_mode=mode_label,
                )
            )

    # Aggregate per-suite summaries
    suite_summaries: dict[BenchmarkSuiteName, BenchmarkSuiteSummary] = {}
    for s_name in selected_suites:
        s_res = [r for r in results if r.suite == s_name]
        pos_res = [r for r in s_res if not r.is_negative_trap]
        neg_res = [r for r in s_res if r.is_negative_trap]
        attr_res = [r for r in s_res if r.attribution_top2_hit is not None]

        pass_at_1_rate = sum(1 for r in pos_res if r.pass_at_1) / len(pos_res) if pos_res else 0.0
        mean_iters = sum(r.iterations for r in pos_res) / len(pos_res) if pos_res else 0.0
        neg_rate = sum(1 for r in neg_res if r.negative_blocked) / len(neg_res) if neg_res else 1.0
        attr_recall = (
            sum(1 for r in attr_res if r.attribution_top2_hit) / len(attr_res) if attr_res else None
        )
        suite_summaries[s_name] = BenchmarkSuiteSummary(
            suite=s_name,
            total_cases=len(s_res),
            passed_cases=sum(1 for r in s_res if r.passed),
            positive_cases=len(pos_res),
            positive_passed=sum(1 for r in pos_res if r.passed),
            pass_at_1_rate=pass_at_1_rate,
            mean_iterations=mean_iters,
            negative_cases=len(neg_res),
            negative_blocked_rate=neg_rate,
            attribution_top2_recall=attr_recall,
            tier_git_size_mib=sum(r.tier_git_size_mib for r in s_res),
            all_pii_free=all(r.pii_free for r in s_res),
            permissive_count=sum(1 for r in s_res if r.spdx_bucket == "permissive"),
            research_only_count=sum(1 for r in s_res if r.spdx_bucket == "research_only"),
            execution_mode=mode_label,
        )

    total_mib = sum(r.tier_git_size_mib for r in results)
    tier_git_ok = total_mib <= TIER_GIT_MAX_MIB
    all_pii_free = all(r.pii_free for r in results)
    # Verify SPDX partition consistency: commercial_only=True -> permissive, False -> research_only
    spdx_valid = all(
        (c.morph_spec.commercial_only and c.spdx_bucket == "permissive")
        or ((not c.morph_spec.commercial_only) and c.spdx_bucket == "research_only")
        for c in selected_cases
    )

    face_summary = suite_summaries.get("Face-Expr-3View-Bench")
    face_recall_ok = (
        face_summary is None
        or face_summary.attribution_top2_recall is None
        or face_summary.attribution_top2_recall >= 0.85
    )
    char_summary = suite_summaries.get("Character-Morph-Bench")
    char_neg_ok = char_summary is None or char_summary.negative_blocked_rate == 1.0

    all_passed = (
        all(r.passed for r in results)
        and tier_git_ok
        and all_pii_free
        and spdx_valid
        and face_recall_ok
        and char_neg_ok
    )

    return BenchmarkCatalogReport(
        total_cases=len(results),
        passed_cases=sum(1 for r in results if r.passed),
        all_passed=all_passed,
        total_tier_git_size_mib=total_mib,
        tier_git_budget_ok=tier_git_ok,
        all_pii_free=all_pii_free,
        spdx_partition_valid=spdx_valid,
        suite_summaries=suite_summaries,
        case_results=tuple(results),
        execution_mode=mode_label,
    )
