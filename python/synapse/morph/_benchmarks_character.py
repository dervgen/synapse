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

from dataclasses import dataclass
from typing import Any

from synapse.morph._benchmarks_cases import (
    BenchmarkCaseSpec,
)
from synapse.morph._benchmarks_slice0 import (
    TIER_GIT_MAX_MIB,
    BenchmarkSuiteName,
    ExecutionMode,
    SpdxBucket,
    _fixture_uri,
)
from synapse.morph.controller import (
    MorphRouteId,
    SimulatedStepPlan,
    Tier0AnatomyReport,
    Tier2OpticalReport,
)
from synapse.morph.schemas import (
    ImageReference,
    MeshInspectionSignal,
    ModelReference,
    MorphTargetSpec,
    SpatialDiffHotspot,
    TextDeltaConstraint,
    TopologySwitchHint,
)


@dataclass(frozen=True)
class BenchmarkCaseResult:
    """Execution readout for a single benchmark case."""

    case_id: str
    suite: BenchmarkSuiteName
    passed: bool
    pass_at_1: bool
    exit_code: int
    expected_exit_codes: tuple[int, ...]
    initial_route: MorphRouteId
    final_route: MorphRouteId
    iterations: int
    is_negative_trap: bool
    negative_blocked: bool
    spdx_bucket: SpdxBucket
    pii_free: bool
    tier_git_size_mib: float
    attribution_top2_hit: bool | None = None
    attribution_top2_regions: tuple[str, ...] = ()
    primary_metric_score: float = 0.0
    notes: str = ""
    execution_mode: ExecutionMode = "simulated"

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "suite": self.suite,
            "execution_mode": self.execution_mode,
            "passed": self.passed,
            "pass_at_1": self.pass_at_1,
            "exit_code": self.exit_code,
            "expected_exit_codes": list(self.expected_exit_codes),
            "initial_route": self.initial_route,
            "final_route": self.final_route,
            "iterations": self.iterations,
            "is_negative_trap": self.is_negative_trap,
            "negative_blocked": self.negative_blocked,
            "spdx_bucket": self.spdx_bucket,
            "pii_free": self.pii_free,
            "tier_git_size_mib": self.tier_git_size_mib,
            "attribution_top2_hit": self.attribution_top2_hit,
            "attribution_top2_regions": list(self.attribution_top2_regions),
            "primary_metric_score": self.primary_metric_score,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class BenchmarkSuiteSummary:
    """Aggregated readouts for one benchmark suite."""

    suite: BenchmarkSuiteName
    total_cases: int
    passed_cases: int
    positive_cases: int
    positive_passed: int
    pass_at_1_rate: float
    mean_iterations: float
    negative_cases: int
    negative_blocked_rate: float
    attribution_top2_recall: float | None
    tier_git_size_mib: float
    all_pii_free: bool
    permissive_count: int
    research_only_count: int
    execution_mode: ExecutionMode = "simulated"

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "execution_mode": self.execution_mode,
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "positive_cases": self.positive_cases,
            "positive_passed": self.positive_passed,
            "pass_at_1_rate": round(self.pass_at_1_rate, 4),
            "mean_iterations": round(self.mean_iterations, 3),
            "negative_cases": self.negative_cases,
            "negative_blocked_rate": round(self.negative_blocked_rate, 4),
            "attribution_top2_recall": (
                round(self.attribution_top2_recall, 4)
                if self.attribution_top2_recall is not None
                else None
            ),
            "tier_git_size_mib": round(self.tier_git_size_mib, 3),
            "all_pii_free": self.all_pii_free,
            "permissive_count": self.permissive_count,
            "research_only_count": self.research_only_count,
        }


@dataclass(frozen=True)
class BenchmarkCatalogReport:
    """Complete 46-case benchmark evaluation report."""

    total_cases: int
    passed_cases: int
    all_passed: bool
    total_tier_git_size_mib: float
    tier_git_budget_ok: bool
    all_pii_free: bool
    spdx_partition_valid: bool
    suite_summaries: dict[BenchmarkSuiteName, BenchmarkSuiteSummary]
    case_results: tuple[BenchmarkCaseResult, ...]
    execution_mode: ExecutionMode = "simulated"

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_mode": self.execution_mode,
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "all_passed": self.all_passed,
            "total_tier_git_size_mib": round(self.total_tier_git_size_mib, 3),
            "tier_git_max_mib": TIER_GIT_MAX_MIB,
            "tier_git_budget_ok": self.tier_git_budget_ok,
            "all_pii_free": self.all_pii_free,
            "spdx_partition_valid": self.spdx_partition_valid,
            "suites": {k: v.to_dict() for k, v in self.suite_summaries.items()},
            "cases": [c.to_dict() for c in self.case_results],
        }


def _build_glassware_cases() -> list[BenchmarkCaseSpec]:
    """Build 12 Glassware-Morph-Bench cases (Bordeaux master -> 12 variants)."""
    specs: list[BenchmarkCaseSpec] = []
    variants: list[tuple[str, str, MorphRouteId, float, float, float, float, bool]] = [
        (
            "glass_01_bordeaux_to_burgundy",
            "Burgundy balloon bowl",
            "M1-A",
            0.974,
            0.011,
            1.55,
            0.078,
            False,
        ),
        (
            "glass_02_bordeaux_to_champagne_flute",
            "Champagne flute thin-wall",
            "M1-A",
            0.968,
            0.013,
            1.36,
            0.082,
            False,
        ),
        (
            "glass_03_bordeaux_to_wide_coupe",
            "Wide coupe bowl",
            "M1-A",
            0.962,
            0.016,
            1.48,
            0.088,
            False,
        ),
        (
            "glass_04_bordeaux_to_martini_cone",
            "Martini cone V-profile",
            "M2",
            0.964,
            0.014,
            1.42,
            0.085,
            True,
        ),
        (
            "glass_05_bordeaux_to_faceted_whiskey",
            "Faceted whiskey tumbler",
            "M2",
            0.958,
            0.018,
            2.20,
            0.094,
            True,
        ),
        (
            "glass_06_bordeaux_to_frosted_tumbler",
            "Frosted satin glass",
            "M1-A",
            0.966,
            0.015,
            1.75,
            0.091,
            False,
        ),
        (
            "glass_07_bordeaux_to_lead_crystal",
            "Lead crystal Abbe dispersive",
            "M1-A",
            0.971,
            0.012,
            1.62,
            0.080,
            False,
        ),
        (
            "glass_08_bordeaux_to_tulip_tasting",
            "Tulip nosing glass",
            "M1-A",
            0.969,
            0.013,
            1.44,
            0.084,
            False,
        ),
        (
            "glass_09_bordeaux_to_highball_cyl",
            "Highball straight cylinder",
            "M1-A",
            0.973,
            0.010,
            1.80,
            0.076,
            False,
        ),
        (
            "glass_10_bordeaux_to_cognac_snifter",
            "Short-stem cognac snifter",
            "M1-A",
            0.965,
            0.014,
            1.50,
            0.087,
            False,
        ),
        (
            "glass_11_bordeaux_to_rolled_flute",
            "11-deg rolled photo flute",
            "M1-A",
            0.961,
            0.017,
            1.34,
            0.089,
            False,
        ),
        (
            "glass_12_bordeaux_to_ai_solid_goblet",
            "AI solid goblet coarse envelope",
            "M1-A",
            0.956,
            0.019,
            1.52,
            0.095,
            False,
        ),
    ]
    for cid, title, exp_route, iou, rmse, wall_mm, lpips, needs_m2 in variants:
        m_refs: tuple[ModelReference, ...] = ()
        m_sigs: dict[str, MeshInspectionSignal] = {}
        if cid == "glass_12_bordeaux_to_ai_solid_goblet":
            m_uri = _fixture_uri("meshes/ai_goblet_solid.glb")
            m_refs = (ModelReference(mesh_uri=m_uri, provenance="ai_generated", trust_prior=0.80),)
            m_sigs = {
                m_uri: MeshInspectionSignal(
                    mesh_uri=m_uri,
                    region_id="bowl",
                    is_manifold=False,
                    has_inner_wall=False,
                    min_dual_wall_clearance_mm=0.0,
                )
            }

        is_rolled = "rolled" in cid
        glass_img_uri = (
            _fixture_uri("images/champagne_flute_rolled.png")
            if is_rolled
            else _fixture_uri("images/glassware_ref_front.png")
        )
        glass_mask_uri = (
            _fixture_uri("images/champagne_flute_mask.png")
            if is_rolled
            else _fixture_uri("images/glassware_ref_mask.png")
        )
        morph_spec = MorphTargetSpec(
            task_id=cid,
            category="axisymmetric_prop",
            base_asset_uri=_fixture_uri("meshes/bordeaux_master.glb"),
            model_refs=m_refs,
            image_refs=(
                ImageReference(
                    image_uri=glass_img_uri,
                    view_hint="front",
                    provenance="real_photo",
                    foreground_mask_uri=glass_mask_uri,
                ),
            ),
            text_constraint=TextDeltaConstraint(
                raw_prompt=f"Morph Bordeaux glass to {title}",
                target_regions=("bowl", "stem"),
                intent_layer="rest_shape",
            ),
            commercial_only=True,
        )
        ok_plan = SimulatedStepPlan(
            silhouette_iou=iou,
            contour_chamfer_norm=0.008,
            radial_profile_rmse=rmse,
            landmark_deltas={
                "base": 0.0,
                "stem_bottom": 0.006,
                "stem_top": -0.007,
                "max_belly": 0.008,
                "rim": 0.0,
            },
            turntable_roundness_err_pct=0.82,
            profile_warp_eval_ms=1.45,
            tier0=Tier0AnatomyReport(
                is_manifold=True,
                min_dual_wall_clearance_mm=wall_mm,
                monotonic_profile_warp_valid=True,
            ),
            tier2=Tier2OpticalReport(
                renderer_backend="caelum-core",
                sim_cache_pin_sha256="a" * 64,
                thin_walled=False,
                medium_priority=20,
                lpips=lpips,
                ssim=0.925,
                microsurface_b256_passed=True,
                roughness_p95=0.11 if "frosted" not in cid else 0.14,
            ),
        )
        route_plans: dict[MorphRouteId, SimulatedStepPlan] = {}
        step_plans: tuple[SimulatedStepPlan, ...] = (ok_plan,)
        if needs_m2:
            topo_hint: TopologySwitchHint = (
                "faceted_remodel" if "faceted" in cid else "revolve_reprofile"
            )
            route_plans = {
                "M1-A": SimulatedStepPlan(
                    silhouette_iou=0.81,
                    contour_chamfer_norm=0.029,
                    radial_profile_rmse=0.092,
                    topology_switch_hint=topo_hint,
                    turntable_roundness_err_pct=1.4,
                    hotspots=(
                        SpatialDiffHotspot(
                            region_id="bowl",
                            severity=0.78,
                            metric_name="profile_delta",
                            value=0.092,
                            remediation_hint=f"Escalate M1-A -> M2 ({topo_hint}).",
                        ),
                    ),
                    tier0=Tier0AnatomyReport(is_manifold=True, min_dual_wall_clearance_mm=wall_mm),
                    tier2=Tier2OpticalReport(lpips=0.16, ssim=0.82, roughness_p95=0.10),
                ),
                "M2": ok_plan,
            }
            step_plans = ()

        specs.append(
            BenchmarkCaseSpec(
                case_id=cid,
                suite="Glassware-Morph-Bench",
                title=title,
                morph_spec=morph_spec,
                spdx_bucket="permissive",
                pii_free=True,
                tier_git_size_mib=0.22,
                expected_route=exp_route,
                mesh_signals=m_sigs,
                step_plans=step_plans,
                route_plans=route_plans,
            )
        )
    return specs
