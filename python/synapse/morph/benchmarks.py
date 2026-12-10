"""OmniMorph-Forge Slice-0 pilots and 46-case benchmark catalog facade (decomposed in PR-M95-03)."""

from __future__ import annotations

from synapse.errors import BackendUnavailableError as BackendUnavailableError
from synapse.morph._benchmarks_cases import (
    BenchmarkCaseSpec as BenchmarkCaseSpec,
)
from synapse.morph._benchmarks_cases import (
    run_slice0_pilots as run_slice0_pilots,
)
from synapse.morph._benchmarks_catalog import (
    _build_character_cases as _build_character_cases,
)
from synapse.morph._benchmarks_catalog import (
    build_rfc0124_benchmark_catalog as build_rfc0124_benchmark_catalog,
)
from synapse.morph._benchmarks_character import (
    BenchmarkCaseResult as BenchmarkCaseResult,
)
from synapse.morph._benchmarks_character import (
    BenchmarkCatalogReport as BenchmarkCatalogReport,
)
from synapse.morph._benchmarks_character import (
    BenchmarkSuiteSummary as BenchmarkSuiteSummary,
)
from synapse.morph._benchmarks_character import (
    _build_glassware_cases as _build_glassware_cases,
)
from synapse.morph._benchmarks_runner import (
    _build_face_cases as _build_face_cases,
)
from synapse.morph._benchmarks_slice0 import (
    _FIXTURES_REL_ROOT as _FIXTURES_REL_ROOT,
)
from synapse.morph._benchmarks_slice0 import (
    _FIXTURES_ROOT as _FIXTURES_ROOT,
)
from synapse.morph._benchmarks_slice0 import (
    _REPO_ROOT as _REPO_ROOT,
)
from synapse.morph._benchmarks_slice0 import (
    BENCHMARK_SUITE_NAMES as BENCHMARK_SUITE_NAMES,
)
from synapse.morph._benchmarks_slice0 import (
    EXPECTED_CASE_COUNTS as EXPECTED_CASE_COUNTS,
)
from synapse.morph._benchmarks_slice0 import (
    TIER_GIT_MAX_MIB as TIER_GIT_MAX_MIB,
)
from synapse.morph._benchmarks_slice0 import (
    BenchmarkSuiteName as BenchmarkSuiteName,
)
from synapse.morph._benchmarks_slice0 import (
    ExecutionMode as ExecutionMode,
)
from synapse.morph._benchmarks_slice0 import (
    Slice0CheckResult as Slice0CheckResult,
)
from synapse.morph._benchmarks_slice0 import (
    Slice0Report as Slice0Report,
)
from synapse.morph._benchmarks_slice0 import (
    SpdxBucket as SpdxBucket,
)
from synapse.morph._benchmarks_slice0 import (
    _champagne_flute_profile as _champagne_flute_profile,
)
from synapse.morph._benchmarks_slice0 import (
    _check_live_executor_health_or_raise as _check_live_executor_health_or_raise,
)
from synapse.morph._benchmarks_slice0 import (
    _collect_live_sanitizer_signals as _collect_live_sanitizer_signals,
)
from synapse.morph._benchmarks_slice0 import (
    _executor_profile_stats as _executor_profile_stats,
)
from synapse.morph._benchmarks_slice0 import (
    _fixture_uri as _fixture_uri,
)
from synapse.morph._benchmarks_slice0 import (
    _resolve_execution_mode as _resolve_execution_mode,
)
from synapse.morph._benchmarks_slice0 import (
    _resolve_live_mcp_command_or_raise as _resolve_live_mcp_command_or_raise,
)
from synapse.morph._benchmarks_slice0 import (
    _synthesize_synthetic_face_with_region_perturbation as _synthesize_synthetic_face_with_region_perturbation,
)
from synapse.morph._benchmarks_slice0 import (
    list_slice0_fixture_uris as list_slice0_fixture_uris,
)
from synapse.morph._benchmarks_slice0 import (
    resolve_omnimorph_fixture_path as resolve_omnimorph_fixture_path,
)
from synapse.morph._benchmarks_suite_runner import (
    run_benchmark_suite as run_benchmark_suite,
)
from synapse.morph.attribution import FACE_SEVEN_REGIONS as FACE_SEVEN_REGIONS
from synapse.morph.attribution import build_canonical_7region_masks as build_canonical_7region_masks
from synapse.morph.attribution import (
    compute_feathered_occlusion_attribution as compute_feathered_occlusion_attribution,
)
from synapse.morph.controller import FORGEKIT_MANIFEST_TOOL_COUNT as FORGEKIT_MANIFEST_TOOL_COUNT
from synapse.morph.controller import LRU_PROFILE_CAP as LRU_PROFILE_CAP
from synapse.morph.controller import MAX_ACTIVE_DOMAIN_PROFILES as MAX_ACTIVE_DOMAIN_PROFILES
from synapse.morph.controller import ForgeKitRouteExecutor as ForgeKitRouteExecutor
from synapse.morph.controller import MorphRouteId as MorphRouteId
from synapse.morph.controller import MorphRunResult as MorphRunResult
from synapse.morph.controller import OmniMorphController as OmniMorphController
from synapse.morph.controller import SimulatedForgeKitExecutor as SimulatedForgeKitExecutor
from synapse.morph.controller import SimulatedStepPlan as SimulatedStepPlan
from synapse.morph.controller import Tier0AnatomyReport as Tier0AnatomyReport
from synapse.morph.controller import Tier2OpticalReport as Tier2OpticalReport
from synapse.morph.mcp_executor import LiveForgeKitMcpExecutor as LiveForgeKitMcpExecutor
from synapse.morph.mcp_executor import resolve_forgekit_mcp_command as resolve_forgekit_mcp_command
from synapse.morph.perception import inspect_glb_for_sanitizer as inspect_glb_for_sanitizer
from synapse.morph.perception import inspect_photos_for_sanitizer as inspect_photos_for_sanitizer
from synapse.morph.perception import load_photo_view as load_photo_view
from synapse.morph.revolve_calibrator import (
    DualEllipseRevolveCalibrator as DualEllipseRevolveCalibrator,
)
from synapse.morph.revolve_calibrator import (
    render_synthetic_revolve_mask as render_synthetic_revolve_mask,
)
from synapse.morph.schemas import EXIT_BACKEND_UNAVAILABLE as EXIT_BACKEND_UNAVAILABLE
from synapse.morph.schemas import EXIT_CONFLICT_OR_GATE_ABORT as EXIT_CONFLICT_OR_GATE_ABORT
from synapse.morph.schemas import EXIT_CONTRACT_OR_SPDX_VIOLATION as EXIT_CONTRACT_OR_SPDX_VIOLATION
from synapse.morph.schemas import EXIT_OK as EXIT_OK
from synapse.morph.schemas import DonorAssetMetadata as DonorAssetMetadata
from synapse.morph.schemas import ImageInspectionSignal as ImageInspectionSignal
from synapse.morph.schemas import ImageReference as ImageReference
from synapse.morph.schemas import MeshInspectionSignal as MeshInspectionSignal
from synapse.morph.schemas import ModelReference as ModelReference
from synapse.morph.schemas import MorphTargetSpec as MorphTargetSpec
from synapse.morph.schemas import OmniMorphExitError as OmniMorphExitError
from synapse.morph.schemas import SpatialDiffHotspot as SpatialDiffHotspot
from synapse.morph.schemas import TextDeltaConstraint as TextDeltaConstraint
from synapse.morph.schemas import TopologySwitchHint as TopologySwitchHint

__all__ = [
    "BENCHMARK_SUITE_NAMES",
    "EXPECTED_CASE_COUNTS",
    "TIER_GIT_MAX_MIB",
    "BenchmarkCaseResult",
    "BenchmarkCaseSpec",
    "BenchmarkCatalogReport",
    "BenchmarkSuiteName",
    "BenchmarkSuiteSummary",
    "ExecutionMode",
    "Slice0CheckResult",
    "Slice0Report",
    "SpdxBucket",
    "build_rfc0124_benchmark_catalog",
    "list_slice0_fixture_uris",
    "resolve_omnimorph_fixture_path",
    "run_benchmark_suite",
    "run_slice0_pilots",
]
