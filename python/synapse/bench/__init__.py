"""Synapse-Bench evaluation dataset — public API.

Provides programmatic access to the benchmark scenario catalogue,
rendering condition factors, camera trajectory generators, procedural
GT geometry, and the pure-NumPy software rasterizer.
"""

from synapse.bench.blueprint_bench import (
    BenchMode,
    BlueprintAblationRecipeRow,
    BlueprintBenchManifest,
    BlueprintBenchReport,
    BlueprintBenchSlot,
    load_blueprint_bench_manifest,
    run_blueprint_bench_ablation,
)
from synapse.bench.blueprint_curator import (
    RUBRIC_ITEMS,
    ReviewBundleResult,
    approve_slot,
    build_review_bundle,
    reject_slot,
    validate_rubric_for_approval,
)
from synapse.bench.bundle_exporter import (
    InspectionBundleManifest,
    SourceEntry,
    export_inspection_bundle,
    validate_inspection_bundle,
)
from synapse.bench.compare import (
    TRACK_DEFINITIONS,
    FourTrackComparisonReport,
    ModelComparisonRow,
    TrackScore,
    aggregate_four_track_scores,
    compare_runs,
)
from synapse.bench.dataset_gen import (
    DatasetConfig,
    DatasetGenerator,
)
from synapse.bench.dataset_visualizer import (
    colorize_depth,
    colorize_flow,
    colorize_mask,
    colorize_normal,
    make_contact_sheet,
)
from synapse.bench.domain_randomizer import (
    DomainRandomizationConfig,
    DomainRandomizer,
)
from synapse.bench.model_loader import (
    MeshData,
    ModelAsset,
    list_builtin_models,
    load_mesh,
    load_model,
    load_obj,
    load_procedural,
)
from synapse.bench.motion_bench import (
    TRACKED_MOTION_METRICS,
    BaselineComparisonResult,
    BaselineDeltaItem,
    ClipEvalOutcome,
    MetricDirection,
    MotionBenchClip,
    MotionBenchGatePolicy,
    MotionBenchManifest,
    MotionBenchRenderer,
    MotionBenchScorecard,
    MotionBenchSuiteMode,
    MotionBenchTier,
    compare_scorecard_to_baseline,
)
from synapse.bench.motion_report import (
    export_motion_scorecard_to_traceboard,
    render_motion_bench_html,
)
from synapse.bench.registry import (
    AssetEntry,
    AssetRegistry,
    ExternalDatasetSpec,
    ScenarioRegistry,
    filter_stage0_quality,
    normalize_external_mesh,
)
from synapse.bench.report import (
    generate_html_report,
    render_comparison_html,
)
from synapse.bench.scenario import (
    ALLOWED_EXTERNAL_LICENSES,
    Asset,
    AssetSource,
    ExpectedMetrics,
    Scenario,
    ScenarioTier,
    list_scenarios,
    load_scenario,
    validate_external_license,
)
from synapse.render_core.camera import (
    CameraTrajectoryType,
    generate_cameras,
)
from synapse.render_core.conditions import (
    CROSS_CONDITIONS,
    RENDERING_CONDITION_FACTORS,
    SINGLE_FACTOR_CONDITIONS,
    ConditionLevel,
    Conditions,
)
from synapse.render_core.procedural import (
    ProceduralMesh,
    ProceduralMeshType,
    generate_humanoid_proxy,
    generate_procedural_mesh,
)
from synapse.render_core.rasterizer import (
    SoftwareRasterizer,
    entity_hash,
)

__all__ = [
    "ALLOWED_EXTERNAL_LICENSES",
    "CROSS_CONDITIONS",
    "RENDERING_CONDITION_FACTORS",
    "RUBRIC_ITEMS",
    "SINGLE_FACTOR_CONDITIONS",
    "TRACKED_MOTION_METRICS",
    "TRACK_DEFINITIONS",
    "Asset",
    "AssetEntry",
    "AssetRegistry",
    "AssetSource",
    "BaselineComparisonResult",
    "BaselineDeltaItem",
    "BenchMode",
    "BlueprintAblationRecipeRow",
    "BlueprintBenchManifest",
    "BlueprintBenchReport",
    "BlueprintBenchSlot",
    "CameraTrajectoryType",
    "ClipEvalOutcome",
    "ConditionLevel",
    "Conditions",
    "DatasetConfig",
    "DatasetGenerator",
    "DomainRandomizationConfig",
    "DomainRandomizer",
    "ExpectedMetrics",
    "ExternalDatasetSpec",
    "FourTrackComparisonReport",
    "InspectionBundleManifest",
    "MeshData",
    "MetricDirection",
    "ModelAsset",
    "ModelComparisonRow",
    "MotionBenchClip",
    "MotionBenchGatePolicy",
    "MotionBenchManifest",
    "MotionBenchRenderer",
    "MotionBenchScorecard",
    "MotionBenchSuiteMode",
    "MotionBenchTier",
    "ProceduralMesh",
    "ProceduralMeshType",
    "ReviewBundleResult",
    "Scenario",
    "ScenarioRegistry",
    "ScenarioTier",
    "SoftwareRasterizer",
    "SourceEntry",
    "TrackScore",
    "aggregate_four_track_scores",
    "approve_slot",
    "build_review_bundle",
    "colorize_depth",
    "colorize_flow",
    "colorize_mask",
    "colorize_normal",
    "compare_runs",
    "compare_scorecard_to_baseline",
    "entity_hash",
    "export_inspection_bundle",
    "export_motion_scorecard_to_traceboard",
    "filter_stage0_quality",
    "generate_cameras",
    "generate_html_report",
    "generate_humanoid_proxy",
    "generate_procedural_mesh",
    "list_builtin_models",
    "list_scenarios",
    "load_blueprint_bench_manifest",
    "load_mesh",
    "load_model",
    "load_obj",
    "load_procedural",
    "load_scenario",
    "make_contact_sheet",
    "normalize_external_mesh",
    "reject_slot",
    "render_comparison_html",
    "render_motion_bench_html",
    "run_blueprint_bench_ablation",
    "validate_external_license",
    "validate_inspection_bundle",
    "validate_rubric_for_approval",
]
