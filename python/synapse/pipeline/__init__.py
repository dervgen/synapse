"""synapse.pipeline — 4 canonical hybrid AI + classical 3D asset pipelines & JobBundleWorker."""

from __future__ import annotations

from synapse.pipeline.bench_runner import (
    BenchPipelineRunner,
    ScenarioRunReport,
    evaluate_bundle,
)
from synapse.pipeline.bundle_worker import (
    BundleManifest,
    HardwareBudget,
    JobBundleWorker,
    ResultManifest,
    register_stage,
)
from synapse.pipeline.hybrid_3d_pipelines import (
    DRIVE_COMMERCIAL_WEIGHT_CATALOG,
    LEGACY_PIPELINE_CONVERGENCE_MAP,
    BestOfNCandidate,
    BestOfNSelectionResult,
    CanonicalPipelineId,
    PipelineAReconResult,
    resolve_canonical_pipeline,
    run_pipeline_a_recon_and_classical_post,
    run_pipeline_b_mocap_and_zero_slip_ik,
    run_pipeline_c_direct_wgp_modeling,
    score_candidate_judge_solver_hybrid,
    select_best_of_n_hybrid,
)

__all__ = [
    "DRIVE_COMMERCIAL_WEIGHT_CATALOG",
    "LEGACY_PIPELINE_CONVERGENCE_MAP",
    "BenchPipelineRunner",
    "BestOfNCandidate",
    "BestOfNSelectionResult",
    "BundleManifest",
    "CanonicalPipelineId",
    "HardwareBudget",
    "JobBundleWorker",
    "PipelineAReconResult",
    "ResultManifest",
    "ScenarioRunReport",
    "evaluate_bundle",
    "register_stage",
    "resolve_canonical_pipeline",
    "run_pipeline_a_recon_and_classical_post",
    "run_pipeline_b_mocap_and_zero_slip_ik",
    "run_pipeline_c_direct_wgp_modeling",
    "score_candidate_judge_solver_hybrid",
    "select_best_of_n_hybrid",
]
