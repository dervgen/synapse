"""RFC 0105 / 0106 (PLAN-0160 PR-160-15): Judge–Solver Hybrid (H1–H3) Engine.

Implements the "neural read-only judge diagnoses & guides; deterministic C++20 solver edits"
paradigm (`DESIGN-0105-04` §2–§5):

- **H1 (`rerank_best_of_n_candidates`)**: Hard C++ L0 physical filtering
  (`is_manifold` & `scaled_jacobian_min > 0`) followed by physical + capped read-only
  Jev reranking (``w_jev <= 0.20``).
- **H2 (`extract_with_neural_prior_and_solver`)**: Injects neural 4-RoSy / seam priors
  into a deterministic C++ solver to generate ``N`` candidates and selects via H1.
- **H3 (`run_bounded_hybrid_surgery`)**: Bounded undoable micro-surgery loop
  (``max_surgery_iters <= 6``) with:
  * Strictly read-only critic (`NEG-105-05`: closed allowlisted solver routing table;
    zero arbitrary code execution or direct mesh mutation by the VLM).
  * Pre-step snapshot + post-step monotonic guard
    (``hausdorff_p95 > 1.02 * baseline_hd95`` or ``scaled_jacobian_min <= 0`` or
    ``not is_manifold`` -> immediate rollback + edge tabu list).
  * Anytime best snapshot guarantee (returned state is never worse than initial).
  * Explicit fail-closed VLM unavailability (`BackendUnavailableError`, ExitCode=30),
    or opt-in ``allow_classical_fallback=True`` marking ``degraded_no_jev=True``.

Architecture note: Lives in Tier 2 ``synapse.recon`` and therefore uses structural
Protocols instead of importing ``synapse.inspect`` (which imports ``synapse.recon``),
preserving a strict cycle-free DAG under ``tools/import_dag_guard.py``.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from synapse.errors import BackendUnavailableError, ContractValidationError, QualityGateError

__all__ = [
    "ALLOWED_SURGERY_OPS",
    "DEFECT_TO_SURGERY_OP",
    "DeterministicQuadSolverProtocol",
    "HybridCandidateResult",
    "HybridMeshCandidate",
    "HybridSurgeryResult",
    "HybridSurgeryStepRecord",
    "MeshDefectHotspot",
    "MeshSurgeryState",
    "ReadOnlyJevCriticProtocol",
    "SurgeryOpName",
    "extract_with_neural_prior_and_solver",
    "rerank_best_of_n_candidates",
    "run_bounded_hybrid_surgery",
]

SurgeryOpName = Literal[
    "spin_quad_edge",
    "migrate_poles_out_of_avoidance_zones",
    "unspiral_limb_loop",
    "insert_quad_edge_loop",
    "unwrap_atlas_feature_aware_and_bake",
]

DEFECT_TO_SURGERY_OP: dict[str, SurgeryOpName] = {
    "quad_pinch_or_bowtie": "spin_quad_edge",
    "kHighValencePinchStar": "spin_quad_edge",
    "quad_joint_pole": "migrate_poles_out_of_avoidance_zones",
    "kPoleOnDeformZone": "migrate_poles_out_of_avoidance_zones",
    "quad_spiral_loop": "unspiral_limb_loop",
    "kSpiralEdgeLoop": "unspiral_limb_loop",
    "kInsufficientJointRings": "insert_quad_edge_loop",
    "uv_checker_distortion_or_mip_bleed": "unwrap_atlas_feature_aware_and_bake",
}

ALLOWED_SURGERY_OPS: frozenset[str] = frozenset(DEFECT_TO_SURGERY_OP.values())
MAX_HYBRID_SURGERY_ITERS: int = 6
MAX_HD95_REGRESSION_RATIO: float = 1.02


@dataclass
class MeshDefectHotspot:
    """Single clustered quad/rig/UV defect hotspot returned by deterministic diagnosis."""

    hotspot_id: str
    defect_code: str
    representative_edge_id: int
    severity_prior: float
    macro_camera: dict[str, Any] = field(default_factory=dict)
    ortho_camera: dict[str, Any] = field(default_factory=dict)


@dataclass
class MeshSurgeryState:
    """Snapshotable mesh + deterministic physical quality state for H3 surgery."""

    asset_id: str
    quad_score: float
    hausdorff_p95: float
    scaled_jacobian_min: float
    is_manifold: bool = True
    rig_stress_score: float = 0.85
    uv_bake_score: float = 0.85
    hotspots: list[MeshDefectHotspot] = field(default_factory=list)
    mesh_payload: Any = None

    def snapshot(self) -> MeshSurgeryState:
        """Create a deep rollback snapshot before applying any deterministic surgery op."""
        return copy.deepcopy(self)


@dataclass(frozen=True)
class HybridMeshCandidate:
    """Candidate mesh produced by H1/H2 multi-seed or neural-guided extraction."""

    candidate_id: str
    is_manifold: bool
    scaled_jacobian_min: float
    hausdorff_p95: float
    quad_score: float
    rig_stress_score: float = 0.85
    uv_bake_score: float = 0.85
    view_uris: tuple[str, ...] = ()
    mesh_payload: Any = None


@dataclass(frozen=True)
class HybridCandidateResult:
    """Outcome of H1/H2 Best-of-N candidate reranking."""

    selected: HybridMeshCandidate
    ranked_ids: tuple[str, ...]
    scores: dict[str, float]
    degraded_no_jev: bool = False
    jev_scores: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class HybridSurgeryStepRecord:
    """Audit record for a single H3 surgery iteration."""

    iteration: int
    hotspot_id: str
    defect_code: str
    representative_edge_id: int
    surgery_op: str | None
    jev_severity: float | None
    ortho_verified: bool
    action_taken: Literal["applied", "rolled_back", "manual_hitl", "skipped_low_severity", "skipped_tabu"]
    before_quad_score: float
    after_quad_score: float
    before_hd95: float
    after_hd95: float


@dataclass
class HybridSurgeryResult:
    """Final Anytime-optimal result returned by ``run_bounded_hybrid_surgery``."""

    best_state: MeshSurgeryState
    initial_quad_score: float
    final_quad_score: float
    iterations_executed: int
    applied_steps: int
    rolled_back_steps: int
    tabu_edges: set[int]
    requires_hitl: bool
    degraded_no_jev: bool
    history: list[HybridSurgeryStepRecord] = field(default_factory=list)


@runtime_checkable
class ReadOnlyJevCriticProtocol(Protocol):
    """Strictly read-only visual critic interface (`NEG-105-05`)."""

    def compute_reward_score(
        self,
        asset_id: str,
        image_uris: list[str],
        *,
        prompt: str = "",
    ) -> Mapping[str, Any]:
        """Return continuous quality score and per-probe severities without mutating geometry."""
        ...


@runtime_checkable
class DeterministicQuadSolverProtocol(Protocol):
    """Deterministic C++20 ``@aether//geo`` solver interface for H2/H3 operations."""

    def apply_surgery_op(
        self,
        state: MeshSurgeryState,
        op_name: SurgeryOpName,
        hotspot: MeshDefectHotspot,
    ) -> MeshSurgeryState:
        """Apply one allowlisted deterministic surgery op and return the updated state."""
        ...


def rerank_best_of_n_candidates(
    candidates: Sequence[HybridMeshCandidate],
    *,
    jev_critic: ReadOnlyJevCriticProtocol | None = None,
    w_jev: float = 0.20,
    allow_classical_fallback: bool = False,
) -> HybridCandidateResult:
    """H1: Filter candidates by L0 physical manifoldness/Jacobian and rerank with capped Jev."""
    if not candidates:
        raise ContractValidationError(
            "rerank_best_of_n_candidates requires at least one candidate.",
            agent_fix_hint="Provide N >= 1 candidate meshes from @aether//geo extraction.",
        )
    if w_jev < 0.0 or w_jev > 0.20:
        raise ContractValidationError(
            f"w_jev must be within [0.0, 0.20] per NEG-105-04, got {w_jev!r}.",
            agent_fix_hint="Cap Visual-JEV rerank weight at <= 0.20.",
        )

    # Hard L0 physical filter before any VLM call
    valid = [
        c for c in candidates if c.is_manifold and c.scaled_jacobian_min > 0.0
    ]
    if not valid:
        raise QualityGateError(
            "H1 physical L0 filter rejected all candidates (non-manifold or scaled_jacobian_min <= 0).",
            agent_fix_hint="Re-run @aether//geo watertight repair before candidate selection.",
        )

    degraded = False
    jev_scores: dict[str, float] = {}
    combined_scores: dict[str, float] = {}

    for cand in valid:
        phys_score = (
            0.50 * cand.quad_score
            + 0.25 * cand.rig_stress_score
            + 0.25 * cand.uv_bake_score
        )
        jev_val: float | None = None
        if jev_critic is not None and not degraded:
            try:
                res = jev_critic.compute_reward_score(
                    asset_id=cand.candidate_id,
                    image_uris=list(cand.view_uris or ("global_4view_grid",)),
                )
                jev_val = max(0.0, min(1.0, float(res.get("overall_score", 0.5))))
                jev_scores[cand.candidate_id] = round(jev_val, 6)
            except BackendUnavailableError:
                if not allow_classical_fallback:
                    raise
                degraded = True

        if jev_val is not None and not degraded:
            total = (1.0 - w_jev) * phys_score + w_jev * jev_val
        else:
            total = phys_score
        combined_scores[cand.candidate_id] = round(total, 6)

    ranked = sorted(
        valid,
        key=lambda c: (combined_scores[c.candidate_id], -c.hausdorff_p95, c.candidate_id),
        reverse=True,
    )
    return HybridCandidateResult(
        selected=ranked[0],
        ranked_ids=tuple(c.candidate_id for c in ranked),
        scores=combined_scores,
        degraded_no_jev=degraded or (jev_critic is None),
        jev_scores=jev_scores,
    )


def extract_with_neural_prior_and_solver(
    raw_mesh: Any,
    neural_prior: Mapping[str, Any],
    extract_candidates_fn: Any,
    *,
    num_candidates: int = 4,
    jev_critic: ReadOnlyJevCriticProtocol | None = None,
    w_jev: float = 0.20,
    allow_classical_fallback: bool = False,
) -> HybridCandidateResult:
    """H2: Feed neural 4-RoSy / seam priors into deterministic solver and rerank via H1."""
    if num_candidates < 1:
        raise ContractValidationError(
            f"num_candidates must be >= 1, got {num_candidates}.",
            agent_fix_hint="Request N in 4..8 deterministic candidates from the C++ solver.",
        )
    candidates: Sequence[HybridMeshCandidate] = extract_candidates_fn(
        raw_mesh, neural_prior, num_candidates
    )
    return rerank_best_of_n_candidates(
        candidates,
        jev_critic=jev_critic,
        w_jev=w_jev,
        allow_classical_fallback=allow_classical_fallback,
    )


def _score_hotspot_with_critic(
    critic: ReadOnlyJevCriticProtocol,
    asset_id: str,
    hotspot: MeshDefectHotspot,
    *,
    use_ortho: bool = False,
) -> float:
    views = [f"macro_roi:{hotspot.hotspot_id}"]
    if use_ortho and hotspot.ortho_camera:
        views.append(f"ortho_roi:{hotspot.hotspot_id}")
    res = critic.compute_reward_score(asset_id=asset_id, image_uris=views)
    cat_sevs = res.get("category_severities")
    if isinstance(cat_sevs, Mapping) and hotspot.defect_code in cat_sevs:
        return max(0.0, min(1.0, float(cat_sevs[hotspot.defect_code])))
    overall = float(res.get("overall_score", 0.5))
    return max(0.0, min(1.0, 1.0 - overall))


def run_bounded_hybrid_surgery(
    initial_state: MeshSurgeryState,
    solver: DeterministicQuadSolverProtocol,
    *,
    jev_critic: ReadOnlyJevCriticProtocol | None = None,
    max_surgery_iters: int = MAX_HYBRID_SURGERY_ITERS,
    allow_classical_fallback: bool = False,
    hitl_threshold: float = 0.70,
    action_threshold: float = 0.30,
) -> HybridSurgeryResult:
    """H3: Bounded undoable micro-surgery loop with HD95/Jacobian rollback and Anytime snapshot."""
    if max_surgery_iters < 1 or max_surgery_iters > MAX_HYBRID_SURGERY_ITERS:
        raise ContractValidationError(
            f"max_surgery_iters must be in [1, {MAX_HYBRID_SURGERY_ITERS}], got {max_surgery_iters}.",
            agent_fix_hint="Keep H3 surgery strictly bounded to <= 6 iterations.",
        )
    if not initial_state.is_manifold or initial_state.scaled_jacobian_min <= 0.0:
        raise QualityGateError(
            "Initial mesh for H3 hybrid surgery failed L0 manifold/Jacobian precondition.",
            agent_fix_hint="Repair non-manifold geometry before invoking H3 local surgery.",
        )

    baseline_hd95 = initial_state.hausdorff_p95
    current = initial_state.snapshot()
    best_snapshot = initial_state.snapshot()
    tabu_edges: set[int] = set()
    history: list[HybridSurgeryStepRecord] = []
    applied_steps = 0
    rolled_back_steps = 0
    requires_hitl = False
    degraded_no_jev = jev_critic is None

    for iteration in range(1, max_surgery_iters + 1):
        candidates = [
            h for h in current.hotspots if h.representative_edge_id not in tabu_edges
        ]
        if not candidates:
            break
        hotspot = max(candidates, key=lambda h: h.severity_prior)

        jev_sev: float | None = None
        ortho_verified = False
        if jev_critic is not None and not degraded_no_jev:
            try:
                jev_sev = _score_hotspot_with_critic(
                    jev_critic, current.asset_id, hotspot, use_ortho=False
                )
                # Gray zone [0.35, 0.65]: verify with orthogonal view before cutting
                if 0.35 <= jev_sev <= 0.65 and hotspot.ortho_camera:
                    ortho_sev = _score_hotspot_with_critic(
                        jev_critic, current.asset_id, hotspot, use_ortho=True
                    )
                    jev_sev = round(0.5 * (jev_sev + ortho_sev), 6)
                    ortho_verified = True
            except BackendUnavailableError:
                if not allow_classical_fallback:
                    raise
                degraded_no_jev = True
                jev_sev = None

        effective_sev = hotspot.severity_prior if jev_sev is None else jev_sev

        if effective_sev >= hitl_threshold:
            requires_hitl = True
            history.append(
                HybridSurgeryStepRecord(
                    iteration=iteration,
                    hotspot_id=hotspot.hotspot_id,
                    defect_code=hotspot.defect_code,
                    representative_edge_id=hotspot.representative_edge_id,
                    surgery_op=None,
                    jev_severity=jev_sev,
                    ortho_verified=ortho_verified,
                    action_taken="manual_hitl",
                    before_quad_score=current.quad_score,
                    after_quad_score=current.quad_score,
                    before_hd95=current.hausdorff_p95,
                    after_hd95=current.hausdorff_p95,
                )
            )
            break

        if effective_sev < action_threshold:
            tabu_edges.add(hotspot.representative_edge_id)
            history.append(
                HybridSurgeryStepRecord(
                    iteration=iteration,
                    hotspot_id=hotspot.hotspot_id,
                    defect_code=hotspot.defect_code,
                    representative_edge_id=hotspot.representative_edge_id,
                    surgery_op=None,
                    jev_severity=jev_sev,
                    ortho_verified=ortho_verified,
                    action_taken="skipped_low_severity",
                    before_quad_score=current.quad_score,
                    after_quad_score=current.quad_score,
                    before_hd95=current.hausdorff_p95,
                    after_hd95=current.hausdorff_p95,
                )
            )
            continue

        op_name = DEFECT_TO_SURGERY_OP.get(hotspot.defect_code)
        if op_name is None or op_name not in ALLOWED_SURGERY_OPS:
            raise ContractValidationError(
                f"NEG-105-05 violation: defect '{hotspot.defect_code}' has no allowlisted "
                "deterministic C++ surgery operator.",
                agent_fix_hint="Route unmapped defects to manual_hitl instead of arbitrary edits.",
            )

        pre_snap = current.snapshot()
        proposed = solver.apply_surgery_op(pre_snap.snapshot(), op_name, hotspot)

        hd95_limit = MAX_HD95_REGRESSION_RATIO * baseline_hd95
        violated = (
            not proposed.is_manifold
            or proposed.scaled_jacobian_min <= 0.0
            or proposed.hausdorff_p95 > hd95_limit
        )
        if violated:
            # Immediate rollback + tabu edge ban
            current = pre_snap
            tabu_edges.add(hotspot.representative_edge_id)
            rolled_back_steps += 1
            history.append(
                HybridSurgeryStepRecord(
                    iteration=iteration,
                    hotspot_id=hotspot.hotspot_id,
                    defect_code=hotspot.defect_code,
                    representative_edge_id=hotspot.representative_edge_id,
                    surgery_op=op_name,
                    jev_severity=jev_sev,
                    ortho_verified=ortho_verified,
                    action_taken="rolled_back",
                    before_quad_score=pre_snap.quad_score,
                    after_quad_score=proposed.quad_score,
                    before_hd95=pre_snap.hausdorff_p95,
                    after_hd95=proposed.hausdorff_p95,
                )
            )
            continue

        current = proposed
        applied_steps += 1
        if current.quad_score > best_snapshot.quad_score:
            best_snapshot = current.snapshot()
        history.append(
            HybridSurgeryStepRecord(
                iteration=iteration,
                hotspot_id=hotspot.hotspot_id,
                defect_code=hotspot.defect_code,
                representative_edge_id=hotspot.representative_edge_id,
                surgery_op=op_name,
                jev_severity=jev_sev,
                ortho_verified=ortho_verified,
                action_taken="applied",
                before_quad_score=pre_snap.quad_score,
                after_quad_score=current.quad_score,
                before_hd95=pre_snap.hausdorff_p95,
                after_hd95=current.hausdorff_p95,
            )
        )

    return HybridSurgeryResult(
        best_state=best_snapshot,
        initial_quad_score=initial_state.quad_score,
        final_quad_score=best_snapshot.quad_score,
        iterations_executed=len(history),
        applied_steps=applied_steps,
        rolled_back_steps=rolled_back_steps,
        tabu_edges=tabu_edges,
        requires_hitl=requires_hitl,
        degraded_no_jev=degraded_no_jev,
        history=history,
    )
