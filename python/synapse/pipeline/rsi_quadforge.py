"""RFC 0105 / 0106 (PLAN-0160 PR-160-16): 6-Step Tri-Domain Anti-Collapse RSI Engine.

Orchestrates Round ``k -> k+1`` self-improvement across Quad / Rig / UV + Visual-JEV:
1. Heterogeneous frozen dual-judge verification (`ADR-106-04` / `NEG-106-08`) — forbids
   same-round self-judging and identical `(model_id, calibration_sha256)` echo chambers.
2. Closed-form physical verification (`MeshTriDomainPhysicsChecker`, `NEG-105-08`) —
   any failed physics candidate is quarantined to `HARD_NEGATIVE` (never SFT positive).
3. Tier-1 failure attribution (`attribute_tridomain_failure_to_track`) routing failures
   into `Track A/B`, `Track R`, `Track U`, or `Track J`.
4. Golden anchor-mix enforcement (`>= 30%`, `NEG-105-07`).
5. Tri-domain monotonic promotion gate (`evaluate_recon_rsi_promotion`) with automatic
   `quarantine_manifest.json` emission and `QualityGateError(40)` fail-closed halt.
6. Structured `QuadForgeRsiRoundResult` ledger output.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from synapse.errors import ContractValidationError
from synapse.inspect.jev_critic import EnsembleJevCritic, VisualJevCritic
from synapse.rsi.dual_verifier import (
    MeshTriDomainPhysicsChecker,
    MeshTriDomainPhysicsThresholds,
    VerificationVerdict,
)
from synapse.rsi.promotion_gate import (
    PromotionResult,
    ReconTriDomainBenchReport,
    evaluate_recon_rsi_promotion,
)

__all__ = [
    "JudgeIdentitySpec",
    "QuadForgeRsiCandidate",
    "QuadForgeRsiRoundResult",
    "run_quadforge_rsi_round",
    "validate_heterogeneous_judges",
]


@dataclass(frozen=True)
class JudgeIdentitySpec:
    """Identity metadata for a frozen RSI judge (`ADR-106-04`)."""

    model_id: str
    calibration_sha256: str
    trained_round_id: int
    critic: VisualJevCritic | None = None


@dataclass(frozen=True)
class QuadForgeRsiCandidate:
    """Single Round-k rollout candidate carrying physical metrics and visual Jev score/views."""

    sample_id: str
    physics_metrics: dict[str, Any]
    jev_score: float = 0.0
    is_anchor_sample: bool = False
    image_uris: tuple[str, ...] = ()
    prompt: str = ""


@dataclass
class QuadForgeRsiRoundResult:
    """Consolidated output of one 6-step QuadForge tri-domain RSI round."""

    round_id: int
    accepted_sample_ids: list[str]
    hard_negative_sample_ids: list[str]
    rejected_sample_ids: list[str]
    track_attribution_counts: dict[str, int]
    anchor_mix_ratio: float
    verdicts: list[VerificationVerdict] = field(default_factory=list)
    promotion: PromotionResult | None = None
    quarantine_manifest_path: str | None = None
    live_judged_count: int = 0
    live_judge_scores: dict[str, float] = field(default_factory=dict)


def validate_heterogeneous_judges(
    primary: JudgeIdentitySpec,
    secondary: JudgeIdentitySpec,
    *,
    current_round_id: int,
) -> None:
    """Enforce ``ADR-106-04`` / ``NEG-106-08``: frozen previous-round heterogeneous dual judges."""
    if (
        primary.trained_round_id >= current_round_id
        or secondary.trained_round_id >= current_round_id
    ):
        raise ContractValidationError(
            f"ADR-106-04 violation: RSI Round {current_round_id} must be judged by frozen "
            f"prior-round critics (< {current_round_id}), got primary={primary.trained_round_id}, "
            f"secondary={secondary.trained_round_id}.",
            agent_fix_hint="Freeze Round k-1 critic weights before judging Round k candidates.",
        )
    id_a = (primary.model_id.strip(), primary.calibration_sha256.strip())
    id_b = (secondary.model_id.strip(), secondary.calibration_sha256.strip())
    if not id_a[0] or not id_b[0] or id_a == id_b:
        raise ContractValidationError(
            f"NEG-106-08 violation: dual RSI judges must have distinct non-empty "
            f"(model_id, calibration_sha256); got {id_a!r} vs {id_b!r}.",
            agent_fix_hint="Pair two heterogeneous VLM critics (e.g. Qwen2.5-VL + InternVL2.5).",
        )
    if primary.critic is not None and secondary.critic is not None:
        # Also validate live EnsembleJevCritic heterogeneity contract
        EnsembleJevCritic([primary.critic, secondary.critic], require_heterogeneous=True)


def run_quadforge_rsi_round(
    *,
    round_id: int,
    primary_judge: JudgeIdentitySpec,
    secondary_judge: JudgeIdentitySpec,
    candidates: Sequence[QuadForgeRsiCandidate],
    baseline_report: ReconTriDomainBenchReport,
    candidate_report: ReconTriDomainBenchReport,
    physics_thresholds: MeshTriDomainPhysicsThresholds | None = None,
    quarantine_out_path: Path | None = None,
    raise_on_reject: bool = True,
) -> QuadForgeRsiRoundResult:
    """Execute the 6-step anti-collapse tri-domain RSI loop for ``Round k -> k+1``."""
    # Step 1: Heterogeneous frozen dual-judge guard (and construct live EnsembleJevCritic when critics provided)
    validate_heterogeneous_judges(primary_judge, secondary_judge, current_round_id=round_id)
    live_ensemble: EnsembleJevCritic | None = None
    if primary_judge.critic is not None and secondary_judge.critic is not None:
        live_ensemble = EnsembleJevCritic(
            [primary_judge.critic, secondary_judge.critic],
            require_heterogeneous=True,
        )

    # Step 2 & 3: Deterministic physics-first verification (NEG-105-08) + live dual-judge + Tier-1 track attribution
    checker = MeshTriDomainPhysicsChecker(thresholds=physics_thresholds)
    accepted: list[str] = []
    hard_negatives: list[str] = []
    rejected: list[str] = []
    track_counts: Counter[str] = Counter()
    verdicts: list[VerificationVerdict] = []
    live_judge_scores: dict[str, float] = {}

    for cand in candidates:
        effective_jev = float(cand.jev_score)
        if live_ensemble is not None and cand.image_uris:
            ens_out = live_ensemble.compute_reward_score(
                cand.sample_id,
                list(cand.image_uris),
                prompt=cand.prompt,
            )
            effective_jev = float(ens_out.get("overall_score", effective_jev))
            live_judge_scores[cand.sample_id] = round(effective_jev, 6)
        vd = checker.verify_mesh_candidate(
            cand.sample_id,
            cand.physics_metrics,
            jev_score=effective_jev,
        )
        verdicts.append(vd)
        if vd.verdict == "ACCEPT":
            accepted.append(cand.sample_id)
        elif vd.verdict == "HARD_NEGATIVE":
            hard_negatives.append(cand.sample_id)
            for bucket in vd.target_lora_buckets:
                track_counts[bucket] += 1
        else:
            rejected.append(cand.sample_id)
            for bucket in vd.target_lora_buckets:
                track_counts[bucket] += 1

    # Step 4: Anchor mix computation across accepted SFT pool (plus report check)
    anchor_in_pool = sum(
        1 for c in candidates if c.is_anchor_sample and c.sample_id in set(accepted)
    )
    pool_anchor_ratio = (
        round(anchor_in_pool / len(accepted), 6) if accepted else candidate_report.anchor_mix_ratio
    )
    effective_anchor_ratio = min(pool_anchor_ratio, candidate_report.anchor_mix_ratio)
    report_for_gate = candidate_report.model_copy(
        update={"anchor_mix_ratio": effective_anchor_ratio}
    )

    # Step 5: Monotonic tri-domain promotion gate + automatic quarantine manifest
    promotion = evaluate_recon_rsi_promotion(
        baseline=baseline_report,
        candidate=report_for_gate,
        quarantine_out_path=quarantine_out_path,
        raise_on_reject=raise_on_reject,
    )

    # Step 6: Return consolidated round ledger
    q_path = (
        str(quarantine_out_path.resolve())
        if (not promotion.promoted and quarantine_out_path is not None)
        else None
    )
    return QuadForgeRsiRoundResult(
        round_id=round_id,
        accepted_sample_ids=accepted,
        hard_negative_sample_ids=hard_negatives,
        rejected_sample_ids=rejected,
        track_attribution_counts=dict(track_counts),
        anchor_mix_ratio=effective_anchor_ratio,
        verdicts=verdicts,
        promotion=promotion,
        quarantine_manifest_path=q_path,
        live_judged_count=len(live_judge_scores),
        live_judge_scores=live_judge_scores,
    )
