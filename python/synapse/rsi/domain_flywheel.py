"""Domain-sharded RSI flywheel & dual-suite monotonic promotion gate (DESIGN-RECON-DOMAIN-UNIFIED-v1).

Connects multi-domain L1 auto-repair / L2 manual refinement outcomes into:
1. Domain-tagged ``PreferencePair`` shards built via ``PreferenceDatasetBuilder``
   (strictly enforcing the >= 20% L0 golden anchor redline).
2. Dual-suite monotonic promotion (``evaluate_domain_monotonic_promotion``):
   a candidate recipe / LoRA / model for domain ``D`` promotes ONLY IF:
   - Target domain suite mean score strictly improves with zero per-asset regression, AND
   - Core ``ReconBench-v1`` suite incurs zero regression (anti-forgetting guard).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from synapse.recon.domains.base import AssetDomain, DomainRunResult
from synapse.rsi.pair_builder import PreferenceDatasetBuilder, PreferencePair


@dataclass(frozen=True)
class DomainFlywheelSample:
    """Structured failure-to-repaired preference sample captured from Tier-0 L1/L2."""

    sample_id: str
    domain: AssetDomain
    asset_id: str
    failed_gates: tuple[str, ...]
    initial_score: float
    final_score: float
    rejected_uri: str
    chosen_uri: str
    actions_applied: tuple[str, ...]
    source: str = "self"  # "self" (L1 repair) or "human" (L2 manual refine)
    is_golden: bool = False

    def to_preference_pair(self) -> PreferencePair:
        """Convert into a domain-tagged ``PreferencePair`` for DPO / Local-DPO training."""
        src: Any = "golden" if self.is_golden else ("human" if self.source == "human" else "self")
        return PreferencePair(
            pair_id=self.sample_id,
            prompt=(
                f"domain={self.domain} asset={self.asset_id} "
                f"fix_gates={','.join(self.failed_gates) or 'none'} "
                f"actions={','.join(self.actions_applied) or 'manual'}"
            ),
            chosen_uri=self.chosen_uri,
            rejected_uri=self.rejected_uri,
            condition_key=f"domain:{self.domain}:{self.asset_id}",
            asset_id=self.asset_id,
            source_intent_id=self.sample_id,
            source=src,
            category=f"domain_{self.domain}",
            is_golden=self.is_golden,
        )


class DomainPreferenceRouter:
    """Routes L1/L2 repair outcomes into per-domain preference datasets with 20% golden enforcement."""

    def __init__(self) -> None:
        self._samples_by_domain: dict[str, list[DomainFlywheelSample]] = {}

    def record_run_result(
        self,
        result: DomainRunResult,
        *,
        rejected_uri: str,
        chosen_uri: str,
        is_human_refined: bool = False,
        is_golden: bool = False,
    ) -> DomainFlywheelSample | None:
        """Record an improved L1-repaired or L2-human-refined run into the domain shard."""
        if not is_human_refined and result.triage != "L1_REPAIRED_PASS":
            return None
        actions = tuple(act for rec in result.repair_history for act in rec.actions_applied)
        sample = DomainFlywheelSample(
            sample_id=f"{result.domain}_{result.asset_id}_{len(self._samples_by_domain.get(result.domain, [])) + 1:04d}",
            domain=result.domain,
            asset_id=result.asset_id,
            failed_gates=result.initial_domain_report.failed_gate_ids,
            initial_score=result.initial_domain_report.domain_score,
            final_score=result.domain_report.domain_score,
            rejected_uri=rejected_uri,
            chosen_uri=chosen_uri,
            actions_applied=actions,
            source="human" if is_human_refined else "self",
            is_golden=is_golden,
        )
        self._samples_by_domain.setdefault(result.domain, []).append(sample)
        return sample

    def build_domain_dataset(
        self,
        domain: AssetDomain,
        *,
        golden_anchors: Sequence[PreferencePair],
        min_golden_ratio: float = 0.20,
    ) -> list[PreferencePair]:
        """Build a domain-sharded DPO dataset enforcing the >= 20% golden sample redline."""
        samples = self._samples_by_domain.get(domain, [])
        builder = PreferenceDatasetBuilder(min_golden_ratio=min_golden_ratio)
        self_pairs = [
            s.to_preference_pair() for s in samples if s.source == "self" and not s.is_golden
        ]
        human_pairs = [
            s.to_preference_pair() for s in samples if s.source == "human" and not s.is_golden
        ]
        golden_from_samples = [s.to_preference_pair() for s in samples if s.is_golden]
        if self_pairs:
            builder.add_self_pairs(self_pairs)
        if human_pairs:
            builder.add_human_pairs(human_pairs)
        builder.add_golden_pairs(list(golden_anchors) + golden_from_samples)
        return builder.build_pairs()

    def counts_by_domain(self) -> dict[str, int]:
        return {k: len(v) for k, v in sorted(self._samples_by_domain.items())}


@dataclass(frozen=True)
class DomainPromotionDecision:
    """Result of dual-suite (Target Domain + Core ReconBench) monotonic promotion check."""

    domain: AssetDomain
    promoted: bool
    domain_delta: float
    core_delta: float
    domain_asset_regressions: tuple[str, ...] = ()
    core_asset_regressions: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "promoted": self.promoted,
            "domain_delta": round(float(self.domain_delta), 4),
            "core_delta": round(float(self.core_delta), 4),
            "domain_asset_regressions": list(self.domain_asset_regressions),
            "core_asset_regressions": list(self.core_asset_regressions),
            "reasons": list(self.reasons),
            "details": self.details,
        }


def evaluate_domain_monotonic_promotion(
    domain: AssetDomain,
    *,
    baseline_domain_scores: Mapping[str, float],
    candidate_domain_scores: Mapping[str, float],
    baseline_core_scores: Mapping[str, float],
    candidate_core_scores: Mapping[str, float],
    min_domain_gain: float = 0.5,
    max_per_asset_drop: float = 0.25,
) -> DomainPromotionDecision:
    """Evaluate dual-suite monotonic promotion for a domain recipe / LoRA / model candidate.

    Promotion succeeds ONLY when ALL 4 conditions hold:
    1. Target domain mean score improves by >= ``min_domain_gain``.
    2. Zero per-asset regression (> ``max_per_asset_drop``) in the target domain suite.
    3. Core ReconBench mean score does not regress (``core_delta >= -0.1``).
    4. Zero per-asset regression (> ``max_per_asset_drop``) in the Core ReconBench suite.
    """
    reasons: list[str] = []
    dom_regs: list[str] = []
    core_regs: list[str] = []

    shared_dom = sorted(set(baseline_domain_scores.keys()) & set(candidate_domain_scores.keys()))
    shared_core = sorted(set(baseline_core_scores.keys()) & set(candidate_core_scores.keys()))

    if not shared_dom:
        return DomainPromotionDecision(
            domain=domain,
            promoted=False,
            domain_delta=0.0,
            core_delta=0.0,
            reasons=("no_shared_domain_assets",),
        )
    if not shared_core:
        return DomainPromotionDecision(
            domain=domain,
            promoted=False,
            domain_delta=0.0,
            core_delta=0.0,
            reasons=("no_shared_core_assets",),
        )

    base_dom_mean = sum(float(baseline_domain_scores[k]) for k in shared_dom) / len(shared_dom)
    cand_dom_mean = sum(float(candidate_domain_scores[k]) for k in shared_dom) / len(shared_dom)
    dom_delta = cand_dom_mean - base_dom_mean

    base_core_mean = sum(float(baseline_core_scores[k]) for k in shared_core) / len(shared_core)
    cand_core_mean = sum(float(candidate_core_scores[k]) for k in shared_core) / len(shared_core)
    core_delta = cand_core_mean - base_core_mean

    for aid in shared_dom:
        drop = float(baseline_domain_scores[aid]) - float(candidate_domain_scores[aid])
        if drop > max_per_asset_drop:
            dom_regs.append(f"{aid} (-{drop:.2f})")

    for aid in shared_core:
        drop = float(baseline_core_scores[aid]) - float(candidate_core_scores[aid])
        if drop > max_per_asset_drop:
            core_regs.append(f"{aid} (-{drop:.2f})")

    if dom_delta < min_domain_gain:
        reasons.append(f"domain_gain_insufficient ({dom_delta:+.2f} < +{min_domain_gain:.2f})")
    if dom_regs:
        reasons.append(f"domain_asset_regressions ({len(dom_regs)})")
    if core_delta < -0.1:
        reasons.append(f"core_mean_regressed ({core_delta:+.2f} < -0.10)")
    if core_regs:
        reasons.append(f"core_asset_regressions ({len(core_regs)})")

    return DomainPromotionDecision(
        domain=domain,
        promoted=len(reasons) == 0,
        domain_delta=dom_delta,
        core_delta=core_delta,
        domain_asset_regressions=tuple(dom_regs),
        core_asset_regressions=tuple(core_regs),
        reasons=tuple(reasons),
        details={
            "baseline_domain_mean": round(base_dom_mean, 3),
            "candidate_domain_mean": round(cand_dom_mean, 3),
            "baseline_core_mean": round(base_core_mean, 3),
            "candidate_core_mean": round(cand_core_mean, 3),
        },
    )
