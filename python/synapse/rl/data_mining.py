"""Multi-seed preference pair mining & 4-factor active learning sample selector (SYN-RFC-0070 M67)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from synapse.observability import get_probe
from synapse.rl.schemas import PreferencePairRecord, RLRolloutSample
from synapse.rsi.pair_builder import PreferenceDatasetBuilder, PreferencePair
from synapse.training._license_guard import assert_commercial_training_license

__all__ = [
    "ActiveLearningCandidate",
    "ActiveLearningSelector",
    "MultiSeedVariationMiner",
]


class MultiSeedVariationMiner:
    """Mine valid/invalid chosen-rejected pairs from multi-seed rollouts.

    Strictly enforces:
      - ``chosen.layer0_passed == True`` (invalid mesh/topology NEVER wins even if high neural score)
      - Minimum reward gap ``chosen.reward - rejected.reward >= min_margin``
      - Bridges output pairs into :class:`synapse.rsi.pair_builder.PreferenceDatasetBuilder`
        for Rule R2 (``>= 20%`` golden anchor enforcement).
    """

    def __init__(
        self,
        *,
        min_margin: float = 0.05,
        min_golden_ratio: float = 0.20,
        auto_oversample: bool = True,
    ) -> None:
        self.min_margin = float(min_margin)
        self.min_golden_ratio = float(min_golden_ratio)
        self.auto_oversample = auto_oversample

    def mine_pairs(
        self,
        rollout_groups: Sequence[Sequence[RLRolloutSample]],
        *,
        category: str = "style",
        golden_pairs: Sequence[PreferencePair] | None = None,
        commercial_only: bool = True,
        require_license_metadata: bool = False,
    ) -> tuple[list[PreferencePairRecord], list[PreferencePair]]:
        """Mine highest-contrast pairs per prompt group and enforce R2 golden ratio if supplied."""
        mined_records: list[PreferencePairRecord] = []
        rsi_pairs: list[PreferencePair] = []

        for g_idx, group in enumerate(rollout_groups):
            for sample in group:
                meta = sample.metadata or {}
                assert_commercial_training_license(
                    license_spdx=str(meta.get("license_id") or meta.get("license_spdx") or "")
                    or None,
                    source_model_id=str(meta.get("provenance") or meta.get("source_model_id") or "")
                    or None,
                    commercial_only=commercial_only,
                    require_license_metadata=require_license_metadata,
                    target_model_family=str(meta.get("target_model_family") or "") or None,
                    context=f"MultiSeedVariationMiner.mine_pairs({sample.sample_id})",
                )
            passed = [s for s in group if s.layer0_passed]
            if not passed or len(group) < 2:
                continue

            # Chosen MUST pass Layer 0; rejected can be any strictly lower-scoring candidate
            chosen = max(passed, key=lambda s: float(s.reward))
            others = [s for s in group if s.sample_id != chosen.sample_id]
            if not others:
                continue
            rejected = min(others, key=lambda s: float(s.reward))
            margin = float(chosen.reward - rejected.reward)
            if margin < self.min_margin:
                continue

            pair_id = f"mined_g{g_idx:04d}_{chosen.sample_id}_vs_{rejected.sample_id}"
            chosen_uri = str(chosen.metadata.get("uri") or f"rollout://{chosen.sample_id}")
            rejected_uri = str(rejected.metadata.get("uri") or f"rollout://{rejected.sample_id}")
            if chosen_uri == rejected_uri:
                chosen_uri = f"{chosen_uri}#chosen"
                rejected_uri = f"{rejected_uri}#rejected"

            mined_records.append(
                PreferencePairRecord(
                    pair_id=pair_id,
                    chosen_id=chosen.sample_id,
                    rejected_id=rejected.sample_id,
                    prompt=chosen.prompt,
                    margin=round(margin, 6),
                    chosen_reward=float(chosen.reward),
                    rejected_reward=float(rejected.reward),
                    is_golden_anchor=False,
                    metadata={
                        "category": category,
                        "chosen_seed": chosen.seed,
                        "rejected_seed": rejected.seed,
                    },
                )
            )
            rsi_pairs.append(
                PreferencePair(
                    pair_id=pair_id,
                    prompt=chosen.prompt,
                    chosen_uri=chosen_uri,
                    rejected_uri=rejected_uri,
                    condition_key=str(chosen.metadata.get("condition_key") or f"prompt_{g_idx}"),
                    asset_id=str(chosen.metadata.get("asset_id") or f"group_{g_idx}"),
                    source="self",
                    category=category,
                    is_golden=False,
                )
            )

        built_pairs: list[PreferencePair] = list(rsi_pairs)
        if golden_pairs is not None:
            builder = PreferenceDatasetBuilder(
                min_golden_ratio=self.min_golden_ratio,
                auto_oversample=self.auto_oversample,
            )
            builder.add_self_pairs(rsi_pairs)
            builder.add_golden_pairs(list(golden_pairs))
            built_pairs = builder.build_pairs()

        probe = get_probe()
        if probe is not None and probe.active:
            probe.log_scalar("rl/mined_pairs_count", float(len(mined_records)))

        return mined_records, built_pairs


class ActiveLearningCandidate(BaseModel):
    """Candidate scored by 4-factor uncertainty estimation for targeted HITL / re-rollout."""

    sample_id: str
    uncertainty_score: float = Field(ge=0.0, le=1.0)
    factors: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ActiveLearningSelector:
    """Four-factor active learning uncertainty ranker.

    Factors:
      1. ``disagreement``: critic ensemble standard deviation
      2. ``reward_ambiguity``: closeness of reward to tie/midpoint uncertainty
      3. ``boundary_proximity``: closeness to physical/geometric gate boundaries
      4. ``novelty``: inverse scenario visit frequency
    """

    def __init__(
        self,
        weights: dict[str, float] | None = None,
    ) -> None:
        raw = weights or {
            "disagreement": 0.30,
            "reward_ambiguity": 0.25,
            "boundary_proximity": 0.25,
            "novelty": 0.20,
        }
        tot = max(sum(max(0.0, float(v)) for v in raw.values()), 1e-8)
        self.weights = {k: max(0.0, float(v)) / tot for k, v in raw.items()}

    def score_candidate(
        self,
        sample_id: str,
        *,
        disagreement_std: float = 0.0,
        reward: float = 0.5,
        boundary_margin: float = 0.2,
        visit_count: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> ActiveLearningCandidate:
        """Compute composite [0, 1] active-learning uncertainty score across 4 factors."""
        f_dis = float(np.clip(disagreement_std * 2.0, 0.0, 1.0))
        f_amb = float(np.clip(1.0 - abs(2.0 * float(reward) - 1.0), 0.0, 1.0))
        f_bnd = float(np.clip(np.exp(-abs(float(boundary_margin)) * 5.0), 0.0, 1.0))
        f_nov = float(1.0 / (1.0 + max(0, int(visit_count))))

        factors = {
            "disagreement": round(f_dis, 6),
            "reward_ambiguity": round(f_amb, 6),
            "boundary_proximity": round(f_bnd, 6),
            "novelty": round(f_nov, 6),
        }
        score = float(
            np.clip(
                sum(self.weights.get(k, 0.0) * v for k, v in factors.items()),
                0.0,
                1.0,
            )
        )
        return ActiveLearningCandidate(
            sample_id=sample_id,
            uncertainty_score=round(score, 6),
            factors=factors,
            metadata=dict(metadata or {}),
        )

    def select_topk(
        self,
        items: Sequence[dict[str, Any]],
        *,
        k: int = 5,
    ) -> list[ActiveLearningCandidate]:
        """Rank candidates descending by 4-factor uncertainty and return top-k."""
        scored = [
            self.score_candidate(
                str(it.get("sample_id", f"cand_{i}")),
                disagreement_std=float(it.get("disagreement_std", 0.0)),
                reward=float(it.get("reward", 0.5)),
                boundary_margin=float(it.get("boundary_margin", 0.2)),
                visit_count=int(it.get("visit_count", 0)),
                metadata=it.get("metadata"),
            )
            for i, it in enumerate(items)
        ]
        scored.sort(key=lambda c: c.uncertainty_score, reverse=True)
        return scored[: max(0, int(k))]
