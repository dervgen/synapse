"""Unit tests for PR-RL10: MultiSeedVariationMiner (R2 golden >=20%) & ActiveLearningSelector."""

from __future__ import annotations

from synapse.rl.data_mining import ActiveLearningSelector, MultiSeedVariationMiner
from synapse.rl.schemas import RLRolloutSample
from synapse.rsi.pair_builder import PreferencePair


def test_multi_seed_variation_miner_enforces_l0_and_r2_golden() -> None:
    miner = MultiSeedVariationMiner(min_margin=0.10, min_golden_ratio=0.20, auto_oversample=True)

    groups = [
        [
            # Highest reward numerically, but failed Layer 0 -> MUST NEVER be chosen!
            RLRolloutSample(
                sample_id="g0_invalid", prompt="hero walk", seed=1, reward=0.95, layer0_passed=False
            ),
            RLRolloutSample(
                sample_id="g0_valid", prompt="hero walk", seed=2, reward=0.80, layer0_passed=True
            ),
            RLRolloutSample(
                sample_id="g0_weak", prompt="hero walk", seed=3, reward=0.30, layer0_passed=True
            ),
        ],
        [
            # Margin too small (< 0.10) -> ignored
            RLRolloutSample(
                sample_id="g1_a", prompt="cup", seed=1, reward=0.70, layer0_passed=True
            ),
            RLRolloutSample(
                sample_id="g1_b", prompt="cup", seed=2, reward=0.65, layer0_passed=True
            ),
        ],
    ]
    golden = [
        PreferencePair(
            pair_id="gold_0",
            prompt="golden anchor",
            chosen_uri="gold://chosen0",
            rejected_uri="gold://rej0",
            condition_key="cond0",
            asset_id="asset0",
            source="golden",
            is_golden=True,
        )
    ]

    mined, dataset = miner.mine_pairs(groups, category="motion", golden_pairs=golden)
    assert len(mined) == 1
    assert mined[0].chosen_id == "g0_valid"
    assert mined[0].rejected_id == "g0_weak"
    assert mined[0].margin == 0.5

    golden_count = sum(1 for p in dataset if p.is_golden)
    assert golden_count / len(dataset) >= 0.20


def test_active_learning_4_factor_uncertainty_selector() -> None:
    selector = ActiveLearningSelector()
    items = [
        {
            "sample_id": "easy_seen",
            "disagreement_std": 0.01,
            "reward": 0.95,
            "boundary_margin": 0.80,
            "visit_count": 10,
        },
        {
            "sample_id": "high_uncertainty_novel",
            "disagreement_std": 0.45,
            "reward": 0.50,
            "boundary_margin": 0.01,
            "visit_count": 0,
        },
        {
            "sample_id": "moderate",
            "disagreement_std": 0.15,
            "reward": 0.65,
            "boundary_margin": 0.20,
            "visit_count": 2,
        },
    ]
    top2 = selector.select_topk(items, k=2)
    assert len(top2) == 2
    assert top2[0].sample_id == "high_uncertainty_novel"
    assert top2[0].uncertainty_score > top2[1].uncertainty_score
    assert set(top2[0].factors) == {
        "disagreement",
        "reward_ambiguity",
        "boundary_proximity",
        "novelty",
    }
