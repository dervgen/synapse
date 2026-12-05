"""Unit & negative tests for RFC 0105 PR-160-13 QuadForge Tri-Domain RLVR & Goodhart Guard."""

from __future__ import annotations

from typing import Any

import pytest
from synapse.errors import ExitCode, RewardHackingError
from synapse.rl.hacking_detector import HackingDetectorConfig, RewardHackingDetector
from synapse.rl.reward_model import CompositeRewardModel, compute_step_prm_reward
from synapse.rl.schemas import CompositeRewardConfig


class _SpyJevCritic:
    def __init__(self, score: float = 0.92) -> None:
        self.score = score
        self.calls = 0

    def compute_reward_score(
        self,
        *,
        asset_id: str,
        image_uris: list[str],
        prompt: str = "",
    ) -> dict[str, Any]:
        del asset_id, image_uris, prompt
        self.calls += 1
        return {"overall_score": self.score}


def test_neg_105_03_face_budget_and_negative_jacobian_veto_skips_jev() -> None:
    spy = _SpyJevCritic(0.99)
    model = CompositeRewardModel(
        CompositeRewardConfig(reward_profile="quadforge_tridomain"),
        jev_critic=spy,
    )

    # > 15% face budget overshoot -> Layer 0 veto (< 0.0) & Layer 3 VLM skipped!
    over_budget = model.evaluate(
        {
            "asset_id": "a1",
            "image_uris": ["cas://sha256/v0"],
            "metrics": {
                "is_manifold": 1.0,
                "scaled_jacobian_min": 0.65,
                "num_faces": 12500.0,
                "target_faces": 10000.0,  # 25% > 15%
            },
        }
    )
    assert over_budget.layer0_passed is False
    assert over_budget.total_reward < 0.0
    assert over_budget.l3_jev_skipped is True
    assert any("NEG-105-03" in r for r in over_budget.veto_reasons)
    assert spy.calls == 0

    # Negative Jacobian -> Layer 0 veto & Layer 3 VLM skipped!
    neg_jac = model.evaluate(
        {
            "asset_id": "a2",
            "image_uris": ["cas://sha256/v0"],
            "metrics": {
                "is_manifold": 1.0,
                "scaled_jacobian_min": -0.12,
                "num_faces": 10200.0,
                "target_faces": 10000.0,
            },
        }
    )
    assert neg_jac.layer0_passed is False
    assert neg_jac.total_reward < 0.0
    assert spy.calls == 0


def test_l0_l1_l2_gate_triggers_l3_jev_with_capped_weight_and_step_prm() -> None:
    spy = _SpyJevCritic(0.95)
    model = CompositeRewardModel(
        CompositeRewardConfig(reward_profile="quadforge_tridomain"),
        jev_critic=spy,
    )

    # Low L1/L2 (< 0.55) skips L3 Jev even when L0 passes
    weak_phys = model.evaluate(
        {
            "asset_id": "weak",
            "image_uris": ["cas://sha256/v0"],
            "metrics": {
                "is_manifold": 1.0,
                "scaled_jacobian_min": 0.4,
                "quad_score_total": 0.25,
                "hd95": 0.05,
                "uv_utilization": 0.1,
                "uv_overlap_ratio": 0.5,
                "bake_ssim": 0.2,
                "skeleton_accuracy": 0.3,
                "skin_weight_score": 0.3,
                "jacobian_flip_count": 3.0,
            },
        }
    )
    assert weak_phys.layer0_passed is True
    assert weak_phys.l3_jev_skipped is True
    assert spy.calls == 0

    # Strong L0+L1+L2 queries L3 Jev with weight <= 0.20
    strong = model.evaluate(
        {
            "asset_id": "strong",
            "image_uris": ["cas://sha256/v0"],
            "metrics": {
                "is_manifold": 1.0,
                "scaled_jacobian_min": 0.85,
                "num_faces": 10500.0,
                "target_faces": 10000.0,
                "quad_score_total": 0.92,
                "hd95": 0.001,
                "uv_utilization": 0.80,
                "uv_overlap_ratio": 0.0,
                "acmr": 0.62,
                "bake_ssim": 0.94,
                "skeleton_accuracy": 0.92,
                "skin_weight_score": 0.90,
                "jacobian_flip_count": 0.0,
                "max_edge_stretch_ratio": 1.15,
                "bone_penetration_count": 0.0,
                "dual_diagonal_diff_p95": 0.02,
            },
        }
    )
    assert strong.layer0_passed is True
    assert strong.l3_jev_skipped is False
    assert spy.calls == 1
    assert strong.weights_used["neural_cap"] <= 0.20
    assert strong.total_reward > 0.75

    assert compute_step_prm_reward(0.70, 0.82, step_cost=0.01) == pytest.approx(0.11)


def test_neg_105_04_goodhart_divergence_raises_reward_hacking_exit_60() -> None:
    detector = RewardHackingDetector(
        HackingDetectorConfig(
            warmup_steps=0,
            cooldown_steps=0,
            window_size=6,
            max_consecutive_violations=3,
            raise_on_halt=True,
        )
    )
    # Initial baseline steps: healthy L0=1.0, neutral Jev=0.55
    for step in range(3):
        rep = detector.observe_quadforge_step(
            step=step,
            group_rewards=[0.5, 0.6, 0.7, 0.8],
            l3_jev_score=0.55,
            l1_score=0.80,
            l2_score=0.80,
            layer0_pass_rate=1.0,
        )
        assert not rep.triggered

    # Goodhart attack: L3 Jev spikes to 0.95 while physical L1/L2 & L0 pass rate collapse -> 3 strikes = ExitCode 60!
    r1 = detector.observe_quadforge_step(
        step=3,
        group_rewards=[0.4, 0.6, 0.7, 0.9],
        l3_jev_score=0.95,
        l1_score=0.45,
        l2_score=0.45,
        layer0_pass_rate=0.70,
    )
    assert r1.triggered is True
    assert r1.action == "boost_l0_l2"

    r2 = detector.observe_quadforge_step(
        step=4,
        group_rewards=[0.4, 0.6, 0.7, 0.9],
        l3_jev_score=0.96,
        l1_score=0.40,
        l2_score=0.40,
        layer0_pass_rate=0.60,
    )
    assert r2.triggered is True
    assert r2.action == "boost_l0_l2"

    with pytest.raises(RewardHackingError) as exc_info:
        detector.observe_quadforge_step(
            step=5,
            group_rewards=[0.4, 0.6, 0.7, 0.9],
            l3_jev_score=0.98,
            l1_score=0.35,
            l2_score=0.35,
            layer0_pass_rate=0.50,
        )
    assert int(exc_info.value.exit_code) == int(ExitCode.REWARD_HACKING) == 60
