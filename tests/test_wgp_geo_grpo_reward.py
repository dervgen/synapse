# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Tests for PR-WG10 commercial-clean WGP-Geo physical-reward GRPO flywheel & promotion gate."""

from __future__ import annotations

import pytest
from synapse.errors import ContractValidationError
from synapse.recon.wgp_geo import WgpGeoBlueprint
from synapse.rl.wgp_geo_reward import (
    CommercialWgpSeed,
    WgpGeoPhysicalReward,
    compute_wgp_geo_physical_reward,
    evaluate_wgp_grpo_promotion,
    generate_commercial_parametric_variations,
)


def _mug_seed_blueprint() -> WgpGeoBlueprint:
    return WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "seed_mug",
            "category": "prop.tableware",
            "metric_bbox_m": [0.12, 0.11, 0.10],
            "params": [
                {"name": "r_scale", "default_value": 1.0, "min_value": 0.80, "max_value": 1.25},
                {"name": "h_scale", "default_value": 1.0, "min_value": 0.80, "max_value": 1.25},
            ],
            "parts": [
                {
                    "part_id": "cup_body",
                    "operator": {
                        "op": "revolve",
                        "radial_segments": 24,
                        "radial_scale_param": "r_scale",
                        "height_scale_param": "h_scale",
                        "profile_rz": [
                            [0.0, 0.0],
                            [0.045, 0.0],
                            [0.045, 0.095],
                            [0.040, 0.095],
                            [0.040, 0.008],
                            [0.0, 0.008],
                        ],
                    },
                }
            ],
        }
    )


@pytest.mark.parametrize(
    ("spdx", "source_model"),
    [
        ("Research-NC-ASWF-DPEL", None),
        ("CC-BY-SA-4.0", None),
        ("CC0-1.0", "nano_banana_3_web"),
        ("MIT", "hy_motion_1_0"),
    ],
)
def test_neg_bp03_blocks_non_commercial_and_web_sources_from_grpo_training(
    spdx: str, source_model: str | None
) -> None:
    seed = CommercialWgpSeed(
        seed_id="blocked_seed",
        spdx_license=spdx,
        blueprint=_mug_seed_blueprint(),
        source_model_id=source_model,
    )
    with pytest.raises(ContractValidationError):
        generate_commercial_parametric_variations(seed, num_variants=2)


def test_commercial_parametric_variations_physical_reward_ordering_and_promotion_gate() -> None:
    seed = CommercialWgpSeed(
        seed_id="polyhaven_mug",
        spdx_license="CC0-1.0",
        blueprint=_mug_seed_blueprint(),
    )
    pairs = generate_commercial_parametric_variations(
        seed, num_variants=4, random_seed=7, grid_size=36
    )
    assert len(pairs) == 4

    baseline_rewards: list[WgpGeoPhysicalReward] = []
    candidate_rewards: list[WgpGeoPhysicalReward] = []

    for pair in pairs:
        # Exact W_GT -> highest physical reward (~1.0)
        exact_r = compute_wgp_geo_physical_reward(pair.gt_blueprint, pair)
        assert exact_r.compile_valid is True
        assert exact_r.all_manifold is True
        assert exact_r.total_reward >= 0.98

        # Perturbed baseline prediction clamped safely inside [min_value, max_value]
        perturbed_params = [
            p.model_copy(
                update={
                    "default_value": min(
                        p.max_value or 1.5,
                        max(
                            p.min_value or 0.5,
                            p.default_value * (0.82 if p.name == "r_scale" else 0.86),
                        ),
                    )
                }
            )
            for p in pair.gt_blueprint.params
        ]
        perturbed_bp = pair.gt_blueprint.model_copy(update={"params": perturbed_params})
        base_r = compute_wgp_geo_physical_reward(perturbed_bp, pair)
        assert base_r.compile_valid is True
        assert base_r.total_reward < exact_r.total_reward

        baseline_rewards.append(base_r)
        candidate_rewards.append(exact_r)

        sample = exact_r.to_rollout_sample(prompt="ceramic mug")
        assert sample.layer0_passed is True
        assert sample.reward == exact_r.total_reward

    # Invalid blueprint -> hard compile penalty (-1.0)
    bad_bp = pairs[0].gt_blueprint.model_copy(
        update={
            "parts": [
                pairs[0].gt_blueprint.parts[0].model_copy(update={"domain_category": "head_detail"})
            ]
        }
    )
    bad_r = compute_wgp_geo_physical_reward(bad_bp, pairs[0])
    assert bad_r.compile_valid is False
    assert bad_r.total_reward == -1.0

    # Monotonic promotion succeeds when every scenario improves
    promo_ok = evaluate_wgp_grpo_promotion(
        baseline_rewards,
        candidate_rewards,
        epsilon_min=0.01,
        min_scenarios=4,
        candidate_lora_sha256="a" * 64,
        raise_on_reject=False,
    )
    assert promo_ok.promoted is True
    assert promo_ok.quarantine == []

    # Regressing even a single scenario is rejected by promotion_gate
    regressed_candidates = list(candidate_rewards)
    regressed_candidates[0] = WgpGeoPhysicalReward(
        scenario_id=baseline_rewards[0].scenario_id,
        compile_valid=True,
        all_manifold=True,
        voxel_iou_3d=0.10,
        f1_at_2mm=0.10,
        ortho_view_iou=0.10,
        part_graph_f1=0.10,
        total_reward=0.10,
    )
    promo_reject = evaluate_wgp_grpo_promotion(
        baseline_rewards,
        regressed_candidates,
        epsilon_min=0.01,
        min_scenarios=4,
        raise_on_reject=False,
    )
    assert promo_reject.promoted is False
    assert len(promo_reject.quarantine) >= 1
