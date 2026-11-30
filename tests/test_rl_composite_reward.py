"""Unit tests for PR-RL06: 4-layer lexicographic CompositeRewardModel."""

from __future__ import annotations

import numpy as np
from synapse.inspect.jev_critic import MockJevTransport, VisualJevCritic
from synapse.rl.reward_model import CompositeRewardModel
from synapse.rl.schemas import CompositeRewardConfig


def _closed_tetrahedron() -> tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
        dtype=np.int64,
    )
    return verts, faces


def test_composite_reward_lexicographic_hard_veto_and_grpo_shaped() -> None:
    # Candidate violating Layer 0 (non-manifold edge) MUST score strictly < 0.0
    # regardless of maxed-out neural Jev score!
    v_nm = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    f_nm = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]], dtype=np.int64)

    hard_rm = CompositeRewardModel(CompositeRewardConfig(mode="hard_veto"))
    bd_hard = hard_rm.evaluate(
        {
            "vertices": v_nm,
            "faces": f_nm,
            "metrics": {"neural_score": 1.0, "chamfer_mm": 0.1},
        }
    )
    assert not bd_hard.layer0_passed
    assert bd_hard.total_reward == -1.0
    assert bd_hard.veto_reasons

    # grpo_shaped yields bounded negative (< 0.0) ordered by violation count
    shaped_rm = CompositeRewardModel(CompositeRewardConfig(mode="grpo_shaped"))
    mild_fail = shaped_rm.evaluate(
        {"metrics": {"non_manifold_edges": 1.0, "chamfer_mm": 0.5, "neural_score": 0.99}}
    )
    severe_fail = shaped_rm.evaluate(
        {
            "metrics": {
                "non_manifold_edges": 3.0,
                "degenerate_faces": 2.0,
                "self_intersections": 1.0,
                "finite_ratio": 0.5,
                "neural_score": 1.0,
            }
        }
    )
    assert -1.0 <= severe_fail.total_reward < mild_fail.total_reward < 0.0

    # Clean candidate ALWAYS strictly >= 0.0, beating ANY failed candidate
    verts, faces = _closed_tetrahedron()
    passed_poor = shaped_rm.evaluate(
        {
            "vertices": verts,
            "faces": faces,
            "metrics": {"chamfer_mm": 12.0, "foot_sliding_cm": 5.0, "neural_score": 0.1},
        }
    )
    assert passed_poor.layer0_passed is True
    assert passed_poor.total_reward >= 0.0
    assert passed_poor.total_reward > mild_fail.total_reward


def test_composite_reward_profile_metrics_and_jev_integration() -> None:
    verts, faces = _closed_tetrahedron()
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    good_jev = VisualJevCritic(MockJevTransport(defect_overrides={}))

    rm = CompositeRewardModel(
        CompositeRewardConfig(gate_profile="track_a_asset", mode="hard_veto"),
        jev_critic=good_jev,
    )
    good = rm.evaluate(
        {
            "sample_id": "good_0",
            "vertices": verts,
            "faces": faces,
            "points": pts,
            "image_uris": ["view.png"],
            "metrics": {
                "f_score_1mm": 0.95,
                "foot_sliding_cm": 0.2,
                "volume_breathing_pct": 0.5,
                "dino_cosine_sim": 0.92,
                "patch_lpips": 0.05,
            },
        },
        reference={"points": pts},
    )
    worse = rm.evaluate(
        {
            "sample_id": "worse_0",
            "vertices": verts,
            "faces": faces,
            "points": pts + 0.05,
            "image_uris": ["view.png"],
            "metrics": {
                "f_score_1mm": 0.30,
                "foot_sliding_cm": 4.0,
                "volume_breathing_pct": 12.0,
                "dino_cosine_sim": 0.40,
                "patch_lpips": 0.60,
            },
        },
        reference={"points": pts},
    )
    assert good.layer0_passed and worse.layer0_passed
    assert 0.0 <= worse.total_reward < good.total_reward <= 1.0
    assert good.layer3_neural > 0.7
