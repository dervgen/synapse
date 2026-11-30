"""Unit tests for PR-RL05/RL06 foundation: ExitCode 60-62, Jev continuous/Hi3DEval, and identity sim."""

from __future__ import annotations

import numpy as np
import pytest
from synapse.errors import (
    BackendUnavailableError,
    EmptyAdvantageGroupError,
    ExitCode,
    PhysicsSolverError,
    RewardHackingError,
)
from synapse.inspect.jev_critic import (
    EnsembleJevCritic,
    MockJevTransport,
    VisualJevCritic,
)
from synapse.metrics.perceptual import identity_embedding_sim


def test_rl_exit_codes_and_exceptions() -> None:
    assert int(ExitCode.REWARD_HACKING) == 60
    assert int(ExitCode.EMPTY_ADVANTAGE_GROUP) == 61
    assert int(ExitCode.PHYSICS_SOLVER_FAILURE) == 62

    e1 = RewardHackingError("goodhart", agent_fix_hint="boost l0")
    assert e1.exit_code == 60
    assert e1.to_json_dict()["agent_fix_hint"] == "boost l0"

    e2 = EmptyAdvantageGroupError("all equal")
    assert e2.exit_code == 61

    e3 = PhysicsSolverError("zmp blowup")
    assert e3.exit_code == 62


def test_visual_jev_continuous_reward_and_hi3deval() -> None:
    clean_critic = VisualJevCritic(MockJevTransport(defect_overrides={}))
    noisy_critic = VisualJevCritic(
        MockJevTransport(defect_overrides={"mesh_crumple": 0.75, "seam_tearing": 0.6})
    )

    clean_res = clean_critic.compute_reward_score("a0", ["view0.png"], prompt="red mug")
    noisy_res = noisy_critic.compute_reward_score("a0", ["view0.png"], prompt="red mug")

    assert 0.0 <= noisy_res["overall_score"] < clean_res["overall_score"] <= 1.0
    assert set(clean_res["hi3deval"]) == {"geometry", "texture", "semantic", "overall"}
    hi3d = noisy_critic.evaluate_hi3deval("a0", ["view0.png"])
    assert hi3d["geometry"] < 0.9
    assert hi3d["texture"] < 0.9


def test_ensemble_jev_critic_partial_resilience_and_fail_closed() -> None:
    good = VisualJevCritic(MockJevTransport(defect_overrides={"mesh_crumple": 0.1}))
    dead = VisualJevCritic(MockJevTransport(raise_on_connect=True))

    ens = EnsembleJevCritic([good, dead], weights=[0.7, 0.3])
    out = ens.compute_reward_score("a1", ["v0.png"])
    assert out["active_critics"] == 1
    assert out["total_critics"] == 2
    assert 0.0 < out["overall_score"] <= 1.0

    dead_ens = EnsembleJevCritic([dead])
    with pytest.raises(BackendUnavailableError) as exc_info:
        dead_ens.compute_reward_score("a1", ["v0.png"])
    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE


def test_identity_embedding_sim() -> None:
    rng = np.random.default_rng(7)
    img_a = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
    assert identity_embedding_sim(img_a, img_a) == pytest.approx(1.0)

    img_b = np.clip(img_a.astype(np.int32) ^ 0xFF, 0, 255).astype(np.uint8)
    sim_diff = identity_embedding_sim(img_a, img_b)
    assert 0.0 <= sim_diff < 0.99

    with pytest.raises(BackendUnavailableError):
        identity_embedding_sim(img_a, img_a, backend="dinov2")
