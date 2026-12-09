"""Tests for RLRSIClosedLoopOrchestrator 50-scenario promotion & rollback (SYN-RFC-0070 M69)."""

from __future__ import annotations

from pathlib import Path

import pytest
from synapse.errors import ContractValidationError, RewardHackingError
from synapse.rl.orchestrator import RLRSIClosedLoopOrchestrator, RLRSILoopConfig
from synapse.rl.schemas import RLRolloutSample
from synapse.rsi.promotion_gate import BenchReport, BenchScenarioScore


def _make_report(
    n: int = 50,
    *,
    base: float = 0.70,
    delta: float = 0.0,
    regress_idx: int | None = None,
    regress_amount: float = 0.15,
    sha: str = "abc",
) -> BenchReport:
    scenarios: list[BenchScenarioScore] = []
    for i in range(n):
        val = base + delta
        if regress_idx is not None and i == regress_idx:
            val = max(0.0, base - regress_amount)
        scenarios.append(
            BenchScenarioScore(
                scenario_id=f"S{i + 1:02d}",
                overall=val,
                geom=val,
                temporal=val,
                style=val,
                fgpp_fidelity=val,
            )
        )
    mean_v = sum(s.overall for s in scenarios) / len(scenarios)
    return BenchReport(
        overall_score=mean_v,
        geom_score=mean_v,
        temporal_score=mean_v,
        style_score=mean_v,
        fgpp_fidelity_score=mean_v,
        scenarios=scenarios,
        lora_sha256=sha,
    )


def test_orchestrator_promotes_monotonically_improving_50_scenarios(tmp_path: Path) -> None:
    """Strict improvement across all 50 scenarios promotes candidate and updates baseline."""
    baseline = _make_report(50, base=0.70, sha="base0")
    candidate = _make_report(50, base=0.70, delta=0.05, sha="cand1")
    orch = RLRSIClosedLoopOrchestrator(
        RLRSILoopConfig(category="motion", min_scenarios=50, quarantine_dir=tmp_path / "q"),
        baseline_report=baseline,
        active_weights_id="v0",
    )
    groups = [
        [
            RLRolloutSample(
                sample_id="g0_a",
                prompt="robot walk",
                seed=1,
                reward=0.85,
                layer0_passed=True,
                metadata={"asset_id": "humanoid_53"},
            ),
            RLRolloutSample(
                sample_id="g0_b",
                prompt="robot walk",
                seed=2,
                reward=0.40,
                layer0_passed=False,
                metadata={"asset_id": "humanoid_53"},
            ),
        ]
    ]
    summary = orch.run_round(
        round_idx=1,
        mode="grpo",
        candidate_weights_id="v1_grpo",
        candidate_report=candidate,
        rollout_groups=groups,
        group_rewards=[0.85, 0.40],
        neural_score=0.75,
        phys_geom_score=0.72,
        layer0_pass_rate=0.90,
        motion_amplitude=0.15,
    )
    assert summary.promoted is True
    assert summary.rolled_back is False
    assert summary.active_weights_id == "v1_grpo"
    assert summary.mined_pair_count == 1
    assert len(summary.active_learning_candidates) == 2
    assert (
        summary.active_learning_candidates[0]["uncertainty_score"]
        >= (summary.active_learning_candidates[1]["uncertainty_score"])
    )
    assert orch.active_weights_id == "v1_grpo"
    assert orch.baseline_report is candidate


def test_orchestrator_rolls_back_on_single_scenario_regression(tmp_path: Path) -> None:
    """Regressing even 1 of 50 scenarios triggers automatic rollback & quarantine manifest."""
    q_dir = tmp_path / "quarantine"
    baseline = _make_report(50, base=0.70, sha="base0")
    regressed = _make_report(
        50, base=0.70, delta=0.05, regress_idx=17, regress_amount=0.12, sha="bad1"
    )

    orch = RLRSIClosedLoopOrchestrator(
        RLRSILoopConfig(category="motion", min_scenarios=50, quarantine_dir=q_dir),
        baseline_report=baseline,
        active_weights_id="v0_stable",
    )
    summary = orch.run_round(
        round_idx=2,
        mode="dpo",
        candidate_weights_id="v1_regressed",
        candidate_report=regressed,
        group_rewards=[0.75, 0.50],
        neural_score=0.72,
        phys_geom_score=0.70,
        layer0_pass_rate=0.80,
        motion_amplitude=0.12,
    )
    assert summary.promoted is False
    assert summary.rolled_back is True
    assert summary.active_weights_id == "v0_stable"
    assert orch.active_weights_id == "v0_stable"
    assert orch.baseline_report is baseline
    assert "S18" in orch.quarantined_scenarios
    assert summary.quarantine_manifest_path is not None
    assert Path(summary.quarantine_manifest_path).is_file()


def test_orchestrator_fails_closed_without_baseline_or_on_nan_hacking() -> None:
    """Missing baseline raises ContractValidationError; NaN reward triggers RewardHackingError."""
    orch_no_base = RLRSIClosedLoopOrchestrator()
    with pytest.raises(ContractValidationError):
        orch_no_base.run_round(
            round_idx=1,
            mode="local_dpo",
            candidate_weights_id="c1",
            candidate_report=_make_report(50),
        )

    orch = RLRSIClosedLoopOrchestrator(baseline_report=_make_report(50))
    with pytest.raises(RewardHackingError):
        orch.run_round(
            round_idx=1,
            mode="dense_dpo",
            candidate_weights_id="c_nan",
            candidate_report=_make_report(50, delta=0.02),
            group_rewards=[float("nan"), 0.5],
        )


def test_orchestrator_runs_online_flow_grpo_step_end_to_end() -> None:
    """Orchestrator drives FlowGRPOTrainer.train_step online when module and noise supplied."""
    torch = pytest.importorskip("torch", reason="torch not installed")
    from synapse.rl.flow_grpo import FlowGRPOConfig, FlowGRPOTrainer
    from synapse.training.backbone import build_mock_dit_backbone, resolve_target_modules
    from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer

    model = build_mock_dit_backbone(dim=16)
    lora_trainer = StatelessLoRATrainer(LoRATrainConfig(category="motion", rank=4))
    lora_trainer.inject_lora(model, resolve_target_modules(model, "motion"))
    lora_trainer.freeze_backbone(model)

    grpo = FlowGRPOTrainer(
        FlowGRPOConfig(group_size=2, rollout_steps=2, seed=7, allow_proxy_candidate=True)
    )
    orch = RLRSIClosedLoopOrchestrator(
        RLRSILoopConfig(category="motion", min_scenarios=50),
        baseline_report=_make_report(50, base=0.70, sha="base"),
        grpo_trainer=grpo,
    )
    noise = torch.randn(1, 16)
    summary = orch.run_round(
        round_idx=1,
        mode="grpo",
        candidate_weights_id="v1_online",
        candidate_report=_make_report(50, base=0.70, delta=0.04, sha="v1"),
        module=model,
        base_noise=noise,
        group_rewards=[0.8, 0.6],
        neural_score=0.75,
        phys_geom_score=0.72,
        layer0_pass_rate=0.9,
        motion_amplitude=0.1,
    )
    assert summary.grpo_summary is not None
    assert summary.grpo_summary["step"] == 1
    assert summary.promoted is True

    # Shared scheduler / detector must only advance once per round and default to live step_res rewards
    shared_grpo = FlowGRPOTrainer(
        FlowGRPOConfig(group_size=2, rollout_steps=2, seed=9, allow_proxy_candidate=True),
        scheduler=orch.scheduler,
        hacking_detector=orch.hacking_detector,
    )
    orch.grpo_trainer = shared_grpo
    prev_steps = orch.scheduler.step_count
    s2 = orch.run_round(
        round_idx=2,
        mode="grpo",
        candidate_weights_id="v2_online",
        candidate_report=_make_report(50, base=0.74, delta=0.04, sha="v2"),
        module=model,
        base_noise=noise,
        neural_score=0.78,
        phys_geom_score=0.75,
        motion_amplitude=0.1,
    )
    assert s2.grpo_summary is not None
    assert orch.scheduler.step_count == prev_steps + 1
    assert shared_grpo.scheduler is orch.scheduler
    assert shared_grpo.hacking_detector is orch.hacking_detector


def test_orchestrator_wires_ensemble_critic_and_active_learning() -> None:
    """Orchestrator executes optional EnsembleJevCritic and ActiveLearningSelector per round (P1-04)."""
    from synapse.inspect.jev_critic import EnsembleJevCritic, MockJevTransport, VisualJevCritic

    c1 = VisualJevCritic(transport=MockJevTransport(defect_overrides={"mesh_crumple": 0.1}))
    c2 = VisualJevCritic(transport=MockJevTransport(defect_overrides={"mesh_crumple": 0.7}))
    ensemble = EnsembleJevCritic([c1, c2], weights=[0.5, 0.5])

    orch = RLRSIClosedLoopOrchestrator(
        RLRSILoopConfig(category="motion", min_scenarios=50, active_learning_topk=1),
        baseline_report=_make_report(50, base=0.70, sha="base"),
        ensemble_critic=ensemble,
    )
    groups = [
        [
            RLRolloutSample(
                sample_id="low_unc", prompt="walk", seed=1, reward=0.95, layer0_passed=True
            ),
            RLRolloutSample(
                sample_id="high_unc", prompt="walk", seed=2, reward=0.50, layer0_passed=True
            ),
        ]
    ]
    summary = orch.run_round(
        round_idx=1,
        mode="dpo",
        candidate_weights_id="v1_ens",
        candidate_report=_make_report(50, base=0.70, delta=0.05, sha="v1"),
        rollout_groups=groups,
        eval_asset_id="humanoid_53",
        eval_image_uris=["mem://view0.png"],
        phys_geom_score=0.80,
    )
    assert summary.ensemble_jev_result is not None
    assert summary.ensemble_jev_result["active_critics"] == 2
    assert len(summary.active_learning_candidates) == 1
    assert summary.active_learning_candidates[0]["sample_id"] == "high_unc"
