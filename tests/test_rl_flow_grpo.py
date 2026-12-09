"""Unit tests for PR-RL09: FlowGRPOTrainer 3-phase training, QLoRA, checkpointing, and empty groups."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.errors import EmptyAdvantageGroupError, ExitCode
from synapse.rl.flow_grpo import FlowGRPOConfig, FlowGRPOTrainer
from synapse.rl.sde_explorer import SDETrajectory
from synapse.training.backbone import build_mock_dit_backbone, resolve_target_modules
from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer

torch = pytest.importorskip("torch")


def _build_reward_candidate(traj: SDETrajectory, idx: int) -> dict[str, Any]:
    lat = traj.final_latent.detach().cpu().numpy()
    # Deterministic sensitivity to final_latent norm + member diversity so advantages vary
    chamfer = float(np.clip(np.mean(np.abs(lat)) + 0.05 * idx, 0.01, 20.0))
    return {
        "sample_id": f"c_{idx}",
        "metrics": {
            "chamfer_mm": chamfer,
            "foot_sliding_cm": 0.2,
            "neural_score": 0.85,
            # L0 topology keys (pass L0 gate)
            "non_manifold_edges": 0.0,
            "degenerate_faces": 0.0,
            "self_intersections": 0.0,
            "finite_ratio": 1.0,
        },
    }


@pytest.mark.parametrize("use_qlora", [False, True])
def test_flow_grpo_3phase_training_and_state_roundtrip(
    tmp_path: Path,
    use_qlora: bool,
) -> None:
    model = build_mock_dit_backbone(dim=32)
    lcfg = LoRATrainConfig(
        category="style",
        rank=4,
        use_qlora=use_qlora,
        quantization_bits=4 if use_qlora else 16,
    )
    lora_tr = StatelessLoRATrainer(lcfg)
    lora_tr.inject_lora(model, resolve_target_modules(model, "style"))
    lora_tr.freeze_backbone(model)

    trainer = FlowGRPOTrainer(
        FlowGRPOConfig(
            group_size=4,
            rollout_steps=4,
            micro_batch_size=2,
            sde_noise_level=0.35,
            kl_coef=0.05,
            lr=1e-3,
            seed=19,
        )
    )

    noise = torch.randn(1, 32)
    res0 = trainer.train_step(
        model,
        noise,
        candidate_builder=_build_reward_candidate,
        step=0,
    )
    assert not res0.skipped
    assert res0.reward_std > 0.0
    assert np.isfinite(res0.loss)
    assert res0.mean_kl >= 0.0

    # After 1 gradient step on LoRA weights, KL from initial ref >= 0 and step 1 succeeds
    res1 = trainer.train_step(
        model,
        noise,
        candidate_builder=_build_reward_candidate,
        step=1,
    )
    assert not res1.skipped

    # Save & restore state dict cleanly across LoRA and QLoRA
    ckpt = tmp_path / f"grpo_{'qlora' if use_qlora else 'lora'}.pt"
    trainer.save_state_dict(ckpt, model)
    trainer2 = FlowGRPOTrainer(trainer.config)
    restored_step = trainer2.load_state_dict(ckpt, model)
    assert restored_step == 2


def test_flow_grpo_zero_variance_skip_and_raise_modes() -> None:
    model = build_mock_dit_backbone(dim=32)
    lora_tr = StatelessLoRATrainer(LoRATrainConfig(category="style", rank=4))
    lora_tr.inject_lora(model, resolve_target_modules(model, "style"))
    lora_tr.freeze_backbone(model)

    def _constant_candidate(_traj: SDETrajectory, idx: int) -> dict[str, Any]:
        return {
            "sample_id": f"const_{idx}",
            "metrics": {
                "chamfer_mm": 1.0,
                "neural_score": 0.8,
                "non_manifold_edges": 0.0,
                "degenerate_faces": 0.0,
                "self_intersections": 0.0,
                "finite_ratio": 1.0,
            },
        }

    # Skip mode skips cleanly with skipped=True and zero NaNs
    skip_tr = FlowGRPOTrainer(FlowGRPOConfig(group_size=3, on_degenerate_group="skip"))
    res_skip = skip_tr.train_step(
        model, torch.randn(1, 32), candidate_builder=_constant_candidate, step=0
    )
    assert res_skip.skipped
    assert res_skip.skip_reason == "zero_advantage_variance"
    assert res_skip.loss == 0.0

    # Raise mode raises EmptyAdvantageGroupError (ExitCode 61)
    raise_tr = FlowGRPOTrainer(FlowGRPOConfig(group_size=3, on_degenerate_group="raise"))
    with pytest.raises(EmptyAdvantageGroupError) as exc_info:
        raise_tr.train_step(
            model, torch.randn(1, 32), candidate_builder=_constant_candidate, step=0
        )
    assert exc_info.value.exit_code == ExitCode.EMPTY_ADVANTAGE_GROUP


def test_flow_grpo_default_candidate_builder_updates_weights_without_skipping() -> None:
    """Default candidate_builder=None must pass finiteness L0 and update LoRA weights (P0-01)."""
    from synapse.rl.flow_grpo import _build_default_latent_candidate
    from synapse.rl.sde_explorer import SDEStepTransition

    model = build_mock_dit_backbone(dim=32)
    lora_tr = StatelessLoRATrainer(LoRATrainConfig(category="motion", rank=4))
    lora_tr.inject_lora(model, resolve_target_modules(model, "motion"))
    lora_tr.freeze_backbone(model)

    initial_b_norm = sum(
        float(p.detach().abs().sum().item()) for n, p in model.named_parameters() if "lora_B" in n
    )
    assert initial_b_norm == pytest.approx(0.0)

    trainer = FlowGRPOTrainer(
        FlowGRPOConfig(
            group_size=3,
            rollout_steps=3,
            micro_batch_size=2,
            sde_noise_level=0.3,
            lr=1e-3,
            seed=7,
            allow_proxy_candidate=True,
        )
    )
    results = trainer.run_steps(model, steps=2)
    assert len(results) == 2
    assert all(not r.skipped for r in results)
    assert all(r.layer0_pass_rate == pytest.approx(1.0) for r in results)
    assert all(r.reward_std > 0.0 for r in results)

    updated_b_norm = sum(
        float(p.detach().abs().sum().item()) for n, p in model.named_parameters() if "lora_B" in n
    )
    assert updated_b_norm > 0.0

    # Non-finite or collapsed default latents fail closed at Layer 0
    nan_traj = SDETrajectory(
        member_idx=0,
        initial_noise=torch.zeros(1, 8),
        final_latent=torch.tensor([[float("nan"), 1.0, 2.0, 3.0]]),
        transitions=[
            SDEStepTransition(
                step_idx=0,
                t=0.0,
                dt=0.5,
                sigma_t=0.5,
                sigma_step=0.25,
                is_sde_step=True,
                x_t=torch.zeros(1, 4),
                x_next=torch.zeros(1, 4),
                log_prob_old=torch.zeros(1),
                prompt_batch={},
            )
        ],
        mean_log_prob=0.0,
    )
    nan_cand = _build_default_latent_candidate(nan_traj, 0, 0)
    assert nan_cand["metrics"]["finite_ratio"] < 1.0

    flat_traj = SDETrajectory(
        member_idx=1,
        initial_noise=torch.zeros(1, 8),
        final_latent=torch.ones(1, 8),
        transitions=[],
        mean_log_prob=0.0,
    )
    flat_cand = _build_default_latent_candidate(flat_traj, 1, 0)
    assert flat_cand.get("layer0_passed") is False
