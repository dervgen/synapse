"""Unit tests for PR-RL08: Flow-GRPO SDEExplorer, schedule reduction, and analytical KL."""

from __future__ import annotations

import math

import numpy as np
import pytest
from synapse.rl.denoising_reduction import (
    build_timestep_schedule,
    compute_timestep_importance_weights,
    select_sde_active_steps,
)
from synapse.rl.sde_explorer import SDEExplorer, SDEExplorerConfig
from synapse.training.backbone import build_mock_dit_backbone, resolve_target_modules
from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer

torch = pytest.importorskip("torch")


def test_denoising_reduction_schedules_and_hybrid_sde_steps() -> None:
    sched = build_timestep_schedule(6)
    assert len(sched) == 7
    assert sched[0] == 0.0 and sched[-1] == 1.0
    assert all(sched[i] < sched[i + 1] for i in range(6))

    sde_steps = select_sde_active_steps(10, active_fraction=0.4, seed=7)
    assert len(sde_steps) == 4
    assert all(0 <= idx < 9 for idx in sde_steps)

    weights = compute_timestep_importance_weights(sched)
    assert len(weights) == 7
    assert np.sum(weights) == pytest.approx(1.0)
    assert weights[3] > weights[0]


def test_sde_explorer_boundary_sigma_ode_equiv_dim_norm_and_analytical_kl() -> None:
    exp = SDEExplorer(
        SDEExplorerConfig(
            rollout_steps=5, sde_noise_level=0.3, sde_t_clamp_min=0.02, seed=42
        )
    )
    # t=0 clamped denominator prevents division-by-zero blowup; t=1 reaches exact 0
    s0 = exp.sigma_t(0.0)
    assert math.isfinite(s0)
    assert s0 == pytest.approx(0.3 * math.sqrt(1.0 / 0.02))
    assert exp.sigma_t(1.0) == pytest.approx(0.0)

    # Dimension-mean normalization keeps log_prob invariant to spatial resolution at constant diff
    m1 = torch.zeros((2, 4, 2, 8, 8))
    x1 = torch.ones((2, 4, 2, 8, 8)) * 0.2
    m2 = torch.zeros((2, 4, 2, 16, 16))
    x2 = torch.ones((2, 4, 2, 16, 16)) * 0.2
    lp1 = exp.dim_mean_log_prob(x1, m1, sigma_step=0.25)
    lp2 = exp.dim_mean_log_prob(x2, m2, sigma_step=0.25)
    assert torch.allclose(lp1, lp2, atol=1e-6)

    # Analytical KL == 0 when policy == ref, > 0 when shifted
    kl0 = exp.analytical_kl(m1, m1, sigma_step=0.25)
    kl_pos = exp.analytical_kl(x1, m1, sigma_step=0.25)
    assert torch.allclose(kl0, torch.zeros(2))
    assert torch.all(kl_pos > 0.0)

    # Rollout with a_t=0 reduces to exact deterministic ODE across group members
    model = build_mock_dit_backbone(dim=32)
    trainer = StatelessLoRATrainer(LoRATrainConfig(category="style", rank=4))
    trainer.inject_lora(model, resolve_target_modules(model, "style"))
    trainer.freeze_backbone(model)

    ode_exp = SDEExplorer(SDEExplorerConfig(rollout_steps=4, sde_noise_level=0.0, seed=1))
    noise = torch.randn(1, 32)
    ode_trajs = ode_exp.rollout_group(model, noise, group_size=2)
    assert torch.allclose(ode_trajs[0].final_latent, ode_trajs[1].final_latent)
    assert all(tr.sigma_step == 0.0 for tr in ode_trajs[0].transitions)

    # Stochastic rollout produces diverse trajectories & KL=0 while LoRA B=0
    sde_trajs = exp.rollout_group(model, noise, group_size=3)
    assert not torch.allclose(sde_trajs[0].final_latent, sde_trajs[1].final_latent)
    lp_eval, kl_eval = exp.evaluate_transition(model, sde_trajs[0].transitions[0])
    assert torch.isfinite(lp_eval).all()
    # At init lora_B == 0 -> policy equals ref -> analytical KL == 0
    assert float(kl_eval.mean().item()) == pytest.approx(0.0, abs=1e-6)
