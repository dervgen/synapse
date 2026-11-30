"""Rectified-Flow SDE explorer and analytical reference KL computation (SYN-RFC-0070 M67).

Conventions:
    - Locked flow time direction ``t: 0 -> 1`` (noise at ``t=0`` -> clean at ``t=1``).
    - Diffusion schedule ``sigma_t = a_t * sqrt((1 - t) / max(t, t_clamp_min))``
      where ``t_clamp_min = 0.02`` guarantees finiteness near ``t = 0`` and ``sigma_t(1) = 0``.
    - Dimension-mean normalization on log-probabilities and Gaussian KL divergence
      keeps RL step magnitudes invariant across spatial/temporal latent shapes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from synapse.rl.denoising_reduction import (
    build_timestep_schedule,
    select_sde_active_steps,
)
from synapse.training.trainer import StatelessLoRATrainer, _disable_lora_adapters

__all__ = [
    "SDEExplorer",
    "SDEExplorerConfig",
    "SDEStepTransition",
    "SDETrajectory",
]


class SDEExplorerConfig(BaseModel):
    """Configuration for rectified-flow SDE exploration (t: 0 -> 1)."""

    rollout_steps: int = Field(default=6, ge=2)
    sde_noise_level: float = Field(default=0.3, ge=0.0)
    sde_t_clamp_min: float = Field(default=0.02, gt=0.0, le=0.5)
    active_fraction: float = Field(default=1.0, gt=0.0, le=1.0)
    enable_hybrid_sde: bool = False
    seed: int = 42


@dataclass
class SDEStepTransition:
    """Detached transition tuple for a single denoising step ``t -> t + dt``."""

    step_idx: int
    t: float
    dt: float
    sigma_t: float
    sigma_step: float
    is_sde_step: bool
    x_t: Any
    x_next: Any
    log_prob_old: Any
    prompt_batch: dict[str, Any]


@dataclass
class SDETrajectory:
    """Complete rollout trajectory sampled from SDEExplorer."""

    member_idx: int
    initial_noise: Any
    final_latent: Any
    transitions: list[SDEStepTransition]
    mean_log_prob: float


class SDEExplorer:
    """Rectified-flow SDE explorer with analytical reference KL via ``_disable_lora_adapters``."""

    def __init__(self, config: SDEExplorerConfig | None = None) -> None:
        self.config = config or SDEExplorerConfig()

    def sigma_t(self, t: float) -> float:
        """Compute boundary-safe noise scale ``a_t * sqrt((1 - t) / max(t, t_min))``."""
        t_c = max(0.0, min(1.0, float(t)))
        t_denom = max(t_c, float(self.config.sde_t_clamp_min))
        return float(self.config.sde_noise_level) * math.sqrt(max(0.0, 1.0 - t_c) / t_denom)

    def _step_mean(
        self,
        v_pred: Any,
        x_t: Any,
        t: float,
        dt: float,
        *,
        is_sde_step: bool,
    ) -> tuple[Any, float]:
        """Compute Gaussian transition mean and std for step ``t -> t + dt``."""
        a_t = float(self.config.sde_noise_level)
        if not is_sde_step or a_t <= 0.0 or t >= 1.0 - 1e-7:
            return x_t + dt * v_pred, 0.0

        sig = self.sigma_t(t)
        sig_step = sig * math.sqrt(max(dt, 1e-12))
        if sig_step <= 1e-12:
            return x_t + dt * v_pred, 0.0

        t_denom = max(float(t), float(self.config.sde_t_clamp_min))
        # Boundary-safe score correction: -(a_t^2 / (2 * max(t, t_min))) * (x_t - t * v_pred)
        score_coeff = (a_t * a_t) / (2.0 * t_denom)
        x0_hat = x_t - float(t) * v_pred
        drift = v_pred - score_coeff * x0_hat
        mean_next = x_t + float(dt) * drift
        return mean_next, float(sig_step)

    @staticmethod
    def dim_mean_log_prob(
        x_next: Any,
        mean_next: Any,
        sigma_step: float,
    ) -> Any:
        """Compute dimension-mean-normalized Gaussian transition log-probability."""
        import torch

        if sigma_step <= 1e-12:
            return torch.zeros(x_next.shape[0], device=x_next.device, dtype=torch.float32)

        var = float(sigma_step) ** 2
        dims = tuple(range(1, x_next.ndim)) if x_next.ndim > 1 else (0,)
        sq_diff = torch.mean((x_next - mean_next) ** 2, dim=dims)
        return -0.5 * (sq_diff / var + math.log(2.0 * math.pi * var))

    @staticmethod
    def analytical_kl(
        mean_policy: Any,
        mean_ref: Any,
        sigma_step: float,
    ) -> Any:
        """Compute dimension-mean-normalized analytical Gaussian KL(pi_theta || pi_ref)."""
        import torch

        if sigma_step <= 1e-12:
            return torch.zeros(
                mean_policy.shape[0] if mean_policy.ndim > 1 else 1,
                device=mean_policy.device,
                dtype=torch.float32,
            )

        var = float(sigma_step) ** 2
        dims = tuple(range(1, mean_policy.ndim)) if mean_policy.ndim > 1 else (0,)
        sq_mean_diff = torch.mean((mean_policy - mean_ref) ** 2, dim=dims)
        return 0.5 * sq_mean_diff / var

    def rollout_group(
        self,
        module: Any,
        base_noise: Any,
        condition_batch: dict[str, Any] | None = None,
        *,
        group_size: int = 4,
        step_seed: int = 0,
    ) -> list[SDETrajectory]:
        """Collect ``group_size`` SDE trajectories under ``torch.no_grad()`` sharing *condition_batch*."""
        import torch

        t_sched = build_timestep_schedule(self.config.rollout_steps)
        num_intervals = len(t_sched) - 1
        if self.config.enable_hybrid_sde:
            active_set = set(
                select_sde_active_steps(
                    num_intervals,
                    active_fraction=self.config.active_fraction,
                    seed=self.config.seed,
                    step=step_seed,
                )
            )
        else:
            active_set = set(range(num_intervals))

        was_training = bool(getattr(module, "training", False))
        if hasattr(module, "eval"):
            module.eval()

        base_ctx = dict(condition_batch or {})
        try:
            ref_param = next(module.parameters())
            device = ref_param.device
            dtype = torch.float32
        except (StopIteration, AttributeError):
            device = base_noise.device if hasattr(base_noise, "device") else torch.device("cpu")
            dtype = torch.float32

        base_x0 = torch.as_tensor(base_noise, device=device, dtype=dtype)
        gen = torch.Generator(device=device.type if device.type == "cpu" else "cpu")
        gen.manual_seed(int(self.config.seed) + int(step_seed) * 131)

        trajectories: list[SDETrajectory] = []
        try:
            with torch.no_grad():
                for g_idx in range(group_size):
                    x_curr = base_x0.clone()
                    transitions: list[SDEStepTransition] = []
                    log_probs: list[float] = []

                    for k in range(num_intervals):
                        t_curr = float(t_sched[k])
                        t_next = float(t_sched[k + 1])
                        dt = t_next - t_curr
                        is_sde = (k in active_set) and (self.sigma_t(t_curr) > 1e-12)

                        call_batch = dict(base_ctx)
                        t_tensor = torch.full(
                            (x_curr.shape[0],), t_curr, device=device, dtype=dtype
                        )
                        call_batch["t"] = t_tensor
                        v_pred = StatelessLoRATrainer._call_module(module, x_curr, call_batch)
                        mean_next, sig_step = self._step_mean(
                            v_pred, x_curr, t_curr, dt, is_sde_step=is_sde
                        )

                        if is_sde and sig_step > 1e-12:
                            eps_cpu = torch.randn(
                                x_curr.shape, generator=gen, dtype=dtype
                            )
                            x_next = mean_next + sig_step * eps_cpu.to(device=device)
                            lp = self.dim_mean_log_prob(x_next, mean_next, sig_step)
                        else:
                            x_next = mean_next
                            lp = torch.zeros(x_curr.shape[0], device=device, dtype=dtype)

                        detached_ctx = {
                            ck: (cv.detach().clone() if hasattr(cv, "detach") else cv)
                            for ck, cv in base_ctx.items()
                        }
                        transitions.append(
                            SDEStepTransition(
                                step_idx=k,
                                t=t_curr,
                                dt=dt,
                                sigma_t=self.sigma_t(t_curr),
                                sigma_step=sig_step,
                                is_sde_step=is_sde,
                                x_t=x_curr.detach().clone(),
                                x_next=x_next.detach().clone(),
                                log_prob_old=lp.detach().clone(),
                                prompt_batch=detached_ctx,
                            )
                        )
                        if is_sde:
                            log_probs.append(float(lp.mean().item()))
                        x_curr = x_next

                    mean_lp = float(np.mean(log_probs)) if log_probs else 0.0
                    trajectories.append(
                        SDETrajectory(
                            member_idx=g_idx,
                            initial_noise=base_x0.detach().clone(),
                            final_latent=x_curr.detach().clone(),
                            transitions=transitions,
                            mean_log_prob=mean_lp,
                        )
                    )
        finally:
            if was_training and hasattr(module, "train"):
                module.train()

        return trajectories

    def evaluate_transition(
        self,
        module: Any,
        transition: SDEStepTransition,
    ) -> tuple[Any, Any]:
        """Re-evaluate policy log-prob and analytical reference KL at a cached transition."""
        import torch

        x_t = transition.x_t
        x_next = transition.x_next
        device = x_t.device
        dtype = x_t.dtype

        call_batch = dict(transition.prompt_batch)
        call_batch["t"] = torch.full((x_t.shape[0],), transition.t, device=device, dtype=dtype)

        v_policy = StatelessLoRATrainer._call_module(module, x_t, call_batch)
        mean_policy, sig_step = self._step_mean(
            v_policy,
            x_t,
            transition.t,
            transition.dt,
            is_sde_step=transition.is_sde_step,
        )
        lp_new = self.dim_mean_log_prob(x_next, mean_policy, sig_step)

        was_training = bool(getattr(module, "training", False))
        if hasattr(module, "eval"):
            module.eval()
        try:
            with torch.no_grad(), _disable_lora_adapters(module):
                v_ref = StatelessLoRATrainer._call_module(module, x_t, call_batch, is_ref=True)
                mean_ref, _ = self._step_mean(
                    v_ref,
                    x_t,
                    transition.t,
                    transition.dt,
                    is_sde_step=transition.is_sde_step,
                )
        finally:
            if was_training and hasattr(module, "train"):
                module.train()

        kl = self.analytical_kl(mean_policy, mean_ref, sig_step)
        return lp_new, kl
