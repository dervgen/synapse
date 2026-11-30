"""Denoising step schedule and MixGRPO hybrid ODE/SDE window reduction (SYN-RFC-0070 M67)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, Field

__all__ = [
    "DenoisingReductionConfig",
    "build_timestep_schedule",
    "compute_timestep_importance_weights",
    "select_sde_active_steps",
]


class DenoisingReductionConfig(BaseModel):
    """Configuration for accelerated Flow-GRPO rollout schedules and sparse SDE steps."""

    rollout_steps: int = Field(default=10, ge=2)
    eval_steps: int = Field(default=30, ge=2)
    active_fraction: float = Field(default=0.5, gt=0.0, le=1.0)
    focus_mid_window: tuple[float, float] = (0.15, 0.75)
    importance_power: float = Field(default=1.0, gt=0.0)
    seed: int = 42


def build_timestep_schedule(num_steps: int) -> list[float]:
    """Build strictly increasing rectified-flow timesteps ``t in [0.0, 1.0]``.

    Returns ``num_steps + 1`` endpoints so adjacent differences define ``num_steps``
    intervals ``t_k -> t_{k+1}`` advancing monotonically from ``t=0`` (noise) to
    ``t=1`` (clean sample).
    """
    n = max(2, int(num_steps))
    grid = np.linspace(0.0, 1.0, n + 1, dtype=np.float64)
    return [round(float(x), 8) for x in grid]


def select_sde_active_steps(
    num_steps: int,
    *,
    active_fraction: float = 0.5,
    focus_mid_window: tuple[float, float] = (0.15, 0.75),
    seed: int = 42,
    step: int = 0,
) -> list[int]:
    """Select active stochastic SDE step indices (MixGRPO hybrid ODE+SDE reduction).

    Keeps the final step near ``t=1`` deterministic ODE while sampling stochastic
    exploration steps primarily within ``focus_mid_window`` where 3D structure
    and motion trajectories diverge.
    """
    n = max(1, int(num_steps))
    if active_fraction >= 1.0 or n <= 1:
        return list(range(n))

    k = max(1, min(n, int(round(n * float(active_fraction)))))
    lo, hi = float(focus_mid_window[0]), float(focus_mid_window[1])
    t_sched = build_timestep_schedule(n)

    # Candidate step midpoints prioritizing the high-leverage mid-trajectory window
    in_window = [
        idx for idx in range(n - 1) if lo <= 0.5 * (t_sched[idx] + t_sched[idx + 1]) <= hi
    ]
    if not in_window:
        in_window = list(range(max(1, n - 1)))

    rng = np.random.default_rng(int(seed) + int(step) * 1009)
    if len(in_window) >= k:
        chosen = rng.choice(in_window, size=k, replace=False)
        return sorted(int(i) for i in chosen)

    # Supplement from remaining non-terminal steps if window is smaller than k
    remaining = [idx for idx in range(n) if idx not in set(in_window)]
    extra_needed = min(k - len(in_window), len(remaining))
    extra = (
        list(rng.choice(remaining, size=extra_needed, replace=False))
        if extra_needed > 0
        else []
    )
    return sorted([int(i) for i in in_window] + [int(i) for i in extra])


def compute_timestep_importance_weights(
    t_values: Sequence[float],
    *,
    power: float = 1.0,
) -> np.ndarray:
    """Compute bell-shaped importance weights peaked at mid-trajectory ``t = 0.5``."""
    arr = np.asarray(list(t_values), dtype=np.float64)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    clamped = np.clip(arr, 1e-4, 1.0 - 1e-4)
    raw = np.power(4.0 * clamped * (1.0 - clamped), float(power))
    total = float(np.sum(raw))
    if total <= 1e-12:
        return np.full_like(raw, 1.0 / len(raw))
    return np.asarray(raw / total, dtype=np.float64)
