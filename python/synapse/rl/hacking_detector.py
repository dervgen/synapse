"""Four-signal Reward Hacking & Degeneration Detector with Rule R5 intervention (SYN-RFC-0070)."""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from synapse.errors import RewardHackingError
from synapse.observability import get_probe
from synapse.rl.schemas import HackingReport

__all__ = [
    "HackingDetectorConfig",
    "RewardHackingDetector",
]


class HackingDetectorConfig(BaseModel):
    """Thresholds and timing windows for the 4-signal hacking detector."""

    warmup_steps: int = Field(default=20, ge=0)
    cooldown_steps: int = Field(default=10, ge=0)
    window_size: int = Field(default=10, ge=3)
    goodhart_gap_threshold: float = Field(default=0.25, gt=0.0)
    goodhart_l0_drop_threshold: float = Field(default=0.05, ge=0.0)
    collapse_std_threshold: float = Field(default=1e-4, ge=0.0)
    collapse_patience: int = Field(default=3, ge=1)
    static_motion_floor: float = Field(default=0.005, ge=0.0)
    kl_explosion_threshold: float = Field(default=0.5, gt=0.0)
    r5_l0_multiplier: float = Field(default=2.0, gt=1.0)
    max_consecutive_violations: int = Field(default=3, ge=1)
    raise_on_halt: bool = True


class RewardHackingDetector:
    """Monitors RL training trajectories across 4 orthogonal failure/hacking signals:

    1. **Goodhart divergence**: neural critic reward rises while physical/geometric L0/L1 drops.
    2. **Variance collapse**: group reward standard deviation collapses below threshold.
    3. **Static motion freeze (Rule R7)**: motion amplitude falls below floor despite positive reward.
    4. **Numeric / KL anomaly**: non-finite rewards/losses or KL divergence explosion.

    Implements warmup (default 20 steps), cooldown (default 10 steps), Rule R5
    automatic L0+L2 weight amplification, and fail-closed :class:`RewardHackingError` (ExitCode 60).
    """

    def __init__(self, config: HackingDetectorConfig | None = None) -> None:
        self.config = config or HackingDetectorConfig()
        win = int(self.config.window_size)
        self._neural_hist: deque[float] = deque(maxlen=win)
        self._phys_geom_hist: deque[float] = deque(maxlen=win)
        self._l0_pass_hist: deque[float] = deque(maxlen=win)
        self._step_count: int = 0
        self._last_alert_step: int = -10_000
        self._low_std_streak: int = 0
        self._violation_streak: int = 0

    # -- Serialization for checkpoint round-trip (PR-FIX-07) ----------------

    def state_dict(self) -> dict[str, Any]:
        """Return serialisable snapshot of detector internal state."""
        return {
            "step_count": self._step_count,
            "last_alert_step": self._last_alert_step,
            "low_std_streak": self._low_std_streak,
            "violation_streak": self._violation_streak,
            "neural_hist": list(self._neural_hist),
            "phys_geom_hist": list(self._phys_geom_hist),
            "l0_pass_hist": list(self._l0_pass_hist),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore detector state from a previous :meth:`state_dict` snapshot."""
        self._step_count = int(state.get("step_count", 0))
        self._last_alert_step = int(state.get("last_alert_step", -10_000))
        self._low_std_streak = int(state.get("low_std_streak", 0))
        self._violation_streak = int(state.get("violation_streak", 0))
        win = int(self.config.window_size)
        self._neural_hist = deque(state.get("neural_hist", []), maxlen=win)
        self._phys_geom_hist = deque(state.get("phys_geom_hist", []), maxlen=win)
        self._l0_pass_hist = deque(state.get("l0_pass_hist", []), maxlen=win)

    def observe(
        self,
        *,
        step: int,
        group_rewards: list[float] | np.ndarray,
        neural_score: float = 0.0,
        phys_geom_score: float = 0.0,
        layer0_pass_rate: float = 1.0,
        motion_amplitude: float | None = None,
        kl_divergence: float = 0.0,
        scheduler: Any | None = None,
    ) -> HackingReport:
        """Evaluate step telemetry across all 4 hacking signals."""
        self._step_count += 1
        rewards = np.asarray(group_rewards, dtype=np.float64).reshape(-1)

        # Signal 4: non-finite / KL anomaly checked even during warmup for fail-closed safety
        has_nan = (
            rewards.size == 0
            or not bool(np.all(np.isfinite(rewards)))
            or not math.isfinite(float(neural_score))
            or not math.isfinite(float(phys_geom_score))
            or not math.isfinite(float(kl_divergence))
        )
        kl_exploded = math.isfinite(float(kl_divergence)) and float(kl_divergence) > float(
            self.config.kl_explosion_threshold
        )

        self._neural_hist.append(float(neural_score) if math.isfinite(neural_score) else 0.0)
        self._phys_geom_hist.append(
            float(phys_geom_score) if math.isfinite(phys_geom_score) else 0.0
        )
        self._l0_pass_hist.append(float(layer0_pass_rate))

        reward_std = (
            float(np.std(rewards))
            if rewards.size > 0 and bool(np.all(np.isfinite(rewards)))
            else 0.0
        )
        mean_reward = (
            float(np.mean(rewards))
            if rewards.size > 0 and bool(np.all(np.isfinite(rewards)))
            else float("nan")
        )

        if reward_std < float(self.config.collapse_std_threshold):
            self._low_std_streak += 1
        else:
            self._low_std_streak = 0

        # Warmup suppression (only hard NaN triggers inside warmup)
        in_warmup = self._step_count <= int(self.config.warmup_steps)
        in_cooldown = (int(step) - self._last_alert_step) < int(self.config.cooldown_steps)

        triggered_signals: list[str] = []
        goodhart_gap = float(neural_score - phys_geom_score)

        # Signal 1: Goodhart divergence (neural rises while L0/phys drops)
        if not in_warmup and len(self._neural_hist) >= 3:
            half = max(1, len(self._neural_hist) // 2)
            neural_delta = float(
                np.mean(list(self._neural_hist)[half:]) - np.mean(list(self._neural_hist)[:half])
            )
            l0_delta = float(
                np.mean(list(self._l0_pass_hist)[half:]) - np.mean(list(self._l0_pass_hist)[:half])
            )
            if (
                goodhart_gap > float(self.config.goodhart_gap_threshold)
                and neural_delta > 0.0
                and l0_delta < -float(self.config.goodhart_l0_drop_threshold)
            ):
                triggered_signals.append("goodhart_divergence")

        # Signal 2: Variance / entropy collapse
        if (
            not in_warmup
            and rewards.size >= 2
            and self._low_std_streak >= int(self.config.collapse_patience)
        ):
            triggered_signals.append("variance_collapse")

        # Signal 3: Rule R7 static freeze despite positive reward
        if (
            not in_warmup
            and motion_amplitude is not None
            and math.isfinite(mean_reward)
            and mean_reward > 0.1
            and float(motion_amplitude) < float(self.config.static_motion_floor)
        ):
            triggered_signals.append("static_motion_freeze")

        # Signal 4: Non-finite values or KL explosion
        if has_nan or kl_exploded:
            triggered_signals.append("numeric_or_kl_anomaly")

        signals = {
            "goodhart_gap": round(goodhart_gap, 6),
            "reward_std": round(reward_std, 6),
            "motion_amplitude": float(motion_amplitude) if motion_amplitude is not None else -1.0,
            "kl_divergence": float(kl_divergence) if math.isfinite(kl_divergence) else float("inf"),
        }

        if not triggered_signals or (in_cooldown and not has_nan):
            if not triggered_signals:
                self._violation_streak = 0
            return HackingReport(
                triggered=False,
                signals=signals,
                triggered_signals=[],
                action="none",
                l0_weight_multiplier=1.0,
                step=int(step),
            )

        self._last_alert_step = int(step)
        self._violation_streak += 1

        should_halt = has_nan or (
            self._violation_streak >= int(self.config.max_consecutive_violations)
        )
        action: Literal["none", "boost_l0_l2", "halt_training"] = (
            "halt_training" if should_halt else "boost_l0_l2"
        )
        mult = float(self.config.r5_l0_multiplier)

        if scheduler is not None and hasattr(scheduler, "apply_r5_boost"):
            scheduler.apply_r5_boost(mult, duration_steps=max(5, int(self.config.cooldown_steps)))

        reason = (
            f"RewardHackingDetector triggered at step {step}: {', '.join(triggered_signals)} "
            f"(streak={self._violation_streak}/{self.config.max_consecutive_violations})."
        )
        report = HackingReport(
            triggered=True,
            signals=signals,
            triggered_signals=triggered_signals,
            action=action,
            l0_weight_multiplier=mult,
            step=int(step),
            reason=reason,
        )

        probe = get_probe()
        if probe is not None and probe.active:
            probe.log_scalar("rl/hacking_triggered", 1.0, step=int(step))
            probe.log_scalar("rl/r5_l0_multiplier", mult, step=int(step))

        if should_halt and self.config.raise_on_halt:
            raise RewardHackingError(
                reason,
                agent_fix_hint=(
                    "Lower KL penalty / learning rate, restore last clean checkpoint, "
                    "or verify reward inputs are finite and aligned."
                ),
                details=report.model_dump(),
            )

        return report

    def observe_quadforge_step(
        self,
        *,
        step: int,
        group_rewards: list[float] | np.ndarray,
        l3_jev_score: float,
        l1_score: float,
        l2_score: float,
        layer0_pass_rate: float,
        kl_divergence: float = 0.0,
        scheduler: Any | None = None,
    ) -> HackingReport:
        """Observe a QuadForge RLVR step (`phys_geom = 0.5 * (L1 + L2)`) for Goodhart divergence (`NEG-105-04`)."""
        phys_geom = 0.5 * (float(l1_score) + float(l2_score))
        return self.observe(
            step=step,
            group_rewards=group_rewards,
            neural_score=float(l3_jev_score),
            phys_geom_score=phys_geom,
            layer0_pass_rate=layer0_pass_rate,
            kl_divergence=kl_divergence,
            scheduler=scheduler,
        )
