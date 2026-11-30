"""Self-paced 4-dimension reward weight scheduler with hysteresis and cooldown (SYN-RFC-0070)."""

from __future__ import annotations

from typing import Any

from synapse.observability import get_probe
from synapse.rl.schemas import CurriculumPhase, SchedulerConfig

__all__ = [
    "REWARD_WEIGHT_KEYS",
    "SelfPacedRewardScheduler",
]

REWARD_WEIGHT_KEYS: tuple[str, ...] = ("geom", "texture", "physics", "neural")

_STAGE_ORDER: tuple[CurriculumPhase, ...] = (
    CurriculumPhase.PHASE1_GEOM_PHYS,
    CurriculumPhase.PHASE2_BALANCED,
    CurriculumPhase.PHASE3_PERCEPTUAL,
    CurriculumPhase.PHASE4_POLISH,
)

_STAGE_WEIGHTS: dict[CurriculumPhase, dict[str, float]] = {
    CurriculumPhase.PHASE1_GEOM_PHYS: {
        "geom": 0.45,
        "texture": 0.10,
        "physics": 0.35,
        "neural": 0.10,
    },
    CurriculumPhase.PHASE2_BALANCED: {
        "geom": 0.30,
        "texture": 0.25,
        "physics": 0.25,
        "neural": 0.20,
    },
    CurriculumPhase.PHASE3_PERCEPTUAL: {
        "geom": 0.20,
        "texture": 0.30,
        "physics": 0.20,
        "neural": 0.30,
    },
    CurriculumPhase.PHASE4_POLISH: {
        "geom": 0.25,
        "texture": 0.25,
        "physics": 0.20,
        "neural": 0.30,
    },
}


class SelfPacedRewardScheduler:
    """Curriculum scheduler dynamically shifting weights over ``{geom, texture, physics, neural}``.

    Prevents oscillatory curriculum thrashing via EMA-smoothed L0 pass rate,
    asymmetric hysteresis band ``hysteresis_delta``, and mandatory
    ``cooldown_steps`` dwell intervals after any stage transition.  Also
    supports temporary Rule R5 L0+L2 weight boosting from :class:`RewardHackingDetector`.
    """

    def __init__(self, config: SchedulerConfig | None = None) -> None:
        self.config = config or SchedulerConfig()
        self._stage_idx: int = 0
        self._step_count: int = 0
        self._steps_in_stage: int = 0
        self._smoothed_pass_rate: float = 0.0
        self._has_obs: bool = False
        self._l0_boost_multiplier: float = 1.0
        self._boost_steps_remaining: int = 0

    @property
    def current_phase(self) -> CurriculumPhase:
        return _STAGE_ORDER[self._stage_idx]

    @property
    def smoothed_pass_rate(self) -> float:
        return self._smoothed_pass_rate

    @property
    def step_count(self) -> int:
        return self._step_count

    def apply_r5_boost(self, multiplier: float = 2.0, duration_steps: int = 10) -> None:
        """Temporarily amplify physical/geometric (``geom`` + ``physics``) weight (Rule R5)."""
        self._l0_boost_multiplier = max(1.0, float(multiplier))
        self._boost_steps_remaining = max(1, int(duration_steps))

    def get_weights(self) -> dict[str, float]:
        """Return normalized weight dictionary over ``{geom, texture, physics, neural}``."""
        base = dict(_STAGE_WEIGHTS[self.current_phase])
        if self._l0_boost_multiplier > 1.0 and self._boost_steps_remaining > 0:
            base["geom"] *= self._l0_boost_multiplier
            base["physics"] *= self._l0_boost_multiplier
        total = sum(base.values())
        if total <= 0.0:
            return {k: 0.25 for k in REWARD_WEIGHT_KEYS}
        return {k: round(base[k] / total, 8) for k in REWARD_WEIGHT_KEYS}

    def update(self, layer0_pass_rate: float, step: int | None = None) -> dict[str, float]:
        """Ingest observed L0 pass rate, update curriculum phase if cooldown satisfied."""
        clamped = max(0.0, min(1.0, float(layer0_pass_rate)))
        if not self._has_obs:
            self._smoothed_pass_rate = clamped
            self._has_obs = True
        else:
            alpha = float(self.config.ema_alpha)
            self._smoothed_pass_rate = alpha * clamped + (1.0 - alpha) * self._smoothed_pass_rate

        self._step_count += 1
        self._steps_in_stage += 1
        if self._boost_steps_remaining > 0:
            self._boost_steps_remaining -= 1
            if self._boost_steps_remaining == 0:
                self._l0_boost_multiplier = 1.0

        delta = float(self.config.hysteresis_delta)
        cooldown = int(self.config.cooldown_steps)

        if self._steps_in_stage >= cooldown:
            if (
                self._stage_idx < len(_STAGE_ORDER) - 1
                and self._smoothed_pass_rate
                >= float(self.config.advance_thresholds[self._stage_idx]) + delta
            ):
                self._stage_idx += 1
                self._steps_in_stage = 0
            elif (
                self._stage_idx > 0
                and self._smoothed_pass_rate
                < float(self.config.rollback_thresholds[self._stage_idx - 1]) - delta
            ):
                self._stage_idx -= 1
                self._steps_in_stage = 0

        weights = self.get_weights()
        probe = get_probe()
        if probe is not None and probe.active:
            log_step = step if step is not None else self._step_count
            probe.log_scalar("rl/curriculum_stage_idx", float(self._stage_idx), step=log_step)
            probe.log_scalar(
                "rl/scheduler_smoothed_pass_rate", self._smoothed_pass_rate, step=log_step
            )
        return weights

    def state_dict(self) -> dict[str, Any]:
        """Serialize scheduler state for deterministic resume."""
        return {
            "stage_idx": self._stage_idx,
            "step_count": self._step_count,
            "steps_in_stage": self._steps_in_stage,
            "smoothed_pass_rate": self._smoothed_pass_rate,
            "has_obs": self._has_obs,
            "l0_boost_multiplier": self._l0_boost_multiplier,
            "boost_steps_remaining": self._boost_steps_remaining,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore scheduler state from checkpoint dictionary."""
        self._stage_idx = max(0, min(len(_STAGE_ORDER) - 1, int(state["stage_idx"])))
        self._step_count = int(state["step_count"])
        self._steps_in_stage = int(state["steps_in_stage"])
        self._smoothed_pass_rate = float(state["smoothed_pass_rate"])
        self._has_obs = bool(state["has_obs"])
        self._l0_boost_multiplier = float(state.get("l0_boost_multiplier", 1.0))
        self._boost_steps_remaining = int(state.get("boost_steps_remaining", 0))
