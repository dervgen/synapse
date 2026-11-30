"""Unit tests for PR-RL07: SelfPacedRewardScheduler and 4-signal RewardHackingDetector."""

from __future__ import annotations

import math

import pytest
from synapse.errors import ExitCode, RewardHackingError
from synapse.rl.hacking_detector import HackingDetectorConfig, RewardHackingDetector
from synapse.rl.reward_scheduler import REWARD_WEIGHT_KEYS, SelfPacedRewardScheduler
from synapse.rl.schemas import CurriculumPhase, SchedulerConfig


def test_scheduler_weights_hysteresis_cooldown_and_state_roundtrip() -> None:
    sched = SelfPacedRewardScheduler(
        SchedulerConfig(
            ema_alpha=0.5,
            hysteresis_delta=0.05,
            cooldown_steps=4,
            advance_thresholds=(0.75, 0.80, 0.85),
            rollback_thresholds=(0.55, 0.65, 0.72),
        )
    )
    w0 = sched.get_weights()
    assert set(w0) == set(REWARD_WEIGHT_KEYS)
    assert sum(w0.values()) == pytest.approx(1.0, abs=1e-5)
    assert sched.current_phase == CurriculumPhase.PHASE1_GEOM_PHYS
    assert w0["geom"] > w0["neural"]

    # High pass rate within cooldown (< 4 steps) must NOT advance prematurely
    for s in range(3):
        sched.update(0.95, step=s)
    assert sched.current_phase == CurriculumPhase.PHASE1_GEOM_PHYS

    # After cooldown steps with pass_rate >= 0.75 + 0.05 -> advances to PHASE2
    sched.update(0.95, step=3)
    assert sched.current_phase.value == CurriculumPhase.PHASE2_BALANCED.value

    # Boundary fluctuation inside hysteresis band (above 0.55 - 0.05 = 0.50) does not thrash
    for s in range(4, 9):
        sched.update(0.56, step=s)
    assert sched.current_phase.value == CurriculumPhase.PHASE2_BALANCED.value

    # Severe sustained drop (< 0.50 after cooldown) rolls back to PHASE1
    for s in range(9, 15):
        sched.update(0.20, step=s)
    assert sched.current_phase.value == CurriculumPhase.PHASE1_GEOM_PHYS.value

    # Checkpoint state_dict / load_state_dict parity
    ckpt = sched.state_dict()
    sched2 = SelfPacedRewardScheduler(sched.config)
    sched2.load_state_dict(ckpt)
    assert sched2.current_phase == sched.current_phase
    assert sched2.get_weights() == sched.get_weights()
    assert sched2.smoothed_pass_rate == pytest.approx(sched.smoothed_pass_rate)


def test_hacking_detector_signals_warmup_cooldown_r5_boost_and_halt() -> None:
    sched = SelfPacedRewardScheduler()
    base_phys_geom = sched.get_weights()["geom"] + sched.get_weights()["physics"]

    det = RewardHackingDetector(
        HackingDetectorConfig(
            warmup_steps=4,
            cooldown_steps=3,
            goodhart_gap_threshold=0.25,
            goodhart_l0_drop_threshold=0.05,
            collapse_patience=2,
            static_motion_floor=0.01,
            kl_explosion_threshold=0.5,
            r5_l0_multiplier=2.5,
            max_consecutive_violations=2,
            raise_on_halt=True,
        )
    )

    # During warmup (< 4), goodhart/static signals are suppressed
    for step in range(4):
        rep = det.observe(
            step=step,
            group_rewards=[0.5, 0.5],
            neural_score=0.95,
            phys_geom_score=0.10,
            layer0_pass_rate=0.9 - 0.1 * step,
            motion_amplitude=0.0,
            scheduler=sched,
        )
        assert not rep.triggered

    # Signal 1 + Signal 3 after warmup triggers R5 boost (streak 1 < max 2)
    rep_boost = det.observe(
        step=5,
        group_rewards=[0.4, 0.4],
        neural_score=0.98,
        phys_geom_score=0.20,
        layer0_pass_rate=0.40,
        motion_amplitude=0.001,
        scheduler=sched,
    )
    assert rep_boost.triggered
    assert rep_boost.action == "boost_l0_l2"
    assert "goodhart_divergence" in rep_boost.triggered_signals
    assert "variance_collapse" in rep_boost.triggered_signals
    assert "static_motion_freeze" in rep_boost.triggered_signals

    boosted = sched.get_weights()
    assert (boosted["geom"] + boosted["physics"]) > base_phys_geom

    # Within cooldown (step=6 < 5+3), non-NaN signals do not re-trigger alert
    rep_cd = det.observe(
        step=6,
        group_rewards=[0.4, 0.4],
        neural_score=0.98,
        phys_geom_score=0.20,
        layer0_pass_rate=0.35,
        motion_amplitude=0.001,
        scheduler=sched,
    )
    assert not rep_cd.triggered

    # After cooldown (step=10), streak hits max_consecutive_violations -> RewardHackingError(60)
    with pytest.raises(RewardHackingError) as exc_info:
        det.observe(
            step=10,
            group_rewards=[0.5, 0.6],
            neural_score=0.95,
            phys_geom_score=0.50,
            layer0_pass_rate=0.40,
            kl_divergence=1.2,
            scheduler=sched,
        )
    assert exc_info.value.exit_code == ExitCode.REWARD_HACKING

    # Signal 4 immediate NaN failure even on fresh detector
    det_nan = RewardHackingDetector(HackingDetectorConfig(warmup_steps=10))
    with pytest.raises(RewardHackingError) as exc_nan:
        det_nan.observe(step=0, group_rewards=[math.nan, 0.5])
    assert exc_nan.value.exit_code == ExitCode.REWARD_HACKING
