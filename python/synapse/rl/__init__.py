"""RL-Augmented LoRA Reward, Safety, Exploration & Closed-Loop Orchestration (SYN-RFC-0070)."""

from __future__ import annotations

from synapse.rl.hacking_detector import (
    HackingDetectorConfig,
    RewardHackingDetector,
)
from synapse.rl.reward_model import CompositeRewardModel
from synapse.rl.reward_scheduler import (
    REWARD_WEIGHT_KEYS,
    SelfPacedRewardScheduler,
)
from synapse.rl.schemas import (
    CompositeRewardBreakdown,
    CompositeRewardConfig,
    CurriculumPhase,
    HackingReport,
    LayerVerdict,
    PreferencePairRecord,
    RLRolloutSample,
    RLTrack,
    SchedulerConfig,
)

__all__ = [
    "REWARD_WEIGHT_KEYS",
    "CompositeRewardBreakdown",
    "CompositeRewardConfig",
    "CompositeRewardModel",
    "CurriculumPhase",
    "HackingDetectorConfig",
    "HackingReport",
    "LayerVerdict",
    "PreferencePairRecord",
    "RLRolloutSample",
    "RLTrack",
    "RewardHackingDetector",
    "SchedulerConfig",
    "SelfPacedRewardScheduler",
]
