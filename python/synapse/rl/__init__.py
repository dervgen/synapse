"""RL-Augmented LoRA Reward, Safety, Exploration & Closed-Loop Orchestration (SYN-RFC-0070)."""

from __future__ import annotations

from synapse.rl.data_mining import (
    ActiveLearningCandidate,
    ActiveLearningSelector,
    MultiSeedVariationMiner,
)
from synapse.rl.denoising_reduction import (
    DenoisingReductionConfig,
    build_timestep_schedule,
    compute_timestep_importance_weights,
    select_sde_active_steps,
)
from synapse.rl.flow_grpo import (
    FlowGRPOConfig,
    FlowGRPOTrainer,
    GRPOStepResult,
    infer_model_input_dim,
)
from synapse.rl.hacking_detector import (
    HackingDetectorConfig,
    RewardHackingDetector,
)
from synapse.rl.orchestrator import (
    RLRSIClosedLoopOrchestrator,
    RLRSILoopConfig,
    RLRSIRoundSummary,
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
from synapse.rl.sde_explorer import (
    SDEExplorer,
    SDEExplorerConfig,
    SDEStepTransition,
    SDETrajectory,
)
from synapse.rl.wgp_geo_reward import (
    CommercialWgpSeed,
    WgpGeoPhysicalReward,
    WgpGrpoTrainingPair,
    compute_wgp_geo_physical_reward,
    evaluate_wgp_grpo_promotion,
    generate_commercial_parametric_variations,
)

__all__ = [
    "REWARD_WEIGHT_KEYS",
    "ActiveLearningCandidate",
    "ActiveLearningSelector",
    "CommercialWgpSeed",
    "CompositeRewardBreakdown",
    "CompositeRewardConfig",
    "CompositeRewardModel",
    "CurriculumPhase",
    "DenoisingReductionConfig",
    "FlowGRPOConfig",
    "FlowGRPOTrainer",
    "GRPOStepResult",
    "HackingDetectorConfig",
    "HackingReport",
    "LayerVerdict",
    "MultiSeedVariationMiner",
    "PreferencePairRecord",
    "RLRSIClosedLoopOrchestrator",
    "RLRSILoopConfig",
    "RLRSIRoundSummary",
    "RLRolloutSample",
    "RLTrack",
    "RewardHackingDetector",
    "SDEExplorer",
    "SDEExplorerConfig",
    "SDEStepTransition",
    "SDETrajectory",
    "SchedulerConfig",
    "SelfPacedRewardScheduler",
    "WgpGeoPhysicalReward",
    "WgpGrpoTrainingPair",
    "build_timestep_schedule",
    "compute_timestep_importance_weights",
    "compute_wgp_geo_physical_reward",
    "evaluate_wgp_grpo_promotion",
    "generate_commercial_parametric_variations",
    "infer_model_input_dim",
    "select_sde_active_steps",
]
