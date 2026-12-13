"""Shared Pydantic data models for ``synapse.rl`` (SYN-RFC-0070)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from synapse.metrics.profiles import GateProfileName

__all__ = [
    "CompositeRewardBreakdown",
    "CompositeRewardConfig",
    "CurriculumPhase",
    "HackingReport",
    "LayerVerdict",
    "PreferencePairRecord",
    "QuadForgeRewardWeights",
    "RLRolloutSample",
    "RLTrack",
    "SchedulerConfig",
]


class RLTrack(StrEnum):
    """Supported RL training alignment tracks in SYN-RFC-0070."""

    MDPO = "mdpo"
    LOCAL_DPO = "local_dpo"
    DENSE_DPO = "dense_dpo"
    FLOW_GRPO = "flow_grpo"


class CurriculumPhase(StrEnum):
    """Self-paced 4-stage reward curriculum phase."""

    PHASE1_GEOM_PHYS = "phase1_geom_phys"
    PHASE2_BALANCED = "phase2_balanced"
    PHASE3_PERCEPTUAL = "phase3_perceptual"
    PHASE4_POLISH = "phase4_polish"


class LayerVerdict(BaseModel):
    """Per-layer evaluation verdict from CompositeRewardModel."""

    layer_name: str
    passed: bool
    score: float = Field(ge=-1.0, le=1.0)
    veto_reasons: list[str] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)


class QuadForgeRewardWeights(BaseModel):
    """RFC 0105 DESIGN-0105-03 tri-domain reward weights & L0/L3 caps."""

    w_d1_cell: float = Field(default=0.30, ge=0.0, le=1.0)
    w_d2_flow: float = Field(default=0.25, ge=0.0, le=1.0)
    w_d3_rig_deform: float = Field(default=0.25, ge=0.0, le=1.0)
    w_d4_uv_bake: float = Field(default=0.20, ge=0.0, le=1.0)
    max_face_budget_deviation: float = Field(default=0.15, gt=0.0, le=1.0)
    l3_jev_max_weight: float = Field(default=0.20, ge=0.0, le=0.20)
    min_l1_l2_for_jev: float = Field(default=0.55, ge=0.0, le=1.0)


class CompositeRewardConfig(BaseModel):
    """Configuration for 4-layer lexicographic CompositeRewardModel."""

    gate_profile: GateProfileName = "track_a_asset"
    reward_profile: Literal["default", "quadforge_tridomain"] = "default"
    quadforge_weights: QuadForgeRewardWeights = Field(default_factory=QuadForgeRewardWeights)
    mode: Literal["hard_veto", "grpo_shaped"] = "hard_veto"
    geometry_backend: Literal["auto", "native", "python"] = "auto"
    require_watertight: bool = False
    strict_real: bool = False
    max_boundary_edge_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    hard_veto_reward: float = Field(default=-1.0, lt=0.0)
    grpo_base_penalty: float = Field(default=-0.5, lt=0.0)
    grpo_violation_step: float = Field(default=0.1, ge=0.0)
    weights: dict[str, float] = Field(
        default_factory=lambda: {
            "geom": 0.30,
            "texture": 0.25,
            "physics": 0.25,
            "neural": 0.20,
        }
    )


class CompositeRewardBreakdown(BaseModel):
    """Full 4-layer reward breakdown preserving lexicographic invariance."""

    total_reward: float
    layer0_passed: bool
    layer0_penalty: float = 0.0
    layer1_geom: float = 0.0
    layer1_texture: float = 0.0
    layer2_physics: float = 0.0
    layer3_neural: float = 0.0
    l3_jev_skipped: bool = False
    veto_reasons: list[str] = Field(default_factory=list)
    weights_used: dict[str, float] = Field(default_factory=dict)
    mode: Literal["hard_veto", "grpo_shaped"] = "hard_veto"
    layer_verdicts: list[LayerVerdict] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)


class SchedulerConfig(BaseModel):
    """Configuration for 4-dimension SelfPacedRewardScheduler."""

    ema_alpha: float = Field(default=0.2, gt=0.0, le=1.0)
    hysteresis_delta: float = Field(default=0.03, ge=0.0, le=0.25)
    cooldown_steps: int = Field(default=15, ge=0)
    advance_thresholds: tuple[float, float, float] = (0.75, 0.82, 0.88)
    rollback_thresholds: tuple[float, float, float] = (0.55, 0.65, 0.72)


class HackingReport(BaseModel):
    """Output report from 4-signal RewardHackingDetector."""

    triggered: bool = False
    signals: dict[str, float] = Field(default_factory=dict)
    triggered_signals: list[str] = Field(default_factory=list)
    action: Literal["none", "boost_l0_l2", "halt_training"] = "none"
    l0_weight_multiplier: float = 1.0
    step: int = 0
    reason: str = ""


class RLRolloutSample(BaseModel):
    """Serialized rollout candidate + observed reward/metrics for GRPO and mining."""

    sample_id: str
    prompt: str = ""
    seed: int = 42
    reward: float = 0.0
    layer0_passed: bool = True
    metrics: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PreferencePairRecord(BaseModel):
    """Mined chosen/rejected preference pair record with margin metadata."""

    pair_id: str
    chosen_id: str
    rejected_id: str
    prompt: str = ""
    margin: float
    chosen_reward: float
    rejected_reward: float
    is_golden_anchor: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
