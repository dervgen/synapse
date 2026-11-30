"""RL + RSI Closed-Loop Self-Evolution Orchestrator (SYN-RFC-0070 M69).

Unifies multi-seed preference pair mining, self-paced curriculum scheduling,
4-signal reward hacking detection, online Flow-GRPO / offline DPO training tracks,
and 50-scenario monotonic benchmark promotion with automatic quarantine rollback.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from synapse.errors import ContractValidationError, RewardHackingError
from synapse.observability import get_probe
from synapse.rl.data_mining import MultiSeedVariationMiner
from synapse.rl.flow_grpo import FlowGRPOTrainer
from synapse.rl.hacking_detector import HackingDetectorConfig, RewardHackingDetector
from synapse.rl.reward_scheduler import SelfPacedRewardScheduler
from synapse.rl.schemas import (
    HackingReport,
    PreferencePairRecord,
    RLRolloutSample,
    SchedulerConfig,
)
from synapse.rsi.pair_builder import PreferencePair
from synapse.rsi.promotion_gate import (
    BenchReport,
    PromotionResult,
    evaluate_monotonic_promotion,
    write_quarantine_manifest,
)

__all__ = [
    "RLRSIClosedLoopOrchestrator",
    "RLRSILoopConfig",
    "RLRSIRoundSummary",
]


class RLRSILoopConfig(BaseModel):
    """Configuration for the 4-stage RL+RSI self-evolution closed loop."""

    category: Literal["style", "identity", "control", "whitebox", "motion"] = "motion"
    min_scenarios: int = Field(default=50, ge=1)
    epsilon_min: float = Field(default=0.005, ge=0.0)
    noise_tolerance: float = Field(default=0.0, ge=0.0)
    min_margin: float = Field(default=0.05, ge=0.0)
    min_golden_ratio: float = Field(default=0.20, ge=0.0, le=1.0)
    r5_boost_on_reject: float = Field(default=1.5, gt=1.0)
    r5_boost_steps: int = Field(default=5, ge=1)
    quarantine_dir: Path | None = None
    scheduler_config: SchedulerConfig = Field(default_factory=SchedulerConfig)
    hacking_config: HackingDetectorConfig = Field(default_factory=HackingDetectorConfig)


class RLRSIRoundSummary(BaseModel):
    """Structured outcome for a single closed-loop RL+RSI optimization round."""

    round_idx: int
    mode: Literal["grpo", "dpo", "mdpo", "local_dpo", "dense_dpo"]
    candidate_weights_id: str
    active_weights_id: str
    curriculum_phase: str
    scheduler_weights: dict[str, float]
    hacking_report: HackingReport
    mined_pair_count: int = Field(default=0, ge=0)
    mined_pairs: list[PreferencePairRecord] = Field(default_factory=list)
    grpo_summary: dict[str, Any] | None = None
    promotion_result: PromotionResult
    promoted: bool
    rolled_back: bool
    quarantine_manifest_path: str | None = None


class RLRSIClosedLoopOrchestrator:
    """Orchestrates closed-loop RL + RSI LoRA evolution across all 5 tracks."""

    def __init__(
        self,
        config: RLRSILoopConfig | None = None,
        *,
        baseline_report: BenchReport | None = None,
        active_weights_id: str = "baseline_v0",
        scheduler: SelfPacedRewardScheduler | None = None,
        hacking_detector: RewardHackingDetector | None = None,
        miner: MultiSeedVariationMiner | None = None,
        grpo_trainer: FlowGRPOTrainer | None = None,
    ) -> None:
        self.config = config or RLRSILoopConfig()
        self.baseline_report = baseline_report
        self.active_weights_id = active_weights_id
        self.scheduler = scheduler or SelfPacedRewardScheduler(self.config.scheduler_config)
        self.hacking_detector = hacking_detector or RewardHackingDetector(
            self.config.hacking_config
        )
        self.miner = miner or MultiSeedVariationMiner(
            min_margin=self.config.min_margin,
            min_golden_ratio=self.config.min_golden_ratio,
        )
        self.grpo_trainer = grpo_trainer
        self.rounds_history: list[RLRSIRoundSummary] = []
        self.quarantined_scenarios: set[str] = set()

    def run_round(
        self,
        *,
        round_idx: int,
        mode: Literal["grpo", "dpo", "mdpo", "local_dpo", "dense_dpo"],
        candidate_weights_id: str,
        candidate_report: BenchReport | None = None,
        candidate_evaluator: Callable[[str, int], BenchReport] | None = None,
        rollout_groups: Sequence[Sequence[RLRolloutSample]] | None = None,
        golden_pairs: Sequence[PreferencePair] | None = None,
        module: Any | None = None,
        prompts: Sequence[str] | None = None,
        rollout_fn: Callable[[Any, str, int], Any] | None = None,
        eval_fn: Callable[[Any, str], tuple[float, Any]] | None = None,
        optimizer: Any | None = None,
        group_rewards: Sequence[float] | None = None,
        neural_score: float = 0.0,
        phys_geom_score: float = 0.0,
        layer0_pass_rate: float = 1.0,
        motion_amplitude: float | None = None,
        kl_divergence: float = 0.0,
    ) -> RLRSIRoundSummary:
        """Execute one full closed-loop RL + RSI round with monotonic promotion & rollback."""
        if self.baseline_report is None:
            raise ContractValidationError(
                "RLRSIClosedLoopOrchestrator requires baseline_report before running rounds.",
                agent_fix_hint="Initialize orchestrator with a valid baseline BenchReport.",
            )

        # 1. Monitor reward-hacking signals and advance curriculum scheduler
        telemetry_rewards: list[float]
        if group_rewards is not None:
            telemetry_rewards = [float(r) for r in group_rewards]
        elif rollout_groups:
            telemetry_rewards = [float(s.reward) for g in rollout_groups for s in g]
        else:
            telemetry_rewards = [float(neural_score), float(phys_geom_score)]

        try:
            hacking_report = self.hacking_detector.observe(
                step=round_idx,
                group_rewards=telemetry_rewards,
                neural_score=neural_score,
                phys_geom_score=phys_geom_score,
                layer0_pass_rate=layer0_pass_rate,
                motion_amplitude=motion_amplitude,
                kl_divergence=kl_divergence,
                scheduler=self.scheduler,
            )
        except RewardHackingError:
            raise

        weights = self.scheduler.update(layer0_pass_rate=layer0_pass_rate, step=round_idx)

        # 2. Mine multi-seed preference pairs & optionally execute online Flow-GRPO step
        mined_records: list[PreferencePairRecord] = []
        if rollout_groups:
            mined_records, _ = self.miner.mine_pairs(
                rollout_groups,
                category=self.config.category,
                golden_pairs=golden_pairs,
            )

        grpo_summary: dict[str, Any] | None = None
        if mode == "grpo" and module is not None and prompts is not None:
            if self.grpo_trainer is None:
                raise ContractValidationError(
                    "mode='grpo' with module/prompts requires an active grpo_trainer.",
                    agent_fix_hint="Provide grpo_trainer=... to RLRSIClosedLoopOrchestrator.",
                )
            if rollout_fn is None or eval_fn is None:
                raise ContractValidationError(
                    "mode='grpo' online step requires both rollout_fn and eval_fn.",
                    agent_fix_hint="Pass rollout_fn and eval_fn callables to run_round().",
                )
            step_res = self.grpo_trainer.step(
                module,
                prompts,
                rollout_fn=rollout_fn,
                eval_fn=eval_fn,
                optimizer=optimizer,
                step=round_idx,
                scheduler=self.scheduler,
            )
            grpo_summary = {
                "step": step_res.step,
                "loss": step_res.loss,
                "mean_reward": step_res.mean_reward,
                "mean_kl": step_res.mean_kl,
                "skipped_zero_variance": step_res.skipped_zero_variance,
                "updated": step_res.updated,
            }

        # 3. Evaluate candidate across 50-scenario benchmark suite
        resolved_candidate = candidate_report
        if resolved_candidate is None and candidate_evaluator is not None:
            resolved_candidate = candidate_evaluator(candidate_weights_id, round_idx)
        if resolved_candidate is None:
            raise ContractValidationError(
                "run_round requires either candidate_report or candidate_evaluator.",
                agent_fix_hint="Supply a 50-scenario BenchReport or evaluator callback.",
            )

        # 4. Monotonic 4-condition gate + fail-closed rollback + quarantine manifest
        promo = evaluate_monotonic_promotion(
            baseline=self.baseline_report,
            candidate=resolved_candidate,
            epsilon_min=self.config.epsilon_min,
            noise_tolerance=self.config.noise_tolerance,
            min_scenarios=self.config.min_scenarios,
            raise_on_reject=False,
        )

        quarantine_path_str: str | None = None
        if promo.promoted:
            self.baseline_report = resolved_candidate
            self.active_weights_id = candidate_weights_id
            rolled_back = False
        else:
            rolled_back = True
            for q in promo.quarantine:
                self.quarantined_scenarios.add(q.scenario_id)
            if self.config.quarantine_dir is not None:
                q_file = Path(self.config.quarantine_dir) / f"quarantine_round_{round_idx:04d}.json"
                written = write_quarantine_manifest(promo, q_file)
                quarantine_path_str = str(written)
            self.scheduler.apply_r5_boost(
                multiplier=self.config.r5_boost_on_reject,
                duration_steps=self.config.r5_boost_steps,
            )

        summary = RLRSIRoundSummary(
            round_idx=round_idx,
            mode=mode,
            candidate_weights_id=candidate_weights_id,
            active_weights_id=self.active_weights_id,
            curriculum_phase=self.scheduler.current_phase.value,
            scheduler_weights=weights,
            hacking_report=hacking_report,
            mined_pair_count=len(mined_records),
            mined_pairs=mined_records,
            grpo_summary=grpo_summary,
            promotion_result=promo,
            promoted=promo.promoted,
            rolled_back=rolled_back,
            quarantine_manifest_path=quarantine_path_str,
        )
        self.rounds_history.append(summary)

        probe = get_probe()
        if probe is not None and probe.active:
            probe.log_scalar("rl/rsi/round", float(round_idx))
            probe.log_scalar("rl/rsi/promoted", float(promo.promoted))
            probe.log_scalar("rl/rsi/rolled_back", float(rolled_back))
            probe.log_scalar("rl/rsi/quarantine_count", float(len(promo.quarantine)))
            probe.log_scalar("rl/rsi/overall_candidate", float(resolved_candidate.overall_score))

        return summary
