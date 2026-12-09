"""RL + RSI Closed-Loop Self-Evolution Orchestrator (SYN-RFC-0070 M69).

Unifies multi-seed preference pair mining, 4-factor active learning uncertainty
selection, self-paced curriculum scheduling, optional multi-critic Jev ensemble
evaluation, 4-signal reward hacking detection, online Flow-GRPO / offline DPO
training tracks, and 50-scenario monotonic benchmark promotion with automatic
quarantine rollback.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from synapse.errors import ContractValidationError, RewardHackingError
from synapse.inspect.jev_critic import EnsembleJevCritic
from synapse.observability import get_probe
from synapse.rl.data_mining import ActiveLearningSelector, MultiSeedVariationMiner
from synapse.rl.flow_grpo import FlowGRPOTrainer
from synapse.rl.hacking_detector import HackingDetectorConfig, RewardHackingDetector
from synapse.rl.reward_scheduler import SelfPacedRewardScheduler
from synapse.rl.schemas import (
    HackingReport,
    PreferencePairRecord,
    RLRolloutSample,
    SchedulerConfig,
)
from synapse.rl.sde_explorer import SDETrajectory
from synapse.rsi.pair_builder import PreferencePair
from synapse.rsi.promotion_gate import (
    BenchReport,
    PromotionResult,
    evaluate_monotonic_promotion,
    write_quarantine_manifest,
)
from synapse.training._license_guard import assert_commercial_training_license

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
    active_learning_topk: int = Field(default=5, ge=0)
    quarantine_dir: Path | None = None
    pairs_output_dir: Path | None = None
    checkpoints_dir: Path | None = None
    dpo_steps_per_round: int = Field(default=1, ge=1)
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
    mined_pairs_jsonl_path: str | None = None
    active_learning_candidates: list[dict[str, Any]] = Field(default_factory=list)
    ensemble_jev_result: dict[str, Any] | None = None
    grpo_summary: dict[str, Any] | None = None
    dpo_summary: dict[str, Any] | None = None
    active_checkpoint_path: str | None = None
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
        dpo_trainer: Any | None = None,
        active_checkpoint_path: Path | None = None,
        active_selector: ActiveLearningSelector | None = None,
        ensemble_critic: EnsembleJevCritic | None = None,
    ) -> None:
        self.config = config or RLRSILoopConfig()
        self.baseline_report = baseline_report
        self.active_weights_id = active_weights_id
        self.active_checkpoint_path: Path | None = (
            Path(active_checkpoint_path) if active_checkpoint_path is not None else None
        )
        self.scheduler = scheduler or SelfPacedRewardScheduler(self.config.scheduler_config)
        self.hacking_detector = hacking_detector or RewardHackingDetector(
            self.config.hacking_config
        )
        self.miner = miner or MultiSeedVariationMiner(
            min_margin=self.config.min_margin,
            min_golden_ratio=self.config.min_golden_ratio,
        )
        self.grpo_trainer = grpo_trainer
        self.dpo_trainer = dpo_trainer
        self.active_selector = active_selector or ActiveLearningSelector()
        self.ensemble_critic = ensemble_critic
        self.rounds_history: list[RLRSIRoundSummary] = []
        self.quarantined_scenarios: set[str] = set()

    @staticmethod
    def _save_module_checkpoint(module: Any, ckpt_path: Path) -> Path:
        """Persist trainable LoRA parameters (or state_dict) to *ckpt_path* for rollback."""
        import torch

        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        lora_state = {
            k: v.detach().cpu().clone()
            for k, v in module.state_dict().items()
            if "lora_A" in k or "lora_B" in k
        }
        payload = (
            lora_state
            if lora_state
            else {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
        )
        torch.save(payload, ckpt_path)
        return ckpt_path

    @staticmethod
    def _restore_module_checkpoint(module: Any, ckpt_path: Path) -> bool:
        """Restore persisted checkpoint weights back into *module* on failed promotion."""
        if not ckpt_path.is_file():
            return False
        import torch

        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict):
            module.load_state_dict(state, strict=False)
            return True
        return False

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
        base_noise: Any | None = None,
        condition_batch: dict[str, Any] | None = None,
        dpo_batches: Sequence[dict[str, Any]] | None = None,
        dpo_shard_paths: Sequence[Path] | None = None,
        candidate_checkpoint_path: Path | None = None,
        candidate_builder: Callable[[SDETrajectory, int], dict[str, Any]] | None = None,
        reference: dict[str, Any] | None = None,
        group_rewards: Sequence[float] | None = None,
        neural_score: float = 0.0,
        phys_geom_score: float = 0.0,
        layer0_pass_rate: float | None = None,
        motion_amplitude: float | None = None,
        kl_divergence: float | None = None,
        eval_asset_id: str | None = None,
        eval_image_uris: Sequence[str] | None = None,
        eval_prompt: str = "",
        rollout_visit_counts: dict[str, int] | None = None,
    ) -> RLRSIRoundSummary:
        """Execute one full closed-loop RL + RSI round with monotonic promotion & rollback."""
        if self.baseline_report is None:
            raise ContractValidationError(
                "RLRSIClosedLoopOrchestrator requires baseline_report before running rounds.",
                agent_fix_hint="Initialize orchestrator with a valid baseline BenchReport.",
            )

        for label, blob in (("condition_batch", condition_batch), ("reference", reference)):
            if blob is not None:
                assert_commercial_training_license(
                    license_spdx=str(blob.get("license_id") or blob.get("license_spdx") or "")
                    or None,
                    source_model_id=str(blob.get("provenance") or blob.get("source_model_id") or "")
                    or None,
                    commercial_only=True,
                    require_license_metadata=False,
                    target_model_family=str(blob.get("target_model_family") or "") or None,
                    context=f"RLRSIClosedLoopOrchestrator.run_round({label})",
                )
        if rollout_groups is not None:
            for group in rollout_groups:
                for sample in group:
                    meta = sample.metadata or {}
                    assert_commercial_training_license(
                        license_spdx=str(meta.get("license_id") or meta.get("license_spdx") or "")
                        or None,
                        source_model_id=str(
                            meta.get("provenance") or meta.get("source_model_id") or ""
                        )
                        or None,
                        commercial_only=True,
                        require_license_metadata=False,
                        target_model_family=str(meta.get("target_model_family") or "") or None,
                        context=f"RLRSIClosedLoopOrchestrator.run_round({sample.sample_id})",
                    )

        # Snapshot pre-round active checkpoint for deterministic rollback if module is mutated
        baseline_ckpt_for_rollback = self.active_checkpoint_path
        if (
            module is not None
            and baseline_ckpt_for_rollback is None
            and self.config.checkpoints_dir is not None
        ):
            baseline_ckpt_for_rollback = self._save_module_checkpoint(
                module, Path(self.config.checkpoints_dir) / f"baseline_before_r{round_idx:04d}.pt"
            )
            self.active_checkpoint_path = baseline_ckpt_for_rollback

        # 1. Execute online Flow-GRPO OR real DPO/M-DPO/LocalDPO/DenseDPO training steps
        grpo_summary: dict[str, Any] | None = None
        dpo_summary: dict[str, Any] | None = None
        step_res = None
        if mode == "grpo" and module is not None and base_noise is not None:
            if self.grpo_trainer is None:
                raise ContractValidationError(
                    "mode='grpo' with module/base_noise requires an active grpo_trainer.",
                    agent_fix_hint="Provide grpo_trainer=... to RLRSIClosedLoopOrchestrator.",
                )
            step_res = self.grpo_trainer.train_step(
                module,
                base_noise,
                condition_batch=condition_batch,
                candidate_builder=candidate_builder,
                reference=reference,
                step=round_idx,
                update_scheduler=(self.grpo_trainer.scheduler is not self.scheduler),
                observe_hacking=(self.grpo_trainer.hacking_detector is not self.hacking_detector),
            )

            grpo_summary = {
                "step": step_res.step,
                "loss": step_res.loss,
                "mean_reward": step_res.mean_reward,
                "reward_std": step_res.reward_std,
                "layer0_pass_rate": step_res.layer0_pass_rate,
                "mean_kl": step_res.mean_kl,
                "clip_fraction": step_res.clip_fraction,
                "skipped": step_res.skipped,
                "skip_reason": step_res.skip_reason,
            }
        elif mode in ("dpo", "mdpo", "local_dpo", "dense_dpo") and module is not None:
            has_dpo_inputs = (
                bool(dpo_batches)
                or bool(dpo_shard_paths)
                or (
                    condition_batch is not None
                    and "chosen" in condition_batch
                    and "rejected" in condition_batch
                )
            )
            if has_dpo_inputs:
                from synapse.training.backbone import run_lora_shard_training
                from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer

                trainer = self.dpo_trainer
                if trainer is None:
                    trainer = StatelessLoRATrainer(
                        LoRATrainConfig(
                            category=self.config.category,
                            loss_mode=mode,
                            max_steps=max(1, int(self.config.dpo_steps_per_round)),
                        )
                    )
                    self.dpo_trainer = trainer

                losses_run: list[float] = []
                if dpo_shard_paths:
                    steps_done, last_loss = run_lora_shard_training(
                        trainer,
                        module,
                        [Path(p) for p in dpo_shard_paths],
                        max_steps=max(1, int(self.config.dpo_steps_per_round)),
                    )
                    losses_run.append(float(last_loss))
                    dpo_summary = {
                        "mode": mode,
                        "steps": steps_done,
                        "final_loss": float(last_loss),
                        "source": "shards",
                    }
                else:
                    batches_to_run: list[dict[str, Any]] = (
                        list(dpo_batches) if dpo_batches else [dict(condition_batch or {})]
                    )
                    for b_idx, b_item in enumerate(batches_to_run):
                        res_step = trainer.train_step(module, b_item, round_idx * 100 + b_idx)
                        losses_run.append(float(res_step["loss"]))
                    dpo_summary = {
                        "mode": mode,
                        "steps": len(losses_run),
                        "final_loss": float(losses_run[-1]),
                        "source": "batches",
                    }

        # 2. Optional EnsembleJevCritic evaluation (supplies neural score & critic disagreement)
        ensemble_jev_result: dict[str, Any] | None = None
        resolved_neural_score = float(neural_score)
        disagreement_std = 0.0
        if (
            self.ensemble_critic is not None
            and eval_asset_id
            and eval_image_uris is not None
            and len(eval_image_uris) > 0
        ):
            ensemble_jev_result = self.ensemble_critic.compute_reward_score(
                eval_asset_id,
                list(eval_image_uris),
                prompt=eval_prompt,
            )
            disagreement_std = float(ensemble_jev_result.get("disagreement_std", 0.0))
            if neural_score == 0.0:
                resolved_neural_score = float(ensemble_jev_result.get("overall_score", 0.0))

        # 3. Monitor reward-hacking signals and advance curriculum scheduler once per round
        resolved_l0_rate = (
            float(layer0_pass_rate)
            if layer0_pass_rate is not None
            else (float(step_res.layer0_pass_rate) if step_res is not None else 1.0)
        )
        resolved_kl = (
            float(kl_divergence)
            if kl_divergence is not None
            else (float(step_res.mean_kl) if step_res is not None else 0.0)
        )
        telemetry_rewards: list[float]
        if group_rewards is not None:
            telemetry_rewards = [float(r) for r in group_rewards]
        elif step_res is not None and step_res.rewards:
            telemetry_rewards = [float(r) for r in step_res.rewards]
        elif rollout_groups:
            telemetry_rewards = [float(s.reward) for g in rollout_groups for s in g]
        else:
            telemetry_rewards = [resolved_neural_score, float(phys_geom_score)]

        try:
            hacking_report = self.hacking_detector.observe(
                step=round_idx,
                group_rewards=telemetry_rewards,
                neural_score=resolved_neural_score,
                phys_geom_score=phys_geom_score,
                layer0_pass_rate=resolved_l0_rate,
                motion_amplitude=motion_amplitude,
                kl_divergence=resolved_kl,
                scheduler=self.scheduler,
            )
        except RewardHackingError:
            raise

        weights = self.scheduler.update(layer0_pass_rate=resolved_l0_rate, step=round_idx)

        # 4. Mine multi-seed preference pairs and persist unified PreferencePair JSONL
        mined_records: list[PreferencePairRecord] = []
        mined_rsi_pairs: list[PreferencePair] = []
        mined_pairs_jsonl_path: str | None = None
        if rollout_groups:
            mined_records, mined_rsi_pairs = self.miner.mine_pairs(
                rollout_groups,
                category=self.config.category,
                golden_pairs=golden_pairs,
            )
            if mined_rsi_pairs and self.config.pairs_output_dir is not None:
                import json as _json

                out_dir = Path(self.config.pairs_output_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                p_file = out_dir / f"preference_pairs_round_{round_idx:04d}.jsonl"
                lines = [_json.dumps(p.model_dump(), default=str) for p in mined_rsi_pairs]
                p_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
                mined_pairs_jsonl_path = str(p_file)

        active_learning_candidates: list[dict[str, Any]] = []
        if rollout_groups and self.config.active_learning_topk > 0:
            al_items: list[dict[str, Any]] = []
            visits = rollout_visit_counts or {}
            for grp in rollout_groups:
                for sample in grp:
                    meta = dict(sample.metadata or {})
                    sample_dis = float(meta.get("disagreement_std", disagreement_std))
                    boundary = float(meta.get("zmp_margin_m", meta.get("boundary_margin", 0.2)))
                    al_items.append(
                        {
                            "sample_id": sample.sample_id,
                            "disagreement_std": sample_dis,
                            "reward": float(sample.reward),
                            "boundary_margin": boundary,
                            "visit_count": int(visits.get(sample.sample_id, 0)),
                            "metadata": meta,
                        }
                    )
            if al_items:
                selected = self.active_selector.select_topk(
                    al_items, k=self.config.active_learning_topk
                )
                active_learning_candidates = [c.model_dump() for c in selected]

        # 5. Evaluate candidate across benchmark suite
        resolved_candidate = candidate_report
        if resolved_candidate is None and candidate_evaluator is not None:
            resolved_candidate = candidate_evaluator(candidate_weights_id, round_idx)
        if resolved_candidate is None:
            raise ContractValidationError(
                "run_round requires either candidate_report or candidate_evaluator.",
                agent_fix_hint="Supply a 50-scenario BenchReport or evaluator callback.",
            )

        # 6. Monotonic 4-condition gate + fail-closed rollback + quarantine manifest
        promo = evaluate_monotonic_promotion(
            baseline=self.baseline_report,
            candidate=resolved_candidate,
            epsilon_min=self.config.epsilon_min,
            noise_tolerance=self.config.noise_tolerance,
            min_scenarios=self.config.min_scenarios,
            raise_on_reject=False,
        )

        resolved_cand_ckpt: Path | None = (
            Path(candidate_checkpoint_path) if candidate_checkpoint_path is not None else None
        )
        if (
            resolved_cand_ckpt is None
            and module is not None
            and self.config.checkpoints_dir is not None
        ):
            resolved_cand_ckpt = self._save_module_checkpoint(
                module,
                Path(self.config.checkpoints_dir)
                / f"candidate_r{round_idx:04d}_{candidate_weights_id}.pt",
            )

        quarantine_path_str: str | None = None
        if promo.promoted:
            self.baseline_report = resolved_candidate
            self.active_weights_id = candidate_weights_id
            if resolved_cand_ckpt is not None:
                self.active_checkpoint_path = resolved_cand_ckpt
            rolled_back = False
        else:
            rolled_back = True
            if module is not None and baseline_ckpt_for_rollback is not None:
                self._restore_module_checkpoint(module, baseline_ckpt_for_rollback)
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
            mined_pairs_jsonl_path=mined_pairs_jsonl_path,
            active_learning_candidates=active_learning_candidates,
            ensemble_jev_result=ensemble_jev_result,
            grpo_summary=grpo_summary,
            dpo_summary=dpo_summary,
            active_checkpoint_path=(
                str(self.active_checkpoint_path)
                if self.active_checkpoint_path is not None
                else None
            ),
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
            probe.log_scalar("rl/rsi/active_learning_count", float(len(active_learning_candidates)))

        return summary
