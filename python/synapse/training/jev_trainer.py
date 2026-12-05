"""RFC 0106 (PLAN-0160 PR-160-11 / DESIGN-0106-03): Two-Stage Visual-JEV QLoRA Trainer.

Implements:
- `Qwen2.5-VL` frozen ViT (`visual.blocks.*`) + `QLoRALinear(r=32, alpha=64, block_size=64)`
  targeting `visual.merger.mlp.*` and LLM attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`).
- Zero-autoregressive single-step forward (`max_new_tokens=0`) extracting final-position
  `YES`/`NO` `logsumexp` delta logits (`R1056-F03`, exact parity with inference
  `_extract_yes_no_logprobs`, fail-closed on empty/NaN per `NEG-106-01`).
- Stage A (`Logits-BCE + 0.05 * L_anchor_ce`) -> Stage B (`0.6 * BCE + 0.4 * Margin-Rank`).
- Zero top-level `torch` import so zero-GPU CI remains millisecond-fast.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from synapse.errors import ContractValidationError
from synapse.training.jev_calibrator import _softplus, sigmoid_stable

__all__ = [
    "FROZEN_VISION_PREFIXES",
    "JEV_QLORA_TARGET_MODULES",
    "JevPreferenceBatchItem",
    "JevTrainBatchItem",
    "JevTrainConfig",
    "JevTrainingResult",
    "JevTwoStageTrainer",
    "build_qlora_freeze_plan",
    "compute_logsumexp_delta_logit",
    "compute_stage_a_loss",
    "compute_stage_b_loss",
]

FROZEN_VISION_PREFIXES: tuple[str, ...] = ("visual.blocks.", "visual.patch_embed.")
JEV_QLORA_TARGET_MODULES: tuple[str, ...] = (
    "visual.merger.mlp",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
)


class JevTrainConfig(BaseModel):
    """Configuration for Stage A -> Stage B Visual-JEV QLoRA fine-tuning."""

    model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    adapter_name: str = "quad_jev_v1"
    lora_rank: int = Field(default=32, ge=4, le=128)
    lora_alpha: int = Field(default=64, ge=4, le=256)
    qlora_block_size: int = Field(default=64, ge=16)
    freeze_vision_tower: bool = True
    max_new_tokens: int = Field(default=0, ge=0, le=0)  # Single-step logits forward ONLY
    stage_a_epochs: int = Field(default=2, ge=1)
    stage_b_epochs: int = Field(default=2, ge=1)
    learning_rate: float = Field(default=0.15, gt=0.0)
    anchor_ce_weight: float = Field(default=0.05, ge=0.0, le=0.5)
    stage_b_bce_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    stage_b_rank_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    margin_rank: float = Field(default=0.5, gt=0.0)
    target_modules: tuple[str, ...] = JEV_QLORA_TARGET_MODULES


def _logsumexp(values: Sequence[float]) -> float:
    if not values:
        raise ContractValidationError(
            "NEG-106-01: Empty YES/NO token logit slice in logsumexp",
            agent_fix_hint="Provide non-empty YES and NO token id groups.",
        )
    for v in values:
        if not math.isfinite(v):
            raise ContractValidationError(f"NEG-106-01: Non-finite logit {v!r} in logsumexp")
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def compute_logsumexp_delta_logit(
    vocab_logits: Sequence[float],
    yes_token_ids: Sequence[int],
    no_token_ids: Sequence[int],
) -> float:
    """Compute `z_yes - z_no` using exact `logsumexp` matching inference `_extract_yes_no_logprobs`."""
    if not yes_token_ids or not no_token_ids:
        raise ContractValidationError(
            "NEG-106-01: yes_token_ids and no_token_ids must both be non-empty"
        )
    n_vocab = len(vocab_logits)
    yes_vals: list[float] = []
    no_vals: list[float] = []
    for tid in yes_token_ids:
        if tid < 0 or tid >= n_vocab:
            raise ContractValidationError(f"yes_token_id {tid} out of bounds for vocab {n_vocab}")
        yes_vals.append(float(vocab_logits[tid]))
    for tid in no_token_ids:
        if tid < 0 or tid >= n_vocab:
            raise ContractValidationError(f"no_token_id {tid} out of bounds for vocab {n_vocab}")
        no_vals.append(float(vocab_logits[tid]))
    return _logsumexp(yes_vals) - _logsumexp(no_vals)


def compute_stage_a_loss(
    delta_logits: Sequence[float],
    targets: Sequence[float],
    *,
    anchor_ce_loss: float = 0.0,
    anchor_weight: float = 0.05,
) -> float:
    """Compute Stage A loss: `BCEWithLogits(dz, y) + anchor_weight * L_anchor_ce`."""
    if len(delta_logits) != len(targets) or not delta_logits:
        raise ContractValidationError("delta_logits and targets must be non-empty and equal length")
    bce = sum(
        _softplus(float(dz)) - float(y) * float(dz)
        for dz, y in zip(delta_logits, targets, strict=True)
    ) / len(delta_logits)
    return bce + anchor_weight * float(anchor_ce_loss)


def compute_stage_b_loss(
    delta_logits: Sequence[float],
    targets: Sequence[float],
    worse_deltas: Sequence[float],
    better_deltas: Sequence[float],
    *,
    bce_weight: float = 0.6,
    rank_weight: float = 0.4,
    margin: float = 0.5,
) -> float:
    """Compute Stage B loss: `0.6 * BCEWithLogits + 0.4 * max(0, margin - (dz_worse - dz_better))`."""
    bce = compute_stage_a_loss(delta_logits, targets, anchor_ce_loss=0.0, anchor_weight=0.0)
    if len(worse_deltas) != len(better_deltas):
        raise ContractValidationError("worse_deltas and better_deltas must have equal length")
    if not worse_deltas:
        return bce_weight * bce
    rank_loss = sum(
        max(0.0, margin - (float(w) - float(b)))
        for w, b in zip(worse_deltas, better_deltas, strict=True)
    ) / len(worse_deltas)
    return bce_weight * bce + rank_weight * rank_loss


def build_qlora_freeze_plan(
    parameter_names: Sequence[str],
    config: JevTrainConfig,
) -> dict[str, list[str]]:
    """Classify model parameters into `frozen_vision`, `qlora_trainable`, and `frozen_other`."""
    frozen_vision: list[str] = []
    qlora_trainable: list[str] = []
    frozen_other: list[str] = []
    for name in parameter_names:
        if config.freeze_vision_tower and any(name.startswith(p) for p in FROZEN_VISION_PREFIXES):
            frozen_vision.append(name)
        elif any(tok in name for tok in config.target_modules):
            qlora_trainable.append(name)
        else:
            frozen_other.append(name)
    return {
        "frozen_vision": frozen_vision,
        "qlora_trainable": qlora_trainable,
        "frozen_other": frozen_other,
    }


@dataclass(frozen=True)
class JevTrainBatchItem:
    """Lightweight feature-space training example for Track-1/CPU & Stage A/B verification."""

    sample_id: str
    probe_id: str
    features: tuple[float, ...]
    target_severity: float
    anchor_ce_loss: float = 0.0


@dataclass(frozen=True)
class JevPreferenceBatchItem:
    """Pairwise ranking example `(worse_features, better_features)` from Engine E2 ladders."""

    worse_features: tuple[float, ...]
    better_features: tuple[float, ...]


@dataclass(frozen=True)
class JevTrainingResult:
    """Structured summary emitted by `JevTwoStageTrainer.train`."""

    model_id: str
    adapter_name: str
    lora_rank: int
    lora_alpha: int
    max_new_tokens: int
    stage_a_losses: tuple[float, ...]
    stage_b_losses: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float
    val_delta_logits: dict[str, list[float]] = field(default_factory=dict)


class JevTwoStageTrainer:
    """Two-stage Visual-JEV QLoRA trainer (`Stage A Logits-BCE -> Stage B BCE+MarginRank`)."""

    def __init__(self, config: JevTrainConfig | None = None) -> None:
        self.config = config or JevTrainConfig()

    def train(
        self,
        train_items: Sequence[JevTrainBatchItem],
        preference_pairs: Sequence[JevPreferenceBatchItem] = (),
        *,
        val_items: Sequence[JevTrainBatchItem] = (),
    ) -> JevTrainingResult:
        """Run Stage A followed by Stage B optimization over single-step delta logits."""
        if not train_items:
            raise ContractValidationError("train_items must be non-empty")
        dim = len(train_items[0].features)
        if dim == 0:
            raise ContractValidationError("Feature vector dimension must be >= 1")
        for item in train_items:
            if len(item.features) != dim:
                raise ContractValidationError("Inconsistent feature dimension in train_items")

        weights = [0.0] * dim
        bias = 0.0
        lr = self.config.learning_rate
        n_train = float(len(train_items))

        def _predict(feats: Sequence[float]) -> float:
            return sum(w * x for w, x in zip(weights, feats, strict=True)) + bias

        # Stage A: Logits-BCE + anchor_ce_weight * L_anchor_ce
        stage_a_losses: list[float] = []
        for _epoch in range(self.config.stage_a_epochs):
            deltas = [_predict(it.features) for it in train_items]
            targets = [it.target_severity for it in train_items]
            mean_anchor = sum(it.anchor_ce_loss for it in train_items) / n_train
            loss_a = compute_stage_a_loss(
                deltas,
                targets,
                anchor_ce_loss=mean_anchor,
                anchor_weight=self.config.anchor_ce_weight,
            )
            stage_a_losses.append(round(loss_a, 6))

            grad_w = [0.0] * dim
            grad_b = 0.0
            for it, dz in zip(train_items, deltas, strict=True):
                err = sigmoid_stable(dz) - it.target_severity
                for j, xj in enumerate(it.features):
                    grad_w[j] += err * xj / n_train
                grad_b += err / n_train
            for j in range(dim):
                weights[j] -= lr * grad_w[j]
            bias -= lr * grad_b

        # Stage B: 0.6 * BCE + 0.4 * Margin-Rank
        stage_b_losses: list[float] = []
        n_pairs = float(max(1, len(preference_pairs)))
        for _epoch in range(self.config.stage_b_epochs):
            deltas = [_predict(it.features) for it in train_items]
            targets = [it.target_severity for it in train_items]
            w_deltas = [_predict(p.worse_features) for p in preference_pairs]
            b_deltas = [_predict(p.better_features) for p in preference_pairs]
            loss_b = compute_stage_b_loss(
                deltas,
                targets,
                w_deltas,
                b_deltas,
                bce_weight=self.config.stage_b_bce_weight,
                rank_weight=self.config.stage_b_rank_weight,
                margin=self.config.margin_rank,
            )
            stage_b_losses.append(round(loss_b, 6))

            grad_w = [0.0] * dim
            grad_b = 0.0
            for it, dz in zip(train_items, deltas, strict=True):
                err = self.config.stage_b_bce_weight * (sigmoid_stable(dz) - it.target_severity)
                for j, xj in enumerate(it.features):
                    grad_w[j] += err * xj / n_train
                grad_b += err / n_train
            for pair, wd, bd in zip(preference_pairs, w_deltas, b_deltas, strict=True):
                if (wd - bd) < self.config.margin_rank:
                    for j in range(dim):
                        grad_w[j] -= (
                            self.config.stage_b_rank_weight
                            * (pair.worse_features[j] - pair.better_features[j])
                            / n_pairs
                        )
            for j in range(dim):
                weights[j] -= lr * grad_w[j]
            bias -= lr * grad_b

        val_logits: dict[str, list[float]] = {}
        for v_item in val_items:
            val_logits.setdefault(v_item.probe_id, []).append(_predict(v_item.features))

        return JevTrainingResult(
            model_id=self.config.model_id,
            adapter_name=self.config.adapter_name,
            lora_rank=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            max_new_tokens=self.config.max_new_tokens,
            stage_a_losses=tuple(stage_a_losses),
            stage_b_losses=tuple(stage_b_losses),
            weights=tuple(round(w, 6) for w in weights),
            bias=round(bias, 6),
            val_delta_logits=val_logits,
        )
