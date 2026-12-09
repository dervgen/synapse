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

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
    NotImplementedStageError,
)
from synapse.training._license_guard import assert_commercial_training_license
from synapse.training.jev_calibrator import _softplus, sigmoid_stable

__all__ = [
    "FROZEN_VISION_PREFIXES",
    "JEV_QLORA_TARGET_MODULES",
    "JevModuleTrainingResult",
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
    experimental: bool = True
    allow_experimental_linear_baseline: bool = False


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
    provenance: str | None = None
    license_id: str | None = None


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


@dataclass(frozen=True)
class JevModuleTrainingResult:
    """Structured result emitted by real PyTorch ``JevTwoStageTrainer.train_qlora_module``."""

    model_id: str
    adapter_name: str
    lora_rank: int
    lora_alpha: int
    injected_layers: int
    frozen_vision_params: int
    trainable_params: int
    stage_a_losses: tuple[float, ...]
    stage_b_losses: tuple[float, ...]
    adapter_weights_path: str | None = None
    adapter_config_path: str | None = None


def _inject_qlora_into_module(
    module: Any,
    *,
    target_modules: Sequence[str],
    frozen_prefixes: Sequence[str],
    freeze_vision: bool,
    rank: int,
    alpha: float,
    block_size: int,
) -> tuple[int, int]:
    """Freeze base parameters and inject ``QLoRALinear`` onto matching ``nn.Linear`` layers."""
    import torch

    from synapse.training.qlora import create_qlora_linear

    frozen_vision = 0
    for name, param in module.named_parameters():
        param.requires_grad = False
        if freeze_vision and any(name.startswith(p) for p in frozen_prefixes):
            frozen_vision += int(param.numel())

    replacements: list[tuple[str, Any]] = []
    for name, child in list(module.named_modules()):
        if not isinstance(child, torch.nn.Linear):
            continue
        if freeze_vision and any(name.startswith(p) for p in frozen_prefixes):
            continue
        if any(tok in name for tok in target_modules):
            qlora_layer = create_qlora_linear(
                child,
                rank=rank,
                alpha=alpha,
                block_size=block_size,
                quantization_bits=4,
            )
            replacements.append((name, qlora_layer))

    for full_name, new_mod in replacements:
        parts = full_name.split(".")
        parent = module
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], new_mod)

    return len(replacements), frozen_vision


def _export_lora_adapter_bundle(
    module: Any,
    output_dir: Path,
    *,
    model_id: str,
    adapter_name: str,
    lora_rank: int,
    lora_alpha: int,
    target_modules: Sequence[str],
) -> tuple[Path, Path]:
    """Export trainable LoRA adapter tensors (safetensors when installed, else .pt) + config."""
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    lora_state = {
        name: param.detach().cpu().contiguous()
        for name, param in module.named_parameters()
        if "lora_A" in name or "lora_B" in name
    }
    try:
        from safetensors.torch import save_file

        weights_path = output_dir / "adapter_model.safetensors"
        save_file(lora_state, str(weights_path))
    except ImportError:
        weights_path = output_dir / "adapter_model.pt"
        torch.save(lora_state, str(weights_path))

    config_path = output_dir / "adapter_config.json"
    config_path.write_text(
        json.dumps(
            {
                "base_model_name_or_path": model_id,
                "adapter_name": adapter_name,
                "peft_type": "LORA",
                "r": int(lora_rank),
                "lora_alpha": int(lora_alpha),
                "target_modules": list(target_modules),
                "tensor_count": len(lora_state),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return weights_path, config_path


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
        experimental_linear_baseline: bool | None = None,
    ) -> JevTrainingResult:
        """Run experimental feature-space linear baseline Stage A -> Stage B optimization.

        Production Visual-JEV QLoRA fine-tuning on Qwen2.5-VL must call
        :meth:`train_qlora_module` with a real VLM module; calling :meth:`train`
        without explicit ``experimental_linear_baseline=True`` fails closed with
        :class:`NotImplementedStageError` (ExitCode 50).
        """
        if not train_items:
            raise ContractValidationError("train_items must be non-empty")
        dim = len(train_items[0].features)
        if dim == 0:
            raise ContractValidationError("Feature vector dimension must be >= 1")
        for item in train_items:
            if len(item.features) != dim:
                raise ContractValidationError("Inconsistent feature dimension in train_items")
            assert_commercial_training_license(
                license_spdx=item.license_id,
                source_model_id=item.provenance,
                commercial_only=True,
                require_license_metadata=False,
                target_model_family=self.config.model_id,
                context=f"JevTwoStageTrainer.train({item.sample_id})",
            )
        for item in val_items:
            assert_commercial_training_license(
                license_spdx=item.license_id,
                source_model_id=item.provenance,
                commercial_only=True,
                require_license_metadata=False,
                target_model_family=self.config.model_id,
                context=f"JevTwoStageTrainer.val({item.sample_id})",
            )

        allow_linear = (
            self.config.allow_experimental_linear_baseline
            if experimental_linear_baseline is None
            else bool(experimental_linear_baseline)
        )
        if not allow_linear:
            raise NotImplementedStageError(
                "JevTwoStageTrainer.train() is an experimental linear feature baseline, not a "
                "production Qwen2.5-VL QLoRA trainer.",
                agent_fix_hint=(
                    "Call JevTwoStageTrainer.train_qlora_module(vlm_module, ...) for real VLM "
                    "QLoRA training, or pass experimental_linear_baseline=True / "
                    "--experimental-linear-baseline for offline prototyping."
                ),
            )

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

    def train_qlora_module(
        self,
        module: Any,
        batches: Sequence[Mapping[str, Any]],
        preference_batches: Sequence[Mapping[str, Any]] = (),
        *,
        yes_token_ids: Sequence[int] = (0,),
        no_token_ids: Sequence[int] = (1,),
        output_dir: Path | None = None,
        lr: float | None = None,
    ) -> JevModuleTrainingResult:
        """Train a real PyTorch VLM/backbone module with frozen ViT + 4-bit ``QLoRALinear``.

        Each item in ``batches`` maps ``"inputs"`` (tensor fed to ``module``),
        ``"target"`` (float severity in ``[0, 1]``), and optional ``"anchor_ce"``.
        ``module(inputs)`` returns vocabulary logits of shape ``(..., vocab_size)``.
        Stage A minimizes ``BCEWithLogits(logsumexp(yes) - logsumexp(no)) + anchor_ce``,
        Stage B minimizes ``0.6 * BCE + 0.4 * MarginRank``, and optional ``output_dir``
        exports ``adapter_model.safetensors`` (or ``.pt``) + ``adapter_config.json``.
        """
        if not batches:
            raise ContractValidationError("batches must be non-empty for train_qlora_module")
        if not yes_token_ids or not no_token_ids:
            raise ContractValidationError(
                "NEG-106-01: yes_token_ids and no_token_ids must be non-empty"
            )

        try:
            import torch
            import torch.nn.functional as fn
        except ImportError as exc:
            raise BackendUnavailableError(
                "PyTorch is required for JevTwoStageTrainer.train_qlora_module",
                agent_fix_hint="Install synapse[gpu] or CPU PyTorch before running QLoRA training.",
            ) from exc

        if not isinstance(module, torch.nn.Module):
            raise ContractValidationError("module must be a torch.nn.Module")

        injected, frozen_vision = _inject_qlora_into_module(
            module,
            target_modules=self.config.target_modules,
            frozen_prefixes=FROZEN_VISION_PREFIXES,
            freeze_vision=self.config.freeze_vision_tower,
            rank=self.config.lora_rank,
            alpha=float(self.config.lora_alpha),
            block_size=self.config.qlora_block_size,
        )
        trainable = [p for p in module.parameters() if p.requires_grad]
        if injected == 0 or not trainable:
            raise ContractValidationError(
                "No target nn.Linear layers matched JEV_QLORA_TARGET_MODULES for QLoRA injection",
                agent_fix_hint=f"Check module names against {list(self.config.target_modules)}.",
            )

        yes_idx = torch.tensor(list(yes_token_ids), dtype=torch.long)
        no_idx = torch.tensor(list(no_token_ids), dtype=torch.long)
        opt = torch.optim.AdamW(
            trainable, lr=float(lr if lr is not None else self.config.learning_rate)
        )

        def _delta_logit(inp: Any) -> Any:
            raw = module(inp)
            logits = raw.logits if hasattr(raw, "logits") else raw
            if logits.ndim > 1:
                logits = logits.reshape(-1, logits.shape[-1])[-1]
            y_idx = yes_idx.to(device=logits.device)
            n_idx = no_idx.to(device=logits.device)
            return torch.logsumexp(logits.index_select(0, y_idx), dim=0) - torch.logsumexp(
                logits.index_select(0, n_idx), dim=0
            )

        module.train()
        stage_a_losses: list[float] = []
        for _epoch in range(self.config.stage_a_epochs):
            opt.zero_grad()
            losses = []
            for item in batches:
                dz = _delta_logit(item["inputs"])
                tgt = torch.tensor(float(item["target"]), dtype=dz.dtype, device=dz.device)
                bce = fn.binary_cross_entropy_with_logits(dz, tgt)
                anchor = float(item.get("anchor_ce", 0.0)) * self.config.anchor_ce_weight
                losses.append(bce + anchor)
            loss_a: Any = torch.stack(losses).mean()
            loss_a.backward()
            opt.step()
            stage_a_losses.append(round(float(loss_a.detach().item()), 6))

        stage_b_losses: list[float] = []
        for _epoch in range(self.config.stage_b_epochs):
            opt.zero_grad()
            bce_terms = []
            for item in batches:
                dz = _delta_logit(item["inputs"])
                tgt = torch.tensor(float(item["target"]), dtype=dz.dtype, device=dz.device)
                bce_terms.append(fn.binary_cross_entropy_with_logits(dz, tgt))
            loss_b: Any = self.config.stage_b_bce_weight * torch.stack(bce_terms).mean()
            if preference_batches:
                rank_terms = []
                for pair in preference_batches:
                    dz_w = _delta_logit(pair["worse_inputs"])
                    dz_b = _delta_logit(pair["better_inputs"])
                    rank_terms.append(torch.relu(self.config.margin_rank - (dz_w - dz_b)))
                loss_b = loss_b + self.config.stage_b_rank_weight * torch.stack(rank_terms).mean()
            loss_b.backward()
            opt.step()
            stage_b_losses.append(round(float(loss_b.detach().item()), 6))

        weights_path: str | None = None
        config_path: str | None = None
        if output_dir is not None:
            w_path, c_path = _export_lora_adapter_bundle(
                module,
                Path(output_dir),
                model_id=self.config.model_id,
                adapter_name=self.config.adapter_name,
                lora_rank=self.config.lora_rank,
                lora_alpha=self.config.lora_alpha,
                target_modules=self.config.target_modules,
            )
            weights_path = str(w_path)
            config_path = str(c_path)

        return JevModuleTrainingResult(
            model_id=self.config.model_id,
            adapter_name=self.config.adapter_name,
            lora_rank=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            injected_layers=injected,
            frozen_vision_params=frozen_vision,
            trainable_params=sum(int(p.numel()) for p in trainable),
            stage_a_losses=tuple(stage_a_losses),
            stage_b_losses=tuple(stage_b_losses),
            adapter_weights_path=weights_path,
            adapter_config_path=config_path,
        )
