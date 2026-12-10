"""LoRA configuration and lazy PyTorch nn.Module adapter helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class LoRATrainConfig(BaseModel):
    """Training configuration for stateless DiT LoRA fine-tuning."""

    category: Literal[
        "style",
        "identity",
        "control",
        "whitebox",
        "motion",
    ]
    rank: int = Field(default=8, ge=1, le=64)
    alpha: float = Field(default=1.0, gt=0.0)
    lr_spatial: float = Field(default=1e-4, gt=0.0)
    lr_temporal: float = Field(default=5e-5, gt=0.0)
    max_steps: int = Field(default=1000, ge=1)
    grad_accum_steps: int = Field(default=1, ge=1)
    mixed_precision: Literal["fp32", "fp16", "bf16"] = "bf16"
    loss_mode: Literal["sft", "dpo", "mdpo", "local_dpo", "dense_dpo", "grpo"] = "sft"
    dpo_beta: float = Field(default=500.0, gt=0.0)
    dpo_background_weight: float = Field(default=0.05, ge=0.0, le=1.0)
    max_region_steps: int | None = Field(default=None, ge=1)
    min_roi_coverage: float = Field(default=0.01, gt=0.0, lt=1.0)
    max_roi_coverage: float = Field(default=0.65, gt=0.0, le=1.0)
    max_trainable_ratio: float | None = Field(default=None, gt=0.0, le=1.0)
    edge_loss_weight: float = Field(default=0.0, ge=0.0)
    normal_loss_weight: float = Field(default=0.0, ge=0.0)
    gradient_checkpointing: bool = False
    warmup_steps: int = Field(default=0, ge=0)
    save_every_steps: int = Field(default=0, ge=0)
    mask_aware: bool = False
    mask_background_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    use_qlora: bool = False
    quantization_bits: Literal[4, 8, 16, 32] = 16
    qlora_block_size: int = Field(default=64, ge=4)
    flow_convention: Literal["wan_diffusers", "legacy_rectified"] = "wan_diffusers"
    timestep_scale: float = Field(default=1000.0, gt=0.0)
    control_scale: float = Field(default=1.0, ge=0.0)

    @field_validator("rank")
    @classmethod
    def _rank_power_of_two(cls, v: int) -> int:
        if v & (v - 1) != 0:
            raise ValueError(f"rank must be a power of 2, got {v}")
        return v

    @field_validator("qlora_block_size")
    @classmethod
    def _block_size_even(cls, v: int) -> int:
        if v % 2 != 0:
            raise ValueError(f"qlora_block_size must be even, got {v}")
        return v


_lora_linear_cls: type | None = None


def _get_lora_linear_class() -> type:
    """Return a ``torch.nn.Module`` LoRA wrapper, created once."""
    global _lora_linear_cls
    if _lora_linear_cls is not None:
        return _lora_linear_cls

    import torch

    class LoRALinear(torch.nn.Module):  # type: ignore[misc]
        """Drop-in nn.Linear replacement with LoRA A/B adapters."""

        def __init__(
            self,
            orig: torch.nn.Linear,
            rank: int,
            alpha: float,
        ) -> None:
            super().__init__()
            self.orig = orig
            self.rank = rank
            self.alpha = alpha
            self.lora_enabled: bool = True

            in_f = orig.in_features
            out_f = orig.out_features
            dev = orig.weight.device

            self.lora_A = torch.nn.Parameter(
                torch.randn(rank, in_f, device=dev, dtype=torch.float32) * 0.01,
            )
            self.lora_B = torch.nn.Parameter(
                torch.zeros(out_f, rank, device=dev, dtype=torch.float32),
            )

            for p in self.orig.parameters():
                p.requires_grad = False

        def forward(self, x: Any) -> Any:
            """Forward: base + LoRA delta (when enabled)."""
            base = self.orig(x)
            if not self.lora_enabled:
                return base
            x_f32 = x.to(dtype=torch.float32)
            lora_out = (x_f32 @ self.lora_A.T @ self.lora_B.T) * (self.alpha / self.rank)
            return base + lora_out.to(dtype=base.dtype)

    _lora_linear_cls = LoRALinear
    return _lora_linear_cls


def _is_lora_adapter(mod: Any) -> bool:
    """Return True for LoRALinear or QLoRALinear adapter modules."""
    if getattr(mod, "is_qlora_linear", False):
        return True
    lora_linear_cls = _get_lora_linear_class()
    return isinstance(mod, lora_linear_cls)


def _count_total_logical_params(module: Any) -> int:
    """Count Parameter numels plus frozen QLoRA quantized base weight numels."""
    total = sum(p.numel() for p in module.parameters())
    for child in module.modules():
        if getattr(child, "is_qlora_linear", False):
            total += int(getattr(child, "weight_numel", 0))
    return int(total)


@contextmanager
def _disable_lora_adapters(module: Any) -> Iterator[None]:
    """Context manager that temporarily disables LoRA adapters for reference forward pass."""
    lora_modules = [m for m in module.modules() if _is_lora_adapter(m)]
    prev_states = [bool(getattr(m, "lora_enabled", True)) for m in lora_modules]
    try:
        for m in lora_modules:
            m.lora_enabled = False
        yield
    finally:
        for m, state in zip(lora_modules, prev_states, strict=False):
            m.lora_enabled = state


def _temporal_compress_and_spatial_ds(x: Any, dev: Any) -> Any:
    """Compress temporal axis T -> tau = (T-1)//4 + 1 and spatial 8x downsample."""
    import torch

    if x.ndim == 4:
        x = x.unsqueeze(1)

    _b, _c, t, _h, _w = x.shape
    tau = (t - 1) // 4 + 1

    chunks = [x[:, :, 0:1]]
    for i in range(1, tau):
        s = 1 + (i - 1) * 4
        e = min(s + 4, t)
        chunks.append(x[:, :, s:e].mean(dim=2, keepdim=True))
    x_t = torch.cat(chunks, dim=2)

    return x_t[:, :, :, ::8, ::8].to(device=dev)
