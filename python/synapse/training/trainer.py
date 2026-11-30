"""Stateless DiT LoRA trainer with flow-matching and DPO loss modes.

Provides:
- ``LoRATrainConfig``: Pydantic configuration for LoRA fine-tuning
- ``StatelessLoRATrainer``: Single-execution trainer with LoRA injection,
  backbone freezing, and flow-matching / DPO training steps

Heavy dependencies (``torch``, ``safetensors``) are lazy-imported inside
methods to keep the base package lightweight.
"""

from __future__ import annotations

import fnmatch
import logging
import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from synapse.errors import ContractValidationError
from synapse.observability import get_probe

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class LoRATrainConfig(BaseModel):
    """Training configuration for stateless DiT LoRA fine-tuning.

    Attributes:
        category: LoRA category (must match manifest taxonomy).
        rank: Low-rank dimension (must be power of 2, 1-64).
        alpha: LoRA scaling factor.
        lr_spatial: Learning rate for spatial attention layers.
        lr_temporal: Learning rate for temporal attention layers.
        max_steps: Maximum training steps.
        grad_accum_steps: Gradient accumulation steps.
        mixed_precision: Mixed precision mode.
        loss_mode: Training loss mode (SFT or DPO).
        dpo_beta: Temperature scaling factor for Diffusion-DPO.
        max_trainable_ratio: Maximum allowed trainable parameter ratio.
    """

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


# ---------------------------------------------------------------------------
# Lazy LoRA nn.Module subclass factory
# ---------------------------------------------------------------------------

_lora_linear_cls: type | None = None


def _get_lora_linear_class() -> type:
    """Return a ``torch.nn.Module`` LoRA wrapper, created once."""
    global _lora_linear_cls
    if _lora_linear_cls is not None:
        return _lora_linear_cls

    import torch

    class LoRALinear(torch.nn.Module):
        """Drop-in nn.Linear replacement with LoRA A/B adapters.

        At initialisation ``B = 0``, so the output equals the base
        layer exactly (identity property at step 0).
        """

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

            # LoRA adapter parameters are kept strictly in float32 to prevent fp16/bf16 underflow
            self.lora_A = torch.nn.Parameter(
                torch.randn(rank, in_f, device=dev, dtype=torch.float32) * 0.01,
            )
            self.lora_B = torch.nn.Parameter(
                torch.zeros(out_f, rank, device=dev, dtype=torch.float32),
            )

            # Freeze original layer weights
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
    LoRALinear = _get_lora_linear_class()
    return isinstance(mod, LoRALinear)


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
            setattr(m, "lora_enabled", False)
        yield
    finally:
        for m, state in zip(lora_modules, prev_states, strict=False):
            setattr(m, "lora_enabled", state)


# ---------------------------------------------------------------------------
# Temporal compression + spatial downsample helper
# ---------------------------------------------------------------------------


def _temporal_compress_and_spatial_ds(x: Any, dev: Any) -> Any:
    """Compress temporal axis T → τ = (T-1)//4 + 1 and spatial 8× downsample.

    Uses **causal first-frame isolation**: frame 0 is kept as its own
    temporal bin (no averaging with subsequent frames), matching the
    Wan 3D causal VAE's stride convention.  Remaining frames are
    grouped into bins of 4.

    Args:
        x: Tensor of shape ``[B, (C,) T, H, W]``.  If ndim == 4 (no C),
           treated as ``[B, T, H, W]`` → output ``[B, 1, τ, H//8, W//8]``.
           If ndim == 5, treated as ``[B, C, T, H, W]``.
        dev: Target device.

    Returns:
        Tensor ``[B, C, τ, H//8, W//8]``.
    """
    import torch

    if x.ndim == 4:
        # [B, T, H, W] → [B, 1, T, H, W]
        x = x.unsqueeze(1)

    b, c, t, h, w = x.shape
    tau = (t - 1) // 4 + 1

    # Causal first-frame isolation: frame 0 is its own bin
    chunks = [x[:, :, 0:1]]  # first frame, no averaging
    for i in range(1, tau):
        s = 1 + (i - 1) * 4
        e = min(s + 4, t)
        chunks.append(x[:, :, s:e].mean(dim=2, keepdim=True))
    x_t = torch.cat(chunks, dim=2)  # [B, C, τ, H, W]

    # Spatial 8× strided downsample
    return x_t[:, :, :, ::8, ::8].to(device=dev)


# ---------------------------------------------------------------------------
# StatelessLoRATrainer
# ---------------------------------------------------------------------------


class StatelessLoRATrainer:
    """Single-execution stateless LoRA trainer for DiT models.

    All ``torch`` usage is lazy-imported inside methods so that
    ``synapse.training`` can be imported without a GPU environment.

    Args:
        config: Training configuration.
    """

    def __init__(self, config: LoRATrainConfig) -> None:
        from synapse.errors import ContractValidationError
        from synapse.training.losses import (
            DiffusionDPOLoss,
            EdgePreservingLoss,
            FlowMatchingLoss,
            NormalReconstructionLoss,
        )

        valid_categories = ("style", "identity", "control", "whitebox", "motion")
        if config.category not in valid_categories:
            raise ContractValidationError(
                f"Invalid LoRA category '{config.category}'. Allowed categories: {valid_categories}",
                agent_fix_hint=f"Choose one of: {list(valid_categories)}",
            )

        self._config = config
        self._optimizer: Any = None
        self._step_count: int = 0
        self._micro_step: int = 0
        self._target_patterns: list[str] = []
        self._geometry_probe: Any = None
        self._last_module: Any = None
        self._last_sampled_t: Any = None
        self._last_mask_coverage: float | None = None
        self._flow_matching_loss = FlowMatchingLoss()
        self._edge_preserving_loss = EdgePreservingLoss()
        self._normal_reconstruction_loss = NormalReconstructionLoss()
        self._dpo_loss = DiffusionDPOLoss(
            beta=config.dpo_beta,
            background_weight=config.dpo_background_weight,
        )

    @property
    def config(self) -> LoRATrainConfig:
        """Return the training configuration."""
        return self._config

    def freeze_backbone(self, module: Any) -> dict[str, Any]:
        """Freeze base backbone parameters in *module* while preserving LoRA params.

        If ``inject_lora`` was already called before ``freeze_backbone``,
        LoRA adapter parameters (``lora_A``, ``lora_B``) remain trainable.

        Args:
            module: A ``torch.nn.Module`` whose base parameters will
                be frozen (``requires_grad = False``).

        Returns:
            Dict with ``total_params``, ``trainable_params``,
            and ``trainable_ratio``.

        Raises:
            RuntimeError: If non-LoRA parameters remain trainable, or if
                ``max_trainable_ratio`` is exceeded.
        """
        import torch

        if not isinstance(module, torch.nn.Module):
            raise TypeError("module must be a torch.nn.Module")

        for name, param in module.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        total = _count_total_logical_params(module)
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        ratio = trainable / max(total, 1)

        max_ratio = self._config.max_trainable_ratio
        if max_ratio is not None and ratio > max_ratio:
            raise RuntimeError(
                f"Trainable ratio {ratio:.4f} exceeds max_trainable_ratio {max_ratio:.4f}."
            )

        return {
            "total_params": total,
            "trainable_params": trainable,
            "trainable_ratio": ratio,
        }

    def inject_lora(
        self,
        module: Any,
        target_patterns: list[str],
    ) -> int:
        """Inject LoRA adapters into matching ``nn.Linear`` layers.

        For each ``nn.Linear`` sub-module whose fully-qualified name
        contains any string in *target_patterns*, the layer is
        replaced with a ``LoRALinear`` wrapper (A ~ N(0, 0.01),
        B = 0). Calling ``inject_lora`` multiple times is idempotent
        and never double-wraps ``LoRALinear.orig``.

        Args:
            module: Root ``torch.nn.Module``.
            target_patterns: Substring patterns to match against
                ``named_modules()`` keys.

        Returns:
            Number of layers injected.
        """
        import torch

        LoRALinear = _get_lora_linear_class()
        injected = 0
        replacements: list[tuple[str, Any]] = []

        # Collect names of already-wrapped inner .orig modules so we never re-wrap them
        wrapped_orig_names: set[str] = set()
        for name, child in module.named_modules():
            if _is_lora_adapter(child):
                wrapped_orig_names.add(f"{name}.orig" if name else "orig")

        for name, child in list(module.named_modules()):
            if name in wrapped_orig_names or name.endswith(".orig"):
                continue
            if not isinstance(child, torch.nn.Linear):
                continue
            if _is_lora_adapter(child):
                continue
            if any(fnmatch.fnmatch(name, pat) or pat in name for pat in target_patterns):
                if self._config.use_qlora:
                    from synapse.training.qlora import create_qlora_linear

                    q_bits = (
                        4
                        if self._config.quantization_bits in (16, 32)
                        else self._config.quantization_bits
                    )
                    lora = create_qlora_linear(
                        child,
                        rank=self._config.rank,
                        alpha=self._config.alpha,
                        block_size=self._config.qlora_block_size,
                        quantization_bits=q_bits,
                    )
                else:
                    lora = LoRALinear(
                        child,
                        rank=self._config.rank,
                        alpha=self._config.alpha,
                    )
                replacements.append((name, lora))
                injected += 1

        named_mods = dict(module.named_modules())
        for full_name, new_mod in replacements:
            parts = full_name.rsplit(".", 1)
            if len(parts) == 2:
                parent_name, attr = parts
                parent = named_mods[parent_name]
            else:
                parent = module
                attr = parts[0]
            setattr(parent, attr, new_mod)

        first_call = not self._target_patterns
        if target_patterns:
            self._target_patterns = list(target_patterns)
        self._last_module = module
        self._optimizer = None

        if injected == 0 and target_patterns and first_call:
            raise ContractValidationError(
                f"inject_lora matched 0 layers for target_modules={target_patterns!r}. "
                "Verify patterns against the model's named_modules.",
                agent_fix_hint=(
                    "Run `list(module.named_modules())` to see available layer names, "
                    "then adjust `target_modules` in the LoRA manifest."
                ),
            )

        if self._config.max_trainable_ratio is not None:
            total = _count_total_logical_params(module)
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            ratio = trainable / max(total, 1)
            if ratio > self._config.max_trainable_ratio:
                raise RuntimeError(
                    f"Post-injection trainable ratio {ratio:.4f} exceeds "
                    f"max_trainable_ratio {self._config.max_trainable_ratio:.4f}."
                )

        # Log injection stats to Traceboard
        probe = get_probe()
        if probe is not None and probe.active:
            total = _count_total_logical_params(module)
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            probe.log_scalar("train/lora_injected_layers", float(injected))
            probe.log_scalar("train/total_params", float(total))
            probe.log_scalar("train/trainable_params", float(trainable))

        return injected

    def _build_optimizer(self, module: Any) -> Any:
        """Build AdamW optimizer with separate spatial and temporal parameter groups.

        If a ``LatentGeometryProbe`` is registered, its parameters are
        included in the spatial group so they receive gradients.
        """
        import torch

        spatial_params: list[Any] = []
        temporal_params: list[Any] = []
        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue
            if any(tok in name.lower() for tok in ("temp", "temporal", "motion", "time")):
                temporal_params.append(param)
            else:
                spatial_params.append(param)

        # Include geometry probe parameters
        if self._geometry_probe is not None and hasattr(self._geometry_probe, "parameters"):
            for param in self._geometry_probe.parameters():
                if param.requires_grad:
                    spatial_params.append(param)

        if not spatial_params and not temporal_params:
            raise RuntimeError("No trainable parameters. Call inject_lora() first.")

        param_groups: list[dict[str, Any]] = []
        if spatial_params:
            param_groups.append({"params": spatial_params, "lr": self._config.lr_spatial})
        if temporal_params:
            param_groups.append({"params": temporal_params, "lr": self._config.lr_temporal})
        return torch.optim.AdamW(param_groups)

    def _get_lr_multiplier(self, step: int) -> float:
        """Cosine annealing LR multiplier with optional linear warmup."""
        warmup = self._config.warmup_steps
        max_steps = max(self._config.max_steps, 1)
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(max_steps - warmup, 1))
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    def enable_gradient_checkpointing(self, module: Any) -> None:
        """Enable gradient checkpointing on module if configured."""
        if not self._config.gradient_checkpointing:
            return
        if hasattr(module, "gradient_checkpointing_enable"):
            module.gradient_checkpointing_enable()
            logger.info("Gradient checkpointing enabled via model API")
        else:
            logger.info("Module does not support gradient_checkpointing_enable()")

    def _collect_trainable_params(self, module: Any) -> list[Any]:
        """Collect all trainable parameters from *module* and the geometry probe."""
        params = [p for p in module.parameters() if p.requires_grad]
        if self._geometry_probe is not None and hasattr(self._geometry_probe, "parameters"):
            for p in self._geometry_probe.parameters():
                if p.requires_grad:
                    params.append(p)
        return params

    def save_state_dict(self, path: Path, module: Any | None = None) -> Path:
        """Save full trainer + LoRA adapter + geometry probe state for checkpoint resume."""
        import torch

        target_mod = module if module is not None else self._last_module
        state: dict[str, Any] = {
            "step_count": self._step_count,
            "micro_step": self._micro_step,
            "config": self._config.model_dump(),
        }

        if target_mod is not None:
            lora_state: dict[str, Any] = {}
            for name, child in target_mod.named_modules():
                if _is_lora_adapter(child):
                    lora_a: Any = getattr(child, "lora_A")
                    lora_b: Any = getattr(child, "lora_B")
                    lora_state[f"{name}.lora_A"] = lora_a.data.detach().cpu().clone()
                    lora_state[f"{name}.lora_B"] = lora_b.data.detach().cpu().clone()
            state["lora_state_dict"] = lora_state

        if self._geometry_probe is not None and hasattr(self._geometry_probe, "state_dict"):
            state["geometry_probe_state_dict"] = {
                k: v.detach().cpu().clone()
                for k, v in self._geometry_probe.state_dict().items()
            }
            state["geometry_probe_meta"] = {
                "in_channels": int(getattr(self._geometry_probe, "in_channels", 16)),
                "out_channels": int(getattr(self._geometry_probe, "out_channels", 3)),
            }

        if self._optimizer is not None:
            state["optimizer_state_dict"] = self._optimizer.state_dict()
        if hasattr(self, "_grad_scaler"):
            state["grad_scaler_state_dict"] = self._grad_scaler.state_dict()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, str(out))

        # Log checkpoint save to Traceboard
        probe = get_probe()
        if probe is not None and probe.active:
            probe.log_scalar(
                "train/checkpoint_step",
                float(self._step_count),
                step=self._step_count,
            )

        return out.resolve()

    def load_state_dict(self, path: Path, module: Any) -> int:
        """Restore trainer, LoRA adapter, geometry probe, and optimizer state from checkpoint.

        Returns:
            The step count at which training was saved.
        """
        import torch

        try:
            model_device = next(module.parameters()).device
        except StopIteration:
            model_device = torch.device("cpu")

        state = torch.load(str(path), map_location=model_device, weights_only=True)
        self._step_count = int(state.get("step_count", 0))
        self._micro_step = int(state.get("micro_step", 0))
        self._last_module = module

        # Restore LoRA adapter weights
        lora_state = state.get("lora_state_dict")
        if isinstance(lora_state, dict):
            with torch.no_grad():
                for name, child in module.named_modules():
                    if _is_lora_adapter(child):
                        lora_a: Any = getattr(child, "lora_A")
                        lora_b: Any = getattr(child, "lora_B")
                        key_a = f"{name}.lora_A"
                        key_b = f"{name}.lora_B"
                        if key_a in lora_state:
                            lora_a.copy_(
                                lora_state[key_a].to(
                                    device=lora_a.device, dtype=lora_a.dtype
                                )
                            )
                        if key_b in lora_state:
                            lora_b.copy_(
                                lora_state[key_b].to(
                                    device=lora_b.device, dtype=lora_b.dtype
                                )
                            )

        # Restore geometry probe weights if present
        probe_state = state.get("geometry_probe_state_dict")
        if isinstance(probe_state, dict):
            if self._geometry_probe is None:
                from synapse.training.losses import LatentGeometryProbe

                meta = state.get("geometry_probe_meta", {})
                self._geometry_probe = LatentGeometryProbe(
                    in_channels=int(meta.get("in_channels", 16)),
                    out_channels=int(meta.get("out_channels", 3)),
                ).to(device=model_device)
            self._geometry_probe.load_state_dict(probe_state)
            self._geometry_probe.to(device=model_device)

        if "optimizer_state_dict" in state:
            if self._optimizer is None:
                self._optimizer = self._build_optimizer(module)
            self._optimizer.load_state_dict(state["optimizer_state_dict"])
        if "grad_scaler_state_dict" in state and hasattr(self, "_grad_scaler"):
            self._grad_scaler.load_state_dict(state["grad_scaler_state_dict"])
        return self._step_count

    def flush_gradients(self, module: Any) -> None:
        """Flush and step any remaining accumulated gradients.

        Respects GradScaler when fp16 mixed precision is active.
        """
        accum = max(1, self._config.grad_accum_steps)
        if self._micro_step % accum != 0:
            if self._optimizer is not None:
                trainable_params = self._collect_trainable_params(module)
                if trainable_params:
                    import torch

                    use_scaler = hasattr(self, "_grad_scaler")
                    if use_scaler:
                        self._grad_scaler.unscale_(self._optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                        self._grad_scaler.step(self._optimizer)
                        self._grad_scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                        self._optimizer.step()
                self._optimizer.zero_grad()
            self._micro_step = 0

    def train_step(
        self,
        module: Any,
        batch: dict[str, Any],
        step: int,
    ) -> dict[str, float]:
        """Execute a single training step with full gradient chain.

        For ``sft`` mode, computes flow-matching velocity MSE using
        differentiable ``FlowMatchingLoss``.
        For ``dpo`` mode, computes reference-anchored Diffusion-DPO loss
        using differentiable ``DiffusionDPOLoss``.

        After back-propagation, applies gradient clipping (max norm 1.0)
        to stabilise training, then steps the optimiser on the
        accumulation boundary.

        Args:
            module: The model with LoRA adapters injected.
            batch: Dict with ``"latent"`` (x_1), ``"noise"``
                (x_0).  DPO mode also expects ``"chosen"`` and
                ``"rejected"`` tensors.
            step: Current step index.

        Returns:
            Dict with ``"loss"`` and ``"step"`` values.
        """
        import torch

        if self._config.loss_mode == "grpo":
            raise ContractValidationError(
                "StatelessLoRATrainer.train_step does not execute online 'grpo' trajectories directly.",
                agent_fix_hint="Use FlowGRPOTrainer (or route via 'synapse lora train --mode=grpo' / handle_lora_train).",
            )

        probe = get_probe()
        if probe is not None and probe.active:
            probe.set_step(step)

        self._last_module = module
        # Shallow-copy caller batch so internal mutations (sampled 't',
        # extracted depth/normal, device migration) never freeze future steps.
        work_batch: dict[str, Any] = dict(batch)

        # Mixed precision context — select device_type from actual model device
        model_device = next(module.parameters()).device
        device_type = "cuda" if model_device.type == "cuda" else "cpu"

        # Auto-instantiate LatentGeometryProbe for 5D video latents when
        # normal_loss_weight > 0 and no explicit normal_pred is supplied.
        if (
            self._config.loss_mode == "sft"
            and self._config.normal_loss_weight > 0.0
            and self._geometry_probe is None
            and "normal_pred" not in work_batch
            and "latent" in work_batch
            and hasattr(work_batch["latent"], "ndim")
            and work_batch["latent"].ndim == 5
        ):
            from synapse.training.losses import LatentGeometryProbe

            in_ch = int(work_batch["latent"].shape[1])
            self._geometry_probe = LatentGeometryProbe(
                in_channels=in_ch, out_channels=3
            ).to(device=model_device)
            if self._optimizer is not None:
                self._optimizer.add_param_group(
                    {
                        "params": list(self._geometry_probe.parameters()),
                        "lr": self._config.lr_spatial,
                    }
                )

        if self._optimizer is None:
            self._optimizer = self._build_optimizer(module)

        # Apply cosine LR with warmup
        lr_mult = self._get_lr_multiplier(step)
        for pg in self._optimizer.param_groups:
            if "_base_lr" not in pg:
                pg["_base_lr"] = pg["lr"]
            pg["lr"] = pg["_base_lr"] * lr_mult

        module.train()
        accum = max(1, self._config.grad_accum_steps)
        if self._micro_step % accum == 0:
            self._optimizer.zero_grad()

        autocast_enabled = (
            self._config.mixed_precision in ("fp16", "bf16") and device_type == "cuda"
        )
        amp_dtype = torch.float16 if self._config.mixed_precision == "fp16" else torch.bfloat16

        # GradScaler for fp16 to prevent gradient underflow (device-aware)
        use_scaler = autocast_enabled and self._config.mixed_precision == "fp16"
        if use_scaler and not hasattr(self, "_grad_scaler"):
            grad_scaler_cls = getattr(torch.amp, "GradScaler")
            self._grad_scaler = grad_scaler_cls(device=device_type)

        # Move batch tensors to same device as module
        for k, v in work_batch.items():
            if hasattr(v, "to") and hasattr(v, "device"):
                work_batch[k] = v.to(device=model_device)

        with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=autocast_enabled):
            if self._config.loss_mode == "sft":
                raw_loss = self._sft_step(module, work_batch)
            else:
                raw_loss = self._dpo_step(
                    module,
                    work_batch,
                    beta=self._config.dpo_beta,
                    step=step,
                )

        scaled_loss = raw_loss / float(accum)
        if use_scaler:
            self._grad_scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()
        self._micro_step += 1

        if self._micro_step % accum == 0:
            # Gradient clipping for training stability (including geometry probe)
            trainable_params = self._collect_trainable_params(module)
            if use_scaler:
                self._grad_scaler.unscale_(self._optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                self._grad_scaler.step(self._optimizer)
                self._grad_scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                self._optimizer.step()
            self._optimizer.zero_grad()

        self._step_count = step
        result = {"loss": float(raw_loss.item()), "step": step}

        # Log training scalars to Traceboard
        if probe is not None and probe.active:
            probe.set_step(step)
            probe.log_scalar("train/loss", result["loss"], step=step)
            probe.log_scalar("train/step", float(step), step=step)
            probe.log_scalar("train/lr_multiplier", lr_mult, step=step)
            if self._last_mask_coverage is not None:
                probe.log_scalar("train/mask_coverage", self._last_mask_coverage, step=step)
            if self._config.loss_mode in ("dpo", "mdpo", "local_dpo", "dense_dpo"):
                probe.log_scalar("train/dpo_beta", self._config.dpo_beta, step=step)

        return result

    def export_checkpoint(
        self,
        module: Any,
        path: Path,
    ) -> Path:
        """Export LoRA-only weights to safetensors format with PEFT keys and metadata.

        Args:
            module: Model with LoRA adapters.
            path: Output file path.

        Returns:
            Absolute path to the saved checkpoint file.
        """
        from safetensors.torch import save_file

        lora_state: dict[str, Any] = {}

        for name, child in module.named_modules():
            if _is_lora_adapter(child):
                lora_a: Any = getattr(child, "lora_A")
                lora_b: Any = getattr(child, "lora_B")
                # Export both canonical PEFT keys (.weight) and short keys for compatibility
                lora_state[f"{name}.lora_A.weight"] = lora_a.data.detach().cpu().contiguous()
                lora_state[f"{name}.lora_B.weight"] = lora_b.data.detach().cpu().contiguous()

        metadata = {
            "category": str(self._config.category),
            "rank": str(self._config.rank),
            "alpha": str(self._config.alpha),
            "target_modules": ",".join(self._target_patterns),
            "use_qlora": str(self._config.use_qlora).lower(),
            "mask_aware": str(self._config.mask_aware).lower(),
        }

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        save_file(lora_state, str(out), metadata=metadata)
        return out.resolve()

    # ---------------------------------------------------------------
    # Private loss helpers
    # ---------------------------------------------------------------

    @staticmethod
    def _sample_timesteps(ref_tensor: Any, batch: dict[str, Any]) -> Any:
        """Sample per-item timesteps ``(B, 1, ...)`` or use ``batch['t']``."""
        import torch

        if "t" in batch and batch["t"] is not None:
            t = batch["t"].clone().to(device=ref_tensor.device, dtype=ref_tensor.dtype)
        else:
            bsz = ref_tensor.shape[0] if ref_tensor.ndim >= 1 else 1
            shape = (bsz,) + (1,) * max(0, ref_tensor.ndim - 1)
            t = torch.rand(shape, device=ref_tensor.device, dtype=ref_tensor.dtype)
        while t.ndim < ref_tensor.ndim:
            t = t.unsqueeze(-1)
        return t

    @staticmethod
    def _unwrap_model_output(output: Any) -> Any:
        """Unwrap Diffusers ModelOutput (.sample) or tuple outputs into raw Tensor."""
        if hasattr(output, "sample"):
            return output.sample
        if isinstance(output, tuple) and len(output) > 0:
            return output[0]
        return output

    @staticmethod
    def _normalize_encoder_hidden_states(val: Any) -> Any:
        """Normalize prompt embeddings to 3D ``[B, L, D]`` for DiT cross-attention."""
        if not hasattr(val, "ndim"):
            return val
        normalized = val
        while normalized.ndim < 3:
            normalized = normalized.unsqueeze(0)
        return normalized

    @classmethod
    def _call_module(
        cls,
        module: Any,
        x: Any,
        batch: dict[str, Any],
        is_ref: bool = False,
    ) -> Any:
        """Call module with signature-based argument routing.

        Adapts ``batch["t"]`` to 1D ``[B]`` when the target accepts a
        scalar timestep parameter. Transparently maps ``encoder_hidden_states``
        (with fallback from ``batch["prompt"]``), passes ``return_dict=False``
        and unwraps ``ModelOutput.sample`` / tuple outputs for Diffusers-style
        UNets/DiTs. Only catches ``TypeError`` / ``ValueError`` from optional
        signature mismatch, never hiding required input contract errors.
        """
        import inspect

        _ = is_ref
        target = getattr(module, "forward", module)
        sig = inspect.signature(target)
        kwargs: dict[str, Any] = {}
        first_param = next(iter(sig.parameters), None)
        for param_name, param in sig.parameters.items():
            if param_name == first_param:
                # Primary latent/noisy sample `x` is always passed positionally.
                continue
            if param_name in ("t", "timestep", "timesteps") and "t" in batch:
                t_val = batch["t"]
                # Adapt multi-dim t to 1D [B] for Diffusers compatibility
                if hasattr(t_val, "ndim") and t_val.ndim > 1:
                    t_val = t_val.reshape(t_val.shape[0], -1).mean(dim=-1)
                kwargs[param_name] = t_val
            elif param_name in ("prompt", "caption", "text_embeddings") and "prompt" in batch:
                kwargs[param_name] = batch["prompt"]
            elif param_name == "encoder_hidden_states":
                if "encoder_hidden_states" in batch and batch["encoder_hidden_states"] is not None:
                    kwargs[param_name] = cls._normalize_encoder_hidden_states(
                        batch["encoder_hidden_states"]
                    )
                elif "prompt" in batch and batch["prompt"] is not None:
                    kwargs[param_name] = cls._normalize_encoder_hidden_states(batch["prompt"])
                elif param.default is inspect.Parameter.empty:
                    raise ContractValidationError(
                        "Backbone forward() requires 'encoder_hidden_states', but neither "
                        "'encoder_hidden_states' nor 'prompt' was provided in the training batch.",
                        agent_fix_hint=(
                            "Include 'encoder_hidden_states' or 'prompt' tensors in batch, or build "
                            "batches via prepare_lora_training_batch()."
                        ),
                    )
            elif param_name in ("fgpp_cond", "cond", "conditions") and "fgpp_cond" in batch:
                kwargs[param_name] = batch["fgpp_cond"]
            elif param_name in ("fgpp_cond", "cond", "conditions") and "conditions" in batch:
                kwargs[param_name] = batch["conditions"]
            elif param_name == "return_dict":
                kwargs[param_name] = False

        try:
            return cls._unwrap_model_output(module(x, **kwargs))
        except (ValueError, TypeError) as exc:
            # Only recover when optional kwargs mismatch; never silence internal forward bugs.
            msg = str(exc)
            if kwargs and ("unexpected" in msg.lower() or "got an unexpected keyword" in msg.lower()):
                return cls._unwrap_model_output(module(x))
            raise

    @staticmethod
    def _extract_foreground_mask_for_loss(
        batch: dict[str, Any],
        target_latent: Any,
    ) -> tuple[Any | None, float | None]:
        """Resolve a normalized foreground mask and coverage fraction for masked SFT loss."""
        import torch

        for key in ("mask", "foreground_mask", "sam2_mask"):
            if key in batch and batch[key] is not None:
                m = torch.as_tensor(
                    batch[key], dtype=torch.float32, device=target_latent.device
                ).clamp(0.0, 1.0)
                return m, float(m.mean().item())

        fgpp_raw = batch.get("fgpp_cond")
        if fgpp_raw is None:
            return None, None

        fgpp = torch.as_tensor(
            fgpp_raw, dtype=torch.float32, device=target_latent.device
        )
        if fgpp.ndim == 4:
            fgpp = fgpp.unsqueeze(0)
        if fgpp.ndim != 5:
            return None, None

        if fgpp.shape[-1] == 15:
            raw_mask = (fgpp[..., 14] > 0).float().unsqueeze(1)
        elif fgpp.shape[1] == 7:
            raw_mask = (fgpp[:, 0:1] > 0).float()
        else:
            return None, None

        if raw_mask.shape[2:] != target_latent.shape[2:] and raw_mask.shape[2] >= 4:
            mask_ds = _temporal_compress_and_spatial_ds(
                raw_mask, target_latent.device
            )
            mask_bin = (mask_ds > 0.25).float()
        else:
            mask_bin = raw_mask
        return mask_bin, float(mask_bin.mean().item())

    def _sft_step(
        self,
        module: Any,
        batch: dict[str, Any],
    ) -> Any:
        """Compute flow-matching SFT loss with optional mask-aware weighting, edge, and normal losses."""
        x_1 = batch["latent"]
        x_0 = batch["noise"]
        t = self._sample_timesteps(x_1, batch)
        self._last_sampled_t = t
        # Store sampled t into local work_batch so _call_module can forward it to DiT
        batch["t"] = t
        x_t = (1.0 - t) * x_0 + t * x_1
        v_pred = self._call_module(module, x_t, batch)
        sft_mask: Any | None = None
        if self._config.mask_aware:
            sft_mask, mask_cov = self._extract_foreground_mask_for_loss(batch, x_1)
            self._last_mask_coverage = mask_cov
        else:
            self._last_mask_coverage = None
        loss = self._flow_matching_loss(
            v_pred,
            x_1,
            x_0,
            mask=sft_mask,
            background_weight=self._config.mask_background_weight,
        )

        # Auto-extract depth and normal from fgpp_cond if separate keys missing
        if (
            "fgpp_cond" in batch
            and batch["fgpp_cond"] is not None
            and ("depth" not in batch or "normal" not in batch)
        ):
            self._extract_auxiliary_from_fgpp(batch)

        z_pred: Any | None = None
        # Wire optional EdgePreservingLoss (operates on log-depth for scale invariance)
        if self._config.edge_loss_weight > 0.0:
            depth_key = (
                "depth_latent"
                if "depth_latent" in batch
                else ("depth" if "depth" in batch else None)
            )
            if depth_key is not None:
                import torch as _torch

                z_pred = x_t + v_pred * (1.0 - t)
                depth_val = batch[depth_key]
                # Avoid double log1p when depth is already log-encoded (depth_latent or Wan 7ch)
                if depth_key == "depth_latent" or batch.get("_depth_is_log", False):
                    log_depth = depth_val
                else:
                    log_depth = _torch.log1p(depth_val.clamp(min=0.0))
                loss = loss + self._config.edge_loss_weight * self._edge_preserving_loss(
                    z_pred, log_depth
                )

        # Wire optional NormalReconstructionLoss via LatentGeometryProbe
        if self._config.normal_loss_weight > 0.0:
            norm_key = (
                "normal_gt" if "normal_gt" in batch else ("normal" if "normal" in batch else None)
            )
            if norm_key is not None:
                mask = batch.get("mask")
                # Use LatentGeometryProbe if available, otherwise skip
                # (never directly slice 16ch latent as 3ch normal)
                if hasattr(self, "_geometry_probe") and self._geometry_probe is not None:
                    probe_in = z_pred if z_pred is not None else (x_t + v_pred * (1.0 - t))
                    n_pred = self._geometry_probe(probe_in)
                else:
                    n_pred = batch.get("normal_pred")
                if n_pred is not None:
                    loss = loss + self._config.normal_loss_weight * self._normal_reconstruction_loss(
                        n_pred, batch[norm_key], mask=mask
                    )
                else:
                    logger.debug(
                        "Skipping normal loss: no probe or normal_pred "
                        "(refusing to slice 16ch latent as normal)"
                    )

        return loss

    @staticmethod
    def _extract_auxiliary_from_fgpp(batch: dict[str, Any]) -> None:
        """Extract depth and normal from fgpp_cond — zero CPU round-trip.

        Keeps all extracted tensors on the same device as ``fgpp_cond``
        (no ``.cpu().numpy()`` detour). Handles both 4D and 5D inputs:

        - 4D raw FGPP ``[T, H, W, 15]`` or ``[7, T, H, W]``
        - 5D batched ``[B, T, H, W, 15]`` or ``[B, 7, T, H, W]``

        FGPP raw layout (15-channel):
        - Channel 0: ``CameraLinearDepth.Z``
        - Channels 1-3: ``DirectRadiance.RGB``
        - Channels 4-6: ``WorldNormal.XYZ`` (ground truth normal)

        Wan control layout (7-channel):
        - Channel 0: depth
        - Channels 1-3: normal

        Temporal axis is compressed ``T → τ = (T-1)//4 + 1`` via average
        pooling to match the latent time dimension (Wan 3D causal stride).
        Spatial axes are down-sampled 8× by strided slicing (VAE factor).
        """
        import torch

        fgpp = batch["fgpp_cond"]
        if not isinstance(fgpp, torch.Tensor):
            fgpp = torch.as_tensor(fgpp, dtype=torch.float32)

        # Determine device for all outputs
        dev = fgpp.device

        # Handle 5D batch: [B, ...] -> process first element for shape, but keep batch
        has_batch = False
        if fgpp.ndim == 5:
            has_batch = True
            if fgpp.shape[-1] == 15:
                # [B, T, H, W, 15]
                pass
            elif fgpp.shape[1] == 7:
                # [B, 7, T, H, W]
                pass
        elif fgpp.ndim == 4:
            # Add batch dim for uniform processing
            has_batch = False
            fgpp = fgpp.unsqueeze(0)
        else:
            return  # Unsupported layout

        if fgpp.shape[-1] == 15:
            # Raw FGPP: [B, T, H, W, 15]
            if "depth" not in batch:
                depth = fgpp[..., 0]  # [B, T, H, W]
                depth_ds = _temporal_compress_and_spatial_ds(depth, dev)
                batch["depth"] = depth_ds  # [B, 1, τ, H//8, W//8]
            if "normal" not in batch:
                normal = fgpp[..., 4:7]  # [B, T, H, W, 3]
                normal = normal.permute(0, 4, 1, 2, 3)  # [B, 3, T, H, W]
                normal_ds = _temporal_compress_and_spatial_ds(normal, dev)
                batch["normal"] = normal_ds  # [B, 3, τ, H//8, W//8]
        elif fgpp.shape[-3 if fgpp.ndim == 5 else 0] == 7 or (fgpp.ndim == 5 and fgpp.shape[1] == 7):
            # Wan control: [B, 7, T, H, W] (ch0 is already log-encoded depth in [0, 1])
            if "depth" not in batch:
                depth = fgpp[:, 0:1]  # [B, 1, T, H, W]
                depth_ds = _temporal_compress_and_spatial_ds(depth, dev)
                batch["depth"] = depth_ds
                batch["_depth_is_log"] = True
            if "normal" not in batch:
                normal = fgpp[:, 1:4]  # [B, 3, T, H, W]
                normal_ds = _temporal_compress_and_spatial_ds(normal, dev)
                batch["normal"] = normal_ds

        # Remove batch dim if input was unbatched
        if not has_batch:
            if "depth" in batch and batch["depth"].ndim == 5:
                batch["depth"] = batch["depth"].squeeze(0)
            if "normal" in batch and batch["normal"].ndim == 5:
                batch["normal"] = batch["normal"].squeeze(0)

    def _dpo_step(
        self,
        module: Any,
        batch: dict[str, Any],
        beta: float = 500.0,
        step: int | None = None,
    ) -> Any:
        """Compute reference-anchored Diffusion-DPO / M-DPO / LocalDPO / DenseDPO loss.

        Evaluates the frozen reference backbone by temporarily disabling
        all ``LoRALinear`` adapters under ``torch.no_grad()`` and eval mode,
        ensuring BatchNorm/Dropout do not drift during reference pass.
        """
        import torch

        from synapse.errors import ContractValidationError

        chosen = batch["chosen"]
        rejected = batch["rejected"]
        x_0 = batch["noise"]
        t = self._sample_timesteps(chosen, batch)
        self._last_sampled_t = t
        # Store t into local work_batch so _call_module can forward timesteps to DiT
        batch["t"] = t
        x_t_w = (1.0 - t) * x_0 + t * chosen
        x_t_l = (1.0 - t) * x_0 + t * rejected

        target_w = chosen - x_0
        target_l = rejected - x_0

        mode = self._config.loss_mode
        dpo_mask: Any | None = None
        region_masks: list[Any] | None = None
        segment_weights: Any | None = batch.get("segment_weights")

        if mode in ("mdpo", "local_dpo") or self._config.mask_aware:
            resolved_m, mask_cov = self._extract_foreground_mask_for_loss(batch, chosen)
            if resolved_m is not None:
                dpo_mask = resolved_m
                self._last_mask_coverage = mask_cov
            else:
                self._last_mask_coverage = None
        else:
            self._last_mask_coverage = None

        min_cov = float(self._config.min_roi_coverage)
        max_cov = float(self._config.max_roi_coverage)

        if mode == "mdpo":
            if dpo_mask is None:
                raise ContractValidationError(
                    "loss_mode='mdpo' requires a foreground/defect mask in batch "
                    "('mask', 'foreground_mask', 'sam2_mask', or 'fgpp_cond').",
                    agent_fix_hint="Supply a normalized ROI mask tensor in the training batch.",
                )
            cov = float(dpo_mask.mean().item())
            if cov < min_cov or cov > max_cov:
                raise ContractValidationError(
                    f"Rule R8 M-DPO mask coverage {cov:.4f} outside allowed range "
                    f"[{min_cov:.4f}, {max_cov:.4f}].",
                    agent_fix_hint=(
                        "Adjust defect mask bounds so active fraction stays in [0.01, 0.65]."
                    ),
                )
            self._last_mask_coverage = cov

        if mode == "local_dpo":
            raw_regions = batch.get("region_masks")
            if raw_regions is None:
                if dpo_mask is not None:
                    region_masks = [dpo_mask]
                    dpo_mask = None
                else:
                    raise ContractValidationError(
                        "loss_mode='local_dpo' requires 'region_masks' (or 'mask') in batch.",
                        agent_fix_hint="Provide 'region_masks' from LocalDPOPairConstructor.",
                    )
            else:
                region_masks = [
                    torch.as_tensor(rm, dtype=torch.float32, device=chosen.device).clamp(0.0, 1.0)
                    for rm in raw_regions
                ]
            if not region_masks:
                raise ContractValidationError(
                    "loss_mode='local_dpo' received empty region_masks list.",
                    agent_fix_hint="Provide at least one non-empty region mask.",
                )
            if self._config.max_region_steps is not None:
                region_masks = region_masks[: self._config.max_region_steps]
            union_r = torch.clamp(torch.stack(region_masks, dim=0).amax(dim=0), 0.0, 1.0)
            cov = float(union_r.mean().item())
            if cov < min_cov or cov > max_cov:
                raise ContractValidationError(
                    f"Rule R8 LocalDPO region union coverage {cov:.4f} outside allowed "
                    f"range [{min_cov:.4f}, {max_cov:.4f}].",
                    agent_fix_hint="Ensure region masks union coverage is in [0.01, 0.65].",
                )
            self._last_mask_coverage = cov

        if mode == "dense_dpo" and segment_weights is not None:
            segment_weights = torch.as_tensor(
                segment_weights, dtype=torch.float32, device=chosen.device
            )

        v_theta_w = self._call_module(module, x_t_w, batch)
        v_theta_l = self._call_module(module, x_t_l, batch)

        was_training = module.training
        module.eval()
        try:
            with torch.no_grad(), _disable_lora_adapters(module):
                v_ref_w = self._call_module(module, x_t_w, batch, is_ref=True)
                v_ref_l = self._call_module(module, x_t_l, batch, is_ref=True)
        finally:
            if was_training:
                module.train()

        return self._dpo_loss(
            v_theta_w,
            v_theta_l,
            v_ref_w,
            v_ref_l,
            target_w,
            target_l,
            step=step,
            mask=dpo_mask,
            background_weight=self._config.dpo_background_weight,
            region_masks=region_masks,
            segment_weights=segment_weights,
        )
