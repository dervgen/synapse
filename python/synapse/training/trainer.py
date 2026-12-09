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
from pathlib import Path
from typing import Any

from synapse.errors import ContractValidationError
from synapse.observability import get_probe
from synapse.training._license_guard import assert_commercial_training_license
from synapse.training._lora_layers import (
    LoRATrainConfig as LoRATrainConfig,
)
from synapse.training._lora_layers import (
    _count_total_logical_params as _count_total_logical_params,
)
from synapse.training._lora_layers import (
    _disable_lora_adapters as _disable_lora_adapters,
)
from synapse.training._lora_layers import (
    _get_lora_linear_class as _get_lora_linear_class,
)
from synapse.training._lora_layers import (
    _is_lora_adapter as _is_lora_adapter,
)
from synapse.training._lora_layers import (
    _temporal_compress_and_spatial_ds as _temporal_compress_and_spatial_ds,
)
from synapse.training._lora_losses import (
    _call_module as _helper_call_module,
)
from synapse.training._lora_losses import (
    _extract_auxiliary_from_fgpp as _helper_extract_auxiliary_from_fgpp,
)
from synapse.training._lora_losses import (
    _extract_foreground_mask_for_loss as _helper_extract_foreground_mask_for_loss,
)
from synapse.training._lora_losses import (
    _normalize_encoder_hidden_states as _helper_normalize_encoder_hidden_states,
)
from synapse.training._lora_losses import (
    _sample_timesteps as _helper_sample_timesteps,
)
from synapse.training._lora_losses import (
    _unwrap_model_output as _helper_unwrap_model_output,
)
from synapse.training._lora_losses import (
    run_dpo_step,
    run_sft_step,
)

logger = logging.getLogger(__name__)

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

    def __init__(
        self,
        config: LoRATrainConfig,
        *,
        commercial_only: bool = True,
        require_license_metadata: bool = False,
        license_spdx: str | None = None,
        source_model_id: str | None = None,
    ) -> None:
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

        self._commercial_only = bool(commercial_only)
        self._require_license_metadata = bool(require_license_metadata)
        if license_spdx is not None or source_model_id is not None:
            assert_commercial_training_license(
                license_spdx=license_spdx,
                source_model_id=source_model_id,
                commercial_only=self._commercial_only,
                require_license_metadata=self._require_license_metadata,
                context="StatelessLoRATrainer.__init__",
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
            if "lora_A" in name or "lora_B" in name or "_synapse_controlnext_stem" in name:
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
                    lora_a: Any = child.lora_A
                    lora_b: Any = child.lora_B
                    lora_state[f"{name}.lora_A"] = lora_a.data.detach().cpu().clone()
                    lora_state[f"{name}.lora_B"] = lora_b.data.detach().cpu().clone()
            state["lora_state_dict"] = lora_state

        if self._geometry_probe is not None and hasattr(self._geometry_probe, "state_dict"):
            state["geometry_probe_state_dict"] = {
                k: v.detach().cpu().clone() for k, v in self._geometry_probe.state_dict().items()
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
                        lora_a: Any = child.lora_A
                        lora_b: Any = child.lora_B
                        key_a = f"{name}.lora_A"
                        key_b = f"{name}.lora_B"
                        if key_a in lora_state:
                            lora_a.copy_(
                                lora_state[key_a].to(device=lora_a.device, dtype=lora_a.dtype)
                            )
                        if key_b in lora_state:
                            lora_b.copy_(
                                lora_state[key_b].to(device=lora_b.device, dtype=lora_b.dtype)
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

        raw_meta = batch.get("meta")
        batch_meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
        batch_spdx = (
            batch.get("license_spdx")
            or batch.get("license_id")
            or batch_meta.get("license_spdx")
            or batch_meta.get("license_id")
        )
        batch_source_model = (
            batch.get("source_model_id")
            or batch.get("provenance")
            or batch_meta.get("source_model_id")
            or batch_meta.get("provenance")
        )
        assert_commercial_training_license(
            license_spdx=str(batch_spdx) if batch_spdx is not None else None,
            source_model_id=str(batch_source_model) if batch_source_model is not None else None,
            commercial_only=self._commercial_only,
            require_license_metadata=self._require_license_metadata,
            context=f"StatelessLoRATrainer.train_step(step={step})",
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
            self._geometry_probe = LatentGeometryProbe(in_channels=in_ch, out_channels=3).to(
                device=model_device
            )
            if self._optimizer is not None:
                self._optimizer.add_param_group(
                    {
                        "params": list(self._geometry_probe.parameters()),
                        "lr": self._config.lr_spatial,
                    }
                )

        # Pre-attach ControlNeXt stem before optimizer build when fgpp_cond is
        # supplied for a Diffusers backbone without a native fgpp_cond argument.
        if (
            work_batch.get("fgpp_cond") is not None
            and getattr(module, "_synapse_controlnext_stem", None) is None
        ):
            import inspect as _inspect

            from synapse.training._lora_losses import (
                _resolve_patch_embed_for_training,
                attach_controlnext_stem,
            )

            sig = _inspect.signature(getattr(module, "forward", module))
            if (
                not any(k in sig.parameters for k in ("fgpp_cond", "cond", "conditions"))
                and _resolve_patch_embed_for_training(module) is not None
            ):
                fgpp_val = work_batch["fgpp_cond"]
                fgpp_t = torch.as_tensor(fgpp_val)
                in_ch = int(fgpp_t.shape[1]) if fgpp_t.ndim == 5 else int(fgpp_t.shape[0])
                attach_controlnext_stem(module, in_channels=in_ch)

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
            amp_mod: Any = torch.amp
            self._grad_scaler = amp_mod.GradScaler(device=device_type)

        # Detect base backbone dtype (excluding float32 LoRA/stem params) so
        # fp16/bf16 backbones work cleanly on both CUDA and CPU fp16 simulations.
        base_dtype = torch.float32
        for pname, p in module.named_parameters():
            if (
                p.is_floating_point()
                and "lora_A" not in pname
                and "lora_B" not in pname
                and "_synapse_controlnext_stem" not in pname
            ):
                base_dtype = p.dtype
                break

        # Move batch tensors to same device (and base_dtype for model inputs when not autocasting)
        _model_input_keys = {
            "latent",
            "noise",
            "chosen",
            "rejected",
            "encoder_hidden_states",
            "prompt",
            "t",
        }
        for k, v in work_batch.items():
            if hasattr(v, "to") and hasattr(v, "device"):
                if (
                    not autocast_enabled
                    and k in _model_input_keys
                    and base_dtype in (torch.float16, torch.bfloat16)
                    and getattr(v, "is_floating_point", lambda: False)()
                ):
                    work_batch[k] = v.to(device=model_device, dtype=base_dtype)
                else:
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
                lora_a: Any = child.lora_A
                lora_b: Any = child.lora_B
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
    # Private loss helpers (delegated to _lora_losses)
    # ---------------------------------------------------------------

    @staticmethod
    def _sample_timesteps(ref_tensor: Any, batch: dict[str, Any]) -> Any:
        """Sample per-item timesteps ``(B, 1, ...)`` or use ``batch['t']``."""
        return _helper_sample_timesteps(ref_tensor, batch)

    @staticmethod
    def _unwrap_model_output(output: Any) -> Any:
        """Unwrap Diffusers ModelOutput (.sample) or tuple outputs into raw Tensor."""
        return _helper_unwrap_model_output(output)

    @staticmethod
    def _normalize_encoder_hidden_states(val: Any) -> Any:
        """Normalize prompt embeddings to 3D ``[B, L, D]`` for DiT cross-attention."""
        return _helper_normalize_encoder_hidden_states(val)

    @classmethod
    def _call_module(
        cls,
        module: Any,
        x: Any,
        batch: dict[str, Any],
        is_ref: bool = False,
    ) -> Any:
        """Call module with signature-based argument routing."""
        _ = cls
        return _helper_call_module(module, x, batch, is_ref=is_ref)

    @staticmethod
    def _extract_foreground_mask_for_loss(
        batch: dict[str, Any],
        target_latent: Any,
    ) -> tuple[Any | None, float | None]:
        """Resolve a normalized foreground mask and coverage fraction for masked SFT loss."""
        return _helper_extract_foreground_mask_for_loss(batch, target_latent)

    def _sft_step(self, module: Any, batch: dict[str, Any]) -> Any:
        """Compute flow-matching SFT loss with optional mask-aware weighting, edge, and normal losses."""
        return run_sft_step(self, module, batch)

    @staticmethod
    def _extract_auxiliary_from_fgpp(batch: dict[str, Any]) -> None:
        """Extract depth and normal from fgpp_cond without CPU round-trips."""
        _helper_extract_auxiliary_from_fgpp(batch)

    def _dpo_step(
        self,
        module: Any,
        batch: dict[str, Any],
        beta: float = 500.0,
        step: int | None = None,
    ) -> Any:
        """Compute reference-anchored Diffusion-DPO / M-DPO / LocalDPO / DenseDPO loss."""
        return run_dpo_step(self, module, batch, beta=beta, step=step)
