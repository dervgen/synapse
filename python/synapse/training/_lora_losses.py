"""Forward-routing, auxiliary FGPP extraction, and SFT/DPO step helpers for LoRA trainer."""

from __future__ import annotations

import inspect
import logging
from typing import Any

from synapse.errors import ContractValidationError
from synapse.training._lora_layers import (
    _disable_lora_adapters,
    _temporal_compress_and_spatial_ds,
)

logger = logging.getLogger(__name__)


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


def _unwrap_model_output(output: Any) -> Any:
    """Unwrap Diffusers ModelOutput (.sample) or tuple outputs into raw Tensor."""
    if hasattr(output, "sample"):
        return output.sample
    if isinstance(output, tuple) and len(output) > 0:
        return output[0]
    return output


def _normalize_encoder_hidden_states(val: Any) -> Any:
    """Normalize prompt embeddings to 3D ``[B, L, D]`` for DiT cross-attention."""
    if not hasattr(val, "ndim"):
        return val
    normalized = val
    while normalized.ndim < 3:
        normalized = normalized.unsqueeze(0)
    return normalized


def _resolve_patch_embed_for_training(module: Any) -> Any | None:
    """Locate Diffusers transformer patch embedding submodule for ControlNeXt injection."""
    for attr in ("patch_embedding", "patch_embed", "pos_embed"):
        sub = getattr(module, attr, None)
        if sub is not None:
            return sub
    return None


def attach_controlnext_stem(
    module: Any,
    *,
    in_channels: int = 7,
    hidden_dim: int | None = None,
    temporal_stride: int = 1,
    spatial_stride_h: int = 1,
    spatial_stride_w: int = 1,
) -> Any:
    """Attach (or reuse) a trainable ``ControlNeXtPatchifyStem`` on *module*.

    Enables Diffusers ``WanTransformer3DModel`` backbones whose ``forward()``
    signature does not accept ``fgpp_cond`` to consume 7-channel FGPP tensors
    with full autograd gradient flow into both ``fgpp_cond`` and stem weights.
    """
    import torch

    from synapse.adapters.wan_diffusers import _build_controlnext_patchify_stem

    existing = getattr(module, "_synapse_controlnext_stem", None)
    if existing is not None and int(getattr(existing, "in_channels", -1)) == int(in_channels):
        return existing

    patch_mod = _resolve_patch_embed_for_training(module)
    if hidden_dim is None:
        if patch_mod is not None and hasattr(patch_mod, "out_channels"):
            hidden_dim = int(patch_mod.out_channels)
        elif patch_mod is not None and hasattr(patch_mod, "weight"):
            hidden_dim = int(patch_mod.weight.shape[0])
        elif hasattr(module, "config") and hasattr(module.config, "num_attention_heads"):
            hidden_dim = int(module.config.num_attention_heads) * int(
                getattr(module.config, "attention_head_dim", 64)
            )
        else:
            hidden_dim = 64

    stem = _build_controlnext_patchify_stem(
        in_channels=int(in_channels),
        hidden_dim=int(hidden_dim),
        temporal_stride=max(1, int(temporal_stride)),
        spatial_stride_h=max(1, int(spatial_stride_h)),
        spatial_stride_w=max(1, int(spatial_stride_w)),
    )
    try:
        ref_p = next(module.parameters())
        stem = stem.to(device=ref_p.device, dtype=torch.float32)
    except (StopIteration, AttributeError):
        pass
    module._synapse_controlnext_stem = stem
    return stem


def _align_control_projection(projected: Any, target: Any) -> Any:
    """Align a 5D ControlNeXt stem output ``[B, C, T, H, W]`` to *target* shape."""
    import torch.nn.functional as torch_f

    if projected.shape == target.shape:
        return projected.to(device=target.device, dtype=target.dtype)
    if projected.ndim == 5 and target.ndim == 5:
        if projected.shape[2:] != target.shape[2:]:
            projected = torch_f.adaptive_avg_pool3d(projected, target.shape[2:])
        if projected.shape[1] != target.shape[1]:
            if projected.shape[1] > target.shape[1]:
                projected = projected[:, : target.shape[1]]
            else:
                pad_c = target.shape[1] - projected.shape[1]
                projected = torch_f.pad(projected, (0, 0, 0, 0, 0, 0, 0, pad_c))
        return projected.to(device=target.device, dtype=target.dtype)
    if projected.ndim == 5 and target.ndim == 3:
        # [B, D, T, H, W] -> [B, L, D] token layout
        tokens = projected.flatten(2).transpose(1, 2)
        if tokens.shape[1] != target.shape[1]:
            tokens = torch_f.interpolate(
                tokens.transpose(1, 2), size=target.shape[1], mode="linear", align_corners=False
            ).transpose(1, 2)
        if tokens.shape[2] > target.shape[2]:
            tokens = tokens[:, :, : target.shape[2]]
        elif tokens.shape[2] < target.shape[2]:
            tokens = torch_f.pad(tokens, (0, target.shape[2] - tokens.shape[2]))
        return tokens.to(device=target.device, dtype=target.dtype)
    return projected.to(device=target.device, dtype=target.dtype)


def _call_module(
    module: Any,
    x: Any,
    batch: dict[str, Any],
    is_ref: bool = False,
) -> Any:
    """Call module with signature-based argument routing and ControlNeXt FGPP hook."""
    _ = is_ref
    target = getattr(module, "forward", module)
    sig = inspect.signature(target)
    kwargs: dict[str, Any] = {}
    first_param = next(iter(sig.parameters), None)
    fgpp_routed_directly = False
    for param_name, param in sig.parameters.items():
        if param_name == first_param:
            continue
        if param_name in ("t", "timestep", "timesteps") and "t" in batch:
            t_val = batch["t"]
            if hasattr(t_val, "ndim") and t_val.ndim > 1:
                t_val = t_val.reshape(t_val.shape[0], -1).mean(dim=-1)
            kwargs[param_name] = t_val
        elif param_name in ("prompt", "caption", "text_embeddings") and "prompt" in batch:
            kwargs[param_name] = batch["prompt"]
        elif param_name == "encoder_hidden_states":
            if "encoder_hidden_states" in batch and batch["encoder_hidden_states"] is not None:
                kwargs[param_name] = _normalize_encoder_hidden_states(
                    batch["encoder_hidden_states"]
                )
            elif "prompt" in batch and batch["prompt"] is not None:
                kwargs[param_name] = _normalize_encoder_hidden_states(batch["prompt"])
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
            fgpp_routed_directly = True
        elif param_name in ("fgpp_cond", "cond", "conditions") and "conditions" in batch:
            kwargs[param_name] = batch["conditions"]
            fgpp_routed_directly = True
        elif param_name == "return_dict":
            kwargs[param_name] = False

    # PR-M94-02: If fgpp_cond is present in batch but backbone forward() does not
    # accept fgpp_cond (e.g. Diffusers WanTransformer3DModel), inject it via a
    # differentiable ControlNeXtPatchifyStem hook on patch_embedding so fgpp_cond
    # is never silently dropped and receives non-zero gradients.
    hook_handle: Any = None
    fgpp_raw = batch.get("fgpp_cond")
    if not fgpp_routed_directly and fgpp_raw is not None:
        patch_mod = _resolve_patch_embed_for_training(module)
        if patch_mod is not None and hasattr(patch_mod, "register_forward_hook"):
            import torch

            fgpp_t = (
                fgpp_raw
                if isinstance(fgpp_raw, torch.Tensor)
                else torch.as_tensor(fgpp_raw, dtype=torch.float32, device=x.device)
            )
            if fgpp_t.ndim == 4:
                fgpp_t = fgpp_t.unsqueeze(0)
            if fgpp_t.ndim == 5:
                in_ch = int(fgpp_t.shape[1])
                stem = attach_controlnext_stem(module, in_channels=in_ch)
                ctrl_scale = float(batch.get("_control_scale", 1.0))

                def _controlnext_hook(_mod: Any, _inp: Any, out: Any) -> Any:
                    stem_param = next(stem.parameters(), None)
                    stem_dtype = stem_param.dtype if stem_param is not None else torch.float32
                    stem_dev = stem_param.device if stem_param is not None else out.device
                    projected = stem(fgpp_t.to(device=stem_dev, dtype=stem_dtype))
                    aligned = _align_control_projection(projected, out)
                    return out + aligned * ctrl_scale

                hook_handle = patch_mod.register_forward_hook(_controlnext_hook)

    try:
        try:
            return _unwrap_model_output(module(x, **kwargs))
        except (ValueError, TypeError) as exc:
            msg = str(exc)
            if kwargs and (
                "unexpected" in msg.lower() or "got an unexpected keyword" in msg.lower()
            ):
                return _unwrap_model_output(module(x))
            raise
    finally:
        if hook_handle is not None:
            hook_handle.remove()


def _extract_foreground_mask_for_loss(
    batch: dict[str, Any],
    target_latent: Any,
) -> tuple[Any | None, float | None]:
    """Resolve a normalized foreground mask and coverage fraction for masked SFT loss."""
    import torch

    for key in ("mask", "foreground_mask", "sam2_mask"):
        if key in batch and batch[key] is not None:
            m = torch.as_tensor(batch[key], dtype=torch.float32, device=target_latent.device).clamp(
                0.0, 1.0
            )
            return m, float(m.mean().item())

    fgpp_raw = batch.get("fgpp_cond")
    if fgpp_raw is None:
        return None, None

    fgpp = torch.as_tensor(fgpp_raw, dtype=torch.float32, device=target_latent.device)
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
        mask_ds = _temporal_compress_and_spatial_ds(raw_mask, target_latent.device)
        mask_bin = (mask_ds > 0.25).float()
    else:
        mask_bin = raw_mask
    return mask_bin, float(mask_bin.mean().item())


def _extract_auxiliary_from_fgpp(batch: dict[str, Any]) -> None:
    """Extract depth and normal from fgpp_cond without CPU round-trips."""
    import torch

    fgpp = batch["fgpp_cond"]
    if not isinstance(fgpp, torch.Tensor):
        fgpp = torch.as_tensor(fgpp, dtype=torch.float32)

    dev = fgpp.device
    has_batch = False
    if fgpp.ndim == 5:
        has_batch = True
    elif fgpp.ndim == 4:
        has_batch = False
        fgpp = fgpp.unsqueeze(0)
    else:
        return

    if fgpp.shape[-1] == 15:
        if "depth" not in batch:
            depth = fgpp[..., 0]
            batch["depth"] = _temporal_compress_and_spatial_ds(depth, dev)
        if "normal" not in batch:
            normal = fgpp[..., 4:7].permute(0, 4, 1, 2, 3)
            batch["normal"] = _temporal_compress_and_spatial_ds(normal, dev)
    elif fgpp.shape[-3 if fgpp.ndim == 5 else 0] == 7 or (fgpp.ndim == 5 and fgpp.shape[1] == 7):
        if "depth" not in batch:
            batch["depth"] = _temporal_compress_and_spatial_ds(fgpp[:, 0:1], dev)
            batch["_depth_is_log"] = True
        if "normal" not in batch:
            batch["normal"] = _temporal_compress_and_spatial_ds(fgpp[:, 1:4], dev)

    if not has_batch:
        if "depth" in batch and batch["depth"].ndim == 5:
            batch["depth"] = batch["depth"].squeeze(0)
        if "normal" in batch and batch["normal"].ndim == 5:
            batch["normal"] = batch["normal"].squeeze(0)


def run_sft_step(trainer: Any, module: Any, batch: dict[str, Any]) -> Any:
    """Compute flow-matching SFT loss for *trainer*.

    Supports two velocity/timestep conventions via ``trainer._config.flow_convention``:
    - ``"wan_diffusers"`` (default, aligned with Diffusers ``WanPipeline`` /
      ``FlowMatchEulerDiscreteScheduler``): ``x_t = (1 - t) * x_data + t * eps``,
      model receives ``t * timestep_scale`` (``[0, 1000]``), target velocity
      ``v = eps - x_data``, denoised estimate ``z_pred = x_t - t * v_pred``.
    - ``"legacy_rectified"``: ``x_t = (1 - t) * eps + t * x_data``, model receives
      ``t in [0, 1]``, target ``v = x_data - eps``, ``z_pred = x_t + (1 - t) * v_pred``.
    """
    x_1 = batch["latent"]
    x_0 = batch["noise"]
    t = trainer._sample_timesteps(x_1, batch)
    trainer._last_sampled_t = t
    conv = getattr(trainer._config, "flow_convention", "wan_diffusers")
    t_scale = float(getattr(trainer._config, "timestep_scale", 1000.0))
    batch["_control_scale"] = float(getattr(trainer._config, "control_scale", 1.0))

    if conv == "wan_diffusers":
        batch["t"] = t * t_scale
        x_t = (1.0 - t) * x_1 + t * x_0
    else:
        batch["t"] = t
        x_t = (1.0 - t) * x_0 + t * x_1

    v_pred = trainer._call_module(module, x_t, batch)
    sft_mask: Any | None = None
    if trainer._config.mask_aware:
        sft_mask, mask_cov = trainer._extract_foreground_mask_for_loss(batch, x_1)
        trainer._last_mask_coverage = mask_cov
    else:
        trainer._last_mask_coverage = None
    loss = trainer._flow_matching_loss(
        v_pred,
        x_1,
        x_0,
        mask=sft_mask,
        background_weight=trainer._config.mask_background_weight,
        velocity_convention=conv,
    )

    if (
        "fgpp_cond" in batch
        and batch["fgpp_cond"] is not None
        and ("depth" not in batch or "normal" not in batch)
    ):
        trainer._extract_auxiliary_from_fgpp(batch)

    def _estimate_clean_latent() -> Any:
        return (x_t - v_pred * t) if conv == "wan_diffusers" else (x_t + v_pred * (1.0 - t))

    z_pred: Any | None = None
    if trainer._config.edge_loss_weight > 0.0:
        depth_key = (
            "depth_latent" if "depth_latent" in batch else ("depth" if "depth" in batch else None)
        )
        if depth_key is not None:
            import torch as _torch

            z_pred = _estimate_clean_latent()
            depth_val = batch[depth_key]
            if depth_key == "depth_latent" or batch.get("_depth_is_log", False):
                log_depth = depth_val
            else:
                log_depth = _torch.log1p(depth_val.clamp(min=0.0))
            loss = loss + trainer._config.edge_loss_weight * trainer._edge_preserving_loss(
                z_pred, log_depth
            )

    if trainer._config.normal_loss_weight > 0.0:
        norm_key = (
            "normal_gt" if "normal_gt" in batch else ("normal" if "normal" in batch else None)
        )
        if norm_key is not None:
            mask = batch.get("mask")
            if hasattr(trainer, "_geometry_probe") and trainer._geometry_probe is not None:
                probe_in = z_pred if z_pred is not None else _estimate_clean_latent()
                n_pred = trainer._geometry_probe(probe_in)
            else:
                n_pred = batch.get("normal_pred")
            if n_pred is not None:
                loss = (
                    loss
                    + trainer._config.normal_loss_weight
                    * trainer._normal_reconstruction_loss(n_pred, batch[norm_key], mask=mask)
                )
            else:
                logger.debug(
                    "Skipping normal loss: no probe or normal_pred "
                    "(refusing to slice 16ch latent as normal)"
                )

    return loss


def run_dpo_step(
    trainer: Any,
    module: Any,
    batch: dict[str, Any],
    beta: float = 500.0,
    step: int | None = None,
) -> Any:
    """Compute reference-anchored Diffusion-DPO / M-DPO / LocalDPO / DenseDPO loss."""
    import torch

    _ = beta
    chosen = batch["chosen"]
    rejected = batch["rejected"]
    x_0 = batch["noise"]
    t = trainer._sample_timesteps(chosen, batch)
    trainer._last_sampled_t = t
    conv = getattr(trainer._config, "flow_convention", "wan_diffusers")
    t_scale = float(getattr(trainer._config, "timestep_scale", 1000.0))
    batch["_control_scale"] = float(getattr(trainer._config, "control_scale", 1.0))

    if conv == "wan_diffusers":
        batch["t"] = t * t_scale
        x_t_w = (1.0 - t) * chosen + t * x_0
        x_t_l = (1.0 - t) * rejected + t * x_0
        target_w = x_0 - chosen
        target_l = x_0 - rejected
    else:
        batch["t"] = t
        x_t_w = (1.0 - t) * x_0 + t * chosen
        x_t_l = (1.0 - t) * x_0 + t * rejected
        target_w = chosen - x_0
        target_l = rejected - x_0

    mode = trainer._config.loss_mode
    dpo_mask: Any | None = None
    region_masks: list[Any] | None = None
    segment_weights: Any | None = batch.get("segment_weights")

    if mode in ("mdpo", "local_dpo") or trainer._config.mask_aware:
        resolved_m, mask_cov = trainer._extract_foreground_mask_for_loss(batch, chosen)
        if resolved_m is not None:
            dpo_mask = resolved_m
            trainer._last_mask_coverage = mask_cov
        else:
            trainer._last_mask_coverage = None
    else:
        trainer._last_mask_coverage = None

    min_cov = float(trainer._config.min_roi_coverage)
    max_cov = float(trainer._config.max_roi_coverage)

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
        trainer._last_mask_coverage = cov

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
        if trainer._config.max_region_steps is not None:
            region_masks = region_masks[: trainer._config.max_region_steps]
        union_r = torch.clamp(torch.stack(region_masks, dim=0).amax(dim=0), 0.0, 1.0)
        cov = float(union_r.mean().item())
        if cov < min_cov or cov > max_cov:
            raise ContractValidationError(
                f"Rule R8 LocalDPO region union coverage {cov:.4f} outside allowed "
                f"range [{min_cov:.4f}, {max_cov:.4f}].",
                agent_fix_hint="Ensure region masks union coverage is in [0.01, 0.65].",
            )
        trainer._last_mask_coverage = cov

    if mode == "dense_dpo" and segment_weights is not None:
        segment_weights = torch.as_tensor(
            segment_weights, dtype=torch.float32, device=chosen.device
        )

    v_theta_w = trainer._call_module(module, x_t_w, batch)
    v_theta_l = trainer._call_module(module, x_t_l, batch)

    was_training = module.training
    module.eval()
    try:
        with torch.no_grad(), _disable_lora_adapters(module):
            v_ref_w = trainer._call_module(module, x_t_w, batch, is_ref=True)
            v_ref_l = trainer._call_module(module, x_t_l, batch, is_ref=True)
    finally:
        if was_training:
            module.train()

    return trainer._dpo_loss(
        v_theta_w,
        v_theta_l,
        v_ref_w,
        v_ref_l,
        target_w,
        target_l,
        step=step,
        mask=dpo_mask,
        background_weight=trainer._config.dpo_background_weight,
        region_masks=region_masks,
        segment_weights=segment_weights,
    )
