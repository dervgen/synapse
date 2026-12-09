"""Online 3-phase Flow-GRPO trainer with QLoRA/checkpointing & safe zero-variance handling (SYN-RFC-0070 M67)."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
    EmptyAdvantageGroupError,
)
from synapse.observability import get_probe
from synapse.rl.reward_model import CompositeRewardModel
from synapse.rl.schemas import CompositeRewardBreakdown, CompositeRewardConfig
from synapse.rl.sde_explorer import SDEExplorer, SDEExplorerConfig, SDETrajectory
from synapse.training._license_guard import assert_commercial_training_license
from synapse.training.trainer import _is_lora_adapter

__all__ = [
    "FlowGRPOConfig",
    "FlowGRPOTrainer",
    "GRPOStepResult",
    "WanVaeDecodedCandidateBuilder",
    "infer_default_latent_shape",
    "infer_model_input_dim",
    "run_flow_grpo_training",
]


def infer_default_latent_shape(module: Any) -> tuple[int, ...] | None:
    """Infer a 5D ``(1, C, T, H, W)`` latent shape for video DiT models (e.g. Wan 2.1)."""
    has_patch_embed = any(
        getattr(module, attr, None) is not None
        for attr in ("patch_embedding", "patch_embed", "pos_embed")
    )
    cfg = getattr(module, "config", None)
    in_ch = getattr(cfg, "in_channels", None)
    if not has_patch_embed and not isinstance(in_ch, int):
        return None
    ch = int(in_ch) if isinstance(in_ch, int) and in_ch > 0 else 16
    patch_mod = (
        getattr(module, "patch_embedding", None)
        or getattr(module, "patch_embed", None)
        or getattr(module, "pos_embed", None)
    )
    if patch_mod is not None and hasattr(patch_mod, "in_channels"):
        ch = int(patch_mod.in_channels)
    return (1, ch, 5, 8, 8)


def infer_model_input_dim(module: Any, default: int = 64) -> int:
    """Infer expected latent feature dimension from a mock or pretrained DiT module."""
    explicit_dim = getattr(module, "_dim", None)
    if isinstance(explicit_dim, int) and explicit_dim > 0:
        return explicit_dim
    cfg = getattr(module, "config", None)
    in_ch = getattr(cfg, "in_channels", None)
    if isinstance(in_ch, int) and in_ch > 0:
        return in_ch
    named_mods = getattr(module, "modules", None)
    if callable(named_mods):
        for child in named_mods():
            in_feat = getattr(child, "in_features", None)
            if isinstance(in_feat, int) and in_feat > 0:
                return in_feat
        for child in named_mods():
            child_ch = getattr(child, "in_channels", None)
            if isinstance(child_ch, int) and child_ch > 0:
                return child_ch
    return int(default)


def _normalize_latent_shape(
    latent_shape: Sequence[int] | str | None,
) -> tuple[int, ...] | None:
    """Validate and normalize an explicit latent tensor shape (2D ``[B, D]`` or 5D ``[B, C, T, H, W]``)."""
    if latent_shape is None:
        return None
    raw_items: Sequence[Any]
    if isinstance(latent_shape, str):
        text = latent_shape.strip()
        if not text:
            return None
        if text.startswith("[") or text.startswith("("):
            try:
                parsed = json.loads(text.replace("(", "[").replace(")", "]"))
            except json.JSONDecodeError as exc:
                raise ContractValidationError(
                    f"Invalid latent_shape string {latent_shape!r}: {exc}",
                    agent_fix_hint="Pass e.g. '1,16,5,8,8' or '[1, 16, 5, 8, 8]'.",
                ) from exc
            if not isinstance(parsed, list):
                raise ContractValidationError(
                    f"latent_shape must decode to a list of positive ints, got {type(parsed).__name__}.",
                    agent_fix_hint="Pass e.g. [1, 16, 5, 8, 8] or [1, 64].",
                )
            raw_items = parsed
        else:
            raw_items = [tok.strip() for tok in text.split(",") if tok.strip()]
    else:
        raw_items = latent_shape

    dims: list[int] = []
    for item in raw_items:
        if isinstance(item, bool):
            raise ContractValidationError(
                f"Invalid boolean dimension in latent_shape: {latent_shape!r}",
                agent_fix_hint="Use positive integers for latent_shape dimensions.",
            )
        try:
            d = int(item)
        except (TypeError, ValueError) as exc:
            raise ContractValidationError(
                f"Non-integer dimension {item!r} in latent_shape {latent_shape!r}.",
                agent_fix_hint="Use positive integers, e.g. (1, 16, 5, 8, 8) or (1, 64).",
            ) from exc
        if d < 1:
            raise ContractValidationError(
                f"All latent_shape dimensions must be >= 1, got {d} in {latent_shape!r}.",
                agent_fix_hint="Provide strictly positive dimensions for latent_shape.",
            )
        dims.append(d)

    if len(dims) < 2:
        raise ContractValidationError(
            f"latent_shape must have at least 2 dimensions (e.g. [B, D] or [B, C, T, H, W]), got {tuple(dims)}.",
            agent_fix_hint="Provide a 2D [B, D] or 5D [B, C, T, H, W] shape.",
        )
    return tuple(dims)


def _invoke_candidate_builder(
    candidate_builder: Callable[..., dict[str, Any]],
    traj: SDETrajectory,
    idx: int,
    step: int,
) -> dict[str, Any]:
    """Invoke a 2-arg ``(traj, idx)`` or 3-arg ``(traj, idx, step)`` reward oracle builder."""
    try:
        sig = inspect.signature(candidate_builder)
        positional = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
        if has_varargs or len(positional) >= 3:
            return candidate_builder(traj, idx, step)
        if (
            "step" in sig.parameters
            and sig.parameters["step"].kind == inspect.Parameter.KEYWORD_ONLY
        ):
            return candidate_builder(traj, idx, step=step)
    except (TypeError, ValueError):
        pass
    return candidate_builder(traj, idx)


class FlowGRPOConfig(BaseModel):
    """Configuration for 3-phase decoupled Flow-GRPO online LoRA optimization."""

    group_size: int = Field(default=4, ge=2)
    clip_eps: float = Field(default=0.2, gt=0.0, lt=1.0)
    kl_coef: float = Field(default=0.01, ge=0.0)
    lr: float = Field(default=5e-5, gt=0.0)
    micro_batch_size: int = Field(default=2, ge=1)
    rollout_steps: int = Field(default=6, ge=2)
    sde_noise_level: float = Field(default=0.3, ge=0.0)
    sde_t_clamp_min: float = Field(default=0.02, gt=0.0, le=0.5)
    active_fraction: float = Field(default=1.0, gt=0.0, le=1.0)
    enable_hybrid_sde: bool = False
    min_advantage_std: float = Field(default=1e-6, gt=0.0)
    on_degenerate_group: Literal["skip", "raise"] = "skip"
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    seed: int = 42
    allow_proxy_candidate: bool = False
    latent_shape: tuple[int, ...] | None = None
    mixed_precision: Literal["fp32", "fp16", "bf16"] | None = None
    commercial_only: bool = True
    require_license_metadata: bool = False


@dataclass(frozen=True)
class GRPOStepResult:
    """Telemetry summary produced by one Flow-GRPO optimization step."""

    step: int
    loss: float
    mean_reward: float
    reward_std: float
    layer0_pass_rate: float
    mean_kl: float
    clip_fraction: float
    skipped: bool = False
    skip_reason: str = ""
    rewards: tuple[float, ...] = ()


def _build_default_latent_candidate(
    traj: SDETrajectory,
    idx: int,
    step: int,
) -> dict[str, Any]:
    """Build an honest latent-proxy candidate when no external 3D/renderer oracle is bound.

    Enforces Layer-0 finiteness and non-collapse checks while computing smooth
    magnitude/smoothness proxies so default CLI/Stage Flow-GRPO runs produce
    genuine rollout reward variance and non-zero LoRA weight updates unless
    latent dynamics actually diverge or collapse.
    """
    latent_np = traj.final_latent.detach().cpu().numpy().astype(np.float64, copy=False)
    finite_mask = np.isfinite(latent_np)
    finite_ratio = float(np.mean(finite_mask)) if latent_np.size > 0 else 0.0
    safe_vals = np.where(finite_mask, latent_np, 0.0)
    latent_std = float(np.std(safe_vals)) if safe_vals.size > 1 else 0.0

    if finite_ratio < 1.0:
        return {
            "sample_id": f"grpo_step{step}_m{idx}",
            "metrics": {
                "finite_ratio": finite_ratio,
                "geom_score": 0.0,
                "texture_score": 0.0,
            },
            "evaluation_mode": "latent_finiteness_proxy",
        }

    if latent_std <= 1e-12:
        return {
            "sample_id": f"grpo_step{step}_m{idx}",
            "layer0_passed": False,
            "metrics": {
                "finite_ratio": finite_ratio,
                "geom_score": 0.0,
                "texture_score": 0.0,
            },
            "evaluation_mode": "latent_finiteness_proxy",
        }

    mean_abs = float(np.mean(np.abs(safe_vals)))
    rms = float(np.sqrt(np.mean(safe_vals * safe_vals)))
    rms_err = abs(rms - 1.0)
    geom_score = float(np.clip(1.0 / (1.0 + 0.5 * mean_abs + 0.5 * rms_err), 0.0, 1.0))

    flat = safe_vals.reshape(-1)
    if flat.size >= 2:
        adj_diff = float(np.mean(np.abs(np.diff(flat))))
        texture_score = float(np.clip(1.0 / (1.0 + 0.3 * adj_diff), 0.0, 1.0))
    else:
        texture_score = geom_score

    return {
        "sample_id": f"grpo_step{step}_m{idx}",
        "metrics": {
            "finite_ratio": finite_ratio,
            "geom_score": geom_score,
            "texture_score": texture_score,
        },
        "evaluation_mode": "latent_finiteness_proxy",
    }


class WanVaeDecodedCandidateBuilder:
    """Real candidate builder decoding Wan latents via ``AutoencoderKLWan.decode``.

    Replaces ``latent_finiteness_proxy`` on real Wan 2.1 GPU/CPU pipelines by
    decoding ``traj.final_latent`` into RGB video frames ``[T, H, W, 3]`` and
    scoring real visual non-degeneracy, temporal smoothness, and optional
    FGPP depth-edge alignment.
    """

    def __init__(
        self,
        vae: Any,
        *,
        scaling_factor: float | None = None,
        min_spatial_variance: float = 1e-4,
    ) -> None:
        self.vae = vae
        cfg = getattr(vae, "config", None)
        self.scaling_factor = (
            float(scaling_factor)
            if scaling_factor is not None
            else float(getattr(cfg, "scaling_factor", 1.0) or 1.0)
        )
        self.min_spatial_variance = float(min_spatial_variance)

    def _decode_frames(self, latent: Any) -> np.ndarray:
        """Decode latent ``[B, C, T, H, W]`` into float32 RGB frames ``[T, H, W, 3]`` in ``[0, 1]``."""
        import torch

        z = latent.detach()
        if z.ndim == 4:
            z = z.unsqueeze(0)
        vae_param = None
        if hasattr(self.vae, "parameters"):
            try:
                vae_param = next(self.vae.parameters())
            except StopIteration:
                vae_param = None
        if vae_param is not None:
            z = z.to(device=vae_param.device, dtype=vae_param.dtype)
        z_scaled = z / max(self.scaling_factor, 1e-6)
        with torch.no_grad():
            decoded = self.vae.decode(z_scaled)
        if hasattr(decoded, "sample"):
            decoded = decoded.sample
        elif isinstance(decoded, tuple) and len(decoded) > 0:
            decoded = decoded[0]
        arr = decoded.detach().float().cpu().numpy()
        # Normalize shape to [T, H, W, 3]
        if arr.ndim == 5:
            arr = arr[0]  # [C, T, H, W]
            if arr.shape[0] in (1, 3, 4):
                arr = np.transpose(arr, (1, 2, 3, 0))
        elif arr.ndim == 4:
            if arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
                arr = np.transpose(arr, (1, 2, 3, 0))
        elif arr.ndim == 3:
            arr = arr[np.newaxis, ...]
        if arr.shape[-1] > 3:
            arr = arr[..., :3]
        elif arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        if arr.min() < -0.05:
            arr = (arr + 1.0) * 0.5
        out: np.ndarray = np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)
        return out

    def __call__(
        self,
        traj: SDETrajectory,
        idx: int,
        step: int,
        reference: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        frames = self._decode_frames(traj.final_latent)
        finite_mask = np.isfinite(frames)
        finite_ratio = float(np.mean(finite_mask)) if frames.size > 0 else 0.0
        if finite_ratio < 1.0 or frames.size == 0:
            return {
                "sample_id": f"grpo_vae_step{step}_m{idx}",
                "layer0_passed": False,
                "metrics": {
                    "finite_ratio": finite_ratio,
                    "geom_score": 0.0,
                    "texture_score": 0.0,
                },
                "evaluation_mode": "wan_vae_decoded",
                "decoded_frames_shape": list(frames.shape),
            }

        spatial_var = float(np.mean(np.var(frames.reshape(frames.shape[0], -1, 3), axis=1)))
        non_degenerate = spatial_var > self.min_spatial_variance

        if frames.shape[0] >= 2:
            temp_diff = float(np.mean(np.abs(frames[1:] - frames[:-1])))
            temporal_consistency = float(np.clip(1.0 / (1.0 + 4.0 * temp_diff), 0.0, 1.0))
        else:
            temporal_consistency = 1.0

        # Real spatial gradient sharpness / texture score
        gy = np.abs(np.diff(frames, axis=1)).mean() if frames.shape[1] >= 2 else 0.0
        gx = np.abs(np.diff(frames, axis=2)).mean() if frames.shape[2] >= 2 else 0.0
        grad_energy = float(0.5 * (gx + gy))
        texture_score = float(np.clip(1.0 - abs(grad_energy - 0.12) * 3.0, 0.0, 1.0))

        # Optional real FGPP depth-edge alignment when reference provides fgpp_depth
        geom_score = temporal_consistency
        if reference and reference.get("fgpp_depth") is not None:
            ref_d = np.asarray(reference["fgpp_depth"], dtype=np.float32)
            luma = frames.mean(axis=-1)
            if ref_d.ndim == 2:
                ref_d = np.broadcast_to(ref_d[np.newaxis, ...], luma.shape)
            if ref_d.shape == luma.shape and luma.shape[1] >= 2 and luma.shape[2] >= 2:
                dl_x = np.abs(np.diff(luma, axis=2)).reshape(-1)
                dd_x = np.abs(np.diff(ref_d, axis=2)).reshape(-1)
                denom = float(np.linalg.norm(dl_x) * np.linalg.norm(dd_x)) + 1e-8
                edge_corr = float(np.dot(dl_x, dd_x) / denom)
                geom_score = float(np.clip(0.5 * temporal_consistency + 0.5 * edge_corr, 0.0, 1.0))

        return {
            "sample_id": f"grpo_vae_step{step}_m{idx}",
            "layer0_passed": non_degenerate,
            "metrics": {
                "finite_ratio": finite_ratio,
                "spatial_variance": spatial_var,
                "temporal_consistency": temporal_consistency,
                "geom_score": geom_score,
                "texture_score": texture_score,
            },
            "evaluation_mode": "wan_vae_decoded",
            "decoded_frames_shape": list(frames.shape),
        }


class FlowGRPOTrainer:
    """Decoupled 3-phase Flow-GRPO online trainer (Rollout -> Reward -> Micro-batch Update)."""

    def __init__(
        self,
        config: FlowGRPOConfig | None = None,
        *,
        reward_model: CompositeRewardModel | None = None,
        scheduler: Any | None = None,
        hacking_detector: Any | None = None,
    ) -> None:
        self.config = config or FlowGRPOConfig()
        self.scheduler = scheduler
        self.hacking_detector = hacking_detector
        self.reward_model = reward_model or CompositeRewardModel(
            CompositeRewardConfig(mode="grpo_shaped"),
            scheduler=scheduler,
        )
        self.explorer = SDEExplorer(
            SDEExplorerConfig(
                rollout_steps=self.config.rollout_steps,
                sde_noise_level=self.config.sde_noise_level,
                sde_t_clamp_min=self.config.sde_t_clamp_min,
                active_fraction=self.config.active_fraction,
                enable_hybrid_sde=self.config.enable_hybrid_sde,
                seed=self.config.seed,
            )
        )
        self._optimizer: Any = None
        self._step_count: int = 0
        self._last_module: Any = None

    @staticmethod
    def _collect_trainable_params(module: Any) -> list[Any]:
        return [p for p in module.parameters() if getattr(p, "requires_grad", False)]

    def _ensure_optimizer(self, module: Any) -> Any:
        import torch

        if self._optimizer is not None and self._last_module is module:
            return self._optimizer
        params = self._collect_trainable_params(module)
        self._optimizer = torch.optim.AdamW(params, lr=float(self.config.lr))
        self._last_module = module
        return self._optimizer

    def collect_rollouts(
        self,
        module: Any,
        base_noise: Any,
        condition_batch: dict[str, Any] | None = None,
        *,
        step: int = 0,
    ) -> list[SDETrajectory]:
        """Phase 1: Collect ``group_size`` detached SDE trajectories sharing conditions."""
        if condition_batch is not None:
            assert_commercial_training_license(
                license_spdx=str(
                    condition_batch.get("license_id") or condition_batch.get("license_spdx") or ""
                )
                or None,
                source_model_id=str(
                    condition_batch.get("provenance")
                    or condition_batch.get("source_model_id")
                    or ""
                )
                or None,
                commercial_only=self.config.commercial_only,
                require_license_metadata=self.config.require_license_metadata,
                target_model_family=str(condition_batch.get("target_model_family") or "") or None,
                context=f"FlowGRPOTrainer.collect_rollouts(step={step})",
            )
        return self.explorer.rollout_group(
            module,
            base_noise,
            condition_batch=condition_batch,
            group_size=int(self.config.group_size),
            step_seed=int(step),
        )

    def score_and_normalize_advantages(
        self,
        trajectories: list[SDETrajectory],
        *,
        candidate_builder: Callable[..., dict[str, Any]] | None = None,
        reference: dict[str, Any] | None = None,
        step: int = 0,
        update_scheduler: bool = True,
        allow_proxy_candidate: bool | None = None,
    ) -> tuple[np.ndarray, list[CompositeRewardBreakdown], float, float]:
        """Phase 2: Score rollouts via CompositeRewardModel and compute normalized advantages."""
        if not trajectories:
            raise EmptyAdvantageGroupError(
                f"Flow-GRPO step {step} received an empty rollout group.",
                agent_fix_hint="Ensure group_size >= 2 and rollout collection returned trajectories.",
            )

        effective_allow_proxy = (
            self.config.allow_proxy_candidate
            if allow_proxy_candidate is None
            else bool(allow_proxy_candidate)
        )
        if candidate_builder is None and not effective_allow_proxy:
            raise ContractValidationError(
                "Flow-GRPO requires an external physical/render candidate_builder (reward oracle) "
                "when allow_proxy_candidate=False (NEG-M88-07).",
                agent_fix_hint=(
                    "Bind a real render/physics candidate_builder callback to FlowGRPOTrainer / "
                    "run_flow_grpo_training(), or explicitly set allow_proxy_candidate=True "
                    "for offline CPU unit tests."
                ),
            )

        if reference is not None:
            assert_commercial_training_license(
                license_spdx=str(reference.get("license_id") or reference.get("license_spdx") or "")
                or None,
                source_model_id=str(
                    reference.get("provenance") or reference.get("source_model_id") or ""
                )
                or None,
                commercial_only=self.config.commercial_only,
                require_license_metadata=self.config.require_license_metadata,
                target_model_family=str(reference.get("target_model_family") or "") or None,
                context=f"FlowGRPOTrainer.score(step={step}, reference)",
            )
        breakdowns: list[CompositeRewardBreakdown] = []
        active_weights = self.scheduler.get_weights() if self.scheduler is not None else None
        for idx, traj in enumerate(trajectories):
            if candidate_builder is not None:
                cand = _invoke_candidate_builder(candidate_builder, traj, idx, step)
            else:
                cand = _build_default_latent_candidate(traj, idx, step)
            assert_commercial_training_license(
                license_spdx=str(cand.get("license_id") or cand.get("license_spdx") or "") or None,
                source_model_id=str(cand.get("provenance") or cand.get("source_model_id") or "")
                or None,
                commercial_only=self.config.commercial_only,
                require_license_metadata=self.config.require_license_metadata,
                target_model_family=str(cand.get("target_model_family") or "") or None,
                context=f"FlowGRPOTrainer.score(step={step}, idx={idx})",
            )
            bd = self.reward_model.evaluate(
                cand, reference=reference, weights=active_weights, step=step
            )
            breakdowns.append(bd)

        rewards = np.asarray([bd.total_reward for bd in breakdowns], dtype=np.float64)
        mean_r = float(np.mean(rewards))
        std_r = float(np.std(rewards))
        l0_rate = float(np.mean([1.0 if bd.layer0_passed else 0.0 for bd in breakdowns]))

        if update_scheduler and self.scheduler is not None and hasattr(self.scheduler, "update"):
            self.scheduler.update(l0_rate, step=step)

        if std_r < float(self.config.min_advantage_std):
            return rewards, breakdowns, mean_r, std_r

        advantages = (rewards - mean_r) / max(std_r, 1e-8)
        return advantages, breakdowns, mean_r, std_r

    def train_step(
        self,
        module: Any,
        base_noise: Any,
        condition_batch: dict[str, Any] | None = None,
        *,
        candidate_builder: Callable[..., dict[str, Any]] | None = None,
        reference: dict[str, Any] | None = None,
        step: int | None = None,
        update_scheduler: bool = True,
        observe_hacking: bool = True,
        allow_proxy_candidate: bool | None = None,
    ) -> GRPOStepResult:
        """Execute full 3-phase Flow-GRPO iteration."""
        import torch

        effective_allow_proxy = (
            self.config.allow_proxy_candidate
            if allow_proxy_candidate is None
            else bool(allow_proxy_candidate)
        )
        if candidate_builder is None and not effective_allow_proxy:
            raise ContractValidationError(
                "Flow-GRPO train_step requires an external candidate_builder (reward oracle) "
                "when allow_proxy_candidate=False (NEG-M88-07).",
                agent_fix_hint=(
                    "Pass a real candidate_builder callback or set allow_proxy_candidate=True."
                ),
            )

        cur_step = self._step_count if step is None else int(step)
        trajectories = self.collect_rollouts(
            module, base_noise, condition_batch=condition_batch, step=cur_step
        )

        advantages_or_rewards, breakdowns, mean_r, std_r = self.score_and_normalize_advantages(
            trajectories,
            candidate_builder=candidate_builder,
            reference=reference,
            step=cur_step,
            update_scheduler=update_scheduler,
            allow_proxy_candidate=effective_allow_proxy,
        )
        raw_rewards = tuple(float(bd.total_reward) for bd in breakdowns)
        l0_rate = float(np.mean([1.0 if bd.layer0_passed else 0.0 for bd in breakdowns]))

        # PR-FIX-07: All-L0-fail hard guard — if every candidate in the group
        # failed the topological hard gate, skip/raise BEFORE std_r variance check.
        # grpo_shaped would otherwise produce non-zero variance from graduated
        # penalties (-0.9 vs -0.7), masking total L0 failure.
        if l0_rate == 0.0:
            if self.config.on_degenerate_group == "raise":
                raise EmptyAdvantageGroupError(
                    f"Flow-GRPO step {cur_step}: ALL candidates failed Layer-0 "
                    f"topological gate (l0_rate=0.0).",
                    agent_fix_hint=("Check candidate geometry quality or relax L0 thresholds."),
                )
            self._step_count = cur_step + 1
            return GRPOStepResult(
                step=cur_step,
                loss=0.0,
                mean_reward=mean_r,
                reward_std=std_r,
                layer0_pass_rate=0.0,
                mean_kl=0.0,
                clip_fraction=0.0,
                skipped=True,
                skip_reason="all_candidates_failed_layer0",
                rewards=raw_rewards,
            )

        # Zero-variance degenerate group guard (safe skip vs ExitCode 61)
        if std_r < float(self.config.min_advantage_std):
            if self.config.on_degenerate_group == "raise":
                raise EmptyAdvantageGroupError(
                    f"Flow-GRPO step {cur_step}: zero reward variance (std={std_r:.2e}).",
                    agent_fix_hint=(
                        "Increase sde_noise_level / group_size or set on_degenerate_group='skip'."
                    ),
                )
            self._step_count = cur_step + 1
            return GRPOStepResult(
                step=cur_step,
                loss=0.0,
                mean_reward=mean_r,
                reward_std=std_r,
                layer0_pass_rate=l0_rate,
                mean_kl=0.0,
                clip_fraction=0.0,
                skipped=True,
                skip_reason="zero_advantage_variance",
                rewards=raw_rewards,
            )

        advantages = advantages_or_rewards
        opt = self._ensure_optimizer(module)
        opt.zero_grad()

        # Collect active SDE transition pairs (traj_idx, transition, advantage)
        update_items: list[tuple[Any, float]] = []
        for g_idx, traj in enumerate(trajectories):
            adv_i = float(advantages[g_idx])
            for tr in traj.transitions:
                if tr.is_sde_step and tr.sigma_step > 1e-12:
                    update_items.append((tr, adv_i))

        if not update_items:
            self._step_count = cur_step + 1
            return GRPOStepResult(
                step=cur_step,
                loss=0.0,
                mean_reward=mean_r,
                reward_std=std_r,
                layer0_pass_rate=l0_rate,
                mean_kl=0.0,
                clip_fraction=0.0,
                skipped=True,
                skip_reason="no_sde_transitions",
                rewards=raw_rewards,
            )

        module.train()
        eps = float(self.config.clip_eps)
        kl_coef = float(self.config.kl_coef)
        mb_size = max(1, int(self.config.micro_batch_size))
        total_items = len(update_items)
        total_loss_val = 0.0
        kl_vals: list[float] = []
        clipped_count = 0

        # Resolve mixed-precision GradScaler for real CUDA fp16 backbones
        mod_dev, mod_dtype = self.explorer._resolve_module_device_and_dtype(module, base_noise)
        device_type = "cuda" if getattr(mod_dev, "type", "cpu") == "cuda" else "cpu"
        eff_mp = self.config.mixed_precision
        if eff_mp is None:
            if mod_dtype == torch.float16:
                eff_mp = "fp16"
            elif mod_dtype == torch.bfloat16:
                eff_mp = "bf16"
            else:
                eff_mp = "fp32"
        use_scaler = device_type == "cuda" and eff_mp == "fp16"
        if use_scaler and not hasattr(self, "_grad_scaler"):
            amp_mod: Any = torch.amp
            self._grad_scaler = amp_mod.GradScaler(device=device_type)

        for start in range(0, total_items, mb_size):
            chunk = update_items[start : start + mb_size]
            chunk_losses = []
            for tr, adv_i in chunk:
                lp_new, kl = self.explorer.evaluate_transition(module, tr)
                log_ratio = torch.clamp(lp_new - tr.log_prob_old, min=-20.0, max=20.0)
                ratio = torch.exp(log_ratio)
                clipped = torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
                adv_t = torch.full_like(ratio, adv_i)
                surr1 = ratio * adv_t
                surr2 = clipped * adv_t
                loss_step = -torch.min(surr1, surr2) + kl_coef * kl
                chunk_losses.append(torch.mean(loss_step))
                kl_vals.append(float(torch.mean(kl).item()))
                if float(torch.max(torch.abs(ratio - 1.0)).item()) > eps:
                    clipped_count += 1

            # Scale loss proportionally to chunk size across full batch accumulation
            mb_loss_t = torch.stack(chunk_losses).sum() / float(total_items)
            mb_loss: Any = mb_loss_t
            if use_scaler:
                self._grad_scaler.scale(mb_loss).backward()
            else:
                mb_loss.backward()
            total_loss_val += float(mb_loss_t.item())

        trainable = self._collect_trainable_params(module)
        if trainable:
            if use_scaler:
                self._grad_scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=float(self.config.max_grad_norm))
                self._grad_scaler.step(opt)
                self._grad_scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=float(self.config.max_grad_norm))
                opt.step()
            opt.zero_grad()

        mean_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
        clip_frac = float(clipped_count / max(total_items, 1))

        # Wire 4-signal hacking detector after update telemetry computed
        if observe_hacking and self.hacking_detector is not None:
            mean_neural = float(np.mean([bd.layer3_neural for bd in breakdowns]))
            mean_phys_geom = float(
                np.mean([0.5 * (bd.layer1_geom + bd.layer2_physics) for bd in breakdowns])
            )
            self.hacking_detector.observe(
                step=cur_step,
                group_rewards=list(raw_rewards),
                neural_score=mean_neural,
                phys_geom_score=mean_phys_geom,
                layer0_pass_rate=l0_rate,
                kl_divergence=mean_kl,
                scheduler=self.scheduler,
            )

        self._step_count = cur_step + 1

        probe = get_probe()
        if probe is not None and probe.active:
            probe.log_scalar("rl/grpo_loss", total_loss_val, step=cur_step)
            probe.log_scalar("rl/grpo_mean_reward", mean_r, step=cur_step)
            probe.log_scalar("rl/grpo_reward_std", std_r, step=cur_step)
            probe.log_scalar("rl/grpo_kl", mean_kl, step=cur_step)
            probe.log_scalar("rl/grpo_clip_frac", clip_frac, step=cur_step)

        return GRPOStepResult(
            step=cur_step,
            loss=total_loss_val,
            mean_reward=mean_r,
            reward_std=std_r,
            layer0_pass_rate=l0_rate,
            mean_kl=mean_kl,
            clip_fraction=clip_frac,
            skipped=False,
            rewards=raw_rewards,
        )

    def run_steps(
        self,
        module: Any,
        *,
        steps: int,
        base_noise: Any | None = None,
        latent_shape: Sequence[int] | None = None,
        condition_batch: dict[str, Any] | None = None,
        candidate_builder: Callable[..., dict[str, Any]] | None = None,
        reference: dict[str, Any] | None = None,
        step_start: int = 0,
        allow_proxy_candidate: bool | None = None,
    ) -> list[GRPOStepResult]:
        """Run *steps* consecutive Flow-GRPO optimization iterations and collect telemetry.

        Supports both 5D ``[B, C, T, H, W]`` Wan DiT tensors (via ``latent_shape`` or
        ``base_noise``) and 2D ``[B, D]`` unit-test tensors.
        """
        import torch

        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")

        effective_allow_proxy = (
            self.config.allow_proxy_candidate
            if allow_proxy_candidate is None
            else bool(allow_proxy_candidate)
        )
        if candidate_builder is None and not effective_allow_proxy:
            raise ContractValidationError(
                "Flow-GRPO run_steps requires an external candidate_builder (reward oracle) "
                "when allow_proxy_candidate=False (NEG-M88-07).",
                agent_fix_hint=(
                    "Pass candidate_builder=<callable> or explicitly allow_proxy_candidate=True."
                ),
            )

        resolved_shape = _normalize_latent_shape(
            latent_shape if latent_shape is not None else self.config.latent_shape
        )
        if resolved_shape is None and base_noise is None:
            resolved_shape = infer_default_latent_shape(module)
        dim = infer_model_input_dim(module)
        param_iter = getattr(module, "parameters", None)
        first_param = next(iter(param_iter()), None) if callable(param_iter) else None
        device = getattr(first_param, "device", "cpu")

        results: list[GRPOStepResult] = []
        for idx in range(steps):
            if base_noise is not None:
                noise = base_noise
            elif resolved_shape is not None:
                noise = torch.randn(*resolved_shape, device=device)
            else:
                noise = torch.randn(1, dim, device=device)
            results.append(
                self.train_step(
                    module,
                    noise,
                    condition_batch=condition_batch,
                    candidate_builder=candidate_builder,
                    reference=reference,
                    step=step_start + idx,
                    allow_proxy_candidate=effective_allow_proxy,
                )
            )
        return results

    def save_state_dict(self, path: Path, module: Any | None = None) -> Path:
        """Persist Flow-GRPO trainer, LoRA/QLoRA weights, optimizer, and scheduler state."""
        import torch

        target_mod = module if module is not None else self._last_module
        state: dict[str, Any] = {
            "step_count": self._step_count,
            "config": self.config.model_dump(),
        }
        if target_mod is not None:
            adapter_state: dict[str, Any] = {}
            for name, child in target_mod.named_modules():
                if _is_lora_adapter(child):
                    for attr in ("lora_A", "lora_B"):
                        param = getattr(child, attr, None)
                        if param is not None and hasattr(param, "data"):
                            adapter_state[f"{name}.{attr}"] = param.data.detach().cpu().clone()
            state["lora_state_dict"] = adapter_state
        if self._optimizer is not None:
            state["optimizer_state_dict"] = self._optimizer.state_dict()
        if self.scheduler is not None and hasattr(self.scheduler, "state_dict"):
            state["scheduler_state_dict"] = self.scheduler.state_dict()
        if self.hacking_detector is not None and hasattr(self.hacking_detector, "state_dict"):
            state["hacking_detector_state_dict"] = self.hacking_detector.state_dict()

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, str(out))
        return out.resolve()

    def load_state_dict(self, path: Path, module: Any) -> int:
        """Restore Flow-GRPO checkpoint cleanly across LoRA and QLoRA adapters."""
        import torch

        try:
            dev = next(module.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")

        state = torch.load(str(path), map_location=dev, weights_only=True)
        self._step_count = int(state.get("step_count", 0))
        self._last_module = module

        adapter_state = state.get("lora_state_dict")
        if isinstance(adapter_state, dict):
            with torch.no_grad():
                for name, child in module.named_modules():
                    if _is_lora_adapter(child):
                        for attr in ("lora_A", "lora_B"):
                            key = f"{name}.{attr}"
                            param = getattr(child, attr, None)
                            if param is not None and key in adapter_state:
                                param.copy_(
                                    adapter_state[key].to(device=param.device, dtype=param.dtype)
                                )

        if "optimizer_state_dict" in state:
            opt = self._ensure_optimizer(module)
            opt.load_state_dict(state["optimizer_state_dict"])

        if (
            self.scheduler is not None
            and hasattr(self.scheduler, "load_state_dict")
            and "scheduler_state_dict" in state
        ):
            self.scheduler.load_state_dict(state["scheduler_state_dict"])

        if (
            self.hacking_detector is not None
            and hasattr(self.hacking_detector, "load_state_dict")
            and "hacking_detector_state_dict" in state
        ):
            self.hacking_detector.load_state_dict(state["hacking_detector_state_dict"])

        return self._step_count


def run_flow_grpo_training(
    *,
    category: str = "motion",
    rank: int = 4,
    steps: int = 2,
    group_size: int = 2,
    rollout_steps: int = 2,
    clip_eps: float = 0.2,
    kl_coef: float = 0.01,
    lr: float = 5e-5,
    seed: int = 42,
    base_model: str | Path | None = None,
    mock_backbone: bool = False,
    model_dim: int = 64,
    enable_hacking_guard: bool = True,
    enable_gradient_checkpointing: bool = False,
    output_dir: str | Path = "output/rl_grpo",
    lora_config: Any | None = None,
    model: Any | None = None,
    backbone_kind: str | None = None,
    lora_trainer: Any | None = None,
    explicit_targets: list[str] | None = None,
    fail_on_all_skipped: bool = True,
    candidate_builder: Callable[..., Any] | None = None,
    reward_oracle: Callable[..., Any] | None = None,
    allow_proxy_candidate: bool = False,
    latent_shape: tuple[int, ...] | Sequence[int] | None = None,
    base_noise: Any | None = None,
    condition_batch: dict[str, Any] | None = None,
    reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified Flow-GRPO online LoRA training runner shared by CLI and RFC-0039 stages.

    Handles lazy PyTorch validation, config parsing, backbone resolution, LoRA
    injection/freezing, SelfPacedRewardScheduler + RewardHackingDetector wiring,
    multi-step GRPO rollout updates across 5D ``[B, C, T, H, W]`` or 2D ``[B, D]``
    latents with an external physical/render reward oracle, fail-closed proxy &
    all-skip protection, and safetensors checkpoint export.
    """
    if candidate_builder is not None and reward_oracle is not None:
        raise ContractValidationError(
            "Specify only one of 'candidate_builder' or 'reward_oracle', not both.",
            agent_fix_hint="Pass either candidate_builder or reward_oracle to run_flow_grpo_training().",
        )
    effective_candidate_builder = (
        candidate_builder if candidate_builder is not None else reward_oracle
    )
    if effective_candidate_builder is None and not allow_proxy_candidate:
        raise ContractValidationError(
            "run_flow_grpo_training() requires an external physical/render candidate_builder "
            "(or reward_oracle) when allow_proxy_candidate=False (NEG-M88-07).",
            agent_fix_hint=(
                "Pass candidate_builder=<callable> / reward_oracle=<callable>, or set "
                "allow_proxy_candidate=True explicitly for unit testing."
            ),
        )

    resolved_latent_shape = _normalize_latent_shape(latent_shape)

    try:
        import torch  # noqa: F401
    except ImportError as err:
        raise BackendUnavailableError(
            "PyTorch is required for Flow-GRPO online training.",
            agent_fix_hint="Install torch via 'pip install torch'.",
        ) from err

    from synapse.rl.hacking_detector import RewardHackingDetector
    from synapse.rl.reward_scheduler import SelfPacedRewardScheduler
    from synapse.training.backbone import resolve_target_modules, resolve_training_backbone
    from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer

    if int(steps) < 1:
        raise ContractValidationError(
            f"Flow-GRPO training requires steps >= 1, got {steps}.",
            agent_fix_hint="Pass steps >= 1.",
        )

    try:
        resolved_lora_cfg = lora_config or LoRATrainConfig(
            category=category,  # type: ignore[arg-type]
            rank=int(rank),
            max_steps=int(steps),
            loss_mode="grpo",
            lr_spatial=float(lr),
        )
        grpo_cfg = FlowGRPOConfig(
            group_size=max(2, int(group_size)),
            rollout_steps=max(2, int(rollout_steps)),
            clip_eps=float(clip_eps),
            kl_coef=float(kl_coef),
            lr=float(resolved_lora_cfg.lr_spatial if lora_config is not None else lr),
            seed=int(seed),
            allow_proxy_candidate=bool(allow_proxy_candidate),
            latent_shape=resolved_latent_shape,
        )
    except Exception as exc:
        raise ContractValidationError(
            f"Invalid RL/LoRA training configuration: {exc}",
            agent_fix_hint="Fix parameters to match LoRATrainConfig / FlowGRPOConfig schemas.",
        ) from exc

    resolved_model = model
    resolved_backbone_kind = backbone_kind or "real"
    if resolved_model is None:
        resolved_model, resolved_backbone_kind = resolve_training_backbone(
            base_model_path=base_model,
            mock_backbone=bool(mock_backbone),
            model_dim=int(model_dim),
        )

    resolved_trainer = lora_trainer
    if resolved_trainer is None:
        resolved_trainer = StatelessLoRATrainer(resolved_lora_cfg)
        targets = resolve_target_modules(
            resolved_model,
            resolved_lora_cfg.category,
            explicit_targets=explicit_targets,
        )
        resolved_trainer.inject_lora(resolved_model, targets)
        resolved_trainer.freeze_backbone(resolved_model)
        if enable_gradient_checkpointing:
            resolved_trainer.enable_gradient_checkpointing(resolved_model)

    scheduler = SelfPacedRewardScheduler()
    hacking_guard = RewardHackingDetector() if enable_hacking_guard else None
    grpo = FlowGRPOTrainer(grpo_cfg, scheduler=scheduler, hacking_detector=hacking_guard)
    step_results = grpo.run_steps(
        resolved_model,
        steps=int(steps),
        base_noise=base_noise,
        latent_shape=resolved_latent_shape,
        condition_batch=condition_batch,
        candidate_builder=effective_candidate_builder,
        reference=reference,
        allow_proxy_candidate=bool(allow_proxy_candidate),
    )
    skipped = sum(1 for r in step_results if r.skipped)
    if fail_on_all_skipped and skipped == len(step_results):
        raise EmptyAdvantageGroupError(
            f"All {len(step_results)} Flow-GRPO steps skipped without updating weights.",
            agent_fix_hint="Check rollout SDE noise level, group_size, or candidate scorer.",
        )

    last_res = step_results[-1]
    resolved_trainer.flush_gradients(resolved_model)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = resolved_trainer.export_checkpoint(
        resolved_model, out_dir / "adapter_model.safetensors"
    )

    return {
        "output_dir": str(out_dir),
        "weights_path": str(weights_path),
        "steps_completed": len(step_results),
        "skipped_steps": skipped,
        "final_loss": float(last_res.loss),
        "mean_reward": float(last_res.mean_reward),
        "mean_kl": float(last_res.mean_kl),
        "curriculum_phase": scheduler.current_phase.value,
        "scheduler_weights": scheduler.get_weights(),
        "backbone_kind": resolved_backbone_kind,
        "mock_backbone": resolved_backbone_kind == "mock",
        "latent_shape": list(resolved_latent_shape) if resolved_latent_shape is not None else None,
        "used_proxy_candidate": effective_candidate_builder is None,
        "lora_config": resolved_lora_cfg.model_dump(),
    }
