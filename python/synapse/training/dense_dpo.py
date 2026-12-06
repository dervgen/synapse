"""DenseDPO temporal mid-step alignment and segment polarity weighting (SYN-RFC-0070 M65).

Implements PR-RL02 temporal trajectory alignment (``t: 0 -> 1`` flow-matching
convention with mid-trajectory branching ``t_align in [0.3, 0.6]``), segment-level
preference polarities in ``{-1, 0, +1}``, and Rule R7 static-motion stratification
penalties to prevent frozen/low-motion generations from receiving inflated rewards.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, Field, model_validator

from synapse.observability import get_probe

__all__ = [
    "DenseDPOAlignedPair",
    "DenseDPOAligner",
    "DenseDPOConfig",
]


class DenseDPOConfig(BaseModel):
    """Configuration for DenseDPO temporal alignment and R7 static penalty."""

    t_align_min: float = Field(default=0.3, ge=0.0, le=1.0)
    t_align_max: float = Field(default=0.6, ge=0.0, le=1.0)
    num_segments: int = Field(default=4, ge=1)
    segment_frames: int = Field(default=8, ge=1)
    motion_amplitude_floor: float = Field(default=0.005, ge=0.0)
    static_motion_ratio_threshold: float = Field(default=0.25, gt=0.0, le=1.0)
    static_penalty_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    score_tie_epsilon: float = Field(default=0.02, ge=0.0)

    @model_validator(mode="after")
    def _validate_t_range(self) -> DenseDPOConfig:
        if self.t_align_min > self.t_align_max:
            raise ValueError(
                f"t_align_min ({self.t_align_min}) must be <= t_align_max ({self.t_align_max})."
            )
        return self


@dataclass(frozen=True)
class DenseDPOAlignedPair:
    """Mid-step aligned trajectory pair under rectified flow ``t: 0 -> 1``."""

    xt_chosen: np.ndarray
    xt_rejected: np.ndarray
    target_chosen: np.ndarray
    target_rejected: np.ndarray
    noise: np.ndarray
    t_align: float
    latent_prefix_len: int


def _estimate_frame_motion_magnitudes(
    frames: np.ndarray,
    flow: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate per-transition motion magnitude in [0, inf) for frame sequence."""
    if flow is not None:
        fl = np.asarray(flow, dtype=np.float64)
        # Expect [T, H, W, 2] or [T, 2, H, W] or [T, ...]
        if fl.ndim >= 2:
            axes = tuple(range(1, fl.ndim))
            return np.mean(np.abs(fl), axis=axes)

    arr = np.asarray(frames, dtype=np.float64)
    # Accept [T, H, W, C], [B, C, T, H, W], [C, T, H, W], or [T, ...]
    if arr.ndim == 5:
        # [B, C, T, H, W] -> temporal diffs along axis 2
        if arr.shape[2] < 2:
            return np.zeros(0, dtype=np.float64)
        diffs = np.abs(arr[:, :, 1:, :, :] - arr[:, :, :-1, :, :])
        return np.mean(diffs, axis=(0, 1, 3, 4))
    if arr.ndim == 4 and arr.shape[-1] not in (1, 3, 4) and arr.shape[1] >= 2:
        # Heuristic: [C, T, H, W]
        diffs = np.abs(arr[:, 1:, :, :] - arr[:, :-1, :, :])
        return np.mean(diffs, axis=(0, 2, 3))
    if arr.ndim >= 2 and arr.shape[0] >= 2:
        diffs = np.abs(arr[1:] - arr[:-1])
        axes = tuple(range(1, diffs.ndim))
        return np.mean(diffs, axis=axes)
    return np.zeros(0, dtype=np.float64)


def _bucket_values(values: np.ndarray, num_segments: int) -> np.ndarray:
    """Average a 1D sequence into *num_segments* contiguous temporal segments."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(v) == 0:
        return np.zeros(num_segments, dtype=np.float64)
    if len(v) == num_segments:
        return v
    chunks = np.array_split(v, num_segments)
    out = np.zeros(num_segments, dtype=np.float64)
    for idx, ch in enumerate(chunks):
        out[idx] = float(np.mean(ch)) if len(ch) > 0 else float(v[-1])
    return out


class DenseDPOAligner:
    """Temporal alignment, segment polarity labeling, and R7 motion weighting."""

    def __init__(self, config: DenseDPOConfig | None = None) -> None:
        self.config = config or DenseDPOConfig()

    def sample_t_align(self, *, seed: int = 42, step: int = 0) -> float:
        """Sample aligned branching time ``t_align in [t_align_min, t_align_max]``."""
        lo = float(self.config.t_align_min)
        hi = float(self.config.t_align_max)
        if lo == hi:
            return lo
        rng = np.random.default_rng(int(seed) + int(step) * 7919)
        t_val = float(rng.uniform(lo, hi))
        probe = get_probe()
        if probe is not None and probe.active:
            probe.log_scalar("train/dense_dpo_t_align", t_val, step=step)
        return t_val

    def build_aligned_pair(
        self,
        clean_chosen: np.ndarray,
        clean_rejected: np.ndarray,
        *,
        noise: np.ndarray | None = None,
        t_align: float | None = None,
        seed: int = 42,
        step: int = 0,
    ) -> DenseDPOAlignedPair:
        """Align chosen/rejected latents at mid-trajectory ``t_align`` under ``t: 0->1``.

        Uses rectified-flow convention ``x_t = (1 - t) * x_0 + t * x_1`` with
        shared Gaussian noise ``x_0`` and aligned temporal prefix so preference
        updates isolate trajectory divergence rather than initial noise luck.
        """
        w = np.asarray(clean_chosen, dtype=np.float32)
        rej = np.asarray(clean_rejected, dtype=np.float32)
        if w.shape != rej.shape:
            raise ValueError(
                f"Shape mismatch in DenseDPOAligner: chosen {w.shape} != rejected {rej.shape}."
            )

        if t_align is None:
            t_val = self.sample_t_align(seed=seed, step=step)
        else:
            t_val = float(np.clip(t_align, self.config.t_align_min, self.config.t_align_max))

        if noise is None:
            rng = np.random.default_rng(int(seed) + int(step))
            x0 = np.asarray(rng.normal(size=w.shape), dtype=np.float32)
        else:
            x0 = np.asarray(noise, dtype=np.float32)
            if x0.shape != w.shape:
                raise ValueError(
                    f"Noise shape {x0.shape} does not match trajectory shape {w.shape}."
                )

        # Anchor shared prefix along temporal dim when present (5D [B,C,T,H,W] or 4D [C,T,H,W])
        t_axis = 2 if w.ndim == 5 else (1 if w.ndim == 4 else None)
        prefix_len = 0
        w_anchored = w.copy()
        l_anchored = rej.copy()
        if t_axis is not None and w.shape[t_axis] >= 2:
            total_t = int(w.shape[t_axis])
            prefix_len = max(1, min(total_t - 1, round(total_t * t_val)))
            sl = [slice(None)] * w.ndim
            sl[t_axis] = slice(0, prefix_len)
            sl_t = tuple(sl)
            shared_prefix = 0.5 * (w[sl_t] + rej[sl_t])
            w_anchored[sl_t] = shared_prefix
            l_anchored[sl_t] = shared_prefix

        xt_w = ((1.0 - t_val) * x0 + t_val * w_anchored).astype(np.float32)
        xt_l = ((1.0 - t_val) * x0 + t_val * l_anchored).astype(np.float32)
        v_target_w = (w_anchored - x0).astype(np.float32)
        v_target_l = (l_anchored - x0).astype(np.float32)

        return DenseDPOAlignedPair(
            xt_chosen=xt_w,
            xt_rejected=xt_l,
            target_chosen=v_target_w,
            target_rejected=v_target_l,
            noise=x0,
            t_align=t_val,
            latent_prefix_len=prefix_len,
        )

    def compute_motion_stratification_weights(
        self,
        frames: np.ndarray,
        gt_motion: float | np.ndarray | None = None,
        *,
        flow: np.ndarray | None = None,
        step: int | None = None,
    ) -> np.ndarray:
        """Compute Rule R7 segment weights penalizing static / under-animated frames.

        Segments whose motion amplitude is below
        ``static_motion_ratio_threshold * gt_motion`` receive ``static_penalty_weight``
        (default ``0.25``) instead of ``1.0``.
        """
        k = int(self.config.num_segments)
        mags = _estimate_frame_motion_magnitudes(frames, flow=flow)
        if len(mags) == 0:
            return np.ones(k, dtype=np.float32)

        seg_motion = _bucket_values(mags, k)
        if gt_motion is None:
            ref_motion = np.full(
                k,
                max(float(np.max(seg_motion)), self.config.motion_amplitude_floor),
                dtype=np.float64,
            )
        elif np.ndim(gt_motion) == 0:
            ref_motion = np.full(
                k, max(float(gt_motion), self.config.motion_amplitude_floor), dtype=np.float64
            )
        else:
            ref_motion = np.maximum(
                _bucket_values(np.asarray(gt_motion, dtype=np.float64), k),
                self.config.motion_amplitude_floor,
            )

        min_allowed = ref_motion * float(self.config.static_motion_ratio_threshold)
        is_static = seg_motion < min_allowed
        weights = np.where(is_static, float(self.config.static_penalty_weight), 1.0).astype(
            np.float32
        )

        probe = get_probe()
        if probe is not None and probe.active:
            probe.log_scalar(
                "train/dense_dpo_static_ratio",
                float(np.mean(is_static.astype(np.float64))),
                step=step,
            )
        return weights

    def compute_segment_polarities(
        self,
        chosen_scores: Sequence[float] | np.ndarray,
        rejected_scores: Sequence[float] | np.ndarray,
        *,
        chosen_frames: np.ndarray | None = None,
        gt_motion: float | np.ndarray | None = None,
        flow: np.ndarray | None = None,
        step: int | None = None,
    ) -> np.ndarray:
        """Compute DenseDPO signed segment weights in ``[-1.0, +1.0]``.

        Positive values reinforce the chosen branch on segment ``k``; ``0.0`` masks
        near-ties (``|diff| <= score_tie_epsilon``); ``-1.0`` flags local reversals
        where the rejected sample scored higher than the chosen sample on that slice.
        When *chosen_frames* / *gt_motion* are supplied, Rule R7 scales segment
        magnitudes by :meth:`compute_motion_stratification_weights`.
        """
        k = int(self.config.num_segments)
        sc_w = _bucket_values(np.asarray(chosen_scores, dtype=np.float64), k)
        sc_l = _bucket_values(np.asarray(rejected_scores, dtype=np.float64), k)
        diff = sc_w - sc_l

        eps = float(self.config.score_tie_epsilon)
        polarities = np.zeros(k, dtype=np.float32)
        polarities[diff > eps] = 1.0
        polarities[diff < -eps] = -1.0

        if chosen_frames is not None or flow is not None:
            dummy = (
                chosen_frames
                if chosen_frames is not None
                else np.zeros((k + 1, 1), dtype=np.float32)
            )
            r7_weights = self.compute_motion_stratification_weights(
                dummy, gt_motion=gt_motion, flow=flow, step=step
            )
            polarities = (polarities * r7_weights).astype(np.float32)

        return polarities
