"""Causal window scheduler, discontinuity detector, and latent flow pooling.

Implements the causal sliding-window partitioning strategy for long-sequence
video generation with 3D causal VAE warm-start, per-frame discontinuity
scoring, overlap fusion with variance-preserving sigmoid annealing, and
motion-vector-based latent-space flow operator computation.

All heavy dependencies (scipy, torch) are lazy-imported inside the
functions that need them.  Module-level imports are limited to ``numpy``
and standard library.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from synapse.fgpp.schema import (
    DEFAULT_PHYSICAL_ANCHOR_INTERVAL_FRAMES,
    linear_to_log_normalized_depth,
)
from synapse.observability import get_probe, safe_log_scalar

# -----------------------------------------------------------------------
# WindowSlice — describes a single causal generation window
# -----------------------------------------------------------------------


@dataclass
class WindowSlice:
    """Contiguous frame slice for a single causal generation window.

    Attributes:
        start: First frame index (inclusive).
        end: Last frame index (exclusive).
        causal_warmup_prefix_indices: Frame indices fed as warm-start
            context to the 3D causal VAE for windows k >= 1.
    """

    start: int
    end: int
    causal_warmup_prefix_indices: list[int] = field(
        default_factory=list,
    )

    @property
    def length(self) -> int:
        """Number of frames in this window."""
        return self.end - self.start


# -----------------------------------------------------------------------
# CausalWindowPlan — partitions a long sequence into overlapping windows
# -----------------------------------------------------------------------


@dataclass
class CausalWindowPlan:
    """Partition plan for causal sliding-window video generation.

    Default values correspond to tau=25 latent steps at temporal
    compression factor 4, with 9-step latent overlap.

    Attributes:
        window_frames: Frames per generation window (tau=25 latent).
        stride_frames: Non-overlapping stride between windows
            (delta_tau=16 latent steps).
        overlap_frames: Overlapping frames between consecutive windows
            (tau_overlap=9 latent steps).
        total_frames: Total number of frames in the sequence.
    """

    window_frames: int = 97
    stride_frames: int = 64
    overlap_frames: int = 33
    total_frames: int = 97

    def compute_windows(
        self,
        discontinuity_frames: list[int] | None = None,
    ) -> list[WindowSlice]:
        """Compute the list of causal generation windows.

        For window k >= 1, the causal warm-up prefix consists of 3
        frames immediately preceding the window start:
        ``[stride*k - 3, stride*k - 2, stride*k - 1]``.
        If a scene cut / discontinuity occurred in the prefix or at the boundary,
        warmup is cleared to ``[]`` to avoid cross-cut ghosting.

        The last window may be shorter than ``window_frames`` if
        ``total_frames`` does not align evenly.

        Returns:
            Ordered list of ``WindowSlice`` instances covering the
            entire sequence.
        """
        if self.total_frames <= 0:
            return []

        disc_set = set(discontinuity_frames or [])
        windows: list[WindowSlice] = []
        k = 0
        while True:
            start = k * self.stride_frames
            if start >= self.total_frames:
                break
            end = min(start + self.window_frames, self.total_frames)

            # Causal warm-up prefix for k >= 1
            warmup: list[int] = []
            if k >= 1:
                base = self.stride_frames * k
                # If cut occurs in warmup or at boundary, clear warmup to avoid ghosting
                if any(df in disc_set for df in range(base - 3, base + 1)):
                    warmup = []
                else:
                    warmup = [base - 3, base - 2, base - 1]

            windows.append(
                WindowSlice(
                    start=start,
                    end=end,
                    causal_warmup_prefix_indices=warmup,
                )
            )

            # If this window already reaches the end, stop
            if end >= self.total_frames:
                break
            k += 1

        return windows


# -----------------------------------------------------------------------
# ReanchorRequest — emitted when a discontinuity is detected
# -----------------------------------------------------------------------


@dataclass
class ReanchorRequest:
    """Request to re-anchor conditioning at a discontinuity or physical anchor.

    Attributes:
        frame_index: Frame index where kappa exceeded the threshold or physical anchor occurred.
        subframe_window: Tuple ``(left, right)`` relative to
            ``frame_index`` defining the re-anchor context window.
        kappa: Discontinuity score at this frame.
        is_physical_anchor: Whether this frame is a scheduled 48-frame physical ground-truth anchor.
    """

    frame_index: int
    subframe_window: tuple[int, int] = (-2, 2)
    kappa: float = 0.0
    is_physical_anchor: bool = False


# -----------------------------------------------------------------------
# DiscontinuityDetector
# -----------------------------------------------------------------------


class DiscontinuityDetector:
    """Per-frame discontinuity index scorer.

    The composite discontinuity index is::

        kappa(t) = 0.4 * norm_motion_jump(t)
                 + 0.4 * normal_cosine_drop(t)
                 + 0.2 * (1 - mask_iou(t))

    When ``kappa(t) > threshold`` (default 0.65), the frame is marked
    as a dynamic anchor requiring re-conditioning.

    Parameters:
        threshold: kappa value above which a frame is flagged.
    """

    def __init__(self, threshold: float = 0.65) -> None:
        self._threshold = threshold

    @property
    def threshold(self) -> float:
        """Current discontinuity threshold."""
        return self._threshold

    # -- component scorers -----------------------------------------------

    @staticmethod
    def norm_motion_jump(
        mv_prev: np.ndarray,
        mv_curr: np.ndarray,
    ) -> float:
        """Normalised magnitude of motion-vector change.

        Args:
            mv_prev: ``[H, W, 2]`` motion vectors at frame t-1.
            mv_curr: ``[H, W, 2]`` motion vectors at frame t.

        Returns:
            Scalar in ``[0, 1]`` — 0 means no change, 1 means large
            jump.
        """
        diff = mv_curr.astype(np.float64) - mv_prev.astype(np.float64)
        mag = np.sqrt(np.sum(diff * diff, axis=-1))  # [H, W]
        mean_mag = float(np.mean(mag))
        # Normalise: sigmoid-like saturation at ~20 px jump
        return float(min(mean_mag / 20.0, 1.0))

    @staticmethod
    def normal_cosine_drop(
        normal_prev: np.ndarray,
        normal_curr: np.ndarray,
        fg_mask: np.ndarray,
    ) -> float:
        """One minus mean cosine similarity of normals in foreground.

        Args:
            normal_prev: ``[H, W, 3]`` world normals at frame t-1.
            normal_curr: ``[H, W, 3]`` world normals at frame t.
            fg_mask: ``[H, W]`` boolean foreground mask.

        Returns:
            Scalar in ``[0, 2]`` (clamped to ``[0, 1]`` downstream).
        """
        if not np.any(fg_mask):
            return 0.0
        n0 = normal_prev[fg_mask].astype(np.float64)
        n1 = normal_curr[fg_mask].astype(np.float64)
        # Per-pixel cosine similarity
        dot = np.sum(n0 * n1, axis=-1)
        mag0 = np.sqrt(np.sum(n0 * n0, axis=-1))
        mag1 = np.sqrt(np.sum(n1 * n1, axis=-1))
        denom = mag0 * mag1
        safe = denom > 1e-8
        safe_denom = np.where(safe, denom, 1.0)
        cos_sim = np.where(safe, dot / safe_denom, 1.0)
        mean_cos = float(np.mean(cos_sim))
        return float(np.clip(1.0 - mean_cos, 0.0, 1.0))

    @staticmethod
    def mask_iou(
        crypto_prev: np.ndarray,
        crypto_curr: np.ndarray,
    ) -> float:
        """Intersection over union of foreground masks.

        Foreground is defined as ``cryptomatte > 0``.

        Args:
            crypto_prev: ``[H, W]`` uint32 cryptomatte at frame t-1.
            crypto_curr: ``[H, W]`` uint32 cryptomatte at frame t.

        Returns:
            IoU in ``[0, 1]``.
        """
        fg_prev = crypto_prev > 0
        fg_curr = crypto_curr > 0
        intersection = np.count_nonzero(fg_prev & fg_curr)
        union = np.count_nonzero(fg_prev | fg_curr)
        if union == 0:
            return 1.0  # both empty — no discontinuity
        return float(int(intersection) / int(union))

    def compute_kappa(
        self,
        mv_prev: np.ndarray,
        mv_curr: np.ndarray,
        normal_prev: np.ndarray,
        normal_curr: np.ndarray,
        crypto_prev: np.ndarray,
        crypto_curr: np.ndarray,
    ) -> float:
        """Compute composite discontinuity index kappa(t).

        Args:
            mv_prev: ``[H, W, 2]`` motion vectors at frame t-1.
            mv_curr: ``[H, W, 2]`` motion vectors at frame t.
            normal_prev: ``[H, W, 3]`` world normals at frame t-1.
            normal_curr: ``[H, W, 3]`` world normals at frame t.
            crypto_prev: ``[H, W]`` uint32 cryptomatte at frame t-1.
            crypto_curr: ``[H, W]`` uint32 cryptomatte at frame t.

        Returns:
            Composite kappa score in ``[0, 1]``.
        """
        fg_mask = crypto_curr > 0

        nmj = self.norm_motion_jump(mv_prev, mv_curr)
        ncd = self.normal_cosine_drop(
            normal_prev,
            normal_curr,
            fg_mask,
        )
        iou = self.mask_iou(crypto_prev, crypto_curr)

        kappa = 0.4 * nmj + 0.4 * ncd + 0.2 * (1.0 - iou)
        return float(np.clip(kappa, 0.0, 1.0))

    def detect(
        self,
        fgpp_sequence: Any,
    ) -> list[ReanchorRequest]:
        """Scan an FGPP sequence for discontinuity frames.

        Iterates consecutive frame pairs, computes kappa, and emits
        a ``ReanchorRequest`` for every frame where kappa exceeds the
        threshold.

        Args:
            fgpp_sequence: ``FGPPSequence`` with ``motion_vector``,
                ``world_normal``, and ``cryptomatte_id`` channels.

        Returns:
            List of ``ReanchorRequest`` for flagged frames.
        """
        requests: list[ReanchorRequest] = []
        frames = fgpp_sequence.frames
        n = len(frames)
        if n < 2:
            return requests

        for t in range(1, n):
            prev_f = frames[t - 1]
            curr_f = frames[t]

            mv_prev = _safe_channel(
                prev_f.motion_vector,
                (prev_f.height, prev_f.width, 2),
            )
            mv_curr = _safe_channel(
                curr_f.motion_vector,
                (curr_f.height, curr_f.width, 2),
            )
            normal_prev = _safe_channel(
                prev_f.world_normal,
                (prev_f.height, prev_f.width, 3),
            )
            normal_curr = _safe_channel(
                curr_f.world_normal,
                (curr_f.height, curr_f.width, 3),
            )
            crypto_prev = _safe_channel_1d(
                prev_f.cryptomatte_id,
                (prev_f.height, prev_f.width),
                np.uint32,
            )
            crypto_curr = _safe_channel_1d(
                curr_f.cryptomatte_id,
                (curr_f.height, curr_f.width),
                np.uint32,
            )

            kappa = self.compute_kappa(
                mv_prev,
                mv_curr,
                normal_prev,
                normal_curr,
                crypto_prev,
                crypto_curr,
            )

            if kappa > self._threshold:
                requests.append(
                    ReanchorRequest(
                        frame_index=t,
                        subframe_window=(-2, 2),
                        kappa=kappa,
                    )
                )

        return requests


# -----------------------------------------------------------------------
# ScheduledWindow — a window annotated with scheduling metadata
# -----------------------------------------------------------------------


@dataclass
class ScheduledWindow:
    """A generation window with scheduling metadata.

    Attributes:
        window: The underlying ``WindowSlice``.
        window_index: Zero-based window index.
        needs_reanchor: Whether this window contains at least one
            discontinuity requiring re-anchoring.
        reanchor_requests: List of ``ReanchorRequest`` within the
            window bounds.
        anchor_first_frame: Optional frame index to use as the
            First-Last-Frame (FLF2V) anchor at the start of this
            window.  Set by ``ConditionScheduler.schedule()`` when a
            discontinuity occurs at the window boundary.
        anchor_last_frame: Optional frame index to use as the FLF2V
            anchor at the end of this window (last ground-truth
            keyframe before the next cut).
    """

    window: WindowSlice
    window_index: int = 0
    needs_reanchor: bool = False
    reanchor_requests: list[ReanchorRequest] = field(
        default_factory=list,
    )
    anchor_first_frame: int | None = None
    anchor_last_frame: int | None = None
    spatial_ref_depth: np.ndarray | None = None
    spatial_ref_normal: np.ndarray | None = None
    spatial_consistency_score: float | None = None


# -----------------------------------------------------------------------
# ConditionScheduler — combines window plan and discontinuity detection
# -----------------------------------------------------------------------


class ConditionScheduler:
    """Orchestrator that combines window planning with discontinuity
    detection, periodic physical reanchoring (RFC 0044 §3.2), and optional
    persistent 3D spatial memory conditioning (Horizon 14 M57 PR-229).

    Args:
        plan: The causal window partition plan.
        detector: Discontinuity detector instance.
        anchor_interval: Interval between physical ground-truth anchors (default 48).
        spatial_memory: Optional pre-configured ``SpatialMemory`` instance for
            overlap reference depth/normal synthesis.
        enable_spatial_memory: If ``True`` and ``spatial_memory`` is ``None``,
            lazily constructs a default ``SpatialMemory`` instance.
    """

    def __init__(
        self,
        plan: CausalWindowPlan,
        detector: DiscontinuityDetector,
        anchor_interval: int = DEFAULT_PHYSICAL_ANCHOR_INTERVAL_FRAMES,
        spatial_memory: Any | None = None,
        enable_spatial_memory: bool = False,
    ) -> None:
        self._plan = plan
        self._detector = detector
        self._anchor_interval = anchor_interval
        self._owns_spatial_memory = False
        if spatial_memory is not None:
            self._spatial_memory: Any | None = spatial_memory
        elif enable_spatial_memory:
            from synapse.adapters.spatial_memory import SpatialMemory

            self._spatial_memory = SpatialMemory()
            self._owns_spatial_memory = True
        else:
            self._spatial_memory = None

    @property
    def plan(self) -> CausalWindowPlan:
        """The underlying window plan."""
        return self._plan

    @property
    def detector(self) -> DiscontinuityDetector:
        """The discontinuity detector."""
        return self._detector

    @property
    def anchor_interval(self) -> int:
        """The physical anchor frame interval."""
        return self._anchor_interval

    @property
    def spatial_memory(self) -> Any | None:
        """Optional ``SpatialMemory`` attached to this scheduler."""
        return self._spatial_memory

    def schedule(
        self,
        fgpp_sequence: Any,
    ) -> list[ScheduledWindow]:
        """Compute scheduled windows with reanchor annotations.

        Args:
            fgpp_sequence: ``FGPPSequence`` to analyse.

        Returns:
            List of ``ScheduledWindow`` instances, one per generation
            window.
        """
        reanchors = self._detector.detect(fgpp_sequence)

        # Index reanchor requests by frame
        reanchor_by_frame: dict[int, ReanchorRequest] = {r.frame_index: r for r in reanchors}

        # Track which frames had real discontinuities from the detector
        # BEFORE physical anchor injection, so we can preserve them.
        detector_flagged_frames: set[int] = set(reanchor_by_frame.keys())
        windows = self._plan.compute_windows(discontinuity_frames=list(detector_flagged_frames))

        # Add physical anchor frames
        frames = getattr(fgpp_sequence, "frames", [])
        for aidx, f in enumerate(frames):
            is_anchor = (
                self._anchor_interval > 0 and aidx % self._anchor_interval == 0
            ) or getattr(f, "is_physical_anchor", False)
            if is_anchor:
                if aidx in reanchor_by_frame:
                    reanchor_by_frame[aidx].is_physical_anchor = True
                else:
                    reanchor_by_frame[aidx] = ReanchorRequest(
                        frame_index=aidx,
                        subframe_window=(-2, 2),
                        kappa=1.0,
                        is_physical_anchor=True,
                    )

        probe = get_probe()
        tb_active = probe is not None and probe.active

        if self._spatial_memory is not None and self._owns_spatial_memory:
            self._spatial_memory.reset()

        scheduled: list[ScheduledWindow] = []
        for idx, w in enumerate(windows):
            t_win = time.perf_counter()
            # Collect reanchors that fall within this window
            window_reanchors: list[ReanchorRequest] = []
            for frame_idx in range(w.start, w.end):
                if frame_idx in reanchor_by_frame:
                    window_reanchors.append(
                        reanchor_by_frame[frame_idx],
                    )

            # A window needs reanchor when it contains a genuine
            # discontinuity from the detector.  Physical-anchor-only
            # requests (kappa=1.0 synthetic) do NOT count unless the
            # same frame was ALSO flagged by the detector (i.e. a real
            # scene cut coincides with a 48-frame anchor boundary).
            has_discontinuity = any(
                r.frame_index in detector_flagged_frames for r in window_reanchors
            )

            # FLF2V anchor computation: when a discontinuity occurs
            # at or near the window boundary, set anchor_first_frame
            # to the first frame after the cut, and anchor_last_frame
            # to the last frame before the cut.
            flf_first: int | None = None
            flf_last: int | None = None
            earliest_cut: int | None = None
            if has_discontinuity and window_reanchors:
                # Find the earliest discontinuity in this window
                earliest_cut = min(
                    (
                        r.frame_index
                        for r in window_reanchors
                        if r.frame_index in detector_flagged_frames
                    ),
                    default=None,
                )
                if earliest_cut is not None:
                    flf_first = earliest_cut
                    flf_last = max(earliest_cut - 1, w.start)

            # SpatialMemory reference rendering in overlap regions & incremental update
            ref_depth: np.ndarray | None = None
            ref_normal: np.ndarray | None = None
            consistency_score: float | None = None
            if self._spatial_memory is not None:
                from synapse.adapters.spatial_memory import (
                    compute_reference_consistency_score,
                )

                if earliest_cut is not None and earliest_cut == w.start:
                    self._spatial_memory.reset()

                if (
                    idx > 0
                    and self._spatial_memory.num_points > 0
                    and w.start < len(frames)
                    and getattr(frames[w.start], "camera", None) is not None
                    and not (earliest_cut is not None and earliest_cut == w.start)
                ):
                    start_frame = frames[w.start]
                    ref_depth, ref_normal = self._spatial_memory.render_reference(
                        start_frame.camera,
                    )
                    start_depth = getattr(start_frame, "depth", None)
                    if start_depth is not None:
                        consistency_score = compute_reference_consistency_score(
                            ref_depth,
                            start_depth,
                        )

                # Incrementally populate memory with valid frames from this window
                upper = min(w.end, len(frames))
                for fidx in range(w.start, upper):
                    if fidx in detector_flagged_frames and fidx > w.start:
                        self._spatial_memory.reset()
                    if not self._spatial_memory.has_frame(fidx):
                        fobj = frames[fidx]
                        if (
                            getattr(fobj, "depth", None) is not None
                            and getattr(fobj, "camera", None) is not None
                        ):
                            self._spatial_memory.ingest_frame(fidx, fobj)

            scheduled.append(
                ScheduledWindow(
                    window=w,
                    window_index=idx,
                    needs_reanchor=has_discontinuity,
                    reanchor_requests=window_reanchors,
                    anchor_first_frame=flf_first,
                    anchor_last_frame=flf_last,
                    spatial_ref_depth=ref_depth,
                    spatial_ref_normal=ref_normal,
                    spatial_consistency_score=consistency_score,
                )
            )
            if tb_active:
                overlap_frames = max(0, windows[idx - 1].end - w.start) if idx > 0 else 0
                w_elapsed_s = time.perf_counter() - t_win
                safe_log_scalar("adapter/scheduler/window_idx", float(idx), step=idx)
                safe_log_scalar("adapter/scheduler/overlap_frames", float(overlap_frames), step=idx)
                safe_log_scalar(
                    "adapter/scheduler/shot_cut_reanchor",
                    1.0 if has_discontinuity else 0.0,
                    step=idx,
                )
                safe_log_scalar("adapter/scheduler/window_elapsed_s", w_elapsed_s, step=idx)
                if consistency_score is not None:
                    safe_log_scalar(
                        "adapter/scheduler/spatial_consistency",
                        float(consistency_score),
                        step=idx,
                    )

        return scheduled


def inject_spatial_memory_control(
    control_tensor: np.ndarray,
    spatial_ref_depth: np.ndarray,
    spatial_ref_normal: np.ndarray | None = None,
    *,
    view_matrix: np.ndarray | None = None,
    overlap_frames: int = 33,
    z_near: float = 0.1,
    z_far: float = 100.0,
    blend_weight: float = 0.35,
) -> np.ndarray:
    """Inject SpatialMemory reference depth/normal into the overlap prefix of a
    Wan 7-channel control tensor ``[C, T, H, W]``.

    Only pixels where ``spatial_ref_depth > 0`` (projected geometry hits) are
    blended so occluded or unvisited pixels preserve the frame's original FGPP
    conditioning intact.

    Args:
        control_tensor: ``[C, T, H, W]`` control tensor (``C >= 4`` when
            ``spatial_ref_normal`` is provided, otherwise ``C >= 1``).
        spatial_ref_depth: ``[H, W]`` float32 metric reference depth (0 = empty).
        spatial_ref_normal: Optional ``[H, W, 3]`` float32 reference world normals.
        overlap_frames: Number of leading frames in the window corresponding to
            the causal overlap zone.
        z_near: Near depth plane for log-depth normalization.
        z_far: Far depth plane for log-depth normalization.
        blend_weight: Linear interpolation weight in ``[0.0, 1.0]`` toward the
            spatial memory reference on valid hit pixels.

    Returns:
        Updated copy of ``control_tensor`` as ``float32``.
    """
    ctrl = np.asarray(control_tensor, dtype=np.float32).copy()
    if ctrl.ndim != 4 or ctrl.shape[0] < 1:
        raise ValueError(f"Expected 4-D control_tensor [C, T, H, W], got shape {ctrl.shape}.")

    ref_d = np.asarray(spatial_ref_depth, dtype=np.float32)
    _, t_len, h, w = ctrl.shape
    if ref_d.shape != (h, w):
        raise ValueError(
            f"spatial_ref_depth shape {ref_d.shape} does not match control spatial dims {(h, w)}."
        )

    w_blend = float(np.clip(blend_weight, 0.0, 1.0))
    n_ov = min(max(0, int(overlap_frames)), t_len)
    if n_ov == 0 or w_blend == 0.0:
        return ctrl

    hit = (ref_d > 0.0) & np.isfinite(ref_d)
    if not np.any(hit):
        return ctrl

    safe_depth = np.where(hit, np.clip(ref_d, z_near, z_far), z_near).astype(np.float32)
    ref_log_d = linear_to_log_normalized_depth(safe_depth, z_near, z_far).astype(np.float32)
    ctrl_d_ov = ctrl[0, :n_ov]
    ctrl_d_ov[:, hit] = (1.0 - w_blend) * ctrl_d_ov[:, hit] + w_blend * ref_log_d[hit][
        np.newaxis, :
    ]

    if spatial_ref_normal is not None and ctrl.shape[0] >= 4:
        ref_n = np.asarray(spatial_ref_normal, dtype=np.float32)
        if ref_n.shape != (h, w, 3):
            raise ValueError(f"spatial_ref_normal shape {ref_n.shape} does not match {(h, w, 3)}.")
        # Check non-zero valid normals inside hit mask
        n_mag = np.linalg.norm(ref_n, axis=-1)
        n_hit = hit & (n_mag > 1e-4) & np.all(np.isfinite(ref_n), axis=-1)
        if np.any(n_hit):
            # Rotate world-space reference normals into camera space using view_matrix[:3, :3]
            if view_matrix is not None:
                vm = np.asarray(view_matrix, dtype=np.float32)
                if vm.shape == (4, 4) or vm.shape == (3, 3):
                    rot = vm[:3, :3]
                    ref_n_cam = ref_n @ rot.T
                    cam_mag = np.linalg.norm(ref_n_cam, axis=-1, keepdims=True)
                    ref_n = np.where(cam_mag > 1e-8, ref_n_cam / np.maximum(cam_mag, 1e-8), ref_n)
            ref_n_chw = np.transpose(ref_n, (2, 0, 1))  # (3, H, W)
            ctrl_n_ov = ctrl[1:4, :n_ov]
            blended_n = (1.0 - w_blend) * ctrl_n_ov[:, :, n_hit] + w_blend * ref_n_chw[:, n_hit][
                :, np.newaxis, :
            ]
            norms = np.linalg.norm(blended_n, axis=0, keepdims=True)
            norms = np.maximum(norms, 1e-8)
            ctrl_n_ov[:, :, n_hit] = blended_n / norms

    return ctrl


# -----------------------------------------------------------------------
# fuse_overlapping_latents — variance-preserving sigmoid annealing
# -----------------------------------------------------------------------


def fuse_overlapping_latents(
    z_prev: np.ndarray,
    z_curr: np.ndarray,
    overlap_steps: int = 9,
    lam: float = 8.0,
    rho: float | None = None,
) -> np.ndarray:
    """Fuse overlapping latent tensors with variance-preserving sigmoid
    causal annealing.

    The blending weight at overlap step tau' is rescaled to [0.0, 1.0]::

        alpha(0) = 0.0          (keep z_prev entirely)
        alpha(overlap_steps - 1) = 1.0 (transition entirely to z_curr)

    The fused output preserves unit variance via correlation-aware normalization::

        z_fused = ((1 - alpha) * z_prev + alpha * z_curr)
                / sqrt((1 - alpha)^2 + alpha^2 + 2 * alpha * (1 - alpha) * rho)

    Args:
        z_prev: Latent tensor from the previous window; the tail
            ``z_prev[-overlap_steps:]`` is used for the overlap.
        z_curr: Latent tensor from the current window; the head
            ``z_curr[:overlap_steps]`` is used.
        overlap_steps: Number of overlapping latent steps (default 9).
        lam: Steepness of the sigmoid transition (default 8.0).
        rho: Optional correlation coefficient between z_prev and z_curr.
            If None, computed empirically from the overlap tensors.

    Returns:
        Fused latent tensor with the same shape as
        ``z_curr[:overlap_steps]``.

    Raises:
        ValueError: If either tensor has fewer steps than
            ``overlap_steps``.
    """
    if z_prev.shape[0] < overlap_steps:
        raise ValueError(f"z_prev has {z_prev.shape[0]} steps, need >= {overlap_steps}")
    if z_curr.shape[0] < overlap_steps:
        raise ValueError(f"z_curr has {z_curr.shape[0]} steps, need >= {overlap_steps}")

    zp = z_prev[-overlap_steps:].astype(np.float64)
    zc = z_curr[:overlap_steps].astype(np.float64)

    # Build alpha schedule rescaled to [0.0, 1.0]
    alphas = np.zeros(overlap_steps, dtype=np.float64)
    if overlap_steps > 1:
        s0 = 1.0 / (1.0 + math.exp(lam * 0.5))
        s1 = 1.0 / (1.0 + math.exp(-lam * 0.5))
        for tau in range(overlap_steps):
            t_norm = tau / (overlap_steps - 1)
            raw_sig = 1.0 / (1.0 + math.exp(-lam * (t_norm - 0.5)))
            alphas[tau] = (raw_sig - s0) / (s1 - s0)
        alphas[0] = 0.0
        alphas[-1] = 1.0

    # Reshape for broadcasting: [overlap_steps, 1, 1, ...]
    extra_dims = len(zp.shape) - 1
    shape = (overlap_steps,) + (1,) * extra_dims
    a = alphas.reshape(shape)

    # Separate per-step mean so variance-preserving normalization does not
    # distort non-zero means or inflate identical latents (rho == 1.0).
    reduce_axes = tuple(range(1, zp.ndim))
    zp_mean = zp.mean(axis=reduce_axes, keepdims=True)
    zc_mean = zc.mean(axis=reduce_axes, keepdims=True)
    zp_c = zp - zp_mean
    zc_c = zc - zc_mean

    # Compute correlation rho if not supplied
    if rho is None:
        zp_var = np.mean(zp_c**2, axis=reduce_axes, keepdims=True)
        zc_var = np.mean(zc_c**2, axis=reduce_axes, keepdims=True)
        denom = np.sqrt(np.maximum(zp_var * zc_var, 1e-12))
        cov = np.mean(zp_c * zc_c, axis=reduce_axes, keepdims=True)
        # Constant/identical slices (zero variance) have rho = 1.0 -> exact identity
        rho_val: Any = np.where(
            (zp_var < 1e-12) & (zc_var < 1e-12),
            1.0,
            np.clip(cov / denom, -0.99, 1.0),
        )
    else:
        rho_val = float(np.clip(float(rho), -0.99, 1.0))

    blended_mean = (1.0 - a) * zp_mean + a * zc_mean
    blended_c = (1.0 - a) * zp_c + a * zc_c
    normaliser = np.sqrt(np.maximum((1.0 - a) ** 2 + a**2 + 2.0 * a * (1.0 - a) * rho_val, 1e-12))
    fused = blended_mean + blended_c / normaliser

    return np.asarray(fused.astype(z_prev.dtype))


def cross_dissolve_pixels(
    p_prev: np.ndarray,
    p_curr: np.ndarray,
    overlap_steps: int,
) -> np.ndarray:
    """Linearly blend overlapping pixel frames using smoothstep weighting.

    Unlike latent-space variance-preserving fusion, pixel blending preserves
    average radiance and color intensity without 1.41x brightness blowup.

    Args:
        p_prev: Video frames from the previous window [T, H, W, C].
        p_curr: Video frames from the current window [T, H, W, C].
        overlap_steps: Number of overlapping pixel frames.

    Returns:
        Fused pixel frames with length `overlap_steps`.
    """
    if overlap_steps <= 0:
        return np.empty((0, *p_prev.shape[1:]), dtype=p_prev.dtype)
    if p_prev.shape[0] < overlap_steps:
        raise ValueError(f"p_prev has {p_prev.shape[0]} frames, need >= {overlap_steps}")
    if p_curr.shape[0] < overlap_steps:
        raise ValueError(f"p_curr has {p_curr.shape[0]} frames, need >= {overlap_steps}")

    t = np.linspace(0.0, 1.0, overlap_steps, endpoint=True, dtype=np.float32)
    # Smoothstep s(t) = 3*t^2 - 2*t^3
    alpha = 3.0 * t**2 - 2.0 * t**3
    shape = [overlap_steps] + [1] * (p_prev.ndim - 1)
    a = alpha.reshape(shape)

    prev_tail = p_prev[-overlap_steps:].astype(np.float32)
    curr_head = p_curr[:overlap_steps].astype(np.float32)
    blended = (1.0 - a) * prev_tail + a * curr_head
    return blended.astype(p_prev.dtype)


# -----------------------------------------------------------------------
# compute_latent_flow_operator — motion-vector to latent displacement
# -----------------------------------------------------------------------


def compute_latent_flow_operator(
    motion_vectors: np.ndarray,
    depths: np.ndarray,
    temporal_compression: int = 4,
    spatial_block: int = 8,
    discontinuity_frames: list[int] | None = None,
) -> np.ndarray:
    """Compute latent-space displacement grid from pixel motion vectors.

    Pipeline:

    1. Validate that ``(T - 1) % temporal_compression == 0``.
    2. 4-frame forward Euler trajectory integration with occlusion mask
       (residual magnitude threshold).
    3. At discontinuity frames, reset the integrator.
    4. For each ``spatial_block x spatial_block`` spatial block, select
       the pixel with ``argmin(depth)`` and take its integrated
       displacement.
    5. Output: ``[tau, H // spatial_block, W // spatial_block, 2]``
       latent-space displacement grid where
       ``tau = (T - 1) // temporal_compression + 1``.

    Args:
        motion_vectors: ``[T, H, W, 2]`` float pixel-space MV.
        depths: ``[T, H, W]`` float depth.
        temporal_compression: Temporal compression factor (default 4).
        spatial_block: Spatial block size for pooling (default 8).
        discontinuity_frames: Optional list of frame indices at which
            to reset the integrator.

    Returns:
        ``[tau, Hb, Wb, 2]`` float32 latent displacement grid.

    Raises:
        ValueError: If ``(T - 1) % temporal_compression != 0``.
    """
    T, H, W, _ = motion_vectors.shape
    if (T - 1) % temporal_compression != 0:
        raise ValueError(
            f"(T-1) must be divisible by temporal_compression: "
            f"({T}-1) % {temporal_compression} = "
            f"{(T - 1) % temporal_compression} != 0"
        )

    disc_set = set(discontinuity_frames or [])
    depth_occlusion_ratio = 0.25  # relative depth jump indicating occlusion/disocclusion

    tau = (T - 1) // temporal_compression + 1
    Hb = H // spatial_block
    Wb = W // spatial_block

    mv = motion_vectors.astype(np.float64)
    dep = depths.astype(np.float64)

    # Precompute pixel coordinate grids for forward-warp depth occlusion checking
    yy, xx = np.meshgrid(
        np.arange(H, dtype=np.float64),
        np.arange(W, dtype=np.float64),
        indexing="ij",
    )

    # Accumulated pixel-space displacement: [H, W, 2]
    accum = np.zeros((H, W, 2), dtype=np.float64)

    output = np.zeros((tau, Hb, Wb, 2), dtype=np.float64)
    inv_block = 1.0 / float(max(1, spatial_block))

    # Snapshot the accumulated displacement at the first frame (scaled to latent grid cells)
    output[0] = _pool_displacement(accum, dep[0], spatial_block, Hb, Wb) * inv_block

    latent_idx = 1
    step_in_group = 0

    for t in range(1, T):
        # Reset at discontinuity frames
        if t in disc_set:
            accum = np.zeros((H, W, 2), dtype=np.float64)

        step_mv = mv[t]  # [H, W, 2] (dx, dy)
        finite_mv = np.all(np.isfinite(step_mv), axis=-1)

        # Forward-warp consistency & depth-jump occlusion check (no fixed 5px speed cap!)
        tx = np.rint(xx + step_mv[..., 0]).astype(np.int64)
        ty = np.rint(yy + step_mv[..., 1]).astype(np.int64)
        in_bounds = (tx >= 0) & (tx < W) & (ty >= 0) & (ty < H)
        tx_safe = np.clip(tx, 0, W - 1)
        ty_safe = np.clip(ty, 0, H - 1)
        d_prev = dep[t - 1]
        d_warped = dep[t][ty_safe, tx_safe]
        # Z-buffer forward-warp occlusion test: occluded when a closer surface
        # occupies the destination pixel in frame t (d_warped < d_prev * (1 - ratio)).
        depth_consistent = (
            np.isfinite(d_prev)
            & np.isfinite(d_warped)
            & (d_warped >= d_prev * (1.0 - depth_occlusion_ratio))
        )

        valid = finite_mv & in_bounds & depth_consistent
        accum[valid] += step_mv[valid]

        step_in_group += 1

        if step_in_group == temporal_compression:
            # Emit latent-space displacement sample scaled by 1 / spatial_block
            output[latent_idx] = (
                _pool_displacement(
                    accum,
                    dep[t],
                    spatial_block,
                    Hb,
                    Wb,
                )
                * inv_block
            )
            latent_idx += 1
            step_in_group = 0

    return output.astype(np.float32)


# -----------------------------------------------------------------------
# Internal helpers
# -----------------------------------------------------------------------


def _pool_displacement(
    accum: np.ndarray,
    depth_frame: np.ndarray,
    block: int,
    Hb: int,
    Wb: int,
) -> np.ndarray:
    """Vectorized argmin-depth pooling within ``block x block`` spatial blocks."""
    h_crop = Hb * block
    w_crop = Wb * block
    depth_blocks = (
        depth_frame[:h_crop, :w_crop]
        .reshape(Hb, block, Wb, block)
        .transpose(0, 2, 1, 3)
        .reshape(Hb, Wb, block * block)
    )
    min_idx = np.argmin(depth_blocks, axis=-1)  # [Hb, Wb]
    accum_blocks = (
        accum[:h_crop, :w_crop, :]
        .reshape(Hb, block, Wb, block, 2)
        .transpose(0, 2, 1, 3, 4)
        .reshape(Hb, Wb, block * block, 2)
    )
    return np.take_along_axis(
        accum_blocks,
        min_idx[..., np.newaxis, np.newaxis],
        axis=2,
    )[:, :, 0, :]


def _safe_channel(
    arr: np.ndarray | None,
    shape: tuple[int, ...],
) -> np.ndarray:
    """Return *arr* if not None, else zeros of *shape* float32."""
    if arr is not None:
        return arr.astype(np.float32)
    return np.zeros(shape, dtype=np.float32)


def _safe_channel_1d(
    arr: np.ndarray | None,
    shape: tuple[int, ...],
    dtype: Any = np.uint32,
) -> np.ndarray:
    """Return *arr* if not None, else zeros of *shape* with *dtype*."""
    if arr is not None:
        return np.asarray(arr, dtype=dtype)
    return np.zeros(shape, dtype=dtype)
