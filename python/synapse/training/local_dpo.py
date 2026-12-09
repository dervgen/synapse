"""LocalDPO localized corruption pair constructor (SYN-RFC-0070 M65 PR-RL02).

Constructs localized chosen/rejected video pairs targeting specific geometric
or anatomical defect ROIs:

- ``strategy="model_inpaint"`` invokes ``VaceAdapter`` (``VaceTaskMode.MASKED_VIDEO_TO_VIDEO``)
  combined with ``ScalpelStitcher`` / ``border_ring_lab_match`` for smooth boundary
  transitions, **failing closed** with :class:`synapse.errors.BackendUnavailableError`
  (ExitCode 30) when no live VACE adapter/backend is supplied.
- ``strategy="procedural_artifact"`` explicitly synthesizes multi-mode local corruptions
  (quantize, blur, seam noise, pixel jitter, kelvin shift) strictly within the ROI masks.
- Enforces Rule R8 spatio-temporal mask coverage in ``[0.01, 0.65]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

from synapse.adapters.base import PreparedConditionPayload, VideoGenerationConfig
from synapse.adapters.vace import (
    DiffusersVaceBackend,
    FoundaryVaceBackend,
    VaceAdapter,
    VaceTaskMode,
    VCUPayload,
)
from synapse.composite.blend import border_ring_lab_match
from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    ContractValidationError,
)
from synapse.fgpp.frame import CameraParams, FGPPFrame, FGPPSequence
from synapse.observability import get_probe
from synapse.refine.stitcher import ScalpelStitcher, StitchConfig
from synapse.refine.types import AnatomicalRegion, FusionMethod, RefinementResult
from synapse.training._license_guard import assert_commercial_training_license

__all__ = [
    "LocalCorruptConfig",
    "LocalDPOPair",
    "LocalDPOPairConstructor",
    "generate_spatiotemporal_roi_masks",
    "run_local_dpo_construct_job",
    "validate_roi_mask_coverage",
]


class LocalCorruptConfig(BaseModel):
    """Configuration for LocalDPO localized preference pair construction."""

    strategy: Literal["model_inpaint", "procedural_artifact"] = "model_inpaint"
    min_roi_coverage: float = Field(default=0.01, gt=0.0, lt=1.0)
    max_roi_coverage: float = Field(default=0.65, gt=0.0, le=1.0)
    num_regions: int = Field(default=2, ge=1, le=8)
    border_ring_px: int = Field(default=16, ge=0)
    inpaint_strength: float = Field(default=0.65, gt=0.0, le=1.0)
    enable_laplacian_blend: bool = True
    defect_types: tuple[str, ...] = (
        "quantize",
        "blur",
        "seam_noise",
        "pixel_jitter",
        "kelvin_shift",
    )

    @model_validator(mode="after")
    def _validate_coverage_bounds(self) -> LocalCorruptConfig:
        if self.min_roi_coverage >= self.max_roi_coverage:
            raise ValueError(
                f"min_roi_coverage ({self.min_roi_coverage}) must be < "
                f"max_roi_coverage ({self.max_roi_coverage})."
            )
        return self


@dataclass(frozen=True)
class LocalDPOPair:
    """Localized DPO preference pair with per-region masks and coverage metadata."""

    chosen_frames: np.ndarray
    rejected_frames: np.ndarray
    roi_masks: list[np.ndarray]
    union_mask: np.ndarray
    coverage_ratio: float
    strategy: str
    region_bboxes: list[tuple[int, int, int, int]]


def validate_roi_mask_coverage(
    mask: np.ndarray,
    *,
    min_coverage: float = 0.01,
    max_coverage: float = 0.65,
) -> float:
    """Validate Rule R8 spatio-temporal ROI mask coverage ratio."""
    arr = np.asarray(mask, dtype=np.float32)
    if arr.size == 0:
        raise ContractValidationError(
            "Empty ROI mask provided to LocalDPO.",
            agent_fix_hint="Ensure mask has positive shape (T, H, W) or (H, W).",
        )
    cov = float(np.mean(arr > 0.5))
    if cov < min_coverage or cov > max_coverage:
        raise ContractValidationError(
            f"Rule R8 ROI mask coverage {cov:.4f} outside allowed range "
            f"[{min_coverage:.4f}, {max_coverage:.4f}].",
            agent_fix_hint=(
                "Adjust ROI patch sizes or clamp defect face projection so union "
                "coverage stays within [0.01, 0.65]."
            ),
        )
    return cov


def _box_blur_2d(patch: np.ndarray, radius: int = 2) -> np.ndarray:
    """Pure-NumPy separable box blur for float32 RGB image patches."""
    if radius <= 0 or patch.shape[0] < 3 or patch.shape[1] < 3:
        return patch
    acc = np.zeros_like(patch, dtype=np.float32)
    cnt = 0
    h, w = patch.shape[:2]
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ys = slice(max(0, dy), h + min(0, dy))
            xs = slice(max(0, dx), w + min(0, dx))
            yd = slice(max(0, -dy), h - max(0, dy))
            xd = slice(max(0, -dx), w - max(0, dx))
            acc[yd, xd] += patch[ys, xs]
            cnt += 1
    return (acc / max(cnt, 1)).astype(np.float32)


def _feather_mask_2d(mask: np.ndarray, radius: int) -> np.ndarray:
    """Create smooth float32 feather alpha inside binary ROI + border ring."""
    m = (np.asarray(mask) > 0.5).astype(np.float32)
    if radius <= 0:
        return m
    r = min(radius, max(min(m.shape) // 4, 1))
    alpha = _box_blur_2d(m[..., np.newaxis], radius=r)[..., 0]
    # Preserve full weight in core ROI while feathering perimeter
    return np.asarray(np.maximum(m, alpha), dtype=np.float32)


def _ensure_bboxes_coverage(
    height: int,
    width: int,
    bboxes: list[tuple[int, int, int, int]],
    min_cov: float,
    max_cov: float,
) -> list[tuple[int, int, int, int]]:
    """Expand or shrink rectangular ROI boxes until pixel coverage is in [min_cov, max_cov]."""
    total_px = max(height * width, 1)
    boxes = list(bboxes)
    for _ in range(12):
        canvas = np.zeros((height, width), dtype=bool)
        for y0, x0, y1, x1 in boxes:
            canvas[y0:y1, x0:x1] = True
        cov = float(np.mean(canvas))
        if min_cov <= cov <= max_cov:
            return boxes
        factor = 1.35 if cov < min_cov else 0.72
        new_boxes: list[tuple[int, int, int, int]] = []
        for y0, x0, y1, x1 in boxes:
            cy = 0.5 * (y0 + y1)
            cx = 0.5 * (x0 + x1)
            half_h = max(1, round(0.5 * (y1 - y0) * factor))
            half_w = max(1, round(0.5 * (x1 - x0) * factor))
            ny0 = max(0, round(cy) - half_h)
            nx0 = max(0, round(cx) - half_w)
            ny1 = min(height, ny0 + max(2, 2 * half_h))
            nx1 = min(width, nx0 + max(2, 2 * half_w))
            if ny1 <= ny0:
                ny0, ny1 = 0, min(height, max(1, round(total_px * min_cov)))
            if nx1 <= nx0:
                nx0, nx1 = 0, min(width, 2)
            new_boxes.append((ny0, nx0, ny1, nx1))
        boxes = new_boxes
    return boxes


def generate_spatiotemporal_roi_masks(
    height: int,
    width: int,
    num_frames: int,
    *,
    num_regions: int = 2,
    min_coverage: float = 0.01,
    max_coverage: float = 0.65,
    defect_face_mask: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[list[np.ndarray], np.ndarray, list[tuple[int, int, int, int]]]:
    """Generate K spatio-temporal ROI masks ``[T, H, W]`` satisfying Rule R8 coverage.

    When *defect_face_mask* ``(T, H, W)`` or ``(H, W)`` is supplied and has active pixels
    whose coverage falls inside ``[min_coverage, max_coverage]``, uses those
    geometrically anchored regions directly (partitioned into at most *num_regions*);
    otherwise synthesizes deterministic smooth-moving ROI patches clamped cleanly
    into ``[min_coverage, max_coverage]``.
    """
    if height < 4 or width < 4 or num_frames < 1:
        raise ContractValidationError(
            f"Invalid shape for ROI mask generation: T={num_frames}, H={height}, W={width}.",
            agent_fix_hint="Provide video frames with H>=4, W>=4, T>=1.",
        )

    if defect_face_mask is not None:
        dfm = np.asarray(defect_face_mask, dtype=np.float32)
        if dfm.ndim == 2:
            dfm = np.broadcast_to(dfm[np.newaxis, :, :], (num_frames, height, width)).copy()
        if dfm.shape == (num_frames, height, width):
            cov = float(np.mean(dfm > 0.5))
            if min_coverage <= cov <= max_coverage:
                bin_dfm = (dfm > 0.5).astype(np.float32)
                ys, xs = np.nonzero(np.any(bin_dfm > 0.5, axis=0))
                if len(ys) > 0:
                    y0, y1 = int(ys.min()), int(ys.max()) + 1
                    x0, x1 = int(xs.min()), int(xs.max()) + 1
                    region_masks: list[np.ndarray] = []
                    bboxes: list[tuple[int, int, int, int]] = []
                    if num_regions == 1 or (x1 - x0) < 4:
                        region_masks.append(bin_dfm)
                        bboxes.append((y0, x0, y1, x1))
                    else:
                        # Partition active pixels horizontally across requested regions
                        xs_edges = np.linspace(x0, x1, num_regions + 1, dtype=int)
                        for idx in range(num_regions):
                            sx0, sx1 = int(xs_edges[idx]), int(xs_edges[idx + 1])
                            sub = np.zeros_like(bin_dfm)
                            if sx1 > sx0:
                                sub[:, :, sx0:sx1] = bin_dfm[:, :, sx0:sx1]
                            if np.any(sub > 0.5):
                                sy, sx = np.nonzero(np.any(sub > 0.5, axis=0))
                                bboxes.append(
                                    (
                                        int(sy.min()),
                                        int(sx.min()),
                                        int(sy.max()) + 1,
                                        int(sx.max()) + 1,
                                    )
                                )
                                region_masks.append(sub)
                    if region_masks:
                        union = np.clip(np.max(region_masks, axis=0), 0.0, 1.0).astype(np.float32)
                        return region_masks, union, bboxes

    rng = np.random.default_rng(int(seed))
    target_total = 0.5 * (min_coverage + max_coverage)
    per_region_area = max(min_coverage, target_total / max(num_regions, 1))
    side_frac = float(np.sqrt(per_region_area))
    patch_h = max(2, min(height - 1, round(height * side_frac)))
    patch_w = max(2, min(width - 1, round(width * side_frac)))

    initial_boxes: list[tuple[int, int, int, int]] = []
    for _ in range(num_regions):
        y0 = int(rng.integers(0, max(1, height - patch_h)))
        x0 = int(rng.integers(0, max(1, width - patch_w)))
        initial_boxes.append((y0, x0, min(height, y0 + patch_h), min(width, x0 + patch_w)))

    boxes = _ensure_bboxes_coverage(height, width, initial_boxes, min_coverage, max_coverage)
    region_masks_out: list[np.ndarray] = []
    for r_idx, (y0, x0, y1, x1) in enumerate(boxes):
        rm = np.zeros((num_frames, height, width), dtype=np.float32)
        drift_x = int(rng.integers(-2, 3)) if width > (x1 - x0) + 4 else 0
        drift_y = int(rng.integers(-2, 3)) if height > (y1 - y0) + 4 else 0
        for t in range(num_frames):
            phase = (t / max(num_frames - 1, 1)) if num_frames > 1 else 0.0
            dy = round(drift_y * phase * (1 if r_idx % 2 == 0 else -1))
            dx = round(drift_x * phase * (1 if r_idx % 2 == 0 else -1))
            ty0 = max(0, min(height - (y1 - y0), y0 + dy))
            tx0 = max(0, min(width - (x1 - x0), x0 + dx))
            rm[t, ty0 : ty0 + (y1 - y0), tx0 : tx0 + (x1 - x0)] = 1.0
        region_masks_out.append(rm)

    union_mask = np.clip(np.max(region_masks_out, axis=0), 0.0, 1.0).astype(np.float32)
    validate_roi_mask_coverage(union_mask, min_coverage=min_coverage, max_coverage=max_coverage)
    return region_masks_out, union_mask, boxes


def _frames_to_f32_01(frames: np.ndarray) -> tuple[np.ndarray, np.dtype[Any]]:
    """Normalize ``[T, H, W, 3]`` frames to float32 in ``[0, 1]`` plus orig dtype."""
    arr = np.asarray(frames)
    orig_dtype = arr.dtype
    if np.issubdtype(orig_dtype, np.integer):
        return (arr.astype(np.float32) / 255.0).clip(0.0, 1.0), orig_dtype
    return np.clip(arr.astype(np.float32), 0.0, 1.0), orig_dtype


def _restore_dtype(frames_01: np.ndarray, orig_dtype: np.dtype[Any]) -> np.ndarray:
    """Restore original frame dtype (uint8 or float32)."""
    if np.issubdtype(orig_dtype, np.integer):
        return np.clip(np.round(frames_01 * 255.0), 0.0, 255.0).astype(orig_dtype)
    return frames_01.astype(orig_dtype, copy=False)


class LocalDPOPairConstructor:
    """Construct localized preference pairs ``(chosen, rejected, roi_masks)``."""

    def __init__(
        self,
        config: LocalCorruptConfig | None = None,
        *,
        vace_adapter: Any | None = None,
        stitcher: ScalpelStitcher | None = None,
        commercial_only: bool = True,
        require_license_metadata: bool = False,
        license_spdx: str | None = None,
        source_model_id: str | None = None,
    ) -> None:
        self.config = config or LocalCorruptConfig()
        self._vace_adapter = vace_adapter
        self._stitcher = stitcher or ScalpelStitcher(
            StitchConfig(border_ring_px=self.config.border_ring_px)
        )
        self._commercial_only = bool(commercial_only)
        self._require_license_metadata = bool(require_license_metadata)
        if license_spdx is not None or source_model_id is not None:
            assert_commercial_training_license(
                license_spdx=license_spdx,
                source_model_id=source_model_id,
                commercial_only=self._commercial_only,
                require_license_metadata=self._require_license_metadata,
                context="LocalDPOPairConstructor.__init__",
            )

    def construct_pair(
        self,
        chosen_frames: np.ndarray,
        *,
        defect_face_mask: np.ndarray | None = None,
        prompt: str = "",
        seed: int = 42,
        license_spdx: str | None = None,
        source_model_id: str | None = None,
    ) -> LocalDPOPair:
        """Construct a localized preference pair from clean ground-truth frames.

        Raises:
            BackendUnavailableError: (ExitCode 30) when ``strategy="model_inpaint"``
                and no VACE adapter is configured.
            ContractValidationError: (ExitCode 10) when SPDX commercial guard, shape,
                or R8 coverage fails.
        """
        assert_commercial_training_license(
            license_spdx=license_spdx,
            source_model_id=source_model_id,
            commercial_only=self._commercial_only,
            require_license_metadata=self._require_license_metadata,
            context="LocalDPOPairConstructor.construct_pair",
        )
        arr = np.asarray(chosen_frames)
        if arr.ndim != 4 or arr.shape[-1] != 3:
            raise ContractValidationError(
                f"Expected chosen_frames shape [T, H, W, 3], got {arr.shape}.",
                agent_fix_hint="Pass video sequence with shape (T, H, W, 3).",
            )

        num_t, h, w, _ = arr.shape
        region_masks, union_mask, bboxes = generate_spatiotemporal_roi_masks(
            h,
            w,
            num_t,
            num_regions=self.config.num_regions,
            min_coverage=self.config.min_roi_coverage,
            max_coverage=self.config.max_roi_coverage,
            defect_face_mask=defect_face_mask,
            seed=seed,
        )
        cov = validate_roi_mask_coverage(
            union_mask,
            min_coverage=self.config.min_roi_coverage,
            max_coverage=self.config.max_roi_coverage,
        )

        f32_chosen, orig_dtype = _frames_to_f32_01(arr)

        if self.config.strategy == "model_inpaint":
            if self._vace_adapter is None:
                raise BackendUnavailableError(
                    "LocalDPO strategy='model_inpaint' requires a configured VACE adapter "
                    "(VaceTaskMode.MASKED_VIDEO_TO_VIDEO); none was supplied.",
                    agent_fix_hint=(
                        "Inject a live VaceAdapter instance into LocalDPOPairConstructor("
                        "vace_adapter=...) or explicitly select strategy='procedural_artifact' "
                        "for offline CPU artifact synthesis."
                    ),
                )
            f32_rej = self._inpaint_rejected_frames(
                f32_chosen, region_masks, union_mask, bboxes, prompt=prompt, seed=seed
            )
        else:
            f32_rej = self._corrupt_procedural_frames(
                f32_chosen, region_masks, union_mask, seed=seed
            )

        rej_out = _restore_dtype(f32_rej, orig_dtype)
        chosen_out = arr.copy()

        probe = get_probe()
        if probe is not None and probe.active:
            probe.log_scalar("train/local_dpo_roi_coverage", cov)

        return LocalDPOPair(
            chosen_frames=chosen_out,
            rejected_frames=rej_out,
            roi_masks=region_masks,
            union_mask=union_mask,
            coverage_ratio=cov,
            strategy=self.config.strategy,
            region_bboxes=bboxes,
        )

    def _inpaint_rejected_frames(
        self,
        f32_chosen: np.ndarray,
        region_masks: list[np.ndarray],
        union_mask: np.ndarray,
        bboxes: list[tuple[int, int, int, int]],
        *,
        prompt: str,
        seed: int,
    ) -> np.ndarray:
        """Invoke VaceAdapter (MV2V) + Lab color border match + optional ScalpelStitcher."""
        assert self._vace_adapter is not None
        num_t, h, w, _ = f32_chosen.shape

        vcu_payload = VCUPayload(
            reference_frames=f32_chosen,
            spatiotemporal_mask=union_mask,
            task_mode=VaceTaskMode.MASKED_VIDEO_TO_VIDEO,
        )
        gen_cfg = VideoGenerationConfig(
            seed=seed,
            width=w,
            height=h,
            num_frames=num_t,
            extra={"strength": self.config.inpaint_strength, "vcu": vcu_payload},
        )
        # Try prepare_conditions if FGPPs unavailable; build lightweight PreparedConditionPayload
        cam = CameraParams(
            fx=float(w),
            fy=float(w),
            cx=w * 0.5,
            cy=h * 0.5,
            width=w,
            height=h,
        )
        fgpp_dummy_seq = FGPPSequence(
            frames=[
                FGPPFrame(
                    camera=cam,
                    depth=np.ones((h, w), dtype=np.float32),
                    base_color=f32_chosen[t].astype(np.float16),
                    frame_index=t,
                )
                for t in range(num_t)
            ]
        )
        if hasattr(self._vace_adapter, "prepare_conditions"):
            cond = self._vace_adapter.prepare_conditions(fgpp_dummy_seq, gen_cfg)
            cond.text_prompt = prompt
            cond.extra["vcu_payload"] = vcu_payload
            cond.extra["spatiotemporal_mask"] = union_mask
        else:
            cond = PreparedConditionPayload(
                text_prompt=prompt,
                extra={"vcu_payload": vcu_payload, "spatiotemporal_mask": union_mask},
            )

        vid_res = self._vace_adapter.generate(cond, gen_cfg)
        inpainted_f32, _ = _frames_to_f32_01(vid_res.frames_srgb_u8)
        if inpainted_f32.shape != f32_chosen.shape:
            inpainted_f32 = f32_chosen.copy()

        # Blend back strictly inside ROI + border ring
        out = f32_chosen.copy()
        ring_px = (
            max(1, min(self.config.border_ring_px, max(h, w) // 4))
            if self.config.border_ring_px > 0
            else 0
        )
        for t in range(num_t):
            bin_m = union_mask[t] > 0.5
            if not np.any(bin_m):
                continue
            matched = border_ring_lab_match(
                inpainted_f32[t], f32_chosen[t], bin_m, ring_width_px=max(1, ring_px)
            )
            alpha = _feather_mask_2d(bin_m, radius=max(1, ring_px // 4))[..., np.newaxis]
            out[t] = alpha * matched + (1.0 - alpha) * f32_chosen[t]

        if self.config.enable_laplacian_blend and bboxes:
            ref_lists: list[list[RefinementResult]] = []
            for t in range(num_t):
                frame_refs: list[RefinementResult] = []
                for idx, (y0, x0, y1, x1) in enumerate(bboxes):
                    patch = out[t, y0:y1, x0:x1].astype(np.float32)
                    frame_refs.append(
                        RefinementResult(
                            refined_acescg=patch,
                            region=AnatomicalRegion.FULL_BODY,
                            fusion_method=FusionMethod.LAPLACIAN_FREQUENCY,
                            quality_score=0.45,
                            frame_index=t,
                            bbox_xyxy=np.array([x0, y0, x1, y1], dtype=np.float32),
                        )
                    )
                    del idx
                ref_lists.append(frame_refs)
            stitched, _ = self._stitcher.stitch_sequence(out, ref_lists)
            # Re-lock outside dilated region so untouched pixels remain bit-clean
            ring_alpha = (
                _feather_mask_2d(union_mask.max(axis=0) > 0.5, radius=max(1, ring_px // 4)) > 1e-4
            )
            out[:, ring_alpha] = np.clip(stitched[:, ring_alpha], 0.0, 1.0)
        return out

    def _corrupt_procedural_frames(
        self,
        f32_chosen: np.ndarray,
        region_masks: list[np.ndarray],
        union_mask: np.ndarray,
        *,
        seed: int,
    ) -> np.ndarray:
        """Synthesize multi-mode artifacts strictly inside ROI regions."""
        rng = np.random.default_rng(int(seed))
        num_t, h, w, _ = f32_chosen.shape
        out = f32_chosen.copy()
        ring_px = (
            max(1, min(self.config.border_ring_px, max(h, w) // 4))
            if self.config.border_ring_px > 0
            else 0
        )
        defects = self.config.defect_types or ("quantize", "blur", "seam_noise")

        for r_idx, rm in enumerate(region_masks):
            defect = defects[(int(seed) + r_idx) % len(defects)]
            for t in range(num_t):
                bin_m = rm[t] > 0.5
                if not np.any(bin_m):
                    continue
                patch = out[t].copy()
                if defect == "quantize":
                    levels = 6.0
                    patch = np.round(patch * levels) / levels
                elif defect == "blur":
                    patch = _box_blur_2d(patch, radius=2)
                elif defect == "seam_noise":
                    patch = np.clip(
                        patch + rng.normal(0.0, 0.12, size=patch.shape).astype(np.float32),
                        0.0,
                        1.0,
                    )
                elif defect == "pixel_jitter":
                    dx = 2 if (t % 2 == 0) else -2
                    patch = np.roll(patch, shift=dx, axis=1)
                elif defect == "kelvin_shift":
                    ratio = np.array([1.22, 1.0, 0.78], dtype=np.float32)
                    patch = np.clip(patch * ratio[np.newaxis, np.newaxis, :], 0.0, 1.0)
                else:
                    patch = _box_blur_2d(patch, radius=2)

                if ring_px > 0:
                    patch = border_ring_lab_match(
                        patch, out[t], bin_m, ring_width_px=min(ring_px, 4)
                    )
                feather_r = max(1, ring_px // 4) if ring_px > 0 else 0
                alpha = _feather_mask_2d(bin_m, radius=feather_r)[..., np.newaxis]
                out[t] = np.clip(alpha * patch + (1.0 - alpha) * out[t], 0.0, 1.0)

        # Guarantee zero leakage far outside ROI union
        union_feather_r = max(1, ring_px // 4) if ring_px > 0 else 0
        dilated = np.stack(
            [
                _feather_mask_2d(union_mask[t] > 0.5, radius=union_feather_r) > 1e-5
                for t in range(num_t)
            ],
            axis=0,
        )
        out[~dilated] = f32_chosen[~dilated]
        return out


def _load_video_frames_from_path(v_path: Path) -> np.ndarray:
    """Load ``[T, H, W, 3]`` video frames from a ``.npy`` file, image folder, or video file."""
    if not v_path.exists():
        raise AssetNotFoundError(
            f"Input video path not found: {v_path}",
            agent_fix_hint="Provide an existing .npy array, frame directory, or video file at video_path.",
        )

    if v_path.is_dir():
        img_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        img_files = sorted(
            p for p in v_path.iterdir() if p.is_file() and p.suffix.lower() in img_exts
        )
        if not img_files:
            raise AssetNotFoundError(
                f"No image frames found in directory: {v_path}",
                agent_fix_hint="Populate the directory with .png/.jpg RGB frame images.",
            )
        try:
            from PIL import Image
        except ImportError as exc:
            raise BackendUnavailableError(
                "Pillow is required to load image frames from a directory.",
                agent_fix_hint="Install Pillow or pass a .npy array via video_path.",
            ) from exc
        loaded = [np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in img_files]
        return np.stack(loaded, axis=0)

    suffix = v_path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(str(v_path), allow_pickle=False)
        return np.asarray(arr)

    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        try:
            from PIL import Image
        except ImportError as exc:
            raise BackendUnavailableError(
                "Pillow is required to load image files for LocalDPO.",
                agent_fix_hint="Install Pillow or pass a .npy array via video_path.",
            ) from exc
        img = np.asarray(Image.open(v_path).convert("RGB"), dtype=np.uint8)
        return img[np.newaxis, ...]

    try:
        import cv2
    except ImportError as exc:
        raise BackendUnavailableError(
            f"OpenCV (cv2) is required to decode video file '{v_path}'.",
            agent_fix_hint="Install opencv-python-headless (synapse[image]) or pass a .npy array.",
        ) from exc

    cap = cv2.VideoCapture(str(v_path))
    if not cap.isOpened():
        raise AssetNotFoundError(
            f"Failed to open video file: {v_path}",
            agent_fix_hint="Verify the video file is readable and uses a supported codec.",
        )
    decoded: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            decoded.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not decoded:
        raise ContractValidationError(
            f"Video file '{v_path}' contained 0 decodable frames.",
            agent_fix_hint="Provide a non-empty video file or .npy array.",
        )
    return np.stack(decoded, axis=0).astype(np.uint8, copy=False)


def run_local_dpo_construct_job(
    *,
    strategy: str = "procedural_artifact",
    video_path: str | Path | None = None,
    frames: np.ndarray | None = None,
    num_frames: int = 5,
    height: int = 32,
    width: int = 32,
    num_regions: int = 2,
    seed: int = 42,
    prompt: str = "localized geometry refinement",
    sample_id: str = "local_dpo_0000",
    output_dir: str | Path | None = None,
    vace_adapter: VaceAdapter | Any | None = None,
    serving_url: str | None = None,
    model_path: str | Path | None = None,
    defect_face_mask: np.ndarray | None = None,
    license_spdx: str | None = None,
    source_model_id: str | None = None,
    commercial_only: bool = True,
    require_license_metadata: bool = False,
) -> dict[str, Any]:
    """Shared LocalDPO pair construction job used by CLI and RFC-0039 stages."""
    strategy_lit: Literal["model_inpaint", "procedural_artifact"] = (
        "model_inpaint" if strategy == "model_inpaint" else "procedural_artifact"
    )

    assert_commercial_training_license(
        license_spdx=license_spdx,
        source_model_id=source_model_id,
        commercial_only=commercial_only,
        require_license_metadata=require_license_metadata,
        context=f"run_local_dpo_construct_job({sample_id})",
    )

    if frames is not None:
        video_frames = np.asarray(frames)
    elif video_path:
        video_frames = _load_video_frames_from_path(Path(video_path))
    else:
        if num_frames < 1 or height < 8 or width < 8:
            raise ContractValidationError(
                f"Invalid video dimensions ({num_frames}, {height}, {width}).",
                agent_fix_hint="Pass num_frames >= 1 and height, width >= 8.",
            )
        rng = np.random.default_rng(int(seed))
        video_frames = rng.integers(32, 224, size=(num_frames, height, width, 3), dtype=np.uint8)

    resolved_vace: Any | None = vace_adapter
    vace_backend_kind: str | None = None
    if strategy_lit == "model_inpaint":
        if resolved_vace is not None:
            inner_backend = getattr(resolved_vace, "_backend", None)
            vace_backend_kind = (
                type(inner_backend).__name__
                if inner_backend is not None
                else type(resolved_vace).__name__
            )
        elif serving_url is not None and str(serving_url).strip():
            resolved_vace = VaceAdapter(
                backend=FoundaryVaceBackend(endpoint_url=str(serving_url).strip()),
                task_mode=VaceTaskMode.MASKED_VIDEO_TO_VIDEO,
            )
            vace_backend_kind = "foundary_http"
        elif model_path is not None and str(model_path).strip():
            resolved_vace = VaceAdapter(
                backend=DiffusersVaceBackend(model_path=model_path),
                task_mode=VaceTaskMode.MASKED_VIDEO_TO_VIDEO,
            )
            vace_backend_kind = "diffusers_local"

    cfg = LocalCorruptConfig(
        strategy=strategy_lit,
        num_regions=int(num_regions),
    )
    constructor = LocalDPOPairConstructor(
        cfg,
        vace_adapter=resolved_vace,
        commercial_only=commercial_only,
        require_license_metadata=require_license_metadata,
    )
    pair = constructor.construct_pair(
        video_frames,
        defect_face_mask=defect_face_mask,
        prompt=prompt,
        seed=int(seed),
        license_spdx=license_spdx,
        source_model_id=source_model_id,
    )

    output_dir_str: str | None = None
    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "chosen.npy", pair.chosen_frames)
        np.save(out_dir / "rejected.npy", pair.rejected_frames)
        np.save(out_dir / "union_mask.npy", pair.union_mask)
        if pair.roi_masks:
            np.save(out_dir / "region_masks.npy", np.stack(pair.roi_masks, axis=0))
        output_dir_str = str(out_dir)

    return {
        "sample_id": sample_id,
        "strategy": strategy_lit,
        "vace_backend": vace_backend_kind,
        "chosen_shape": list(pair.chosen_frames.shape),
        "rejected_shape": list(pair.rejected_frames.shape),
        "union_mask_shape": list(pair.union_mask.shape),
        "roi_count": len(pair.roi_masks),
        "roi_coverage": round(float(pair.coverage_ratio), 6),
        "output_dir": output_dir_str,
    }
