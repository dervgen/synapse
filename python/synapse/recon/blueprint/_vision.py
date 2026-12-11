# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Pure-NumPy computer-vision operators for SYN-RFC-0077 blueprint ingestion.

Covers:
- Calibration frame (``#CCCCCC``) detection & interior workspace cropping.
- Orthographic silhouette envelope extraction & ``NEG-BP02`` haze/clutter check.
- ``NEG-BP01`` cross-view scale consistency & Contact Sheet per-cell anti-jitter alignment.
- 4-color HSV semantic topology guide separation with 3x3 anti-aliasing cleanup.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError
from synapse.models.decontam import compute_image_simhash64
from synapse.recon.blueprint.schema import (
    CalibrationFrameSpec,
    ColorLegendSpec,
    OrthoViewId,
    SliceSheetSpec,
)

HORIZONTAL_RING_VIEWS: frozenset[str] = frozenset(
    {"front", "back", "left", "right", "side", "dorsal", "palmar"}
)


@dataclass(frozen=True)
class CalibrationBox:
    """Cropped interior workspace region extracted from an aligned blueprint image."""

    x0: int
    y0: int
    x1: int
    y1: int
    frame_detected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "x0": self.x0,
            "y0": self.y0,
            "x1": self.x1,
            "y1": self.y1,
            "frame_detected": self.frame_detected,
        }


@dataclass(frozen=True)
class OrthoEnvelope:
    """Normalized silhouette bounding box and per-row span profile of an orthographic view."""

    view_id: OrthoViewId
    width_px: int
    height_px: int
    bbox_norm: tuple[float, float, float, float]  # (x0, y0, x1, y1) in [0, 1]
    row_x_min: np.ndarray  # [H] float32 normalized in [0, 1], NaN if row empty
    row_x_max: np.ndarray  # [H] float32 normalized in [0, 1], NaN if row empty
    gray_haze_ratio: float
    ink_density_ratio: float
    calibration_box: CalibrationBox
    simhash64: str
    sha256: str

    @property
    def norm_width(self) -> float:
        return max(0.0, self.bbox_norm[2] - self.bbox_norm[0])

    @property
    def norm_height(self) -> float:
        return max(0.0, self.bbox_norm[3] - self.bbox_norm[1])

    def span_at_height_t(self, t: float) -> tuple[float, float] | None:
        """Query horizontal ``(x_min, x_max)`` at normalized physical height ``t in [0, 1]``."""
        y0_n, y1_n = self.bbox_norm[1], self.bbox_norm[3]
        if y1_n <= y0_n or self.height_px <= 0:
            return None
        y_norm = y1_n - float(np.clip(t, 0.0, 1.0)) * (y1_n - y0_n)
        y_idx = int(np.clip(round(y_norm * (self.height_px - 1)), 0, self.height_px - 1))
        lo = max(0, y_idx - 2)
        hi = min(self.height_px, y_idx + 3)
        xs_min = self.row_x_min[lo:hi]
        xs_max = self.row_x_max[lo:hi]
        valid = np.isfinite(xs_min) & np.isfinite(xs_max)
        if not np.any(valid):
            return None
        return float(np.median(xs_min[valid])), float(np.median(xs_max[valid]))

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "width_px": self.width_px,
            "height_px": self.height_px,
            "bbox_norm": [round(v, 5) for v in self.bbox_norm],
            "norm_width": round(self.norm_width, 5),
            "norm_height": round(self.norm_height, 5),
            "gray_haze_ratio": round(self.gray_haze_ratio, 5),
            "ink_density_ratio": round(self.ink_density_ratio, 5),
            "frame_detected": self.calibration_box.frame_detected,
            "simhash64": self.simhash64,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class CrossViewConsistencyReport:
    """Pairwise orthographic view scale consistency metrics (``NEG-BP01``)."""

    passed: bool
    max_drift_ratio: float
    threshold: float
    comparisons: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "max_drift_ratio": round(self.max_drift_ratio, 5),
            "threshold": self.threshold,
            "comparisons": self.comparisons,
        }


@dataclass(frozen=True)
class SliceCellReport:
    """Diagnostics and soft-calibration transform for one Contact Sheet slice cell."""

    index: int
    row: int
    col: int
    t: float
    solid_ratio: float
    bbox_norm: tuple[float, float, float, float] | None
    envelope_drift_ratio: float
    applied_shift_x: float
    applied_scale_x: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "row": self.row,
            "col": self.col,
            "t": round(self.t, 5),
            "solid_ratio": round(self.solid_ratio, 5),
            "bbox_norm": [round(v, 5) for v in self.bbox_norm] if self.bbox_norm else None,
            "envelope_drift_ratio": round(self.envelope_drift_ratio, 5),
            "applied_shift_x": round(self.applied_shift_x, 5),
            "applied_scale_x": round(self.applied_scale_x, 5),
        }


@dataclass(frozen=True)
class DecodedSliceStack:
    """Aligned binary solid masks extracted from one Contact Sheet."""

    axis: str
    t_values: np.ndarray  # [N] float32
    masks: np.ndarray  # [N, H, W] bool (True = solid material, False = air/cavity)
    cells: list[SliceCellReport]
    max_envelope_drift: float
    sha256: str
    simhash64: str

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "num_slices": int(self.masks.shape[0]),
            "cell_resolution_px": [int(self.masks.shape[1]), int(self.masks.shape[2])],
            "max_envelope_drift": round(self.max_envelope_drift, 5),
            "sha256": self.sha256,
            "simhash64": self.simhash64,
            "cells": [c.to_dict() for c in self.cells],
        }


@dataclass(frozen=True)
class ColorChannelMasks:
    """Separated 4-color semantic topology guide masks."""

    sharp_crease: np.ndarray  # [H, W] bool (#FF0000 red)
    edge_loop: np.ndarray  # [H, W] bool (#0066FF blue)
    uv_seam: np.ndarray  # [H, W] bool (#00B84C green)
    base_wire: np.ndarray  # [H, W] bool (#000000 black)

    def pixel_counts(self) -> dict[str, int]:
        return {
            "sharp_crease": int(np.sum(self.sharp_crease)),
            "edge_loop": int(np.sum(self.edge_loop)),
            "uv_seam": int(np.sum(self.uv_seam)),
            "base_wire": int(np.sum(self.base_wire)),
        }


def _luminance(rgb_u8: np.ndarray) -> np.ndarray:
    rgb = rgb_u8.astype(np.float32)
    lum: np.ndarray = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    return lum


def _outer_contiguous_run(indices: np.ndarray, *, from_start: bool) -> tuple[int, int]:
    """Return ``(start, end)`` inclusive of the outermost contiguous run in sorted 1D indices."""
    if from_start:
        start = int(indices[0])
        end = start
        for val in indices[1:]:
            iv = int(val)
            if iv <= end + 2:
                end = iv
            else:
                break
        return start, end
    end = int(indices[-1])
    start = end
    for val in indices[-2::-1]:
        iv = int(val)
        if iv >= start - 2:
            start = iv
        else:
            break
    return start, end


def detect_and_crop_calibration_frame(
    rgb_u8: np.ndarray,
    spec: CalibrationFrameSpec,
) -> tuple[np.ndarray, CalibrationBox]:
    """Detect the outer ``#CCCCCC`` calibration frame and crop the clean interior workspace."""
    h, w, _ = rgb_u8.shape
    if not spec.present or min(h, w) < 16:
        return rgb_u8, CalibrationBox(0, 0, w, h, frame_detected=False)

    target = np.asarray(spec.frame_rgb, dtype=np.int16).reshape(1, 1, 3)
    diff = np.max(np.abs(rgb_u8.astype(np.int16) - target), axis=-1)
    is_frame = diff <= int(spec.color_tolerance)

    max_band_y = max(4, round(h * min(spec.margin_ratio + 0.08, 0.30)))
    max_band_x = max(4, round(w * min(spec.margin_ratio + 0.08, 0.30)))

    row_frac = np.mean(is_frame, axis=1)
    col_frac = np.mean(is_frame, axis=0)

    top_hits = np.flatnonzero(row_frac[:max_band_y] >= 0.45)
    bot_hits = np.flatnonzero(row_frac[h - max_band_y :] >= 0.45) + (h - max_band_y)
    left_hits = np.flatnonzero(col_frac[:max_band_x] >= 0.45)
    right_hits = np.flatnonzero(col_frac[w - max_band_x :] >= 0.45) + (w - max_band_x)

    if len(top_hits) > 0 and len(bot_hits) > 0 and len(left_hits) > 0 and len(right_hits) > 0:
        top_s, top_e = _outer_contiguous_run(top_hits, from_start=True)
        bot_s, bot_e = _outer_contiguous_run(bot_hits, from_start=False)
        left_s, left_e = _outer_contiguous_run(left_hits, from_start=True)
        right_s, right_e = _outer_contiguous_run(right_hits, from_start=False)

        # Reject internal grid dividers (e.g. borderless 8x8 Contact Sheets at 12.5%) whose
        # exterior margin contains slice foreground ink or perpendicular grid lines.
        exterior_mask = np.zeros((h, w), dtype=bool)
        if top_s > 2:
            exterior_mask[: top_s - 1, :] = True
        if bot_e < h - 3:
            exterior_mask[bot_e + 2 :, :] = True
        if left_s > 2:
            exterior_mask[:, : left_s - 1] = True
        if right_e < w - 3:
            exterior_mask[:, right_e + 2 :] = True
        if np.any(exterior_mask):
            lum = _luminance(rgb_u8)
            ext_non_white_ratio = float(np.mean(lum[exterior_mask] < 238.0))
            if ext_non_white_ratio >= 0.02:
                return rgb_u8, CalibrationBox(0, 0, w, h, frame_detected=False)

        # A flush 0-margin outer border (e.g. blank Contact Sheet template drawn at pixels 0..2)
        # does not need cropping; preserving exact WxH avoids shifting uniform grid boundaries.
        if top_s <= 1 and bot_e >= h - 2 and left_s <= 1 and right_e >= w - 2:
            return rgb_u8, CalibrationBox(x0=0, y0=0, x1=w, y1=h, frame_detected=True)

        pad = 2
        y0 = top_e + pad
        y1 = bot_s - pad
        x0 = left_e + pad
        x1 = right_s - pad
        if y1 - y0 >= 8 and x1 - x0 >= 8:
            box = CalibrationBox(x0=x0, y0=y0, x1=x1, y1=y1, frame_detected=True)
            return rgb_u8[y0:y1, x0:x1], box

    return rgb_u8, CalibrationBox(0, 0, w, h, frame_detected=False)


def extract_ortho_envelope(
    rgb_u8: np.ndarray,
    *,
    view_id: OrthoViewId,
    calibration_spec: CalibrationFrameSpec,
    sha256: str,
    max_gray_haze_ratio: float = 0.28,
    max_ink_density_ratio: float = 0.45,
) -> OrthoEnvelope:
    """Extract normalized silhouette envelope & run ``NEG-BP02`` hidden-line contamination check."""
    cropped, cal_box = detect_and_crop_calibration_frame(rgb_u8, calibration_spec)
    h, w, _ = cropped.shape
    lum = _luminance(cropped)
    sat = np.max(cropped.astype(np.int16), axis=-1) - np.min(cropped.astype(np.int16), axis=-1)

    fg_mask = lum < 238.0
    if not np.any(fg_mask):
        raise ContractValidationError(
            f"NEG-BP02 violation: orthographic view '{view_id}' contains no visible foreground.",
            agent_fix_hint=f"Regenerate '{view_id}' with crisp #000000 wireframe lines on #FFFFFF.",
        )

    ys, xs = np.nonzero(fg_mask)
    y0, y1 = int(np.min(ys)), int(np.max(ys)) + 1
    x0, x1 = int(np.min(xs)), int(np.max(xs)) + 1

    roi_lum = lum[y0:y1, x0:x1]
    roi_sat = sat[y0:y1, x0:x1]
    gray_haze = (roi_sat <= 18) & (roi_lum >= 95.0) & (roi_lum <= 220.0)
    dark_ink = roi_lum < 75.0
    gray_haze_ratio = float(np.mean(gray_haze))
    ink_density_ratio = float(np.mean(dark_ink))

    if gray_haze_ratio > max_gray_haze_ratio:
        raise ContractValidationError(
            f"NEG-BP02 violation: view '{view_id}' exhibits excessive gray haze / see-through "
            f"back-line clutter (ratio={gray_haze_ratio:.3f} > {max_gray_haze_ratio:.3f}).",
            agent_fix_hint=(
                f"Regenerate '{view_id}' with strict hidden-line removal enabled, solid opaque "
                "white surface occlusion, and zero shading gradients."
            ),
        )
    if ink_density_ratio > max_ink_density_ratio:
        raise ContractValidationError(
            f"NEG-BP02 violation: view '{view_id}' has over-dense ink / un-occluded wireframe "
            f"clutter (ratio={ink_density_ratio:.3f} > {max_ink_density_ratio:.3f}).",
            agent_fix_hint=(
                f"Regenerate '{view_id}' with cleaner quad wireframe spacing and no back-facing "
                "see-through mesh lines."
            ),
        )

    row_x_min = np.full((h,), np.nan, dtype=np.float32)
    row_x_max = np.full((h,), np.nan, dtype=np.float32)
    has_row = np.any(fg_mask, axis=1)
    if np.any(has_row):
        first_x = np.argmax(fg_mask, axis=1)
        last_x = w - 1 - np.argmax(fg_mask[:, ::-1], axis=1)
        denom_x = float(max(w - 1, 1))
        row_x_min[has_row] = first_x[has_row].astype(np.float32) / denom_x
        row_x_max[has_row] = last_x[has_row].astype(np.float32) / denom_x

    denom_w = float(max(w, 1))
    denom_h = float(max(h, 1))
    bbox_norm = (x0 / denom_w, y0 / denom_h, x1 / denom_w, y1 / denom_h)
    simhash64 = compute_image_simhash64(cropped)

    return OrthoEnvelope(
        view_id=view_id,
        width_px=w,
        height_px=h,
        bbox_norm=bbox_norm,
        row_x_min=row_x_min,
        row_x_max=row_x_max,
        gray_haze_ratio=gray_haze_ratio,
        ink_density_ratio=ink_density_ratio,
        calibration_box=cal_box,
        simhash64=simhash64,
        sha256=sha256,
    )


def check_cross_view_consistency(
    envelopes: list[OrthoEnvelope],
    *,
    max_view_drift: float = 0.08,
) -> CrossViewConsistencyReport:
    """Enforce ``NEG-BP01`` orthographic cross-view height/width scale consistency."""
    by_id: dict[str, OrthoEnvelope] = {e.view_id: e for e in envelopes}
    comparisons: list[dict[str, Any]] = []
    worst_drift = 0.0
    worst_detail = ""

    horiz = [e for e in envelopes if e.view_id in HORIZONTAL_RING_VIEWS]
    if len(horiz) >= 2:
        ref = by_id.get("front") or by_id.get("dorsal") or horiz[0]
        ref_h = max(ref.norm_height, 1e-6)
        for other in horiz:
            if other.view_id == ref.view_id:
                continue
            drift = abs(other.norm_height - ref.norm_height) / ref_h
            comparisons.append(
                {
                    "pair": f"{ref.view_id}_vs_{other.view_id}",
                    "metric": "height_ratio",
                    "ref_val": round(ref.norm_height, 5),
                    "cmp_val": round(other.norm_height, 5),
                    "drift_ratio": round(drift, 5),
                }
            )
            if drift > worst_drift:
                worst_drift = drift
                worst_detail = (
                    f"view '{other.view_id}' height ({other.norm_height:.3f}) drifts by "
                    f"{drift * 100:.1f}% vs '{ref.view_id}' ({ref.norm_height:.3f})"
                )

    for a_id, b_id in (
        ("front", "back"),
        ("dorsal", "palmar"),
        ("front", "top"),
        ("front", "bottom"),
    ):
        if a_id in by_id and b_id in by_id:
            va, vb = by_id[a_id], by_id[b_id]
            drift = abs(vb.norm_width - va.norm_width) / max(va.norm_width, 1e-6)
            comparisons.append(
                {
                    "pair": f"{a_id}_vs_{b_id}",
                    "metric": "width_ratio",
                    "ref_val": round(va.norm_width, 5),
                    "cmp_val": round(vb.norm_width, 5),
                    "drift_ratio": round(drift, 5),
                }
            )
            if drift > worst_drift:
                worst_drift = drift
                worst_detail = (
                    f"view '{b_id}' width ({vb.norm_width:.3f}) drifts by "
                    f"{drift * 100:.1f}% vs '{a_id}' ({va.norm_width:.3f})"
                )

    if worst_drift > max_view_drift:
        raise ContractValidationError(
            f"NEG-BP01 cross-view consistency failure ({worst_drift * 100:.1f}% > "
            f"{max_view_drift * 100:.1f}%): {worst_detail}.",
            agent_fix_hint=(
                f"Regenerate the drifted orthographic view anchored to Ref 1 so bounding-box "
                f"proportions match within <= {max_view_drift * 100:.0f}%."
            ),
        )

    return CrossViewConsistencyReport(
        passed=True,
        max_drift_ratio=worst_drift,
        threshold=max_view_drift,
        comparisons=comparisons,
    )


def _binary_morph_close_3x3(mask: np.ndarray) -> np.ndarray:
    """Pure-NumPy 3x3 morphological closing to seal 1-2px anti-aliased boundary pinholes."""
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    dilated = np.zeros_like(mask, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            dilated |= padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    pad_d = np.pad(dilated, 1, mode="constant", constant_values=False)
    eroded = np.ones_like(mask, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            eroded &= pad_d[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    return eroded


def _affine_align_mask_x(
    mask: np.ndarray,
    *,
    src_cx: float,
    src_w: float,
    dst_cx: float,
    dst_w: float,
) -> np.ndarray:
    """Softly align a 2D slice mask horizontally onto target orthographic envelope."""
    _, w = mask.shape
    if src_w <= 1e-6 or dst_w <= 1e-6:
        return mask.copy()
    scale = dst_w / src_w
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    src_xs = (xs - float(dst_cx)) / float(scale) + float(src_cx)
    src_idx = np.round(src_xs * float(w - 1)).astype(np.int64)
    in_bounds = (src_idx >= 0) & (src_idx < w)
    clipped = np.clip(src_idx, 0, w - 1)
    aligned = mask[:, clipped]
    aligned[:, ~in_bounds] = False
    return aligned


def _affine_align_mask_y(
    mask: np.ndarray,
    *,
    src_cy: float,
    src_h: float,
    dst_cy: float,
    dst_h: float,
) -> np.ndarray:
    """Softly align a 2D slice mask vertically onto target orthographic depth envelope."""
    h, _ = mask.shape
    if src_h <= 1e-6 or dst_h <= 1e-6:
        return mask.copy()
    scale = dst_h / src_h
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
    src_ys = (ys - float(dst_cy)) / float(scale) + float(src_cy)
    src_idx = np.round(src_ys * float(h - 1)).astype(np.int64)
    in_bounds = (src_idx >= 0) & (src_idx < h)
    clipped = np.clip(src_idx, 0, h - 1)
    aligned = mask[clipped, :]
    aligned[~in_bounds, :] = False
    return aligned


def split_contact_sheet_and_align(
    rgb_u8: np.ndarray,
    spec: SliceSheetSpec,
    *,
    sha256: str,
    ortho_envelopes: list[OrthoEnvelope] | None = None,
    calibration_spec: CalibrationFrameSpec | None = None,
    max_slice_drift: float = 0.10,
) -> DecodedSliceStack:
    """Split a Contact Sheet into ``R*C`` slice masks, check ``NEG-BP01`` drift & soft-align."""
    work_rgb = rgb_u8
    if calibration_spec is not None and calibration_spec.present:
        work_rgb, _ = detect_and_crop_calibration_frame(rgb_u8, calibration_spec)

    h, w, _ = work_rgb.shape
    rows, cols = spec.grid_rows, spec.grid_cols
    cell_h_raw = h // rows
    cell_w_raw = w // cols
    inset = max(spec.divider_px // 2 + 2, spec.cell_margin_px)
    inner_h = cell_h_raw - 2 * inset
    inner_w = cell_w_raw - 2 * inset
    if inner_h < 8 or inner_w < 8:
        raise ContractValidationError(
            f"Contact sheet {w}x{h} too small for {rows}x{cols} grid with inset={inset}px.",
            agent_fix_hint="Export a 4K (4096x4096) contact sheet or reduce grid/divider settings.",
        )

    env_map = {e.view_id: e for e in (ortho_envelopes or [])}
    ref_env: OrthoEnvelope | None = None
    depth_env: OrthoEnvelope | None = None
    if spec.axis == "Y":
        ref_env = env_map.get("front") or env_map.get("dorsal")
        depth_env = env_map.get("side") or env_map.get("right") or env_map.get("left")

    n_cells = rows * cols
    t0, t1 = spec.t_range
    t_vals = np.linspace(t0, t1, n_cells, dtype=np.float32)
    if spec.order == "top_to_bottom_ltr":
        t_vals = t_vals[::-1].copy()

    masks = np.zeros((n_cells, inner_h, inner_w), dtype=bool)
    cell_reports: list[SliceCellReport] = []
    max_drift = 0.0
    non_empty_cells = 0

    for idx in range(n_cells):
        r = idx // cols
        c = idx % cols
        y_start = min(h - inner_h, round(r * h / rows) + inset)
        x_start = min(w - inner_w, round(c * w / cols) + inset)
        cell_rgb = work_rgb[y_start : y_start + inner_h, x_start : x_start + inner_w]
        lum = _luminance(cell_rgb)
        # Threshold at 160 keeps #404040 solid fill (lum=64) crisp while rejecting #CCCCCC dividers (lum=204)
        solid = _binary_morph_close_3x3(lum < 160.0)
        solid_ratio = float(np.mean(solid))
        t_i = float(t_vals[idx])

        bbox_norm: tuple[float, float, float, float] | None = None
        drift_ratio = 0.0
        shift_x = 0.0
        scale_x = 1.0

        if np.any(solid):
            non_empty_cells += 1
            ys, xs = np.nonzero(solid)
            cy0, cy1 = int(np.min(ys)), int(np.max(ys)) + 1
            cx0, cx1 = int(np.min(xs)), int(np.max(xs)) + 1
            bx0, by0 = cx0 / float(inner_w), cy0 / float(inner_h)
            bx1, by1 = cx1 / float(inner_w), cy1 / float(inner_h)
            bbox_norm = (bx0, by0, bx1, by1)

            if ref_env is not None:
                expected_span = ref_env.span_at_height_t(t_i)
                if expected_span is not None:
                    exp_x0, exp_x1 = expected_span
                    exp_w = max(exp_x1 - exp_x0, 1e-6)
                    exp_cx = 0.5 * (exp_x0 + exp_x1)
                    src_w = max(bx1 - bx0, 1e-6)
                    src_cx = 0.5 * (bx0 + bx1)
                    ref_total_w = max(ref_env.norm_width, 1e-6)
                    drift_ratio = max(
                        abs(src_w - exp_w) / ref_total_w,
                        abs(src_cx - exp_cx) / ref_total_w,
                    )
                    if drift_ratio > max_slice_drift:
                        raise ContractValidationError(
                            f"NEG-BP01 slice drift failure at cell (row={r}, col={c}, t={t_i:.3f}) "
                            f"on axis '{spec.axis}': drift={drift_ratio * 100:.1f}% > "
                            f"{max_slice_drift * 100:.1f}%.",
                            agent_fix_hint=(
                                f"Regenerate or edit Contact Sheet cell (row={r}, col={c}) at "
                                f"t={t_i:.3f} so its center and width match '{ref_env.view_id}'."
                            ),
                        )
                    shift_x = exp_cx - src_cx
                    scale_x = exp_w / src_w
                    solid = _affine_align_mask_x(
                        solid,
                        src_cx=src_cx,
                        src_w=src_w,
                        dst_cx=exp_cx,
                        dst_w=exp_w,
                    )

            if depth_env is not None:
                depth_span = depth_env.span_at_height_t(t_i)
                if depth_span is not None:
                    dep_y0, dep_y1 = depth_span
                    dep_h = max(dep_y1 - dep_y0, 1e-6)
                    dep_cy = 0.5 * (dep_y0 + dep_y1)
                    src_h = max(by1 - by0, 1e-6)
                    src_cy = 0.5 * (by0 + by1)
                    solid = _affine_align_mask_y(
                        solid,
                        src_cy=src_cy,
                        src_h=src_h,
                        dst_cy=dep_cy,
                        dst_h=dep_h,
                    )

        max_drift = max(max_drift, drift_ratio)
        masks[idx] = solid
        cell_reports.append(
            SliceCellReport(
                index=idx,
                row=r,
                col=c,
                t=t_i,
                solid_ratio=solid_ratio,
                bbox_norm=bbox_norm,
                envelope_drift_ratio=drift_ratio,
                applied_shift_x=shift_x,
                applied_scale_x=scale_x,
            )
        )

    if non_empty_cells == 0:
        raise ContractValidationError(
            f"NEG-BP02 violation: Contact Sheet '{spec.relpath}' contains zero solid slice cells.",
            agent_fix_hint="Fill cross-section interiors with #404040 and #000000 outlines.",
        )

    order_idx = np.argsort(t_vals)
    return DecodedSliceStack(
        axis=spec.axis,
        t_values=t_vals[order_idx],
        masks=masks[order_idx],
        cells=[cell_reports[int(i)] for i in order_idx],
        max_envelope_drift=max_drift,
        sha256=sha256,
        simhash64=compute_image_simhash64(rgb_u8),
    )


def separate_semantic_guide_channels(
    rgb_u8: np.ndarray,
    legend: ColorLegendSpec | None = None,
) -> ColorChannelMasks:
    """Separate 4-color semantic topology guide lines in HSV space with 3x3 AA cleanup."""
    cfg = legend or ColorLegendSpec()
    rgb = rgb_u8.astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    val = cmax

    hue = np.zeros_like(cmax)
    nz = delta > 1e-6
    r_dom = nz & (cmax == r)
    g_dom = nz & (cmax == g) & ~r_dom
    b_dom = nz & ~r_dom & ~g_dom

    hue[r_dom] = (60.0 * (((g[r_dom] - b[r_dom]) / delta[r_dom]) % 6.0)) % 360.0
    hue[g_dom] = (60.0 * (((b[g_dom] - r[g_dom]) / delta[g_dom]) + 2.0)) % 360.0
    hue[b_dom] = (60.0 * (((r[b_dom] - g[b_dom]) / delta[b_dom]) + 4.0)) % 360.0

    chromatic = (sat >= cfg.min_saturation) & (val >= cfg.min_value)
    red_mask = chromatic & ((hue <= 24.0) | (hue >= 336.0))
    blue_mask = chromatic & (hue >= 190.0) & (hue <= 260.0)
    green_mask = chromatic & (hue >= 85.0) & (hue <= 165.0)
    black_mask = (
        (~chromatic) & (sat <= cfg.dark_wire_max_saturation) & (val <= cfg.dark_wire_max_value)
    )

    labels = np.zeros(rgb_u8.shape[:2], dtype=np.uint8)
    labels[red_mask] = 1
    labels[blue_mask] = 2
    labels[green_mask] = 3
    labels[black_mask] = 4

    ambiguous = (labels == 0) & (val < 0.88) & (sat >= 0.18)
    if np.any(ambiguous):
        h, w = labels.shape
        padded = np.pad(labels, 1, mode="constant", constant_values=0)
        counts = np.zeros((4, h, w), dtype=np.uint8)
        for dy in range(3):
            for dx in range(3):
                win = padded[dy : dy + h, dx : dx + w]
                for cls_id in (1, 2, 3, 4):
                    counts[cls_id - 1] += (win == cls_id).astype(np.uint8)
        best_cls = np.argmax(counts, axis=0) + 1
        best_cnt = np.max(counts, axis=0)
        reassign = ambiguous & (best_cnt >= 2)
        labels[reassign] = best_cls[reassign].astype(np.uint8)

    return ColorChannelMasks(
        sharp_crease=(labels == 1),
        edge_loop=(labels == 2),
        uv_seam=(labels == 3),
        base_wire=(labels == 4),
    )


__all__ = [
    "HORIZONTAL_RING_VIEWS",
    "CalibrationBox",
    "ColorChannelMasks",
    "CrossViewConsistencyReport",
    "DecodedSliceStack",
    "OrthoEnvelope",
    "SliceCellReport",
    "check_cross_view_consistency",
    "detect_and_crop_calibration_frame",
    "extract_ortho_envelope",
    "separate_semantic_guide_channels",
    "split_contact_sheet_and_align",
]
