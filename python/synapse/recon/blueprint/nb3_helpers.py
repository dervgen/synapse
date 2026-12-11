# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Pure-NumPy Nano Banana 3 workflow helpers (NB3-OPT-01..04 / Wave P1).

Provides zero-dependency spatial pre/post-processing primitives for Nano Banana 3:
- ``generate_contact_sheet_template``: Blank 4K/2K ``#CCCCCC`` grid + ``#E8E8E8`` crosshair
  structural anchor (``Ref 3`` across NB3's 14 reference slots, ``NB3-OPT-02``).
- ``split_2x2_grid_image``: Deterministic splitter for 4K ``2x2`` single-pass dual-pose
  plates (``SYN-RFC-0079`` / ``RQ-04``) and 4-view sheets (``NB3-OPT-01``).
- ``extract_2x2_neighbor_patch_and_mask``: Extracts a ``2x2`` cell neighborhood
  (``2048x2048`` on a 4K ``4x4`` sheet) + matching binary Hard-Mask (``255`` on the defective
  cell only; ``0`` on the 3 anchor neighbor cells) for single-cell ``NEEDS_REGEN`` (``NB3-OPT-03``).
- ``build_toroidal_roll_seam_mask`` & ``unroll_toroidal_image``: 50% toroidal ``np.roll``
  + central cross Hard-Mask for seamless tileable PBR texture repair (``NB3-OPT-04``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError
from synapse.recon.blueprint._vision import (
    OrthoEnvelope,
    separate_semantic_guide_channels,
)
from synapse.recon.blueprint.schema import ColorLegendSpec, OrthoViewId

_GRID_COLOR_RGB: tuple[int, int, int] = (204, 204, 204)  # #CCCCCC
_CROSSHAIR_COLOR_RGB: tuple[int, int, int] = (232, 232, 232)  # #E8E8E8


def generate_contact_sheet_template(
    grid_rows: int = 4,
    grid_cols: int = 4,
    *,
    size_px: int = 4096,
    divider_px: int = 4,
    draw_crosshair: bool = True,
) -> np.ndarray:
    """Generate a mathematically exact blank ``#CCCCCC`` grid + ``#E8E8E8`` crosshair PNG array."""
    if grid_rows < 1 or grid_cols < 1:
        raise ContractValidationError(
            f"grid_rows ({grid_rows}) and grid_cols ({grid_cols}) must be >= 1.",
            agent_fix_hint="Use standard Contact Sheet grids such as 2x2, 4x4, or 8x8.",
        )
    if size_px < max(grid_rows, grid_cols) * 16:
        raise ContractValidationError(
            f"size_px={size_px} is too small for {grid_rows}x{grid_cols} Contact Sheet template.",
            agent_fix_hint="Use size_px >= 16 * max(grid_rows, grid_cols) (default 4096).",
        )
    if divider_px < 0:
        raise ContractValidationError(
            f"divider_px must be >= 0, got {divider_px}.",
            agent_fix_hint="Pass non-negative divider_px (recommended 4).",
        )

    canvas = np.full((size_px, size_px, 3), 255, dtype=np.uint8)
    half_d = divider_px // 2
    rem_d = divider_px - half_d

    # Outer border (#CCCCCC)
    if divider_px > 0:
        b = max(2, half_d)
        canvas[:b, :] = _GRID_COLOR_RGB
        canvas[size_px - b :, :] = _GRID_COLOR_RGB
        canvas[:, :b] = _GRID_COLOR_RGB
        canvas[:, size_px - b :] = _GRID_COLOR_RGB

    # Internal grid dividers (#CCCCCC)
    for r in range(1, grid_rows):
        y = round(r * size_px / grid_rows)
        canvas[max(0, y - half_d) : min(size_px, y + rem_d), :] = _GRID_COLOR_RGB
    for c in range(1, grid_cols):
        x = round(c * size_px / grid_cols)
        canvas[:, max(0, x - half_d) : min(size_px, x + rem_d)] = _GRID_COLOR_RGB

    # Faint 1px #E8E8E8 center crosshair in every cell
    if draw_crosshair:
        for r in range(grid_rows):
            y0 = round(r * size_px / grid_rows) + rem_d
            y1 = round((r + 1) * size_px / grid_rows) - half_d
            cy = (y0 + y1) // 2
            for c in range(grid_cols):
                x0 = round(c * size_px / grid_cols) + rem_d
                x1 = round((c + 1) * size_px / grid_cols) - half_d
                cx = (x0 + x1) // 2
                if y1 > y0 and x1 > x0:
                    canvas[cy, x0:x1] = _CROSSHAIR_COLOR_RGB
                    canvas[y0:y1, cx] = _CROSSHAIR_COLOR_RGB

    return canvas


def split_2x2_grid_image(
    image: np.ndarray,
    *,
    divider_px: int = 4,
    inset_px: int = 0,
) -> dict[str, np.ndarray]:
    """Split a ``2x2`` single-pass NB3 grid image cleanly into 4 named quadrant crops."""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ContractValidationError(
            f"split_2x2_grid_image expects [H, W, 3|4] image, got {arr.shape}.",
            agent_fix_hint="Pass a decoded RGB or RGBA 2x2 grid image.",
        )
    h, w = arr.shape[:2]
    half_d = max(0, divider_px) // 2
    rem_d = max(0, divider_px) - half_d
    pad = max(0, inset_px)
    mid_y = h // 2
    mid_x = w // 2

    y_ranges = (
        (pad, max(pad + 1, mid_y - half_d - pad)),
        (min(h - 1, mid_y + rem_d + pad), h - pad),
    )
    x_ranges = (
        (pad, max(pad + 1, mid_x - half_d - pad)),
        (min(w - 1, mid_x + rem_d + pad), w - pad),
    )
    for y0, y1 in y_ranges:
        for x0, x1 in x_ranges:
            if y1 <= y0 or x1 <= x0:
                raise ContractValidationError(
                    f"Image {arr.shape[:2]} too small for divider_px={divider_px}, inset_px={inset_px}.",
                    agent_fix_hint="Reduce divider_px/inset_px or supply a larger 2x2 grid image.",
                )

    return {
        "top_left": arr[y_ranges[0][0] : y_ranges[0][1], x_ranges[0][0] : x_ranges[0][1]].copy(),
        "top_right": arr[y_ranges[0][0] : y_ranges[0][1], x_ranges[1][0] : x_ranges[1][1]].copy(),
        "bottom_left": arr[y_ranges[1][0] : y_ranges[1][1], x_ranges[0][0] : x_ranges[0][1]].copy(),
        "bottom_right": arr[
            y_ranges[1][0] : y_ranges[1][1], x_ranges[1][0] : x_ranges[1][1]
        ].copy(),
    }


def extract_2x2_neighbor_patch_and_mask(
    sheet: np.ndarray,
    *,
    grid_rows: int = 4,
    grid_cols: int = 4,
    bad_row: int,
    bad_col: int,
    divider_px: int = 4,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Extract a ``2x2`` cell neighborhood + matching binary Hard-Mask for single-cell regen.

    On a 4K ``4x4`` Contact Sheet, the returned patch is ``2048x2048`` (2K): white (``255``) covers
    ONLY the defective cell ``(bad_row, bad_col)`` while the 3 valid neighbor cells remain black
    (``0``) as spatial/scale anchors. Returns ``(patch_rgb, mask_u8, (y0, y1, x0, x1))``.
    """
    arr = np.asarray(sheet)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ContractValidationError(
            f"extract_2x2_neighbor_patch_and_mask expects [H, W, 3|4], got {arr.shape}.",
            agent_fix_hint="Pass a decoded RGB/RGBA Contact Sheet array.",
        )
    if grid_rows < 2 or grid_cols < 2:
        raise ContractValidationError(
            f"2x2 neighborhood extraction requires grid >= 2x2, got {grid_rows}x{grid_cols}.",
            agent_fix_hint="Use grid_rows >= 2 and grid_cols >= 2.",
        )
    if not (0 <= bad_row < grid_rows and 0 <= bad_col < grid_cols):
        raise ContractValidationError(
            f"bad cell ({bad_row}, {bad_col}) out of bounds for {grid_rows}x{grid_cols} grid.",
            agent_fix_hint="Pass 0-based (bad_row, bad_col) inside the Contact Sheet grid.",
        )

    h, w = arr.shape[:2]
    r0 = min(bad_row, grid_rows - 2)
    c0 = min(bad_col, grid_cols - 2)
    y0 = round(r0 * h / grid_rows)
    y1 = round((r0 + 2) * h / grid_rows)
    x0 = round(c0 * w / grid_cols)
    x1 = round((c0 + 2) * w / grid_cols)

    patch = arr[y0:y1, x0:x1].copy()
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)

    pad = max(1, divider_px // 2 + 1)
    by0 = round(bad_row * h / grid_rows) - y0 + pad
    by1 = round((bad_row + 1) * h / grid_rows) - y0 - pad
    bx0 = round(bad_col * w / grid_cols) - x0 + pad
    bx1 = round((bad_col + 1) * w / grid_cols) - x0 - pad
    mask[max(0, by0) : min(mask.shape[0], by1), max(0, bx0) : min(mask.shape[1], bx1)] = 255

    return patch, mask, (y0, y1, x0, x1)


def build_toroidal_roll_seam_mask(
    image: np.ndarray,
    *,
    seam_band_px: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Shift a texture by 50% (``np.roll``) and build a central-cross binary Hard-Mask (``NB3-OPT-04``)."""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ContractValidationError(
            f"build_toroidal_roll_seam_mask expects [H, W, 3|4] image, got {arr.shape}.",
            agent_fix_hint="Pass a decoded RGB or RGBA texture image.",
        )
    h, w = arr.shape[:2]
    if seam_band_px < 2 or seam_band_px >= min(h, w):
        raise ContractValidationError(
            f"seam_band_px={seam_band_px} must be in [2, min(H, W)-1] for shape {arr.shape[:2]}.",
            agent_fix_hint="Choose a narrow central cross band (e.g. 32..128 px for 2K textures).",
        )

    shift_y = h // 2
    shift_x = w // 2
    rolled = np.roll(arr, shift=(shift_y, shift_x), axis=(0, 1)).copy()
    mask = np.zeros((h, w), dtype=np.uint8)
    half_b = seam_band_px // 2
    rem_b = seam_band_px - half_b
    mask[max(0, shift_y - half_b) : min(h, shift_y + rem_b), :] = 255
    mask[:, max(0, shift_x - half_b) : min(w, shift_x + rem_b)] = 255
    return rolled, mask


def unroll_toroidal_image(rolled_image: np.ndarray) -> np.ndarray:
    """Invert :func:`build_toroidal_roll_seam_mask` 50% toroidal roll back to canonical framing."""
    arr = np.asarray(rolled_image)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ContractValidationError(
            f"unroll_toroidal_image expects [H, W, 3|4] image, got {arr.shape}.",
            agent_fix_hint="Pass the Hard-Mask repaired rolled RGB/RGBA image.",
        )
    h, w = arr.shape[:2]
    return np.roll(arr, shift=(-(h // 2), -(w // 2)), axis=(0, 1)).copy()


@dataclass(frozen=True)
class GuideAlignmentReport:
    """Silhouette envelope drift audit & affine re-alignment for 4-color semantic guides (NB3-FIX-01)."""

    view_id: OrthoViewId
    passed: bool
    drift_ratio: float
    threshold: float
    guide_bbox_norm: tuple[float, float, float, float]
    ortho_bbox_norm: tuple[float, float, float, float]
    applied_shift_x: float
    applied_shift_y: float
    applied_scale_x: float
    applied_scale_y: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "passed": self.passed,
            "drift_ratio": round(self.drift_ratio, 5),
            "threshold": self.threshold,
            "guide_bbox_norm": [round(v, 5) for v in self.guide_bbox_norm],
            "ortho_bbox_norm": [round(v, 5) for v in self.ortho_bbox_norm],
            "applied_shift_x": round(self.applied_shift_x, 5),
            "applied_shift_y": round(self.applied_shift_y, 5),
            "applied_scale_x": round(self.applied_scale_x, 5),
            "applied_scale_y": round(self.applied_scale_y, 5),
        }


def _affine_align_rgb_xy(
    rgb_u8: np.ndarray,
    *,
    src_cx: float,
    src_cy: float,
    src_w: float,
    src_h: float,
    dst_cx: float,
    dst_cy: float,
    dst_w: float,
    dst_h: float,
) -> np.ndarray:
    """Nearest-neighbor 2D affine alignment preserving pure 4-color guide pixels on white canvas."""
    h, w = rgb_u8.shape[:2]
    scale_x = dst_w / max(src_w, 1e-6)
    scale_y = dst_h / max(src_h, 1e-6)
    xs_dst = (np.arange(w, dtype=np.float64) + 0.5) / w
    ys_dst = (np.arange(h, dtype=np.float64) + 0.5) / h
    xs_src = np.rint(((xs_dst - dst_cx) / scale_x + src_cx) * w - 0.5).astype(np.int64)
    ys_src = np.rint(((ys_dst - dst_cy) / scale_y + src_cy) * h - 0.5).astype(np.int64)
    valid_x = (xs_src >= 0) & (xs_src < w)
    valid_y = (ys_src >= 0) & (ys_src < h)
    out = np.full_like(rgb_u8, 255)
    if np.any(valid_x) and np.any(valid_y):
        yi = np.nonzero(valid_y)[0]
        xi = np.nonzero(valid_x)[0]
        out[np.ix_(yi, xi)] = rgb_u8[np.ix_(ys_src[valid_y], xs_src[valid_x])]
    return out


def align_guide_to_ortho_envelope(
    guide_rgb_u8: np.ndarray,
    target_env: OrthoEnvelope,
    *,
    legend: ColorLegendSpec | None = None,
    max_guide_drift: float = 0.05,
) -> tuple[np.ndarray, GuideAlignmentReport]:
    """Validate & affinely align a 4-color semantic guide image to its matching ``OrthoEnvelope``."""
    masks = separate_semantic_guide_channels(guide_rgb_u8, legend)
    fg = masks.sharp_crease | masks.edge_loop | masks.uv_seam | masks.base_wire
    if not np.any(fg):
        raise ContractValidationError(
            f"NEG-BP02 violation: guide image for view '{target_env.view_id}' contains zero guide pixels.",
            agent_fix_hint="Draw 4-color (#FF0000/#0066FF/#00B84C/#000000) guide lines on #FFFFFF.",
        )
    h, w = fg.shape
    ys, xs = np.nonzero(fg)
    gx0, gx1 = float(np.min(xs)) / w, float(np.max(xs) + 1) / w
    gy0, gy1 = float(np.min(ys)) / h, float(np.max(ys) + 1) / h
    gw, gh = max(gx1 - gx0, 1e-6), max(gy1 - gy0, 1e-6)
    gcx, gcy = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)

    ex0, ey0, ex1, ey1 = target_env.bbox_norm
    ew, eh = max(ex1 - ex0, 1e-6), max(ey1 - ey0, 1e-6)
    ecx, ecy = 0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)

    drift = max(
        abs(gw - ew) / ew,
        abs(gcx - ecx) / ew,
        abs(gh - eh) / eh,
        abs(gcy - ecy) / eh,
    )
    if drift > max_guide_drift:
        raise ContractValidationError(
            f"NEG-BP01 guide alignment drift failure on view '{target_env.view_id}': "
            f"drift={drift * 100:.1f}% > {max_guide_drift * 100:.1f}%.",
            agent_fix_hint=(
                f"Regenerate guide overlay for '{target_env.view_id}' anchored strictly to the "
                f"#CCCCCC frame and silhouette of ortho_{target_env.view_id}.png (drift <= 5%)."
            ),
        )

    aligned = guide_rgb_u8
    if drift > 1e-3:
        aligned = _affine_align_rgb_xy(
            guide_rgb_u8,
            src_cx=gcx,
            src_cy=gcy,
            src_w=gw,
            src_h=gh,
            dst_cx=ecx,
            dst_cy=ecy,
            dst_w=ew,
            dst_h=eh,
        )
    report = GuideAlignmentReport(
        view_id=target_env.view_id,
        passed=True,
        drift_ratio=drift,
        threshold=max_guide_drift,
        guide_bbox_norm=(gx0, gy0, gx1, gy1),
        ortho_bbox_norm=target_env.bbox_norm,
        applied_shift_x=ecx - gcx,
        applied_shift_y=ecy - gcy,
        applied_scale_x=ew / gw,
        applied_scale_y=eh / gh,
    )
    return aligned, report


__all__ = [
    "GuideAlignmentReport",
    "align_guide_to_ortho_envelope",
    "build_toroidal_roll_seam_mask",
    "extract_2x2_neighbor_patch_and_mask",
    "generate_contact_sheet_template",
    "split_2x2_grid_image",
    "unroll_toroidal_image",
]
