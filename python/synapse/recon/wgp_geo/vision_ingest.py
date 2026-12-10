# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Tier-2 orthographic mask & wireframe contact-sheet ingestion for WGP-Geo.

Relocated out of ``synapse.cli._recon_wgp_geo`` (PR-M97-01) to break the
``cli -> pipeline -> cli`` circular dependency and deduplicate PNG grayscale
calibration cropping across mask and wireframe-ink loaders.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import AssetNotFoundError


def fill_wireframe_exterior(ink_mask: np.ndarray) -> np.ndarray:
    """Convert a closed-contour black-on-white wireframe mask into a filled 2D silhouette.

    Uses 2 passes of 3x3 closing + 1px dilation + 4-connected exterior flood-fill from image
    borders so thin 1px wireframe contour gaps never leak into the object interior.
    """
    from synapse.recon.blueprint._vision import _binary_morph_close_3x3

    closed = _binary_morph_close_3x3(_binary_morph_close_3x3(ink_mask))
    h, w = closed.shape
    dil = closed.copy()
    if h >= 3 and w >= 3:
        dil[1:-1, 1:-1] = (
            closed[:-2, :-2]
            | closed[:-2, 1:-1]
            | closed[:-2, 2:]
            | closed[1:-1, :-2]
            | closed[1:-1, 1:-1]
            | closed[1:-1, 2:]
            | closed[2:, :-2]
            | closed[2:, 1:-1]
            | closed[2:, 2:]
        )
    bg = ~dil
    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()

    for x in range(w):
        if bg[0, x] and not visited[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if bg[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if bg[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if bg[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and bg[ny, nx] and not visited[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    return np.asarray(~visited, dtype=bool)


def _decode_cropped_grayscale(path: Path) -> tuple[np.ndarray, bool]:
    """Decode PNG, crop calibration frame, downsample to <=256px, and detect polarity."""
    from synapse.io.png import decode_png_strict
    from synapse.recon.blueprint._vision import detect_and_crop_calibration_frame
    from synapse.recon.blueprint.schema import CalibrationFrameSpec

    rgb = decode_png_strict(path, enforce_min_resolution=False).pixels
    if rgb.ndim == 3 and rgb.shape[2] >= 3:
        cropped, _ = detect_and_crop_calibration_frame(
            rgb[..., :3], CalibrationFrameSpec(present=True)
        )
        gray = np.mean(cropped.astype(np.float64), axis=-1)
    else:
        gray = rgb.astype(np.float64)

    border_mean = float(np.mean(np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])))
    is_dark_on_light = border_mean > 128.0

    # Downsample large 2K/4K blueprint sheets to <= 256px using block-min (dark-on-light) or
    # block-max (light-on-dark) pooling so 1px wireframe contour strokes are never dropped.
    max_dim = max(gray.shape[0], gray.shape[1])
    if max_dim > 256:
        step = max(1, math.ceil(max_dim / 256.0))
        h_trim = (gray.shape[0] // step) * step
        w_trim = (gray.shape[1] // step) * step
        if h_trim > 0 and w_trim > 0:
            blocks = gray[:h_trim, :w_trim].reshape(h_trim // step, step, w_trim // step, step)
            gray = blocks.min(axis=(1, 3)) if is_dark_on_light else blocks.max(axis=(1, 3))

    return gray, is_dark_on_light


def load_mask_array(path: Path) -> np.ndarray:
    """Load an orthographic foreground silhouette mask from ``.npy`` or ``.png``."""
    if not path.is_file():
        raise AssetNotFoundError(
            f"Mask file not found: {path}",
            agent_fix_hint="Provide an existing .npy or .png orthographic mask path.",
        )
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        return np.asarray(arr > 0, dtype=bool)

    gray, is_dark_on_light = _decode_cropped_grayscale(path)
    if is_dark_on_light:
        ink = np.asarray(gray < 175.0, dtype=bool)
        if not np.any(ink):
            return ink
        ys, xs = np.nonzero(ink)
        bbox_area = max(
            1, (int(np.max(ys)) - int(np.min(ys)) + 1) * (int(np.max(xs)) - int(np.min(xs)) + 1)
        )
        ink_fill_ratio = float(np.sum(ink)) / float(bbox_area)
        if ink_fill_ratio < 0.55:
            return fill_wireframe_exterior(ink)
        return ink
    return np.asarray(gray > 128.0, dtype=bool)


def load_wireframe_ink_mask(path: Path) -> np.ndarray | None:
    """Return dark wireframe ink strokes (<=256px) prior to exterior flood-fill, if dark-on-light."""
    if not path.is_file() or path.suffix.lower() == ".npy":
        return None
    gray, is_dark_on_light = _decode_cropped_grayscale(path)
    if not is_dark_on_light:
        return None
    return np.asarray(gray < 175.0, dtype=bool)


def extract_slice_cavity_spec(
    views_dir: Path,
    metric_bbox_m: tuple[float, float, float],
) -> Any | None:
    """Extract hollow vessel wall thickness & floor height from a 4x4 Contact Sheet if present."""
    from synapse.io.png import decode_png_strict
    from synapse.recon.blueprint._vision import split_contact_sheet_and_align
    from synapse.recon.blueprint.schema import CalibrationFrameSpec, SliceSheetSpec
    from synapse.recon.wgp_geo.inverse_decomposer import HollowCavitySpec

    sheet_path: Path | None = None
    for name in ("slices_y_4x4_4k.png", "slices_y_4x4.png", "slices_y.png"):
        cand = views_dir / name
        if cand.is_file():
            sheet_path = cand
            break
    if sheet_path is None:
        return None
    try:
        decoded = decode_png_strict(sheet_path, enforce_min_resolution=False)
        stack = split_contact_sheet_and_align(
            decoded.pixels[..., :3],
            SliceSheetSpec(relpath=sheet_path.name, axis="Y", grid_rows=4, grid_cols=4),
            sha256="slice_cavity_probe",
            calibration_spec=CalibrationFrameSpec(present=True),
            max_slice_drift=0.50,
        )
    except Exception:
        return None

    r_outer_ref_m = 0.5 * min(metric_bbox_m[0], metric_bbox_m[2])
    cavity_indices: list[int] = []
    wall_ratios: list[float] = []
    n_slices = max(len(stack.masks), 1)
    for k, smask in enumerate(stack.masks):
        m = np.asarray(smask, dtype=bool)
        if int(np.sum(m)) < 16:
            continue
        filled = fill_wireframe_exterior(m)
        hole = filled & (~m)
        area_total = int(np.sum(filled))
        area_hole = int(np.sum(hole))
        if area_total > 0 and area_hole >= max(16, int(0.10 * area_total)):
            cavity_indices.append(k)
            r_out_px = math.sqrt(float(area_total) / math.pi)
            r_in_px = math.sqrt(float(area_hole) / math.pi)
            if r_out_px > 1.0:
                wall_ratios.append(max(0.05, min(0.35, 1.0 - (r_in_px / r_out_px))))
    if len(cavity_indices) < 3:
        return None
    floor_frac = max(0.08, min(0.35, float(min(cavity_indices)) / float(n_slices)))
    med_ratio = float(np.median(wall_ratios)) if wall_ratios else 0.12
    wall_m = float(np.clip(med_ratio * r_outer_ref_m, 0.0045, 0.010))
    return HollowCavitySpec(
        floor_y_frac=round(floor_frac, 4),
        wall_thickness_m=round(wall_m, 5),
        cavity_slice_count=len(cavity_indices),
    )


__all__ = [
    "extract_slice_cavity_spec",
    "fill_wireframe_exterior",
    "load_mask_array",
    "load_wireframe_ink_mask",
]
