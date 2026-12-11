# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Pure-NumPy NB3 Web ingestion quality guards (Alpha Halo & Tileable Seam, Wave P1).

Split out from :mod:`synapse.bench.web_data_ingest` to keep both modules strictly
within the ``<= 600`` LOC budget while preserving zero Pillow/cv2 core dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError
from synapse.style.aces_color import ciede2000_delta_e, rgb_to_lab


@dataclass(frozen=True)
class AlphaHaloCheckResult:
    """Pure-NumPy Alpha Halo / edge bleed audit over semi-transparent transitions (NB3-FIX-03)."""

    passed: bool
    reason: str
    transition_pixel_count: int
    halo_bleed_ratio: float
    transparent_garbage_rgb_ratio: float
    mean_edge_color_shift: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reason": self.reason,
            "transition_pixel_count": self.transition_pixel_count,
            "halo_bleed_ratio": round(self.halo_bleed_ratio, 6),
            "transparent_garbage_rgb_ratio": round(self.transparent_garbage_rgb_ratio, 6),
            "mean_edge_color_shift": round(self.mean_edge_color_shift, 4),
        }


@dataclass(frozen=True)
class TileableSeamCheckResult:
    """Pure-NumPy 4-edge seamless tileability & corner-vignette audit (NB3-OPT-04)."""

    passed: bool
    reason: str
    top_bottom_delta_e00: float
    left_right_delta_e00: float
    max_seam_delta_e00: float
    corner_vignette_delta_l: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reason": self.reason,
            "top_bottom_delta_e00": round(self.top_bottom_delta_e00, 4),
            "left_right_delta_e00": round(self.left_right_delta_e00, 4),
            "max_seam_delta_e00": round(self.max_seam_delta_e00, 4),
            "corner_vignette_delta_l": round(self.corner_vignette_delta_l, 4),
        }


def _local_opaque_fg_rgb(
    rgb: np.ndarray,
    opaque_mask: np.ndarray,
    *,
    global_fg_mean: np.ndarray,
    radius: int = 2,
) -> np.ndarray:
    """Compute local ``(2r+1)x(2r+1)`` opaque-foreground RGB mean, falling back to global mean."""
    h, w, _ = rgb.shape
    w_mask = opaque_mask.astype(np.float64)
    padded_rgb = np.pad(
        rgb * w_mask[..., None],
        ((radius, radius), (radius, radius), (0, 0)),
        mode="constant",
        constant_values=0.0,
    )
    padded_cnt = np.pad(
        w_mask, ((radius, radius), (radius, radius)), mode="constant", constant_values=0.0
    )
    acc_rgb = np.zeros((h, w, 3), dtype=np.float64)
    acc_cnt = np.zeros((h, w), dtype=np.float64)
    win = 2 * radius + 1
    for dy in range(win):
        for dx in range(win):
            acc_rgb += padded_rgb[dy : dy + h, dx : dx + w]
            acc_cnt += padded_cnt[dy : dy + h, dx : dx + w]
    has_local = acc_cnt > 0.0
    local_rgb = np.empty_like(acc_rgb)
    local_rgb[:] = global_fg_mean[None, None, :]
    local_rgb[has_local] = acc_rgb[has_local] / acc_cnt[has_local, None]
    return local_rgb


def compute_unmasked_drift_delta_e00(
    clean_rgb_or_rgba: np.ndarray,
    defect_rgb_or_rgba: np.ndarray,
    mask_arr: np.ndarray,
) -> tuple[float, float]:
    """Compute mean CIE LAB ΔE00 outside white (>127) hard-mask pixels and edit pixel ratio."""
    clean = np.asarray(clean_rgb_or_rgba, dtype=np.float64)[..., :3]
    defect = np.asarray(defect_rgb_or_rgba, dtype=np.float64)[..., :3]
    if clean.size > 0 and float(np.max(clean)) > 1.5:
        clean = clean / 255.0
    if defect.size > 0 and float(np.max(defect)) > 1.5:
        defect = defect / 255.0
    clean = np.clip(clean, 0.0, 1.0)
    defect = np.clip(defect, 0.0, 1.0)

    m = np.asarray(mask_arr, dtype=np.float64)
    if m.ndim == 3:
        m = m[..., 0]
    thresh = 127.0 if (m.size > 0 and float(np.max(m)) > 1.5) else 0.5
    edit_bool = m > thresh
    edit_ratio = float(np.mean(edit_bool)) if edit_bool.size > 0 else 0.0
    unmasked = ~edit_bool
    if not np.any(unmasked):
        return 0.0, round(edit_ratio, 6)
    de_map = ciede2000_delta_e(
        rgb_to_lab(clean, is_linear=False),
        rgb_to_lab(defect, is_linear=False),
    )
    return round(float(np.mean(de_map[unmasked])), 6), round(edit_ratio, 6)


def check_alpha_halo_bleed(
    rgba: np.ndarray,
    *,
    max_halo_bleed_ratio: float = 0.25,
    max_transparent_rgb_ratio: float = 0.20,
    fail_on_violation: bool = True,
) -> AlphaHaloCheckResult:
    """Detect matte/white/grey Alpha Halo color bleed on semi-transparent borders (NB3-FIX-03 / RQ-03).

    - Evaluates the semi-transparent transition band ``16 <= alpha <= 240`` (aligned with the
      official ``alpha < 16`` empty-pixel cutoff) against the opaque foreground RGB (``alpha > 240``)
      and neutral halo targets (``#FFFFFF`` white halo & ``#808080`` grey mannequin bleed).
    - Also measures garbage RGB contamination in fully transparent pixels (``alpha == 0``).
    - When ``fail_on_violation=False`` (e.g. ``expected_clean=False`` negative control samples
      targeting ``Couture S2_cutout_alpha_halo``), returns diagnostics without raising ExitCode 10.
    """
    arr = np.asarray(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[-1] != 4:
        raise ContractValidationError(
            f"check_alpha_halo_bleed expects [H, W, 4] RGBA uint8 array, got {arr.shape}.",
            agent_fix_hint="Pass a decoded RGBA PNG array.",
        )

    rgb = arr[..., :3].astype(np.float64)
    alpha = arr[..., 3]
    opaque_mask = alpha > 240
    trans_band = (alpha >= 16) & (alpha <= 240)
    empty_mask = alpha == 0

    empty_count = int(np.sum(empty_mask))
    if empty_count > 0:
        empty_rgb_max = np.max(arr[..., :3][empty_mask], axis=-1)
        garbage_ratio = float(np.mean(empty_rgb_max > 8))
    else:
        garbage_ratio = 0.0

    trans_count = int(np.sum(trans_band))
    if trans_count == 0 or not np.any(opaque_mask):
        passed = garbage_ratio <= max_transparent_rgb_ratio
        reason = "clean_hard_alpha_edge" if passed else "transparent_garbage_rgb_bleed"
        if not passed and fail_on_violation:
            raise ContractValidationError(
                f"NEG-WEB03 transparent pixel garbage RGB detected "
                f"(ratio={garbage_ratio:.3f} > {max_transparent_rgb_ratio:.3f}).",
                agent_fix_hint=(
                    "Zero RGB channels where alpha == 0 or export via v1beta Layer Decomposition "
                    "(response_format.background='auto') before ingestion."
                ),
            )
        return AlphaHaloCheckResult(
            passed=passed,
            reason=reason,
            transition_pixel_count=trans_count,
            halo_bleed_ratio=0.0,
            transparent_garbage_rgb_ratio=garbage_ratio,
            mean_edge_color_shift=0.0,
        )

    fg_rgb = rgb[opaque_mask]
    fg_mean = np.mean(fg_rgb, axis=0)
    local_fg_map = _local_opaque_fg_rgb(rgb, opaque_mask, global_fg_mean=fg_mean, radius=2)
    local_fg_edge = local_fg_map[trans_band]
    local_lum = (
        0.2126 * local_fg_edge[:, 0] + 0.7152 * local_fg_edge[:, 1] + 0.0722 * local_fg_edge[:, 2]
    )
    local_sat = np.max(local_fg_edge, axis=-1) - np.min(local_fg_edge, axis=-1)

    edge_rgb = rgb[trans_band]
    dist_fg = np.linalg.norm(edge_rgb - local_fg_edge, axis=-1)
    mean_shift = float(np.mean(dist_fg))

    white_target = np.array([255.0, 255.0, 255.0], dtype=np.float64)
    grey_target = np.array([128.0, 128.0, 128.0], dtype=np.float64)
    dist_white = np.linalg.norm(edge_rgb - white_target[None, :], axis=-1)
    dist_grey = np.linalg.norm(edge_rgb - grey_target[None, :], axis=-1)

    white_halo = (
        (local_lum < 210.0) & (dist_white + 35.0 < dist_fg) & (np.min(edge_rgb, axis=-1) >= 215.0)
    )
    grey_halo = (
        (np.linalg.norm(local_fg_edge - grey_target[None, :], axis=-1) >= 45.0)
        & ((local_sat >= 18.0) | (np.abs(local_lum - 128.0) >= 40.0))
        & (dist_grey + 35.0 < dist_fg)
        & ((np.max(edge_rgb, axis=-1) - np.min(edge_rgb, axis=-1)) <= 16.0)
    )
    halo_ratio = float(np.mean(white_halo | grey_halo))

    passed = (halo_ratio <= max_halo_bleed_ratio) and (garbage_ratio <= max_transparent_rgb_ratio)
    if passed:
        reason = "clean_alpha_transition"
    elif halo_ratio > max_halo_bleed_ratio:
        reason = "alpha_halo_edge_bleed"
    else:
        reason = "transparent_garbage_rgb_bleed"

    if not passed and fail_on_violation:
        raise ContractValidationError(
            f"NEG-WEB03 Alpha Halo bleed detected (halo_bleed_ratio={halo_ratio:.3f}, "
            f"transparent_garbage_rgb_ratio={garbage_ratio:.3f}).",
            agent_fix_hint=(
                "Use v1beta Layer Decomposition (response_format.background='auto', "
                "'do not re-center or crop') or de-spill edge RGB; set expected_clean=false in "
                "sample_meta.json if this sample is an intentional degraded control probe."
            ),
            details={
                "halo_bleed_ratio": round(halo_ratio, 6),
                "transparent_garbage_rgb_ratio": round(garbage_ratio, 6),
                "mean_edge_color_shift": round(mean_shift, 4),
            },
        )

    return AlphaHaloCheckResult(
        passed=passed,
        reason=reason,
        transition_pixel_count=trans_count,
        halo_bleed_ratio=halo_ratio,
        transparent_garbage_rgb_ratio=garbage_ratio,
        mean_edge_color_shift=mean_shift,
    )


def check_tileable_seam_continuity(
    rgb_or_rgba: np.ndarray,
    *,
    max_seam_delta_e00: float = 4.5,
    max_corner_vignette_delta_l: float = 8.0,
    strip_px: int = 2,
    fail_on_violation: bool = True,
) -> TileableSeamCheckResult:
    """Audit 4-edge seamless tileability & corner vignette in CIE LAB (NB3-OPT-04 / RQ-03)."""
    arr = np.asarray(rgb_or_rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4) or min(arr.shape[:2]) < 8:
        raise ContractValidationError(
            f"check_tileable_seam_continuity expects [H>=8, W>=8, 3|4] uint8 image, got {arr.shape}.",
            agent_fix_hint="Pass a valid tileable texture image array.",
        )

    rgb = arr[..., :3].astype(np.float64) / 255.0
    h, w, _ = rgb.shape
    s = max(1, min(strip_px, h // 4, w // 4))

    top_strip = np.mean(rgb[:s, :, :], axis=0, keepdims=True)
    bot_strip = np.mean(rgb[h - s :, :, :], axis=0, keepdims=True)
    left_strip = np.mean(rgb[:, :s, :], axis=1, keepdims=True)
    right_strip = np.mean(rgb[:, w - s :, :], axis=1, keepdims=True)

    tb_de = float(
        np.mean(
            ciede2000_delta_e(
                rgb_to_lab(top_strip, is_linear=False),
                rgb_to_lab(bot_strip, is_linear=False),
            )
        )
    )
    lr_de = float(
        np.mean(
            ciede2000_delta_e(
                rgb_to_lab(left_strip, is_linear=False),
                rgb_to_lab(right_strip, is_linear=False),
            )
        )
    )
    max_seam = max(tb_de, lr_de)

    patch = max(2, min(h, w) // 8)
    cy0, cy1 = h // 2 - patch, h // 2 + patch
    cx0, cx1 = w // 2 - patch, w // 2 + patch
    center_l = float(np.mean(rgb_to_lab(rgb[cy0:cy1, cx0:cx1], is_linear=False)[..., 0]))
    corners = np.concatenate(
        [
            rgb[:patch, :patch].reshape(-1, 3),
            rgb[:patch, w - patch :].reshape(-1, 3),
            rgb[h - patch :, :patch].reshape(-1, 3),
            rgb[h - patch :, w - patch :].reshape(-1, 3),
        ],
        axis=0,
    ).reshape(1, -1, 3)
    corner_l = float(np.mean(rgb_to_lab(corners, is_linear=False)[..., 0]))
    vignette_dl = abs(center_l - corner_l)

    passed = (max_seam <= max_seam_delta_e00) and (vignette_dl <= max_corner_vignette_delta_l)
    if passed:
        reason = "seamless_tileable_verified"
    elif max_seam > max_seam_delta_e00:
        reason = "tileable_border_seam_discontinuity"
    else:
        reason = "tileable_corner_vignette_detected"

    if not passed and fail_on_violation:
        raise ContractValidationError(
            f"NEG-WEB03 tileable seam failure (max_seam_delta_e00={max_seam:.2f} > "
            f"{max_seam_delta_e00:.2f} or corner_vignette_delta_l={vignette_dl:.2f} > "
            f"{max_corner_vignette_delta_l:.2f}).",
            agent_fix_hint=(
                "Run 50% toroidal np.roll + central-cross v1beta Hard-Mask repair "
                "(build_toroidal_roll_seam_mask) then unroll and upscale; set expected_clean=false "
                "if ingesting an intentional seam-defect probe."
            ),
            details={
                "top_bottom_delta_e00": round(tb_de, 4),
                "left_right_delta_e00": round(lr_de, 4),
                "corner_vignette_delta_l": round(vignette_dl, 4),
            },
        )

    return TileableSeamCheckResult(
        passed=passed,
        reason=reason,
        top_bottom_delta_e00=tb_de,
        left_right_delta_e00=lr_de,
        max_seam_delta_e00=max_seam,
        corner_vignette_delta_l=vignette_dl,
    )


__all__ = [
    "AlphaHaloCheckResult",
    "TileableSeamCheckResult",
    "check_alpha_halo_bleed",
    "check_tileable_seam_continuity",
    "compute_unmasked_drift_delta_e00",
]
