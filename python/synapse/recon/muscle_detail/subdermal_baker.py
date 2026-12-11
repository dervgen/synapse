# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Pure vectorized NumPy subdermal vein (Frangi), Fitzpatrick-fair sulcus AO & taut roughness baker."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from synapse.errors import ContractValidationError
from synapse.recon.muscle_detail.contracts import (
    MAX_SULCUS_STRENGTH,
    MAX_SWEAT_COAT_BOOST,
    MAX_VEIN_HEIGHT_MM,
    MIN_TAUT_ROUGHNESS_DELTA,
    MuscleSurfaceDetailSpec,
)
from synapse.recon.muscle_detail.templates import (
    build_uv_sulcus_band_mask,
    build_uv_vascular_band_mask,
)
from synapse.render_core.pyramid import separable_gaussian


@dataclass(frozen=True)
class SubdermalBakeConfig:
    """Configuration for multi-scale Frangi vein, sulcus AO, and taut-skin microdetail baking."""

    frangi_sigmas: tuple[float, ...] = (1.0, 2.0, 3.5)
    frangi_beta: float = 0.5
    frangi_c_ratio: float = 0.30
    vein_response_threshold: float = 0.25
    vein_weber_floor: float = 0.025
    min_speckle_support_px: int = 8
    speckle_window_radius: int = 3
    vein_max_height_mm: float = 0.90
    sulcus_strength: float = 0.25
    max_taut_roughness_delta: float = -0.10
    sweat_intensity: float = 0.30


@dataclass(frozen=True)
class SubdermalBakeOutput:
    """Baked subdermal maps and RFC 0131 §3.3 ``MuscleSurfaceDetailSpec`` descriptor."""

    vein_displacement_mm: np.ndarray  # (H, W) float32 in [0.0, 1.2]
    vein_binary_mask: np.ndarray  # (H, W) bool
    sulcus_ao_map: np.ndarray  # (H, W) float32 in [0.5, 1.0]
    taut_roughness_delta_map: np.ndarray  # (H, W) float32 in [-0.12, 0.0]
    vascular_band_mask: np.ndarray  # (H, W) float32 in [0.0, 1.0]
    sulcus_band_mask: np.ndarray  # (H, W) float32 in [0.0, 1.0]
    spec: MuscleSurfaceDetailSpec


def to_linear_luminance(image: np.ndarray) -> np.ndarray:
    """Convert ``(H, W)`` or ``(H, W, 3|4)`` float image to ``(H, W)`` Rec.709 luminance."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.7220 * arr[..., 2]
    if arr.ndim == 3 and arr.shape[2] == 1:
        return arr[..., 0]
    raise ContractValidationError(
        f"Expected (H, W) or (H, W, 1|3|4) image array, got shape {arr.shape}.",
        agent_fix_hint="Supply a 2D grayscale or 3/4-channel RGB(A) UV map.",
    )


def compute_weber_relative_residual(
    relaxed_uv: np.ndarray,
    flexed_uv: np.ndarray,
    *,
    baseline_sigma: float = 8.0,
) -> np.ndarray:
    """Compute melanin-invariant Weber relative luminance residual ``(Y_flex - Y_rel) / Y_bg``.

    Dividing by local baseline skin luminance ``Y_bg`` guarantees exact invariance to
    Fitzpatrick I–VI albedo scaling (``NEG-MR05``).
    """
    y_rel = to_linear_luminance(relaxed_uv)
    y_flex = to_linear_luminance(flexed_uv)
    if y_rel.shape != y_flex.shape:
        raise ContractValidationError(
            f"relaxed_uv shape {y_rel.shape} != flexed_uv shape {y_flex.shape}.",
            agent_fix_hint="Align flexed UV map to relaxed UV resolution before subdermal baking.",
        )
    y_bg = np.maximum(separable_gaussian(y_rel, sigma=baseline_sigma), 1e-3)
    return np.asarray((y_flex - y_rel) / y_bg, dtype=np.float64)


def _box_sum_2d(mask_f: np.ndarray, radius: int) -> np.ndarray:
    """Vectorized O(H*W) 2D box sum over ``(2*radius + 1)^2`` window via integral image."""
    r = max(1, int(radius))
    padded = np.pad(mask_f.astype(np.float64), ((r + 1, r), (r + 1, r)), mode="constant")
    csum = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    h, w = mask_f.shape
    span = 2 * r + 1
    return np.asarray(
        csum[span : span + h, span : span + w]
        - csum[0:h, span : span + w]
        - csum[span : span + h, 0:w]
        + csum[0:h, 0:w],
        dtype=np.float64,
    )


def reject_isolated_speckles(
    binary_mask: np.ndarray,
    *,
    radius: int = 3,
    min_support_px: int = 8,
) -> np.ndarray:
    """Pure vectorized morphological speckle filter removing isolated small dots/blobs."""
    m = np.asarray(binary_mask, dtype=bool)
    if m.ndim != 2 or not bool(np.any(m)):
        return m
    support = _box_sum_2d(m.astype(np.float64), radius=radius)
    return m & (support >= float(min_support_px))


def count_isolated_speckles(
    vein_map_mm: np.ndarray,
    *,
    threshold_mm: float = 0.05,
    radius: int = 3,
    min_support_px: int = 8,
) -> int:
    """Count isolated active pixels lacking tubular neighborhood support (``NEG-MR04``)."""
    m = np.asarray(vein_map_mm, dtype=np.float64) > float(threshold_mm)
    if m.ndim != 2 or not bool(np.any(m)):
        return 0
    support = _box_sum_2d(m.astype(np.float64), radius=radius)
    return int(np.sum(m & (support < float(min_support_px))))


def compute_multiscale_frangi_2d(
    signal: np.ndarray,
    *,
    sigmas: tuple[float, ...] = (1.0, 2.0, 3.5),
    beta: float = 0.5,
    c_ratio: float = 0.30,
) -> np.ndarray:
    """Pure vectorized NumPy multi-scale 2D Hessian / Frangi bright-ridge vesselness filter."""
    img = np.asarray(signal, dtype=np.float64)
    if img.ndim != 2:
        raise ContractValidationError(
            f"Frangi filter expects 2D (H, W) array, got shape {img.shape}.",
            agent_fix_hint="Pass a 2D scalar residual map to compute_multiscale_frangi_2d.",
        )
    h, w = img.shape
    if h < 3 or w < 3 or float(np.max(np.abs(img))) < 1e-8:
        return np.zeros((h, w), dtype=np.float32)

    max_resp = np.zeros((h, w), dtype=np.float64)
    two_beta_sq = 2.0 * max(float(beta), 1e-4) ** 2

    for sigma in sigmas:
        s = max(float(sigma), 0.5)
        blurred = separable_gaussian(img, sigma=s)
        pad = np.pad(blurred, 1, mode="edge")
        # Scale-normalized 2nd derivatives (scale factor s^2)
        s2_scale = s * s
        hxx = (pad[1:-1, 2:] - 2.0 * pad[1:-1, 1:-1] + pad[1:-1, :-2]) * s2_scale
        hyy = (pad[2:, 1:-1] - 2.0 * pad[1:-1, 1:-1] + pad[:-2, 1:-1]) * s2_scale
        hxy = 0.25 * (pad[2:, 2:] - pad[2:, :-2] - pad[:-2, 2:] + pad[:-2, :-2]) * s2_scale

        # Exact 2x2 symmetric Hessian eigenvalues sorted by |lam1| <= |lam2|
        trace = hxx + hyy
        diff = hxx - hyy
        disc = np.sqrt(np.maximum(diff * diff + 4.0 * hxy * hxy, 0.0))
        e1 = 0.5 * (trace + disc)
        e2 = 0.5 * (trace - disc)
        swap = np.abs(e1) > np.abs(e2)
        lam1 = np.where(swap, e2, e1)
        lam2 = np.where(swap, e1, e2)

        rb = np.abs(lam1) / np.maximum(np.abs(lam2), 1e-8)
        frob_sq = lam1 * lam1 + lam2 * lam2
        frob = np.sqrt(frob_sq)
        c_val = max(float(np.percentile(frob, 98.0)) * float(c_ratio), 1e-5)
        two_c_sq = 2.0 * c_val * c_val

        # Bright tubular ridge has negative principal curvature across tube (lam2 < 0)
        vessel = np.where(
            lam2 < 0.0,
            np.exp(-(rb * rb) / two_beta_sq) * (1.0 - np.exp(-frob_sq / two_c_sq)),
            0.0,
        )
        max_resp = np.maximum(max_resp, vessel)

    return np.clip(max_resp, 0.0, 1.0).astype(np.float32)


def compute_binary_f1(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute binary F1 score between predicted and ground-truth boolean masks."""
    p = np.asarray(pred_mask, dtype=bool)
    g = np.asarray(gt_mask, dtype=bool)
    if p.shape != g.shape:
        raise ContractValidationError(
            f"Mask shapes differ: {p.shape} vs {g.shape}.",
            agent_fix_hint="Provide matching (H, W) binary masks.",
        )
    tp = float(np.sum(p & g))
    fp = float(np.sum(p & (~g)))
    fn = float(np.sum((~p) & g))
    denom = 2.0 * tp + fp + fn
    return float((2.0 * tp) / denom) if denom > 0.0 else 1.0


def bake_subdermal_muscle_detail(
    relaxed_delit_uv: np.ndarray,
    flexed_delit_uv: np.ndarray,
    *,
    vascular_band_mask: np.ndarray | None = None,
    sulcus_band_mask: np.ndarray | None = None,
    flexed_curvature_map: np.ndarray | None = None,
    surface_strain_map: np.ndarray | None = None,
    config: SubdermalBakeConfig | None = None,
) -> SubdermalBakeOutput:
    """Bake ``vein_displacement_mm``, Fitzpatrick-fair ``sulcus_ao_map``, & ``taut_roughness_delta``."""
    cfg = config or SubdermalBakeConfig()
    if not (0.0 <= cfg.vein_max_height_mm <= MAX_VEIN_HEIGHT_MM):
        raise ContractValidationError(
            f"NEG-MR04 config error: vein_max_height_mm={cfg.vein_max_height_mm} "
            f"exceeds ceiling {MAX_VEIN_HEIGHT_MM} mm.",
            agent_fix_hint=f"Set vein_max_height_mm in [0.0, {MAX_VEIN_HEIGHT_MM}].",
        )

    weber = compute_weber_relative_residual(relaxed_delit_uv, flexed_delit_uv)
    h, w = weber.shape

    vasc_mask = (
        build_uv_vascular_band_mask(h, w)
        if vascular_band_mask is None
        else np.clip(np.asarray(vascular_band_mask, dtype=np.float32), 0.0, 1.0)
    )
    sulc_mask = (
        build_uv_sulcus_band_mask(h, w)
        if sulcus_band_mask is None
        else np.clip(np.asarray(sulcus_band_mask, dtype=np.float32), 0.0, 1.0)
    )
    if vasc_mask.shape != (h, w) or sulc_mask.shape != (h, w):
        raise ContractValidationError(
            f"Band mask shapes ({vasc_mask.shape}, {sulc_mask.shape}) must match UV ({h}, {w}).",
            agent_fix_hint="Resize band masks to match UV map dimensions.",
        )

    vasc_valid = vasc_mask >= 0.5
    sulc_valid = sulc_mask >= 0.5

    # 1. Multi-scale Frangi vesselness strictly inside anatomical vascular/tendon bands
    pos_ridge = np.where(vasc_valid, np.clip(weber, 0.0, None), 0.0)
    frangi = compute_multiscale_frangi_2d(
        pos_ridge,
        sigmas=cfg.frangi_sigmas,
        beta=cfg.frangi_beta,
        c_ratio=cfg.frangi_c_ratio,
    )
    raw_vein_mask = (
        (frangi >= cfg.vein_response_threshold) & (pos_ridge >= cfg.vein_weber_floor) & vasc_valid
    )
    clean_vein_mask = reject_isolated_speckles(
        raw_vein_mask,
        radius=cfg.speckle_window_radius,
        min_support_px=cfg.min_speckle_support_px,
    )
    # Integrate smooth ridge height strictly masked to clean tubular veins & clamped <= 1.2 mm
    vein_strength = np.where(clean_vein_mask, frangi, 0.0)
    peak_frangi = float(np.max(vein_strength)) if bool(np.any(clean_vein_mask)) else 0.0
    vein_norm = (
        (vein_strength / peak_frangi) if peak_frangi > 1e-6 else np.zeros((h, w), dtype=np.float32)
    )
    height_cap = min(float(cfg.vein_max_height_mm), MAX_VEIN_HEIGHT_MM)
    vein_disp_mm = np.clip(vein_norm * height_cap, 0.0, MAX_VEIN_HEIGHT_MM).astype(np.float32)
    vein_disp_mm = np.where(clean_vein_mask & vasc_valid, vein_disp_mm, 0.0).astype(np.float32)

    # 2. Fitzpatrick-fair sulcus AO: Weber darkening + optional negative surface curvature
    neg_valley = np.clip(-weber, 0.0, 1.0)
    if flexed_curvature_map is not None:
        curv = np.asarray(flexed_curvature_map, dtype=np.float64)
        if curv.shape != (h, w):
            raise ContractValidationError(
                f"flexed_curvature_map shape {curv.shape} != UV ({h}, {w}).",
                agent_fix_hint="Supply flexed_curvature_map matching UV dimensions.",
            )
        neg_curv = np.clip(-curv, 0.0, None)
        c_scale = max(float(np.percentile(neg_curv, 99.0)), 1e-5)
        sulc_signal = 0.65 * neg_valley + 0.35 * np.clip(neg_curv / c_scale, 0.0, 1.0)
    else:
        sulc_signal = neg_valley

    # Smooth valley slightly and mask to inter-muscular sulcus zones; flat dark skin -> 0.0
    sulc_smooth = separable_gaussian(np.where(sulc_valid, sulc_signal, 0.0), sigma=1.2)
    sulc_smooth = np.where(sulc_valid, sulc_smooth, 0.0)
    sulc_norm = np.clip(sulc_smooth / 0.25, 0.0, 1.0)
    sulc_strength = float(np.clip(cfg.sulcus_strength, 0.0, MAX_SULCUS_STRENGTH))
    sulcus_ao = np.clip(1.0 - sulc_strength * sulc_norm, 1.0 - MAX_SULCUS_STRENGTH, 1.0).astype(
        np.float32
    )

    # 3. Strain-coupled taut roughness delta ([-0.12, 0.0]) & sweat coat boost ([0.0, 0.35])
    if surface_strain_map is not None:
        strain = np.clip(np.asarray(surface_strain_map, dtype=np.float64), 0.0, 1.0)
        if strain.shape != (h, w):
            raise ContractValidationError(
                f"surface_strain_map shape {strain.shape} != UV ({h}, {w}).",
                agent_fix_hint="Supply surface_strain_map matching UV dimensions.",
            )
    else:
        # Derive local skin tension envelope from combined active ridge/valley deformation
        strain = np.clip(
            separable_gaussian(np.maximum(vein_norm, sulc_norm), sigma=3.0) * 1.35, 0.0, 1.0
        )

    max_delta = float(np.clip(cfg.max_taut_roughness_delta, MIN_TAUT_ROUGHNESS_DELTA, 0.0))
    taut_map = np.clip(max_delta * strain, MIN_TAUT_ROUGHNESS_DELTA, 0.0).astype(np.float32)
    active_strain = strain[strain > 0.05]
    mean_strain = float(np.mean(active_strain)) if active_strain.size > 0 else 0.0
    scalar_taut = float(np.clip(max_delta * mean_strain, MIN_TAUT_ROUGHNESS_DELTA, 0.0))
    sweat_boost = float(np.clip(cfg.sweat_intensity * mean_strain, 0.0, MAX_SWEAT_COAT_BOOST))

    actual_max_vein_mm = float(np.max(vein_disp_mm)) if vein_disp_mm.size > 0 else 0.0
    spec = MuscleSurfaceDetailSpec(
        vein_displacement_map="vein_displacement.png",
        vein_max_height_mm=round(min(actual_max_vein_mm, MAX_VEIN_HEIGHT_MM), 4),
        sulcus_ao_map="sulcus_ao.png",
        sulcus_strength=round(sulc_strength, 4),
        taut_roughness_delta_map="taut_roughness_delta.png",
        taut_roughness_delta=round(scalar_taut, 4),
        sweat_coat_boost=round(sweat_boost, 4),
        vascular_band_mask_map="vascular_band_mask.png",
    )

    return SubdermalBakeOutput(
        vein_displacement_mm=vein_disp_mm,
        vein_binary_mask=clean_vein_mask,
        sulcus_ao_map=sulcus_ao,
        taut_roughness_delta_map=taut_map,
        vascular_band_mask=vasc_mask,
        sulcus_band_mask=sulc_mask,
        spec=spec,
    )


__all__ = [
    "SubdermalBakeConfig",
    "SubdermalBakeOutput",
    "bake_subdermal_muscle_detail",
    "compute_binary_f1",
    "compute_multiscale_frangi_2d",
    "compute_weber_relative_residual",
    "count_isolated_speckles",
    "reject_isolated_speckles",
    "to_linear_luminance",
]
