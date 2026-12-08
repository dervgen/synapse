# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Phase 2-B 5-Dimensional Spatial Attribution & Character Face Evaluation Gates.

Implements ``DESIGN-0124-01 §4``, ``DESIGN-0124-02 §1.3``, and ``REVIEW-2026-12-08-RFC0124 (R124-07)``:
1. Dimension 1 — Canonical delit UV Albedo CIE ΔE00 heatmap (delegating to
   ``synapse.bench.face_tex_report.render_uv_error_heatmap_rgb``).
2. Dimension 2 — Feathered area-normalized 7-region occlusion sensitivity with dual baselines
   (Gaussian blur ``sigma=9 px`` + canonical mean-face replacement; zero hard gray boxes).
3. Dimension 3 — 3D skeletal/facial proportion vector (``<= 1.5 mm``) & ``±90°`` profile silhouette
   IoU (``>= 0.93``).
4. Dimension 4 — Pose-bracketed 3-view identity (``0° / ±35° / ±70°`` Commercial DINOv2 & Research
   ArcFace dual-lane thresholds), visibility-weighted joint BA (``<= 2.5 px``), expression AU
   decoupling (``target <= 0.15``, ``crosstalk <= 0.08``), and dual-domain freeze silence
   (``frozen_vertex_max_disp_mm <= 0.05`` / ``0.0`` for ``M1-C``, ``uv_albedo_frozen_delta_e00 <= 1.5``,
   ``transition_patch_lpips <= 0.12``).
5. Dimension 5 — ``FaceJevCritic`` non-overriding gate (``NEG-124-10``) via
   ``synapse.inspect.face_jev_critic.merge_face_jev_with_hard_gates``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from synapse.bench.face_tex_report import render_uv_error_heatmap_rgb
from synapse.inspect.face_jev_critic import (
    FaceJevAuditReport,
    FaceJevCritic,
    FaceJevObservation,
    merge_face_jev_with_hard_gates,
)
from synapse.metrics.face_texture import compute_identity_similarity
from synapse.metrics.fgpp_fidelity import silhouette_iou
from synapse.metrics.perceptual import dino_cosine_sim, patch_lpips
from synapse.morph.schemas import EvalLicenseLane, SpatialDiffHotspot
from synapse.style.aces_color import ciede2000_delta_e, rgb_to_cielab

__all__ = [
    "COMMERCIAL_VIEW_PAIR_THRESHOLDS",
    "FACE_SEVEN_REGIONS",
    "OCCLUSION_BLUR_SIGMA_PX",
    "OCCLUSION_RAW_LIFT_THRESHOLD",
    "RESEARCH_VIEW_PAIR_THRESHOLDS",
    "RESEARCH_VIEW_WEIGHTED_MIN",
    "DualDomainFreezeResult",
    "ExpressionAuDecouplingResult",
    "FacialProportion3DResult",
    "OcclusionAttributionResult",
    "PoseBracketedIdResult",
    "RegionOcclusionScore",
    "UvAlbedoAttributionResult",
    "VisibilityBaResult",
    "build_canonical_7region_masks",
    "compute_feathered_occlusion_attribution",
    "compute_uv_albedo_attribution",
    "compute_view_pair_cosines",
    "compute_visibility_weighted_ba_residual",
    "evaluate_3d_facial_proportions",
    "evaluate_dual_domain_freeze_silence",
    "evaluate_expression_au_decoupling",
    "evaluate_face_jev_non_overriding_gate",
    "evaluate_pose_bracketed_3view_identity",
    "gaussian_blur_2d",
]

FACE_SEVEN_REGIONS: tuple[str, ...] = (
    "brows",
    "eyes",
    "nose",
    "mouth",
    "jawline",
    "cheeks",
    "forehead",
)

# Dimension 2 constants (DESIGN-0124-01 §4.1 / R124-07)
OCCLUSION_BLUR_SIGMA_PX: float = 9.0
OCCLUSION_AREA_EPS: float = 0.02
OCCLUSION_RAW_LIFT_THRESHOLD: float = 0.03

# Dimension 4 dual-lane pose-bracketed 3-view ID thresholds (DESIGN-0124-02 §1.3)
COMMERCIAL_VIEW_PAIR_THRESHOLDS: dict[str, float] = {
    "0_35": 0.78,
    "35_70": 0.72,
    "0_70": 0.66,
}
RESEARCH_VIEW_PAIR_THRESHOLDS: dict[str, float] = {
    "0_35": 0.72,
    "35_70": 0.64,
    "0_70": 0.56,
}
RESEARCH_VIEW_PAIR_WEIGHTS: dict[str, float] = {
    "0_35": 0.40,
    "35_70": 0.35,
    "0_70": 0.25,
}
RESEARCH_VIEW_WEIGHTED_MIN: float = 0.68


# ---------------------------------------------------------------------------
# Pure-NumPy Gaussian Feathering Helpers (zero hard gray box artifacts)
# ---------------------------------------------------------------------------


def _gaussian_kernel_1d(sigma: float) -> NDArray[np.float64]:
    s = max(float(sigma), 1e-3)
    radius = max(1, math.ceil(3.0 * s))
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (xs / s) ** 2)
    return np.asarray(k / np.sum(k), dtype=np.float64)


def gaussian_blur_2d(
    image: NDArray[Any],
    sigma: float = OCCLUSION_BLUR_SIGMA_PX,
) -> NDArray[np.float64]:
    """Separable 2D Gaussian blur for ``(H, W)`` or ``(H, W, C)`` arrays in pure NumPy."""
    arr = np.asarray(image, dtype=np.float64)
    if sigma <= 1e-4:
        return arr.copy()
    kernel = _gaussian_kernel_1d(sigma)
    r = kernel.size // 2

    def _convolve_axis1(plane: NDArray[np.float64]) -> NDArray[np.float64]:
        padded = np.pad(plane, ((0, 0), (r, r)), mode="edge")
        out = np.zeros_like(plane)
        for i, w in enumerate(kernel):
            out += w * padded[:, i : i + plane.shape[1]]
        return out

    def _convolve_axis0(plane: NDArray[np.float64]) -> NDArray[np.float64]:
        padded = np.pad(plane, ((r, r), (0, 0)), mode="edge")
        out = np.zeros_like(plane)
        for i, w in enumerate(kernel):
            out += w * padded[i : i + plane.shape[0], :]
        return out

    if arr.ndim == 2:
        return _convolve_axis0(_convolve_axis1(arr))
    if arr.ndim == 3:
        channels = [_convolve_axis0(_convolve_axis1(arr[..., c])) for c in range(arr.shape[2])]
        return np.stack(channels, axis=-1)
    raise ValueError(f"Expected 2D or 3D array for gaussian_blur_2d, got shape {arr.shape}.")


def _mask_bbox_xywh(mask: NDArray[np.bool_]) -> tuple[float, float, float, float] | None:
    """Compute normalized ``(x, y, w, h)`` bounding box in ``[0, 1]`` for a binary mask."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if ys.size == 0 or h == 0 or w == 0:
        return None
    x0 = float(xs.min()) / float(w)
    y0 = float(ys.min()) / float(h)
    bw = float(xs.max() - xs.min() + 1) / float(w)
    bh = float(ys.max() - ys.min() + 1) / float(h)
    return (round(x0, 4), round(y0, 4), round(bw, 4), round(bh, 4))


# ---------------------------------------------------------------------------
# Dimension 1: Canonical Delit UV Albedo ΔE00 Heatmap
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UvAlbedoAttributionResult:
    """Canonical delit UV albedo ΔE00 audit & rendered heatmap."""

    mean_delta_e00: float
    frozen_uv_delta_e00: float
    frozen_gate_passed: bool
    delta_e00_map: NDArray[np.float32]
    heatmap_rgb_u8: NDArray[np.uint8]
    hotspots: tuple[SpatialDiffHotspot, ...]


def compute_uv_albedo_attribution(
    pred_albedo_uv: NDArray[Any],
    ref_albedo_uv: NDArray[Any],
    *,
    frozen_uv_mask: NDArray[Any] | None = None,
    visible_uv_mask: NDArray[Any] | None = None,
    uv_region_masks: Mapping[str, NDArray[Any]] | None = None,
    max_frozen_delta_e00: float = 1.5,
    vmax: float = 10.0,
) -> UvAlbedoAttributionResult:
    """Compute canonical delit UV Albedo ΔE00 map, frozen-zone gate, and heatmap RGB.

    Delegates colorization directly to ``synapse.bench.face_tex_report.render_uv_error_heatmap_rgb``.
    """
    pa = np.clip(np.asarray(pred_albedo_uv, dtype=np.float64), 0.0, 1.0)
    ra = np.clip(np.asarray(ref_albedo_uv, dtype=np.float64), 0.0, 1.0)
    de_map = np.asarray(
        ciede2000_delta_e(rgb_to_cielab(pa), rgb_to_cielab(ra)),
        dtype=np.float32,
    )

    vis_f = np.asarray(visible_uv_mask, dtype=np.float64) if visible_uv_mask is not None else None
    if vis_f is not None and np.any(vis_f > 0.35):
        mean_de = float(np.mean(de_map[vis_f > 0.35]))
    else:
        mean_de = float(np.mean(de_map))

    if frozen_uv_mask is not None:
        fm = np.asarray(frozen_uv_mask, dtype=np.float64) > 0.5
        frozen_de = float(np.mean(de_map[fm])) if np.any(fm) else 0.0
    else:
        frozen_de = 0.0

    heatmap = render_uv_error_heatmap_rgb(
        de_map,
        vmin=0.0,
        vmax=float(vmax),
        visible_mask=vis_f,
    )

    hotspots: list[SpatialDiffHotspot] = []
    if uv_region_masks:
        for reg_id, raw_m in uv_region_masks.items():
            rm = np.asarray(raw_m, dtype=np.float64) > 0.5
            if not np.any(rm):
                continue
            reg_de = float(np.mean(de_map[rm]))
            if reg_de > max_frozen_delta_e00:
                sev = float(np.clip(reg_de / max(vmax, 1e-6), 0.0, 1.0))
                hotspots.append(
                    SpatialDiffHotspot(
                        region_id=reg_id,
                        severity=round(sev, 4),
                        metric_name="uv_albedo_delta_e00",
                        value=round(reg_de, 4),
                        bbox_xywh=_mask_bbox_xywh(rm),
                        remediation_hint=(
                            f"Reduce delit UV albedo drift in '{reg_id}' (ΔE00={reg_de:.2f} > "
                            f"{max_frozen_delta_e00:.1f})."
                        ),
                    )
                )
        hotspots.sort(key=lambda h: h.severity, reverse=True)

    return UvAlbedoAttributionResult(
        mean_delta_e00=round(mean_de, 4),
        frozen_uv_delta_e00=round(frozen_de, 4),
        frozen_gate_passed=frozen_de <= max_frozen_delta_e00,
        delta_e00_map=de_map,
        heatmap_rgb_u8=heatmap,
        hotspots=tuple(hotspots),
    )


# ---------------------------------------------------------------------------
# Dimension 2: Feathered Area-Normalized 7-Region Occlusion Sensitivity
# ---------------------------------------------------------------------------


def build_canonical_7region_masks(
    height: int,
    width: int,
) -> dict[str, NDArray[np.bool_]]:
    """Construct canonical 7-region normalized face parsing masks (brows..forehead)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    yn = yy / max(float(height - 1), 1.0)
    xn = xx / max(float(width - 1), 1.0)

    def _ell(cx: float, cy: float, rx: float, ry: float) -> NDArray[np.bool_]:
        return np.asarray(((xn - cx) / rx) ** 2 + ((yn - cy) / ry) ** 2 <= 1.0, dtype=bool)

    forehead = _ell(0.50, 0.21, 0.25, 0.09)
    brows = _ell(0.37, 0.34, 0.09, 0.03) | _ell(0.63, 0.34, 0.09, 0.03)
    eyes = _ell(0.37, 0.42, 0.08, 0.04) | _ell(0.63, 0.42, 0.08, 0.04)
    nose = _ell(0.50, 0.53, 0.075, 0.11)
    mouth = _ell(0.50, 0.71, 0.12, 0.055)
    cheeks = _ell(0.30, 0.58, 0.10, 0.10) | _ell(0.70, 0.58, 0.10, 0.10)
    jawline = _ell(0.50, 0.84, 0.24, 0.08) & (~mouth) & (~_ell(0.50, 0.76, 0.17, 0.05))

    return {
        "brows": brows,
        "eyes": eyes,
        "nose": nose,
        "mouth": mouth,
        "jawline": jawline,
        "cheeks": cheeks,
        "forehead": forehead,
    }


def _zero_centered_spatial_similarity(
    img_a: NDArray[Any],
    img_b: NDArray[Any],
    *,
    mask: NDArray[np.bool_] | None = None,
) -> float:
    """Zero-centered aligned-face spatial chromaticity + gradient cosine similarity (CPU default).

    Crops tightly to the visible face union mask and subtracts mean skin tone inside the face
    so localized 3D shading/geometry discrepancies (e.g. a 3 mm nose bridge shift) produce
    crisp, high-SNR occlusion lift across both blur and mean-face baselines.
    """
    a = np.clip(np.asarray(img_a, dtype=np.float64), 0.0, 1.0)
    b = np.clip(np.asarray(img_b, dtype=np.float64), 0.0, 1.0)
    if mask is not None and np.any(mask):
        ys, xs = np.nonzero(mask)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        a = a[y0:y1, x0:x1]
        b = b[y0:y1, x0:x1]
        sub_m = mask[y0:y1, x0:x1]
    else:
        sub_m = np.ones(a.shape[:2], dtype=bool)
    if np.array_equal(a, b):
        return 1.0

    def _feat(img: NDArray[np.float64]) -> NDArray[np.float64]:
        h, w = img.shape[:2]
        # Subtract mean face RGB within the face mask to eliminate global skin DC offset
        mean_rgb = np.mean(img[sub_m], axis=0) if np.any(sub_m) else np.mean(img, axis=(0, 1))
        centered = (img - mean_rgb[None, None, :]) * sub_m[..., None].astype(np.float64)
        lum = 0.2126 * centered[..., 0] + 0.7152 * centered[..., 1] + 0.0722 * centered[..., 2]
        gx = np.diff(lum, axis=1, prepend=lum[:, :1]) * sub_m.astype(np.float64)
        gy = np.diff(lum, axis=0, prepend=lum[:1, :]) * sub_m.astype(np.float64)
        gmag = np.hypot(gx, gy)
        feats: list[float] = []
        for grid in (6, 12):
            ye = np.linspace(0, h, grid + 1, dtype=np.int64)
            xe = np.linspace(0, w, grid + 1, dtype=np.int64)
            for yi in range(grid):
                ys_i, y1_i = int(ye[yi]), max(int(ye[yi + 1]), int(ye[yi]) + 1)
                for xi in range(grid):
                    xs_i, x1_i = int(xe[xi]), max(int(xe[xi + 1]), int(xe[xi]) + 1)
                    p = centered[ys_i:y1_i, xs_i:x1_i]
                    feats.extend(
                        [
                            float(np.mean(p[..., 0])),
                            float(np.mean(p[..., 1])),
                            float(np.mean(p[..., 2])),
                            float(np.mean(gx[ys_i:y1_i, xs_i:x1_i])) * 6.0,
                            float(np.mean(gy[ys_i:y1_i, xs_i:x1_i])) * 6.0,
                            float(np.mean(gmag[ys_i:y1_i, xs_i:x1_i])) * 6.0,
                        ]
                    )
        vec = np.asarray(feats, dtype=np.float64)
        vec -= float(np.mean(vec))
        n = float(np.linalg.norm(vec))
        return vec / max(n, 1e-10)

    fa = _feat(a)
    fb = _feat(b)
    return float(np.clip(np.dot(fa, fb), -1.0, 1.0))


@dataclass(frozen=True)
class RegionOcclusionScore:
    """Per-region dual-baseline feathered occlusion attribution metrics."""

    region_id: str
    area_ratio: float
    s_base: float
    s_masked_blur: float
    s_masked_mean: float
    lift_blur: float
    lift_mean: float
    raw_min_lift: float
    score_attr: float
    is_hotspot: bool
    bbox_xywh: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class OcclusionAttributionResult:
    """Aggregated 7-region feathered occlusion sensitivity report (R124-07)."""

    s_base: float
    region_scores: dict[str, RegionOcclusionScore]
    ranked_regions: tuple[str, ...]
    hotspots: tuple[SpatialDiffHotspot, ...]


def compute_feathered_occlusion_attribution(
    pred_image: NDArray[Any],
    ref_image: NDArray[Any],
    *,
    region_masks: Mapping[str, NDArray[Any]] | None = None,
    mean_face_image: NDArray[Any] | None = None,
    visibility_mask: NDArray[Any] | None = None,
    blur_sigma_px: float = OCCLUSION_BLUR_SIGMA_PX,
    raw_lift_threshold: float = OCCLUSION_RAW_LIFT_THRESHOLD,
    similarity_fn: Callable[[NDArray[np.float64], NDArray[np.float64]], float] | None = None,
) -> OcclusionAttributionResult:
    """Compute feathered area-normalized 7-region occlusion sensitivity (DESIGN-0124-01 §4.1).

    Uses dual baselines — Gaussian-feathered blur (``sigma=9 px``, ``B_blur``) AND canonical
    mean-face replacement (``B_mean``) — never hard gray boxes:
    ``lift_b(k) = S_masked,b(k) - S_base``
    ``score_attr(k) = min(lift_blur(k), lift_mean(k)) / sqrt(area_ratio(k) + 0.02)``
    Flags region ``k`` as a true hotspot ONLY when both lifts are positive and
    ``min(lift_blur(k), lift_mean(k)) > +0.03``.
    """
    pred = np.clip(np.asarray(pred_image, dtype=np.float64), 0.0, 1.0)
    ref = np.clip(np.asarray(ref_image, dtype=np.float64), 0.0, 1.0)
    if pred.shape != ref.shape or pred.ndim != 3:
        raise ValueError(
            f"Expected matching (H, W, 3) RGB images, got pred={pred.shape}, ref={ref.shape}."
        )
    h, w, _ = pred.shape

    masks_raw = (
        dict(region_masks) if region_masks is not None else build_canonical_7region_masks(h, w)
    )
    vis = (
        np.asarray(visibility_mask, dtype=np.float64) > 0.5
        if visibility_mask is not None
        else np.ones((h, w), dtype=bool)
    )

    # Compute total visible union area across evaluated regions for area_ratio(k)
    visible_region_masks: dict[str, NDArray[np.bool_]] = {}
    union_mask = np.zeros((h, w), dtype=bool)
    for reg in FACE_SEVEN_REGIONS:
        if reg in masks_raw:
            rm = (np.asarray(masks_raw[reg], dtype=np.float64) > 0.5) & vis
        else:
            rm = np.zeros((h, w), dtype=bool)
        visible_region_masks[reg] = rm
        union_mask |= rm
    total_face_px = max(float(np.sum(union_mask)), 1.0)

    sim_eval = (
        similarity_fn
        if similarity_fn is not None
        else (
            lambda a, b: _zero_centered_spatial_similarity(
                a, b, mask=union_mask if np.any(union_mask) else vis
            )
        )
    )

    # Precompute dual baselines: B_blur (sigma=9 px Gaussian) and B_mean (canonical mean face)
    pred_blur = gaussian_blur_2d(pred, sigma=blur_sigma_px)
    ref_blur = gaussian_blur_2d(ref, sigma=blur_sigma_px)
    if mean_face_image is not None:
        mean_face = np.clip(np.asarray(mean_face_image, dtype=np.float64), 0.0, 1.0)
    else:
        # Smooth low-frequency canonical skin/face prior when external mean face is not supplied
        mean_face = gaussian_blur_2d(ref, sigma=max(blur_sigma_px * 2.0, 14.0))

    s_base = float(sim_eval(pred, ref))

    # Feather sigma for soft alpha mask transitions (preserves peak ~1.0 inside core, zero hard step)
    feather_sigma = max(1.5, min(blur_sigma_px * 0.4, 4.0))

    scores: dict[str, RegionOcclusionScore] = {}
    hotspots: list[SpatialDiffHotspot] = []

    for reg in FACE_SEVEN_REGIONS:
        rm = visible_region_masks[reg]
        area_px = float(np.sum(rm))
        if area_px < 1.0:
            scores[reg] = RegionOcclusionScore(
                region_id=reg,
                area_ratio=0.0,
                s_base=s_base,
                s_masked_blur=s_base,
                s_masked_mean=s_base,
                lift_blur=0.0,
                lift_mean=0.0,
                raw_min_lift=0.0,
                score_attr=0.0,
                is_hotspot=False,
                bbox_xywh=None,
            )
            continue

        area_ratio = area_px / total_face_px
        alpha_raw = gaussian_blur_2d(rm.astype(np.float64), sigma=feather_sigma)
        peak = float(np.max(alpha_raw))
        alpha = np.clip(alpha_raw / max(peak, 1e-6), 0.0, 1.0)[..., None]

        # Symmetric feathered baseline replacement on both pred & ref (no hard gray edges)
        pred_m_blur = (1.0 - alpha) * pred + alpha * pred_blur
        ref_m_blur = (1.0 - alpha) * ref + alpha * ref_blur
        s_blur = float(sim_eval(pred_m_blur, ref_m_blur))

        pred_m_mean = (1.0 - alpha) * pred + alpha * mean_face
        ref_m_mean = (1.0 - alpha) * ref + alpha * mean_face
        s_mean = float(sim_eval(pred_m_mean, ref_m_mean))

        lift_blur = s_blur - s_base
        lift_mean = s_mean - s_base
        raw_min = min(lift_blur, lift_mean)
        score_attr = raw_min / math.sqrt(area_ratio + OCCLUSION_AREA_EPS)
        is_hot = (lift_blur > 0.0) and (lift_mean > 0.0) and (raw_min > raw_lift_threshold)
        bbox = _mask_bbox_xywh(rm)

        scores[reg] = RegionOcclusionScore(
            region_id=reg,
            area_ratio=round(area_ratio, 4),
            s_base=round(s_base, 5),
            s_masked_blur=round(s_blur, 5),
            s_masked_mean=round(s_mean, 5),
            lift_blur=round(lift_blur, 5),
            lift_mean=round(lift_mean, 5),
            raw_min_lift=round(raw_min, 5),
            score_attr=round(score_attr, 5),
            is_hotspot=is_hot,
            bbox_xywh=bbox,
        )

        if is_hot:
            sev = float(np.clip(score_attr * 2.0, 0.0, 1.0))
            hotspots.append(
                SpatialDiffHotspot(
                    region_id=reg,
                    severity=round(sev, 4),
                    metric_name="feathered_occ_attr",
                    value=round(score_attr, 5),
                    bbox_xywh=bbox,
                    remediation_hint=(
                        f"Region '{reg}' drives identity discrepancy "
                        f"(lift_blur={lift_blur:+.3f}, lift_mean={lift_mean:+.3f}, "
                        f"score_attr={score_attr:+.3f}); refine via targeted M1-B/M1-C."
                    ),
                )
            )

    ranked = tuple(sorted(FACE_SEVEN_REGIONS, key=lambda r: scores[r].score_attr, reverse=True))
    hotspots.sort(key=lambda hs: hs.value, reverse=True)

    return OcclusionAttributionResult(
        s_base=round(s_base, 5),
        region_scores=scores,
        ranked_regions=ranked,
        hotspots=tuple(hotspots),
    )


# ---------------------------------------------------------------------------
# Dimension 3: 3D Skeletal/Facial Proportion Vector & ±90° Full Profile
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FacialProportion3DResult:
    """3D facial skeletal proportion errors (mm) and ±90° profile silhouette IoU."""

    inter_pupillary_err_mm: float
    nose_bridge_err_mm: float
    jaw_angle_err_mm: float
    chin_projection_err_mm: float
    max_proportion_err_mm: float
    profile_90_silhouette_iou: float | None
    passed: bool
    violations: tuple[str, ...]
    hotspots: tuple[SpatialDiffHotspot, ...]


def evaluate_3d_facial_proportions(
    pred_landmarks_3d_mm: Mapping[str, Sequence[float]],
    ref_landmarks_3d_mm: Mapping[str, Sequence[float]],
    *,
    profile_90_pred_mask: NDArray[Any] | None = None,
    profile_90_ref_mask: NDArray[Any] | None = None,
    max_prop_err_mm: float = 1.5,
    min_profile_90_iou: float = 0.93,
) -> FacialProportion3DResult:
    """Compute 3D facial bone proportion errors (<= 1.5 mm) and ±90° profile silhouette IoU (>= 0.93)."""

    def _pt(m: Mapping[str, Sequence[float]], key: str) -> NDArray[np.float64]:
        return np.asarray(m[key], dtype=np.float64)

    def _dist_err(k1: str, k2: str) -> float:
        if (
            k1 in pred_landmarks_3d_mm
            and k2 in pred_landmarks_3d_mm
            and k1 in ref_landmarks_3d_mm
            and k2 in ref_landmarks_3d_mm
        ):
            d_p = float(
                np.linalg.norm(_pt(pred_landmarks_3d_mm, k1) - _pt(pred_landmarks_3d_mm, k2))
            )
            d_r = float(np.linalg.norm(_pt(ref_landmarks_3d_mm, k1) - _pt(ref_landmarks_3d_mm, k2)))
            return abs(d_p - d_r)
        return 0.0

    def _pt_err(k: str) -> float:
        if k in pred_landmarks_3d_mm and k in ref_landmarks_3d_mm:
            return float(np.linalg.norm(_pt(pred_landmarks_3d_mm, k) - _pt(ref_landmarks_3d_mm, k)))
        return 0.0

    ipd_err = _dist_err("left_pupil", "right_pupil")
    nose_err = max(_dist_err("nasion", "nose_tip"), _pt_err("nose_bridge"))
    jaw_err = max(_dist_err("left_gonion", "right_gonion"), _pt_err("jaw_angle"))
    chin_err = max(_dist_err("nasion", "chin_menton"), _pt_err("chin_tip"))

    max_err = max(ipd_err, nose_err, jaw_err, chin_err)

    prof_iou: float | None = None
    if profile_90_pred_mask is not None and profile_90_ref_mask is not None:
        prof_iou = float(
            silhouette_iou(
                np.asarray(profile_90_pred_mask, dtype=np.float64) > 0.5,
                np.asarray(profile_90_ref_mask, dtype=np.float64) > 0.5,
            )
        )

    violations: list[str] = []
    hotspots: list[SpatialDiffHotspot] = []

    named_errs = (
        ("eyes", "inter_pupillary_err_mm", ipd_err),
        ("nose", "nose_bridge_err_mm", nose_err),
        ("jawline", "jaw_angle_err_mm", jaw_err),
        ("jawline", "chin_projection_err_mm", chin_err),
    )
    for region, metric_name, err_val in named_errs:
        if err_val > max_prop_err_mm:
            violations.append(f"{metric_name}={err_val:.2f} mm > {max_prop_err_mm:.2f} mm")
            hotspots.append(
                SpatialDiffHotspot(
                    region_id=region,
                    severity=round(float(np.clip(err_val / (3.0 * max_prop_err_mm), 0.0, 1.0)), 4),
                    metric_name="vertex_dist_mm",
                    value=round(err_val, 4),
                    remediation_hint=f"Adjust 3D anchor '{region}' ({metric_name}={err_val:.2f} mm).",
                )
            )

    if prof_iou is not None and prof_iou < min_profile_90_iou:
        violations.append(f"profile_90_silhouette_iou={prof_iou:.4f} < {min_profile_90_iou:.2f}")
        hotspots.append(
            SpatialDiffHotspot(
                region_id="nose",
                severity=round(float(np.clip((min_profile_90_iou - prof_iou) * 5.0, 0.0, 1.0)), 4),
                metric_name="profile_delta",
                value=round(prof_iou, 4),
                remediation_hint="Refine ±90° profile silhouette (nose bridge / chin Z-anchors via M1-B).",
            )
        )

    return FacialProportion3DResult(
        inter_pupillary_err_mm=round(ipd_err, 4),
        nose_bridge_err_mm=round(nose_err, 4),
        jaw_angle_err_mm=round(jaw_err, 4),
        chin_projection_err_mm=round(chin_err, 4),
        max_proportion_err_mm=round(max_err, 4),
        profile_90_silhouette_iou=round(prof_iou, 4) if prof_iou is not None else None,
        passed=len(violations) == 0,
        violations=tuple(violations),
        hotspots=tuple(hotspots),
    )


# ---------------------------------------------------------------------------
# Dimension 4: Pose-Bracketed 3-View ID, Visibility-Weighted BA, AU & Dual Freeze
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PoseBracketedIdResult:
    """Pose-bracketed 3-view (0° / ±35° / ±70°) identity evaluation under Commercial or Research lane."""

    license_lane: EvalLicenseLane
    view_pair_cos: dict[str, float]
    thresholds: dict[str, float]
    weighted_avg: float
    passed: bool
    violations: tuple[str, ...]


def compute_view_pair_cosines(
    view_0: NDArray[Any],
    view_35: NDArray[Any],
    view_70: NDArray[Any],
    *,
    license_lane: EvalLicenseLane = "commercial",
) -> dict[str, float]:
    """Compute pairwise ``{"0_35", "35_70", "0_70"}`` cosine similarities from 1D embeddings or 2D RGB views."""
    v0 = np.asarray(view_0, dtype=np.float64)
    v35 = np.asarray(view_35, dtype=np.float64)
    v70 = np.asarray(view_70, dtype=np.float64)

    def _pair_sim(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
        if a.ndim == 1 and b.ndim == 1:
            sim, _ = compute_identity_similarity(a, b)
            return float(sim)
        if license_lane == "commercial":
            return float(dino_cosine_sim(a, b, backend="auto"))
        sim, _ = compute_identity_similarity(a, b)
        return float(sim)

    return {
        "0_35": round(_pair_sim(v0, v35), 4),
        "35_70": round(_pair_sim(v35, v70), 4),
        "0_70": round(_pair_sim(v0, v70), 4),
    }


def evaluate_pose_bracketed_3view_identity(
    view_pair_cos: Mapping[str, float],
    *,
    license_lane: EvalLicenseLane = "commercial",
) -> PoseBracketedIdResult:
    """Validate ``0° / ±35° / ±70°`` pairwise cosines against dual-lane RFC 0124 thresholds."""
    thresholds = (
        dict(COMMERCIAL_VIEW_PAIR_THRESHOLDS)
        if license_lane == "commercial"
        else dict(RESEARCH_VIEW_PAIR_THRESHOLDS)
    )
    cos_clean = {k: float(view_pair_cos.get(k, 0.0)) for k in ("0_35", "35_70", "0_70")}
    violations: list[str] = []
    for pair_key, floor in thresholds.items():
        val = cos_clean[pair_key]
        if val < floor:
            violations.append(
                f"view_pair_cos[{pair_key}]={val:.3f} < {floor:.2f} (lane={license_lane})"
            )

    weighted_avg = sum(
        RESEARCH_VIEW_PAIR_WEIGHTS[k] * cos_clean[k] for k in ("0_35", "35_70", "0_70")
    )
    if license_lane == "research_eval" and weighted_avg < RESEARCH_VIEW_WEIGHTED_MIN:
        violations.append(
            f"research_view_weighted_avg={weighted_avg:.3f} < {RESEARCH_VIEW_WEIGHTED_MIN:.2f}"
        )

    return PoseBracketedIdResult(
        license_lane=license_lane,
        view_pair_cos={k: round(v, 4) for k, v in cos_clean.items()},
        thresholds=thresholds,
        weighted_avg=round(weighted_avg, 4),
        passed=len(violations) == 0,
        violations=tuple(violations),
    )


@dataclass(frozen=True)
class VisibilityBaResult:
    """Visibility-weighted multi-view joint BA reprojection residual (512px normalized box)."""

    joint_ba_visible_reproj_px: float
    per_view_visible_reproj_px: tuple[float, ...]
    visible_landmark_count: int
    occluded_landmark_count: int
    passed: bool
    violations: tuple[str, ...]


def compute_visibility_weighted_ba_residual(
    projected_landmarks_per_view: Sequence[NDArray[Any]],
    observed_landmarks_per_view: Sequence[NDArray[Any]],
    visibility_masks_per_view: Sequence[NDArray[Any]],
    *,
    image_sizes: Sequence[tuple[int, int]] | None = None,
    max_reproj_px: float = 2.5,
) -> VisibilityBaResult:
    """Compute visibility-weighted joint BA reprojection residual normalized to 512px box.

    Explicitly multiplies every landmark error by ``v_{t,i} in {0, 1}`` so self-occluded
    far-side landmarks (e.g. far eye/lip corner at ±70°) never corrupt joint BA error.
    """
    if not (
        len(projected_landmarks_per_view)
        == len(observed_landmarks_per_view)
        == len(visibility_masks_per_view)
    ):
        raise ValueError("Projected, observed, and visibility sequences must have equal length.")

    total_weighted_err = 0.0
    total_visible = 0
    total_occluded = 0
    per_view_errs: list[float] = []

    for idx, (proj, obs, vis) in enumerate(
        zip(
            projected_landmarks_per_view,
            observed_landmarks_per_view,
            visibility_masks_per_view,
            strict=True,
        )
    ):
        p_arr = np.asarray(proj, dtype=np.float64)
        o_arr = np.asarray(obs, dtype=np.float64)
        v_arr = (np.asarray(vis, dtype=np.float64) > 0.5).astype(np.float64)
        if p_arr.shape != o_arr.shape or p_arr.ndim != 2 or p_arr.shape[1] != 2:
            raise ValueError(
                f"View {idx} landmarks must match (N, 2), got proj={p_arr.shape}, obs={o_arr.shape}."
            )
        if v_arr.shape != (p_arr.shape[0],):
            raise ValueError(
                f"View {idx} visibility mask must have shape ({p_arr.shape[0]},), got {v_arr.shape}."
            )

        scale = 1.0
        if image_sizes is not None and idx < len(image_sizes):
            ih, iw = image_sizes[idx]
            scale = 512.0 / max(float(max(ih, iw)), 1.0)

        dists = np.linalg.norm(p_arr - o_arr, axis=-1) * scale
        n_vis = int(np.sum(v_arr > 0.5))
        n_occ = int(v_arr.size - n_vis)
        total_visible += n_vis
        total_occluded += n_occ

        if n_vis > 0:
            v_sum = float(np.sum(dists * v_arr))
            total_weighted_err += v_sum
            per_view_errs.append(round(v_sum / float(n_vis), 4))
        else:
            per_view_errs.append(0.0)

    mean_err = total_weighted_err / float(total_visible) if total_visible > 0 else 0.0
    violations: list[str] = []
    if mean_err > max_reproj_px:
        violations.append(f"joint_ba_visible_reproj_px={mean_err:.3f} px > {max_reproj_px:.2f} px")

    return VisibilityBaResult(
        joint_ba_visible_reproj_px=round(mean_err, 4),
        per_view_visible_reproj_px=tuple(per_view_errs),
        visible_landmark_count=total_visible,
        occluded_landmark_count=total_occluded,
        passed=len(violations) == 0,
        violations=tuple(violations),
    )


@dataclass(frozen=True)
class ExpressionAuDecouplingResult:
    """FACS Action Unit (AU) target precision & non-target crosstalk evaluation."""

    target_au_err: float
    crosstalk_au_err: float
    per_au_errors: dict[str, float]
    passed: bool
    violations: tuple[str, ...]


def evaluate_expression_au_decoupling(
    pred_aus: Mapping[str, float],
    target_aus: Mapping[str, float],
    target_au_names: Sequence[str],
    *,
    max_target_au_err: float = 0.15,
    max_crosstalk_au_err: float = 0.08,
) -> ExpressionAuDecouplingResult:
    """Validate target FACS AU accuracy (<= 0.15) and non-target AU crosstalk (<= 0.08)."""
    target_set = set(target_au_names)
    all_keys = sorted(set(pred_aus.keys()) | set(target_aus.keys()))
    per_err: dict[str, float] = {}
    t_errs: list[float] = []
    c_errs: list[float] = []

    for k in all_keys:
        err = abs(float(pred_aus.get(k, 0.0)) - float(target_aus.get(k, 0.0)))
        per_err[k] = round(err, 4)
        if k in target_set:
            t_errs.append(err)
        else:
            c_errs.append(err)

    target_err = max(t_errs) if t_errs else 0.0
    crosstalk_err = max(c_errs) if c_errs else 0.0

    violations: list[str] = []
    if target_err > max_target_au_err:
        violations.append(f"target_au_err={target_err:.3f} > {max_target_au_err:.2f}")
    if crosstalk_err > max_crosstalk_au_err:
        violations.append(f"crosstalk_au_err={crosstalk_err:.3f} > {max_crosstalk_au_err:.2f}")

    return ExpressionAuDecouplingResult(
        target_au_err=round(target_err, 4),
        crosstalk_au_err=round(crosstalk_err, 4),
        per_au_errors=per_err,
        passed=len(violations) == 0,
        violations=tuple(violations),
    )


@dataclass(frozen=True)
class DualDomainFreezeResult:
    """Dual-domain freeze silence check (geometry mm + delit UV ΔE00 + transition patch LPIPS)."""

    frozen_vertex_max_disp_mm: float
    uv_albedo_frozen_delta_e00: float
    transition_patch_lpips: float
    passed: bool
    violations: tuple[str, ...] = field(default_factory=tuple)


def evaluate_dual_domain_freeze_silence(
    pred_vertices_m: NDArray[Any],
    ref_vertices_m: NDArray[Any],
    frozen_vertex_mask: NDArray[Any],
    *,
    pred_albedo_uv: NDArray[Any] | None = None,
    ref_albedo_uv: NDArray[Any] | None = None,
    frozen_uv_mask: NDArray[Any] | None = None,
    pred_transition_rgb: NDArray[Any] | None = None,
    ref_transition_rgb: NDArray[Any] | None = None,
    is_expression_only_m1c: bool = False,
    max_frozen_disp_mm: float = 0.05,
    max_frozen_uv_delta_e00: float = 1.5,
    max_transition_patch_lpips: float = 0.12,
) -> DualDomainFreezeResult:
    """Evaluate geometry freeze silence (mm), canonical UV Albedo ΔE00, and transition patch LPIPS."""
    pv = np.asarray(pred_vertices_m, dtype=np.float64)
    rv = np.asarray(ref_vertices_m, dtype=np.float64)
    fm = np.asarray(frozen_vertex_mask, dtype=np.float64) > 0.5
    if pv.shape != rv.shape:
        raise ValueError(f"Vertex shape mismatch: pred={pv.shape}, ref={rv.shape}.")

    if np.any(fm):
        disp_mm = np.linalg.norm(pv[fm] - rv[fm], axis=-1) * 1000.0
        max_disp = float(np.max(disp_mm))
    else:
        max_disp = 0.0

    uv_de = 0.0
    if pred_albedo_uv is not None and ref_albedo_uv is not None:
        uv_res = compute_uv_albedo_attribution(
            pred_albedo_uv,
            ref_albedo_uv,
            frozen_uv_mask=frozen_uv_mask,
            max_frozen_delta_e00=max_frozen_uv_delta_e00,
        )
        uv_de = uv_res.frozen_uv_delta_e00

    trans_lpips = 0.0
    if pred_transition_rgb is not None and ref_transition_rgb is not None:
        trans_lpips = float(
            patch_lpips(
                np.asarray(pred_transition_rgb, dtype=np.float64),
                np.asarray(ref_transition_rgb, dtype=np.float64),
                patch_size=16,
                stride=8,
                backend="auto",
            )
        )

    eff_disp_limit = 0.0 if is_expression_only_m1c else float(max_frozen_disp_mm)
    violations: list[str] = []
    if max_disp > eff_disp_limit + 1e-9:
        violations.append(
            f"frozen_vertex_max_disp_mm={max_disp:.4f} mm > {eff_disp_limit:.2f} mm "
            f"(m1c_strict={is_expression_only_m1c})"
        )
    if uv_de > max_frozen_uv_delta_e00:
        violations.append(f"uv_albedo_frozen_delta_e00={uv_de:.3f} > {max_frozen_uv_delta_e00:.2f}")
    if trans_lpips > max_transition_patch_lpips:
        violations.append(
            f"transition_patch_lpips={trans_lpips:.3f} > {max_transition_patch_lpips:.2f}"
        )

    return DualDomainFreezeResult(
        frozen_vertex_max_disp_mm=round(max_disp, 5),
        uv_albedo_frozen_delta_e00=round(uv_de, 4),
        transition_patch_lpips=round(trans_lpips, 4),
        passed=len(violations) == 0,
        violations=tuple(violations),
    )


# ---------------------------------------------------------------------------
# Dimension 5: FaceJevCritic Non-Overriding Gate (NEG-124-10)
# ---------------------------------------------------------------------------


def evaluate_face_jev_non_overriding_gate(
    hard_violations: Sequence[str],
    *,
    jev_report: FaceJevAuditReport | None = None,
    jev_observation: FaceJevObservation | None = None,
    critic: FaceJevCritic | None = None,
    min_cleanliness: float = 0.65,
) -> tuple[bool, list[str], FaceJevAuditReport | None]:
    """Enforce ``NEG-124-10``: a ``1.0`` ``FaceJevCritic`` score NEVER overrides failed hard gates.

    Delegates directly to :func:`synapse.inspect.face_jev_critic.merge_face_jev_with_hard_gates`.
    """
    report = jev_report
    if report is None and jev_observation is not None:
        active_critic = critic if critic is not None else FaceJevCritic()
        report = active_critic.audit(jev_observation)

    if report is None:
        return len(hard_violations) == 0, list(hard_violations), None

    passed, combined = merge_face_jev_with_hard_gates(
        report,
        hard_violations,
        min_cleanliness=min_cleanliness,
    )
    return passed, combined, report
