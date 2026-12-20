# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Fingernail & toenail PBR sub-pack baker aligned with ``kNailKeratin`` (SYN-RFC-0080 PR-EX03).

Vectorized pure-NumPy 4-zone segmentation (nail bed / lunula / free edge / cuticle),
specular highlight stripping for ``nail_albedo``, translucent ``nail_free_edge_thickness``,
longitudinal growth-axis micro-ridge tangent normal (``z_mean >= 0.96``, height ``<= 0.25 mm``),
and short-range ``cuticle_ao_cavity`` occlusion.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from synapse.io.png import write_png_stdlib
from synapse.recon.skin_detail.extremity_contracts import (
    MAX_NAIL_RIDGE_MM,
    NailPBRSubPackSpec,
)
from synapse.render_core.pyramid import separable_gaussian

NAIL_ZONE_BACKGROUND: int = 0
NAIL_ZONE_BED: int = 1
NAIL_ZONE_LUNULA: int = 2
NAIL_ZONE_FREE_EDGE: int = 3
NAIL_ZONE_CUTICLE: int = 4


@dataclass(frozen=True)
class NailPBRBakeResult:
    """Baked ``kNailKeratin`` sub-pack maps, 4-zone segmentation, and metadata."""

    spec: NailPBRSubPackSpec
    nail_albedo: np.ndarray  # (H, W, 3) float32 [0, 1]
    nail_free_edge_thickness: np.ndarray  # (H, W) float32 [0, 1]
    nail_micro_normal: np.ndarray  # (H, W, 3) float32 unit tangent normal [-1, 1]
    cuticle_ao_cavity: np.ndarray  # (H, W) float32 [0, 1]
    zone_labels: np.ndarray  # (H, W) uint8 in {0..4}
    nail_normal_mean_z: float
    ridge_max_mm: float
    subpack_json_path: Path | None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "material_category": self.spec.material_category,
            "nail_normal_mean_z": round(self.nail_normal_mean_z, 5),
            "ridge_max_mm": round(self.ridge_max_mm, 4),
            "subpack_json_path": str(self.subpack_json_path) if self.subpack_json_path else None,
            "zone_pixel_counts": {
                "nail_bed": int(np.sum(self.zone_labels == NAIL_ZONE_BED)),
                "lunula": int(np.sum(self.zone_labels == NAIL_ZONE_LUNULA)),
                "free_edge": int(np.sum(self.zone_labels == NAIL_ZONE_FREE_EDGE)),
                "cuticle": int(np.sum(self.zone_labels == NAIL_ZONE_CUTICLE)),
            },
        }


def _to_rgb01(image: np.ndarray) -> np.ndarray:
    raw = np.asarray(image)
    is_u8 = raw.dtype == np.uint8
    arr = raw.astype(np.float32)
    if is_u8:
        arr = arr / 255.0
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    elif arr.shape[2] > 3:
        arr = arr[..., :3]
    return np.asarray(np.clip(arr, 0.0, 1.0), dtype=np.float32)


def _unit_2d(vec: tuple[float, float]) -> tuple[float, float]:
    gx, gy = float(vec[0]), float(vec[1])
    norm = math.hypot(gx, gy)
    if norm < 1e-9:
        return (0.0, -1.0)
    return (gx / norm, gy / norm)


def _encode_normal_uint8(normal_xyz: np.ndarray) -> np.ndarray:
    n = np.clip(normal_xyz * 0.5 + 0.5, 0.0, 1.0)
    return np.asarray(np.round(n * 255.0), dtype=np.uint8)


def segment_nail_four_zones(
    plate_rgb01: np.ndarray,
    nail_plate_mask: np.ndarray,
    growth_axis_uv: tuple[float, float] = (0.0, -1.0),
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Segment nail regions into 4 anatomical zones (bed, lunula, free edge, cuticle).

    Uses directional derivative of smoothed mask support along ``growth_axis_uv`` so
    any number of nails (single close-up or 5-digit atlas) are segmented simultaneously
    in pure vectorized NumPy.
    """
    _ = plate_rgb01
    mask = np.clip(np.asarray(nail_plate_mask, dtype=np.float32), 0.0, 1.0)
    h, w = mask.shape
    gx_axis, gy_axis = _unit_2d(growth_axis_uv)

    sigma_large = max(min(h, w) / 24.0, 2.0)
    smooth = separable_gaussian(mask, sigma_large)
    dy, dx = np.gradient(smooth)
    # Positive directional derivative enters nail at proximal cuticle; negative exits at free edge.
    dir_deriv = dx * gx_axis + dy * gy_axis
    inside = mask >= 0.30

    if np.any(inside):
        scale = max(float(np.percentile(np.abs(dir_deriv[inside]), 95)), 1e-5)
    else:
        scale = 1.0
    # Signed proximal (-1) -> bed (0) -> distal free edge (+1).
    t_signed = np.clip(-dir_deriv / scale, -1.0, 1.0)

    # Cuticle & lateral nail fold groove: narrow ring immediately around/at proximal nail edge.
    dilated = separable_gaussian((mask >= 0.25).astype(np.float32), max(min(h, w) / 64.0, 1.2))
    rim_ring = (dilated >= 0.18) & (mask < 0.45)
    proximal_rim = rim_ring & (t_signed <= 0.35)
    lateral_fold = rim_ring & (mask >= 0.06)
    cuticle_bool = proximal_rim | lateral_fold

    lunula_bool = inside & (~cuticle_bool) & (t_signed <= -0.32)
    free_edge_bool = inside & (~cuticle_bool) & (t_signed >= 0.40)
    nail_bed_bool = inside & (~cuticle_bool) & (~lunula_bool) & (~free_edge_bool)

    labels = np.full((h, w), NAIL_ZONE_BACKGROUND, dtype=np.uint8)
    labels[nail_bed_bool] = NAIL_ZONE_BED
    labels[lunula_bool] = NAIL_ZONE_LUNULA
    labels[free_edge_bool] = NAIL_ZONE_FREE_EDGE
    labels[cuticle_bool] = NAIL_ZONE_CUTICLE

    soft_zones = {
        "nail_bed": nail_bed_bool.astype(np.float32),
        "lunula": lunula_bool.astype(np.float32),
        "free_edge": free_edge_bool.astype(np.float32),
        "cuticle": cuticle_bool.astype(np.float32),
        "t_signed": t_signed.astype(np.float32),
    }
    return labels, soft_zones


def strip_nail_specular_highlights(
    plate_rgb01: np.ndarray,
    nail_plate_mask: np.ndarray,
) -> np.ndarray:
    """Strip specular glare peaks on shiny keratin plates while preserving nail bed tone."""
    rgb = _to_rgb01(plate_rgb01)
    mask = np.clip(np.asarray(nail_plate_mask, dtype=np.float32), 0.0, 1.0)
    inside = mask >= 0.25
    if not np.any(inside):
        return rgb.copy()

    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    max_c = np.max(rgb, axis=-1)
    min_c = np.min(rgb, axis=-1)
    sat = (max_c - min_c) / np.maximum(max_c, 1e-4)

    med_lum = float(np.median(lum[inside]))
    med_sat = float(np.median(sat[inside]))
    # Specular highlights exhibit luminance lift above nail-bed median and desaturated sheen.
    lum_excess = np.clip((lum - (med_lum + 0.05)) / max(0.95 - med_lum, 0.10), 0.0, 1.0)
    sat_drop = np.clip((med_sat + 0.06 - sat) / max(med_sat + 0.06, 0.10), 0.25, 1.0)
    glare_mask = np.clip(lum_excess * sat_drop * 2.2 * mask, 0.0, 1.0)

    # Diffuse fallback built from non-glare pixels inside the nail via normalized Gaussian blur.
    keep_w = np.maximum(mask * (1.0 - glare_mask), 1e-4)
    sigma = max(min(rgb.shape[0], rgb.shape[1]) / 16.0, 3.0)
    denom = np.maximum(separable_gaussian(keep_w, sigma), 1e-4)
    diffuse_rgb = np.stack(
        [separable_gaussian(rgb[..., ch] * keep_w, sigma) / denom for ch in range(3)],
        axis=-1,
    )
    # Clamp reconstructed diffuse to natural keratin luminance range.
    stripped = (
        rgb * (1.0 - glare_mask[..., None])
        + np.clip(diffuse_rgb, 0.0, 0.90) * (glare_mask[..., None])
    )
    return np.asarray(np.clip(stripped, 0.0, 1.0), dtype=np.float32)


def bake_nail_pbr_subpack(
    *,
    plate_rgb01: np.ndarray,
    nail_plate_mask: np.ndarray,
    growth_axis_uv: tuple[float, float] = (0.0, -1.0),
    output_dir: str | Path | None = None,
    ridge_max_mm: float = 0.18,
    free_edge_translucency: float = 0.45,
    lunula_intensity: float = 0.25,
) -> NailPBRBakeResult:
    """Bake ``kNailKeratin`` PBR sub-pack (albedo, free-edge thickness, micro-normal, cuticle AO)."""
    if not math.isfinite(ridge_max_mm) or ridge_max_mm < 0.0 or ridge_max_mm > MAX_NAIL_RIDGE_MM:
        raise ValueError(
            f"NEG-EX06 violation: ridge_max_mm={ridge_max_mm} must be in [0, {MAX_NAIL_RIDGE_MM}] mm."
        )

    rgb = _to_rgb01(plate_rgb01)
    mask = np.clip(np.asarray(nail_plate_mask, dtype=np.float32), 0.0, 1.0)
    if mask.shape != rgb.shape[:2]:
        raise ValueError(
            f"nail_plate_mask shape {mask.shape} != plate_rgb01 spatial shape {rgb.shape[:2]}."
        )

    h, w = mask.shape
    gx_axis, gy_axis = _unit_2d(growth_axis_uv)
    # Perpendicular axis across nail width drives longitudinal micro-ridges along growth axis.
    px_axis, py_axis = -gy_axis, gx_axis

    labels, zones = segment_nail_four_zones(rgb, mask, growth_axis_uv=(gx_axis, gy_axis))
    nail_albedo = strip_nail_specular_highlights(rgb, mask)

    # Subtle physiological chromophore refinement for lunula (pale crescent) & ivory free edge.
    lunula_w = separable_gaussian(zones["lunula"], 1.2) * mask
    free_w = separable_gaussian(zones["free_edge"], 1.2) * mask
    lunula_tint = np.array([0.88, 0.84, 0.80], dtype=np.float32)[None, None, :]
    free_tint = np.array([0.86, 0.83, 0.76], dtype=np.float32)[None, None, :]
    nail_albedo = np.clip(
        nail_albedo * (1.0 - 0.22 * lunula_w[..., None] - 0.25 * free_w[..., None])
        + lunula_tint * (0.22 * lunula_w[..., None])
        + free_tint * (0.25 * free_w[..., None]),
        0.0,
        1.0,
    ).astype(np.float32)

    # Free-edge translucency/thickness map (drives fulgur evaluateNailPlateOptics).
    t_01 = np.clip(0.5 * (zones["t_signed"] + 1.0), 0.0, 1.0)
    bed_thickness = (0.20 + 0.18 * t_01) * zones["nail_bed"]
    lunula_thickness = 0.15 * zones["lunula"]
    free_thickness = (0.65 + 0.30 * float(free_edge_translucency)) * zones["free_edge"]
    nail_free_edge_thickness = np.clip(
        separable_gaussian(bed_thickness + lunula_thickness + free_thickness, 1.0) * mask,
        0.0,
        1.0,
    ).astype(np.float32)

    # Longitudinal growth-axis micro-ridges (height strictly bounded by ridge_max_mm <= 0.25 mm).
    uu, vv = np.meshgrid(
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        np.linspace(0.0, 1.0, h, dtype=np.float32),
    )
    across = uu * px_axis + vv * py_axis
    along = uu * gx_axis + vv * gy_axis
    ridge_wave = (
        0.65 * np.sin(2.0 * np.pi * 42.0 * across + 0.3 * np.sin(2.0 * np.pi * 3.0 * along))
        + 0.35 * np.sin(2.0 * np.pi * 85.0 * across + 1.1)
    ).astype(np.float32)
    # Scale slope gently from physical ridge height so z_mean stays well above 0.96 (~0.99).
    amp_ratio = float(ridge_max_mm) / MAX_NAIL_RIDGE_MM
    slope_mag = 0.12 * amp_ratio * ridge_wave * mask
    nx = slope_mag * px_axis
    ny = slope_mag * py_axis
    nz = np.sqrt(np.maximum(1.0 - np.clip(nx * nx + ny * ny, 0.0, 0.35), 0.65)).astype(np.float32)
    nail_micro_normal = np.stack([nx, ny, nz], axis=-1)
    norms = np.linalg.norm(nail_micro_normal, axis=-1, keepdims=True)
    nail_micro_normal = (nail_micro_normal / np.maximum(norms, 1e-6)).astype(np.float32)

    active_nail = mask >= 0.25
    nail_mean_z = (
        float(np.mean(nail_micro_normal[..., 2][active_nail]))
        if np.any(active_nail)
        else float(np.mean(nail_micro_normal[..., 2]))
    )

    # Short-range cuticle & lateral nail fold ambient occlusion groove.
    cuticle_soft = separable_gaussian(zones["cuticle"], max(min(h, w) / 96.0, 1.0))
    cuticle_ao_cavity = np.clip(1.0 - 0.52 * cuticle_soft, 0.35, 1.0).astype(np.float32)

    spec = NailPBRSubPackSpec(
        material_category="kNailKeratin",
        nail_albedo_map="nail_albedo.png",
        nail_free_edge_thickness_map="nail_free_edge_thickness.png",
        nail_micro_normal_map="nail_micro_normal.png",
        cuticle_ao_cavity_map="cuticle_ao_cavity.png",
        ridge_max_mm=float(ridge_max_mm),
        free_edge_translucency=float(free_edge_translucency),
        lunula_intensity=float(lunula_intensity),
    )

    subpack_json_path: Path | None = None
    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        write_png_stdlib(
            out_path / spec.nail_albedo_map,
            np.round(nail_albedo * 255.0).astype(np.uint8),
        )
        write_png_stdlib(
            out_path / spec.nail_free_edge_thickness_map,
            np.round(np.repeat(nail_free_edge_thickness[..., None], 3, axis=-1) * 255.0).astype(
                np.uint8
            ),
        )
        write_png_stdlib(
            out_path / spec.nail_micro_normal_map,
            _encode_normal_uint8(nail_micro_normal),
        )
        write_png_stdlib(
            out_path / spec.cuticle_ao_cavity_map,
            np.round(np.repeat(cuticle_ao_cavity[..., None], 3, axis=-1) * 255.0).astype(np.uint8),
        )
        subpack_json_path = out_path / "nail_subpack.json"
        subpack_json_path.write_text(
            json.dumps(spec.to_aether_wire_dict(), indent=2) + "\n",
            encoding="utf-8",
        )

    return NailPBRBakeResult(
        spec=spec,
        nail_albedo=nail_albedo,
        nail_free_edge_thickness=nail_free_edge_thickness,
        nail_micro_normal=nail_micro_normal,
        cuticle_ao_cavity=cuticle_ao_cavity,
        zone_labels=labels,
        nail_normal_mean_z=nail_mean_z,
        ridge_max_mm=float(ridge_max_mm),
        subpack_json_path=subpack_json_path,
    )
