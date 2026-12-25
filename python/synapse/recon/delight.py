"""Intrinsic material de-lighting and albedo decomposition.

Removes cast shadows, directional key lighting, and ambient occlusion from
neural video frames using Spherical Harmonics (SH) irradiance estimation
and edge-preserving Retinex reflectance recovery.

``evaluate_spherical_harmonics_basis`` delegates to Layer-0 ``aether_geo``
(``@aether//render_math``) via ``synapse.bridge.aether_bridge`` when available,
falling back to an exact ``math.sqrt`` float64 NumPy implementation.
"""

from __future__ import annotations

import numpy as np

from synapse.recon._delight_color_ops import ColorSpaceDesc
from synapse.recon._delight_color_ops import (
    _delta_e_00 as _delta_e_00,
)
from synapse.recon._delight_color_ops import (
    _delta_e_76 as _delta_e_76,
)
from synapse.recon._delight_color_ops import (
    _ensure_linear as _ensure_linear,
)
from synapse.recon._delight_color_ops import (
    _project_mesh_to_view as _project_mesh_to_view,
)
from synapse.recon._delight_color_ops import (
    _rasterize_triangles as _rasterize_triangles,
)
from synapse.recon._delight_color_ops import (
    _rgb_to_lab as _rgb_to_lab,
)
from synapse.recon._delight_multiview import (
    _rasterize_uv_map as _rasterize_uv_map,
)
from synapse.recon._delight_multiview import (
    blend_multiview_seams as blend_multiview_seams,
)
from synapse.recon._delight_multiview import (
    delight_multiview_albedo as delight_multiview_albedo,
)
from synapse.recon._delight_sh_ops import (
    _build_chromaticity_mask as _build_chromaticity_mask,
)
from synapse.recon._delight_sh_ops import (
    _normalize_normals as _normalize_normals,
)
from synapse.recon._delight_sh_ops import (
    _pseudo_normal_map as _pseudo_normal_map,
)
from synapse.recon._delight_sh_ops import (
    _solve_sh_irradiance as _solve_sh_irradiance,
)
from synapse.recon._delight_sh_ops import (
    _spatial_smooth as _spatial_smooth,
)
from synapse.recon._delight_sh_ops import (
    evaluate_spherical_harmonics_basis as evaluate_spherical_harmonics_basis,
)
from synapse.recon.types import DelightResult
from synapse.render_core.color_eotf import linear_rgb_to_rec709_luminance


def delight(
    albedo: np.ndarray,
    normal: np.ndarray,
    radiance: np.ndarray,
    *,
    color_space: str | ColorSpaceDesc | None = None,
) -> np.ndarray:
    """Remove baked directional lighting and shadows from radiance image.

    Combines 2nd-order Spherical Harmonics ambient irradiance estimation
    with spatial Retinex illumination decomposition to factor out shading
    while preserving high-frequency surface texture.
    """
    is_uint8 = albedo.dtype == np.uint8 or radiance.dtype == np.uint8
    effective_cs: str | ColorSpaceDesc = (
        color_space
        if color_space is not None
        else (ColorSpaceDesc.srgb() if is_uint8 else ColorSpaceDesc.linear_srgb())
    )

    alb = np.asarray(albedo, dtype=np.float64)
    nrm = np.asarray(normal, dtype=np.float64)
    rad = np.asarray(radiance, dtype=np.float64)

    if is_uint8:
        alb = alb / 255.0
        rad = rad / 255.0

    if alb.ndim != 3 or alb.shape[2] != 3:
        return albedo

    alb = _ensure_linear(alb, color_space=effective_cs)
    rad = _ensure_linear(rad, color_space=effective_cs)

    h, w, c = alb.shape
    nrm_vec = _normalize_normals(nrm)

    flat_nrm = nrm_vec.reshape(-1, 3)
    flat_rad = rad.reshape(-1, 3)
    flat_alb = alb.reshape(-1, 3)

    sample_step = max(1, (h * w) // 2048)
    sub_nrm = flat_nrm[::sample_step]
    sub_rad = flat_rad[::sample_step]
    sub_alb = flat_alb[::sample_step]

    basis_sub = evaluate_spherical_harmonics_basis(sub_nrm)
    target_e = sub_rad / np.clip(sub_alb, 0.05, None)

    reg = 1e-3
    lhs = basis_sub.T @ basis_sub + reg * np.eye(9, dtype=np.float64)
    rhs = basis_sub.T @ target_e
    sh_coeffs = np.linalg.solve(lhs, rhs)

    basis_full = evaluate_spherical_harmonics_basis(flat_nrm)
    sh_irradiance = (basis_full @ sh_coeffs).reshape(h, w, c)
    sh_irradiance = np.clip(sh_irradiance, 0.1, 5.0)

    observed_illumination = rad / np.clip(alb, 0.05, None)
    smooth_illumination = _spatial_smooth(observed_illumination, radius=max(2, min(h, w) // 8))
    smooth_illumination = np.clip(smooth_illumination, 0.1, 5.0)

    total_shading = 0.5 * sh_irradiance + 0.5 * smooth_illumination
    total_shading = np.clip(total_shading, 0.1, 5.0)

    recovered_albedo = rad / total_shading

    target_lum = np.mean(alb, axis=(0, 1), keepdims=True)
    current_lum = np.mean(recovered_albedo, axis=(0, 1), keepdims=True)
    scale_factor = target_lum / np.clip(current_lum, 1e-4, None)
    scale_factor = np.clip(scale_factor, 0.5, 2.0)
    recovered_albedo = recovered_albedo * scale_factor

    if is_uint8:
        from synapse.style.aces_color import linear_to_srgb

        final_albedo = np.clip(linear_to_srgb(np.clip(recovered_albedo, 0.0, 1.0)), 0.0, 1.0)
        return np.asarray(np.round(final_albedo * 255.0).astype(np.uint8))

    final_albedo = np.clip(recovered_albedo, 0.0, None)
    return np.asarray(final_albedo, dtype=np.float32)


def decompose_intrinsic(
    radiance: np.ndarray,
    normal: np.ndarray | None = None,
    *,
    color_space: str | ColorSpaceDesc | None = None,
) -> DelightResult:
    """Decompose lit radiance into intrinsic Albedo, Shading, and Specular."""
    is_uint8 = np.asarray(radiance).dtype == np.uint8
    effective_cs: str | ColorSpaceDesc = (
        color_space
        if color_space is not None
        else (ColorSpaceDesc.srgb() if is_uint8 else ColorSpaceDesc.linear_srgb())
    )
    rad = np.asarray(radiance, dtype=np.float64)
    if is_uint8:
        rad = rad / 255.0

    rad = _ensure_linear(rad, color_space=effective_cs)
    h, w, _ = rad.shape

    norm_map = _pseudo_normal_map(rad) if normal is None else np.asarray(normal, dtype=np.float64)

    nrm_vec = _normalize_normals(norm_map)
    chroma_mask = _build_chromaticity_mask(rad)

    flat_nrm = nrm_vec.reshape(-1, 3)
    flat_mask = chroma_mask.reshape(-1)

    lum = linear_rgb_to_rec709_luminance(rad)
    flat_lum = lum.reshape(-1)

    median_lum = float(np.median(flat_lum[flat_mask]) if np.any(flat_mask) else np.median(flat_lum))
    median_lum = max(median_lum, 1e-6)
    normalized_lum = flat_lum / median_lum

    sh_lum_coeffs = _solve_sh_irradiance(flat_nrm, normalized_lum, flat_mask)

    basis_full = evaluate_spherical_harmonics_basis(flat_nrm)
    sh_shading_normalized = (basis_full @ sh_lum_coeffs).reshape(h, w)

    eps = 0.02
    e_max = 20.0
    sh_shading = np.clip(sh_shading_normalized * median_lum, eps, e_max)

    albedo_sh_lum = lum / sh_shading
    albedo_sh_smooth = _spatial_smooth(
        albedo_sh_lum[..., np.newaxis],
        radius=max(2, min(h, w) // 8),
    )[..., 0]
    albedo_sh_smooth = np.clip(albedo_sh_smooth, 1e-4, None)
    total_shading_lum = lum / albedo_sh_smooth
    total_shading_lum = np.clip(total_shading_lum, eps, e_max)

    shading_map = np.stack([total_shading_lum] * 3, axis=-1)

    sh_rgb_coeffs = np.zeros((9, 3), dtype=np.float64)
    for ch in range(3):
        ch_lum = rad[..., ch]
        ch_albedo = ch_lum / total_shading_lum
        ch_albedo_smooth = _spatial_smooth(
            ch_albedo[..., np.newaxis],
            radius=max(2, min(h, w) // 8),
        )[..., 0]
        ch_albedo_smooth = np.clip(ch_albedo_smooth, 1e-4, None)
        ch_shading = ch_lum / ch_albedo_smooth
        sh_rgb_coeffs[:, ch] = _solve_sh_irradiance(
            flat_nrm,
            ch_shading.reshape(-1),
            flat_mask,
            max_samples=2048,
        )

    albedo_map = rad / shading_map

    albedo_map = np.clip(albedo_map, 0.0, 1.0) if is_uint8 else np.clip(albedo_map, 0.0, None)
    albedo_map = albedo_map.astype(np.float32)

    # Reconstruct diffuse irradiance from solved 2nd-order SH coefficients (never tautological rad/shading*shading)
    sh_basis_full = evaluate_spherical_harmonics_basis(flat_nrm)
    sh_shading = np.clip((sh_basis_full @ sh_rgb_coeffs).reshape(h, w, 3), eps, e_max)
    shading_out = sh_shading.astype(np.float32)

    relit = albedo_map.astype(np.float64) * sh_shading
    specular_map = np.maximum(0.0, rad - relit).astype(np.float32)

    relit_clamped = np.clip(relit, 0.0, 1.0)
    rad_clamped = np.clip(rad, 0.0, 1.0)
    # Both `relit` and `rad` are already linearized above by `_ensure_linear`; never double-apply sRGB EOTF.
    lab_relit = _rgb_to_lab(relit_clamped, is_linear=True)
    lab_orig = _rgb_to_lab(rad_clamped, is_linear=True)
    delta_e = float(np.mean(_delta_e_00(lab_relit, lab_orig)))

    return DelightResult(
        albedo=albedo_map,
        shading=shading_out,
        specular=specular_map,
        ambient_sh=sh_rgb_coeffs,
        delta_e_residual=delta_e,
    )
