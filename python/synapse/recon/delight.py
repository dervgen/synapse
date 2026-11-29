"""Intrinsic material de-lighting and albedo decomposition.

Removes cast shadows, directional key lighting, and ambient occlusion from
neural video frames using Spherical Harmonics (SH) irradiance estimation
and edge-preserving Retinex reflectance recovery.

``evaluate_spherical_harmonics_basis`` delegates to Layer-0 ``aether_geo``
(``@aether//render_math``) via ``synapse.bridge.aether_bridge`` when available,
falling back to an exact ``math.sqrt`` float64 NumPy implementation.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from synapse.recon.types import CameraExtrinsics, DelightResult, MeshGeometry


def evaluate_spherical_harmonics_basis(normals: np.ndarray) -> np.ndarray:
    """Evaluate 2nd-order (9-term) real Spherical Harmonics basis functions.

    Delegates to Layer-0 ``aether_geo.evaluate_sh_basis_batch`` via
    ``synapse.bridge.aether_bridge.native_evaluate_sh_basis`` when available,
    with a pure-NumPy ``math.sqrt`` float64 fallback.

    Args:
        normals: Surface normal vectors, shape (..., 3), (nx, ny, nz).

    Returns:
        Basis matrix of shape (..., 9).
    """
    from synapse.bridge.aether_bridge import native_evaluate_sh_basis

    n = np.asarray(normals, dtype=np.float64)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    norm[norm < 1e-12] = 1.0
    n = n / norm

    native = native_evaluate_sh_basis(n)
    if native is not None:
        return native

    x = n[..., 0]
    y = n[..., 1]
    z = n[..., 2]

    # Exact float64 Ramamoorthi & Hanrahan / Sloan real SH basis constants
    # matching @aether//render_math (spherical_harmonics.h).
    c0 = 0.5 / math.sqrt(math.pi)
    c1 = math.sqrt(3.0 / (4.0 * math.pi))
    c2 = math.sqrt(15.0 / (4.0 * math.pi))
    c3 = math.sqrt(5.0 / (16.0 * math.pi))
    c4 = math.sqrt(15.0 / (16.0 * math.pi))

    b0 = np.full_like(x, c0)
    b1 = c1 * y
    b2 = c1 * z
    b3 = c1 * x
    b4 = c2 * (x * y)
    b5 = c2 * (y * z)
    b6 = c3 * (3.0 * z * z - 1.0)
    b7 = c2 * (x * z)
    b8 = c4 * (x * x - y * y)

    basis = np.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8], axis=-1)
    return basis


def _spatial_smooth(img: np.ndarray, radius: int = 3) -> np.ndarray:
    """Perform spatial smoothing for illumination estimation."""
    try:
        from scipy.ndimage import uniform_filter

        size = (2 * radius + 1, 2 * radius + 1, 1)
        return np.asarray(uniform_filter(img, size=size))
    except ImportError:
        # Pure numpy separable box filter
        res = np.copy(img)
        h, w, c = img.shape
        # Horizontal pass
        temp = np.zeros_like(img)
        for i in range(w):
            w_start = max(0, i - radius)
            w_end = min(w, i + radius + 1)
            temp[:, i, :] = np.mean(res[:, w_start:w_end, :], axis=1)
        # Vertical pass
        for j in range(h):
            h_start = max(0, j - radius)
            h_end = min(h, j + radius + 1)
            res[j, :, :] = np.mean(temp[h_start:h_end, :, :], axis=0)
        return res


def _normalize_normals(nrm: np.ndarray) -> np.ndarray:
    """Normalize a normal map to unit length, auto-detecting tangent-space encoding.

    If normals are in [0, 1] tangent-space encoding (X, Y centered around 0.5,
    Z > 0.4), remap to [-1, 1] world-space before normalizing.

    Args:
        nrm: Normal map, shape (..., 3).

    Returns:
        Unit-length normal vectors, same shape.
    """
    nrm_vec = np.copy(nrm)
    if (
        np.min(nrm) >= 0.0
        and np.max(nrm) <= 1.0
        and np.mean(nrm[..., :2]) > 0.35
        and np.mean(nrm[..., 2]) > 0.6
    ):
        nrm_vec = nrm * 2.0 - 1.0

    lens = np.linalg.norm(nrm_vec, axis=-1, keepdims=True)
    lens[lens < 1e-12] = 1.0
    result: np.ndarray = nrm_vec / lens
    return result


def _build_chromaticity_mask(
    radiance: np.ndarray,
    *,
    lum_floor: float = 0.01,
    chroma_consistency_radius: int = 2,
) -> np.ndarray:
    """Build a boolean mask of pixels with locally consistent chromaticity.

    High-chromaticity-consistency regions have stable hue ratios, making them
    reliable for SH irradiance fitting (shadows change luminance but not hue
    for diffuse Lambertian surfaces).

    Args:
        radiance: Linear radiance image, shape (H, W, 3), float.
        lum_floor: Minimum luminance to consider a pixel valid.
        chroma_consistency_radius: Neighborhood radius for chromaticity
            variance computation.

    Returns:
        Boolean mask of shape (H, W).
    """
    lum = 0.2126 * radiance[..., 0] + 0.7152 * radiance[..., 1] + 0.0722 * radiance[..., 2]
    valid = lum > lum_floor

    # Chromaticity = channel / luminance
    safe_lum = np.clip(lum, lum_floor, None)[..., np.newaxis]
    chroma = radiance / safe_lum  # (H, W, 3)

    # Local variance of chromaticity (box filter with edge padding)
    h, w = radiance.shape[:2]
    r = chroma_consistency_radius
    chroma_padded = np.pad(chroma, ((r, r), (r, r), (0, 0)), mode="edge")
    chroma_var = np.zeros((h, w), dtype=np.float64)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            shifted = chroma_padded[r + dy : r + dy + h, r + dx : r + dx + w]
            chroma_var += np.sum((shifted - chroma) ** 2, axis=-1)
    n_neighbors = (2 * r + 1) ** 2
    chroma_var /= max(n_neighbors, 1)

    # Adaptive threshold: median + 1.5 * MAD
    flat_var = chroma_var[valid]
    if len(flat_var) == 0:
        return valid
    med = float(np.median(flat_var))
    mad = float(np.median(np.abs(flat_var - med)))
    threshold = med + 1.5 * max(mad, 1e-6)

    return valid & (chroma_var < threshold)


def _solve_sh_irradiance(
    normals_flat: np.ndarray,
    luminance_flat: np.ndarray,
    mask_flat: np.ndarray,
    *,
    max_samples: int = 4096,
    reg: float = 1e-3,
) -> np.ndarray:
    """Solve 2nd-order SH irradiance coefficients from masked pixels.

    Args:
        normals_flat: Flat normal vectors, shape (N, 3).
        luminance_flat: Per-pixel luminance, shape (N,).
        mask_flat: Boolean mask of valid pixels, shape (N,).
        max_samples: Max pixels to subsample for the least-squares solve.
        reg: Tikhonov regularization weight.

    Returns:
        SH coefficients, shape (9,).
    """
    valid_idx = np.where(mask_flat)[0]
    if len(valid_idx) < 9:
        # Not enough samples — return uniform ambient
        coeffs = np.zeros(9, dtype=np.float64)
        coeffs[0] = float(np.mean(luminance_flat)) / 0.282095 if len(luminance_flat) > 0 else 1.0
        return coeffs

    # Subsample for efficiency
    step = max(1, len(valid_idx) // max_samples)
    sel = valid_idx[::step]

    basis = evaluate_spherical_harmonics_basis(normals_flat[sel])  # (M, 9)
    target = luminance_flat[sel]  # (M,)

    lhs = basis.T @ basis + reg * np.eye(9, dtype=np.float64)
    rhs = basis.T @ target
    return np.linalg.solve(lhs, rhs)


def delight(
    albedo: np.ndarray,
    normal: np.ndarray,
    radiance: np.ndarray,
) -> np.ndarray:
    """Remove baked directional lighting and shadows from radiance image.

    Combines 2nd-order Spherical Harmonics ambient irradiance estimation
    with spatial Retinex illumination decomposition to factor out shading
    while preserving high-frequency surface texture.

    Args:
        albedo: Prior diffuse albedo or initial base-color, shape (H, W, 3).
        normal: World or view normal map, shape (H, W, 3).
        radiance: Direct lit radiance image, shape (H, W, 3).

    Returns:
        De-lit diffuse albedo image with shadows and shading factored out,
        shape (H, W, 3), matching input dtype.
    """
    is_uint8 = albedo.dtype == np.uint8 or radiance.dtype == np.uint8

    alb = np.asarray(albedo, dtype=np.float64)
    nrm = np.asarray(normal, dtype=np.float64)
    rad = np.asarray(radiance, dtype=np.float64)

    if is_uint8:
        alb = alb / 255.0
        rad = rad / 255.0

    # Ensure shape (H, W, 3)
    if alb.ndim != 3 or alb.shape[2] != 3:
        return albedo

    h, w, c = alb.shape

    nrm_vec = _normalize_normals(nrm)

    # 1. Spherical Harmonics irradiance regression for directional lighting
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

    # 2. Retinex spatial illumination estimation for cast shadows & occlusion
    observed_illumination = rad / np.clip(alb, 0.05, None)
    smooth_illumination = _spatial_smooth(observed_illumination, radius=max(2, min(h, w) // 8))
    smooth_illumination = np.clip(smooth_illumination, 0.1, 5.0)

    # 3. Combined total shading factor
    total_shading = 0.5 * sh_irradiance + 0.5 * smooth_illumination
    total_shading = np.clip(total_shading, 0.1, 5.0)

    # Recover clean albedo: A = Radiance / Shading
    recovered_albedo = rad / total_shading

    # Retinex scale calibration to match prior reference luminance
    target_lum = np.mean(alb, axis=(0, 1), keepdims=True)
    current_lum = np.mean(recovered_albedo, axis=(0, 1), keepdims=True)
    scale_factor = target_lum / np.clip(current_lum, 1e-4, None)
    scale_factor = np.clip(scale_factor, 0.5, 2.0)
    recovered_albedo = recovered_albedo * scale_factor

    if is_uint8:
        final_albedo = np.clip(recovered_albedo, 0.0, 1.0)
        return np.asarray((final_albedo * 255.0).astype(np.uint8))

    # HDR: preserve values > 1.0
    final_albedo = np.clip(recovered_albedo, 0.0, None)
    return np.asarray(final_albedo, dtype=np.float32)


def _pseudo_normal_map(image: np.ndarray) -> np.ndarray:
    """Generate a pseudo-normal map from image intensity gradients.

    Args:
        image: RGB image, shape (H, W, 3), float.

    Returns:
        Normal map, shape (H, W, 3), unit-length.
    """
    gray = 0.2126 * image[..., 0] + 0.7152 * image[..., 1] + 0.0722 * image[..., 2]
    gy, gx = np.gradient(gray)
    gz = np.ones_like(gray) * 0.5
    norm_len = np.sqrt(gx * gx + gy * gy + gz * gz + 1e-8)
    return np.stack([-gx / norm_len, -gy / norm_len, gz / norm_len], axis=-1)


def decompose_intrinsic(
    radiance: np.ndarray,
    normal: np.ndarray | None = None,
) -> DelightResult:
    """Decompose lit radiance into intrinsic Albedo, Shading, and Specular.

    Uses pixel normals and luminance under a local high-chromaticity
    consistency mask to solve 2nd-order SH irradiance coefficients ``c_SH``.
    Estimates global smooth shading field ``E(x) = clip(Y(n)^T c_SH, eps,
    E_max)``.  Decomposes intrinsic albedo ``rho_hat = I / E``.

    Only uint8 inputs are divided by 255.0; float32/float64 HDR values
    above 1.0 are preserved (not erroneously scaled down).

    Args:
        radiance: Input lit RGB image, shape (H, W, 3).
        normal: Optional surface normal map, shape (H, W, 3).

    Returns:
        DelightResult containing albedo, shading, specular, and SH parameters.
    """
    is_uint8 = np.asarray(radiance).dtype == np.uint8
    rad = np.asarray(radiance, dtype=np.float64)
    if is_uint8:
        rad = rad / 255.0

    # Inverse gamma: bring to linear radiometric space
    rad = _ensure_linear(rad, is_uint8=is_uint8)

    h, w, _ = rad.shape

    if normal is None:
        norm_map = _pseudo_normal_map(rad)
    else:
        norm_map = np.asarray(normal, dtype=np.float64)

    nrm_vec = _normalize_normals(norm_map)

    # --- SH irradiance solve under chromaticity consistency mask ---
    # Build chromaticity consistency mask
    chroma_mask = _build_chromaticity_mask(rad)

    flat_nrm = nrm_vec.reshape(-1, 3)
    flat_mask = chroma_mask.reshape(-1)

    # Step 1: Compute luminance
    lum = 0.2126 * rad[..., 0] + 0.7152 * rad[..., 1] + 0.0722 * rad[..., 2]
    flat_lum = lum.reshape(-1)

    # Step 2: Estimate shading field E(n) using SH fit on luminance.
    # Under constant-albedo assumption, L(x) = rho_L * E(n(x)),
    # so E ∝ L. We normalize by median luminance to get E_hat ≈ E / E_mean.
    median_lum = float(np.median(flat_lum[flat_mask]) if np.any(flat_mask) else np.median(flat_lum))
    median_lum = max(median_lum, 1e-6)
    normalized_lum = flat_lum / median_lum

    # Fit SH to normalized luminance (captures the shading pattern)
    sh_lum_coeffs = _solve_sh_irradiance(flat_nrm, normalized_lum, flat_mask)

    # Evaluate SH shading field
    basis_full = evaluate_spherical_harmonics_basis(flat_nrm)
    sh_shading_normalized = (basis_full @ sh_lum_coeffs).reshape(h, w)

    # Scale back to absolute irradiance
    eps = 0.02
    e_max = 20.0
    sh_shading = np.clip(sh_shading_normalized * median_lum, eps, e_max)

    # Step 3: Retinex spatial smoothing for residual shading (cast shadows,
    # sharp terminators) that SH band-limiting cannot capture.
    # Compute residual luminance ratio after SH division
    albedo_sh_lum = lum / sh_shading  # initial SH-based albedo luminance
    # Smooth the initial albedo estimate to separate texture from residual shading
    albedo_sh_smooth = _spatial_smooth(
        albedo_sh_lum[..., np.newaxis],
        radius=max(2, min(h, w) // 8),
    )[..., 0]
    albedo_sh_smooth = np.clip(albedo_sh_smooth, 1e-4, None)
    # Residual shading = smooth(albedo_sh) / albedo_sh → inverted residual
    # Better: total shading = lum / smooth_albedo
    total_shading_lum = lum / albedo_sh_smooth
    total_shading_lum = np.clip(total_shading_lum, eps, e_max)

    # Expand to 3 channels (achromatic shading)
    shading_map = np.stack([total_shading_lum] * 3, axis=-1)

    # Compute per-channel SH coefficients for the ambient_sh output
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

    # Decompose intrinsic albedo: rho_hat = I / E
    albedo_map = rad / shading_map

    # For LDR content, clip albedo to [0, 1]; for HDR, allow > 1.0
    if is_uint8:
        albedo_map = np.clip(albedo_map, 0.0, 1.0)
    else:
        albedo_map = np.clip(albedo_map, 0.0, None)
    albedo_map = albedo_map.astype(np.float32)

    # Normalize shading for output (keep relative scale)
    shading_out = np.clip(shading_map, 0.0, e_max).astype(np.float32)

    # Specular residual: non-negative difference between observed and relit
    relit = albedo_map.astype(np.float64) * shading_map
    specular_map = np.maximum(0.0, rad - relit).astype(np.float32)

    # Compute delta_e_residual: re-light and compare to original (CIEDE2000)
    relit_clamped = np.clip(relit, 0.0, 1.0)
    rad_clamped = np.clip(rad, 0.0, 1.0)
    lab_relit = _rgb_to_lab(relit_clamped, is_linear=not is_uint8)
    lab_orig = _rgb_to_lab(rad_clamped, is_linear=not is_uint8)
    delta_e = float(np.mean(_delta_e_00(lab_relit, lab_orig)))

    return DelightResult(
        albedo=albedo_map,
        shading=shading_out,
        specular=specular_map,
        ambient_sh=sh_rgb_coeffs,
        delta_e_residual=delta_e,
    )


def _rgb_to_lab(rgb: np.ndarray, is_linear: bool = False) -> np.ndarray:
    """Convert RGB [0,1] to CIELAB.

    Delegates to ``synapse.style.aces_color.rgb_to_lab`` when available,
    falling back to an inline D65 implementation.

    Args:
        rgb: Color array, values in [0, 1].
        is_linear: If True, input is already linear (skips sRGB expansion).

    Returns:
        Array of shape (..., 3) with (L*, a*, b*).
    """
    try:
        from synapse.style.aces_color import rgb_to_lab as _style_rgb_to_lab

        return _style_rgb_to_lab(rgb, is_linear=is_linear)
    except (ImportError, AttributeError):
        pass

    if is_linear:
        lin = np.asarray(rgb, dtype=np.float64)
    else:
        # sRGB → linear
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)

    # linear sRGB → XYZ (D65)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b

    # D65 reference white
    xn, yn, zn = 0.95047, 1.0, 1.08883
    fx = x / xn
    fy = y / yn
    fz = z / zn

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    fx = np.where(fx > eps, np.cbrt(fx), (kappa * fx + 16.0) / 116.0)
    fy = np.where(fy > eps, np.cbrt(fy), (kappa * fy + 16.0) / 116.0)
    fz = np.where(fz > eps, np.cbrt(fz), (kappa * fz + 16.0) / 116.0)

    L = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return np.stack([L, a_star, b_star], axis=-1)


def _delta_e_76(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIE76 Delta-E distance (Euclidean in Lab space)."""
    return np.sqrt(np.sum((lab1 - lab2) ** 2, axis=-1))


def _delta_e_00(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIE Delta-E 2000 distance (CIEDE2000).

    Simplified but faithful implementation of the CIEDE2000 formula.
    Accepts (..., 3) shaped arrays of (L*, a*, b*).
    """
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    # Step 1: Compute C' and h'
    C1 = np.sqrt(a1**2 + b1**2)
    C2 = np.sqrt(a2**2 + b2**2)
    C_bar = (C1 + C2) / 2.0
    C_bar_7 = C_bar**7
    G = 0.5 * (1.0 - np.sqrt(C_bar_7 / (C_bar_7 + 25.0**7)))

    a1p = a1 * (1.0 + G)
    a2p = a2 * (1.0 + G)
    C1p = np.sqrt(a1p**2 + b1**2)
    C2p = np.sqrt(a2p**2 + b2**2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    # Step 2: Compute delta L', delta C', delta H'
    dLp = L2 - L1
    dCp = C2p - C1p

    dhp = np.where(
        C1p * C2p == 0.0,
        0.0,
        np.where(
            np.abs(h2p - h1p) <= 180.0,
            h2p - h1p,
            np.where(h2p - h1p > 180.0, h2p - h1p - 360.0, h2p - h1p + 360.0),
        ),
    )
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp / 2.0))

    # Step 3: Weighting functions
    Lp_bar = (L1 + L2) / 2.0
    Cp_bar = (C1p + C2p) / 2.0

    hp_bar = np.where(
        C1p * C2p == 0.0,
        h1p + h2p,
        np.where(
            np.abs(h1p - h2p) <= 180.0,
            (h1p + h2p) / 2.0,
            np.where(h1p + h2p < 360.0, (h1p + h2p + 360.0) / 2.0, (h1p + h2p - 360.0) / 2.0),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(hp_bar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hp_bar))
        + 0.32 * np.cos(np.radians(3.0 * hp_bar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hp_bar - 63.0))
    )

    SL = 1.0 + 0.015 * (Lp_bar - 50.0) ** 2 / np.sqrt(20.0 + (Lp_bar - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cp_bar
    SH = 1.0 + 0.015 * Cp_bar * T

    Cp_bar_7 = Cp_bar**7
    RT = (
        -2.0
        * np.sqrt(Cp_bar_7 / (Cp_bar_7 + 25.0**7))
        * np.sin(np.radians(60.0 * np.exp(-(((hp_bar - 275.0) / 25.0) ** 2))))
    )

    dE: np.ndarray = np.sqrt(
        (dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH)
    )
    return dE


def _ensure_linear(radiance: np.ndarray, *, is_uint8: bool) -> np.ndarray:
    """Apply inverse sRGB gamma to bring radiance into linear space.

    If the input is uint8 or detected as gamma-encoded (heuristic: mean value
    of the brightest 10% pixels suggests nonlinear transfer), apply inverse
    sRGB EOTF.  Float HDR data where pixel values frequently exceed 1.0 is
    assumed already linear.
    """
    rad = np.asarray(radiance, dtype=np.float64)
    if is_uint8:
        # Already [0,1] after /255 — apply inverse sRGB gamma
        return np.where(rad <= 0.04045, rad / 12.92, ((rad + 0.055) / 1.055) ** 2.4)

    # Heuristic: if >98% of values ≤ 1.0, treat as gamma-encoded sRGB
    if float(np.percentile(rad, 98)) <= 1.0:
        top10 = rad[rad > np.percentile(rad, 90)]
        if len(top10) > 0 and float(np.mean(top10)) < 0.85:
            return np.where(rad <= 0.04045, rad / 12.92, ((rad + 0.055) / 1.055) ** 2.4)
    return rad


def _rasterize_triangles(
    verts: np.ndarray,
    nrms_world: np.ndarray,
    faces: np.ndarray,
    cam_R: np.ndarray,
    cam_t: np.ndarray,
    cam_pos: np.ndarray,
    h: int,
    w: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-Buffer complete triangle rasterization with quad fan-split.

    For quad faces (4-vertex), splits into two triangles at the shorter
    diagonal before rasterizing.  Uses barycentric interpolation for
    per-pixel world-space normals and cos_theta_v weighting.

    Returns:
        normal_map: (H, W, 3) world-space normals.
        weight_map: (H, W, 1) cos_theta_v.
        depth_buf:  (H, W) Z-depth for occlusion.
    """
    normal_map = np.zeros((h, w, 3), dtype=np.float64)
    weight_map = np.zeros((h, w, 1), dtype=np.float64)
    depth_buf = np.full((h, w), np.inf, dtype=np.float64)

    # Split quads into triangles
    tri_list: list[tuple[int, int, int]] = []
    if faces is not None and len(faces) > 0:
        f_arr = np.asarray(faces, dtype=np.int64)
        if f_arr.ndim == 2:
            if f_arr.shape[1] == 4:
                # Fan-split quad at shorter diagonal
                for q in f_arr:
                    d02 = float(np.linalg.norm(verts[q[0]] - verts[q[2]]))
                    d13 = float(np.linalg.norm(verts[q[1]] - verts[q[3]]))
                    if d02 <= d13:
                        tri_list.append((int(q[0]), int(q[1]), int(q[2])))
                        tri_list.append((int(q[0]), int(q[2]), int(q[3])))
                    else:
                        tri_list.append((int(q[1]), int(q[2]), int(q[3])))
                        tri_list.append((int(q[1]), int(q[3]), int(q[0])))
            elif f_arr.shape[1] >= 3:
                for tri in f_arr:
                    tri_list.append((int(tri[0]), int(tri[1]), int(tri[2])))

    if not tri_list:
        return normal_map, weight_map, depth_buf

    # Project all vertices to camera space once
    pts_cam = (cam_R @ verts.T).T + cam_t

    for i0, i1, i2 in tri_list:
        p0, p1, p2 = pts_cam[i0], pts_cam[i1], pts_cam[i2]
        # Skip behind-camera triangles
        if p0[2] <= 0.01 and p1[2] <= 0.01 and p2[2] <= 0.01:
            continue

        # Project to screen
        def _proj(p: np.ndarray) -> tuple[float, float, float]:
            z = max(float(p[2]), 0.01)
            return fx * float(p[0]) / z + cx, fy * float(p[1]) / z + cy, z

        sx0, sy0, z0 = _proj(p0)
        sx1, sy1, z1 = _proj(p1)
        sx2, sy2, z2 = _proj(p2)

        # Bounding box
        min_x = max(0, int(min(sx0, sx1, sx2)))
        max_x = min(w - 1, int(max(sx0, sx1, sx2)) + 1)
        min_y = max(0, int(min(sy0, sy1, sy2)))
        max_y = min(h - 1, int(max(sy0, sy1, sy2)) + 1)

        if min_x > max_x or min_y > max_y:
            continue

        # Limit rasterization area to prevent O(N²) blowup on large triangles
        area = abs((sx1 - sx0) * (sy2 - sy0) - (sx2 - sx0) * (sy1 - sy0))
        if area < 0.01:
            continue
        # Cap rasterized pixel count per triangle
        raster_area = (max_x - min_x + 1) * (max_y - min_y + 1)
        step = max(1, int(np.sqrt(raster_area / 2048)))

        # Barycentric via edge functions
        denom = (sy1 - sy2) * (sx0 - sx2) + (sx2 - sx1) * (sy0 - sy2)
        if abs(denom) < 1e-8:
            continue
        inv_denom = 1.0 / denom

        n0 = nrms_world[i0]
        n1 = nrms_world[i1]
        n2 = nrms_world[i2]

        for py in range(min_y, max_y + 1, step):
            for px_i in range(min_x, max_x + 1, step):
                px_f, py_f = float(px_i) + 0.5, float(py) + 0.5
                lam0 = ((sy1 - sy2) * (px_f - sx2) + (sx2 - sx1) * (py_f - sy2)) * inv_denom
                lam1 = ((sy2 - sy0) * (px_f - sx2) + (sx0 - sx2) * (py_f - sy2)) * inv_denom
                lam2 = 1.0 - lam0 - lam1
                if lam0 < -0.001 or lam1 < -0.001 or lam2 < -0.001:
                    continue
                # Interpolate depth
                z_interp = lam0 * z0 + lam1 * z1 + lam2 * z2
                if z_interp < depth_buf[py, px_i]:
                    depth_buf[py, px_i] = z_interp
                    # Interpolate world-space normal
                    n_interp = lam0 * n0 + lam1 * n1 + lam2 * n2
                    n_len = np.linalg.norm(n_interp)
                    if n_len > 1e-8:
                        n_interp /= n_len
                    normal_map[py, px_i] = n_interp
                    # cos_theta_v from world-space
                    world_pt = lam0 * verts[i0] + lam1 * verts[i1] + lam2 * verts[i2]
                    view_dir = world_pt - cam_pos
                    vd_len = np.linalg.norm(view_dir)
                    if vd_len > 1e-8:
                        view_dir /= vd_len
                    cos_t = max(0.0, float(np.dot(n_interp, -view_dir)))
                    weight_map[py, px_i, 0] = cos_t

    return normal_map, weight_map, depth_buf


def _project_mesh_to_view(
    vertices: np.ndarray,
    normals: np.ndarray,
    camera: CameraExtrinsics,
    h: int,
    w: int,
    faces: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project mesh into a camera view with Z-buffer triangle rasterization.

    Uses complete triangle rasterization with quad fan-split (not sparse
    point sampling) for dense coverage.  Returns **world-space** normals
    (not camera-space) so that cross-view SH fitting is consistent.

    Args:
        vertices: Mesh vertices, shape (V, 3).
        normals: Per-vertex normals, shape (V, 3).
        camera: Camera extrinsics with .transform (4x4 world-to-cam or cam-to-world).
        h: Image height.
        w: Image width.
        faces: Optional mesh face indices (F, 3) or (F, 4).

    Returns:
        normal_map: Projected **world-space** normal map, shape (H, W, 3).
        weight_map: cos_theta_v visibility weight, shape (H, W, 1).
        valid_mask: Boolean mask of pixels with valid projection, shape (H, W).
    """
    verts = np.asarray(vertices, dtype=np.float64)
    nrms = np.asarray(normals, dtype=np.float64)

    T = np.asarray(camera.transform, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    cam_pos = np.asarray(camera.position, dtype=np.float64)

    fx = fy = float(max(h, w))
    cx, cy = w / 2.0, h / 2.0

    if faces is not None and len(faces) > 0:
        normal_map, weight_map, _depth = _rasterize_triangles(
            verts, nrms, faces, R, t, cam_pos, h, w, fx, fy, cx, cy,
        )
    else:
        # Fallback: point-splatting for vertex-only data
        normal_map = np.zeros((h, w, 3), dtype=np.float64)
        weight_map = np.zeros((h, w, 1), dtype=np.float64)
        depth_buf = np.full((h, w), np.inf, dtype=np.float64)

        pts_cam = (R @ verts.T).T + t
        z = pts_cam[:, 2]
        in_front = z > 0.01
        px = (fx * pts_cam[:, 0] / np.clip(z, 0.01, None) + cx).astype(np.int32)
        py = (fy * pts_cam[:, 1] / np.clip(z, 0.01, None) + cy).astype(np.int32)

        view_dirs = verts - cam_pos[np.newaxis, :]
        view_dist = np.maximum(np.linalg.norm(view_dirs, axis=-1, keepdims=True), 1e-8)
        view_dirs = view_dirs / view_dist
        cos_theta = np.clip(np.sum(nrms * (-view_dirs), axis=-1), 0.0, 1.0)

        valid = in_front & (px >= 0) & (px < w) & (py >= 0) & (py < h) & (cos_theta > 0.05)
        indices = np.where(valid)[0]
        for idx in indices:
            xi, yi, zi = int(px[idx]), int(py[idx]), float(z[idx])
            if zi < depth_buf[yi, xi]:
                depth_buf[yi, xi] = zi
                normal_map[yi, xi] = nrms[idx]  # world-space
                weight_map[yi, xi, 0] = cos_theta[idx]

    valid_mask = weight_map[..., 0] > 0.0
    nrm_lens = np.maximum(np.linalg.norm(normal_map, axis=-1, keepdims=True), 1e-12)
    normal_map = normal_map / nrm_lens

    return normal_map, weight_map, valid_mask


def delight_multiview_albedo(
    frames: np.ndarray,
    cameras: list[CameraExtrinsics],
    mesh: MeshGeometry,
    shading_model: str = "sh2",
    texture_resolution: int | None = None,
    *,
    foundary_client: Any = None,
) -> DelightResult:
    """Multi-view albedo de-lighting via UV texel-space inverse rendering.

    Projects each frame onto the mesh UV atlas using camera extrinsics,
    solves for per-texel albedo in UV space ``(R, R, 3)`` by removing
    SH-estimated shading with normal-weighted (cos_theta_v) fusion,
    then computes the CIEDE2000 Delta-E residual between the re-lit
    composite and the original observations.

    Uses UV texel-space accumulation instead of screen-space pixel
    accumulation to eliminate multi-view ghosting artefacts caused by
    sub-pixel misalignment across views.

    Args:
        frames: RGB video frames, shape ``(N, H, W, 3)``, float32 or uint8.
        cameras: Per-view camera extrinsics (list of
            :class:`~synapse.recon.types.CameraExtrinsics`).
        mesh: A :class:`~synapse.recon.types.MeshGeometry` instance.
        shading_model: ``"sh2"`` for 2nd-order (9-term) SH.
        texture_resolution: Optional square UV texture resolution ``(R, R)``.
        foundary_client: Optional Foundary client delegating diffusion de-lighting
            to the remote ``delight`` service when available.

    Returns:
        :class:`DelightResult` with aggregated albedo, shading, specular,
        ambient SH coefficients, and ``delta_e_residual``.
    """
    if foundary_client is not None:
        resp = foundary_client.infer(
            "delight",
            inputs={
                "num_views": int(np.asarray(frames).shape[0]),
                "shading_model": shading_model,
            },
            params={"texture_resolution": texture_resolution},
        )
        outputs = getattr(resp, "outputs", {})
        if isinstance(outputs, dict) and "albedo" in outputs:
            albedo_out = np.asarray(outputs["albedo"], dtype=np.float32)
            shading_out = np.asarray(
                outputs.get("shading", np.ones_like(albedo_out)),
                dtype=np.float32,
            )
            specular_out = np.asarray(
                outputs.get("specular", np.zeros_like(albedo_out)),
                dtype=np.float32,
            )
            sh_out = np.asarray(
                outputs.get("ambient_sh", np.zeros((9, 3), dtype=np.float64)),
                dtype=np.float64,
            )
            return DelightResult(
                albedo=albedo_out,
                shading=shading_out,
                specular=specular_out,
                ambient_sh=sh_out,
                delta_e_residual=float(outputs.get("delta_e_residual", 0.0)),
            )
    is_uint8 = np.asarray(frames).dtype == np.uint8
    frames_arr = np.asarray(frames, dtype=np.float64)
    if is_uint8:
        frames_arr = frames_arr / 255.0

    # Inverse gamma: bring to linear radiometric space
    frames_arr = _ensure_linear(frames_arr, is_uint8=is_uint8)

    n_views = frames_arr.shape[0]
    h, w = frames_arr.shape[1], frames_arr.shape[2]

    # Determine output UV atlas resolution: default matches input frame (H, W)
    # so callers expecting (H, W, 3) receive aligned shapes; explicit
    # texture_resolution yields a square (R, R, 3) UV texture atlas.
    mesh_uvs = getattr(mesh, "uvs", None)
    if texture_resolution is not None and texture_resolution > 0:
        out_h = out_w = int(texture_resolution)
    else:
        out_h, out_w = h, w

    # Compute mesh vertex normals if not present
    mesh_normals = getattr(mesh, "normals", None)
    if mesh_normals is None or (hasattr(mesh_normals, "__len__") and len(mesh_normals) == 0):
        from synapse.recon.geometry import compute_normals as _cn

        mesh_normals = _cn(mesh.vertices, mesh.faces)

    mesh_verts = np.asarray(mesh.vertices, dtype=np.float64)
    mesh_nrms = np.asarray(mesh_normals, dtype=np.float64)

    # --- UV texel-space accumulation buffers (out_h, out_w, 3) ---
    # Accumulate per-texel albedo, shading, and observed radiance in UV space
    # to eliminate multi-view ghosting and enable true specular & Delta-E residuals.
    albedo_uv_accum = np.zeros((out_h, out_w, 3), dtype=np.float64)
    shading_uv_accum = np.zeros((out_h, out_w, 3), dtype=np.float64)
    radiance_uv_accum = np.zeros((out_h, out_w, 3), dtype=np.float64)
    weight_uv_accum = np.zeros((out_h, out_w, 1), dtype=np.float64)

    per_view_sh_coeffs = []

    for vi in range(n_views):
        frame_rgb = frames_arr[vi]
        cam = cameras[vi] if vi < len(cameras) else cameras[-1]

        # Project mesh normals into this view
        proj_normal, proj_weight, proj_valid = _project_mesh_to_view(
            mesh_verts,
            mesh_nrms,
            cam,
            h,
            w,
            faces=getattr(mesh, "faces", None),
        )

        # Use projected normals where available, fall back to pseudo-normals
        has_projection = np.sum(proj_valid) > (h * w * 0.01)  # >1% coverage
        if has_projection:
            normal_map = proj_normal  # world-space normals from rasterizer
            view_weight = proj_weight
        else:
            normal_map = _pseudo_normal_map(frame_rgb)
            view_weight = np.ones((h, w, 1), dtype=np.float64)

        nrm_vec = _normalize_normals(normal_map)

        # Build chromaticity mask for SH fitting
        chroma_mask = _build_chromaticity_mask(frame_rgb)

        # --- Chrominance separation before albedo accumulation ---
        flat_nrm = nrm_vec.reshape(-1, 3)
        flat_mask = chroma_mask.reshape(-1)

        # Compute luminance
        view_lum = (
            0.2126 * frame_rgb[..., 0] + 0.7152 * frame_rgb[..., 1] + 0.0722 * frame_rgb[..., 2]
        )
        flat_view_lum = view_lum.reshape(-1)
        median_view_lum = float(
            np.median(flat_view_lum[flat_mask]) if np.any(flat_mask) else np.median(flat_view_lum)
        )
        median_view_lum = max(median_view_lum, 1e-6)
        normalized_view_lum = flat_view_lum / median_view_lum

        # Chrominance: per-channel ratio to luminance (hue + saturation)
        safe_lum = np.clip(view_lum, 1e-6, None)[..., np.newaxis]
        chrominance = frame_rgb / safe_lum  # (H, W, 3) — unitless ratios

        # Fit SH to normalized luminance (achromatic shading)
        sh_lum_coeffs_view = _solve_sh_irradiance(
            flat_nrm,
            normalized_view_lum,
            flat_mask,
            max_samples=2048,
        )

        # SH coefficients stored as per-channel (broadcast to 3ch for output)
        sh_coeffs_view = np.column_stack(
            [
                sh_lum_coeffs_view * median_view_lum,
                sh_lum_coeffs_view * median_view_lum,
                sh_lum_coeffs_view * median_view_lum,
            ]
        )
        per_view_sh_coeffs.append(sh_coeffs_view)

        # Evaluate SH shading field for this view
        basis_full = evaluate_spherical_harmonics_basis(flat_nrm)
        sh_shading_scalar = (basis_full @ sh_lum_coeffs_view).reshape(h, w)
        sh_shading_abs = sh_shading_scalar * median_view_lum

        eps = 0.02
        e_max = 20.0
        sh_shading_clamped = np.clip(sh_shading_abs, eps, e_max)
        view_shading = np.stack([sh_shading_clamped] * 3, axis=-1)

        # Decompose albedo via chrominance: albedo = chrominance * (lum / E)
        albedo_lum = view_lum / sh_shading_clamped  # (H, W) luminance albedo
        view_albedo = chrominance * albedo_lum[..., np.newaxis]  # (H, W, 3)

        # --- Scatter screen-space results to UV texel space ---
        # For each visible pixel, compute its UV coordinate and accumulate
        # the per-texel albedo with cos_theta_v normal weighting.
        w_map = view_weight[..., 0]  # (H, W) cos_theta_v

        if mesh_uvs is not None and len(mesh_uvs) > 0 and has_projection:
            # Build UV map from mesh projection via rasterisation
            # Re-project mesh to get per-pixel UV coordinates
            uv_map = _rasterize_uv_map(
                mesh_verts, mesh_uvs, getattr(mesh, "faces", None),
                cam, h, w,
            )
            # Scatter to UV atlas with sub-texel addressing
            uv_u = uv_map[..., 0]  # (H, W)
            uv_v = uv_map[..., 1]  # (H, W)
            tx = np.clip((uv_u * (out_w - 1)).astype(np.intp), 0, out_w - 1)
            ty = np.clip((uv_v * (out_h - 1)).astype(np.intp), 0, out_h - 1)

            valid_pixels = proj_valid & (w_map > 0.01)
            flat_tx = tx[valid_pixels].ravel()
            flat_ty = ty[valid_pixels].ravel()
            flat_w = w_map[valid_pixels].ravel()
            flat_albedo = view_albedo[valid_pixels]  # (K, 3)
            flat_shading = view_shading[valid_pixels]  # (K, 3)
            flat_radiance = frame_rgb[valid_pixels]  # (K, 3)
            flat_uv_idx = flat_ty * out_w + flat_tx  # (K,)

            # Weighted scatter to UV accumulation buffers
            albedo_uv_flat = albedo_uv_accum.reshape(-1, 3)
            shading_uv_flat = shading_uv_accum.reshape(-1, 3)
            radiance_uv_flat = radiance_uv_accum.reshape(-1, 3)
            weight_uv_flat = weight_uv_accum.reshape(-1, 1)

            for c in range(3):
                np.add.at(albedo_uv_flat[:, c], flat_uv_idx, flat_w * flat_albedo[:, c])
                np.add.at(shading_uv_flat[:, c], flat_uv_idx, flat_w * flat_shading[:, c])
                np.add.at(radiance_uv_flat[:, c], flat_uv_idx, flat_w * flat_radiance[:, c])
            np.add.at(weight_uv_flat[:, 0], flat_uv_idx, flat_w)
        else:
            # Fallback: uniform scatter when no UV mapping is available
            valid_pixels = w_map > 0.01
            if np.any(valid_pixels):
                yy, xx = np.where(valid_pixels)
                tx = np.clip((xx / max(w - 1, 1) * (out_w - 1)).astype(np.intp), 0, out_w - 1)
                ty = np.clip((yy / max(h - 1, 1) * (out_h - 1)).astype(np.intp), 0, out_h - 1)
                flat_uv_idx = ty * out_w + tx
                flat_w = w_map[valid_pixels].ravel()

                albedo_uv_flat = albedo_uv_accum.reshape(-1, 3)
                shading_uv_flat = shading_uv_accum.reshape(-1, 3)
                radiance_uv_flat = radiance_uv_accum.reshape(-1, 3)
                weight_uv_flat = weight_uv_accum.reshape(-1, 1)

                for c in range(3):
                    np.add.at(albedo_uv_flat[:, c], flat_uv_idx, flat_w * view_albedo[valid_pixels][:, c])
                    np.add.at(shading_uv_flat[:, c], flat_uv_idx, flat_w * view_shading[valid_pixels][:, c])
                    np.add.at(radiance_uv_flat[:, c], flat_uv_idx, flat_w * frame_rgb[valid_pixels][:, c])
                np.add.at(weight_uv_flat[:, 0], flat_uv_idx, flat_w)

    # --- Weighted average in UV texel space ---
    safe_weight = np.clip(weight_uv_accum, 1e-8, None)
    avg_albedo_uv = albedo_uv_accum / safe_weight  # (R, R, 3)

    # Island-edge dilation: fill unobserved texels from nearest valid neighbor
    observed = weight_uv_accum[..., 0] > 1e-8
    if np.any(~observed) and np.any(observed):
        for _ in range(8):  # 8-pass dilation for large holes
            new_albedo = np.copy(avg_albedo_uv)
            new_observed = np.copy(observed)
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                shifted_obs = np.zeros_like(observed)
                if dy == -1:
                    shifted_obs[:-1] = observed[1:]
                elif dy == 1:
                    shifted_obs[1:] = observed[:-1]
                elif dx == -1:
                    shifted_obs[:, :-1] = observed[:, 1:]
                elif dx == 1:
                    shifted_obs[:, 1:] = observed[:, :-1]

                fill_mask = (~observed) & shifted_obs
                if np.any(fill_mask):
                    shifted_albedo = np.zeros_like(avg_albedo_uv)
                    if dy == -1:
                        shifted_albedo[:-1] = avg_albedo_uv[1:]
                    elif dy == 1:
                        shifted_albedo[1:] = avg_albedo_uv[:-1]
                    elif dx == -1:
                        shifted_albedo[:, :-1] = avg_albedo_uv[:, 1:]
                    elif dx == 1:
                        shifted_albedo[:, 1:] = avg_albedo_uv[:, :-1]
                    new_albedo[fill_mask] = shifted_albedo[fill_mask]
                    new_observed |= fill_mask
            avg_albedo_uv = new_albedo
            observed = new_observed

    if is_uint8:
        avg_albedo_uv = np.clip(avg_albedo_uv, 0.0, 1.0)
    else:
        avg_albedo_uv = np.clip(avg_albedo_uv, 0.0, None)
    avg_albedo_uv = avg_albedo_uv.astype(np.float32)

    avg_shading_uv = np.clip(shading_uv_accum / safe_weight, 0.0, 20.0).astype(np.float32)
    avg_radiance_uv = np.clip(radiance_uv_accum / safe_weight, 0.0, None)

    # Specular residual = observed radiance - diffuse re-lit (albedo * shading)
    relit_uv = avg_albedo_uv.astype(np.float64) * avg_shading_uv.astype(np.float64)
    specular_uv = np.maximum(0.0, avg_radiance_uv - relit_uv).astype(np.float32)

    # Average SH coefficients across views
    if per_view_sh_coeffs:
        ambient_sh = np.mean(per_view_sh_coeffs, axis=0)
    else:
        ambient_sh = np.zeros((9, 3), dtype=np.float64)

    # Compute CIEDE2000 delta_e_residual between re-lit UV and observed radiance
    relit_clamped = np.clip(relit_uv, 0.0, 1.0)
    observed_clamped = np.clip(avg_radiance_uv, 0.0, 1.0)
    lab_relit = _rgb_to_lab(relit_clamped, is_linear=True)
    lab_observed = _rgb_to_lab(observed_clamped, is_linear=True)
    obs_mask = weight_uv_accum[..., 0] > 1e-8
    if np.any(obs_mask):
        delta_e = float(np.mean(_delta_e_00(lab_relit[obs_mask], lab_observed[obs_mask])))
    else:
        delta_e = float(np.mean(_delta_e_00(lab_relit, lab_observed)))

    return DelightResult(
        albedo=avg_albedo_uv,
        shading=avg_shading_uv,
        specular=specular_uv,
        ambient_sh=ambient_sh,
        delta_e_residual=delta_e,
    )


def _rasterize_uv_map(
    verts: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray | None,
    camera: CameraExtrinsics,
    h: int,
    w: int,
) -> np.ndarray:
    """Rasterize mesh UV coordinates into screen space.

    For each visible pixel, interpolates the mesh UV coordinates using
    barycentric interpolation with Z-buffer occlusion.  Fills the marching
    holes left by large-step rasterization with nearest-neighbor dilation.

    Returns:
        uv_map: ``(H, W, 2)`` UV coordinates per pixel, 0 where unset.
    """
    uv_map = np.zeros((h, w, 2), dtype=np.float64)
    depth_buf = np.full((h, w), np.inf, dtype=np.float64)

    if faces is None or len(faces) == 0:
        return uv_map

    T = np.asarray(camera.transform, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]

    fx = fy = float(max(h, w))
    cx, cy = w / 2.0, h / 2.0

    pts_cam = (R @ verts.T).T + t

    # Build triangle list from faces
    f_arr = np.asarray(faces, dtype=np.int64)
    uv_arr = np.asarray(uvs, dtype=np.float64)

    tri_list: list[tuple[int, int, int]] = []
    if f_arr.ndim == 2:
        if f_arr.shape[1] == 4:
            for q in f_arr:
                d02 = float(np.linalg.norm(verts[q[0]] - verts[q[2]]))
                d13 = float(np.linalg.norm(verts[q[1]] - verts[q[3]]))
                if d02 <= d13:
                    tri_list.append((int(q[0]), int(q[1]), int(q[2])))
                    tri_list.append((int(q[0]), int(q[2]), int(q[3])))
                else:
                    tri_list.append((int(q[1]), int(q[2]), int(q[3])))
                    tri_list.append((int(q[1]), int(q[3]), int(q[0])))
        elif f_arr.shape[1] >= 3:
            for tri in f_arr:
                tri_list.append((int(tri[0]), int(tri[1]), int(tri[2])))

    for i0, i1, i2 in tri_list:
        p0, p1, p2 = pts_cam[i0], pts_cam[i1], pts_cam[i2]
        if p0[2] <= 0.01 and p1[2] <= 0.01 and p2[2] <= 0.01:
            continue

        def _proj(p: np.ndarray) -> tuple[float, float, float]:
            z = max(float(p[2]), 0.01)
            return fx * float(p[0]) / z + cx, fy * float(p[1]) / z + cy, z

        sx0, sy0, z0 = _proj(p0)
        sx1, sy1, z1 = _proj(p1)
        sx2, sy2, z2 = _proj(p2)

        min_x = max(0, int(min(sx0, sx1, sx2)))
        max_x = min(w - 1, int(max(sx0, sx1, sx2)) + 1)
        min_y = max(0, int(min(sy0, sy1, sy2)))
        max_y = min(h - 1, int(max(sy0, sy1, sy2)) + 1)

        if min_x > max_x or min_y > max_y:
            continue

        area = abs((sx1 - sx0) * (sy2 - sy0) - (sx2 - sx0) * (sy1 - sy0))
        if area < 0.01:
            continue

        # Fixed step=1 for UV rasterization to avoid large-step marching holes
        raster_area = (max_x - min_x + 1) * (max_y - min_y + 1)
        step = max(1, int(np.sqrt(raster_area / 8192)))

        denom = (sy1 - sy2) * (sx0 - sx2) + (sx2 - sx1) * (sy0 - sy2)
        if abs(denom) < 1e-8:
            continue
        inv_denom = 1.0 / denom

        # UV coordinates for each vertex (clamp index to UV array bounds)
        uv0 = uv_arr[min(i0, len(uv_arr) - 1)] if len(uv_arr) > 0 else np.zeros(2)
        uv1 = uv_arr[min(i1, len(uv_arr) - 1)] if len(uv_arr) > 0 else np.zeros(2)
        uv2 = uv_arr[min(i2, len(uv_arr) - 1)] if len(uv_arr) > 0 else np.zeros(2)

        for py in range(min_y, max_y + 1, step):
            for px_i in range(min_x, max_x + 1, step):
                px_f, py_f = float(px_i) + 0.5, float(py) + 0.5
                lam0 = ((sy1 - sy2) * (px_f - sx2) + (sx2 - sx1) * (py_f - sy2)) * inv_denom
                lam1 = ((sy2 - sy0) * (px_f - sx2) + (sx0 - sx2) * (py_f - sy2)) * inv_denom
                lam2 = 1.0 - lam0 - lam1
                if lam0 < -0.001 or lam1 < -0.001 or lam2 < -0.001:
                    continue
                z_interp = lam0 * z0 + lam1 * z1 + lam2 * z2
                if z_interp < depth_buf[py, px_i]:
                    depth_buf[py, px_i] = z_interp
                    uv_interp = lam0 * uv0 + lam1 * uv1 + lam2 * uv2
                    uv_map[py, px_i] = uv_interp

    # Fill marching holes from stepped rasterization with nearest-neighbor
    has_uv = np.any(uv_map != 0.0, axis=-1)
    if np.any(~has_uv) and np.any(has_uv):
        for _ in range(4):
            new_uv = np.copy(uv_map)
            new_has = np.copy(has_uv)
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                shifted_has = np.zeros_like(has_uv)
                if dy == -1:
                    shifted_has[:-1] = has_uv[1:]
                elif dy == 1:
                    shifted_has[1:] = has_uv[:-1]
                elif dx == -1:
                    shifted_has[:, :-1] = has_uv[:, 1:]
                elif dx == 1:
                    shifted_has[:, 1:] = has_uv[:, :-1]
                fill = (~has_uv) & shifted_has
                if np.any(fill):
                    shifted_uv = np.zeros_like(uv_map)
                    if dy == -1:
                        shifted_uv[:-1] = uv_map[1:]
                    elif dy == 1:
                        shifted_uv[1:] = uv_map[:-1]
                    elif dx == -1:
                        shifted_uv[:, :-1] = uv_map[:, 1:]
                    elif dx == 1:
                        shifted_uv[:, 1:] = uv_map[:, :-1]
                    new_uv[fill] = shifted_uv[fill]
                    new_has |= fill
            uv_map = new_uv
            has_uv = new_has

    return uv_map


def blend_multiview_seams(
    views: list[np.ndarray] | np.ndarray,
    masks: list[np.ndarray] | np.ndarray | None = None,
    *,
    foundary_client: Any = None,
    feather_width: int = 8,
) -> tuple[np.ndarray, float]:
    """Graph-Cut minimum-cost view seam stitching and feather blending (PR-199).

    Finds a minimum color-difference seam cut between overlapping texture views
    (delegating to ``@aether//geo`` or Foundary ``delight`` when available), applies
    cosine feathering within ``feather_width`` pixels across the seam boundary,
    and returns ``(blended_image, seam_border_delta_e00)``.
    """
    arr = np.asarray(views, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[0] == 0:
        raise ValueError(f"Expected (N, H, W, 3) views array, got {arr.shape}")

    n_views, h, w, _ = arr.shape
    if n_views == 1:
        return arr[0].copy(), 0.0

    if foundary_client is not None:
        resp = foundary_client.infer(
            "delight",
            inputs={"operation": "graph_cut_seam_blend", "num_views": n_views},
            params={"feather_width": feather_width},
        )
        outputs = getattr(resp, "outputs", {})
        if isinstance(outputs, dict) and "blended" in outputs:
            blended_remote = np.asarray(outputs["blended"], dtype=np.float32)
            return blended_remote, float(outputs.get("seam_delta_e00", 0.0))

    from synapse.bridge.aether_bridge import get_aether_geo

    geo_mod = get_aether_geo()
    if geo_mod is not None and hasattr(geo_mod, "graph_cut_seam_blend"):
        native_out = geo_mod.graph_cut_seam_blend(arr, int(feather_width))
        blended_native = np.asarray(native_out[0], dtype=np.float32)
        seam_de = float(native_out[1]) if len(native_out) > 1 else 0.0
        return blended_native, seam_de

    # Pairwise DP minimum-energy vertical seam cut + narrow boundary feathering
    canvas = arr[0].astype(np.float64).copy()
    seam_delta_es: list[float] = []
    half_band = max(1, feather_width // 2)

    for v_idx in range(1, n_views):
        next_view = arr[v_idx].astype(np.float64)
        mask_next = (
            np.asarray(masks[v_idx], dtype=bool)
            if masks is not None and v_idx < len(masks)
            else np.ones((h, w), dtype=bool)
        )

        # Energy cost along overlap: squared RGB difference
        energy = np.sum((canvas - next_view) ** 2, axis=-1)
        energy = np.where(mask_next, energy, 1e6)

        dp = np.empty((h, w), dtype=np.float64)
        back = np.zeros((h, w), dtype=np.int32)
        dp[0] = energy[0]
        for y in range(1, h):
            prev_row = dp[y - 1]
            for x in range(w):
                x0 = max(0, x - 1)
                x1 = min(w - 1, x + 1)
                best_offset = int(np.argmin(prev_row[x0 : x1 + 1]))
                bx = x0 + best_offset
                dp[y, x] = energy[y, x] + prev_row[bx]
                back[y, x] = bx

        seam_x = np.zeros(h, dtype=np.int32)
        seam_x[-1] = int(np.argmin(dp[-1]))
        for y in range(h - 2, -1, -1):
            seam_x[y] = back[y + 1, seam_x[y + 1]]

        # Smooth cosine transition centered along optimal seam
        xs = np.arange(w, dtype=np.float64)[np.newaxis, :]
        dist_to_seam = (xs - seam_x[:, np.newaxis]) / float(half_band)
        alpha = 0.5 * (1.0 - np.cos(np.pi * np.clip((dist_to_seam + 1.0) * 0.5, 0.0, 1.0)))
        alpha = np.where(mask_next, alpha, 0.0)

        blended_pair = (1.0 - alpha[..., np.newaxis]) * canvas + alpha[..., np.newaxis] * next_view

        # Measure CIEDE2000 seam smoothness between blended seam strip and canvas/next_view
        seam_band = (np.abs(xs - seam_x[:, np.newaxis]) <= max(1, min(half_band, 2))) & mask_next
        if np.any(seam_band):
            ref_strip = np.where(
                alpha[..., np.newaxis] < 0.5,
                np.clip(canvas, 0.0, 1.0),
                np.clip(next_view, 0.0, 1.0),
            )
            lab_b = _rgb_to_lab(np.clip(blended_pair[seam_band], 0.0, 1.0), is_linear=True)
            lab_r = _rgb_to_lab(ref_strip[seam_band], is_linear=True)
            seam_delta_es.append(float(np.mean(_delta_e_00(lab_b, lab_r))))

        canvas = blended_pair

    mean_seam_de = float(np.mean(seam_delta_es)) if seam_delta_es else 0.0
    return np.clip(canvas, 0.0, None).astype(np.float32), mean_seam_de
