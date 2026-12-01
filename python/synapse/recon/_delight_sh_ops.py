"""Spherical Harmonics basis evaluation, irradiance solve, and mask helpers for de-lighting."""

from __future__ import annotations

import math

import numpy as np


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
        res = np.copy(img)
        h, w, _c = img.shape
        temp = np.zeros_like(img)
        for i in range(w):
            w_start = max(0, i - radius)
            w_end = min(w, i + radius + 1)
            temp[:, i, :] = np.mean(res[:, w_start:w_end, :], axis=1)
        for j in range(h):
            h_start = max(0, j - radius)
            h_end = min(h, j + radius + 1)
            res[j, :, :] = np.mean(temp[h_start:h_end, :, :], axis=0)
        return res


def _normalize_normals(nrm: np.ndarray) -> np.ndarray:
    """Normalize a normal map to unit length, auto-detecting tangent-space encoding.

    If normals are in [0, 1] tangent-space encoding (X, Y centered around 0.5,
    Z > 0.4), remap to [-1, 1] world-space before normalizing.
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
    """Build a boolean mask of pixels with locally consistent chromaticity."""
    lum = 0.2126 * radiance[..., 0] + 0.7152 * radiance[..., 1] + 0.0722 * radiance[..., 2]
    valid = lum > lum_floor

    safe_lum = np.clip(lum, lum_floor, None)[..., np.newaxis]
    chroma = radiance / safe_lum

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
    """Solve 2nd-order SH irradiance coefficients from masked pixels."""
    valid_idx = np.where(mask_flat)[0]
    if len(valid_idx) < 9:
        coeffs = np.zeros(9, dtype=np.float64)
        coeffs[0] = float(np.mean(luminance_flat)) / 0.282095 if len(luminance_flat) > 0 else 1.0
        return coeffs

    step = max(1, len(valid_idx) // max_samples)
    sel = valid_idx[::step]

    basis = evaluate_spherical_harmonics_basis(normals_flat[sel])
    target = luminance_flat[sel]

    lhs = basis.T @ basis + reg * np.eye(9, dtype=np.float64)
    rhs = basis.T @ target
    return np.linalg.solve(lhs, rhs)


def _pseudo_normal_map(image: np.ndarray) -> np.ndarray:
    """Generate a pseudo-normal map from image intensity gradients."""
    gray = 0.2126 * image[..., 0] + 0.7152 * image[..., 1] + 0.0722 * image[..., 2]
    gy, gx = np.gradient(gray)
    gz = np.ones_like(gray) * 0.5
    norm_len = np.sqrt(gx * gx + gy * gy + gz * gz + 1e-8)
    return np.stack([-gx / norm_len, -gy / norm_len, gz / norm_len], axis=-1)
