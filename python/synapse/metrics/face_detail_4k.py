"""Tier-1 4K generative facial micro-detail & identity preservation metrics (SYN-RFC-0076 / PR-EV02).

Pure NumPy implementation (zero torch / scipy / cv2 dependencies) covering:
- ``compute_identity_drift_core_vs_blind``: core facial-feature vs UV blind-region drift
- ``compute_hf_micro_detail_snr``: pore/micro-detail radial FFT band SNR (dB)
- ``compute_albedo_hf_leak_ratio``: high-frequency shading leak into diffuse albedo
- ``compute_uv_seam_sss_chromatic_err``: cross-seam SSS-blurred CIE DeltaE2000 P95
"""

from __future__ import annotations

import numpy as np

from synapse.errors import ContractValidationError
from synapse.style.aces_color import ciede2000_delta_e, rgb_to_cielab, srgb_to_linear

MIN_MASK_PIXELS = 16


def _to_linear_rgb(
    img: np.ndarray,
    *,
    name: str,
    color_space: str | None = None,
) -> np.ndarray:
    """Convert [H, W, 3] RGB image to linear float64 RGB using dtype/explicit color space (no range guess)."""
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ContractValidationError(
            f"{name} must have shape [H, W, 3], got {arr.shape}.",
            agent_fix_hint=f"Pass an RGB image array [H, W, 3] for {name}.",
        )
    if arr.dtype == np.uint8:
        return np.asarray(
            srgb_to_linear(arr.astype(np.float64) / 255.0),
            dtype=np.float64,
        )
    out = arr.astype(np.float64)
    if color_space is not None:
        cs = color_space.strip().lower()
        if cs == "srgb":
            return np.asarray(srgb_to_linear(np.clip(out, 0.0, 1.0)), dtype=np.float64)
        if cs not in ("linear", "linear_srgb"):
            raise ContractValidationError(
                f"Unsupported color_space={color_space!r} for {name}.",
                agent_fix_hint="Pass color_space='linear_srgb' or 'srgb'.",
            )
    return np.maximum(out, 0.0)


def _validate_mask(mask: np.ndarray, hw: tuple[int, int], *, name: str) -> np.ndarray:
    """Validate boolean 2D mask shape and minimum active pixel count (>= 16)."""
    m = np.asarray(mask)
    if m.ndim != 2 or m.shape != hw:
        raise ContractValidationError(
            f"{name} must have shape {hw}, got {m.shape}.",
            agent_fix_hint=f"Pass a 2D boolean/float mask matching image shape {hw}.",
        )
    bool_m = m.astype(np.float64) > 0.5
    count = int(np.sum(bool_m))
    if count < MIN_MASK_PIXELS:
        raise ContractValidationError(
            f"{name} has only {count} valid pixels (minimum required: {MIN_MASK_PIXELS}).",
            agent_fix_hint=f"Ensure {name} covers at least {MIN_MASK_PIXELS} valid facial pixels.",
        )
    return bool_m


def _sobel_xy(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute pure-NumPy Sobel gradients (gx, gy) on a 2D array."""
    p = np.pad(gray, ((1, 1), (1, 1)), mode="edge")
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    ) * 0.25
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    ) * 0.25
    return gx, gy


def _laplacian_hp(arr: np.ndarray) -> np.ndarray:
    """Compute pure-NumPy 4-neighbor high-pass Laplacian residual on [H, W] or [H, W, C]."""
    if arr.ndim == 2:
        p = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
        return np.asarray(
            arr - 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]),
            dtype=np.float64,
        )
    p = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
    return np.asarray(
        arr - 0.25 * (p[:-2, 1:-1, :] + p[2:, 1:-1, :] + p[1:-1, :-2, :] + p[1:-1, 2:, :]),
        dtype=np.float64,
    )


def _separable_gaussian_blur_2d(plane: np.ndarray, sigma: float) -> np.ndarray:
    """Apply pure-NumPy separable 1D Gaussian convolution to a 2D float64 array."""
    if sigma <= 1e-4:
        return plane.copy()
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= float(np.sum(kernel))

    # Horizontal pass
    pad_x = np.pad(plane, ((0, 0), (radius, radius)), mode="edge")
    tmp = np.zeros_like(plane, dtype=np.float64)
    for idx, w in enumerate(kernel):
        tmp += float(w) * pad_x[:, idx : idx + plane.shape[1]]

    # Vertical pass
    pad_y = np.pad(tmp, ((radius, radius), (0, 0)), mode="edge")
    out = np.zeros_like(plane, dtype=np.float64)
    for idx, w in enumerate(kernel):
        out += float(w) * pad_y[idx : idx + plane.shape[0], :]
    return out


def compute_identity_drift_core_vs_blind(
    pred_uv: np.ndarray,
    ref_uv: np.ndarray,
    core_mask: np.ndarray,
    blind_mask: np.ndarray,
) -> float:
    """Measure facial identity drift in core features relative to UV blind regions.

    Combines Sobel gradient cosine mismatch ``1 - cos(grad_pred, grad_ref)`` and
    normalized CIE DeltaE2000 (``de00 / 20.0``) inside ``core_mask`` (eyes/nose/lips)
    and ``blind_mask`` (occluded/inpainted regions), returning:

    ``0.7 * D_core + 0.3 * max(0.0, D_core - D_blind)`` (lower is better; <= 0.15).
    """
    pred = _to_linear_rgb(pred_uv, name="pred_uv")
    ref = _to_linear_rgb(ref_uv, name="ref_uv")
    if pred.shape != ref.shape:
        raise ContractValidationError(
            f"pred_uv shape {pred.shape} does not match ref_uv shape {ref.shape}.",
            agent_fix_hint="Align pred_uv and ref_uv to the same [H, W, 3] UV resolution.",
        )
    hw = (pred.shape[0], pred.shape[1])
    c_mask = _validate_mask(core_mask, hw, name="core_mask")
    b_mask = _validate_mask(blind_mask, hw, name="blind_mask")

    lum_p = 0.2126 * pred[..., 0] + 0.7152 * pred[..., 1] + 0.0722 * pred[..., 2]
    lum_r = 0.2126 * ref[..., 0] + 0.7152 * ref[..., 1] + 0.0722 * ref[..., 2]
    gpx, gpy = _sobel_xy(lum_p)
    grx, gry = _sobel_xy(lum_r)

    norm_p = np.sqrt(gpx * gpx + gpy * gpy)
    norm_r = np.sqrt(grx * grx + gry * gry)
    denom = norm_p * norm_r
    dot = gpx * grx + gpy * gry

    # If both gradients are near zero, mismatch is 0; if only one is non-zero, mismatch is 1.
    both_flat = (norm_p < 1e-6) & (norm_r < 1e-6)
    cos_sim = np.where(
        both_flat,
        1.0,
        np.where(denom > 1e-12, np.clip(dot / np.maximum(denom, 1e-12), -1.0, 1.0), 0.0),
    )
    grad_mismatch = 0.5 * (1.0 - cos_sim)  # in [0, 1]

    de00 = ciede2000_delta_e(rgb_to_cielab(pred), rgb_to_cielab(ref))
    de_norm = np.clip(de00 / 20.0, 0.0, 2.0)

    d_core = 0.5 * float(np.mean(grad_mismatch[c_mask])) + 0.5 * float(np.mean(de_norm[c_mask]))
    d_blind = 0.5 * float(np.mean(grad_mismatch[b_mask])) + 0.5 * float(np.mean(de_norm[b_mask]))

    score = 0.7 * d_core + 0.3 * max(0.0, d_core - d_blind)
    return round(float(score), 6)


def compute_hf_micro_detail_snr(
    detail_map: np.ndarray,
    skin_mask: np.ndarray,
    uv_width_cm: float = 22.0,
) -> float:
    """Compute pore/micro-detail radial FFT band SNR in decibels (higher is better; >= 6.0 dB).

    Accepts a 2D displacement map ``[H, W]`` or 3D tangent-space micro-normal map
    ``[H, W, 3]``. Applies a 2D Hann window over the skin bounding box and compares
    mean power in the pore signal band (``[4, 24] cyc/cm`` at physical resolution)
    against median power in the high-frequency noise floor band (``(32, f_Nyq]``).
    """
    if uv_width_cm <= 0.0:
        raise ContractValidationError(
            f"uv_width_cm must be > 0, got {uv_width_cm}.",
            agent_fix_hint="Pass the physical head UV width in centimetres (default 22.0).",
        )
    arr = np.asarray(detail_map, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        # Support both signed [-1, 1] and [0, 1]-encoded tangent normals
        nx = arr[..., 0]
        ny = arr[..., 1]
        if float(np.min(arr)) >= -1e-6 and float(np.max(arr)) <= 1.0 + 1e-6:
            nx = nx * 2.0 - 1.0
            ny = ny * 2.0 - 1.0
        scalar = np.sqrt(nx * nx + ny * ny)
    elif arr.ndim == 2:
        scalar = arr
    else:
        raise ContractValidationError(
            f"detail_map must have shape [H, W] or [H, W, 3], got {arr.shape}.",
            agent_fix_hint="Pass a 2D displacement map or 3D tangent-space micro-normal map.",
        )

    h, w = scalar.shape
    mask = _validate_mask(skin_mask, (h, w), name="skin_mask")

    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_vals = scalar[y0:y1, x0:x1]
    crop_mask = mask[y0:y1, x0:x1]
    ch, cw = crop_vals.shape
    if ch < 8 or cw < 8:
        raise ContractValidationError(
            f"skin_mask bounding box ({ch}x{cw}) is too small for radial FFT analysis (>= 8x8).",
            agent_fix_hint="Provide a skin mask spanning at least 8x8 pixels.",
        )

    mean_skin = float(np.mean(crop_vals[crop_mask]))
    centered = np.where(crop_mask, crop_vals - mean_skin, 0.0)
    win = np.outer(np.hanning(ch), np.hanning(cw))
    fft_mag2 = np.abs(np.fft.fftshift(np.fft.fft2(centered * win))) ** 2
    fft_power = fft_mag2 / float(ch * cw)

    # Physical spatial frequency in cycles/cm across full UV width
    fy = np.fft.fftshift(np.fft.fftfreq(ch)) * float(h) / uv_width_cm
    fx = np.fft.fftshift(np.fft.fftfreq(cw)) * float(w) / uv_width_cm
    grid_y, grid_x = np.meshgrid(fy, fx, indexing="ij")
    freq_cm = np.sqrt(grid_x * grid_x + grid_y * grid_y)
    f_nyq = float(min(h, w)) / (2.0 * uv_width_cm)

    if f_nyq >= 36.0:
        sig_mask = (freq_cm >= 4.0) & (freq_cm <= 24.0)
        noise_mask = (freq_cm > 32.0) & (freq_cm <= f_nyq)
    else:
        # Proportional fallback bands for compact CPU test textures while preserving physics ratio
        sig_mask = (freq_cm >= 0.125 * f_nyq) & (freq_cm <= 0.65 * f_nyq)
        noise_mask = (freq_cm > 0.78 * f_nyq) & (freq_cm <= f_nyq)

    if not np.any(sig_mask) or not np.any(noise_mask):
        return 0.0

    p_sig = float(np.mean(fft_power[sig_mask]))
    p_noise = max(float(np.median(fft_power[noise_mask])), 1e-10)
    snr_db = 10.0 * float(np.log10(max(p_sig, 1e-12) / p_noise))
    return round(snr_db, 6)


def compute_albedo_hf_leak_ratio(
    pred_albedo: np.ndarray,
    base_albedo: np.ndarray,
    pred_normal: np.ndarray,
    base_normal: np.ndarray,
    skin_mask: np.ndarray,
) -> float:
    """Measure high-frequency detail leak into diffuse albedo vs normal map delta.

    Computes ``||HP(pred_albedo) - HP(base_albedo)||_2^2 / (||HP(pred_normal) - HP(base_normal)||_2^2 + 1e-6)``
    over ``skin_mask`` (lower is better; <= 0.20).
    """
    p_alb = _to_linear_rgb(pred_albedo, name="pred_albedo")
    b_alb = _to_linear_rgb(base_albedo, name="base_albedo")
    p_nrm = np.asarray(pred_normal, dtype=np.float64)
    b_nrm = np.asarray(base_normal, dtype=np.float64)

    if p_alb.shape != b_alb.shape:
        raise ContractValidationError(
            f"pred_albedo shape {p_alb.shape} != base_albedo shape {b_alb.shape}.",
            agent_fix_hint="Provide matching [H, W, 3] albedo textures.",
        )
    if p_nrm.shape != p_alb.shape or b_nrm.shape != p_alb.shape:
        raise ContractValidationError(
            f"Normal shapes {p_nrm.shape}, {b_nrm.shape} must match albedo shape {p_alb.shape}.",
            agent_fix_hint="Provide matching [H, W, 3] tangent-space normal textures.",
        )

    mask = _validate_mask(skin_mask, (p_alb.shape[0], p_alb.shape[1]), name="skin_mask")
    hp_alb_diff = _laplacian_hp(p_alb) - _laplacian_hp(b_alb)
    hp_nrm_diff = _laplacian_hp(p_nrm) - _laplacian_hp(b_nrm)

    e_alb = float(np.sum(hp_alb_diff[mask] ** 2))
    e_nrm = float(np.sum(hp_nrm_diff[mask] ** 2))
    ratio = e_alb / (e_nrm + 1e-6)
    return round(float(ratio), 6)


def compute_uv_seam_sss_chromatic_err(
    albedo_uv: np.ndarray,
    seam_mask: np.ndarray,
    sss_sigma_px: float = 3.0,
) -> float:
    """Compute P95 cross-seam CIE DeltaE2000 after per-channel skin SSS convolution.

    Applies separable Gaussian subsurface scattering kernels with channel weights
    ``[1.0, 0.45, 0.25] * sss_sigma_px`` (R/G/B) and evaluates the P95 cross-seam
    CIE DeltaE2000 across a 4px ring straddling ``seam_mask`` (lower is better; <= 2.5).
    """
    if sss_sigma_px <= 0.0:
        raise ContractValidationError(
            f"sss_sigma_px must be > 0, got {sss_sigma_px}.",
            agent_fix_hint="Pass a positive SSS kernel sigma in pixels (default 3.0).",
        )
    alb = _to_linear_rgb(albedo_uv, name="albedo_uv")
    h, w, _ = alb.shape
    seam = _validate_mask(seam_mask, (h, w), name="seam_mask")

    # Channel-weighted skin subsurface diffusion (R diffuses deepest, B shallowest)
    sss_rgb = np.empty_like(alb, dtype=np.float64)
    for ch, factor in enumerate((1.0, 0.45, 0.25)):
        sss_rgb[..., ch] = _separable_gaussian_blur_2d(alb[..., ch], sss_sigma_px * factor)
    sss_rgb = np.clip(sss_rgb, 0.0, 1.0)
    lab = rgb_to_cielab(sss_rgb)

    # Compare opposite sides across a 4px span centered on each seam pixel (both H and V)
    step = min(4, max(1, min(h, w) // 8))
    pad_lab = np.pad(lab, ((step, step), (step, step), (0, 0)), mode="edge")
    de_horiz = ciede2000_delta_e(
        pad_lab[step : step + h, :w, :],
        pad_lab[step : step + h, 2 * step : 2 * step + w, :],
    )
    de_vert = ciede2000_delta_e(
        pad_lab[:h, step : step + w, :],
        pad_lab[2 * step : 2 * step + h, step : step + w, :],
    )
    cross_seam_de = np.maximum(de_horiz, de_vert)

    vals = cross_seam_de[seam]
    return round(float(np.percentile(vals, 95)), 6)


__all__ = [
    "compute_albedo_hf_leak_ratio",
    "compute_hf_micro_detail_snr",
    "compute_identity_drift_core_vs_blind",
    "compute_uv_seam_sss_chromatic_err",
]
