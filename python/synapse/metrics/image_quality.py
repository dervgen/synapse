"""Image & multi-view visual quality metrics (PSNR, SSIM, CIEDE2000, LPIPS).

Provides pure-NumPy, deterministic implementations of:
  - ``psnr_db``: Peak Signal-to-Noise Ratio in decibels (dB).
  - ``ssim``: Structural Similarity Index (Wang et al., 2004) with an
    11x11 separable Gaussian window (sigma=1.5).
  - ``ciede2000``: Mean perceptual CIEDE2000 colour difference over sRGB
    images or video sequences.
  - ``lpips``: Perceptual similarity distance in ``[0, 1]`` (uses optional
    ``lpips``/``torch`` when pre-loaded, otherwise a deterministic multi-scale
    gradient-structure perceptual distance with zero network calls).

All functions accept single images ``[H, W]`` / ``[H, W, C]`` or frame batches
``[T, H, W, C]`` in either floating-point ``[0, data_range]`` or ``uint8``
``[0, 255]`` (automatically normalised to ``[0, 1]`` when ``dtype == uint8``).
"""

from __future__ import annotations

import math
import os
import threading
from typing import Any, Literal

import numpy as np

from synapse.bridge.aether_bridge import (
    native_compare_hdr_frames,
    native_compute_ciede2000,
    native_compute_flip,
    native_compute_masked_psnr,
    native_compute_psnr,
    native_compute_ssim,
    native_compute_tiled_psnr,
    native_generate_heatmap,
)

_LPIPS_CACHE_LOCK = threading.Lock()
_LPIPS_MODEL_CACHE: dict[tuple[str, int], Any] = {}


def _get_cached_lpips_net(net_name: str = "alex", *, verbose: bool = False) -> Any:
    """Return a cached ``lpips.LPIPS`` instance for *net_name*.

    Keyed by ``(net_name, id(torch_lpips.LPIPS))`` so production calls reuse
    a single loaded model (moved to CUDA when available) while monkeypatched
    test doubles remain isolated.
    """
    import lpips as torch_lpips  # type: ignore[import-not-found]

    try:
        import torch  # type: ignore[import-not-found,unused-ignore]
    except ImportError:
        torch = None  # type: ignore[assignment,unused-ignore]

    ctor = torch_lpips.LPIPS
    key = (net_name, id(ctor))
    with _LPIPS_CACHE_LOCK:
        cached = _LPIPS_MODEL_CACHE.get(key)
        if cached is None:
            cached = ctor(net=net_name, verbose=verbose)
            if hasattr(cached, "eval"):
                cached.eval()
            if torch is not None and hasattr(cached, "to"):
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                cached = cached.to(device)
            _LPIPS_MODEL_CACHE[key] = cached
        return cached


def _to_float_images(
    pred: np.ndarray,
    gt: np.ndarray,
    data_range: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Normalise image/video arrays to float64 with matching shapes."""
    p_raw = np.asarray(pred)
    g_raw = np.asarray(gt)
    if p_raw.shape != g_raw.shape:
        raise ValueError(f"Shape mismatch between pred {p_raw.shape} and gt {g_raw.shape}.")

    eff_range = float(data_range)
    # Normalise each image independently by its own dtype
    p = p_raw.astype(np.float64) / 255.0 if p_raw.dtype == np.uint8 else p_raw.astype(np.float64)
    g = g_raw.astype(np.float64) / 255.0 if g_raw.dtype == np.uint8 else g_raw.astype(np.float64)
    if p_raw.dtype == np.uint8 or g_raw.dtype == np.uint8:
        eff_range = 1.0

    return p, g, eff_range


def _expand_mask(mask: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    """Broadcast a 2D ``[H, W]`` or 3D ``[T, H, W]`` boolean mask to *target_shape*."""
    m = np.asarray(mask, dtype=bool)
    if m.shape == target_shape:
        return m
    if m.ndim == len(target_shape) - 1 and m.shape == target_shape[:-1]:
        return np.broadcast_to(m[..., np.newaxis], target_shape)
    if len(target_shape) == 4 and m.ndim == 2 and m.shape == target_shape[1:3]:
        return np.broadcast_to(m[np.newaxis, ..., np.newaxis], target_shape)
    raise ValueError(f"Mask shape {m.shape} is incompatible with image shape {target_shape}.")


def psnr_db(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray | None = None,
    data_range: float = 1.0,
) -> float:
    """Compute Peak Signal-to-Noise Ratio (PSNR) in decibels (dB).

    Args:
        pred: Predicted image/video ``[H, W[, C]]`` or ``[T, H, W, C]``.
        gt: Ground-truth image/video of identical shape.
        mask: Optional boolean mask (``[H, W]`` or ``[T, H, W]``).
        data_range: Dynamic range of float inputs (default ``1.0``).

    Returns:
        PSNR in dB (capped at ``100.0`` for identical inputs so JSON
        serialisation stays strictly finite).
    """
    p, g, eff_range = _to_float_images(pred, gt, data_range=data_range)

    # Fast path: try Aether native SIMD kernel for standard 2D/3D inputs
    if mask is None:
        if p.ndim in (2, 3) and (p.ndim == 2 or p.shape[2] in (1, 3, 4)):
            native_val = native_compute_psnr(p, g, peak=eff_range)
            if native_val is not None:
                return float(native_val)
    elif p.ndim in (2, 3) and mask.ndim == 2:
        native_val = native_compute_masked_psnr(p, g, mask, peak=eff_range)
        if native_val is not None:
            return float(native_val)

    diff_sq = (p - g) ** 2

    if mask is not None:
        m = _expand_mask(mask, diff_sq.shape)
        if not np.any(m):
            return 100.0
        mse = float(np.mean(diff_sq[m]))
    else:
        if diff_sq.size == 0:
            return 100.0
        mse = float(np.mean(diff_sq))

    if mse <= 1e-10 * (eff_range**2):
        return 100.0

    return float(min(10.0 * math.log10((eff_range**2) / mse), 100.0))


# Public alias for psnr_db
psnr = psnr_db


def _gaussian_kernel_1d(win_size: int = 11, sigma: float = 1.5) -> np.ndarray:
    """Create a normalised 1-D Gaussian kernel."""
    coords = np.arange(win_size, dtype=np.float64) - (win_size - 1) / 2.0
    kernel = np.exp(-(coords**2) / (2.0 * sigma * sigma))
    kernel /= np.sum(kernel)
    return kernel


def _convolve_separable_2d(img: np.ndarray, kernel_1d: np.ndarray) -> np.ndarray:
    """Apply a separable 2-D convolution with reflect padding over ``(..., H, W, C)``."""
    k = len(kernel_1d)
    pad = k // 2
    if pad == 0:
        return img

    # Convolve along H (axis -3)
    padded_h = np.pad(img, [(0, 0)] * (img.ndim - 3) + [(pad, pad), (0, 0), (0, 0)], mode="reflect")
    out_h = np.zeros_like(img, dtype=np.float64)
    for i, w in enumerate(kernel_1d):
        out_h += w * padded_h[..., i : i + img.shape[-3], :, :]

    # Convolve along W (axis -2)
    padded_w = np.pad(
        out_h, [(0, 0)] * (img.ndim - 3) + [(0, 0), (pad, pad), (0, 0)], mode="reflect"
    )
    out_hw = np.zeros_like(img, dtype=np.float64)
    for i, w in enumerate(kernel_1d):
        out_hw += w * padded_w[..., :, i : i + img.shape[-2], :]

    return out_hw


def ssim(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray | None = None,
    data_range: float = 1.0,
) -> float:
    """Compute Structural Similarity Index (SSIM, Wang et al. 2004).

    Uses an 11x11 Gaussian window (sigma=1.5) when spatial dimensions are at
    least 11x11, automatically shrinking to an odd window for tiny test patches.

    Args:
        pred: Predicted image/video ``[H, W]``, ``[H, W, C]``, or ``[T, H, W, C]``.
        gt: Ground-truth image/video of identical shape.
        mask: Optional foreground mask ``[H, W]`` or ``[T, H, W]``.
        data_range: Dynamic range of float inputs (default ``1.0``).

    Returns:
        Mean SSIM in ``[-1, 1]`` (typically ``[0, 1]``).
    """
    p, g, eff_range = _to_float_images(pred, gt, data_range=data_range)
    if p.size == 0:
        return 1.0

    # Fast path: try native SIMD SSIM for single-frame 2D/3D inputs without mask
    if mask is None and p.ndim in (2, 3) and (p.ndim == 2 or p.shape[2] in (1, 3, 4)):
        native_val = native_compute_ssim(p, g, dynamic_range=eff_range)
        if native_val is not None:
            return float(native_val)

    # Normalise shape to [N, H, W, C]
    orig_ndim = p.ndim
    if orig_ndim == 2:
        p4 = p[np.newaxis, :, :, np.newaxis]
        g4 = g[np.newaxis, :, :, np.newaxis]
    elif orig_ndim == 3:
        p4 = p[np.newaxis, :, :, :]
        g4 = g[np.newaxis, :, :, :]
    elif orig_ndim == 4:
        p4 = p
        g4 = g
    else:
        raise ValueError(f"Unsupported input ndim={orig_ndim}; expected 2, 3, or 4.")

    # Stream multi-frame sequences frame-by-frame in float32/float64 to cap memory to <100MB
    if p4.shape[0] > 1:
        frame_ssims: list[float] = []
        for i in range(p4.shape[0]):
            frame_mask = None
            if mask is not None:
                m_arr = np.asarray(mask, dtype=bool)
                if m_arr.ndim == 3 and m_arr.shape[0] == p4.shape[0]:
                    frame_mask = m_arr[i]
                elif m_arr.ndim == 2:
                    frame_mask = m_arr
            frame_ssim = ssim(p4[i], g4[i], mask=frame_mask, data_range=eff_range)
            frame_ssims.append(frame_ssim)
        return float(np.mean(frame_ssims))

    h, w = p4.shape[1], p4.shape[2]
    min_dim = min(h, w)
    win_size = min(11, min_dim if min_dim % 2 == 1 else max(min_dim - 1, 1))
    kernel = _gaussian_kernel_1d(win_size=win_size, sigma=1.5)

    c1 = (0.01 * eff_range) ** 2
    c2 = (0.03 * eff_range) ** 2

    mu_x = _convolve_separable_2d(p4, kernel)
    mu_y = _convolve_separable_2d(g4, kernel)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = np.maximum(_convolve_separable_2d(p4 * p4, kernel) - mu_x_sq, 0.0)
    sigma_y_sq = np.maximum(_convolve_separable_2d(g4 * g4, kernel) - mu_y_sq, 0.0)
    sigma_xy = _convolve_separable_2d(p4 * g4, kernel) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    ssim_map = num / np.maximum(den, 1e-15)

    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.ndim == 2:
            m4 = np.broadcast_to(m[np.newaxis, :, :, np.newaxis], ssim_map.shape)
        elif m.ndim == 3 and m.shape == ssim_map.shape[:3]:
            m4 = np.broadcast_to(m[..., np.newaxis], ssim_map.shape)
        else:
            m4 = _expand_mask(m, ssim_map.shape)
        if not np.any(m4):
            return 1.0
        return float(np.mean(ssim_map[m4]))

    return float(np.mean(ssim_map))


def ciede2000(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray | None = None,
    input_space: Literal["srgb", "linear"] = "srgb",
) -> float:
    """Compute mean perceptual CIEDE2000 colour difference over sRGB or linear frames.

    Args:
        pred: Image ``[H, W, 3]`` or sequence ``[T, H, W, 3]`` in
            ``[0, 1]`` float or ``[0, 255]`` uint8.
        gt: Ground-truth image/sequence of identical shape.
        mask: Optional boolean mask ``[H, W]`` or ``[T, H, W]``.
        input_space: Colour space of the input images (``"srgb"`` or ``"linear"``).
            If ``"srgb"`` (default), values are first converted to linear RGB before
            conversion to CIELAB, preventing double gamma compression.

    Returns:
        Mean CIEDE2000 colour difference (``0.0`` for identical images).
    """
    from synapse.style.aces_color import (
        ciede2000_delta_e,
        rgb_to_cielab,
        srgb_to_linear,
    )

    p, g, _ = _to_float_images(pred, gt, data_range=1.0)
    if p.ndim not in (3, 4) or p.shape[-1] != 3:
        raise ValueError(f"ciede2000 expects shape [H, W, 3] or [T, H, W, 3], got {p.shape}.")
    if p.size == 0:
        return 0.0

    # Fast path: try native SIMD CIEDE2000 for single-frame sRGB without mask
    if mask is None and input_space == "srgb" and p.ndim == 3:
        p_clamped_f32 = np.clip(p, 0.0, 1.0).astype(np.float32)
        g_clamped_f32 = np.clip(g, 0.0, 1.0).astype(np.float32)
        native_val = native_compute_ciede2000(p_clamped_f32, g_clamped_f32)
        if native_val is not None:
            return float(native_val)

    p_clamped = np.clip(p, 0.0, 1.0)
    g_clamped = np.clip(g, 0.0, 1.0)

    if input_space == "srgb":
        lin_p = srgb_to_linear(p_clamped)
        lin_g = srgb_to_linear(g_clamped)
    elif input_space == "linear":
        lin_p = p_clamped
        lin_g = g_clamped
    else:
        raise ValueError(f"Unsupported input_space: {input_space!r}. Expected 'srgb' or 'linear'.")

    lab_p = rgb_to_cielab(lin_p)
    lab_g = rgb_to_cielab(lin_g)
    de = ciede2000_delta_e(lab_p, lab_g)

    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.ndim == 2 and de.ndim == 3:
            m = np.broadcast_to(m[np.newaxis, :, :], de.shape)
        if not np.any(m):
            return 0.0
        return float(np.mean(de[m]))

    return float(np.mean(de))


def _downsample_2x(img4: np.ndarray) -> np.ndarray:
    """2x average-pool spatial dimensions ``[N, H, W, C]``."""
    _, h, w, _ = img4.shape
    h2 = (h // 2) * 2
    w2 = (w // 2) * 2
    if h2 < 2 or w2 < 2:
        return img4
    cropped = img4[:, :h2, :w2, :]
    return np.asarray(
        0.25
        * (
            cropped[:, 0::2, 0::2, :]
            + cropped[:, 1::2, 0::2, :]
            + cropped[:, 0::2, 1::2, :]
            + cropped[:, 1::2, 1::2, :]
        )
    )


def _downsample_mask_2x(mask4: np.ndarray) -> np.ndarray:
    """2x spatial pooling for boolean masks using inner intersection (AND)."""
    _, h, w, _ = mask4.shape
    h2 = (h // 2) * 2
    w2 = (w // 2) * 2
    if h2 < 2 or w2 < 2:
        return mask4
    cropped = mask4[:, :h2, :w2, :]
    return np.asarray(
        cropped[:, 0::2, 0::2, :]
        & cropped[:, 1::2, 0::2, :]
        & cropped[:, 0::2, 1::2, :]
        & cropped[:, 1::2, 1::2, :]
    )


def lpips(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray | None = None,
    backend: str = "auto",
    noise_suppression_thresh: float = 1e-4,
) -> float:
    """Compute perceptual patch distance in ``[0, 1]`` (lower is better).

    Provides a deterministic, zero-network multi-scale opponent-colour +
    Sobel-gradient structural perceptual distance calibrated to ``[0, 1]``
    (``0.0`` for identical images, monotonically increasing with blur, noise,
    and structural distortion). Safe for offline CPU CI and headless workers.

    Args:
        pred: sRGB image ``[H, W, 3]`` or sequence ``[T, H, W, 3]``.
        gt: Ground-truth sRGB image/sequence of identical shape.
        mask: Optional foreground mask ``[H, W]`` or ``[T, H, W]``.
        backend: ``"auto"`` (proxy fallback), ``"torch"`` (requires torch & lpips), or ``"proxy"``.
        noise_suppression_thresh: Gradient magnitude below which local noise differences are suppressed.

    Returns:
        Perceptual distance in ``[0, 1]``.
    """
    if backend == "torch" or (
        backend == "auto" and os.environ.get("SYNAPSE_USE_TORCH_LPIPS") != "0"
    ):
        try:
            import torch

            # Prepare torch tensors [N, 3, H, W] scaled to [-1, 1]
            p_f, g_f, _ = _to_float_images(pred, gt, data_range=1.0)
            if p_f.ndim == 3:
                p_f = p_f[np.newaxis, ...]
                g_f = g_f[np.newaxis, ...]
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            # Transpose [N, H, W, 3] -> [N, 3, H, W]
            t_p = torch.from_numpy(p_f.transpose(0, 3, 1, 2).copy()).float() * 2.0 - 1.0
            t_g = torch.from_numpy(g_f.transpose(0, 3, 1, 2).copy()).float() * 2.0 - 1.0
            if hasattr(t_p, "to"):
                t_p = t_p.to(device)
            if hasattr(t_g, "to"):
                t_g = t_g.to(device)
            loss_fn = _get_cached_lpips_net("alex", verbose=False)
            with torch.no_grad():
                dist = loss_fn(t_p, t_g).mean().item()
            return float(np.clip(dist, 0.0, 1.0))
        except (ImportError, Exception) as exc:
            if backend == "torch":
                from synapse.errors import BackendUnavailableError

                raise BackendUnavailableError(
                    f"Torch LPIPS backend unavailable: {exc}",
                    agent_fix_hint="pip install lpips torch",
                ) from exc

    p, g, _ = _to_float_images(pred, gt, data_range=1.0)
    if p.size == 0:
        return 0.0

    p = np.clip(p, 0.0, 1.0)
    g = np.clip(g, 0.0, 1.0)

    if p.ndim == 3:
        p4 = p[np.newaxis, ...]
        g4 = g[np.newaxis, ...]
    elif p.ndim == 4:
        p4 = p
        g4 = g
    else:
        raise ValueError(f"lpips expects 3D or 4D RGB array, got shape {p.shape}.")

    _has_mask = mask is not None
    cur_mask: np.ndarray | None = None
    if _has_mask:
        m = np.asarray(mask, dtype=bool)
        m4 = (
            np.broadcast_to(m[np.newaxis, :, :, np.newaxis], p4.shape)
            if m.ndim == 2
            else _expand_mask(m, p4.shape)
        )
        valid_count = int(np.count_nonzero(m4))
        if valid_count == 0:
            return 0.0
        p4 = np.where(m4, p4, 0.0)
        g4 = np.where(m4, g4, 0.0)
        cur_mask = m4

    # Convert to perceptual opponent channels (Y, C1, C2)
    def _to_opponent(rgb: np.ndarray) -> np.ndarray:
        if rgb.shape[-1] != 3:
            return rgb
        y = 0.299 * rgb[..., 0:1] + 0.587 * rgb[..., 1:2] + 0.114 * rgb[..., 2:3]
        c1 = 0.5 * (rgb[..., 0:1] - rgb[..., 1:2])
        c2 = 0.25 * (rgb[..., 0:1] + rgb[..., 1:2]) - 0.5 * rgb[..., 2:3]
        return np.concatenate([y, c1, c2], axis=-1)

    op_p = _to_opponent(p4)
    op_g = _to_opponent(g4)

    scale_weights = (0.5, 0.3, 0.2)
    total_dist = 0.0
    weight_sum = 0.0

    cur_p = op_p
    cur_g = op_g
    for w in scale_weights:
        _, h_s, w_s, _ = cur_p.shape
        abs_diff = np.abs(cur_p - cur_g)
        if _has_mask and cur_mask is not None:
            lvl_valid = int(np.count_nonzero(cur_mask))
            l1_val = float(np.sum(abs_diff[cur_mask])) / lvl_valid if lvl_valid > 0 else 0.0
        else:
            l1_val = float(np.mean(abs_diff))

        if h_s >= 3 and w_s >= 3:
            gx_p = cur_p[:, :, 1:, :] - cur_p[:, :, :-1, :]
            gx_g = cur_g[:, :, 1:, :] - cur_g[:, :, :-1, :]
            gy_p = cur_p[:, 1:, :, :] - cur_p[:, :-1, :, :]
            gy_g = cur_g[:, 1:, :, :] - cur_g[:, :-1, :, :]

            # Unit-normalise local feature vectors (analogous to LPIPS channel norm)
            mag_xp = np.linalg.norm(gx_p, axis=-1, keepdims=True)
            mag_xg = np.linalg.norm(gx_g, axis=-1, keepdims=True)
            mag_yp = np.linalg.norm(gy_p, axis=-1, keepdims=True)
            mag_yg = np.linalg.norm(gy_g, axis=-1, keepdims=True)

            norm_xp = gx_p / (mag_xp + 1e-6)
            norm_xg = gx_g / (mag_xg + 1e-6)
            norm_yp = gy_p / (mag_yp + 1e-6)
            norm_yg = gy_g / (mag_yg + 1e-6)

            diff_x_sq = (norm_xp - norm_xg) ** 2
            diff_y_sq = (norm_yp - norm_yg) ** 2

            # Flat-region noise suppression
            diff_x_sq = np.where(
                (mag_xp < noise_suppression_thresh) & (mag_xg < noise_suppression_thresh),
                0.0,
                diff_x_sq,
            )
            diff_y_sq = np.where(
                (mag_yp < noise_suppression_thresh) & (mag_yg < noise_suppression_thresh),
                0.0,
                diff_y_sq,
            )

            if _has_mask and cur_mask is not None:
                mask_x = cur_mask[:, :, 1:, :] & cur_mask[:, :, :-1, :]
                mask_y = cur_mask[:, 1:, :, :] & cur_mask[:, :-1, :, :]
                vx = int(np.count_nonzero(mask_x))
                vy = int(np.count_nonzero(mask_y))
                gx_err = float(np.sum(diff_x_sq[mask_x])) / vx if vx > 0 else 0.0
                gy_err = float(np.sum(diff_y_sq[mask_y])) / vy if vy > 0 else 0.0
                grad_dist = 0.25 * (gx_err + gy_err)
            else:
                grad_dist = 0.25 * (float(np.mean(diff_x_sq)) + float(np.mean(diff_y_sq)))
            scale_score = 0.4 * l1_val + 0.6 * grad_dist
        else:
            scale_score = l1_val

        total_dist += w * scale_score
        weight_sum += w

        if h_s < 4 or w_s < 4:
            break
        if _has_mask and cur_mask is not None:
            # Mask-normalized average downsampling
            h2 = (h_s // 2) * 2
            w2 = (w_s // 2) * 2
            if h2 >= 2 and w2 >= 2:
                c_m = cur_mask[:, :h2, :w2, :].astype(np.float64)
                c_p = cur_p[:, :h2, :w2, :]
                c_g = cur_g[:, :h2, :w2, :]
                m_sum = (
                    c_m[:, 0::2, 0::2, :]
                    + c_m[:, 1::2, 0::2, :]
                    + c_m[:, 0::2, 1::2, :]
                    + c_m[:, 1::2, 1::2, :]
                )
                p_sum = (
                    c_p[:, 0::2, 0::2, :] * c_m[:, 0::2, 0::2, :]
                    + c_p[:, 1::2, 0::2, :] * c_m[:, 1::2, 0::2, :]
                    + c_p[:, 0::2, 1::2, :] * c_m[:, 0::2, 1::2, :]
                    + c_p[:, 1::2, 1::2, :] * c_m[:, 1::2, 1::2, :]
                )
                g_sum = (
                    c_g[:, 0::2, 0::2, :] * c_m[:, 0::2, 0::2, :]
                    + c_g[:, 1::2, 0::2, :] * c_m[:, 1::2, 0::2, :]
                    + c_g[:, 0::2, 1::2, :] * c_m[:, 0::2, 1::2, :]
                    + c_g[:, 1::2, 1::2, :] * c_m[:, 1::2, 1::2, :]
                )
                cur_p = np.where(m_sum > 0, p_sum / np.maximum(m_sum, 1e-12), 0.0)
                cur_g = np.where(m_sum > 0, g_sum / np.maximum(m_sum, 1e-12), 0.0)
            else:
                cur_p = _downsample_2x(cur_p)
                cur_g = _downsample_2x(cur_g)
            cur_mask = _downsample_mask_2x(cur_mask)
        else:
            cur_p = _downsample_2x(cur_p)
            cur_g = _downsample_2x(cur_g)

    score = total_dist / max(weight_sum, 1e-12)
    return float(np.clip(score, 0.0, 1.0))


lpips.is_proxy_metric = True  # type: ignore[attr-defined]


def validate_output_non_degenerate(
    frames: np.ndarray,
    min_variance: float = 1e-4,
    min_temporal_diff_variance: float = 1e-6,
) -> None:
    """Validate that generated video frames are non-degenerate (Tier-2 quality gate).

    Ensures that output frames:
    1. Are finite (no NaN or Inf values).
    2. Are not completely all-zero / blank.
    3. Have per-channel spatial variance > min_variance on **every** channel
       (prevents single-color frames like pure red ``[1, 0, 0]``).
    4. For multi-frame sequences (T >= 2), have cross-frame temporal diff
       variance > min_temporal_diff_variance (prevents frozen-still video).

    Args:
        frames: Video frames array ``[T, H, W, C]`` or ``[H, W, C]``.
        min_variance: Per-channel spatial variance floor in normalized
            ``[0, 1]`` space (default 1e-4).
        min_temporal_diff_variance: Temporal difference variance floor
            (default 1e-6).

    Raises:
        QualityGateError: If frames contain NaN/Inf, are all zero, have
            any channel below variance floor, or are temporally frozen
            (exit code 40).
    """
    from synapse.errors import QualityGateError

    arr = np.asarray(frames)
    if not np.all(np.isfinite(arr)):
        raise QualityGateError(
            "Generated video frames contain NaN or Inf values.",
            agent_fix_hint="Check model weights and activations for numerical instability.",
            details={"min_variance": min_variance},
        )

    if arr.size == 0 or np.all(arr == 0):
        raise QualityGateError(
            "Generated video frames are completely all-zero / black.",
            agent_fix_hint="Check conditioning inputs, prompt, and model checkpoint weights.",
            details={"min_variance": min_variance},
        )

    arr_norm = arr.astype(np.float64) / 255.0 if arr.dtype == np.uint8 else arr.astype(np.float64)

    # Ensure 4D [T, H, W, C]
    if arr_norm.ndim == 3:
        arr_norm = arr_norm[np.newaxis, ...]  # [1, H, W, C]

    n_channels = arr_norm.shape[-1]

    # Check 1: Per-channel spatial variance on every individual frame
    for t_idx in range(arr_norm.shape[0]):
        frame_t = arr_norm[t_idx]
        frame_vars = np.var(frame_t.reshape(-1, n_channels), axis=0)
        for ch_idx in range(n_channels):
            ch_var = float(frame_vars[ch_idx])
            if ch_var <= min_variance:
                raise QualityGateError(
                    f"Generated video frame {t_idx} is degenerate: channel {ch_idx} "
                    f"spatial variance {ch_var:.6e} <= floor {min_variance:.6e}. "
                    f"Possible single-color constant frame in sequence.",
                    agent_fix_hint=(
                        "Ensure every generated frame produces varied textures and spatial diversity "
                        "instead of flat constant color."
                    ),
                    details={
                        "frame": t_idx,
                        "channel": ch_idx,
                        "channel_variance": ch_var,
                        "min_variance": min_variance,
                    },
                )

    # Check 2: Cross-frame temporal diff variance (frozen-still detection)
    if arr_norm.shape[0] >= 2:
        # Compute frame-to-frame differences [T-1, H, W, C]
        temporal_diffs = np.diff(arr_norm, axis=0)
        temporal_var = float(np.var(temporal_diffs))
        if temporal_var <= min_temporal_diff_variance:
            raise QualityGateError(
                f"Generated video frames are temporally frozen: "
                f"temporal diff variance {temporal_var:.6e} <= "
                f"floor {min_temporal_diff_variance:.6e}.",
                agent_fix_hint=(
                    "Ensure model produces dynamic motion across frames "
                    "instead of frozen-still identical frames."
                ),
                details={
                    "temporal_diff_variance": temporal_var,
                    "min_temporal_diff_variance": min_temporal_diff_variance,
                    "num_frames": arr_norm.shape[0],
                },
            )


def flip_error(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    use_native: bool = True,
) -> float:
    """Compute perceptual FLIP error in ``[0, 1]`` (``aether_metrics`` or NumPy fallback)."""
    p, g, _ = _to_float_images(pred, gt)
    if p.ndim == 4:
        masks_seq: list[np.ndarray | None] = [
            mask[i] if (mask is not None and np.asarray(mask).ndim >= 3) else mask
            for i in range(p.shape[0])
        ]
        return float(
            np.mean(
                [
                    flip_error(p[i], g[i], mask=masks_seq[i], use_native=use_native)
                    for i in range(p.shape[0])
                ]
            )
        )

    mask_bool: np.ndarray | None = None
    if mask is not None:
        m_arr = np.asarray(mask)
        if m_arr.ndim == 3 and m_arr.shape[-1] == 1:
            m_arr = m_arr[..., 0]
        mask_bool = m_arr > 0.5
        if not np.any(mask_bool):
            return 0.0

    if use_native:
        if mask_bool is None:
            native_val = native_compute_flip(p, g, detailed=False)
            if isinstance(native_val, (int, float)):
                return float(native_val)
        else:
            detailed = native_compute_flip(p, g, detailed=True)
            if isinstance(detailed, dict):
                err_map = detailed.get("error_map")
                if err_map is not None:
                    err_arr = np.asarray(err_map, dtype=np.float64)
                    if err_arr.shape[:2] == mask_bool.shape[:2]:
                        return float(np.clip(np.mean(err_arr[mask_bool]), 0.0, 1.0))

    diff = np.abs(p - g)
    if mask_bool is not None:
        m_exp = _expand_mask(mask_bool, diff.shape)
        return float(np.clip(np.sqrt(np.mean(diff[m_exp] ** 2)), 0.0, 1.0))
    return float(np.clip(np.sqrt(np.mean(diff**2)), 0.0, 1.0))


def tiled_psnr(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    tile_size: int = 32,
    defect_threshold: float = 15.0,
    peak: float = 1.0,
    use_native: bool = True,
) -> dict[str, Any]:
    """Compute spatial tiled PSNR statistics (``aether_metrics`` or pure-NumPy fallback)."""
    p, g, eff_range = _to_float_images(pred, gt, data_range=peak)
    if p.ndim == 4:
        p = p[0]
        g = g[0]

    if use_native:
        native_res = native_compute_tiled_psnr(
            p,
            g,
            tile_size=tile_size,
            defect_threshold=defect_threshold,
            peak=eff_range,
        )
        if native_res is not None:
            return native_res

    h, w = int(p.shape[0]), int(p.shape[1])
    ts = max(1, int(tile_size))
    tile_vals: list[float] = []
    worst_x = 0
    worst_y = 0
    worst_psnr = float("inf")
    defect_count = 0
    for ty, y0 in enumerate(range(0, h, ts)):
        for tx, x0 in enumerate(range(0, w, ts)):
            patch_p = p[y0 : min(y0 + ts, h), x0 : min(x0 + ts, w)]
            patch_g = g[y0 : min(y0 + ts, h), x0 : min(x0 + ts, w)]
            mse = float(np.mean((patch_p - patch_g) ** 2))
            t_psnr = (
                100.0 if mse <= 1e-12 else float(10.0 * np.log10((eff_range * eff_range) / mse))
            )
            tile_vals.append(t_psnr)
            if t_psnr < defect_threshold:
                defect_count += 1
            if t_psnr < worst_psnr:
                worst_psnr = t_psnr
                worst_x = tx
                worst_y = ty
    global_val = psnr_db(p, g, data_range=eff_range)
    arr_vals = np.asarray(tile_vals or [global_val], dtype=np.float64)
    return {
        "tile_size": ts,
        "global_psnr": float(global_val),
        "worst_tile_psnr": float(worst_psnr if tile_vals else global_val),
        "p95_tile_psnr": float(np.percentile(arr_vals, 5)),
        "p99_tile_psnr": float(np.percentile(arr_vals, 1)),
        "defect_tile_count": defect_count,
        "worst_tile_x": worst_x,
        "worst_tile_y": worst_y,
    }


def error_heatmap(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    mode: str = "p99",
    amplification: float = 0.0,
    use_native: bool = True,
) -> np.ndarray:
    """Generate a ``(H, W, 3)`` float32 error heatmap (``aether_metrics`` or NumPy fallback)."""
    p, g, _ = _to_float_images(pred, gt)
    if p.ndim == 4:
        p = p[0]
        g = g[0]

    if use_native:
        native_hm = native_generate_heatmap(p, g, mode=mode, amplification=amplification)
        if native_hm is not None:
            return native_hm

    mag = np.mean(np.abs(p - g), axis=-1) if p.ndim == 3 else np.abs(p - g)
    scale = (
        float(amplification) if amplification > 0.0 else max(float(np.percentile(mag, 99)), 1e-6)
    )
    norm = np.clip(mag / scale, 0.0, 1.0).astype(np.float32)
    return np.stack([norm, norm * 0.4, 1.0 - norm], axis=-1).astype(np.float32)


def compare_hdr_frames(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    auto_hdr_peak: bool = True,
    custom_peak: float = 1.0,
    tile_size: int = 32,
    use_native: bool = True,
) -> dict[str, Any]:
    """Run HDR progressive frame comparison (``aether_metrics`` or fallback bundle)."""
    p, g, eff_range = _to_float_images(pred, gt, data_range=custom_peak)
    if p.ndim == 4:
        p = p[0]
        g = g[0]

    if use_native:
        native_res = native_compare_hdr_frames(
            p,
            g,
            auto_hdr_peak=auto_hdr_peak,
            custom_peak=eff_range,
            tile_size=tile_size,
        )
        if native_res is not None:
            return native_res

    peak_val = max(float(np.max(np.abs(g))), 1e-6) if auto_hdr_peak else float(eff_range)
    psnr_val = psnr_db(p, g, data_range=peak_val)
    ssim_val = ssim(p, g, data_range=peak_val)
    flip_val = flip_error(p, g, use_native=False)
    tiles = tiled_psnr(p, g, tile_size=tile_size, peak=peak_val, use_native=False)
    return {
        "psnr": float(psnr_val),
        "ssim": float(ssim_val),
        "flip_mean": float(flip_val),
        "worst_tile_psnr": float(tiles["worst_tile_psnr"]),
        "defect_tile_count": int(tiles["defect_tile_count"]),
    }
