# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""2D Thin-Plate Spline (TPS) dual-pose landmark registration (SYN-RFC-0079 PR-SW04).

Pure-NumPy solver aligning flexed-pose macro detail plates (e.g. cupped palm / fist
dorsal hand with 21 anatomical landmarks) onto neutral-pose UV coordinates so pixel-wise
normal & cavity deltas can be extracted without geometric drift.
"""

from __future__ import annotations

import numpy as np


def _tps_kernel(r2: np.ndarray) -> np.ndarray:
    """Thin-plate spline radial basis function ``U(r) = r^2 * log(r^2)``."""
    safe = np.maximum(r2, 1e-12)
    return np.where(r2 > 1e-12, r2 * np.log(safe), 0.0)


def fit_tps_2d(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    *,
    regularization: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 2D Thin-Plate Spline mapping ``src_pts (N, 2) -> dst_pts (N, 2)``.

    Returns ``(weights_x, weights_y)``, each of shape ``(N + 3,)`` containing ``N`` RBF
    coefficients followed by affine terms ``[1, x, y]``.
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.ndim != 2 or src.shape[1] != 2 or dst.shape != src.shape:
        raise ValueError(
            f"Expected matching (N, 2) landmark arrays, got {src.shape} vs {dst.shape}."
        )
    n = src.shape[0]
    if n < 3:
        raise ValueError(f"TPS registration requires at least 3 landmarks, got {n}.")

    diff = src[:, None, :] - src[None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    k_mat = _tps_kernel(r2) + np.eye(n, dtype=np.float64) * float(regularization)

    p_mat = np.concatenate([np.ones((n, 1), dtype=np.float64), src], axis=1)
    lhs = np.zeros((n + 3, n + 3), dtype=np.float64)
    lhs[:n, :n] = k_mat
    lhs[:n, n:] = p_mat
    lhs[n:, :n] = p_mat.T

    rhs_x = np.zeros(n + 3, dtype=np.float64)
    rhs_y = np.zeros(n + 3, dtype=np.float64)
    rhs_x[:n] = dst[:, 0]
    rhs_y[:n] = dst[:, 1]

    # Least-squares fallback handles near-collinear anatomical landmarks cleanly.
    wx, _, _, _ = np.linalg.lstsq(lhs, rhs_x, rcond=None)
    wy, _, _, _ = np.linalg.lstsq(lhs, rhs_y, rcond=None)
    return wx, wy


def eval_tps_2d(
    query_pts: np.ndarray,
    ctrl_pts: np.ndarray,
    wx: np.ndarray,
    wy: np.ndarray,
) -> np.ndarray:
    """Evaluate fitted 2D TPS at ``query_pts (M, 2)``."""
    q = np.asarray(query_pts, dtype=np.float64)
    c = np.asarray(ctrl_pts, dtype=np.float64)
    n = c.shape[0]

    diff = q[:, None, :] - c[None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    k_eval = _tps_kernel(r2)

    out_x = k_eval @ wx[:n] + wx[n] + wx[n + 1] * q[:, 0] + wx[n + 2] * q[:, 1]
    out_y = k_eval @ wy[:n] + wy[n] + wy[n + 1] * q[:, 0] + wy[n + 2] * q[:, 1]
    return np.stack([out_x, out_y], axis=-1)


def warp_image_tps(
    flexed_image: np.ndarray,
    neutral_landmarks_norm: np.ndarray,
    flexed_landmarks_norm: np.ndarray,
    *,
    regularization: float = 1e-3,
) -> np.ndarray:
    """Warp ``flexed_image (H, W, C)`` into neutral plate UV coordinates via inverse TPS.

    Landmarks are normalized ``(u, v) in [0, 1]^2``. Uses bilinear resampling with edge clamping.
    """
    img = np.asarray(flexed_image, dtype=np.float32)
    if img.ndim == 2:
        img = img[..., None]
        squeeze = True
    elif img.ndim == 3:
        squeeze = False
    else:
        raise ValueError(f"Expected 2D or 3D image, got shape {img.shape}.")

    h, w, c = img.shape
    neu = np.asarray(neutral_landmarks_norm, dtype=np.float64)
    flx = np.asarray(flexed_landmarks_norm, dtype=np.float64)
    wx, wy = fit_tps_2d(neu, flx, regularization=regularization)

    # Evaluate TPS on a 1/4-res coarse grid when image is large, then upsample mapping
    # linearly so 1K/2K plates stay fast in pure NumPy.
    step = 4 if max(h, w) >= 256 else 1
    gh = (h + step - 1) // step + 1
    gw = (w + step - 1) // step + 1
    u_coarse = np.linspace(0.0, 1.0, gw, dtype=np.float64)
    v_coarse = np.linspace(0.0, 1.0, gh, dtype=np.float64)
    uu_c, vv_c = np.meshgrid(u_coarse, v_coarse)
    mapped_c = eval_tps_2d(np.stack([uu_c.ravel(), vv_c.ravel()], axis=-1), neu, wx, wy).reshape(
        gh, gw, 2
    )

    if step > 1:
        y_idx = np.linspace(0.0, gh - 1.0, h, dtype=np.float64)
        x_idx = np.linspace(0.0, gw - 1.0, w, dtype=np.float64)
        y0 = np.floor(y_idx).astype(np.int64)
        x0 = np.floor(x_idx).astype(np.int64)
        y1 = np.minimum(y0 + 1, gh - 1)
        x1 = np.minimum(x0 + 1, gw - 1)
        wy_f = (y_idx - y0)[:, None, None]
        wx_f = (x_idx - x0)[None, :, None]
        top = mapped_c[y0][:, x0] * (1.0 - wx_f) + mapped_c[y0][:, x1] * wx_f
        bot = mapped_c[y1][:, x0] * (1.0 - wx_f) + mapped_c[y1][:, x1] * wx_f
        mapped = top * (1.0 - wy_f) + bot * wy_f
    else:
        mapped = mapped_c[:h, :w]

    sx = np.clip(mapped[..., 0] * (w - 1), 0.0, float(w - 1))
    sy = np.clip(mapped[..., 1] * (h - 1), 0.0, float(h - 1))
    x0 = np.floor(sx).astype(np.int64)
    y0 = np.floor(sy).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (sx - x0)[..., None].astype(np.float32)
    fy = (sy - y0)[..., None].astype(np.float32)

    warped = (
        img[y0, x0] * (1.0 - fx) * (1.0 - fy)
        + img[y0, x1] * fx * (1.0 - fy)
        + img[y1, x0] * (1.0 - fx) * fy
        + img[y1, x1] * fx * fy
    )
    warped = np.asarray(warped, dtype=np.float32)
    return warped[..., 0] if squeeze else warped.reshape(h, w, c)
