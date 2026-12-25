"""Exact IEC 61966-2-1 sRGB EOTF/OETF and Rec.709 luminance helpers (RFC 0159).

Tier-0 pure stdlib + NumPy SSOT so all Synapse tiers (``metrics``, ``style``,
``recon``, ``composite``, ``reverse``, ``bench``) and ``dervgen_serving`` share
one canonical IEC 61966-2-1 implementation with zero duplication or DAG cycles.
"""

from __future__ import annotations

import numpy as np

SRGB_EOTF_THRESHOLD: float = 0.04045
SRGB_OETF_THRESHOLD: float = 0.0031308
SRGB_LINEAR_SLOPE: float = 12.92
SRGB_GAMMA: float = 2.4
SRGB_A: float = 0.055
REC709_LUMA_WEIGHTS: tuple[float, float, float] = (0.2126, 0.7152, 0.0722)


def srgb_to_linear_scalar(value: float) -> float:
    """Convert a single sRGB channel sample to linear light via IEC 61966-2-1 EOTF."""
    mag = abs(float(value))
    if mag <= SRGB_EOTF_THRESHOLD:
        lin = mag / SRGB_LINEAR_SLOPE
    else:
        lin = ((mag + SRGB_A) / (1.0 + SRGB_A)) ** SRGB_GAMMA
    return -lin if value < 0.0 else lin


def linear_to_srgb_scalar(value: float) -> float:
    """Convert a single linear-light sample to sRGB via IEC 61966-2-1 OETF."""
    mag = abs(float(value))
    if mag <= SRGB_OETF_THRESHOLD:
        enc = mag * SRGB_LINEAR_SLOPE
    else:
        enc = (1.0 + SRGB_A) * (mag ** (1.0 / SRGB_GAMMA)) - SRGB_A
    return -enc if value < 0.0 else enc


_SRGB_U8_TO_LINEAR_LUT: tuple[float, ...] = tuple(
    srgb_to_linear_scalar(i / 255.0) for i in range(256)
)


def srgb_u8_rec709_luminance_scalar(r: int, g: int, b: int) -> float:
    """Compute linear Rec.709 luminance from raw sRGB uint8 RGB channel bytes."""
    lr = _SRGB_U8_TO_LINEAR_LUT[0 if r < 0 else (255 if r > 255 else r)]
    lg = _SRGB_U8_TO_LINEAR_LUT[0 if g < 0 else (255 if g > 255 else g)]
    lb = _SRGB_U8_TO_LINEAR_LUT[0 if b < 0 else (255 if b > 255 else b)]
    return REC709_LUMA_WEIGHTS[0] * lr + REC709_LUMA_WEIGHTS[1] * lg + REC709_LUMA_WEIGHTS[2] * lb


def srgb_to_linear(arr: np.ndarray) -> np.ndarray:
    """Convert sRGB array to linear light via exact IEC 61966-2-1 EOTF (odd-symmetric)."""
    s = np.asarray(arr, dtype=np.float64)
    s_abs = np.abs(s)
    sign = np.sign(s)
    low = s_abs / SRGB_LINEAR_SLOPE
    high = np.power(np.clip((s_abs + SRGB_A) / (1.0 + SRGB_A), 0.0, None), SRGB_GAMMA)
    return np.asarray(sign * np.where(s_abs <= SRGB_EOTF_THRESHOLD, low, high), dtype=np.float64)


def linear_to_srgb(arr: np.ndarray) -> np.ndarray:
    """Convert linear-light array to sRGB via exact IEC 61966-2-1 OETF (odd-symmetric)."""
    lin = np.asarray(arr, dtype=np.float64)
    lin_abs = np.abs(lin)
    sign = np.sign(lin)
    low = lin_abs * SRGB_LINEAR_SLOPE
    high = (1.0 + SRGB_A) * np.power(lin_abs, 1.0 / SRGB_GAMMA) - SRGB_A
    return np.asarray(sign * np.where(lin_abs <= SRGB_OETF_THRESHOLD, low, high), dtype=np.float64)


def linear_rgb_to_rec709_luminance(rgb_linear: np.ndarray) -> np.ndarray:
    """Compute Rec.709 luminance ``0.2126 R + 0.7152 G + 0.0722 B`` on already-linear RGB."""
    lin = np.asarray(rgb_linear, dtype=np.float64)
    return np.asarray(
        REC709_LUMA_WEIGHTS[0] * lin[..., 0]
        + REC709_LUMA_WEIGHTS[1] * lin[..., 1]
        + REC709_LUMA_WEIGHTS[2] * lin[..., 2],
        dtype=np.float64,
    )


def srgb_to_rec709_luminance(rgb_srgb01: np.ndarray) -> np.ndarray:
    """Linearize normalized sRGB ``[0, 1]`` RGB via IEC 61966-2-1 EOTF and compute Rec.709 luminance."""
    lin = srgb_to_linear(np.clip(np.asarray(rgb_srgb01, dtype=np.float64), 0.0, 1.0))
    return linear_rgb_to_rec709_luminance(lin)


__all__ = [
    "REC709_LUMA_WEIGHTS",
    "SRGB_A",
    "SRGB_EOTF_THRESHOLD",
    "SRGB_GAMMA",
    "SRGB_LINEAR_SLOPE",
    "SRGB_OETF_THRESHOLD",
    "linear_rgb_to_rec709_luminance",
    "linear_to_srgb",
    "linear_to_srgb_scalar",
    "srgb_to_linear",
    "srgb_to_linear_scalar",
    "srgb_to_rec709_luminance",
    "srgb_u8_rec709_luminance_scalar",
]
