"""ACEScg color science utilities — upstream-first with pure NumPy fallback.

When native bindings from ``@aether//color`` and ``@aether//metrics``
are available, all colour-space conversions and CIEDE2000 delegate to the
SIMD-accelerated implementation. Otherwise the module falls back to the
local pure-NumPy implementations without emitting runtime warnings.

See: https://github.com/sautille-stroke/synapse/issues/34
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "AP1_TO_SRGB",
    "SRGB_TO_AP1",
    "acescg_to_linear_srgb",
    "ciede2000_delta_e",
    "ciede2000_srgb_mean",
    "cielab_to_linear_srgb",
    "cielab_to_srgb",
    "linear_srgb_to_acescg",
    "linear_to_srgb",
    "ocio_color_transform",
    "reset_native_color_cache",
    "rgb_to_cielab",
    "rgb_to_lab",
    "soft_knee_bounded_forward_tonemap",
    "soft_knee_bounded_inverse_tonemap",
    "soft_knee_forward_tonemap",
    "soft_knee_inverse_tonemap",
    "soft_knee_tonemap",
    "srgb_to_linear",
    "tonemap_hdr_aces",
    "tonemap_khronos_pbr_neutral",
]

# ---------------------------------------------------------------------------
# Upstream native extension probe (@aether//color via aether_bridge)
# ---------------------------------------------------------------------------

from synapse.bridge.aether_bridge import (
    get_aether_cache_generation,
    has_aether_color,
    native_compute_ciede2000,
    native_khronos_pbr_neutral,
    native_linear_to_acescg,
    native_linear_to_srgb,
    native_srgb_to_linear,
    native_tonemap_image,
)

_HAS_NATIVE: bool | None = None  # lazy sentinel — probed on first use
_HAS_NATIVE_GEN: int = -1


def reset_native_color_cache() -> None:
    """Clear cached native color probe so tests can toggle ``aether_bridge`` cleanly."""
    global _HAS_NATIVE, _HAS_NATIVE_GEN
    _HAS_NATIVE = None
    _HAS_NATIVE_GEN = -1


def _has_native() -> bool:
    """Return True if aether native color bindings are available.

    Defers the probe to first call to avoid import-time side effects
    (§3.2 zero-hidden-global-state) and automatically invalidates when
    ``aether_bridge.reset_aether_cache()`` is called.
    """
    global _HAS_NATIVE, _HAS_NATIVE_GEN
    gen = get_aether_cache_generation()
    if _HAS_NATIVE is None or gen != _HAS_NATIVE_GEN:
        _HAS_NATIVE = has_aether_color()
        _HAS_NATIVE_GEN = gen
    return _HAS_NATIVE


def _warn_fallback() -> None:
    """Fallback notification helper (silent to avoid runtime warning noise)."""
    pass


# ===================================================================
#  Pure-NumPy fallback implementations
#  (preserved verbatim for environments without @aether//color native binding)
# ===================================================================

# --- sRGB ↔ Linear (IEC 61966-2-1 piecewise) ----------------------

_SRGB_THRESHOLD: float = 0.04045
_SRGB_LINEAR_SLOPE: float = 12.92
_SRGB_GAMMA: float = 2.4
_SRGB_A: float = 0.055


def _fallback_srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    s = np.asarray(srgb, dtype=np.float64)
    s_abs = np.abs(s)
    sign = np.sign(s)
    low = s_abs / _SRGB_LINEAR_SLOPE
    high = np.power(np.clip((s_abs + _SRGB_A) / (1.0 + _SRGB_A), 0.0, None), _SRGB_GAMMA)
    return sign * np.where(s_abs <= _SRGB_THRESHOLD, low, high)


def _fallback_linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    lin = np.asarray(linear, dtype=np.float64)
    lin_abs = np.abs(lin)
    sign = np.sign(lin)
    threshold_linear = _SRGB_THRESHOLD / _SRGB_LINEAR_SLOPE
    low = lin_abs * _SRGB_LINEAR_SLOPE
    high = (1.0 + _SRGB_A) * np.power(lin_abs, 1.0 / _SRGB_GAMMA) - _SRGB_A
    return sign * np.where(lin_abs <= threshold_linear, low, high)


# --- Linear sRGB ↔ ACEScg (Bradford D65→D60 AP1) ------------------

# sRGB linear (D65) → ACEScg (AP1, D60) — combined Bradford CAT matrix.
# Values aligned 1:1 with @aether//color kSrgbToAcesCg (color_space.cc:190-194).
_M_SRGB_TO_ACESCG: np.ndarray = np.array(
    [
        [0.6131178, 0.3395234, 0.0473588],
        [0.0701942, 0.9163545, 0.0134513],
        [0.0206155, 0.1095697, 0.8698148],
    ],
    dtype=np.float64,
)

_M_ACESCG_TO_SRGB: np.ndarray = np.linalg.inv(_M_SRGB_TO_ACESCG)

# Public colour-space transformation matrices
SRGB_TO_AP1: np.ndarray = _M_SRGB_TO_ACESCG
AP1_TO_SRGB: np.ndarray = _M_ACESCG_TO_SRGB


def _fallback_linear_srgb_to_acescg(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float64)
    return np.asarray(arr @ _M_SRGB_TO_ACESCG.T)


def _fallback_acescg_to_linear_srgb(acescg: np.ndarray) -> np.ndarray:
    arr = np.asarray(acescg, dtype=np.float64)
    return np.asarray(arr @ _M_ACESCG_TO_SRGB.T)


# --- Soft-knee inverse and forward tonemapping ---------------------

_SOFT_KNEE_THRESHOLD: float = 0.8
_SOFT_KNEE_QUAD_A: float = 1.0


def _fallback_soft_knee_inverse_tonemap(ldr_linear: np.ndarray) -> np.ndarray:
    """Strictly monotonically increasing C1 bijective inverse tonemap (no poles).

    Below ``t_knee`` (0.8): identity ``f(x) = x`` (preserves wide-gamut negatives).
    Above ``t_knee``: smooth C1 quadratic highlight expansion paired with exact
    analytic forward inverse::

        inverse: y = t + u + a * u^2                 (u = x - t >= 0, a = 1.0)
        forward: x = t + 2*v / (1 + sqrt(1 + 4*a*v)) (v = y - t >= 0)

    Properties:
    - f(t) = t, f'(t^-) = f'(t^+) = 1 (C1 continuous at knee)
    - No singularity / pole at x = 1.0 (maps 1.0 -> 1.04 instead of 200,000.8)
    - Exact algebraic bijection with ``soft_knee_forward_tonemap`` over all R
    - Strictly monotonically increasing and super-linear above knee
    """
    x = np.asarray(ldr_linear, dtype=np.float64)
    x = np.where(np.isfinite(x), x, 0.0)
    u = np.maximum(x - _SOFT_KNEE_THRESHOLD, 0.0)
    high = _SOFT_KNEE_THRESHOLD + u + _SOFT_KNEE_QUAD_A * (u * u)
    return np.asarray(np.where(x <= _SOFT_KNEE_THRESHOLD, x, high))


def _fallback_soft_knee_forward_tonemap(hdr_linear: np.ndarray) -> np.ndarray:
    """Strictly monotonic C1 bijective forward soft-knee tonemap.

    Exact algebraic inverse of ``_fallback_soft_knee_inverse_tonemap``.
    Below ``t_knee`` (0.8): identity ``f(y) = y`` (preserves negative gamut values).
    Above ``t_knee``: rationalized quadratic root::

        x = t + 2 * v / (1 + sqrt(1 + 4 * a * v))    (v = y - t >= 0, a = 1.0)

    Properties:
    - Exact bijection with ``soft_knee_inverse_tonemap`` over all R (error < 1e-12)
    - f(t) = t, f'(t) = 1 at knee (C1 continuous with identity)
    - Strictly monotonically increasing, smooth highlight compression
    """
    y = np.asarray(hdr_linear, dtype=np.float64)
    y = np.where(np.isfinite(y), y, 0.0)
    v = np.maximum(y - _SOFT_KNEE_THRESHOLD, 0.0)
    high = _SOFT_KNEE_THRESHOLD + (2.0 * v) / (1.0 + np.sqrt(1.0 + 4.0 * _SOFT_KNEE_QUAD_A * v))
    return np.asarray(np.where(y <= _SOFT_KNEE_THRESHOLD, y, high))


def soft_knee_bounded_forward_tonemap(
    hdr_linear: np.ndarray,
    *,
    knee: float = _SOFT_KNEE_THRESHOLD,
) -> np.ndarray:
    """Strictly [0, 1)-bounded C1 rational bijective forward soft-knee tonemap (R239-F08).

    Maps ``(-inf, +inf) -> (-inf, 1.0)`` with C1 continuity at ``t_knee``:
    - For ``y <= t_knee``: ``T_bounded(y) = y``
    - For ``y > t_knee``:  ``T_bounded(y) = 1 - (1 - t_knee)^2 / ((1 - t_knee) + (y - t_knee))``

    Guarantees ``T_bounded(t_knee) = t_knee``, ``T_bounded'(t_knee^-) = T_bounded'(t_knee^+) = 1``,
    and ``T_bounded(y) in (t_knee, 1.0)`` for all finite ``y > t_knee`` (zero [0, 1] hard clipping).
    """
    t = float(knee)
    if not (0.0 <= t < 1.0):
        raise ValueError(f"soft_knee_bounded_forward_tonemap requires 0 <= knee < 1, got {t}")
    y = np.asarray(hdr_linear, dtype=np.float64)
    y = np.where(np.isposinf(y), 1e12, np.where(np.isfinite(y), y, 0.0))
    headroom = 1.0 - t
    delta = np.maximum(y - t, 0.0)
    high = 1.0 - (headroom * headroom) / (headroom + delta)
    out = np.where(y <= t, y, high)
    return np.asarray(np.where(np.isposinf(hdr_linear), 1.0, out))


def soft_knee_bounded_inverse_tonemap(
    ldr_linear: np.ndarray,
    *,
    knee: float = _SOFT_KNEE_THRESHOLD,
    max_ldr: float = 1.0 - 1e-9,
) -> np.ndarray:
    """Exact algebraic C1 inverse of :func:`soft_knee_bounded_forward_tonemap` on ``(-inf, 1)``.

    For ``t_knee < x < 1``::

        T_bounded^{-1}(x) = t_knee + (1 - t_knee) * (x - t_knee) / (1 - x)
    """
    t = float(knee)
    if not (0.0 <= t < 1.0):
        raise ValueError(f"soft_knee_bounded_inverse_tonemap requires 0 <= knee < 1, got {t}")
    x = np.asarray(ldr_linear, dtype=np.float64)
    x = np.where(np.isposinf(x), float(max_ldr), np.where(np.isfinite(x), x, 0.0))
    x_clamped = np.minimum(x, float(max_ldr))
    headroom = 1.0 - t
    u = np.maximum(x_clamped - t, 0.0)
    high = t + (headroom * u) / np.maximum(1.0 - x_clamped, 1e-12)
    return np.asarray(np.where(x_clamped <= t, x_clamped, high))


# --- CIE Lab and CIEDE2000 -----------------------------------------

# FP64-exact IEC 61966-2-1 sRGB -> CIE XYZ (D65) matching @aether//color kSrgbToXyz.
_M_SRGB_TO_XYZ: np.ndarray = np.array(
    [
        [0.412390799, 0.357584339, 0.180480788],
        [0.212639006, 0.715168679, 0.072192315],
        [0.019330819, 0.119194780, 0.950532152],
    ],
    dtype=np.float64,
)

# Exact D65 reference white point matching kSrgbToXyz * (1, 1, 1).
_D65_X: float = 0.950455927
_D65_Y: float = 1.000000000
_D65_Z: float = 1.089057751

_LAB_DELTA: float = 6.0 / 29.0
_LAB_DELTA_SQ: float = _LAB_DELTA**2
_LAB_DELTA_CU: float = _LAB_DELTA**3


def _lab_f(t: np.ndarray) -> np.ndarray:
    """CIE Lab forward nonlinearity."""
    t_clipped = np.clip(t, 0.0, None)
    return np.asarray(
        np.where(
            t_clipped > _LAB_DELTA_CU,
            np.cbrt(t_clipped),
            t_clipped / (3.0 * _LAB_DELTA_SQ) + 4.0 / 29.0,
        )
    )


def _fallback_rgb_to_cielab(rgb_linear: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb_linear, dtype=np.float64)
    xyz = arr @ _M_SRGB_TO_XYZ.T
    xn = xyz[..., 0] / _D65_X
    yn = xyz[..., 1] / _D65_Y
    zn = xyz[..., 2] / _D65_Z
    fx = _lab_f(xn)
    fy = _lab_f(yn)
    fz = _lab_f(zn)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1)


_M_XYZ_TO_SRGB: np.ndarray = np.linalg.inv(_M_SRGB_TO_XYZ)


def _fallback_cielab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIE L*a*b* back to linear sRGB [0, 1]."""
    arr = np.asarray(lab, dtype=np.float64)
    L, a, b = arr[..., 0], arr[..., 1], arr[..., 2]

    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0

    x = np.where(fx > _LAB_DELTA, fx**3, 3.0 * _LAB_DELTA_SQ * (fx - 4.0 / 29.0)) * _D65_X
    y = np.where(fy > _LAB_DELTA, fy**3, 3.0 * _LAB_DELTA_SQ * (fy - 4.0 / 29.0)) * _D65_Y
    z = np.where(fz > _LAB_DELTA, fz**3, 3.0 * _LAB_DELTA_SQ * (fz - 4.0 / 29.0)) * _D65_Z

    xyz = np.stack([x, y, z], axis=-1)
    linear_rgb = xyz @ _M_XYZ_TO_SRGB.T
    return np.asarray(np.clip(linear_rgb, 0.0, None))


def _fallback_ciede2000_delta_e(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Full CIEDE2000 ΔE₀₀ including S_L, S_C, S_H weighting and R_T."""
    lab1 = np.asarray(lab1, dtype=np.float64)
    lab2 = np.asarray(lab2, dtype=np.float64)

    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1_ab = np.sqrt(a1**2 + b1**2)
    C2_ab = np.sqrt(a2**2 + b2**2)
    C_ab_mean = (C1_ab + C2_ab) / 2.0

    C_ab_mean_7 = C_ab_mean**7
    _25_7 = 25.0**7
    G = 0.5 * (1.0 - np.sqrt(C_ab_mean_7 / (C_ab_mean_7 + _25_7)))

    a1_prime = a1 * (1.0 + G)
    a2_prime = a2 * (1.0 + G)

    C1_prime = np.sqrt(a1_prime**2 + b1**2)
    C2_prime = np.sqrt(a2_prime**2 + b2**2)

    h1_prime = np.degrees(np.arctan2(b1, a1_prime)) % 360.0
    h2_prime = np.degrees(np.arctan2(b2, a2_prime)) % 360.0

    dL_prime = L2 - L1
    dC_prime = C2_prime - C1_prime

    dh_prime = np.zeros_like(h1_prime)
    product_C = C1_prime * C2_prime

    mask_zero = product_C == 0
    diff_h = h2_prime - h1_prime

    mask_le = np.abs(diff_h) <= 180.0
    mask_gt_pos = diff_h > 180.0
    mask_gt_neg = diff_h < -180.0

    dh_prime = np.where(mask_zero, 0.0, dh_prime)
    dh_prime = np.where(~mask_zero & mask_le, diff_h, dh_prime)
    dh_prime = np.where(~mask_zero & mask_gt_pos, diff_h - 360.0, dh_prime)
    dh_prime = np.where(~mask_zero & mask_gt_neg, diff_h + 360.0, dh_prime)

    dH_prime = 2.0 * np.sqrt(product_C) * np.sin(np.radians(dh_prime / 2.0))

    L_prime_mean = (L1 + L2) / 2.0
    C_prime_mean = (C1_prime + C2_prime) / 2.0

    h_prime_sum = h1_prime + h2_prime
    h_prime_abs_diff = np.abs(h1_prime - h2_prime)

    h_prime_mean = np.zeros_like(h1_prime)
    h_prime_mean = np.where(mask_zero, h_prime_sum, h_prime_mean)
    h_prime_mean = np.where(
        ~mask_zero & (h_prime_abs_diff <= 180.0),
        h_prime_sum / 2.0,
        h_prime_mean,
    )
    h_prime_mean = np.where(
        ~mask_zero & (h_prime_abs_diff > 180.0) & (h_prime_sum < 360.0),
        (h_prime_sum + 360.0) / 2.0,
        h_prime_mean,
    )
    h_prime_mean = np.where(
        ~mask_zero & (h_prime_abs_diff > 180.0) & (h_prime_sum >= 360.0),
        (h_prime_sum - 360.0) / 2.0,
        h_prime_mean,
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_prime_mean - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_prime_mean))
        + 0.32 * np.cos(np.radians(3.0 * h_prime_mean + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_prime_mean - 63.0))
    )

    L_prime_mean_50_sq = (L_prime_mean - 50.0) ** 2
    S_L = 1.0 + 0.015 * L_prime_mean_50_sq / np.sqrt(20.0 + L_prime_mean_50_sq)
    S_C = 1.0 + 0.045 * C_prime_mean
    S_H = 1.0 + 0.015 * C_prime_mean * T

    C_prime_mean_7 = C_prime_mean**7
    R_C = 2.0 * np.sqrt(C_prime_mean_7 / (C_prime_mean_7 + _25_7))
    d_theta = 30.0 * np.exp(-(((h_prime_mean - 275.0) / 25.0) ** 2))
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

    term_L = dL_prime / S_L
    term_C = dC_prime / S_C
    term_H = dH_prime / S_H

    dE = np.sqrt(np.maximum(term_L**2 + term_C**2 + term_H**2 + R_T * term_C * term_H, 0.0))
    return np.asarray(dE)


# ===================================================================
#  Public API — delegates to native when available
# ===================================================================


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB values to linear RGB using IEC 61966-2-1 piecewise.

    Args:
        srgb: Input array in [0, 1] sRGB space.

    Returns:
        Linear RGB array with the same shape.
    """
    if _has_native():
        native_res = native_srgb_to_linear(srgb)
        if native_res is not None:
            return native_res
    _warn_fallback()
    return _fallback_srgb_to_linear(srgb)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Convert linear RGB to sRGB using IEC 61966-2-1 piecewise inverse.

    Args:
        linear: Input array in linear space.

    Returns:
        sRGB array with the same shape.
    """
    if _has_native():
        native_res = native_linear_to_srgb(linear)
        if native_res is not None:
            return native_res
    _warn_fallback()
    return _fallback_linear_to_srgb(linear)


def linear_srgb_to_acescg(rgb: np.ndarray) -> np.ndarray:
    """Convert linear sRGB (D65 Rec.709) to ACEScg (D60 AP1).

    Args:
        rgb: Linear sRGB array with shape (..., 3).

    Returns:
        ACEScg array with the same shape.
    """
    if _has_native():
        native_res = native_linear_to_acescg(rgb)
        if native_res is not None:
            return native_res
    return _fallback_linear_srgb_to_acescg(rgb)


def acescg_to_linear_srgb(acescg: np.ndarray) -> np.ndarray:
    """Convert ACEScg (D60 AP1) to linear sRGB (D65 Rec.709).

    Uses the exact double-precision inverse of ``SRGB_TO_AP1`` so
    ``linear_srgb_to_acescg -> acescg_to_linear_srgb`` preserves ``< 1e-6`` roundtrip
    accuracy (``aether::color::kAcesCgToSrgb`` alone has ~1.4e-4 quantization drift,
    available explicitly via :func:`synapse.bridge.native_acescg_to_linear`).

    Args:
        acescg: ACEScg array with shape (..., 3).

    Returns:
        Linear sRGB array with the same shape.
    """
    return _fallback_acescg_to_linear_srgb(acescg)


def soft_knee_inverse_tonemap(ldr_linear: np.ndarray) -> np.ndarray:
    """Apply soft-knee inverse tonemapping — strictly monotonically increasing.

    - When L <= 0.8: output = L (identity)
    - When L > 0.8: output = 0.8 + (L-0.8) + (L-0.8)^2  (super-linear)
    - C1 continuous at L = 0.8, strictly monotonic, no NaN/Inf.

    Args:
        ldr_linear: Input linear values. Any shape.

    Returns:
        Inverse-tonemapped array, same shape. Strictly monotonically
        increasing for highlight recovery.
    """
    # soft_knee_inverse_tonemap has no direct upstream equivalent — always
    # use the local implementation.  No deprecation warning needed.
    return _fallback_soft_knee_inverse_tonemap(ldr_linear)


def soft_knee_forward_tonemap(hdr_linear: np.ndarray) -> np.ndarray:
    """Apply ``video_legacy`` unbounded quadratic soft-knee forward tonemapping.

    .. note::
       Kept for backward compatibility with ``video_legacy`` adapters and historical
       cross-repo parity tests. New ACEScg 3D/PBR code MUST use the canonical ``[0, 1)``
       bounded rational bijection :func:`soft_knee_bounded_forward_tonemap` (``R239-F08``).

    - When L <= 0.8: output = L (identity)
    - When L > 0.8: solves a*u^2 + u - (L-0.8) = 0 for u = x - 0.8
    - C1 continuous at L = 0.8, strictly monotonic, no NaN/Inf.

    Args:
        hdr_linear: Input linear HDR values. Any shape.

    Returns:
        Forward-tonemapped array, same shape, compressed into display range.
    """
    return _fallback_soft_knee_forward_tonemap(hdr_linear)


soft_knee_tonemap = soft_knee_forward_tonemap


def rgb_to_cielab(rgb_linear: np.ndarray) -> np.ndarray:
    """Convert linear RGB (D65) to CIE L*a*b*.

    Args:
        rgb_linear: Linear sRGB array with shape (..., 3).

    Returns:
        CIE Lab array with shape (..., 3) where channels are [L, a, b].
    """
    return _fallback_rgb_to_cielab(rgb_linear)


def rgb_to_lab(rgb: np.ndarray, is_linear: bool = False) -> np.ndarray:
    """Convert RGB to CIE L*a*b*, accepting either linear or non-linear sRGB.

    Args:
        rgb: Color array, values in [0, 1], shape (..., 3).
        is_linear: If True, input is already linear (skips sRGB expansion).

    Returns:
        CIE Lab array with shape (..., 3) where channels are [L, a, b].
    """
    lin = np.asarray(rgb, dtype=np.float64) if is_linear else srgb_to_linear(rgb)
    return rgb_to_cielab(lin)


def cielab_to_linear_srgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIE L*a*b* (D65) back to linear sRGB.

    Args:
        lab: CIE Lab array with shape (..., 3) where channels are [L, a, b].

    Returns:
        Linear sRGB array with shape (..., 3).
    """
    return _fallback_cielab_to_rgb(lab)


def cielab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIE L*a*b* (D65) back to non-linear sRGB [0, 1].

    Args:
        lab: CIE Lab array with shape (..., 3) where channels are [L, a, b].

    Returns:
        sRGB array in [0, 1] with shape (..., 3).
    """
    linear = cielab_to_linear_srgb(lab)
    srgb = linear_to_srgb(linear)
    return np.asarray(np.clip(srgb, 0.0, 1.0))


def ciede2000_delta_e(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Compute CIEDE2000 colour difference ΔE₀₀ from CIE Lab inputs.

    Full implementation including S_L, S_C, S_H weighting and the
    blue-region R_T rotation term.

    Args:
        lab1: First CIE Lab array with shape (..., 3).
        lab2: Second CIE Lab array with shape (..., 3).

    Returns:
        ΔE₀₀ array with shape (...).
    """
    return _fallback_ciede2000_delta_e(lab1, lab2)


def ciede2000_srgb_mean(pred_srgb: np.ndarray, gt_srgb: np.ndarray) -> float:
    """Compute mean CIEDE2000 ΔE₀₀ between two ``(H, W, 3)`` sRGB images.

    Delegates to ``aether_bridge.native_compute_ciede2000`` when ``@aether//metrics``
    is available and falls back to exact pure-NumPy Sharma 2005 Lab ΔE₀₀ otherwise.
    """
    native_val = native_compute_ciede2000(pred_srgb, gt_srgb)
    if native_val is not None:
        return float(native_val)
    lab1 = rgb_to_lab(np.asarray(pred_srgb, dtype=np.float64), is_linear=False)
    lab2 = rgb_to_lab(np.asarray(gt_srgb, dtype=np.float64), is_linear=False)
    return float(np.mean(_fallback_ciede2000_delta_e(lab1, lab2)))


def tonemap_khronos_pbr_neutral(hdr_rgb: np.ndarray, *, exposure: float = 1.0) -> np.ndarray:
    """Tone-map linear HDR RGB using Khronos PBR Neutral (2024) via ``aether-py`` or NumPy."""
    if _has_native():
        native_out = native_khronos_pbr_neutral(hdr_rgb, exposure=exposure)
        if native_out is not None:
            return native_out
    c = np.maximum(np.asarray(hdr_rgb, dtype=np.float64) * float(exposure), 0.0)
    start_compression = 0.8 - 0.04
    desaturation = 0.15
    x = np.min(c, axis=-1, keepdims=True)
    offset = np.where(x < 0.08, x - 6.25 * x * x, 0.04)
    c = np.maximum(c - offset, 0.0)
    peak = np.max(c, axis=-1, keepdims=True)
    d = 1.0 - start_compression
    new_peak = 1.0 - (d * d) / np.maximum(peak + d - start_compression, 1e-8)
    scale = np.where(peak > 1e-8, new_peak / np.maximum(peak, 1e-8), 1.0)
    compressed = c * scale
    g = 1.0 - 1.0 / (desaturation * np.maximum(peak - new_peak, 0.0) + 1.0)
    desat = compressed + (new_peak - compressed) * g
    out = np.where(peak < start_compression, c, desat)
    result: np.ndarray = np.clip(out, 0.0, 1.0).astype(np.float32)
    return result


def tonemap_hdr_aces(
    hdr_rgb: np.ndarray,
    *,
    mode: str = "aces_narkowicz",
    white_point: float = 4.0,
    exposure: float = 2.0,
) -> np.ndarray:
    """Tone-map HDR linear RGB via ``aether_metrics.color.tonemap_image`` or ACES fitted curve."""
    if _has_native():
        native_out = native_tonemap_image(
            hdr_rgb,
            mode=mode,
            white_point=white_point,
            exposure=exposure,
        )
        if native_out is not None:
            return native_out

    # Pure-NumPy Narkowicz ACES fitted curve fallback
    x = np.maximum(np.asarray(hdr_rgb, dtype=np.float64), 0.0) * float(exposure)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    return mapped.astype(np.float32)


def ocio_color_transform(
    image: np.ndarray,
    src: str,
    dst: str,
    *,
    config_path: str | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Delegate OpenColorIO LUT / colorspace transform to ``synapse.bridge.caelum_bridge``."""
    from synapse.bridge.caelum_bridge import apply_ocio_transform

    return apply_ocio_transform(
        image,
        src,
        dst,
        config_path=config_path,
        strict=strict,
    )
