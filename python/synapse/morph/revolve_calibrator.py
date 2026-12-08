# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Phase 1/2-A Roll-Corrected Dual-Ellipse Perspective Calibrator & Unbiased 1D Profile Extractor.

Implements ``DESIGN-0124-01 §2`` and ``REVIEW-2026-12-08-RFC0124 (R124-05)`` in pure NumPy
(zero SciPy/OpenCV runtime requirement):
1. Weighted RANSAC contour-midpoint linear fit -> recover ``roll_rad`` and derotate mask.
2. Dual-ellipse ``(y_rim, a_rim, b_rim)`` & ``(y_base, a_base, b_base)`` elevation sign
   disambiguation (``b_base/a_base > b_rim/a_rim`` for looking down).
3. Levenberg-Marquardt joint perspective solver for ``(elevation_deg, distance_ratio, fov_deg)``
   with ``single_ellipse_prior`` fallback when only one ellipse is visible.
4. Closed-form perspective back-projection extracting unbiased 64-sample ``r_true(y_norm)``
   and 5 glassware landmark heights (``base``, ``stem_bottom``, ``stem_top``, ``max_belly``, ``rim``).
5. ``NEG-124-01`` guard rejecting uncalibrated raw-RGB-to-geometry bypasses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from synapse.morph.schemas import (
    EXIT_CONTRACT_OR_SPDX_VIOLATION,
    OmniMorphExitError,
)

__all__ = [
    "DEFAULT_PROFILE_SAMPLES",
    "CalibMode",
    "DualEllipseRevolveCalibrator",
    "EllipseObservation",
    "RevolveCalibrationResult",
    "assert_calibrated_revolve_input",
    "derotate_mask",
    "estimate_roll_ransac",
    "extract_5_landmarks",
    "project_horizontal_circle_ellipse",
    "render_synthetic_revolve_mask",
]

CalibMode = Literal["dual_ellipse", "single_ellipse_prior"]
DEFAULT_PROFILE_SAMPLES: int = 64


@dataclass(frozen=True)
class EllipseObservation:
    """2D projected ellipse observation of a horizontal circular cross-section (pixel units)."""

    y_center_px: float
    semi_major_a_px: float
    semi_minor_b_px: float
    inner_arc_visible: bool = True

    @property
    def aspect_ratio(self) -> float:
        return float(self.semi_minor_b_px) / max(float(self.semi_major_a_px), 1e-6)


@dataclass(frozen=True)
class RevolveCalibrationResult:
    """Calibrated perspective camera parameters and unbiased 1D radial profile ``r_true(y)``."""

    roll_rad: float
    roll_deg: float
    elevation_deg: float
    distance_ratio: float
    fov_deg: float
    y_center_norm: float
    r_rim: float
    r_base: float
    calib_mode: CalibMode
    reprojection_residual_px: float
    profile_y_norm: NDArray[np.float64]
    profile_r_true: NDArray[np.float64]
    landmarks: dict[str, float]
    is_calibrated: bool = True


def assert_calibrated_revolve_input(
    calibration: RevolveCalibrationResult | None,
    *,
    foreground_mask_provided: bool,
) -> None:
    """Enforce ``NEG-124-01``: reject uncalibrated raw-RGB-to-geometry bypasses (ExitCode 10)."""
    if not foreground_mask_provided or calibration is None or not calibration.is_calibrated:
        raise OmniMorphExitError(
            "NEG-124-01 violation: uncalibrated raw RGB cannot drive axisymmetric geometry morphing.",
            exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
            diagnostics={
                "rule_id": "NEG-124-01",
                "foreground_mask_provided": bool(foreground_mask_provided),
                "has_calibration": calibration is not None,
                "is_calibrated": bool(calibration.is_calibrated)
                if calibration is not None
                else False,
            },
            agent_fix_hint=(
                "Run foreground segmentation (SAM2 SPI) and DualEllipseRevolveCalibrator before "
                "extracting 1D radial profiles or driving profile_warp."
            ),
        )


def _focal_px_from_fov(image_height: int, fov_deg: float) -> float:
    half_rad = math.radians(max(5.0, min(140.0, float(fov_deg))) * 0.5)
    return 0.5 * float(image_height) / max(math.tan(half_rad), 1e-6)


def project_horizontal_circle_ellipse(
    y_norm: float,
    radius: float,
    *,
    elevation_deg: float,
    distance_ratio: float,
    fov_deg: float,
    image_height: int,
    y_center_norm: float = 0.5,
    principal_cy: float | None = None,
) -> EllipseObservation:
    """Exact pinhole projection of a horizontal circle ``(r cos phi, y, r sin phi)``.

    Uses object height ``H = 1.0`` (``y_norm in [0, 1]``), camera at
    ``(0, y_c + d*sin(theta), d*cos(theta))`` looking at ``(0, y_c, 0)``.
    Positive ``elevation_deg`` means camera is above the object looking down.
    """
    cy = 0.5 * float(image_height) if principal_cy is None else float(principal_cy)
    f_px = _focal_px_from_fov(image_height, fov_deg)
    theta = math.radians(elevation_deg)
    st = math.sin(theta)
    ct = math.cos(theta)
    d = max(float(distance_ratio), 1.05)
    r = max(float(radius), 1e-5)
    dy = float(y_norm) - float(y_center_norm)

    z0 = max(d - dy * st, r * abs(ct) + 1e-4)
    denom = max(z0 * z0 - (r * ct) ** 2, 1e-8)

    a_n = r / math.sqrt(denom)
    y_n_ctr = (dy * z0 * ct - (r * r) * st * ct) / denom
    b_n = r * abs(d * st - dy) / denom

    v_ctr = cy - f_px * y_n_ctr
    inner_visible = (d * st - dy) > 0.0
    return EllipseObservation(
        y_center_px=float(v_ctr),
        semi_major_a_px=float(f_px * a_n),
        semi_minor_b_px=float(f_px * b_n),
        inner_arc_visible=inner_visible,
    )


def estimate_roll_ransac(
    mask: NDArray[Any],
    *,
    num_trials: int = 128,
    inlier_thresh_px: float = 1.5,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Recover camera roll angle ``roll_rad`` via weighted RANSAC on silhouette row midpoints.

    Returns ``(roll_rad, slope_dx_dv, intercept_cx)`` where ``x_mid(v) = slope * v + intercept``
    and clockwise image roll is ``roll_rad = -arctan(slope)``.
    """
    m = np.asarray(mask, dtype=np.float64) > 0.5
    h, _w = m.shape
    vs: list[float] = []
    xms: list[float] = []
    weights: list[float] = []

    for v in range(h):
        xs = np.flatnonzero(m[v])
        if xs.size >= 3:
            xl = float(xs[0])
            xr = float(xs[-1])
            width = xr - xl
            vs.append(float(v))
            xms.append(0.5 * (xl + xr))
            # Prefer cleaner, wider cross-sections with sqrt damping so wide bowls don't dominate stem
            weights.append(math.sqrt(max(width, 1.0)))

    if len(vs) < 4:
        return 0.0, 0.0, 0.5 * float(m.shape[1])

    v_arr = np.asarray(vs, dtype=np.float64)
    xm_arr = np.asarray(xms, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    n = v_arr.size

    # Trim extreme 5% top/bottom cap rows that may be slightly noisy under discrete rasterization
    trim = max(1, int(0.05 * n))
    if n - 2 * trim >= 6:
        v_fit = v_arr[trim:-trim]
        xm_fit = xm_arr[trim:-trim]
        w_fit = w_arr[trim:-trim]
    else:
        v_fit, xm_fit, w_fit = v_arr, xm_arr, w_arr

    nf = v_fit.size
    rng = np.random.default_rng(seed)
    best_score = -1.0
    best_inliers = np.ones(nf, dtype=bool)
    min_sep = max(2.0, 0.15 * float(v_fit[-1] - v_fit[0]))

    for _ in range(num_trials):
        i = int(rng.integers(0, nf))
        j = int(rng.integers(0, nf))
        if abs(v_fit[j] - v_fit[i]) < min_sep:
            continue
        slope = (xm_fit[j] - xm_fit[i]) / (v_fit[j] - v_fit[i])
        intercept = xm_fit[i] - slope * v_fit[i]
        # Perpendicular distance to line x - slope*v - intercept = 0
        dist = np.abs(xm_fit - (slope * v_fit + intercept)) / math.hypot(1.0, slope)
        inliers = dist <= inlier_thresh_px
        score = float(np.sum(w_fit[inliers]))
        if score > best_score:
            best_score = score
            best_inliers = inliers

    if int(np.sum(best_inliers)) < 2:
        best_inliers = np.ones(nf, dtype=bool)

    # Weighted least-squares refit on RANSAC inliers
    vi = v_fit[best_inliers]
    xi = xm_fit[best_inliers]
    wi = w_fit[best_inliers]
    w_sum = float(np.sum(wi))
    v_mean = float(np.sum(wi * vi)) / max(w_sum, 1e-12)
    x_mean = float(np.sum(wi * xi)) / max(w_sum, 1e-12)
    dv = vi - v_mean
    dx = xi - x_mean
    denom = float(np.sum(wi * dv * dv))
    slope_refit = float(np.sum(wi * dv * dx)) / denom if denom > 1e-12 else 0.0
    intercept_refit = x_mean - slope_refit * v_mean

    roll_rad = -math.atan(slope_refit)
    return float(roll_rad), float(slope_refit), float(intercept_refit)


def derotate_mask(
    mask: NDArray[Any],
    angle_rad: float,
    *,
    center_xy: tuple[float, float] | None = None,
) -> NDArray[np.bool_]:
    """Rotate a 2D binary mask clockwise by ``angle_rad`` in image ``(+u right, +v down)`` coords.

    Pass ``angle_rad = -roll_rad`` to undo a clockwise camera roll ``+roll_rad``.
    """
    m = (np.asarray(mask, dtype=np.float64) > 0.5).astype(np.float64)
    h, w = m.shape
    if abs(angle_rad) < 1e-6:
        return m > 0.5

    if center_xy is None:
        cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)
    else:
        cx, cy = float(center_xy[0]), float(center_xy[1])

    # Forward clockwise rotation: u' = ca*u - sa*v, v' = sa*u + ca*v.
    # Inverse lookup from destination (u', v') to source (u, v):
    ca = math.cos(float(angle_rad))
    sa = math.sin(float(angle_rad))

    vv, uu = np.mgrid[0:h, 0:w].astype(np.float64)
    du = uu - cx
    dv = vv - cy
    src_u = ca * du + sa * dv + cx
    src_v = -sa * du + ca * dv + cy

    u0 = np.floor(src_u).astype(np.int64)
    v0 = np.floor(src_v).astype(np.int64)
    fu = src_u - u0
    fv = src_v - v0

    valid = (u0 >= 0) & (u0 < w - 1) & (v0 >= 0) & (v0 < h - 1)
    u0c = np.clip(u0, 0, w - 2)
    v0c = np.clip(v0, 0, h - 2)

    val = (
        (1.0 - fu) * (1.0 - fv) * m[v0c, u0c]
        + fu * (1.0 - fv) * m[v0c, u0c + 1]
        + (1.0 - fu) * fv * m[v0c + 1, u0c]
        + fu * fv * m[v0c + 1, u0c + 1]
    )
    out = np.where(valid, val, 0.0)
    return np.asarray(out >= 0.5, dtype=bool)


def render_synthetic_revolve_mask(
    profile_y_norm: NDArray[np.float64],
    profile_r: NDArray[np.float64],
    *,
    elevation_deg: float,
    distance_ratio: float,
    fov_deg: float,
    roll_deg: float = 0.0,
    image_size: int = 512,
    y_center_norm: float = 0.5,
) -> tuple[NDArray[np.bool_], EllipseObservation, EllipseObservation]:
    """Forward-project an axisymmetric 1D profile into a binary silhouette mask + exact ellipses.

    Used for calibration validation and synthetic glassware benchmarks.
    """
    h = w = int(image_size)
    cx = 0.5 * (w - 1)
    cy = 0.5 * (h - 1)
    f_px = _focal_px_from_fov(h, fov_deg)

    # Dense vertical sampling along the surface of revolution
    ys_dense = np.linspace(0.0, 1.0, 400, dtype=np.float64)
    rs_dense = np.interp(ys_dense, profile_y_norm, profile_r)

    theta = math.radians(elevation_deg)
    st = math.sin(theta)
    ct = math.cos(theta)
    d = float(distance_ratio)

    # Sample horizontal circles densely in azimuth and fill scanline spans
    phis = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False, dtype=np.float64)
    c_phi = np.cos(phis)[None, :]  # (1, P)
    s_phi = np.sin(phis)[None, :]  # (1, P)

    dy = (ys_dense - y_center_norm)[:, None]  # (S, 1)
    rr = rs_dense[:, None]  # (S, 1)

    x_c = rr * c_phi
    y_c = dy * ct - rr * st * s_phi
    z_c = np.maximum(d - dy * st - rr * ct * s_phi, 1e-4)

    u_px = cx + f_px * (x_c / z_c)
    v_px = cy - f_px * (y_c / z_c)

    # Rasterize filled horizontal spans per row on upright image
    v_int = np.rint(v_px).astype(np.int64)
    u_min_row = np.full(h, w, dtype=np.float64)
    u_max_row = np.full(h, -1.0, dtype=np.float64)

    valid = (v_int >= 0) & (v_int < h)
    v_flat = v_int[valid]
    u_flat = u_px[valid]
    np.minimum.at(u_min_row, v_flat, u_flat)
    np.maximum.at(u_max_row, v_flat, u_flat)

    upright = np.zeros((h, w), dtype=bool)
    for row in range(h):
        if u_max_row[row] >= u_min_row[row]:
            x0 = max(0, math.floor(u_min_row[row]))
            x1 = min(w - 1, math.ceil(u_max_row[row]))
            upright[row, x0 : x1 + 1] = True

    rim_obs = project_horizontal_circle_ellipse(
        1.0,
        float(rs_dense[-1]),
        elevation_deg=elevation_deg,
        distance_ratio=distance_ratio,
        fov_deg=fov_deg,
        image_height=h,
        y_center_norm=y_center_norm,
        principal_cy=cy,
    )
    base_obs = project_horizontal_circle_ellipse(
        0.0,
        float(rs_dense[0]),
        elevation_deg=elevation_deg,
        distance_ratio=distance_ratio,
        fov_deg=fov_deg,
        image_height=h,
        y_center_norm=y_center_norm,
        principal_cy=cy,
    )

    if abs(roll_deg) > 1e-6:
        # Rotate clockwise by +roll_deg in image coordinates
        rolled = derotate_mask(upright, math.radians(roll_deg), center_xy=(cx, cy))
        return rolled, rim_obs, base_obs
    return upright, rim_obs, base_obs


def extract_5_landmarks(
    profile_y_norm: NDArray[np.float64],
    profile_r_true: NDArray[np.float64],
) -> dict[str, float]:
    """Extract canonical 5 glassware landmark heights in normalized ``[0, 1]`` range.

    Returns ``{"base", "stem_bottom", "stem_top", "max_belly", "rim"}``.
    """
    y = np.asarray(profile_y_norm, dtype=np.float64)
    r = np.asarray(profile_r_true, dtype=np.float64)
    if y.size < 4:
        return {
            "base": 0.0,
            "stem_bottom": 0.08,
            "stem_top": 0.45,
            "max_belly": 0.72,
            "rim": 1.0,
        }

    # Maximum belly radius in upper body (y >= 0.40)
    upper_mask = y >= 0.40
    if np.any(upper_mask):
        upper_indices = np.flatnonzero(upper_mask)
        belly_idx = int(upper_indices[int(np.argmax(r[upper_indices]))])
    else:
        belly_idx = int(np.argmax(r))
    max_belly_y = float(y[belly_idx])
    r_max = max(float(np.max(r)), 1e-6)

    # Stem detection: narrow waist region below max_belly
    below_belly = y < max_belly_y
    if np.any(below_belly):
        below_idx = np.flatnonzero(below_belly)
        r_below = r[below_idx]
        r_min = float(np.min(r_below))
        # Stem threshold: within 1.45x of narrowest waist and < 45% of max radius
        stem_thresh = min(max(r_min * 1.45, r_min + 0.012), 0.45 * r_max)
        stem_mask = below_belly & (r <= stem_thresh) & (y >= 0.03)
        if np.any(stem_mask):
            s_idx = np.flatnonzero(stem_mask)
            stem_bottom_y = float(y[int(s_idx[0])])
            stem_top_y = float(y[int(s_idx[-1])])
        else:
            stem_bottom_y = float(y[int(below_idx[0])])
            stem_top_y = float(y[int(below_idx[-1])])
    else:
        stem_bottom_y = 0.05
        stem_top_y = 0.40

    return {
        "base": 0.0,
        "stem_bottom": round(float(np.clip(stem_bottom_y, 0.0, 1.0)), 4),
        "stem_top": round(float(np.clip(stem_top_y, 0.0, 1.0)), 4),
        "max_belly": round(float(np.clip(max_belly_y, 0.0, 1.0)), 4),
        "rim": 1.0,
    }


def _estimate_ellipses_from_upright_mask(
    upright_mask: NDArray[np.bool_],
) -> tuple[EllipseObservation, EllipseObservation | None]:
    """Estimate top (rim) and bottom (base) ellipses directly from an upright silhouette mask."""
    h, _w = upright_mask.shape
    rows = np.flatnonzero(np.any(upright_mask, axis=1))
    if rows.size < 8:
        raise OmniMorphExitError(
            "Foreground silhouette mask is too small (< 8 rows) for dual-ellipse calibration.",
            exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
            diagnostics={"mask_row_count": int(rows.size)},
        )

    v_top = int(rows[0])
    v_bot = int(rows[-1])
    span = max(v_bot - v_top, 1)

    half_w = np.zeros(h, dtype=np.float64)
    for r in rows:
        xs = np.flatnonzero(upright_mask[r])
        half_w[r] = 0.5 * float(xs[-1] - xs[0])

    # Top ellipse cap: from v_top downwards until width reaches local rim peak/shoulder
    top_cap_limit = min(v_bot, v_top + max(6, int(0.18 * span)))
    top_rows = np.arange(v_top, top_cap_limit + 1)
    top_w = half_w[top_rows]
    # Fit half-ellipse x(v)^2 / a^2 + (v - v_c)^2 / b^2 = 1 near upper cap:
    # Peak width near rim edge or first inflection where slope flattens
    dw_top = np.diff(top_w, prepend=top_w[0])
    # First index after top where growth drops below 15% of peak growth
    max_dw = max(float(np.max(dw_top[: max(3, len(dw_top) // 2)])), 1e-4)
    shoulder_candidates = np.flatnonzero(dw_top[2:] <= 0.20 * max_dw)
    rim_idx_rel = (
        int(shoulder_candidates[0] + 2)
        if shoulder_candidates.size > 0
        else min(len(top_rows) - 1, max(3, int(0.05 * span)))
    )
    v_rim_ctr = float(top_rows[rim_idx_rel])
    a_rim = max(float(top_w[rim_idx_rel]), 2.0)
    b_rim = max(v_rim_ctr - float(v_top), 1.0)

    # Bottom ellipse cap: from v_bot upwards until width reaches base foot widest point
    bot_cap_limit = max(v_top, v_bot - max(6, int(0.22 * span)))
    bot_rows = np.arange(bot_cap_limit, v_bot + 1)
    bot_w = half_w[bot_rows]
    base_peak_rel = int(np.argmax(bot_w))
    v_base_ctr = float(bot_rows[base_peak_rel])
    a_base = max(float(bot_w[base_peak_rel]), 2.0)
    b_base = max(float(v_bot) - v_base_ctr, 1.0)

    rim_obs = EllipseObservation(
        y_center_px=v_rim_ctr,
        semi_major_a_px=a_rim,
        semi_minor_b_px=b_rim,
        inner_arc_visible=True,
    )
    base_obs: EllipseObservation | None = None
    if a_base >= 2.0 and (v_base_ctr - v_rim_ctr) >= 0.3 * span:
        base_obs = EllipseObservation(
            y_center_px=v_base_ctr,
            semi_major_a_px=a_base,
            semi_minor_b_px=b_base,
            inner_arc_visible=False,
        )
    return rim_obs, base_obs


class DualEllipseRevolveCalibrator:
    """Roll-corrected dual-ellipse perspective calibrator & unbiased 1D profile extractor."""

    def __init__(
        self,
        *,
        default_fov_deg: float = 42.0,
        num_profile_samples: int = DEFAULT_PROFILE_SAMPLES,
        lm_max_iters: int = 80,
    ) -> None:
        self.default_fov_deg = float(np.clip(default_fov_deg, 20.0, 80.0))
        self.num_profile_samples = max(16, int(num_profile_samples))
        self.lm_max_iters = max(10, int(lm_max_iters))

    @staticmethod
    def disambiguate_elevation_sign(
        rim: EllipseObservation,
        base: EllipseObservation | None,
    ) -> float:
        """Disambiguate looking-down (+1) vs looking-up (-1) from dual-ellipse aspect gradient.

        Under perspective projection of a level axisymmetric object:
        ``b_base / a_base > b_rim / a_rim`` iff looking down (``elevation_deg > 0``).
        """
        if base is not None:
            diff = base.aspect_ratio - rim.aspect_ratio
            if abs(diff) > 1e-4:
                return 1.0 if diff > 0.0 else -1.0
        return 1.0 if rim.inner_arc_visible else -1.0

    def solve_camera_from_ellipses(
        self,
        rim: EllipseObservation,
        base: EllipseObservation | None,
        *,
        image_height: int,
        principal_cy: float | None = None,
        silhouette_height_px: float | None = None,
    ) -> tuple[float, float, float, float, float, float, CalibMode, float]:
        """Joint Levenberg-Marquardt solver for ``(elevation_deg, distance_ratio, fov_deg, y_c, r_rim, r_base)``.

        Falls back to ``single_ellipse_prior`` when ``base is None``.
        Returns ``(elevation_deg, distance_ratio, fov_deg, y_center_norm, r_rim, r_base, calib_mode, residual_px)``.
        """
        cy = 0.5 * (image_height - 1) if principal_cy is None else float(principal_cy)
        sign = self.disambiguate_elevation_sign(rim, base)

        if base is None:
            # Single-ellipse prior fallback (DESIGN-0124-01 §2 Step 3)
            fov = float(np.clip(self.default_fov_deg, 35.0, 50.0))
            f_px = _focal_px_from_fov(image_height, fov)
            theta0 = sign * math.degrees(math.asin(min(0.95, max(0.0, rim.aspect_ratio))))
            span_px = (
                float(silhouette_height_px)
                if silhouette_height_px is not None and silhouette_height_px > 4.0
                else max(2.0 * abs(cy - rim.y_center_px), 4.0 * rim.semi_major_a_px)
            )
            d0 = max(1.8, f_px * math.cos(math.radians(theta0)) / max(span_px, 1.0))
            r_rim = float(rim.semi_major_a_px * d0 / max(f_px, 1e-6))

            # 1D refinement of elevation_deg to match rim aspect ratio exactly under perspective
            theta = theta0
            for _ in range(25):
                pred = project_horizontal_circle_ellipse(
                    1.0,
                    r_rim,
                    elevation_deg=theta,
                    distance_ratio=d0,
                    fov_deg=fov,
                    image_height=image_height,
                    y_center_norm=0.5,
                    principal_cy=cy,
                )
                err = rim.aspect_ratio - pred.aspect_ratio
                if abs(err) < 1e-6:
                    break
                pred_p = project_horizontal_circle_ellipse(
                    1.0,
                    r_rim,
                    elevation_deg=theta + 0.05,
                    distance_ratio=d0,
                    fov_deg=fov,
                    image_height=image_height,
                    y_center_norm=0.5,
                    principal_cy=cy,
                )
                deriv = (pred_p.aspect_ratio - pred.aspect_ratio) / 0.05
                if abs(deriv) < 1e-7:
                    break
                theta = float(np.clip(theta + np.clip(err / deriv, -5.0, 5.0), -65.0, 65.0))
                d0 = max(1.8, f_px * math.cos(math.radians(theta)) / max(span_px, 1.0))
                r_rim = float(rim.semi_major_a_px * d0 / max(f_px, 1e-6))

            pred_final = project_horizontal_circle_ellipse(
                1.0,
                r_rim,
                elevation_deg=theta,
                distance_ratio=d0,
                fov_deg=fov,
                image_height=image_height,
                y_center_norm=0.5,
                principal_cy=cy,
            )
            res_px = math.hypot(
                pred_final.semi_major_a_px - rim.semi_major_a_px,
                pred_final.semi_minor_b_px - rim.semi_minor_b_px,
            )
            return theta, d0, fov, 0.5, r_rim, r_rim, "single_ellipse_prior", float(res_px)

        # Dual-ellipse closed-form initialization (breaks dolly-zoom ambiguity!)
        # Note: b_base/a_base - b_rim/a_rim ≈ 1/d, and 0.5*(b_base/a_base + b_rim/a_rim) ≈ |sin(theta)|
        mean_ratio = 0.5 * (rim.aspect_ratio + base.aspect_ratio)
        diff_ratio = abs(base.aspect_ratio - rim.aspect_ratio)
        theta0_deg = sign * math.degrees(math.asin(min(0.92, max(0.02, mean_ratio))))
        d0 = float(np.clip(1.0 / max(diff_ratio, 0.08), 1.8, 12.0))

        v_span = max(abs(base.y_center_px - rim.y_center_px), 4.0)
        f0 = v_span * d0 / max(math.cos(math.radians(theta0_deg)), 0.25)
        fov0 = float(
            np.clip(
                math.degrees(2.0 * math.atan(0.5 * float(image_height) / max(f0, 1.0))),
                20.0,
                80.0,
            )
        )
        f0_clamped = _focal_px_from_fov(image_height, fov0)
        y_c0 = float(np.clip((base.y_center_px - cy) / max(v_span, 1.0), 0.15, 0.85))
        r_rim0 = float(np.clip(rim.semi_major_a_px * d0 / max(f0_clamped, 1.0), 0.01, 1.5))
        r_base0 = float(np.clip(base.semi_major_a_px * d0 / max(f0_clamped, 1.0), 0.01, 1.5))

        obs = np.array(
            [
                rim.y_center_px,
                rim.semi_major_a_px,
                rim.semi_minor_b_px,
                base.y_center_px,
                base.semi_major_a_px,
                base.semi_minor_b_px,
            ],
            dtype=np.float64,
        )
        # Emphasize b_rim & b_base aspect accuracy alongside centers and major axes
        w_vec = np.array([1.0, 1.5, 2.5, 1.0, 1.5, 2.5], dtype=np.float64)

        def _residual(p: NDArray[np.float64]) -> NDArray[np.float64]:
            elev_d, dist_r, fov_d, yc_n, rr, rb = (
                float(p[0]),
                float(p[1]),
                float(p[2]),
                float(p[3]),
                float(p[4]),
                float(p[5]),
            )
            pr = project_horizontal_circle_ellipse(
                1.0,
                rr,
                elevation_deg=elev_d,
                distance_ratio=dist_r,
                fov_deg=fov_d,
                image_height=image_height,
                y_center_norm=yc_n,
                principal_cy=cy,
            )
            pb = project_horizontal_circle_ellipse(
                0.0,
                rb,
                elevation_deg=elev_d,
                distance_ratio=dist_r,
                fov_deg=fov_d,
                image_height=image_height,
                y_center_norm=yc_n,
                principal_cy=cy,
            )
            pred = np.array(
                [
                    pr.y_center_px,
                    pr.semi_major_a_px,
                    pr.semi_minor_b_px,
                    pb.y_center_px,
                    pb.semi_major_a_px,
                    pb.semi_minor_b_px,
                ],
                dtype=np.float64,
            )
            return w_vec * (pred - obs)

        p = np.array([theta0_deg, d0, fov0, y_c0, r_rim0, r_base0], dtype=np.float64)
        lo = np.array([-65.0, 1.35, 15.0, 0.05, 0.005, 0.005], dtype=np.float64)
        hi = np.array([65.0, 16.0, 90.0, 0.95, 2.0, 2.0], dtype=np.float64)
        eps_step = np.array([1e-3, 1e-4, 1e-3, 1e-4, 1e-5, 1e-5], dtype=np.float64)

        # Enforce sign consistency in bounds
        if sign > 0:
            lo[0] = 0.0
        else:
            hi[0] = 0.0
        p = np.clip(p, lo, hi)

        lam = 1e-2
        r_cur = _residual(p)
        cost_cur = float(np.dot(r_cur, r_cur))

        for _ in range(self.lm_max_iters):
            if cost_cur < 1e-10:
                break
            jac = np.empty((6, 6), dtype=np.float64)
            for k in range(6):
                dp = np.zeros(6, dtype=np.float64)
                dp[k] = eps_step[k]
                r_plus = _residual(np.clip(p + dp, lo, hi))
                jac[:, k] = (r_plus - r_cur) / eps_step[k]

            jtj = jac.T @ jac
            jtr = jac.T @ r_cur
            diag = np.maximum(np.diag(jtj), 1e-6)

            accepted = False
            for _inner in range(8):
                lhs = jtj + lam * np.diag(diag)
                try:
                    delta = -np.linalg.solve(lhs, jtr)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                p_try = np.clip(p + delta, lo, hi)
                r_try = _residual(p_try)
                cost_try = float(np.dot(r_try, r_try))
                if cost_try < cost_cur:
                    p = p_try
                    r_cur = r_try
                    cost_cur = cost_try
                    lam = max(lam * 0.3, 1e-7)
                    accepted = True
                    break
                lam = min(lam * 5.0, 1e7)

            if not accepted:
                break

        unweighted = r_cur / w_vec
        rmse_px = float(np.sqrt(np.mean(unweighted**2)))
        return (
            float(p[0]),
            float(p[1]),
            float(p[2]),
            float(p[3]),
            float(p[4]),
            float(p[5]),
            "dual_ellipse",
            rmse_px,
        )

    def backproject_profile(
        self,
        upright_mask: NDArray[np.bool_],
        *,
        elevation_deg: float,
        distance_ratio: float,
        fov_deg: float,
        y_center_norm: float,
        rim_y_px: float,
        base_y_px: float,
        principal_cy: float | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Closed-form perspective back-projection extracting unbiased 64-sample ``r_true(y_norm)``."""
        h, _w = upright_mask.shape
        cy = 0.5 * (h - 1) if principal_cy is None else float(principal_cy)
        f_px = _focal_px_from_fov(h, fov_deg)
        theta = math.radians(elevation_deg)
        st = math.sin(theta)
        ct = math.cos(theta)
        d = float(distance_ratio)

        v_start = max(0, math.ceil(min(rim_y_px, base_y_px)))
        v_end = min(h - 1, math.floor(max(rim_y_px, base_y_px)))
        if v_end <= v_start + 2:
            rows = np.flatnonzero(np.any(upright_mask, axis=1))
            v_start = int(rows[0])
            v_end = int(rows[-1])

        ys_3d: list[float] = []
        rs_3d: list[float] = []
        for v in range(v_start, v_end + 1):
            xs = np.flatnonzero(upright_mask[v])
            if xs.size < 2:
                continue
            half_px = 0.5 * float(xs[-1] - xs[0])
            a_n = half_px / f_px
            y_n = (cy - float(v)) / f_px

            # Exact closed-form inverse of horizontal-circle perspective projection:
            # y_tilde = y_n + a_n^2 * sin(theta) * cos(theta)
            # dy = (y_tilde * d) / (cos(theta) * (1 + a_n^2 * cos^2(theta)) + y_tilde * sin(theta))
            y_tilde = y_n + (a_n * a_n) * st * ct
            denom = ct * (1.0 + (a_n * a_n) * (ct * ct)) + y_tilde * st
            if abs(denom) < 1e-8:
                continue
            dy = (y_tilde * d) / denom
            z0 = d - dy * st
            if z0 <= 1e-4:
                continue
            r_true = (a_n * z0) / math.sqrt(1.0 + (a_n * a_n) * (ct * ct))
            y_true = y_center_norm + dy
            ys_3d.append(float(y_true))
            rs_3d.append(max(0.0, float(r_true)))

        y_grid = np.linspace(0.0, 1.0, self.num_profile_samples, dtype=np.float64)
        if len(ys_3d) < 2:
            return y_grid, np.zeros_like(y_grid)

        y_arr = np.asarray(ys_3d, dtype=np.float64)
        r_arr = np.asarray(rs_3d, dtype=np.float64)
        order = np.argsort(y_arr)
        y_sorted = y_arr[order]
        r_sorted = r_arr[order]

        y_min = float(y_sorted[0])
        y_max = float(y_sorted[-1])
        if y_max - y_min < 1e-6:
            return y_grid, np.full_like(y_grid, float(np.mean(r_sorted)))

        # Map world height onto normalized [0, 1] directly (clamped to [0, 1] when calibrated)
        y_norm_pts = np.clip((y_sorted - y_min) / (y_max - y_min), 0.0, 1.0)
        r_interp = np.interp(y_grid, y_norm_pts, r_sorted)
        return y_grid, np.asarray(r_interp, dtype=np.float64)

    def calibrate(
        self,
        foreground_mask: NDArray[Any] | None,
        *,
        rim_ellipse: EllipseObservation | None = None,
        base_ellipse: EllipseObservation | None = None,
        derotate: bool = True,
    ) -> RevolveCalibrationResult:
        """Full 4-step calibration pipeline from foreground mask (and optional ellipse observations).

        Raises ``OmniMorphExitError(10)`` if ``foreground_mask`` is None (``NEG-124-01``).
        """
        if foreground_mask is None:
            raise OmniMorphExitError(
                "NEG-124-01 violation: foreground mask is required before perspective calibration.",
                exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                diagnostics={"rule_id": "NEG-124-01"},
                agent_fix_hint="Obtain a binary foreground mask via FoundarySAM2Backend first.",
            )

        mask_bool = np.asarray(foreground_mask, dtype=np.float64) > 0.5
        h, w = mask_bool.shape
        cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)

        # Step 1: 2-pass weighted RANSAC roll estimation & single-step mask derotation
        # (2nd pass eliminates horizontal-scanline skew bias across wide bowl/stem transitions)
        roll_rad, _, _ = estimate_roll_ransac(mask_bool)
        if derotate and abs(roll_rad) > 1e-5:
            coarse_upright = derotate_mask(mask_bool, -roll_rad, center_xy=(cx, cy))
            residual_roll, _, _ = estimate_roll_ransac(coarse_upright)
            roll_rad = float(roll_rad + residual_roll)
            upright = derotate_mask(mask_bool, -roll_rad, center_xy=(cx, cy))
        else:
            upright = mask_bool

        # Step 2: Obtain rim & base ellipse observations (auto-detect if not externally supplied)
        if rim_ellipse is None:
            est_rim, est_base = _estimate_ellipses_from_upright_mask(upright)
            rim_obs = est_rim
            base_obs = base_ellipse if base_ellipse is not None else est_base
        else:
            rim_obs = rim_ellipse
            base_obs = base_ellipse

        rows = np.flatnonzero(np.any(upright, axis=1))
        sil_height_px = float(rows[-1] - rows[0]) if rows.size >= 2 else float(h) * 0.5

        # Step 3: Levenberg-Marquardt joint perspective inversion
        elev_deg, dist_ratio, fov_deg, y_c, r_rim, r_base, mode, res_px = (
            self.solve_camera_from_ellipses(
                rim_obs,
                base_obs,
                image_height=h,
                principal_cy=cy,
                silhouette_height_px=sil_height_px,
            )
        )

        # Step 4: Perspective back-projection for unbiased 64-sample r_true(y_norm)
        base_y_px = (
            base_obs.y_center_px
            if base_obs is not None
            else float(rows[-1])
            if rows.size >= 2
            else cy + 0.5 * sil_height_px
        )
        y_grid, r_true = self.backproject_profile(
            upright,
            elevation_deg=elev_deg,
            distance_ratio=dist_ratio,
            fov_deg=fov_deg,
            y_center_norm=y_c,
            rim_y_px=rim_obs.y_center_px,
            base_y_px=base_y_px,
            principal_cy=cy,
        )
        landmarks = extract_5_landmarks(y_grid, r_true)

        return RevolveCalibrationResult(
            roll_rad=float(roll_rad),
            roll_deg=float(math.degrees(roll_rad)),
            elevation_deg=float(elev_deg),
            distance_ratio=float(dist_ratio),
            fov_deg=float(fov_deg),
            y_center_norm=float(y_c),
            r_rim=float(r_rim),
            r_base=float(r_base),
            calib_mode=mode,
            reprojection_residual_px=float(res_px),
            profile_y_norm=y_grid,
            profile_r_true=r_true,
            landmarks=landmarks,
            is_calibrated=True,
        )
