"""Tier-1 couture material optics & anisotropy metrics (SYN-RFC-0076 / PR-EV02).

Placed in Tier-1 ``synapse.metrics`` so both Tier-2 ``synapse.couture.bench``
and Tier-3 ``synapse.bench.couture_e2e_bench`` share them with zero DAG cycles.
Pure NumPy implementation (zero torch / scipy / cv2 dependencies).
"""

from __future__ import annotations

import numpy as np

from synapse.errors import ContractValidationError
from synapse.render_core.color_eotf import linear_rgb_to_rec709_luminance, srgb_to_linear

MIN_MASK_PIXELS = 16


def _validate_mask(mask: np.ndarray, hw: tuple[int, int], *, name: str) -> np.ndarray:
    """Validate 2D mask shape and minimum active pixel count (>= 16)."""
    m = np.asarray(mask)
    if m.ndim != 2 or m.shape != hw:
        raise ContractValidationError(
            f"{name} must have shape {hw}, got {m.shape}.",
            agent_fix_hint=f"Pass a 2D mask matching shape {hw}.",
        )
    bool_m = m.astype(np.float64) > 0.5
    count = int(np.sum(bool_m))
    if count < MIN_MASK_PIXELS:
        raise ContractValidationError(
            f"{name} has only {count} valid pixels (minimum required: {MIN_MASK_PIXELS}).",
            agent_fix_hint=f"Ensure {name} covers at least {MIN_MASK_PIXELS} valid material pixels.",
        )
    return bool_m


def _grad_mag(plane: np.ndarray) -> np.ndarray:
    """Compute pure-NumPy Sobel gradient magnitude of a 2D array."""
    p = np.pad(plane, ((1, 1), (1, 1)), mode="edge")
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    ) * 0.25
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    ) * 0.25
    return np.asarray(np.sqrt(gx * gx + gy * gy), dtype=np.float64)


def compute_transmission_dispersion_energy_err(
    render_rgb_linear: np.ndarray,
    part_mask: np.ndarray,
    ior: float = 1.54,
    transmission_weight: float = 0.85,
    abbe_number: float = 55.0,
) -> float:
    """Compute dimensionless refraction/dispersion energy error for transmissive couture parts.

    Evaluates three physical consistency components over linear RGB pixels inside
    ``part_mask``:
    1. Mean throughput vs Schlick-Fresnel + transmission budget
       ``E_theory = R0(ior) + (1 - R0) * transmission_weight``.
    2. R-vs-B local edge dispersion gradient divergence relative to ``1 / abbe_number``.
    3. Baked-grey diffuse collapse penalty when dynamic range (P95 - P5) < 0.08.

    Returns a dimensionless error in ``[0.0, 2.0]`` (lower is better; <= 0.18).
    """
    if ior < 1.0:
        raise ContractValidationError(
            f"ior must be >= 1.0, got {ior}.",
            agent_fix_hint="Pass physical index of refraction >= 1.0 (e.g. 1.54 for crystal/glass).",
        )
    if not (0.0 <= transmission_weight <= 1.0):
        raise ContractValidationError(
            f"transmission_weight must lie in [0, 1], got {transmission_weight}.",
            agent_fix_hint="Pass transmission_weight in [0.0, 1.0].",
        )
    if abbe_number <= 0.0:
        raise ContractValidationError(
            f"abbe_number must be > 0, got {abbe_number}.",
            agent_fix_hint="Pass a positive Abbe dispersion number (e.g. 55.0).",
        )

    raw = np.asarray(render_rgb_linear)
    is_srgb_u8 = raw.dtype == np.uint8
    rgb = np.asarray(raw, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ContractValidationError(
            f"render_rgb_linear must have shape [H, W, 3], got {rgb.shape}.",
            agent_fix_hint="Pass a linear RGB image array [H, W, 3].",
        )
    if is_srgb_u8 or (rgb.size > 0 and float(np.max(rgb)) > 2.0):
        rgb = srgb_to_linear(np.clip(rgb / 255.0, 0.0, 1.0))
    rgb = np.maximum(rgb, 0.0)

    mask = _validate_mask(part_mask, (rgb.shape[0], rgb.shape[1]), name="part_mask")

    r0 = ((ior - 1.0) / (ior + 1.0)) ** 2
    e_theory = r0 + (1.0 - r0) * transmission_weight

    lum = linear_rgb_to_rec709_luminance(rgb)
    lum_vals = lum[mask]
    e_obs = float(np.mean(lum_vals))
    flux_err = abs(e_obs - e_theory) / max(e_theory, 1e-6)

    # Chromatic dispersion signature along internal refractive edges
    grad_r = _grad_mag(rgb[..., 0])
    grad_b = _grad_mag(rgb[..., 2])
    obs_disp = float(np.mean(np.abs(grad_r[mask] - grad_b[mask])))
    target_disp = 1.0 / abbe_number
    disp_err = abs(obs_disp - target_disp) / max(target_disp, 1e-3) * 0.15

    # Penalize flat-grey baked diffuse collapse (missing specular/caustic dynamic range)
    p95 = float(np.percentile(lum_vals, 95))
    p05 = float(np.percentile(lum_vals, 5))
    dyn_range = p95 - p05
    flat_penalty = 0.35 + 0.5 * (0.08 - dyn_range) / 0.08 if dyn_range < 0.08 else 0.0

    err = 0.60 * flux_err + 0.40 * min(disp_err, 1.5) + flat_penalty
    return round(float(np.clip(err, 0.0, 2.0)), 6)


def compute_anisotropy_direction_consistency(
    tangent_angle_or_vec_map: np.ndarray,
    valid_mask: np.ndarray,
) -> float:
    """Measure tangent direction smoothness using pi-periodic double-angle complex field.

    Encodes tangent orientation ``theta`` as ``z = (cos 2*theta, sin 2*theta)`` so
    antiparallel tangents ``theta`` and ``theta + pi`` are treated identically, then
    computes ``0.5 * (1 + E[<z_p, z_q>])`` across valid 4-connected neighbors.

    Returns a coherence score in ``[0.0, 1.0]`` (higher is better; >= 0.85).
    """
    arr = np.asarray(tangent_angle_or_vec_map, dtype=np.float64)
    if arr.ndim == 2:
        theta = arr
    elif arr.ndim == 3 and arr.shape[-1] in (2, 3):
        theta = np.arctan2(arr[..., 1], arr[..., 0])
    else:
        raise ContractValidationError(
            f"tangent_angle_or_vec_map must have shape [H, W] or [H, W, 2|3], got {arr.shape}.",
            agent_fix_hint="Pass a 2D angle map (radians) or 2D/3D tangent vector map.",
        )

    mask = _validate_mask(valid_mask, (theta.shape[0], theta.shape[1]), name="valid_mask")

    c2 = np.cos(2.0 * theta)
    s2 = np.sin(2.0 * theta)

    # Horizontal 4-neighbor pairs
    h_valid = mask[:, :-1] & mask[:, 1:]
    h_dots = (c2[:, :-1] * c2[:, 1:] + s2[:, :-1] * s2[:, 1:])[h_valid]

    # Vertical 4-neighbor pairs
    v_valid = mask[:-1, :] & mask[1:, :]
    v_dots = (c2[:-1, :] * c2[1:, :] + s2[:-1, :] * s2[1:, :])[v_valid]

    total_pairs = int(h_dots.size + v_dots.size)
    if total_pairs == 0:
        raise ContractValidationError(
            "valid_mask contains no adjacent 4-connected pixel pairs for anisotropy consistency.",
            agent_fix_hint="Provide a contiguous valid_mask region.",
        )

    mean_dot = float((np.sum(h_dots) + np.sum(v_dots)) / float(total_pairs))
    score = 0.5 * (1.0 + float(np.clip(mean_dot, -1.0, 1.0)))
    return round(float(np.clip(score, 0.0, 1.0)), 6)


__all__ = [
    "compute_anisotropy_direction_consistency",
    "compute_transmission_dispersion_energy_err",
]
