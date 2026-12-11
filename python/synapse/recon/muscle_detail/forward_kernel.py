# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Bit-equivalent pure NumPy mirror of ``fulgur/engine/shader/shaders/muscle_deform_pass.slang``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError
from synapse.recon.muscle_detail.contracts import (
    MAX_GPU_MUSCLE_FIBERS,
    MAX_VOLUME_DRIFT_PCT,
    MuscleFiberSpec,
)

_SHADER_PI: float = 3.14159265
_SHADER_Z_BIAS = np.array([0.0, 0.0, 1e-5], dtype=np.float64)


def compute_fiber_activation(
    joint_angle_rad: float,
    activation_start_rad: float,
    activation_full_rad: float,
) -> float:
    """Map driving joint angle (rad) to clamped fiber activation in ``[0, 1]``."""
    span = max(float(activation_full_rad) - float(activation_start_rad), 1e-6)
    raw = (abs(float(joint_angle_rad)) - float(activation_start_rad)) / span
    return float(np.clip(raw, 0.0, 1.0))


def compute_signed_mesh_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Compute signed closed-mesh volume (m^3) via vectorized tetrahedral divergence sum."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ContractValidationError(
            f"vertices must have shape (N, 3), got {verts.shape}.",
            agent_fix_hint="Pass an (N, 3) float vertex array.",
        )
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.shape[0] == 0:
        raise ContractValidationError(
            f"faces must have shape (M>0, 3), got {tris.shape}.",
            agent_fix_hint="Pass a non-empty (M, 3) triangle index array.",
        )
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    cross = np.cross(v1, v2)
    return float(np.sum(np.einsum("ij,ij->i", v0, cross)) / 6.0)


def compute_volume_drift_pct(
    rest_vertices: np.ndarray,
    deformed_vertices: np.ndarray,
    faces: np.ndarray,
) -> float:
    """Compute absolute percentage volume drift ``|V_def - V_rest| / |V_rest| * 100`` (``NEG-MR01``)."""
    v_rest = compute_signed_mesh_volume(rest_vertices, faces)
    v_def = compute_signed_mesh_volume(deformed_vertices, faces)
    denom = max(abs(v_rest), 1e-12)
    return float(abs(v_def - v_rest) / denom * 100.0)


def deform_vertices_multi_fiber(
    vertices: np.ndarray,
    fibers: Sequence[MuscleFiberSpec],
    activations: Sequence[float] | np.ndarray,
    *,
    mask_weights: np.ndarray | None = None,
    isovolumetric_compensation: bool = False,
    faces: np.ndarray | None = None,
    target_max_volume_drift_pct: float = MAX_VOLUME_DRIFT_PCT,
    dtype: type[np.floating[Any]] = np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized multi-fiber muscle deformation mirroring ``muscle_deform_pass.slang`` (up to 64 fibers).

    When ``isovolumetric_compensation=False`` (default), this is a bit-faithful mirror of the
    ``fulgur`` compute shader multi-fiber branch (``flags & 1u``). When
    ``isovolumetric_compensation=True``, applies axial belly-shortening and musculotendinous
    shoulder micro-compensation (zero perturbation at mid-belly ``t=0.5``) to keep local volume
    drift within ``NEG-MR01`` (``<= 3.0%``).

    Returns:
        ``(deformed_vertices, max_tension)`` with shapes ``(N, 3)`` and ``(N,)``.
    """
    pos = np.asarray(vertices, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ContractValidationError(
            f"vertices must have shape (N, 3), got {pos.shape}.",
            agent_fix_hint="Supply vertices as an (N, 3) array in meters.",
        )
    n_verts = pos.shape[0]
    if n_verts == 0:
        return np.zeros((0, 3), dtype=dtype), np.zeros((0,), dtype=dtype)

    acts = np.asarray(activations, dtype=np.float64).reshape(-1)
    if acts.shape[0] != len(fibers):
        raise ContractValidationError(
            f"activations length ({acts.shape[0]}) must match fibers length ({len(fibers)}).",
            agent_fix_hint="Pass one activation scalar per MuscleFiberSpec.",
        )

    if mask_weights is None:
        mask_w = np.ones(n_verts, dtype=np.float64)
    else:
        mask_w = np.clip(np.asarray(mask_weights, dtype=np.float64).reshape(-1), 0.0, 1.0)
        if mask_w.shape[0] != n_verts:
            raise ContractValidationError(
                f"mask_weights length ({mask_w.shape[0]}) must match vertex count ({n_verts}).",
                agent_fix_hint="Pass one mask weight per vertex.",
            )

    total_bulge = np.zeros((n_verts, 3), dtype=np.float64)
    max_tension = np.zeros(n_verts, dtype=np.float64)
    comp_basis = np.zeros((n_verts, 3), dtype=np.float64)

    count = min(len(fibers), MAX_GPU_MUSCLE_FIBERS)
    for f_idx in range(count):
        fib = fibers[f_idx]
        act = float(np.clip(acts[f_idx], 0.0, 1.0))
        if act <= 1e-4:
            continue

        orig = np.asarray(fib.origin_local, dtype=np.float64)
        ins = np.asarray(fib.insertion_local, dtype=np.float64)
        seg = ins - orig
        seg_len_sq = float(np.dot(seg, seg))
        if seg_len_sq <= 1e-8:
            continue

        t = np.clip(np.sum((pos - orig[None, :]) * seg[None, :], axis=-1) / seg_len_sq, 0.0, 1.0)
        closest = orig[None, :] + t[:, None] * seg[None, :]
        radial = pos - closest
        dist = np.linalg.norm(radial, axis=-1)
        radius = max(float(fib.influence_radius_mm) * 1e-3, 1e-4)

        inside = dist < radius
        if not bool(np.any(inside)):
            continue

        t_in = t[inside]
        dist_in = dist[inside]
        radial_in = radial[inside]
        mask_in = mask_w[inside]

        # Exact muscle_deform_pass.slang lines 76-87
        belly_env = np.sin(_SHADER_PI * t_in)
        u = np.clip(1.0 - dist_in / radius, 0.0, 1.0)
        falloff = np.power(u, max(float(fib.falloff_power), 0.25))
        env = belly_env * falloff * act * mask_in

        pref_raw = np.asarray(fib.preferred_bulge_dir, dtype=np.float64) + _SHADER_Z_BIAS
        pref_dir = pref_raw / max(float(np.linalg.norm(pref_raw)), 1e-12)

        radial_dir = np.where(
            (dist_in > 1e-5)[:, None],
            radial_in / np.maximum(dist_in, 1e-12)[:, None],
            pref_dir[None, :],
        )
        lerped = radial_dir * 0.65 + pref_dir[None, :] * 0.35 + _SHADER_Z_BIAS[None, :]
        bulge_dir = lerped / np.maximum(np.linalg.norm(lerped, axis=-1, keepdims=True), 1e-12)

        max_radial_m = float(fib.max_radial_bulge_mm) * 1e-3
        bulge_gain = max(float(fib.bulge_gain), 0.0)
        bulge_meters = max_radial_m * bulge_gain * env

        total_bulge[inside] += bulge_dir * bulge_meters[:, None]
        max_tension[inside] = np.maximum(max_tension[inside], env)

        if isovolumetric_compensation:
            seg_len = float(np.sqrt(seg_len_sq))
            seg_unit = seg / seg_len
            # Axial belly shortening + musculotendinous shoulder taper; vanishes at mid-belly t=0.5.
            shoulder = np.clip(1.0 - belly_env, 0.0, 1.0)
            axial_vec = (
                -(t_in - 0.5)[:, None] * seg_unit[None, :] * (falloff * act * mask_in)[:, None]
            )
            taper_vec = -radial_dir * (shoulder * falloff * act * mask_in)[:, None]
            comp_scale = max_radial_m * bulge_gain
            comp_basis[inside] += comp_scale * (
                axial_vec * (seg_len / max(radius, 1e-3)) + taper_vec
            )

    deformed = pos + total_bulge
    if isovolumetric_compensation and bool(np.any(comp_basis != 0.0)):
        if faces is not None and np.asarray(faces).size > 0:
            v_rest = compute_signed_mesh_volume(pos, faces)
            v_bulged = compute_signed_mesh_volume(deformed, faces)
            if abs(v_rest) > 1e-12:
                drift = abs(v_bulged - v_rest) / abs(v_rest) * 100.0
                if drift > 0.25:
                    # 4-step bounded secant solve on alpha for exact closed-mesh volume conservation
                    a0 = 0.0
                    f0 = v_bulged - v_rest
                    a1 = 0.5
                    f1 = compute_signed_mesh_volume(deformed + a1 * comp_basis, faces) - v_rest
                    best_a = a0 if abs(f0) <= abs(f1) else a1
                    best_err = min(abs(f0), abs(f1))
                    for _ in range(5):
                        denom = f1 - f0
                        if abs(denom) < 1e-15:
                            break
                        a2 = float(np.clip(a1 - f1 * (a1 - a0) / denom, -3.0, 6.0))
                        f2 = compute_signed_mesh_volume(deformed + a2 * comp_basis, faces) - v_rest
                        if abs(f2) < best_err:
                            best_err = abs(f2)
                            best_a = a2
                        a0, f0 = a1, f1
                        a1, f1 = a2, f2
                        if best_err / abs(v_rest) * 100.0 < min(
                            0.25, target_max_volume_drift_pct * 0.2
                        ):
                            break
                    deformed = deformed + best_a * comp_basis
                    # If axial+shoulder basis alone did not satisfy NEG-MR01 (e.g. very broad bulge),
                    # apply subtle uniform centroid scale to close remaining volume residual.
                    v_post = compute_signed_mesh_volume(deformed, faces)
                    post_drift = abs(v_post - v_rest) / abs(v_rest) * 100.0
                    if post_drift > target_max_volume_drift_pct * 0.8 and v_post * v_rest > 0.0:
                        centroid = np.mean(deformed, axis=0, keepdims=True)
                        s_iso = float((v_rest / v_post) ** (1.0 / 3.0))
                        deformed = centroid + (deformed - centroid) * s_iso
        else:
            # Analytical first-order isovolumetric compensation when mesh topology is absent
            deformed = deformed + 0.45 * comp_basis

    clamped_tension = np.clip(max_tension, 0.0, 1.0)
    return deformed.astype(dtype), clamped_tension.astype(dtype)


def deform_vertices_legacy_single_axis(
    vertices: np.ndarray,
    *,
    contraction: float,
    radial_bulge_gain: float = 1.0,
    axis: tuple[float, float, float] = (0.0, 1.0, 0.0),
    mask_weights: np.ndarray | None = None,
    dtype: type[np.floating[Any]] = np.float32,
) -> np.ndarray:
    """Exact mirror of ``muscle_deform_pass.slang`` legacy single-axis isochoric mode (``flags == 0``)."""
    pos = np.asarray(vertices, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ContractValidationError(
            f"vertices must have shape (N, 3), got {pos.shape}.",
            agent_fix_hint="Supply vertices as an (N, 3) array.",
        )
    n_verts = pos.shape[0]
    mask_w = (
        np.ones(n_verts, dtype=np.float64)
        if mask_weights is None
        else np.clip(np.asarray(mask_weights, dtype=np.float64).reshape(-1), 0.0, 1.0)
    )
    ax_raw = np.asarray(axis, dtype=np.float64) + np.array([0.0, 1e-5, 0.0], dtype=np.float64)
    ax = ax_raw / max(float(np.linalg.norm(ax_raw)), 1e-12)
    c_clamped = float(np.clip(contraction, 0.0, 0.45))
    axial_scale = np.maximum(1.0 - c_clamped * 0.25 * mask_w, 0.55)
    radial_scale = 1.0 / np.sqrt(axial_scale)
    eff_radial = 1.0 + (radial_scale - 1.0) * (float(np.clip(radial_bulge_gain, 0.0, 1.0)) * mask_w)
    axial_proj = np.sum(pos * ax[None, :], axis=-1)
    radial_vec = pos - axial_proj[:, None] * ax[None, :]
    out_pos = (axial_proj * axial_scale)[:, None] * ax[None, :] + radial_vec * eff_radial[:, None]
    return out_pos.astype(dtype)


__all__ = [
    "compute_fiber_activation",
    "compute_signed_mesh_volume",
    "compute_volume_drift_pct",
    "deform_vertices_legacy_single_axis",
    "deform_vertices_multi_fiber",
]
