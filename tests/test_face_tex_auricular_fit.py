# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Tests for SYN-RFC-0082 PR-OG02: Auricular 20-pt cartilage refinement & real ray thickness."""

from __future__ import annotations

import numpy as np
import pytest
from synapse.errors import ExitCode, QualityGateError
from synapse.recon.face_tex.auricular_fit import (
    AURICULAR_LANDMARK_NAMES_20,
    AuricularLandmarks20,
    bake_auricular_ray_thickness,
    refine_auricular_cartilage,
    verify_auricular_thickness,
)
from synapse.recon.face_tex.topology import build_canonical_head_template


def _build_closed_box_mesh(
    center: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    uv_box: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a closed outward-facing box mesh (8 verts, 12 tris) mapped into ``uv_box``."""
    cx, cy, cz = center
    hx, hy, hz = half_extents
    u0, u1, v0, v1 = uv_box
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],  # 0
            [cx + hx, cy - hy, cz - hz],  # 1
            [cx + hx, cy + hy, cz - hz],  # 2
            [cx - hx, cy + hy, cz - hz],  # 3
            [cx - hx, cy - hy, cz + hz],  # 4
            [cx + hx, cy - hy, cz + hz],  # 5
            [cx + hx, cy + hy, cz + hz],  # 6
            [cx - hx, cy + hy, cz + hz],  # 7
        ],
        dtype=np.float32,
    )
    # Outward-facing CCW triangles for a closed solid box
    faces = np.array(
        [
            [4, 5, 6],
            [4, 6, 7],  # +Z front
            [1, 0, 3],
            [1, 3, 2],  # -Z back
            [5, 1, 2],
            [5, 2, 6],  # +X right
            [0, 4, 7],
            [0, 7, 3],  # -X left
            [7, 6, 2],
            [7, 2, 3],  # +Y top
            [0, 1, 5],
            [0, 5, 4],  # -Y bottom
        ],
        dtype=np.int32,
    )
    # Map front/back faces cleanly across the UV patch so UV rasterization covers the full box
    uvs = np.array(
        [
            [u0, v0],
            [u1, v0],
            [u1, v1],
            [u0, v1],
            [u0, v0],
            [u1, v0],
            [u1, v1],
            [u0, v1],
        ],
        dtype=np.float32,
    )
    return verts, faces, uvs


def test_auricular_cartilage_trigger_and_zero_non_ear_displacement() -> None:
    assert len(AURICULAR_LANDMARK_NAMES_20) == 20
    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=20, lon_steps=28)
    # Define ear vertex group on lateral flanks (|x| > 0.068 and |y| < 0.035)
    ear_mask = (np.abs(tpl.vertices[:, 0]) > 0.068) & (np.abs(tpl.vertices[:, 1]) < 0.035)
    assert int(np.sum(ear_mask)) >= 8

    # 1. Frontal-only observation (|yaw| = 30 < 45 deg) MUST NOT trigger refinement
    frontal_obs = AuricularLandmarks20(
        side="left",
        points_2d=np.linspace(10.0, 40.0, 40, dtype=np.float32).reshape(20, 2),
        yaw_deg=30.0,
    )
    res_skip = refine_auricular_cartilage(tpl.vertices, tpl.faces, ear_mask, [frontal_obs])
    assert res_skip.triggered is False
    assert res_skip.max_ear_displacement_m == 0.0
    assert res_skip.max_non_ear_displacement_m == 0.0
    assert np.array_equal(res_skip.refined_vertices, tpl.vertices)

    # 2. Side-profile observation (|yaw| = 60 >= 45 deg) triggers Laplacian ear-only refinement
    ear_pts = tpl.vertices[ear_mask & (tpl.vertices[:, 0] > 0.0)]
    pick_idx = np.linspace(0, ear_pts.shape[0] - 1, 20).astype(np.int64)
    target_3d = ear_pts[pick_idx].copy()
    target_3d[:, 0] += 0.005  # 5 mm lateral helix flare
    side_obs = AuricularLandmarks20(
        side="left",
        points_2d=np.linspace(10.0, 50.0, 40, dtype=np.float32).reshape(20, 2),
        points_3d=target_3d,
        yaw_deg=60.0,
    )
    res_fit = refine_auricular_cartilage(tpl.vertices, tpl.faces, ear_mask, [side_obs])
    assert res_fit.triggered is True
    assert res_fit.side_profile_yaws_deg == (60.0,)
    assert res_fit.max_ear_displacement_m > 0.0005
    assert res_fit.max_ear_displacement_m <= 0.012 + 1e-6
    # Hard invariant: EVERY non-ear vertex has strictly 0.0 displacement!
    assert res_fit.max_non_ear_displacement_m == 0.0
    assert np.array_equal(res_fit.refined_vertices[~ear_mask], tpl.vertices[~ear_mask])


def test_bake_auricular_ray_thickness_thin_ear_vs_thick_cranium_and_neg_og03() -> None:
    # Synthesize a closed 3D cranium (160 mm thick) + thin left & right ear cartilage sheets (6 mm thick)
    v_cr, f_cr, uv_cr = _build_closed_box_mesh(
        center=(0.0, 0.0, 0.0),
        half_extents=(0.080, 0.100, 0.085),
        uv_box=(0.35, 0.65, 0.35, 0.75),
    )
    v_el, f_el, uv_el = _build_closed_box_mesh(
        center=(-0.095, 0.0, 0.0),
        half_extents=(0.012, 0.032, 0.003),  # 6 mm thick thin cartilage sheet along Z
        uv_box=(0.05, 0.25, 0.35, 0.70),
    )
    v_er, f_er, uv_er = _build_closed_box_mesh(
        center=(0.095, 0.0, 0.0),
        half_extents=(0.012, 0.032, 0.003),
        uv_box=(0.75, 0.95, 0.35, 0.70),
    )

    verts = np.concatenate([v_cr, v_el, v_er], axis=0)
    faces = np.concatenate([f_cr, f_el + 8, f_er + 16], axis=0)
    uvs = np.concatenate([uv_cr, uv_el, uv_er], axis=0)

    res = 48
    yy, xx = np.meshgrid(np.linspace(0, 1, res), np.linspace(0, 1, res), indexing="ij")
    ear_uv_mask = (
        (((xx >= 0.06) & (xx <= 0.24)) | ((xx >= 0.76) & (xx <= 0.94)))
        & (yy >= 0.36)
        & (yy <= 0.69)
    )
    cran_uv_mask = (xx >= 0.38) & (xx <= 0.62) & (yy >= 0.38) & (yy <= 0.72)

    baked = bake_auricular_ray_thickness(
        verts,
        faces,
        uvs,
        resolution=res,
        rays_per_texel=8,
        ear_uv_mask=ear_uv_mask.astype(np.float32),
        cranial_uv_mask=cran_uv_mask.astype(np.float32),
    )
    assert baked.rays_per_texel >= 8
    assert baked.thickness_map.shape == (res, res)
    assert baked.ao_cavity_map.shape == (res, res)
    assert np.all(np.isfinite(baked.thickness_map))
    assert np.all(np.isfinite(baked.ao_cavity_map))
    # Thin ear helix/lobe has high transmission vs low cranial transmission
    assert baked.ear_helix_lobe_mean >= 0.70
    assert baked.cranial_mastoid_mean <= 0.25
    assert baked.thickness_contrast >= 0.45

    gate = verify_auricular_thickness(
        baked.thickness_map,
        ear_uv_mask=ear_uv_mask.astype(np.float32),
        cranial_uv_mask=cran_uv_mask.astype(np.float32),
    )
    assert gate["passed"] is True
    assert float(gate["thickness_contrast"]) >= 0.25


def test_neg_og03_fault_injection_rejects_flat_and_inverted_thickness_maps() -> None:
    res = 48
    # 1. Constant/flat thickness map MUST fail NEG-OG03 with ExitCode 40
    flat_map = np.full((res, res), 0.50, dtype=np.float32)
    with pytest.raises(QualityGateError) as exc_flat:
        verify_auricular_thickness(flat_map, uv_space="dervgen_head_v1")
    assert exc_flat.value.exit_code == ExitCode.CIRCUIT_BREAKER

    # 2. Inverted thickness map (cranial brighter than ear) MUST fail NEG-OG03 with ExitCode 40
    _yy, xx = np.meshgrid(np.linspace(0, 1, res), np.linspace(0, 1, res), indexing="ij")
    inverted = np.where((xx >= 0.35) & (xx <= 0.65), 0.85, 0.20).astype(np.float32)
    with pytest.raises(QualityGateError) as exc_inv:
        verify_auricular_thickness(inverted, uv_space="dervgen_head_v1")
    assert exc_inv.value.exit_code == ExitCode.CIRCUIT_BREAKER
