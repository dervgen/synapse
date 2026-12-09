# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for analytical facial SH2 delighting, symmetry/Poisson completion & PBR (PR-FT08, G-FT05, NEG-FT03)."""

from __future__ import annotations

import numpy as np
from synapse.metrics.face_texture import (
    compute_light_flip_invariance,
    compute_skin_physical_plausibility,
)
from synapse.recon.face_tex.delight_pbr import (
    complete_occluded_uv_classical,
    decompose_skin_pbr_classical,
    delight_facial_uv_analytical,
)
from synapse.recon.face_tex.topology import (
    build_anatomical_region_masks,
    build_canonical_head_template,
)
from synapse.recon.face_tex.uv_bake import rasterize_uv_geometry


def test_delighting_light_flip_invariance_g_ft05() -> None:
    """G-FT05: Opposite left-key vs right-key lit faces yield consistent delit albedo."""
    res = 128
    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=28, lon_steps=40)
    _, nrm_uv, valid = rasterize_uv_geometry(tpl.vertices, tpl.normals, tpl.faces, tpl.uvs, res)

    # True textured skin albedo with freckles & pigment variations
    yy, xx = np.meshgrid(np.linspace(0, 1, res), np.linspace(0, 1, res), indexing="ij")
    gt_albedo = np.stack(
        [
            0.54 + 0.04 * np.sin(2.0 * np.pi * xx * 3.0),
            0.37 + 0.03 * np.cos(2.0 * np.pi * yy * 3.0),
            0.27 + 0.02 * np.sin(2.0 * np.pi * (xx + yy) * 4.0),
        ],
        axis=-1,
    ).astype(np.float32)

    # Frontal face visibility mask (cos_z > 0.15)
    vis = np.where(valid & (nrm_uv[..., 2] > 0.15), np.clip(nrm_uv[..., 2], 0.0, 1.0), 0.0).astype(
        np.float32
    )

    # Opposite strong directional key lights + ambient fill
    l_left = np.array([-0.75, 0.20, 0.63], dtype=np.float64)
    l_left /= np.linalg.norm(l_left)
    l_right = np.array([0.75, 0.20, 0.63], dtype=np.float64)
    l_right /= np.linalg.norm(l_right)

    shade_left = 0.35 + 0.85 * np.clip(np.sum(nrm_uv * l_left[None, None, :], axis=-1), 0.0, 1.0)
    shade_right = 0.35 + 0.85 * np.clip(np.sum(nrm_uv * l_right[None, None, :], axis=-1), 0.0, 1.0)

    lit_left = np.clip(gt_albedo * shade_left[..., None], 0.0, 1.0).astype(np.float32)
    lit_right = np.clip(gt_albedo * shade_right[..., None], 0.0, 1.0).astype(np.float32)

    raw_flip_de = compute_light_flip_invariance(lit_left, lit_right, vis)
    assert raw_flip_de > 10.0, (
        f"Synthetic opposite lights should have strong difference, got {raw_flip_de:.2f}"
    )

    delit_left, _, _ = delight_facial_uv_analytical(lit_left, nrm_uv, vis)
    delit_right, _, _ = delight_facial_uv_analytical(lit_right, nrm_uv, vis)

    delit_flip_de = compute_light_flip_invariance(delit_left, delit_right, vis)
    assert delit_flip_de <= 4.5, f"Light-flip albedo DeltaE00 too high: {delit_flip_de:.2f}"
    assert delit_flip_de < raw_flip_de * 0.35


def test_uv_completion_protects_visible_pixels_neg_ft03_and_pbr_plausibility() -> None:
    res = 128
    yy, xx = np.meshgrid(np.linspace(0, 1, res), np.linspace(0, 1, res), indexing="ij")
    albedo = np.stack(
        [
            0.55 + 0.03 * np.sin(2.0 * np.pi * xx * 5.0),
            0.38 + 0.02 * np.cos(2.0 * np.pi * yy * 5.0),
            0.29 + 0.02 * np.sin(2.0 * np.pi * (xx + yy) * 4.0),
        ],
        axis=-1,
    ).astype(np.float32)
    # Add distinctive freckle on right cheek (high confidence visible)
    albedo[56:62, 74:80] = np.array([0.28, 0.18, 0.13], dtype=np.float32)

    # Simulate single-image visibility: center + right visible, outer edges + left cheek hole occluded
    vis = np.zeros((res, res), dtype=np.float32)
    vis[20:108, 30:104] = 0.92
    vis[48:76, 36:52] = 0.0  # Occluded left cheek hole -> mirrored from right cheek!

    masked_in = np.where((vis > 0.1)[..., None], albedo, 0.0).astype(np.float32)
    completed = complete_occluded_uv_classical(masked_in, vis, visible_protect_threshold=0.85)

    # NEG-FT03: High-confidence visible region must have DeltaE00 <= 1.5 (exact lock -> ~0.0)
    high_vis = vis >= 0.85
    de_vis = compute_light_flip_invariance(completed, albedo, high_vis)
    assert de_vis <= 1.5, f"Visible region drifted during UV completion: DeltaE00={de_vis:.3f}"
    # Occluded region must be filled with plausible skin tone (no black holes)
    assert float(np.min(completed)) >= 0.04

    # Full 10-channel classical PBR decomposition
    pack = decompose_skin_pbr_classical(
        completed,
        np.zeros((res, res), dtype=np.float32),
        "dervgen_head_v1",
        visibility_mask=vis,
    )
    regions = build_anatomical_region_masks("dervgen_head_v1", res)
    tzone = np.clip(regions["forehead_tzone"] + regions["nose_tzone"], 0.0, 1.0)
    cheeks = np.clip(regions["left_cheek"] + regions["right_cheek"], 0.0, 1.0)
    phys = compute_skin_physical_plausibility(
        pack.albedo,
        pack.normal,
        pack.roughness,
        micro_normal=pack.micro_normal,
        tzone_mask=tzone,
        cheek_mask=cheeks,
    )
    assert phys["albedo_phys_range_pass"] >= 0.99
    assert phys["normal_unit_err"] < 1e-3
    assert phys["tzone_roughness_contrast"] > 0.05
    assert phys["pore_psd_score"] > 0.4
    assert pack.displacement.shape == (res, res)
    assert float(np.min(pack.displacement)) >= 0.0 and float(np.max(pack.displacement)) <= 1.0


def test_delight_analytical_asymmetric_views_fitz_vi_neg_ft09() -> None:
    """NEG-FT09: Symmetric frontal SH2 gain anchoring prevents left/right bias on asymmetric dark-skin views."""
    res = 64
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, res), np.linspace(-1.0, 1.0, res), indexing="ij")
    r2 = xx * xx + yy * yy
    # Asymmetric visible mask skewed heavily to the left half (simulating asymmetric video orbit)
    vis = np.where((r2 < 0.85) & (xx < 0.25), 0.9, 0.0).astype(np.float32)
    nz = np.sqrt(np.clip(1.0 - r2, 0.05, 1.0))
    nrm = np.stack([xx, yy, nz], axis=-1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-8)

    # Fitzpatrick VI deep skin albedo
    true_albedo = np.broadcast_to(
        np.array([0.16, 0.095, 0.068], dtype=np.float64), (res, res, 3)
    ).copy()
    l_left = np.array([-0.75, 0.25, 0.61], dtype=np.float64)
    l_left /= np.linalg.norm(l_left)
    l_right = np.array([0.75, 0.25, 0.61], dtype=np.float64)
    l_right /= np.linalg.norm(l_right)

    shade_l = 0.22 + 0.95 * np.clip(np.sum(nrm * l_left[None, None, :], axis=-1), 0.0, 1.0)
    shade_r = 0.22 + 0.95 * np.clip(np.sum(nrm * l_right[None, None, :], axis=-1), 0.0, 1.0)
    rad_l = np.clip(true_albedo * shade_l[..., None], 0.0, 1.0).astype(np.float32)
    rad_r = np.clip(true_albedo * shade_r[..., None], 0.0, 1.0).astype(np.float32)

    delit_l, _, _ = delight_facial_uv_analytical(rad_l, nrm.astype(np.float32), vis)
    delit_r, _, _ = delight_facial_uv_analytical(rad_r, nrm.astype(np.float32), vis)

    de_flip = compute_light_flip_invariance(delit_l, delit_r, vis > 0.25)
    assert de_flip <= 2.5, (
        f"Asymmetric dark-skin light-flip invariance drifted: DeltaE00={de_flip:.3f} (> 2.5)"
    )
