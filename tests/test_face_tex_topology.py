# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for canonical head templates and cross-topology UVTransferLUT (PR-FT02, G-FT02, NEG-FT06)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from synapse.errors import AssetNotFoundError, ExitCode
from synapse.metrics.image_quality import psnr_db
from synapse.recon.face_tex.topology import (
    build_anatomical_pbr_priors,
    build_anatomical_region_masks,
    build_canonical_head_template,
    build_uv_transfer_lut,
    transfer_scalar_or_color_map,
    transfer_tangent_normal_map,
)


def test_canonical_head_template_geometry_and_priors() -> None:
    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=28, lon_steps=40)
    assert tpl.vertices.ndim == 2 and tpl.vertices.shape[1] == 3
    assert tpl.faces.ndim == 2 and tpl.faces.shape[1] == 3
    assert tpl.uvs.shape == (tpl.vertices.shape[0], 2)
    assert tpl.landmark_indices.shape == (68,)
    assert tpl.id_basis.shape == (8, tpl.vertices.shape[0], 3)
    assert tpl.expr_basis.shape == (8, tpl.vertices.shape[0], 3)

    # Tangent frame orthonormality
    assert np.allclose(np.linalg.norm(tpl.normals, axis=-1), 1.0, atol=1e-4)
    assert np.allclose(np.linalg.norm(tpl.tangents, axis=-1), 1.0, atol=1e-4)
    assert np.allclose(np.sum(tpl.normals * tpl.tangents, axis=-1), 0.0, atol=1e-4)

    # Deform produces distinct finite geometry
    deformed = tpl.deform(
        id_coeffs=np.array([1.0, -0.5, 0.3], dtype=np.float32),
        expr_coeffs=np.array([0.8, 0.0, 0.0, 0.5], dtype=np.float32),
    )
    assert deformed.shape == tpl.vertices.shape
    assert float(np.max(np.abs(deformed - tpl.vertices))) > 0.005

    masks = build_anatomical_region_masks("dervgen_head_v1", 64)
    assert len(masks) == 12
    priors = build_anatomical_pbr_priors("dervgen_head_v1", 64)
    # T-zone should be smoother (lower roughness) than cheeks
    tz = priors["tzone"] > 0.4
    ck = (masks["left_cheek"] + masks["right_cheek"]) > 0.4
    assert float(np.mean(priors["roughness"][ck])) > float(np.mean(priors["roughness"][tz])) + 0.05


def test_cross_topology_roundtrip_albedo_and_normal_g_ft02(tmp_path: Path) -> None:
    res = 128
    src = build_canonical_head_template("dervgen_head_v1", lat_steps=28, lon_steps=40)
    dst = build_canonical_head_template("flame_2023", lat_steps=28, lon_steps=40)

    lut_fwd = build_uv_transfer_lut(src, dst, resolution=res)
    lut_bwd = build_uv_transfer_lut(dst, src, resolution=res)

    # Save/load roundtrip of LUT
    lut_path = lut_fwd.save_npz(tmp_path / "lut.npz")
    lut_loaded = lut_fwd.load_npz(lut_path)
    assert np.allclose(lut_loaded.src_u, lut_fwd.src_u)
    assert np.array_equal(lut_loaded.valid_mask, lut_fwd.valid_mask)

    # Smooth synthetic skin albedo pattern
    yy, xx = np.meshgrid(np.linspace(0, 1, res), np.linspace(0, 1, res), indexing="ij")
    albedo_src = np.stack(
        [
            0.55 + 0.12 * np.sin(2.0 * np.pi * xx),
            0.38 + 0.10 * np.cos(2.0 * np.pi * yy),
            0.28 + 0.08 * np.sin(2.0 * np.pi * (xx + yy)),
        ],
        axis=-1,
    ).astype(np.float32)

    albedo_dst = transfer_scalar_or_color_map(albedo_src, lut_loaded)
    albedo_rt = transfer_scalar_or_color_map(albedo_dst, lut_bwd)

    # Interior facial core mask (avoid extreme border padding edge)
    interior = np.zeros((res, res), dtype=bool)
    interior[16:-16, 16:-16] = True
    eval_mask = interior & lut_bwd.valid_mask
    assert np.any(eval_mask)

    rt_psnr = psnr_db(albedo_rt[eval_mask], albedo_src[eval_mask], data_range=1.0)
    assert rt_psnr >= 38.0, f"Roundtrip Albedo PSNR too low: {rt_psnr:.2f} dB"

    # Tangent normal roundtrip error <= 1.5 deg
    nx = 0.25 * np.sin(2.0 * np.pi * xx)
    ny = 0.20 * np.cos(2.0 * np.pi * yy)
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.1, 1.0))
    nrm_src = np.stack([nx, ny, nz], axis=-1).astype(np.float32)

    nrm_dst = transfer_tangent_normal_map(nrm_src, lut_loaded)
    nrm_rt = transfer_tangent_normal_map(nrm_dst, lut_bwd)
    dots = np.clip(np.sum(nrm_rt[eval_mask] * nrm_src[eval_mask], axis=-1), -1.0, 1.0)
    ang_err_deg = float(np.mean(np.degrees(np.arccos(dots))))
    assert ang_err_deg <= 1.5, f"Roundtrip normal error too high: {ang_err_deg:.3f} deg"


def test_rotated_uv_tangent_normal_rotation_neg_ft06() -> None:
    """NEG-FT06: 90-degree rotated destination UV must rotate tangent normals accurately."""
    res = 96
    src = build_canonical_head_template(
        "dervgen_head_v1", lat_steps=26, lon_steps=36, uv_rotation_deg=0.0
    )
    dst_rot = build_canonical_head_template(
        "dervgen_head_v1", lat_steps=26, lon_steps=36, uv_rotation_deg=90.0
    )

    lut_to_rot = build_uv_transfer_lut(src, dst_rot, resolution=res)
    lut_back = build_uv_transfer_lut(dst_rot, src, resolution=res)

    # Constant tilted tangent normal along +T (nx=0.6, ny=0.0, nz=0.8)
    nrm_src = np.zeros((res, res, 3), dtype=np.float32)
    nrm_src[..., 0] = 0.6
    nrm_src[..., 2] = 0.8

    # With tangent rotation enabled: roundtrip recovers original normal within < 1.0 deg
    nrm_rot_ok = transfer_tangent_normal_map(nrm_src, lut_to_rot, apply_tangent_rotation=True)
    nrm_back_ok = transfer_tangent_normal_map(nrm_rot_ok, lut_back, apply_tangent_rotation=True)

    # Without tangent rotation: rotated destination normal points ~90 deg wrong in XY plane
    nrm_rot_bad = transfer_tangent_normal_map(nrm_src, lut_to_rot, apply_tangent_rotation=False)

    interior = np.zeros((res, res), dtype=bool)
    interior[20:-20, 20:-20] = True
    m_dst = interior & lut_to_rot.valid_mask
    m_src = interior & lut_back.valid_mask

    # Comparing rotated-correct vs unrotated-wrong in dst space shows large angular error (> 30 deg)
    dots_bad = np.clip(np.sum(nrm_rot_ok[m_dst] * nrm_rot_bad[m_dst], axis=-1), -1.0, 1.0)
    err_unrotated_deg = float(np.mean(np.degrees(np.arccos(dots_bad))))
    assert err_unrotated_deg > 30.0

    # Correct tangent-rotated roundtrip achieves near-zero angular error (< 1.0 deg)
    dots_ok = np.clip(np.sum(nrm_back_ok[m_src] * nrm_src[m_src], axis=-1), -1.0, 1.0)
    err_rotated_deg = float(np.mean(np.degrees(np.arccos(dots_ok))))
    assert err_rotated_deg < 1.0


def test_barycentric_landmark_and_basis_evaluation() -> None:
    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=20, lon_steps=28)
    # Default mode: vertex-index fallback matches vertices[landmark_indices]
    lmk_idx_eval = tpl.evaluate_landmarks()
    assert np.allclose(lmk_idx_eval, tpl.vertices[tpl.landmark_indices])
    basis_idx_eval = tpl.evaluate_basis_at_landmarks(tpl.id_basis)
    assert np.allclose(basis_idx_eval, tpl.id_basis[:, tpl.landmark_indices, :])

    # Barycentric mode: exact weighted interpolation across 3 triangle corners
    v_count = tpl.vertices.shape[0]
    bary_idx = np.stack(
        [
            tpl.landmark_indices,
            (tpl.landmark_indices + 1) % v_count,
            (tpl.landmark_indices + 2) % v_count,
        ],
        axis=-1,
    ).astype(np.int32)
    bary_w = np.tile(np.array([0.5, 0.3, 0.2], dtype=np.float32), (68, 1))
    tpl.landmark_bary_indices = bary_idx
    tpl.landmark_bary_weights = bary_w

    expected_lmk = (
        0.5 * tpl.vertices[bary_idx[:, 0]].astype(np.float64)
        + 0.3 * tpl.vertices[bary_idx[:, 1]].astype(np.float64)
        + 0.2 * tpl.vertices[bary_idx[:, 2]].astype(np.float64)
    )
    assert np.allclose(tpl.evaluate_landmarks(), expected_lmk, atol=1e-6)

    expected_basis = (
        0.5 * tpl.id_basis[:, bary_idx[:, 0], :].astype(np.float64)
        + 0.3 * tpl.id_basis[:, bary_idx[:, 1], :].astype(np.float64)
        + 0.2 * tpl.id_basis[:, bary_idx[:, 2], :].astype(np.float64)
    )
    assert np.allclose(tpl.evaluate_basis_at_landmarks(tpl.id_basis), expected_basis, atol=1e-6)


def test_gnm_v3_offline_region_masks_and_fail_closed_template(tmp_path: Path) -> None:
    masks = build_anatomical_region_masks("gnm_v3", 64)
    assert len(masks) == 12
    priors = build_anatomical_pbr_priors("gnm_v3", 64)
    tz = priors["tzone"] > 0.4
    ck = (masks["left_cheek"] + masks["right_cheek"]) > 0.4
    assert float(np.mean(priors["roughness"][ck])) > float(np.mean(priors["roughness"][tz])) + 0.05

    # Without valid GNM weights, build_canonical_head_template("gnm_v3") fails closed (ExitCode 20)
    with pytest.raises(AssetNotFoundError) as exc_info:
        build_canonical_head_template("gnm_v3", gnm_weights_path=tmp_path / "missing_gnm_head.npz")
    assert exc_info.value.exit_code == ExitCode.RESOURCE_MISSING
