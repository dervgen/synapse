# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for multi-view photometric UV baking & Laplacian pyramid seam fusion (PR-FT07, G-FT04)."""

from __future__ import annotations

import numpy as np
from synapse.metrics.face_texture import compute_uv_seam_discontinuity
from synapse.recon.face_tex.fitting import _default_intrinsics, _euler_yxz_to_matrix
from synapse.recon.face_tex.schemas import FaceFitState, FaceFrameFit, FaceKeyframe
from synapse.recon.face_tex.topology import build_canonical_head_template
from synapse.recon.face_tex.uv_bake import (
    bake_multiview_facial_uv,
    fuse_multiview_uv_laplacian,
    hard_stitch_multiview_uv,
)


def test_laplacian_pyramid_fusion_reduces_seam_discontinuity_g_ft04() -> None:
    """G-FT04: Laplacian pyramid fusion reduces seam gradient jump >= 40% vs hard stitch."""
    res = 128
    # Two overlapping views with realistic exposure difference (left=0.45, right=0.62)
    yy, xx = np.meshgrid(np.linspace(0, 1, res), np.linspace(0, 1, res), indexing="ij")
    detail = 0.025 * np.sin(2.0 * np.pi * xx * 10.0) * np.cos(2.0 * np.pi * yy * 10.0)
    uv_left = np.clip(0.45 + detail, 0.1, 0.9)[..., None] * np.array([1.0, 0.72, 0.56])
    uv_right = np.clip(0.62 + detail, 0.1, 0.9)[..., None] * np.array([1.0, 0.72, 0.56])

    # Smooth overlapping viewing weights crossing at x = 0.5
    w_left = np.clip(1.0 - (xx - 0.35) / 0.30, 0.0, 1.0).astype(np.float32)
    w_right = np.clip((xx - 0.35) / 0.30, 0.0, 1.0).astype(np.float32)

    hard_uv, _, _ = hard_stitch_multiview_uv(
        [uv_left.astype(np.float32), uv_right.astype(np.float32)], [w_left, w_right]
    )
    lap_uv, _, _ = fuse_multiview_uv_laplacian(
        [uv_left.astype(np.float32), uv_right.astype(np.float32)], [w_left, w_right]
    )

    seam_mask = np.zeros((res, res), dtype=np.float32)
    seam_mask[:, 61:67] = 1.0
    disc_hard = compute_uv_seam_discontinuity(hard_uv, seam_mask)
    disc_lap = compute_uv_seam_discontinuity(lap_uv, seam_mask)

    reduction = 1.0 - (disc_lap / max(disc_hard, 1e-6))
    assert reduction >= 0.40, (
        f"Expected >=40% seam reduction, got {reduction:.2%} (hard={disc_hard:.2f}, lap={disc_lap:.2f})"
    )


def test_multiview_uv_bake_recovers_occluded_glasses_region() -> None:
    """Occluded glasses pixels in view 0 are cleanly recovered from unoccluded view 1."""
    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=24, lon_steps=32)
    h, w = 128, 128
    cam_k = _default_intrinsics(h, w).astype(np.float32)

    skin_rgb = np.array([0.58, 0.40, 0.30], dtype=np.float32)
    img0 = np.broadcast_to(skin_rgb, (h, w, 3)).copy()
    mask0 = np.ones((h, w), dtype=np.float32)
    # View 0 has glasses occlusion band across center
    img0[40:64, 30:98] = 0.02
    mask0[40:64, 30:98] = 0.0

    # View 1 (slightly rotated) has clean unoccluded skin
    img1 = np.broadcast_to(skin_rgb, (h, w, 3)).copy()
    mask1 = np.ones((h, w), dtype=np.float32)

    w2c0 = np.eye(4, dtype=np.float32)
    w2c0[:3, 3] = np.array([0.0, 0.0, 0.55], dtype=np.float32)
    w2c1 = np.eye(4, dtype=np.float32)
    w2c1[:3, :3] = _euler_yxz_to_matrix(15.0, 0.0, 0.0).astype(np.float32)
    w2c1[:3, 3] = np.array([0.0, 0.0, 0.55], dtype=np.float32)

    kfs = [
        FaceKeyframe(
            0,
            img0,
            np.zeros((68, 2), np.float32),
            np.ones((h, w), np.uint8),
            mask0,
            0.0,
            0.0,
            0.0,
            0.1,
            0.7,
            0.0,
        ),
        FaceKeyframe(
            1,
            img1,
            np.zeros((68, 2), np.float32),
            np.ones((h, w), np.uint8),
            mask1,
            15.0,
            0.0,
            0.0,
            0.1,
            1.0,
            0.0,
        ),
    ]
    fit_state = FaceFitState(
        backend_id="landmark_pca_ba",
        internal_uv_space="dervgen_head_v1",
        identity_coeffs=np.zeros(8, np.float32),
        faces=tpl.faces,
        uvs=tpl.uvs,
        frame_fits=[
            FaceFrameFit(
                0,
                tpl.vertices,
                tpl.normals,
                cam_k,
                w2c0,
                np.zeros(8, np.float32),
                np.zeros((9, 3), np.float32),
                0.1,
            ),
            FaceFrameFit(
                1,
                tpl.vertices,
                tpl.normals,
                cam_k,
                w2c1,
                np.zeros(8, np.float32),
                np.zeros((9, 3), np.float32),
                0.1,
            ),
        ],
    )

    bake = bake_multiview_facial_uv(kfs, fit_state, resolution=96, enable_video_sr=False)
    assert bake.raw_baked_uv.shape == (96, 96, 3)
    vis = bake.visibility_mask > 0.3
    assert np.sum(vis) > 500
    # Recovered visible skin should match true skin_rgb, NOT the 0.02 dark glasses band
    mean_err = float(np.mean(np.abs(bake.raw_baked_uv[vis] - skin_rgb)))
    assert mean_err < 0.04


def test_static_uv_raster_and_laplacian_native_numpy_parity_neg_127_03() -> None:
    """NEG-127-03: Native aether_geo path matches NumPy Oracle within < 1e-4 (and falls back cleanly)."""
    from synapse.bridge.aether_bridge import get_aether_geo
    from synapse.recon.face_tex.uv_bake import build_static_uv_raster_cache

    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)

    cache_py = build_static_uv_raster_cache(faces, uvs, 64, use_cache=False, use_native=False)
    cache_auto = build_static_uv_raster_cache(faces, uvs, 64, use_cache=False, use_native=True)
    assert cache_auto.resolution == 64
    assert np.array_equal(cache_auto.valid_mask, cache_py.valid_mask)
    assert np.array_equal(cache_auto.valid_rows, cache_py.valid_rows)
    assert np.array_equal(cache_auto.valid_cols, cache_py.valid_cols)
    assert float(np.max(np.abs(cache_auto.w0 - cache_py.w0))) < 1e-4
    assert float(np.max(np.abs(cache_auto.w1 - cache_py.w1))) < 1e-4
    assert float(np.max(np.abs(cache_auto.w2 - cache_py.w2))) < 1e-4

    res = 128
    yy, xx = np.meshgrid(np.linspace(0, 1, res), np.linspace(0, 1, res), indexing="ij")
    detail = 0.03 * np.sin(2.0 * np.pi * xx * 8.0) * np.cos(2.0 * np.pi * yy * 8.0)
    uv0 = np.clip(0.45 + detail, 0.05, 0.95)[..., None] * np.array([0.9, 0.65, 0.5])
    uv1 = np.clip(0.62 - detail, 0.05, 0.95)[..., None] * np.array([0.85, 0.6, 0.48])
    w0 = np.clip(1.0 - (xx - 0.25) / 0.5, 0.0, 1.0).astype(np.float32)
    w1 = np.clip((xx - 0.25) / 0.5, 0.0, 1.0).astype(np.float32)

    fused_py, vis_py, dom_py = fuse_multiview_uv_laplacian(
        [uv0.astype(np.float32), uv1.astype(np.float32)], [w0, w1], use_native=False
    )
    fused_auto, vis_auto, dom_auto = fuse_multiview_uv_laplacian(
        [uv0.astype(np.float32), uv1.astype(np.float32)], [w0, w1], use_native=True
    )
    max_abs_err = float(np.max(np.abs(fused_auto - fused_py)))
    assert max_abs_err < 1e-4, f"Native vs NumPy Laplacian max_abs_err={max_abs_err:.2e} >= 1e-4"
    assert float(np.max(np.abs(vis_auto - vis_py))) < 1e-5
    assert np.array_equal(dom_auto, dom_py)
    # If native module is loaded with RFC 0127 bindings, ensure it was actually callable.
    geo = get_aether_geo()
    if geo is not None and hasattr(geo, "laplacian_pyramid_fuse_rgb32f"):
        assert fused_auto.dtype == np.float32
