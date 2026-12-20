"""Tests for PLAN-0285 PR-285-07: aether-py 0.36.0 SSOT & fail-closed color_space (NEG-285-06)."""

from __future__ import annotations

import numpy as np
import pytest
from synapse.bridge.aether_bridge import (
    native_brown_conrady_distort_norm,
    native_brown_conrady_undistort_norm,
    native_compute_delta_e_itp,
    native_compute_hdr_flip,
    native_compute_pu21_psnr,
    native_hejl_burgess_filmic,
    native_khronos_pbr_neutral,
)
from synapse.recon._delight_color_ops import (
    ColorSpaceDesc,
    _delta_e_00,
    _ensure_linear,
    _rgb_to_lab,
)
from synapse.recon.face_tex.ingest import _ensure_linear_float32
from synapse.render_core.camera_math import (
    distort_brown_conrady_norm,
    undistort_brown_conrady_norm,
)
from synapse.style.aces_color import (
    ciede2000_delta_e,
    rgb_to_lab,
    tonemap_khronos_pbr_neutral,
)


def test_ensure_linear_fail_closed_neg_285_06() -> None:
    """Unlabeled arrays must raise ValueError; explicit linear dark albedo stays exact."""
    dark_albedo = np.full((8, 8, 3), 0.25, dtype=np.float32)

    with pytest.raises(ValueError, match="color_space"):
        _ensure_linear(dark_albedo)

    with pytest.raises(ValueError, match="color_space"):
        _ensure_linear(dark_albedo, is_uint8=False)

    with pytest.raises(ValueError, match="Unsupported color_space"):
        _ensure_linear(dark_albedo, color_space="mystery_space")

    preserved = _ensure_linear(dark_albedo, color_space="linear_srgb")
    np.testing.assert_allclose(preserved, 0.25, atol=1e-7)

    decoded = _ensure_linear(np.full((4, 4, 3), 0.5, dtype=np.float64), color_space="srgb")
    assert float(np.mean(decoded)) < 0.25


def test_delight_color_ops_delegate_to_aces_color_ssot() -> None:
    """_rgb_to_lab and _delta_e_00 match synapse.style.aces_color identically."""
    rgb = np.array([[[0.18, 0.18, 0.18], [0.5, 0.1, 0.05]]], dtype=np.float64)
    np.testing.assert_allclose(_rgb_to_lab(rgb, is_linear=True), rgb_to_lab(rgb, is_linear=True))
    lab_a = _rgb_to_lab(rgb[:, :1, :], is_linear=True)
    lab_b = _rgb_to_lab(rgb[:, 1:, :], is_linear=True)
    np.testing.assert_allclose(_delta_e_00(lab_a, lab_b), ciede2000_delta_e(lab_a, lab_b))


def test_brown_conrady_roundtrip_and_tonemap_neutral() -> None:
    """Brown-Conrady distort/undistort roundtrips within 1e-4 px on a 1000 px focal lens."""
    ux, uy = 0.22, -0.15
    dx, dy = distort_brown_conrady_norm(ux, uy, k1=-0.12, k2=0.04, p1=0.002, p2=-0.001)
    rx, ry = undistort_brown_conrady_norm(dx, dy, k1=-0.12, k2=0.04, p1=0.002, p2=-0.001)
    assert abs(rx - ux) * 1000.0 <= 1e-4
    assert abs(ry - uy) * 1000.0 <= 1e-4

    mid = np.full((2, 2, 3), 0.18, dtype=np.float32)
    out = tonemap_khronos_pbr_neutral(mid)
    np.testing.assert_allclose(out, 0.14, atol=1e-4)


def test_aether_py_0360_native_bindings_when_installed() -> None:
    """Verify live aether-py==0.36.0 native extensions when present in environment."""
    aether_metrics = pytest.importorskip("aether.metrics")
    assert hasattr(aether_metrics, "compute_hdr_flip")
    assert hasattr(aether_metrics, "brown_conrady_undistort_norm")

    img = np.full((8, 8, 3), 0.5, dtype=np.float32)
    assert native_compute_delta_e_itp(img, img, peak_nits=203.0) == pytest.approx(0.0, abs=1e-5)
    pu_psnr = native_compute_pu21_psnr(img, img, peak_nits=203.0)
    assert pu_psnr is not None and (np.isinf(pu_psnr) or pu_psnr > 80.0)
    hdr_flip = native_compute_hdr_flip(img, img)
    assert hdr_flip is not None and hdr_flip["mean"] == pytest.approx(0.0, abs=1e-5)

    pbr = native_khronos_pbr_neutral(np.full((2, 2, 3), 0.18, dtype=np.float32))
    assert pbr is not None
    np.testing.assert_allclose(pbr, 0.14, atol=1e-4)
    hb = native_hejl_burgess_filmic(np.full((2, 2, 3), 0.18, dtype=np.float32))
    assert hb is not None and np.all(np.isfinite(hb))

    d = native_brown_conrady_distort_norm(0.2, -0.1, k1=-0.1, k2=0.02, p1=0.001, p2=-0.001)
    assert d is not None
    u = native_brown_conrady_undistort_norm(d[0], d[1], k1=-0.1, k2=0.02, p1=0.001, p2=-0.001)
    assert u is not None
    assert abs(u[0] - 0.2) * 1000.0 <= 1e-4
    assert abs(u[1] - (-0.1)) * 1000.0 <= 1e-4


def test_face_tex_ingest_ensure_linear_float32_delegates_fail_closed() -> None:
    """_ensure_linear_float32 must never guess transfer from dtype and accepts ColorSpaceDesc."""
    u8 = np.full((4, 4, 3), 128, dtype=np.uint8)
    f32 = np.full((4, 4, 3), 0.5, dtype=np.float32)

    with pytest.raises(ValueError, match="color_space"):
        _ensure_linear_float32(u8)
    with pytest.raises(ValueError, match="color_space"):
        _ensure_linear_float32(f32)
    with pytest.raises(ValueError, match="Unsupported color_space"):
        _ensure_linear_float32(f32, color_space="mystery_space")
    with pytest.raises(ValueError, match="Unsupported ColorSpaceDesc"):
        _ensure_linear_float32(
            f32,
            color_space=ColorSpaceDesc(primaries="p3", white_point="d65", transfer="pq"),
        )

    lin_u8 = _ensure_linear_float32(u8, color_space=ColorSpaceDesc.srgb())
    assert lin_u8.dtype == np.float32
    assert 0.20 < float(np.mean(lin_u8)) < 0.23

    lin_f32 = _ensure_linear_float32(f32, color_space=ColorSpaceDesc.linear_srgb())
    np.testing.assert_allclose(lin_f32, 0.5, atol=1e-6)

    aces_in = np.full((2, 2, 3), 0.18, dtype=np.float32)
    aces_desc = _ensure_linear_float32(aces_in, color_space=ColorSpaceDesc.acescg())
    aces_str = _ensure_linear_float32(aces_in, color_space="acescg")
    np.testing.assert_allclose(aces_desc, aces_str, atol=1e-6)
