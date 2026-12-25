# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit & parity tests for PLAN-0321 Wave R (PR-321R-12): RNM inverse delta & IEC sRGB EOTF."""

from __future__ import annotations

import struct
import zlib

import numpy as np
import pytest
from dervgen_serving._studio.rfc0116_video import DiffusionRendererAdapter
from dervgen_serving.schemas import decode_ndarray, encode_ndarray
from synapse.bridge.aether_bridge import get_aether_geo
from synapse.composite.detector import _to_grayscale
from synapse.metrics.couture_optics import compute_transmission_dispersion_energy_err
from synapse.recon.domains.geometry_ops import (
    apply_delight_soft_shoulder_repair,
    evaluate_pbr_delight_purity,
    extract_hair_orientation_map,
)
from synapse.recon.skin_detail.baker import (
    _luminance as baker_luminance,
)
from synapse.recon.skin_detail.baker import (
    delight_skin_plate,
    rnm_inverse_delta,
)
from synapse.recon.skin_detail.extremity_baker import _luminance as extremity_luminance
from synapse.render_core.color_eotf import (
    linear_rgb_to_rec709_luminance,
    linear_to_srgb,
    linear_to_srgb_scalar,
    srgb_to_linear,
    srgb_to_linear_scalar,
    srgb_to_rec709_luminance,
    srgb_u8_rec709_luminance_scalar,
)
from synapse.reverse.ingest_art import _extract_png_palette_and_luma


def _ref_blend_rnm(base: np.ndarray, detail: np.ndarray) -> np.ndarray:
    """Reference RNM blend matching aether.geo.blend_normal_rnm."""
    t = np.stack([base[..., 0], base[..., 1], base[..., 2] + 1.0], axis=-1)
    u = np.stack([-detail[..., 0], -detail[..., 1], detail[..., 2]], axis=-1)
    dot_tu = np.sum(t * u, axis=-1, keepdims=True)
    r = t * dot_tu - u * t[..., 2:3]
    norms = np.linalg.norm(r, axis=-1, keepdims=True)
    return np.asarray(r / np.maximum(norms, 1e-8), dtype=np.float32)


def _make_solid_rgb_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Encode an uncompressed-filter RGB8 PNG via stdlib zlib."""
    sig = b"\x89PNG\r\n\x1a\n"

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(rgb) * width
    idat = zlib.compress(row * height)
    return sig + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def test_rnm_inverse_delta_recovers_target_and_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """rnm_inverse_delta is the exact inverse of blend_normal_rnm across tilted normals."""
    rng = np.random.default_rng(321)
    # Generate strongly tilted upper-hemisphere unit normals (up to ~65 deg tilt).
    raw_base = np.stack(
        [
            rng.uniform(-0.7, 0.7, size=(16, 16)),
            rng.uniform(-0.7, 0.7, size=(16, 16)),
            rng.uniform(0.35, 1.0, size=(16, 16)),
        ],
        axis=-1,
    ).astype(np.float32)
    raw_target = np.stack(
        [
            rng.uniform(-0.7, 0.7, size=(16, 16)),
            rng.uniform(-0.7, 0.7, size=(16, 16)),
            rng.uniform(0.35, 1.0, size=(16, 16)),
        ],
        axis=-1,
    ).astype(np.float32)
    base_n = (raw_base / np.linalg.norm(raw_base, axis=-1, keepdims=True)).astype(np.float32)
    target_n = (raw_target / np.linalg.norm(raw_target, axis=-1, keepdims=True)).astype(np.float32)

    # 1. Default path (uses native aether.geo.blend_normal_rnm when installed).
    delta = rnm_inverse_delta(target_n, base_n)
    assert delta.shape == base_n.shape
    np.testing.assert_allclose(np.linalg.norm(delta, axis=-1), 1.0, atol=1e-5)

    geo = get_aether_geo()
    if geo is not None and callable(getattr(geo, "blend_normal_rnm", None)):
        recovered = np.asarray(geo.blend_normal_rnm(base_n, delta), dtype=np.float32)
    else:
        recovered = _ref_blend_rnm(base_n, delta)
    np.testing.assert_allclose(recovered, target_n, atol=1e-4)

    # Identity: rnm_inverse_delta(base_n, base_n) == (0, 0, 1).
    ident = rnm_inverse_delta(base_n, base_n)
    expected_z = np.broadcast_to(np.array([0.0, 0.0, 1.0], dtype=np.float32), base_n.shape)
    np.testing.assert_allclose(ident, expected_z, atol=1e-5)

    # 2. Pure-NumPy fallback path must agree to < 1e-5.
    monkeypatch.setattr("synapse.recon.skin_detail.baker.get_aether_geo", lambda: None)
    delta_fb = rnm_inverse_delta(target_n, base_n)
    np.testing.assert_allclose(delta_fb, delta, atol=1e-5)
    np.testing.assert_allclose(_ref_blend_rnm(base_n, delta_fb), target_n, atol=1e-4)


def test_color_eotf_iec61966_golden_values_and_roundtrip() -> None:
    """Shared Tier-0 color_eotf matches exact IEC 61966-2-1 thresholds and mid-gray."""
    # Mid-gray byte 128/255 = 0.501960784 -> linear ~0.215860500
    expected_128 = ((128.0 / 255.0 + 0.055) / 1.055) ** 2.4
    assert srgb_to_linear_scalar(128.0 / 255.0) == pytest.approx(expected_128, abs=1e-12)
    assert srgb_u8_rec709_luminance_scalar(128, 128, 128) == pytest.approx(expected_128, abs=1e-12)
    assert srgb_to_linear_scalar(0.04045) == pytest.approx(0.04045 / 12.92, abs=1e-12)
    assert linear_to_srgb_scalar(0.0031308) == pytest.approx(0.0031308 * 12.92, abs=1e-12)

    samples = np.linspace(0.0, 1.0, 257, dtype=np.float64)
    lin = srgb_to_linear(samples)
    rt = linear_to_srgb(lin)
    np.testing.assert_allclose(rt, samples, atol=1e-9)

    rgb_srgb = np.full((4, 4, 3), 128.0 / 255.0, dtype=np.float64)
    np.testing.assert_allclose(srgb_to_rec709_luminance(rgb_srgb), expected_128, atol=1e-12)
    np.testing.assert_allclose(
        linear_rgb_to_rec709_luminance(srgb_to_linear(rgb_srgb)), expected_128, atol=1e-12
    )


def test_srgb_byte_vs_linear_float_parity_across_fixed_sites() -> None:
    """All fixed sites linearize sRGB bytes without double-linearizing linear floats."""
    expected_128 = srgb_to_linear_scalar(128.0 / 255.0)

    # 1. ingest_art pure-stdlib PNG luma
    png_bytes = _make_solid_rgb_png(8, 8, (128, 128, 128))
    _palette, luma = _extract_png_palette_and_luma(png_bytes)
    assert luma is not None
    assert luma == pytest.approx(round(expected_128, 4), abs=1e-4)

    # 2. composite.detector _to_grayscale
    gray_u8 = _to_grayscale(np.full((8, 8, 3), 128, dtype=np.uint8))
    np.testing.assert_allclose(gray_u8, expected_128, atol=1e-5)

    # 3. rfc0116_video inverse mock depth derives from linear luminance
    adapter = DiffusionRendererAdapter()
    frame_u8 = np.full((1, 8, 8, 3), 128, dtype=np.uint8)
    out = adapter._run_inverse_mock({"frames": encode_ndarray(frame_u8)}, "0" * 64)
    depth = decode_ndarray(out["depth"])
    np.testing.assert_allclose(depth, 0.5 + 2.0 * (1.0 - expected_128), atol=1e-4)

    # 4. couture_optics: float linear [0,1] and sRGB uint8 twin agree (zero double-EOTF)
    h, w = 32, 32
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    mask = (yy >= 4) & (yy < 28) & (xx >= 4) & (xx < 28)
    base = 0.65 + 0.25 * np.exp(-(((xx - 16.0) ** 2 + (yy - 16.0) ** 2) / 50.0))
    lin_img = np.clip(np.stack([base, base, base * 0.95], axis=-1), 0.0, 1.0)
    srgb_u8 = np.round(np.clip(linear_to_srgb(lin_img), 0.0, 1.0) * 255.0).astype(np.uint8)
    lin_quant = srgb_to_linear(srgb_u8.astype(np.float64) / 255.0)
    err_lin = compute_transmission_dispersion_energy_err(lin_quant, mask)
    err_u8 = compute_transmission_dispersion_energy_err(srgb_u8, mask)
    assert err_u8 == pytest.approx(err_lin, abs=1e-5)

    # 5. geometry_ops: uint8 sRGB linearized vs linear float untouched
    purity_u8 = evaluate_pbr_delight_purity(srgb_u8)
    purity_lin = evaluate_pbr_delight_purity(lin_quant)
    assert purity_u8["clipped_white_ratio"] == pytest.approx(
        purity_lin["clipped_white_ratio"], abs=1e-6
    )
    assert purity_u8["crushed_black_ratio"] == pytest.approx(
        purity_lin["crushed_black_ratio"], abs=1e-6
    )

    _, rough_u8 = apply_delight_soft_shoulder_repair(
        srgb_u8, np.full((h, w), 0.4, dtype=np.float32)
    )
    assert rough_u8 is not None and float(np.var(rough_u8)) > 0.01

    orient_u8, conf_u8 = extract_hair_orientation_map(srgb_u8)
    orient_lin, conf_lin = extract_hair_orientation_map(lin_quant)
    np.testing.assert_allclose(orient_u8, orient_lin, atol=1e-4)
    np.testing.assert_allclose(conf_u8, conf_lin, atol=1e-4)

    # 6. skin_detail baker & extremity_baker linearize sRGB in _luminance without darkening albedo
    mid_srgb = np.full((16, 16, 3), 0.5, dtype=np.float32)
    expected_05 = srgb_to_linear_scalar(0.5)
    np.testing.assert_allclose(baker_luminance(mid_srgb), expected_05, atol=1e-5)
    np.testing.assert_allclose(extremity_luminance(mid_srgb), expected_05, atol=1e-5)
    delit = delight_skin_plate(mid_srgb)
    np.testing.assert_allclose(delit, 0.5, atol=1e-3)
