# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Regression tests for PLAN-0292 PR-292-03 (NEG-292-08): no double EOTF, no range guessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from synapse.metrics.face_detail_4k import _to_linear_rgb
from synapse.recon._delight_color_ops import ColorSpaceDesc
from synapse.recon.delight import decompose_intrinsic, delight
from synapse.recon.face_tex.ingest import ingest_facial_inputs
from synapse.recon.face_tex.schemas import FaceTexConfig
from synapse.style.aces_color import srgb_to_linear


def test_decompose_intrinsic_uint8_no_double_eotf_neg292_08() -> None:
    """NEG-292-08: uint8 sRGB input linearized once must match its linear float32 twin's residual."""
    # Neutral gray sphere keeps normalized albedo <= 1.0 so uint8 [0,1] clamp does not confound EOTF check.
    h, w = 32, 32
    yy, xx = np.meshgrid(np.linspace(-0.5, 0.5, h), np.linspace(-0.5, 0.5, w), indexing="ij")
    nrm = np.stack([xx, yy, np.sqrt(np.maximum(0.01, 1.0 - xx * xx - yy * yy))], axis=-1)
    true_lin_alb = np.array([0.45, 0.45, 0.45], dtype=np.float64)
    rad_lin = np.clip(true_lin_alb[None, None, :] * (0.4 + 0.5 * nrm[..., 2:3]), 0.0, 1.0)
    from synapse.style.aces_color import linear_to_srgb

    u8_img = np.round(np.clip(linear_to_srgb(rad_lin), 0.0, 1.0) * 255.0).astype(np.uint8)
    lin_img = srgb_to_linear(u8_img.astype(np.float64) / 255.0).astype(np.float32)

    res_u8 = decompose_intrinsic(u8_img, normal=nrm)
    res_lin = decompose_intrinsic(lin_img, normal=nrm, color_space=ColorSpaceDesc.linear_srgb())

    # Before PR-292-03, uint8 called _rgb_to_lab(..., is_linear=False) on already-linearized pixels,
    # causing massive DeltaE00 divergence relative to the exact linear float32 input.
    assert abs(res_u8.delta_e_residual - res_lin.delta_e_residual) < 0.05, (
        f"uint8 double-EOTF mismatch: u8={res_u8.delta_e_residual:.4f} "
        f"vs lin={res_lin.delta_e_residual:.4f}"
    )


def test_delight_float32_explicit_srgb_linearizes_neg292_08() -> None:
    h, w = 16, 16
    nrm = np.zeros((h, w, 3), dtype=np.float32)
    nrm[..., 2] = 1.0
    srgb_f32 = np.full((h, w, 3), 0.5, dtype=np.float32)
    lin_f32 = srgb_to_linear(srgb_f32).astype(np.float32)

    out_explicit_srgb = delight(srgb_f32, nrm, srgb_f32, color_space=ColorSpaceDesc.srgb())
    out_linear = delight(lin_f32, nrm, lin_f32, color_space=ColorSpaceDesc.linear_srgb())
    np.testing.assert_allclose(out_explicit_srgb, out_linear, atol=1e-4)


def test_face_detail_4k_to_linear_preserves_hdr_above_1_5_neg292_08() -> None:
    """HDR linear float image with values > 1.5 must NOT be divided by 255."""
    hdr = np.full((8, 8, 3), 2.5, dtype=np.float32)
    out = _to_linear_rgb(hdr, name="hdr_test")
    np.testing.assert_allclose(out, 2.5, atol=1e-5)

    # Explicit sRGB float32 [0, 1] must apply EOTF.
    srgb = np.full((8, 8, 3), 0.5, dtype=np.float32)
    out_srgb = _to_linear_rgb(srgb, name="srgb_test", color_space="srgb")
    assert float(out_srgb.mean()) < 0.25


def test_face_tex_ingest_npy_dir_uses_config_color_space(tmp_path: Path) -> None:
    from synapse.recon.face_tex.ingest import _load_frames_from_source

    img = np.full((64, 64, 3), 0.5, dtype=np.float32)
    np.save(tmp_path / "view0.npy", img)
    cfg = FaceTexConfig(input_color_space="linear_srgb", min_face_size_px=32)
    # Direct ingest raises only if no face is detected, NOT ValueError on missing color_space.
    frames, _ = _load_frames_from_source(tmp_path, color_space=cfg.input_color_space)
    assert len(frames) == 1
    np.testing.assert_allclose(frames[0].mean(), 0.5, atol=1e-4)

    with pytest.raises(ValueError):
        _load_frames_from_source(tmp_path, color_space=None)

    # Confirm ingest_facial_inputs passes cfg.input_color_space for .npy dir (fails later on
    # no-face ContractValidationError, NOT color_space ValueError).
    try:
        ingest_facial_inputs(tmp_path, cfg)
    except ValueError as exc:
        if "color_space" in str(exc):
            raise AssertionError(f"Unexpected color_space ValueError: {exc}") from exc
    except Exception:
        pass
