# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for 3-modality facial ingest, parsing, and dual-bank selection (PR-FT04, G-FT03, NEG-FT05)."""

from __future__ import annotations

import numpy as np
import pytest
from synapse.errors import BackendUnavailableError, ContractValidationError, ExitCode
from synapse.recon._delight_color_ops import ColorSpaceDesc
from synapse.recon.face_tex.ingest import (
    FrameHint,
    ServingFaceParser,
    build_clean_skin_mask,
    ingest_facial_inputs,
)
from synapse.recon.face_tex.schemas import FaceTexConfig


def _make_synthetic_portrait(
    h: int = 160,
    w: int = 160,
    *,
    skin_rgb: tuple[float, float, float] = (0.62, 0.44, 0.34),
    add_glasses: bool = False,
    blur: bool = False,
) -> np.ndarray:
    img = np.full((h, w, 3), 0.01, dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    cy, cx = h * 0.5, w * 0.5
    ell = ((xx - cx) / (0.32 * w)) ** 2 + ((yy - cy) / (0.38 * h)) ** 2 <= 1.0
    # Add fine skin texture variation so sharpness > 0
    tex = 0.03 * np.sin(xx * 0.6) * np.cos(yy * 0.6)
    for c in range(3):
        img[..., c] = np.where(ell, np.clip(skin_rgb[c] + (0.0 if blur else tex), 0.05, 0.85), 0.01)
    if add_glasses:
        # Dark sunglasses/frame across eye band
        eye_y0, eye_y1 = int(h * 0.36), int(h * 0.47)
        eye_x0, eye_x1 = int(w * 0.25), int(w * 0.75)
        img[eye_y0:eye_y1, eye_x0:eye_x1] = 0.015
    return img


def test_video_ingest_dual_bank_and_occlusion_masking_g_ft03() -> None:
    frames: list[np.ndarray] = []
    hints: list[FrameHint] = []
    # 24 frames: multi-yaw neutral sharp + blurry + glasses + 6 expressive peak frames
    yaws = np.linspace(-60.0, 60.0, 18)
    for i, yaw in enumerate(yaws):
        is_blur = i % 3 == 1
        has_glasses = i == 5
        frames.append(_make_synthetic_portrait(blur=is_blur, add_glasses=has_glasses))
        hints.append(
            FrameHint(
                yaw_deg=float(yaw),
                pitch_deg=float(-10.0 + 20.0 * ((i % 3) / 2.0)),
                arkit_weights={"browInnerUp": 0.05},
            )
        )
    for i in range(6):
        frames.append(_make_synthetic_portrait(blur=False))
        hints.append(
            FrameHint(
                yaw_deg=float(-10.0 + 4.0 * i),
                pitch_deg=0.0,
                arkit_weights={"browInnerUp": 0.85, "mouthSmileLeft": 0.75},
            )
        )

    cfg = FaceTexConfig(
        modality="video",
        recipe="cpu_classical",
        max_neutral_keyframes=8,
        max_expr_keyframes=4,
    )
    bundle = ingest_facial_inputs(frames, cfg, frame_hints=hints)
    assert bundle.total_input_frames == 24
    assert 1 <= len(bundle.neutral_bank) <= 8
    assert len(bundle.expression_bank) == 4
    assert all(k.bank == "neutral" for k in bundle.neutral_bank)
    assert all(k.bank == "expression" for k in bundle.expression_bank)

    # Verify glasses occluder pixels are excluded (>= 95% excluded) from clean_skin_mask
    glasses_img = _make_synthetic_portrait(add_glasses=True)
    b_g = ingest_facial_inputs(glasses_img, FaceTexConfig(modality="single_image"))
    pm = b_g.neutral_bank[0].parsing_mask
    clean, _ = build_clean_skin_mask(pm)
    eye_region = clean[int(160 * 0.36) : int(160 * 0.47), int(160 * 0.25) : int(160 * 0.75)]
    excluded_ratio = float(np.mean(eye_region < 0.5))
    assert excluded_ratio >= 0.95


def test_ingest_no_face_and_identity_outlier_neg_ft05() -> None:
    # Blank black image -> ContractValidationError (10)
    blank = np.zeros((128, 128, 3), dtype=np.float32)
    with pytest.raises(ContractValidationError) as exc_info:
        ingest_facial_inputs(blank, FaceTexConfig(modality="single_image"))
    assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR

    # Identity mismatch outlier rejected in multi-view
    f1 = _make_synthetic_portrait()
    f2 = _make_synthetic_portrait()
    emb_a = np.zeros(16, dtype=np.float32)
    emb_a[0] = 1.0
    emb_b = np.zeros(16, dtype=np.float32)
    emb_b[1] = 1.0  # orthogonal -> cos = 0.0 < 0.45
    bundle = ingest_facial_inputs(
        [f1, f2],
        FaceTexConfig(modality="multi_view", identity_min_cosine=0.5),
        frame_hints=[
            FrameHint(yaw_deg=0.0, identity_embedding=emb_a),
            FrameHint(yaw_deg=5.0, identity_embedding=emb_b),
        ],
    )
    assert len(bundle.neutral_bank) == 1
    assert bundle.rejected_frames == 1
    assert any("identity_mismatch" in r for r in bundle.rejected_reasons.values())


def test_serving_parser_fail_closed_neg_ft02() -> None:
    parser = ServingFaceParser(serving_url=None, client=None)
    with pytest.raises(BackendUnavailableError) as exc_info:
        parser.detect_and_parse(_make_synthetic_portrait())
    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE


def test_ingest_explicit_uint8_srgb_color_space_desc() -> None:
    lin_portrait = _make_synthetic_portrait()
    # Encode linear portrait to uint8 sRGB for explicit ColorSpaceDesc.srgb() roundtrip.
    srgb = np.where(
        lin_portrait <= 0.0031308,
        lin_portrait * 12.92,
        1.055 * np.power(np.maximum(lin_portrait, 0.0), 1.0 / 2.4) - 0.055,
    )
    u8_portrait = np.clip(np.round(srgb * 255.0), 0.0, 255.0).astype(np.uint8)
    bundle = ingest_facial_inputs(
        u8_portrait,
        FaceTexConfig(modality="single_image"),
        color_space=ColorSpaceDesc.srgb(),
    )
    assert len(bundle.neutral_bank) == 1
    assert bundle.neutral_bank[0].image_linear.dtype == np.float32
    assert float(np.mean(bundle.neutral_bank[0].image_linear)) < float(np.mean(u8_portrait) / 255.0)
