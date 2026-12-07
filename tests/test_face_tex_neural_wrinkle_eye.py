# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for neural PBR adapters, video dynamic wrinkles & eye de-glint (PR-FT09, G-FT06)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from synapse.errors import BackendUnavailableError, ExitCode
from synapse.metrics.face_texture import compute_eye_glint_residual, compute_light_flip_invariance
from synapse.recon.face_tex.delight_pbr import (
    extract_eye_iris_subpack,
    extract_video_dynamic_wrinkles,
    run_delight_and_pbr_stage,
)
from synapse.recon.face_tex.fitting import _default_intrinsics
from synapse.recon.face_tex.schemas import FaceFitState, FaceFrameFit, FaceKeyframe, FaceTexConfig
from synapse.recon.face_tex.topology import (
    build_anatomical_region_masks,
    build_canonical_head_template,
)
from synapse.recon.face_tex.uv_bake import UVBakeResult, rasterize_uv_geometry


@dataclass
class _MockResp:
    outputs: dict[str, Any]


class _MockNeuralServing:
    def infer(self, service: str, *, inputs: dict[str, Any], params: dict[str, Any]) -> _MockResp:
        if service == "face_delight_iclight":
            return _MockResp(outputs={"delit_albedo": np.clip(inputs["raw_uv"], 0.1, 0.8)})
        if service == "face_uv_inpaint":
            # Deliberately return a totally wrong green color to prove NEG-FT03 hard-locks visible skin!
            bad_fill = np.zeros_like(inputs["delit_uv"])
            bad_fill[..., 1] = 0.75
            return _MockResp(outputs={"completed_uv_albedo": bad_fill})
        if service == "face_pbr_decompose":
            res = inputs["albedo"].shape[0]
            flat = np.zeros((res, res, 3), dtype=np.float32)
            flat[..., 2] = 1.0
            return _MockResp(outputs={"normal": flat})
        raise AssertionError(f"Unexpected service: {service}")


def test_eye_iris_deglint_removes_corneal_catchlight_g_ft06() -> None:
    """G-FT06: Polar azimuthal de-glinting removes >= 80% of corneal catchlight energy."""
    h, w = 128, 128
    img = np.full((h, w, 3), [0.55, 0.38, 0.29], dtype=np.float32)
    pm = np.ones((h, w), dtype=np.uint8)
    # Paint circular brown iris in left eye region (class 4)
    ey0, ey1, ex0, ex1 = 40, 72, 32, 64
    pm[ey0:ey1, ex0:ex1] = 4
    yy, xx = np.meshgrid(np.arange(ey0, ey1), np.arange(ex0, ex1), indexing="ij")
    r = np.hypot(xx - 48.0, yy - 56.0)
    iris_rgb = np.stack(
        [
            0.28 + 0.04 * np.cos(r * 0.6),
            0.18 + 0.03 * np.cos(r * 0.6),
            0.10 + 0.02 * np.cos(r * 0.6),
        ],
        axis=-1,
    )
    img[ey0:ey1, ex0:ex1] = iris_rgb
    # Inject harsh bright window catchlight spot on upper-right cornea
    img[46:53, 50:57] = np.array([0.97, 0.97, 0.97], dtype=np.float32)

    kf = FaceKeyframe(
        frame_index=0,
        image_linear=img,
        landmarks_2d=np.zeros((68, 2), dtype=np.float32),
        parsing_mask=pm,
        clean_skin_mask=np.ones((h, w), dtype=np.float32),
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        sharpness_score=0.2,
        visibility_score=0.95,
        expression_magnitude=0.0,
    )
    eye_pack = extract_eye_iris_subpack([kf], iris_resolution=64)
    assert eye_pack.iris_detail.shape == (64, 64, 3)
    assert eye_pack.glint_removed_ratio >= 0.80
    assert compute_eye_glint_residual(eye_pack.iris_detail) < 0.01


def test_video_differential_wrinkle_extraction_g_ft06() -> None:
    """G-FT06: Synthetic brow-raise video frames produce strong forehead wrinkle normal signal."""
    res = 96
    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=24, lon_steps=32)
    h, w = 128, 128
    cam_k = _default_intrinsics(h, w).astype(np.float32)
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, 3] = np.array([0.0, 0.0, 0.55], dtype=np.float32)

    neutral_uv = np.full((res, res, 3), [0.55, 0.38, 0.29], dtype=np.float32)
    # Render an expressive image containing horizontal forehead wrinkle stripes
    yy, _ = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    expr_img = np.full((h, w, 3), [0.55, 0.38, 0.29], dtype=np.float32)
    wrinkle_wave = 0.08 * np.sin(2.0 * np.pi * yy / 6.0)
    expr_img[15:55, 30:98] = np.clip(
        expr_img[15:55, 30:98] + wrinkle_wave[15:55, 30:98, None], 0.05, 0.90
    )

    kf_expr = FaceKeyframe(
        frame_index=1,
        image_linear=expr_img,
        landmarks_2d=np.zeros((68, 2), dtype=np.float32),
        parsing_mask=np.ones((h, w), dtype=np.uint8),
        clean_skin_mask=np.ones((h, w), dtype=np.float32),
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        sharpness_score=0.2,
        visibility_score=0.95,
        expression_magnitude=0.9,
        bank="expression",
        arkit_weights={"browInnerUp": 0.9, "browOuterUpLeft": 0.85},
    )
    fit_state = FaceFitState(
        backend_id="landmark_pca_ba",
        internal_uv_space="dervgen_head_v1",
        identity_coeffs=np.zeros(8, np.float32),
        faces=tpl.faces,
        uvs=tpl.uvs,
        frame_fits=[
            FaceFrameFit(
                1,
                tpl.vertices,
                tpl.normals,
                cam_k,
                w2c,
                np.zeros(8, np.float32),
                np.zeros((9, 3), np.float32),
                0.1,
            )
        ],
    )

    bank = extract_video_dynamic_wrinkles(
        neutral_uv,
        [kf_expr],
        fit_state,
        uv_space="dervgen_head_v1",
        resolution=res,
    )
    assert bank.source == "video_differential"
    assert "brow_raise" in bank.normal_deltas
    forehead_m = build_anatomical_region_masks("dervgen_head_v1", res)["forehead_tzone"] > 0.3
    brow_n = bank.normal_deltas["brow_raise"]
    # Horizontal forehead creases create non-trivial vertical normal perturbation ny
    assert float(np.std(brow_n[forehead_m, 1])) > 0.01


def test_neural_stage4_fail_closed_and_visible_hard_lock_neg_ft02_ft03() -> None:
    res = 64
    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=20, lon_steps=28)
    _, nrm_uv, valid = rasterize_uv_geometry(tpl.vertices, tpl.normals, tpl.faces, tpl.uvs, res)
    raw_uv = np.full((res, res, 3), [0.55, 0.38, 0.29], dtype=np.float32)
    vis = np.zeros((res, res), dtype=np.float32)
    vis[16:48, 16:48] = 0.95

    bake = UVBakeResult(
        raw_uv,
        vis,
        nrm_uv.astype(np.float32),
        valid,
        np.zeros((res, res), np.int32),
        [raw_uv],
        [vis],
    )
    fit_state = FaceFitState(
        "mediapipe_ba", "dervgen_head_v1", np.zeros(8, np.float32), tpl.faces, tpl.uvs, []
    )

    # NEG-FT02: missing serving_client -> BackendUnavailableError (30)
    cfg_gpu = FaceTexConfig(recipe="gpu_commercial", resolution=res, commercial_only=True)
    with pytest.raises(BackendUnavailableError) as exc_info:
        run_delight_and_pbr_stage(
            bake,
            cfg_gpu,
            uv_space="dervgen_head_v1",
            neutral_keyframes=[],
            expression_keyframes=[],
            fit_state=fit_state,
            serving_client=None,
        )
    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    # NEG-FT03: even if neural inpainter outputs green everywhere, visible skin is hard-locked!
    pack = run_delight_and_pbr_stage(
        bake,
        cfg_gpu,
        uv_space="dervgen_head_v1",
        neutral_keyframes=[],
        expression_keyframes=[],
        fit_state=fit_state,
        serving_client=_MockNeuralServing(),
    )
    high_vis = vis >= cfg_gpu.visible_protect_threshold
    assert compute_light_flip_invariance(pack.albedo, raw_uv, high_vis) <= 1.5
