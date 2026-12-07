# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for CPU commercial multi-frame identity-locked 3DMM BA fitting (PR-FT05)."""

from __future__ import annotations

import numpy as np
from synapse.recon.face_tex.fitting import (
    LandmarkPcaBaFitter,
    _default_intrinsics,
    _euler_yxz_to_matrix,
    _project_points,
)
from synapse.recon.face_tex.schemas import FaceKeyframe, FaceTexConfig
from synapse.recon.face_tex.topology import build_canonical_head_template


def test_landmark_pca_ba_recovers_identity_and_low_reproj_error() -> None:
    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=26, lon_steps=36)
    gt_beta = np.array([0.8, -0.6, 0.5, 0.4, -0.3, 0.2, 0.1, -0.2], dtype=np.float32)
    gt_psis = [
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.6, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.5, 0.3, 0.0, 0.4, 0.0, 0.0, 0.0], dtype=np.float32),
    ]
    yaws = [0.0, -22.0, 22.0]
    h, w = 256, 256
    cam_k = _default_intrinsics(h, w)

    keyframes: list[FaceKeyframe] = []
    for idx, (yaw, psi) in enumerate(zip(yaws, gt_psis, strict=True)):
        verts = tpl.deform(id_coeffs=gt_beta, expr_coeffs=psi)
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = _euler_yxz_to_matrix(yaw, 0.0, 0.0)
        w2c[:3, 3] = np.array([0.0, 0.0, 0.55], dtype=np.float64)
        lmk_2d, _ = _project_points(verts[tpl.landmark_indices].astype(np.float64), cam_k, w2c)

        keyframes.append(
            FaceKeyframe(
                frame_index=idx,
                image_linear=np.full((h, w, 3), [0.55, 0.38, 0.29], dtype=np.float32),
                landmarks_2d=lmk_2d.astype(np.float32),
                parsing_mask=np.ones((h, w), dtype=np.uint8),
                clean_skin_mask=np.ones((h, w), dtype=np.float32),
                yaw_deg=yaw,
                pitch_deg=0.0,
                roll_deg=0.0,
                sharpness_score=0.05,
                visibility_score=0.95,
                expression_magnitude=float(np.max(np.abs(psi))),
                camera_matrix=cam_k.astype(np.float32),
                extrinsics_w2c=w2c.astype(np.float32),
            )
        )

    fitter = LandmarkPcaBaFitter(ba_iters=6)
    fit_state = fitter.fit(
        keyframes,
        FaceTexConfig(modality="multi_view", recipe="cpu_classical"),
        template=tpl,
    )

    assert fit_state.backend_id == "landmark_pca_ba"
    assert fit_state.internal_uv_space == "dervgen_head_v1"
    assert len(fit_state.frame_fits) == 3
    assert fit_state.mean_reproj_err_px < 1.5, (
        f"Reproj error too high: {fit_state.mean_reproj_err_px:.3f}"
    )
    # Identity vector is shared and positively correlated with ground truth beta
    cos_beta = float(
        np.dot(fit_state.identity_coeffs, gt_beta)
        / (np.linalg.norm(fit_state.identity_coeffs) * np.linalg.norm(gt_beta) + 1e-8)
    )
    assert cos_beta > 0.85
    # Each frame produced finite SH2 lighting
    for ff in fit_state.frame_fits:
        assert ff.sh2_coeffs.shape == (9, 3)
        assert np.all(np.isfinite(ff.sh2_coeffs))
