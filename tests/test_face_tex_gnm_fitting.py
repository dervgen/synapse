# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit & real-weight tests for GnmNumpyBaFitter and StaticUVRasterCache (PR-GNM03)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from synapse.errors import AssetNotFoundError
from synapse.recon.face_tex.fitting import (
    GnmNumpyBaFitter,
    _default_intrinsics,
    _euler_yxz_to_matrix,
    _project_points,
    _project_points_with_jacobian,
    create_face_fitting_backend,
    select_fitting_backend_for_config,
)
from synapse.recon.face_tex.gnm_model import (
    load_gnm_head_model,
    resolve_gnm_weights_path,
)
from synapse.recon.face_tex.schemas import FaceKeyframe, FaceTexConfig
from synapse.recon.face_tex.topology import build_canonical_head_template
from synapse.recon.face_tex.uv_bake import (
    build_static_uv_raster_cache,
    rasterize_uv_geometry,
    sample_cached_uv_geometry,
)


def test_project_points_with_jacobian_matches_finite_difference() -> None:
    rng = np.random.default_rng(11)
    pts = rng.uniform(-0.1, 0.1, size=(12, 3)).astype(np.float64)
    cam_k = _default_intrinsics(256, 256)
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = _euler_yxz_to_matrix(18.0, -7.0, 4.0)
    w2c[:3, 3] = np.array([0.02, -0.01, 0.52], dtype=np.float64)

    proj, z, jac = _project_points_with_jacobian(pts, cam_k, w2c)
    proj_ref, z_ref = _project_points(pts, cam_k, w2c)
    assert np.allclose(proj, proj_ref, atol=1e-10)
    assert np.allclose(z, z_ref, atol=1e-10)

    eps = 1e-6
    jac_fd = np.zeros_like(jac)
    for axis in range(3):
        p_plus = pts.copy()
        p_minus = pts.copy()
        p_plus[:, axis] += eps
        p_minus[:, axis] -= eps
        u_plus, _ = _project_points(p_plus, cam_k, w2c)
        u_minus, _ = _project_points(p_minus, cam_k, w2c)
        jac_fd[:, :, axis] = (u_plus - u_minus) / (2.0 * eps)

    assert float(np.max(np.abs(jac - jac_fd))) < 1e-5


def test_static_uv_raster_cache_parity_and_speed() -> None:
    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=28, lon_steps=40)
    res = 128
    cache = build_static_uv_raster_cache(tpl.faces, tpl.uvs, res)

    deformed = tpl.deform(id_coeffs=np.array([0.6, -0.4, 0.3], dtype=np.float32))
    pos_ref, nrm_ref, valid_ref = rasterize_uv_geometry(
        deformed, tpl.normals, tpl.faces, tpl.uvs, res
    )
    pos_fast, nrm_fast, valid_fast = sample_cached_uv_geometry(deformed, tpl.normals, cache)

    assert np.array_equal(valid_ref, valid_fast)
    assert float(np.max(np.abs(pos_ref - pos_fast))) < 1e-5
    assert float(np.max(np.abs(nrm_ref - nrm_fast))) < 1e-5

    # Timing check: sampling 6 frames via cache should be much faster than re-rasterizing 6 times
    t0 = time.monotonic()
    for _ in range(6):
        rasterize_uv_geometry(deformed, tpl.normals, tpl.faces, tpl.uvs, res)
    dt_uncached = time.monotonic() - t0

    t1 = time.monotonic()
    for _ in range(6):
        sample_cached_uv_geometry(deformed, tpl.normals, cache)
    dt_cached = time.monotonic() - t1
    assert dt_cached < dt_uncached


def test_select_fitting_backend_for_cpu_gnm_config() -> None:
    cfg = FaceTexConfig(modality="multi_view", recipe="cpu_gnm", uv_space="gnm_v3")
    fitter = select_fitting_backend_for_config(cfg)
    assert isinstance(fitter, GnmNumpyBaFitter)
    assert fitter.backend_id == "gnm_ba"
    assert fitter.internal_uv_space == "gnm_v3"
    assert isinstance(create_face_fitting_backend("gnm_ba"), GnmNumpyBaFitter)


def _try_resolve_real_gnm() -> Path | None:
    try:
        return resolve_gnm_weights_path(verify_sha256=True)
    except AssetNotFoundError:
        return None


@pytest.mark.external_data
def test_gnm_numpy_ba_fitter_real_weights_subspace_freeze_and_gauge_lock() -> None:
    real_path = _try_resolve_real_gnm()
    if real_path is None:
        pytest.skip("Official gnm_head.npz not present in local CAS cache")

    model = load_gnm_head_model(real_path, verify_sha256=True)
    tpl = model.to_canonical_head_template(apply_cranial_offset=True)
    skin = model.extract_udim_submesh(1001)
    r_idx = skin.render_to_gnm_vertex

    # Build synthetic ground-truth multi-view observations from real GNM head_* + facial expr modes
    gt_id = np.zeros(model.identity_dim, dtype=np.float32)
    head_indices = [i for i, n in enumerate(model.identity_names) if n.startswith("head_")]
    teeth_indices = [i for i, n in enumerate(model.identity_names) if n.startswith("teeth_")]
    rng = np.random.default_rng(77)
    gt_id[head_indices[:12]] = rng.normal(0.0, 0.7, size=(12,)).astype(np.float32)

    lower_indices = [
        i for i, n in enumerate(model.expression_names) if n.startswith("lower_face_region_")
    ]
    frozen_exp_indices = [
        i
        for i, n in enumerate(model.expression_names)
        if n.startswith("tongue_") or n.startswith("pupils_")
    ]

    h, w = 256, 256
    cam_k = _default_intrinsics(h, w)
    yaws = [0.0, -24.0, 24.0]
    keyframes_cal: list[FaceKeyframe] = []
    keyframes_uncal: list[FaceKeyframe] = []

    for fi, yaw in enumerate(yaws):
        gt_exp = np.zeros(model.expression_dim, dtype=np.float32)
        if fi > 0:
            gt_exp[lower_indices[:6]] = rng.normal(0.0, 0.4, size=(6,)).astype(np.float32)
        full_v = model.forward(identity=gt_id, expression=gt_exp, apply_cranial_offset=True)
        render_v = full_v[r_idx]
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = _euler_yxz_to_matrix(yaw, 0.0, 0.0)
        w2c[:3, 3] = np.array([0.0, 0.0, 0.62], dtype=np.float64)
        lmk_2d, _ = _project_points(tpl.evaluate_landmarks(render_v), cam_k, w2c)

        img_lin = np.full((h, w, 3), [0.55, 0.38, 0.29], dtype=np.float32)
        pmask = np.ones((h, w), dtype=np.uint8)
        cmask = np.ones((h, w), dtype=np.float32)
        exp_mag = float(np.max(np.abs(gt_exp)))
        keyframes_cal.append(
            FaceKeyframe(
                frame_index=fi,
                image_linear=img_lin,
                landmarks_2d=lmk_2d.astype(np.float32),
                parsing_mask=pmask,
                clean_skin_mask=cmask,
                yaw_deg=yaw,
                pitch_deg=0.0,
                roll_deg=0.0,
                sharpness_score=0.05,
                visibility_score=0.95,
                expression_magnitude=exp_mag,
                camera_matrix=cam_k.astype(np.float32),
                extrinsics_w2c=w2c.astype(np.float32),
            )
        )
        keyframes_uncal.append(
            FaceKeyframe(
                frame_index=fi,
                image_linear=img_lin,
                landmarks_2d=lmk_2d.astype(np.float32),
                parsing_mask=pmask,
                clean_skin_mask=cmask,
                yaw_deg=yaw,
                pitch_deg=0.0,
                roll_deg=0.0,
                sharpness_score=0.05,
                visibility_score=0.95,
                expression_magnitude=exp_mag,
                camera_matrix=cam_k.astype(np.float32),
                extrinsics_w2c=None,
            )
        )

    cfg = FaceTexConfig(
        modality="multi_view",
        recipe="cpu_gnm",
        uv_space="gnm_v3",
        gnm_weights_path=str(real_path),
    )
    fitter = GnmNumpyBaFitter(ba_iters=5, active_id_dims=40, active_expr_dims=32)

    # 1) Calibrated multi-view fit: sub-1.5px reprojection & frozen subspaces strictly 0.0
    state_cal = fitter.fit(keyframes_cal, cfg, template=tpl)
    assert state_cal.backend_id == "gnm_ba"
    assert state_cal.internal_uv_space == "gnm_v3"
    assert state_cal.mean_reproj_err_px < 1.5, (
        f"GNM BA reproj too high: {state_cal.mean_reproj_err_px:.3f}"
    )
    assert np.all(state_cal.identity_coeffs[teeth_indices] == 0.0)
    for ff in state_cal.frame_fits:
        assert ff.posed_vertices.shape == (12608, 3)
        assert np.all(ff.expression_coeffs[frozen_exp_indices] == 0.0)
        assert ff.joint_rotations is not None and np.all(ff.joint_rotations[2:] == 0.0)

    # 2) Uncalibrated multi-view fit: gauge-freedom lock keeps joint rotations & translation == 0
    state_uncal = fitter.fit(keyframes_uncal, cfg, template=tpl)
    assert state_uncal.mean_reproj_err_px < 2.5
    for ff in state_uncal.frame_fits:
        assert ff.joint_rotations is not None and np.all(ff.joint_rotations == 0.0)
        assert ff.model_translation is not None and np.all(ff.model_translation == 0.0)
