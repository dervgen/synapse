# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""End-to-end tests for PR-M88-01: FGPP directory loading & ReconPipeline passthrough.

Verifies:
1. Real 15-channel OpenEXR FGPP directories load cleanly via ``import_fgpp(dir, lazy=False)``
   and convert OpenGL ``CameraParams`` to OpenCV ``CameraExtrinsics``.
2. Doubling FGPP ``depth`` (2.0x) measurably shifts/scales the reconstructed mesh.
3. Passing foreground ``masks`` (via ``cryptomatte_id > 0``) eliminates background depth clutter.
4. Passing FGPP ``normals`` improves reconstructed vertex normal alignment and affects
   Step 5 spherical-harmonics de-lighting.
5. Injected FGPP ``cameras`` are preserved verbatim in ``result.camera_trajectory``.
6. Both ``video_to_3d_invert`` stage (without duplicate delighting) and
   ``synapse recon invert-video`` CLI wire FGPP conditioning end-to-end.
7. NEG-M88-01 fail-closed: nonexistent ``fgpp_dir`` -> exit 20 (``AssetNotFoundError``);
   missing ``metadata.json`` or corrupt EXR/JSON -> exit 10 (``ContractValidationError``).
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from synapse.cli import main_synapse
from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.fgpp.frame import CameraParams, FGPPFrame, FGPPSequence
from synapse.fgpp.io import export_fgpp
from synapse.pipeline.bundle_worker import BundleManifest, JobBundleWorker
from synapse.recon.delight import delight_multiview_albedo as _real_delight_multiview
from synapse.recon.pipeline import (
    ReconPipeline,
    fgpp_camera_to_extrinsics,
    load_fgpp_recon_conditioning,
)
from synapse.recon.types import CameraExtrinsics

# ---------------------------------------------------------------------------
# Fast vectorized analytic ray-traced FGPP scene builder
# ---------------------------------------------------------------------------


def _make_arc_cameras_gl(
    n_views: int = 6,
    radius: float = 2.5,
    span_deg: float = 50.0,
    width: int = 32,
    height: int = 32,
    *,
    full_ring: bool = False,
) -> tuple[list[CameraParams], list[CameraExtrinsics]]:
    """Create calibrated OpenGL CameraParams + matching OpenCV CameraExtrinsics."""
    from synapse.render_core.coord_bridge import opencv_w2c_to_canonical

    cams_gl: list[CameraParams] = []
    cams_cv: list[CameraExtrinsics] = []

    for i in range(n_views):
        if full_ring:
            theta = 2.0 * math.pi * i / n_views
            pos = np.array(
                [radius * math.cos(theta), 0.15 * math.sin(theta), radius * math.sin(theta)],
                dtype=np.float64,
            )
        else:
            frac = (i / max(n_views - 1, 1)) - 0.5
            theta = math.radians(frac * span_deg)
            pos = np.array(
                [radius * math.sin(theta), 0.1 * math.sin(2.0 * theta), radius * math.cos(theta)],
                dtype=np.float64,
            )

        # OpenCV look-at (+Z forward toward origin, +Y down)
        z_cv = -pos / np.linalg.norm(pos)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x_cv = np.cross(world_up, z_cv)
        x_cv /= np.linalg.norm(x_cv)
        y_cv = np.cross(z_cv, x_cv)

        R_cv = np.stack([x_cv, y_cv, z_cv], axis=0)
        t_cv = -R_cv @ pos
        T_cv = np.eye(4, dtype=np.float64)
        T_cv[:3, :3] = R_cv
        T_cv[:3, 3] = t_cv

        view_gl = opencv_w2c_to_canonical(T_cv)
        world_gl = np.linalg.inv(view_gl)

        cam_gl = CameraParams(
            fx=float(width),
            fy=float(width),
            cx=float(width) / 2.0,
            cy=float(height) / 2.0,
            width=width,
            height=height,
            view_matrix=view_gl,
            world_matrix=world_gl,
            z_near=0.1,
            z_far=100.0,
        )
        cams_gl.append(cam_gl)
        cams_cv.append(fgpp_camera_to_extrinsics(cam_gl, frame_index=i))

    return cams_gl, cams_cv


def _render_sphere_fgpp_sequence(
    cams_gl: list[CameraParams],
    cams_cv: list[CameraExtrinsics],
    *,
    fg_center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    fg_radius: float = 0.45,
    bg_sphere: tuple[tuple[float, float, float], float] | None = None,
    depth_scale: float = 1.0,
    light_dir: tuple[float, float, float] = (0.6, 0.7, 0.4),
) -> tuple[FGPPSequence, np.ndarray]:
    """Vectorized analytic ray-tracer producing a valid 15-channel FGPPSequence + RGB frames."""
    h = cams_gl[0].height
    w = cams_gl[0].width
    fx = fy = float(w)
    cx, cy = w / 2.0, h / 2.0

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dx = (xx - cx) / fx
    dy = (yy - cy) / fy
    dz = np.ones_like(dx)
    dn = np.sqrt(dx * dx + dy * dy + dz * dz)
    rd_cam = np.stack([dx / dn, dy / dn, dz / dn], axis=-1)

    l_dir = np.array(light_dir, dtype=np.float64)
    l_dir /= np.linalg.norm(l_dir)

    fg_c = np.array(fg_center, dtype=np.float64)
    fg_frames: list[FGPPFrame] = []
    rgb_frames: list[np.ndarray] = []

    for idx, (cam_gl, cam_cv) in enumerate(zip(cams_gl, cams_cv, strict=True)):
        R = cam_cv.rotation_matrix.astype(np.float64)
        t = cam_cv.transform[:3, 3].astype(np.float64)
        ro = cam_cv.position.astype(np.float64)
        # Camera ray direction in world space: d_world = R^T @ d_cam
        rd = np.einsum("ji,hwj->hwi", R, rd_cam)

        # Ray-sphere intersection for foreground sphere
        oc_fg = ro - fg_c
        b_fg = np.sum(rd * oc_fg, axis=-1)
        c_fg = float(np.dot(oc_fg, oc_fg)) - fg_radius**2
        disc_fg = b_fg * b_fg - c_fg
        hit_fg = disc_fg > 0.0
        t_fg = np.where(hit_fg, -b_fg - np.sqrt(np.maximum(disc_fg, 0.0)), np.inf)
        hit_fg = hit_fg & (t_fg > 0.0)

        depth = np.full((h, w), cam_gl.z_far, dtype=np.float32)
        world_normal = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (h, w, 1))
        crypto = np.zeros((h, w), dtype=np.uint32)
        base_color = np.full((h, w, 3), 0.1, dtype=np.float32)
        radiance = np.full((h, w, 3), 0.05, dtype=np.float32)

        # Optional background clutter sphere (cryptomatte_id = 0!)
        if bg_sphere is not None:
            bg_c = np.array(bg_sphere[0], dtype=np.float64)
            bg_r = float(bg_sphere[1])
            oc_bg = ro - bg_c
            b_bg = np.sum(rd * oc_bg, axis=-1)
            c_bg = float(np.dot(oc_bg, oc_bg)) - bg_r**2
            disc_bg = b_bg * b_bg - c_bg
            hit_bg = disc_bg > 0.0
            t_bg = np.where(hit_bg, -b_bg - np.sqrt(np.maximum(disc_bg, 0.0)), np.inf)
            hit_bg = hit_bg & (t_bg > 0.0) & (~hit_fg | (t_bg < t_fg))
            if np.any(hit_bg):
                p_bg = ro + rd * np.where(hit_bg, t_bg, 0.0)[..., None]
                cam_p_bg = np.einsum("ij,hwj->hwi", R, p_bg) + t
                n_bg = p_bg - bg_c
                n_bg /= np.clip(np.linalg.norm(n_bg, axis=-1, keepdims=True), 1e-8, None)
                depth[hit_bg] = (cam_p_bg[hit_bg, 2] * depth_scale).astype(np.float32)
                world_normal[hit_bg] = n_bg[hit_bg].astype(np.float32)
                # cryptomatte_id remains 0 (background!)
                radiance[hit_bg] = np.array([0.2, 0.25, 0.3], dtype=np.float32)

        if np.any(hit_fg):
            p_fg = ro + rd * np.where(hit_fg, t_fg, 0.0)[..., None]
            cam_p_fg = np.einsum("ij,hwj->hwi", R, p_fg) + t
            n_fg = p_fg - fg_c
            n_fg /= np.clip(np.linalg.norm(n_fg, axis=-1, keepdims=True), 1e-8, None)
            ndotl = np.clip(np.sum(n_fg * l_dir, axis=-1), 0.0, 1.0)
            albedo_fg = np.array([0.75, 0.55, 0.45], dtype=np.float64)
            lit_fg = albedo_fg * (0.15 + 0.85 * ndotl[..., None])

            depth[hit_fg] = (cam_p_fg[hit_fg, 2] * depth_scale).astype(np.float32)
            world_normal[hit_fg] = n_fg[hit_fg].astype(np.float32)
            crypto[hit_fg] = np.uint32(1042)
            base_color[hit_fg] = albedo_fg.astype(np.float32)
            radiance[hit_fg] = lit_fg[hit_fg].astype(np.float32)

        fg_frames.append(
            FGPPFrame(
                camera=cam_gl,
                depth=depth.astype(np.float32),
                direct_radiance=radiance.astype(np.float16),
                world_normal=world_normal.astype(np.float16),
                motion_vector=np.zeros((h, w, 2), dtype=np.float16),
                base_color=base_color.astype(np.float16),
                roughness_metallic=np.full((h, w, 2), 0.5, dtype=np.float16),
                cryptomatte_id=crypto,
                frame_index=idx,
            )
        )
        rgb_u8 = np.clip(radiance * 255.0, 0.0, 255.0).astype(np.uint8)
        rgb_frames.append(rgb_u8)

    return FGPPSequence(frames=fg_frames, fps=24.0, scene_id="m88_01_test"), np.stack(
        rgb_frames, axis=0
    )


def _export_test_fgpp(
    out_dir: Path,
    *,
    n_views: int = 8,
    radius: float = 2.0,
    span_deg: float = 50.0,
    full_ring: bool = True,
    fg_center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    fg_radius: float = 0.45,
    bg_sphere: tuple[tuple[float, float, float], float] | None = None,
    depth_scale: float = 1.0,
    width: int = 32,
    height: int = 32,
) -> tuple[Path, np.ndarray, list[CameraExtrinsics]]:
    """Render and export a real 15-channel OpenEXR FGPP directory."""
    cams_gl, cams_cv = _make_arc_cameras_gl(
        n_views=n_views,
        radius=radius,
        span_deg=span_deg,
        width=width,
        height=height,
        full_ring=full_ring,
    )
    seq, rgb_frames = _render_sphere_fgpp_sequence(
        cams_gl,
        cams_cv,
        fg_center=fg_center,
        fg_radius=fg_radius,
        bg_sphere=bg_sphere,
        depth_scale=depth_scale,
    )
    export_fgpp(seq, out_dir, strict=True)
    return out_dir, rgb_frames, cams_cv


# ---------------------------------------------------------------------------
# Positive E2E tests
# ---------------------------------------------------------------------------


def test_fgpp_dir_loading_and_camera_preservation(tmp_path: Path) -> None:
    """FGPP directory loads cleanly and injected cameras are preserved verbatim."""
    fgpp_dir, frames, expected_cams = _export_test_fgpp(
        tmp_path / "fgpp_cam",
        n_views=8,
        radius=2.0,
        full_ring=True,
    )

    cond = load_fgpp_recon_conditioning(fgpp_dir, expected_frame_count=len(frames))
    assert cond.frame_count == len(frames)
    assert cond.depths.shape == (len(frames), 32, 32)
    assert cond.normals is not None and cond.normals.shape == (len(frames), 32, 32, 3)
    assert cond.masks is not None and cond.masks.shape == (len(frames), 32, 32)
    assert "depth" in cond.channels_loaded
    assert "world_normal" in cond.channels_loaded
    assert "cryptomatte_id" in cond.channels_loaded

    for loaded_c, exp_c in zip(cond.cameras, expected_cams, strict=True):
        np.testing.assert_allclose(loaded_c.transform, exp_c.transform, atol=1e-5)
        np.testing.assert_allclose(loaded_c.position, exp_c.position, atol=1e-5)
        np.testing.assert_allclose(loaded_c.rotation_matrix, exp_c.rotation_matrix, atol=1e-5)
        assert abs(float(np.linalg.det(loaded_c.rotation_matrix)) - 1.0) < 1e-5

    pipe = ReconPipeline(
        target_quad_faces=200,
        voxel_size=0.06,
        sdf_trunc=0.12,
        volume_bounds=(1.8, 1.8, 1.8),
    )
    res = pipe.run(
        frames,
        depths=cond.depths,
        normals=cond.normals,
        masks=cond.masks,
        cameras=cond.cameras,
    )
    assert res.camera_trajectory is not None
    assert len(res.camera_trajectory.extrinsics) == len(cond.cameras)
    for out_c, in_c in zip(res.camera_trajectory.extrinsics, cond.cameras, strict=True):
        np.testing.assert_allclose(out_c.transform, in_c.transform, atol=1e-6)
        np.testing.assert_allclose(out_c.position, in_c.position, atol=1e-6)
        np.testing.assert_allclose(out_c.rotation_matrix, in_c.rotation_matrix, atol=1e-6)
        assert out_c.yaw_rad == pytest.approx(in_c.yaw_rad, abs=1e-6)


def test_fgpp_depth_2x_changes_reconstructed_mesh_scale_and_position(tmp_path: Path) -> None:
    """Doubling FGPP metric depth (2.0x) measurably scales and shifts the reconstructed mesh."""
    # Part A: Exact 2.0x metric scale (2x FGPP depths + 2x camera radius, identical RGB views)
    fgpp_1x, frames_1x, _ = _export_test_fgpp(
        tmp_path / "fgpp_1x",
        n_views=8,
        radius=2.0,
        full_ring=True,
        fg_center=(0.0, 0.0, 0.0),
        fg_radius=0.40,
        depth_scale=1.0,
    )
    fgpp_2x, frames_2x, _ = _export_test_fgpp(
        tmp_path / "fgpp_2x",
        n_views=8,
        radius=4.0,
        full_ring=True,
        fg_center=(0.0, 0.0, 0.0),
        fg_radius=0.80,
        depth_scale=1.0,
    )

    cond_1x = load_fgpp_recon_conditioning(fgpp_1x)
    cond_2x = load_fgpp_recon_conditioning(fgpp_2x)
    assert cond_1x.masks is not None and cond_2x.masks is not None
    fg_mask = cond_1x.masks > 0.5
    assert np.allclose(cond_2x.depths[fg_mask], cond_1x.depths[fg_mask] * 2.0, rtol=1e-2)

    pipe = ReconPipeline(
        target_quad_faces=250,
        voxel_size=0.06,
        sdf_trunc=0.14,
        volume_bounds=(1.6, 1.6, 1.6),
    )
    res_1x = pipe.run(
        frames_1x,
        depths=cond_1x.depths,
        masks=cond_1x.masks,
        normals=cond_1x.normals,
        cameras=cond_1x.cameras,
    )
    res_2x = pipe.run(
        frames_2x,
        depths=cond_2x.depths,
        masks=cond_2x.masks,
        normals=cond_2x.normals,
        cameras=cond_2x.cameras,
    )

    extent_1 = float(np.linalg.norm(np.ptp(res_1x.mesh.vertices, axis=0)))
    extent_2 = float(np.linalg.norm(np.ptp(res_2x.mesh.vertices, axis=0)))
    scale_ratio = extent_2 / max(extent_1, 1e-6)
    assert 1.65 < scale_ratio < 2.35, (
        f"Expected ~2.0x mesh scale for 2x FGPP depth, got ratio={scale_ratio:.3f} "
        f"(extent_1={extent_1:.3f}, extent_2={extent_2:.3f})"
    )

    # Part B: Identical cameras & frames, ONLY FGPP depth doubled (2.0x) -> mesh position shifts
    fgpp_shift_1x, frames_s1, _ = _export_test_fgpp(
        tmp_path / "fgpp_shift_1x",
        n_views=6,
        radius=1.8,
        span_deg=20.0,
        full_ring=False,
        fg_center=(0.0, 0.0, 0.4),
        fg_radius=0.45,
        depth_scale=1.0,
    )
    fgpp_shift_2x, _, _ = _export_test_fgpp(
        tmp_path / "fgpp_shift_2x",
        n_views=6,
        radius=1.8,
        span_deg=20.0,
        full_ring=False,
        fg_center=(0.0, 0.0, 0.4),
        fg_radius=0.45,
        depth_scale=2.0,
    )
    cs1 = load_fgpp_recon_conditioning(fgpp_shift_1x)
    cs2 = load_fgpp_recon_conditioning(fgpp_shift_2x)
    res_s1 = pipe.run(frames_s1, depths=cs1.depths, cameras=cs1.cameras)
    res_s2 = pipe.run(frames_s1, depths=cs2.depths, cameras=cs2.cameras)
    c1 = np.mean(res_s1.mesh.vertices, axis=0)
    c2 = np.mean(res_s2.mesh.vertices, axis=0)
    centroid_shift = float(np.linalg.norm(c2 - c1))
    assert centroid_shift > 0.5, (
        f"Expected >0.5m centroid shift when doubling only FGPP depth, got {centroid_shift:.3f}m"
    )


def test_fgpp_masks_remove_background_depth_contamination(tmp_path: Path) -> None:
    """Foreground masks from cryptomatte_id > 0 strip background depth clutter from TSDF."""
    fgpp_dir, frames, _ = _export_test_fgpp(
        tmp_path / "fgpp_clutter",
        n_views=8,
        radius=2.2,
        full_ring=True,
        fg_center=(0.0, 0.0, 0.0),
        fg_radius=0.38,
        bg_sphere=((0.68, 0.0, 0.0), 0.22),
    )

    cond = load_fgpp_recon_conditioning(fgpp_dir)
    assert cond.masks is not None

    pipe = ReconPipeline(
        target_quad_faces=250,
        voxel_size=0.05,
        sdf_trunc=0.10,
        volume_bounds=(2.2, 2.2, 2.2),
    )
    res_unmasked = pipe.run(
        frames,
        depths=cond.depths,
        masks=None,
        cameras=cond.cameras,
    )
    res_masked = pipe.run(
        frames,
        depths=cond.depths,
        masks=cond.masks,
        cameras=cond.cameras,
    )

    max_x_unmasked = float(np.max(res_unmasked.mesh.vertices[:, 0]))
    max_x_masked = float(np.max(res_masked.mesh.vertices[:, 0]))

    # Unmasked TSDF fuses the background clutter sphere around x=0.68..0.90
    assert max_x_unmasked > 0.70, (
        f"Expected background sphere in unmasked mesh, max_x={max_x_unmasked:.3f}"
    )
    # Masked TSDF carves away background clutter, keeping vertices on the r=0.38 foreground sphere
    assert max_x_masked < 0.52, f"Expected background clutter removed, got max_x={max_x_masked:.3f}"
    assert max_x_unmasked - max_x_masked > 0.20


def test_fgpp_normals_improve_alignment_and_affect_delighting(tmp_path: Path) -> None:
    """Injecting FGPP world normals measurably improves mesh normals and updates SH delighting."""
    fgpp_dir, frames, _ = _export_test_fgpp(
        tmp_path / "fgpp_normals",
        n_views=8,
        radius=2.0,
        full_ring=True,
        fg_center=(0.0, 0.0, 0.0),
        fg_radius=0.45,
    )
    cond = load_fgpp_recon_conditioning(fgpp_dir)
    assert cond.normals is not None

    pipe = ReconPipeline(
        target_quad_faces=180,
        voxel_size=0.06,
        sdf_trunc=0.12,
        volume_bounds=(1.8, 1.8, 1.8),
    )
    res_no_nrm = pipe.run(
        frames,
        depths=cond.depths,
        masks=cond.masks,
        cameras=cond.cameras,
        normals=None,
    )
    res_with_nrm = pipe.run(
        frames,
        depths=cond.depths,
        masks=cond.masks,
        cameras=cond.cameras,
        normals=cond.normals,
    )

    # Also test rotated normals to verify delighting SH coefficients respond directly to normals
    rot_normals = cond.normals[..., [2, 0, 1]].copy()
    res_rot_nrm = pipe.run(
        frames,
        depths=cond.depths,
        masks=cond.masks,
        cameras=cond.cameras,
        normals=rot_normals,
    )

    assert res_with_nrm.telemetry.get("fgpp_normals_applied") is True
    assert float(res_with_nrm.telemetry.get("fgpp_normal_alignment_cosine", 0.0)) > 0.90

    # Analytic outward normal of sphere centered at origin is v / ||v||
    def _mean_sphere_normal_cos(mesh_v: np.ndarray, mesh_n: np.ndarray) -> float:
        gt_n = mesh_v / np.clip(np.linalg.norm(mesh_v, axis=-1, keepdims=True), 1e-8, None)
        n_unit = mesh_n / np.clip(np.linalg.norm(mesh_n, axis=-1, keepdims=True), 1e-8, None)
        return float(np.mean(np.sum(gt_n * n_unit, axis=-1)))

    assert res_no_nrm.mesh.normals is not None
    assert res_with_nrm.mesh.normals is not None
    cos_no_nrm = _mean_sphere_normal_cos(res_no_nrm.mesh.vertices, res_no_nrm.mesh.normals)
    cos_with_nrm = _mean_sphere_normal_cos(res_with_nrm.mesh.vertices, res_with_nrm.mesh.normals)
    assert cos_with_nrm > cos_no_nrm, (
        f"Expected FGPP normals to improve alignment ({cos_with_nrm:.4f} > {cos_no_nrm:.4f})"
    )

    # Verify Step 5 SH delighting output changes measurably with normals
    assert res_with_nrm.delight is not None
    assert res_rot_nrm.delight is not None
    assert res_no_nrm.delight is not None
    sh_diff_rot = float(
        np.linalg.norm(res_with_nrm.delight.ambient_sh - res_rot_nrm.delight.ambient_sh)
    )
    albedo_diff_rot = float(
        np.mean(np.abs(res_with_nrm.delight.albedo - res_rot_nrm.delight.albedo))
    )
    assert sh_diff_rot > 1e-3, f"Expected ambient_sh to depend on normals, diff={sh_diff_rot}"
    assert albedo_diff_rot > 1e-4, f"Expected albedo to depend on normals, diff={albedo_diff_rot}"


def test_stage_video_to_3d_invert_fgpp_passthrough_and_single_delight(tmp_path: Path) -> None:
    """video_to_3d_invert stage passes FGPP conditioning through without duplicate delighting."""
    fgpp_dir, frames, expected_cams = _export_test_fgpp(
        tmp_path / "fgpp_stage",
        n_views=8,
        radius=2.0,
        full_ring=True,
    )
    video_path = tmp_path / "frames.npy"
    np.save(str(video_path), frames)

    delight_calls = 0

    def _counting_delight(*args: Any, **kwargs: Any) -> Any:
        nonlocal delight_calls
        delight_calls += 1
        return _real_delight_multiview(*args, **kwargs)

    manifest = BundleManifest(
        job_id="m88-01-stage-test",
        stage="video_to_3d_invert",
        inputs={
            "video_frames": str(video_path),
            "fgpp_dir": str(fgpp_dir),
        },
        params={
            "target_faces": 200,
            "voxel_size": 0.06,
            "sdf_trunc": 0.12,
            "volume_bounds": [1.8, 1.8, 1.8],
        },
        outputs={
            "mesh": str(tmp_path / "out" / "mesh.npy"),
            "trajectory": str(tmp_path / "out" / "trajectory.json"),
            "albedo": str(tmp_path / "out" / "albedo.npy"),
        },
    )

    worker = JobBundleWorker()
    with patch("synapse.recon.delight.delight_multiview_albedo", side_effect=_counting_delight):
        result = worker.execute(manifest)

    assert result.exit_code == 0, f"Stage failed: {result.message}"
    assert result.status == "success"
    # ReconPipeline.run computes delight once; stages/recon.py must NOT recompute it!
    assert delight_calls == 1, (
        f"Expected exactly 1 delight_multiview_albedo call, got {delight_calls}"
    )

    traj_path = Path(result.output_files["trajectory"].path)
    assert traj_path.is_file()
    traj_json = json.loads(traj_path.read_text(encoding="utf-8"))
    assert len(traj_json["extrinsics"]) == len(expected_cams)
    for saved_ext, exp_c in zip(traj_json["extrinsics"], expected_cams, strict=True):
        np.testing.assert_allclose(saved_ext["transform"], exp_c.transform, atol=1e-4)

    assert Path(result.output_files["mesh"].path).is_file()
    assert Path(result.output_files["albedo"].path).is_file()


def test_cli_recon_invert_video_fgpp_dir_passthrough(tmp_path: Path) -> None:
    """synapse recon invert-video --fgpp-dir loads FGPP dir and preserves cameras."""
    fgpp_dir, frames, expected_cams = _export_test_fgpp(
        tmp_path / "fgpp_cli",
        n_views=8,
        radius=2.0,
        full_ring=True,
    )
    video_path = tmp_path / "video.npy"
    np.save(str(video_path), frames)
    out_dir = tmp_path / "cli_out"

    captured = io.StringIO()
    with patch("sys.stdout", captured):
        exit_code = main_synapse(
            [
                "--json",
                "recon",
                "invert-video",
                "--video",
                str(video_path),
                "--fgpp-dir",
                str(fgpp_dir),
                "--output",
                str(out_dir),
                "--target-faces",
                "200",
            ]
        )

    assert exit_code == 0, f"CLI failed with stdout: {captured.getvalue()}"
    payload = json.loads(captured.getvalue().strip())
    assert payload["fgpp_dir"] == str(fgpp_dir)
    assert payload["fgpp_frame_count"] == len(expected_cams)
    assert "depth" in payload["fgpp_channels_loaded"]
    assert "world_normal" in payload["fgpp_channels_loaded"]
    assert "cryptomatte_id" in payload["fgpp_channels_loaded"]

    traj_json = json.loads((out_dir / "camera_trajectory.json").read_text(encoding="utf-8"))
    assert len(traj_json["extrinsics"]) == len(expected_cams)
    for saved_ext, exp_c in zip(traj_json["extrinsics"], expected_cams, strict=True):
        np.testing.assert_allclose(saved_ext["transform"], exp_c.transform, atol=1e-4)


# ---------------------------------------------------------------------------
# NEG-M88-01 Fail-Closed Negative Tests
# ---------------------------------------------------------------------------


def test_neg_m88_01_missing_fgpp_dir_exit_20(tmp_path: Path) -> None:
    """NEG-M88-01: nonexistent fgpp_dir must fail closed with AssetNotFoundError (exit 20)."""
    missing_dir = tmp_path / "does_not_exist_fgpp"

    # 1. Direct loader
    with pytest.raises(AssetNotFoundError) as exc_info:
        load_fgpp_recon_conditioning(missing_dir)
    assert exc_info.value.exit_code == 20

    # Prepare dummy video frames for Stage + CLI tests
    video_path = tmp_path / "frames.npy"
    np.save(str(video_path), np.zeros((4, 32, 32, 3), dtype=np.uint8))

    # 2. Stage
    manifest = BundleManifest(
        job_id="neg-m88-01-missing",
        stage="video_to_3d_invert",
        inputs={"video_frames": str(video_path)},
        params={"fgpp_dir": str(missing_dir)},
    )
    stage_res = JobBundleWorker().execute(manifest)
    assert stage_res.exit_code == 20
    assert stage_res.status == "error"

    # 3. CLI
    captured = io.StringIO()
    with patch("sys.stdout", captured):
        cli_code = main_synapse(
            [
                "--json",
                "recon",
                "invert-video",
                "--video",
                str(video_path),
                "--fgpp-dir",
                str(missing_dir),
                "--output",
                str(tmp_path / "out_missing"),
            ]
        )
    assert cli_code == 20
    err_json = json.loads(captured.getvalue().strip())
    assert err_json["status"] == "error"
    assert err_json["error_type"] == "AssetNotFoundError"
    assert err_json["agent_fix_hint"]


def test_neg_m88_01_missing_metadata_json_exit_10(tmp_path: Path) -> None:
    """NEG-M88-01: fgpp_dir without metadata.json must fail closed with exit 10 (never {})."""
    bad_dir = tmp_path / "no_metadata_fgpp"
    bad_dir.mkdir()
    (bad_dir / "frame_000000.exr").write_bytes(b"fake-exr-without-metadata")

    # 1. Direct loader
    with pytest.raises(ContractValidationError) as exc_info:
        load_fgpp_recon_conditioning(bad_dir)
    assert exc_info.value.exit_code == 10

    video_path = tmp_path / "frames.npy"
    np.save(str(video_path), np.zeros((4, 32, 32, 3), dtype=np.uint8))

    # 2. Stage
    manifest = BundleManifest(
        job_id="neg-m88-01-no-meta",
        stage="video_to_3d_invert",
        inputs={"video_frames": str(video_path)},
        params={"fgpp_dir": str(bad_dir)},
    )
    stage_res = JobBundleWorker().execute(manifest)
    assert stage_res.exit_code == 10
    assert stage_res.status == "error"

    # 3. CLI
    captured = io.StringIO()
    with patch("sys.stdout", captured):
        cli_code = main_synapse(
            [
                "--json",
                "recon",
                "invert-video",
                "--video",
                str(video_path),
                "--fgpp-dir",
                str(bad_dir),
                "--output",
                str(tmp_path / "out_nometa"),
            ]
        )
    assert cli_code == 10
    err_json = json.loads(captured.getvalue().strip())
    assert err_json["status"] == "error"
    assert err_json["error_type"] == "ContractValidationError"
    assert err_json["agent_fix_hint"]


def test_neg_m88_01_corrupt_exr_and_corrupt_metadata_exit_10(tmp_path: Path) -> None:
    """NEG-M88-01: corrupted EXR or corrupted metadata.json must fail closed with exit 10."""
    corrupt_exr_dir, frames, _ = _export_test_fgpp(
        tmp_path / "corrupt_exr_fgpp",
        n_views=4,
        radius=2.0,
        full_ring=True,
    )
    # Corrupt frame_000000.exr in place
    (corrupt_exr_dir / "frame_000000.exr").write_bytes(b"CORRUPTED_OPENEXR_PAYLOAD")

    video_path = tmp_path / "frames.npy"
    np.save(str(video_path), frames)

    # 1. Direct loader -> ContractValidationError(10)
    with pytest.raises(ContractValidationError) as exc_info:
        load_fgpp_recon_conditioning(corrupt_exr_dir)
    assert exc_info.value.exit_code == 10

    # 2. Stage -> exit 10
    stage_res = JobBundleWorker().execute(
        BundleManifest(
            job_id="neg-m88-01-corrupt-exr",
            stage="video_to_3d_invert",
            inputs={"video_frames": str(video_path)},
            params={"fgpp_dir": str(corrupt_exr_dir)},
        )
    )
    assert stage_res.exit_code == 10
    assert stage_res.status == "error"

    # 3. CLI -> exit 10
    captured = io.StringIO()
    with patch("sys.stdout", captured):
        cli_code = main_synapse(
            [
                "--json",
                "recon",
                "invert-video",
                "--video",
                str(video_path),
                "--fgpp-dir",
                str(corrupt_exr_dir),
                "--output",
                str(tmp_path / "out_corrupt"),
            ]
        )
    assert cli_code == 10
    err_json = json.loads(captured.getvalue().strip())
    assert err_json["status"] == "error"
    assert err_json["error_type"] == "ContractValidationError"

    # 4. Corrupt metadata.json -> exit 10
    corrupt_meta_dir = tmp_path / "corrupt_meta_fgpp"
    corrupt_meta_dir.mkdir()
    (corrupt_meta_dir / "metadata.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ContractValidationError) as meta_exc:
        load_fgpp_recon_conditioning(corrupt_meta_dir)
    assert meta_exc.value.exit_code == 10
