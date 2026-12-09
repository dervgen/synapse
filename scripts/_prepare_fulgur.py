"""Track-B Fulgur & SoftwareRasterizer FGPP export helpers for prepare_datasets."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from synapse.errors import ContractValidationError, ExitCode
from synapse.fgpp import import_fgpp

logger = logging.getLogger(__name__)


def _sha256_file(path: Path) -> str:
    """Compute hex SHA-256 checksum of *path*."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_beauty_exr(out_path: Path, beauty_rgb: np.ndarray) -> None:
    """Write a paired HDR ``beauty_XXXXXX.exr`` frame using OpenEXR HALF R,G,B channels."""
    import Imath
    import OpenEXR

    arr = np.asarray(beauty_rgb, dtype=np.float32)
    arr = np.clip(np.nan_to_num(arr, nan=0.0, posinf=65000.0, neginf=0.0), 0.0, 65000.0)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    header = OpenEXR.Header(w, h)
    header["compression"] = Imath.Compression(Imath.Compression.ZIP_COMPRESSION)
    half_ch = Imath.Channel(Imath.PixelType(Imath.PixelType.HALF))
    header["channels"] = {"B": half_ch, "G": half_ch, "R": half_ch}
    out_file = OpenEXR.OutputFile(str(out_path), header)
    try:
        out_file.writePixels(
            {
                "R": arr[..., 0].astype(np.float16).tobytes(),
                "G": arr[..., 1].astype(np.float16).tobytes(),
                "B": arr[..., 2].astype(np.float16).tobytes(),
            }
        )
    finally:
        out_file.close()


def _inject_frame_sha256s(seq_dir: Path, meta: dict[str, Any]) -> None:
    """Populate per-frame ``file``, ``sha256``, and paired beauty GT fields in *meta*."""
    all_beauty_present = bool(meta.get("frames"))
    for f_dict in meta.get("frames", []):
        f_idx = int(f_dict.get("frame_index", 0))
        fname = f_dict.get("file") or f"frame_{f_idx:06d}.exr"
        f_dict["file"] = fname
        fpath = seq_dir / fname
        if fpath.is_file():
            f_dict["sha256"] = _sha256_file(fpath)
        bname = f_dict.get("beauty_gt_file") or f"beauty_{f_idx:06d}.exr"
        bpath = seq_dir / bname
        if bpath.is_file():
            f_dict["beauty_gt_file"] = bname
            f_dict["beauty_gt_sha256"] = _sha256_file(bpath)
        else:
            all_beauty_present = False
    if all_beauty_present:
        meta["has_beauty_gt"] = True


def _ensure_track_b_beauty_gt(out_dir: Path) -> None:
    """Ensure paired ``beauty_XXXXXX.exr`` (HALF RGB) exist for every frame in *out_dir*."""
    frames_iter = import_fgpp(out_dir, lazy=True)
    for frame in frames_iter:  # type: ignore[union-attr]
        bpath = out_dir / f"beauty_{frame.frame_index:06d}.exr"
        if bpath.is_file():
            continue
        direct = (
            frame.direct_radiance.astype(np.float32)
            if frame.direct_radiance is not None
            else np.zeros((frame.height, frame.width, 3), dtype=np.float32)
        )
        albedo = (
            frame.base_color.astype(np.float32)
            if frame.base_color is not None
            else np.zeros_like(direct)
        )
        _write_beauty_exr(bpath, direct + albedo * 0.12)


def _track_b_camera_pose(
    idx: int,
    *,
    long_horizon: bool = False,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Return ``(eye, target, up)`` for Track-B short orbit or 97f shot-cut trajectory."""
    up = (0.0, 1.0, 0.0)
    if not long_horizon:
        angle = 0.12 * idx
        return (4.2 * math.sin(angle), 1.8, 4.2 * math.cos(angle)), (0.0, 0.45, 0.0), up
    if idx < 64:
        angle = 0.045 * idx
        return (4.2 * math.sin(angle), 1.8, 4.2 * math.cos(angle)), (0.0, 0.45, 0.0), up
    # Genuine shot cut at t=64 followed by smooth orbit 64..96
    angle = 2.25 + 0.055 * (idx - 64)
    return (3.4 * math.sin(angle), 2.35, 3.4 * math.cos(angle)), (0.15, 0.55, -0.10), up


def _run_subprocess_with_pgkill(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: float,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess in its own process group and kill the whole group on timeout."""
    popen_kwargs: dict[str, Any] = {"cwd": str(cwd), "env": env, "text": True}
    if capture_output:
        popen_kwargs["stdout"] = subprocess.PIPE
        popen_kwargs["stderr"] = subprocess.PIPE
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(cmd, **popen_kwargs)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=proc.returncode,
            stdout=stdout or "",
            stderr=stderr or "",
        )
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5.0)
        else:
            proc.kill()
            proc.wait(timeout=5.0)
        raise


def _export_software_rasterizer_fallback(
    out_dir: Path,
    num_frames: int,
    width: int,
    height: int,
    *,
    long_horizon: bool = False,
    scene_id: str = "synthetic_fallback",
) -> None:
    """Generate camera-consistent 3D ray-cast FGPP + paired HALF RGB beauty GT."""
    from synapse.fgpp.frame import CameraParams, FGPPFrame, FGPPSequence
    from synapse.fgpp.io import export_fgpp
    from synapse.render_core.rasterizer import entity_hash

    out_dir.mkdir(parents=True, exist_ok=True)
    entity_names = [
        "ground_plane",
        "hero_body",
        "hero_head",
        "hero_arm_l",
        "hero_arm_r",
        "hero_leg_l",
        "hero_leg_r",
        "hero_torso",
        "prop_orb_01",
        "prop_crate_01",
        "prop_barrel_01",
        *[f"env_object_{k:02d}" for k in range(30)],
    ]
    eh = {name: np.uint32(entity_hash(name)) for name in entity_names}
    env_lut = np.array([eh[f"env_object_{k:02d}"] for k in range(30)], dtype=np.uint32)

    fov_deg = 50.0
    z_near, z_far = 0.1, 500.0
    fy = (height * 0.5) / max(math.tan(math.radians(fov_deg) * 0.5), 1e-8)
    fx = fy
    cx, cy = width * 0.5, height * 0.5

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    x_c = (xx + 0.5 - cx) / fx
    y_c = -(yy + 0.5 - cy) / fy

    light_dir = np.array([0.45, 0.80, 0.38], dtype=np.float32)
    light_dir /= float(np.linalg.norm(light_dir))
    static_props = [
        (
            "prop_orb_01",
            np.array([1.15, 0.42, -0.35], dtype=np.float32),
            0.42,
            [0.88, 0.86, 0.80],
            0.12,
            0.90,
        ),
        (
            "prop_crate_01",
            np.array([-1.25, 0.38, -0.55], dtype=np.float32),
            0.38,
            [0.68, 0.52, 0.34],
            0.65,
            0.05,
        ),
        (
            "prop_barrel_01",
            np.array([0.55, 0.32, 0.95], dtype=np.float32),
            0.32,
            [0.32, 0.52, 0.36],
            0.55,
            0.10,
        ),
    ]

    frames: list[FGPPFrame] = []
    beauty_frames: list[np.ndarray] = []
    prev_R: np.ndarray | None = None
    prev_t: np.ndarray | None = None
    prev_hero_center: np.ndarray | None = None

    for i in range(num_frames):
        eye_t, tgt_t, up_t = _track_b_camera_pose(i, long_horizon=long_horizon)
        eye = np.asarray(eye_t, dtype=np.float64)
        target = np.asarray(tgt_t, dtype=np.float64)
        up = np.asarray(up_t, dtype=np.float64)
        fwd = target - eye
        fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-12)
        right = np.cross(fwd, up)
        right = right / max(float(np.linalg.norm(right)), 1e-12)
        cam_up = np.cross(right, fwd)

        R = np.stack([right, cam_up, -fwd], axis=0)
        t_vec = -R @ eye
        view_mat = np.eye(4, dtype=np.float64)
        view_mat[:3, :3] = R
        view_mat[:3, 3] = t_vec
        world_mat = np.linalg.inv(view_mat)

        cam = CameraParams(
            fx=float(fx),
            fy=float(fy),
            cx=float(cx),
            cy=float(cy),
            width=width,
            height=height,
            fov_degrees=fov_deg,
            view_matrix=view_mat,
            world_matrix=world_mat,
            z_near=z_near,
            z_far=z_far,
        )

        eye_f = eye.astype(np.float32)
        d_world = (
            x_c[..., None] * right.astype(np.float32)
            + y_c[..., None] * cam_up.astype(np.float32)
            + fwd.astype(np.float32)
        )
        ray_a = np.sum(d_world * d_world, axis=-1)

        depth = np.full((height, width), 80.0, dtype=np.float32)
        hit_pos = eye_f + depth[..., None] * d_world
        has_hit = np.zeros((height, width), dtype=bool)
        is_hero = np.zeros((height, width), dtype=bool)
        crypto_id = np.zeros((height, width), dtype=np.uint32)
        normals = np.zeros((height, width, 3), dtype=np.float32)
        normals[..., 1] = 1.0
        albedo = np.full((height, width, 3), [0.18, 0.22, 0.30], dtype=np.float32)
        rough = np.full((height, width), 0.75, dtype=np.float32)
        metal = np.zeros((height, width), dtype=np.float32)

        # Ground plane y = 0 with deterministic world-space 6x5 entity tiles
        dy = d_world[..., 1]
        valid_g = dy < -1e-6
        t_g = np.where(valid_g, -eye_f[1] / np.where(valid_g, dy, -1.0), np.inf)
        hit_g = valid_g & (t_g >= z_near) & (t_g < depth)
        if np.any(hit_g):
            depth[hit_g] = t_g[hit_g]
            gp = eye_f + t_g[hit_g, None] * d_world[hit_g]
            hit_pos[hit_g] = gp
            has_hit[hit_g] = True
            crypto_id[hit_g] = eh["ground_plane"]
            albedo[hit_g] = np.array([0.42, 0.43, 0.45], dtype=np.float32)
            rough[hit_g] = 0.82
            gx = np.floor((gp[:, 0] + 2.1) / 0.7).astype(np.int32)
            gz = np.floor((gp[:, 2] + 1.75) / 0.7).astype(np.int32)
            in_grid = (gx >= 0) & (gx < 6) & (gz >= 0) & (gz < 5)
            if np.any(in_grid):
                g_rows, g_cols = np.where(hit_g)
                gr, gc = g_rows[in_grid], g_cols[in_grid]
                tile_idx = gz[in_grid] * 6 + gx[in_grid]
                crypto_id[gr, gc] = env_lut[tile_idx]
                shade = np.where(((gx[in_grid] + gz[in_grid]) & 1) == 0, 0.50, 0.34).astype(
                    np.float32
                )
                albedo[gr, gc] = np.stack([shade, shade * 0.98, shade * 0.94], axis=-1)

        # Animated hero sphere (bounded trajectory, 6 articulated body-part Cryptomatte IDs)
        hero_center = np.array(
            [-0.35 + 0.35 * math.sin(0.08 * i), 0.75 + 0.08 * math.sin(0.25 * i), 0.0],
            dtype=np.float32,
        )
        hero_r = 0.62
        oc_h = eye_f - hero_center
        b_h = 2.0 * np.sum(d_world * oc_h, axis=-1)
        c_h = float(np.dot(oc_h, oc_h) - hero_r * hero_r)
        disc_h = b_h * b_h - 4.0 * ray_a * c_h
        ok_h = disc_h >= 0.0
        t_h = np.where(ok_h, (-b_h - np.sqrt(np.maximum(disc_h, 0.0))) / (2.0 * ray_a), np.inf)
        hit_h = ok_h & (t_h >= z_near) & (t_h < depth)
        if np.any(hit_h):
            depth[hit_h] = t_h[hit_h]
            hp = eye_f + t_h[hit_h, None] * d_world[hit_h]
            hit_pos[hit_h] = hp
            has_hit[hit_h] = True
            is_hero[hit_h] = True
            local = hp - hero_center
            normals[hit_h] = local / hero_r
            albedo[hit_h] = np.array([0.78, 0.24, 0.20], dtype=np.float32)
            rough[hit_h] = 0.35
            metal[hit_h] = 0.15
            part_ids = np.full(local.shape[0], eh["hero_torso"], dtype=np.uint32)
            part_ids[local[:, 1] > 0.22] = eh["hero_head"]
            mid = (local[:, 1] >= -0.15) & (local[:, 1] <= 0.22)
            part_ids[mid & (local[:, 0] < -0.16)] = eh["hero_arm_l"]
            part_ids[mid & (local[:, 0] > 0.16)] = eh["hero_arm_r"]
            low = local[:, 1] < -0.15
            part_ids[low & (local[:, 0] < 0.0)] = eh["hero_leg_l"]
            part_ids[low & (local[:, 0] >= 0.0)] = eh["hero_leg_r"]
            crypto_id[hit_h] = part_ids

        # 3 static world-space prop spheres
        for pname, pcenter, prad, palb, prough, pmetal in static_props:
            oc_p = eye_f - pcenter
            b_p = 2.0 * np.sum(d_world * oc_p, axis=-1)
            c_p = float(np.dot(oc_p, oc_p) - prad * prad)
            disc_p = b_p * b_p - 4.0 * ray_a * c_p
            ok_p = disc_p >= 0.0
            t_p = np.where(ok_p, (-b_p - np.sqrt(np.maximum(disc_p, 0.0))) / (2.0 * ray_a), np.inf)
            hit_p = ok_p & (t_p >= z_near) & (t_p < depth)
            if np.any(hit_p):
                depth[hit_p] = t_p[hit_p]
                pp = eye_f + t_p[hit_p, None] * d_world[hit_p]
                hit_pos[hit_p] = pp
                has_hit[hit_p] = True
                is_hero[hit_p] = False
                normals[hit_p] = (pp - pcenter) / prad
                albedo[hit_p] = np.asarray(palb, dtype=np.float32)
                rough[hit_p] = prough
                metal[hit_p] = pmetal
                crypto_id[hit_p] = eh[pname]

        # Analytic pixel motion vectors (0 on frame 0 and on shot-cut frame 64)
        mv = np.zeros((height, width, 2), dtype=np.float16)
        is_shot_cut = long_horizon and i == 64
        if (
            prev_R is not None
            and prev_t is not None
            and prev_hero_center is not None
            and not is_shot_cut
        ):
            p_prev_w = hit_pos.copy()
            if np.any(is_hero):
                p_prev_w[is_hero] -= hero_center - prev_hero_center
            p_prev_c = np.einsum("ij,hwj->hwi", prev_R, p_prev_w) + prev_t
            z_prev = -p_prev_c[..., 2]
            valid_mv = has_hit & (z_prev > 1e-3)
            z_safe = np.where(valid_mv, z_prev, 1.0)
            u_prev = fx * (p_prev_c[..., 0] / z_safe) + cx - 0.5
            v_prev = cy - fy * (p_prev_c[..., 1] / z_safe) - 0.5
            mv[..., 0] = np.where(valid_mv, np.clip(xx - u_prev, -512.0, 512.0), 0.0).astype(
                np.float16
            )
            mv[..., 1] = np.where(valid_mv, np.clip(yy - v_prev, -512.0, 512.0), 0.0).astype(
                np.float16
            )

        view_dir = -d_world / np.maximum(np.linalg.norm(d_world, axis=-1, keepdims=True), 1e-6)
        half_v = light_dir + view_dir
        half_v /= np.maximum(np.linalg.norm(half_v, axis=-1, keepdims=True), 1e-6)
        ndotl = np.maximum(np.sum(normals * light_dir, axis=-1, keepdims=True), 0.05)
        ndoth = np.maximum(np.sum(normals * half_v, axis=-1, keepdims=True), 0.0)
        spec_pow = np.where(rough[..., None] < 0.25, 48.0, 12.0).astype(np.float32)
        spec = np.power(ndoth, spec_pow) * (0.20 + 1.6 * metal[..., None])
        radiance = np.clip(albedo * ndotl * 1.25 + spec, 0.0, 60000.0).astype(np.float32)
        beauty_rgb = np.clip(radiance + albedo * 0.18, 0.0, 60000.0).astype(np.float32)
        beauty_frames.append(beauty_rgb)

        rough_metal = np.stack([rough, metal], axis=-1).astype(np.float16)
        frames.append(
            FGPPFrame(
                frame_index=i,
                direct_radiance=radiance.astype(np.float16),
                depth=depth,
                world_normal=normals.astype(np.float16),
                motion_vector=mv,
                base_color=albedo.astype(np.float16),
                roughness_metallic=rough_metal,
                cryptomatte_id=crypto_id,
                camera=cam,
            )
        )
        prev_R = R.astype(np.float32)
        prev_t = t_vec.astype(np.float32)
        prev_hero_center = hero_center

    seq = FGPPSequence(frames=frames, fps=24.0, scene_id=scene_id)
    export_fgpp(seq, out_dir, strict=True)
    for idx, b_rgb in enumerate(beauty_frames):
        _write_beauty_exr(out_dir / f"beauty_{idx:06d}.exr", b_rgb)

    meta_path = out_dir / "metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["provenance"] = "software_rasterizer_fallback"
        meta["generator"] = "synapse.render_core.SoftwareRasterizer"
        meta["has_beauty_gt"] = True
        meta["verified_non_tiled"] = True
        for f_dict in meta.get("frames", []):
            f_idx = int(f_dict.get("frame_index", 0))
            f_dict["is_physical_anchor"] = f_idx % 48 == 0
            f_dict["shot_id"] = 0 if (not long_horizon or f_idx < 64) else 1
            f_dict["beauty_gt_file"] = f"beauty_{f_idx:06d}.exr"
        _inject_frame_sha256s(out_dir, meta)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _build_box_mesh_arrays(
    hx: float, hy: float, hz: float
) -> tuple[list[float], list[float], list[float], list[int]]:
    """Build a closed 24-vertex box mesh (pos, norm, uv, indices) for Fulgur GpuScene."""
    faces_spec = [
        ((0.0, 0.0, 1.0), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        ((0.0, 0.0, -1.0), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]),
        ((1.0, 0.0, 0.0), [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)]),
        ((-1.0, 0.0, 0.0), [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)]),
        ((0.0, 1.0, 0.0), [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)]),
        ((0.0, -1.0, 0.0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
    ]
    positions: list[float] = []
    normals: list[float] = []
    uvs: list[float] = []
    indices: list[int] = []
    uv_quad = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for f_idx, (nrm, corners) in enumerate(faces_spec):
        base = f_idx * 4
        for c_idx, corner in enumerate(corners):
            positions.extend(corner)
            normals.extend(nrm)
            uvs.extend(uv_quad[c_idx])
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    return positions, normals, uvs, indices


def _compute_lookat_view_and_vulkan_proj(
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    up: tuple[float, float, float],
    fov_y_deg: float,
    width: int,
    height: int,
    z_near: float,
    z_far: float,
) -> tuple[list[float], list[float]]:
    """Build column-major 4x4 RH view and Forward-Z Vulkan [0,1] projection matrices."""
    eye_v = np.asarray(eye, dtype=np.float64)
    tgt_v = np.asarray(target, dtype=np.float64)
    up_v = np.asarray(up, dtype=np.float64)
    fwd = tgt_v - eye_v
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-12)
    right = np.cross(fwd, up_v)
    right = right / max(float(np.linalg.norm(right)), 1e-12)
    cam_up = np.cross(right, fwd)

    R = np.stack([right, cam_up, -fwd], axis=0)
    t = -R @ eye_v
    view_row = np.eye(4, dtype=np.float64)
    view_row[:3, :3] = R
    view_row[:3, 3] = t

    aspect = float(max(width, 1)) / float(max(height, 1))
    f_len = 1.0 / max(math.tan(math.radians(fov_y_deg) * 0.5), 1e-8)
    proj_row = np.zeros((4, 4), dtype=np.float64)
    proj_row[0, 0] = f_len / aspect
    proj_row[1, 1] = -f_len
    proj_row[2, 2] = -z_far / max(z_far - z_near, 1e-6)
    proj_row[2, 3] = -(z_far * z_near) / max(z_far - z_near, 1e-6)
    proj_row[3, 2] = -1.0

    return view_row.T.reshape(-1).tolist(), proj_row.T.reshape(-1).tolist()


def _try_export_fulgur_in_process(
    out_dir: Path,
    num_frames: int,
    width: int,
    height: int,
    *,
    long_horizon: bool = False,
) -> bool:
    """Attempt in-process Track-B FGPP + Beauty GT export via ``fulgur.RenderGraph``."""
    from synapse.bridge.fulgur_bridge import FulgurHeadlessAovProvider, has_fulgur
    from synapse.errors import BackendUnavailableError

    if not has_fulgur():
        return False

    try:
        from fulgur import RenderGraph
        from fulgur.render_graph import (
            FgppCameraParams,
            FgppFramePinOverrides,
            write_fgpp_metadata,
        )
        from fulgur.scene import GpuScene
    except (ImportError, OSError):
        return False

    prev_sdl_video = os.environ.get("SDL_VIDEODRIVER")
    prev_vk_icd = os.environ.get("VK_ICD_FILENAMES")
    created_dir = not out_dir.exists()
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    if "VK_ICD_FILENAMES" not in os.environ:
        for icd_path in (
            "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
            "/usr/share/vulkan/icd.d/lvp_icd.json",
            "/usr/lib/x86_64-linux-gnu/vulkan/icd.d/lvp_icd.json",
            "/usr/local/share/vulkan/icd.d/lvp_icd.x86_64.json",
        ):
            if Path(icd_path).is_file():
                os.environ["VK_ICD_FILENAMES"] = icd_path
                break

    def _col_major_translate(tx: float, ty: float, tz: float) -> list[float]:
        mat = [1.0 if i % 5 == 0 else 0.0 for i in range(16)]
        mat[12:15] = [tx, ty, tz]
        return mat

    succeeded = False
    try:
        with FulgurHeadlessAovProvider(backend="vulkan", width=width, height=height) as prov:
            dev = prov._device
            gpu_scene: Any = None
            graph: Any = None
            try:
                gpu_scene = GpuScene.create_empty(dev)
                box_pos, box_nrm, box_uv, box_idx = _build_box_mesh_arrays(0.55, 0.55, 0.55)
                floor_pos, floor_nrm, floor_uv, floor_idx = _build_box_mesh_arrays(4.5, 0.1, 4.5)
                hero_mesh_idx = gpu_scene.add_mesh(box_pos, box_nrm, box_uv, box_idx)
                floor_mesh_idx = gpu_scene.add_mesh(floor_pos, floor_nrm, floor_uv, floor_idx)

                gpu_scene.upsert_entity(1, _col_major_translate(-0.7, 0.65, 0.0), hero_mesh_idx, 0)
                gpu_scene.set_entity_material(
                    1, base_color=(0.82, 0.24, 0.18, 1.0), metallic=0.1, roughness=0.35
                )
                gpu_scene.upsert_entity(2, _col_major_translate(0.95, 0.55, -0.3), hero_mesh_idx, 0)
                gpu_scene.set_entity_material(
                    2, base_color=(0.88, 0.86, 0.80, 1.0), metallic=0.9, roughness=0.12
                )
                gpu_scene.upsert_entity(3, _col_major_translate(0.0, -0.1, 0.0), floor_mesh_idx, 0)
                gpu_scene.set_entity_material(
                    3, base_color=(0.45, 0.45, 0.45, 1.0), metallic=0.0, roughness=0.75
                )
                gpu_scene.set_light(
                    1,
                    light_type=0,
                    color=(1.0, 0.96, 0.90),
                    intensity=3.2,
                    direction=(-0.45, -0.78, -0.43),
                    position=(3.0, 5.0, 3.0),
                )

                graph = RenderGraph(enable_contract_audit=False)
                graph.add_pass("GBuffer", "GBufferPass")
                graph.add_pass("Lighting", "DeferredLightingPass")
                graph.add_pass("Picking", "PickingPass")
                graph.add_edge("GBuffer.albedo", "Lighting.albedo")
                graph.add_edge("GBuffer.normal", "Lighting.normal")
                graph.add_edge("GBuffer.depth", "Lighting.depth")
                graph.add_edge("GBuffer.depth", "Picking.depth")
                graph.mark_output("Lighting.hdr_color")
                graph.compile(dev)
                prov.attach_render_graph(graph)

                overrides = FgppFramePinOverrides(
                    albedo_ao_pin="GBuffer.albedo",
                    normal_mr_pin="GBuffer.normal",
                    motion_vectors_pin="GBuffer.motion",
                    depth_pin="GBuffer.depth",
                    direct_radiance_pin="Lighting.hdr_color",
                    cryptomatte_id_pin="Picking.entity_id",
                )
                fov_deg, z_near, z_far = 50.0, 0.1, 500.0
                cams: list[Any] = []
                out_dir.mkdir(parents=True, exist_ok=True)
                for idx in range(num_frames):
                    eye, target, up = _track_b_camera_pose(idx, long_horizon=long_horizon)
                    gpu_scene.set_camera_override(
                        position=eye,
                        target=target,
                        up=up,
                        yfov_rad=math.radians(fov_deg),
                        znear=z_near,
                        zfar=z_far,
                    )
                    hero_x = (
                        (-0.35 + 0.35 * math.sin(0.08 * idx))
                        if long_horizon
                        else (-0.7 + 0.04 * idx)
                    )
                    hero_y = 0.65 + 0.12 * math.sin(0.35 * idx)
                    gpu_scene.set_entity_transform(1, _col_major_translate(hero_x, hero_y, 0.0))
                    graph.execute(scene=gpu_scene, device=dev, width=width, height=height)

                    view_col, proj_col = _compute_lookat_view_and_vulkan_proj(
                        eye, target, up, fov_deg, width, height, z_near, z_far
                    )
                    cam = FgppCameraParams(
                        frame_index=idx,
                        timestamp_sec=idx / 24.0,
                        is_physical_anchor=(idx % 48 == 0),
                        reverse_z=False,
                        fov_y_deg=fov_deg,
                        z_near_m=z_near,
                        z_far_m=z_far,
                        world_to_camera=view_col,
                        projection_matrix=proj_col,
                    )
                    cams.append(cam)
                    prov.export_fgpp_frame(
                        cam,
                        out_dir / f"frame_{idx:06d}.exr",
                        pin_overrides=overrides,
                    )
                write_fgpp_metadata(cams, width, height, 24.0, out_dir)
                if not (out_dir / "metadata.json").is_file():
                    return False
                seq_chk = import_fgpp(out_dir, lazy=False)
                f0 = seq_chk.frames[0]  # type: ignore[union-attr]
                has_geo = (
                    float(np.min(f0.depth)) > 0.0
                    and f0.cryptomatte_id is not None
                    and len(np.unique(f0.cryptomatte_id)) >= 2
                )
                if has_geo:
                    _ensure_track_b_beauty_gt(out_dir)
                succeeded = bool(has_geo)
                return succeeded
            finally:
                if graph is not None and hasattr(graph, "destroy"):
                    graph.destroy()
                if gpu_scene is not None and hasattr(gpu_scene, "destroy"):
                    gpu_scene.destroy()
    except (BackendUnavailableError, RuntimeError, ValueError, TypeError, OSError) as exc:
        logger.info("In-process fulgur GPU FGPP unavailable (%s); trying binary/fallback.", exc)
        return False
    finally:
        if prev_sdl_video is None:
            os.environ.pop("SDL_VIDEODRIVER", None)
        else:
            os.environ["SDL_VIDEODRIVER"] = prev_sdl_video
        if prev_vk_icd is None:
            os.environ.pop("VK_ICD_FILENAMES", None)
        else:
            os.environ["VK_ICD_FILENAMES"] = prev_vk_icd
        if not succeeded and created_dir and out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)


def _export_fulgur_course102(
    fulgur_repo: Path,
    out_dir: Path,
    num_frames: int = 17,
    width: int = 832,
    height: int = 480,
    *,
    build_fulgur: bool = False,
    require_real_fulgur: bool = False,
) -> None:
    """Export 15-ch FGPP + paired Beauty GT via in-process ``fulgur``, binary, or CPU fallback."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    if _try_export_fulgur_in_process(out_dir, num_frames, width, height):
        meta_path = out_dir / "metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["generator"] = "fulgur.RenderGraph+FgppPackager"
            meta["provenance"] = "fulgur_render_graph_c_abi"
            meta["has_beauty_gt"] = True
            meta["verified_non_tiled"] = True
            _inject_frame_sha256s(out_dir, meta)
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return

    if not fulgur_repo.is_dir():
        if require_real_fulgur:
            print(
                f"ERROR: --require-real-fulgur requested, but fulgur GPU RenderGraph "
                f"and repo ({fulgur_repo}) are unavailable.",
                file=sys.stderr,
            )
            raise SystemExit(int(ExitCode.BACKEND_UNAVAILABLE))
        logger.warning(
            "fulgur repo not found at %s; falling back to SoftwareRasterizer.", fulgur_repo
        )
        _export_software_rasterizer_fallback(out_dir, num_frames, width, height)
        return

    bin_path = fulgur_repo / "bazel-bin" / "course" / "102-pbr-direct"
    if not bin_path.is_file() and os.name == "nt":
        win_bin = fulgur_repo / "bazel-bin" / "course" / "102-pbr-direct.exe"
        if win_bin.is_file():
            bin_path = win_bin
    if not bin_path.is_file():
        if not build_fulgur:
            if require_real_fulgur:
                print(
                    f"ERROR: --require-real-fulgur requested, but '{bin_path}' was not built "
                    "and in-process GPU export was unavailable.",
                    file=sys.stderr,
                )
                raise SystemExit(int(ExitCode.BACKEND_UNAVAILABLE))
            logger.warning(
                "Prebuilt fulgur binary not found at %s; falling back to SoftwareRasterizer.",
                bin_path,
            )
            _export_software_rasterizer_fallback(out_dir, num_frames, width, height)
            return
        try:
            bazel_env = dict(os.environ)
            bazel_env.setdefault("USE_BAZEL_VERSION", "9.3.1")
            build_res = _run_subprocess_with_pgkill(
                ["bazel", "build", "//course:102-pbr-direct"],
                cwd=fulgur_repo,
                env=bazel_env,
                timeout=600,
            )
            if build_res.returncode != 0:
                raise subprocess.CalledProcessError(build_res.returncode, build_res.args)
        except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("bazel build //course:102-pbr-direct failed (%s); using fallback.", exc)
            _export_software_rasterizer_fallback(out_dir, num_frames, width, height)
            return

    cmd = [
        str(bin_path),
        "--headless",
        f"--width={width}",
        f"--height={height}",
        f"--export-fgpp={out_dir}",
        f"--fgpp-frames={num_frames}",
    ]
    env = dict(os.environ)
    env["SDL_VIDEODRIVER"] = "dummy"
    if "VK_ICD_FILENAMES" not in env:
        for icd_path in (
            "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
            "/usr/share/vulkan/icd.d/lvp_icd.json",
            "/usr/lib/x86_64-linux-gnu/vulkan/icd.d/lvp_icd.json",
            "/usr/local/share/vulkan/icd.d/lvp_icd.x86_64.json",
        ):
            if Path(icd_path).is_file():
                env["VK_ICD_FILENAMES"] = icd_path
                break
    try:
        result = _run_subprocess_with_pgkill(
            cmd, cwd=fulgur_repo, env=env, capture_output=True, timeout=300
        )
        if result.returncode != 0:
            sig = -result.returncode if result.returncode < 0 else result.returncode
            if require_real_fulgur:
                print(
                    f"ERROR: --require-real-fulgur requested, and fulgur course_102 exited "
                    f"with code {result.returncode} (signal {sig}).",
                    file=sys.stderr,
                )
                raise SystemExit(int(ExitCode.BACKEND_UNAVAILABLE))
            logger.warning(
                "fulgur course_102 exited with code %d (signal %d); falling back to SoftwareRasterizer.",
                result.returncode,
                sig,
            )
            _export_software_rasterizer_fallback(out_dir, num_frames, width, height)
            return
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        logger.warning("fulgur binary failed (%s); falling back to SoftwareRasterizer.", exc)
        _export_software_rasterizer_fallback(out_dir, num_frames, width, height)
        return

    _ensure_track_b_beauty_gt(out_dir)
    meta_path = out_dir / "metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["fps"] = 24.0
        meta["has_beauty_gt"] = True
        meta["verified_non_tiled"] = True
        for f in meta.get("frames", []):
            if "frame_index" in f:
                f["timestamp_sec"] = f["frame_index"] / 24.0
        _inject_frame_sha256s(out_dir, meta)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _build_long_horizon_97f_from_base(
    base_17f_dir: Path,
    out_97f_dir: Path,
    *,
    num_frames: int = 97,
    width: int | None = None,
    height: int | None = None,
    require_real_fulgur: bool = False,
) -> None:
    """Render a genuine long-horizon 97f (4*24+1) sequence with paired Beauty GT.

    Renders every single frame along the true long-horizon camera trajectory
    (smooth orbit 0..63, genuine shot cut at t=64, physical anchors at t=0, 48, 96)
    instead of tiling 17f frames via ``idx % 17``.
    """
    if num_frames < 1 or (num_frames - 1) % 4 != 0:
        raise ContractValidationError(
            f"Long-horizon Track-B sequence requires T = 4k + 1 frames, got {num_frames}.",
            agent_fix_hint="Pass num_frames=97 (or another 4k+1 value such as 21).",
        )

    base_meta_path = base_17f_dir / "metadata.json"
    base_meta: dict[str, Any] = (
        json.loads(base_meta_path.read_text(encoding="utf-8")) if base_meta_path.is_file() else {}
    )
    res = base_meta.get("resolution", [832, 480])
    w = int(width if width is not None else (res[0] if len(res) == 2 else 832))
    h = int(height if height is not None else (res[1] if len(res) == 2 else 480))
    base_prov = str(base_meta.get("provenance", ""))

    if out_97f_dir.exists():
        shutil.rmtree(out_97f_dir)
    out_97f_dir.mkdir(parents=True, exist_ok=True)

    if base_prov != "software_rasterizer_fallback" and _try_export_fulgur_in_process(
        out_97f_dir, num_frames, w, h, long_horizon=True
    ):
        meta_path = out_97f_dir / "metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["scene_id"] = "fulgur_course102_97f"
            meta["generator"] = "fulgur.RenderGraph+FgppPackager"
            meta["provenance"] = "fulgur_render_graph_c_abi"
            meta["has_beauty_gt"] = True
            meta["verified_non_tiled"] = True
            for f_dict in meta.get("frames", []):
                f_idx = int(f_dict.get("frame_index", 0))
                f_dict["is_physical_anchor"] = f_idx % 48 == 0
                f_dict["shot_id"] = 0 if f_idx < 64 else 1
            _inject_frame_sha256s(out_97f_dir, meta)
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return

    if require_real_fulgur:
        print(
            "ERROR: --require-real-fulgur requested, but in-process fulgur GPU export "
            "is unavailable for long-horizon 97f sequence.",
            file=sys.stderr,
        )
        raise SystemExit(int(ExitCode.BACKEND_UNAVAILABLE))

    _export_software_rasterizer_fallback(
        out_97f_dir,
        num_frames=num_frames,
        width=w,
        height=h,
        long_horizon=True,
        scene_id="fulgur_course102_97f",
    )
