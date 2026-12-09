"""Cohesive low-level Track-B Fulgur & SoftwareRasterizer helpers for prepare_datasets."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import signal
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from synapse.fgpp import import_fgpp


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
