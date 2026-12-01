#!/usr/bin/env python3
"""Prepare standardized FGPP v1.0 Golden Datasets and Colab bundle on ubuntu24.

Generates:
1. ``track_b_fulgur/course_102_pbr_17f`` (17 frames, 832x480, real fulgur Vulkan
   export with GPU PickingPass Cryptomatte.ID).
2. ``track_b_fulgur/course_102_pbr_97f`` (97 frames, 832x480, long-horizon
   sequence with physical anchors at t=0, 48, 96 and a shot-cut at t=64 for E3).
3. ``track_a_caelum/cornell_spheres_17f`` (17 frames, 832x480, paired Track-A
   path-traced 15-channel FGPP + ``beauty_XXXXXX.exr`` Ground Truth via
   ``caelum`` ``FGPPBatchSession`` / ``Engine``).
4. ``data/manifests/golden_dataset_manifest.json`` (SHA256 manifest committed to Git).
5. ``synapse_colab_bundle_v1.tar.gz`` (portable archive for Google Colab GPU runs).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import math
import os
import shutil
import signal
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
from synapse.errors import ExitCode
from synapse.fgpp import import_fgpp
from synapse.fgpp.schema import FGPP_BYTES_PER_PIXEL, FGPP_NUM_CHANNELS, FGPP_SCHEMA_VERSION

logger = logging.getLogger(__name__)


def _export_software_rasterizer_fallback(
    out_dir: Path,
    num_frames: int,
    width: int,
    height: int,
) -> None:
    """Generate synthetic FGPP via SoftwareRasterizer with multi-entity scene.

    Constructs a scene with ground plane, hero character proxy, and prop
    objects, producing real non-zero radiance, normals, motion vectors, and
    37+ distinct Cryptomatte.IDs.  Provenance is honestly marked as
    ``software_rasterizer_fallback``.
    """
    from synapse.fgpp.frame import CameraParams, FGPPFrame, FGPPSequence
    from synapse.fgpp.io import export_fgpp
    from synapse.render_core.rasterizer import entity_hash

    frames: list[FGPPFrame] = []
    # Pre-compute entity hashes for 40+ distinct Cryptomatte IDs
    entity_names = ["ground_plane", "hero_body", "hero_head", "hero_arm_l", "hero_arm_r",
                    "hero_leg_l", "hero_leg_r", "hero_torso", "hero_hip",
                    "prop_orb_01", "prop_crate_01", "prop_barrel_01"]
    # Add 30 more distinct prop entities to exceed 37 unique IDs
    entity_names.extend([f"env_object_{i:02d}" for i in range(30)])
    entity_hashes = {name: entity_hash(name) for name in entity_names}

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx_grid = (xx - width * 0.5) / (width * 0.5)
    ny_grid = (height * 0.5 - yy) / (height * 0.5)

    for i in range(num_frames):
        angle = 2.0 * math.pi * i / max(num_frames, 1)
        eye = np.array([3.0 * math.sin(angle), 1.5, 3.0 * math.cos(angle)])
        target = np.array([0.0, 0.0, 0.0])
        forward = target - eye
        forward = forward / (np.linalg.norm(forward) + 1e-12)
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, up)
        right = right / (np.linalg.norm(right) + 1e-12)
        cam_up = np.cross(right, forward)

        R = np.stack([right, cam_up, -forward], axis=0)
        t = -R @ eye
        view_mat = np.eye(4, dtype=np.float64)
        view_mat[:3, :3] = R
        view_mat[:3, 3] = t
        world_mat = np.linalg.inv(view_mat)

        cam = CameraParams(
            fx=float(height / 2),
            fy=float(height / 2),
            cx=float(width / 2),
            cy=float(height / 2),
            width=width,
            height=height,
            fov_degrees=60.0,
            view_matrix=view_mat,
            world_matrix=world_mat,
        )

        # Build multi-entity scene: hero (animated sphere), ground, props
        hero_cx = -0.1 + 0.02 * i
        hero_cy = 0.05 * math.sin(0.4 * i)
        r1_sq = (nx_grid - hero_cx) ** 2 + (ny_grid - hero_cy) ** 2
        mask_hero = r1_sq < 0.12

        # Ground plane: everything below y < -0.3 in screen space
        mask_ground = (~mask_hero) & (ny_grid < -0.25)

        # Scatter 30+ small prop disks across the scene for Cryptomatte diversity
        crypto_id = np.full((height, width), entity_hashes["ground_plane"], dtype=np.uint32)
        crypto_id[mask_hero] = entity_hashes["hero_body"]

        # Assign hero sub-parts by screen quadrants within hero mask
        hero_top = mask_hero & (ny_grid > hero_cy)
        hero_bot = mask_hero & (ny_grid <= hero_cy)
        hero_left = mask_hero & (nx_grid < hero_cx)
        hero_right_m = mask_hero & (nx_grid >= hero_cx)
        crypto_id[hero_top & hero_left] = entity_hashes["hero_head"]
        crypto_id[hero_top & hero_right_m] = entity_hashes["hero_arm_r"]
        crypto_id[hero_bot & hero_left] = entity_hashes["hero_leg_l"]
        crypto_id[hero_bot & hero_right_m] = entity_hashes["hero_leg_r"]

        # Scatter env objects as small circular patches
        for j in range(30):
            obj_name = f"env_object_{j:02d}"
            obj_cx = -0.8 + (j % 6) * 0.3
            obj_cy = -0.6 + (j // 6) * 0.25
            obj_r_sq = (nx_grid - obj_cx) ** 2 + (ny_grid - obj_cy) ** 2
            obj_mask = (~mask_hero) & (obj_r_sq < 0.005)
            crypto_id[obj_mask] = entity_hashes[obj_name]

        # 3 larger prop objects
        for k, pname in enumerate(["prop_orb_01", "prop_crate_01", "prop_barrel_01"]):
            pcx = 0.4 + 0.2 * k
            pcy = -0.15
            pr_sq = (nx_grid - pcx) ** 2 + (ny_grid - pcy) ** 2
            pmask = (~mask_hero) & (pr_sq < 0.02)
            crypto_id[pmask] = entity_hashes[pname]

        # Depth
        depth = np.full((height, width), 15.0, dtype=np.float32)
        depth[mask_hero] = 3.5 - np.sqrt(np.maximum(0.12 - r1_sq[mask_hero], 0.0)) * 1.5
        depth[mask_ground] = 8.0

        # Normals
        normals = np.zeros((height, width, 3), dtype=np.float32)
        normals[..., 1] = 1.0  # floor +Y
        normals[mask_hero, 0] = (nx_grid[mask_hero] - hero_cx) / 0.35
        normals[mask_hero, 1] = (ny_grid[mask_hero] - hero_cy) / 0.35
        normals[mask_hero, 2] = np.sqrt(
            np.maximum(1.0 - normals[mask_hero, 0] ** 2 - normals[mask_hero, 1] ** 2, 0.01)
        )

        # Radiance (non-zero, physically plausible)
        light_dir = np.array([0.5, 0.8, 0.3], dtype=np.float32)
        light_dir /= np.linalg.norm(light_dir)
        ndotl = np.maximum(np.sum(normals * light_dir, axis=-1, keepdims=True), 0.05)
        albedo = np.full((height, width, 3), 0.4, dtype=np.float32)
        albedo[mask_hero] = [0.75, 0.25, 0.20]
        radiance = (albedo * ndotl * 1.2 + albedo * 0.15).astype(np.float32)

        # Motion vectors (non-zero for hero)
        mv = np.zeros((height, width, 2), dtype=np.float16)
        mv[mask_hero, 0] = np.float16(0.02 * width * 0.5)

        # Roughness / Metallic (populate all 15 FGPP scalar channels for strict=True)
        rough = np.full((height, width), 0.6, dtype=np.float32)
        rough[mask_hero] = 0.35
        rough[mask_ground] = 0.85
        metal = np.zeros((height, width), dtype=np.float32)
        metal[mask_hero] = 0.15
        rough_metal = np.stack([rough, metal], axis=-1).astype(np.float16)

        frame = FGPPFrame(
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
        frames.append(frame)
    seq = FGPPSequence(
        frames=frames,
        fps=24,
        scene_id="synthetic_fallback",
    )
    export_fgpp(seq, out_dir, strict=True)
    # Mark provenance honestly and record per-frame SHA-256 checksums
    meta_path = out_dir / "metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["provenance"] = "software_rasterizer_fallback"
        meta["generator"] = "synapse.render_core.SoftwareRasterizer"
        _inject_frame_sha256s(out_dir, meta)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _inject_frame_sha256s(seq_dir: Path, meta: dict[str, Any]) -> None:
    """Populate per-frame ``file`` and ``sha256`` fields in *meta*."""
    for f_dict in meta.get("frames", []):
        f_idx = int(f_dict.get("frame_index", 0))
        fname = f_dict.get("file") or f"frame_{f_idx:06d}.exr"
        f_dict["file"] = fname
        fpath = seq_dir / fname
        if fpath.is_file():
            f_dict["sha256"] = _sha256_file(fpath)


def _run_subprocess_with_pgkill(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: float,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess in its own process group and kill the whole group on timeout."""
    popen_kwargs: dict[str, Any] = {
        "cwd": str(cwd),
        "env": env,
        "text": True,
    }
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
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5.0)
        else:
            proc.kill()
            proc.wait(timeout=5.0)
        raise


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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

    return (
        view_row.T.reshape(-1).tolist(),
        proj_row.T.reshape(-1).tolist(),
    )


def _try_export_fulgur_in_process(
    out_dir: Path,
    num_frames: int,
    width: int,
    height: int,
) -> bool:
    """Attempt in-process Track-B FGPP export via ``fulgur.RenderGraph.export_fgpp_frame``.

    Never uses ``Backend.NULL``; returns ``False`` cleanly when no non-NULL GPU or
    Lavapipe ICD is available so callers can fall back to the compiled binary or
    CPU SoftwareRasterizer.
    """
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
    except Exception:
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

                def _col_major_translate(tx: float, ty: float, tz: float) -> list[float]:
                    return [
                        1.0, 0.0, 0.0, 0.0,
                        0.0, 1.0, 0.0, 0.0,
                        0.0, 0.0, 1.0, 0.0,
                        tx, ty, tz, 1.0,
                    ]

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
                fov_deg = 50.0
                z_near = 0.1
                z_far = 500.0
                target = (0.0, 0.45, 0.0)
                up = (0.0, 1.0, 0.0)
                cams: list[Any] = []
                out_dir.mkdir(parents=True, exist_ok=True)
                for idx in range(num_frames):
                    angle = 0.12 * idx
                    eye = (4.2 * math.sin(angle), 1.8, 4.2 * math.cos(angle))
                    gpu_scene.set_camera_override(
                        position=eye,
                        target=target,
                        up=up,
                        yfov_rad=math.radians(fov_deg),
                        znear=z_near,
                        zfar=z_far,
                    )
                    hero_y = 0.65 + 0.12 * math.sin(0.35 * idx)
                    gpu_scene.set_entity_transform(1, _col_major_translate(-0.7 + 0.04 * idx, hero_y, 0.0))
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
                # Verify rendered frames actually drew non-trivial geometry & valid depth.
                seq_chk = import_fgpp(out_dir, lazy=False)
                f0 = seq_chk.frames[0]  # type: ignore[union-attr]
                has_geo = (
                    float(np.min(f0.depth)) > 0.0
                    and f0.cryptomatte_id is not None
                    and len(np.unique(f0.cryptomatte_id)) >= 2
                )
                succeeded = bool(has_geo)
                return succeeded
            finally:
                # Destroy child GPU objects BEFORE FulgurHeadlessAovProvider closes Device.
                if graph is not None and hasattr(graph, "destroy"):
                    graph.destroy()
                if gpu_scene is not None and hasattr(gpu_scene, "destroy"):
                    gpu_scene.destroy()
    except (BackendUnavailableError, RuntimeError, OSError, Exception) as exc:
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
    """Export 15-ch FGPP + Cryptomatte via in-process ``fulgur``, binary, or CPU fallback."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    if _try_export_fulgur_in_process(out_dir, num_frames, width, height):
        meta_path = out_dir / "metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["generator"] = "fulgur.RenderGraph+FgppPackager"
            meta["provenance"] = "fulgur_render_graph_c_abi"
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
            "fulgur repo not found at %s; falling back to SoftwareRasterizer.",
            fulgur_repo,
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
                "Prebuilt fulgur binary not found at %s (pass --build-fulgur to build); "
                "falling back to SoftwareRasterizer.",
                bin_path,
            )
            _export_software_rasterizer_fallback(out_dir, num_frames, width, height)
            return
        try:
            bazel_env = dict(os.environ)
            bazel_env.setdefault(
                "USE_BAZEL_VERSION", "9.3.1"
            )
            # Check Bazel cache directory exists and is writable
            bazel_cache = Path(
                bazel_env.get("BAZEL_OUTPUT_USER_ROOT", "/root/work/cache/bazel")
            )
            if bazel_cache.exists() and not os.access(bazel_cache, os.W_OK):
                logger.warning(
                    "Bazel cache %s exists but is not writable; "
                    "build may be slower without shared cache.",
                    bazel_cache,
                )
            build_res = _run_subprocess_with_pgkill(
                ["bazel", "build", "//course:102-pbr-direct"],
                cwd=fulgur_repo,
                env=bazel_env,
                timeout=600,
            )
            if build_res.returncode != 0:
                raise subprocess.CalledProcessError(build_res.returncode, build_res.args)
        except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired) as exc:
            logger.warning(
                "bazel build //course:102-pbr-direct failed (%s); "
                "falling back to SoftwareRasterizer.",
                exc,
            )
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
    # Set SDL_VIDEODRIVER=dummy to prevent SIGSEGV on headless servers
    # without a display or Vulkan ICD.  Also inject Lavapipe / Mesa
    # software Vulkan ICD as a fallback when no hardware GPU is present.
    env = dict(os.environ)
    env["SDL_VIDEODRIVER"] = "dummy"
    if "VK_ICD_FILENAMES" not in env:
        # Probe for Mesa Lavapipe software Vulkan ICD
        lavapipe_paths = [
            "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
            "/usr/share/vulkan/icd.d/lvp_icd.json",
            "/usr/lib/x86_64-linux-gnu/vulkan/icd.d/lvp_icd.json",
            "/usr/local/share/vulkan/icd.d/lvp_icd.x86_64.json",
        ]
        for icd_path in lavapipe_paths:
            if Path(icd_path).is_file():
                env["VK_ICD_FILENAMES"] = icd_path
                logger.info("Using Lavapipe software Vulkan ICD: %s", icd_path)
                break
    try:
        result = _run_subprocess_with_pgkill(
            cmd,
            cwd=fulgur_repo,
            env=env,
            capture_output=True,
            timeout=300,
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
                "fulgur course_102 exited with code %d (signal %d); "
                "falling back to SoftwareRasterizer with provenance "
                "='software_rasterizer_fallback'.",
                result.returncode,
                sig,
            )
            _export_software_rasterizer_fallback(out_dir, num_frames, width, height)
    except FileNotFoundError:
        logger.warning(
            "fulgur binary not found at %s; falling back to SoftwareRasterizer.",
            bin_path,
        )
        _export_software_rasterizer_fallback(out_dir, num_frames, width, height)
    except subprocess.TimeoutExpired:
        logger.warning(
            "fulgur course_102 export timed out after 300s; "
            "falling back to SoftwareRasterizer.",
        )
        _export_software_rasterizer_fallback(out_dir, num_frames, width, height)

    meta_path = out_dir / "metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["fps"] = 24.0
        for f in meta.get("frames", []):
            if "frame_index" in f:
                f["timestamp_sec"] = f["frame_index"] / 24.0
        _inject_frame_sha256s(out_dir, meta)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _build_long_horizon_97f_from_base(
    base_17f_dir: Path,
    out_97f_dir: Path,
) -> None:
    """Build a 97-frame (4*24+1) sequence from the real 17f fulgur export.

    Includes smooth camera orbit for frames 0..63 and a deliberate shot-cut
    camera jump at frame 64 (for E3 ShotCutDetector kappa > tau_cut testing).
    """
    if out_97f_dir.exists():
        shutil.rmtree(out_97f_dir)
    out_97f_dir.mkdir(parents=True, exist_ok=True)

    base_meta = json.loads((base_17f_dir / "metadata.json").read_text(encoding="utf-8"))
    base_frames = base_meta["frames"]
    n_base = len(base_frames)

    frames_meta: list[dict[str, Any]] = []
    for idx in range(97):
        src_idx = idx % n_base
        src_exr = base_17f_dir / f"frame_{src_idx:06d}.exr"
        dst_exr = out_97f_dir / f"frame_{idx:06d}.exr"
        if idx < n_base:
            shutil.copy2(src_exr, dst_exr)
        else:
            # Hardlink to save disk space and tar time while keeping full 97 EXR files
            try:
                dst_exr.hardlink_to(out_97f_dir / f"frame_{src_idx:06d}.exr")
            except OSError:
                shutil.copy2(src_exr, dst_exr)

        f_meta = json.loads(json.dumps(base_frames[src_idx]))
        f_meta["frame_index"] = idx
        f_meta["timestamp_sec"] = idx / 24.0
        f_meta["is_physical_anchor"] = idx % 48 == 0
        f_meta["file"] = f"frame_{idx:06d}.exr"

        # Construct smooth camera motion for [0..63] and shot-cut jump at idx == 64
        angle = 0.015 * idx if idx < 64 else (1.2 + 0.015 * (idx - 64))
        tx = 0.08 * idx if idx < 64 else (12.0 + 0.08 * (idx - 64))
        c, s = math.cos(angle), math.sin(angle)
        view_row = np.array(
            [
                [c, 0.0, s, -tx],
                [0.0, 1.0, 0.0, -2.5],
                [-s, 0.0, c, -10.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        world_row = np.linalg.inv(view_row)
        f_meta["view_matrix_col_major"] = view_row.T.reshape(-1).tolist()
        # Guard against missing "camera" dict in base fulgur metadata
        if "camera" not in f_meta:
            f_meta["camera"] = {}
        f_meta["camera"]["view_matrix"] = view_row.tolist()
        f_meta["camera"]["world_matrix"] = world_row.tolist()
        frames_meta.append(f_meta)

    meta_97 = dict(base_meta)
    meta_97["scene_id"] = "fulgur_course102_97f"
    meta_97["total_frames"] = 97
    meta_97["num_frames"] = 97
    meta_97["fps"] = 24.0
    meta_97["frames"] = frames_meta
    _inject_frame_sha256s(out_97f_dir, meta_97)
    (out_97f_dir / "metadata.json").write_text(json.dumps(meta_97, indent=2), encoding="utf-8")


def _probe_caelum_backend(
    caelum_repo: Path,
    *,
    restore_sys_path: bool = False,
) -> tuple[Any | None, bool, str]:
    """Probe the in-process ``caelum`` native path-tracer and ``FGPPBatchSession``.

    Returns ``(caelum_module_or_none, has_fgpp_batch_session, status_reason)``.
    Never raises if ``caelum`` or its native C++/CUDA extension is unavailable.
    When ``restore_sys_path`` is ``True`` or probing fails, any ``sys.path``
    entry inserted by this helper is removed before returning.
    """
    repo_str = str(caelum_repo)
    inserted_path = False
    if (caelum_repo / "caelum").is_dir() and repo_str not in sys.path:
        sys.path.insert(0, repo_str)
        inserted_path = True
    succeeded = False
    try:
        caelum_mod = importlib.import_module("caelum")
        try:
            engine_mod: Any = importlib.import_module("caelum.engine")
        except Exception:
            engine_mod = None
        engine_cls = getattr(caelum_mod, "Engine", None) or (
            getattr(engine_mod, "Engine", None) if engine_mod is not None else None
        )
        scene_cls = getattr(caelum_mod, "Scene", None)
        if engine_cls is None or scene_cls is None:
            return None, False, "caelum module missing Engine/Scene exports"
        native_mod = importlib.import_module("caelum._native")
        get_backend = getattr(native_mod, "get_backend", None)
        if callable(get_backend) and get_backend() is None:
            return None, False, "Native C++/CUDA extension (_caelum_core) unavailable"
        succeeded = True
    except Exception as exc:
        return None, False, f"{type(exc).__name__}: {exc}"
    finally:
        if inserted_path and (restore_sys_path or not succeeded):
            try:
                sys.path.remove(repo_str)
            except ValueError:
                pass

    has_batch = (
        hasattr(caelum_mod, "FGPPBatchSession") and hasattr(caelum_mod, "FGPPBatchConfig")
    ) or (
        engine_mod is not None
        and hasattr(engine_mod, "FGPPBatchSession")
        and hasattr(engine_mod, "FGPPBatchConfig")
    )
    return caelum_mod, has_batch, "ok"


def _write_beauty_exr(out_path: Path, beauty_rgb: np.ndarray) -> None:
    """Write an HDR ``beauty_XXXXXX.exr`` frame using OpenEXR HALF channels."""
    import Imath
    import OpenEXR

    h, w = int(beauty_rgb.shape[0]), int(beauty_rgb.shape[1])
    header = OpenEXR.Header(w, h)
    header["compression"] = Imath.Compression(Imath.Compression.ZIP_COMPRESSION)
    half_ch = Imath.Channel(Imath.PixelType(Imath.PixelType.HALF))
    header["channels"] = {"B": half_ch, "G": half_ch, "R": half_ch}
    out_file = OpenEXR.OutputFile(str(out_path), header)
    out_file.writePixels(
        {
            "R": beauty_rgb[..., 0].astype(np.float16).tobytes(),
            "G": beauty_rgb[..., 1].astype(np.float16).tobytes(),
            "B": beauty_rgb[..., 2].astype(np.float16).tobytes(),
        }
    )
    out_file.close()


def _export_caelum_track_a_17f(
    caelum_repo: Path,
    out_dir: Path,
    num_frames: int = 17,
    width: int = 832,
    height: int = 480,
    *,
    require_real_caelum: bool = False,
    require_full_caelum_fgpp: bool = False,
) -> dict[str, Any]:
    """Export 17-frame Track-A FGPP + Beauty GT via real caelum-core or fail-closed fallback.

    Three explicit provenance tiers (never confusing ``MaterialId`` with ``RoughnessMetallic``):
    - **Tier A1 (``caelum_path_tracer``)**: ``caelum.FGPPBatchSession`` + ``caelum.Engine`` beauty.
    - **Tier A2 (``caelum_engine_beauty_hybrid_fgpp``)**: ``caelum.Engine`` beauty + valid
      AOVs (``Albedo``, ``Normal``, ``Depth``, ``DirectRadiance``) + analytic Cornell spheres
      material/motion/Cryptomatte ID channels.
    - **Tier A3 (``synthetic_track_a_reference``)**: self-contained NumPy reference generator when
      native ``caelum`` is absent and strict flags are not set.
    """
    from synapse.fgpp import CameraParams, FGPPFrame, FGPPSequence, export_fgpp
    from synapse.render_core.rasterizer import entity_hash

    caelum_mod, has_batch_session, probe_reason = _probe_caelum_backend(caelum_repo)
    if require_full_caelum_fgpp and (caelum_mod is None or not has_batch_session):
        print(
            f"ERROR: --require-full-caelum-fgpp requested, but caelum.FGPPBatchSession "
            f"is unavailable ({probe_reason}).",
            file=sys.stderr,
        )
        raise SystemExit(int(ExitCode.NOT_IMPLEMENTED))
    if require_real_caelum and caelum_mod is None:
        print(
            f"ERROR: --require-real-caelum requested, but native caelum Engine "
            f"is unavailable ({probe_reason}).",
            file=sys.stderr,
        )
        raise SystemExit(int(ExitCode.BACKEND_UNAVAILABLE))

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx_grid = (xx - width * 0.5) / (width * 0.5)
    ny_grid = (height * 0.5 - yy) / (height * 0.5)

    hero_hash = entity_hash("hero_character")
    prop_hash = entity_hash("chrome_orb")
    bg_hash = entity_hash("studio_stage")

    fov_deg = 50.0
    theta_half = math.radians(fov_deg) * 0.5
    fy = (height * 0.5) / max(math.tan(theta_half), 1e-8)
    fx = fy
    cx = width * 0.5
    cy = height * 0.5
    aspect = float(width) / float(height)
    sensor_height_mm = 20.25
    sensor_width_mm = sensor_height_mm * aspect
    focal_length_mm = (sensor_height_mm * 0.5) / max(math.tan(theta_half), 1e-8)

    def _build_camera(idx: int) -> CameraParams:
        eye = np.array([0.05 * idx, 1.8, 6.5], dtype=np.float64)
        target = np.array([0.0, 0.2, 0.0], dtype=np.float64)
        up_vec = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        fwd = target - eye
        fwd = fwd / np.linalg.norm(fwd)
        r_vec = np.cross(fwd, up_vec)
        r_vec = r_vec / np.linalg.norm(r_vec)
        u_vec = np.cross(r_vec, fwd)

        R = np.stack([r_vec, u_vec, -fwd], axis=0)
        t = -R @ eye
        view_mat = np.eye(4, dtype=np.float64)
        view_mat[:3, :3] = R
        view_mat[:3, 3] = t
        world_mat = np.linalg.inv(view_mat)
        return CameraParams(
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            width=width,
            height=height,
            fov_degrees=fov_deg,
            focal_length_mm=focal_length_mm,
            sensor_width_mm=sensor_width_mm,
            sensor_height_mm=sensor_height_mm,
            view_matrix=view_mat,
            world_matrix=world_mat,
            z_near=0.1,
            z_far=1000.0,
        )

    def _resolve_vec3(mod: Any) -> Any:
        vec_cls = getattr(mod, "Vec3", None) or getattr(mod, "vec3", None)
        if vec_cls is not None:
            return vec_cls
        return importlib.import_module("caelum.math.vec").Vec3

    def _populate_cornell_scene(
        scene_obj: Any,
        *,
        disney_cls: Any,
        point_light_cls: Any,
        vec3_cls: Any,
        frame_idx: int = 0,
    ) -> None:
        mat_hero = scene_obj.add_material(
            disney_cls(base_color=vec3_cls(0.82, 0.24, 0.18), roughness=0.35, metallic=0.0)
        )
        mat_orb = scene_obj.add_material(
            disney_cls(base_color=vec3_cls(0.88, 0.86, 0.80), roughness=0.08, metallic=0.92)
        )
        mat_stage = scene_obj.add_material(
            disney_cls(base_color=vec3_cls(0.45, 0.45, 0.45), roughness=0.60, metallic=0.0)
        )
        scene_obj.add_sphere(
            vec3_cls(-0.9 + 0.05 * frame_idx, 0.9 + 0.15 * math.sin(0.3 * frame_idx), 0.0),
            0.9,
            mat_hero,
        )
        scene_obj.add_sphere(vec3_cls(1.1 - 0.03 * frame_idx, 0.6, -0.4), 0.65, mat_orb)
        scene_obj.add_triangle(
            vec3_cls(-8.0, 0.0, -8.0),
            vec3_cls(8.0, 0.0, -8.0),
            vec3_cls(8.0, 0.0, 8.0),
            mat_stage,
        )
        scene_obj.add_triangle(
            vec3_cls(-8.0, 0.0, -8.0),
            vec3_cls(8.0, 0.0, 8.0),
            vec3_cls(-8.0, 0.0, 8.0),
            mat_stage,
        )
        scene_obj.add_light(
            point_light_cls(position=vec3_cls(2.8, 4.8, 3.2), intensity=vec3_cls(65.0, 62.0, 58.0))
        )
        scene_obj.build_bvh()

    # Tier A1: Full caelum FGPPBatchSession + beauty GT path
    if caelum_mod is not None and has_batch_session:
        try:
            engine_mod: Any = importlib.import_module("caelum.engine")
        except Exception:
            engine_mod = None
        PinholeCamera = caelum_mod.PinholeCamera
        Scene = caelum_mod.Scene
        DisneyBSDF = caelum_mod.DisneyBSDF
        PointLight = caelum_mod.PointLight
        Vec3 = _resolve_vec3(caelum_mod)
        Engine = getattr(caelum_mod, "Engine", None) or engine_mod.Engine
        RenderConfig = caelum_mod.RenderConfig
        FGPPBatchConfig = (
            getattr(caelum_mod, "FGPPBatchConfig", None) or engine_mod.FGPPBatchConfig
        )
        FGPPBatchSession = (
            getattr(caelum_mod, "FGPPBatchSession", None) or engine_mod.FGPPBatchSession
        )

        pcams = []
        for idx in range(num_frames):
            cam_p = _build_camera(idx)
            eye = cam_p.world_matrix[:3, 3]
            pcams.append(
                PinholeCamera.from_look_at(
                    eye=Vec3(float(eye[0]), float(eye[1]), float(eye[2])),
                    target=Vec3(0.0, 0.2, 0.0),
                    up=Vec3(0.0, 1.0, 0.0),
                    width=width,
                    height=height,
                    fov_degrees=fov_deg,
                )
            )

        base_scene = Scene()
        _populate_cornell_scene(
            base_scene,
            disney_cls=DisneyBSDF,
            point_light_cls=PointLight,
            vec3_cls=Vec3,
            frame_idx=0,
        )
        batch_cfg = FGPPBatchConfig(
            width=width,
            height=height,
            spp=16,
            max_depth=4,
            near_clip=0.1,
            far_clip=1000.0,
            use_6digit_filenames=True,
            emit_v1_0_metadata=True,
        )
        session = FGPPBatchSession(base_scene, batch_cfg)
        session.bake_sequence([pc.to_camera_params() for pc in pcams], str(out_dir))

        for idx, pcam in enumerate(pcams):
            b_scene = Scene(camera=pcam)
            _populate_cornell_scene(
                b_scene,
                disney_cls=DisneyBSDF,
                point_light_cls=PointLight,
                vec3_cls=Vec3,
                frame_idx=0,
            )
            beauty_film = Engine(
                RenderConfig(
                    width=width,
                    height=height,
                    spp=16,
                    max_depth=4,
                    seed=42 + idx,
                    device="cpu",
                )
            ).render(b_scene)
            beauty_rgb = np.asarray(beauty_film.get_hdr_image(), dtype=np.float32)
            _write_beauty_exr(out_dir / f"beauty_{idx:06d}.exr", beauty_rgb)

        meta_path = out_dir / "metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["generator"] = "caelum-core.FGPPBatchSession"
            meta["scene_id"] = meta.get("scene_id") or "caelum_cornell_spheres_17f"
            meta["render_track"] = "offline_pathtraced"
            meta["provenance"] = "caelum_path_tracer"
            meta["fps"] = 24.0
            meta["total_frames"] = num_frames
            meta["num_frames"] = num_frames
            meta["resolution"] = [width, height]
            meta["z_near_meters"] = 0.1
            meta["z_far_meters"] = 1000.0
            meta["anchor_interval_frames"] = 48
            meta.setdefault(
                "coordinate_system",
                {"handedness": "right", "up": "+Y", "forward": "-Z", "units": "meters"},
            )
            meta["channels"] = {
                "count": FGPP_NUM_CHANNELS,
                "bytes_per_pixel": FGPP_BYTES_PER_PIXEL,
            }
            for f_dict in meta.get("frames", []):
                f_idx = int(f_dict.get("frame_index", 0))
                f_dict["timestamp_sec"] = f_idx / 24.0
                f_dict["is_physical_anchor"] = f_idx % 48 == 0
                f_dict.setdefault("file", f"frame_{f_idx:06d}.exr")
                f_dict["beauty_gt_file"] = f"beauty_{f_idx:06d}.exr"
            _inject_frame_sha256s(out_dir, meta)
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {"provenance": "caelum_path_tracer", "num_frames": num_frames}

    frames: list[FGPPFrame] = []
    beauty_list: list[np.ndarray] = []

    if caelum_mod is not None:
        PinholeCamera = caelum_mod.PinholeCamera
        Scene = caelum_mod.Scene
        DisneyBSDF = caelum_mod.DisneyBSDF
        PointLight = caelum_mod.PointLight
        Vec3 = _resolve_vec3(caelum_mod)
        Engine = caelum_mod.Engine
        RenderConfig = caelum_mod.RenderConfig

    for idx in range(num_frames):
        # Animated hero sphere + secondary orb geometry (for analytic fallback / missing AOVs)
        cx1 = -0.25 + 0.015 * idx
        cy1 = 0.05 * math.sin(0.3 * idx)
        r1_sq = (nx_grid - cx1) ** 2 + (ny_grid - cy1) ** 2
        mask_hero = r1_sq < 0.14

        cx2 = 0.35 - 0.01 * idx
        cy2 = -0.10
        r2_sq = (nx_grid - cx2) ** 2 + (ny_grid - cy2) ** 2
        mask_orb = (~mask_hero) & (r2_sq < 0.08)

        # Analytic Depth (metres)
        depth = np.full((height, width), 18.0, dtype=np.float32)
        depth[mask_hero] = 4.2 - np.sqrt(np.maximum(0.14 - r1_sq[mask_hero], 0.0)) * 2.0
        depth[mask_orb] = 5.5 - np.sqrt(np.maximum(0.08 - r2_sq[mask_orb], 0.0)) * 1.5

        # Analytic Normals
        normals = np.zeros((height, width, 3), dtype=np.float32)
        normals[..., 1] = 1.0
        normals[mask_hero, 0] = (nx_grid[mask_hero] - cx1) / 0.375
        normals[mask_hero, 1] = (ny_grid[mask_hero] - cy1) / 0.375
        normals[mask_hero, 2] = np.sqrt(
            np.maximum(1.0 - normals[mask_hero, 0] ** 2 - normals[mask_hero, 1] ** 2, 0.01)
        )
        normals[mask_orb, 0] = (nx_grid[mask_orb] - cx2) / 0.283
        normals[mask_orb, 1] = (ny_grid[mask_orb] - cy2) / 0.283
        normals[mask_orb, 2] = np.sqrt(
            np.maximum(1.0 - normals[mask_orb, 0] ** 2 - normals[mask_orb, 1] ** 2, 0.01)
        )

        # Analytic Albedo & Radiance
        albedo = np.full((height, width, 3), 0.45, dtype=np.float32)
        albedo[mask_hero] = np.array([0.82, 0.24, 0.18], dtype=np.float32)
        albedo[mask_orb] = np.array([0.88, 0.86, 0.80], dtype=np.float32)

        light_dir = np.array([0.45, 0.75, 0.48], dtype=np.float32)
        light_dir /= np.linalg.norm(light_dir)
        ndotl = np.maximum(np.sum(normals * light_dir, axis=-1, keepdims=True), 0.05)
        diff_dir = albedo * ndotl * 1.35
        spec_dir = np.power(ndotl, 24.0) * np.where(mask_orb[..., None], 2.8, 0.45).astype(
            np.float32
        )
        direct_rad = diff_dir + spec_dir
        beauty = direct_rad + albedo * 0.22

        # Cryptomatte ID & Motion Vector & Roughness/Metallic (never read MaterialId as RoughnessMetallic)
        crypto_id = np.full((height, width), bg_hash, dtype=np.uint32)
        crypto_id[mask_hero] = hero_hash
        crypto_id[mask_orb] = prop_hash

        mv = np.zeros((height, width, 2), dtype=np.float32)
        mv[mask_hero, 0] = 0.015 * width * 0.5
        mv[mask_orb, 0] = -0.010 * width * 0.5

        rough = np.full((height, width), 0.6, dtype=np.float32)
        rough[mask_hero] = 0.35
        rough[mask_orb] = 0.08
        metal = np.zeros((height, width), dtype=np.float32)
        metal[mask_orb] = 0.92
        rough_metal = np.stack([rough, metal], axis=-1)

        cam = _build_camera(idx)

        # Tier A2: Native caelum Engine renders beauty + valid AOVs (explicitly excluding MaterialId)
        if caelum_mod is not None:
            eye = cam.world_matrix[:3, 3]
            pcam = PinholeCamera.from_look_at(
                eye=Vec3(float(eye[0]), float(eye[1]), float(eye[2])),
                target=Vec3(0.0, 0.2, 0.0),
                up=Vec3(0.0, 1.0, 0.0),
                width=width,
                height=height,
                fov_degrees=fov_deg,
            )
            scene = Scene(camera=pcam)
            _populate_cornell_scene(
                scene,
                disney_cls=DisneyBSDF,
                point_light_cls=PointLight,
                vec3_cls=Vec3,
                frame_idx=idx,
            )

            cfg = RenderConfig(
                width=width,
                height=height,
                spp=16,
                max_depth=4,
                seed=42 + idx,
                device="cpu",
                aovs=["albedo", "normal", "depth", "direct_radiance"],
            )
            film = Engine(cfg).render(scene)
            beauty = np.asarray(film.get_hdr_image(), dtype=np.float32)
            if film.has_aov("albedo"):
                albedo = np.asarray(film.get_aov("albedo"), dtype=np.float32)[..., :3]
            if film.has_aov("normal"):
                normals = np.asarray(film.get_aov("normal"), dtype=np.float32)[..., :3]
            if film.has_aov("depth"):
                d_arr = np.asarray(film.get_aov("depth"), dtype=np.float32)
                depth = d_arr[..., 0] if d_arr.ndim == 3 else d_arr
            if film.has_aov("direct_radiance"):
                direct_rad = np.asarray(film.get_aov("direct_radiance"), dtype=np.float32)[..., :3]

        beauty_list.append(beauty)
        frames.append(
            FGPPFrame(
                camera=cam,
                depth=depth,
                direct_radiance=direct_rad.astype(np.float16),
                world_normal=normals.astype(np.float16),
                motion_vector=mv.astype(np.float16),
                base_color=albedo.astype(np.float16),
                roughness_metallic=rough_metal.astype(np.float16),
                cryptomatte_id=crypto_id,
                frame_index=idx,
            )
        )

    seq = FGPPSequence(
        frames=frames,
        scene_id="caelum_cornell_spheres_17f",
        fps=24.0,
    )
    export_fgpp(seq, out_dir)

    for idx, beauty_rgb in enumerate(beauty_list):
        _write_beauty_exr(out_dir / f"beauty_{idx:06d}.exr", beauty_rgb)

    used_real_engine = caelum_mod is not None
    provenance = (
        "caelum_engine_beauty_hybrid_fgpp" if used_real_engine else "synthetic_track_a_reference"
    )
    meta_path = out_dir / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if used_real_engine:
            meta["generator"] = "caelum-core.Engine+synapse.hybrid_fgpp"
            meta["render_track"] = "caelum_engine_beauty_hybrid_fgpp"
            meta["provenance"] = "caelum_engine_beauty_hybrid_fgpp"
            meta["note"] = (
                "Beauty, Albedo, Normal, Depth, and DirectRadiance rendered by caelum-core; "
                "RoughnessMetallic/MotionVector/Cryptomatte.ID completed analytically."
            )
        else:
            meta["generator"] = "synapse.render_core.SoftwareRasterizer"
            meta["render_track"] = "synthetic_track_a_reference"
            meta["provenance"] = "synthetic_track_a_reference"
            meta["note"] = (
                "Self-contained FGPP reference data; not rendered by caelum-core. "
                "SPP/bounce metadata intentionally omitted to avoid false provenance."
            )
        for f_dict in meta.get("frames", []):
            f_idx = f_dict.get("frame_index", 0)
            f_dict["beauty_gt_file"] = f"beauty_{f_idx:06d}.exr"
        _inject_frame_sha256s(out_dir, meta)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {"provenance": provenance, "num_frames": num_frames}


def _summarize_sequence(seq_dir: Path) -> dict[str, Any]:
    """Validate an exported FGPP directory and return its manifest record."""
    seq = import_fgpp(seq_dir, lazy=False)
    f0 = seq.frames[0]  # type: ignore[union-attr]
    assert f0.cryptomatte_id is not None
    unique_ids = [int(x) for x in np.unique(f0.cryptomatte_id)]
    meta_path = seq_dir / "metadata.json"
    frame0_path = seq_dir / "frame_000000.exr"
    beauty_files = sorted(seq_dir.glob("beauty_*.exr"))

    return {
        "scene_id": seq.scene_id,  # type: ignore[union-attr]
        "relative_path": seq_dir.name,
        "num_frames": seq.num_frames,  # type: ignore[union-attr]
        "fps": seq.fps,  # type: ignore[union-attr]
        "resolution": [f0.width, f0.height],
        "unique_cryptomatte_ids_frame0": len(unique_ids),
        "has_beauty_gt": len(beauty_files) == seq.num_frames,  # type: ignore[union-attr]
        "metadata_sha256": _sha256_file(meta_path),
        "frame_000000_sha256": _sha256_file(frame0_path),
    }


REPO_ROOT = Path(__file__).resolve().parent.parent


def _safe_exists(path_str: str) -> bool:
    try:
        return Path(path_str).exists()
    except OSError:
        return False


DEFAULT_OUTPUT_ROOT = Path(
    os.environ.get(
        "SYNAPSE_DATASET_ROOT",
        os.environ.get(
            "DERVGEN_DATASETS",
            "/root/work/datasets/synapse"
            if _safe_exists("/root/work/datasets/synapse")
            else str(REPO_ROOT / "data" / "golden_datasets"),
        ),
    )
)
DEFAULT_FULGUR_REPO = Path(
    os.environ.get(
        "FULGUR_REPO",
        str(REPO_ROOT.parent / "fulgur")
        if _safe_exists(str(REPO_ROOT.parent / "fulgur"))
        else "/root/work/dervgen/fulgur",
    )
)
DEFAULT_CAELUM_REPO = Path(
    os.environ.get(
        "CAELUM_REPO",
        str(REPO_ROOT.parent / "caelum-core")
        if _safe_exists(str(REPO_ROOT.parent / "caelum-core"))
        else "/root/work/dervgen/caelum-core",
    )
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        dest="output_root",
        help="Root directory for exported Golden EXR sequences.",
    )
    parser.add_argument(
        "--fulgur-repo",
        type=Path,
        default=DEFAULT_FULGUR_REPO,
        help="Path to fulgur repository.",
    )
    parser.add_argument(
        "--caelum-repo",
        type=Path,
        default=DEFAULT_CAELUM_REPO,
        help="Path to caelum-core repository.",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=Path("data/manifests/golden_dataset_manifest.json"),
        help="Path to output JSON manifest file.",
    )
    parser.add_argument(
        "--bundle-out",
        type=Path,
        default=None,
        help="Path to portable Colab tar.gz archive (defaults to {output_root}/synapse_colab_bundle_v1.tar.gz).",
    )
    parser.add_argument(
        "--build-fulgur",
        action="store_true",
        default=os.environ.get("SYNAPSE_BUILD_FULGUR", "").strip().lower() in ("1", "true", "yes"),
        help="Build fulgur //course:102-pbr-direct via Bazel if binary is not already present.",
    )
    parser.add_argument(
        "--require-real-caelum",
        action="store_true",
        help="Fail closed (exit 30) if native caelum-core Engine is unavailable.",
    )
    parser.add_argument(
        "--require-full-caelum-fgpp",
        action="store_true",
        help="Fail closed (exit 50) if caelum FGPPBatchSession is unavailable.",
    )
    parser.add_argument(
        "--require-real-fulgur",
        action="store_true",
        help="Fail closed (exit 30) if live fulgur Track-B export (RenderGraph or 102-pbr-direct) is unavailable.",
    )
    args = parser.parse_args()

    out_root: Path = args.output_root
    bundle_out_path = (
        args.bundle_out
        if args.bundle_out is not None
        else (out_root / "synapse_colab_bundle_v1.tar.gz")
    )
    dir_102_17f = out_root / "track_b_fulgur" / "course_102_pbr_17f"
    dir_102_97f = out_root / "track_b_fulgur" / "course_102_pbr_97f"
    dir_caelum_17f = out_root / "track_a_caelum" / "cornell_spheres_17f"

    print(f"[1/4] Exporting Track-B fulgur course_102_pbr_17f -> {dir_102_17f} ...")
    _export_fulgur_course102(
        args.fulgur_repo,
        dir_102_17f,
        num_frames=17,
        build_fulgur=bool(args.build_fulgur),
        require_real_fulgur=bool(args.require_real_fulgur),
    )

    print(f"[2/4] Building Track-B long-horizon course_102_pbr_97f -> {dir_102_97f} ...")
    _build_long_horizon_97f_from_base(dir_102_17f, dir_102_97f)

    print(f"[3/4] Exporting Track-A caelum cornell_spheres_17f -> {dir_caelum_17f} ...")
    _export_caelum_track_a_17f(
        args.caelum_repo,
        dir_caelum_17f,
        num_frames=17,
        require_real_caelum=args.require_real_caelum,
        require_full_caelum_fgpp=args.require_full_caelum_fgpp,
    )

    manifest = {
        "schema_version": FGPP_SCHEMA_VERSION,
        "channels_per_frame": FGPP_NUM_CHANNELS,
        "bytes_per_pixel": FGPP_BYTES_PER_PIXEL,
        "datasets": {
            "track_b_course_102_pbr_17f": _summarize_sequence(dir_102_17f),
            "track_b_course_102_pbr_97f": _summarize_sequence(dir_102_97f),
            "track_a_cornell_spheres_17f": _summarize_sequence(dir_caelum_17f),
        },
    }

    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[4/4] Wrote dataset manifest -> {args.manifest_out}")

    bundle_out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_out_path, "w:gz") as tar:
        tar.add(dir_102_17f, arcname="track_b_fulgur/course_102_pbr_17f")
        tar.add(dir_102_97f, arcname="track_b_fulgur/course_102_pbr_97f")
        tar.add(dir_caelum_17f, arcname="track_a_caelum/cornell_spheres_17f")
        tar.add(args.manifest_out, arcname="golden_dataset_manifest.json")

    bundle_mb = bundle_out_path.stat().st_size / (1024 * 1024)
    print(f"Packaged Colab bundle -> {bundle_out_path} ({bundle_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
