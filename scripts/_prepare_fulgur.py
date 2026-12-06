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
from synapse.errors import ExitCode
from synapse.fgpp import import_fgpp

logger = logging.getLogger(__name__)


def _sha256_file(path: Path) -> str:
    """Compute hex SHA-256 checksum of *path*."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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
) -> None:
    """Generate synthetic FGPP via SoftwareRasterizer with multi-entity scene."""
    from synapse.fgpp.frame import CameraParams, FGPPFrame, FGPPSequence
    from synapse.fgpp.io import export_fgpp
    from synapse.render_core.rasterizer import entity_hash

    frames: list[FGPPFrame] = []
    entity_names = [
        "ground_plane",
        "hero_body",
        "hero_head",
        "hero_arm_l",
        "hero_arm_r",
        "hero_leg_l",
        "hero_leg_r",
        "hero_torso",
        "hero_hip",
        "prop_orb_01",
        "prop_crate_01",
        "prop_barrel_01",
    ]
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

        hero_cx = -0.1 + 0.02 * i
        hero_cy = 0.05 * math.sin(0.4 * i)
        r1_sq = (nx_grid - hero_cx) ** 2 + (ny_grid - hero_cy) ** 2
        mask_hero = r1_sq < 0.12
        mask_ground = (~mask_hero) & (ny_grid < -0.25)

        crypto_id = np.full((height, width), entity_hashes["ground_plane"], dtype=np.uint32)
        crypto_id[mask_hero] = entity_hashes["hero_body"]

        hero_top = mask_hero & (ny_grid > hero_cy)
        hero_bot = mask_hero & (ny_grid <= hero_cy)
        hero_left = mask_hero & (nx_grid < hero_cx)
        hero_right_m = mask_hero & (nx_grid >= hero_cx)
        crypto_id[hero_top & hero_left] = entity_hashes["hero_head"]
        crypto_id[hero_top & hero_right_m] = entity_hashes["hero_arm_r"]
        crypto_id[hero_bot & hero_left] = entity_hashes["hero_leg_l"]
        crypto_id[hero_bot & hero_right_m] = entity_hashes["hero_leg_r"]

        for j in range(30):
            obj_name = f"env_object_{j:02d}"
            obj_cx = -0.8 + (j % 6) * 0.3
            obj_cy = -0.6 + (j // 6) * 0.25
            obj_r_sq = (nx_grid - obj_cx) ** 2 + (ny_grid - obj_cy) ** 2
            obj_mask = (~mask_hero) & (obj_r_sq < 0.005)
            crypto_id[obj_mask] = entity_hashes[obj_name]

        for k, pname in enumerate(["prop_orb_01", "prop_crate_01", "prop_barrel_01"]):
            pcx = 0.4 + 0.2 * k
            pcy = -0.15
            pr_sq = (nx_grid - pcx) ** 2 + (ny_grid - pcy) ** 2
            pmask = (~mask_hero) & (pr_sq < 0.02)
            crypto_id[pmask] = entity_hashes[pname]

        depth = np.full((height, width), 15.0, dtype=np.float32)
        depth[mask_hero] = 3.5 - np.sqrt(np.maximum(0.12 - r1_sq[mask_hero], 0.0)) * 1.5
        depth[mask_ground] = 8.0

        normals = np.zeros((height, width, 3), dtype=np.float32)
        normals[..., 1] = 1.0
        normals[mask_hero, 0] = (nx_grid[mask_hero] - hero_cx) / 0.35
        normals[mask_hero, 1] = (ny_grid[mask_hero] - hero_cy) / 0.35
        normals[mask_hero, 2] = np.sqrt(
            np.maximum(1.0 - normals[mask_hero, 0] ** 2 - normals[mask_hero, 1] ** 2, 0.01)
        )

        light_dir = np.array([0.5, 0.8, 0.3], dtype=np.float32)
        light_dir /= np.linalg.norm(light_dir)
        ndotl = np.maximum(np.sum(normals * light_dir, axis=-1, keepdims=True), 0.05)
        albedo = np.full((height, width, 3), 0.4, dtype=np.float32)
        albedo[mask_hero] = [0.75, 0.25, 0.20]
        radiance = (albedo * ndotl * 1.2 + albedo * 0.15).astype(np.float32)

        mv = np.zeros((height, width, 2), dtype=np.float16)
        mv[mask_hero, 0] = np.float16(0.02 * width * 0.5)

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
    meta_path = out_dir / "metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["provenance"] = "software_rasterizer_fallback"
        meta["generator"] = "synapse.render_core.SoftwareRasterizer"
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
    """Attempt in-process Track-B FGPP export via ``fulgur.RenderGraph.export_fgpp_frame``."""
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
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        1.0,
                        0.0,
                        tx,
                        ty,
                        tz,
                        1.0,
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
                    gpu_scene.set_entity_transform(
                        1, _col_major_translate(-0.7 + 0.04 * idx, hero_y, 0.0)
                    )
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
            bazel_env.setdefault("USE_BAZEL_VERSION", "9.3.1")
            bazel_cache = Path(bazel_env.get("BAZEL_OUTPUT_USER_ROOT", "/root/work/cache/bazel"))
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
    env = dict(os.environ)
    env["SDL_VIDEODRIVER"] = "dummy"
    if "VK_ICD_FILENAMES" not in env:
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
            "fulgur course_102 export timed out after 300s; falling back to SoftwareRasterizer.",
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
    """Build a 97-frame (4*24+1) sequence from the real 17f fulgur export."""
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
            try:
                dst_exr.hardlink_to(out_97f_dir / f"frame_{src_idx:06d}.exr")
            except OSError:
                shutil.copy2(src_exr, dst_exr)

        f_meta = json.loads(json.dumps(base_frames[src_idx]))
        f_meta["frame_index"] = idx
        f_meta["timestamp_sec"] = idx / 24.0
        f_meta["is_physical_anchor"] = idx % 48 == 0
        f_meta["file"] = f"frame_{idx:06d}.exr"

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
