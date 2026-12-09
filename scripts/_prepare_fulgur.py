"""Track-B Fulgur & SoftwareRasterizer FGPP export helpers for prepare_datasets."""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from synapse.errors import ContractValidationError, ExitCode
from synapse.fgpp import import_fgpp

from scripts._prepare_fulgur_helpers import (
    _build_box_mesh_arrays,
    _compute_lookat_view_and_vulkan_proj,
    _ensure_track_b_beauty_gt,
    _export_software_rasterizer_fallback,
    _inject_frame_sha256s,
    _run_subprocess_with_pgkill,
    _sha256_file,
    _track_b_camera_pose,
    _write_beauty_exr,
)

__all__ = [
    "_build_box_mesh_arrays",
    "_build_long_horizon_97f_from_base",
    "_compute_lookat_view_and_vulkan_proj",
    "_ensure_track_b_beauty_gt",
    "_export_fulgur_course102",
    "_export_software_rasterizer_fallback",
    "_inject_frame_sha256s",
    "_run_subprocess_with_pgkill",
    "_sha256_file",
    "_track_b_camera_pose",
    "_try_export_fulgur_in_process",
    "_write_beauty_exr",
]

logger = logging.getLogger(__name__)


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
