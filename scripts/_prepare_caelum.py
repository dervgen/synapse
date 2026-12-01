"""Track-A caelum-core & analytical FGPP export helpers for prepare_datasets."""

from __future__ import annotations

import importlib
import json
import math
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from synapse.errors import ExitCode
from synapse.fgpp.schema import FGPP_BYTES_PER_PIXEL, FGPP_NUM_CHANNELS

from scripts._prepare_fulgur import _inject_frame_sha256s


def _probe_caelum_backend(
    caelum_repo: Path,
    *,
    restore_sys_path: bool = False,
) -> tuple[Any | None, bool, str]:
    """Probe the in-process ``caelum`` native path-tracer and ``FGPPBatchSession``."""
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
        except (ImportError, OSError, AttributeError):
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
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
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
    probe_fn: Callable[[Path], tuple[Any | None, bool, str]] | None = None,
) -> dict[str, Any]:
    """Export 17-frame Track-A FGPP + Beauty GT via real caelum-core or fail-closed fallback."""
    from synapse.fgpp import CameraParams, FGPPFrame, FGPPSequence, export_fgpp
    from synapse.render_core.rasterizer import entity_hash

    probe = probe_fn or _probe_caelum_backend
    caelum_mod, has_batch_session, probe_reason = probe(caelum_repo)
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

    if caelum_mod is not None and has_batch_session:
        try:
            engine_mod: Any = importlib.import_module("caelum.engine")
        except (ImportError, OSError, AttributeError):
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
        cx1 = -0.25 + 0.015 * idx
        cy1 = 0.05 * math.sin(0.3 * idx)
        r1_sq = (nx_grid - cx1) ** 2 + (ny_grid - cy1) ** 2
        mask_hero = r1_sq < 0.14

        cx2 = 0.35 - 0.01 * idx
        cy2 = -0.10
        r2_sq = (nx_grid - cx2) ** 2 + (ny_grid - cy2) ** 2
        mask_orb = (~mask_hero) & (r2_sq < 0.08)

        depth = np.full((height, width), 18.0, dtype=np.float32)
        depth[mask_hero] = 4.2 - np.sqrt(np.maximum(0.14 - r1_sq[mask_hero], 0.0)) * 2.0
        depth[mask_orb] = 5.5 - np.sqrt(np.maximum(0.08 - r2_sq[mask_orb], 0.0)) * 1.5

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
