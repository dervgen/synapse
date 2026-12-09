"""Multi-angle video & FGPP training/validation dataset generator consolidated in synapse.bench."""

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bench.dataset_visualizer import (
    colorize_depth,
    colorize_flow,
    colorize_mask,
    colorize_normal,
    make_contact_sheet,
)
from synapse.fgpp.frame import CameraParams, FGPPFrame, FGPPSequence
from synapse.models.asset import ModelAsset
from synapse.models.loader import load_model
from synapse.render_core.camera import CameraTrajectoryType, generate_cameras
from synapse.render_core.rasterizer import SoftwareRasterizer


def _validate_4k_plus_1_frames(num_frames: int) -> None:
    """Validate that *num_frames* satisfies the video-VAE stride contract ``T = 4k + 1``."""
    from synapse.errors import ContractValidationError

    if (
        isinstance(num_frames, bool)
        or not isinstance(num_frames, int)
        or num_frames < 1
        or (num_frames - 1) % 4 != 0
    ):
        raise ContractValidationError(
            f"DatasetConfig.num_frames must satisfy T = 4k + 1 (e.g. 1, 5, 9, 17, 33, 49, 97); "
            f"got num_frames={num_frames}.",
            agent_fix_hint=(
                "Set num_frames to a valid 4k+1 integer (such as 5, 17, 33, or 97) "
                "to align with the 4x temporal VAE stride."
            ),
            details={"num_frames": num_frames, "required_rule": "T = 4k + 1, T >= 1"},
        )


@dataclass
class DatasetConfig:
    """Configuration for multi-angle dataset generation."""

    model_name: str = "damaged_helmet"
    trajectory_type: str = "orbit"  # orbit, spiral, hemisphere, dolly, arc
    num_frames: int = 17
    width: int = 512
    height: int = 512
    fps: float = 24.0
    radius: float = 2.4
    fov_degrees: float = 50.0
    val_ratio: float = 0.2  # 20% holdout for novel view evaluation
    output_dir: str | Path = "./data/datasets/default"
    strict_exr: bool = True

    def __post_init__(self) -> None:
        _validate_4k_plus_1_frames(self.num_frames)


def _generate_spiral_cameras(
    num_frames: int,
    radius: float,
    width: int,
    height: int,
    fov_degrees: float,
    min_elev: float = -10.0,
    max_elev: float = 65.0,
    rotations: float = 2.0,
) -> list[CameraParams]:
    """Generate a rising spiral camera trajectory around target."""
    from synapse.render_core.camera import _make_camera

    cameras = []
    target = np.array([0.0, 0.0, 0.0])

    for i in range(num_frames):
        t = i / max(1, num_frames - 1)
        azimuth = t * 360.0 * rotations
        elev = min_elev + t * (max_elev - min_elev)

        az_rad = math.radians(azimuth)
        el_rad = math.radians(elev)

        x = radius * math.cos(el_rad) * math.sin(az_rad)
        y = radius * math.sin(el_rad)
        z = radius * math.cos(el_rad) * math.cos(az_rad)
        eye = np.array([x, y, z])

        cam = _make_camera(eye, target, width, height, fov_degrees)
        cameras.append(cam)

    return cameras


def _generate_hemisphere_cameras(
    num_frames: int,
    radius: float,
    width: int,
    height: int,
    fov_degrees: float,
    min_elev: float = 10.0,
    max_elev: float = 80.0,
    rings: int = 3,
) -> list[CameraParams]:
    """Generate a multi-ring upper-hemisphere camera trajectory around target."""
    from synapse.render_core.camera import _make_camera

    cameras: list[CameraParams] = []
    target = np.array([0.0, 0.0, 0.0])

    for i in range(num_frames):
        t = i / max(1, num_frames - 1)
        ring_idx = min(rings - 1, int(t * rings))
        ring_t = (t * rings) - ring_idx
        elev = min_elev + (ring_idx / max(1, rings - 1)) * (max_elev - min_elev)
        azimuth = ring_t * 360.0

        az_rad = math.radians(azimuth)
        el_rad = math.radians(elev)

        x = radius * math.cos(el_rad) * math.sin(az_rad)
        y = radius * math.sin(el_rad)
        z = radius * math.cos(el_rad) * math.cos(az_rad)
        eye = np.array([x, y, z])

        cam = _make_camera(eye, target, width, height, fov_degrees)
        cameras.append(cam)

    return cameras


class DatasetGenerator:
    """Generates ground-truth multi-angle video and FGPP training/validation datasets."""

    def __init__(self, config: DatasetConfig):
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.rasterizer = SoftwareRasterizer(config.width, config.height)

    def generate(self, model: ModelAsset | None = None) -> Path:
        """Run the full generation pipeline and export all artifacts."""
        cfg = self.config
        _validate_4k_plus_1_frames(cfg.num_frames)
        out_dir = self.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        frames_dir = out_dir / "frames"
        fgpp_dir = out_dir / "fgpp"
        vis_dir = out_dir / "visualizations"
        for d in (frames_dir, fgpp_dir, vis_dir):
            d.mkdir(parents=True, exist_ok=True)

        # 1. Load model
        if model is None:
            model = load_model(cfg.model_name, normalize=True, target_radius=1.0)

        # 2. Generate camera trajectory
        if cfg.trajectory_type == "spiral":
            cameras = _generate_spiral_cameras(
                num_frames=cfg.num_frames,
                radius=cfg.radius,
                width=cfg.width,
                height=cfg.height,
                fov_degrees=cfg.fov_degrees,
            )
        elif cfg.trajectory_type == "hemisphere":
            cameras = _generate_hemisphere_cameras(
                num_frames=cfg.num_frames,
                radius=cfg.radius,
                width=cfg.width,
                height=cfg.height,
                fov_degrees=cfg.fov_degrees,
            )
        else:
            traj_enum = CameraTrajectoryType(cfg.trajectory_type)
            cameras = generate_cameras(
                traj_enum,
                num_frames=cfg.num_frames,
                radius=cfg.radius,
                width=cfg.width,
                height=cfg.height,
                fov_deg=cfg.fov_degrees,
            )

        # 3. Partition train / val split
        num_frames = len(cameras)
        if cfg.val_ratio > 0.0:
            num_val = max(1, round(num_frames * cfg.val_ratio))
            val_step = max(1, num_frames // num_val)
            val_indices = set(range(0, num_frames, val_step)[:num_val])
        else:
            num_val = 0
            val_indices = set()
        train_indices = [i for i in range(num_frames) if i not in val_indices]
        val_indices_list = sorted(list(val_indices))

        # 4. Rendering loop
        fgpp_frames: list[FGPPFrame] = []
        frame_records: list[dict[str, Any]] = []

        from synapse.errors import BackendUnavailableError

        try:
            import cv2  # lazy: heavy native dependency, not needed at import time
            from PIL import Image  # lazy: optional image extra
        except (ImportError, Exception) as err:
            raise BackendUnavailableError(
                f"cv2 or PIL not available for dataset rendering: {err}",
                agent_fix_hint="Install image dependencies via pip install synapse[image] or install opencv-python and pillow.",
            ) from err

        fourcc = cv2.VideoWriter.fourcc(*"mp4v")
        video_path = out_dir / "video_all.mp4"
        train_video_path = out_dir / "video_train.mp4"
        val_video_path = out_dir / "video_val.mp4"

        video_writer = cv2.VideoWriter(str(video_path), fourcc, cfg.fps, (cfg.width, cfg.height))
        train_writer = cv2.VideoWriter(
            str(train_video_path), fourcc, cfg.fps, (cfg.width, cfg.height)
        )
        val_writer = (
            cv2.VideoWriter(str(val_video_path), fourcc, cfg.fps, (cfg.width, cfg.height))
            if num_val > 0
            else None
        )

        def _release_writers() -> None:
            """Safely release all VideoWriter handles."""
            for wr in (video_writer, train_writer, val_writer):
                if wr is not None:
                    with contextlib.suppress(Exception):
                        wr.release()

        writers_ok = (
            video_writer.isOpened()
            and train_writer.isOpened()
            and (val_writer is None or val_writer.isOpened())
        )
        if not writers_ok:
            _release_writers()
            raise BackendUnavailableError(
                "cv2.VideoWriter failed to open video codecs for writing",
                agent_fix_hint="Check ffmpeg and OpenCV video codec availability for mp4v.",
            )

        try:
            for i in range(num_frames):
                cam = cameras[i]
                prev_cam = cameras[i - 1] if i > 0 else cameras[0]

                render_res = self.rasterizer.render(
                    model.vertices,
                    model.faces,
                    model.normals,
                    cam,
                    base_color=model.base_color_factor,
                    roughness=model.roughness_factor,
                    metallic=model.metallic_factor,
                    prev_camera=prev_cam,
                )
                _mask = (
                    (render_res.cryptomatte_id > 0).astype(np.uint8)
                    if render_res.cryptomatte_id is not None
                    else np.zeros(render_res.depth.shape, dtype=np.uint8)
                )
                _radiance = (
                    render_res.direct_radiance.astype(np.float32)
                    if render_res.direct_radiance is not None
                    else np.zeros((*render_res.depth.shape, 3), dtype=np.float32)
                )

                from synapse.style.aces_color import linear_to_srgb

                _srgb = linear_to_srgb(_radiance)
                _rgb = np.clip(np.round(_srgb * 255.0), 0, 255).astype(np.uint8)

                assert render_res.world_normal is not None
                assert render_res.motion_vector is not None

                is_val = i in val_indices
                split_tag = "val" if is_val else "train"

                depth_rgb = colorize_depth(render_res.depth, _mask)
                normal_rgb = colorize_normal(render_res.world_normal, _mask)
                flow_rgb = colorize_flow(render_res.motion_vector, _mask, max_flow=20.0)
                mask_rgb = colorize_mask(_mask)

                rgb_filename = f"frame_{i:04d}.png"
                Image.fromarray(_rgb).save(frames_dir / rgb_filename)

                Image.fromarray(depth_rgb).save(vis_dir / f"depth_{i:04d}.png")
                Image.fromarray(normal_rgb).save(vis_dir / f"normal_{i:04d}.png")
                Image.fromarray(flow_rgb).save(vis_dir / f"flow_{i:04d}.png")

                bgr_frame = cv2.cvtColor(_rgb, cv2.COLOR_RGB2BGR)
                video_writer.write(bgr_frame)
                if is_val and val_writer is not None:
                    val_writer.write(bgr_frame)
                elif not is_val:
                    train_writer.write(bgr_frame)

                fgpp_filename = f"frame_{i:04d}.npz"
                np.savez_compressed(
                    fgpp_dir / fgpp_filename,
                    depth=render_res.depth.astype(np.float32),
                    world_normal=render_res.world_normal.astype(np.float16),
                    motion_vector=render_res.motion_vector.astype(np.float16),
                    mask=_mask.astype(np.uint8),
                )

                fgpp_frame = FGPPFrame(
                    camera=cam,
                    depth=render_res.depth,
                    direct_radiance=render_res.direct_radiance,
                    world_normal=render_res.world_normal.astype(np.float16),
                    motion_vector=render_res.motion_vector.astype(np.float16),
                    base_color=render_res.base_color,
                    roughness_metallic=render_res.roughness_metallic,
                    cryptomatte_id=render_res.cryptomatte_id,
                    frame_index=i,
                )
                fgpp_frames.append(fgpp_frame)

                pos = cam.position()
                frame_records.append(
                    {
                        "frame_index": i,
                        "split": split_tag,
                        "rgb_path": f"frames/{rgb_filename}",
                        "fgpp_path": f"fgpp/{fgpp_filename}",
                        "camera_position": pos.tolist(),
                        "camera": cam.to_dict(),
                    }
                )

                if i == num_frames // 4:
                    contact = make_contact_sheet(
                        _rgb,
                        depth_rgb,
                        normal_rgb,
                        flow_rgb,
                        mask_rgb,
                        label=f"{cfg.model_name} [Frame {i:04d} - {split_tag.upper()}]",
                    )
                    Image.fromarray(contact).save(out_dir / "contact_sheet.png")
        finally:
            _release_writers()

        # 5. FGPP sequence metadata and OpenEXR export
        fgpp_seq = FGPPSequence(
            frames=fgpp_frames,
            fps=cfg.fps,
            scene_id=f"{cfg.model_name}_{cfg.trajectory_type}",
        )
        exr_exported = False
        try:
            from synapse.fgpp.io import export_fgpp

            export_fgpp(fgpp_seq, fgpp_dir, strict=False)
            exr_exported = True
        except (ImportError, OSError, BackendUnavailableError) as err:
            if cfg.strict_exr:
                if isinstance(err, BackendUnavailableError):
                    raise
                raise BackendUnavailableError(
                    f"OpenEXR backend unavailable for FGPP export: {err}",
                    agent_fix_hint=(
                        "Install OpenEXR via `pip install 'synapse[image]'` or pass "
                        "strict_exr=False / --allow-npz-only for NPZ-only export."
                    ),
                ) from err
            fgpp_seq.save_metadata(fgpp_dir)

        # 6. Overall Dataset Manifest
        manifest = {
            "version": "1.0",
            "dataset_id": f"synapse_{cfg.model_name}_{cfg.trajectory_type}_{cfg.num_frames}f",
            "exr_exported": exr_exported,
            "model": model.get_summary(),
            "trajectory": {
                "type": cfg.trajectory_type,
                "radius": cfg.radius,
                "fov_degrees": cfg.fov_degrees,
                "width": cfg.width,
                "height": cfg.height,
                "fps": cfg.fps,
                "num_frames": num_frames,
            },
            "splits": {
                "train_count": len(train_indices),
                "val_count": len(val_indices_list),
                "train_frames": train_indices,
                "val_frames": val_indices_list,
            },
            "artifacts": {
                "video_all": "video_all.mp4",
                "video_train": "video_train.mp4",
                "video_val": "video_val.mp4",
                "contact_sheet": "contact_sheet.png",
                "frames_dir": "frames",
                "fgpp_dir": "fgpp",
                "visualizations_dir": "visualizations",
            },
            "frames": frame_records,
        }

        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        return out_dir
