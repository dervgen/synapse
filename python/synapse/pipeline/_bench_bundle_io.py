"""Bundle I/O, mesh/field extraction, and FGPP sequence loaders for BenchPipelineRunner."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def _elapsed_ms(start: float) -> float:
    """Return elapsed milliseconds since *start*."""
    return (time.perf_counter() - start) * 1000.0


def _get_result_field(video_result: Any, *names: str) -> Any:
    """Fetch the first non-None attribute or metadata entry from *video_result*."""
    for name in names:
        val = getattr(video_result, name, None)
        if val is not None:
            return val
    meta = getattr(video_result, "metadata", None)
    if isinstance(meta, dict):
        for name in names:
            if name in meta and meta[name] is not None:
                return meta[name]
    return None


def _extract_mesh_parts(
    mesh_obj: Any,
) -> tuple[np.ndarray | None, Any | None, np.ndarray | None, Any | None]:
    """Extract ``(vertices, faces, uvs, uv_faces)`` from a mesh object, dict, or tuple."""
    if mesh_obj is None:
        return None, None, None, None
    if isinstance(mesh_obj, dict):
        verts = mesh_obj.get("vertices")
        faces = mesh_obj.get("faces")
        uvs = mesh_obj.get("uvs")
        if uvs is None:
            uvs = mesh_obj.get("uv")
        if uvs is None:
            uvs = mesh_obj.get("texcoords")
        uv_faces = mesh_obj.get("uv_faces")
        return (
            np.asarray(verts, dtype=np.float64) if verts is not None else None,
            faces,
            np.asarray(uvs, dtype=np.float64) if uvs is not None else None,
            uv_faces,
        )
    if isinstance(mesh_obj, (tuple, list)) and len(mesh_obj) >= 2:
        verts = np.asarray(mesh_obj[0], dtype=np.float64)
        faces = mesh_obj[1]
        uvs = (
            np.asarray(mesh_obj[2], dtype=np.float64)
            if len(mesh_obj) >= 3 and mesh_obj[2] is not None
            else None
        )
        return verts, faces, uvs, None
    verts_attr = getattr(mesh_obj, "vertices", None)
    faces_attr = getattr(mesh_obj, "faces", None)
    uvs_attr = getattr(mesh_obj, "uvs", None)
    if uvs_attr is None:
        uvs_attr = getattr(mesh_obj, "uv", None)
    if uvs_attr is None:
        uvs_attr = getattr(mesh_obj, "texcoords", None)
    uv_faces_attr = getattr(mesh_obj, "uv_faces", None)
    return (
        np.asarray(verts_attr, dtype=np.float64) if verts_attr is not None else None,
        faces_attr,
        np.asarray(uvs_attr, dtype=np.float64) if uvs_attr is not None else None,
        uv_faces_attr,
    )


def _split_video_into_clips(video: np.ndarray) -> list[np.ndarray]:
    """Split a ``[T, H, W, 3]`` sequence (``T >= 2``) into >= 2 sub-clips for FVD.

    When ``T >= 17`` (or ``T >= 32``), ensures every returned clip has at least
    16 frames so neural R3D-18 FVD has valid temporal support. For shorter
    sequences (``T < 17``), produces diagnostic sub-clips that callers MUST
    flag with ``fvd_is_proxy=1.0`` (insufficient temporal support).
    """
    t_len = int(video.shape[0])
    if t_len < 2:
        return []
    if t_len < 4:
        return [video[: t_len - 1], video[1:]]
    if 17 <= t_len < 32:
        return [video[:16], video[t_len - 16 :]]
    clip_len = max(16, t_len // 2) if t_len >= 32 else max(2, t_len // 2)
    stride = max(1, clip_len // 2)
    clips: list[np.ndarray] = []
    start = 0
    while start + clip_len <= t_len:
        clips.append(video[start : start + clip_len])
        start += stride
    if len(clips) < 2:
        mid = t_len // 2
        clips = [video[:mid], video[mid:]]
    return clips


def _load_optional_npz_mesh(path: Path) -> dict[str, Any] | None:
    """Load a mesh ``.npz`` bundle artifact if present."""
    if not path.is_file():
        return None
    with np.load(str(path), allow_pickle=False) as data:
        out: dict[str, Any] = {}
        for key in data.files:
            out[key] = np.asarray(data[key])
    return out


def _load_array_dir(dir_path: Path) -> np.ndarray | None:
    """Load frames from a directory of NPY or PNG files.

    Returns ``[T, H, W, 3]`` array or ``None``.
    """
    if not dir_path.is_dir():
        return None

    npy_files = sorted(dir_path.glob("*.npy"))
    if npy_files:
        arrays = [np.load(str(f)) for f in npy_files]
        if arrays:
            return np.stack(arrays, axis=0)

    png_files = sorted(dir_path.glob("*.png"))
    if png_files:
        frames = []
        for p in png_files:
            try:
                from PIL import Image  # lazy import

                img = Image.open(str(p)).convert("RGB")
                frames.append(np.asarray(img, dtype=np.uint8))
            except ImportError:
                return None
        if frames:
            return np.stack(frames, axis=0)

    return None


def _try_load_npy(path: Path) -> np.ndarray | None:
    """Load a NumPy file if it exists, else ``None``."""
    if path.is_file():
        return np.asarray(np.load(str(path)))
    return None


_EXR_CHANNEL_ATTR_MAP: dict[str, str] = {
    "depth": "depth",
    "cameralineardepth.z": "depth",
    "world_normal": "world_normal",
    "normals": "world_normal",
    "normal": "world_normal",
    "worldnormal": "world_normal",
    "motion_vector": "motion_vector",
    "motion_vectors": "motion_vector",
    "motionvector": "motion_vector",
    "cryptomatte_id": "cryptomatte_id",
    "cryptomatte.id": "cryptomatte_id",
    "mask": "cryptomatte_id",
    "base_color": "base_color",
    "basecolor": "base_color",
    "direct_radiance": "direct_radiance",
    "directradiance": "direct_radiance",
    "roughness_metallic": "roughness_metallic",
    "roughnessmetallic": "roughness_metallic",
}


def _try_load_exr_sequence(fgpp_dir: Path, channel_prefix: str) -> np.ndarray | None:
    """Try loading a channel sequence from an FGPP directory.

    Checks for a real OpenEXR FGPP sequence (``*.exr`` + ``metadata.json``)
    first via :func:`synapse.fgpp.import_fgpp`, and falls back to ``.npy``
    slices ONLY when no ``.exr`` sequence exists in *fgpp_dir*.
    """
    if not fgpp_dir.is_dir():
        return None

    has_exr_seq = any(fgpp_dir.glob("*.exr")) and (fgpp_dir / "metadata.json").is_file()
    if has_exr_seq:
        channel_key = channel_prefix.strip().lower()
        attr_name = _EXR_CHANNEL_ATTR_MAP.get(channel_key)
        if attr_name is None:
            logger.debug("Unknown FGPP EXR channel alias '%s'", channel_prefix)
            return None

        try:
            from synapse.fgpp import FGPPSequence, import_fgpp

            loaded = import_fgpp(fgpp_dir, lazy=False)
            seq_frames = loaded.frames if isinstance(loaded, FGPPSequence) else list(loaded)
        except Exception as exc:
            logger.warning("Failed to load EXR FGPP sequence from '%s': %s", fgpp_dir, exc)
            return None

        exr_frames: list[np.ndarray] = []
        for frame in seq_frames:
            val = getattr(frame, attr_name, None)
            if val is None:
                continue
            arr = np.asarray(val)
            if channel_key == "mask":
                exr_frames.append(arr > 0)
            else:
                exr_frames.append(arr)

        if exr_frames:
            return np.stack(exr_frames, axis=0)
        return None

    npy_files = sorted(fgpp_dir.glob(f"{channel_prefix}_*.npy"))
    if not npy_files:
        sub_dir = fgpp_dir / channel_prefix
        if sub_dir.is_dir():
            npy_files = sorted(sub_dir.glob("*.npy"))

    if not npy_files:
        return None

    frames: list[np.ndarray] = []
    for npy_path in npy_files:
        try:
            data = np.load(str(npy_path))
            frames.append(np.asarray(data))
        except (OSError, ValueError) as exc:
            logger.warning("Skipping unreadable FGPP frame '%s': %s", npy_path, exc)
            continue

    if frames:
        return np.stack(frames, axis=0)
    return None


@dataclass
class BundleChannels:
    """Loaded tensor channels and artifact paths from an InspectionBundle directory."""

    frames_dir: Path
    fgpp_dir: Path
    gen_frames: np.ndarray | None
    gt_depth_seq: np.ndarray | None
    gt_normals_seq: np.ndarray | None
    gt_mask_seq: np.ndarray | None
    gt_mv_seq: np.ndarray | None
    gt_rad_seq: np.ndarray | None
    gt_albedo_seq: np.ndarray | None
    gt_rgb_seq: np.ndarray | None
    pred_depth: np.ndarray | None
    pred_normals: np.ndarray | None
    pred_flow: np.ndarray | None
    pred_albedo: np.ndarray | None


def _load_single_with_batch(path: Path, single_ndim: int) -> np.ndarray | None:
    arr = _try_load_npy(path)
    if arr is not None and arr.ndim == single_ndim:
        return arr[np.newaxis]
    return arr


def _load_bundle_channels(bundle_dir: Path) -> BundleChannels:
    """Load generated frames, GT FGPP channels, and predicted auxiliary maps from *bundle_dir*."""
    frames_dir = bundle_dir / "frames"
    if not frames_dir.is_dir():
        alt_frames = bundle_dir / "generated" / "video_frames"
        if alt_frames.is_dir():
            frames_dir = alt_frames
    fgpp_dir = bundle_dir / "fgpp"

    gen_frames = _load_array_dir(frames_dir)

    gt_depth_seq = _try_load_exr_sequence(fgpp_dir, "depth")
    gt_normals_seq = _try_load_exr_sequence(fgpp_dir, "normals")
    gt_mask_seq = _try_load_exr_sequence(fgpp_dir, "mask")
    gt_mv_seq = _try_load_exr_sequence(fgpp_dir, "motion_vector")
    gt_rad_seq = _try_load_exr_sequence(fgpp_dir, "direct_radiance")
    gt_albedo_seq = _try_load_exr_sequence(fgpp_dir, "base_color")

    if gt_depth_seq is None:
        gt_depth_seq = _load_single_with_batch(fgpp_dir / "depth.npy", 2)
    if gt_normals_seq is None:
        gt_normals_seq = _load_single_with_batch(fgpp_dir / "normals.npy", 3)
    if gt_mask_seq is None:
        gt_mask_seq = _load_single_with_batch(fgpp_dir / "mask.npy", 2)
    if gt_mv_seq is None:
        gt_mv_seq = _load_single_with_batch(fgpp_dir / "motion_vector.npy", 3)
        if gt_mv_seq is None:
            gt_mv_seq = _load_single_with_batch(fgpp_dir / "motion_vectors.npy", 3)
    if gt_rad_seq is None:
        gt_rad_seq = _load_single_with_batch(fgpp_dir / "direct_radiance.npy", 3)
    if gt_albedo_seq is None:
        gt_albedo_seq = _load_single_with_batch(fgpp_dir / "base_color.npy", 3)
        if gt_albedo_seq is None:
            gt_albedo_seq = _load_single_with_batch(fgpp_dir / "albedo.npy", 3)

    gt_rgb_seq: np.ndarray | None = None
    if gt_rad_seq is not None and gt_rad_seq.ndim == 4:
        from synapse.style.aces_color import linear_to_srgb

        gt_rgb_seq = np.clip(linear_to_srgb(gt_rad_seq.astype(np.float32)), 0.0, 1.0)
    else:
        for cand_dir in (
            bundle_dir / "gt_frames",
            bundle_dir / "reference_frames",
            fgpp_dir / "rgb",
        ):
            loaded_gt = _load_array_dir(cand_dir)
            if loaded_gt is not None and loaded_gt.ndim == 4:
                gt_rgb_seq = (
                    loaded_gt.astype(np.float32) / 255.0
                    if loaded_gt.dtype == np.uint8
                    else np.clip(loaded_gt.astype(np.float32), 0.0, 1.0)
                )
                break

    pred_depth = _try_load_npy(frames_dir / "depth.npy")
    if pred_depth is None:
        pred_depth = _try_load_npy(bundle_dir / "depth.npy")

    pred_normals = _try_load_npy(frames_dir / "normals.npy")
    if pred_normals is None:
        pred_normals = _try_load_npy(bundle_dir / "normals.npy")

    pred_flow = _try_load_npy(bundle_dir / "motion_vectors.npy")
    if pred_flow is None:
        pred_flow = _try_load_npy(bundle_dir / "flow.npy")

    pred_albedo = _try_load_npy(bundle_dir / "albedo.npy")

    return BundleChannels(
        frames_dir=frames_dir,
        fgpp_dir=fgpp_dir,
        gen_frames=gen_frames,
        gt_depth_seq=gt_depth_seq,
        gt_normals_seq=gt_normals_seq,
        gt_mask_seq=gt_mask_seq,
        gt_mv_seq=gt_mv_seq,
        gt_rad_seq=gt_rad_seq,
        gt_albedo_seq=gt_albedo_seq,
        gt_rgb_seq=gt_rgb_seq,
        pred_depth=pred_depth,
        pred_normals=pred_normals,
        pred_flow=pred_flow,
        pred_albedo=pred_albedo,
    )


def _build_bundle_fgpp_sequence(channels: BundleChannels, max_frames: int) -> Any | None:
    """Build an ``FGPPSequence`` for style/light-direction extraction from bundle channels."""
    fgpp_dir = channels.fgpp_dir
    if fgpp_dir.is_dir() and any(fgpp_dir.glob("*.exr")) and (fgpp_dir / "metadata.json").is_file():
        try:
            from synapse.fgpp import FGPPSequence, import_fgpp

            loaded = import_fgpp(fgpp_dir, lazy=False)
            seq_frames = loaded.frames if isinstance(loaded, FGPPSequence) else list(loaded)
            if seq_frames:
                return FGPPSequence(frames=seq_frames[:max_frames], fps=24)
        except Exception as exc:
            logger.debug("Could not load EXR FGPPSequence for style metrics: %s", exc)

    if channels.gt_normals_seq is None or channels.gt_albedo_seq is None:
        return None
    if channels.gt_normals_seq.ndim != 4 or channels.gt_albedo_seq.ndim != 4:
        return None

    from synapse.fgpp.frame import CameraParams, FGPPFrame, FGPPSequence

    n_seq = min(
        max_frames,
        int(channels.gt_normals_seq.shape[0]),
        int(channels.gt_albedo_seq.shape[0]),
    )
    if n_seq <= 0:
        return None

    h = int(channels.gt_normals_seq.shape[1])
    w = int(channels.gt_normals_seq.shape[2])
    vm = np.eye(4, dtype=np.float64)
    cam = CameraParams(
        fx=float(max(w, h)),
        fy=float(max(w, h)),
        cx=w / 2.0,
        cy=h / 2.0,
        width=w,
        height=h,
        view_matrix=vm,
        world_matrix=vm.copy(),
        z_near=0.1,
        z_far=100.0,
    )
    frames: list[FGPPFrame] = []
    for fi in range(n_seq):
        cid: np.ndarray | None = None
        if channels.gt_mask_seq is not None:
            raw_m = (
                channels.gt_mask_seq[min(fi, channels.gt_mask_seq.shape[0] - 1)]
                if channels.gt_mask_seq.ndim == 3
                else channels.gt_mask_seq
            )
            cid = np.asarray(raw_m > 0, dtype=np.uint32)
        rad = (
            np.asarray(channels.gt_rad_seq[fi], dtype=np.float32)
            if channels.gt_rad_seq is not None
            and channels.gt_rad_seq.ndim == 4
            and fi < channels.gt_rad_seq.shape[0]
            else None
        )
        depth_arr = (
            np.asarray(channels.gt_depth_seq[fi], dtype=np.float32)
            if channels.gt_depth_seq is not None
            and channels.gt_depth_seq.ndim == 3
            and fi < channels.gt_depth_seq.shape[0]
            else np.ones((h, w), dtype=np.float32)
        )
        frames.append(
            FGPPFrame(
                camera=cam,
                depth=depth_arr,
                world_normal=np.asarray(channels.gt_normals_seq[fi], dtype=np.float32),
                base_color=np.asarray(channels.gt_albedo_seq[fi], dtype=np.float32),
                cryptomatte_id=cid,
                direct_radiance=rad,
                frame_index=fi,
            )
        )
    return FGPPSequence(frames=frames, fps=24)
