"""Video ingestion (re-exported from :mod:`synapse.io.video`) and FGPP EXR projection for ``synapse.recon``."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from synapse.errors import ContractValidationError
from synapse.io.video import (
    DEFAULT_MAX_VIDEO_FRAMES,
    DEFAULT_MAX_VIDEO_HEIGHT,
    DEFAULT_MAX_VIDEO_WIDTH,
    VideoMetadata,
    load_video_frames,
    temporary_frame_extraction_dir,
)
from synapse.recon.types import CameraTrajectory, MeshGeometry

__all__ = [
    "DEFAULT_MAX_VIDEO_FRAMES",
    "DEFAULT_MAX_VIDEO_HEIGHT",
    "DEFAULT_MAX_VIDEO_WIDTH",
    "VideoMetadata",
    "export_recon_fgpp_sequence",
    "load_video_frames",
    "temporary_frame_extraction_dir",
]


def export_recon_fgpp_sequence(
    frames: np.ndarray,
    camera_trajectory: CameraTrajectory | None,
    mesh: MeshGeometry,
    output_dir: str | Path,
    *,
    fps: float = 30.0,
    entity_name: str = "reconstructed_asset",
) -> list[Path]:
    """Project reconstructed geometry + camera trajectory into 15-channel FGPP EXRs.

    Writes ``frame_{i:06d}.exr`` and ``metadata.json`` under *output_dir* via
    :func:`synapse.fgpp.io.export_fgpp`.
    """
    from synapse.fgpp.frame import CameraParams, FGPPFrame, FGPPSequence
    from synapse.fgpp.io import export_fgpp
    from synapse.render_core.rasterizer import SoftwareRasterizer

    arr = np.asarray(frames)
    if arr.ndim != 4 or arr.shape[0] == 0:
        raise ContractValidationError(
            f"Expected (T, H, W, 3) frames for FGPP export, got {arr.shape}.",
            agent_fix_hint="Supply non-empty (T, H, W, 3) video frames.",
        )

    num_frames, height, width, _ = arr.shape
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f_raw = np.asarray(mesh.faces, dtype=np.int32)
    if len(v) == 0 or len(f_raw) == 0:
        raise ContractValidationError(
            "Cannot project empty reconstructed mesh to FGPP sequence.",
            agent_fix_hint="Ensure ReconPipeline produced non-empty mesh vertices and faces.",
        )

    if f_raw.ndim == 2 and f_raw.shape[1] == 4:
        tris = np.concatenate([f_raw[:, [0, 1, 2]], f_raw[:, [0, 2, 3]]], axis=0)
    else:
        tris = f_raw

    norms = (
        np.asarray(mesh.normals, dtype=np.float64)
        if mesh.normals is not None and len(mesh.normals) == len(v)
        else np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float64), (len(v), 1))
    )

    intr = camera_trajectory.intrinsics if camera_trajectory else {}
    fx = float(intr.get("fx") or width)
    fy = float(intr.get("fy") or width)
    raw_cx = intr.get("cx")
    raw_cy = intr.get("cy")
    cx = float(raw_cx) if raw_cx is not None else width * 0.5
    cy = float(raw_cy) if raw_cy is not None else height * 0.5

    from synapse.render_core.coord_bridge import CoordConvention

    if camera_trajectory is not None:
        camera_trajectory.require_convention(
            CoordConvention.DERVGEN_CANONICAL,
            consumer="export_recon_fgpp_sequence",
        )

    rasterizer = SoftwareRasterizer(width=width, height=height)
    fgpp_frames: list[FGPPFrame] = []

    exts = camera_trajectory.extrinsics if camera_trajectory else []
    prev_cam: CameraParams | None = None
    for idx in range(num_frames):
        w2c_canon = (
            np.asarray(exts[idx].transform, dtype=np.float64)
            if idx < len(exts)
            else np.eye(4, dtype=np.float64)
        )
        # Ensure camera observes origin when trajectory identity sits at origin
        if np.allclose(w2c_canon, np.eye(4)):
            view_gl = np.eye(4, dtype=np.float64)
            view_gl[2, 3] = -2.5
        else:
            view_gl = w2c_canon

        try:
            world_gl = np.linalg.inv(view_gl)
        except np.linalg.LinAlgError:
            world_gl = np.eye(4, dtype=np.float64)

        cam = CameraParams(
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            width=width,
            height=height,
            view_matrix=view_gl,
            world_matrix=world_gl,
        )
        rendered = rasterizer.render(
            vertices=v,
            faces=tris,
            normals=norms,
            camera=cam,
            entity_name=entity_name,
            prev_camera=prev_cam,
        )
        rendered.frame_index = idx
        fgpp_frames.append(rendered)
        prev_cam = cam

    seq = FGPPSequence(frames=fgpp_frames, fps=float(fps), scene_id=entity_name)
    out_path = export_fgpp(seq, output_dir, strict=True)
    return sorted(out_path.glob("frame_*.exr"))
