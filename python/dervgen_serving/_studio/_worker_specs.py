# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Leaf RFC-0116 subprocess worker specs (breaks dispatch_3d <-> rfc0116_video <-> face_tex cycle)."""

from __future__ import annotations

from dervgen_serving._studio.security import SubprocessWorkerSpec

RFC0116_WORKER_SPECS: dict[str, SubprocessWorkerSpec] = {
    "wan4_open": SubprocessWorkerSpec(
        service_name="wan4_open",
        env_worker_vars=("DERVGEN_RECON_WORKER_WAN4_OPEN",),
        required_outputs=("multiview_video_frames", "camera_trajectory"),
    ),
    "vdm_upscaler_8k": SubprocessWorkerSpec(
        service_name="vdm_upscaler_8k",
        env_worker_vars=("DERVGEN_RECON_WORKER_VDM_UPSCALER_8K",),
        required_outputs=("displacement_8k_exr", "vdm_8k_exr"),
    ),
    "diffusion_renderer": SubprocessWorkerSpec(
        service_name="diffusion_renderer",
        env_worker_vars=("DERVGEN_RECON_WORKER_DIFFUSION_RENDERER",),
        default_worker_script="scripts/workers/diffusion_renderer_worker.py",
        required_outputs=("depth", "normals", "albedo", "roughness", "metallic"),
    ),
    "gvhmr_motion": SubprocessWorkerSpec(
        service_name="gvhmr_motion",
        env_worker_vars=("DERVGEN_RECON_WORKER_GVHMR_MOTION", "DERVGEN_RECON_WORKER_GVHMR"),
        default_worker_script="scripts/workers/gvhmr_worker.py",
        protocol="gvhmr_motion_extract",
        required_outputs=("smplx_world_motion", "camera_gravity_poses"),
    ),
    "delight_open": SubprocessWorkerSpec(
        service_name="delight_open",
        env_worker_vars=("DERVGEN_RECON_WORKER_DELIGHT_OPEN", "DERVGEN_RECON_WORKER_OPEN_DELIGHT"),
        default_worker_script="scripts/workers/diffusion_renderer_worker.py",
        required_outputs=("depth", "normals", "albedo", "roughness", "metallic"),
    ),
    "wham_comm": SubprocessWorkerSpec(
        service_name="wham_comm",
        env_worker_vars=("DERVGEN_RECON_WORKER_WHAM_COMM", "DERVGEN_RECON_WORKER_WHAM"),
        required_outputs=("smplx_world_motion", "camera_gravity_poses"),
    ),
    "trellis2": SubprocessWorkerSpec(
        service_name="trellis2",
        env_worker_vars=("DERVGEN_RECON_WORKER_TRELLIS2",),
        default_worker_script="scripts/workers/trellis2_worker.py",
        required_outputs=("vertices", "faces"),
    ),
}

__all__ = ["RFC0116_WORKER_SPECS"]
