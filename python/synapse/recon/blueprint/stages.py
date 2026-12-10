# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Pluggable pre/post-processing stages bridging blueprint packs into ReconStageContext (PR-BP03)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from synapse.errors import ContractValidationError
from synapse.recon.blueprint.ingest import validate_blueprint_part
from synapse.recon.blueprint.schema import load_part_manifest
from synapse.recon.blueprint.slice_sdf import SliceGrowthConfig, build_sdf_volume_from_stacks

if TYPE_CHECKING:
    from synapse.recon.preprocess import ReconStageContext


def stage_blueprint_ortho_calibrate(
    ctx: ReconStageContext,
    params: dict[str, Any],
) -> ReconStageContext:
    """Validate attached blueprint pack & attach SDF volume + ortho envelopes onto context."""
    raw_path = params.get("blueprint_pack_path") or ctx.blueprint_pack_path
    if raw_path is None:
        ctx.stage_metadata["blueprint_ortho_calibrate"] = {"skipped": True, "reason": "no_pack"}
        return ctx

    part_path = Path(str(raw_path))
    manifest, _ = load_part_manifest(part_path)
    report = validate_blueprint_part(
        part_path,
        max_view_drift=float(params.get("max_view_drift", 0.08)),
        max_slice_drift=float(params.get("max_slice_drift", 0.10)),
        enforce_resolution_tier=bool(params.get("enforce_resolution_tier", False)),
    )

    ctx.blueprint_pack_path = part_path
    if report.slice_stacks:
        cfg = SliceGrowthConfig(
            target_layers=int(params.get("target_layers", 128)),
            lateral_resolution=int(params.get("lateral_resolution", 48)),
            mode="auto",
        )
        sdf_vol, mode_used, _ = build_sdf_volume_from_stacks(
            report.slice_stacks,
            metric_bbox_m=manifest.metric_bbox_m,
            config=cfg,
            primary_axis=manifest.local_axis,
        )
        ctx.blueprint_sdf_volume = sdf_vol
    else:
        mode_used = "single"

    # Persist lightweight per-view bounding spans for downstream silhouette refinement
    front_env = next((e for e in report.ortho_envelopes if e.view_id in ("front", "dorsal")), None)
    env_payload: dict[str, Any] = {
        "skipped": False,
        "part_id": manifest.part_id,
        "metric_bbox_m": list(manifest.metric_bbox_m),
        "mode_used": mode_used,
        "max_view_drift": report.cross_view.max_drift_ratio,
        "num_slice_stacks": len(report.slice_stacks),
    }
    if front_env is not None:
        env_payload["front_bbox_norm"] = list(front_env.bbox_norm)
    ctx.stage_metadata["blueprint_ortho_calibrate"] = env_payload
    return ctx


def _sample_sdf_trilinear(
    sdf_vol: np.ndarray,
    points_xyz: np.ndarray,
    metric_bbox_m: tuple[float, float, float],
) -> np.ndarray:
    """Sample a canonical metric SDF volume (X/Z centered, Y grounded at 0) at 3D points."""
    nx, ny, nz = sdf_vol.shape
    bx, by, bz = metric_bbox_m
    fx = (points_xyz[:, 0] / max(bx, 1e-6) + 0.5) * float(nx - 1)
    fy = (points_xyz[:, 1] / max(by, 1e-6)) * float(ny - 1)
    fz = (points_xyz[:, 2] / max(bz, 1e-6) + 0.5) * float(nz - 1)

    in_bounds = (
        (fx >= 0.0)
        & (fx <= float(nx - 1))
        & (fy >= 0.0)
        & (fy <= float(ny - 1))
        & (fz >= 0.0)
        & (fz <= float(nz - 1))
    )
    x0 = np.clip(np.floor(fx).astype(np.int64), 0, nx - 1)
    y0 = np.clip(np.floor(fy).astype(np.int64), 0, ny - 1)
    z0 = np.clip(np.floor(fz).astype(np.int64), 0, nz - 1)
    x1 = np.minimum(x0 + 1, nx - 1)
    y1 = np.minimum(y0 + 1, ny - 1)
    z1 = np.minimum(z0 + 1, nz - 1)

    wx = np.clip(fx - x0, 0.0, 1.0)
    wy = np.clip(fy - y0, 0.0, 1.0)
    wz = np.clip(fz - z0, 0.0, 1.0)

    c000 = sdf_vol[x0, y0, z0]
    c100 = sdf_vol[x1, y0, z0]
    c010 = sdf_vol[x0, y1, z0]
    c110 = sdf_vol[x1, y1, z0]
    c001 = sdf_vol[x0, y0, z1]
    c101 = sdf_vol[x1, y0, z1]
    c011 = sdf_vol[x0, y1, z1]
    c111 = sdf_vol[x1, y1, z1]

    c00 = c000 * (1.0 - wx) + c100 * wx
    c10 = c010 * (1.0 - wx) + c110 * wx
    c01 = c001 * (1.0 - wx) + c101 * wx
    c11 = c011 * (1.0 - wx) + c111 * wx
    c0 = c00 * (1.0 - wy) + c10 * wy
    c1 = c01 * (1.0 - wy) + c11 * wy
    vals = c0 * (1.0 - wz) + c1 * wz
    # Points outside volume box are positive air
    out: np.ndarray = np.where(in_bounds, vals, float(max(metric_bbox_m)) * 0.25).astype(np.float32)
    return out


def stage_blueprint_slice_sdf_carve(
    ctx: ReconStageContext,
    params: dict[str, Any],
) -> ReconStageContext:
    """Carve false-solid triangles sitting deep inside blueprint-verified hollow air cavities."""
    if ctx.mesh_vertices is None or ctx.mesh_faces is None or len(ctx.mesh_faces) == 0:
        raise ContractValidationError(
            f"PostprocessStage 'blueprint_slice_sdf_carve' received empty mesh for '{ctx.asset_id}'.",
            agent_fix_hint="Run a reconstruction adapter or growth stage before carving.",
        )
    if ctx.blueprint_sdf_volume is None:
        ctx.stage_metadata["blueprint_slice_sdf_carve"] = {"skipped": True, "reason": "no_sdf"}
        return ctx

    meta = ctx.stage_metadata.get("blueprint_ortho_calibrate", {})
    raw_bbox = params.get("metric_bbox_m") or meta.get("metric_bbox_m")
    verts = np.asarray(ctx.mesh_vertices, dtype=np.float64)
    faces = np.asarray(ctx.mesh_faces, dtype=np.int64)
    if raw_bbox is not None and len(raw_bbox) == 3:
        bbox = (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]))
    else:
        span = np.maximum(np.max(verts, axis=0) - np.min(verts, axis=0), 1e-4)
        bbox = (float(span[0]), float(span[1]), float(span[2]))

    carve_margin_m = float(params.get("carve_margin_m", 0.003))
    centroids = np.mean(verts[faces], axis=1)
    sdf_vals = _sample_sdf_trilinear(ctx.blueprint_sdf_volume, centroids, bbox)
    keep = sdf_vals <= carve_margin_m
    carved_count = int(np.sum(~keep))
    if np.any(keep):
        kept_faces = faces[keep]
        # Compact vertices referenced by surviving faces
        used_v, inverse = np.unique(kept_faces.reshape(-1), return_inverse=True)
        ctx.mesh_vertices = verts[used_v].astype(np.float32)
        ctx.mesh_faces = inverse.reshape(-1, 3).astype(np.int32)

    ctx.stage_metadata["blueprint_slice_sdf_carve"] = {
        "skipped": False,
        "carved_face_count": carved_count,
        "remaining_face_count": len(ctx.mesh_faces),
        "carve_margin_m": carve_margin_m,
    }
    return ctx


def stage_blueprint_silhouette_refine(
    ctx: ReconStageContext,
    params: dict[str, Any],
) -> ReconStageContext:
    """Softly clamp out-of-silhouette vertices back inside calibrated blueprint metric bounds."""
    if ctx.mesh_vertices is None or ctx.mesh_faces is None or len(ctx.mesh_faces) == 0:
        raise ContractValidationError(
            f"PostprocessStage 'blueprint_silhouette_refine' received empty mesh for '{ctx.asset_id}'.",
            agent_fix_hint="Run a reconstruction stage before silhouette refinement.",
        )
    meta = ctx.stage_metadata.get("blueprint_ortho_calibrate", {})
    raw_bbox = params.get("metric_bbox_m") or meta.get("metric_bbox_m")
    if raw_bbox is None or len(raw_bbox) != 3:
        ctx.stage_metadata["blueprint_silhouette_refine"] = {"skipped": True, "reason": "no_bbox"}
        return ctx

    bx, by, bz = float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2])
    blend = float(np.clip(params.get("blend_alpha", 0.75), 0.0, 1.0))
    v = np.asarray(ctx.mesh_vertices, dtype=np.float64).copy()
    v_clamped = v.copy()
    v_clamped[:, 0] = np.clip(v[:, 0], -0.5 * bx, 0.5 * bx)
    v_clamped[:, 1] = np.clip(v[:, 1], 0.0, by)
    v_clamped[:, 2] = np.clip(v[:, 2], -0.5 * bz, 0.5 * bz)

    moved_mask = np.linalg.norm(v_clamped - v, axis=1) > 1e-6
    v_new = (1.0 - blend) * v + blend * v_clamped
    ctx.mesh_vertices = v_new.astype(np.float32)
    ctx.stage_metadata["blueprint_silhouette_refine"] = {
        "skipped": False,
        "clamped_vertex_count": int(np.sum(moved_mask)),
        "blend_alpha": blend,
    }
    return ctx


__all__ = [
    "stage_blueprint_ortho_calibrate",
    "stage_blueprint_silhouette_refine",
    "stage_blueprint_slice_sdf_carve",
]
