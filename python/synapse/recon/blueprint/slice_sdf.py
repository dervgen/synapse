# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Single-axis & tri-planar 512-layer SDF slice growth engine (SYN-RFC-0077 PR-BP02).

Converts validated 4K Contact Sheet keyframe slices (16..64 cells) into a continuous
512-layer volumetric SDF stack via exact 2D EDT + PCHIP monotone cubic interpolation,
fuses multi-axis (X/Y/Z) stacks to eliminate overhangs & preserve five-finger gaps,
extracts 2-manifold meshes via :func:`synapse.recon.multiview._marching_cubes`, and
strictly enforces ``NEG-BP05`` (open boundary ring preservation for assembly sockets).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.errors import ContractValidationError, QualityGateError
from synapse.io.glb import write_glb_chunks
from synapse.io.obj import write_obj_raw
from synapse.recon.blueprint._sdf_math import (
    OpenBoundaryLoop,
    extract_open_boundary_loops,
    interpolate_sdf_stack_pchip,
    signed_distance_2d,
)
from synapse.recon.blueprint._vision import DecodedSliceStack
from synapse.recon.blueprint.ingest import validate_blueprint_part
from synapse.recon.blueprint.schema import (
    BlueprintAxis,
    BlueprintPartManifestV1,
    load_part_manifest,
)
from synapse.recon.geometry.topology import compute_normals, validate_recon_mesh_manifold
from synapse.recon.multiview import _marching_cubes

GrowthMode = Literal["auto", "single", "triplanar"]


@dataclass(frozen=True)
class SliceGrowthConfig:
    """Configuration for 512-layer volumetric SDF growth from blueprint Contact Sheets."""

    target_layers: int = 512
    lateral_resolution: int = 64
    mode: GrowthMode = "auto"
    smooth_passes: int = 1
    max_view_drift: float = 0.08
    max_slice_drift: float = 0.10
    enforce_resolution_tier: bool = False
    save_volume_npz: bool = False
    volume_export_layers: int = 128

    def validate(self) -> None:
        if not (16 <= self.target_layers <= 1024):
            raise ContractValidationError(
                f"target_layers must be in [16, 1024], got {self.target_layers}.",
                agent_fix_hint="Use --layers 512 (production) or --layers 128 (preview).",
            )
        if not (16 <= self.lateral_resolution <= 512):
            raise ContractValidationError(
                f"lateral_resolution must be in [16, 512], got {self.lateral_resolution}.",
                agent_fix_hint="Use --grid-res 64 (fast CPU) or --grid-res 128/256 (high detail).",
            )


@dataclass(frozen=True)
class SliceGrowthResult:
    """Generated 3D mesh, volumetric SDF diagnostics & ``NEG-BP05`` boundary-ring report."""

    part_id: str
    mode_used: Literal["single", "triplanar"]
    target_layers: int
    volume_shape: tuple[int, int, int]
    vertices: np.ndarray  # (V, 3) float32
    faces: np.ndarray  # (F, 3) int32
    normals: np.ndarray  # (V, 3) float32
    sdf_volume: np.ndarray  # (Nx, Ny, Nz) float32
    is_manifold: bool
    is_watertight: bool
    mean_slice_section_iou: float
    open_boundary_loops: list[OpenBoundaryLoop] = field(default_factory=list)
    mesh_glb_path: Path | None = None
    mesh_obj_path: Path | None = None
    volume_npz_path: Path | None = None
    report_json_path: Path | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "part_id": self.part_id,
            "mode_used": self.mode_used,
            "target_layers": self.target_layers,
            "volume_shape": list(self.volume_shape),
            "vertex_count": len(self.vertices),
            "face_count": len(self.faces),
            "is_manifold": self.is_manifold,
            "is_watertight": self.is_watertight,
            "mean_slice_section_iou": round(self.mean_slice_section_iou, 5),
            "open_boundary_loop_count": len(self.open_boundary_loops),
            "open_boundary_loops": [lp.to_dict() for lp in self.open_boundary_loops],
            "mesh_glb_path": str(self.mesh_glb_path) if self.mesh_glb_path else None,
            "mesh_obj_path": str(self.mesh_obj_path) if self.mesh_obj_path else None,
            "volume_npz_path": str(self.volume_npz_path) if self.volume_npz_path else None,
            "report_json_path": str(self.report_json_path) if self.report_json_path else None,
        }


def _resize_mask_2d(mask: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    in_h, in_w = mask.shape
    if in_h == out_h and in_w == out_w:
        return mask
    ys = np.clip(np.floor((np.arange(out_h) + 0.5) * in_h / out_h).astype(np.int64), 0, in_h - 1)
    xs = np.clip(np.floor((np.arange(out_w) + 0.5) * in_w / out_w).astype(np.int64), 0, in_w - 1)
    return mask[np.ix_(ys, xs)]


def _resample_volume_trilinear(
    vol: np.ndarray,
    out_shape: tuple[int, int, int],
) -> np.ndarray:
    """Separable pure-NumPy linear resampling of a 3D SDF volume to ``out_shape``."""
    cur = vol.astype(np.float32, copy=False)
    for axis, target_n in enumerate(out_shape):
        src_n = int(cur.shape[axis])
        if src_n == target_n:
            continue
        coords = np.linspace(0.0, float(src_n - 1), target_n, dtype=np.float32)
        lo = np.floor(coords).astype(np.int64)
        hi = np.minimum(lo + 1, src_n - 1)
        w = (coords - lo.astype(np.float32)).reshape(
            [target_n if a == axis else 1 for a in range(3)]
        )
        v_lo = np.take(cur, lo, axis=axis)
        v_hi = np.take(cur, hi, axis=axis)
        cur = ((1.0 - w) * v_lo + w * v_hi).astype(np.float32)
    return cur


def _box_smooth_3d(vol: np.ndarray, passes: int) -> np.ndarray:
    """Lightweight 3x3x3 separable smoothing to eliminate marching-cubes staircase noise."""
    cur = vol.astype(np.float32, copy=True)
    for _ in range(max(0, passes)):
        for axis in range(3):
            p = np.pad(
                cur,
                [(1, 1) if a == axis else (0, 0) for a in range(3)],
                mode="edge",
            )
            n = cur.shape[axis]
            sl0 = [slice(0, n) if a == axis else slice(None) for a in range(3)]
            sl1 = [slice(1, n + 1) if a == axis else slice(None) for a in range(3)]
            sl2 = [slice(2, n + 2) if a == axis else slice(None) for a in range(3)]
            cur = (0.25 * p[tuple(sl0)] + 0.5 * p[tuple(sl1)] + 0.25 * p[tuple(sl2)]).astype(
                np.float32
            )
    return cur


def _stack_to_canonical_xyz_volume(
    stack: DecodedSliceStack,
    *,
    target_layers: int,
    lateral_resolution: int,
    metric_bbox_m: tuple[float, float, float],
) -> np.ndarray:
    """Convert one axis Contact Sheet stack into canonical ``(Nx, Ny, Nz)`` SDF volume.

    Coordinate convention (matching Y-up right-handed metric space):
    - Axis ``Y`` slices: image ``col -> X``, image ``row (bottom->top) -> Z``, slice ``t -> Y``.
    - Axis ``X`` slices: image ``col -> Z``, image ``row (bottom->top) -> Y``, slice ``t -> X``.
    - Axis ``Z`` slices: image ``col -> X``, image ``row (bottom->top) -> Y``, slice ``t -> Z``.
    """
    n_key = int(stack.masks.shape[0])
    sdf_2d_stack = np.empty((n_key, lateral_resolution, lateral_resolution), dtype=np.float32)
    pixel_norm = 1.0 / float(max(lateral_resolution, 1))
    for i in range(n_key):
        resized = _resize_mask_2d(stack.masks[i], lateral_resolution, lateral_resolution)
        sdf_2d_stack[i] = signed_distance_2d(resized, pixel_size=pixel_norm)

    t_dst = np.linspace(0.0, 1.0, target_layers, dtype=np.float32)
    interp = interpolate_sdf_stack_pchip(stack.t_values, sdf_2d_stack, t_dst)  # (L, H, W)
    # Flip image row so row index 0 maps to min physical coordinate instead of top
    interp = interp[:, ::-1, :]

    bx, by, bz = metric_bbox_m
    mean_scale = (bx + by + bz) / 3.0
    interp_m = (interp * float(mean_scale)).astype(np.float32)

    if stack.axis == "Y":
        # (L=Y, H=Z, W=X) -> (X, Y, Z)
        return np.transpose(interp_m, (2, 0, 1)).copy()
    if stack.axis == "X":
        # (L=X, H=Y, W=Z) -> (X, Y, Z)
        return np.transpose(interp_m, (0, 1, 2)).copy()
    # Axis == "Z": (L=Z, H=Y, W=X) -> (X, Y, Z)
    return np.transpose(interp_m, (2, 1, 0)).copy()


def build_sdf_volume_from_stacks(
    stacks: list[DecodedSliceStack],
    *,
    metric_bbox_m: tuple[float, float, float],
    config: SliceGrowthConfig,
    primary_axis: BlueprintAxis = "Y",
) -> tuple[np.ndarray, Literal["single", "triplanar"], np.ndarray]:
    """Build single-axis or tri-planar fused SDF volume plus full ``target_layers`` growth stack."""
    if not stacks:
        raise ContractValidationError(
            "Cannot grow 3D volume: part manifest has zero slice_sheets.",
            agent_fix_hint="Add at least one 4K Contact Sheet entry under slice_sheets.",
        )

    use_triplanar = (config.mode == "triplanar") or (
        config.mode == "auto" and len({s.axis for s in stacks}) >= 2
    )
    if config.mode == "triplanar" and len({s.axis for s in stacks}) < 2:
        raise ContractValidationError(
            "mode='triplanar' requires slice_sheets covering at least 2 distinct axes (X/Y/Z).",
            agent_fix_hint="Provide X/Y/Z Contact Sheets or run with --mode single / --mode auto.",
        )

    lat = config.lateral_resolution
    if not use_triplanar:
        primary = next((s for s in stacks if s.axis == primary_axis), stacks[0])
        # Build full target_layers (e.g. 512) stack first for faithful growth scrubber export
        full_512 = _stack_to_canonical_xyz_volume(
            primary,
            target_layers=config.target_layers,
            lateral_resolution=lat,
            metric_bbox_m=metric_bbox_m,
        )
        # Downsample along slice axis to mesh extraction grid if target_layers > 2 * lat
        extract_layers = min(config.target_layers, max(lat, 64))
        axis_idx = {"X": 0, "Y": 1, "Z": 2}[primary.axis]
        extract_shape_list = [lat, lat, lat]
        extract_shape_list[axis_idx] = extract_layers
        extract_vol = _resample_volume_trilinear(
            full_512,
            (extract_shape_list[0], extract_shape_list[1], extract_shape_list[2]),
        )
        extract_vol = _box_smooth_3d(extract_vol, config.smooth_passes)
        return extract_vol, "single", full_512

    # Tri-planar TSDF fusion:
    # - For 3 orthogonal axes (X/Y/Z), elementwise median gives a 2-of-3 geometric consensus
    #   that preserves narrow finger gaps and hollow cavities while resisting single-axis
    #   under-sampling on thin structures.
    # - For 2 axes, symmetric truncated mean balances cavity carving and surface continuity.
    out_shape = (lat, lat, lat)
    per_axis_vols: list[np.ndarray] = []
    full_primary: np.ndarray | None = None
    for st in stacks:
        vol_full = _stack_to_canonical_xyz_volume(
            st,
            target_layers=config.target_layers,
            lateral_resolution=lat,
            metric_bbox_m=metric_bbox_m,
        )
        if full_primary is None or st.axis == primary_axis:
            full_primary = vol_full
        per_axis_vols.append(_resample_volume_trilinear(vol_full, out_shape))

    stacked = np.stack(per_axis_vols, axis=0)
    if len(per_axis_vols) >= 3:
        fused = np.median(stacked, axis=0).astype(np.float32)
    else:
        fused = np.mean(stacked, axis=0).astype(np.float32)

    assert full_primary is not None
    fused = _box_smooth_3d(fused, config.smooth_passes)
    return fused, "triplanar", full_primary


def _detect_open_ends_from_manifest(
    manifest: BlueprintPartManifestV1,
) -> dict[BlueprintAxis, tuple[bool, bool]]:
    """Determine which ``(min_end_open, max_end_open)`` caps must stay unsealed (``NEG-BP05``)."""
    open_ends: dict[BlueprintAxis, list[bool]] = {
        "X": [False, False],
        "Y": [False, False],
        "Z": [False, False],
    }
    axis_to_idx = {"X": 0, "Y": 1, "Z": 2}
    for sock in manifest.sockets:
        if sock.kind != "open_boundary_ring":
            continue
        ax = sock.axis
        idx = axis_to_idx[ax]
        n_comp = float(sock.local_normal[idx])
        p_comp = float(sock.local_position[idx])
        if n_comp < -0.25 or (abs(n_comp) <= 0.25 and p_comp < 0.0):
            open_ends[ax][0] = True
        else:
            open_ends[ax][1] = True

    if manifest.topology_policy == "open_surface_allowed" and not any(
        any(pair) for pair in open_ends.values()
    ):
        # Default open ends on primary axis for open thin-shell garments when no explicit socket given
        open_ends[manifest.local_axis] = [True, True]

    return {ax: (pair[0], pair[1]) for ax, pair in open_ends.items()}


def _compute_slice_reprojection_iou(
    sdf_vol: np.ndarray,
    stacks: list[DecodedSliceStack],
) -> float:
    """Measure mean 2D IoU between extracted 3D volume cross-sections and input slice masks."""
    ious: list[float] = []
    nx, ny, nz = sdf_vol.shape
    for st in stacks:
        for i, t_val in enumerate(st.t_values):
            t_f = float(np.clip(t_val, 0.0, 1.0))
            if st.axis == "Y":
                iy = int(np.clip(round(t_f * (ny - 1)), 0, ny - 1))
                # (X, Z) -> transpose to (Z, X) and flip Z back to image row orientation
                pred = (sdf_vol[:, iy, :] < 0.0).T[::-1, :]
            elif st.axis == "X":
                ix = int(np.clip(round(t_f * (nx - 1)), 0, nx - 1))
                pred = (sdf_vol[ix, :, :] < 0.0)[::-1, :]
            else:
                iz = int(np.clip(round(t_f * (nz - 1)), 0, nz - 1))
                pred = (sdf_vol[:, :, iz] < 0.0).T[::-1, :]
            gt = _resize_mask_2d(st.masks[i], pred.shape[0], pred.shape[1])
            union = int(np.sum(pred | gt))
            if union == 0:
                continue
            inter = int(np.sum(pred & gt))
            ious.append(inter / float(union))
    return float(np.mean(ious)) if ious else 0.0


def extract_mesh_from_sdf_volume(
    sdf_vol: np.ndarray,
    *,
    metric_bbox_m: tuple[float, float, float],
    open_ends: dict[BlueprintAxis, tuple[bool, bool]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract metric-scaled 2-manifold mesh via ``_marching_cubes`` respecting open ends."""
    ends = open_ends or {"X": (False, False), "Y": (False, False), "Z": (False, False)}
    pad_spec = [
        (0 if ends["X"][0] else 1, 0 if ends["X"][1] else 1),
        (0 if ends["Y"][0] else 1, 0 if ends["Y"][1] else 1),
        (0 if ends["Z"][0] else 1, 0 if ends["Z"][1] else 1),
    ]
    air_val = float(max(metric_bbox_m)) * 0.1
    padded = np.pad(sdf_vol, pad_spec, mode="constant", constant_values=air_val).astype(np.float32)

    verts_unit, faces = _marching_cubes(
        padded,
        voxel_size=1.0,
        origin=np.zeros(3, dtype=np.float64),
        isovalue=0.0,
    )
    if len(verts_unit) == 0 or len(faces) == 0:
        raise QualityGateError(
            "512-layer SDF marching cubes produced an empty mesh (zero isosurface crossings).",
            agent_fix_hint="Verify Contact Sheet slice interiors are filled with #404040 solid gray.",
        )

    # Map voxel index coordinates back to canonical metric_bbox_m (X/Z centered, Y grounded at 0)
    nx, ny, nz = sdf_vol.shape
    bx, by, bz = metric_bbox_m
    v = verts_unit.astype(np.float64)
    v[:, 0] = ((v[:, 0] - float(pad_spec[0][0])) / max(float(nx - 1), 1.0) - 0.5) * bx
    v[:, 1] = ((v[:, 1] - float(pad_spec[1][0])) / max(float(ny - 1), 1.0)) * by
    v[:, 2] = ((v[:, 2] - float(pad_spec[2][0])) / max(float(nz - 1), 1.0) - 0.5) * bz
    verts_f32 = v.astype(np.float32)
    faces_i32 = faces.astype(np.int32)
    normals_f32 = compute_normals(verts_f32, faces_i32).astype(np.float32)
    return verts_f32, faces_i32, normals_f32


def export_triangle_mesh_glb(
    out_path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    *,
    name: str = "blueprint_part",
) -> Path:
    """Write a canonical glTF 2.0 binary ``.glb`` mesh via Tier-1 :mod:`synapse.io.glb`."""
    v = np.ascontiguousarray(vertices, dtype=np.float32)
    n = np.ascontiguousarray(normals, dtype=np.float32)
    idx = np.ascontiguousarray(faces.reshape(-1), dtype=np.uint32)

    pos_bytes = v.tobytes()
    nrm_bytes = n.tobytes()
    idx_bytes = idx.tobytes()
    bin_buf = bytearray()

    pos_off = 0
    bin_buf.extend(pos_bytes)
    nrm_off = len(bin_buf)
    bin_buf.extend(nrm_bytes)
    idx_off = len(bin_buf)
    bin_buf.extend(idx_bytes)

    vmin = [float(x) for x in np.min(v, axis=0)]
    vmax = [float(x) for x in np.max(v, axis=0)]

    doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "synapse-blueprint-slice-sdf-v1"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0}],
        "meshes": [
            {
                "name": name,
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1},
                        "indices": 2,
                        "mode": 4,
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": pos_off, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": nrm_off, "byteLength": len(nrm_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": idx_off, "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(v),
                "type": "VEC3",
                "min": vmin,
                "max": vmax,
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": len(n),
                "type": "VEC3",
            },
            {
                "bufferView": 2,
                "componentType": 5125,
                "count": len(idx),
                "type": "SCALAR",
            },
        ],
    }
    return write_glb_chunks(out_path, doc, bin_buf)


def grow_part_from_blueprint(
    part_path: Path,
    *,
    config: SliceGrowthConfig | None = None,
    output_dir: Path | None = None,
) -> SliceGrowthResult:
    """Validate a blueprint part, grow its 512-layer SDF volume, extract mesh & export artifacts."""
    cfg = config or SliceGrowthConfig()
    cfg.validate()

    manifest, _ = load_part_manifest(part_path)
    val_report = validate_blueprint_part(
        part_path,
        max_view_drift=cfg.max_view_drift,
        max_slice_drift=cfg.max_slice_drift,
        enforce_resolution_tier=cfg.enforce_resolution_tier,
    )

    sdf_vol, mode_used, full_stack = build_sdf_volume_from_stacks(
        val_report.slice_stacks,
        metric_bbox_m=manifest.metric_bbox_m,
        config=cfg,
        primary_axis=manifest.local_axis,
    )
    open_ends = _detect_open_ends_from_manifest(manifest)
    expect_open_count = sum(int(lo) + int(hi) for lo, hi in open_ends.values())

    verts, faces, normals = extract_mesh_from_sdf_volume(
        sdf_vol,
        metric_bbox_m=manifest.metric_bbox_m,
        open_ends=open_ends,
    )
    is_manifold = bool(validate_recon_mesh_manifold(verts, faces))
    open_loops = extract_open_boundary_loops(verts, faces)
    is_watertight = is_manifold and len(open_loops) == 0

    if expect_open_count > 0 and len(open_loops) < expect_open_count:
        raise QualityGateError(
            f"NEG-BP05 violation for '{manifest.part_id}': expected >= {expect_open_count} open "
            f"boundary ring(s) for declared sockets, found {len(open_loops)}.",
            agent_fix_hint="Verify slices intersect the open socket cap planes cleanly.",
        )

    mean_iou = _compute_slice_reprojection_iou(sdf_vol, val_report.slice_stacks)

    glb_path: Path | None = None
    obj_path: Path | None = None
    vol_path: Path | None = None
    rep_path: Path | None = None

    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        glb_path = export_triangle_mesh_glb(
            out_root / f"{manifest.part_id}.glb",
            verts,
            faces,
            normals,
            name=manifest.part_id,
        )
        obj_path = out_root / f"{manifest.part_id}.obj"
        write_obj_raw(obj_path, verts, faces)

        if cfg.save_volume_npz:
            vol_path = out_root / f"{manifest.part_id}_slices_{cfg.target_layers}.npz"
            # Export preview-capped float16 SDF stack for ForgeKit <Slice512GrowthScrubber />
            export_layers = min(cfg.target_layers, cfg.volume_export_layers)
            axis_idx = {"X": 0, "Y": 1, "Z": 2}[manifest.local_axis]
            target_sh = list(full_stack.shape)
            target_sh[axis_idx] = export_layers
            vol_export = _resample_volume_trilinear(
                full_stack,
                (target_sh[0], target_sh[1], target_sh[2]),
            )
            np.savez_compressed(
                vol_path,
                sdf_volume=vol_export.astype(np.float16),
                metric_bbox_m=np.asarray(manifest.metric_bbox_m, dtype=np.float32),
                target_layers=np.int32(cfg.target_layers),
            )

    res = SliceGrowthResult(
        part_id=manifest.part_id,
        mode_used=mode_used,
        target_layers=cfg.target_layers,
        volume_shape=(int(sdf_vol.shape[0]), int(sdf_vol.shape[1]), int(sdf_vol.shape[2])),
        vertices=verts,
        faces=faces,
        normals=normals,
        sdf_volume=sdf_vol,
        is_manifold=is_manifold,
        is_watertight=is_watertight,
        mean_slice_section_iou=mean_iou,
        open_boundary_loops=open_loops,
        mesh_glb_path=glb_path,
        mesh_obj_path=obj_path,
        volume_npz_path=vol_path,
        report_json_path=rep_path,
    )

    if output_dir is not None:
        rep_path = Path(output_dir) / f"{manifest.part_id}_growth_report.json"
        res_with_rep = SliceGrowthResult(
            part_id=res.part_id,
            mode_used=res.mode_used,
            target_layers=res.target_layers,
            volume_shape=res.volume_shape,
            vertices=res.vertices,
            faces=res.faces,
            normals=res.normals,
            sdf_volume=res.sdf_volume,
            is_manifold=res.is_manifold,
            is_watertight=res.is_watertight,
            mean_slice_section_iou=res.mean_slice_section_iou,
            open_boundary_loops=res.open_boundary_loops,
            mesh_glb_path=res.mesh_glb_path,
            mesh_obj_path=res.mesh_obj_path,
            volume_npz_path=res.volume_npz_path,
            report_json_path=rep_path,
        )
        rep_path.write_text(
            json.dumps(res_with_rep.to_summary_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        return res_with_rep
    return res


__all__ = [
    "GrowthMode",
    "OpenBoundaryLoop",
    "SliceGrowthConfig",
    "SliceGrowthResult",
    "build_sdf_volume_from_stacks",
    "export_triangle_mesh_glb",
    "extract_mesh_from_sdf_volume",
    "grow_part_from_blueprint",
]
