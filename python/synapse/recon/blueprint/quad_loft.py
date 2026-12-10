# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Pure-quad lofting engine for single-branch limbs & tubular parts (SYN-RFC-0077 PR-BP03).

Extracts closed outer contours from Contact Sheet cross-section slices via 8-connected
Moore-Neighbor tracing, resamples each ring by uniform arc-length to exact ``ring_vertex_count``,
aligns consecutive rings via minimum-twist cyclic shift, subdivides longitudinally with
monotone PCHIP interpolation, and emits 100% pure-quad (``quad_ratio == 1.0``) meshes with
preserved open interface rings (``NEG-BP05``) ready for ``SeamLoopBridge`` assembly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError, QualityGateError
from synapse.recon.blueprint._sdf_math import (
    OpenBoundaryLoop,
    extract_open_boundary_loops,
    interpolate_sdf_stack_pchip,
)
from synapse.recon.blueprint._vision import DecodedSliceStack
from synapse.recon.blueprint.ingest import validate_blueprint_part
from synapse.recon.blueprint.schema import BlueprintAxis, load_part_manifest
from synapse.recon.blueprint.slice_sdf import export_triangle_mesh_glb
from synapse.recon.geometry.topology import compute_normals, validate_recon_mesh_manifold


@dataclass(frozen=True)
class QuadLoftConfig:
    """Configuration for pure-quad cross-section lofting."""

    ring_vertex_count: int = 24
    num_rings: int = 32
    cap_start: bool = False
    cap_end: bool = False
    max_view_drift: float = 0.08
    max_slice_drift: float = 0.10
    enforce_resolution_tier: bool = False

    def validate(self) -> None:
        if not (6 <= self.ring_vertex_count <= 128):
            raise ContractValidationError(
                f"ring_vertex_count must be in [6, 128], got {self.ring_vertex_count}.",
                agent_fix_hint="Use --ring-vertices 16 (wrist) or 24 (shoulder/neck).",
            )
        if not (4 <= self.num_rings <= 512):
            raise ContractValidationError(
                f"num_rings must be in [4, 512], got {self.num_rings}.",
                agent_fix_hint="Use --num-rings 32 or 64 for smooth quad limb lofting.",
            )


@dataclass(frozen=True)
class QuadLoftResult:
    """Generated pure-quad mesh, triangulated GLB view, and exact socket ring indices."""

    part_id: str
    ring_vertex_count: int
    num_rings: int
    vertices: np.ndarray  # (V, 3) float32
    quad_faces: np.ndarray  # (Q, 4) int32
    tri_faces: np.ndarray  # (F, 3) int32 (for GLB/manifold verification)
    normals: np.ndarray  # (V, 3) float32
    uvs: np.ndarray  # (V, 2) float32
    start_ring_indices: tuple[int, ...]
    end_ring_indices: tuple[int, ...]
    quad_ratio: float
    is_manifold: bool
    is_watertight: bool
    open_boundary_loops: list[OpenBoundaryLoop] = field(default_factory=list)
    mesh_obj_path: Path | None = None
    mesh_glb_path: Path | None = None
    report_json_path: Path | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "part_id": self.part_id,
            "mode_used": "quad_loft",
            "ring_vertex_count": self.ring_vertex_count,
            "num_rings": self.num_rings,
            "vertex_count": len(self.vertices),
            "quad_face_count": len(self.quad_faces),
            "tri_face_count": len(self.tri_faces),
            "quad_ratio": round(self.quad_ratio, 5),
            "is_manifold": self.is_manifold,
            "is_watertight": self.is_watertight,
            "start_ring_vertex_count": len(self.start_ring_indices),
            "end_ring_vertex_count": len(self.end_ring_indices),
            "open_boundary_loop_count": len(self.open_boundary_loops),
            "open_boundary_loops": [lp.to_dict() for lp in self.open_boundary_loops],
            "mesh_obj_path": str(self.mesh_obj_path) if self.mesh_obj_path else None,
            "mesh_glb_path": str(self.mesh_glb_path) if self.mesh_glb_path else None,
            "report_json_path": str(self.report_json_path) if self.report_json_path else None,
        }


def _moore_trace_outer_contour(mask: np.ndarray) -> np.ndarray:
    """Trace the outer 8-connected boundary polygon of the foreground region as ``(P, 2)`` (x, y)."""
    padded = np.pad(np.asarray(mask, dtype=bool), 1, mode="constant", constant_values=False)
    ys, xs = np.nonzero(padded)
    if len(ys) == 0:
        return np.zeros((0, 2), dtype=np.float64)

    # Start at topmost-leftmost solid pixel (guaranteed outer boundary, neighbor to its left is False)
    start = (int(ys[0]), int(xs[0]))
    # 8-neighborhood offsets ordered clockwise starting from West (left)
    cw_dirs = (
        (0, -1),
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (1, 0),
        (1, -1),
    )

    contour: list[tuple[float, float]] = [(float(start[1] - 1), float(start[0] - 1))]
    curr = start
    back_dir = 0  # Entered from West (0, -1)
    max_steps = int(padded.size) * 2

    for _ in range(max_steps):
        found = False
        for offset in range(8):
            d_idx = (back_dir + offset) % 8
            dy, dx = cw_dirs[d_idx]
            ny, nx = curr[0] + dy, curr[1] + dx
            if padded[ny, nx]:
                nxt = (ny, nx)
                # Backtrack direction is the empty pixel just before d_idx in CW order
                enter_from = (d_idx + 4) % 8
                back_dir = (enter_from + 1) % 8
                if nxt == start and len(contour) >= 3:
                    return np.asarray(contour, dtype=np.float64)
                contour.append((float(nx - 1), float(ny - 1)))
                curr = nxt
                found = True
                break
        if not found:
            break
    return np.asarray(contour, dtype=np.float64)


def extract_outer_contour_2d(
    solid_mask: np.ndarray,
    *,
    num_samples: int = 24,
) -> np.ndarray:
    """Extract normalized ``(num_samples, 2)`` CCW outer contour in ``[-0.5, 0.5]^2``."""
    mask = np.asarray(solid_mask, dtype=bool)
    h, w = mask.shape
    raw = _moore_trace_outer_contour(mask)
    if len(raw) < 3:
        raise QualityGateError(
            "QuadLoft encountered an empty or degenerate slice mask with < 3 contour vertices.",
            agent_fix_hint="Verify every Contact Sheet slice cell contains a solid cross-section.",
        )

    # Normalize pixel coordinates to [-0.5, 0.5]^2 with Y flipped (bottom->top)
    pts = np.empty_like(raw, dtype=np.float64)
    pts[:, 0] = raw[:, 0] / max(float(w - 1), 1.0) - 0.5
    pts[:, 1] = 0.5 - raw[:, 1] / max(float(h - 1), 1.0)

    # Ensure counter-clockwise orientation via signed shoelace area
    shifted = np.roll(pts, -1, axis=0)
    signed_area2 = float(np.sum(pts[:, 0] * shifted[:, 1] - shifted[:, 0] * pts[:, 1]))
    if signed_area2 < 0.0:
        pts = pts[::-1].copy()

    # Uniform arc-length resampling along closed polygon
    closed = np.vstack([pts, pts[0:1]])
    seg_lens = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum[-1])
    if total_len < 1e-9:
        raise QualityGateError(
            "QuadLoft contour has zero perimeter.",
            agent_fix_hint="Provide non-degenerate cross-section masks.",
        )

    sample_s = np.linspace(0.0, total_len, num_samples, endpoint=False)
    rx = np.interp(sample_s, cum, closed[:, 0])
    ry = np.interp(sample_s, cum, closed[:, 1])
    ring = np.stack([rx, ry], axis=1)

    # Canonicalize start index near angle = 0 (+X relative to centroid)
    centroid = np.mean(ring, axis=0)
    angles = np.abs(np.arctan2(ring[:, 1] - centroid[1], ring[:, 0] - centroid[0]))
    start_idx = int(np.argmin(angles))
    return np.roll(ring, -start_idx, axis=0)


def _align_ring_min_twist(prev_ring: np.ndarray, curr_ring: np.ndarray) -> np.ndarray:
    """Cyclically shift ``curr_ring`` to minimize sum-of-squared edge twist vs ``prev_ring``."""
    k = int(curr_ring.shape[0])
    best_shift = 0
    best_cost = float("inf")
    for shift in range(k):
        cand = np.roll(curr_ring, -shift, axis=0)
        cost = float(np.sum((cand - prev_ring) ** 2))
        if cost < best_cost:
            best_cost = cost
            best_shift = shift
    return np.roll(curr_ring, -best_shift, axis=0)


def _embed_rings_3d(
    rings_2d: np.ndarray,
    t_vals: np.ndarray,
    *,
    axis: BlueprintAxis,
    metric_bbox_m: tuple[float, float, float],
) -> np.ndarray:
    """Lift ``(R, K, 2)`` normalized contours to Y-up metric 3D ``(R, K, 3)``."""
    r_cnt, k_cnt, _ = rings_2d.shape
    bx, by, bz = metric_bbox_m
    pts3d = np.empty((r_cnt, k_cnt, 3), dtype=np.float64)
    u = rings_2d[..., 0]
    v = rings_2d[..., 1]
    t = t_vals.reshape(r_cnt, 1)

    if axis == "Y":
        pts3d[..., 0] = u * bx
        pts3d[..., 1] = t * by
        pts3d[..., 2] = v * bz
    elif axis == "X":
        pts3d[..., 0] = (t - 0.5) * bx
        pts3d[..., 1] = (v + 0.5) * by
        pts3d[..., 2] = u * bz
    else:  # Z
        pts3d[..., 0] = u * bx
        pts3d[..., 1] = (v + 0.5) * by
        pts3d[..., 2] = (t - 0.5) * bz
    return pts3d


def write_quad_obj(
    out_path: Path,
    vertices: np.ndarray,
    quad_faces: np.ndarray,
    uvs: np.ndarray | None = None,
    *,
    cap_tris: np.ndarray | None = None,
) -> Path:
    """Write a native Wavefront ``.obj`` preserving 4-vertex quads and optional cap triangles."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["# Synapse SYN-RFC-0077 QuadLoft pure-quad mesh\n"]
    for v in vertices:
        lines.append(f"v {float(v[0]):.6f} {float(v[1]):.6f} {float(v[2]):.6f}\n")
    has_uvs = uvs is not None and len(uvs) == len(vertices)
    if has_uvs and uvs is not None:
        for uv in uvs:
            lines.append(f"vt {float(uv[0]):.6f} {float(uv[1]):.6f}\n")
        for q in quad_faces:
            a, b, c, d = int(q[0]) + 1, int(q[1]) + 1, int(q[2]) + 1, int(q[3]) + 1
            lines.append(f"f {a}/{a} {b}/{b} {c}/{c} {d}/{d}\n")
        if cap_tris is not None:
            for t in cap_tris:
                a, b, c = int(t[0]) + 1, int(t[1]) + 1, int(t[2]) + 1
                lines.append(f"f {a}/{a} {b}/{b} {c}/{c}\n")
    else:
        for q in quad_faces:
            a, b, c, d = int(q[0]) + 1, int(q[1]) + 1, int(q[2]) + 1, int(q[3]) + 1
            lines.append(f"f {a} {b} {c} {d}\n")
        if cap_tris is not None:
            for t in cap_tris:
                a, b, c = int(t[0]) + 1, int(t[1]) + 1, int(t[2]) + 1
                lines.append(f"f {a} {b} {c}\n")
    dest.write_text("".join(lines), encoding="utf-8")
    return dest


def loft_slice_stack_to_quad_mesh(
    stack: DecodedSliceStack,
    *,
    part_id: str,
    metric_bbox_m: tuple[float, float, float],
    config: QuadLoftConfig,
) -> QuadLoftResult:
    """Loft a single-axis Contact Sheet stack directly into a 100% pure-quad tubular mesh."""
    config.validate()
    k = config.ring_vertex_count
    valid_indices = [i for i in range(int(stack.masks.shape[0])) if bool(np.any(stack.masks[i]))]
    if len(valid_indices) < 2:
        raise QualityGateError(
            f"QuadLoft for '{part_id}' requires >= 2 non-empty cross-section slices.",
            agent_fix_hint="Ensure the Contact Sheet has at least 2 solid slice cells.",
        )

    key_rings = np.empty((len(valid_indices), k, 2), dtype=np.float64)
    key_t = np.empty((len(valid_indices),), dtype=np.float64)
    for out_i, src_i in enumerate(valid_indices):
        ring = extract_outer_contour_2d(stack.masks[src_i], num_samples=k)
        if out_i > 0:
            ring = _align_ring_min_twist(key_rings[out_i - 1], ring)
        key_rings[out_i] = ring
        key_t[out_i] = float(stack.t_values[src_i])

    # Monotone PCHIP longitudinal subdivision to num_rings
    t_dst = np.linspace(float(key_t[0]), float(key_t[-1]), config.num_rings, dtype=np.float64)
    interp_rings = interpolate_sdf_stack_pchip(
        key_t.astype(np.float32),
        key_rings.astype(np.float32),
        t_dst.astype(np.float32),
    ).astype(np.float64)

    pts3d = _embed_rings_3d(
        interp_rings,
        t_dst,
        axis=stack.axis if stack.axis in ("X", "Y", "Z") else "Y",  # type: ignore[arg-type]
        metric_bbox_m=metric_bbox_m,
    )
    r_cnt = config.num_rings
    verts_list: list[np.ndarray] = [pts3d.reshape(r_cnt * k, 3)]
    uv_u = np.tile(np.linspace(0.0, 1.0, k, endpoint=False), r_cnt)
    uv_v = np.repeat(np.linspace(0.0, 1.0, r_cnt), k)
    uvs_list: list[np.ndarray] = [np.stack([uv_u, uv_v], axis=1)]

    quads: list[tuple[int, int, int, int]] = []
    tris: list[tuple[int, int, int]] = []
    for r in range(r_cnt - 1):
        base0 = r * k
        base1 = (r + 1) * k
        for j in range(k):
            jn = (j + 1) % k
            v00 = base0 + j
            v01 = base0 + jn
            v11 = base1 + jn
            v10 = base1 + j
            quads.append((v00, v01, v11, v10))
            tris.append((v00, v01, v11))
            tris.append((v00, v11, v10))

    # Optional watertight caps (only when NOT open_boundary_ring)
    if config.cap_start:
        c_idx = r_cnt * k
        verts_list.append(np.mean(pts3d[0], axis=0, keepdims=True))
        uvs_list.append(np.array([[0.5, 0.0]], dtype=np.float64))
        for j in range(k):
            jn = (j + 1) % k
            tris.append((c_idx, jn, j))
    if config.cap_end:
        c_idx = sum(len(a) for a in verts_list)
        verts_list.append(np.mean(pts3d[-1], axis=0, keepdims=True))
        uvs_list.append(np.array([[0.5, 1.0]], dtype=np.float64))
        base_end = (r_cnt - 1) * k
        for j in range(k):
            jn = (j + 1) % k
            tris.append((c_idx, base_end + j, base_end + jn))

    verts_f32 = np.vstack(verts_list).astype(np.float32)
    uvs_f32 = np.vstack(uvs_list).astype(np.float32)
    quads_i32 = np.asarray(quads, dtype=np.int32)
    tris_i32 = np.asarray(tris, dtype=np.int32)
    normals_f32 = compute_normals(verts_f32, tris_i32).astype(np.float32)

    is_manifold = bool(validate_recon_mesh_manifold(verts_f32, tris_i32))
    open_loops = extract_open_boundary_loops(verts_f32, tris_i32)
    is_watertight = is_manifold and len(open_loops) == 0

    cap_tris_cnt = (k if config.cap_start else 0) + (k if config.cap_end else 0)
    total_polys = len(quads_i32) + cap_tris_cnt
    quad_ratio = len(quads_i32) / float(max(total_polys, 1))

    start_ring = tuple(range(k)) if not config.cap_start else ()
    end_ring = tuple(range((r_cnt - 1) * k, r_cnt * k)) if not config.cap_end else ()

    return QuadLoftResult(
        part_id=part_id,
        ring_vertex_count=k,
        num_rings=r_cnt,
        vertices=verts_f32,
        quad_faces=quads_i32,
        tri_faces=tris_i32,
        normals=normals_f32,
        uvs=uvs_f32,
        start_ring_indices=start_ring,
        end_ring_indices=end_ring,
        quad_ratio=quad_ratio,
        is_manifold=is_manifold,
        is_watertight=is_watertight,
        open_boundary_loops=open_loops,
    )


def loft_part_from_blueprint(
    part_path: Path,
    *,
    config: QuadLoftConfig | None = None,
    output_dir: Path | None = None,
) -> QuadLoftResult:
    """Validate a blueprint part and loft it into a native pure-quad mesh preserving sockets."""
    manifest, _ = load_part_manifest(part_path)
    # Derive ring_vertex_count & open caps automatically from declared sockets unless overridden
    open_sockets = [s for s in manifest.sockets if s.kind == "open_boundary_ring"]
    if config is None:
        ring_k = open_sockets[0].ring_vertex_count if open_sockets else 24
        keep_open = bool(open_sockets) or manifest.topology_policy == "open_surface_allowed"
        cfg = QuadLoftConfig(
            ring_vertex_count=ring_k,
            cap_start=not keep_open,
            cap_end=not keep_open,
        )
    else:
        cfg = config
    cfg.validate()

    val_report = validate_blueprint_part(
        part_path,
        max_view_drift=cfg.max_view_drift,
        max_slice_drift=cfg.max_slice_drift,
        enforce_resolution_tier=cfg.enforce_resolution_tier,
    )
    if not val_report.slice_stacks:
        raise ContractValidationError(
            f"QuadLoft requires at least one slice_sheet in '{manifest.part_id}'.",
            agent_fix_hint="Add a 4K Contact Sheet along the limb/tubular axis.",
        )

    primary = next(
        (s for s in val_report.slice_stacks if s.axis == manifest.local_axis),
        val_report.slice_stacks[0],
    )
    res = loft_slice_stack_to_quad_mesh(
        primary,
        part_id=manifest.part_id,
        metric_bbox_m=manifest.metric_bbox_m,
        config=cfg,
    )

    if output_dir is None:
        return res

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cap_tris_cnt = len(res.tri_faces) - 2 * len(res.quad_faces)
    cap_tris = res.tri_faces[-cap_tris_cnt:] if cap_tris_cnt > 0 else None
    obj_path = write_quad_obj(
        out_root / f"{manifest.part_id}_quad.obj",
        res.vertices,
        res.quad_faces,
        res.uvs,
        cap_tris=cap_tris,
    )
    glb_path = export_triangle_mesh_glb(
        out_root / f"{manifest.part_id}.glb",
        res.vertices,
        res.tri_faces,
        res.normals,
        name=manifest.part_id,
    )
    rep_path = out_root / f"{manifest.part_id}_quad_loft_report.json"
    final_res = QuadLoftResult(
        part_id=res.part_id,
        ring_vertex_count=res.ring_vertex_count,
        num_rings=res.num_rings,
        vertices=res.vertices,
        quad_faces=res.quad_faces,
        tri_faces=res.tri_faces,
        normals=res.normals,
        uvs=res.uvs,
        start_ring_indices=res.start_ring_indices,
        end_ring_indices=res.end_ring_indices,
        quad_ratio=res.quad_ratio,
        is_manifold=res.is_manifold,
        is_watertight=res.is_watertight,
        open_boundary_loops=res.open_boundary_loops,
        mesh_obj_path=obj_path,
        mesh_glb_path=glb_path,
        report_json_path=rep_path,
    )
    rep_path.write_text(json.dumps(final_res.to_summary_dict(), indent=2) + "\n", encoding="utf-8")
    return final_res


__all__ = [
    "QuadLoftConfig",
    "QuadLoftResult",
    "extract_outer_contour_2d",
    "loft_part_from_blueprint",
    "loft_slice_stack_to_quad_mesh",
    "write_quad_obj",
]
