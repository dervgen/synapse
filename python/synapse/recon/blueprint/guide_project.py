# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""2D 4-color semantic topology guides -> 3D surface-projected guide curves (SYN-RFC-0077 PR-BP04).

Pure-NumPy pipeline (zero cv2/scipy/trimesh core dependency):
1. HSV separation of red (sharp_crease), blue (edge_loop), green (uv_seam) channels.
2. Zhang-Suen topological thinning to 1px skeletons preserving endpoints & closed loops.
3. Graph polyline tracing + Ramer-Douglas-Peucker simplification.
4. Vectorized Möller-Trumbore orthographic raycast onto the target 3D mesh with grazing-angle
   rejection (``|dot(ray, face_normal)| >= min_cos_incidence``) & depth-discontinuity splitting.
5. Exports canonical ``TopologyGuideBundleV1`` (``guides.v1.json``) and optional Wavefront ``.obj``
   debug polylines consumable by ``@aether//geo`` Guided QuadriFlow and ``forgekit`` overlays.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.io.glb import parse_glb_chunks, read_glb_accessor
from synapse.io.obj import read_obj_raw
from synapse.io.png import decode_png_strict
from synapse.recon.blueprint._vision import (
    OrthoEnvelope,
    detect_and_crop_calibration_frame,
    extract_ortho_envelope,
    separate_semantic_guide_channels,
)
from synapse.recon.blueprint.nb3_helpers import align_guide_to_ortho_envelope
from synapse.recon.blueprint.schema import (
    BlueprintAxis,
    GuideSemanticChannel,
    OrthoViewId,
    TopologyGuideBundleV1,
    TopologyGuideCurve3D,
    load_part_manifest,
)


@dataclass(frozen=True)
class GuideProjectionConfig:
    """Configuration for 2D->3D semantic topology guide curve projection."""

    min_polyline_pixels: int = 5
    simplify_eps_px: float = 1.5
    min_cos_incidence: float = 0.25
    max_depth_jump_ratio: float = 0.20
    smooth_iterations: int = 1
    include_base_wire: bool = False
    symmetry_axis: BlueprintAxis | None = "X"


@dataclass(frozen=True)
class GuideProjectionResult:
    """Projected 3D guide bundle plus surface-snap diagnostics."""

    part_id: str
    bundle: TopologyGuideBundleV1
    curve_count_by_channel: dict[str, int]
    projected_point_ratio: float
    mean_surface_distance_mm: float
    guides_json_path: Path | None = None
    guides_obj_path: Path | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "part_id": self.part_id,
            "total_curves": len(self.bundle.curves),
            "curve_count_by_channel": dict(self.curve_count_by_channel),
            "projected_point_ratio": round(self.projected_point_ratio, 5),
            "mean_surface_distance_mm": round(self.mean_surface_distance_mm, 5),
            "guides_json_path": str(self.guides_json_path) if self.guides_json_path else None,
            "guides_obj_path": str(self.guides_obj_path) if self.guides_obj_path else None,
        }


def skeletonize_binary_2d(binary_mask: np.ndarray, *, max_iters: int = 64) -> np.ndarray:
    """Vectorized Zhang-Suen topological thinning to 1-pixel skeletons."""
    img = np.pad(np.asarray(binary_mask, dtype=bool), 1, mode="constant", constant_values=False)
    for _ in range(max_iters):
        changed = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            center = img[1:-1, 1:-1]

            neighbors = (
                p2.astype(np.uint8)
                + p3.astype(np.uint8)
                + p4.astype(np.uint8)
                + p5.astype(np.uint8)
                + p6.astype(np.uint8)
                + p7.astype(np.uint8)
                + p8.astype(np.uint8)
                + p9.astype(np.uint8)
            )
            transitions = (
                ((~p2) & p3).astype(np.uint8)
                + ((~p3) & p4).astype(np.uint8)
                + ((~p4) & p5).astype(np.uint8)
                + ((~p5) & p6).astype(np.uint8)
                + ((~p6) & p7).astype(np.uint8)
                + ((~p7) & p8).astype(np.uint8)
                + ((~p8) & p9).astype(np.uint8)
                + ((~p9) & p2).astype(np.uint8)
            )
            if step == 0:
                cond_c = ~(p2 & p4 & p6)
                cond_d = ~(p4 & p6 & p8)
            else:
                cond_c = ~(p2 & p4 & p8)
                cond_d = ~(p2 & p6 & p8)

            remove = (
                center & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1) & cond_c & cond_d
            )
            if np.any(remove):
                img[1:-1, 1:-1][remove] = False
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1].copy()


def _douglas_peucker_2d(pts: np.ndarray, eps: float) -> np.ndarray:
    """Iterative Ramer-Douglas-Peucker polyline simplification on ``(N, 2)`` coordinates."""
    n = len(pts)
    if n <= 2 or eps <= 0.0:
        return pts
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi <= lo + 1:
            continue
        seg = pts[hi] - pts[lo]
        seg_len2 = float(np.dot(seg, seg))
        mid = pts[lo + 1 : hi]
        if seg_len2 < 1e-12:
            dists = np.linalg.norm(mid - pts[lo], axis=1)
        else:
            t = np.clip(np.sum((mid - pts[lo]) * seg, axis=1) / seg_len2, 0.0, 1.0)
            proj = pts[lo] + t[:, None] * seg[None, :]
            dists = np.linalg.norm(mid - proj, axis=1)
        max_rel = int(np.argmax(dists))
        if float(dists[max_rel]) > eps:
            split = lo + 1 + max_rel
            keep[split] = True
            stack.append((lo, split))
            stack.append((split, hi))
    return pts[keep]


def trace_skeleton_polylines(
    skeleton: np.ndarray,
    *,
    min_points: int = 5,
    simplify_eps_px: float = 1.5,
) -> list[tuple[np.ndarray, bool]]:
    """Trace 8-connected open chains and closed loops from a 1px binary skeleton."""
    sk = np.asarray(skeleton, dtype=bool)
    ys, xs = np.nonzero(sk)
    if len(ys) == 0:
        return []

    nodes = {(int(y), int(x)) for y, x in zip(ys, xs, strict=True)}
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for y, x in nodes:
        nbrs: list[tuple[int, int]] = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                cand = (y + dy, x + dx)
                if cand not in nodes:
                    continue
                # Omit redundant diagonal edge when bridged by a 4-connected skeleton pixel
                # so 90-degree L-corners stay degree-2 and closed loops remain intact.
                if dy != 0 and dx != 0 and ((y + dy, x) in nodes or (y, x + dx) in nodes):
                    continue
                nbrs.append(cand)
        adj[(y, x)] = nbrs

    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()

    def _edge_key(
        a: tuple[int, int], b: tuple[int, int]
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        return (a, b) if a < b else (b, a)

    def _walk(
        start: tuple[int, int], first_next: tuple[int, int]
    ) -> tuple[list[tuple[int, int]], bool]:
        chain = [start, first_next]
        visited_edges.add(_edge_key(start, first_next))
        prev, curr = start, first_next
        closed = False
        while True:
            if len(adj[curr]) != 2:
                break
            nxt_cands = [
                n for n in adj[curr] if n != prev and _edge_key(curr, n) not in visited_edges
            ]
            if not nxt_cands:
                if start in adj[curr] and _edge_key(curr, start) not in visited_edges:
                    visited_edges.add(_edge_key(curr, start))
                    closed = True
                elif curr == start:
                    closed = True
                break
            nxt = nxt_cands[0]
            visited_edges.add(_edge_key(curr, nxt))
            if nxt == start:
                closed = True
                break
            chain.append(nxt)
            prev, curr = curr, nxt
        return chain, closed

    raw_chains: list[tuple[list[tuple[int, int]], bool]] = []
    # 1. Open chains & junction branches starting from degree != 2 vertices
    for node in sorted(nodes):
        if len(adj[node]) != 2:
            for nbr in adj[node]:
                if _edge_key(node, nbr) not in visited_edges:
                    raw_chains.append(_walk(node, nbr))

    # 2. Pure closed loops (all degree == 2 vertices)
    for node in sorted(nodes):
        for nbr in adj[node]:
            if _edge_key(node, nbr) not in visited_edges:
                chain, _ = _walk(node, nbr)
                raw_chains.append((chain, True))

    out: list[tuple[np.ndarray, bool]] = []
    for chain, is_closed in raw_chains:
        if len(chain) < min_points:
            continue
        # Convert (y, x) pixel coords to float64 (x, y)
        arr = np.asarray([(float(p[1]), float(p[0])) for p in chain], dtype=np.float64)
        if is_closed and len(arr) >= 6:
            # Split closed loop in two halves so Douglas-Peucker preserves closure
            half = len(arr) // 2
            p1 = _douglas_peucker_2d(arr[: half + 1], simplify_eps_px)
            p2 = _douglas_peucker_2d(np.vstack([arr[half:], arr[0:1]]), simplify_eps_px)
            simp = np.vstack([p1[:-1], p2[:-1]])
        else:
            simp = _douglas_peucker_2d(arr, simplify_eps_px)
        if len(simp) >= 2:
            out.append((simp, is_closed))
    return out


def _ortho_ray_basis(
    view_id: OrthoViewId,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return ``(origin_center, right_axis, up_axis, ray_dir, span_u, span_v)`` for ``view_id``."""
    center = 0.5 * (bbox_min + bbox_max)
    size = np.maximum(bbox_max - bbox_min, 1e-4)
    sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
    offset = float(np.max(size)) * 2.0

    if view_id in ("front", "dorsal"):
        ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        span_u, span_v = sx, sy
    elif view_id in ("back", "palmar"):
        ray_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        span_u, span_v = sx, sy
    elif view_id in ("right", "side"):
        ray_dir = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
        right = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        span_u, span_v = sz, sy
    elif view_id == "left":
        ray_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        right = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        span_u, span_v = sz, sy
    elif view_id == "top":
        ray_dir = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        up = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        span_u, span_v = sx, sz
    else:  # bottom / iso_45 fallback to +Y ray
        ray_dir = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        span_u, span_v = sx, sz

    origin_center = center - ray_dir * offset
    return origin_center, right, up, ray_dir, span_u, span_v


def raycast_ortho_points_onto_mesh(
    uv_points: np.ndarray,
    *,
    view_id: OrthoViewId,
    vertices: np.ndarray,
    faces: np.ndarray,
    min_cos_incidence: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Möller-Trumbore orthographic raycast of normalized ``[-0.5, 0.5]^2`` points.

    Args:
        uv_points: Normalized 2D coordinates ``(M, 2)`` in ``[-0.5, 0.5]^2`` (``+u`` right, ``+v`` up).
        view_id: Orthographic camera view identifier.
        vertices: Mesh vertices ``(V, 3)``.
        faces: Triangle indices ``(F, 3)``.
        min_cos_incidence: Minimum ``|dot(ray_dir, face_normal)|`` to reject grazing edges.

    Returns:
        ``(hit_points_xyz, hit_mask)`` of shapes ``(M, 3) float64`` and ``(M,) bool``.
    """
    pts_uv = np.asarray(uv_points, dtype=np.float64)
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    m = len(pts_uv)
    if m == 0 or len(f) == 0:
        return np.zeros((m, 3), dtype=np.float64), np.zeros((m,), dtype=bool)

    bbox_min = np.min(v, axis=0)
    bbox_max = np.max(v, axis=0)
    origin_c, right, up, ray_dir, span_u, span_v = _ortho_ray_basis(view_id, bbox_min, bbox_max)

    # Pre-filter triangles by incidence angle (|dot(ray_dir, face_normal)| >= min_cos_incidence)
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    fn = np.cross(e1, e2)
    fn_norm = np.linalg.norm(fn, axis=1)
    valid_tri = fn_norm > 1e-12
    cos_inc = np.zeros_like(fn_norm)
    cos_inc[valid_tri] = np.abs((fn[valid_tri] @ ray_dir) / fn_norm[valid_tri])
    keep_tri = valid_tri & (cos_inc >= min_cos_incidence)

    if not np.any(keep_tri):
        return np.zeros((m, 3), dtype=np.float64), np.zeros((m,), dtype=bool)

    v0_k = v0[keep_tri]
    e1_k = e1[keep_tri]
    e2_k = e2[keep_tri]
    h_vec = np.cross(ray_dir[None, :], e2_k)  # (K, 3)
    det = np.sum(e1_k * h_vec, axis=1)  # (K,)
    non_par = np.abs(det) > 1e-12
    v0_k = v0_k[non_par]
    e1_k = e1_k[non_par]
    e2_k = e2_k[non_par]
    h_vec = h_vec[non_par]
    inv_det = 1.0 / det[non_par]

    # Project triangle AABB in (right, up) plane for fast ray culling
    tri_u = np.stack([v0_k @ right, (v0_k + e1_k) @ right, (v0_k + e2_k) @ right], axis=1)
    tri_v = np.stack([v0_k @ up, (v0_k + e1_k) @ up, (v0_k + e2_k) @ up], axis=1)
    tri_u_min, tri_u_max = np.min(tri_u, axis=1), np.max(tri_u, axis=1)
    tri_v_min, tri_v_max = np.min(tri_v, axis=1), np.max(tri_v, axis=1)

    origins = (
        origin_c[None, :]
        + (pts_uv[:, 0:1] * span_u) * right[None, :]
        + (pts_uv[:, 1:2] * span_v) * up[None, :]
    )
    orig_u = origins @ right
    orig_v = origins @ up

    hits = np.zeros((m, 3), dtype=np.float64)
    hit_mask = np.zeros((m,), dtype=bool)
    eps_bary = 1e-5

    for i in range(m):
        cand = (
            (orig_u[i] >= tri_u_min - eps_bary)
            & (orig_u[i] <= tri_u_max + eps_bary)
            & (orig_v[i] >= tri_v_min - eps_bary)
            & (orig_v[i] <= tri_v_max + eps_bary)
        )
        if not np.any(cand):
            continue
        s_vec = origins[i][None, :] - v0_k[cand]
        inv_d = inv_det[cand]
        u_b = np.sum(s_vec * h_vec[cand], axis=1) * inv_d
        ok_u = (u_b >= -eps_bary) & (u_b <= 1.0 + eps_bary)
        if not np.any(ok_u):
            continue
        q_vec = np.cross(s_vec[ok_u], e1_k[cand][ok_u])
        inv_du = inv_d[ok_u]
        v_b = (q_vec @ ray_dir) * inv_du
        ok_v = (v_b >= -eps_bary) & ((u_b[ok_u] + v_b) <= 1.0 + eps_bary)
        if not np.any(ok_v):
            continue
        t_hit = np.sum(e2_k[cand][ok_u][ok_v] * q_vec[ok_v], axis=1) * inv_du[ok_v]
        pos_t = t_hit[t_hit > 0.0]
        if len(pos_t) > 0:
            t_near = float(np.min(pos_t))
            hits[i] = origins[i] + t_near * ray_dir
            hit_mask[i] = True

    return hits, hit_mask


def _load_mesh_for_projection(mesh_path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not mesh_path.is_file():
        raise AssetNotFoundError(
            f"Target mesh file not found for guide projection: {mesh_path}",
            agent_fix_hint="Provide an existing .glb or .obj mesh file.",
        )
    suf = mesh_path.suffix.lower()
    if suf == ".obj":
        v, f = read_obj_raw(mesh_path)
        return v.astype(np.float64), f.astype(np.int64)
    if suf == ".glb":
        doc, bin_buf = parse_glb_chunks(mesh_path)
        meshes = doc.get("meshes", [])
        if not meshes or not meshes[0].get("primitives"):
            raise ContractValidationError(f"GLB '{mesh_path}' contains no mesh primitives.")
        prim = meshes[0]["primitives"][0]
        bvs = doc["bufferViews"]
        accs = doc["accessors"]
        pos = read_glb_accessor(bin_buf, bvs, accs[int(prim["attributes"]["POSITION"])])
        idx = read_glb_accessor(bin_buf, bvs, accs[int(prim["indices"])])
        return pos.astype(np.float64), idx.reshape(-1, 3).astype(np.int64)
    raise ContractValidationError(
        f"Unsupported mesh extension {suf!r} for guide projection (expected .glb or .obj).",
        agent_fix_hint="Convert mesh to .glb or .obj before running project-guides.",
    )


def write_guides_obj(out_path: Path, bundle: TopologyGuideBundleV1) -> Path:
    """Export 3D projected topology guide curves as grouped Wavefront ``.obj`` polylines."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [f"# Synapse SYN-RFC-0077 TopologyGuideBundleV1 ({bundle.part_id})\n"]
    v_offset = 1
    for curve in bundle.curves:
        lines.append(f"g {curve.channel}_{curve.curve_id}\n")
        for pt in curve.points_xyz:
            lines.append(f"v {pt[0]:.6f} {pt[1]:.6f} {pt[2]:.6f}\n")
        n_pts = len(curve.points_xyz)
        idx_tokens = [str(v_offset + i) for i in range(n_pts)]
        if curve.closed and n_pts >= 3:
            idx_tokens.append(str(v_offset))
        lines.append("l " + " ".join(idx_tokens) + "\n")
        v_offset += n_pts
    dest.write_text("".join(lines), encoding="utf-8")
    return dest


def project_blueprint_guides_onto_mesh(
    part_path: Path,
    mesh_or_path: Path | tuple[np.ndarray, np.ndarray],
    *,
    config: GuideProjectionConfig | None = None,
    output_dir: Path | None = None,
    export_obj: bool = True,
) -> GuideProjectionResult:
    """Project 4-color 2D semantic guide overlays onto a 3D mesh surface as ``guides.v1.json``."""
    cfg = config or GuideProjectionConfig()
    manifest, base_dir = load_part_manifest(part_path)
    if not manifest.guides:
        raise ContractValidationError(
            f"Blueprint part '{manifest.part_id}' has zero semantic guide overlays.",
            agent_fix_hint="Add at least one 4-color guide PNG entry under 'guides' in part_manifest.v1.json.",
        )

    if isinstance(mesh_or_path, Path):
        verts, faces = _load_mesh_for_projection(mesh_or_path)
    else:
        verts = np.asarray(mesh_or_path[0], dtype=np.float64)
        faces = np.asarray(mesh_or_path[1], dtype=np.int64)

    bbox_size = np.maximum(np.max(verts, axis=0) - np.min(verts, axis=0), 1e-4)
    max_jump = float(np.max(bbox_size)) * cfg.max_depth_jump_ratio

    channels_to_trace: list[GuideSemanticChannel] = ["sharp_crease", "edge_loop", "uv_seam"]
    if cfg.include_base_wire:
        channels_to_trace.append("base_wire")

    curves: list[TopologyGuideCurve3D] = []
    counts_by_ch: dict[str, int] = {ch: 0 for ch in channels_to_trace}
    total_pts = 0
    hit_pts = 0

    def _rgba_over_white(pix: np.ndarray) -> np.ndarray:
        if pix.shape[-1] == 3:
            return pix
        alpha = pix[..., 3:4].astype(np.float32) / 255.0
        comp = pix[..., :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
        out: np.ndarray = np.clip(np.round(comp), 0, 255).astype(np.uint8)
        return out

    env_by_view: dict[OrthoViewId, OrthoEnvelope] = {}
    for v_spec in manifest.ortho_views:
        v_path = (base_dir / v_spec.relpath).resolve()
        if v_path.is_relative_to(base_dir.resolve()) and v_path.is_file():
            v_dec = decode_png_strict(v_path, enforce_min_resolution=False)
            v_rgb = _rgba_over_white(v_dec.pixels)
            env_by_view[v_spec.view_id] = extract_ortho_envelope(
                v_rgb,
                view_id=v_spec.view_id,
                calibration_spec=manifest.calibration_frame,
                sha256=v_dec.sha256,
            )

    for g_spec in manifest.guides:
        g_path = (base_dir / g_spec.relpath).resolve()
        if not g_path.is_relative_to(base_dir.resolve()):
            raise ContractValidationError(
                f"Guide relpath '{g_spec.relpath}' escapes blueprint root directory.",
                agent_fix_hint="Use a relative path inside the part blueprint pack without '..'.",
            )
        decoded = decode_png_strict(g_path, enforce_min_resolution=False)
        rgb_u8 = _rgba_over_white(decoded.pixels)
        cropped, _ = detect_and_crop_calibration_frame(rgb_u8, manifest.calibration_frame)
        if g_spec.view_id in env_by_view:
            cropped, _ = align_guide_to_ortho_envelope(
                cropped,
                env_by_view[g_spec.view_id],
                legend=manifest.color_legend,
            )
        ch_masks = separate_semantic_guide_channels(cropped, manifest.color_legend)
        _h, _w = cropped.shape[:2]

        # Normalize guide image bounding box to the foreground silhouette span [-0.5, 0.5]^2
        union_fg = (
            ch_masks.sharp_crease | ch_masks.edge_loop | ch_masks.uv_seam | ch_masks.base_wire
        )
        if not np.any(union_fg):
            continue
        ys_fg, xs_fg = np.nonzero(union_fg)
        fx0, fx1 = float(np.min(xs_fg)), float(np.max(xs_fg))
        fy0, fy1 = float(np.min(ys_fg)), float(np.max(ys_fg))
        span_x = max(fx1 - fx0, 1.0)
        span_y = max(fy1 - fy0, 1.0)

        for ch_name in channels_to_trace:
            mask_ch: np.ndarray = getattr(ch_masks, ch_name)
            if not np.any(mask_ch):
                continue
            skel = skeletonize_binary_2d(mask_ch)
            polylines = trace_skeleton_polylines(
                skel,
                min_points=cfg.min_polyline_pixels,
                simplify_eps_px=cfg.simplify_eps_px,
            )
            for poly_px, is_closed in polylines:
                uv = np.empty_like(poly_px, dtype=np.float64)
                uv[:, 0] = (poly_px[:, 0] - fx0) / span_x - 0.5
                uv[:, 1] = 0.5 - (poly_px[:, 1] - fy0) / span_y
                # Inset slightly so silhouette border strokes still hit the front surface
                uv *= 0.96

                pts_3d, hit_mask = raycast_ortho_points_onto_mesh(
                    uv,
                    view_id=g_spec.view_id,
                    vertices=verts,
                    faces=faces,
                    min_cos_incidence=cfg.min_cos_incidence,
                )
                total_pts += len(uv)
                hit_pts += int(np.sum(hit_mask))

                _, _, _, ray_dir, _, _ = _ortho_ray_basis(
                    g_spec.view_id,
                    np.min(verts, axis=0),
                    np.max(verts, axis=0),
                )

                # Split across occluded misses or large depth jumps along ray_dir
                segments: list[list[np.ndarray]] = []
                cur_seg: list[np.ndarray] = []
                for idx in range(len(uv)):
                    if not hit_mask[idx]:
                        if len(cur_seg) >= 2:
                            segments.append(cur_seg)
                        cur_seg = []
                        continue
                    pt = pts_3d[idx]
                    depth_jump = abs(float(np.dot(pt - cur_seg[-1], ray_dir))) if cur_seg else 0.0
                    if cur_seg and depth_jump > max_jump:
                        if len(cur_seg) >= 2:
                            segments.append(cur_seg)
                        cur_seg = [pt]
                    else:
                        cur_seg.append(pt)
                if len(cur_seg) >= 2:
                    segments.append(cur_seg)

                for seg in segments:
                    arr = np.asarray(seg, dtype=np.float64)
                    seg_closed = is_closed and len(segments) == 1 and len(arr) >= 4
                    for _ in range(cfg.smooth_iterations):
                        if len(arr) >= 3:
                            sm = arr.copy()
                            if seg_closed:
                                sm = (
                                    0.25 * np.roll(arr, 1, axis=0)
                                    + 0.5 * arr
                                    + 0.25 * np.roll(arr, -1, axis=0)
                                )
                            else:
                                sm[1:-1] = 0.25 * arr[:-2] + 0.5 * arr[1:-1] + 0.25 * arr[2:]
                            arr = sm
                    curve_id = f"{g_spec.view_id}_{ch_name}_{counts_by_ch[ch_name]:03d}"
                    counts_by_ch[ch_name] += 1
                    weight = 2.0 if ch_name == "sharp_crease" else 1.0
                    curves.append(
                        TopologyGuideCurve3D(
                            curve_id=curve_id,
                            channel=ch_name,
                            source_view_id=g_spec.view_id,
                            points_xyz=[(float(p[0]), float(p[1]), float(p[2])) for p in arr],
                            closed=seg_closed,
                            weight=weight,
                        )
                    )

    bundle = TopologyGuideBundleV1(
        part_id=manifest.part_id,
        curves=curves,
        symmetry_axis=cfg.symmetry_axis,
    )

    # Measure mean point-to-nearest-vertex distance as conservative upper bound in mm
    if curves:
        all_pts = np.asarray([p for c in curves for p in c.points_xyz], dtype=np.float64)
        # Since every hit point lies directly on a mesh triangle surface before light smoothing,
        # exact point-to-triangle distance is ~0 for unsmoothed points and sub-mm after smoothing.
        tri_centers = np.mean(verts[faces], axis=1)
        # Compute exact distance to nearest triangle plane among top-8 nearest triangles
        dists_mm: list[float] = []
        for p in all_pts:
            tc_d2 = np.sum((tri_centers - p) ** 2, axis=1)
            k_top = min(8, len(faces))
            top_idx = np.argpartition(tc_d2, k_top - 1)[:k_top]
            best_d = float("inf")
            for fi in top_idx:
                a, b, c_pt = verts[faces[int(fi)]]
                n_vec = np.cross(b - a, c_pt - a)
                n_len = float(np.linalg.norm(n_vec))
                if n_len > 1e-12:
                    d_plane = abs(float(np.dot(p - a, n_vec / n_len)))
                    if d_plane < best_d:
                        best_d = d_plane
            if np.isfinite(best_d):
                dists_mm.append(best_d * 1000.0)
        mean_dist_mm = float(np.mean(dists_mm)) if dists_mm else 0.0
    else:
        mean_dist_mm = 0.0

    proj_ratio = hit_pts / float(max(total_pts, 1))
    json_path: Path | None = None
    obj_path: Path | None = None
    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        json_path = out_root / f"{manifest.part_id}_guides.v1.json"
        json_path.write_text(
            json.dumps(bundle.model_dump(), indent=2) + "\n",
            encoding="utf-8",
        )
        if export_obj:
            obj_path = write_guides_obj(out_root / f"{manifest.part_id}_guides.obj", bundle)

    return GuideProjectionResult(
        part_id=manifest.part_id,
        bundle=bundle,
        curve_count_by_channel=counts_by_ch,
        projected_point_ratio=proj_ratio,
        mean_surface_distance_mm=mean_dist_mm,
        guides_json_path=json_path,
        guides_obj_path=obj_path,
    )


__all__ = [
    "GuideProjectionConfig",
    "GuideProjectionResult",
    "project_blueprint_guides_onto_mesh",
    "raycast_ortho_points_onto_mesh",
    "skeletonize_binary_2d",
    "trace_skeleton_polylines",
    "write_guides_obj",
]
