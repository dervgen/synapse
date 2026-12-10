# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Deterministic 3D geometry operator evaluators for WGP-Geo v1.0 (SYN-RFC-0078).

Every evaluator produces bit-deterministic ``(vertices, faces, open_boundary_loops)``
in Y-Up right-handed meter coordinates with outward counter-clockwise triangle winding:
  - ``eval_prim_op``: closed 2-manifold box, cylinder, sphere, cone, capsule, torus.
  - ``eval_revolve_op``: solid of revolution supporting hollow cavities & welded axis poles.
  - ``eval_extrude_op``: 2D polygon + inner holes (bridge-cut + ear-clipping) axial extrusion.
  - ``eval_quad_loft_op``: 3D spine parallel-transport pure-quad sweep with open socket rings.
  - ``eval_boolean_op``: deterministic volumetric SDF CSG & smooth-union marching cubes.
  - ``eval_modifier_op``: mirror (winding-preserving), linear/circular arrays, and shell solidify.
  - ``eval_template_prior_op`` / ``eval_field_leaf_op``: anatomical priors & SYN-RFC-0077 leaves.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from synapse.bridge.aether_geo_worker_client import AetherGeoWorkerClient
from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
    NotImplementedStageError,
)
from synapse.recon.blueprint._sdf_math import OpenBoundaryLoop, extract_open_boundary_loops
from synapse.recon.blueprint.schema import BlueprintAxis
from synapse.recon.domains.geometry_ops import compute_signed_distances_to_proxy
from synapse.recon.multiview import _marching_cubes
from synapse.recon.wgp_geo._operators_modifiers import (
    _mirror_axis,
    eval_field_leaf_op,
)
from synapse.recon.wgp_geo._operators_modifiers import (
    eval_modifier_op as _eval_modifier_op_impl,
)
from synapse.recon.wgp_geo._operators_modifiers import (
    eval_template_prior_op as _eval_template_prior_op_impl,
)
from synapse.recon.wgp_geo._poly2d import (
    apply_quat_and_offset,
    ear_clip_triangulate,
    eval_prim_analytic_sdf,
    merge_holes_into_simple_polygon,
    polygon_signed_area_2d,
)
from synapse.recon.wgp_geo._poly2d import (
    weld_close_vertices as _weld_close_vertices,
)
from synapse.recon.wgp_geo.schema import (
    BooleanOp,
    ExtrudeOp,
    GeoOperator,
    ModifierOp,
    PrimOp,
    QuadLoftOp,
    RevolveOp,
    TemplatePriorOp,
)


def _permute_from_y_axis(vertices: np.ndarray, axis: BlueprintAxis) -> np.ndarray:
    """Map canonical Y-axis aligned coordinates ``(x, y_up, z)`` onto target principal axis."""
    if axis == "Y":
        return vertices
    v = vertices.copy()
    if axis == "X":
        # +Y becomes +X; preserve right-handed orientation: (x, y, z) -> (y, -x, z)
        out = np.stack([v[:, 1], -v[:, 0], v[:, 2]], axis=1)
        return out
    # axis == "Z": (x, y, z) -> (x, -z, y)
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)


def eval_prim_op(
    op: PrimOp,
    params: dict[str, float],
    *,
    worker_client: AetherGeoWorkerClient | None = None,
    strict_native: bool = False,
    native_ops_used: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[OpenBoundaryLoop]]:
    """Generate a closed 2-manifold primitive triangle mesh."""
    sx, sy, sz = (float(x) for x in op.size_m)
    radius = float(params.get(op.param_bindings.get("radius_m", ""), op.radius_m))
    minor_r = float(params.get(op.param_bindings.get("minor_radius_m", ""), op.minor_radius_m))
    height = float(params.get(op.param_bindings.get("height_m", ""), op.height_m))
    if "size_x_m" in op.param_bindings:
        sx = float(params.get(op.param_bindings["size_x_m"], sx))
    if "size_y_m" in op.param_bindings:
        sy = float(params.get(op.param_bindings["size_y_m"], sy))
    if "size_z_m" in op.param_bindings:
        sz = float(params.get(op.param_bindings["size_z_m"], sz))

    seg = int(op.radial_segments)
    rings = int(op.rings)

    if op.kind == "box":
        hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
        verts = np.array(
            [
                [-hx, -hy, -hz],
                [hx, -hy, -hz],
                [hx, hy, -hz],
                [-hx, hy, -hz],
                [-hx, -hy, hz],
                [hx, -hy, hz],
                [hx, hy, hz],
                [-hx, hy, hz],
            ],
            dtype=np.float32,
        )
        tris = np.array(
            [
                [4, 5, 6],
                [4, 6, 7],
                [1, 0, 3],
                [1, 3, 2],
                [5, 1, 2],
                [5, 2, 6],
                [0, 4, 7],
                [0, 7, 3],
                [7, 6, 2],
                [7, 2, 3],
                [0, 1, 5],
                [0, 5, 4],
            ],
            dtype=np.int32,
        )
        return verts, tris, []

    if op.kind == "cylinder":
        prof = [
            (0.0, -0.5 * height),
            (radius, -0.5 * height),
            (radius, 0.5 * height),
            (0.0, 0.5 * height),
        ]
        return eval_revolve_op(
            RevolveOp(profile_rz=prof, radial_segments=seg),
            params,
            worker_client=worker_client,
            strict_native=strict_native,
            native_ops_used=native_ops_used,
        )

    if op.kind == "cone":
        prof = [(0.0, -0.5 * height), (radius, -0.5 * height), (0.0, 0.5 * height)]
        return eval_revolve_op(
            RevolveOp(profile_rz=prof, radial_segments=seg),
            params,
            worker_client=worker_client,
            strict_native=strict_native,
            native_ops_used=native_ops_used,
        )

    if op.kind == "sphere":
        prof_s: list[tuple[float, float]] = []
        for i in range(rings + 1):
            phi = -0.5 * math.pi + math.pi * (i / rings)
            r = max(0.0, radius * math.cos(phi))
            if i in {0, rings}:
                r = 0.0
            prof_s.append((r, radius * math.sin(phi)))
        return eval_revolve_op(
            RevolveOp(profile_rz=prof_s, radial_segments=seg),
            params,
            worker_client=worker_client,
            strict_native=strict_native,
            native_ops_used=native_ops_used,
        )

    if op.kind == "capsule":
        prof_c: list[tuple[float, float]] = []
        half_h = 0.5 * height
        half_rings = max(2, rings // 2)
        for i in range(half_rings + 1):
            phi = -0.5 * math.pi + 0.5 * math.pi * (i / half_rings)
            r = 0.0 if i == 0 else max(0.0, radius * math.cos(phi))
            prof_c.append((r, -half_h + radius * math.sin(phi)))
        for i in range(half_rings + 1):
            phi = 0.5 * math.pi * (i / half_rings)
            r = 0.0 if i == half_rings else max(0.0, radius * math.cos(phi))
            prof_c.append((r, half_h + radius * math.sin(phi)))
        return eval_revolve_op(
            RevolveOp(profile_rz=prof_c, radial_segments=seg),
            params,
            worker_client=worker_client,
            strict_native=strict_native,
            native_ops_used=native_ops_used,
        )

    # torus
    verts_list: list[tuple[float, float, float]] = []
    tris_list: list[tuple[int, int, int]] = []
    for i in range(seg):
        theta = 2.0 * math.pi * (i / seg)
        ct, st = math.cos(theta), math.sin(theta)
        for j in range(rings):
            psi = 2.0 * math.pi * (j / rings)
            rc = radius + minor_r * math.cos(psi)
            verts_list.append((rc * ct, minor_r * math.sin(psi), -rc * st))
    for i in range(seg):
        ni = (i + 1) % seg
        for j in range(rings):
            nj = (j + 1) % rings
            a, b = i * rings + j, ni * rings + j
            c, d = ni * rings + nj, i * rings + nj
            tris_list.append((a, b, c))
            tris_list.append((a, c, d))
    return np.array(verts_list, dtype=np.float32), np.array(tris_list, dtype=np.int32), []


def _signed_profile_area_rz(pts: list[tuple[float, float]]) -> float:
    area = 0.0
    n = len(pts)
    for i in range(n):
        r0, y0 = pts[i]
        r1, y1 = pts[(i + 1) % n]
        area += (r0 * y1) - (r1 * y0)
    return 0.5 * area


def eval_revolve_op(
    op: RevolveOp,
    params: dict[str, float],
    *,
    worker_client: AetherGeoWorkerClient | None = None,
    strict_native: bool = False,
    native_ops_used: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[OpenBoundaryLoop]]:
    """Generate a closed 2-manifold solid of revolution (including hollow inner cavities)."""
    r_scale = float(params.get(op.radial_scale_param, 1.0)) if op.radial_scale_param else 1.0
    h_scale = float(params.get(op.height_scale_param, 1.0)) if op.height_scale_param else 1.0
    pts = [(max(0.0, float(r) * r_scale), float(h) * h_scale) for r, h in op.profile_rz]

    if worker_client is not None:
        try:
            fmesh = worker_client.profile_sweep(
                mode="revolve",
                params_payload={
                    "axis": op.axis,
                    "angle_deg": float(op.angle_deg),
                    "radial_segments": int(op.radial_segments),
                    "min_wall_mm": float(op.min_wall_mm),
                    "profile_rz": [[r, y] for r, y in pts],
                },
            )
            if native_ops_used is not None:
                native_ops_used.append("revolve:aether_geo_worker")
            v_nat = fmesh.vertices.astype(np.float32)
            f_nat = fmesh.faces.astype(np.int32)
            return v_nat, f_nat, extract_open_boundary_loops(v_nat, f_nat)
        except (BackendUnavailableError, ContractValidationError) as exc:
            if strict_native:
                raise NotImplementedStageError(
                    f"NEG-BP04: native aether_geo_worker revolve failed/unavailable: {exc}",
                    agent_fix_hint="Build @aether//tools:aether_geo_worker or disable strict_native.",
                ) from exc

    # Ensure consistent counter-clockwise half-profile orientation so outward normals point out
    if _signed_profile_area_rz(pts) < 0.0:
        pts = list(reversed(pts))

    # Subdivide long off-axis wall segments for uniform quad aspect ratios & smooth SDF sampling
    subdiv_pts: list[tuple[float, float]] = []
    for idx in range(len(pts)):
        r0, y0 = pts[idx]
        subdiv_pts.append((r0, y0))
        if idx + 1 < len(pts):
            r1, y1 = pts[idx + 1]
            seg_len = math.hypot(r1 - r0, y1 - y0)
            if r0 > 1e-7 and r1 > 1e-7 and seg_len > 0.020:
                steps = min(16, math.ceil(seg_len / 0.020))
                for s_i in range(1, steps):
                    t = s_i / steps
                    subdiv_pts.append((r0 + (r1 - r0) * t, y0 + (y1 - y0) * t))
    pts = subdiv_pts

    seg = int(op.radial_segments)
    full_circle = abs(float(op.angle_deg) - 360.0) <= 1e-4
    n_theta = seg if full_circle else seg + 1
    max_rad = math.radians(float(op.angle_deg))

    verts: list[tuple[float, float, float]] = []
    ring_indices: list[list[int]] = []

    for r, y in pts:
        if r <= 1e-7 and full_circle:
            pole_idx = len(verts)
            verts.append((0.0, y, 0.0))
            ring_indices.append([pole_idx] * n_theta)
        else:
            row: list[int] = []
            for k in range(n_theta):
                theta = max_rad * (k / seg)
                row.append(len(verts))
                verts.append((r * math.cos(theta), y, -r * math.sin(theta)))
            ring_indices.append(row)

    n_pts = len(pts)
    close_profile = full_circle and not (pts[0][0] <= 1e-7 and pts[-1][0] <= 1e-7)
    seg_pairs = [(i, i + 1) for i in range(n_pts - 1)]
    if close_profile:
        seg_pairs.append((n_pts - 1, 0))

    tris: list[tuple[int, int, int]] = []
    k_limit = seg
    for i0, i1 in seg_pairs:
        row0, row1 = ring_indices[i0], ring_indices[i1]
        pole0 = len(set(row0)) == 1
        pole1 = len(set(row1)) == 1
        if pole0 and pole1:
            continue
        for k in range(k_limit):
            nk = (k + 1) % n_theta
            a, b = row0[k], row0[nk]
            c, d = row1[nk], row1[k]
            if pole0:
                tris.append((a, c, d))
            elif pole1:
                tris.append((a, b, d))
            else:
                tris.append((a, b, c))
                tris.append((a, c, d))

    v_arr = _permute_from_y_axis(np.array(verts, dtype=np.float32), op.axis)
    v_arr, f_arr = _weld_close_vertices(v_arr, np.array(tris, dtype=np.int32))
    return v_arr, f_arr, []


def eval_extrude_op(
    op: ExtrudeOp,
    params: dict[str, float],
    *,
    worker_client: AetherGeoWorkerClient | None = None,
    strict_native: bool = False,
    native_ops_used: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[OpenBoundaryLoop]]:
    """Extrude a 2D polygon (with optional inner holes) into a 3D mesh along ``op.axis``."""
    depth = float(params.get(op.depth_param, op.depth_m)) if op.depth_param else float(op.depth_m)
    outer = [(float(u), float(v)) for u, v in op.outer_loop_2d]
    if polygon_signed_area_2d(outer) < 0.0:
        outer.reverse()
    holes: list[list[tuple[float, float]]] = []
    for h in op.hole_loops_2d:
        hl = [(float(u), float(v)) for u, v in h]
        if polygon_signed_area_2d(hl) > 0.0:
            hl.reverse()
        holes.append(hl)

    if worker_client is not None:
        try:
            fmesh = worker_client.profile_sweep(
                mode="extrude",
                params_payload={
                    "axis": op.axis,
                    "depth_m": float(depth),
                    "taper_deg": float(op.taper_deg),
                    "open_start_cap": bool(op.open_start_cap),
                    "open_end_cap": bool(op.open_end_cap),
                    "outer_loop": [[u, v] for u, v in outer],
                    "hole_loops": [[[u, v] for u, v in hl] for hl in holes],
                },
            )
            if native_ops_used is not None:
                native_ops_used.append("extrude:aether_geo_worker")
            v_nat = fmesh.vertices.astype(np.float32)
            f_nat = fmesh.faces.astype(np.int32)
            loops_nat = (
                extract_open_boundary_loops(v_nat, f_nat)
                if (op.open_start_cap or op.open_end_cap)
                else []
            )
            return v_nat, f_nat, loops_nat
        except (BackendUnavailableError, ContractValidationError) as exc:
            if strict_native:
                raise NotImplementedStageError(
                    f"NEG-BP04: native aether_geo_worker extrude failed/unavailable: {exc}",
                    agent_fix_hint="Build @aether//tools:aether_geo_worker or disable strict_native.",
                ) from exc

    merged_poly = merge_holes_into_simple_polygon(outer, holes)
    cap_tris_2d = ear_clip_triangulate(merged_poly)

    half_d = 0.5 * depth
    taper_delta = depth * math.tan(math.radians(float(op.taper_deg)))
    cx = sum(p[0] for p in outer) / len(outer)
    cz = sum(p[1] for p in outer) / len(outer)

    def _taper_pt(u: float, v: float, top: bool) -> tuple[float, float, float]:
        if not top or abs(taper_delta) <= 1e-9:
            return (u, half_d if top else -half_d, -v)
        dx, dz = u - cx, v - cz
        dist = math.hypot(dx, dz)
        scale = max(0.05, (dist - taper_delta) / dist) if dist > 1e-6 else 1.0
        return (cx + dx * scale, half_d, -(cz + dz * scale))

    verts: list[tuple[float, float, float]] = []
    tris: list[tuple[int, int, int]] = []

    # Caps from merged polygon
    bot_base = 0
    for u, v in merged_poly:
        verts.append(_taper_pt(u, v, top=False))
    top_base = len(verts)
    for u, v in merged_poly:
        verts.append(_taper_pt(u, v, top=True))

    if not op.open_start_cap:
        for a, b, c in cap_tris_2d:
            tris.append((bot_base + a, bot_base + c, bot_base + b))
    if not op.open_end_cap:
        for a, b, c in cap_tris_2d:
            tris.append((top_base + a, top_base + b, top_base + c))

    # Side walls for outer + each hole loop cleanly without bridge-cut internal walls
    for loop in [outer, *holes]:
        m_loop = len(loop)
        b_off = len(verts)
        for u, v in loop:
            verts.append(_taper_pt(u, v, top=False))
        t_off = len(verts)
        for u, v in loop:
            verts.append(_taper_pt(u, v, top=True))
        for i in range(m_loop):
            ni = (i + 1) % m_loop
            b0, b1 = b_off + i, b_off + ni
            t1, t0 = t_off + ni, t_off + i
            tris.append((b0, b1, t1))
            tris.append((b0, t1, t0))

    v_arr = _permute_from_y_axis(np.array(verts, dtype=np.float32), op.axis)
    v_arr, f_arr = _weld_close_vertices(v_arr, np.array(tris, dtype=np.int32))
    loops = (
        extract_open_boundary_loops(v_arr, f_arr) if (op.open_start_cap or op.open_end_cap) else []
    )
    return v_arr, f_arr, loops


def eval_quad_loft_op(
    op: QuadLoftOp,
) -> tuple[np.ndarray, np.ndarray, list[OpenBoundaryLoop]]:
    """Sweep elliptical rings along a 3D spine using parallel-transport frames."""
    spine = np.array(op.spine_3d, dtype=np.float64)
    n_rings = len(spine)
    radii_raw = np.array(op.radii_profile_m, dtype=np.float64)
    if len(radii_raw) != n_rings:
        ts_src = np.linspace(0.0, 1.0, len(radii_raw))
        ts_dst = np.linspace(0.0, 1.0, n_rings)
        radii = np.stack(
            [
                np.interp(ts_dst, ts_src, radii_raw[:, 0]),
                np.interp(ts_dst, ts_src, radii_raw[:, 1]),
            ],
            axis=1,
        )
    else:
        radii = radii_raw

    tangents = np.zeros_like(spine)
    for i in range(n_rings):
        if i == 0:
            d = spine[1] - spine[0]
        elif i == n_rings - 1:
            d = spine[-1] - spine[-2]
        else:
            d = spine[i + 1] - spine[i - 1]
        norm = float(np.linalg.norm(d))
        tangents[i] = d / norm if norm > 1e-12 else np.array([0.0, 1.0, 0.0])

    # Parallel transport frame initialization
    t0 = tangents[0]
    up = np.array([0.0, 0.0, 1.0]) if abs(float(t0[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
    n0 = np.cross(up, t0)
    n0 /= max(float(np.linalg.norm(n0)), 1e-12)
    b0 = np.cross(t0, n0)

    normals_frame = [n0]
    binormals_frame = [b0]
    for i in range(1, n_rings):
        t_prev, t_cur = tangents[i - 1], tangents[i]
        axis_rot = np.cross(t_prev, t_cur)
        sin_a = float(np.linalg.norm(axis_rot))
        cos_a = float(np.clip(np.dot(t_prev, t_cur), -1.0, 1.0))
        n_prev = normals_frame[-1]
        if sin_a > 1e-8:
            k_unit = axis_rot / sin_a
            n_cur = (
                n_prev * cos_a
                + np.cross(k_unit, n_prev) * sin_a
                + k_unit * float(np.dot(k_unit, n_prev)) * (1.0 - cos_a)
            )
        else:
            n_cur = n_prev.copy()
        n_cur -= t_cur * float(np.dot(n_cur, t_cur))
        n_cur /= max(float(np.linalg.norm(n_cur)), 1e-12)
        normals_frame.append(n_cur)
        binormals_frame.append(np.cross(t_cur, n_cur))

    rv = int(op.ring_vertex_count)
    verts: list[np.ndarray] = []
    angles = np.linspace(0.0, 2.0 * math.pi, rv, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    for i in range(n_rings):
        rx, rz = float(radii[i, 0]), float(radii[i, 1])
        ring_pts = (
            spine[i][None, :]
            + (rx * ca)[:, None] * normals_frame[i][None, :]
            + (rz * sa)[:, None] * binormals_frame[i][None, :]
        )
        verts.append(ring_pts)

    v_all = np.vstack(verts).tolist()
    tris: list[tuple[int, int, int]] = []
    ring_pairs = [(i, i + 1) for i in range(n_rings - 1)]
    if op.closed_loop:
        ring_pairs.append((n_rings - 1, 0))

    for r0, r1 in ring_pairs:
        base0, base1 = r0 * rv, r1 * rv
        for k in range(rv):
            nk = (k + 1) % rv
            v00, v01 = base0 + k, base0 + nk
            v11, v10 = base1 + nk, base1 + k
            tris.append((v00, v01, v11))
            tris.append((v00, v11, v10))

    if not op.closed_loop and not op.open_start_ring:
        c_start_idx = len(v_all)
        v_all.append(spine[0].tolist())
        for k in range(rv):
            nk = (k + 1) % rv
            tris.append((int(c_start_idx), int(nk), int(k)))
    if not op.closed_loop and not op.open_end_ring:
        c_end_idx = len(v_all)
        v_all.append(spine[-1].tolist())
        b_last = (n_rings - 1) * rv
        for k in range(rv):
            nk = (k + 1) % rv
            tris.append((int(c_end_idx), int(b_last + k), int(b_last + nk)))

    v_arr = np.array(v_all, dtype=np.float32)
    f_arr = np.array(tris, dtype=np.int32)
    loops = (
        extract_open_boundary_loops(v_arr, f_arr)
        if (op.open_start_ring or op.open_end_ring)
        else []
    )
    return v_arr, f_arr, loops


def eval_boolean_op(
    op: BooleanOp,
    params: dict[str, float],
    base_dir: Path | None,
    parts_cache: dict[str, tuple[np.ndarray, np.ndarray, list[OpenBoundaryLoop]]] | None = None,
    *,
    worker_client: AetherGeoWorkerClient | None = None,
    strict_native: bool = False,
    native_ops_used: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[OpenBoundaryLoop]]:
    """Evaluate deterministic volumetric SDF boolean / smooth-union between two operators."""
    cache = parts_cache if parts_cache is not None else {}
    lv, lf, _ = evaluate_geo_operator(
        op.left,
        params=params,
        base_dir=base_dir,
        parts_cache=cache,
        worker_client=worker_client,
        strict_native=strict_native,
        native_ops_used=native_ops_used,
    )
    rv, rf, _ = evaluate_geo_operator(
        op.right,
        params=params,
        base_dir=base_dir,
        parts_cache=cache,
        worker_client=worker_client,
        strict_native=strict_native,
        native_ops_used=native_ops_used,
    )
    rv_xf = apply_quat_and_offset(rv, op.right_rotation_quat, op.right_offset_m)

    if worker_client is not None and op.mode in {"union", "difference", "intersection"}:
        try:
            fmesh = worker_client.boolean(lv, lf, rv_xf, rf, mode=op.mode)
            if native_ops_used is not None:
                native_ops_used.append(f"boolean_{op.mode}:aether_geo_worker")
            v_nat, f_nat = _weld_close_vertices(
                fmesh.vertices.astype(np.float32), fmesh.faces.astype(np.int32)
            )
            return v_nat, f_nat, []
        except (BackendUnavailableError, ContractValidationError) as exc:
            if strict_native:
                raise NotImplementedStageError(
                    f"NEG-BP04: native aether_geo_worker manifold boolean failed: {exc}",
                    agent_fix_hint="Build @aether//tools:aether_geo_worker or disable strict_native.",
                ) from exc

    all_pts = np.vstack([lv, rv_xf])
    pad = max(0.008, float(op.blend_radius_mm) * 0.001 * 2.0 + 0.005)
    bmin = np.min(all_pts, axis=0) - pad
    bmax = np.max(all_pts, axis=0) + pad
    res = int(op.voxel_res)
    xs = np.linspace(float(bmin[0]), float(bmax[0]), res)
    ys = np.linspace(float(bmin[1]), float(bmax[1]), res)
    zs = np.linspace(float(bmin[2]), float(bmax[2]), res)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    qpts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1).astype(np.float64)

    def _op_sdf(
        sub_op: GeoOperator,
        pts_q: np.ndarray,
        mv: np.ndarray,
        mf: np.ndarray,
    ) -> np.ndarray:
        if isinstance(sub_op, PrimOp) and sub_op.kind != "cone":
            sx, sy, sz = (float(x) for x in sub_op.size_m)
            rad_p = float(params.get(sub_op.param_bindings.get("radius_m", ""), sub_op.radius_m))
            min_r = float(
                params.get(sub_op.param_bindings.get("minor_radius_m", ""), sub_op.minor_radius_m)
            )
            h_p = float(params.get(sub_op.param_bindings.get("height_m", ""), sub_op.height_m))
            res_a = eval_prim_analytic_sdf(
                sub_op.kind,
                pts_q,
                size_m=(sx, sy, sz),
                radius_m=rad_p,
                minor_radius_m=min_r,
                height_m=h_p,
            )
            if isinstance(res_a, np.ndarray):
                return res_a
        sd, _, _ = compute_signed_distances_to_proxy(pts_q, mv, mf)
        return sd

    d1 = _op_sdf(op.left, qpts, lv, lf)
    is_ident_xf = op.right_offset_m == (0.0, 0.0, 0.0) and op.right_rotation_quat == (
        0.0,
        0.0,
        0.0,
        1.0,
    )
    d2 = (
        _op_sdf(op.right, qpts, rv_xf, rf)
        if is_ident_xf
        else compute_signed_distances_to_proxy(qpts, rv_xf, rf)[0]
    )

    if op.mode == "union":
        d = np.minimum(d1, d2)
    elif op.mode == "difference":
        d = np.maximum(d1, -d2)
    elif op.mode == "intersection":
        d = np.maximum(d1, d2)
    else:  # sdf_smooth_union
        k = max(float(op.blend_radius_mm) * 0.001, 1e-4)
        h = np.clip(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0)
        d = d2 * (1.0 - h) + d1 * h - k * h * (1.0 - h)

    sdf_grid = d.reshape((res, res, res)).astype(np.float32)
    v_unit, mc_f = _marching_cubes(
        sdf_grid,
        voxel_size=1.0,
        origin=np.zeros(3, dtype=np.float64),
        isovalue=0.0,
    )
    bsize = (bmax - bmin).astype(np.float64)
    mc_v = (
        bmin.astype(np.float64)[None, :]
        + (v_unit.astype(np.float64) / float(res - 1)) * bsize[None, :]
    ).astype(np.float32)
    v_arr, f_arr = _weld_close_vertices(mc_v, mc_f)
    return v_arr, f_arr, []


def eval_modifier_op(
    op: ModifierOp,
    params: dict[str, float],
    base_dir: Path | None,
    parts_cache: dict[str, tuple[np.ndarray, np.ndarray, list[OpenBoundaryLoop]]],
    *,
    worker_client: AetherGeoWorkerClient | None = None,
    strict_native: bool = False,
    native_ops_used: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[OpenBoundaryLoop]]:
    """Evaluate mirror, linear_array, circular_array, bevel, or shell modifier deterministically."""
    return _eval_modifier_op_impl(
        op,
        params,
        base_dir,
        parts_cache,
        eval_operator_fn=evaluate_geo_operator,
        worker_client=worker_client,
        strict_native=strict_native,
        native_ops_used=native_ops_used,
    )


def eval_template_prior_op(
    op: TemplatePriorOp,
) -> tuple[np.ndarray, np.ndarray, list[OpenBoundaryLoop]]:
    """Evaluate commercial-clean parametric anatomical/jewel prior deterministically."""
    return _eval_template_prior_op_impl(op, eval_revolve_fn=eval_revolve_op)


def evaluate_geo_operator(
    op: GeoOperator,
    *,
    params: dict[str, float],
    base_dir: Path | None,
    parts_cache: dict[str, tuple[np.ndarray, np.ndarray, list[OpenBoundaryLoop]]],
    field_leaf_layers: int = 48,
    field_leaf_grid_res: int = 28,
    worker_client: AetherGeoWorkerClient | None = None,
    strict_native: bool = False,
    native_ops_used: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[OpenBoundaryLoop]]:
    """Dispatch a validated ``GeoOperator`` AST node to its deterministic evaluator."""
    if isinstance(op, PrimOp):
        return eval_prim_op(
            op,
            params,
            worker_client=worker_client,
            strict_native=strict_native,
            native_ops_used=native_ops_used,
        )
    if isinstance(op, RevolveOp):
        return eval_revolve_op(
            op,
            params,
            worker_client=worker_client,
            strict_native=strict_native,
            native_ops_used=native_ops_used,
        )
    if isinstance(op, ExtrudeOp):
        return eval_extrude_op(
            op,
            params,
            worker_client=worker_client,
            strict_native=strict_native,
            native_ops_used=native_ops_used,
        )
    if isinstance(op, QuadLoftOp):
        return eval_quad_loft_op(op)
    if isinstance(op, BooleanOp):
        return eval_boolean_op(
            op,
            params,
            base_dir,
            parts_cache=parts_cache,
            worker_client=worker_client,
            strict_native=strict_native,
            native_ops_used=native_ops_used,
        )
    if isinstance(op, ModifierOp):
        return eval_modifier_op(
            op,
            params,
            base_dir,
            parts_cache,
            worker_client=worker_client,
            strict_native=strict_native,
            native_ops_used=native_ops_used,
        )
    if isinstance(op, TemplatePriorOp):
        return eval_template_prior_op(op)
    return eval_field_leaf_op(
        op,
        base_dir,
        field_leaf_layers=field_leaf_layers,
        field_leaf_grid_res=field_leaf_grid_res,
    )


__all__ = [
    "_mirror_axis",
    "eval_boolean_op",
    "eval_extrude_op",
    "eval_field_leaf_op",
    "eval_modifier_op",
    "eval_prim_op",
    "eval_quad_loft_op",
    "eval_revolve_op",
    "eval_template_prior_op",
    "evaluate_geo_operator",
]
