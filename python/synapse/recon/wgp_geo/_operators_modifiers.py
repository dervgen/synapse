# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Modifier, parametric prior, and continuous field-leaf operators for WGP-Geo.

Split out of ``synapse.recon.wgp_geo.operators`` (PR-M97-07) to stay cleanly
below the 800-LOC entropy cap and harden ``FieldLeafOp.pack_relpath`` against
directory traversal.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np

from synapse.bridge.aether_classical_ops import native_bevel_creases
from synapse.bridge.aether_geo_worker_client import AetherGeoWorkerClient
from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
    NotImplementedStageError,
)
from synapse.recon.blueprint._sdf_math import OpenBoundaryLoop, extract_open_boundary_loops
from synapse.recon.blueprint.schema import BlueprintAxis, load_part_manifest
from synapse.recon.blueprint.slice_sdf import SliceGrowthConfig, grow_part_from_blueprint
from synapse.recon.geometry.topology import compute_normals
from synapse.recon.wgp_geo.schema import (
    FieldLeafOp,
    GeoOperator,
    ModifierOp,
    QuadLoftOp,
    RevolveOp,
    TemplatePriorOp,
)

EvalOpFn = Callable[..., tuple[np.ndarray, np.ndarray, list[OpenBoundaryLoop]]]
EvalRevolveFn = Callable[
    [RevolveOp, dict[str, float]], tuple[np.ndarray, np.ndarray, list[OpenBoundaryLoop]]
]


def _mirror_axis(
    vertices: np.ndarray,
    faces: np.ndarray,
    axis: BlueprintAxis,
) -> tuple[np.ndarray, np.ndarray]:
    v = vertices.copy()
    ax = {"X": 0, "Y": 1, "Z": 2}[axis]
    v[:, ax] = -v[:, ax]
    f = faces[:, [0, 2, 1]].copy()
    return v, f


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


def eval_modifier_op(
    op: ModifierOp,
    params: dict[str, float],
    base_dir: Path | None,
    parts_cache: dict[str, tuple[np.ndarray, np.ndarray, list[OpenBoundaryLoop]]],
    *,
    eval_operator_fn: EvalOpFn,
    worker_client: AetherGeoWorkerClient | None = None,
    strict_native: bool = False,
    native_ops_used: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[OpenBoundaryLoop]]:
    """Evaluate mirror, linear_array, circular_array, bevel, or shell modifier deterministically."""
    if op.kind == "mirror":
        if op.source_part_id:
            if op.source_part_id not in parts_cache:
                raise ContractValidationError(
                    f"NEG-WG03: mirror source '{op.source_part_id}' not yet evaluated.",
                    agent_fix_hint="Order source part before mirror part.",
                )
            sv, sf, _ = parts_cache[op.source_part_id]
        elif op.child is not None:
            sv, sf, _ = eval_operator_fn(
                op.child,
                params=params,
                base_dir=base_dir,
                parts_cache=parts_cache,
                worker_client=worker_client,
                strict_native=strict_native,
                native_ops_used=native_ops_used,
            )
        else:
            raise ContractValidationError(
                "NEG-WG03: mirror modifier missing source_part_id and child.",
                agent_fix_hint="Provide source_part_id.",
            )
        mv, mf = _mirror_axis(sv, sf, op.axis)
        loops = extract_open_boundary_loops(mv, mf)
        return mv, mf, loops

    if op.child is None:
        raise ContractValidationError(
            f"NEG-WG01: modifier '{op.kind}' requires inline child operator.",
            agent_fix_hint="Provide 'child' inside non-mirror modifier.",
        )
    cv, cf, _ = eval_operator_fn(
        op.child,
        params=params,
        base_dir=base_dir,
        parts_cache=parts_cache,
        worker_client=worker_client,
        strict_native=strict_native,
        native_ops_used=native_ops_used,
    )

    if op.kind == "linear_array":
        v_chunks: list[np.ndarray] = []
        f_chunks: list[np.ndarray] = []
        step = np.array(op.step_m, dtype=np.float32)
        for i in range(op.count):
            f_chunks.append(cf + i * len(cv))
            v_chunks.append(cv + float(i) * step[None, :])
        return np.vstack(v_chunks), np.vstack(f_chunks), []

    if op.kind == "circular_array":
        v_chunks = []
        f_chunks = []
        ax_map = {"X": (1, 2), "Y": (0, 2), "Z": (0, 1)}[op.axis]
        u_idx, w_idx = ax_map
        for i in range(op.count):
            ang = 2.0 * math.pi * (i / max(op.count, 1))
            ca, sa = math.cos(ang), math.sin(ang)
            v_i = cv.copy()
            v_i[:, u_idx] += float(op.radius_m)
            u_orig, w_orig = v_i[:, u_idx].copy(), v_i[:, w_idx].copy()
            v_i[:, u_idx] = u_orig * ca - w_orig * sa
            v_i[:, w_idx] = u_orig * sa + w_orig * ca
            f_chunks.append(cf + i * len(cv))
            v_chunks.append(v_i)
        return np.vstack(v_chunks), np.vstack(f_chunks), []

    if op.kind == "bevel":
        if len(cv) > 0 and len(cf) > 0:
            nat_bev = native_bevel_creases(
                cv,
                cf,
                chamfer_width_m=float(op.bevel_width_mm) * 0.001,
                crease_angle_deg=float(op.bevel_angle_deg),
            )
            if nat_bev is not None:
                if native_ops_used is not None:
                    native_ops_used.append("bevel:aether_geo")
                return nat_bev[0], nat_bev[1], extract_open_boundary_loops(nat_bev[0], nat_bev[1])
        if worker_client is not None and len(cv) > 0 and len(cf) > 0:
            try:
                fmesh = worker_client.bevel_creases(
                    cv,
                    cf,
                    bevel_width_mm=float(op.bevel_width_mm),
                    bevel_angle_deg=float(op.bevel_angle_deg),
                )
                if native_ops_used is not None:
                    native_ops_used.append("bevel:aether_geo_worker")
                v_nat = fmesh.vertices.astype(np.float32)
                f_nat = fmesh.faces.astype(np.int32)
                return v_nat, f_nat, extract_open_boundary_loops(v_nat, f_nat)
            except (BackendUnavailableError, ContractValidationError) as exc:
                if strict_native:
                    raise NotImplementedStageError(
                        f"NEG-BP04: native aether_geo_worker bevel_creases failed: {exc}",
                        agent_fix_hint="Build @aether//tools:aether_geo_worker or disable strict_native.",
                    ) from exc
        elif strict_native:
            raise BackendUnavailableError(
                "NEG-BP04: strict_native=True bevel requires native aether_geo or aether_geo_worker.",
                agent_fix_hint="Build aether_geo / @aether//tools:aether_geo_worker or disable strict_native.",
            )
        bv = cv.astype(np.float64).copy()
        n_v = len(bv)
        if n_v > 0 and len(cf) > 0:
            fn = np.cross(bv[cf[:, 1]] - bv[cf[:, 0]], bv[cf[:, 2]] - bv[cf[:, 0]])
            fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
            fn_unit = fn / np.maximum(fn_len, 1e-12)
            edge_faces: dict[tuple[int, int], list[int]] = {}
            neighbors: list[set[int]] = [set() for _ in range(n_v)]
            for fi, (a, b, c) in enumerate(cf.tolist()):
                for u, w in ((a, b), (b, c), (c, a)):
                    neighbors[u].add(w)
                    neighbors[w].add(u)
                    ek = (u, w) if u < w else (w, u)
                    edge_faces.setdefault(ek, []).append(fi)
            cos_thr = math.cos(math.radians(float(op.bevel_angle_deg)))
            sharp_verts: set[int] = set()
            for (u, w), flist in edge_faces.items():
                if len(flist) == 2:
                    dot = float(np.dot(fn_unit[flist[0]], fn_unit[flist[1]]))
                    if dot < cos_thr:
                        sharp_verts.add(u)
                        sharp_verts.add(w)
            width_m = float(op.bevel_width_mm) * 0.001
            out_v = bv.copy()
            for vi in sharp_verts:
                nbrs = neighbors[vi]
                if not nbrs:
                    continue
                avg = np.mean(bv[list(nbrs)], axis=0)
                delta = avg - bv[vi]
                dlen = float(np.linalg.norm(delta))
                if dlen > 1e-9:
                    bevel_step = min(width_m, 0.35 * dlen)
                    out_v[vi] = bv[vi] + (delta / dlen) * bevel_step
            return (
                out_v.astype(np.float32),
                cf.copy(),
                extract_open_boundary_loops(out_v.astype(np.float32), cf),
            )
        return cv, cf, []

    # shell solidify: offset open shell inward/outward and stitch boundary loops
    nrm = compute_normals(cv, cf)
    wall_m = float(op.wall_mm) * 0.001
    inner_v = (cv - wall_m * nrm).astype(np.float32)
    inner_f = cf[:, [0, 2, 1]] + len(cv)
    open_loops = extract_open_boundary_loops(cv, cf)
    rim_tris: list[tuple[int, int, int]] = []
    n_outer = len(cv)
    for lp in open_loops:
        idxs = lp.vertex_indices
        m = len(idxs)
        for k in range(m):
            u0, u1 = int(idxs[k]), int(idxs[(k + 1) % m])
            v0, v1 = u0 + n_outer, u1 + n_outer
            rim_tris.append((u0, v0, v1))
            rim_tris.append((u0, v1, u1))
    all_v = np.vstack([cv, inner_v])
    all_f = (
        np.vstack([cf, inner_f, np.array(rim_tris, dtype=np.int32)])
        if rim_tris
        else np.vstack([cf, inner_f])
    )
    return all_v, all_f, []


def eval_template_prior_op(
    op: TemplatePriorOp,
    *,
    eval_revolve_fn: EvalRevolveFn,
) -> tuple[np.ndarray, np.ndarray, list[OpenBoundaryLoop]]:
    """Evaluate commercial-clean parametric anatomical/jewel prior deterministically."""
    sc = float(op.scale)
    c0 = float(op.shape_coeffs[0]) if len(op.shape_coeffs) > 0 else 0.0
    c1 = float(op.shape_coeffs[1]) if len(op.shape_coeffs) > 1 else 0.0
    if op.family == "gnm_v3_head":
        n_seg = 24
        n_rings = 14
        verts: list[tuple[float, float, float]] = []
        for i in range(n_rings):
            t = i / (n_rings - 1)
            y = (-0.09 + 0.25 * t) * sc
            if t < 0.22:
                rx, rz = 0.052, 0.054
            else:
                u = (t - 0.22) / 0.78
                dome = math.sin(math.pi * min(0.96, 0.14 + 0.82 * u))
                rx = (0.076 + 0.008 * c0) * dome
                rz = (0.092 + 0.010 * c1) * dome
            for k in range(n_seg):
                th = 2.0 * math.pi * (k / n_seg)
                chin = 0.012 * math.exp(-((t - 0.28) ** 2) / 0.015) * max(0.0, math.sin(th))
                verts.append((rx * sc * math.cos(th), y, (rz * sc + chin * sc) * math.sin(th)))
        top_pole = len(verts)
        verts.append((0.0, 0.165 * sc, 0.0))
        tris: list[tuple[int, int, int]] = []
        for i in range(n_rings - 1):
            b0, b1 = i * n_seg, (i + 1) * n_seg
            for k in range(n_seg):
                nk = (k + 1) % n_seg
                tris.append((b0 + k, b1 + nk, b0 + nk))
                tris.append((b0 + k, b1 + k, b1 + nk))
        b_top = (n_rings - 1) * n_seg
        for k in range(n_seg):
            nk = (k + 1) % n_seg
            tris.append((b_top + k, top_pole, b_top + nk))
        v_arr = np.array(verts, dtype=np.float32)
        f_arr = np.array(tris, dtype=np.int32)
        return v_arr, f_arr, extract_open_boundary_loops(v_arr, f_arr)

    if op.family == "parametric_gem_cut":
        prof = [
            (0.0, -0.006 * sc),
            (0.0055 * sc, 0.0),
            (0.0052 * sc, 0.0012 * sc),
            (0.0032 * sc, 0.0028 * sc),
            (0.0, 0.0028 * sc),
        ]
        return eval_revolve_fn(RevolveOp(profile_rz=prof, radial_segments=16), {})

    prof_t = [
        (0.0, -0.35 * sc),
        (0.15 * sc, -0.35 * sc),
        (0.13 * sc, -0.08 * sc),
        (0.18 * sc, 0.24 * sc),
        (0.06 * sc, 0.36 * sc),
        (0.0, 0.36 * sc),
    ]
    return eval_revolve_fn(RevolveOp(profile_rz=prof_t, radial_segments=24), {})


def _resolve_sandboxed_pack_path(root: Path, relpath: str) -> Path:
    """Resolve *relpath* strictly within *root*, blocking absolute paths and ``..`` traversal."""
    raw_p = Path(relpath)
    if raw_p.is_absolute() or ".." in raw_p.parts:
        raise ContractValidationError(
            f"NEG-WG01: FieldLeafOp.pack_relpath {relpath!r} must be a relative path inside base_dir.",
            agent_fix_hint="Remove leading '/' and '..' segments from pack_relpath.",
        )
    root_resolved = root.resolve()
    candidate = (root_resolved / raw_p).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ContractValidationError(
            f"NEG-WG01: FieldLeafOp.pack_relpath {relpath!r} escapes base_dir '{root}'.",
            agent_fix_hint="Place field leaf assets strictly inside the blueprint base directory.",
        )
    return candidate


def eval_field_leaf_op(
    op: FieldLeafOp,
    base_dir: Path | None,
    *,
    field_leaf_layers: int = 48,
    field_leaf_grid_res: int = 28,
) -> tuple[np.ndarray, np.ndarray, list[OpenBoundaryLoop]]:
    """Delegate WGP-bounded continuous leaf to SYN-RFC-0077 slice SDF or hair engine."""
    root = base_dir if base_dir is not None else Path.cwd()
    manifest_path = _resolve_sandboxed_pack_path(root, op.pack_relpath)
    eff_layers = int(op.layers) if op.layers is not None else field_leaf_layers
    eff_grid = int(op.grid_res) if op.grid_res is not None else field_leaf_grid_res
    if op.engine in {"slice_sdf_512", "slice_triplanar_512"}:
        res = grow_part_from_blueprint(
            manifest_path,
            config=SliceGrowthConfig(
                target_layers=eff_layers,
                lateral_resolution=eff_grid,
                enforce_resolution_tier=False,
            ),
        )
        return res.vertices, res.faces, res.open_boundary_loops

    part_manifest, _ = load_part_manifest(manifest_path)
    bx, by, bz = part_manifest.metric_bbox_m
    n_cards = 16
    segs_v = 4
    verts: list[tuple[float, float, float]] = []
    tris: list[tuple[int, int, int]] = []
    for i in range(n_cards):
        ang = math.pi * (-0.85 + 1.7 * (i / max(n_cards - 1, 1)))
        r_base = 0.44 * min(bx, bz)
        ca, sa = math.cos(ang), math.sin(ang)
        tx, tz = -sa * 0.014, ca * 0.014
        base = len(verts)
        for s in range(segs_v + 1):
            t = s / float(segs_v)
            r_cur = r_base * (1.0 + 0.16 * math.sin(math.pi * t) + 0.08 * t)
            y_cur = (0.45 - 0.90 * t) * by
            w_scale = max(0.35, 1.0 - 0.55 * t)
            verts.append((r_cur * ca - tx * w_scale, y_cur, r_cur * sa - tz * w_scale))
            verts.append((r_cur * ca + tx * w_scale, y_cur, r_cur * sa + tz * w_scale))
        for s in range(segs_v):
            r0 = base + 2 * s
            r1 = r0 + 2
            tris.append((r0, r0 + 1, r1 + 1))
            tris.append((r0, r1 + 1, r1))
    return np.array(verts, dtype=np.float32), np.array(tris, dtype=np.int32), []


__all__ = [
    "GeoOperator",
    "_mirror_axis",
    "_resolve_sandboxed_pack_path",
    "eval_field_leaf_op",
    "eval_modifier_op",
    "eval_template_prior_op",
]
