# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Deterministic 2D polygon bridge-cut hole merging & ear-clipping triangulation (SYN-RFC-0078)."""

from __future__ import annotations

import math

import numpy as np


def polygon_signed_area_2d(poly: list[tuple[float, float]]) -> float:
    """Compute signed planar polygon area (positive for counter-clockwise winding)."""
    area = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        area += x0 * y1 - x1 * y0
    return 0.5 * area


def _point_in_tri_2d(
    p: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> bool:
    def _cross(o: tuple[float, float], u: tuple[float, float], v: tuple[float, float]) -> float:
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])

    c1 = _cross(a, b, p)
    c2 = _cross(b, c, p)
    c3 = _cross(c, a, p)
    return (c1 >= -1e-9 and c2 >= -1e-9 and c3 >= -1e-9) or (
        c1 <= 1e-9 and c2 <= 1e-9 and c3 <= 1e-9
    )


def merge_holes_into_simple_polygon(
    outer: list[tuple[float, float]],
    holes: list[list[tuple[float, float]]],
) -> list[tuple[float, float]]:
    """Splice clockwise inner hole loops into a CCW outer loop via deterministic bridge cuts."""
    poly = list(outer)
    if polygon_signed_area_2d(poly) < 0.0:
        poly.reverse()
    if not holes:
        return poly

    prepared_holes: list[list[tuple[float, float]]] = []
    for h in holes:
        hl = list(h)
        if polygon_signed_area_2d(hl) > 0.0:
            hl.reverse()
        prepared_holes.append(hl)
    prepared_holes.sort(key=lambda h: max(pt[0] for pt in h), reverse=True)

    for hole in prepared_holes:
        h_idx = max(range(len(hole)), key=lambda i: hole[i][0])
        hx, hy = hole[h_idx]
        best_o_idx = min(
            range(len(poly)),
            key=lambda i: (
                (poly[i][0] - hx) ** 2 + (poly[i][1] - hy) ** 2
                if poly[i][0] >= hx - 1e-6
                else 1e9 + (poly[i][0] - hx) ** 2 + (poly[i][1] - hy) ** 2
            ),
        )
        ordered_hole = [hole[(h_idx + k) % len(hole)] for k in range(len(hole))]
        poly = (
            poly[: best_o_idx + 1]
            + ordered_hole
            + [ordered_hole[0], poly[best_o_idx]]
            + poly[best_o_idx + 1 :]
        )
    return poly


def ear_clip_triangulate(poly: list[tuple[float, float]]) -> list[tuple[int, int, int]]:
    """Triangulate a simple 2D polygon deterministically via ear clipping."""
    idxs = list(range(len(poly)))
    tris: list[tuple[int, int, int]] = []
    guard = 0
    max_iters = len(idxs) * len(idxs) + 16
    while len(idxs) > 3 and guard < max_iters:
        guard += 1
        ear_found = False
        m = len(idxs)
        for i in range(m):
            i_prev, i_cur, i_next = idxs[(i - 1) % m], idxs[i], idxs[(i + 1) % m]
            a, b, c = poly[i_prev], poly[i_cur], poly[i_next]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-10:
                continue
            contains_other = False
            for j in range(m):
                ij = idxs[j]
                if ij in {i_prev, i_cur, i_next} or poly[ij] in {a, b, c}:
                    continue
                if _point_in_tri_2d(poly[ij], a, b, c):
                    contains_other = True
                    break
            if not contains_other:
                tris.append((i_prev, i_cur, i_next))
                idxs.pop(i)
                ear_found = True
                break
        if not ear_found:
            break
    if len(idxs) == 3:
        tris.append((idxs[0], idxs[1], idxs[2]))
    return tris


def eval_prim_analytic_sdf(
    kind: str,
    qpts: object,
    *,
    size_m: tuple[float, float, float],
    radius_m: float,
    minor_radius_m: float,
    height_m: float,
) -> object:
    """Exact closed-form 3D signed distance field for canonical Y-Up primitives (inside < 0)."""
    p = np.asarray(qpts, dtype=np.float64)
    if kind == "sphere":
        return np.linalg.norm(p, axis=1) - radius_m
    if kind == "box":
        half = 0.5 * np.array(size_m, dtype=np.float64)
        q = np.abs(p) - half[None, :]
        return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(np.max(q, axis=1), 0.0)
    if kind == "cylinder":
        d_rad = np.hypot(p[:, 0], p[:, 2]) - radius_m
        d_y = np.abs(p[:, 1]) - 0.5 * height_m
        q2 = np.stack([d_rad, d_y], axis=1)
        return np.linalg.norm(np.maximum(q2, 0.0), axis=1) + np.minimum(np.max(q2, axis=1), 0.0)
    if kind == "capsule":
        hh = 0.5 * height_m
        cy = np.clip(p[:, 1], -hh, hh)
        return np.sqrt(p[:, 0] ** 2 + (p[:, 1] - cy) ** 2 + p[:, 2] ** 2) - radius_m
    if kind == "torus":
        qx = np.hypot(p[:, 0], p[:, 2]) - radius_m
        return np.hypot(qx, p[:, 1]) - minor_radius_m
    return None


def apply_quat_and_offset(
    vertices: np.ndarray,
    quat_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Apply unit quaternion rotation ``(x, y, z, w)`` followed by translation ``offset_m``."""
    v = np.asarray(vertices, dtype=np.float64)
    if len(v) == 0:
        return v.astype(np.float32)
    qx, qy, qz, qw = (float(c) for c in quat_xyzw)
    nrm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = (
        (qx / nrm, qy / nrm, qz / nrm, qw / nrm) if nrm > 1e-12 else (0.0, 0.0, 0.0, 1.0)
    )
    rot = np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )
    return (v @ rot.T + np.array(offset_m, dtype=np.float64)).astype(np.float32)


def weld_close_vertices(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically weld vertices within ``tol`` meters and drop degenerate triangles."""
    if len(vertices) == 0 or len(faces) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    v64 = np.asarray(vertices, dtype=np.float64)
    quant = np.rint(v64 / tol).astype(np.int64)
    _, first_idx, inv = np.unique(quant, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first_idx)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    new_v = v64[first_idx[order]].astype(np.float32)
    new_f: np.ndarray = remap[inv[np.asarray(faces, dtype=np.int64)]].astype(np.int32)
    valid = (
        (new_f[:, 0] != new_f[:, 1]) & (new_f[:, 1] != new_f[:, 2]) & (new_f[:, 2] != new_f[:, 0])
    )
    return new_v, new_f[valid]
