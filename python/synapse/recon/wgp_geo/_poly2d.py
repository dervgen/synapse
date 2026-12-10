# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Deterministic 2D polygon bridge-cut hole merging & ear-clipping triangulation (SYN-RFC-0078)."""

from __future__ import annotations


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
