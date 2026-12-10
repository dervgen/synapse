# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""2D Orthographic Contour Snapping & Analytic Operator Extraction for WGP-Geo v1.0.

Implements ``SYN-RFC-0078 PR-WG07`` (Tier 2, pure NumPy, zero OpenCV dependency):
  - ``detect_rotational_symmetry_and_profile``: symmetry + outer/inner cavity ``profile_rz`` -> ``RevolveOp``.
  - ``extract_extrude_loops_from_ortho``: exact boundary tracing of outer contour + all interior
    holes with Ramer-Douglas-Peucker simplification -> ``ExtrudeOp``.
  - ``extract_tubular_spine_and_radii``: dual-view medial-axis centerline & radii -> ``QuadLoftOp``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from synapse.errors import ContractValidationError
from synapse.recon.blueprint.schema import BlueprintAxis
from synapse.recon.wgp_geo.schema import ExtrudeOp, QuadLoftOp, RevolveOp


def rdp_simplify_polyline(
    points: list[tuple[float, float]],
    eps: float,
) -> list[tuple[float, float]]:
    """Deterministic Ramer-Douglas-Peucker simplification for an open 2D polyline."""
    if len(points) <= 2 or eps <= 0.0:
        return list(points)

    p0 = points[0]
    p1 = points[-1]
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    seg_len = math.hypot(dx, dy)

    max_dist = -1.0
    split_idx = 0
    for i in range(1, len(points) - 1):
        px, py = points[i]
        if seg_len <= 1e-12:
            d = math.hypot(px - p0[0], py - p0[1])
        else:
            d = abs(dy * px - dx * py + p1[0] * p0[1] - p1[1] * p0[0]) / seg_len
        if d > max_dist:
            max_dist = d
            split_idx = i

    if max_dist > eps:
        left = rdp_simplify_polyline(points[: split_idx + 1], eps)
        right = rdp_simplify_polyline(points[split_idx:], eps)
        return left[:-1] + right
    return [p0, p1]


def rdp_simplify_closed_loop(
    points: list[tuple[float, float]],
    eps: float,
    *,
    min_vertices: int = 3,
) -> list[tuple[float, float]]:
    """Simplify a closed 2D polygon loop via farthest-pair split + RDP."""
    if len(points) <= min_vertices or eps <= 0.0:
        return list(points)

    pts = np.asarray(points, dtype=np.float64)
    p0 = pts[0]
    dists = np.linalg.norm(pts - p0[None, :], axis=1)
    far = int(np.argmax(dists))
    if far == 0:
        far = len(points) // 2

    arc_a = rdp_simplify_polyline(points[: far + 1], eps)
    arc_b = rdp_simplify_polyline([*points[far:], points[0]], eps)
    merged = arc_a[:-1] + arc_b[:-1]
    if len(merged) < min_vertices:
        step = max(1, len(points) // min_vertices)
        return points[::step][: max(min_vertices, 4)]
    return merged


def _signed_area(loop: list[tuple[float, float]]) -> float:
    n = len(loop)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x0, y0 = loop[i]
        x1, y1 = loop[(i + 1) % n]
        area += x0 * y1 - x1 * y0
    return 0.5 * area


def trace_mask_boundary_loops(
    mask: np.ndarray,
    *,
    min_loop_area_px: float = 4.0,
) -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]]]:
    """Trace exact pixel-grid boundary edges into ``(outer_loops_ccw, hole_loops_cw)``.

    Coordinates are in ``(x, y_up)`` pixel space where ``x`` increases right and
    ``y_up = H - row`` increases upward, so positive signed area corresponds to outer
    CCW contours and negative signed area corresponds to interior CW holes.
    """
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    padded = np.zeros((h + 2, w + 2), dtype=bool)
    padded[1 : h + 1, 1 : w + 1] = m

    # Build directed grid edges around foreground pixels in CCW (x_right, y_up) order:
    # pixel (r, c) spans x in [c, c+1], y_up in [H-r-1, H-r].
    edges: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def _add(a: tuple[int, int], b: tuple[int, int]) -> None:
        edges.setdefault(a, []).append(b)

    ys, xs = np.nonzero(m)
    for r_i, c_i in zip(ys.tolist(), xs.tolist(), strict=True):
        pr, pc = r_i + 1, c_i + 1
        y_bot = h - r_i - 1
        y_top = h - r_i
        if not padded[pr + 1, pc]:  # bottom edge: left -> right
            _add((c_i, y_bot), (c_i + 1, y_bot))
        if not padded[pr, pc + 1]:  # right edge: bottom -> top
            _add((c_i + 1, y_bot), (c_i + 1, y_top))
        if not padded[pr - 1, pc]:  # top edge: right -> left
            _add((c_i + 1, y_top), (c_i, y_top))
        if not padded[pr, pc - 1]:  # left edge: top -> bottom
            _add((c_i, y_top), (c_i, y_bot))

    raw_loops: list[list[tuple[float, float]]] = []
    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()

    for start in sorted(edges.keys()):
        for nxt in edges[start]:
            if (start, nxt) in visited_edges:
                continue
            loop_pts: list[tuple[float, float]] = [(float(start[0]), float(start[1]))]
            cur_a, cur_b = start, nxt
            while True:
                visited_edges.add((cur_a, cur_b))
                if cur_b == start:
                    break
                loop_pts.append((float(cur_b[0]), float(cur_b[1])))
                cands = [
                    cand for cand in edges.get(cur_b, []) if (cur_b, cand) not in visited_edges
                ]
                if not cands:
                    break
                # Turn-order preference for saddle corners (prefer right-most turn to stay simple)
                dx = cur_b[0] - cur_a[0]
                dy = cur_b[1] - cur_a[1]

                def _turn_rank(
                    cand: tuple[int, int],
                    _dx: int = dx,
                    _dy: int = dy,
                    _cb: tuple[int, int] = cur_b,
                ) -> int:
                    ndx = cand[0] - _cb[0]
                    ndy = cand[1] - _cb[1]
                    cross = _dx * ndy - _dy * ndx
                    if cross < 0:
                        return 0  # right turn
                    if cross == 0:
                        return 1  # straight
                    return 2  # left turn

                cands.sort(key=_turn_rank)
                cur_a, cur_b = cur_b, cands[0]
            if len(loop_pts) >= 4:
                raw_loops.append(loop_pts)

    outer_loops: list[list[tuple[float, float]]] = []
    hole_loops: list[list[tuple[float, float]]] = []
    for lp in raw_loops:
        area = _signed_area(lp)
        if abs(area) < min_loop_area_px:
            continue
        if area > 0.0:
            outer_loops.append(lp)
        else:
            hole_loops.append(lp)

    outer_loops.sort(key=lambda lp: abs(_signed_area(lp)), reverse=True)
    hole_loops.sort(key=lambda lp: abs(_signed_area(lp)), reverse=True)
    return outer_loops, hole_loops


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    ua = np.asarray(a, dtype=bool)
    ub = np.asarray(b, dtype=bool)
    uni = int(np.sum(ua | ub))
    return float(np.sum(ua & ub)) / float(uni) if uni > 0 else 1.0


@dataclass(frozen=True)
class RevolveSnapResult:
    """Output of 2D rotational symmetry detection & profile snapping."""

    is_rotationally_symmetric: bool
    symmetry_score: float
    has_interior_cavity: bool
    operator: RevolveOp
    fitted_bbox_m: tuple[float, float, float]


def detect_rotational_symmetry_and_profile(
    front_mask: np.ndarray,
    *,
    side_mask: np.ndarray | None = None,
    top_mask: np.ndarray | None = None,
    metric_bbox_m: tuple[float, float, float] = (0.10, 0.10, 0.10),
    radial_segments: int = 36,
    rdp_eps_ratio: float = 0.015,
    symmetry_threshold: float = 0.86,
) -> RevolveSnapResult:
    """Detect rotational symmetry from ortho masks & snap a crisp ``RevolveOp`` half-profile."""
    fm = np.asarray(front_mask, dtype=bool)
    ys, xs = np.nonzero(fm)
    if len(ys) < 9:
        raise ContractValidationError(
            "Revolve contour snap requires non-empty front silhouette mask.",
            agent_fix_hint="Provide a valid foreground boolean mask with >= 9 pixels.",
        )

    y0, y1 = int(np.min(ys)), int(np.max(ys))
    x0, x1 = int(np.min(xs)), int(np.max(xs))
    crop = fm[y0 : y1 + 1, x0 : x1 + 1]
    bilat_sym = _mask_iou(crop, np.fliplr(crop))

    rot_sym = bilat_sym
    if side_mask is not None:
        sm = np.asarray(side_mask, dtype=bool)
        sys_i, sxs_i = np.nonzero(sm)
        if len(sys_i) >= 9:
            sc = sm[
                int(np.min(sys_i)) : int(np.max(sys_i)) + 1,
                int(np.min(sxs_i)) : int(np.max(sxs_i)) + 1,
            ]
            # Compare height-normalized aspect & row widths
            if sc.shape == crop.shape:
                rot_sym = 0.5 * (bilat_sym + _mask_iou(crop, sc))
            else:
                ar_f = float(crop.shape[1]) / max(float(crop.shape[0]), 1.0)
                ar_s = float(sc.shape[1]) / max(float(sc.shape[0]), 1.0)
                rot_sym = 0.5 * (bilat_sym + min(ar_f, ar_s) / max(ar_f, ar_s, 1e-6))

    ch, cw = crop.shape
    dx_m = float(metric_bbox_m[0]) / max(float(cw), 1.0)
    dy_m = float(metric_bbox_m[1]) / max(float(ch), 1.0)

    # Sample row half-widths bottom-to-top
    raw_outer: list[tuple[float, float]] = []
    for r_idx in range(ch - 1, -1, -1):
        row_xs = np.flatnonzero(crop[r_idx])
        if len(row_xs) == 0:
            continue
        r_m = 0.5 * float(int(row_xs[-1]) - int(row_xs[0]) + 1) * dx_m
        y_m = float(ch - 1 - r_idx) * dy_m
        raw_outer.append((r_m, y_m))

    eps_m = max(float(max(metric_bbox_m[0], metric_bbox_m[1])) * rdp_eps_ratio, 5e-4)
    simp_outer = rdp_simplify_polyline(raw_outer, eps_m)
    if len(simp_outer) < 2:
        simp_outer = [raw_outer[0], raw_outer[-1]]

    # Check top_mask for interior hollow cavity ring (e.g. mug/bowl/vase)
    has_cavity = False
    cavity_r_ratio = 0.0
    if top_mask is not None:
        outer_top, holes_top = trace_mask_boundary_loops(top_mask, min_loop_area_px=6.0)
        if outer_top and holes_top:
            has_cavity = True
            cavity_r_ratio = math.sqrt(
                min(
                    abs(_signed_area(holes_top[0])) / max(abs(_signed_area(outer_top[0])), 1e-6),
                    0.94,
                )
            )

    y_bottom = simp_outer[0][1]
    y_top = simp_outer[-1][1]
    profile_rz: list[tuple[float, float]] = [(0.0, y_bottom), *simp_outer]
    if has_cavity and cavity_r_ratio > 0.25:
        wall_bottom = y_bottom + max(0.08 * (y_top - y_bottom), 0.004)
        top_r = simp_outer[-1][0]
        inner_r = max(top_r * cavity_r_ratio, 0.002)
        profile_rz.extend([(inner_r, y_top), (inner_r, wall_bottom), (0.0, wall_bottom)])
    else:
        profile_rz.append((0.0, y_top))

    max_r = max(p[0] for p in profile_rz)
    op = RevolveOp(
        axis="Y",
        angle_deg=360.0,
        radial_segments=radial_segments,
        profile_rz=[(round(r, 6), round(h, 6)) for r, h in profile_rz],
    )
    return RevolveSnapResult(
        is_rotationally_symmetric=(rot_sym >= symmetry_threshold),
        symmetry_score=rot_sym,
        has_interior_cavity=has_cavity,
        operator=op,
        fitted_bbox_m=(2.0 * max_r, max(y_top - y_bottom, 1e-4), 2.0 * max_r),
    )


@dataclass(frozen=True)
class ExtrudeSnapResult:
    """Output of 2D multi-hole planar contour extraction & extrusion snapping."""

    operator: ExtrudeOp
    outer_vertex_count: int
    hole_count: int
    estimated_depth_m: float
    estimated_taper_deg: float


def extract_extrude_loops_from_ortho(
    plan_mask: np.ndarray,
    *,
    side_mask: np.ndarray | None = None,
    metric_bbox_m: tuple[float, float, float] = (0.20, 0.05, 0.12),
    axis: BlueprintAxis = "Y",
    rdp_eps_px: float = 1.2,
) -> ExtrudeSnapResult:
    """Extract outer polygon + all interior hole loops from a plan-view mask -> ``ExtrudeOp``."""
    pm = np.asarray(plan_mask, dtype=bool)
    outer_px, holes_px = trace_mask_boundary_loops(pm, min_loop_area_px=6.0)
    if not outer_px:
        raise ContractValidationError(
            "Extrude contour snap found no valid foreground contour in plan_mask.",
            agent_fix_hint="Provide a non-empty plan-view boolean mask.",
        )

    main_outer = rdp_simplify_closed_loop(outer_px[0], rdp_eps_px, min_vertices=3)
    o_arr = np.asarray(main_outer, dtype=np.float64)
    min_x, max_x = float(np.min(o_arr[:, 0])), float(np.max(o_arr[:, 0]))
    min_y, max_y = float(np.min(o_arr[:, 1])), float(np.max(o_arr[:, 1]))
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)

    # Map plan-view axes according to extrusion axis
    if axis == "Y":
        u_m, v_m, d_m = float(metric_bbox_m[0]), float(metric_bbox_m[2]), float(metric_bbox_m[1])
    elif axis == "Z":
        u_m, v_m, d_m = float(metric_bbox_m[0]), float(metric_bbox_m[1]), float(metric_bbox_m[2])
    else:
        u_m, v_m, d_m = float(metric_bbox_m[2]), float(metric_bbox_m[1]), float(metric_bbox_m[0])

    def _to_meters(lp: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return [
            (round((x - cx) / span_x * u_m, 6), round((y - cy) / span_y * v_m, 6)) for x, y in lp
        ]

    outer_m = _to_meters(main_outer)
    holes_m: list[list[tuple[float, float]]] = []
    for hl in holes_px:
        simp_h = rdp_simplify_closed_loop(hl, rdp_eps_px, min_vertices=3)
        if len(simp_h) >= 3:
            holes_m.append(_to_meters(simp_h))

    taper_deg = 0.0
    if side_mask is not None:
        sm = np.asarray(side_mask, dtype=bool)
        sys_i, _ = np.nonzero(sm)
        if len(sys_i) >= 9:
            sy0, sy1 = int(np.min(sys_i)), int(np.max(sys_i))
            top_row = np.flatnonzero(sm[min(sy0 + 1, sy1)])
            bot_row = np.flatnonzero(sm[max(sy1 - 1, sy0)])
            if len(top_row) >= 2 and len(bot_row) >= 2:
                w_top = float(int(top_row[-1]) - int(top_row[0]) + 1)
                w_bot = float(int(bot_row[-1]) - int(bot_row[0]) + 1)
                if w_bot > 4.0 and abs(w_bot - w_top) > 2.0:
                    delta_r = 0.5 * ((w_bot - w_top) / w_bot) * (0.5 * u_m)
                    taper_deg = float(
                        np.clip(math.degrees(math.atan2(delta_r, max(d_m, 1e-4))), -45.0, 45.0)
                    )

    op = ExtrudeOp(
        axis=axis,
        depth_m=round(max(d_m, 1e-4), 6),
        taper_deg=round(taper_deg, 3),
        outer_loop_2d=outer_m,
        hole_loops_2d=holes_m,
    )
    return ExtrudeSnapResult(
        operator=op,
        outer_vertex_count=len(outer_m),
        hole_count=len(holes_m),
        estimated_depth_m=op.depth_m,
        estimated_taper_deg=op.taper_deg,
    )


@dataclass(frozen=True)
class QuadLoftSnapResult:
    """Output of dual-view tubular centerline & radii extraction -> ``QuadLoftOp``."""

    operator: QuadLoftOp
    spine_sample_count: int


def extract_tubular_spine_and_radii(
    front_mask: np.ndarray,
    *,
    side_mask: np.ndarray | None = None,
    metric_bbox_m: tuple[float, float, float] = (0.12, 0.24, 0.12),
    num_samples: int = 7,
    ring_vertex_count: int = 16,
    open_ends: bool = False,
) -> QuadLoftSnapResult:
    """Extract a 3D tubular spine and elliptical radii profile from front & side silhouettes."""
    fm = np.asarray(front_mask, dtype=bool)
    ys, xs = np.nonzero(fm)
    if len(ys) < 9:
        raise ContractValidationError(
            "QuadLoft spine snap requires non-empty front silhouette mask.",
            agent_fix_hint="Provide a non-empty foreground silhouette mask.",
        )

    y0, y1 = int(np.min(ys)), int(np.max(ys))
    x0, x1 = int(np.min(xs)), int(np.max(xs))
    ch = max(y1 - y0, 1)
    cw = max(x1 - x0, 1)

    sm = np.asarray(side_mask, dtype=bool) if side_mask is not None else None
    sy0, sy1, sx0, sx1 = y0, y1, x0, x1
    if sm is not None:
        sys_i, sxs_i = np.nonzero(sm)
        if len(sys_i) >= 9:
            sy0, sy1 = int(np.min(sys_i)), int(np.max(sys_i))
            sx0, sx1 = int(np.min(sxs_i)), int(np.max(sxs_i))
        else:
            sm = None

    sample_n = max(3, int(num_samples))
    spine: list[tuple[float, float, float]] = []
    radii: list[tuple[float, float]] = []
    for k in range(sample_n):
        t = float(k) / float(sample_n - 1)
        r_f = max(y0, min(y1, round(y1 - t * float(ch))))
        row_f = np.flatnonzero(fm[r_f])
        if len(row_f) == 0:
            cx_m, rx_m = 0.0, 0.15 * float(metric_bbox_m[0])
        else:
            cx_px = 0.5 * float(int(row_f[0]) + int(row_f[-1]))
            cx_m = ((cx_px - 0.5 * (x0 + x1)) / float(cw)) * float(metric_bbox_m[0])
            rx_m = max(
                0.5
                * float(int(row_f[-1]) - int(row_f[0]) + 1)
                / float(cw)
                * float(metric_bbox_m[0]),
                0.002,
            )

        if sm is not None:
            r_s = int(np.clip(round(sy1 - t * float(max(sy1 - sy0, 1))), sy0, sy1))
            row_s = np.flatnonzero(sm[r_s])
            scw = max(sx1 - sx0, 1)
            if len(row_s) > 0:
                cz_px = 0.5 * float(int(row_s[0]) + int(row_s[-1]))
                cz_m = ((cz_px - 0.5 * (sx0 + sx1)) / float(scw)) * float(metric_bbox_m[2])
                rz_m = max(
                    0.5
                    * float(int(row_s[-1]) - int(row_s[0]) + 1)
                    / float(scw)
                    * float(metric_bbox_m[2]),
                    0.002,
                )
            else:
                cz_m, rz_m = 0.0, rx_m
        else:
            cz_m, rz_m = 0.0, rx_m

        y_m = (t - 0.5) * float(metric_bbox_m[1])
        spine.append((round(cx_m, 6), round(y_m, 6), round(cz_m, 6)))
        radii.append((round(rx_m, 6), round(rz_m, 6)))

    op = QuadLoftOp(
        spine_3d=spine,
        radii_profile_m=radii,
        ring_vertex_count=ring_vertex_count,
        open_start_ring=open_ends,
        open_end_ring=open_ends,
    )
    return QuadLoftSnapResult(operator=op, spine_sample_count=len(spine))
