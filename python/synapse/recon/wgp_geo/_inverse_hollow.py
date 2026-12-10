# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Hollow vessel cavity synthesis, C-handle QuadLoft, and ortho-view IoU scoring.

Split out of ``synapse.recon.wgp_geo.inverse_decomposer`` (PR-M97-07) to keep
modules below the 800-LOC entropy cap while hardening blank-mask and metric
scale proportionality.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from synapse.errors import ContractValidationError
from synapse.metrics.blueprint_fidelity import rasterize_mesh_ortho_mask
from synapse.recon.wgp_geo.compiler import CompiledWgpAsset
from synapse.recon.wgp_geo.schema import QuadLoftOp, RevolveOp


@dataclass(frozen=True)
class HollowCavitySpec:
    """Measured interior cavity geometry extracted from Y-axis Contact Sheet slices."""

    floor_y_frac: float
    wall_thickness_m: float
    cavity_slice_count: int


def evaluate_ortho_view_ious(
    compiled: CompiledWgpAsset,
    target_masks: dict[str, np.ndarray],
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
) -> tuple[float, dict[str, float]]:
    """Compute per-view and mean orthographic silhouette IoU against target masks."""
    per_view: dict[str, float] = {}
    for vid in ("front", "right", "top", "left", "back"):
        if vid not in target_masks:
            continue
        tgt = np.asarray(target_masks[vid], dtype=bool)
        gsize = int(tgt.shape[0])
        ren = rasterize_mesh_ortho_mask(
            compiled.merged_vertices,
            compiled.merged_faces,
            view=vid,
            grid_size=gsize,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
        )
        uni = int(np.sum(ren | tgt))
        per_view[vid] = float(np.sum(ren & tgt)) / float(uni) if uni > 0 else 1.0
    mean_iou = float(np.mean(list(per_view.values()))) if per_view else 0.0
    return mean_iou, per_view


def apply_hollow_cavity_to_revolve(
    rev_op: RevolveOp,
    cavity: HollowCavitySpec,
) -> RevolveOp:
    """Convert a solid outer ``RevolveOp`` profile into a true hollow-walled vessel profile."""
    pts = list(rev_op.profile_rz)
    if len(pts) < 4:
        return rev_op
    y_bot = float(pts[0][1])
    y_top = max(float(p[1]) for p in pts)
    span_y = max(y_top - y_bot, 1e-4)
    y_floor = y_bot + float(np.clip(cavity.floor_y_frac, 0.06, 0.45)) * span_y

    outer_wall = [(float(r), float(y)) for r, y in pts if float(r) > 1e-5]
    if len(outer_wall) < 2:
        return rev_op
    outer_wall.sort(key=lambda item: item[1])
    max_outer_r = max(r for r, _ in outer_wall)
    # Scale wall thickness clamps proportionally to vessel radius (supports jewelry..furniture)
    min_wall_bound = max(0.001, min(0.0035, 0.06 * max_outer_r))
    max_wall_bound = max(0.015, 0.35 * max_outer_r)
    wall_m = float(np.clip(cavity.wall_thickness_m, min_wall_bound, max_wall_bound))
    min_inner_r = max(0.001, min(0.004, 0.12 * max_outer_r))
    if max_outer_r - wall_m < min_inner_r:
        return rev_op

    above_floor = [(r, y) for r, y in outer_wall if y >= y_floor - 1e-5]
    if len(above_floor) < 2:
        r_top = outer_wall[-1][0]
        above_floor = [(r_top, y_floor), (r_top, y_top)]

    r_at_floor = above_floor[0][0]
    inner_wall: list[tuple[float, float]] = []
    for r_out, y_val in reversed(above_floor):
        r_in = max(min_inner_r, r_out - wall_m)
        inner_wall.append((round(r_in, 6), round(y_val, 6)))
    r_floor_in = max(min_inner_r, r_at_floor - wall_m)
    if abs(inner_wall[-1][1] - y_floor) > 1e-4:
        inner_wall.append((round(r_floor_in, 6), round(y_floor, 6)))

    hollow_profile: list[tuple[float, float]] = [
        (0.0, round(y_bot, 6)),
        *[(round(r, 6), round(y, 6)) for r, y in outer_wall],
        *inner_wall,
        (0.0, round(y_floor, 6)),
    ]
    safe_min_wall_mm = round(max(0.8, wall_m * 1000.0 - 0.6), 2)
    return rev_op.model_copy(
        update={
            "profile_rz": hollow_profile,
            "min_wall_mm": safe_min_wall_mm,
        }
    )


def build_hollow_c_handle_loft(
    front_mask: np.ndarray,
    *,
    metric_bbox_m: tuple[float, float, float],
    side: str = "right",
    tube_radius_m: float | None = None,
    open_ends: bool = False,
) -> QuadLoftOp:
    """Build a hollow C-shaped handle ``QuadLoftOp`` with proportional scale bounds."""
    fm = np.asarray(front_mask, dtype=bool)
    ys, xs = np.nonzero(fm)
    if len(ys) == 0 or len(xs) == 0:
        raise ContractValidationError(
            "Cannot build C-handle QuadLoft from an empty foreground mask.",
            agent_fix_hint="Provide a non-empty boolean front silhouette mask.",
        )
    bx, by, bz = metric_bbox_m
    y0, y1 = int(np.min(ys)), int(np.max(ys))
    x0, x1 = int(np.min(xs)), int(np.max(xs))
    span_x = max(x1 - x0 + 1, 1)
    side_sign = 1.0 if side != "left" else -1.0

    # Proportional bounds: preserves mug-scale ~5.5-8mm while supporting small & large assets
    r_lo = max(0.0005, 0.08 * bx)
    r_hi = max(r_lo * 1.5, 0.32 * bx)
    if tube_radius_m is not None:
        r_tube = float(np.clip(tube_radius_m, r_lo, r_hi))
    else:
        r_tube = float(np.clip(0.22 * bx, r_lo, min(r_hi, 0.28 * bx)))
    r_tube_z = float(np.clip(r_tube * 0.85, max(0.0004, 0.06 * bz), 0.48 * bz))
    embed_depth = max(0.001, 0.12 * bx)
    x_embed = -side_sign * (0.5 * bx + embed_depth)
    t_samples = (0.08, 0.20, 0.35, 0.50, 0.65, 0.80, 0.92)
    spine: list[tuple[float, float, float]] = []
    radii: list[tuple[float, float]] = []
    for idx, t_frac in enumerate(t_samples):
        y_local = (0.5 - t_frac) * by
        if idx == 0 or idx == len(t_samples) - 1:
            x_local = x_embed
        else:
            row_y = round(y0 + t_frac * (y1 - y0))
            row_lo = max(y0, row_y - 2)
            row_hi = min(y1 + 1, row_y + 3)
            _, rxs = np.nonzero(fm[row_lo:row_hi, :])
            if len(rxs) > 0:
                far_px = float(np.max(rxs)) if side_sign > 0 else float(np.min(rxs))
                far_norm = (far_px - 0.5 * (x0 + x1)) / float(span_x)
                x_far_m = far_norm * bx
                x_local = x_far_m - side_sign * r_tube
                min_out = side_sign * max(0.0, 0.10 * bx)
                x_local = max(x_local, min_out) if side_sign > 0 else min(x_local, min_out)
            else:
                arc = math.sin(math.pi * t_frac)
                x_local = side_sign * ((0.5 * bx - r_tube) * arc)
        spine.append((round(x_local, 6), round(y_local, 6), 0.0))
        radii.append((round(r_tube, 6), round(r_tube_z, 6)))

    return QuadLoftOp(
        spine_3d=spine,
        radii_profile_m=radii,
        ring_vertex_count=16,
        open_start_ring=open_ends,
        open_end_ring=open_ends,
        closed_loop=False,
    )


__all__ = [
    "HollowCavitySpec",
    "apply_hollow_cavity_to_revolve",
    "build_hollow_c_handle_loft",
    "evaluate_ortho_view_ious",
]
