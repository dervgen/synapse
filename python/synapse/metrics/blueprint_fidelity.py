# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Blueprint-guided 3D fidelity metrics (Tier-1, pure NumPy, SYN-RFC-0077 PR-BP13B).

Provides deterministic, zero-external-dependency geometric fidelity metrics for
``BlueprintBench-v1``:
- ``compute_ortho_silhouette_iou``: 2D orthographic silhouette IoU vs blueprint views.
- ``compute_slice_section_iou``: 2D cross-section IoU between SDF slice stack & target masks.
- ``compute_finger_separation_score``: 4-connected island count ratio for fine micro-structures.
- ``compute_blueprint_fidelity_metrics``: Aggregated scorecard & hard-gate evaluation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError

_ORTHO_AXES: dict[str, tuple[int, int, float, float]] = {
    # view_id -> (u_axis_idx, v_axis_idx, u_sign, v_sign)
    "front": (0, 1, 1.0, 1.0),
    "back": (0, 1, -1.0, 1.0),
    "right": (2, 1, -1.0, 1.0),
    "left": (2, 1, 1.0, 1.0),
    "top": (0, 2, 1.0, -1.0),
    "bottom": (0, 2, 1.0, 1.0),
}


@dataclass(frozen=True)
class BlueprintFidelityScorecard:
    """Quantitative geometric & structural fidelity scorecard for a blueprint-grown mesh."""

    ortho_silhouette_iou: float
    slice_section_iou: float
    finger_separation_score: float
    detected_micro_components: int
    is_manifold: bool
    quad_ratio: float = 0.0
    seam_max_gap_mm: float = 0.0
    hair_penetration_ratio: float = 0.0
    per_view_iou: dict[str, float] = field(default_factory=dict)
    passed_gates: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "ortho_silhouette_iou": round(self.ortho_silhouette_iou, 6),
            "slice_section_iou": round(self.slice_section_iou, 6),
            "finger_separation_score": round(self.finger_separation_score, 6),
            "detected_micro_components": int(self.detected_micro_components),
            "is_manifold": self.is_manifold,
            "quad_ratio": round(self.quad_ratio, 6),
            "seam_max_gap_mm": round(self.seam_max_gap_mm, 5),
            "hair_penetration_ratio": round(self.hair_penetration_ratio, 6),
            "per_view_iou": {k: round(v, 6) for k, v in self.per_view_iou.items()},
            "passed_gates": self.passed_gates,
        }


def _resize_bool_mask(mask: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    src = np.asarray(mask, dtype=bool)
    sh, sw = src.shape[:2]
    if sh == out_h and sw == out_w:
        return src
    ys = np.linspace(0, max(sh - 1, 0), out_h).round().astype(np.int64)
    xs = np.linspace(0, max(sw - 1, 0), out_w).round().astype(np.int64)
    return src[np.ix_(ys, xs)]


def _binary_iou(pred: np.ndarray, target: np.ndarray) -> float:
    p = np.asarray(pred, dtype=bool)
    t = np.asarray(target, dtype=bool)
    if p.shape != t.shape:
        p = _resize_bool_mask(p, t.shape[0], t.shape[1])
    inter = int(np.sum(p & t))
    union = int(np.sum(p | t))
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def rasterize_mesh_ortho_mask(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    view: str = "front",
    grid_size: int = 96,
    bbox_min: np.ndarray | None = None,
    bbox_max: np.ndarray | None = None,
) -> np.ndarray:
    """Rasterize a triangle mesh into a binary ``[grid_size, grid_size]`` orthographic silhouette mask."""
    mask = np.zeros((grid_size, grid_size), dtype=bool)
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if len(verts) == 0 or len(tris) == 0:
        return mask

    if view not in _ORTHO_AXES:
        raise ContractValidationError(
            f"Unsupported orthographic view '{view}'.",
            agent_fix_hint=f"Use one of {sorted(_ORTHO_AXES.keys())}.",
        )
    u_ax, v_ax, u_sign, v_sign = _ORTHO_AXES[view]
    bmin = np.min(verts, axis=0) if bbox_min is None else np.asarray(bbox_min, dtype=np.float64)
    bmax = np.max(verts, axis=0) if bbox_max is None else np.asarray(bbox_max, dtype=np.float64)
    center = 0.5 * (bmin + bmax)
    half_u = max(0.5 * float(bmax[u_ax] - bmin[u_ax]), 1e-6)
    half_v = max(0.5 * float(bmax[v_ax] - bmin[v_ax]), 1e-6)

    u_norm = ((verts[:, u_ax] - center[u_ax]) * u_sign) / (2.0 * half_u) + 0.5
    v_norm = 0.5 - ((verts[:, v_ax] - center[v_ax]) * v_sign) / (2.0 * half_v)
    px = u_norm * float(grid_size - 1)
    py = v_norm * float(grid_size - 1)

    tri_x = px[tris]
    tri_y = py[tris]
    span = np.maximum(
        np.max(tri_x, axis=1) - np.min(tri_x, axis=1),
        np.max(tri_y, axis=1) - np.min(tri_y, axis=1),
    )

    small = span <= 3.5
    if np.any(small):
        sx = tri_x[small]
        sy = tri_y[small]
        pts_x = np.concatenate(
            [
                sx[:, 0],
                sx[:, 1],
                sx[:, 2],
                0.5 * (sx[:, 0] + sx[:, 1]),
                0.5 * (sx[:, 1] + sx[:, 2]),
                0.5 * (sx[:, 2] + sx[:, 0]),
                (sx[:, 0] + sx[:, 1] + sx[:, 2]) / 3.0,
            ]
        )
        pts_y = np.concatenate(
            [
                sy[:, 0],
                sy[:, 1],
                sy[:, 2],
                0.5 * (sy[:, 0] + sy[:, 1]),
                0.5 * (sy[:, 1] + sy[:, 2]),
                0.5 * (sy[:, 2] + sy[:, 0]),
                (sy[:, 0] + sy[:, 1] + sy[:, 2]) / 3.0,
            ]
        )
        ix = np.clip(np.rint(pts_x).astype(np.int64), 0, grid_size - 1)
        iy = np.clip(np.rint(pts_y).astype(np.int64), 0, grid_size - 1)
        mask[iy, ix] = True

    for fi in np.flatnonzero(~small):
        x0, x1, x2 = float(tri_x[fi, 0]), float(tri_x[fi, 1]), float(tri_x[fi, 2])
        y0, y1, y2 = float(tri_y[fi, 0]), float(tri_y[fi, 1]), float(tri_y[fi, 2])
        min_x = max(0, math.floor(min(x0, x1, x2)))
        max_x = min(grid_size - 1, math.ceil(max(x0, x1, x2)))
        min_y = max(0, math.floor(min(y0, y1, y2)))
        max_y = min(grid_size - 1, math.ceil(max(y0, y1, y2)))
        if max_x < min_x or max_y < min_y:
            continue
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-8:
            continue
        gx, gy = np.meshgrid(
            np.arange(min_x, max_x + 1, dtype=np.float64),
            np.arange(min_y, max_y + 1, dtype=np.float64),
        )
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        mask[min_y : max_y + 1, min_x : max_x + 1] |= inside

    return mask


def compute_ortho_silhouette_iou(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_masks: dict[str, np.ndarray],
    *,
    bbox_min: np.ndarray | None = None,
    bbox_max: np.ndarray | None = None,
) -> tuple[float, dict[str, float]]:
    """Compute mean & per-view orthographic silhouette IoU against blueprint masks."""
    if not target_masks:
        return 1.0, {}
    per_view: dict[str, float] = {}
    for view_id, target in target_masks.items():
        t_arr = np.asarray(target, dtype=bool)
        gsize = max(16, min(128, int(max(t_arr.shape[:2]))))
        rendered = rasterize_mesh_ortho_mask(
            vertices,
            faces,
            view=view_id,
            grid_size=gsize,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
        )
        per_view[view_id] = _binary_iou(rendered, t_arr)
    mean_iou = float(np.mean(list(per_view.values())))
    return mean_iou, per_view


def compute_slice_section_iou(
    sdf_volume: np.ndarray,
    target_masks: np.ndarray,
    t_values: np.ndarray,
    *,
    axis: str = "Y",
) -> float:
    """Compare cross-sections of a 3D SDF volume ``[nx, ny, nz]`` against ``[N, H, W]`` masks."""
    vol = np.asarray(sdf_volume, dtype=np.float32)
    targets = np.asarray(target_masks, dtype=bool)
    ts = np.asarray(t_values, dtype=np.float64)
    if vol.ndim != 3 or targets.ndim != 3 or len(ts) == 0:
        raise ContractValidationError(
            f"Invalid shapes for slice IoU: vol={vol.shape}, targets={targets.shape}, ts={ts.shape}.",
            agent_fix_hint="Pass a 3D SDF volume [nx, ny, nz], [N, H, W] bool masks, and [N] t_values.",
        )

    ax_idx = {"X": 0, "Y": 1, "Z": 2}.get(axis.upper())
    if ax_idx is None:
        raise ContractValidationError(
            f"Unsupported slice axis '{axis}'.",
            agent_fix_hint="Use 'X', 'Y', or 'Z'.",
        )
    dim_len = vol.shape[ax_idx]
    ious: list[float] = []
    for i, t in enumerate(ts):
        if i >= len(targets):
            break
        sl_idx = int(np.clip(round(float(t) * (dim_len - 1)), 0, dim_len - 1))
        if ax_idx == 0:
            pred = vol[sl_idx, :, :] <= 0.0
        elif ax_idx == 1:
            pred = vol[:, sl_idx, :] <= 0.0
        else:
            pred = vol[:, :, sl_idx] <= 0.0
        ious.append(_binary_iou(pred, targets[i]))
    return float(np.mean(ious)) if ious else 0.0


def compute_finger_separation_score(
    slice_mask: np.ndarray,
    *,
    expected_components: int = 5,
    min_component_px: int = 4,
) -> tuple[float, int]:
    """Count distinct 4-connected solid islands in a cross-section (e.g. 5 separated fingers)."""
    if expected_components <= 0:
        raise ContractValidationError(
            f"expected_components must be > 0, got {expected_components}.",
            agent_fix_hint="Pass expected_components=5 for a five-finger hand cross-section.",
        )
    m = np.asarray(slice_mask, dtype=bool)
    h, w = m.shape[:2]
    visited = np.zeros((h, w), dtype=bool)
    found = 0
    for y in range(h):
        for x in range(w):
            if not m[y, x] or visited[y, x]:
                continue
            stack = [(y, x)]
            visited[y, x] = True
            count = 0
            while stack:
                cy, cx = stack.pop()
                count += 1
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
            if count >= min_component_px:
                found += 1
    score = float(min(found, expected_components)) / float(expected_components)
    return score, found


def compute_blueprint_fidelity_metrics(
    *,
    ortho_silhouette_iou: float,
    slice_section_iou: float,
    is_manifold: bool,
    finger_separation_score: float = 1.0,
    detected_micro_components: int = 1,
    quad_ratio: float = 0.0,
    seam_max_gap_mm: float = 0.0,
    hair_penetration_ratio: float = 0.0,
    per_view_iou: dict[str, float] | None = None,
    min_ortho_iou: float = 0.85,
    min_slice_iou: float = 0.80,
    max_hair_penetration: float = 0.005,
) -> BlueprintFidelityScorecard:
    """Build a ``BlueprintFidelityScorecard`` and evaluate SYN-RFC-0077 hard quality gates."""
    passed = (
        is_manifold
        and ortho_silhouette_iou >= min_ortho_iou
        and slice_section_iou >= min_slice_iou
        and hair_penetration_ratio <= max_hair_penetration
    )
    return BlueprintFidelityScorecard(
        ortho_silhouette_iou=ortho_silhouette_iou,
        slice_section_iou=slice_section_iou,
        finger_separation_score=finger_separation_score,
        detected_micro_components=detected_micro_components,
        is_manifold=is_manifold,
        quad_ratio=quad_ratio,
        seam_max_gap_mm=seam_max_gap_mm,
        hair_penetration_ratio=hair_penetration_ratio,
        per_view_iou=dict(per_view_iou or {}),
        passed_gates=passed,
    )


__all__ = [
    "BlueprintFidelityScorecard",
    "compute_blueprint_fidelity_metrics",
    "compute_finger_separation_score",
    "compute_ortho_silhouette_iou",
    "compute_slice_section_iou",
    "rasterize_mesh_ortho_mask",
]
