# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Pure-NumPy exact 2D EDT, PCHIP monotone cubic SDF interpolation & open boundary loop extraction.

Tier-2 numerical kernel backing SYN-RFC-0077 PR-BP02 (zero scipy/cv2 dependency):
- Felzenszwalb-Huttenlocher (2012) exact squared Euclidean distance transform in O(H * W).
- Fritsch-Carlson PCHIP monotone cubic Hermite interpolation (zero Gibbs overshoot at bifurcations
  such as palm-to-five-fingers or mug base-to-hollow-cavity).
- 2D 4-connected component counter for micro-separation & finger-gap verification.
- Oriented open-boundary loop tracer for ``NEG-BP05`` interface socket preservation.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class OpenBoundaryLoop:
    """Closed chain of boundary vertices forming an open interface ring on a mesh."""

    loop_index: int
    vertex_indices: tuple[int, ...]
    centroid_xyz: tuple[float, float, float]
    mean_radius_m: float
    mean_normal_xyz: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "loop_index": self.loop_index,
            "vertex_count": len(self.vertex_indices),
            "centroid_xyz": [round(v, 5) for v in self.centroid_xyz],
            "mean_radius_m": round(self.mean_radius_m, 5),
            "mean_normal_xyz": [round(v, 5) for v in self.mean_normal_xyz],
        }


def _edt_1d(f: np.ndarray) -> np.ndarray:
    """Exact 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012)."""
    n = int(f.shape[0])
    v = np.zeros(n, dtype=np.int64)
    z = np.empty(n + 1, dtype=np.float64)
    k = 0
    v[0] = 0
    z[0] = -np.inf
    z[1] = np.inf
    f64 = f.astype(np.float64, copy=False)

    for q in range(1, n):
        fq = float(f64[q])
        while True:
            vk = int(v[k])
            s = ((fq + q * q) - (float(f64[vk]) + vk * vk)) / (2.0 * (q - vk))
            if s <= z[k]:
                k -= 1
                if k < 0:
                    k = 0
                    break
            else:
                break
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = np.inf

    out = np.empty(n, dtype=np.float64)
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        dq = float(q - int(v[k]))
        out[q] = dq * dq + float(f64[int(v[k])])
    return out


def euclidean_distance_transform_2d(foreground_mask: np.ndarray) -> np.ndarray:
    """Exact 2D Euclidean distance from each True pixel to the nearest False pixel (in pixels)."""
    mask = np.asarray(foreground_mask, dtype=bool)
    h, w = mask.shape
    if not np.any(mask):
        return np.zeros((h, w), dtype=np.float32)
    if np.all(mask):
        return np.full((h, w), float(max(h, w)), dtype=np.float32)

    inf_val = float((h + w) * (h + w))
    grid = np.where(mask, inf_val, 0.0).astype(np.float64)

    # Pass 1: along columns (Y)
    pass1 = np.empty_like(grid)
    for x in range(w):
        pass1[:, x] = _edt_1d(grid[:, x])

    # Pass 2: along rows (X)
    pass2 = np.empty_like(pass1)
    for y in range(h):
        pass2[y, :] = _edt_1d(pass1[y, :])

    dist: np.ndarray = np.sqrt(np.maximum(pass2, 0.0)).astype(np.float32)
    return dist


def signed_distance_2d(
    solid_mask: np.ndarray,
    *,
    pixel_size: float = 1.0,
    truncate_px: float | None = 6.0,
) -> np.ndarray:
    """Compute exact 2D (optionally truncated) signed distance field.

    Negative inside solid material, positive in air/cavities. Symmetric narrow-band
    truncation prevents empty slices (where unbounded EDT equals ``max(H, W)``) from
    overwhelming thin structures such as separated fingers during PCHIP interpolation.
    """
    solid = np.asarray(solid_mask, dtype=bool)
    outside_dist = euclidean_distance_transform_2d(~solid)
    inside_dist = euclidean_distance_transform_2d(solid)
    sdf = np.where(solid, -(inside_dist - 0.5), outside_dist - 0.5)
    if truncate_px is not None and truncate_px > 0.0:
        lim = float(truncate_px)
        sdf = np.clip(sdf, -lim, lim)
    out: np.ndarray = (sdf * float(pixel_size)).astype(np.float32)
    return out


def interpolate_sdf_stack_pchip(
    t_src: np.ndarray,
    sdf_src: np.ndarray,
    t_dst: np.ndarray,
) -> np.ndarray:
    """Vectorized Fritsch-Carlson PCHIP monotone cubic interpolation along axis 0.

    Args:
        t_src: Strictly ascending source coordinates, shape ``(N,)``.
        sdf_src: Source 2D SDF stack, shape ``(N, H, W)``.
        t_dst: Target coordinates (e.g. 512 layers), shape ``(M,)``.

    Returns:
        Interpolated SDF stack of shape ``(M, H, W)`` float32 without overshoot.
    """
    ts = np.asarray(t_src, dtype=np.float64)
    ys = np.asarray(sdf_src, dtype=np.float64)
    td = np.asarray(t_dst, dtype=np.float64)
    n, h, w = ys.shape
    m = int(td.shape[0])

    if n == 1:
        return np.broadcast_to(ys[0:1], (m, h, w)).astype(np.float32).copy()

    if n == 2:
        span = max(float(ts[1] - ts[0]), 1e-9)
        alpha = np.clip((td - ts[0]) / span, 0.0, 1.0).reshape(m, 1, 1)
        out2: np.ndarray = ((1.0 - alpha) * ys[0:1] + alpha * ys[1:2]).astype(np.float32)
        return out2

    hs = np.diff(ts)  # (N-1,)
    deltas = np.diff(ys, axis=0) / hs[:, None, None]  # (N-1, H, W)

    # Compute Fritsch-Carlson monotone slopes d at each knot (N, H, W)
    slopes = np.zeros_like(ys)
    # Interior knots: weighted harmonic mean when adjacent secants share sign
    for k in range(1, n - 1):
        d0 = deltas[k - 1]
        d1 = deltas[k]
        same_sign = (d0 * d1) > 0.0
        w1 = 2.0 * hs[k] + hs[k - 1]
        w2 = hs[k] + 2.0 * hs[k - 1]
        denom = np.where(
            same_sign,
            (w1 / np.where(same_sign, d0, 1.0)) + (w2 / np.where(same_sign, d1, 1.0)),
            1.0,
        )
        slopes[k] = np.where(same_sign, (w1 + w2) / denom, 0.0)

    # Endpoint one-sided shape-preserving slopes
    def _endpoint_slope(h0: float, h1: float, del0: np.ndarray, del1: np.ndarray) -> np.ndarray:
        d = ((2.0 * h0 + h1) * del0 - h0 * del1) / max(h0 + h1, 1e-12)
        d = np.where((d * del0) <= 0.0, 0.0, d)
        opp = ((del0 * del1) <= 0.0) & (np.abs(d) > 3.0 * np.abs(del0))
        d = np.where(opp, 3.0 * del0, d)
        return d

    slopes[0] = _endpoint_slope(float(hs[0]), float(hs[1]), deltas[0], deltas[1])
    slopes[n - 1] = _endpoint_slope(float(hs[-1]), float(hs[-2]), deltas[-1], deltas[-2])

    # Evaluate cubic Hermite basis at each t_dst
    out = np.empty((m, h, w), dtype=np.float32)
    t_clamped = np.clip(td, ts[0], ts[-1])
    seg_idx = np.clip(np.searchsorted(ts, t_clamped, side="right") - 1, 0, n - 2)

    for i in range(m):
        idx = int(seg_idx[i])
        hk = float(hs[idx])
        s = (float(t_clamped[i]) - float(ts[idx])) / max(hk, 1e-12)
        s2 = s * s
        s3 = s2 * s
        h00 = 2.0 * s3 - 3.0 * s2 + 1.0
        h10 = s3 - 2.0 * s2 + s
        h01 = -2.0 * s3 + 3.0 * s2
        h11 = s3 - s2
        val = (
            h00 * ys[idx] + h10 * hk * slopes[idx] + h01 * ys[idx + 1] + h11 * hk * slopes[idx + 1]
        )
        out[i] = val.astype(np.float32)
    return out


def count_connected_components_2d(binary_mask: np.ndarray, *, min_pixels: int = 4) -> int:
    """Count distinct 4-connected foreground components with at least ``min_pixels`` pixels."""
    mask = np.asarray(binary_mask, dtype=bool)
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    count = 0
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or visited[y, x]:
                continue
            q: deque[tuple[int, int]] = deque([(y, x)])
            visited[y, x] = True
            area = 0
            while q:
                cy, cx = q.popleft()
                area += 1
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
            if area >= min_pixels:
                count += 1
    return count


def extract_open_boundary_loops(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> list[OpenBoundaryLoop]:
    """Trace closed open-boundary edge loops (edges with incidence == 1) on a triangle mesh."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        return []

    undirected_counts: Counter[tuple[int, int]] = Counter()
    directed_edges: list[tuple[int, int]] = []
    for tri in f:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, w in ((a, b), (b, c), (c, a)):
            key = (u, w) if u < w else (w, u)
            undirected_counts[key] += 1
            directed_edges.append((u, w))

    adj: dict[int, list[int]] = defaultdict(list)
    for u, w in directed_edges:
        key = (u, w) if u < w else (w, u)
        if undirected_counts[key] == 1:
            adj[u].append(w)

    if not adj:
        return []

    visited_edges: set[tuple[int, int]] = set()
    loops: list[OpenBoundaryLoop] = []
    for start_v in sorted(adj):
        for next_v in adj[start_v]:
            if (start_v, next_v) in visited_edges:
                continue
            chain: list[int] = [start_v]
            curr_u, curr_w = start_v, next_v
            while (curr_u, curr_w) not in visited_edges:
                visited_edges.add((curr_u, curr_w))
                if curr_w == start_v:
                    break
                chain.append(curr_w)
                cands = [nv for nv in adj.get(curr_w, []) if (curr_w, nv) not in visited_edges]
                if not cands:
                    break
                curr_u, curr_w = curr_w, cands[0]

            if len(chain) < 3:
                continue
            pts = v[np.asarray(chain, dtype=np.int64)]
            centroid = np.mean(pts, axis=0)
            rel = pts - centroid
            radius = float(np.mean(np.linalg.norm(rel, axis=1)))
            # Newell normal estimate for the boundary loop plane
            shifted = np.roll(pts, -1, axis=0)
            cross_sum = np.sum(np.cross(pts - centroid, shifted - centroid), axis=0)
            n_len = float(np.linalg.norm(cross_sum))
            normal = cross_sum / n_len if n_len > 1e-12 else np.array([0.0, 1.0, 0.0])
            loops.append(
                OpenBoundaryLoop(
                    loop_index=len(loops),
                    vertex_indices=tuple(chain),
                    centroid_xyz=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
                    mean_radius_m=radius,
                    mean_normal_xyz=(float(normal[0]), float(normal[1]), float(normal[2])),
                )
            )
    return loops


__all__ = [
    "OpenBoundaryLoop",
    "count_connected_components_2d",
    "euclidean_distance_transform_2d",
    "extract_open_boundary_loops",
    "interpolate_sdf_stack_pchip",
    "signed_distance_2d",
]
