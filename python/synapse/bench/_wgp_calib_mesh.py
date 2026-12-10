# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Mesh mass, topology, and exact surface-Chamfer helpers for ``WGP-Calib-v1``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from synapse.metrics.roundtrip import sample_mesh_surface


@dataclass(frozen=True)
class MeshMassAndTopology:
    """Independent welded mass, orientation, and topological invariants of a triangle mesh."""

    welded_vertices: int
    valid_faces: int
    unique_edges: int
    boundary_edges: int
    non_manifold_edges: int
    open_loop_count: int
    euler_chi: int
    signed_volume_m3: float
    surface_area_m2: float
    centroid_m: tuple[float, float, float]
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]


def compute_mesh_mass_and_topology(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    weld_tol_m: float = 1e-6,
) -> MeshMassAndTopology:
    """Compute welded Euler characteristic, edge manifoldness, signed volume & surface area."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        z3 = (0.0, 0.0, 0.0)
        return MeshMassAndTopology(0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, z3, z3, z3)

    inv_tol = 1.0 / max(weld_tol_m, 1e-8)
    q = np.rint(v * inv_tol).astype(np.int64)
    vmap: dict[tuple[int, int, int], int] = {}
    remap = np.empty(len(v), dtype=np.int64)
    for i in range(len(v)):
        key = (int(q[i, 0]), int(q[i, 1]), int(q[i, 2]))
        idx = vmap.get(key)
        if idx is None:
            idx = len(vmap)
            vmap[key] = idx
        remap[i] = idx
    n_unique_v = len(vmap)

    a = v[f[:, 0]]
    b = v[f[:, 1]]
    c = v[f[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)
    tri_cross = np.cross(b - a, c - a)
    tri_areas = 0.5 * np.linalg.norm(tri_cross, axis=1)
    surf_area = float(np.sum(tri_areas))
    tri_centers = (a + b + c) / 3.0
    if surf_area > 1e-12:
        cent_arr = np.sum(tri_centers * tri_areas[:, None], axis=0) / surf_area
    else:
        cent_arr = np.mean(v, axis=0)

    wf = remap[f]
    non_deg = (wf[:, 0] != wf[:, 1]) & (wf[:, 1] != wf[:, 2]) & (wf[:, 2] != wf[:, 0])
    wf = wf[non_deg]

    edge_counts: dict[tuple[int, int], int] = {}
    for tri in wf.tolist():
        for e0, e1 in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            ek = (e0, e1) if e0 < e1 else (e1, e0)
            edge_counts[ek] = edge_counts.get(ek, 0) + 1

    boundary_adj: dict[int, list[int]] = {}
    boundary_edges = 0
    non_manifold_edges = 0
    for (u, w), cnt in edge_counts.items():
        if cnt == 1:
            boundary_edges += 1
            boundary_adj.setdefault(u, []).append(w)
            boundary_adj.setdefault(w, []).append(u)
        elif cnt > 2:
            non_manifold_edges += 1

    visited: set[int] = set()
    open_loops = 0
    for node in boundary_adj:
        if node in visited:
            continue
        open_loops += 1
        stack = [node]
        visited.add(node)
        while stack:
            cur = stack.pop()
            for nb in boundary_adj.get(cur, ()):
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)

    euler_chi = n_unique_v - len(edge_counts) + len(wf)
    bmin = np.min(v, axis=0)
    bmax = np.max(v, axis=0)
    return MeshMassAndTopology(
        welded_vertices=n_unique_v,
        valid_faces=len(wf),
        unique_edges=len(edge_counts),
        boundary_edges=boundary_edges,
        non_manifold_edges=non_manifold_edges,
        open_loop_count=open_loops,
        euler_chi=euler_chi,
        signed_volume_m3=signed_vol,
        surface_area_m2=surf_area,
        centroid_m=(float(cent_arr[0]), float(cent_arr[1]), float(cent_arr[2])),
        bounds_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        bounds_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
    )


def _point_to_triangles_min_dist(
    pts: np.ndarray, verts: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    """Exact Euclidean distance from each 3D point in ``pts`` (P, 3) to triangle mesh (verts, faces)."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    a = v[f[:, 0]]
    b = v[f[:, 1]]
    c = v[f[:, 2]]
    ab = b - a
    ac = c - a
    bc = c - b
    ab_len2 = np.maximum(np.sum(ab * ab, axis=1), 1e-18)
    ac_len2 = np.maximum(np.sum(ac * ac, axis=1), 1e-18)
    bc_len2 = np.maximum(np.sum(bc * bc, axis=1), 1e-18)
    fn = np.cross(ab, ac)
    fn_len2 = np.maximum(np.sum(fn * fn, axis=1), 1e-18)
    fn_unit = fn / np.sqrt(fn_len2)[:, None]

    out = np.full(len(pts), float("inf"), dtype=np.float64)
    chunk = 64
    for s in range(0, len(pts), chunk):
        p = pts[s : s + chunk]
        ap = p[:, None, :] - a[None, :, :]
        d_plane = np.sum(ap * fn_unit[None, :, :], axis=2)
        proj = p[:, None, :] - d_plane[:, :, None] * fn_unit[None, :, :]
        c0 = np.sum(np.cross(ab[None, :, :], proj - a[None, :, :]) * fn[None, :, :], axis=2)
        c1 = np.sum(np.cross(bc[None, :, :], proj - b[None, :, :]) * fn[None, :, :], axis=2)
        c2 = np.sum(np.cross(-ac[None, :, :], proj - c[None, :, :]) * fn[None, :, :], axis=2)
        inside = (c0 >= -1e-12) & (c1 >= -1e-12) & (c2 >= -1e-12)
        dist2 = np.where(inside, d_plane * d_plane, float("inf"))

        t_ab = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab_len2[None, :], 0.0, 1.0)
        e_ab = ap - t_ab[:, :, None] * ab[None, :, :]
        dist2 = np.minimum(dist2, np.sum(e_ab * e_ab, axis=2))

        t_ac = np.clip(np.sum(ap * ac[None, :, :], axis=2) / ac_len2[None, :], 0.0, 1.0)
        e_ac = ap - t_ac[:, :, None] * ac[None, :, :]
        dist2 = np.minimum(dist2, np.sum(e_ac * e_ac, axis=2))

        bp = p[:, None, :] - b[None, :, :]
        t_bc = np.clip(np.sum(bp * bc[None, :, :], axis=2) / bc_len2[None, :], 0.0, 1.0)
        e_bc = bp - t_bc[:, :, None] * bc[None, :, :]
        dist2 = np.minimum(dist2, np.sum(e_bc * e_bc, axis=2))

        out[s : s + chunk] = np.sqrt(np.maximum(np.min(dist2, axis=1), 0.0))
    return out


def _surface_chamfer_mm(
    v_a: np.ndarray,
    f_a: np.ndarray,
    v_b: np.ndarray,
    f_b: np.ndarray,
    *,
    num_samples: int = 320,
) -> float:
    """Exact bidirectional point-to-triangle surface Chamfer distance (mm), zero MC floor."""
    if len(v_a) == 0 or len(f_a) == 0 or len(v_b) == 0 or len(f_b) == 0:
        return 999.0
    pa = sample_mesh_surface(v_a, f_a, num_samples=num_samples, seed=42)
    pb = sample_mesh_surface(v_b, f_b, num_samples=num_samples, seed=42)
    d_a2b = _point_to_triangles_min_dist(pa, v_b, f_b)
    d_b2a = _point_to_triangles_min_dist(pb, v_a, f_a)
    return 0.5 * (float(np.mean(d_a2b)) + float(np.mean(d_b2a))) * 1000.0
