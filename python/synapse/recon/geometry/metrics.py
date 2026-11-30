"""Differential and topological mesh quality metrics.

Pure-Python Ground Truth Oracle metrics extracted from ``synapse.recon.geometry``.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from synapse.recon.geometry.intersections import check_self_intersections
from synapse.recon.geometry.topology import check_degenerate_faces, compute_normals
from synapse.recon.geometry.uv import _compute_face_normals

logger = logging.getLogger(__name__)


def compute_euler_characteristic(vertices: np.ndarray, faces: np.ndarray) -> int:
    """Compute Euler characteristic chi = V - E + F of the mesh.

    For closed 2-manifold surfaces of genus g, chi = 2 - 2g.
    For a genus-0 sphere-like watertight mesh, chi = 2.

    Only vertices actually referenced by *faces* are counted in ``V`` so that
    unreferenced orphan vertices in the buffer do not corrupt ``chi``.

    Args:
        vertices: Vertex positions, shape (V, 3).
        faces: Triangle or quad indices, shape (F, 3) or (F, 4).

    Returns:
        Integer Euler characteristic chi.
    """
    v = np.asarray(vertices)
    f = np.asarray(faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0 or f.ndim != 2 or f.shape[1] < 3:
        return 0

    k = f.shape[1]
    edges_parts = [
        np.stack([f[:, i], f[:, (i + 1) % k]], axis=1)
        for i in range(k)
    ]
    all_edges = np.concatenate(edges_parts, axis=0)
    # Exclude self-loops, canonicalise undirected edges, deduplicate vectorised
    all_edges = all_edges[all_edges[:, 0] != all_edges[:, 1]]
    if len(all_edges) > 0:
        sorted_edges = np.sort(all_edges, axis=1)
        unique_edges = np.unique(sorted_edges, axis=0)
        num_e = int(len(unique_edges))
    else:
        num_e = 0

    num_v = int(np.unique(f).size)
    num_f = int(len(f))
    return int(num_v - num_e + num_f)


def count_non_manifold_edges(vertices: np.ndarray, faces: np.ndarray) -> int:
    """Count the exact number of non-manifold edges in a polygon mesh.

    Delegates to ``aether_geo.count_non_manifold_edges`` when exposed by the
    compiled native extension, with pure-Python Oracle fallback.

    An edge is non-manifold if:
    1. It is shared by more than 2 faces (branching edge).
    2. It has conflicting orientation (traversed in the same direction by >= 2 faces).

    Args:
        vertices: Vertex positions, shape (V, 3).
        faces: Triangle or quad indices, shape (F, 3) or (F, 4).

    Returns:
        Count of non-manifold undirected edges (>= 0).
    """
    f = np.asarray(faces, dtype=np.int64)
    if len(f) == 0:
        return 0

    from synapse.bridge.aether_bridge import get_aether_geo

    geo = get_aether_geo()
    if geo is not None and hasattr(geo, "count_non_manifold_edges"):
        try:
            v_arr = np.ascontiguousarray(vertices, dtype=np.float64)
            f_arr = np.ascontiguousarray(f, dtype=np.int64)
            return int(geo.count_non_manifold_edges(v_arr, f_arr))
        except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
            logger.debug("aether_geo count_non_manifold_edges failed, falling back to Python: %s", exc)

    edge_face_count: dict[tuple[int, int], int] = defaultdict(int)
    directed_half_edges: set[tuple[int, int]] = set()
    orientation_conflict_edges: set[tuple[int, int]] = set()

    num_verts_per_face = f.shape[1]
    for i in range(num_verts_per_face):
        next_i = (i + 1) % num_verts_per_face
        for u_raw, v_raw in zip(f[:, i], f[:, next_i], strict=True):
            u, v = int(u_raw), int(v_raw)
            if u == v:
                continue
            undirected = (min(u, v), max(u, v))
            edge_face_count[undirected] += 1
            if (u, v) in directed_half_edges:
                orientation_conflict_edges.add(undirected)
            else:
                directed_half_edges.add((u, v))

    non_manifold_count = 0
    for edge, count in edge_face_count.items():
        if count > 2 or edge in orientation_conflict_edges:
            non_manifold_count += 1

    return non_manifold_count


def count_non_manifold_vertices(vertices: np.ndarray, faces: np.ndarray) -> int:
    """Count non-manifold ("bowtie" / pinched) vertices in a polygon mesh.

    A vertex is 2-manifold iff its incident faces form a single connected fan
    via edges sharing that vertex. Vertices connecting multiple disconnected
    surface umbrellas (e.g. two tetrahedra meeting at one apex vertex) are
    flagged as non-manifold vertices even if every incident edge has degree <= 2.

    Args:
        vertices: Vertex positions, shape (V, 3).
        faces: Triangle or quad indices, shape (F, 3) or (F, 4).

    Returns:
        Count of non-manifold vertices (>= 0).
    """
    del vertices  # topology-only check; kept in signature for parity
    f = np.asarray(faces, dtype=np.int64)
    if len(f) == 0 or f.ndim != 2 or f.shape[1] < 3:
        return 0

    k = f.shape[1]
    # Build incident face lists per vertex and edge-to-face adjacency
    vert_to_faces: dict[int, list[int]] = defaultdict(list)
    edge_to_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi in range(len(f)):
        poly = [int(x) for x in f[fi]]
        seen_in_face: set[int] = set()
        for idx, vid in enumerate(poly):
            if vid not in seen_in_face:
                vert_to_faces[vid].append(fi)
                seen_in_face.add(vid)
            nxt = poly[(idx + 1) % k]
            if vid != nxt:
                edge_to_faces[(min(vid, nxt), max(vid, nxt))].append(fi)

    non_manifold_verts = 0
    for vid, inc_faces in vert_to_faces.items():
        if len(inc_faces) <= 1:
            continue
        inc_set = set(inc_faces)
        # Build local adjacency among incident faces via edges containing `vid`
        adj: dict[int, set[int]] = {fi: set() for fi in inc_faces}
        for fi in inc_faces:
            poly = [int(x) for x in f[fi]]
            for idx, v_cur in enumerate(poly):
                v_nxt = poly[(idx + 1) % k]
                if v_cur == vid or v_nxt == vid:
                    e = (min(v_cur, v_nxt), max(v_cur, v_nxt))
                    for nbr in edge_to_faces.get(e, ()):
                        if nbr != fi and nbr in inc_set:
                            adj[fi].add(nbr)
                            adj[nbr].add(fi)

        # Check single connected component via BFS
        visited: set[int] = set()
        stack = [inc_faces[0]]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            for nxt_f in adj[cur]:
                if nxt_f not in visited:
                    stack.append(nxt_f)
        if len(visited) != len(inc_set):
            non_manifold_verts += 1

    return non_manifold_verts


def _triangulate_faces(faces: np.ndarray) -> np.ndarray:
    """Fan-triangulate (F, K) faces to (F', 3)."""
    if faces.ndim != 2 or len(faces) == 0 or faces.shape[1] < 3:
        return np.empty((0, 3), dtype=np.int64)
    if faces.shape[1] == 3:
        return faces
    tris = [faces[:, [0, i, i + 1]] for i in range(1, faces.shape[1] - 1)]
    return np.concatenate(tris, axis=0)


def discrete_mean_curvature_variance(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> float:
    """Compute variance of discrete Laplace-Beltrami mean curvature magnitudes.

    Uses the cotangent-weighted Laplacian (``(Lv)_i = 0.5 * sum cot_ij (v_i - v_j)``)
    divided by barycentric Voronoi vertex area ``A_i`` to estimate per-vertex
    mean curvature ``|H_i| = 0.5 * ||(Lv)_i|| / A_i``. High variance across a
    mesh indicates uneven surface ripples or topological noise relative to
    smooth constant-curvature geometry (e.g. a smooth plane or sphere has ~0
    curvature variance).

    Args:
        vertices: Vertex positions, shape ``(V, 3)``.
        faces: Triangle or polygon indices, shape ``(F, K)``.

    Returns:
        Non-negative scalar variance of discrete mean curvature (0.0 if < 2 valid
        vertices).
    """
    v = np.asarray(vertices, dtype=np.float64)
    f_raw = np.asarray(faces, dtype=np.int64)
    f = _triangulate_faces(f_raw)
    if len(v) < 3 or len(f) < 2:
        return 0.0

    i0, i1, i2 = f[:, 0], f[:, 1], f[:, 2]
    v0, v1, v2 = v[i0], v[i1], v[i2]

    # Triangle edge vectors opposite to vertices 0, 1, 2
    e01 = v1 - v0
    e02 = v2 - v0
    e12 = v2 - v1

    tri_cross = np.cross(e01, e02)
    double_area = np.linalg.norm(tri_cross, axis=1)
    tri_area = 0.5 * double_area

    # Cotangent weights opposite to edges (1,2), (0,2), (0,1)
    # Using dot / ||cross|| with safe clamping for near-degenerate angles
    safe_da = np.where(double_area > 1e-12, double_area, 1.0)
    cot0 = np.where(double_area > 1e-12, np.sum(e01 * e02, axis=1) / safe_da, 0.0)
    cot1 = np.where(double_area > 1e-12, np.sum((-e01) * e12, axis=1) / safe_da, 0.0)
    cot2 = np.where(double_area > 1e-12, np.sum((-e02) * (-e12), axis=1) / safe_da, 0.0)
    cot0 = np.clip(cot0, -1e4, 1e4)
    cot1 = np.clip(cot1, -1e4, 1e4)
    cot2 = np.clip(cot2, -1e4, 1e4)

    laplacian = np.zeros_like(v, dtype=np.float64)
    # Opposite vertex 0 has edge (1, 2) with weight cot0
    diff12 = v1 - v2
    np.add.at(laplacian, i1, 0.5 * cot0[:, None] * diff12)
    np.add.at(laplacian, i2, -0.5 * cot0[:, None] * diff12)
    # Opposite vertex 1 has edge (2, 0) with weight cot1
    diff20 = v2 - v0
    np.add.at(laplacian, i2, 0.5 * cot1[:, None] * diff20)
    np.add.at(laplacian, i0, -0.5 * cot1[:, None] * diff20)
    # Opposite vertex 2 has edge (0, 1) with weight cot2
    diff01 = v0 - v1
    np.add.at(laplacian, i0, 0.5 * cot2[:, None] * diff01)
    np.add.at(laplacian, i1, -0.5 * cot2[:, None] * diff01)

    vert_area = np.zeros(len(v), dtype=np.float64)
    area_share = tri_area / 3.0
    np.add.at(vert_area, i0, area_share)
    np.add.at(vert_area, i1, area_share)
    np.add.at(vert_area, i2, area_share)

    ref_mask = np.zeros(len(v), dtype=bool)
    ref_mask[f.ravel()] = True
    valid_mask = ref_mask & (vert_area > 1e-12)

    # Identify interior (non-boundary) vertices when enough exist so open boundary
    # rings do not introduce spurious Laplace-Beltrami drift.
    e_all = np.concatenate(
        [
            np.sort(f[:, [0, 1]], axis=1),
            np.sort(f[:, [1, 2]], axis=1),
            np.sort(f[:, [2, 0]], axis=1),
        ],
        axis=0,
    )
    uniq_e, e_counts = np.unique(e_all, axis=0, return_counts=True)
    boundary_verts = uniq_e[e_counts == 1].ravel()
    interior_mask = valid_mask.copy()
    if len(boundary_verts) > 0:
        interior_mask[boundary_verts] = False
    eval_mask = interior_mask if int(np.sum(interior_mask)) >= 2 else valid_mask

    if int(np.sum(eval_mask)) < 2:
        return 0.0

    # Normal-projected signed mean curvature H_i = 0.5 * <(Lv)_i, n_i> / A_i.
    # Projecting onto smooth vertex normals eliminates in-plane tangential drift
    # on non-uniform triangulations while capturing hills (+) vs valleys (-).
    v_norms = np.asarray(compute_normals(v, f), dtype=np.float64)
    h_vals = (
        0.5
        * np.sum(laplacian[eval_mask] * v_norms[eval_mask], axis=1)
        / vert_area[eval_mask]
    )
    h_vals = h_vals[np.isfinite(h_vals)]
    if len(h_vals) < 2:
        return 0.0
    return float(np.var(h_vals))


def surface_roughness_var(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> float:
    """Compute surface roughness as the variance of interior edge dihedral angles (rad^2).

    A planar patch or uniform-dihedral polyhedron (e.g. regular tetrahedron/cube)
    exhibits ~0 dihedral angle variance, while noisy/bumpy reconstructed surfaces
    exhibit large variance across adjacent face normals.

    Args:
        vertices: Vertex positions, shape ``(V, 3)``.
        faces: Face indices, shape ``(F, K)``.

    Returns:
        Non-negative variance of dihedral angles in radians^2 (0.0 if < 2 interior
        edges).
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(v) < 3 or len(f) < 2 or f.ndim != 2 or f.shape[1] < 3:
        return 0.0

    face_norms = _compute_face_normals(v, f)
    k = f.shape[1]
    edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi in range(len(f)):
        poly = f[fi]
        for i in range(k):
            a, b = int(poly[i]), int(poly[(i + 1) % k])
            if a != b:
                edge_faces[(min(a, b), max(a, b))].append(fi)

    angles: list[float] = []
    for inc in edge_faces.values():
        if len(inc) == 2:
            f1, f2 = inc[0], inc[1]
            dot = float(np.clip(np.dot(face_norms[f1], face_norms[f2]), -1.0, 1.0))
            angles.append(float(np.arccos(dot)))

    if len(angles) < 2:
        return 0.0
    return float(np.var(np.asarray(angles, dtype=np.float64)))


def compute_boundary_edge_ratio(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> float:
    """Compute fraction of unique mesh edges that lie on an open boundary (count == 1).

    Args:
        vertices: Vertex positions, shape ``(V, 3)``.
        faces: Face indices, shape ``(F, K)`` with ``K >= 3``.

    Returns:
        Ratio of boundary undirected edges to total unique undirected edges in
        ``[0.0, 1.0]``. Returns ``0.0`` for empty or invalid face arrays.
    """
    del vertices  # boundary ratio is purely topological
    f = np.asarray(faces, dtype=np.int64)
    if len(f) == 0 or f.ndim != 2 or f.shape[1] < 3:
        return 0.0

    k = f.shape[1]
    edge_parts = [np.stack([f[:, i], f[:, (i + 1) % k]], axis=1) for i in range(k)]
    all_edges = np.concatenate(edge_parts, axis=0)
    all_edges = all_edges[all_edges[:, 0] != all_edges[:, 1]]
    if len(all_edges) == 0:
        return 0.0

    sorted_edges = np.sort(all_edges, axis=1)
    _, counts = np.unique(sorted_edges, axis=0, return_counts=True)
    if len(counts) == 0:
        return 0.0
    boundary_count = int(np.sum(counts == 1))
    return float(boundary_count / len(counts))


def extract_defect_face_mask(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    check_intersections: bool = True,
    include_boundary_faces: bool = True,
    min_area: float = 1e-8,
    max_aspect_ratio: float = 100.0,
) -> dict[str, Any]:
    """Extract a per-face boolean defect mask from geometric/topological anomalies.

    Identifies faces exhibiting any of:
      1. Degenerate geometry (zero/tiny area, high aspect ratio, out-of-bounds/non-finite)
      2. Non-manifold edges (degree > 2 or conflicting half-edge orientation) or
         pinched/bowtie non-manifold vertices
      3. Triangle-triangle self-intersections (when *check_intersections* is True)
      4. Open boundary edges (degree == 1, when *include_boundary_faces* is True)

    Args:
        vertices: Vertex positions, shape ``(V, 3)``.
        faces: Polygon face indices, shape ``(F, K)``.
        check_intersections: Include non-adjacent triangle self-intersections.
        include_boundary_faces: Include faces adjacent to open boundary edges.
        min_area: Minimum area threshold forwarded to :func:`check_degenerate_faces`.
        max_aspect_ratio: Max aspect ratio forwarded to :func:`check_degenerate_faces`.

    Returns:
        Dict containing:
          - ``face_mask``: ``bool`` array of shape ``(F,)``
          - ``defect_faces``: sorted ``intp`` array of defect face indices
          - ``reasons``: mapping from defect category to sorted face index list
          - ``summary``: counts and ratios for auditing
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    num_faces = int(len(f)) if f.ndim == 2 else 0
    if (
        num_faces == 0
        or v.ndim != 2
        or v.shape[1] != 3
        or f.ndim != 2
        or f.shape[1] < 3
    ):
        empty_mask = np.zeros(num_faces, dtype=bool)
        empty_idx = np.array([], dtype=np.intp)
        return {
            "face_mask": empty_mask,
            "defect_faces": empty_idx,
            "reasons": {
                "degenerate": [],
                "non_manifold": [],
                "self_intersecting": [],
                "open_boundary": [],
            },
            "summary": {
                "num_faces": num_faces,
                "num_defect_faces": 0,
                "defect_ratio": 0.0,
                "boundary_edge_ratio": 0.0,
            },
        }

    # 1. Degenerate faces
    degen_arr = check_degenerate_faces(
        v, f, min_area=min_area, max_aspect_ratio=max_aspect_ratio
    )
    degen_set = {int(idx) for idx in degen_arr}

    # 2. Edge/vertex manifold & boundary analysis
    k = f.shape[1]
    edge_to_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    directed_edges: dict[tuple[int, int], list[int]] = defaultdict(list)
    vert_to_faces: dict[int, list[int]] = defaultdict(list)

    for fi in range(num_faces):
        poly = [int(x) for x in f[fi]]
        seen_v: set[int] = set()
        for vid in poly:
            if vid not in seen_v:
                vert_to_faces[vid].append(fi)
                seen_v.add(vid)
        for i in range(k):
            u, w = poly[i], poly[(i + 1) % k]
            if u == w:
                continue
            edge_key = (min(u, w), max(u, w))
            edge_to_faces[edge_key].append(fi)
            directed_edges[(u, w)].append(fi)

    non_manifold_set: set[int] = set()
    boundary_set: set[int] = set()

    for inc in edge_to_faces.values():
        if len(inc) > 2:
            non_manifold_set.update(inc)
        elif len(inc) == 1 and include_boundary_faces:
            boundary_set.update(inc)

    for inc_dir in directed_edges.values():
        if len(inc_dir) > 1:
            non_manifold_set.update(inc_dir)

    # Bowtie / pinched vertex check (multiple surface fans at a single vertex)
    for vid, inc_faces in vert_to_faces.items():
        if len(inc_faces) <= 1:
            continue
        inc_set = set(inc_faces)
        adj: dict[int, set[int]] = {fi: set() for fi in inc_faces}
        for fi in inc_faces:
            poly = [int(x) for x in f[fi]]
            for i in range(k):
                u, w = poly[i], poly[(i + 1) % k]
                if u == vid or w == vid:
                    e_key = (min(u, w), max(u, w))
                    for other in edge_to_faces[e_key]:
                        if other != fi and other in inc_set:
                            adj[fi].add(other)
                            adj[other].add(fi)
        visited: set[int] = set()
        components = 0
        for seed in inc_faces:
            if seed not in visited:
                components += 1
                stack = [seed]
                visited.add(seed)
                while stack:
                    cur = stack.pop()
                    for nbr in adj[cur]:
                        if nbr not in visited:
                            visited.add(nbr)
                            stack.append(nbr)
        if components > 1:
            non_manifold_set.update(inc_faces)

    # 3. Self-intersections (triangles / fan-triangulated quads)
    self_int_set: set[int] = set()
    if check_intersections and num_faces > 1:
        if k == 3:
            pairs = check_self_intersections(v, f)
            for fi, fj in pairs:
                self_int_set.add(int(fi))
                self_int_set.add(int(fj))
        else:
            tris: list[np.ndarray] = []
            tri_parent: list[int] = []
            for fi in range(num_faces):
                poly = f[fi]
                for i in range(1, k - 1):
                    tris.append(np.array([poly[0], poly[i], poly[i + 1]], dtype=np.int64))
                    tri_parent.append(fi)
            if len(tris) > 1:
                tri_arr = np.stack(tris, axis=0)
                pairs = check_self_intersections(v, tri_arr)
                for ti, tj in pairs:
                    pi, pj = tri_parent[int(ti)], tri_parent[int(tj)]
                    if pi != pj:
                        self_int_set.add(pi)
                        self_int_set.add(pj)

    face_mask = np.zeros(num_faces, dtype=bool)
    for fi in degen_set | non_manifold_set | self_int_set | boundary_set:
        if 0 <= fi < num_faces:
            face_mask[fi] = True

    defect_faces = np.nonzero(face_mask)[0].astype(np.intp)
    num_defect = int(len(defect_faces))
    boundary_ratio = compute_boundary_edge_ratio(v, f)

    return {
        "face_mask": face_mask,
        "defect_faces": defect_faces,
        "reasons": {
            "degenerate": sorted(degen_set),
            "non_manifold": sorted(non_manifold_set),
            "self_intersecting": sorted(self_int_set),
            "open_boundary": sorted(boundary_set),
        },
        "summary": {
            "num_faces": num_faces,
            "num_defect_faces": num_defect,
            "defect_ratio": float(num_defect / max(num_faces, 1)),
            "boundary_edge_ratio": boundary_ratio,
        },
    }


def _extract_camera_matrices_and_size(
    cam: Any,
    override_width: int | None,
    override_height: int | None,
) -> tuple[np.ndarray, np.ndarray, int, int, float]:
    """Resolve view, projection, (W, H), and z_far from CameraParams or dict."""
    from synapse.fgpp.frame import CameraParams

    if isinstance(cam, CameraParams):
        w = int(override_width or cam.width or 64)
        h = int(override_height or cam.height or 64)
        if w != cam.width or h != cam.height:
            scaled = CameraParams(
                fx=cam.fx * (w / max(cam.width, 1)),
                fy=cam.fy * (h / max(cam.height, 1)),
                cx=cam.cx * (w / max(cam.width, 1)),
                cy=cam.cy * (h / max(cam.height, 1)),
                width=w,
                height=h,
                fov_degrees=cam.fov_degrees,
                focal_length_mm=cam.focal_length_mm,
                sensor_width_mm=cam.sensor_width_mm,
                sensor_height_mm=cam.sensor_height_mm,
                view_matrix=cam.view_matrix,
                world_matrix=cam.world_matrix,
                z_near=cam.z_near,
                z_far=cam.z_far,
            )
            return (
                np.asarray(scaled.view_matrix, dtype=np.float64),
                np.asarray(scaled.projection_matrix(), dtype=np.float64),
                w,
                h,
                float(scaled.z_far),
            )
        return (
            np.asarray(cam.view_matrix, dtype=np.float64),
            np.asarray(cam.projection_matrix(), dtype=np.float64),
            w,
            h,
            float(cam.z_far),
        )

    if isinstance(cam, dict):
        w = int(override_width or cam.get("width", 64))
        h = int(override_height or cam.get("height", 64))
        z_near = float(cam.get("z_near", 0.1))
        z_far = float(cam.get("z_far", 1000.0))
        view = np.asarray(cam.get("view_matrix", np.eye(4)), dtype=np.float64)
        if "projection_matrix" in cam:
            proj = np.asarray(cam["projection_matrix"], dtype=np.float64)
        else:
            params = CameraParams(
                fx=float(cam.get("fx", float(w))),
                fy=float(cam.get("fy", float(w))),
                cx=float(cam.get("cx", w * 0.5)),
                cy=float(cam.get("cy", h * 0.5)),
                width=w,
                height=h,
                fov_degrees=float(cam.get("fov_degrees", 60.0)),
                view_matrix=view,
                z_near=z_near,
                z_far=z_far,
            )
            proj = params.projection_matrix()
        return view, proj, w, h, z_far

    # Duck-typed camera object with view_matrix / projection_matrix
    raw_w = override_width if override_width is not None else getattr(cam, "width", 64)
    raw_h = override_height if override_height is not None else getattr(cam, "height", 64)
    w = int(64 if raw_w is None else raw_w)
    h = int(64 if raw_h is None else raw_h)
    view = np.asarray(cam.view_matrix, dtype=np.float64)
    proj_attr = getattr(cam, "projection_matrix")
    proj = np.asarray(proj_attr() if callable(proj_attr) else proj_attr, dtype=np.float64)
    z_far = float(getattr(cam, "z_far", 1000.0))
    return view, proj, w, h, z_far


def project_face_mask_to_frames(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_mask: np.ndarray,
    cameras: Sequence[Any],
    width: int | None = None,
    height: int | None = None,
) -> np.ndarray:
    """Project a per-face boolean defect mask onto camera frames with Z-buffer occlusion.

    Uses the exact homogeneous near-plane clipping and right-handed Y-up
    camera convention of :class:`synapse.render_core.rasterizer.SoftwareRasterizer`
    so visible non-defect front faces properly occlude back-facing defect faces.

    Args:
        vertices: Mesh vertex positions, shape ``(V, 3)``.
        faces: Polygon face indices, shape ``(F, K)`` with ``K >= 3``.
        face_mask: Boolean or 0/1 mask of shape ``(F,)``.
        cameras: Sequence of ``CameraParams`` (or camera dicts/objects).
        width: Optional output frame width override.
        height: Optional output frame height override.

    Returns:
        Float32 mask volume of shape ``(T, H, W)`` with values in ``{0.0, 1.0}``.
    """
    from synapse.render_core.rasterizer import (
        _CLIP_EPSILON,
        _clip_triangle_near_plane,
        _ClipVertex,
    )

    num_frames = len(cameras)
    if num_frames == 0:
        return np.zeros((0, int(height or 0), int(width or 0)), dtype=np.float32)

    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    m = np.asarray(face_mask, dtype=bool).reshape(-1)

    _, _, first_w, first_h, _ = _extract_camera_matrices_and_size(cameras[0], width, height)
    if len(v) == 0 or len(f) == 0 or len(m) != len(f):
        return np.zeros((num_frames, first_h, first_w), dtype=np.float32)

    # Fan-triangulate polygon faces and preserve parent face index for mask lookup
    if f.shape[1] == 3:
        tri_faces = f
        parent_ids = np.arange(len(f), dtype=np.int64)
    else:
        tri_list: list[np.ndarray] = []
        parent_list: list[int] = []
        k = f.shape[1]
        for fi in range(len(f)):
            poly = f[fi]
            for i in range(1, k - 1):
                tri_list.append(np.array([poly[0], poly[i], poly[i + 1]], dtype=np.int64))
                parent_list.append(fi)
        if not tri_list:
            return np.zeros((num_frames, first_h, first_w), dtype=np.float32)
        tri_faces = np.stack(tri_list, axis=0)
        parent_ids = np.asarray(parent_list, dtype=np.int64)

    num_verts = len(v)
    valid_tri = (
        np.all(tri_faces >= 0, axis=1)
        & np.all(tri_faces < num_verts, axis=1)
    )
    tri_faces = tri_faces[valid_tri]
    parent_ids = parent_ids[valid_tri]

    verts_h = np.hstack([v, np.ones((num_verts, 1), dtype=np.float64)])
    dummy_vec3 = np.zeros(3, dtype=np.float64)
    masks_out = np.zeros((num_frames, first_h, first_w), dtype=np.float32)

    for frame_idx, cam in enumerate(cameras):
        view, proj, w_px, h_px, z_far = _extract_camera_matrices_and_size(
            cam, first_w, first_h
        )
        mvp = proj @ view
        verts_clip = (mvp @ verts_h.T).T
        verts_view = (view @ verts_h.T).T

        depth_buf = np.full((h_px, w_px), np.inf, dtype=np.float64)
        face_id_buf = np.full((h_px, w_px), -1, dtype=np.int64)

        for ti in range(len(tri_faces)):
            i0, i1, i2 = int(tri_faces[ti, 0]), int(tri_faces[ti, 1]), int(tri_faces[ti, 2])
            if not (
                np.all(np.isfinite(verts_clip[i0]))
                and np.all(np.isfinite(verts_clip[i1]))
                and np.all(np.isfinite(verts_clip[i2]))
            ):
                continue

            clipped = _clip_triangle_near_plane(
                _ClipVertex(verts_clip[i0], dummy_vec3, dummy_vec3, float(verts_view[i0, 2])),
                _ClipVertex(verts_clip[i1], dummy_vec3, dummy_vec3, float(verts_view[i1, 2])),
                _ClipVertex(verts_clip[i2], dummy_vec3, dummy_vec3, float(verts_view[i2, 2])),
            )
            if len(clipped) < 3:
                continue

            parent_fid = int(parent_ids[ti])
            for sub in range(1, len(clipped) - 1):
                c0, c1, c2 = clipped[0], clipped[sub], clipped[sub + 1]
                w0, w1, w2 = float(c0.clip[3]), float(c1.clip[3]), float(c2.clip[3])
                if abs(w0) < _CLIP_EPSILON or abs(w1) < _CLIP_EPSILON or abs(w2) < _CLIP_EPSILON:
                    continue
                inv_w0, inv_w1, inv_w2 = 1.0 / w0, 1.0 / w1, 1.0 / w2

                sx0 = (c0.clip[0] * inv_w0 * 0.5 + 0.5) * w_px
                sy0 = (1.0 - (c0.clip[1] * inv_w0 * 0.5 + 0.5)) * h_px
                sx1 = (c1.clip[0] * inv_w1 * 0.5 + 0.5) * w_px
                sy1 = (1.0 - (c1.clip[1] * inv_w1 * 0.5 + 0.5)) * h_px
                sx2 = (c2.clip[0] * inv_w2 * 0.5 + 0.5) * w_px
                sy2 = (1.0 - (c2.clip[1] * inv_w2 * 0.5 + 0.5)) * h_px

                z0, z1, z2 = -float(c0.view_z), -float(c1.view_z), -float(c2.view_z)

                min_x = max(0, int(math.floor(min(sx0, sx1, sx2))))
                max_x = min(w_px - 1, int(math.ceil(max(sx0, sx1, sx2))))
                min_y = max(0, int(math.floor(min(sy0, sy1, sy2))))
                max_y = min(h_px - 1, int(math.ceil(max(sy0, sy1, sy2))))
                if min_x > max_x or min_y > max_y:
                    continue

                denom = (sy1 - sy2) * (sx0 - sx2) + (sx2 - sx1) * (sy0 - sy2)
                if abs(denom) < 1e-10:
                    continue
                inv_denom = 1.0 / denom

                xs = np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5
                ys = np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5
                gx, gy = np.meshgrid(xs, ys)

                bw0 = ((sy1 - sy2) * (gx - sx2) + (sx2 - sx1) * (gy - sy2)) * inv_denom
                bw1 = ((sy2 - sy0) * (gx - sx2) + (sx0 - sx2) * (gy - sy2)) * inv_denom
                bw2 = 1.0 - bw0 - bw1
                inside = (bw0 >= 0.0) & (bw1 >= 0.0) & (bw2 >= 0.0)
                if not np.any(inside):
                    continue

                interp_inv_w = bw0 * inv_w0 + bw1 * inv_w1 + bw2 * inv_w2
                valid_w = inside & (np.abs(interp_inv_w) > 1e-20)
                if not np.any(valid_w):
                    continue

                w_corr = np.zeros_like(interp_inv_w)
                w_corr[valid_w] = 1.0 / interp_inv_w[valid_w]
                lin_z = np.zeros_like(interp_inv_w)
                lin_z[valid_w] = (
                    bw0[valid_w] * z0 * inv_w0
                    + bw1[valid_w] * z1 * inv_w1
                    + bw2[valid_w] * z2 * inv_w2
                ) * w_corr[valid_w]

                depth_box = depth_buf[min_y : max_y + 1, min_x : max_x + 1]
                closer = (
                    valid_w
                    & (lin_z > 0.0)
                    & (lin_z <= z_far)
                    & (lin_z < depth_box)
                )
                if not np.any(closer):
                    continue

                depth_box[closer] = lin_z[closer]
                fid_box = face_id_buf[min_y : max_y + 1, min_x : max_x + 1]
                fid_box[closer] = parent_fid

        visible = face_id_buf >= 0
        if np.any(visible):
            hit_mask = np.zeros((h_px, w_px), dtype=bool)
            hit_mask[visible] = m[face_id_buf[visible]]
            masks_out[frame_idx] = hit_mask.astype(np.float32)

    return masks_out
