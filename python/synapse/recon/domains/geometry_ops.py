"""Shared deterministic geometry, SDF penetration, OpenPBR & hair orientation operators.

Uses Layer-0 ``@aether//geo`` C++20 acceleration via ``synapse.bridge.aether_bridge`` when
available, with exact vectorized NumPy fallbacks so every DomainPack runs identically in
both native and pure-Python modes.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from synapse.bridge.aether_bridge import get_aether_geo

# ---------------------------------------------------------------------------
# Topology & Boundary Loop Analysis
# ---------------------------------------------------------------------------


def extract_open_boundary_loops(faces: np.ndarray) -> list[list[int]]:
    """Return all closed chains of undirected boundary edges (incidence == 1)."""
    f = np.asarray(faces, dtype=np.int64)
    if len(f) == 0:
        return []
    edge_counts: Counter[tuple[int, int]] = Counter()
    for tri in f:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_counts[key] += 1

    adj: dict[int, list[int]] = defaultdict(list)
    for (u, v), cnt in edge_counts.items():
        if cnt == 1:
            adj[u].append(v)
            adj[v].append(u)

    visited_edges: set[tuple[int, int]] = set()
    loops: list[list[int]] = []
    for start in sorted(adj.keys()):
        for nxt in adj[start]:
            ekey = (start, nxt) if start < nxt else (nxt, start)
            if ekey in visited_edges:
                continue
            loop = [start]
            prev = start
            curr = nxt
            visited_edges.add(ekey)
            steps = 0
            max_steps = len(edge_counts) + 2
            while curr != start and steps < max_steps:
                loop.append(curr)
                candidates = [nb for nb in adj[curr] if nb != prev]
                picked = None
                for cand in candidates:
                    ckey = (curr, cand) if curr < cand else (cand, curr)
                    if ckey not in visited_edges:
                        picked = cand
                        visited_edges.add(ckey)
                        break
                if picked is None:
                    break
                prev, curr = curr, picked
                steps += 1
            if len(loop) >= 3:
                loops.append(loop)
    return loops


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit vertex normals."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    normals = np.zeros_like(v, dtype=np.float64)
    if len(f) == 0 or len(v) == 0:
        return normals
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, f[:, 0], fn)
    np.add.at(normals, f[:, 1], fn)
    np.add.at(normals, f[:, 2], fn)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(norms > 1e-12, normals / np.maximum(norms, 1e-12), 0.0)
    return normals


# ---------------------------------------------------------------------------
# Signed Distance & Penetration against Reference Proxy (Body / Scalp / Last)
# ---------------------------------------------------------------------------


def _closest_points_on_triangles(
    pts: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """Vectorized exact closest point on triangle (a, b, c) for each query point (Ericson §5.1.5)."""
    ab = b - a
    ac = c - a
    ap = pts - a
    d1 = np.sum(ab * ap, axis=1)
    d2 = np.sum(ac * ap, axis=1)

    bp = pts - b
    d3 = np.sum(ab * bp, axis=1)
    d4 = np.sum(ac * bp, axis=1)

    cp = pts - c
    d5 = np.sum(ab * cp, axis=1)
    d6 = np.sum(ac * cp, axis=1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default: interior barycentric projection
    denom = np.maximum(va + vb + vc, 1e-12)
    v_bary = vb / denom
    w_bary = vc / denom
    out = a + ab * v_bary[:, None] + ac * w_bary[:, None]

    # Region BC edge
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m_bc):
        w = (d4[m_bc] - d3[m_bc]) / np.maximum((d4[m_bc] - d3[m_bc]) + (d5[m_bc] - d6[m_bc]), 1e-12)
        out[m_bc] = b[m_bc] + (c[m_bc] - b[m_bc]) * w[:, None]

    # Region AC edge
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m_ac):
        w = d2[m_ac] / np.maximum(d2[m_ac] - d6[m_ac], 1e-12)
        out[m_ac] = a[m_ac] + ac[m_ac] * w[:, None]

    # Region AB edge
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m_ab):
        v_t = d1[m_ab] / np.maximum(d1[m_ab] - d3[m_ab], 1e-12)
        out[m_ab] = a[m_ab] + ab[m_ab] * v_t[:, None]

    # Vertex regions C, B, A
    m_c = (d6 >= 0.0) & (d5 <= d6)
    if np.any(m_c):
        out[m_c] = c[m_c]
    m_b = (d3 >= 0.0) & (d4 <= d3)
    if np.any(m_b):
        out[m_b] = b[m_b]
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    if np.any(m_a):
        out[m_a] = a[m_a]
    return np.asarray(out, dtype=np.float64)


def _generalized_winding_numbers(
    query_points: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
) -> np.ndarray:
    """Exact generalized winding number (Jacobson et al. 2013) via Van Oosterom-Strackee solid angle.

    Accurately classifies interior vs exterior points for arbitrary non-convex /
    concave cavity meshes (e.g. shoe lasts, hollow bowls, garment collars) where
    centroid normal flipping fails.
    """
    n_q = len(query_points)
    out = np.zeros((n_q,), dtype=np.float64)
    if n_q == 0 or len(v0) == 0:
        return out
    chunk = 128
    inv_4pi = 1.0 / (4.0 * np.pi)
    for start in range(0, n_q, chunk):
        end = min(n_q, start + chunk)
        q = query_points[start:end, None, :]  # (C, 1, 3)
        a = v0[None, :, :] - q  # (C, F, 3)
        b = v1[None, :, :] - q
        c = v2[None, :, :] - q
        la = np.linalg.norm(a, axis=2)
        lb = np.linalg.norm(b, axis=2)
        lc = np.linalg.norm(c, axis=2)
        num = np.einsum("cfi,cfi->cf", a, np.cross(b, c))
        denom = (
            la * lb * lc
            + np.einsum("cfi,cfi->cf", a, b) * lc
            + np.einsum("cfi,cfi->cf", b, c) * la
            + np.einsum("cfi,cfi->cf", c, a) * lb
        )
        omega = 2.0 * np.arctan2(num, denom)
        out[start:end] = np.sum(omega, axis=1) * inv_4pi
    return out


def compute_signed_distances_to_proxy(
    query_points: np.ndarray,
    proxy_vertices: np.ndarray,
    proxy_faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact point-to-triangle signed distance, closest proxy point, and outward normal.

    Negative signed distance indicates penetration *inside* the proxy surface.
    Uses exact generalized winding numbers so concave cavities (e.g. shoe lasts,
    hollow collars) never suffer centroid-based normal-flip sign inversions.
    """
    pts = np.asarray(query_points, dtype=np.float64)
    pv = np.asarray(proxy_vertices, dtype=np.float64)
    pf = np.asarray(proxy_faces, dtype=np.int64)
    if len(pts) == 0 or len(pv) == 0 or len(pf) == 0:
        empty_d = np.zeros((len(pts),), dtype=np.float64)
        empty_p = np.zeros((len(pts), 3), dtype=np.float64)
        empty_n = np.zeros((len(pts), 3), dtype=np.float64)
        return empty_d, empty_p, empty_n

    # Globally orient closed/consistent mesh outward via signed volume (never flip per-face to centroid!)
    f0_all = pv[pf[:, 0]]
    f1_all = pv[pf[:, 1]]
    f2_all = pv[pf[:, 2]]
    signed_vol = float(np.sum(np.einsum("fi,fi->f", f0_all, np.cross(f1_all, f2_all)))) / 6.0
    if signed_vol < 0.0:
        pf = pf[:, [0, 2, 1]]
        f0_all = pv[pf[:, 0]]
        f1_all = pv[pf[:, 1]]
        f2_all = pv[pf[:, 2]]

    fc_all = (f0_all + f1_all + f2_all) / 3.0
    fn_all = np.cross(f1_all - f0_all, f2_all - f0_all)
    fn_len = np.linalg.norm(fn_all, axis=1, keepdims=True)
    fn_all = np.where(fn_len > 1e-12, fn_all / np.maximum(fn_len, 1e-12), 0.0)

    # Generalized winding number sign: |W(p)| > 0.5 => inside (-1.0), else outside (+1.0)
    wn = _generalized_winding_numbers(pts, f0_all, f1_all, f2_all)
    wn_sign = np.where(np.abs(wn) > 0.5, -1.0, 1.0)

    geo = get_aether_geo()
    if geo is not None and hasattr(geo, "bvh_closest_points"):
        try:
            res = geo.bvh_closest_points(
                pts.astype(np.float32),
                pv.astype(np.float32),
                pf.astype(np.int32),
            )
            if isinstance(res, dict) and "closest_points" in res:
                closest = np.asarray(res["closest_points"], dtype=np.float64)
                face_ids = np.asarray(res.get("face_indices", []), dtype=np.int64)
                if len(face_ids) == len(pts) and len(pf) > 0:
                    fn = fn_all[face_ids]
                    diff = pts - closest
                    dist = np.linalg.norm(diff, axis=1)
                    return wn_sign * dist, closest, fn
        except (RuntimeError, ValueError, TypeError, AttributeError):
            pass

    # Vectorized exact point-to-triangle projection against top-K nearest face centroids
    n_q = len(pts)
    n_f = len(pf)
    top_k = min(n_f, 16)
    closest = np.zeros((n_q, 3), dtype=np.float64)
    out_n = np.zeros((n_q, 3), dtype=np.float64)
    signed = np.zeros((n_q,), dtype=np.float64)
    chunk = 256
    for start in range(0, n_q, chunk):
        end = min(n_q, start + chunk)
        q = pts[start:end]  # (C, 3)
        c_size = len(q)
        d2_fc = np.sum((q[:, None, :] - fc_all[None, :, :]) ** 2, axis=2)  # (C, F)
        if top_k < n_f:
            cand_idx = np.argpartition(d2_fc, top_k - 1, axis=1)[:, :top_k]
        else:
            cand_idx = np.broadcast_to(np.arange(n_f, dtype=np.int64), (c_size, n_f))

        flat_q = np.repeat(q, top_k, axis=0)
        flat_f = cand_idx.ravel()
        proj = _closest_points_on_triangles(flat_q, f0_all[flat_f], f1_all[flat_f], f2_all[flat_f])
        d2_exact = np.sum((flat_q - proj) ** 2, axis=1).reshape(c_size, top_k)
        best_col = np.argmin(d2_exact, axis=1)
        row_idx = np.arange(c_size)
        best_f = cand_idx[row_idx, best_col]
        best_p = proj.reshape(c_size, top_k, 3)[row_idx, best_col]
        best_n = fn_all[best_f]
        delta = q - best_p
        dist = np.linalg.norm(delta, axis=1)
        signed[start:end] = wn_sign[start:end] * dist
        closest[start:end] = best_p
        out_n[start:end] = best_n
    return signed, closest, out_n


def push_vertices_outside_proxy(
    vertices: np.ndarray,
    proxy_vertices: np.ndarray,
    proxy_faces: np.ndarray,
    *,
    min_clearance_m: float = 0.002,
) -> tuple[np.ndarray, int]:
    """Push any vertices inside (or closer than ``min_clearance_m`` to) proxy outward."""
    v = np.asarray(vertices, dtype=np.float64).copy()
    signed, closest, out_n = compute_signed_distances_to_proxy(v, proxy_vertices, proxy_faces)
    mask = signed < min_clearance_m
    moved = int(np.sum(mask))
    if moved > 0:
        v[mask] = closest[mask] + out_n[mask] * min_clearance_m
    return v, moved


# ---------------------------------------------------------------------------
# Symmetry, Mirroring & Chamfer
# ---------------------------------------------------------------------------


def mirror_mesh_x(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic X-axis mirror with triangle winding flip to preserve outward normals."""
    v = np.asarray(vertices, dtype=np.float64).copy()
    v[:, 0] *= -1.0
    f = np.asarray(faces, dtype=np.int64).copy()
    if len(f) > 0:
        f = f[:, [0, 2, 1]]
    return v, f


def compute_symmetric_chamfer_mm(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    """Bidirectional mean nearest-neighbor Chamfer distance in millimeters."""
    a = np.asarray(pts_a, dtype=np.float64)
    b = np.asarray(pts_b, dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return 1e6

    def _one_way(src: np.ndarray, dst: np.ndarray) -> float:
        mins: list[np.ndarray] = []
        chunk = 512
        for i in range(0, len(src), chunk):
            q = src[i : i + chunk]
            d2 = np.sum((q[:, None, :] - dst[None, :, :]) ** 2, axis=2)
            mins.append(np.sqrt(np.min(d2, axis=1)))
        return float(np.mean(np.concatenate(mins)))

    return 0.5 * (_one_way(a, b) + _one_way(b, a)) * 1000.0


# ---------------------------------------------------------------------------
# PBR Delighting Purity & OpenPBR Contract Check
# ---------------------------------------------------------------------------


def evaluate_pbr_delight_purity(
    albedo_rgb: np.ndarray | None,
    roughness_map: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate BaseColor delighting purity (G-CHS-04 / G-JW-03).

    Returns:
        - ``clipped_white_ratio``: fraction of pixels with luminance > 0.96 (baked specular)
        - ``crushed_black_ratio``: fraction of pixels with luminance < 0.02 (baked shadow)
        - ``roughness_variance``: variance of roughness channel (> 0.015 avoids flat plastic)
    """
    if albedo_rgb is None or albedo_rgb.size == 0:
        return {
            "measured": 0.0,
            "clipped_white_ratio": 1.0,
            "crushed_black_ratio": 1.0,
            "roughness_variance": 0.0,
        }
    arr = np.asarray(albedo_rgb, dtype=np.float64)
    if arr.max() > 1.5:
        arr = arr / 255.0
    if arr.ndim == 3 and arr.shape[-1] >= 3:
        lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    else:
        lum = arr
    clipped = float(np.mean(lum > 0.96))
    crushed = float(np.mean(lum < 0.02))
    r_var = 0.0
    if roughness_map is not None and roughness_map.size > 0:
        rm = np.asarray(roughness_map, dtype=np.float64)
        if rm.max() > 1.5:
            rm = rm / 255.0
        r_var = float(np.var(rm))
    return {
        "measured": 1.0,
        "clipped_white_ratio": clipped,
        "crushed_black_ratio": crushed,
        "roughness_variance": r_var,
    }


def apply_delight_soft_shoulder_repair(
    albedo_rgb: np.ndarray,
    roughness_map: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """L1 deterministic albedo delighting repair: compress clipped highlights & lift crushed blacks."""
    arr = np.asarray(albedo_rgb, dtype=np.float32)
    scale_255 = bool(arr.max() > 1.5)
    work = arr / 255.0 if scale_255 else arr.copy()
    # Soft-shoulder roll-off above 0.85 and floor lift below 0.05
    work = np.where(work > 0.85, 0.85 + 0.08 * np.tanh((work - 0.85) / 0.15), work)
    work = np.clip(work, 0.04, 0.93)
    out_albedo = (work * 255.0).astype(np.float32) if scale_255 else work.astype(np.float32)

    out_rough = roughness_map
    if roughness_map is not None and roughness_map.size > 0:
        rm = np.asarray(roughness_map, dtype=np.float32)
        if float(np.var(rm)) < 0.016:
            # Inject physically plausible micro-surface roughness modulation derived from albedo luminance
            lum = (
                0.2126 * work[..., 0] + 0.7152 * work[..., 1] + 0.0722 * work[..., 2]
                if work.ndim == 3
                else work
            )
            centered = lum - float(np.mean(lum))
            std = float(np.std(centered))
            if std > 1e-6:
                # Only derive physically coupled roughness modulation when real albedo luminance varies;
                # never inject synthetic sin*cos noise onto flat roughness maps (NEG-V8-03).
                mod = 0.16 * (centered / std)
                out_rough = np.clip(rm + mod.astype(np.float32), 0.04, 0.95)
    return out_albedo, out_rough


# ---------------------------------------------------------------------------
# Hair 2D Structure-Tensor Orientation & Strand-to-Card Baking
# ---------------------------------------------------------------------------


def extract_hair_orientation_map(rgba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute 2D hair strand tangent orientation map ``(H, W, 2)`` & confidence ``(H, W)``.

    Uses a Sobel structure tensor (orthogonal to intensity gradient = strand tangent direction).
    """
    arr = np.asarray(rgba, dtype=np.float64)
    if arr.max() > 1.5:
        arr = arr / 255.0
    if arr.ndim == 3 and arr.shape[-1] >= 3:
        gray = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        alpha = arr[..., 3] if arr.shape[-1] == 4 else np.ones_like(gray)
    else:
        gray = arr
        alpha = np.ones_like(gray)

    gy, gx = np.gradient(gray)
    jxx = np.asarray(gx * gx, dtype=np.float64)
    jyy = np.asarray(gy * gy, dtype=np.float64)
    jxy = np.asarray(gx * gy, dtype=np.float64)

    # Local 3x3 box filter on structure tensor components
    def _box3(m: np.ndarray) -> np.ndarray:
        p = np.pad(m, 1, mode="edge")
        out = (
            p[:-2, :-2]
            + p[:-2, 1:-1]
            + p[:-2, 2:]
            + p[1:-1, :-2]
            + p[1:-1, 1:-1]
            + p[1:-1, 2:]
            + p[2:, :-2]
            + p[2:, 1:-1]
            + p[2:, 2:]
        ) / 9.0
        return np.asarray(out, dtype=np.float64)

    sxx, syy, sxy = _box3(jxx), _box3(jyy), _box3(jxy)
    # Principal gradient angle; hair tangent is orthogonal (+pi/2)
    theta_grad = 0.5 * np.arctan2(2.0 * sxy, sxx - syy)
    theta_tan = theta_grad + 0.5 * np.pi
    orient = np.stack([np.cos(theta_tan), np.sin(theta_tan)], axis=-1).astype(np.float32)

    trace = sxx + syy
    coherence = np.sqrt((sxx - syy) ** 2 + 4.0 * sxy * sxy) / np.maximum(trace, 1e-8)
    conf = np.clip(coherence * (alpha > 0.1), 0.0, 1.0).astype(np.float32)
    return orient, conf


def bake_strands_to_hair_cards(
    strands: np.ndarray,
    *,
    card_width_m: float = 0.008,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert 3D hair strand polylines ``(N, P, 3)`` into ribbon hair-card triangle mesh."""
    s = np.asarray(strands, dtype=np.float64)
    if s.ndim != 3 or s.shape[0] == 0 or s.shape[1] < 2:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

    n_strands, n_pts, _ = s.shape
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    v_offset = 0
    up_fallback = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for i in range(n_strands):
        pts = s[i]
        tangents = np.zeros_like(pts)
        tangents[:-1] = pts[1:] - pts[:-1]
        tangents[-1] = tangents[-2]
        t_norm = np.linalg.norm(tangents, axis=1, keepdims=True)
        tangents = tangents / np.maximum(t_norm, 1e-9)

        side = np.cross(tangents, up_fallback)
        s_norm = np.linalg.norm(side, axis=1, keepdims=True)
        alt = np.cross(tangents, np.array([1.0, 0.0, 0.0], dtype=np.float64))
        side = np.where(s_norm > 1e-6, side / np.maximum(s_norm, 1e-6), alt)
        s_norm2 = np.linalg.norm(side, axis=1, keepdims=True)
        side = side / np.maximum(s_norm2, 1e-9)

        # Taper width from root (1.0) to tip (0.25)
        taper = np.linspace(1.0, 0.25, n_pts)[:, None] * (0.5 * card_width_m)
        left = pts - side * taper
        right = pts + side * taper
        strip_v = np.empty((2 * n_pts, 3), dtype=np.float64)
        strip_v[0::2] = left
        strip_v[1::2] = right
        verts_list.append(strip_v)

        seg_f = np.empty((2 * (n_pts - 1), 3), dtype=np.int64)
        for j in range(n_pts - 1):
            a = v_offset + 2 * j
            b = a + 1
            c = a + 2
            d = a + 3
            seg_f[2 * j] = (a, b, c)
            seg_f[2 * j + 1] = (b, d, c)
        faces_list.append(seg_f)
        v_offset += 2 * n_pts

    all_v = np.vstack(verts_list).astype(np.float32)
    all_f = np.vstack(faces_list).astype(np.int32)
    return all_v, all_f
