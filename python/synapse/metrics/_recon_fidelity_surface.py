"""Surface sampling, Chamfer/SimHash64, and voxel IoU helpers for recon fidelity."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np

from synapse.bridge.aether_bridge import get_aether_geo
from synapse.metrics.image_quality import psnr_db, ssim
from synapse.metrics.roundtrip import sample_mesh_surface

TopologyPolicyMode = Literal["strict", "open_surface_allowed"]
ShadingMode = Literal["clay_matte", "clay_normal", "textured_pbr"]

# Visual-JEV probes that depend on color/PBR textures and are N/A on neutral whitebox clay.
_TEXTURE_ONLY_JEV_PROBES: frozenset[str] = frozenset(
    {
        "texture_stretch",
        "seam_tearing",
        "plastic_shading",
        "uv_checker_distortion_or_mip_bleed",
    }
)


def _triangle_normals_and_areas(
    verts: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unit face normals and triangle areas for ``(V, 3)``, ``(F, 3)``."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norms
    safe = np.where(norms > 1e-12, norms, 1.0)[:, np.newaxis]
    unit_n = cross / safe
    return unit_n, areas


def _sample_surface_with_normals(
    verts: np.ndarray,
    faces: np.ndarray,
    n_samples: int = 8192,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically sample surface points and corresponding unit face normals."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    face_normals, areas = _triangle_normals_and_areas(v, f)
    total_area = float(np.sum(areas))
    if total_area <= 1e-12:
        pts = sample_mesh_surface(v, f, num_samples=n_samples, seed=seed)
        return pts, np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float64), (len(pts), 1))

    probs = areas / total_area
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(f), size=n_samples, replace=True, p=probs)
    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)
    w0 = (1.0 - r1)[:, np.newaxis]
    w1 = (r1 * (1.0 - r2))[:, np.newaxis]
    w2 = (r1 * r2)[:, np.newaxis]
    pts = w0 * v[f[chosen, 0]] + w1 * v[f[chosen, 1]] + w2 * v[f[chosen, 2]]
    nrm = face_normals[chosen]
    return pts, nrm


def _nearest_indices_and_distances(
    src: np.ndarray,
    tgt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(nearest_indices, euclidean_distances)`` from each *src* point to *tgt*."""
    if len(src) == 0 or len(tgt) == 0:
        return np.zeros(len(src), dtype=np.int64), np.zeros(len(src), dtype=np.float64)

    geo = get_aether_geo()
    if geo is not None and hasattr(geo, "kd_tree_closest_points"):
        try:
            idx, dists = geo.kd_tree_closest_points(tgt, src)
            return np.asarray(idx, dtype=np.int64), np.asarray(dists, dtype=np.float64)
        except (RuntimeError, ValueError, TypeError, AttributeError):
            pass

    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(tgt)
        dists, idx = tree.query(src, k=1)
        return np.asarray(idx, dtype=np.int64), np.asarray(dists, dtype=np.float64)
    except ImportError:
        pass

    s = np.asarray(src, dtype=np.float64)
    t = np.asarray(tgt, dtype=np.float64)
    chunk = 1024
    out_idx = np.empty(len(s), dtype=np.int64)
    out_dist = np.empty(len(s), dtype=np.float64)
    for i in range(0, len(s), chunk):
        end = min(i + chunk, len(s))
        diff = s[i:end, np.newaxis, :] - t[np.newaxis, :, :]
        sq = np.sum(diff * diff, axis=-1)
        j = np.argmin(sq, axis=1)
        out_idx[i:end] = j
        out_dist[i:end] = np.sqrt(sq[np.arange(end - i), j])
    return out_idx, out_dist


def compute_geometry_simhash64(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    n_samples: int = 1024,
    seed: int = 1337,
) -> int:
    """Compute a 64-bit pose- and scale-invariant geometry SimHash (Osada D2 + PCA).

    Delegates to ``aether_geo.compute_geometry_simhash64`` when available, falling
    back to a deterministic pure-NumPy Osada D2 pairwise-distance spectral SimHash.
    """
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        return 0

    geo = get_aether_geo()
    if geo is not None and hasattr(geo, "compute_geometry_simhash64"):
        try:
            return int(geo.compute_geometry_simhash64(v.astype(np.float32), f.astype(np.int32))) & (
                (1 << 64) - 1
            )
        except (RuntimeError, ValueError, TypeError, AttributeError):
            pass

    pts = sample_mesh_surface(v, f, num_samples=n_samples, seed=seed)
    centroid = np.mean(pts, axis=0)
    centered = pts - centroid
    rms = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
    if rms <= 1e-12:
        return 0
    normed = centered / rms

    # Osada D2 shape descriptor: pairwise distance distribution + radial distribution + PCA eigenvalues
    rng = np.random.default_rng(seed)
    n_pairs = 4096
    i_idx = rng.integers(0, len(normed), size=n_pairs)
    j_idx = rng.integers(0, len(normed), size=n_pairs)
    d2 = np.linalg.norm(normed[i_idx] - normed[j_idx], axis=1)
    hist_d2, _ = np.histogram(d2, bins=32, range=(0.0, 3.2), density=True)

    radii = np.linalg.norm(normed, axis=1)
    hist_r, _ = np.histogram(radii, bins=16, range=(0.0, 2.2), density=True)

    cov = (normed.T @ normed) / max(len(normed), 1)
    eigvals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))
    eig_sum = float(np.sum(eigvals))
    eig_feat = eigvals / max(eig_sum, 1e-12)

    feat = np.concatenate([hist_d2, hist_r, eig_feat]).astype(np.float64)
    # Deterministic random hyperplane projection (64 hyperplanes)
    proj_rng = np.random.default_rng(0x5EED64B17)
    hyperplanes = proj_rng.standard_normal((64, len(feat)))
    scores = hyperplanes @ feat
    bits = (scores >= 0.0).astype(np.uint64)
    h = 0
    for bit_idx in range(64):
        if int(bits[bit_idx]) == 1:
            h |= 1 << bit_idx
    return int(h)


def _point_to_triangle_distances_batch(
    pts: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """Vectorized exact Euclidean distance from points ``(..., 3)`` to triangles ``(a, b, c)``."""
    ab = b - a
    ac = c - a
    ap = pts - a
    d1 = np.sum(ab * ap, axis=-1)
    d2 = np.sum(ac * ap, axis=-1)

    bp = pts - b
    d3 = np.sum(ab * bp, axis=-1)
    d4 = np.sum(ac * bp, axis=-1)

    cp = pts - c
    d5 = np.sum(ab * cp, axis=-1)
    d6 = np.sum(ac * cp, axis=-1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    denom = np.where(np.abs(va + vb + vc) > 1e-15, va + vb + vc, 1.0)
    v_bary = vb / denom
    w_bary = vc / denom
    closest = a + ab * v_bary[..., np.newaxis] + ac * w_bary[..., np.newaxis]

    edge_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    t_bc = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) > 1e-15, (d4 - d3) + (d5 - d6), 1.0)
    closest = np.where(edge_bc[..., np.newaxis], b + (c - b) * t_bc[..., np.newaxis], closest)

    edge_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    t_ac = d2 / np.where(np.abs(d2 - d6) > 1e-15, d2 - d6, 1.0)
    closest = np.where(edge_ac[..., np.newaxis], a + ac * t_ac[..., np.newaxis], closest)

    edge_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    t_ab = d1 / np.where(np.abs(d1 - d3) > 1e-15, d1 - d3, 1.0)
    closest = np.where(edge_ab[..., np.newaxis], a + ab * t_ab[..., np.newaxis], closest)

    vert_c = (d6 >= 0.0) & (d5 <= d6)
    closest = np.where(vert_c[..., np.newaxis], c, closest)
    vert_b = (d3 >= 0.0) & (d4 <= d3)
    closest = np.where(vert_b[..., np.newaxis], b, closest)
    vert_a = (d1 <= 0.0) & (d2 <= 0.0)
    closest = np.where(vert_a[..., np.newaxis], a, closest)

    result: np.ndarray = np.linalg.norm(pts - closest, axis=-1)
    return result


def _point_to_mesh_surface_distances(
    pts: np.ndarray,
    tgt_verts: np.ndarray,
    tgt_faces: np.ndarray,
    tgt_face_normals: np.ndarray,
    *,
    k_candidates: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact point-to-triangle surface distance & matched face normal for each point."""
    if len(pts) == 0 or len(tgt_faces) == 0:
        return np.zeros(len(pts), dtype=np.float64), np.zeros((len(pts), 3), dtype=np.float64)

    v0 = tgt_verts[tgt_faces[:, 0]]
    v1 = tgt_verts[tgt_faces[:, 1]]
    v2 = tgt_verts[tgt_faces[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0
    k = min(k_candidates, len(tgt_faces))

    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(centroids)
        _, cand_idx = tree.query(pts, k=k)
        if k == 1:
            cand_idx = cand_idx[:, np.newaxis]
    except ImportError:
        cand_idx = np.empty((len(pts), k), dtype=np.int64)
        chunk = 512
        for i in range(0, len(pts), chunk):
            end = min(i + chunk, len(pts))
            diff = pts[i:end, np.newaxis, :] - centroids[np.newaxis, :, :]
            sq = np.sum(diff * diff, axis=-1)
            part = np.argpartition(sq, kth=k - 1, axis=1)[:, :k]
            cand_idx[i:end] = part

    a_c = v0[cand_idx]
    b_c = v1[cand_idx]
    c_c = v2[cand_idx]
    pts_exp = np.broadcast_to(pts[:, np.newaxis, :], a_c.shape)
    dists = _point_to_triangle_distances_batch(pts_exp, a_c, b_c, c_c)
    best_j = np.argmin(dists, axis=1)
    best_face = cand_idx[np.arange(len(pts)), best_j]
    best_dist = dists[np.arange(len(pts)), best_j]
    return best_dist, tgt_face_normals[best_face]


def _compute_voxel_iou_3d(
    pred_pts: np.ndarray,
    gt_pts: np.ndarray,
    grid_res: int = 32,
) -> float:
    """Compute 3D volumetric occupancy IoU on a shared canonical grid.

    Adapts effective voxel resolution to sample density (avoiding sampling-gap
    dropouts when ``n_samples`` is small) and applies 3D hole-filling when
    ``scipy.ndimage`` is available so closed meshes measure true solid volume.
    """
    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return 0.0
    n_min = min(len(pred_pts), len(gt_pts))
    eff_res = max(16, min(int(grid_res), int(math.sqrt(max(n_min, 256) / 10.0))))
    all_pts = np.vstack([pred_pts, gt_pts])
    bmin = np.min(all_pts, axis=0) - 1e-6
    bmax = np.max(all_pts, axis=0) + 1e-6
    span = np.maximum(bmax - bmin, 1e-6)

    def _vox(pts: np.ndarray) -> np.ndarray:
        coords = np.floor((pts - bmin) / span * (eff_res - 1)).astype(np.int32)
        coords = np.clip(coords, 0, eff_res - 1)
        occ = np.zeros((eff_res, eff_res, eff_res), dtype=bool)
        occ[coords[:, 0], coords[:, 1], coords[:, 2]] = True
        try:
            from scipy.ndimage import binary_closing, binary_fill_holes

            closed = np.asarray(binary_closing(occ, iterations=1), dtype=bool)
            occ = np.asarray(binary_fill_holes(closed), dtype=bool)
        except ImportError:
            pass
        return occ

    vp = _vox(pred_pts)
    vg = _vox(gt_pts)
    union = int(np.sum(vp | vg))
    if union == 0:
        return 1.0
    inter = int(np.sum(vp & vg))
    return float(inter / union)


def compute_surface_comparison_metrics(
    pred_verts: np.ndarray,
    pred_faces: np.ndarray,
    gt_verts: np.ndarray,
    gt_faces: np.ndarray,
    *,
    n_samples: int = 8192,
    seed: int = 42,
    voxel_res: int = 32,
) -> dict[str, float]:
    """Compute Axis-1 reference-based 3D surface comparison metrics between aligned meshes."""
    pv = np.asarray(pred_verts, dtype=np.float64)
    pf = np.asarray(pred_faces, dtype=np.int64)
    gv = np.asarray(gt_verts, dtype=np.float64)
    gf = np.asarray(gt_faces, dtype=np.int64)

    p_pts, p_nrm = _sample_surface_with_normals(pv, pf, n_samples=n_samples, seed=seed)
    g_pts, g_nrm = _sample_surface_with_normals(gv, gf, n_samples=n_samples, seed=seed + 1)

    if len(p_pts) == 0 or len(g_pts) == 0:
        return {
            "sim3_chamfer_mm": float("nan"),
            "chamfer_sum_mm": float("nan"),
            "accuracy_p2s_mm": float("nan"),
            "completeness_p2s_mm": float("nan"),
            "hd95_bbox_pct": float("nan"),
            "f_score_1pct": 0.0,
            "f_score_2pct": 0.0,
            "normal_consistency_cos": 0.0,
            "volumetric_iou_3d": 0.0,
        }

    p_face_nrm, _ = _triangle_normals_and_areas(pv, pf)
    g_face_nrm, _ = _triangle_normals_and_areas(gv, gf)
    d_p2g_m, matched_g_nrm = _point_to_mesh_surface_distances(p_pts, gv, gf, g_face_nrm)
    d_g2p_m, matched_p_nrm = _point_to_mesh_surface_distances(g_pts, pv, pf, p_face_nrm)

    d_p2g_mm = d_p2g_m * 1000.0
    d_g2p_mm = d_g2p_m * 1000.0

    acc_mm = float(np.mean(d_p2g_mm))
    comp_mm = float(np.mean(d_g2p_mm))
    cd_mean_mm = 0.5 * (acc_mm + comp_mm)
    cd_sum_mm = acc_mm + comp_mm

    gt_diag_m = float(np.linalg.norm(np.max(gv, axis=0) - np.min(gv, axis=0)))
    gt_diag_m = max(gt_diag_m, 1e-6)

    hd95_m = max(float(np.percentile(d_p2g_m, 95)), float(np.percentile(d_g2p_m, 95)))
    hd95_bbox_pct = 100.0 * hd95_m / gt_diag_m

    def _fscore(tau_m: float) -> float:
        prec = float(np.mean(d_p2g_m <= tau_m))
        rec = float(np.mean(d_g2p_m <= tau_m))
        if prec + rec <= 1e-12:
            return 0.0
        return 2.0 * prec * rec / (prec + rec)

    f1 = _fscore(0.01 * gt_diag_m)
    f2 = _fscore(0.02 * gt_diag_m)

    cos_p2g = np.abs(np.sum(p_nrm * matched_g_nrm, axis=1))
    cos_g2p = np.abs(np.sum(g_nrm * matched_p_nrm, axis=1))
    normal_cos = 0.5 * (float(np.mean(cos_p2g)) + float(np.mean(cos_g2p)))

    vox_iou = _compute_voxel_iou_3d(p_pts, g_pts, grid_res=voxel_res)

    return {
        "sim3_chamfer_mm": round(cd_mean_mm, 4),
        "chamfer_sum_mm": round(cd_sum_mm, 4),
        "accuracy_p2s_mm": round(acc_mm, 4),
        "completeness_p2s_mm": round(comp_mm, 4),
        "hd95_bbox_pct": round(hd95_bbox_pct, 4),
        "f_score_1pct": round(f1, 4),
        "f_score_2pct": round(f2, 4),
        "normal_consistency_cos": round(normal_cos, 4),
        "volumetric_iou_3d": round(vox_iou, 4),
    }


def compute_novel_view_visual_metrics(
    pred_views_rgb: Sequence[np.ndarray],
    gt_views_rgb: Sequence[np.ndarray],
    pred_masks: Sequence[np.ndarray],
    gt_masks: Sequence[np.ndarray],
    *,
    pred_depths: Sequence[np.ndarray] | None = None,
    gt_depths: Sequence[np.ndarray] | None = None,
    pred_normals: Sequence[np.ndarray] | None = None,
    gt_normals: Sequence[np.ndarray] | None = None,
) -> dict[str, float]:
    """Compute held-out novel-view visual & geometric consistency metrics."""
    n = min(len(pred_views_rgb), len(gt_views_rgb), len(pred_masks), len(gt_masks))
    if n == 0:
        return {}

    ious: list[float] = []
    ssims: list[float] = []
    psnrs: list[float] = []
    depth_l1s: list[float] = []
    normal_errs: list[float] = []

    for i in range(n):
        pm = np.asarray(pred_masks[i]) > 0.5
        gm = np.asarray(gt_masks[i]) > 0.5
        union = int(np.sum(pm | gm))
        inter = int(np.sum(pm & gm))
        ious.append(1.0 if union == 0 else float(inter / union))

        prgb = np.asarray(pred_views_rgb[i])
        grgb = np.asarray(gt_views_rgb[i])
        ssims.append(float(ssim(prgb, grgb)))
        p_val = float(psnr_db(prgb, grgb))
        psnrs.append(min(p_val, 60.0) if math.isfinite(p_val) else 60.0)

        if pred_depths is not None and gt_depths is not None and i < len(pred_depths):
            pd = np.asarray(pred_depths[i], dtype=np.float64)
            gd = np.asarray(gt_depths[i], dtype=np.float64)
            valid = pm & gm & np.isfinite(pd) & np.isfinite(gd) & (gd > 0.0)
            if np.any(valid):
                d_span = max(float(np.ptp(gd[valid])), 1e-4)
                depth_l1s.append(float(np.mean(np.abs(pd[valid] - gd[valid])) / d_span))

        if pred_normals is not None and gt_normals is not None and i < len(pred_normals):
            pn = np.asarray(pred_normals[i], dtype=np.float64)
            gn = np.asarray(gt_normals[i], dtype=np.float64)
            valid = pm & gm
            if np.any(valid):
                pv_n = pn[valid]
                gv_n = gn[valid]
                pv_n = pv_n / np.maximum(np.linalg.norm(pv_n, axis=-1, keepdims=True), 1e-8)
                gv_n = gv_n / np.maximum(np.linalg.norm(gv_n, axis=-1, keepdims=True), 1e-8)
                dots = np.clip(np.sum(pv_n * gv_n, axis=-1), -1.0, 1.0)
                angles = np.degrees(np.arccos(dots))
                normal_errs.append(float(np.mean(angles)))

    out: dict[str, float] = {
        "novel_silhouette_iou": round(float(np.mean(ious)), 4),
        "novel_ssim": round(float(np.mean(ssims)), 4),
        "novel_psnr_db": round(float(np.mean(psnrs)), 3),
    }
    if depth_l1s:
        out["novel_depth_l1_norm"] = round(float(np.mean(depth_l1s)), 4)
    if normal_errs:
        out["novel_normal_err_deg"] = round(float(np.mean(normal_errs)), 3)
    return out
