"""Dual-axis 3D model reconstruction fidelity & standalone asset quality metrics (SYN-RFC-0071).

Tier-1 pure metrics module backing ``ReconBench-v1``:

- **Axis 1 (Reference-Based GT Comparison)**: ``sim3_chamfer_mm``, ``chamfer_sum_mm``,
  ``accuracy_p2s_mm``, ``completeness_p2s_mm``, ``hd95_bbox_pct``, ``f_score_1pct``,
  ``f_score_2pct``, ``normal_consistency_cos``, ``volumetric_iou_3d``,
  ``metric_scale_abs_err``, held-out novel-view visual metrics (``novel_silhouette_iou``,
  ``novel_depth_l1_norm``, ``novel_normal_err_deg``, ``novel_ssim``, ``novel_psnr_db``),
  and humanoid anatomical ROI / symmetry / proportion / whitebox coarseness metrics.
- **Axis 2 (Standalone Intrinsic Quality)**: Tier-0 topological integrity
  (``is_manifold``, ``is_watertight``, ``open_boundary_preserved``, ``non_manifold_edges``,
  ``self_intersecting_ratio``, ``floating_island_ratio``, ``sliver_face_ratio``,
  ``interior_shell_ratio``), surface roughness, optional ``QuadScore`` / ``acmr_vcache``,
  and optional read-only ``Visual-JEV`` cleanliness (never overriding Tier-0 gates,
  ``NEG-RB05``).
- **Pose-Invariant Fingerprint**: ``compute_geometry_simhash64`` delegating to
  ``@aether//geo`` when installed with a deterministic PCA + Osada D2 NumPy Oracle.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from synapse.bridge.aether_bridge import get_aether_geo
from synapse.fgpp.schema import validate_whitebox_coarseness_floor
from synapse.metrics.image_quality import psnr_db, ssim
from synapse.metrics.roundtrip import sample_mesh_surface
from synapse.render_core.mesh import weld_positional_topology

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
    if geo is not None and hasattr(geo, "bvh_closest_points"):
        try:
            idx, dists = geo.bvh_closest_points(tgt, src)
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


def compute_humanoid_anatomy_metrics(
    pred_verts: np.ndarray,
    pred_faces: np.ndarray,
    gt_verts: np.ndarray,
    gt_faces: np.ndarray,
    *,
    anatomy_rois: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None = None,
    has_articulated_limbs: bool = True,
    n_samples: int = 8192,
    seed: int = 42,
) -> dict[str, float]:
    """Compute humanoid-specialized anatomy ROI Chamfer, symmetry, proportion & whitebox gate.

    Parameters
    ----------
    anatomy_rois:
        Optional mapping ``{region_name: ([xmin, ymin, zmin], [xmax, ymax, zmax])}``
        in GT coordinates (e.g. ``head``, ``left_hand``, ``right_hand``, ``feet``).
        When omitted, default normalized Y-band ROIs are inferred from the GT bounding box.
    """
    pv = np.asarray(pred_verts, dtype=np.float64)
    pf = np.asarray(pred_faces, dtype=np.int64)
    gv = np.asarray(gt_verts, dtype=np.float64)
    gf = np.asarray(gt_faces, dtype=np.int64)

    p_pts = sample_mesh_surface(pv, pf, num_samples=n_samples, seed=seed)
    g_pts = sample_mesh_surface(gv, gf, num_samples=n_samples, seed=seed + 1)
    if len(p_pts) == 0 or len(g_pts) == 0:
        return {"whitebox_coarseness_pass": 0.0}

    gt_min = np.min(gv, axis=0)
    gt_max = np.max(gv, axis=0)
    gt_ext = np.maximum(gt_max - gt_min, 1e-6)

    resolved_rois: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if anatomy_rois:
        for name, (lo, hi) in anatomy_rois.items():
            resolved_rois[name] = (
                np.asarray(lo, dtype=np.float64),
                np.asarray(hi, dtype=np.float64),
            )
    else:
        # Infer canonical Y-up human bands: head (top 18%), hands (outer 30% X, mid Y), feet (bottom 12%)
        y0, h = float(gt_min[1]), float(gt_ext[1])
        xc = 0.5 * (float(gt_min[0]) + float(gt_max[0]))
        half_w = 0.5 * float(gt_ext[0])
        resolved_rois = {
            "head": (
                np.array([gt_min[0], y0 + 0.82 * h, gt_min[2]]),
                np.array([gt_max[0], gt_max[1], gt_max[2]]),
            ),
            "left_hand": (
                np.array([xc + 0.45 * half_w, y0 + 0.35 * h, gt_min[2]]),
                np.array([gt_max[0], y0 + 0.80 * h, gt_max[2]]),
            ),
            "right_hand": (
                np.array([gt_min[0], y0 + 0.35 * h, gt_min[2]]),
                np.array([xc - 0.45 * half_w, y0 + 0.80 * h, gt_max[2]]),
            ),
            "feet": (
                np.array([gt_min[0], y0, gt_min[2]]),
                np.array([gt_max[0], y0 + 0.12 * h, gt_max[2]]),
            ),
        }

    p_face_nrm, _ = _triangle_normals_and_areas(pv, pf)
    g_face_nrm, _ = _triangle_normals_and_areas(gv, gf)

    roi_chamfers: list[float] = []
    for lo_arr, hi_arr in resolved_rois.values():
        g_in = g_pts[np.all((g_pts >= lo_arr) & (g_pts <= hi_arr), axis=1)]
        if len(g_in) < 8:
            continue
        p_in = p_pts[np.all((p_pts >= lo_arr) & (p_pts <= hi_arr), axis=1)]
        d_g2p_arr, _ = _point_to_mesh_surface_distances(g_in, pv, pf, p_face_nrm)
        d_g2p = float(np.mean(d_g2p_arr)) * 1000.0
        if len(p_in) >= 8:
            d_p2g_arr, _ = _point_to_mesh_surface_distances(p_in, gv, gf, g_face_nrm)
            d_p2g = float(np.mean(d_p2g_arr)) * 1000.0
            roi_chamfers.append(0.5 * (d_g2p + d_p2g))
        else:
            roi_chamfers.append(d_g2p)

    # Bilateral X-symmetry error relative to GT mid-plane (exact point-to-surface)
    mid_x = 0.5 * (float(gt_min[0]) + float(gt_max[0]))
    mirrored = p_pts.copy()
    mirrored[:, 0] = 2.0 * mid_x - mirrored[:, 0]
    sym_d, _ = _point_to_mesh_surface_distances(mirrored, pv, pf, p_face_nrm)
    sym_err_mm = float(np.mean(sym_d)) * 1000.0

    # Envelope axis proportion error (%)
    p_ext = np.maximum(np.max(pv, axis=0) - np.min(pv, axis=0), 1e-6)
    p_ratios = p_ext / max(float(p_ext[1]), 1e-6)
    g_ratios = gt_ext / max(float(gt_ext[1]), 1e-6)
    prop_err_pct = float(np.max(np.abs(p_ratios - g_ratios) / np.maximum(g_ratios, 1e-6)) * 100.0)

    coarseness_ok = validate_whitebox_coarseness_floor(
        vertex_count=len(pv),
        has_articulated_limbs=has_articulated_limbs,
        is_character=True,
    )

    out: dict[str, float] = {
        "bilateral_symmetry_err_mm": round(sym_err_mm, 4),
        "limb_proportion_err_pct": round(prop_err_pct, 3),
        "whitebox_coarseness_pass": 1.0 if coarseness_ok else 0.0,
    }
    if roi_chamfers:
        out["roi_head_hand_foot_chamfer_mm"] = round(float(np.mean(roi_chamfers)), 4)
    return out


def _analyze_mesh_topology_fast(
    verts: np.ndarray,
    faces: np.ndarray,
) -> dict[str, float]:
    """Vectorized Tier-0 mesh topology & surface health analysis (no heavy deps)."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    n_verts = len(v)
    n_faces = len(f)
    if n_verts == 0 or n_faces == 0:
        return {
            "is_manifold": 0.0,
            "is_watertight": 0.0,
            "non_manifold_edges": 0.0,
            "num_boundary_edges": 0.0,
            "degenerate_face_ratio": 1.0,
            "sliver_face_ratio": 1.0,
            "floating_island_ratio": 1.0,
            "self_intersecting_ratio": 0.0,
            "interior_shell_ratio": 0.0,
            "surface_roughness_var": 1.0,
            "vertex_count": float(n_verts),
            "face_count": float(n_faces),
            "glb_export_contract_pass": 0.0,
        }

    finite_ok = bool(np.all(np.isfinite(v))) and int(np.min(f)) >= 0 and int(np.max(f)) < n_verts
    if not finite_ok:
        return {
            "is_manifold": 0.0,
            "is_watertight": 0.0,
            "non_manifold_edges": float(n_faces),
            "num_boundary_edges": 0.0,
            "degenerate_face_ratio": 1.0,
            "sliver_face_ratio": 1.0,
            "floating_island_ratio": 1.0,
            "self_intersecting_ratio": 0.0,
            "interior_shell_ratio": 0.0,
            "surface_roughness_var": 1.0,
            "vertex_count": float(n_verts),
            "face_count": float(n_faces),
            "glb_export_contract_pass": 0.0,
        }

    # Weld split-normal / split-UV coincident vertices before topological incidence analysis
    wv, wf = weld_positional_topology(v.astype(np.float32), f.astype(np.int32))
    v = np.asarray(wv, dtype=np.float64)
    f = np.asarray(wf, dtype=np.int64)
    n_verts = len(v)
    n_faces = len(f)
    if n_verts == 0 or n_faces == 0:
        return {
            "is_manifold": 0.0,
            "is_watertight": 0.0,
            "non_manifold_edges": 0.0,
            "num_boundary_edges": 0.0,
            "degenerate_face_ratio": 1.0,
            "sliver_face_ratio": 1.0,
            "floating_island_ratio": 1.0,
            "self_intersecting_ratio": 0.0,
            "interior_shell_ratio": 0.0,
            "surface_roughness_var": 1.0,
            "vertex_count": float(n_verts),
            "face_count": float(n_faces),
            "glb_export_contract_pass": 0.0,
        }

    # Edge incidence counts (vectorized edge sorting + unique)
    e01 = np.sort(f[:, [0, 1]], axis=1)
    e12 = np.sort(f[:, [1, 2]], axis=1)
    e20 = np.sort(f[:, [2, 0]], axis=1)
    all_edges = np.vstack([e01, e12, e20])
    edge_keys = all_edges[:, 0] * np.int64(n_verts) + all_edges[:, 1]
    _, counts = np.unique(edge_keys, return_counts=True)
    non_manifold_edges = int(np.sum(counts > 2))
    boundary_edges = int(np.sum(counts == 1))
    is_manifold = non_manifold_edges == 0
    is_watertight = is_manifold and boundary_edges == 0

    # Degenerate & sliver faces (aspect ratio > 20:1)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    l0 = np.linalg.norm(v1 - v0, axis=1)
    l1 = np.linalg.norm(v2 - v1, axis=1)
    l2 = np.linalg.norm(v0 - v2, axis=1)
    face_normals, areas = _triangle_normals_and_areas(v, f)
    degen_mask = areas <= 1e-12
    max_edge = np.maximum(np.maximum(l0, l1), l2)
    perim = l0 + l1 + l2
    # Altitude h = 2 * area / max_edge; aspect ratio ~ max_edge / h = max_edge^2 / (2 * area)
    aspect = (max_edge * max_edge) / np.maximum(2.0 * areas, 1e-12)
    sliver_mask = (~degen_mask) & ((aspect > 20.0) | (perim <= 1e-12))

    # Connected components via union-find on vertices
    parent = list(range(n_verts))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in all_edges:
        ra, rb = _find(int(a)), _find(int(b))
        if ra != rb:
            parent[rb] = ra

    comp_face_counts: Counter[int] = Counter()
    for tri in f:
        comp_face_counts[_find(int(tri[0]))] += 1
    if len(comp_face_counts) <= 1:
        floating_faces = 0
    else:
        largest_id, _ = comp_face_counts.most_common(1)[0]
        debris_thresh = max(24, int(0.02 * n_faces))
        floating_faces = sum(
            cnt
            for cid, cnt in comp_face_counts.items()
            if cid != largest_id and cnt < debris_thresh
        )
    floating_ratio = float(floating_faces / max(n_faces, 1))

    # Surface roughness variance via adjacent face normal dihedral variance
    edge_to_faces: dict[int, list[int]] = defaultdict(list)
    for fi in range(n_faces):
        for k in (
            int(edge_keys[fi]),
            int(edge_keys[fi + n_faces]),
            int(edge_keys[fi + 2 * n_faces]),
        ):
            if len(edge_to_faces[k]) < 2:
                edge_to_faces[k].append(fi)
    dihedral_diffs: list[float] = []
    for flist in edge_to_faces.values():
        if len(flist) == 2:
            dot = float(np.clip(np.dot(face_normals[flist[0]], face_normals[flist[1]]), -1.0, 1.0))
            dihedral_diffs.append(1.0 - dot)
    roughness_var = float(np.var(dihedral_diffs)) if dihedral_diffs else 0.0

    # Optional native @aether//geo enrichment (self-intersections, QuadScore, interior shells)
    self_int_ratio = 0.0
    interior_ratio = 0.0
    quad_score: float | None = None
    geo = get_aether_geo()
    if geo is not None:
        if hasattr(geo, "count_self_intersections"):
            try:
                si = int(geo.count_self_intersections(v.astype(np.float32), f.astype(np.int32)))
                self_int_ratio = float(si / max(n_faces, 1))
            except (RuntimeError, ValueError, TypeError, AttributeError):
                pass
        if hasattr(geo, "analyze_recon_mesh"):
            try:
                diag = geo.analyze_recon_mesh(v.astype(np.float32), f.astype(np.int32))
                if isinstance(diag, Mapping):
                    if "interior_shell_ratio" in diag:
                        interior_ratio = float(diag["interior_shell_ratio"])
                    if "quad_score" in diag:
                        quad_score = float(diag["quad_score"])
            except (RuntimeError, ValueError, TypeError, AttributeError):
                pass

    bbox_span = np.max(v, axis=0) - np.min(v, axis=0)
    bbox_diag = float(np.linalg.norm(bbox_span))
    export_contract_ok = (
        n_verts >= 3
        and n_faces >= 1
        and bbox_diag > 1e-6
        and float(np.mean(degen_mask)) < 0.99
    )

    res: dict[str, float] = {
        "is_manifold": 1.0 if is_manifold else 0.0,
        "is_watertight": 1.0 if is_watertight else 0.0,
        "non_manifold_edges": float(non_manifold_edges),
        "num_boundary_edges": float(boundary_edges),
        "degenerate_face_ratio": round(float(np.mean(degen_mask)), 5),
        "sliver_face_ratio": round(float(np.mean(sliver_mask)), 5),
        "floating_island_ratio": round(floating_ratio, 5),
        "self_intersecting_ratio": round(self_int_ratio, 5),
        "interior_shell_ratio": round(interior_ratio, 5),
        "surface_roughness_var": round(roughness_var, 5),
        "vertex_count": float(n_verts),
        "face_count": float(n_faces),
        "glb_export_contract_pass": 1.0 if export_contract_ok else 0.0,
    }
    if quad_score is not None:
        res["quad_score_composite"] = round(quad_score, 4)
    return res


def compute_intrinsic_mesh_quality(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    topology_policy: TopologyPolicyMode = "strict",
    shading_mode: ShadingMode = "clay_matte",
    jev_probe_severities: Mapping[str, float] | None = None,
    quad_score_composite: float | None = None,
    acmr_vcache: float | None = None,
    gt_has_open_boundary: bool = False,
) -> dict[str, float]:
    """Compute Axis-2 reference-free standalone 3D asset quality metrics.

    Respects ``topology_policy="open_surface_allowed"`` (``NEG-RB06``) and
    automatically filters texture-only Visual-JEV probes on neutral clay renders
    (``OQ-RB-02``).
    """
    metrics = _analyze_mesh_topology_fast(verts, faces)

    if topology_policy == "open_surface_allowed":
        has_boundary = metrics["num_boundary_edges"] > 0.0
        preserved = (has_boundary == gt_has_open_boundary) if gt_has_open_boundary else True
        metrics["open_boundary_preserved"] = 1.0 if preserved else 0.0
    else:
        metrics["open_boundary_preserved"] = 1.0

    if quad_score_composite is not None:
        metrics["quad_score_composite"] = round(float(quad_score_composite), 4)
    if acmr_vcache is not None:
        metrics["acmr_vcache"] = round(float(acmr_vcache), 4)

    if jev_probe_severities:
        applicable: list[float] = []
        for probe, sev in jev_probe_severities.items():
            if shading_mode != "textured_pbr" and probe in _TEXTURE_ONLY_JEV_PROBES:
                continue
            if math.isfinite(float(sev)):
                applicable.append(float(np.clip(sev, 0.0, 1.0)))
        if applicable:
            # Cleanliness is 1 - max defect severity (conservative) blended with mean
            clean = 1.0 - (0.6 * max(applicable) + 0.4 * float(np.mean(applicable)))
            metrics["jev_cleanliness_score"] = round(float(np.clip(clean, 0.0, 1.0)), 4)

    return metrics


@dataclass
class ReconFidelityReport:
    """Unified dual-axis evaluation report for one reconstructed 3D asset."""

    # Axis 1: GT surface geometry
    sim3_chamfer_mm: float | None = None
    chamfer_sum_mm: float | None = None
    accuracy_p2s_mm: float | None = None
    completeness_p2s_mm: float | None = None
    hd95_bbox_pct: float | None = None
    f_score_1pct: float | None = None
    f_score_2pct: float | None = None
    normal_consistency_cos: float | None = None
    volumetric_iou_3d: float | None = None
    metric_scale_abs_err: float | None = None

    # Axis 1: Held-out novel views
    novel_silhouette_iou: float | None = None
    novel_depth_l1_norm: float | None = None
    novel_normal_err_deg: float | None = None
    novel_ssim: float | None = None
    novel_psnr_db: float | None = None
    novel_dino_cos_sim: float | None = None
    cross_renderer_iou: float | None = None

    # Axis 1: Humanoid / anatomy specialization
    roi_head_hand_foot_chamfer_mm: float | None = None
    bilateral_symmetry_err_mm: float | None = None
    limb_proportion_err_pct: float | None = None
    whitebox_coarseness_pass: float | None = None

    # Axis 2: Standalone intrinsic quality
    is_manifold: float = 0.0
    is_watertight: float = 0.0
    open_boundary_preserved: float = 1.0
    non_manifold_edges: float = 0.0
    degenerate_face_ratio: float = 0.0
    sliver_face_ratio: float = 0.0
    floating_island_ratio: float = 0.0
    self_intersecting_ratio: float = 0.0
    interior_shell_ratio: float = 0.0
    surface_roughness_var: float = 0.0
    quad_score_composite: float | None = None
    acmr_vcache: float | None = None
    jev_cleanliness_score: float | None = None
    glb_export_contract_pass: float = 1.0

    # Summary pillars & composite score
    pillar_scores: dict[str, float | None] = field(default_factory=dict)
    composite_score: float = 0.0
    tier0_topology_passed: bool = True

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in self.__dict__.items():
            if isinstance(v, float) and not math.isfinite(v):
                out[k] = None
            else:
                out[k] = v
        return out


def compute_recon_pillar_scores(
    report: ReconFidelityReport,
    *,
    topology_policy: TopologyPolicyMode = "strict",
    evaluate_metric_scale: bool = False,
) -> tuple[dict[str, float | None], float, bool]:
    """Compute 5 normalized ``0..100`` pillar scores, weighted composite, and Tier-0 pass flag.

    Enforces ``NEG-RB05``: if Tier-0 topological integrity fails (non-manifold or
    invalid GLB contract), ``tier0_topology_passed`` is strictly ``False`` regardless
    of Visual-JEV score.

    Note on ``PLAN-M87`` scoring integrity:
    - ``metric_scale_abs_err`` is included in ``Anatomy & Detail`` ONLY when
      ``evaluate_metric_scale=True`` (calibrated multi-view / metric models), preventing
      arbitrary generator unit-box conventions (``[-1, 1]`` vs ``[-0.5, 0.5]``) from
      acting as a random ±18-point lottery on non-humanoid assets.
    - When neither ``jev_cleanliness_score`` nor ``acmr_vcache`` is supplied,
      ``Visual-JEV & Readiness`` is ``None`` if the export contract passed (no free
      100-point inflation) and ``0.0`` if the export contract failed.
    """

    def _low(val: float | None, ideal: float, ceil: float) -> float | None:
        if val is None or not math.isfinite(val):
            return None
        if val <= ideal:
            return 100.0
        if val >= ceil:
            return 0.0
        return 100.0 * (ceil - val) / max(ceil - ideal, 1e-9)

    def _high(val: float | None, floor: float, ideal: float) -> float | None:
        if val is None or not math.isfinite(val):
            return None
        if val >= ideal:
            return 100.0
        if val <= floor:
            return 0.0
        return 100.0 * (val - floor) / max(ideal - floor, 1e-9)

    def _mean(vals: Sequence[float | None]) -> float | None:
        present = [v for v in vals if v is not None]
        if not present:
            return None
        return round(float(sum(present) / len(present)), 2)

    p1_geom = _mean(
        [
            _low(report.sim3_chamfer_mm, 2.0, 45.0),
            _low(report.accuracy_p2s_mm, 2.0, 45.0),
            _low(report.completeness_p2s_mm, 2.0, 45.0),
            _low(report.hd95_bbox_pct, 0.5, 10.0),
            _high(report.f_score_1pct, 0.20, 0.95),
            _high(report.normal_consistency_cos, 0.65, 0.98),
            _high(report.volumetric_iou_3d, 0.35, 0.95),
        ]
    )

    p2_mv = _mean(
        [
            _high(report.novel_silhouette_iou, 0.55, 0.97),
            _low(report.novel_depth_l1_norm, 0.01, 0.20),
            _low(report.novel_normal_err_deg, 4.0, 35.0),
            _high(report.novel_ssim, 0.65, 0.97),
            _high(report.novel_dino_cos_sim, 0.60, 0.96),
            _high(report.cross_renderer_iou, 0.85, 0.99),
        ]
    )

    watertight_term = (
        100.0 * report.open_boundary_preserved
        if topology_policy == "open_surface_allowed"
        else 100.0 * report.is_watertight
    )
    p3_topo = _mean(
        [
            100.0 * report.is_manifold,
            watertight_term,
            _low(report.self_intersecting_ratio, 0.0, 0.08),
            _low(report.floating_island_ratio, 0.0, 0.15),
            _low(report.sliver_face_ratio, 0.01, 0.25),
            _low(report.surface_roughness_var, 0.02, 0.40),
            _high(report.quad_score_composite, 0.40, 0.92),
        ]
    )

    p4_anatomy = _mean(
        [
            _low(report.roi_head_hand_foot_chamfer_mm, 3.0, 50.0),
            _low(report.bilateral_symmetry_err_mm, 2.0, 40.0),
            _low(report.limb_proportion_err_pct, 1.0, 20.0),
            100.0 * report.whitebox_coarseness_pass
            if report.whitebox_coarseness_pass is not None
            else None,
            _low(report.metric_scale_abs_err, 0.02, 0.40) if evaluate_metric_scale else None,
        ]
    )

    if report.glb_export_contract_pass < 0.5:
        p5_readiness: float | None = 0.0
    elif report.jev_cleanliness_score is None and report.acmr_vcache is None:
        p5_readiness = None
    else:
        p5_readiness = _mean(
            [
                _high(report.jev_cleanliness_score, 0.30, 0.95),
                100.0 * report.glb_export_contract_pass,
                _low(report.acmr_vcache, 0.65, 1.40),
            ]
        )

    pillars: dict[str, float | None] = {
        "3D Geometry": p1_geom,
        "Multi-View Fidelity": p2_mv,
        "Topology & Mesh Health": p3_topo,
        "Anatomy & Detail": p4_anatomy,
        "Visual-JEV & Readiness": p5_readiness,
    }
    weights = {
        "3D Geometry": 0.30,
        "Multi-View Fidelity": 0.20,
        "Topology & Mesh Health": 0.20,
        "Anatomy & Detail": 0.15,
        "Visual-JEV & Readiness": 0.15,
    }
    num = 0.0
    den = 0.0
    for k, w in weights.items():
        v = pillars[k]
        if v is not None:
            num += w * v
            den += w
    composite = round(num / den, 2) if den > 0.0 else 0.0

    # NEG-RB05: Tier-0 hard topology integrity cannot be bypassed by JEV
    tier0_ok = (
        report.is_manifold >= 0.5
        and report.glb_export_contract_pass >= 0.5
        and report.degenerate_face_ratio <= 0.10
        and (
            report.open_boundary_preserved >= 0.5
            if topology_policy == "open_surface_allowed"
            else True
        )
    )
    return pillars, composite, tier0_ok


def evaluate_recon_fidelity(
    pred_verts: np.ndarray,
    pred_faces: np.ndarray,
    gt_verts: np.ndarray | None = None,
    gt_faces: np.ndarray | None = None,
    *,
    topology_policy: TopologyPolicyMode = "strict",
    shading_mode: ShadingMode = "clay_matte",
    metric_scale_abs_err: float | None = None,
    evaluate_metric_scale: bool = False,
    is_humanoid: bool = False,
    anatomy_rois: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None = None,
    novel_view_metrics: Mapping[str, float] | None = None,
    jev_probe_severities: Mapping[str, float] | None = None,
    quad_score_composite: float | None = None,
    acmr_vcache: float | None = None,
    cross_renderer_iou: float | None = None,
    n_samples: int = 8192,
    seed: int = 42,
) -> ReconFidelityReport:
    """Run complete dual-axis (Axis 1 GT + Axis 2 Intrinsic) reconstruction evaluation."""
    gt_has_open = False
    if gt_verts is not None and gt_faces is not None and len(gt_faces) > 0:
        gt_topo = _analyze_mesh_topology_fast(gt_verts, gt_faces)
        gt_has_open = gt_topo["num_boundary_edges"] > 0.0

    intrinsic = compute_intrinsic_mesh_quality(
        pred_verts,
        pred_faces,
        topology_policy=topology_policy,
        shading_mode=shading_mode,
        jev_probe_severities=jev_probe_severities,
        quad_score_composite=quad_score_composite,
        acmr_vcache=acmr_vcache,
        gt_has_open_boundary=gt_has_open,
    )

    rep = ReconFidelityReport(
        metric_scale_abs_err=(
            round(float(metric_scale_abs_err), 4) if metric_scale_abs_err is not None else None
        ),
        cross_renderer_iou=(
            round(float(cross_renderer_iou), 4) if cross_renderer_iou is not None else None
        ),
        is_manifold=intrinsic["is_manifold"],
        is_watertight=intrinsic["is_watertight"],
        open_boundary_preserved=intrinsic["open_boundary_preserved"],
        non_manifold_edges=intrinsic["non_manifold_edges"],
        degenerate_face_ratio=intrinsic["degenerate_face_ratio"],
        sliver_face_ratio=intrinsic["sliver_face_ratio"],
        floating_island_ratio=intrinsic["floating_island_ratio"],
        self_intersecting_ratio=intrinsic["self_intersecting_ratio"],
        interior_shell_ratio=intrinsic["interior_shell_ratio"],
        surface_roughness_var=intrinsic["surface_roughness_var"],
        quad_score_composite=intrinsic.get("quad_score_composite"),
        acmr_vcache=intrinsic.get("acmr_vcache"),
        jev_cleanliness_score=intrinsic.get("jev_cleanliness_score"),
        glb_export_contract_pass=intrinsic["glb_export_contract_pass"],
    )

    if gt_verts is not None and gt_faces is not None and len(gt_faces) > 0:
        surf = compute_surface_comparison_metrics(
            pred_verts,
            pred_faces,
            gt_verts,
            gt_faces,
            n_samples=n_samples,
            seed=seed,
        )
        rep.sim3_chamfer_mm = surf["sim3_chamfer_mm"]
        rep.chamfer_sum_mm = surf["chamfer_sum_mm"]
        rep.accuracy_p2s_mm = surf["accuracy_p2s_mm"]
        rep.completeness_p2s_mm = surf["completeness_p2s_mm"]
        rep.hd95_bbox_pct = surf["hd95_bbox_pct"]
        rep.f_score_1pct = surf["f_score_1pct"]
        rep.f_score_2pct = surf["f_score_2pct"]
        rep.normal_consistency_cos = surf["normal_consistency_cos"]
        rep.volumetric_iou_3d = surf["volumetric_iou_3d"]

        if is_humanoid:
            anat = compute_humanoid_anatomy_metrics(
                pred_verts,
                pred_faces,
                gt_verts,
                gt_faces,
                anatomy_rois=anatomy_rois,
                n_samples=n_samples,
                seed=seed,
            )
            rep.roi_head_hand_foot_chamfer_mm = anat.get("roi_head_hand_foot_chamfer_mm")
            rep.bilateral_symmetry_err_mm = anat.get("bilateral_symmetry_err_mm")
            rep.limb_proportion_err_pct = anat.get("limb_proportion_err_pct")
            rep.whitebox_coarseness_pass = anat.get("whitebox_coarseness_pass")

    if novel_view_metrics:
        rep.novel_silhouette_iou = novel_view_metrics.get("novel_silhouette_iou")
        rep.novel_depth_l1_norm = novel_view_metrics.get("novel_depth_l1_norm")
        rep.novel_normal_err_deg = novel_view_metrics.get("novel_normal_err_deg")
        rep.novel_ssim = novel_view_metrics.get("novel_ssim")
        rep.novel_psnr_db = novel_view_metrics.get("novel_psnr_db")
        rep.novel_dino_cos_sim = novel_view_metrics.get("novel_dino_cos_sim")

    pillars, composite, tier0_ok = compute_recon_pillar_scores(
        rep,
        topology_policy=topology_policy,
        evaluate_metric_scale=evaluate_metric_scale,
    )
    rep.pillar_scores = pillars
    rep.composite_score = composite
    rep.tier0_topology_passed = tier0_ok
    return rep


__all__ = [
    "ReconFidelityReport",
    "ShadingMode",
    "TopologyPolicyMode",
    "compute_geometry_simhash64",
    "compute_humanoid_anatomy_metrics",
    "compute_intrinsic_mesh_quality",
    "compute_novel_view_visual_metrics",
    "compute_recon_pillar_scores",
    "compute_surface_comparison_metrics",
    "evaluate_recon_fidelity",
]
