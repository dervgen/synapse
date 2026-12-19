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
from typing import Any

import numpy as np

from synapse.bridge.aether_bridge import get_aether_geo
from synapse.fgpp.schema import validate_whitebox_coarseness_floor
from synapse.metrics._recon_fidelity_surface import (
    _TEXTURE_ONLY_JEV_PROBES as _TEXTURE_ONLY_JEV_PROBES,
)
from synapse.metrics._recon_fidelity_surface import (
    ShadingMode as ShadingMode,
)
from synapse.metrics._recon_fidelity_surface import (
    TopologyPolicyMode as TopologyPolicyMode,
)
from synapse.metrics._recon_fidelity_surface import (
    _compute_voxel_iou_3d as _compute_voxel_iou_3d,
)
from synapse.metrics._recon_fidelity_surface import (
    _nearest_indices_and_distances as _nearest_indices_and_distances,
)
from synapse.metrics._recon_fidelity_surface import (
    _point_to_mesh_surface_distances as _point_to_mesh_surface_distances,
)
from synapse.metrics._recon_fidelity_surface import (
    _point_to_triangle_distances_batch as _point_to_triangle_distances_batch,
)
from synapse.metrics._recon_fidelity_surface import (
    _sample_surface_with_normals as _sample_surface_with_normals,
)
from synapse.metrics._recon_fidelity_surface import (
    _triangle_normals_and_areas as _triangle_normals_and_areas,
)
from synapse.metrics._recon_fidelity_surface import (
    compute_geometry_simhash64 as compute_geometry_simhash64,
)
from synapse.metrics._recon_fidelity_surface import (
    compute_novel_view_visual_metrics as compute_novel_view_visual_metrics,
)
from synapse.metrics._recon_fidelity_surface import (
    compute_surface_comparison_metrics as compute_surface_comparison_metrics,
)
from synapse.metrics.roundtrip import sample_mesh_surface
from synapse.render_core.mesh import weld_positional_topology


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
        n_verts >= 3 and n_faces >= 1 and bbox_diag > 1e-6 and float(np.mean(degen_mask)) < 0.99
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
