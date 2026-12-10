# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""WGP-RoundTrip-Bench v1 manifest loader & 3-Gate Ground-Truth evaluator (SYN-RFC-0078 PR-WG04).

Decouples 3D reconstruction evaluation into three orthogonal attribution gates:
  - **Gate A (Compiler Ceiling)**: ``Compile(W_GT) vs. M_GT`` (bit-exact drift, Chamfer, F1@2mm,
    cavity recall, and 8-view isolated holdout SSIM with zero AI noise).
  - **Gate B (Inverse Parsing)**: ``W_hat vs. W_GT`` via execution-aware 3D voxel IoU Hungarian
    bipartite part-graph matching (invariant to CSG/Revolve non-uniqueness, penalizes unsplit blobs).
  - **Gate C (Closed-Loop Round-Trip)**: 1-shot vs. derivative-free orthographic silhouette
    parameter refinement against ``M_GT`` and 8 unseen holdout views.
"""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bench._wgp_roundtrip_pilots import build_pilot_cases, render_wgp_roundtrip_html
from synapse.bench.wgp_roundtrip_gt import (
    HOLDOUT_8VIEW_ANGLES_DEG,
    GtVisualAndSliceQuartet,
    _mask_has_interior_cavity,
    extract_exact_mesh_slice_stack,
    extract_gt_quartet,
    min_holdout_separation_from_ortho_deg,
    render_turntable_shaded_depth,
)
from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.metrics.blueprint_fidelity import rasterize_mesh_ortho_mask
from synapse.metrics.image_quality import ssim
from synapse.metrics.roundtrip import sample_mesh_surface
from synapse.models.spdx import is_commercial_spdx_license
from synapse.recon.blueprint._connectors import AssembledPartMesh
from synapse.recon.wgp_geo import (
    WgpGeoBlueprint,
    WgpGeoCompiler,
    compile_wgp_geo_blueprint,
    format_wgp_geo_dsl,
)


@dataclass(frozen=True)
class WgpRoundTripSlot:
    """Validated Google Drive Ground-Truth entry in ``WGP-RoundTrip-Bench v1``."""

    slot_id: str
    tier: str
    domain_category: str
    primary_ops: tuple[str, ...]
    gdrive_source_uri: str
    spdx_license: str
    commercial_allowed: bool
    training_allowed: bool


@dataclass(frozen=True)
class WgpRoundTripManifest:
    """Loaded ``WGP-RoundTrip-Bench v1`` 24-slot manifest after ``NEG-WG06`` audit."""

    schema_version: str
    benchmark_name: str
    slots: list[WgpRoundTripSlot]
    commercial_slot_count: int


@dataclass(frozen=True)
class GateACompilerScore:
    """Gate A metrics: deterministic compiler & WGP-Geo expressiveness ceiling."""

    max_vertex_drift_m: float
    sha256_deterministic: bool
    all_manifold: bool
    chamfer_metric_mm: float
    f1_at_2mm: float
    slice_section_iou: float
    cavity_recall: float
    holdout_8view_iou: float
    holdout_8view_ssim: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_vertex_drift_m": self.max_vertex_drift_m,
            "sha256_deterministic": self.sha256_deterministic,
            "all_manifold": self.all_manifold,
            "chamfer_metric_mm": round(self.chamfer_metric_mm, 5),
            "f1_at_2mm": round(self.f1_at_2mm, 6),
            "slice_section_iou": round(self.slice_section_iou, 6),
            "cavity_recall": round(self.cavity_recall, 6),
            "holdout_8view_iou": round(self.holdout_8view_iou, 6),
            "holdout_8view_ssim": round(self.holdout_8view_ssim, 6),
            "passed": self.passed,
        }


@dataclass(frozen=True)
class GateBInverseScore:
    """Gate B metrics: execution-aware Hungarian part-graph matching & program parsimony."""

    compile_valid: bool
    pred_parts: int
    gt_parts: int
    matched_parts: int
    part_precision: float
    part_recall: float
    part_graph_f1: float
    mean_matched_part_iou: float
    program_compactness_ratio: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "compile_valid": self.compile_valid,
            "pred_parts": self.pred_parts,
            "gt_parts": self.gt_parts,
            "matched_parts": self.matched_parts,
            "part_precision": round(self.part_precision, 6),
            "part_recall": round(self.part_recall, 6),
            "part_graph_f1": round(self.part_graph_f1, 6),
            "mean_matched_part_iou": round(self.mean_matched_part_iou, 6),
            "program_compactness_ratio": round(self.program_compactness_ratio, 4),
            "passed": self.passed,
        }


@dataclass(frozen=True)
class GateCClosedLoopScore:
    """Gate C metrics: 1-shot vs. silhouette-guided closed-loop 3D & holdout recovery."""

    init_chamfer_mm: float
    refined_chamfer_mm: float
    init_f1_at_2mm: float
    refined_f1_at_2mm: float
    init_holdout_ssim: float
    refined_holdout_ssim: float
    recovered_params: dict[str, float]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "init_chamfer_mm": round(self.init_chamfer_mm, 4),
            "refined_chamfer_mm": round(self.refined_chamfer_mm, 4),
            "init_f1_at_2mm": round(self.init_f1_at_2mm, 6),
            "refined_f1_at_2mm": round(self.refined_f1_at_2mm, 6),
            "init_holdout_ssim": round(self.init_holdout_ssim, 6),
            "refined_holdout_ssim": round(self.refined_holdout_ssim, 6),
            "recovered_params": {k: round(v, 5) for k, v in self.recovered_params.items()},
            "passed": self.passed,
        }


def load_wgp_roundtrip_manifest(manifest_path: Path) -> WgpRoundTripManifest:
    """Load ``benchmarks/wgp_roundtrip_bench/manifest_v1.json`` and enforce ``NEG-WG06``."""
    if not manifest_path.is_file():
        raise AssetNotFoundError(
            f"WGP-RoundTrip-Bench manifest not found: {manifest_path}",
            agent_fix_hint="Pass benchmarks/wgp_roundtrip_bench/manifest_v1.json.",
        )
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != "wgp_roundtrip_bench_manifest.v1":
        raise ContractValidationError(
            f"NEG-WG01: invalid manifest schema_version in '{manifest_path}'.",
            agent_fix_hint="Expected schema_version='wgp_roundtrip_bench_manifest.v1'.",
        )

    min_sep = float(raw.get("curation_policy", {}).get("min_holdout_view_separation_deg", 0.0))
    if min_sep < 15.0:
        raise ContractValidationError(
            f"NEG-WG06: min_holdout_view_separation_deg={min_sep} must be >= 15.0 deg.",
            agent_fix_hint="Isolate novel evaluation cameras >= 15 deg from input views.",
        )

    slots: list[WgpRoundTripSlot] = []
    comm_count = 0
    for item in raw.get("slots", []):
        sid = str(item.get("slot_id", "")).strip()
        spdx = str(item.get("spdx_license", "")).strip()
        comm = bool(item.get("commercial_allowed", False))
        train = bool(item.get("training_allowed", False))
        uri = str(item.get("gdrive_source_uri", "")).strip()

        if train:
            raise ContractValidationError(
                f"NEG-WG06 (NEG-BP03): benchmark slot '{sid}' has training_allowed=true.",
                agent_fix_hint="Keep training_allowed=false on all held-out evaluation benchmark slots.",
            )
        if comm and not is_commercial_spdx_license(spdx):
            raise ContractValidationError(
                f"NEG-WG06: slot '{sid}' claims commercial_allowed=true with non-commercial SPDX '{spdx}'.",
                agent_fix_hint="Mark non-commercial/copyleft/ASWF/Pixar assets commercial_allowed=false.",
            )
        if "sole_mates" in uri.lower():
            raise ContractValidationError(
                f"NEG-WG06: slot '{sid}' references 2D-only Nuke EXR archive 'sole_mates'.",
                agent_fix_hint="Select verified 3D mesh/USD assets from google-drive-live-inventory.md.",
            )
        if comm:
            comm_count += 1
        slots.append(
            WgpRoundTripSlot(
                slot_id=sid,
                tier=str(item.get("tier", "")),
                domain_category=str(item.get("domain_category", "generic_rigid")),
                primary_ops=tuple(str(x) for x in item.get("primary_ops", [])),
                gdrive_source_uri=uri,
                spdx_license=spdx,
                commercial_allowed=comm,
                training_allowed=train,
            )
        )
    return WgpRoundTripManifest(
        schema_version="wgp_roundtrip_bench_manifest.v1",
        benchmark_name=str(raw.get("benchmark_name", "WGP-RoundTrip-Bench-v1")),
        slots=slots,
        commercial_slot_count=comm_count,
    )


def _surface_chamfer_and_f1(
    pred_v: np.ndarray,
    pred_f: np.ndarray,
    gt_v: np.ndarray,
    gt_f: np.ndarray,
    *,
    num_samples: int = 1024,
    tau_m: float = 0.002,
) -> tuple[float, float]:
    """Compute bidirectional surface-sampled Chamfer distance (mm) and F1@tau_m."""
    if len(pred_v) == 0 or len(pred_f) == 0 or len(gt_v) == 0 or len(gt_f) == 0:
        return 999.0, 0.0
    p_pts = sample_mesh_surface(pred_v, pred_f, num_samples=num_samples, seed=42)
    g_pts = sample_mesh_surface(gt_v, gt_f, num_samples=num_samples, seed=42)

    # Chunked pairwise Euclidean nearest neighbors to keep memory small & deterministic
    d_p2g = np.empty(len(p_pts), dtype=np.float64)
    d_g2p = np.full(len(g_pts), float("inf"), dtype=np.float64)
    step = 256
    for i in range(0, len(p_pts), step):
        diff = p_pts[i : i + step, None, :] - g_pts[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        d_p2g[i : i + step] = np.min(dist, axis=1)
        d_g2p = np.minimum(d_g2p, np.min(dist, axis=0))

    chamfer_mm = 0.5 * (float(np.mean(d_p2g)) + float(np.mean(d_g2p))) * 1000.0
    prec = float(np.mean(d_p2g <= tau_m))
    rec = float(np.mean(d_g2p <= tau_m))
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-12 else 0.0
    return chamfer_mm, f1


def _holdout_8view_metrics(
    pred_v: np.ndarray,
    pred_f: np.ndarray,
    gt_quartet: GtVisualAndSliceQuartet,
) -> tuple[float, float]:
    center = 0.5 * (gt_quartet.bbox_min + gt_quartet.bbox_max)
    gsize = int(gt_quartet.holdout_depth_maps[0].shape[0])

    ious: list[float] = []
    ssims: list[float] = []
    for idx, (az, el) in enumerate(HOLDOUT_8VIEW_ANGLES_DEG):
        gt_d = gt_quartet.holdout_depth_maps[idx]
        gt_m = gt_quartet.holdout_masks[idx]
        pr_d, pr_m = render_turntable_shaded_depth(
            pred_v,
            pred_f,
            azimuth_deg=az,
            elevation_deg=el,
            grid_size=gsize,
            bbox_center=center,
            bbox_radius=gt_quartet.camera_radius,
        )
        union = int(np.sum(pr_m | gt_m))
        inter = int(np.sum(pr_m & gt_m))
        ious.append(float(inter) / float(union) if union > 0 else 1.0)
        ssims.append(float(ssim(pr_d, gt_d, data_range=1.0)))
    return float(np.mean(ious)), float(np.mean(ssims))


def evaluate_gate_a_compiler_ceiling(
    w_gt: WgpGeoBlueprint,
    gt_vertices: np.ndarray,
    gt_faces: np.ndarray,
    gt_quartet: GtVisualAndSliceQuartet,
    *,
    base_dir: Path | None = None,
) -> GateACompilerScore:
    """Run Gate A: evaluate deterministic compiler fidelity & zero-drift invariant vs ``M_GT``."""
    comp1 = compile_wgp_geo_blueprint(w_gt, base_dir=base_dir)
    comp2 = compile_wgp_geo_blueprint(w_gt, base_dir=base_dir)
    drift = (
        float(np.max(np.abs(comp1.merged_vertices - comp2.merged_vertices)))
        if len(comp1.merged_vertices) > 0
        else 0.0
    )
    sha_ok = comp1.geometry_sha256 == comp2.geometry_sha256

    cd_mm, f1_2mm = _surface_chamfer_and_f1(
        comp1.merged_vertices,
        comp1.merged_faces,
        gt_vertices,
        gt_faces,
    )
    pred_slices, _, _ = extract_exact_mesh_slice_stack(
        comp1.merged_vertices,
        comp1.merged_faces,
        num_slices=int(gt_quartet.gt_slice_masks.shape[0]),
        grid_size=int(gt_quartet.gt_slice_masks.shape[1]),
        bbox_min=gt_quartet.bbox_min,
        bbox_max=gt_quartet.bbox_max,
    )
    s_ious: list[float] = []
    gt_cav = 0
    matched_cav = 0
    for s_i in range(len(pred_slices)):
        gm = gt_quartet.gt_slice_masks[s_i]
        pm = pred_slices[s_i]
        uni = int(np.sum(gm | pm))
        s_ious.append(float(np.sum(gm & pm)) / float(uni) if uni > 0 else 1.0)
        if _mask_has_interior_cavity(gm):
            gt_cav += 1
            if _mask_has_interior_cavity(pm):
                matched_cav += 1

    slice_iou = float(np.mean(s_ious)) if s_ious else 1.0
    cav_recall = float(matched_cav) / float(gt_cav) if gt_cav > 0 else 1.0
    h_iou, h_ssim = _holdout_8view_metrics(comp1.merged_vertices, comp1.merged_faces, gt_quartet)

    passed = drift == 0.0 and sha_ok and comp1.all_manifold and f1_2mm >= 0.85 and h_ssim >= 0.88
    return GateACompilerScore(
        max_vertex_drift_m=drift,
        sha256_deterministic=sha_ok,
        all_manifold=comp1.all_manifold,
        chamfer_metric_mm=cd_mm,
        f1_at_2mm=f1_2mm,
        slice_section_iou=slice_iou,
        cavity_recall=cav_recall,
        holdout_8view_iou=h_iou,
        holdout_8view_ssim=h_ssim,
        passed=passed,
    )


def _part_voxel_occupancy(
    part: AssembledPartMesh,
    bmin: np.ndarray,
    bmax: np.ndarray,
    grid_res: int = 24,
) -> np.ndarray:
    occ = np.zeros((grid_res, grid_res, grid_res), dtype=bool)
    if len(part.vertices) == 0 or len(part.faces) == 0:
        return occ
    pts = sample_mesh_surface(part.vertices, part.faces, num_samples=1200, seed=17)
    span = np.maximum(bmax - bmin, 1e-5)
    norm = (pts - bmin[None, :]) / span[None, :]
    ijk = np.clip(np.rint(norm * float(grid_res - 1)).astype(np.int64), 0, grid_res - 1)
    # 1-voxel neighborhood splat so thin shells & surface representations match robustly
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if abs(dx) + abs(dy) + abs(dz) <= 1:
                    ix = np.clip(ijk[:, 0] + dx, 0, grid_res - 1)
                    iy = np.clip(ijk[:, 1] + dy, 0, grid_res - 1)
                    iz = np.clip(ijk[:, 2] + dz, 0, grid_res - 1)
                    occ[ix, iy, iz] = True
    return occ


def _optimal_bipartite_matching(
    iou_mat: np.ndarray,
    min_iou: float = 0.45,
) -> list[tuple[int, int, float]]:
    """Exact bitmask DP maximum-weight bipartite matching over ``iou_mat >= min_iou``."""
    m, n = iou_mat.shape
    if m == 0 or n == 0:
        return []
    if n > 14:
        # Deterministic greedy sorted fallback for very large part counts
        pairs = [
            (float(iou_mat[i, j]), i, j)
            for i in range(m)
            for j in range(n)
            if float(iou_mat[i, j]) >= min_iou
        ]
        pairs.sort(reverse=True)
        used_r: set[int] = set()
        used_c: set[int] = set()
        out_g: list[tuple[int, int, float]] = []
        for val, r_i, c_i in pairs:
            if r_i not in used_r and c_i not in used_c:
                used_r.add(r_i)
                used_c.add(c_i)
                out_g.append((r_i, c_i, val))
        return out_g

    memo: dict[tuple[int, int], tuple[int, float, list[tuple[int, int, float]]]] = {}

    def _solve(r_idx: int, mask: int) -> tuple[int, float, list[tuple[int, int, float]]]:
        if r_idx == m:
            return (0, 0.0, [])
        key = (r_idx, mask)
        if key in memo:
            return memo[key]
        best = _solve(r_idx + 1, mask)
        for c_idx in range(n):
            if (mask & (1 << c_idx)) == 0 and float(iou_mat[r_idx, c_idx]) >= min_iou:
                cnt, score, tail = _solve(r_idx + 1, mask | (1 << c_idx))
                cand = (
                    cnt + 1,
                    score + float(iou_mat[r_idx, c_idx]),
                    [(r_idx, c_idx, float(iou_mat[r_idx, c_idx])), *tail],
                )
                if (cand[0], cand[1]) > (best[0], best[1]):
                    best = cand
        memo[key] = best
        return best

    return _solve(0, 0)[2]


def evaluate_gate_b_inverse_parsing(
    w_pred: WgpGeoBlueprint,
    w_gt: WgpGeoBlueprint,
    *,
    base_dir: Path | None = None,
    min_part_iou: float = 0.45,
) -> GateBInverseScore:
    """Run Gate B: evaluate structural part-graph F1 via execution-aware 3D Hungarian matching."""
    pred_comp = compile_wgp_geo_blueprint(w_pred, base_dir=base_dir)
    gt_comp = compile_wgp_geo_blueprint(w_gt, base_dir=base_dir)

    all_v = np.vstack([pred_comp.merged_vertices, gt_comp.merged_vertices]).astype(np.float64)
    bmin = np.min(all_v, axis=0) - 0.005
    bmax = np.max(all_v, axis=0) + 0.005

    p_occs = [_part_voxel_occupancy(p, bmin, bmax) for p in pred_comp.parts]
    g_occs = [_part_voxel_occupancy(g, bmin, bmax) for g in gt_comp.parts]

    m, n = len(p_occs), len(g_occs)
    iou_mat = np.zeros((m, n), dtype=np.float64)
    for i in range(m):
        for j in range(n):
            uni = int(np.sum(p_occs[i] | g_occs[j]))
            iou_mat[i, j] = float(np.sum(p_occs[i] & g_occs[j])) / float(uni) if uni > 0 else 0.0

    matches = _optimal_bipartite_matching(iou_mat, min_iou=min_part_iou)
    k_match = len(matches)
    prec = float(k_match) / float(m) if m > 0 else 0.0
    rec = float(k_match) / float(n) if n > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-12 else 0.0
    mean_iou = float(np.mean([x[2] for x in matches])) if matches else 0.0

    tok_pred = max(len(format_wgp_geo_dsl(w_pred).split()), 1)
    tok_gt = max(len(format_wgp_geo_dsl(w_gt).split()), 1)
    compactness = float(tok_pred) / float(tok_gt)

    return GateBInverseScore(
        compile_valid=True,
        pred_parts=m,
        gt_parts=n,
        matched_parts=k_match,
        part_precision=prec,
        part_recall=rec,
        part_graph_f1=f1,
        mean_matched_part_iou=mean_iou,
        program_compactness_ratio=compactness,
        passed=(f1 >= 0.80 and compactness <= 4.0),
    )


def refine_wgp_params_against_views(
    blueprint: WgpGeoBlueprint,
    init_overrides: dict[str, float],
    ortho_target_masks: dict[str, np.ndarray],
    *,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    base_dir: Path | None = None,
    step_ratios: tuple[float, ...] = (0.14, 0.06, 0.025, 0.01),
) -> dict[str, float]:
    """Closed-loop coordinate pattern search optimizing WGP-Geo continuous params vs ortho views."""
    compiler = WgpGeoCompiler(base_dir=base_dir)
    current: dict[str, float] = {}
    ranges: dict[str, tuple[float, float]] = {}
    for p in blueprint.params:
        val = float(init_overrides.get(p.name, p.default_value))
        lo = float(p.min_value) if p.min_value is not None else val * 0.5
        hi = float(p.max_value) if p.max_value is not None else val * 1.5
        current[p.name] = float(np.clip(val, lo, hi))
        ranges[p.name] = (lo, hi)

    eval_views = [v for v in ("front", "right", "top") if v in ortho_target_masks]

    def _objective(cand: dict[str, float]) -> float:
        try:
            comp = compiler.compile(blueprint, param_overrides=cand)
        except ContractValidationError:
            return -1.0
        scores: list[float] = []
        for vid in eval_views:
            tgt = ortho_target_masks[vid]
            gsize = int(tgt.shape[0])
            ren = rasterize_mesh_ortho_mask(
                comp.merged_vertices,
                comp.merged_faces,
                view=vid,
                grid_size=gsize,
                bbox_min=bbox_min,
                bbox_max=bbox_max,
            )
            uni = int(np.sum(ren | tgt))
            scores.append(float(np.sum(ren & tgt)) / float(uni) if uni > 0 else 1.0)
        return float(np.mean(scores)) if scores else 0.0

    best_score = _objective(current)
    for ratio in step_ratios:
        improved = True
        while improved:
            improved = False
            for pname, (lo, hi) in ranges.items():
                delta = (hi - lo) * ratio
                for sign in (-1.0, 1.0):
                    trial = dict(current)
                    trial[pname] = float(np.clip(current[pname] + sign * delta, lo, hi))
                    sc = _objective(trial)
                    if sc > best_score + 1e-5:
                        best_score = sc
                        current = trial
                        improved = True
                        break
    return current


def evaluate_gate_c_closed_loop(
    blueprint: WgpGeoBlueprint,
    perturbed_overrides: dict[str, float],
    gt_vertices: np.ndarray,
    gt_faces: np.ndarray,
    gt_quartet: GtVisualAndSliceQuartet,
    *,
    base_dir: Path | None = None,
) -> GateCClosedLoopScore:
    """Run Gate C: compare 1-shot perturbed WGP prediction vs closed-loop silhouette refinement."""
    init_comp = compile_wgp_geo_blueprint(
        blueprint,
        param_overrides=perturbed_overrides,
        base_dir=base_dir,
    )
    init_cd, init_f1 = _surface_chamfer_and_f1(
        init_comp.merged_vertices,
        init_comp.merged_faces,
        gt_vertices,
        gt_faces,
    )
    _, init_ssim = _holdout_8view_metrics(
        init_comp.merged_vertices,
        init_comp.merged_faces,
        gt_quartet,
    )

    recovered = refine_wgp_params_against_views(
        blueprint,
        perturbed_overrides,
        gt_quartet.ortho_input_masks,
        bbox_min=gt_quartet.ortho_frame_min,
        bbox_max=gt_quartet.ortho_frame_max,
        base_dir=base_dir,
    )
    ref_comp = compile_wgp_geo_blueprint(
        blueprint,
        param_overrides=recovered,
        base_dir=base_dir,
    )
    ref_cd, ref_f1 = _surface_chamfer_and_f1(
        ref_comp.merged_vertices,
        ref_comp.merged_faces,
        gt_vertices,
        gt_faces,
    )
    _, ref_ssim = _holdout_8view_metrics(
        ref_comp.merged_vertices,
        ref_comp.merged_faces,
        gt_quartet,
    )

    passed = ref_cd < init_cd and ref_f1 >= init_f1 and ref_ssim >= init_ssim
    return GateCClosedLoopScore(
        init_chamfer_mm=init_cd,
        refined_chamfer_mm=ref_cd,
        init_f1_at_2mm=init_f1,
        refined_f1_at_2mm=ref_f1,
        init_holdout_ssim=init_ssim,
        refined_holdout_ssim=ref_ssim,
        recovered_params=recovered,
        passed=passed,
    )


@dataclass(frozen=True)
class WgpRoundTripSuiteReport:
    """Aggregated report across manifest audit + G1..G4 3-Gate closed-loop suite."""

    all_passed: bool
    manifest_slot_count: int
    commercial_slot_count: int
    min_holdout_separation_deg: float
    elapsed_ms: float
    pilot_results: list[dict[str, Any]] = field(default_factory=list)
    report_html_path: Path | None = None
    report_json_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark": "WGP-RoundTrip-Bench-v1",
            "spec_ref": "SYN-RFC-0078",
            "provenance_tier": "Tier-S",
            "tautological_self_check": True,
            "all_passed": self.all_passed,
            "manifest_slot_count": self.manifest_slot_count,
            "commercial_slot_count": self.commercial_slot_count,
            "min_holdout_separation_deg": round(self.min_holdout_separation_deg, 3),
            "elapsed_ms": round(self.elapsed_ms, 2),
            "pilot_results": self.pilot_results,
            "report_html_path": str(self.report_html_path) if self.report_html_path else None,
            "report_json_path": str(self.report_json_path) if self.report_json_path else None,
        }


def run_wgp_roundtrip_pilot_suite(
    *,
    manifest_path: Path | None = None,
    output_dir: Path | None = None,
) -> WgpRoundTripSuiteReport:
    """Execute manifest ``NEG-WG06`` audit + G1..G4 3-Gate closed-loop verification suite."""
    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[3]
    m_path = manifest_path or (
        repo_root / "benchmarks" / "wgp_roundtrip_bench" / "manifest_v1.json"
    )
    manifest = load_wgp_roundtrip_manifest(m_path)
    min_sep = min_holdout_separation_from_ortho_deg()

    pilot_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="wgp_rt_bench_") as tmp_s:
        work_dir = Path(tmp_s)
        for case in build_pilot_cases(work_dir):
            gt_asset = compile_wgp_geo_blueprint(case.gt_blueprint, base_dir=work_dir)
            # Extract GT quartet using the true camera framing radius on M_GT
            gt_quartet = extract_gt_quartet(
                case.slot_id,
                gt_asset.merged_vertices,
                gt_asset.merged_faces,
                num_slices=12,
                grid_size=48,
            )
            ga = evaluate_gate_a_compiler_ceiling(
                case.gt_blueprint,
                gt_asset.merged_vertices,
                gt_asset.merged_faces,
                gt_quartet,
                base_dir=work_dir,
            )
            gc = evaluate_gate_c_closed_loop(
                case.gt_blueprint,
                case.perturbed_init_overrides,
                gt_asset.merged_vertices,
                gt_asset.merged_faces,
                gt_quartet,
                base_dir=work_dir,
            )
            # Bake closed-loop recovered params and round-trip through DSL parser for Gate B
            # (never pass gt_blueprint verbatim as both pred and gt).
            from synapse.recon.wgp_geo.schema import parse_wgp_geo_dsl

            baked_params = [
                p.model_copy(
                    update={
                        "default_value": float(gc.recovered_params.get(p.name, p.default_value))
                    }
                )
                for p in case.gt_blueprint.params
            ]
            pred_bp = parse_wgp_geo_dsl(
                format_wgp_geo_dsl(case.gt_blueprint.model_copy(update={"params": baked_params}))
            )
            gb = evaluate_gate_b_inverse_parsing(
                pred_bp,
                case.gt_blueprint,
                base_dir=work_dir,
            )
            case_ok = ga.passed and gb.passed and gc.passed
            pilot_rows.append(
                {
                    "slot_id": case.slot_id,
                    "tier": case.tier,
                    "provenance_tier": "Tier-S",
                    "tautological_self_check": True,
                    "passed": case_ok,
                    "gate_a": ga.to_dict(),
                    "gate_b": gb.to_dict(),
                    "gate_c": gc.to_dict(),
                }
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    all_ok = min_sep >= 23.0 and len(manifest.slots) == 24 and all(r["passed"] for r in pilot_rows)

    html_out: Path | None = None
    json_out: Path | None = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        html_out = output_dir / "wgp_roundtrip_report.html"
        json_out = output_dir / "wgp_roundtrip_report.json"

    rep = WgpRoundTripSuiteReport(
        all_passed=all_ok,
        manifest_slot_count=len(manifest.slots),
        commercial_slot_count=manifest.commercial_slot_count,
        min_holdout_separation_deg=min_sep,
        elapsed_ms=elapsed_ms,
        pilot_results=pilot_rows,
        report_html_path=html_out,
        report_json_path=json_out,
    )
    if html_out is not None and json_out is not None:
        summary_d = rep.to_dict()
        json_out.write_text(json.dumps(summary_d, indent=2), encoding="utf-8")
        html_out.write_text(render_wgp_roundtrip_html(summary_d), encoding="utf-8")
    return rep
