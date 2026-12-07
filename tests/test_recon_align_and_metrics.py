"""Unit tests for 3D canonical Sim(3)/SE(3) alignment and Axis-1 GT comparison metrics (PR-RB02)."""

from __future__ import annotations

import math

import numpy as np
from synapse.bench.whitebox_rig import generate_recon_bench_procedural_mesh
from synapse.inspect.mesh_align_3d import align_mesh_to_gt
from synapse.metrics.recon_fidelity import (
    compute_geometry_simhash64,
    compute_humanoid_anatomy_metrics,
    compute_novel_view_visual_metrics,
    compute_surface_comparison_metrics,
)
from synapse.render_core.procedural import (
    ProceduralMeshType,
    generate_humanoid_proxy,
    generate_procedural_mesh,
)


def _axis_angle_rotation(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    th = math.radians(angle_deg)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], dtype=np.float64)
    return np.eye(3) + math.sin(th) * k + (1.0 - math.cos(th)) * (k @ k)


def _asymmetric_l_block() -> tuple[np.ndarray, np.ndarray]:
    """Build a closed asymmetric L-shaped polyhedron (combining two boxes) for unambiguous SO(3) alignment."""
    box1 = generate_procedural_mesh(ProceduralMeshType.CUBE)
    v1 = box1.vertices.astype(np.float64) * np.array([1.0, 2.0, 0.6])
    f1 = box1.faces.astype(np.int64)

    box2 = generate_procedural_mesh(ProceduralMeshType.CUBE)
    v2 = box2.vertices.astype(np.float64) * np.array([1.4, 0.5, 0.6]) + np.array([0.8, -0.75, 0.25])
    f2 = box2.faces.astype(np.int64) + len(v1)
    return np.vstack([v1, v2]), np.vstack([f1, f2])


def test_g_rb03_sim3_alignment_recovers_random_rotation_scale_and_translation() -> None:
    gt_v, gt_f = _asymmetric_l_block()
    rot_true = _axis_angle_rotation(np.array([0.3, 1.0, -0.4]), 127.0)
    scale_true = 0.42
    trans_true = np.array([1.7, -0.9, 2.3], dtype=np.float64)
    pred_v = scale_true * (gt_v @ rot_true.T) + trans_true

    aln = align_mesh_to_gt(pred_v, gt_f, gt_v, gt_f, n_samples=1500, coarse_samples=400, seed=7)
    # Estimated scale should invert scale_true (~1 / 0.42)
    expected_inv_scale = 1.0 / scale_true
    assert abs(aln.estimated_scale - expected_inv_scale) / expected_inv_scale < 0.02

    surf = compute_surface_comparison_metrics(
        aln.aligned_verts_sim3, gt_f, gt_v, gt_f, n_samples=2048, seed=11
    )
    assert surf["sim3_chamfer_mm"] <= 0.5
    direct_err_mm = float(np.mean(np.linalg.norm(aln.aligned_verts_sim3 - gt_v, axis=1))) * 1000.0
    assert direct_err_mm <= 0.5
    assert surf["normal_consistency_cos"] >= 0.995
    assert surf["f_score_1pct"] >= 0.90


def test_simhash64_is_pose_and_scale_invariant() -> None:
    gt_v, gt_f = _asymmetric_l_block()
    h0 = compute_geometry_simhash64(gt_v, gt_f)
    rot = _axis_angle_rotation(np.array([1.0, 2.0, 3.0]), 73.0)
    transformed = 2.75 * (gt_v @ rot.T) + np.array([-4.0, 1.2, 0.8])
    h1 = compute_geometry_simhash64(transformed, gt_f)
    hamming = (h0 ^ h1).bit_count()
    assert hamming <= 2


def test_humanoid_roi_chamfer_detects_missing_hand_more_strongly_than_global() -> None:
    hv, hf, _ = generate_humanoid_proxy()
    gt_v = hv.astype(np.float64)
    gt_f = hf.astype(np.int64)

    # Corrupt right-hand region (lowest X vertices in upper-mid Y band) by removing faces
    xc = float(np.mean(gt_v[:, 0]))
    ymin, ymax = float(np.min(gt_v[:, 1])), float(np.max(gt_v[:, 1]))
    h = ymax - ymin
    face_centers = np.mean(gt_v[gt_f], axis=1)
    keep = ~(
        (face_centers[:, 0] < xc - 0.22 * (float(np.max(gt_v[:, 0])) - float(np.min(gt_v[:, 0]))))
        & (face_centers[:, 1] > ymin + 0.35 * h)
        & (face_centers[:, 1] < ymin + 0.85 * h)
    )
    corrupted_f = gt_f[keep]

    global_m = compute_surface_comparison_metrics(gt_v, corrupted_f, gt_v, gt_f, n_samples=2048)
    anat_m = compute_humanoid_anatomy_metrics(gt_v, corrupted_f, gt_v, gt_f, n_samples=2048)
    assert "roi_head_hand_foot_chamfer_mm" in anat_m
    assert anat_m["roi_head_hand_foot_chamfer_mm"] > global_m["sim3_chamfer_mm"]
    assert anat_m["bilateral_symmetry_err_mm"] > 5.0


def test_novel_view_visual_metrics_exact_and_perturbed() -> None:
    rng = np.random.default_rng(0)
    img = (rng.random((64, 64, 3)) * 200 + 20).astype(np.uint8)
    mask = np.zeros((64, 64), dtype=bool)
    mask[16:48, 16:48] = True
    depth = np.where(mask, 2.0, 0.0).astype(np.float32)
    normal = np.zeros((64, 64, 3), dtype=np.float32)
    normal[mask] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    perfect = compute_novel_view_visual_metrics(
        [img],
        [img],
        [mask],
        [mask],
        pred_depths=[depth],
        gt_depths=[depth],
        pred_normals=[normal],
        gt_normals=[normal],
    )
    assert perfect["novel_silhouette_iou"] == 1.0
    assert perfect["novel_ssim"] >= 0.999
    assert perfect["novel_depth_l1_norm"] == 0.0
    assert perfect["novel_normal_err_deg"] <= 0.01

    shifted_mask = np.roll(mask, 6, axis=1)
    noisy_img = np.clip(img.astype(np.int32) + 30, 0, 255).astype(np.uint8)
    degraded = compute_novel_view_visual_metrics([noisy_img], [img], [shifted_mask], [mask])
    assert degraded["novel_silhouette_iou"] < 0.80
    assert degraded["novel_ssim"] < perfect["novel_ssim"]


def test_sim3_bidirectional_selection_prevents_upside_down_flip() -> None:
    """Asymmetric top-heavy bust (dome + base) must align upright instead of flipping 180 deg."""
    gt_v, gt_f = generate_recon_bench_procedural_mesh("parity_hero_bust", metric_height_m=0.5)
    # Apply an arbitrary 180-deg flip + scale + translation, plus slight geometric noise
    rot_180 = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    rng = np.random.default_rng(7)
    pred_v = (
        1.35 * (gt_v.astype(np.float64) @ rot_180.T)
        + np.array([0.2, -0.3, 0.15])
        + rng.normal(0.0, 0.002, size=gt_v.shape)
    ).astype(np.float32)

    aln = align_mesh_to_gt(pred_v, gt_f, gt_v, gt_f, n_samples=1024, max_icp_iters=25)
    surf = compute_surface_comparison_metrics(
        aln.aligned_verts_sim3, gt_f, gt_v, gt_f, n_samples=2048
    )
    # Verify the 180-deg inverted input is restored upright (+Y matches +Y)
    recovered_up = (aln.sim3_matrix[:3, :3] @ np.array([0.0, -1.0, 0.0])) / max(
        aln.estimated_scale, 1e-8
    )
    assert float(recovered_up[1]) > 0.98
    assert surf["sim3_chamfer_mm"] < 5.0
    assert surf["volumetric_iou_3d"] > 0.70
