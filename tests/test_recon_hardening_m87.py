"""Regression tests for PLAN-M87 ReconBench-v1.2 scoring, alignment, preflight & SSOT hardening."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from synapse.bench.recon_bench import AssetEvalOutcome, ReconBenchScorecard
from synapse.bench.recon_report import render_recon_bench_html
from synapse.bench.recon_runner import run_recon_preflight_smoke
from synapse.bench.whitebox_rig import generate_recon_bench_procedural_mesh
from synapse.inspect.mesh_align_3d import align_mesh_to_gt
from synapse.metrics.recon_fidelity import (
    ReconFidelityReport,
    compute_recon_pillar_scores,
    evaluate_recon_fidelity,
)
from synapse.recon.bench_adapters import RECON_ADAPTER_REGISTRY


def _make_pedestal_helmet_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Asymmetric vertical pedestal + sphere helmet mesh prone to 180-deg flip under one-way ICP."""
    # Wide flat square base at y in [-0.5, -0.35], narrow stalk, offset visor bulb at y in [0.1, 0.5]
    v_base, f_base = generate_recon_bench_procedural_mesh("chamfer_cube", metric_height_m=0.35)
    v_base = v_base.copy()
    v_base[:, 0] *= 1.3
    v_base[:, 2] *= 1.3
    v_base[:, 1] = v_base[:, 1] * 0.45 - 0.45

    v_top, f_top = generate_recon_bench_procedural_mesh("chamfer_cube", metric_height_m=0.45)
    v_top = v_top.copy()
    v_top[:, 1] += 0.25
    v_top[:, 2] += 0.08  # front visor asymmetry

    verts = np.vstack([v_base, v_top]).astype(np.float32)
    faces = np.vstack([f_base, f_top + len(v_base)]).astype(np.int32)
    return verts, faces


def test_p0_non_humanoid_metric_scale_lottery_eliminated() -> None:
    """R01-style regression: near-perfect geometry with 0.50 scale diff MUST beat 10mm geometry."""
    rep_good_geom = ReconFidelityReport(
        sim3_chamfer_mm=0.5,
        accuracy_p2s_mm=0.5,
        completeness_p2s_mm=0.5,
        hd95_bbox_pct=0.5,
        f_score_1pct=0.99,
        normal_consistency_cos=0.995,
        volumetric_iou_3d=0.98,
        metric_scale_abs_err=0.50,  # [-1, 1] generator box
        is_manifold=1.0,
        is_watertight=1.0,
        surface_roughness_var=0.001,
        glb_export_contract_pass=1.0,
    )
    rep_worse_geom = ReconFidelityReport(
        sim3_chamfer_mm=10.0,
        accuracy_p2s_mm=10.0,
        completeness_p2s_mm=10.0,
        hd95_bbox_pct=4.5,
        f_score_1pct=0.72,
        normal_consistency_cos=0.95,
        volumetric_iou_3d=0.84,
        metric_scale_abs_err=0.04,  # [-0.5, 0.5] generator box
        is_manifold=1.0,
        is_watertight=1.0,
        surface_roughness_var=0.012,
        glb_export_contract_pass=1.0,
    )

    p_good, c_good, _ = compute_recon_pillar_scores(rep_good_geom, evaluate_metric_scale=False)
    p_bad, c_bad, _ = compute_recon_pillar_scores(rep_worse_geom, evaluate_metric_scale=False)

    assert p_good["Anatomy & Detail"] is None
    assert p_bad["Anatomy & Detail"] is None
    assert c_good > c_bad + 8.0

    # Calibrated metric models (evaluate_metric_scale=True) still score metric scale explicitly
    p_cal, _, _ = compute_recon_pillar_scores(rep_good_geom, evaluate_metric_scale=True)
    assert p_cal["Anatomy & Detail"] is not None


def test_p0_pillar5_no_free_100_inflation_and_real_contract_check() -> None:
    """Without JEV/ACMR, Pillar 5 is None (no free 100 pts) unless export contract fails (-> 0.0)."""
    rep_no_jev = ReconFidelityReport(
        sim3_chamfer_mm=15.0,
        is_manifold=1.0,
        is_watertight=1.0,
        glb_export_contract_pass=1.0,
    )
    pillars, _, ok = compute_recon_pillar_scores(rep_no_jev)
    assert ok is True
    assert pillars["Visual-JEV & Readiness"] is None

    # Broken zero-volume / degenerate mesh must fail real export contract
    flat_v = np.zeros((4, 3), dtype=np.float32)
    flat_f = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]], dtype=np.int32)
    rep_broken = evaluate_recon_fidelity(flat_v, flat_f)
    assert rep_broken.glb_export_contract_pass == 0.0
    assert rep_broken.pillar_scores["Visual-JEV & Readiness"] == 0.0
    assert rep_broken.tier0_topology_passed is False


def test_p1_symmetric_alignment_resists_180deg_pedestal_flip() -> None:
    """Symmetric bidirectional ICP + scale guard recovers exact pose from 180-deg + 45-deg yaw."""
    gt_v, gt_f = _make_pedestal_helmet_mesh()
    # Rotate by 180 deg around X (upside-down) + 45 deg around Y + 2.2x arbitrary scale + shift
    ang = np.deg2rad(45.0)
    r_y = np.array(
        [[np.cos(ang), 0.0, np.sin(ang)], [0.0, 1.0, 0.0], [-np.sin(ang), 0.0, np.cos(ang)]]
    )
    r_x = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    pred_v = (2.2 * (gt_v @ (r_y @ r_x).T) + np.array([0.5, -0.3, 0.2])).astype(np.float32)

    aln = align_mesh_to_gt(
        pred_v, gt_f, gt_v, gt_f, n_samples=1024, top_k_starts=8, max_icp_iters=30
    )
    assert aln.sim3_chamfer_m * 1000.0 < 3.0
    assert aln.alignment_warning is None


def test_p1_preflight_smoke_catches_winding_tears_and_flat_card_collapse() -> None:
    """3-asset preflight smoke catches mixed-winding roughness (TRELLIS.2) and flat-card collapse."""
    v_ok, f_ok = generate_recon_bench_procedural_mesh("chamfer_cube", metric_height_m=1.0)
    res_ok = run_recon_preflight_smoke("hi3dgen", {"R01": (v_ok, f_ok)})
    assert res_ok.passed is True

    # Simulate O-Voxel mixed winding (flip 1/3 of triangles on smooth bust) -> high roughness_var
    v_bust, f_bust = generate_recon_bench_procedural_mesh("parity_hero_bust", metric_height_m=1.0)
    f_mixed = f_bust.copy()
    f_mixed[::3] = f_mixed[::3, ::-1]
    res_wind = run_recon_preflight_smoke("trellis2", {"R15": (v_bust, f_mixed)})
    assert res_wind.passed is False
    assert any("surface_roughness_var" in msg for msg in res_wind.failures)

    # Simulate flat-card 2D plane hallucination (R08 / R13)
    v_flat = v_ok.copy()
    v_flat[:, 2] *= 0.005
    res_flat = run_recon_preflight_smoke("trellis2", {"R13": (v_flat, f_ok)})
    assert res_flat.passed is False
    assert any("bbox_flatness" in msg for msg in res_flat.failures)


def test_p1_sota_models_registered_and_medians_rendered_in_html(tmp_path: Path) -> None:
    """Next-Gen SOTA adapters registered + scorecard emits Median/P90 + upgraded HTML renders."""
    for mid in ("hunyuan3d_2mv", "hi3dgen", "vggt_1b", "trellis2"):
        assert mid in RECON_ADAPTER_REGISTRY
    assert RECON_ADAPTER_REGISTRY["hi3dgen"].commercial_allowed is True
    assert RECON_ADAPTER_REGISTRY["hunyuan3d_2mv"].commercial_allowed is False
    assert RECON_ADAPTER_REGISTRY["visual_hull_sdf"].metric_scale_calibrated is True
    assert RECON_ADAPTER_REGISTRY["hi3dgen"].metric_scale_calibrated is False

    sc1 = ReconBenchScorecard(
        manifest_version="1.1.0",
        suite_mode="fast",
        model_id="hunyuan3d_2mv",
        recipe_id="post_meshopt_game",
        renderer="fulgur",
        shading_mode="clay_matte",
        git_sha="test123",
        timestamp_utc="2026-12-07T00:00:00Z",
    )
    for aid, cd in (("R01", 2.0), ("R02", 4.0), ("R03", 120.0)):
        rep = ReconFidelityReport(
            sim3_chamfer_mm=cd,
            f_score_1pct=0.80,
            volumetric_iou_3d=0.75,
            novel_silhouette_iou=0.88,
            is_manifold=1.0,
            composite_score=80.0 if cd < 10 else 40.0,
            pillar_scores={"3D Geometry": 80.0, "Topology & Mesh Health": 95.0},
        )
        sc1.outcomes.append(
            AssetEvalOutcome(
                asset_id=aid,
                asset_name=f"asset_{aid}",
                tier="tier_a_primitives",
                report=rep,
                failure_category="geometric_collapse" if cd > 25 else None,
            )
        )
    sc1.recompute_aggregates()
    assert sc1.aggregate_metrics["sim3_chamfer_median_mm"] == 4.0
    assert sc1.aggregate_metrics["sim3_chamfer_p90_mm"] > 50.0
    assert sc1.aggregate_metrics["composite_score_median"] == 80.0

    html_out = render_recon_bench_html([sc1], output_path=tmp_path / "dash.html")
    assert "Chamfer Mean / Med / P90 (mm)" in html_out
    assert "3D Vol IoU" in html_out
    assert "Novel 2D IoU" in html_out
    assert "Per-Tier Comparison" in html_out
