# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Phase E2 tests: R0..R5 2D ablation matrix, Track A 20 + Track B 8 manifest, Holdout-CV & NEG-FT09."""

from __future__ import annotations

from pathlib import Path

import pytest
from synapse.bench.face_tex_ablation import (
    ALL_STAGE_RECIPES,
    DEFAULT_STAGE_RECIPES,
    FaceTexBenchManifestV2,
    compute_ablation_delta_matrix,
    evaluate_fitzpatrick_fairness_gate,
    evaluate_track_b_real_capture,
    load_stage_recipes_yaml,
    run_stage_recipe_on_bundle,
    split_track_b_holdout_views,
)
from synapse.bench.face_tex_rig import (
    build_face_camera_rig,
    build_gt_facial_head,
    render_face_benchmark_bundle,
)
from synapse.errors import ContractValidationError

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_manifest_v2_and_recipes_v2_yaml_contracts() -> None:
    """Verify manifest_v2.json (20 Track A + 8 Track B) and recipes_v2.yaml (R0..R5)."""
    manifest = FaceTexBenchManifestV2.load(
        _REPO_ROOT / "benchmarks/face_tex_bench/manifest_v2.json"
    )
    track_a = [a for a in manifest.assets if a.track == "track_a_3d_gt"]
    track_b = [a for a in manifest.assets if a.track == "track_b_real_capture"]
    assert len(track_a) == 20
    assert len(track_b) == 8
    assert len(manifest.select_assets("fast")) == 4

    specs = load_stage_recipes_yaml(_REPO_ROOT / "benchmarks/face_tex_bench/recipes_v2.yaml")
    assert tuple(specs.keys()) == ALL_STAGE_RECIPES
    assert specs["R0_raw_uv_bake"].enable_delight is False
    assert specs["R1_laplacian_delight"].enable_delight is True
    assert specs["R3_full_pbr_2k"].enable_full_pbr is True
    assert specs["R5_cross_topo_glb"].enable_cross_topo_glb is True


def test_causal_ablation_r1_delight_and_r3_sss_beat_r0_raw_bake() -> None:
    """Prove R1 delighting slashes light-flip ΔE00 vs R0, and R3 PBR improves SSS backlight."""
    manifest = FaceTexBenchManifestV2.load(
        _REPO_ROOT / "benchmarks/face_tex_bench/manifest_v2.json"
    )
    asset = manifest.select_assets("fast")[0]  # FT01 multi_view
    gt = build_gt_facial_head(asset.asset_id, skin_profile=asset.skin_profile, resolution=64)
    bundle = render_face_benchmark_bundle(gt, input_rig=asset.input_rig, render_size=96)

    cache: dict[tuple[object, ...], tuple[object, object, object]] = {}
    c_r0 = run_stage_recipe_on_bundle(
        asset,
        bundle,
        stage_spec=DEFAULT_STAGE_RECIPES["R0_raw_uv_bake"],
        uv_resolution=64,
        eval_view_indices=(1,),
        stage123_cache=cache,
    )
    c_r1 = run_stage_recipe_on_bundle(
        asset,
        bundle,
        stage_spec=DEFAULT_STAGE_RECIPES["R1_laplacian_delight"],
        uv_resolution=64,
        eval_view_indices=(1,),
        stage123_cache=cache,
    )
    c_r2 = run_stage_recipe_on_bundle(
        asset,
        bundle,
        stage_spec=DEFAULT_STAGE_RECIPES["R2_masked_complete"],
        uv_resolution=64,
        eval_view_indices=(1,),
        stage123_cache=cache,
    )
    c_r3 = run_stage_recipe_on_bundle(
        asset,
        bundle,
        stage_spec=DEFAULT_STAGE_RECIPES["R3_full_pbr_2k"],
        uv_resolution=64,
        eval_view_indices=(1,),
        stage123_cache=cache,
    )

    # R1 must slash light-flip ΔE00 substantially relative to raw baked R0
    assert c_r1.report.light_flip_albedo_delta_e00 < c_r0.report.light_flip_albedo_delta_e00 * 0.6
    # R2 must obey NEG-FT03 strict visible-skin protection
    assert c_r2.report.visible_protect_delta_e00 <= 1.5
    # R3 enables thickness_map SSS + micro-normals -> beats flat R0 on rim-backlight SSS
    assert c_r3.report.sss_rim_backlight_ssim > c_r0.report.sss_rim_backlight_ssim

    delta_matrix = compute_ablation_delta_matrix([c_r0, c_r1, c_r2, c_r3])
    lane_tbl = delta_matrix["lanes"]["cpu_classical"]
    assert lane_tbl["R1_laplacian_delight"]["delta_vs_anchor"]["light_flip_albedo_delta_e00"] < -2.0
    assert lane_tbl["R3_full_pbr_2k"]["delta_vs_anchor"]["sss_rim_backlight_ssim"] > 0.0


def test_track_b_holdout_cv_and_cross_lighting_evaluation() -> None:
    """Track B B1 cross-lighting & B2 Holdout-CV enforce >= 15 deg split and return real metrics."""
    views = build_face_camera_rig("rig_orbit_60f_expr", width=96, height=96, orbit_frames=10)
    train_idx, holdout_idx, min_sep = split_track_b_holdout_views(views, min_angle_deg=15.0)
    assert len(train_idx) >= 4
    assert len(holdout_idx) >= 1
    assert min_sep >= 15.0

    # Too few views must fail explicitly
    with pytest.raises(ContractValidationError):
        split_track_b_holdout_views(views[:2], min_angle_deg=15.0)

    manifest = FaceTexBenchManifestV2.load(
        _REPO_ROOT / "benchmarks/face_tex_bench/manifest_v2.json"
    )
    rb01 = next(a for a in manifest.assets if a.asset_id == "RB01")
    rb05 = next(a for a in manifest.assets if a.asset_id == "RB05")

    out_b1 = evaluate_track_b_real_capture(
        rb01, uv_resolution=64, render_size=96, allow_synthetic_fallback=True
    )
    assert out_b1.report.light_flip_albedo_delta_e00 < 5.0
    assert out_b1.report.holdout_cv_ssim is not None and out_b1.report.holdout_cv_ssim > 0.65

    out_b2 = evaluate_track_b_real_capture(
        rb05, uv_resolution=64, render_size=96, allow_synthetic_fallback=True
    )
    assert out_b2.report.holdout_cv_ssim is not None and out_b2.report.holdout_cv_ssim > 0.65
    assert out_b2.report.holdout_cv_id_cos is not None and out_b2.report.holdout_cv_id_cos > 0.60
    assert out_b2.report.light_flip_albedo_delta_e00 != 1.5


def test_neg_ft09_fitzpatrick_fairness_across_fast_suite() -> None:
    """NEG-FT09: Fitzpatrick I/III/IV/VI light-flip ΔE00 spread must remain <= 2.5."""
    manifest = FaceTexBenchManifestV2.load(
        _REPO_ROOT / "benchmarks/face_tex_bench/manifest_v2.json"
    )
    cells = []
    for a in manifest.select_assets("fast"):
        gt = build_gt_facial_head(a.asset_id, skin_profile=a.skin_profile, resolution=64)
        bundle = render_face_benchmark_bundle(
            gt, input_rig=a.input_rig, render_size=96, orbit_frames=6
        )
        cells.append(
            run_stage_recipe_on_bundle(
                a,
                bundle,
                stage_spec=DEFAULT_STAGE_RECIPES["R5_cross_topo_glb"],
                uv_resolution=64,
                eval_view_indices=(1,),
            )
        )
    fairness = evaluate_fitzpatrick_fairness_gate(cells, stage_recipe="R5_cross_topo_glb")
    assert len(fairness["group_means"]) == 4
    assert fairness["fairness_passed"] is True, f"Fairness spread exceeded: {fairness}"
