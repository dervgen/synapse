# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Phase E1 tests: 3D->2D->Pipeline->3D roundtrip factory, SSS backlight, and NEG-FT08 isolation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from synapse.bench.face_tex_rig import (
    EVAL_LIGHT_SUITES,
    INPUT_LIGHT_SUITES,
    assert_face_eval_isolated,
    build_face_camera_rig,
    build_gt_facial_head,
    compute_min_view_separation_deg,
    evaluate_3d_roundtrip_face_asset,
    render_face_benchmark_bundle,
    render_textured_head_view,
)
from synapse.errors import ContractValidationError
from synapse.metrics.face_texture import (
    compute_fitzpatrick_fairness_spread,
    compute_sss_backlight_consistency,
    compute_uv_channel_gt_metrics,
)


def test_neg_ft08_all_input_rigs_isolated_from_eval_rig() -> None:
    """NEG-FT08: every canonical input rig must stay >= 15 deg separated from rig_eval_novel_8v."""
    eval_views = build_face_camera_rig("rig_eval_novel_8v", width=64, height=64)
    for preset in ("rig_1v_front", "rig_5v_arc", "rig_orbit_60f_expr"):
        in_views = build_face_camera_rig(preset, width=64, height=64, orbit_frames=12)
        min_sep = assert_face_eval_isolated(
            in_views,
            eval_views,
            input_light_names=tuple(INPUT_LIGHT_SUITES.keys()),
            eval_light_names=tuple(EVAL_LIGHT_SUITES.keys()),
        )
        assert min_sep >= 15.0, f"{preset} too close to eval views: {min_sep:.2f} deg"


def test_neg_ft08_rejects_leaked_camera_light_or_directory(tmp_path: Path) -> None:
    """NEG-FT08 must raise ContractValidationError on angle, light, or directory overlap."""
    in_views = build_face_camera_rig("rig_1v_front", width=64, height=64)
    ev_views = build_face_camera_rig("rig_eval_novel_8v", width=64, height=64)

    # 1. Angle overlap (leaking front view into eval views)
    with pytest.raises(ContractValidationError, match="NEG-FT08"):
        assert_face_eval_isolated(in_views, [in_views[0], *ev_views])

    # 2. Light suite overlap
    with pytest.raises(ContractValidationError, match="NEG-FT08"):
        assert_face_eval_isolated(
            in_views,
            ev_views,
            input_light_names=("Light-LeftKey",),
            eval_light_names=("Light-LeftKey", "Eval-Studio-3Point"),
        )

    # 3. Directory overlap (eval nested inside input)
    with pytest.raises(ContractValidationError, match="NEG-FT08"):
        assert_face_eval_isolated(
            in_views,
            ev_views,
            input_dir=tmp_path / "views",
            eval_dir=tmp_path / "views" / "eval",
        )


def test_sss_rim_backlight_sensitive_to_thickness_map() -> None:
    """Eval-Rim-Backlight-SSS must visibly distinguish real SSS thickness from zero thickness."""
    gt = build_gt_facial_head("FT01", skin_profile="fitz_ii", resolution=128)
    cam = build_face_camera_rig("rig_1v_front", width=96, height=96)[0]
    suite = EVAL_LIGHT_SUITES["Eval-Rim-Backlight-SSS"]

    rgb_sss, fg_sss, meta = render_textured_head_view(
        gt.template, gt.gt_pack, cam, suite, id_coeffs=gt.id_coeffs
    )
    assert meta["fg_pixel_ratio"] > 0.15
    assert np.all(np.isfinite(rgb_sss))

    # Zero out thickness map and confirm backlight render drops in warm SSS radiance
    no_sss_pack = gt.gt_pack
    zero_thick = np.zeros_like(no_sss_pack.thickness)
    orig_thick = no_sss_pack.thickness
    try:
        no_sss_pack.thickness = zero_thick
        rgb_no_sss, _, _ = render_textured_head_view(
            gt.template, no_sss_pack, cam, suite, id_coeffs=gt.id_coeffs
        )
    finally:
        no_sss_pack.thickness = orig_thick

    mean_red_diff = float(np.mean(rgb_sss[fg_sss, 0] - rgb_no_sss[fg_sss, 0]))
    assert mean_red_diff > 0.02, (
        f"Expected noticeable warm SSS red transmission, got {mean_red_diff}"
    )
    self_score = compute_sss_backlight_consistency(rgb_sss, rgb_sss, rim_mask=fg_sss)
    degraded_score = compute_sss_backlight_consistency(rgb_no_sss, rgb_sss, rim_mask=fg_sss)
    assert self_score > degraded_score


def test_3d_to_2d_to_pipeline_to_3d_roundtrip_end_to_end(tmp_path: Path) -> None:
    """Full Track A 3D GT -> 2D renders -> FaceTexturePipeline Stage 1..5 -> 3D novel relight."""
    gt = build_gt_facial_head("FT02", skin_profile="fitz_iii", resolution=128, seed=7)
    bundle = render_face_benchmark_bundle(
        gt,
        input_rig="rig_5v_arc",
        render_size=96,
        output_root=tmp_path,
    )
    assert bundle.min_view_separation_deg >= 15.0
    assert bundle.input_dir is not None and (bundle.input_dir / "Light-LeftKey").is_dir()
    assert bundle.eval_dir is not None and (bundle.eval_dir / "Eval-Rim-Backlight-SSS").is_dir()
    assert compute_min_view_separation_deg(bundle.input_views, bundle.eval_views) >= 15.0

    result = evaluate_3d_roundtrip_face_asset(
        bundle,
        recipe="cpu_classical",
        uv_resolution=128,
        test_cross_topology=True,
        eval_view_indices=(1, 4),
    )
    r = result.report
    assert result.albedo_delta_e00_map.shape == (128, 128)
    assert result.normal_angle_err_deg_map.shape == (128, 128)
    assert r.relight_ssim > 0.70
    assert r.light_flip_albedo_delta_e00 < 5.0
    assert r.sss_rim_backlight_ssim > 0.70
    assert r.transfer_normal_err_deg <= 1.5
    assert r.material_ir_v2_contract_pass == 1.0
    assert r.composite_score > 65.0
    assert "Eval-Studio-3Point" in result.pred_eval_renders
    assert "Eval-Rim-Backlight-SSS" in result.gt_eval_renders


def test_uv_channel_gt_metrics_and_fitzpatrick_fairness_spread() -> None:
    """Verify Tier-1 v2 UV error map metrics and NEG-FT09 fairness spread check."""
    gt = build_gt_facial_head("FT04", skin_profile="fitz_vi", resolution=64)
    metrics, de_map, nrm_map = compute_uv_channel_gt_metrics(
        gt.gt_pack.albedo,
        gt.gt_pack.albedo,
        gt.gt_pack.normal,
        gt.gt_pack.normal,
        gt.gt_pack.roughness,
        gt.gt_pack.roughness,
        valid_mask=gt.uv_valid_mask,
    )
    assert metrics["uv_albedo_visible_delta_e00"] < 1e-4
    assert metrics["uv_normal_err_deg"] < 1e-3
    assert metrics["uv_roughness_mae"] < 1e-5
    assert de_map.shape == (64, 64)
    assert nrm_map.shape == (64, 64)

    fair_ok = compute_fitzpatrick_fairness_spread(
        {"fitz_i": [1.8], "fitz_iii": [2.1], "fitz_vi": [2.4]}
    )
    assert fair_ok["fairness_passed"] is True
    assert fair_ok["max_min_spread"] <= 2.5

    fair_bad = compute_fitzpatrick_fairness_spread({"fitz_i": [1.5], "fitz_vi": [5.2]})
    assert fair_bad["fairness_passed"] is False
    assert fair_bad["max_min_spread"] > 2.5
