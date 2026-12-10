# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit & benchmark tests for real synthetic stubble, eyebrow & eyewear face_tex_bench (PR-207-19)."""

from __future__ import annotations

import numpy as np
import pytest
from dervgen_serving._face_morph_helpers import (
    decouple_eyebrow_skin_mask,
    deocclude_eyewear_2d,
    estimate_beard_density_gabor,
)
from synapse.bench.face_tex_hair_eyewear_bench import (
    CANONICAL_HAIR_EYEWEAR_CASES,
    compute_beard_segmentation_metrics,
    compute_eyewear_shadow_residual,
    compute_mean_ciede2000,
    evaluate_hair_eyewear_case,
    run_face_hair_eyewear_benchmark,
    synthesize_facial_hair_eyewear_case,
)
from synapse.bench.face_tex_rig import build_gt_facial_head


def test_synthetic_hair_eyewear_cases_are_deterministic_and_physically_structured() -> None:
    """Every canonical case is bit-reproducible and synthesizes real geometric/photometric masks."""
    for cid in CANONICAL_HAIR_EYEWEAR_CASES:
        s1 = synthesize_facial_hair_eyewear_case(cid, skin_profile="fitz_iii", resolution=128)
        s2 = synthesize_facial_hair_eyewear_case(cid, skin_profile="fitz_iii", resolution=128)
        assert np.array_equal(s1.image_rgb, s2.image_rgb)
        assert np.array_equal(s1.clean_albedo_rgb, s2.clean_albedo_rgb)
        assert np.array_equal(s1.parsing_mask, s2.parsing_mask)
        assert np.array_equal(s1.beard_mask, s2.beard_mask)
        assert np.array_equal(s1.eyewear_mask, s2.eyewear_mask)
        assert np.array_equal(s1.cast_shadow_mask, s2.cast_shadow_mask)
        assert np.array_equal(s1.brow_mask, s2.brow_mask)
        assert s1.landmarks_68_px.shape == (68, 2)

    stubble = synthesize_facial_hair_eyewear_case("stubble_short", resolution=128)
    beard = synthesize_facial_hair_eyewear_case("beard_full", resolution=128)
    clean = synthesize_facial_hair_eyewear_case("clean_shaven_control", resolution=128)

    # Stubble & beard must actually modify lower-face image pixels (NOT RNG-seed-only!)
    assert int(np.sum(stubble.beard_mask)) > 500
    assert int(np.sum(beard.beard_mask)) >= int(np.sum(stubble.beard_mask))
    assert int(np.sum(clean.beard_mask)) == 0
    stubble_diff = float(
        np.mean(
            np.abs(
                stubble.image_rgb[stubble.beard_mask] - stubble.clean_albedo_rgb[stubble.beard_mask]
            )
        )
    )
    beard_diff = float(
        np.mean(
            np.abs(beard.image_rgb[beard.beard_mask] - beard.clean_albedo_rgb[beard.beard_mask])
        )
    )
    assert stubble_diff > 0.12
    assert beard_diff > stubble_diff

    # Eyewear frames & cast shadow must synthesize real dark frames + penumbra shadows
    frames = synthesize_facial_hair_eyewear_case("eyewear_frames", resolution=128)
    shadow = synthesize_facial_hair_eyewear_case("eyewear_cast_shadow", resolution=128)
    assert int(np.sum(frames.eyewear_mask)) > 150
    assert int(np.sum(frames.cast_shadow_mask)) == 0
    assert int(np.sum(shadow.eyewear_mask)) == int(np.sum(frames.eyewear_mask))
    assert int(np.sum(shadow.cast_shadow_mask)) > 100
    assert float(np.mean(shadow.image_rgb[shadow.cast_shadow_mask])) < float(
        np.mean(shadow.clean_albedo_rgb[shadow.cast_shadow_mask]) * 0.65
    )


def test_ciede2000_monotonic_sensitivity_and_identity_zero() -> None:
    """Real CIEDE2000 math returns 0.0 on identical albedo and strictly increases under perturbation."""
    sample = synthesize_facial_hair_eyewear_case("eyebrow_preserve", resolution=96)
    base = sample.clean_albedo_rgb
    mask = sample.skin_no_brow_mask

    de_zero = compute_mean_ciede2000(base, base, mask=mask)
    assert de_zero == pytest.approx(0.0, abs=1e-6)

    p_small = np.clip(base + np.array([0.04, -0.02, -0.02], dtype=np.float32), 0.0, 1.0)
    p_large = np.clip(base + np.array([0.16, -0.10, -0.10], dtype=np.float32), 0.0, 1.0)
    de_small = compute_mean_ciede2000(p_small, base, mask=mask)
    de_large = compute_mean_ciede2000(p_large, base, mask=mask)
    assert de_small > 1.5
    assert de_large > de_small * 2.0


def test_eyewear_deocclusion_strictly_reduces_glasses_shadow_residual() -> None:
    """2D eyewear de-occlusion strictly reduces both CIEDE2000 and CIELAB L* residual in eyewear ROI."""
    for cid in ("eyewear_frames", "eyewear_cast_shadow"):
        sample = synthesize_facial_hair_eyewear_case(cid, skin_profile="fitz_iii", resolution=128)
        deocc = deocclude_eyewear_2d(
            sample.image_rgb, sample.parsing_mask, dilate_px=10, remove_eyewear_occlusion=True
        )
        eval_roi = (sample.eyewear_mask | sample.cast_shadow_mask | deocc["dilated_mask"]) & (
            ~np.isin(sample.parsing_mask, [4, 5])
        )
        stats = compute_eyewear_shadow_residual(
            sample.image_rgb, deocc["image_rgb_clean"], sample.clean_albedo_rgb, eval_roi
        )
        assert stats["shadow_residual_delta_e00_before"] > 7.0
        assert stats["shadow_residual_delta_e00_after"] < 1.5
        assert stats["shadow_residual_delta_e00_after"] < stats["shadow_residual_delta_e00_before"]
        assert stats["shadow_residual_lstar_after"] < stats["shadow_residual_lstar_before"]
        assert stats["shadow_residual_reduction_ratio"] >= 0.80


def test_beard_density_estimator_high_recall_and_low_false_positives() -> None:
    """Beard-density Gabor+chroma estimator achieves high recall/F1/IoU on stubble & full beard."""
    for cid in ("stubble_short", "beard_full"):
        sample = synthesize_facial_hair_eyewear_case(cid, skin_profile="fitz_iii", resolution=128)
        est = estimate_beard_density_gabor(
            sample.image_rgb, sample.parsing_mask, sample.landmarks_68_px
        )
        seg = compute_beard_segmentation_metrics(
            est["beard_density_mask"],
            sample.beard_mask,
            est["lower_face_roi"],
            threshold=0.22,
        )
        assert seg["beard_recall"] >= 0.90, f"{cid} low recall: {seg}"
        assert seg["beard_precision"] >= 0.85, f"{cid} low precision: {seg}"
        assert seg["beard_f1"] >= 0.90, f"{cid} low F1: {seg}"
        assert seg["beard_iou"] >= 0.80, f"{cid} low IoU: {seg}"

    clean = synthesize_facial_hair_eyewear_case("clean_shaven_control", resolution=128)
    est_clean = estimate_beard_density_gabor(
        clean.image_rgb, clean.parsing_mask, clean.landmarks_68_px
    )
    seg_clean = compute_beard_segmentation_metrics(
        est_clean["beard_density_mask"],
        clean.beard_mask,
        est_clean["lower_face_roi"],
        threshold=0.22,
    )
    assert seg_clean["beard_false_positive_rate"] <= 0.02
    assert est_clean["beard_density"]["category"] == "clean_shaven"


def test_eyebrow_decoupling_preserves_brows_without_smudging() -> None:
    """Eyebrow preserve/extract modes keep DeltaE00 == 0 on brows while shave mode alters brows."""
    for cid in ("eyebrow_preserve", "eyebrow_extract"):
        sample = synthesize_facial_hair_eyewear_case(cid, resolution=128)
        m = evaluate_hair_eyewear_case(
            sample,
            beard_estimator=estimate_beard_density_gabor,
            eyewear_deoccluder=deocclude_eyewear_2d,
            eyebrow_decoupler=decouple_eyebrow_skin_mask,
        )
        assert m.passed, f"{cid} failed: {m.violations}"
        assert m.brows_excluded_from_skin_bake is True
        assert m.eyebrow_delta_e00 == pytest.approx(0.0, abs=1e-4)
        assert m.eyebrow_shave_delta_e00 > 10.0
        assert m.skin_delta_e00 == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize(
    "skin_profile", ["fitz_i", "fitz_ii", "fitz_iii", "fitz_iv", "fitz_v", "fitz_vi"]
)
def test_full_face_hair_eyewear_benchmark_passes_across_fitzpatrick_i_to_vi(
    skin_profile: str,
) -> None:
    """Full 7-case stubble/eyewear/eyebrow benchmark passes across all Fitzpatrick I-VI skin tones."""
    report = run_face_hair_eyewear_benchmark(
        resolution=128,
        skin_profile=skin_profile,
        beard_estimator=estimate_beard_density_gabor,
        eyewear_deoccluder=deocclude_eyewear_2d,
        eyebrow_decoupler=decouple_eyebrow_skin_mask,
    )
    assert report.passed, f"{skin_profile} violations: {report.violations}"
    assert report.summary["mean_beard_recall"] >= 0.90
    assert report.summary["mean_beard_f1"] >= 0.90
    assert report.summary["mean_eyewear_shadow_reduction_ratio"] >= 0.80
    assert (
        report.summary["mean_eyewear_shadow_de00_after"]
        < report.summary["mean_eyewear_shadow_de00_before"]
    )
    assert report.summary["mean_eyebrow_preserve_delta_e00"] == pytest.approx(0.0, abs=1e-4)
    as_dict = report.to_dict()
    assert as_dict["schema_version"] == "face_tex_hair_eyewear_bench.v1"
    assert len(as_dict["cases"]) == len(CANONICAL_HAIR_EYEWEAR_CASES)


def test_build_gt_facial_head_stubble_modifier_synthesizes_real_uv_facial_hair() -> None:
    """Passing modifier="stubble" or "beard_full" to build_gt_facial_head modifies UV albedo & roughness."""
    clean_gt = build_gt_facial_head("FT_CLEAN", skin_profile="fitz_iii", resolution=96, seed=777)
    stubble_gt = build_gt_facial_head(
        "FT_CLEAN", skin_profile="fitz_iii", resolution=96, seed=777, modifier="stubble"
    )
    beard_gt = build_gt_facial_head(
        "FT_CLEAN", skin_profile="fitz_iii", resolution=96, seed=777, modifier="beard_full"
    )
    # Same seed & asset_id: difference is purely from synthesized directional facial hair strokes
    de_stubble = compute_mean_ciede2000(stubble_gt.gt_pack.albedo, clean_gt.gt_pack.albedo)
    de_beard = compute_mean_ciede2000(beard_gt.gt_pack.albedo, clean_gt.gt_pack.albedo)
    assert de_stubble > 0.3
    assert de_beard > de_stubble
    assert float(np.mean(beard_gt.gt_pack.roughness)) > float(np.mean(clean_gt.gt_pack.roughness))
