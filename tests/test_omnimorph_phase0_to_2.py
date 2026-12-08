# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Comprehensive Phase 0-2 unit & negative-mutation tests for ``synapse.morph`` (RFC 0124 v1.3).

Covers PLAN-0192 PR-192-06 gates:
- G124-12 / NEG-FT01 / S0-5: Commercial vs Research-Eval dual-track SPDX gate (ExitCode 10)
- NEG-124-07 / S0-6: AI 6-finger / chirality / 3D defect disinfection & AbortConflict (ExitCode 20)
- G124-02/03 / NEG-124-01: Roll-corrected dual-ellipse perspective calibration & unbiased r_true(y)
- G124-08 / S0-5: Feathered dual-baseline area-normalized 7-region occlusion sensitivity (nose Top-1)
- Pose-bracketed 0°/±35°/±70° dual-lane ID, visibility-weighted BA, AU decoupling & dual freeze
- NEG-124-06 & NEG-124-10: pose_expr rest_positions freeze & FaceJevCritic=1.0 non-override
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import synapse
from synapse.inspect.face_jev_critic import (
    FaceJevCritic,
    FaceJevObservation,
    MockFaceJevTransport,
)
from synapse.metrics.face_texture import FaceTexMetricsReport
from synapse.morph import (
    COMMERCIAL_SAFE_MODELS,
    EXIT_CONFLICT_OR_GATE_ABORT,
    EXIT_CONTRACT_OR_SPDX_VIOLATION,
    RESEARCH_ONLY_MODELS,
    ConflictSource,
    DonorAssetMetadata,
    DualEllipseRevolveCalibrator,
    ImageInspectionSignal,
    ImageReference,
    MeshInspectionSignal,
    ModelReference,
    MorphTargetSpec,
    OmniDiffEngine,
    OmniMorphExitError,
    ReferenceSanitizer,
    TextDeltaConstraint,
    arbitrate_conflicts,
    assert_calibrated_revolve_input,
    build_canonical_7region_masks,
    compile_dual_level_freeze,
    compute_feathered_occlusion_attribution,
    compute_uv_albedo_attribution,
    compute_visibility_weighted_ba_residual,
    evaluate_3d_facial_proportions,
    evaluate_dual_domain_freeze_silence,
    evaluate_expression_au_decoupling,
    evaluate_pose_bracketed_3view_identity,
    render_synthetic_revolve_mask,
)


def _bordeaux_wineglass_profile() -> tuple[np.ndarray, np.ndarray]:
    """Parametric normalized Bordeaux wine glass profile (y_norm in [0, 1], r in units of H)."""
    knots_y = np.array(
        [0.00, 0.03, 0.06, 0.12, 0.42, 0.48, 0.58, 0.70, 0.85, 1.00],
        dtype=np.float64,
    )
    knots_r = np.array(
        [0.165, 0.162, 0.055, 0.022, 0.022, 0.060, 0.155, 0.195, 0.175, 0.145],
        dtype=np.float64,
    )
    y_grid = np.linspace(0.0, 1.0, 64, dtype=np.float64)
    r_grid = np.interp(y_grid, knots_y, knots_r)
    return y_grid, r_grid


def _synthesize_canonical_portrait(
    size: int = 128,
    *,
    nose_distortion_mm: float = 0.0,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Synthesize a clean multi-feature portrait RGB image and 7-region masks for S0-5 tests."""
    h = w = size
    masks = build_canonical_7region_masks(h, w)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    yn = yy / float(h - 1)
    xn = xx / float(w - 1)

    # Background + oval head silhouette
    face_oval = ((xn - 0.50) / 0.34) ** 2 + ((yn - 0.52) / 0.42) ** 2 <= 1.0
    img = np.full((h, w, 3), np.array([0.15, 0.17, 0.21], dtype=np.float64))

    # Smooth skin base with gentle shading gradient across face
    shade = 0.88 + 0.12 * np.cos((xn - 0.50) * math.pi * 2.2) * np.cos((yn - 0.48) * math.pi * 1.6)
    skin = np.stack(
        [
            0.76 * shade,
            0.57 * shade,
            0.46 * shade,
        ],
        axis=-1,
    )
    img[face_oval] = skin[face_oval]

    # Distinct anatomical features in each region so every region has realistic structure
    # Forehead subtle horizontal shading
    img[masks["forehead"]] *= 1.03
    # Brows (darker arches)
    img[masks["brows"]] = np.array([0.24, 0.17, 0.13], dtype=np.float64)
    # Eyes (sclera + dark iris)
    img[masks["eyes"]] = np.array([0.86, 0.85, 0.84], dtype=np.float64)
    iris_l = ((xn - 0.37) / 0.032) ** 2 + ((yn - 0.42) / 0.028) ** 2 <= 1.0
    iris_r = ((xn - 0.63) / 0.032) ** 2 + ((yn - 0.42) / 0.028) ** 2 <= 1.0
    img[iris_l | iris_r] = np.array([0.14, 0.12, 0.11], dtype=np.float64)
    # Mouth (lip color + parting line)
    img[masks["mouth"]] = np.array([0.66, 0.34, 0.33], dtype=np.float64)
    lip_line = masks["mouth"] & (np.abs(yn - 0.71) < 0.009)
    img[lip_line] = np.array([0.36, 0.18, 0.18], dtype=np.float64)
    # Cheeks (soft warm blush)
    img[masks["cheeks"]] = np.clip(
        img[masks["cheeks"]] + np.array([0.05, -0.02, -0.02]),
        0.0,
        1.0,
    )
    # Jawline contour shadow
    img[masks["jawline"]] *= 0.86

    # Nose bridge highlight & nostrils (with optional localized 3mm geometric/shading distortion)
    nose_m = masks["nose"]
    shift_x = 0.014 * (nose_distortion_mm / 3.0)
    bridge = np.exp(-(((xn - (0.50 + shift_x)) / 0.022) ** 2)) * np.exp(
        -(((yn - 0.51) / 0.085) ** 2)
    )
    # Side wall shadow changes strongly under a 3 mm bridge displacement
    side_shadow = np.exp(-(((xn - (0.455 + shift_x)) / 0.018) ** 2)) * np.exp(
        -(((yn - 0.54) / 0.075) ** 2)
    )
    delta_nose = 0.18 * bridge - 0.16 * side_shadow
    if abs(nose_distortion_mm) > 1e-6:
        # Realistic 3 mm nasal bridge broadening + asymmetrical tip shadow + crooked highlight
        crooked_ridge = np.sin((yn - 0.44) * 28.0) * 0.28 * (nose_distortion_mm / 3.0)
        asymmetry = np.where(xn > 0.50, -0.26, 0.24) * (nose_distortion_mm / 3.0)
        delta_nose = delta_nose + asymmetry + crooked_ridge
    img[nose_m] = np.clip(img[nose_m] + delta_nose[nose_m, None], 0.0, 1.0)

    # Canonical mean face baseline (uniformly smoothed skin tone with gentle generic shading)
    mean_face = np.full((h, w, 3), np.array([0.15, 0.17, 0.21], dtype=np.float64))
    mean_face[face_oval] = np.array([0.70, 0.53, 0.43], dtype=np.float64)
    return np.clip(img, 0.0, 1.0), masks, mean_face


# ---------------------------------------------------------------------------
# 1. Lazy import & G124-12 / NEG-FT01 / S0-5 Dual-Track SPDX Gate
# ---------------------------------------------------------------------------


def test_lazy_synapse_morph_export() -> None:
    assert hasattr(synapse, "morph")
    assert "sam2" in COMMERCIAL_SAFE_MODELS
    assert "arcface_r100" in RESEARCH_ONLY_MODELS
    assert "flame_2023" in RESEARCH_ONLY_MODELS


@pytest.mark.parametrize(
    ("bad_models", "bad_uvs"),
    [
        (("arcface_r100",), ()),
        (("smirk_flame_fit",), ()),
        (("vhap_flame_fit",), ()),
        (("hamer",), ()),
        (("sam2",), ("flame_2023",)),
        (("unregistered_proprietary_net",), ()),
    ],
)
def test_g124_12_neg_ft01_commercial_only_blocks_research_models_exit10(
    bad_models: tuple[str, ...],
    bad_uvs: tuple[str, ...],
) -> None:
    spec = MorphTargetSpec(
        task_id="task-spdx-neg",
        category="character_face",
        base_asset_uri="vault://heads/hero_base.glb",
        image_refs=(ImageReference(image_uri="file:///front.png", view_hint="front"),),
        commercial_only=True,
    )
    sanitizer = ReferenceSanitizer()
    with pytest.raises(OmniMorphExitError) as exc_info:
        sanitizer.sanitize(
            spec,
            requested_models=bad_models,
            requested_uv_spaces=bad_uvs,
        )
    assert exc_info.value.exit_code == EXIT_CONTRACT_OR_SPDX_VIOLATION
    assert int(exc_info.value.exit_code) == 10
    assert exc_info.value.diagnostics["commercial_only"] is True


def test_g124_12_commercial_only_blocks_research_donor_and_allows_research_lane() -> None:
    spec_comm = MorphTargetSpec(
        task_id="task-donor-comm",
        category="character_face",
        base_asset_uri=None,
        image_refs=(ImageReference(image_uri="file:///front.png", view_hint="front"),),
        commercial_only=True,
    )
    research_donor = DonorAssetMetadata(
        donor_id="donor_ten24_01",
        uri="vault://donors/ten24_head.glb",
        license_id="CC-BY-NC-4.0",
        research_only=True,
    )
    sanitizer = ReferenceSanitizer()
    with pytest.raises(OmniMorphExitError) as exc_info:
        sanitizer.sanitize(spec_comm, donor=research_donor)
    assert exc_info.value.exit_code == EXIT_CONTRACT_OR_SPDX_VIOLATION

    # Switching commercial_only=False enters research_eval lane and permits arcface_r100 + flame_2023
    spec_research = MorphTargetSpec(
        task_id="task-research-lane",
        category="character_face",
        base_asset_uri=None,
        image_refs=(ImageReference(image_uri="file:///front.png", view_hint="front"),),
        commercial_only=False,
    )
    pack = sanitizer.sanitize(
        spec_research,
        requested_models=("sam2", "arcface_r100", "smirk_flame_fit"),
        requested_uv_spaces=("flame_2023",),
        donor=research_donor,
    )
    assert pack.license_lane == "research_eval"
    assert pack.resolved_base_uri == research_donor.uri
    assert not pack.abort_recommended


# ---------------------------------------------------------------------------
# 2. NEG-124-07 / S0-6: AI Defect Disinfection, Conflict Arbitration & AbortConflict
# ---------------------------------------------------------------------------


def test_neg_124_07_ai_6finger_and_chirality_disinfection_forces_zero_confidence() -> None:
    spec = MorphTargetSpec(
        task_id="task-ai-hand-6finger",
        category="character_hand",
        base_asset_uri="vault://hands/base_right_hand.glb",
        image_refs=(
            ImageReference(
                image_uri="file:///ai_hand_6finger.png",
                view_hint="front",
                provenance="ai_generated",
            ),
            ImageReference(
                image_uri="file:///ai_hand_flipped.png",
                view_hint="three_quarter",
                provenance="ai_generated",
            ),
        ),
        text_constraint=TextDeltaConstraint(
            raw_prompt="Slenderize fingers slightly",
            target_regions=("right_hand.fingers",),
            intent_layer="rest_shape",
        ),
        commercial_only=True,
    )
    signals = {
        "file:///ai_hand_6finger.png": ImageInspectionSignal(
            image_uri="file:///ai_hand_6finger.png",
            region_id="right_hand.fingers",
            detected_finger_count=6,
        ),
        "file:///ai_hand_flipped.png": ImageInspectionSignal(
            image_uri="file:///ai_hand_flipped.png",
            region_id="right_hand.fingers",
            detected_finger_count=5,
            palm_chirality_sign=-1.0,
            expected_chirality_sign=1.0,
        ),
    }
    sanitizer = ReferenceSanitizer()
    pack = sanitizer.sanitize(spec, image_signals=signals, raise_on_abort=False)

    assert len(pack.region_confidences) == 2
    rc_6f, rc_flip = pack.region_confidences
    assert rc_6f.confidence == 0.0
    assert rc_6f.usable_signal == "ignore"
    assert "extra_finger_detected" in rc_6f.defect_flags
    assert rc_flip.confidence == 0.0
    assert rc_flip.usable_signal == "ignore"
    assert "invalid_hand_chirality" in rc_flip.defect_flags

    # Because requested target_region has confidence=0.0 & mean confidence < 0.35 -> AbortConflict (ExitCode 20)
    assert pack.abort_recommended is True
    with pytest.raises(OmniMorphExitError) as exc_info:
        sanitizer.sanitize(spec, image_signals=signals, raise_on_abort=True)
    assert exc_info.value.exit_code == EXIT_CONFLICT_OR_GATE_ABORT
    assert int(exc_info.value.exit_code) == 20


def test_ai_3d_model_solidified_glassware_and_floating_debris_downgraded() -> None:
    spec = MorphTargetSpec(
        task_id="task-ai-glass-3d",
        category="axisymmetric_prop",
        base_asset_uri="vault://glassware/bordeaux_master.glb",
        model_refs=(
            ModelReference(
                mesh_uri="file:///trellis_glass.glb",
                provenance="ai_generated",
                trust_prior=0.85,
            ),
        ),
        commercial_only=True,
    )
    mesh_sigs = {
        "file:///trellis_glass.glb": MeshInspectionSignal(
            mesh_uri="file:///trellis_glass.glb",
            region_id="bowl",
            connected_component_count=3,
            has_floating_components=True,
            is_manifold=False,
            has_inner_wall=False,
            min_dual_wall_clearance_mm=0.0,
        ),
    }
    pack = ReferenceSanitizer().sanitize(spec, mesh_signals=mesh_sigs)
    rc = pack.region_confidences[0]
    assert rc.usable_signal == "coarse_envelope_only"
    assert "floating_components_detected" in rc.defect_flags
    assert "non_manifold_mesh" in rc.defect_flags
    assert "solidified_no_inner_wall" in rc.defect_flags
    assert rc.confidence <= 0.45


def test_multiview_ba_conflict_abort_vs_primary_view_override() -> None:
    spec = MorphTargetSpec(
        task_id="task-ba-conflict",
        category="character_face",
        base_asset_uri="vault://heads/base.glb",
        image_refs=(
            ImageReference(
                image_uri="file:///front.png", view_hint="front", provenance="real_photo"
            ),
            ImageReference(
                image_uri="file:///side.png", view_hint="side_70", provenance="ai_generated"
            ),
        ),
        commercial_only=True,
    )
    sanitizer = ReferenceSanitizer()

    # Without primary view override: BA > 8.0 px triggers AbortConflict (ExitCode 20)
    with pytest.raises(OmniMorphExitError) as exc_info:
        sanitizer.sanitize(spec, multiview_ba_reproj_px=11.4, raise_on_abort=True)
    assert exc_info.value.exit_code == EXIT_CONFLICT_OR_GATE_ABORT

    # With explicit primary view override: secondary view is downweighted, no abort
    pack_ok = sanitizer.sanitize(
        spec,
        multiview_ba_reproj_px=11.4,
        primary_view_uri="file:///front.png",
        raise_on_abort=True,
    )
    assert pack_ok.abort_recommended is False
    assert any("multiview_ba_conflict" in w for w in pack_ok.conflict_warnings)
    assert pack_ok.region_confidences[0].confidence > pack_ok.region_confidences[1].confidence
    assert pack_ok.region_confidences[1].usable_signal == "contour_only"


def test_conflict_arbitration_priority_ladder() -> None:
    res = arbitrate_conflicts(
        [
            ConflictSource(
                "ai_mesh", "ai_coarse_mesh_or_global_adjective", "eyes", "widen eyes", 0.9
            ),
            ConflictSource(
                "single_img", "single_photo_or_high_conf_image", "eyes", "narrow eyes", 0.9
            ),
            ConflictSource(
                "studio_3d", "high_trust_3d_or_real_multiview", "eyes", "tilt eyes", 0.85
            ),
            ConflictSource(
                "text_lock", "text_explicit_freeze_or_quant", "eyes", "freeze eyes", 1.0
            ),
        ]
    )
    assert res.winner.source_id == "text_lock"
    assert len(res.overridden) == 3
    assert "text_lock" in res.warning


# ---------------------------------------------------------------------------
# 3. G124-02/03 / NEG-124-01: Dual-Ellipse Perspective Calibrator
# ---------------------------------------------------------------------------


def test_g124_02_03_dual_ellipse_calibrator_recovers_rolled_wineglass_profile() -> None:
    gt_y, gt_r = _bordeaux_wineglass_profile()
    true_elev_deg = 16.0
    true_dist = 3.8
    true_fov = 40.0
    true_roll_deg = 11.5

    rolled_mask, rim_obs, base_obs = render_synthetic_revolve_mask(
        gt_y,
        gt_r,
        elevation_deg=true_elev_deg,
        distance_ratio=true_dist,
        fov_deg=true_fov,
        roll_deg=true_roll_deg,
        image_size=512,
    )
    # Elevation sign check: looking down => b_base/a_base > b_rim/a_rim
    assert base_obs.aspect_ratio > rim_obs.aspect_ratio

    calibrator = DualEllipseRevolveCalibrator(num_profile_samples=64)
    result = calibrator.calibrate(
        rolled_mask,
        rim_ellipse=rim_obs,
        base_ellipse=base_obs,
        derotate=True,
    )

    assert result.calib_mode == "dual_ellipse"
    assert abs(result.roll_deg - true_roll_deg) < 0.6
    assert abs(result.elevation_deg - true_elev_deg) < 0.25
    assert abs(result.distance_ratio - true_dist) < 0.10
    assert abs(result.fov_deg - true_fov) < 0.50
    assert result.profile_y_norm.shape == (64,)
    assert result.profile_r_true.shape == (64,)

    # Unbiased calibrated radial profile RMSE must be <= 0.015 (strictly better than G124-03 0.03)
    calibrated_rmse = float(np.sqrt(np.mean((result.profile_r_true - gt_r) ** 2)))
    assert calibrated_rmse <= 0.015

    # Compare against naive uncalibrated raw rolled mask scanline half-widths (normalized to height)
    rows = np.flatnonzero(np.any(rolled_mask, axis=1))
    span_h = float(rows[-1] - rows[0])
    raw_y = (float(rows[-1]) - rows.astype(np.float64)) / max(span_h, 1.0)
    raw_r = np.array(
        [
            0.5
            * float(np.flatnonzero(rolled_mask[r])[-1] - np.flatnonzero(rolled_mask[r])[0])
            / span_h
            for r in rows
        ],
        dtype=np.float64,
    )
    raw_interp = np.interp(gt_y, raw_y[::-1], raw_r[::-1])
    raw_rmse = float(np.sqrt(np.mean((raw_interp - gt_r) ** 2)))
    assert raw_rmse > 0.03
    assert calibrated_rmse < raw_rmse * 0.4

    # Verify 5 glassware landmarks
    assert set(result.landmarks.keys()) == {"base", "stem_bottom", "stem_top", "max_belly", "rim"}
    assert result.landmarks["base"] == 0.0
    assert result.landmarks["rim"] == 1.0
    assert (
        0.05
        <= result.landmarks["stem_bottom"]
        < result.landmarks["stem_top"]
        < result.landmarks["max_belly"]
        < 0.90
    )


def test_dual_ellipse_elevation_sign_disambiguation_and_single_ellipse_fallback() -> None:
    gt_y, gt_r = _bordeaux_wineglass_profile()
    # Looking UP (-14 deg): b_rim/a_rim > b_base/a_base
    mask_up, rim_up, base_up = render_synthetic_revolve_mask(
        gt_y,
        gt_r,
        elevation_deg=-14.0,
        distance_ratio=4.0,
        fov_deg=42.0,
        roll_deg=0.0,
        image_size=256,
    )
    assert rim_up.aspect_ratio > base_up.aspect_ratio
    cal = DualEllipseRevolveCalibrator()
    res_up = cal.calibrate(mask_up, rim_ellipse=rim_up, base_ellipse=base_up)
    assert res_up.elevation_deg < -12.0

    # Single-ellipse fallback when base is occluded
    res_single = cal.calibrate(mask_up, rim_ellipse=rim_up, base_ellipse=None)
    assert res_single.calib_mode == "single_ellipse_prior"
    assert res_single.is_calibrated is True


def test_neg_124_01_rejects_uncalibrated_raw_rgb_bypass() -> None:
    cal = DualEllipseRevolveCalibrator()
    with pytest.raises(OmniMorphExitError) as exc_info:
        cal.calibrate(None)
    assert exc_info.value.exit_code == EXIT_CONTRACT_OR_SPDX_VIOLATION

    with pytest.raises(OmniMorphExitError) as exc_info2:
        assert_calibrated_revolve_input(None, foreground_mask_provided=False)
    assert exc_info2.value.exit_code == EXIT_CONTRACT_OR_SPDX_VIOLATION


# ---------------------------------------------------------------------------
# 4. G124-08 / S0-5: 5D Spatial Attribution, Pose-Bracketed 3-View ID & BA
# ---------------------------------------------------------------------------


def test_s0_5_feathered_occlusion_attribution_ranks_nose_top1_on_3mm_distortion() -> None:
    ref_img, masks, mean_face = _synthesize_canonical_portrait(size=128, nose_distortion_mm=0.0)
    pred_img, _, _ = _synthesize_canonical_portrait(size=128, nose_distortion_mm=3.0)

    res = compute_feathered_occlusion_attribution(
        pred_img,
        ref_img,
        region_masks=masks,
        mean_face_image=mean_face,
    )

    nose_score = res.region_scores["nose"]
    assert res.ranked_regions[0] == "nose"
    assert len(res.hotspots) >= 1
    assert res.hotspots[0].region_id == "nose"
    assert nose_score.is_hotspot is True
    assert nose_score.lift_blur > 0.0
    assert nose_score.lift_mean > 0.0
    assert nose_score.raw_min_lift > 0.03
    assert nose_score.score_attr > res.region_scores["cheeks"].score_attr
    assert nose_score.score_attr > res.region_scores["forehead"].score_attr

    # Identical images must yield zero false-positive hotspots
    clean_res = compute_feathered_occlusion_attribution(
        ref_img,
        ref_img,
        region_masks=masks,
        mean_face_image=mean_face,
    )
    assert clean_res.hotspots == ()


def test_dimension1_uv_albedo_delta_e00_and_heatmap_delegation() -> None:
    ref_uv = np.full((64, 64, 3), np.array([0.65, 0.48, 0.39], dtype=np.float32))
    pred_uv = ref_uv.copy()
    frozen_mask = np.zeros((64, 64), dtype=bool)
    frozen_mask[8:28, 8:28] = True
    visible_mask = np.ones((64, 64), dtype=np.float32)

    # Clean frozen zone passes (ΔE00 <= 1.5)
    clean_uv = compute_uv_albedo_attribution(
        pred_uv, ref_uv, frozen_uv_mask=frozen_mask, visible_uv_mask=visible_mask
    )
    assert clean_uv.frozen_gate_passed is True
    assert clean_uv.frozen_uv_delta_e00 == 0.0
    assert clean_uv.heatmap_rgb_u8.shape == (64, 64, 3)
    assert clean_uv.heatmap_rgb_u8.dtype == np.uint8

    # Mutated frozen zone fails (ΔE00 > 1.5) and reports hotspot
    pred_uv[frozen_mask] = np.array([0.40, 0.25, 0.20], dtype=np.float32)
    dirty_uv = compute_uv_albedo_attribution(
        pred_uv,
        ref_uv,
        frozen_uv_mask=frozen_mask,
        visible_uv_mask=visible_mask,
        uv_region_masks={"eyes": frozen_mask},
    )
    assert dirty_uv.frozen_gate_passed is False
    assert dirty_uv.frozen_uv_delta_e00 > 1.5
    assert dirty_uv.hotspots[0].region_id == "eyes"


def test_dimension3_3d_proportions_and_profile90_silhouette() -> None:
    ref_lmks = {
        "left_pupil": (-32.0, 20.0, 80.0),
        "right_pupil": (32.0, 20.0, 80.0),
        "nasion": (0.0, 22.0, 84.0),
        "nose_tip": (0.0, -4.0, 108.0),
        "nose_bridge": (0.0, 10.0, 96.0),
        "left_gonion": (-52.0, -42.0, 24.0),
        "right_gonion": (52.0, -42.0, 24.0),
        "chin_menton": (0.0, -68.0, 88.0),
    }
    pred_bad = dict(ref_lmks)
    pred_bad["nose_bridge"] = (0.0, 10.0, 99.2)  # 3.2 mm distortion (> 1.5 mm)

    mask_ref = np.zeros((64, 64), dtype=bool)
    mask_ref[10:54, 16:48] = True
    mask_pred_ok = mask_ref.copy()

    res_ok = evaluate_3d_facial_proportions(
        ref_lmks, ref_lmks, profile_90_pred_mask=mask_pred_ok, profile_90_ref_mask=mask_ref
    )
    assert res_ok.passed is True
    assert res_ok.profile_90_silhouette_iou == 1.0

    res_bad = evaluate_3d_facial_proportions(
        pred_bad, ref_lmks, profile_90_pred_mask=mask_pred_ok, profile_90_ref_mask=mask_ref
    )
    assert res_bad.passed is False
    assert res_bad.nose_bridge_err_mm > 3.0
    assert res_bad.hotspots[0].region_id == "nose"


def test_dimension4_pose_bracketed_3view_id_and_visibility_weighted_ba() -> None:
    # Commercial lane (0.78 / 0.72 / 0.66)
    comm_pass = evaluate_pose_bracketed_3view_identity(
        {"0_35": 0.84, "35_70": 0.76, "0_70": 0.71},
        license_lane="commercial",
    )
    assert comm_pass.passed is True

    comm_fail = evaluate_pose_bracketed_3view_identity(
        {"0_35": 0.74, "35_70": 0.75, "0_70": 0.69},
        license_lane="commercial",
    )
    assert comm_fail.passed is False
    assert any("0_35" in v for v in comm_fail.violations)

    # Research lane (0.72 / 0.64 / 0.56 + weighted avg >= 0.68)
    res_pass = evaluate_pose_bracketed_3view_identity(
        {"0_35": 0.76, "35_70": 0.68, "0_70": 0.60},
        license_lane="research_eval",
    )
    assert res_pass.passed is True
    assert res_pass.weighted_avg >= 0.68

    res_fail_avg = evaluate_pose_bracketed_3view_identity(
        {"0_35": 0.72, "35_70": 0.64, "0_70": 0.56},
        license_lane="research_eval",
    )
    assert res_fail_avg.passed is False
    assert any("weighted_avg" in v for v in res_fail_avg.violations)

    # Visibility-weighted joint BA: huge 30 px error on occluded far-side landmarks is ignored!
    obs_v0 = np.zeros((10, 2), dtype=np.float64)
    proj_v0 = obs_v0 + np.array([0.8, 0.6], dtype=np.float64)  # 1.0 px on visible
    vis_v0 = np.ones(10, dtype=np.float64)

    obs_v70 = np.zeros((10, 2), dtype=np.float64)
    proj_v70 = obs_v70 + np.array([0.9, 0.9], dtype=np.float64)  # 1.27 px on visible
    proj_v70[6:] += 30.0  # Massive 42 px error on self-occluded far-side landmarks!
    vis_v70 = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0], dtype=np.float64)

    ba = compute_visibility_weighted_ba_residual(
        [proj_v0, proj_v70],
        [obs_v0, obs_v70],
        [vis_v0, vis_v70],
        image_sizes=[(512, 512), (512, 512)],
    )
    assert ba.passed is True
    assert ba.occluded_landmark_count == 4
    assert ba.joint_ba_visible_reproj_px < 1.5


def test_dimension4_expression_au_and_dual_domain_freeze() -> None:
    au_ok = evaluate_expression_au_decoupling(
        {"AU12": 0.16, "AU4": 0.02, "AU43": 0.01},
        {"AU12": 0.15, "AU4": 0.00, "AU43": 0.00},
        target_au_names=("AU12",),
    )
    assert au_ok.passed is True

    au_crosstalk = evaluate_expression_au_decoupling(
        {"AU12": 0.15, "AU4": 0.14},
        {"AU12": 0.15, "AU4": 0.00},
        target_au_names=("AU12",),
    )
    assert au_crosstalk.passed is False
    assert any("crosstalk_au_err" in v for v in au_crosstalk.violations)

    ref_v = np.zeros((20, 3), dtype=np.float64)
    pred_v = ref_v.copy()
    frozen_mask = np.ones(20, dtype=bool)
    pred_v[0, 2] = 0.00003  # 0.03 mm (passes M1-B <= 0.05 mm, FAILS strict M1-C == 0.0 mm)

    m1b = evaluate_dual_domain_freeze_silence(
        pred_v, ref_v, frozen_mask, is_expression_only_m1c=False
    )
    assert m1b.passed is True

    m1c = evaluate_dual_domain_freeze_silence(
        pred_v, ref_v, frozen_mask, is_expression_only_m1c=True
    )
    assert m1c.passed is False


# ---------------------------------------------------------------------------
# 5. NEG-124-06 & NEG-124-10: Text-to-DualLevelFreeze & FaceJevCritic Non-Override
# ---------------------------------------------------------------------------


def test_neg_124_06_pose_expr_freezes_rest_positions_and_emits_transition_buffer() -> None:
    constraint = TextDeltaConstraint(
        raw_prompt="Lift mouth corners by 15%, keep eyes and cheeks unchanged",
        target_regions=("mouth",),
        frozen_regions=("eyes", "cheeks"),
        intent_layer="pose_expr",
    )
    freeze = compile_dual_level_freeze(constraint, category="character_face")
    assert "/meshes/head/rest_positions" in freeze.frozen_scope_paths
    assert freeze.max_frozen_vertex_disp_mm == 0.0
    assert "eyes" in freeze.frozen_region_ids
    assert "cheeks" in freeze.frozen_region_ids
    # mouth touches cheeks -> 1-2 ring smooth transition buffer warning emitted
    assert any(
        "smooth_transition_buffer" in w and "cheeks" in w for w in freeze.transition_buffer_warnings
    )


def test_neg_124_10_perfect_face_jev_critic_never_overrides_failed_hard_gates() -> None:
    critic = FaceJevCritic(transport=MockFaceJevTransport({}))  # cleanliness_score == 1.0
    perfect_jev = critic.audit(
        FaceJevObservation(asset_id="hero_head_01", metrics=FaceTexMetricsReport())
    )
    assert perfect_jev.cleanliness_score == 1.0

    # Fail commercial 3-view ID & AU crosstalk while feeding FaceJevCritic = 1.0
    engine = OmniDiffEngine()
    verdict = engine.compute_report(
        category="character_face",
        license_lane="commercial",
        view_pair_cos={"0_35": 0.60, "35_70": 0.55, "0_70": 0.50},
        pred_aus={"AU12": 0.15, "AU4": 0.25},
        target_aus={"AU12": 0.15, "AU4": 0.00},
        target_au_names=("AU12",),
        jev_report=perfect_jev,
    )
    assert verdict.jev_report is not None
    assert verdict.jev_report.cleanliness_score == 1.0
    assert len(verdict.hard_violations) >= 2
    assert verdict.passed is False
