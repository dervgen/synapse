"""FaceTexBench-v2 2D ablation engine (Model Lane x R0..R5), Track B Holdout-CV & NEG-FT09 (Phase E2)."""

from __future__ import annotations

import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bench._face_tex_manifest import (
    ALL_STAGE_RECIPES,
    DEFAULT_STAGE_RECIPES,
    FaceTexBenchAssetV2,
    StageRecipeId,
    StageRecipeSpec,
    _align_pack_to_target_template,
)
from synapse.bench._face_tex_stage_runner import (
    FaceTexAblationCell,
    _load_real_capture_image_linear,
    _load_real_occlusion_mask,
    _run_stage_configured_reconstruction,
    split_track_b_holdout_views,
)
from synapse.bench._face_tex_track_b import (
    _compute_b2_cross_view_albedo_consistency,
    _load_real_capture_video_frames,
    _resolve_verified_track_b_files,
)
from synapse.bench.face_tex_bench import (
    FaceTexGatePolicy,
)
from synapse.bench.face_tex_rig import (
    EVAL_LIGHT_SUITES,
    FaceRendererBackend,
    SynthesizedHeadGT,
    build_face_camera_rig,
    build_frame_hints_from_views,
    build_gt_facial_head,
    render_face_benchmark_bundle,
)
from synapse.bench.face_tex_rig import (
    render_textured_head_view as _default_render_textured_head_view,
)
from synapse.errors import AssetNotFoundError
from synapse.metrics.face_texture import (
    FaceTexMetricsReport,
    compute_eye_glint_residual,
    compute_face_roi_photometric_metrics,
    compute_face_tex_pillar_scores,
    compute_fitzpatrick_fairness_spread,
    compute_identity_similarity,
    compute_light_flip_invariance,
    compute_skin_physical_plausibility,
    compute_specular_leak_ratio,
    compute_uv_seam_discontinuity,
)
from synapse.recon.face_tex.ingest import FrameHint
from synapse.recon.face_tex.packager import (
    validate_facial_pbr_pack,
)
from synapse.recon.face_tex.schemas import (
    CanonicalUVSpace,
    FaceInputModality,
    FaceTexRecipe,
)
from synapse.recon.face_tex.topology import (
    build_anatomical_region_masks,
    build_canonical_head_template,
)
from synapse.recon.face_tex.uv_bake import (
    rasterize_uv_geometry,
)


def render_textured_head_view(*args: Any, **kwargs: Any) -> Any:
    facade = sys.modules.get("synapse.bench.face_tex_ablation")
    fn = getattr(facade, "render_textured_head_view", _default_render_textured_head_view)
    return fn(*args, **kwargs)


def evaluate_track_b_real_capture(
    asset: FaceTexBenchAssetV2,
    *,
    stage_spec: StageRecipeSpec | None = None,
    model_lane: FaceTexRecipe = "cpu_classical",
    uv_resolution: int = 128,
    render_size: int = 128,
    commercial_only: bool = True,
    serving_client: Any = None,
    renderer: FaceRendererBackend = "preview_sw",
    gt_uv_space: CanonicalUVSpace = "dervgen_head_v1",
    gnm_weights_path: str | None = None,
    data_dir: Path | str | None = None,
    allow_synthetic_fallback: bool = False,
    strict_real_capture: bool = False,
) -> FaceTexAblationCell:
    """Evaluate a Track B real-capture case (B1 cross-light pair, B2 Holdout-CV, B3 occlusion).

    Fails closed with ``AssetNotFoundError`` (ExitCode 20) when real staged capture files under
    ``data_dir`` are missing or corrupted unless ``allow_synthetic_fallback=True`` (and
    ``strict_real_capture=False``) is explicitly opted in for fast CI smoke runs.
    """
    t0 = time.monotonic()
    spec = stage_spec if stage_spec is not None else DEFAULT_STAGE_RECIPES["R5_cross_topo_glb"]
    effective_allow_fallback = bool(allow_synthetic_fallback) and not bool(strict_real_capture)

    resolved_paths, verify_issues = _resolve_verified_track_b_files(asset, data_dir)
    use_real_capture = resolved_paths is not None
    if not use_real_capture and not effective_allow_fallback:
        preview = "; ".join(verify_issues[:3])
        raise AssetNotFoundError(
            f"Track B real capture required for '{asset.asset_id}' (NEG-M90-03): {preview}",
            agent_fix_hint=(
                "Stage real Track B captures with 'python scripts/fetch_face_tex_bench_assets.py "
                "--track track_b --source-root <dir> --output-dir <data_dir>' and pass "
                "'--data-dir <data_dir>' (or pass allow_synthetic_fallback=True only for fast smoke)."
            ),
        )

    capture_source = "real_capture" if use_real_capture else "synthetic_fallback"
    light_flip_source = (
        "cross_view_orbit_consistency"
        if asset.tier == "tier_b2_holdout_video"
        else "dual_light_pair"
    )

    if use_real_capture:
        assert resolved_paths is not None
        template = build_canonical_head_template(
            gt_uv_space, lat_steps=22, lon_steps=30, gnm_weights_path=gnm_weights_path
        )
        _, _, uv_valid_mask = rasterize_uv_geometry(
            template.vertices, template.normals, template.faces, template.uvs, uv_resolution
        )
        if gt_uv_space == "gnm_v3":
            from synapse.recon.face_tex.gnm_model import load_gnm_head_model

            regions = load_gnm_head_model(
                gnm_weights_path, verify_sha256=True
            ).build_skin_anatomical_region_masks(uv_resolution)
        else:
            regions = build_anatomical_region_masks(gt_uv_space, uv_resolution)

        if asset.tier == "tier_b2_holdout_video":
            all_imgs = _load_real_capture_video_frames(resolved_paths, render_size, max_frames=10)
            all_views = build_face_camera_rig(
                "rig_orbit_60f_expr",
                width=render_size,
                height=render_size,
                orbit_frames=len(all_imgs),
            )
            train_idx, holdout_idx, _ = split_track_b_holdout_views(all_views, min_angle_deg=15.0)
            all_hints = [
                FrameHint(
                    yaw_deg=cam.azimuth_deg,
                    pitch_deg=cam.elevation_deg,
                    roll_deg=0.0,
                    camera_matrix=cam.k_array(),
                    extrinsics_w2c=cam.w2c_array(),
                )
                for cam in all_views
            ]
            train_imgs = [all_imgs[i] for i in train_idx]
            train_hints = [all_hints[i] for i in train_idx]
            pack, vis_drift, vis_mask_b = _run_stage_configured_reconstruction(
                train_imgs,
                train_hints,
                stage_spec=spec,
                model_lane=model_lane,
                modality="video",
                uv_resolution=uv_resolution,
                commercial_only=commercial_only,
                serving_client=serving_client,
                gnm_weights_path=gnm_weights_path,
            )
            pack, _ = _align_pack_to_target_template(
                pack, vis_mask_b, template, gnm_weights_path=gnm_weights_path
            )
            light_flip_de = _compute_b2_cross_view_albedo_consistency(
                train_imgs,
                train_hints,
                template=template,
                uv_valid_mask=uv_valid_mask,
                stage_spec=spec,
                model_lane=model_lane,
                uv_resolution=uv_resolution,
                commercial_only=commercial_only,
                serving_client=serving_client,
                gnm_weights_path=gnm_weights_path,
            )
            suite = EVAL_LIGHT_SUITES["Eval-Studio-3Point"]
            h_ssims, h_psnrs, h_de00s, h_ids = [], [], [], []
            gt_prev, pred_prev = {}, {}
            for hi in holdout_idx:
                cam = all_views[hi]
                pred_h, pred_fg, _ = render_textured_head_view(
                    template, pack, cam, suite, renderer=renderer
                )
                photo = compute_face_roi_photometric_metrics(
                    pred_h, all_imgs[hi], face_mask=pred_fg
                )
                h_ssims.append(photo["recon_ssim"])
                h_psnrs.append(photo["recon_psnr_db"])
                h_de00s.append(photo["face_roi_delta_e00"])
                id_v, _ = compute_identity_similarity(pred_h, all_imgs[hi], mask=pred_fg)
                h_ids.append(id_v)
                gt_prev[f"holdout_{cam.name}"] = all_imgs[hi]
                pred_prev[f"holdout_{cam.name}"] = pred_h
            holdout_ssim = float(np.mean(h_ssims))
            holdout_id = float(np.mean(h_ids))
            recon_psnr = float(np.mean(h_psnrs))
            roi_de = float(np.mean(h_de00s))
            in_prev = train_imgs[0]
        else:
            # B1 Cross-Lighting Pair or B3 Real Occlusion from real staged capture files
            img_paths = [
                p
                for p in resolved_paths
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".npy"}
                and "mask" not in p.stem.lower()
                and "occlusion" not in p.stem.lower()
            ]
            mask_paths = [
                p
                for p in resolved_paths
                if "mask" in p.stem.lower() or "occlusion" in p.stem.lower()
            ]
            if len(img_paths) < 2:
                raise AssetNotFoundError(
                    f"Track B asset '{asset.asset_id}' requires >=2 lighting capture images, found {len(img_paths)}.",
                    agent_fix_hint="Stage light_left.png and light_right.png under data_dir.",
                )
            left_path = next((p for p in img_paths if "left" in p.stem.lower()), img_paths[0])
            right_path = next(
                (p for p in img_paths if "right" in p.stem.lower() and p != left_path),
                img_paths[1] if img_paths[1] != left_path else img_paths[0],
            )
            img_left = _load_real_capture_image_linear(left_path, render_size)
            img_right = _load_real_capture_image_linear(right_path, render_size)
            cam_front = build_face_camera_rig(
                "rig_1v_front", width=render_size, height=render_size
            )[0]

            occl_bool: np.ndarray | None = (
                _load_real_occlusion_mask(mask_paths[0], render_size) if mask_paths else None
            )

            def _make_real_hint(img_lin: np.ndarray) -> FrameHint:
                pm: np.ndarray | None = None
                if occl_bool is not None:
                    lum = (
                        0.2126 * img_lin[..., 0]
                        + 0.7152 * img_lin[..., 1]
                        + 0.0722 * img_lin[..., 2]
                    )
                    pm = np.where(lum > 0.035, 1, 0).astype(np.uint8)
                    pm[occl_bool] = 6
                return FrameHint(
                    parsing_mask=pm,
                    yaw_deg=0.0,
                    pitch_deg=0.0,
                    roll_deg=0.0,
                    camera_matrix=cam_front.k_array(),
                    extrinsics_w2c=cam_front.w2c_array(),
                )

            hint_left = _make_real_hint(img_left)
            hint_right = _make_real_hint(img_right)
            pair_modality: FaceInputModality = "single_image"
            pack, vis_drift, vis_mask = _run_stage_configured_reconstruction(
                [img_left],
                [hint_left],
                stage_spec=spec,
                model_lane=model_lane,
                modality=pair_modality,
                uv_resolution=uv_resolution,
                commercial_only=commercial_only,
                serving_client=serving_client,
                gnm_weights_path=gnm_weights_path,
            )
            pack_r, _, _ = _run_stage_configured_reconstruction(
                [img_right],
                [hint_right],
                stage_spec=spec,
                model_lane=model_lane,
                modality=pair_modality,
                uv_resolution=uv_resolution,
                commercial_only=commercial_only,
                serving_client=serving_client,
                gnm_weights_path=gnm_weights_path,
            )
            pack, vis_mask = _align_pack_to_target_template(
                pack, vis_mask, template, gnm_weights_path=gnm_weights_path
            )
            pack_r, _ = _align_pack_to_target_template(
                pack_r, vis_mask, template, gnm_weights_path=gnm_weights_path
            )
            front_vis = (vis_mask > 0.20) & uv_valid_mask
            if not np.any(front_vis):
                front_vis = uv_valid_mask
            light_flip_de = compute_light_flip_invariance(
                pack.albedo, pack_r.albedo, skin_mask=front_vis
            )
            pred_img, pred_fg, _ = render_textured_head_view(
                template,
                pack,
                cam_front,
                EVAL_LIGHT_SUITES["Eval-Studio-3Point"],
                renderer=renderer,
            )
            photo = compute_face_roi_photometric_metrics(pred_img, img_left, face_mask=pred_fg)
            id_v, _ = compute_identity_similarity(pred_img, img_left, mask=pred_fg)
            holdout_ssim = photo["recon_ssim"]
            holdout_id = id_v
            recon_psnr = photo["recon_psnr_db"]
            roi_de = photo["face_roi_delta_e00"]
            gt_prev = {"Real-Capture-Left": img_left}
            pred_prev = {"Eval-Studio-3Point": pred_img}
            in_prev = img_left
    else:
        # Synthetic fallback (explicitly opted in for fast CI smoke when real captures are absent)
        seed = sum(ord(c) for c in asset.asset_id) + 500
        synth_subject: SynthesizedHeadGT = build_gt_facial_head(
            asset.asset_id,
            skin_profile=asset.skin_profile,
            resolution=uv_resolution,
            uv_space=gt_uv_space,
            seed=seed,
            gnm_weights_path=gnm_weights_path,
        )
        uv_valid_mask = synth_subject.uv_valid_mask
        regions = synth_subject.regions

        if asset.tier == "tier_b2_holdout_video":
            all_views = build_face_camera_rig(
                "rig_orbit_60f_expr", width=render_size, height=render_size, orbit_frames=10
            )
            train_idx, holdout_idx, _ = split_track_b_holdout_views(all_views, min_angle_deg=15.0)
            suite = EVAL_LIGHT_SUITES["Eval-Studio-3Point"]
            all_imgs, all_masks = [], []
            for cam in all_views:
                rgb, fg, _ = render_textured_head_view(
                    synth_subject.template,
                    synth_subject.gt_pack,
                    cam,
                    suite,
                    id_coeffs=synth_subject.id_coeffs,
                    renderer=renderer,
                )
                all_imgs.append(rgb)
                all_masks.append(fg)
            all_hints = build_frame_hints_from_views(synth_subject, all_views, all_masks)

            train_imgs = [all_imgs[i] for i in train_idx]
            train_hints = [all_hints[i] for i in train_idx]
            pack, vis_drift, vis_mask_b = _run_stage_configured_reconstruction(
                train_imgs,
                train_hints,
                stage_spec=spec,
                model_lane=model_lane,
                modality="video",
                uv_resolution=uv_resolution,
                commercial_only=commercial_only,
                serving_client=serving_client,
                gnm_weights_path=gnm_weights_path,
            )
            pack, _ = _align_pack_to_target_template(
                pack, vis_mask_b, synth_subject.template, gnm_weights_path=gnm_weights_path
            )

            # Holdout-CV re-render on >= 15 deg held-out frames
            h_ssims, h_psnrs, h_de00s, h_ids = [], [], [], []
            gt_prev, pred_prev = {}, {}
            for hi in holdout_idx:
                cam = all_views[hi]
                pred_h, pred_fg, _ = render_textured_head_view(
                    synth_subject.template,
                    pack,
                    cam,
                    suite,
                    id_coeffs=synth_subject.id_coeffs,
                    renderer=renderer,
                )
                mask = all_masks[hi] & pred_fg
                photo = compute_face_roi_photometric_metrics(pred_h, all_imgs[hi], face_mask=mask)
                h_ssims.append(photo["recon_ssim"])
                h_psnrs.append(photo["recon_psnr_db"])
                h_de00s.append(photo["face_roi_delta_e00"])
                id_v, _ = compute_identity_similarity(pred_h, all_imgs[hi], mask=mask)
                h_ids.append(id_v)
                gt_prev[f"holdout_{cam.name}"] = all_imgs[hi]
                pred_prev[f"holdout_{cam.name}"] = pred_h

            light_flip_de = _compute_b2_cross_view_albedo_consistency(
                train_imgs,
                train_hints,
                template=synth_subject.template,
                uv_valid_mask=uv_valid_mask,
                stage_spec=spec,
                model_lane=model_lane,
                uv_resolution=uv_resolution,
                commercial_only=commercial_only,
                serving_client=serving_client,
                gnm_weights_path=gnm_weights_path,
            )
            holdout_ssim = float(np.mean(h_ssims))
            holdout_id = float(np.mean(h_ids))
            recon_psnr = float(np.mean(h_psnrs))
            roi_de = float(np.mean(h_de00s))
            in_prev = train_imgs[0]
        else:
            # B1 Cross-Lighting Pair or B3 Real Occlusion
            bundle = render_face_benchmark_bundle(
                synth_subject,
                input_rig=asset.input_rig,
                input_lights=("Light-LeftKey", "Light-RightKey"),
                eval_lights=("Eval-Studio-3Point",),
                render_size=render_size,
                add_glasses_occluder=asset.has_glasses_occlusion,
                renderer=renderer,
            )
            pack, vis_drift, vis_mask = _run_stage_configured_reconstruction(
                bundle.input_renders_by_light["Light-LeftKey"],
                bundle.input_hints_by_light["Light-LeftKey"],
                stage_spec=spec,
                model_lane=model_lane,
                modality=asset.modality,
                uv_resolution=uv_resolution,
                commercial_only=commercial_only,
                serving_client=serving_client,
                gnm_weights_path=gnm_weights_path,
            )
            pack_r, _, _ = _run_stage_configured_reconstruction(
                bundle.input_renders_by_light["Light-RightKey"],
                bundle.input_hints_by_light["Light-RightKey"],
                stage_spec=spec,
                model_lane=model_lane,
                modality=asset.modality,
                uv_resolution=uv_resolution,
                commercial_only=commercial_only,
                serving_client=serving_client,
                gnm_weights_path=gnm_weights_path,
            )
            pack, vis_mask = _align_pack_to_target_template(
                pack, vis_mask, synth_subject.template, gnm_weights_path=gnm_weights_path
            )
            pack_r, _ = _align_pack_to_target_template(
                pack_r, vis_mask, synth_subject.template, gnm_weights_path=gnm_weights_path
            )
            front_vis = (vis_mask > 0.20) & uv_valid_mask
            light_flip_de = compute_light_flip_invariance(
                pack.albedo, pack_r.albedo, skin_mask=front_vis
            )
            # Re-render check under neutral studio light (forwarding renderer consistently!)
            cam0 = bundle.eval_views[1]
            pred_img, pred_fg, _ = render_textured_head_view(
                synth_subject.template,
                pack,
                cam0,
                EVAL_LIGHT_SUITES["Eval-Studio-3Point"],
                id_coeffs=synth_subject.id_coeffs,
                renderer=renderer,
            )
            gt_img = bundle.eval_gt_renders["Eval-Studio-3Point"][1]
            mask = bundle.eval_gt_masks["Eval-Studio-3Point"][1] & pred_fg
            photo = compute_face_roi_photometric_metrics(pred_img, gt_img, face_mask=mask)
            id_v, _ = compute_identity_similarity(pred_img, gt_img, mask=mask)
            holdout_ssim = photo["recon_ssim"]
            holdout_id = id_v
            recon_psnr = photo["recon_psnr_db"]
            roi_de = photo["face_roi_delta_e00"]
            gt_prev = {"Eval-Studio-3Point": gt_img}
            pred_prev = {"Eval-Studio-3Point": pred_img}
            in_prev = bundle.input_renders_by_light["Light-LeftKey"][0]

    tzone_m = np.clip(regions["forehead_tzone"] + regions["nose_tzone"], 0.0, 1.0)
    cheeks_m = np.clip(regions["left_cheek"] + regions["right_cheek"], 0.0, 1.0)
    phys = compute_skin_physical_plausibility(
        pack.albedo,
        pack.normal,
        pack.roughness,
        skin_mask=uv_valid_mask,
        micro_normal=pack.micro_normal,
        tzone_mask=tzone_m,
        cheek_mask=cheeks_m,
        eye_iris=pack.eye_subpack.iris_detail if pack.eye_subpack is not None else None,
    )
    qual = validate_facial_pbr_pack(
        pack, raise_on_failure=False, visible_protect_delta_e00=vis_drift
    )
    report = FaceTexMetricsReport(
        recon_psnr_db=recon_psnr,
        recon_ssim=holdout_ssim,
        face_roi_delta_e00=roi_de,
        id_cosine_sim=holdout_id,
        light_flip_albedo_delta_e00=light_flip_de,
        relight_ssim=holdout_ssim,
        specular_leak_ratio=compute_specular_leak_ratio(pack.albedo, skin_mask=uv_valid_mask),
        albedo_phys_range_pass=phys["albedo_phys_range_pass"],
        normal_unit_err=phys["normal_unit_err"],
        tzone_roughness_contrast=phys["tzone_roughness_contrast"],
        pore_psd_score=phys["pore_psd_score"],
        eye_glint_residual=compute_eye_glint_residual(
            pack.eye_subpack.iris_detail if pack.eye_subpack is not None else None
        ),
        uv_valid_coverage=float(qual.uv_valid_coverage),
        uv_seam_discontinuity_ratio=compute_uv_seam_discontinuity(
            pack.albedo, valid_mask=uv_valid_mask
        ),
        visible_protect_delta_e00=vis_drift,
        material_ir_v2_contract_pass=1.0 if qual.passed else 0.0,
        glb_attach_pass=1.0,
        holdout_cv_ssim=holdout_ssim,
        holdout_cv_id_cos=holdout_id,
        total_pipeline_sec=round(time.monotonic() - t0, 4),
    )
    compute_face_tex_pillar_scores(report)
    violations = FaceTexGatePolicy(min_relight_ssim=0.72).evaluate(report)

    return FaceTexAblationCell(
        asset_id=asset.asset_id,
        track=asset.track,
        tier=asset.tier,
        skin_profile=asset.skin_profile,
        model_lane=model_lane,
        stage_recipe=spec.recipe_id,
        report=report,
        hard_violations=violations,
        passed=len(violations) == 0,
        reconstructed_pack=pack,
        gt_eval_renders=gt_prev,
        pred_eval_renders=pred_prev,
        input_preview_rgb=in_prev,
        capture_source=capture_source,
        light_flip_source=light_flip_source,
    )


def compute_ablation_delta_matrix(
    cells: Sequence[FaceTexAblationCell],
    *,
    anchor_stage: StageRecipeId = "R0_raw_uv_bake",
) -> dict[str, Any]:
    """Build 2D ``Model Lane x Stage Recipe`` summary table with per-stage Δ relative to R0."""
    by_key: dict[tuple[str, str], list[FaceTexAblationCell]] = {}
    for c in cells:
        by_key.setdefault((c.model_lane, c.stage_recipe), []).append(c)

    key_metrics = (
        "composite_score",
        "light_flip_albedo_delta_e00",
        "relight_ssim",
        "sss_rim_backlight_ssim",
        "uv_seam_discontinuity_ratio",
        "uv_albedo_visible_delta_e00",
        "id_cosine_sim",
        "transfer_normal_err_deg",
        "fitted_silhouette_iou",
    )
    matrix: dict[str, dict[str, dict[str, Any]]] = {}
    lanes = sorted({k[0] for k in by_key})
    for lane in lanes:
        matrix[lane] = {}
        anchor_cells = by_key.get((lane, anchor_stage), [])
        anchor_means = (
            {
                m: float(np.mean([c.report.to_flat_metrics().get(m, 0.0) for c in anchor_cells]))
                for m in key_metrics
            }
            if anchor_cells
            else {}
        )

        for stage in ALL_STAGE_RECIPES:
            grp = by_key.get((lane, stage))
            if not grp:
                continue
            means = {
                m: round(float(np.mean([c.report.to_flat_metrics().get(m, 0.0) for c in grp])), 4)
                for m in key_metrics
            }
            deltas = {
                m: round(means[m] - anchor_means[m], 4) for m in key_metrics if m in anchor_means
            }
            matrix[lane][stage] = {
                "asset_count": len(grp),
                "pass_rate": round(float(np.mean([1.0 if c.passed else 0.0 for c in grp])), 4),
                "metrics": means,
                "delta_vs_anchor": deltas,
            }
    return {
        "anchor_stage": anchor_stage,
        "lanes": matrix,
    }


def evaluate_fitzpatrick_fairness_gate(
    cells: Sequence[FaceTexAblationCell],
    *,
    stage_recipe: StageRecipeId = "R5_cross_topo_glb",
    max_allowed_spread: float = 2.5,
) -> dict[str, Any]:
    """Enforce NEG-FT09 cross-Fitzpatrick-skin-tone light-flip fairness spread <= 2.5."""
    per_skin: dict[str, list[float]] = {}
    for c in cells:
        if c.stage_recipe == stage_recipe:
            per_skin.setdefault(c.skin_profile, []).append(c.report.light_flip_albedo_delta_e00)
    if not per_skin:
        for c in cells:
            per_skin.setdefault(c.skin_profile, []).append(c.report.light_flip_albedo_delta_e00)
    return compute_fitzpatrick_fairness_spread(per_skin, max_allowed_spread=max_allowed_spread)
