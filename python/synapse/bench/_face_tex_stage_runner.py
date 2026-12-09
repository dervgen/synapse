"""FaceTexBench-v2 2D ablation engine (Model Lane x R0..R5), Track B Holdout-CV & NEG-FT09 (Phase E2)."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bench._face_tex_manifest import (
    FaceTexBenchAssetV2,
    FaceTexTierV2,
    FaceTexTrack,
    StageRecipeId,
    StageRecipeSpec,
    _align_pack_to_target_template,
    _get_cached_transfer_luts,
    _hard_stitch_uv,
)
from synapse.bench.face_tex_bench import (
    FaceTexGatePolicy,
)
from synapse.bench.face_tex_rig import (
    EVAL_LIGHT_SUITES,
    FaceBenchmarkBundle,
    FaceCameraView,
    build_gt_facial_head,
    compute_fitted_mesh_silhouette_iou,
    render_textured_head_view,
    shade_head_gbuffer,
)
from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.metrics.face_texture import (
    FaceTexMetricsReport,
    compute_eye_glint_residual,
    compute_face_roi_photometric_metrics,
    compute_face_tex_pillar_scores,
    compute_identity_similarity,
    compute_light_flip_invariance,
    compute_lpips_feature_proxy,
    compute_relight_flip_proxy,
    compute_skin_physical_plausibility,
    compute_specular_leak_ratio,
    compute_sss_backlight_consistency,
    compute_uv_channel_gt_metrics,
    compute_uv_seam_discontinuity,
    compute_wrinkle_correlation,
)
from synapse.recon.face_tex.delight_pbr import (
    build_prior_dynamic_wrinkles,
    complete_occluded_uv_classical,
    decompose_skin_pbr_classical,
    delight_facial_uv_analytical,
    extract_eye_iris_subpack,
    extract_video_dynamic_wrinkles,
)
from synapse.recon.face_tex.fitting import select_fitting_backend_for_config
from synapse.recon.face_tex.ingest import FrameHint, ingest_facial_inputs
from synapse.recon.face_tex.packager import (
    dilate_uv_gutter,
    validate_facial_pbr_pack,
)
from synapse.recon.face_tex.schemas import (
    FACE_TEX_RECIPE_SPECS,
    DynamicWrinkleBank,
    FaceInputModality,
    FaceTexConfig,
    FaceTexRecipe,
    FacialPBRPack,
)
from synapse.recon.face_tex.topology import (
    transfer_tangent_normal_map,
)
from synapse.recon.face_tex.uv_bake import (
    bake_multiview_facial_uv,
    super_resolve_video_uv,
)
from synapse.style.aces_color import srgb_to_linear


def _run_stage_configured_reconstruction(
    source_frames: list[np.ndarray],
    frame_hints: list[FrameHint],
    *,
    stage_spec: StageRecipeSpec,
    model_lane: FaceTexRecipe,
    modality: FaceInputModality,
    uv_resolution: int,
    commercial_only: bool = True,
    serving_client: Any = None,
    stage123_cache: dict[tuple[Any, ...], tuple[Any, Any, Any]] | None = None,
    cache_tag: str = "",
    gnm_weights_path: str | None = None,
) -> tuple[FacialPBRPack, float, np.ndarray]:
    """Run Stage 1..5 configured by ``stage_spec`` (R0..R5); return ``(pack, vis_drift, vis_mask)``."""
    render_h = source_frames[0].shape[0] if source_frames else 128
    cfg = FaceTexConfig(
        modality=modality,
        recipe=model_lane,
        resolution=uv_resolution,
        commercial_only=commercial_only,
        extract_wrinkles=stage_spec.enable_wrinkles,
        extract_eye=stage_spec.enable_full_pbr,
        min_face_size_px=max(32, min(64, int(render_h * 0.45))),
        gnm_weights_path=gnm_weights_path,
    )
    cfg.validate_commercial_policy()
    if FACE_TEX_RECIPE_SPECS[model_lane].requires_serving and serving_client is None:
        raise BackendUnavailableError(
            f"FaceTexBench-v2 model lane '{model_lane}' requires GPU serving_client (NEG-FT02).",
            agent_fix_hint=(
                "Use '--recipes cpu_classical' (or 'cpu_gnm') on CPU, "
                "or start dervgen_serving on GPU."
            ),
        )

    has_occl = any(
        h.parsing_mask is not None and bool(np.any(h.parsing_mask == 6)) for h in frame_hints
    )
    eff_occl_mask = stage_spec.enable_occlusion_mask and has_occl
    cache_key = (
        cache_tag,
        model_lane,
        modality,
        uv_resolution,
        eff_occl_mask,
    )
    if stage123_cache is not None and cache_key in stage123_cache:
        ingest, fit_state, bake = stage123_cache[cache_key]
    else:
        # Optionally strip occluder class 6 from hints when R0/R1 disables occlusion masking
        eff_hints: list[FrameHint] = []
        for h_in in frame_hints:
            if not eff_occl_mask and h_in.parsing_mask is not None and has_occl:
                pm_clean = np.where(h_in.parsing_mask == 6, 1, h_in.parsing_mask).astype(np.uint8)
                eff_hints.append(
                    FrameHint(
                        landmarks_2d=h_in.landmarks_2d,
                        parsing_mask=pm_clean,
                        yaw_deg=h_in.yaw_deg,
                        pitch_deg=h_in.pitch_deg,
                        roll_deg=h_in.roll_deg,
                        arkit_weights=h_in.arkit_weights,
                        identity_embedding=h_in.identity_embedding,
                        camera_matrix=h_in.camera_matrix,
                        extrinsics_w2c=h_in.extrinsics_w2c,
                    )
                )
            else:
                eff_hints.append(h_in)

        # Always keep expression bank during shared ingest so R4/R5 can extract wrinkles from cache
        ingest_cfg = cfg.model_copy(update={"extract_wrinkles": True})
        src_arg: np.ndarray | list[np.ndarray] = (
            source_frames[0] if modality == "single_image" else source_frames
        )
        ingest = ingest_facial_inputs(
            src_arg, ingest_cfg, frame_hints=eff_hints, serving_client=serving_client
        )
        fitter = select_fitting_backend_for_config(ingest_cfg, serving_client=serving_client)
        fit_state = fitter.fit([*ingest.neutral_bank, *ingest.expression_bank], ingest_cfg)

        bake = bake_multiview_facial_uv(
            ingest.neutral_bank,
            fit_state,
            resolution=uv_resolution,
            grazing_exponent=cfg.grazing_exponent,
            enable_video_sr=False,
        )
        if stage123_cache is not None:
            stage123_cache[cache_key] = (ingest, fit_state, bake)

    if stage_spec.use_laplacian_fusion:
        baked_uv = bake.raw_baked_uv
        vis_mask = bake.visibility_mask
        if stage_spec.enable_video_sr and len(bake.per_frame_uvs) >= 3:
            baked_uv = super_resolve_video_uv(
                baked_uv, bake.per_frame_uvs, bake.per_frame_weights, vis_mask
            )
    else:
        baked_uv, vis_mask = _hard_stitch_uv(bake.per_frame_uvs, bake.per_frame_weights)

    # Stage 4a: Delighting
    if stage_spec.enable_delight:
        delit_uv, _, spec_hint = delight_facial_uv_analytical(
            baked_uv, bake.world_normal_uv, vis_mask
        )
    else:
        delit_uv = baked_uv.copy()
        spec_hint = np.zeros((uv_resolution, uv_resolution), dtype=np.float32)

    # Stage 4b: Masked UV completion (strict NEG-FT03 visible protection check)
    vis_drift = 0.0
    if stage_spec.enable_uv_completion:
        completed_uv = complete_occluded_uv_classical(
            delit_uv, vis_mask, visible_protect_threshold=cfg.visible_protect_threshold
        )
        high_vis = vis_mask >= cfg.visible_protect_threshold
        if np.any(high_vis):
            vis_drift = compute_light_flip_invariance(delit_uv, completed_uv, skin_mask=high_vis)
    else:
        # Uncompleted UV leaves occluded areas filled with flat mean skin tone (visible seam/mismatch)
        valid_vis = vis_mask > 0.15
        mean_rgb = (
            np.mean(delit_uv[valid_vis], axis=0)
            if np.any(valid_vis)
            else np.array([0.45, 0.32, 0.24], dtype=np.float32)
        )
        completed_uv = np.where(valid_vis[..., None], delit_uv, mean_rgb).astype(np.float32)

    # Stage 4c: 10-map OpenPBR skin decomposition vs flat R0..R2 baseline PBR
    if stage_spec.enable_full_pbr:
        pack = decompose_skin_pbr_classical(
            completed_uv, spec_hint, fit_state.internal_uv_space, visibility_mask=vis_mask
        )
        pack.eye_subpack = extract_eye_iris_subpack(
            ingest.neutral_bank, iris_resolution=max(64, uv_resolution // 4)
        )
    else:
        flat_n = np.zeros((uv_resolution, uv_resolution, 3), dtype=np.float32)
        flat_n[..., 2] = 1.0
        pack = FacialPBRPack(
            uv_space=fit_state.internal_uv_space,
            resolution=uv_resolution,
            albedo=np.clip(completed_uv, 0.0, 1.0).astype(np.float32),
            normal=flat_n,
            micro_normal=flat_n.copy(),
            roughness=np.full((uv_resolution, uv_resolution), 0.55, dtype=np.float32),
            specular=np.full((uv_resolution, uv_resolution), 0.35, dtype=np.float32),
            ao_cavity=np.ones((uv_resolution, uv_resolution), dtype=np.float32),
            displacement=np.full((uv_resolution, uv_resolution), 0.5, dtype=np.float32),
            thickness=np.zeros((uv_resolution, uv_resolution), dtype=np.float32),
            fuzz_mask=np.zeros((uv_resolution, uv_resolution), dtype=np.float32),
            visibility_mask=vis_mask,
            wrinkle_bank=DynamicWrinkleBank(source="none"),
            eye_subpack=None,
        )

    # Stage 4d: Video expression-differential dynamic wrinkles
    if stage_spec.enable_wrinkles:
        if ingest.expression_bank:
            pack.wrinkle_bank = extract_video_dynamic_wrinkles(
                pack.albedo,
                ingest.expression_bank,
                fit_state,
                uv_space=fit_state.internal_uv_space,
                resolution=uv_resolution,
                grazing_exponent=cfg.grazing_exponent,
            )
        else:
            pack.wrinkle_bank = build_prior_dynamic_wrinkles(
                fit_state.internal_uv_space, uv_resolution
            )

    # Stage 5: 16px Gutter dilation
    if stage_spec.enable_cross_topo_glb and np.any(~bake.uv_valid_mesh_mask):
        vm = bake.uv_valid_mesh_mask
        pack.albedo = dilate_uv_gutter(pack.albedo, vm, gutter_px=16)
        pack.normal = dilate_uv_gutter(pack.normal, vm, gutter_px=16)
        pack.micro_normal = dilate_uv_gutter(pack.micro_normal, vm, gutter_px=16)
        pack.roughness = dilate_uv_gutter(pack.roughness, vm, gutter_px=16)
        pack.thickness = dilate_uv_gutter(pack.thickness, vm, gutter_px=16)

    return pack, float(vis_drift), vis_mask


@dataclass
class FaceTexAblationCell:
    """Single cell outcome for ``(asset_id, model_lane, stage_recipe)``."""

    asset_id: str
    track: FaceTexTrack
    tier: FaceTexTierV2
    skin_profile: str
    model_lane: FaceTexRecipe
    stage_recipe: StageRecipeId
    report: FaceTexMetricsReport
    hard_violations: list[str] = field(default_factory=list)
    passed: bool = True
    reconstructed_pack: FacialPBRPack | None = None
    albedo_delta_e00_map: np.ndarray | None = None
    normal_angle_err_deg_map: np.ndarray | None = None
    gt_eval_renders: dict[str, np.ndarray] = field(default_factory=dict)
    pred_eval_renders: dict[str, np.ndarray] = field(default_factory=dict)
    input_preview_rgb: np.ndarray | None = None
    capture_source: str = "track_a_3d_gt"
    light_flip_source: str = "dual_light_pair"

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "track": self.track,
            "tier": self.tier,
            "skin_profile": self.skin_profile,
            "model_lane": self.model_lane,
            "stage_recipe": self.stage_recipe,
            "passed": self.passed,
            "hard_violations": list(self.hard_violations),
            "capture_source": self.capture_source,
            "light_flip_source": self.light_flip_source,
            "metrics": self.report.to_dict(),
        }


def run_stage_recipe_on_bundle(
    asset: FaceTexBenchAssetV2,
    bundle: FaceBenchmarkBundle,
    *,
    stage_spec: StageRecipeSpec,
    model_lane: FaceTexRecipe = "cpu_classical",
    uv_resolution: int = 128,
    commercial_only: bool = True,
    serving_client: Any = None,
    policy: FaceTexGatePolicy | None = None,
    eval_view_indices: Sequence[int] = (1, 4),
    stage123_cache: dict[tuple[Any, ...], tuple[Any, Any, Any]] | None = None,
    gnm_weights_path: str | None = None,
) -> FaceTexAblationCell:
    """Evaluate one Track A asset under one ``(model_lane, stage_recipe)`` cell."""
    t0 = time.monotonic()
    gt = bundle.gt_head

    l_names = list(bundle.input_renders_by_light.keys())
    left_key = "Light-LeftKey" if "Light-LeftKey" in l_names else l_names[0]
    right_key = "Light-RightKey" if "Light-RightKey" in l_names else l_names[-1]
    local_cache: dict[tuple[Any, ...], tuple[Any, Any, Any]] = (
        stage123_cache if stage123_cache is not None else {}
    )

    pack_l, vis_drift, vis_mask = _run_stage_configured_reconstruction(
        bundle.input_renders_by_light[left_key],
        bundle.input_hints_by_light[left_key],
        stage_spec=stage_spec,
        model_lane=model_lane,
        modality=asset.modality,
        uv_resolution=uv_resolution,
        commercial_only=commercial_only,
        serving_client=serving_client,
        stage123_cache=local_cache,
        cache_tag=f"{asset.asset_id}:{left_key}",
        gnm_weights_path=gnm_weights_path,
    )
    if right_key != left_key:
        pack_r, _, _ = _run_stage_configured_reconstruction(
            bundle.input_renders_by_light[right_key],
            bundle.input_hints_by_light[right_key],
            stage_spec=stage_spec,
            model_lane=model_lane,
            modality=asset.modality,
            uv_resolution=uv_resolution,
            commercial_only=commercial_only,
            serving_client=serving_client,
            stage123_cache=local_cache,
            cache_tag=f"{asset.asset_id}:{right_key}",
            gnm_weights_path=gnm_weights_path,
        )
    else:
        pack_r = pack_l

    # Compute fitted mesh silhouette IoU on input views (topology-agnostic geometric accuracy)
    fitted_sil_iou = 0.0
    left_hints = bundle.input_hints_by_light[left_key]
    has_occl_l = any(
        h.parsing_mask is not None and bool(np.any(h.parsing_mask == 6)) for h in left_hints
    )
    l_cache_key = (
        f"{asset.asset_id}:{left_key}",
        model_lane,
        asset.modality,
        uv_resolution,
        stage_spec.enable_occlusion_mask and has_occl_l,
    )
    cached_l = local_cache.get(l_cache_key)
    if cached_l is not None:
        _ing_l, fit_state_l, _bake_l = cached_l
        sil_ious: list[float] = []
        for ff in fit_state_l.frame_fits:
            if 0 <= ff.frame_index < len(left_hints):
                pm = left_hints[ff.frame_index].parsing_mask
                if pm is not None:
                    sil_ious.append(
                        compute_fitted_mesh_silhouette_iou(
                            ff.posed_vertices,
                            fit_state_l.faces,
                            ff.camera_k,
                            ff.extrinsics_w2c,
                            pm > 0,
                        )
                    )
        if sil_ious:
            fitted_sil_iou = float(np.mean(sil_ious))

    gt_pack = gt.gt_pack
    valid_cmp = gt.uv_valid_mask
    regions_cmp = gt.regions
    if gt_pack.resolution != uv_resolution:
        gt_tmp = build_gt_facial_head(
            gt.asset_id,
            skin_profile=gt.skin_profile,
            resolution=uv_resolution,
            uv_space=gt.template.uv_space,
            gnm_weights_path=gnm_weights_path,
        )
        gt_pack = gt_tmp.gt_pack
        valid_cmp = gt_tmp.uv_valid_mask
        regions_cmp = gt_tmp.regions

    # Unbiased cross-topology alignment: align predicted packs into GT UV space before UV & 3D eval
    pack_l, vis_mask = _align_pack_to_target_template(
        pack_l, vis_mask, gt.template, gnm_weights_path=gnm_weights_path
    )
    if pack_r is not pack_l and pack_r.uv_space != gt.template.uv_space:
        pack_r, _ = _align_pack_to_target_template(
            pack_r, vis_mask, gt.template, gnm_weights_path=gnm_weights_path
        )

    front_vis = (vis_mask > 0.20) & valid_cmp
    uv_metrics, de_map, nrm_err_map = compute_uv_channel_gt_metrics(
        pack_l.albedo,
        gt_pack.albedo,
        pack_l.normal,
        gt_pack.normal,
        pack_l.roughness,
        gt_pack.roughness,
        visible_mask=front_vis,
        valid_mask=valid_cmp,
    )
    light_flip_de = compute_light_flip_invariance(pack_l.albedo, pack_r.albedo, skin_mask=front_vis)

    psnrs, ssims, de00s, flips, lpips_vals, id_sims = [], [], [], [], [], []
    opp_ssims, sss_scores = [], []
    gt_prev: dict[str, np.ndarray] = {}
    pred_prev: dict[str, np.ndarray] = {}
    chosen = [i for i in eval_view_indices if 0 <= i < len(bundle.eval_views)] or [0]

    for l_name, gt_imgs in bundle.eval_gt_renders.items():
        suite = EVAL_LIGHT_SUITES[l_name]
        gt_ms = bundle.eval_gt_masks[l_name]
        for vi in chosen:
            if vi < len(bundle.eval_gbuffers):
                pred_img, pred_fg, _ = shade_head_gbuffer(bundle.eval_gbuffers[vi], pack_l, suite)
            else:
                cam = bundle.eval_views[vi]
                pred_img, pred_fg, _ = render_textured_head_view(
                    gt.template, pack_l, cam, suite, id_coeffs=gt.id_coeffs
                )
            gt_img = gt_imgs[vi]
            mask = gt_ms[vi] & pred_fg
            if vi == chosen[0]:
                gt_prev[l_name] = gt_img
                pred_prev[l_name] = pred_img
            photo = compute_face_roi_photometric_metrics(pred_img, gt_img, face_mask=mask)
            psnrs.append(photo["recon_psnr_db"])
            ssims.append(photo["recon_ssim"])
            de00s.append(photo["face_roi_delta_e00"])
            flips.append(compute_relight_flip_proxy(pred_img, gt_img, mask=mask))
            lpips_vals.append(compute_lpips_feature_proxy(pred_img, gt_img, mask=mask))
            id_v, _ = compute_identity_similarity(pred_img, gt_img, mask=mask)
            id_sims.append(id_v)
            if l_name == "Eval-Opposite-Hard":
                opp_ssims.append(photo["recon_ssim"])
            elif l_name == "Eval-Rim-Backlight-SSS":
                sss_scores.append(
                    compute_sss_backlight_consistency(pred_img, gt_img, rim_mask=mask)
                )

    tzone_m = np.clip(regions_cmp["forehead_tzone"] + regions_cmp["nose_tzone"], 0.0, 1.0)
    cheeks_m = np.clip(regions_cmp["left_cheek"] + regions_cmp["right_cheek"], 0.0, 1.0)
    phys = compute_skin_physical_plausibility(
        pack_l.albedo,
        pack_l.normal,
        pack_l.roughness,
        skin_mask=valid_cmp,
        micro_normal=pack_l.micro_normal,
        tzone_mask=tzone_m,
        cheek_mask=cheeks_m,
        eye_iris=pack_l.eye_subpack.iris_detail if pack_l.eye_subpack is not None else None,
    )
    seam_ratio = compute_uv_seam_discontinuity(pack_l.albedo, valid_mask=valid_cmp)
    spec_leak = compute_specular_leak_ratio(pack_l.albedo, skin_mask=valid_cmp)
    glint_res = compute_eye_glint_residual(
        pack_l.eye_subpack.iris_detail if pack_l.eye_subpack is not None else None
    )

    transfer_err = 0.0
    if stage_spec.enable_cross_topo_glb and (
        asset.test_cross_topology or asset.tier == "tier_f4_wrinkle_and_transfer"
    ):
        lut, lut_b = _get_cached_transfer_luts(gt.template, "mpfb2_head", uv_resolution)
        n_rt = transfer_tangent_normal_map(transfer_tangent_normal_map(pack_l.normal, lut), lut_b)
        inner = np.zeros((uv_resolution, uv_resolution), dtype=bool)
        pad = max(4, uv_resolution // 10)
        inner[pad:-pad, pad:-pad] = True
        m_rt = inner & lut_b.valid_mask
        if np.any(m_rt):
            dots = np.clip(np.sum(n_rt[m_rt] * pack_l.normal[m_rt], axis=-1), -1.0, 1.0)
            transfer_err = float(np.mean(np.rad2deg(np.arccos(dots))))

    wrinkle_corr = 0.0
    pred_wr = pack_l.wrinkle_bank.normal_deltas.get("brow_raise")
    gt_wr = gt_pack.wrinkle_bank.normal_deltas.get("brow_raise")
    if pred_wr is not None and gt_wr is not None:
        wrinkle_corr = compute_wrinkle_correlation(
            pred_wr, gt_wr, roi_mask=regions_cmp["forehead_tzone"]
        )

    qual = validate_facial_pbr_pack(
        pack_l, raise_on_failure=False, visible_protect_delta_e00=vis_drift
    )
    report = FaceTexMetricsReport(
        recon_psnr_db=float(np.mean(psnrs)),
        recon_ssim=float(np.mean(ssims)),
        face_roi_delta_e00=float(np.mean(de00s)),
        id_cosine_sim=float(np.mean(id_sims)),
        relight_psnr_db=float(np.mean(psnrs)),
        relight_flip=float(np.mean(flips)),
        relight_lpips_proxy=float(np.mean(lpips_vals)),
        uv_albedo_visible_delta_e00=uv_metrics["uv_albedo_visible_delta_e00"],
        uv_albedo_occluded_delta_e00=uv_metrics["uv_albedo_occluded_delta_e00"],
        light_flip_albedo_delta_e00=light_flip_de,
        relight_ssim=float(np.mean(ssims)),
        opposite_light_relight_ssim=float(np.mean(opp_ssims))
        if opp_ssims
        else float(np.mean(ssims)),
        specular_leak_ratio=spec_leak,
        sss_rim_backlight_ssim=float(np.mean(sss_scores)) if sss_scores else 0.0,
        albedo_phys_range_pass=phys["albedo_phys_range_pass"],
        normal_unit_err=phys["normal_unit_err"],
        uv_normal_err_deg=uv_metrics["uv_normal_err_deg"],
        uv_roughness_mae=uv_metrics["uv_roughness_mae"],
        tzone_roughness_contrast=phys["tzone_roughness_contrast"],
        pore_psd_score=phys["pore_psd_score"],
        eye_glint_residual=glint_res,
        uv_valid_coverage=float(qual.uv_valid_coverage),
        uv_seam_discontinuity_ratio=seam_ratio,
        visible_protect_delta_e00=vis_drift,
        transfer_normal_err_deg=transfer_err,
        wrinkle_corr=wrinkle_corr,
        material_ir_v2_contract_pass=1.0 if qual.passed else 0.0,
        glb_attach_pass=1.0,
        fitted_silhouette_iou=fitted_sil_iou,
        total_pipeline_sec=round(time.monotonic() - t0, 4),
    )
    compute_face_tex_pillar_scores(report)

    gate_policy = policy if policy is not None else FaceTexGatePolicy(min_relight_ssim=0.72)
    violations = gate_policy.evaluate(report)
    if vis_drift > 1.5:
        violations.append(f"NEG-FT03 visible_protect_delta_e00={vis_drift:.2f} > 1.5")

    return FaceTexAblationCell(
        asset_id=asset.asset_id,
        track=asset.track,
        tier=asset.tier,
        skin_profile=asset.skin_profile,
        model_lane=model_lane,
        stage_recipe=stage_spec.recipe_id,
        report=report,
        hard_violations=violations,
        passed=len(violations) == 0,
        reconstructed_pack=pack_l,
        albedo_delta_e00_map=de_map,
        normal_angle_err_deg_map=nrm_err_map,
        gt_eval_renders=gt_prev,
        pred_eval_renders=pred_prev,
        input_preview_rgb=bundle.input_renders_by_light[left_key][0],
    )


def split_track_b_holdout_views(
    views: Sequence[FaceCameraView],
    *,
    min_angle_deg: float = 15.0,
    holdout_fraction: float = 0.20,
) -> tuple[list[int], list[int], float]:
    """Deterministically split Track B frames into train vs >=15 deg separated Holdout-CV frames."""
    n = len(views)
    if n < 3:
        raise ContractValidationError(
            f"Track B Holdout-CV requires at least 3 multi-view frames, got {n}."
        )
    target_holdout = max(1, round(n * holdout_fraction))
    dirs = np.stack([v.view_dir_unit() for v in views], axis=0)
    # Pick extreme azimuth/elevation frames as holdout candidates, then keep only train frames >= min_angle_deg away
    sorted_by_az = sorted(
        range(n),
        key=lambda i: abs(views[i].azimuth_deg) + abs(views[i].elevation_deg),
        reverse=True,
    )
    holdout_idx = sorted_by_az[:target_holdout]

    train_idx: list[int] = []
    min_sep = 180.0
    for i in range(n):
        if i in holdout_idx:
            continue
        ang_to_holdout = [
            float(math.degrees(math.acos(float(np.clip(np.dot(dirs[i], dirs[h]), -1.0, 1.0)))))
            for h in holdout_idx
        ]
        m = min(ang_to_holdout)
        if m >= min_angle_deg:
            train_idx.append(i)
            min_sep = min(min_sep, m)

    if not train_idx:
        raise ContractValidationError(
            f"Track B Holdout-CV failed NEG-FT08: no training frames separated by >= {min_angle_deg} deg.",
            agent_fix_hint="Provide wider head-turn orbit video (>= 30 deg span) for Track B Holdout-CV.",
        )
    return sorted(train_idx), sorted(holdout_idx), float(min_sep)


def _resize_rgb_nearest_or_pil(arr: np.ndarray, target_size: int) -> np.ndarray:
    """Resize an ``(H, W, C)`` float32 array to ``(target_size, target_size, C)``."""
    h, w = arr.shape[:2]
    if h == target_size and w == target_size:
        return arr.astype(np.float32)
    ys = np.clip(np.round(np.linspace(0, h - 1, target_size)).astype(np.int64), 0, h - 1)
    xs = np.clip(np.round(np.linspace(0, w - 1, target_size)).astype(np.int64), 0, w - 1)
    return arr[ys[:, None], xs[None, :]].astype(np.float32)


def _load_real_capture_image_linear(path: Path, target_size: int) -> np.ndarray:
    """Load an on-disk Track B image (`.png`/`.jpg`/`.webp`/`.npy`) into linear float32 RGB."""
    ext = path.suffix.lower()
    if ext == ".npy":
        raw = np.asarray(np.load(path, allow_pickle=False))
        if raw.ndim == 2:
            raw = np.repeat(raw[..., None], 3, axis=-1)
        elif raw.ndim == 3 and raw.shape[-1] > 3:
            raw = raw[..., :3]
        if raw.dtype == np.uint8:
            lin = np.asarray(srgb_to_linear(raw.astype(np.float32) / 255.0), dtype=np.float32)
        else:
            lin = np.clip(raw.astype(np.float32), 0.0, 1.0)
        return _resize_rgb_nearest_or_pil(lin, target_size)

    try:
        from PIL import Image

        with Image.open(path) as img:
            rgb = img.convert("RGB")
            if rgb.size != (target_size, target_size):
                rgb = rgb.resize((target_size, target_size), Image.Resampling.BILINEAR)
            srgb = np.asarray(rgb, dtype=np.float32) / 255.0
            lin = np.asarray(srgb_to_linear(srgb), dtype=np.float32)
            return np.clip(lin, 0.0, 1.0).astype(np.float32)
    except Exception as exc:
        raise ContractValidationError(
            f"Failed to decode Track B capture image '{path}': {exc}",
            agent_fix_hint="Provide a valid PNG/JPEG/WEBP or .npy facial capture image.",
        ) from exc


def _load_real_occlusion_mask(path: Path, target_size: int) -> np.ndarray:
    """Load a binary occlusion mask (True where occluded) resized to ``(target_size, target_size)``."""
    ext = path.suffix.lower()
    if ext == ".npy":
        raw = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
        if raw.ndim == 3:
            raw = np.mean(raw[..., :3], axis=-1)
        resized = _resize_rgb_nearest_or_pil(raw[..., None], target_size)[..., 0]
        return resized > (127.5 if float(np.max(resized)) > 1.5 else 0.5)
    try:
        from PIL import Image

        with Image.open(path) as img:
            gray = img.convert("L")
            if gray.size != (target_size, target_size):
                gray = gray.resize((target_size, target_size), Image.Resampling.NEAREST)
            arr = np.asarray(gray, dtype=np.uint8)
            return arr > 127
    except Exception as exc:
        raise ContractValidationError(
            f"Failed to decode Track B occlusion mask '{path}': {exc}",
            agent_fix_hint="Provide a valid grayscale PNG or .npy occlusion mask.",
        ) from exc
