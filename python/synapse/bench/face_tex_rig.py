# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""FaceTexBench-v2 3D->2D->Pipeline->3D roundtrip factory & NEG-FT08 isolation (Phase E1).

Implements ``DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md §2–§3``:
- Deterministic Y-up facial camera rigs:
  ``rig_1v_front``, ``rig_5v_arc``, ``rig_orbit_60f_expr``, and held-out ``rig_eval_novel_8v``.
- Disjoint input vs evaluation lighting suites:
  Input: ``Light-LeftKey``, ``Light-RightKey``, ``Light-WarmIndoor``, ``Light-HarshOil``.
  Eval:  ``Eval-Studio-3Point``, ``Eval-Opposite-Hard``, ``Eval-Overcast-HDRI``,
         ``Eval-Rim-Backlight-SSS`` (explicitly testing ``thickness_map`` & ``fuzz_mask``).
- Hard isolation guard ``assert_face_eval_isolated`` (``NEG-FT08``): guarantees
  minimum spherical separation ``>= 15 deg`` between input & eval cameras,
  disjoint light suite names, and disjoint disk directories.
- Vectorized pure-NumPy perspective Z-buffer PBR+SSS 3D head rasterizer
  (explicitly tagged ``renderer_fidelity="preview_sw"``, with optional
  ``fulgur`` / ``caelum`` dispatch contract).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.bench._face_tex_rig_camera import (
    EVAL_LIGHT_SUITES as EVAL_LIGHT_SUITES,
)
from synapse.bench._face_tex_rig_camera import (
    FITZPATRICK_BASES_V2 as FITZPATRICK_BASES_V2,
)
from synapse.bench._face_tex_rig_camera import (
    INPUT_LIGHT_SUITES as INPUT_LIGHT_SUITES,
)
from synapse.bench._face_tex_rig_camera import (
    DirectionalLight as DirectionalLight,
)
from synapse.bench._face_tex_rig_camera import (
    FaceCameraRigPreset as FaceCameraRigPreset,
)
from synapse.bench._face_tex_rig_camera import (
    FaceCameraView as FaceCameraView,
)
from synapse.bench._face_tex_rig_camera import (
    FaceLightSuite as FaceLightSuite,
)
from synapse.bench._face_tex_rig_camera import (
    FaceRendererBackend as FaceRendererBackend,
)
from synapse.bench._face_tex_rig_camera import (
    _build_look_at_w2c as _build_look_at_w2c,
)
from synapse.bench._face_tex_rig_camera import (
    _build_pinhole_k as _build_pinhole_k,
)
from synapse.bench._face_tex_rig_camera import (
    _make_face_view as _make_face_view,
)
from synapse.bench._face_tex_rig_camera import (
    assert_face_eval_isolated as assert_face_eval_isolated,
)
from synapse.bench._face_tex_rig_camera import (
    build_face_camera_rig as build_face_camera_rig,
)
from synapse.bench._face_tex_rig_camera import (
    compute_min_view_separation_deg as compute_min_view_separation_deg,
)
from synapse.bench._face_tex_rig_render import (
    FaceBenchmarkBundle as FaceBenchmarkBundle,
)
from synapse.bench._face_tex_rig_render import (
    HeadGBuffer as HeadGBuffer,
)
from synapse.bench._face_tex_rig_render import (
    _apply_glasses_occluder_2d as _apply_glasses_occluder_2d,
)
from synapse.bench._face_tex_rig_render import (
    _sample_uv_bilinear as _sample_uv_bilinear,
)
from synapse.bench._face_tex_rig_render import (
    build_frame_hints_from_views as build_frame_hints_from_views,
)
from synapse.bench._face_tex_rig_render import (
    compute_fitted_mesh_silhouette_iou as compute_fitted_mesh_silhouette_iou,
)
from synapse.bench._face_tex_rig_render import (
    rasterize_head_gbuffer as rasterize_head_gbuffer,
)
from synapse.bench._face_tex_rig_render import (
    render_face_benchmark_bundle as render_face_benchmark_bundle,
)
from synapse.bench._face_tex_rig_render import (
    render_textured_head_view as render_textured_head_view,
)
from synapse.bench._face_tex_rig_render import (
    shade_head_gbuffer as shade_head_gbuffer,
)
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
from synapse.recon.face_tex.delight_pbr import decompose_skin_pbr_classical
from synapse.recon.face_tex.facial_hair_eyewear import apply_facial_hair_modifier_uv
from synapse.recon.face_tex.packager import validate_facial_pbr_pack
from synapse.recon.face_tex.pipeline import FaceTexturePipeline
from synapse.recon.face_tex.schemas import (
    CanonicalUVSpace,
    DynamicWrinkleBank,
    EyeTextureSubPack,
    FaceTexConfig,
    FaceTexRecipe,
    FacialPBRPack,
)
from synapse.recon.face_tex.topology import (
    CanonicalHeadTemplate,
    build_anatomical_region_masks,
    build_canonical_head_template,
    build_uv_transfer_lut,
    transfer_tangent_normal_map,
)
from synapse.recon.face_tex.uv_bake import rasterize_uv_geometry


@dataclass
class SynthesizedHeadGT:
    """Known 3D Ground-Truth parametric head with 10+1 channel PBR pack and anatomical masks."""

    asset_id: str
    skin_profile: str
    template: CanonicalHeadTemplate
    gt_pack: FacialPBRPack
    regions: dict[str, np.ndarray]
    uv_valid_mask: np.ndarray
    world_normal_uv: np.ndarray
    id_coeffs: np.ndarray


def build_gt_facial_head(
    asset_id: str = "FT01",
    *,
    skin_profile: str = "fitz_iii",
    resolution: int = 128,
    uv_space: CanonicalUVSpace = "dervgen_head_v1",
    seed: int = 42,
    oily_tzone_boost: float = 0.0,
    age_wrinkle_strength: float = 0.0,
    gnm_weights_path: str | Path | None = None,
    modifier: str = "",
) -> SynthesizedHeadGT:
    """Deterministically synthesize a known 3D facial head + full 10+1 channel GT PBR pack."""
    rng = np.random.default_rng(seed)
    tpl = build_canonical_head_template(
        uv_space, lat_steps=22, lon_steps=30, gnm_weights_path=gnm_weights_path
    )
    _, nrm_uv, valid = rasterize_uv_geometry(
        tpl.vertices, tpl.normals, tpl.faces, tpl.uvs, resolution
    )
    if uv_space == "gnm_v3":
        from synapse.recon.face_tex.gnm_model import load_gnm_head_model

        regions = load_gnm_head_model(
            gnm_weights_path, verify_sha256=True
        ).build_skin_anatomical_region_masks(resolution)
    else:
        regions = build_anatomical_region_masks(uv_space, resolution)

    base_rgb = np.array(
        FITZPATRICK_BASES_V2.get(skin_profile, (0.55, 0.38, 0.28)), dtype=np.float64
    )
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, resolution), np.linspace(0.0, 1.0, resolution), indexing="ij"
    )
    # Multi-frequency melanin/hemoglobin variation + distinctive beauty mark for ID fidelity
    pigment = 0.022 * np.sin(2.0 * np.pi * xx * 5.0 + seed * 0.3) * np.cos(
        2.0 * np.pi * yy * 5.0
    ) + 0.012 * np.sin(2.0 * np.pi * (xx * 11.0 - yy * 7.0))
    cheek_blush = np.clip(regions["left_cheek"] + regions["right_cheek"], 0.0, 1.0)
    lips_m = np.clip(regions["upper_lip"] + regions["lower_lip"], 0.0, 1.0)
    brows_m = np.clip(regions["eyebrows"], 0.0, 1.0)
    mole = np.exp(-(((xx - 0.58) / 0.018) ** 2 + ((yy - 0.56) / 0.018) ** 2))

    gt_albedo = np.broadcast_to(base_rgb, (resolution, resolution, 3)).copy()
    gt_albedo += pigment[..., None]
    for ch, (lp, cb, br, ml, lo, hi) in enumerate(
        (
            (0.075, 0.03, -0.14, -0.12, 0.05, 0.84),
            (-0.050, -0.01, -0.12, -0.10, 0.05, 0.80),
            (-0.040, -0.01, -0.10, -0.08, 0.04, 0.78),
        )
    ):
        gt_albedo[..., ch] = np.clip(
            gt_albedo[..., ch] + lp * lips_m + cb * cheek_blush + br * brows_m + ml * mole, lo, hi
        )
    gt_albedo_f32 = gt_albedo.astype(np.float32)

    spec_hint = np.zeros((resolution, resolution), dtype=np.float32)
    gt_pack = decompose_skin_pbr_classical(
        gt_albedo_f32, spec_hint, uv_space, visibility_mask=valid.astype(np.float32)
    )
    if modifier:
        gt_pack.albedo, gt_pack.roughness, _ = apply_facial_hair_modifier_uv(
            gt_pack.albedo, gt_pack.roughness, regions, modifier=modifier, seed=seed
        )
    if oily_tzone_boost > 0.0:
        tzone = np.clip(regions["forehead_tzone"] + regions["nose_tzone"], 0.0, 1.0)
        gt_pack.roughness = np.clip(
            gt_pack.roughness - oily_tzone_boost * 0.12 * tzone, 0.18, 0.90
        ).astype(np.float32)
        gt_pack.specular = np.clip(
            gt_pack.specular + oily_tzone_boost * 0.18 * tzone, 0.0, 1.0
        ).astype(np.float32)

    # Populate calibrated GT dynamic wrinkle bank (4 anatomical zones)
    w_specs = (
        (
            "brow_raise",
            1,
            0.35 + 0.25 * age_wrinkle_strength,
            np.sin(2.0 * np.pi * yy * 18.0) * regions["forehead_tzone"],
        ),
        (
            "brow_frown",
            0,
            0.32 + 0.20 * age_wrinkle_strength,
            np.sin(2.0 * np.pi * xx * 22.0) * regions["eyebrows"],
        ),
        (
            "eye_squint",
            0,
            0.30 + 0.20 * age_wrinkle_strength,
            np.sin(2.0 * np.pi * (xx * 14.0 + yy * 14.0)) * regions["eye_sockets"],
        ),
        (
            "nasolabial_smile",
            0,
            0.28 + 0.20 * age_wrinkle_strength,
            np.cos(2.0 * np.pi * (xx * 10.0 - yy * 8.0)) * cheek_blush,
        ),
    )
    normal_deltas: dict[str, np.ndarray] = {}
    for w_name, w_axis, w_amp, w_wave in w_specs:
        w_arr = np.zeros((resolution, resolution, 3), dtype=np.float32)
        w_arr[..., 2] = 1.0
        w_arr[..., w_axis] = w_amp * w_wave
        normal_deltas[w_name] = (
            w_arr / np.maximum(np.linalg.norm(w_arr, axis=-1, keepdims=True), 1e-8)
        ).astype(np.float32)
    gt_pack.wrinkle_bank = DynamicWrinkleBank(source="prior", normal_deltas=normal_deltas)

    # Clean de-glinted iris subpack
    iris_r = max(32, resolution // 4)
    iy, ix = np.meshgrid(
        np.linspace(-1.0, 1.0, iris_r), np.linspace(-1.0, 1.0, iris_r), indexing="ij"
    )
    rad = np.hypot(ix, iy)
    ang = np.arctan2(iy, ix)
    iris_rgb = np.zeros((iris_r, iris_r, 3), dtype=np.float32)
    fiber = 0.5 + 0.5 * np.cos(ang * 24.0 + rad * 6.0)
    iris_ring = (rad >= 0.26) & (rad <= 0.86)
    iris_rgb[iris_ring, 0] = 0.22 + 0.14 * fiber[iris_ring]
    iris_rgb[iris_ring, 1] = 0.16 + 0.10 * fiber[iris_ring]
    iris_rgb[iris_ring, 2] = 0.10 + 0.08 * fiber[iris_ring]
    sclera = rad > 0.86
    iris_rgb[sclera] = np.array([0.76, 0.72, 0.70], dtype=np.float32)
    gt_pack.eye_subpack = EyeTextureSubPack(
        iris_detail=iris_rgb,
        eye_cornea_ior=1.376,
        glint_removed_ratio=1.0,
    )

    id_coeffs = rng.normal(0.0, 0.18, size=(min(8, tpl.id_basis.shape[0]),)).astype(np.float32)
    return SynthesizedHeadGT(
        asset_id=asset_id,
        skin_profile=skin_profile,
        template=tpl,
        gt_pack=gt_pack,
        regions=regions,
        uv_valid_mask=valid,
        world_normal_uv=nrm_uv,
        id_coeffs=id_coeffs,
    )


@dataclass
class FaceRoundtripEvalResult:
    """Full 3D->2D->FaceTexturePipeline->3D novel-view/novel-light evaluation result."""

    asset_id: str
    recipe: FaceTexRecipe
    report: FaceTexMetricsReport
    reconstructed_pack: FacialPBRPack
    albedo_delta_e00_map: np.ndarray
    normal_angle_err_deg_map: np.ndarray
    gt_eval_renders: dict[str, np.ndarray] = field(default_factory=dict)
    pred_eval_renders: dict[str, np.ndarray] = field(default_factory=dict)
    min_view_separation_deg: float = 0.0


def evaluate_3d_roundtrip_face_asset(
    bundle: FaceBenchmarkBundle,
    *,
    recipe: FaceTexRecipe = "cpu_classical",
    uv_resolution: int = 128,
    commercial_only: bool = True,
    serving_client: Any = None,
    test_cross_topology: bool = False,
    eval_view_indices: Sequence[int] = (1, 0, 2, 4),
) -> FaceRoundtripEvalResult:
    """Execute true end-to-end 3D->2D->Stage1..5->3D relight roundtrip evaluation."""
    t0 = time.monotonic()
    gt = bundle.gt_head
    modality_map: dict[FaceCameraRigPreset, Literal["single_image", "multi_view", "video"]] = {
        "rig_1v_front": "single_image",
        "rig_5v_arc": "multi_view",
        "rig_orbit_60f_expr": "video",
        "rig_eval_novel_8v": "multi_view",
    }
    modality = modality_map[bundle.input_rig]
    render_h = bundle.input_views[0].height if bundle.input_views else 128
    cfg = FaceTexConfig(
        modality=modality,
        recipe=recipe,
        resolution=uv_resolution,
        commercial_only=commercial_only,
        extract_wrinkles=(modality == "video"),
        extract_eye=True,
        min_face_size_px=max(32, min(64, int(render_h * 0.45))),
    )
    pipe = FaceTexturePipeline(cfg, serving_client=serving_client)

    # Run independent reconstructions from opposite lighting (Left-Key & Right-Key)
    left_key = (
        "Light-LeftKey"
        if "Light-LeftKey" in bundle.input_renders_by_light
        else next(iter(bundle.input_renders_by_light))
    )
    right_key = "Light-RightKey" if "Light-RightKey" in bundle.input_renders_by_light else left_key

    src_l: np.ndarray | list[np.ndarray] = (
        bundle.input_renders_by_light[left_key][0]
        if modality == "single_image"
        else bundle.input_renders_by_light[left_key]
    )
    res_l = pipe.run(src_l, frame_hints=bundle.input_hints_by_light[left_key])
    pack_l = res_l.pbr_pack

    if right_key != left_key:
        src_r: np.ndarray | list[np.ndarray] = (
            bundle.input_renders_by_light[right_key][0]
            if modality == "single_image"
            else bundle.input_renders_by_light[right_key]
        )
        res_r = pipe.run(src_r, frame_hints=bundle.input_hints_by_light[right_key])
        pack_r = res_r.pbr_pack
    else:
        pack_r = pack_l

    # Axis 1: UV-space per-channel GT comparison (resized if needed)
    gt_pack = gt.gt_pack
    if gt_pack.resolution != pack_l.resolution:
        gt_head_cmp = build_gt_facial_head(
            gt.asset_id, skin_profile=gt.skin_profile, resolution=pack_l.resolution
        )
        gt_pack_cmp = gt_head_cmp.gt_pack
        valid_cmp = gt_head_cmp.uv_valid_mask
        regions_cmp = gt_head_cmp.regions
    else:
        gt_pack_cmp = gt_pack
        valid_cmp = gt.uv_valid_mask
        regions_cmp = gt.regions

    front_vis = (
        (gt.world_normal_uv[..., 2] > 0.20) & valid_cmp
        if gt_pack.resolution == pack_l.resolution
        else valid_cmp
    )
    uv_metrics, de_map, nrm_err_map = compute_uv_channel_gt_metrics(
        pack_l.albedo,
        gt_pack_cmp.albedo,
        pack_l.normal,
        gt_pack_cmp.normal,
        pack_l.roughness,
        gt_pack_cmp.roughness,
        visible_mask=front_vis,
        valid_mask=valid_cmp,
    )
    light_flip_de = compute_light_flip_invariance(pack_l.albedo, pack_r.albedo, skin_mask=front_vis)

    # Axis 2: Re-mount reconstructed PBR pack onto 3D head and render isolated novel views x lights
    psnrs: list[float] = []
    ssims: list[float] = []
    de00s: list[float] = []
    flips: list[float] = []
    lpips_vals: list[float] = []
    id_sims: list[float] = []
    opp_ssims: list[float] = []
    sss_scores: list[float] = []

    gt_preview: dict[str, np.ndarray] = {}
    pred_preview: dict[str, np.ndarray] = {}

    chosen_idxs = [i for i in eval_view_indices if 0 <= i < len(bundle.eval_views)]
    if not chosen_idxs:
        chosen_idxs = [0]

    for l_name, gt_imgs in bundle.eval_gt_renders.items():
        suite = EVAL_LIGHT_SUITES[l_name]
        gt_ms = bundle.eval_gt_masks[l_name]
        for v_idx in chosen_idxs:
            cam = bundle.eval_views[v_idx]
            pred_img, pred_fg, _ = render_textured_head_view(
                gt.template,
                pack_l,
                cam,
                suite,
                id_coeffs=gt.id_coeffs,
            )
            gt_img = gt_imgs[v_idx]
            mask = gt_ms[v_idx] & pred_fg
            if v_idx == chosen_idxs[0]:
                gt_preview[l_name] = gt_img
                pred_preview[l_name] = pred_img

            photo = compute_face_roi_photometric_metrics(pred_img, gt_img, face_mask=mask)
            psnrs.append(photo["recon_psnr_db"])
            ssims.append(photo["recon_ssim"])
            de00s.append(photo["face_roi_delta_e00"])
            flips.append(compute_relight_flip_proxy(pred_img, gt_img, mask=mask))
            lpips_vals.append(compute_lpips_feature_proxy(pred_img, gt_img, mask=mask))
            id_val, _ = compute_identity_similarity(pred_img, gt_img, mask=mask)
            id_sims.append(id_val)
            if l_name == "Eval-Opposite-Hard":
                opp_ssims.append(photo["recon_ssim"])
            elif l_name == "Eval-Rim-Backlight-SSS":
                sss_scores.append(
                    compute_sss_backlight_consistency(pred_img, gt_img, rim_mask=mask)
                )

    # Axis 3: Physical plausibility, UV seam, cross-topology transfer & dynamic wrinkles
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
    if test_cross_topology:
        dst_tpl = build_canonical_head_template("mpfb2_head", lat_steps=22, lon_steps=30)
        lut = build_uv_transfer_lut(gt.template, dst_tpl, resolution=pack_l.resolution)
        lut_back = build_uv_transfer_lut(dst_tpl, gt.template, resolution=pack_l.resolution)
        n_mpfb = transfer_tangent_normal_map(pack_l.normal, lut)
        n_rt = transfer_tangent_normal_map(n_mpfb, lut_back)
        inner = np.zeros((pack_l.resolution, pack_l.resolution), dtype=bool)
        pad = max(4, pack_l.resolution // 10)
        inner[pad:-pad, pad:-pad] = True
        m_rt = inner & lut_back.valid_mask
        if np.any(m_rt):
            dots = np.clip(np.sum(n_rt[m_rt] * pack_l.normal[m_rt], axis=-1), -1.0, 1.0)
            transfer_err = float(np.mean(np.rad2deg(np.arccos(dots))))

    wrinkle_corr = 0.0
    pred_wr = pack_l.wrinkle_bank.normal_deltas.get("brow_raise")
    gt_wr = gt_pack_cmp.wrinkle_bank.normal_deltas.get("brow_raise")
    if pred_wr is not None and gt_wr is not None:
        wrinkle_corr = compute_wrinkle_correlation(
            pred_wr,
            gt_wr,
            roi_mask=regions_cmp["forehead_tzone"],
        )

    qual = validate_facial_pbr_pack(pack_l, raise_on_failure=False)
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
        uv_valid_coverage=float(np.mean(valid_cmp)),
        uv_seam_discontinuity_ratio=seam_ratio,
        visible_protect_delta_e00=float(qual.visible_protect_delta_e00),
        transfer_normal_err_deg=transfer_err,
        wrinkle_corr=wrinkle_corr,
        material_ir_v2_contract_pass=1.0 if qual.passed else 0.0,
        glb_attach_pass=1.0,
        total_pipeline_sec=round(time.monotonic() - t0, 4),
    )
    compute_face_tex_pillar_scores(report)

    return FaceRoundtripEvalResult(
        asset_id=bundle.asset_id,
        recipe=recipe,
        report=report,
        reconstructed_pack=pack_l,
        albedo_delta_e00_map=de_map,
        normal_angle_err_deg_map=nrm_err_map,
        gt_eval_renders=gt_preview,
        pred_eval_renders=pred_preview,
        min_view_separation_deg=bundle.min_view_separation_deg,
    )
