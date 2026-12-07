# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for FaceTexRecon-v1 5-pillar quality metrics (PR-FT03)."""

from __future__ import annotations

import numpy as np
from synapse.metrics.face_texture import (
    FaceTexMetricsReport,
    compute_eye_glint_residual,
    compute_face_roi_photometric_metrics,
    compute_face_tex_pillar_scores,
    compute_identity_similarity,
    compute_light_flip_invariance,
    compute_pore_psd_score,
    compute_skin_physical_plausibility,
    compute_specular_leak_ratio,
    compute_uv_seam_discontinuity,
    compute_wrinkle_correlation,
)


def test_photometric_identity_and_light_flip_invariance() -> None:
    rng = np.random.default_rng(42)
    gt = np.clip(0.45 + 0.08 * rng.standard_normal((64, 64, 3)), 0.1, 0.8).astype(np.float32)
    mask = np.ones((64, 64), dtype=np.float32)

    photo = compute_face_roi_photometric_metrics(gt, gt, mask)
    assert photo["recon_psnr_db"] >= 59.0
    assert photo["recon_ssim"] >= 0.999
    assert photo["face_roi_delta_e00"] <= 1e-4

    id_same, backend = compute_identity_similarity(gt, gt, mask=mask)
    assert backend == "cpu_spatial_descriptor"
    assert id_same >= 0.999

    emb = rng.standard_normal(512).astype(np.float32)
    id_emb, emb_backend = compute_identity_similarity(emb, emb)
    assert emb_backend == "embedding_cosine"
    assert id_emb >= 0.999

    # Light-flip invariance: baked side shading triggers large DeltaE00 (> 10)
    xx = np.linspace(0.0, 1.0, 64, dtype=np.float32)[None, :, None]
    left_lit = np.clip(gt * (0.25 + 1.3 * xx), 0.0, 1.0)
    right_lit = np.clip(gt * (1.55 - 1.3 * xx), 0.0, 1.0)
    de_baked = compute_light_flip_invariance(left_lit, right_lit, mask)
    de_clean = compute_light_flip_invariance(gt, np.clip(gt + 0.005, 0.0, 1.0), mask)
    assert de_baked > 10.0
    assert de_clean < 2.0


def test_physical_plausibility_seam_pore_and_glint_metrics() -> None:
    res = 64
    albedo = np.full((res, res, 3), [0.55, 0.38, 0.28], dtype=np.float32)
    normal = np.zeros((res, res, 3), dtype=np.float32)
    normal[..., 2] = 1.0
    roughness = np.full((res, res), 0.48, dtype=np.float32)
    tzone = np.zeros((res, res), dtype=np.float32)
    tzone[16:48, 24:40] = 1.0
    cheek = 1.0 - tzone
    roughness[tzone > 0.5] = 0.34

    # High-frequency pore perturbation in micro_normal
    yy, xx = np.meshgrid(np.arange(res), np.arange(res), indexing="ij")
    pore_x = 0.08 * np.sin(2.0 * np.pi * xx / 4.0) * np.cos(2.0 * np.pi * yy / 4.0)
    pore_y = 0.08 * np.cos(2.0 * np.pi * xx / 4.0) * np.sin(2.0 * np.pi * yy / 4.0)
    micro_n = np.stack([pore_x, pore_y, np.sqrt(1.0 - pore_x**2 - pore_y**2)], axis=-1).astype(
        np.float32
    )

    phys = compute_skin_physical_plausibility(
        albedo,
        normal,
        roughness,
        micro_normal=micro_n,
        tzone_mask=tzone,
        cheek_mask=cheek,
    )
    assert phys["albedo_phys_range_pass"] == 1.0
    assert phys["normal_unit_err"] < 1e-5
    assert phys["tzone_roughness_contrast"] >= 0.12
    assert phys["pore_psd_score"] > 0.5

    # Specular leak detection
    albedo_spec = albedo.copy()
    albedo_spec[20:30, 20:30] = 0.96
    assert compute_specular_leak_ratio(albedo_spec) > 0.01
    assert compute_specular_leak_ratio(albedo) == 0.0

    # Eye glint detection
    iris_clean = np.full((32, 32, 3), [0.22, 0.14, 0.09], dtype=np.float32)
    iris_glint = iris_clean.copy()
    iris_glint[10:16, 10:16] = 0.98
    assert compute_eye_glint_residual(iris_clean) == 0.0
    assert compute_eye_glint_residual(iris_glint) > 0.02

    # UV seam discontinuity catches abrupt seam step
    tex_step = np.full((res, res, 3), 0.45, dtype=np.float32)
    tex_step[:, 32:] = 0.70
    seam_mask = np.zeros((res, res), dtype=np.float32)
    seam_mask[:, 31:34] = 1.0
    assert compute_uv_seam_discontinuity(tex_step, seam_mask) > 5.0

    # Wrinkle correlation
    assert compute_wrinkle_correlation(micro_n, micro_n) > 0.99
    assert compute_pore_psd_score(normal) == 0.0


def test_five_pillar_composite_scoring() -> None:
    perfect = FaceTexMetricsReport(
        recon_psnr_db=42.0,
        recon_ssim=0.995,
        face_roi_delta_e00=0.2,
        id_cosine_sim=0.99,
        light_flip_albedo_delta_e00=0.4,
        relight_ssim=0.99,
        specular_leak_ratio=0.0,
        albedo_phys_range_pass=1.0,
        normal_unit_err=0.0,
        tzone_roughness_contrast=0.12,
        pore_psd_score=0.95,
        eye_glint_residual=0.0,
        uv_valid_coverage=1.0,
        uv_seam_discontinuity_ratio=1.0,
        transfer_normal_err_deg=0.2,
        wrinkle_corr=0.95,
        material_ir_v2_contract_pass=1.0,
        glb_attach_pass=1.0,
        total_pipeline_sec=5.0,
    )
    pillars, score = compute_face_tex_pillar_scores(perfect)
    assert len(pillars) == 5
    assert score >= 97.0

    degraded = FaceTexMetricsReport(
        recon_psnr_db=18.0,
        recon_ssim=0.60,
        face_roi_delta_e00=12.0,
        id_cosine_sim=0.30,
        light_flip_albedo_delta_e00=11.0,
        relight_ssim=0.55,
        specular_leak_ratio=0.10,
        albedo_phys_range_pass=0.60,
        normal_unit_err=0.04,
        tzone_roughness_contrast=0.0,
        pore_psd_score=0.1,
        eye_glint_residual=0.15,
        uv_valid_coverage=0.5,
        uv_seam_discontinuity_ratio=2.5,
        transfer_normal_err_deg=8.0,
        wrinkle_corr=0.0,
        material_ir_v2_contract_pass=0.0,
        glb_attach_pass=0.0,
        total_pipeline_sec=90.0,
    )
    _, bad_score = compute_face_tex_pillar_scores(degraded)
    assert bad_score < 35.0
    assert "composite_score" in perfect.to_flat_metrics()
    assert "pillar_scores" in perfect.to_dict()
