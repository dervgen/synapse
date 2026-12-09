"""Tests for SYN-RFC-0076 / PR-EV02: 10 Tier-1 fine-grained metrics and isolated domain thresholds."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from synapse.couture import bench as couture_bench
from synapse.errors import ContractValidationError, ExitCode
from synapse.metrics import face_texture, motion_fidelity
from synapse.metrics.couture_optics import (
    compute_anisotropy_direction_consistency,
    compute_transmission_dispersion_energy_err,
)
from synapse.metrics.dynamic_4d import (
    compute_dynamic_cloth_penetration_mm,
    compute_dynamic_cloth_penetration_stats,
    compute_hair_temporal_flicker_score,
    compute_multi_subject_clearance_err_mm,
    compute_viseme_jaw_consistency,
)
from synapse.metrics.face_detail_4k import (
    compute_albedo_hf_leak_ratio,
    compute_hf_micro_detail_snr,
    compute_identity_drift_core_vs_blind,
    compute_uv_seam_sss_chromatic_err,
)
from synapse.metrics.profiles import (
    COUTURE_OPTICS_THRESHOLDS,
    DYNAMIC_4D_THRESHOLDS,
    FACE_GEN_4K_THRESHOLDS,
    RSI_PROMOTION,
    TRACK_A_ASSET,
    TRACK_B_VIDEO,
    evaluate_metrics_gate,
    get_domain_thresholds,
)


def test_pure_numpy_imports_no_torch_or_scipy() -> None:
    """R-PY-01: Importing the 3 new Tier-1 metric modules must NOT pull in torch or scipy."""
    code = (
        "import sys; "
        "import synapse.metrics.face_detail_4k, synapse.metrics.couture_optics, synapse.metrics.dynamic_4d; "
        "assert 'torch' not in sys.modules and 'scipy' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unexpected heavy import: {proc.stderr}"


def test_face_detail_4k_metrics_monotonic_and_empty_mask_exit_10() -> None:
    """All 4 facial 4K metrics behave monotonically under degradation and reject empty masks (Exit 10)."""
    h, w = 64, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    skin_mask = np.ones((h, w), dtype=bool)
    core_mask = (yy >= 16) & (yy < 48) & (xx >= 16) & (xx < 48)
    blind_mask = ~core_mask

    # 1. Identity drift core vs blind
    base_uv = np.stack(
        [
            0.55 + 0.12 * np.sin(xx * 0.25),
            0.40 + 0.10 * np.cos(yy * 0.25),
            0.32 + 0.08 * np.sin((xx + yy) * 0.18),
        ],
        axis=-1,
    )
    # Only blind region changes vs core region changes
    blind_edit = base_uv.copy()
    blind_edit[blind_mask] = np.clip(blind_edit[blind_mask] + 0.15, 0.0, 1.0)
    core_edit = base_uv.copy()
    core_edit[core_mask] = np.clip(core_edit[core_mask] + 0.25, 0.0, 1.0)

    drift_zero = compute_identity_drift_core_vs_blind(base_uv, base_uv, core_mask, blind_mask)
    drift_blind_only = compute_identity_drift_core_vs_blind(
        blind_edit, base_uv, core_mask, blind_mask
    )
    drift_core = compute_identity_drift_core_vs_blind(core_edit, base_uv, core_mask, blind_mask)

    assert drift_zero == pytest.approx(0.0, abs=1e-5)
    assert drift_blind_only < 0.05
    assert drift_core > FACE_GEN_4K_THRESHOLDS["identity_drift_core_vs_blind"]
    assert drift_core > drift_blind_only

    # 2. HF micro-detail SNR: clean pore-band sinusoid vs white noise
    pore_signal = 0.05 * np.sin(2.0 * np.pi * xx / 6.0) * np.cos(2.0 * np.pi * yy / 6.0)
    rng = np.random.default_rng(42)
    flat_noise = rng.normal(0.0, 0.05, size=(h, w))
    snr_pore = compute_hf_micro_detail_snr(pore_signal, skin_mask, uv_width_cm=22.0)
    snr_noise = compute_hf_micro_detail_snr(flat_noise, skin_mask, uv_width_cm=22.0)
    assert snr_pore > FACE_GEN_4K_THRESHOLDS["hf_micro_detail_snr"]
    assert snr_pore > snr_noise + 6.0

    # 3. Albedo HF leak ratio
    base_nrm = np.zeros((h, w, 3), dtype=np.float64)
    base_nrm[..., 2] = 1.0
    pred_nrm = base_nrm.copy()
    pred_nrm[..., 0] = 0.25 * np.sin(2.0 * np.pi * xx / 4.0)
    pred_nrm[..., 1] = 0.25 * np.cos(2.0 * np.pi * yy / 4.0)

    clean_alb = base_uv.copy()
    leaked_alb = np.clip(base_uv + 0.20 * np.sin(2.0 * np.pi * xx / 4.0)[..., None], 0.0, 1.0)
    leak_clean = compute_albedo_hf_leak_ratio(clean_alb, base_uv, pred_nrm, base_nrm, skin_mask)
    leak_bad = compute_albedo_hf_leak_ratio(leaked_alb, base_uv, pred_nrm, base_nrm, skin_mask)
    assert leak_clean == pytest.approx(0.0, abs=1e-6)
    assert leak_bad > FACE_GEN_4K_THRESHOLDS["albedo_hf_leak_ratio"]

    # 4. UV seam SSS chromatic error
    seam_mask = np.zeros((h, w), dtype=bool)
    seam_mask[8:56, 32] = True
    smooth_uv = np.full((h, w, 3), [0.55, 0.38, 0.30], dtype=np.float64)
    stepped_uv = smooth_uv.copy()
    stepped_uv[:, 32:] = [0.25, 0.18, 0.14]
    err_smooth = compute_uv_seam_sss_chromatic_err(smooth_uv, seam_mask)
    err_stepped = compute_uv_seam_sss_chromatic_err(stepped_uv, seam_mask)
    assert err_smooth == pytest.approx(0.0, abs=1e-4)
    assert err_stepped > FACE_GEN_4K_THRESHOLDS["uv_seam_sss_chromatic_err"]

    # Empty mask -> ContractValidationError (ExitCode 10)
    empty_mask = np.zeros((h, w), dtype=bool)
    with pytest.raises(ContractValidationError) as exc_info:
        compute_hf_micro_detail_snr(pore_signal, empty_mask)
    assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR


def test_couture_optics_metrics_monotonic_and_pi_invariant() -> None:
    """Couture optics metrics catch baked grey matte collapse and respect theta <-> theta + pi."""
    h, w = 48, 48
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    mask = (yy >= 6) & (yy < 42) & (xx >= 6) & (xx < 42)

    # Physical refractive crystal: mean near E_theory (~0.856), highlight tail + subtle R/B dispersion
    base = 0.72 + 0.28 * np.exp(-(((xx - 24.0) ** 2 + (yy - 24.0) ** 2) / 90.0))
    crystal = np.stack(
        [
            base + 0.03 * np.sin(xx * 0.4),
            base,
            base - 0.02 * np.sin(xx * 0.4),
        ],
        axis=-1,
    )
    # Baked flat grey fallback (diffuse collapse)
    baked_grey = np.full((h, w, 3), 0.45, dtype=np.float64)

    err_crystal = compute_transmission_dispersion_energy_err(crystal, mask)
    err_grey = compute_transmission_dispersion_energy_err(baked_grey, mask)
    assert err_crystal <= COUTURE_OPTICS_THRESHOLDS["transmission_dispersion_energy_err"]
    assert err_grey > 0.50
    assert err_grey > err_crystal

    # Anisotropy consistency: smooth field with pi-flips == 1.0 vs random noise ~0.5
    rng = np.random.default_rng(11)
    theta_smooth = np.full((h, w), 0.4, dtype=np.float64)
    theta_pi_flipped = theta_smooth.copy()
    theta_pi_flipped[:, ::2] += np.pi  # Antiparallel tangent must remain 1.0
    theta_random = rng.uniform(0.0, np.pi, size=(h, w))

    coh_smooth = compute_anisotropy_direction_consistency(theta_smooth, mask)
    coh_flipped = compute_anisotropy_direction_consistency(theta_pi_flipped, mask)
    coh_random = compute_anisotropy_direction_consistency(theta_random, mask)

    assert coh_smooth == pytest.approx(1.0, abs=1e-6)
    assert coh_flipped == pytest.approx(1.0, abs=1e-6)
    assert coh_random < 0.65
    assert coh_smooth > coh_random


def test_dynamic_4d_metrics_monotonic_and_constant_viseme_guard() -> None:
    """All 4 dynamic 4D metrics detect penetration, flicker, clearance error, and viseme drift."""
    t_frames = 9
    # 1. Dynamic cloth penetration (proxy sphere collider)
    centers = np.zeros((t_frames, 1, 3), dtype=np.float64)
    radii = np.array([0.20], dtype=np.float64)
    verts_clean = np.zeros((t_frames, 20, 3), dtype=np.float64)
    verts_clean[..., 0] = 0.215  # 15mm outside body
    verts_pen = np.zeros((t_frames, 20, 3), dtype=np.float64)
    verts_pen[..., 0] = 0.194  # 6mm inside body

    pen_clean = compute_dynamic_cloth_penetration_mm(verts_clean, (centers, radii))
    pen_bad = compute_dynamic_cloth_penetration_mm(verts_pen, (centers, radii))
    stats_bad = compute_dynamic_cloth_penetration_stats(verts_pen, (centers, radii))
    assert pen_clean == pytest.approx(0.0, abs=1e-6)
    assert pen_bad == pytest.approx(6.0, abs=1e-3)
    assert stats_bad["penetrating_ratio"] == pytest.approx(1.0)

    # 2. Hair temporal flicker: linear smooth motion vs alternating strobe
    h, w = 32, 32
    hair_mask = np.ones((t_frames, h, w), dtype=bool)
    smooth_frames = np.stack(
        [np.full((h, w, 3), 0.2 + 0.05 * t, dtype=np.float64) for t in range(t_frames)],
        axis=0,
    )
    flicker_frames = np.stack(
        [
            np.full((h, w, 3), 0.65 if t % 2 == 0 else 0.20, dtype=np.float64)
            for t in range(t_frames)
        ],
        axis=0,
    )
    flk_smooth = compute_hair_temporal_flicker_score(smooth_frames, hair_mask)
    flk_bad = compute_hair_temporal_flicker_score(flicker_frames, hair_mask)
    assert flk_smooth == pytest.approx(0.0, abs=1e-5)
    assert flk_bad > DYNAMIC_4D_THRESHOLDS["hair_temporal_flicker_score"]

    # 3. Multi-subject clearance error
    pts_a = np.zeros((t_frames, 8, 3), dtype=np.float64)
    pts_b_exact = np.zeros((t_frames, 8, 3), dtype=np.float64)
    pts_b_exact[..., 0] = 0.020  # 20mm
    pts_b_far = np.zeros((t_frames, 8, 3), dtype=np.float64)
    pts_b_far[..., 0] = 0.045  # 45mm
    clr_exact = compute_multi_subject_clearance_err_mm(pts_a, pts_b_exact, target_clearance_mm=20.0)
    clr_far = compute_multi_subject_clearance_err_mm(pts_a, pts_b_far, target_clearance_mm=20.0)
    assert clr_exact == pytest.approx(0.0, abs=1e-5)
    assert clr_far == pytest.approx(25.0, abs=1e-5)

    # 4. Viseme-jaw consistency (synced vs inverted vs silent)
    t_lin = np.linspace(0.0, 2.0 * np.pi, t_frames)
    wave = 0.5 * (1.0 + np.sin(t_lin))
    vis_sync = np.zeros((t_frames, 15), dtype=np.float64)
    vis_sync[:, 10] = wave  # 'aa' open vowel
    jaw_sync = 2.0 + 18.0 * wave
    jaw_inv = 20.0 - 18.0 * wave

    corr_sync = compute_viseme_jaw_consistency(vis_sync, jaw_sync)
    corr_inv = compute_viseme_jaw_consistency(vis_sync, jaw_inv)
    corr_silent = compute_viseme_jaw_consistency(np.zeros((t_frames, 15)), np.zeros(t_frames))
    corr_mismatch_const = compute_viseme_jaw_consistency(vis_sync, np.zeros(t_frames))

    assert corr_sync == pytest.approx(1.0, abs=1e-5)
    assert corr_inv == pytest.approx(-1.0, abs=1e-5)
    assert corr_silent == pytest.approx(1.0, abs=1e-5)
    assert corr_mismatch_const == pytest.approx(0.0, abs=1e-5)


def test_profiles_domain_isolation_and_reexports() -> None:
    """RV-469-03: 10 new metrics are isolated in domain tables and never pollute core 4 profiles."""
    new_keys = (
        set(FACE_GEN_4K_THRESHOLDS) | set(COUTURE_OPTICS_THRESHOLDS) | set(DYNAMIC_4D_THRESHOLDS)
    )
    assert len(new_keys) == 10

    for base_profile in (TRACK_B_VIDEO, TRACK_A_ASSET, RSI_PROMOTION):
        assert new_keys.isdisjoint(base_profile.keys())

    assert get_domain_thresholds("face_gen_4k") == FACE_GEN_4K_THRESHOLDS
    assert get_domain_thresholds("couture_optics") == COUTURE_OPTICS_THRESHOLDS
    assert get_domain_thresholds("dynamic_4d") == DYNAMIC_4D_THRESHOLDS

    # evaluate_metrics_gate recognizes direction of every new metric via scenario_overrides
    verdict_ok = evaluate_metrics_gate(
        {
            "identity_drift_core_vs_blind": 0.10,
            "hf_micro_detail_snr": 9.0,
            "albedo_hf_leak_ratio": 0.10,
            "uv_seam_sss_chromatic_err": 1.2,
        },
        "track_a_asset",
        scenario_overrides=FACE_GEN_4K_THRESHOLDS,
    )
    assert verdict_ok.passed is True
    assert verdict_ok.violations == []

    verdict_fail = evaluate_metrics_gate(
        {
            "identity_drift_core_vs_blind": 0.30,
            "hf_micro_detail_snr": 2.0,
            "albedo_hf_leak_ratio": 0.50,
            "uv_seam_sss_chromatic_err": 5.0,
        },
        "track_a_asset",
        scenario_overrides=FACE_GEN_4K_THRESHOLDS,
    )
    assert verdict_fail.passed is False
    assert len(verdict_fail.violations) == 4

    # Thin re-exports exist on existing domain modules
    assert hasattr(face_texture, "compute_identity_drift_core_vs_blind")
    assert hasattr(couture_bench, "compute_transmission_dispersion_energy_err")
    assert hasattr(motion_fidelity, "compute_dynamic_cloth_penetration_mm")
