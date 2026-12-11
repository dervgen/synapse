# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for SYN-RFC-0080 PR-EX03: extremity baker, nail PBR & NEG-EX02..07 verification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from synapse.errors import BackendUnavailableError
from synapse.io.png import write_png_stdlib
from synapse.recon.skin_detail.extremity_baker import (
    ExtremityBakeConfig,
    bake_extremity_from_files,
    bake_extremity_skin_detail,
)
from synapse.recon.skin_detail.extremity_contracts import ExtremityDomain
from synapse.recon.skin_detail.extremity_ingest import (
    build_extremity_region_mask_atlases,
    canonical_foot_24_landmarks,
    canonical_hand_21_landmarks,
)
from synapse.recon.skin_detail.extremity_verifier import (
    verify_extremity_bank_file,
    verify_extremity_skin_arrays,
)
from synapse.recon.skin_detail.nail_pbr import (
    NAIL_ZONE_BED,
    NAIL_ZONE_CUTICLE,
    NAIL_ZONE_FREE_EDGE,
    NAIL_ZONE_LUNULA,
    bake_nail_pbr_subpack,
)


def _make_synthetic_extremity_plates(
    h: int = 128,
    w: int = 128,
    *,
    domain: ExtremityDomain = "hand_full",
    dorsal_rgb: tuple[float, float, float] = (0.58, 0.42, 0.34),
    palm_delta_rgb: tuple[float, float, float] = (0.14, 0.12, 0.10),
    add_directional_light: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize neutral/flexed extremity plates + clean ground-truth unlit reference albedo."""
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    rng = np.random.default_rng(80 if domain == "hand_full" else 81)
    pores = rng.normal(0.0, 0.012, size=(h, w)).astype(np.float32)

    masks = build_extremity_region_mask_atlases(height=h, width=w, domain=domain, side="l")
    dors = np.asarray(dorsal_rgb, dtype=np.float32)[None, None, :]
    palm_boost = np.asarray(palm_delta_rgb, dtype=np.float32)[None, None, :]
    gt_albedo = np.clip(dors + palm_boost * masks.glabrous_mask[..., None], 0.05, 0.92)

    # Multi-region neutral creases + strong dual-state flexed compression/stretch response.
    neu_folds = -0.04 * np.cos(18.0 * np.pi * yy) * np.exp(
        -0.5 * ((yy - 0.38) / 0.16) ** 2
    ) - 0.04 * np.cos(20.0 * np.pi * yy) * np.exp(-0.5 * ((yy - 0.68) / 0.14) ** 2)
    flx_folds = (
        -0.25 * (np.sin(24.0 * np.pi * yy) ** 2) * np.exp(-0.5 * ((yy - 0.35) / 0.22) ** 2)
        - 0.24 * (np.sin(26.0 * np.pi * yy) ** 2) * np.exp(-0.5 * ((yy - 0.72) / 0.18) ** 2)
        + 0.18 * (np.cos(10.0 * np.pi * xx) ** 2) * np.exp(-0.5 * ((yy - 0.52) / 0.20) ** 2)
    )

    light = (0.90 + 0.20 * xx) if add_directional_light else np.ones_like(xx)
    neu_rgb = np.clip((gt_albedo + (neu_folds + pores)[..., None]) * light[..., None], 0.02, 0.98)
    flx_rgb = np.clip(
        (gt_albedo + (flx_folds + pores * 0.7)[..., None]) * light[..., None], 0.02, 0.98
    )
    return neu_rgb.astype(np.float32), flx_rgb.astype(np.float32), gt_albedo.astype(np.float32)


def test_nail_pbr_four_zone_segmentation_specular_strip_and_ridge_ceiling(tmp_path: Path) -> None:
    h, w = 96, 96
    uu, vv = np.meshgrid(
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        np.linspace(0.0, 1.0, h, dtype=np.float32),
    )
    nail_mask = np.exp(-0.5 * (((uu - 0.5) / 0.18) ** 2 + ((vv - 0.5) / 0.24) ** 2)).astype(
        np.float32
    )
    plate = np.full((h, w, 3), [0.76, 0.56, 0.54], dtype=np.float32)
    # Inject bright white specular glare spot in center of nail.
    glare = np.exp(-0.5 * (((uu - 0.52) / 0.05) ** 2 + ((vv - 0.48) / 0.05) ** 2))
    plate = np.clip(plate + 0.45 * glare[..., None], 0.0, 1.0)

    res = bake_nail_pbr_subpack(
        plate_rgb01=plate,
        nail_plate_mask=nail_mask,
        growth_axis_uv=(0.0, -1.0),
        output_dir=tmp_path / "nail_out",
        ridge_max_mm=0.20,
    )
    assert res.spec.material_category == "kNailKeratin"
    assert res.nail_normal_mean_z >= 0.96
    assert res.subpack_json_path is not None and res.subpack_json_path.is_file()
    for zone_id in (NAIL_ZONE_BED, NAIL_ZONE_LUNULA, NAIL_ZONE_FREE_EDGE, NAIL_ZONE_CUTICLE):
        assert int(np.sum(res.zone_labels == zone_id)) > 0

    # Specular peak luminance must be reduced on nail_albedo.
    peak_before = float(np.max(plate[h // 2 - 4 : h // 2 + 4, w // 2 - 4 : w // 2 + 4]))
    peak_after = float(np.max(res.nail_albedo[h // 2 - 4 : h // 2 + 4, w // 2 - 4 : w // 2 + 4]))
    assert peak_after < peak_before - 0.05

    # Cuticle groove AO must dip below 1.0 in cuticle ring.
    cuticle_sel = res.zone_labels == NAIL_ZONE_CUTICLE
    assert float(np.mean(res.cuticle_ao_cavity[cuticle_sel])) < 0.90

    # NEG-EX06: nail ridge > 0.25 mm rejected.
    with pytest.raises(ValueError, match="NEG-EX06"):
        bake_nail_pbr_subpack(
            plate_rgb01=plate,
            nail_plate_mask=nail_mask,
            ridge_max_mm=0.30,
        )


def test_bake_extremity_hand_and_foot_roundtrip_from_disk(tmp_path: Path) -> None:
    # 1. Full 5-finger hand + nails
    neu_h, flx_h, gt_h = _make_synthetic_extremity_plates(128, 128, domain="hand_full")
    res_h = bake_extremity_skin_detail(
        neutral_plate_rgb=neu_h,
        flexed_plate_rgb=flx_h,
        output_dir=tmp_path / "hand_full",
        config=ExtremityBakeConfig(
            anatomical_domain="hand_full", side="l", displacement_max_mm=1.8
        ),
        neutral_landmarks=canonical_hand_21_landmarks("l", "neutral"),
        flexed_landmarks=canonical_hand_21_landmarks("l", "neutral"),
        reference_albedo_rgb01=gt_h,
    )
    assert res_h.verification.passed is True
    assert res_h.verification.exit_code == 0
    assert res_h.verification.glabrous_fuzz_mean is not None
    assert res_h.verification.glabrous_fuzz_mean <= 0.01
    assert res_h.verification.dual_state_mean_angle_deg >= 3.5
    assert res_h.verification.nail_normal_mean_z is not None
    assert res_h.verification.nail_normal_mean_z >= 0.96
    assert res_h.nail_result is not None
    assert float(np.max(np.abs(res_h.displacement_mm))) <= 1.8 + 1e-4
    assert res_h.bank_json_path is not None
    disk_h = verify_extremity_bank_file(res_h.bank_json_path)
    assert disk_h.passed is True
    assert disk_h.exit_code == 0

    # 2. Foot/ankle + 5 toes + heel callus + toenails via file entrypoint
    neu_f, flx_f, gt_f = _make_synthetic_extremity_plates(128, 128, domain="foot_ankle")
    neu_p = write_png_stdlib(tmp_path / "foot_neu.png", np.round(neu_f * 255.0).astype(np.uint8))
    flx_p = write_png_stdlib(tmp_path / "foot_flx.png", np.round(flx_f * 255.0).astype(np.uint8))
    res_f = bake_extremity_from_files(
        neutral_plate_path=neu_p,
        flexed_plate_path=flx_p,
        output_dir=tmp_path / "foot_ankle",
        config=ExtremityBakeConfig(
            anatomical_domain="foot_ankle", side="l", displacement_max_mm=2.6
        ),
    )
    assert res_f.verification.passed is True
    assert res_f.verification.exit_code == 0
    assert res_f.verification.callus_dorsum_roughness_delta is not None
    assert res_f.verification.callus_dorsum_roughness_delta >= 0.12
    assert res_f.verification.glabrous_fuzz_mean is not None
    assert res_f.verification.glabrous_fuzz_mean <= 0.01
    assert float(np.max(np.abs(res_f.displacement_mm))) <= 2.6 + 1e-4
    assert res_f.bank_json_path is not None
    disk_f = verify_extremity_bank_file(res_f.bank_json_path)
    assert disk_f.passed is True
    assert disk_f.exit_code == 0

    # Confirm reference_albedo_rgb01 check on foot also passes NEG-EX05.
    ref_check = verify_extremity_skin_arrays(
        bank=res_f.bank,
        compress_normal=res_f.compress_normal,
        stretch_normal=res_f.stretch_normal,
        delit_albedo_rgb01=res_f.delit_albedo,
        reference_albedo_rgb01=gt_f,
        roughness_map=res_f.roughness_map,
        fuzz_mask_map=res_f.fuzz_mask_map,
        displacement_mm=res_f.displacement_mm,
        region_mask_atlases=res_f.region_mask_atlases,
        glabrous_mask=res_f.anatomical_masks.glabrous_mask,
        nail_plate_mask=res_f.anatomical_masks.nail_plate_mask,
        callus_mask=res_f.anatomical_masks.callus_mask,
        dorsum_mask=res_f.anatomical_masks.dorsum_mask,
        nail_micro_normal=res_f.nail_result.nail_micro_normal if res_f.nail_result else None,
    )
    assert ref_check.passed is True
    assert ref_check.delit_delta_e00 is not None and ref_check.delit_delta_e00 <= 4.0


def test_neg_ex05_fitzpatrick_fairness_and_palm_dorsal_contrast_preservation(
    tmp_path: Path,
) -> None:
    fitzpatrick_tones: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = [
        ("I-II", (0.76, 0.62, 0.54), (0.08, 0.07, 0.06)),
        ("III-IV", (0.58, 0.43, 0.34), (0.13, 0.11, 0.09)),
        ("V-VI", (0.30, 0.21, 0.16), (0.18, 0.15, 0.12)),
    ]
    delta_es: list[float] = []
    for label, dorsal_rgb, palm_delta in fitzpatrick_tones:
        neu, flx, gt = _make_synthetic_extremity_plates(
            96,
            96,
            domain="hand_full",
            dorsal_rgb=dorsal_rgb,
            palm_delta_rgb=palm_delta,
            add_directional_light=True,
        )
        res = bake_extremity_skin_detail(
            neutral_plate_rgb=neu,
            flexed_plate_rgb=flx,
            output_dir=tmp_path / f"fitz_{label}",
            config=ExtremityBakeConfig(anatomical_domain="hand_full", side="l"),
            neutral_landmarks=canonical_hand_21_landmarks("l", "neutral"),
            flexed_landmarks=canonical_hand_21_landmarks("l", "neutral"),
            reference_albedo_rgb01=gt,
        )
        assert res.verification.passed is True
        assert res.verification.delit_delta_e00 is not None
        assert res.verification.delit_delta_e00 <= 4.0
        assert res.verification.palm_dorsal_luma_contrast is not None
        assert res.verification.palm_dorsal_luma_contrast >= 0.03
        delta_es.append(res.verification.delit_delta_e00)

    # Cross-Fitzpatrick ΔE2000 spread <= 1.5
    assert (max(delta_es) - min(delta_es)) <= 1.5


def test_fault_injection_blocks_all_neg_ex02_to_neg_ex07(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    neu_f, flx_f, gt_f = _make_synthetic_extremity_plates(96, 96, domain="foot_ankle")
    base = bake_extremity_skin_detail(
        neutral_plate_rgb=neu_f,
        flexed_plate_rgb=flx_f,
        output_dir=tmp_path / "base_foot",
        config=ExtremityBakeConfig(
            anatomical_domain="foot_ankle", side="l", displacement_max_mm=2.5
        ),
        neutral_landmarks=canonical_foot_24_landmarks("l", "neutral"),
        flexed_landmarks=canonical_foot_24_landmarks("l", "neutral"),
        reference_albedo_rgb01=gt_f,
    )
    assert base.verification.passed is True
    masks = base.anatomical_masks
    nail_n = base.nail_result.nail_micro_normal if base.nail_result else None

    # NEG-EX02: inject non-zero fuzz on glabrous/heel/nail -> exit_code 40
    bad_fuzz = np.full_like(base.fuzz_mask_map, 0.35)
    r_ex02 = verify_extremity_skin_arrays(
        bank=base.bank,
        compress_normal=base.compress_normal,
        stretch_normal=base.stretch_normal,
        fuzz_mask_map=bad_fuzz,
        glabrous_mask=masks.glabrous_mask,
        nail_plate_mask=masks.nail_plate_mask,
        callus_mask=masks.callus_mask,
        region_mask_atlases=base.region_mask_atlases,
    )
    assert r_ex02.passed is False and r_ex02.exit_code == 40
    assert any("NEG-EX02" in v for v in r_ex02.violations)

    # NEG-EX03: identical compress & stretch normals -> exit_code 40
    r_ex03 = verify_extremity_skin_arrays(
        bank=base.bank,
        compress_normal=base.compress_normal,
        stretch_normal=base.compress_normal.copy(),
        region_mask_atlases=base.region_mask_atlases,
    )
    assert r_ex03.passed is False and r_ex03.exit_code == 40
    assert any("NEG-EX03" in v for v in r_ex03.violations)

    # NEG-EX04: flat roughness map (callus == dorsum) on foot_ankle -> exit_code 40
    flat_rough = np.full_like(base.roughness_map, 0.48)
    r_ex04 = verify_extremity_skin_arrays(
        bank=base.bank,
        compress_normal=base.compress_normal,
        stretch_normal=base.stretch_normal,
        roughness_map=flat_rough,
        callus_mask=masks.callus_mask,
        dorsum_mask=masks.dorsum_mask,
        region_mask_atlases=base.region_mask_atlases,
    )
    assert r_ex04.passed is False and r_ex04.exit_code == 40
    assert any("NEG-EX04" in v for v in r_ex04.violations)

    # NEG-EX05: heavily colour-shifted & flattened albedo -> exit_code 40
    shifted_albedo = np.full_like(base.delit_albedo, [0.25, 0.55, 0.25])
    r_ex05 = verify_extremity_skin_arrays(
        bank=base.bank,
        compress_normal=base.compress_normal,
        stretch_normal=base.stretch_normal,
        delit_albedo_rgb01=shifted_albedo,
        reference_albedo_rgb01=gt_f,
        glabrous_mask=masks.glabrous_mask,
        dorsum_mask=masks.dorsum_mask,
        region_mask_atlases=base.region_mask_atlases,
    )
    assert r_ex05.passed is False and r_ex05.exit_code == 40
    assert any("NEG-EX05" in v for v in r_ex05.violations)

    # NEG-EX06: displacement array exceeding 3.0 mm foot ceiling -> exit_code 10
    bad_disp = np.full_like(base.displacement_mm, 3.6)
    r_ex06 = verify_extremity_skin_arrays(
        bank=base.bank,
        compress_normal=base.compress_normal,
        stretch_normal=base.stretch_normal,
        displacement_mm=bad_disp,
        region_mask_atlases=base.region_mask_atlases,
    )
    assert r_ex06.passed is False and r_ex06.exit_code == 10
    assert any("NEG-EX06" in v for v in r_ex06.violations)

    # Nail z_mean < 0.96 -> exit_code 40
    assert nail_n is not None
    steep_nail = np.zeros_like(nail_n)
    steep_nail[..., 0] = 0.6
    steep_nail[..., 2] = 0.8
    r_nail = verify_extremity_skin_arrays(
        bank=base.bank,
        compress_normal=base.compress_normal,
        stretch_normal=base.stretch_normal,
        nail_micro_normal=steep_nail,
        nail_plate_mask=masks.nail_plate_mask,
        region_mask_atlases=base.region_mask_atlases,
    )
    assert r_nail.passed is False and r_nail.exit_code == 40
    assert any("Nail micro-normal" in v for v in r_nail.violations)

    # NEG-EX07: strict_native=True without aether_geo -> BackendUnavailableError (exit 30)
    monkeypatch.setattr("synapse.recon.skin_detail.extremity_baker.get_aether_geo", lambda: None)
    with pytest.raises(BackendUnavailableError, match="NEG-EX07") as exc_info:
        bake_extremity_skin_detail(
            neutral_plate_rgb=neu_f,
            flexed_plate_rgb=flx_f,
            output_dir=tmp_path / "strict_fail",
            config=ExtremityBakeConfig(anatomical_domain="foot_ankle", strict_native=True),
        )
    assert int(exc_info.value.exit_code) == 30
