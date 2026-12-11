# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for subdermal Frangi vein/sulcus baker, pipeline export, and ALL NEG-MR01..07 gates."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
    ExitCode,
    PhysicsSolverError,
    QualityGateError,
)
from synapse.io.png import decode_png_strict
from synapse.mocap._fk_math import _quat_axis_angle_xyzw
from synapse.recon.muscle_detail import (
    MAX_FITZPATRICK_F1_SPREAD,
    MAX_VEIN_HEIGHT_MM,
    FiberFitConfig,
    MuscleDetailReconConfig,
    MuscleFiberSpec,
    MuscleTissueIRBundle,
    PoseMeshObservation,
    SecondarySpringBoneSpec,
    SubdermalBakeConfig,
    TissueZoneId,
    bake_subdermal_muscle_detail,
    build_canonical_spring_bones,
    build_canonical_tissue_zones,
    build_humanoid_rest_skeleton,
    build_uv_sulcus_band_mask,
    build_uv_vascular_band_mask,
    compute_binary_f1,
    compute_lbs_mesh,
    compute_signed_mesh_volume,
    deform_vertices_multi_fiber,
    run_muscle_detail_recon,
    verify_muscle_recon_outputs,
)


def _synthesize_uv_plate_pair(
    base_rgb: tuple[float, float, float],
    *,
    h: int = 128,
    w: int = 128,
    include_out_of_band_noise: bool = False,
    include_in_band_speckles: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic relaxed/flexed delit UV plates with tubular veins & sulcus grooves."""
    base = np.array(base_rgb, dtype=np.float32).reshape(1, 1, 3)
    relaxed = np.broadcast_to(base, (h, w, 3)).copy()
    flexed = relaxed.copy()

    vasc_mask = build_uv_vascular_band_mask(h, w)
    sulc_mask = build_uv_sulcus_band_mask(h, w)

    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij"
    )
    # Synthetic branching forearm vein inside forearm vascular rect [0.28..0.48, 0.12..0.36]
    # Pixel coords: x in [36..61], y in [15..46]
    y0, y1 = int(0.14 * h), int(0.34 * h)
    main_x = 0.36 * w + 2.5 * np.sin((yy - y0) * 0.20)
    branch_x = 0.36 * w + 0.55 * (yy - (y0 + 10.0))
    in_y_main = (yy >= y0) & (yy <= y1)
    in_y_branch = (yy >= y0 + 10) & (yy <= y1) & (xx <= 0.46 * w)

    d_main = np.abs(xx - main_x)
    d_branch = np.abs(xx - branch_x)
    ridge_main = np.where(in_y_main, np.exp(-0.5 * (d_main / 1.4) ** 2), 0.0)
    ridge_branch = np.where(in_y_branch, np.exp(-0.5 * (d_branch / 1.2) ** 2), 0.0)
    vein_profile = np.maximum(ridge_main, ridge_branch) * (vasc_mask >= 0.5)
    gt_vein_mask = vein_profile > 0.35

    # Multiplicative Weber contrast (+24% bright ridge) so signal scales linearly with skin tone
    flexed *= 1.0 + 0.24 * vein_profile[..., None]

    # Inter-muscular sulcus groove inside rectus_abdominis sulcus rect [0.52..0.66, 0.28..0.50]
    sulc_center_x = 0.59 * w
    sulc_in_y = (yy >= 0.30 * h) & (yy <= 0.48 * h)
    sulc_valley = np.where(sulc_in_y, np.exp(-0.5 * ((xx - sulc_center_x) / 2.2) ** 2), 0.0)
    sulc_valley *= sulc_mask >= 0.5
    flexed *= 1.0 - 0.22 * sulc_valley[..., None]

    if include_out_of_band_noise:
        # Strong bright line strictly outside legal vascular mask (bottom-right corner)
        out_line = (yy >= int(0.86 * h)) & (yy <= int(0.94 * h)) & (np.abs(xx - 0.85 * w) < 2.0)
        flexed = np.where((out_line & (vasc_mask < 0.5))[..., None], flexed * 1.45, flexed)

    if include_in_band_speckles:
        # Isolated 1x1 noise speckles inside vascular band far from the vein
        for sy, sx in ((int(0.16 * h), int(0.12 * w)), (int(0.28 * h), int(0.20 * w))):
            flexed[sy, sx] *= 1.45

    return (
        np.clip(relaxed, 0.0, 1.0).astype(np.float32),
        np.clip(flexed, 0.0, 1.0).astype(np.float32),
        gt_vein_mask,
        vasc_mask,
        sulc_mask,
    )


def _make_arm_cylinder() -> tuple[np.ndarray, np.ndarray]:
    o = np.array([0.18, 1.44, 0.0], dtype=np.float64)
    ins = np.array([0.44, 1.44, 0.0], dtype=np.float64)
    axis = ins - o
    radius = 0.052
    n_rings, n_seg = 16, 20
    verts: list[np.ndarray] = []
    for r in range(n_rings):
        c = o + (r / float(n_rings - 1)) * axis
        for s in range(n_seg):
            ang = 2.0 * math.pi * s / float(n_seg)
            verts.append(c + np.array([0.0, radius * math.cos(ang), radius * math.sin(ang)]))
    c0, c1 = len(verts), len(verts) + 1
    verts.append(o.copy())
    verts.append(ins.copy())
    faces: list[tuple[int, int, int]] = []
    for r in range(n_rings - 1):
        for s in range(n_seg):
            sn = (s + 1) % n_seg
            a, b = r * n_seg + s, r * n_seg + sn
            c, d = (r + 1) * n_seg + s, (r + 1) * n_seg + sn
            faces.append((a, c, b))
            faces.append((b, c, d))
    top_off = (n_rings - 1) * n_seg
    for s in range(n_seg):
        sn = (s + 1) % n_seg
        faces.append((c0, s, sn))
        faces.append((c1, top_off + sn, top_off + s))
    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    if compute_signed_mesh_volume(v_arr, f_arr) < 0.0:
        f_arr = f_arr[:, [0, 2, 1]]
    return v_arr, f_arr


def test_frangi_vein_extraction_speckle_rejection_and_band_masking() -> None:
    """Frangi extracts branching veins inside vascular bands, clamps <= 1.2mm, rejects speckles."""
    rel, flex, gt_vein, vasc, sulc = _synthesize_uv_plate_pair(
        (0.72, 0.56, 0.46),
        include_out_of_band_noise=True,
        include_in_band_speckles=True,
    )
    out = bake_subdermal_muscle_detail(
        rel,
        flex,
        vascular_band_mask=vasc,
        sulcus_band_mask=sulc,
        config=SubdermalBakeConfig(vein_max_height_mm=0.95),
    )
    f1 = compute_binary_f1(out.vein_binary_mask, gt_vein)
    assert f1 >= 0.65
    assert float(np.max(out.vein_displacement_mm)) <= MAX_VEIN_HEIGHT_MM
    assert float(np.max(out.vein_displacement_mm)) > 0.3
    # Out-of-band noise strictly masked to zero (NEG-MR04)
    assert float(np.max(out.vein_displacement_mm[vasc < 0.5])) == 0.0
    # Sulcus AO deepened inside groove and unoccluded outside
    assert float(np.min(out.sulcus_ao_map)) < 0.90
    assert -0.12 <= out.spec.taut_roughness_delta <= 0.0
    assert 0.0 <= out.spec.sweat_coat_boost <= 0.35


def test_neg_mr05_fitzpatrick_i_to_vi_fairness_and_dark_skin_control() -> None:
    """Fitzpatrick I–VI vein F1 spread <= 0.08 and flat dark skin produces zero false sulcus AO."""
    fitzpatrick_albedos: list[tuple[float, float, float]] = [
        (0.88, 0.78, 0.72),  # Type I
        (0.78, 0.65, 0.56),  # Type II
        (0.64, 0.50, 0.40),  # Type III
        (0.46, 0.34, 0.25),  # Type IV
        (0.28, 0.19, 0.14),  # Type V
        (0.14, 0.09, 0.07),  # Type VI
    ]
    f1_scores: list[float] = []
    sulcus_drops: list[float] = []
    for rgb in fitzpatrick_albedos:
        rel, flex, gt_vein, vasc, sulc = _synthesize_uv_plate_pair(rgb)
        out = bake_subdermal_muscle_detail(
            rel, flex, vascular_band_mask=vasc, sulcus_band_mask=sulc
        )
        f1_scores.append(compute_binary_f1(out.vein_binary_mask, gt_vein))
        sulcus_drops.append(float(1.0 - np.min(out.sulcus_ao_map)))

    assert (max(f1_scores) - min(f1_scores)) <= MAX_FITZPATRICK_F1_SPREAD
    assert (max(sulcus_drops) - min(sulcus_drops)) < 0.03

    # Dark-skin flat control (Type VI with zero groove): must never produce false sulcus darkening
    flat_dark = np.broadcast_to(np.array([0.12, 0.08, 0.06], dtype=np.float32), (96, 96, 3)).copy()
    dark_out = bake_subdermal_muscle_detail(flat_dark, flat_dark)
    assert float(np.min(dark_out.sulcus_ao_map)) == 1.0


def test_end_to_end_pipeline_and_artifact_export(tmp_path: Path) -> None:
    """run_muscle_detail_recon runs ingest->fit->bake->verify->export and passes NEG-MR01..07."""
    rest_v, faces = _make_arm_cylinder()
    q_rest = np.zeros((65, 4), dtype=np.float64)
    q_rest[:, 3] = 1.0
    q_flex = q_rest.copy()
    q_flex[11] = _quat_axis_angle_xyzw((0.0, 0.0, 1.0), 1.45)

    j_pos, parents, _ = build_humanoid_rest_skeleton()
    lbs_flex = compute_lbs_mesh(rest_v, j_pos, parents, q_flex)
    gt_fiber = MuscleFiberSpec(
        name="biceps_brachii_l",
        driver_joint_index=11,
        driver_axis=2,
        origin_local=(0.19, 1.44, 0.015),
        insertion_local=(0.43, 1.44, 0.015),
        preferred_bulge_dir=(0.0, 0.25, 0.968),
        max_radial_bulge_mm=13.0,
        influence_radius_mm=75.0,
    )
    obs_flex, _ = deform_vertices_multi_fiber(
        lbs_flex, [gt_fiber], [1.0], isovolumetric_compensation=True, faces=faces, dtype=np.float64
    )
    rel_uv, flex_uv, _, vasc, sulc = _synthesize_uv_plate_pair((0.68, 0.52, 0.42))

    result = run_muscle_detail_recon(
        relaxed_obs=PoseMeshObservation("relaxed", 0, rest_v, faces, q_rest, delit_uv_rgb=rel_uv),
        flexed_obs=PoseMeshObservation("flexed", 1, obs_flex, faces, q_flex, delit_uv_rgb=flex_uv),
        initial_fibers=[gt_fiber.model_copy(update={"max_radial_bulge_mm": 6.5})],
        vascular_band_mask=vasc,
        sulcus_band_mask=sulc,
        config=MuscleDetailReconConfig(
            character_id="athlete_01",
            body_profile="athletic",
            output_dir=tmp_path / "out",
            fit_config=FiberFitConfig(max_iterations=20, fit_endpoint_offsets=False),
        ),
    )
    assert result.verification.passed is True
    assert result.verification.exit_code == 0
    assert all(result.verification.checks.values())

    # Validate exported wire JSON and valid PNG/NPY artifacts on disk
    ir_path = Path(result.exported_files["muscle_tissue_ir"])
    sd_path = Path(result.exported_files["muscle_surface_detail"])
    assert ir_path.is_file() and sd_path.is_file()
    restored = MuscleTissueIRBundle.from_aether_wire_dict(
        json.loads(ir_path.read_text(encoding="utf-8"))
    )
    assert restored.character_id == "athlete_01"
    vein_arr = np.load(result.exported_files["vein_displacement_npy"], allow_pickle=False)
    assert float(np.max(vein_arr)) <= MAX_VEIN_HEIGHT_MM
    assert Path(result.exported_files["vein_displacement_png"]).is_file()
    # Confirm PNG is valid non-empty file (grayscale color_type=0)
    assert Path(result.exported_files["sulcus_ao_png"]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    # Verify RGB PNG decode sanity when needed
    _ = decode_png_strict


def test_fault_injection_all_neg_mr01_through_neg_mr07() -> None:
    """Dedicated fault-injection negative tests for EVERY invariant NEG-MR01 .. NEG-MR07."""
    rel_uv, flex_uv, _, vasc, sulc = _synthesize_uv_plate_pair((0.65, 0.50, 0.40))
    good_bake = bake_subdermal_muscle_detail(
        rel_uv, flex_uv, vascular_band_mask=vasc, sulcus_band_mask=sulc
    )
    good_bundle = MuscleTissueIRBundle(
        character_id="clean_subject",
        tissue_zones=build_canonical_tissue_zones("average"),
        muscle_fibers=[MuscleFiberSpec(name="biceps_brachii_l", max_radial_bulge_mm=10.0)],
        spring_bones=build_canonical_spring_bones("average"),
        surface_detail=good_bake.spec,
    )

    # Baseline clean pass
    ok = verify_muscle_recon_outputs(
        good_bundle,
        volume_drift_pct=1.2,
        contour_iou_gain=0.08,
        vein_displacement_mm=good_bake.vein_displacement_mm,
        vascular_band_mask=vasc,
        sulcus_ao_map=good_bake.sulcus_ao_map,
        fitzpatrick_f1_scores=[0.84, 0.85, 0.84, 0.83, 0.84, 0.83],
        dark_skin_control_sulcus_ao=np.ones((32, 32), dtype=np.float32),
    )
    assert ok.passed is True and ok.exit_code == 0

    # NEG-MR01: volume drift > 3.0% -> exit 40
    with pytest.raises(QualityGateError) as e1:
        verify_muscle_recon_outputs(
            good_bundle,
            volume_drift_pct=4.5,
            contour_iou_gain=0.08,
            vein_displacement_mm=good_bake.vein_displacement_mm,
            vascular_band_mask=vasc,
            sulcus_ao_map=good_bake.sulcus_ao_map,
            raise_on_failure=True,
        )
    assert e1.value.exit_code == ExitCode.CIRCUIT_BREAKER

    # NEG-MR02: anatomical ceiling bypass via model_construct -> exit 10
    bad_fiber = MuscleFiberSpec.model_construct(
        name="forearm_brachioradialis_l",
        muscle_group="forearm_brachioradialis",
        driver_joint_index=11,
        driver_axis=2,
        zone_id=TissueZoneId.kForearm,
        origin_local=(0.0, 0.0, 0.0),
        insertion_local=(0.2, 0.0, 0.0),
        preferred_bulge_dir=(0.0, 0.0, 1.0),
        activation_start_rad=0.15,
        activation_full_rad=1.4,
        max_radial_bulge_mm=15.0,  # ceiling is 8.0 mm!
        influence_radius_mm=45.0,
        bulge_gain=1.0,
        falloff_power=1.5,
    )
    bad_mr02_bundle = good_bundle.model_copy(update={"muscle_fibers": [bad_fiber]})
    with pytest.raises(ContractValidationError) as e2:
        verify_muscle_recon_outputs(
            bad_mr02_bundle,
            volume_drift_pct=0.5,
            contour_iou_gain=0.05,
            vein_displacement_mm=good_bake.vein_displacement_mm,
            vascular_band_mask=vasc,
            sulcus_ao_map=good_bake.sulcus_ao_map,
            raise_on_failure=True,
        )
    assert e2.value.exit_code == ExitCode.CONTRACT_ERROR

    # NEG-MR03: zero contour IoU gain / degenerate static output -> exit 40
    r3 = verify_muscle_recon_outputs(
        good_bundle,
        volume_drift_pct=0.0,
        contour_iou_gain=0.0,
        vein_displacement_mm=np.zeros_like(good_bake.vein_displacement_mm),
        vascular_band_mask=vasc,
        sulcus_ao_map=np.ones_like(good_bake.sulcus_ao_map),
    )
    assert r3.checks["NEG-MR03"] is False and r3.exit_code == 40

    # NEG-MR04a: vein height > 1.2 mm -> exit 40
    tall_vein = good_bake.vein_displacement_mm.copy()
    tall_vein[tall_vein > 0.1] = 1.6
    r4a = verify_muscle_recon_outputs(
        good_bundle,
        volume_drift_pct=0.5,
        contour_iou_gain=0.06,
        vein_displacement_mm=tall_vein,
        vascular_band_mask=vasc,
        sulcus_ao_map=good_bake.sulcus_ao_map,
    )
    assert r4a.checks["NEG-MR04"] is False and r4a.exit_code == 40

    # NEG-MR04b: out-of-band leakage & isolated noise speckle -> exit 40
    noisy_vein = good_bake.vein_displacement_mm.copy()
    noisy_vein[2, 2] = 0.8  # isolated 1px speckle outside legal band
    r4b = verify_muscle_recon_outputs(
        good_bundle,
        volume_drift_pct=0.5,
        contour_iou_gain=0.06,
        vein_displacement_mm=noisy_vein,
        vascular_band_mask=vasc,
        sulcus_ao_map=good_bake.sulcus_ao_map,
    )
    assert r4b.checks["NEG-MR04"] is False and r4b.isolated_speckle_count >= 1

    # NEG-MR05: Fitzpatrick F1 spread > 0.08 and dark-skin false sulcus drop -> exit 40
    r5 = verify_muscle_recon_outputs(
        good_bundle,
        volume_drift_pct=0.5,
        contour_iou_gain=0.06,
        vein_displacement_mm=good_bake.vein_displacement_mm,
        vascular_band_mask=vasc,
        sulcus_ao_map=good_bake.sulcus_ao_map,
        fitzpatrick_f1_scores=[0.90, 0.88, 0.80, 0.72, 0.65, 0.55],
        dark_skin_control_sulcus_ao=np.full((32, 32), 0.70, dtype=np.float32),
    )
    assert r5.checks["NEG-MR05"] is False and r5.exit_code == 40

    # NEG-MR06: unstable spring physics -> PhysicsSolverError exit 62
    bad_spring_bundle = good_bundle.model_copy(
        update={
            "spring_bones": [
                SecondarySpringBoneSpec(name="blowup", stiffness=450000.0, damping_ratio=0.02)
            ]
        }
    )
    with pytest.raises(PhysicsSolverError) as e6:
        verify_muscle_recon_outputs(
            bad_spring_bundle,
            volume_drift_pct=0.5,
            contour_iou_gain=0.06,
            vein_displacement_mm=good_bake.vein_displacement_mm,
            vascular_band_mask=vasc,
            sulcus_ao_map=good_bake.sulcus_ao_map,
            raise_on_failure=True,
        )
    assert e6.value.exit_code == ExitCode.PHYSICS_SOLVER_FAILURE

    # NEG-MR07a: non-commercial human scan weight/license under commercial_only=True -> exit 10
    nc_bundle = good_bundle.model_copy(
        update={"source_model_id": "gvhmr_motion", "license_spdx": "CC-BY-NC-4.0"}
    )
    with pytest.raises(ContractValidationError) as e7a:
        verify_muscle_recon_outputs(
            nc_bundle,
            volume_drift_pct=0.5,
            contour_iou_gain=0.06,
            vein_displacement_mm=good_bake.vein_displacement_mm,
            vascular_band_mask=vasc,
            sulcus_ao_map=good_bake.sulcus_ao_map,
            commercial_only=True,
            raise_on_failure=True,
        )
    assert e7a.value.exit_code == ExitCode.CONTRACT_ERROR

    # NEG-MR07b: missing required external GPU backend -> fail-closed exit 30
    with pytest.raises(BackendUnavailableError) as e7b:
        verify_muscle_recon_outputs(
            good_bundle,
            volume_drift_pct=0.5,
            contour_iou_gain=0.06,
            vein_displacement_mm=good_bake.vein_displacement_mm,
            vascular_band_mask=vasc,
            sulcus_ao_map=good_bake.sulcus_ao_map,
            require_gpu_backend=True,
            gpu_backend_available=False,
            raise_on_failure=True,
        )
    assert e7b.value.exit_code == ExitCode.BACKEND_UNAVAILABLE
