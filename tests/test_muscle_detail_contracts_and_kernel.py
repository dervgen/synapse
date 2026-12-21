# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for SYN-RFC-0081 contracts, 16 muscle templates, and fulgur mirror forward kernel."""

from __future__ import annotations

import math

import numpy as np
import pytest
from synapse.errors import ContractValidationError, ExitCode
from synapse.mocap.rig_spec import HUMANOID_SKELETON_SPEC
from synapse.recon.muscle_detail import (
    ANATOMICAL_BULGE_CEILINGS_MM,
    CANONICAL_MUSCLE_GROUP_TEMPLATES,
    MAX_VEIN_HEIGHT_MM,
    MAX_VOLUME_DRIFT_PCT,
    ApparelSupportLevel,
    MuscleFiberSpec,
    MuscleSurfaceDetailSpec,
    MuscleTissueIRBundle,
    PoseSpaceRbfTargetSpec,
    SecondarySpringBoneSpec,
    TissueZoneId,
    TissueZoneSpec,
    apparel_support_stiffness_scale,
    apparel_support_travel_scale,
    apply_apparel_support,
    build_canonical_muscle_fibers,
    build_canonical_spring_bones,
    build_canonical_tissue_zones,
    build_uv_sulcus_band_mask,
    build_uv_vascular_band_mask,
    compute_fiber_activation,
    compute_signed_mesh_volume,
    compute_volume_drift_pct,
    default_tissue_zone_spec,
    deform_vertices_legacy_single_axis,
    deform_vertices_multi_fiber,
    validate_muscle_fiber_envelope,
)


def _make_closed_cylinder(
    origin: tuple[float, float, float],
    insertion: tuple[float, float, float],
    radius: float = 0.055,
    n_rings: int = 18,
    n_seg: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a watertight triangulated cylinder aligned from origin to insertion."""
    o = np.asarray(origin, dtype=np.float64)
    ins = np.asarray(insertion, dtype=np.float64)
    axis = ins - o
    length = float(np.linalg.norm(axis))
    u = axis / length
    ref = np.array([0.0, 1.0, 0.0]) if abs(u[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)

    verts: list[np.ndarray] = []
    for r in range(n_rings):
        t = r / float(n_rings - 1)
        center = o + t * axis
        for s in range(n_seg):
            ang = 2.0 * math.pi * s / float(n_seg)
            verts.append(center + radius * (math.cos(ang) * e1 + math.sin(ang) * e2))
    cap_start_idx = len(verts)
    verts.append(o.copy())
    cap_end_idx = len(verts)
    verts.append(ins.copy())

    faces: list[tuple[int, int, int]] = []
    for r in range(n_rings - 1):
        for s in range(n_seg):
            s_next = (s + 1) % n_seg
            a = r * n_seg + s
            b = r * n_seg + s_next
            c = (r + 1) * n_seg + s
            d = (r + 1) * n_seg + s_next
            faces.append((a, c, b))
            faces.append((b, c, d))
    for s in range(n_seg):
        s_next = (s + 1) % n_seg
        faces.append((cap_start_idx, s, s_next))
        top_off = (n_rings - 1) * n_seg
        faces.append((cap_end_idx, top_off + s_next, top_off + s))

    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    if compute_signed_mesh_volume(v_arr, f_arr) < 0.0:
        f_arr = f_arr[:, [0, 2, 1]]
    return v_arr, f_arr


def _scalar_slang_reference(
    vertices: np.ndarray,
    fibers: list[MuscleFiberSpec],
    activations: list[float],
    mask_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Direct line-by-line scalar translation of fulgur muscle_deform_pass.slang for Oracle check."""
    n = vertices.shape[0]
    out_v = np.zeros((n, 3), dtype=np.float64)
    out_t = np.zeros(n, dtype=np.float64)
    count = min(len(fibers), 64)
    for i in range(n):
        pos = vertices[i].astype(np.float64)
        mw = max(0.0, min(1.0, float(mask_weights[i])))
        total_bulge = np.zeros(3, dtype=np.float64)
        max_tens = 0.0
        for f in range(count):
            fib = fibers[f]
            act = max(0.0, min(1.0, float(activations[f])))
            if act <= 1e-4:
                continue
            orig = np.asarray(fib.origin_local, dtype=np.float64)
            ins = np.asarray(fib.insertion_local, dtype=np.float64)
            seg = ins - orig
            seg_len_sq = float(np.dot(seg, seg))
            if seg_len_sq <= 1e-8:
                continue
            t = max(0.0, min(1.0, float(np.dot(pos - orig, seg) / seg_len_sq)))
            closest = orig + seg * t
            radial = pos - closest
            dist = float(np.linalg.norm(radial))
            radius = max(float(fib.influence_radius_mm) * 1e-3, 1e-4)
            if dist >= radius:
                continue
            belly_env = math.sin(3.14159265 * t)
            u = max(0.0, min(1.0, 1.0 - dist / radius))
            falloff = u ** max(float(fib.falloff_power), 0.25)
            env = belly_env * falloff * act * mw
            pref_raw = np.asarray(fib.preferred_bulge_dir, dtype=np.float64) + np.array(
                [0.0, 0.0, 1e-5]
            )
            pref_dir = pref_raw / float(np.linalg.norm(pref_raw))
            radial_dir = (radial / dist) if dist > 1e-5 else pref_dir
            blended = (1.0 - 0.35) * radial_dir + 0.35 * pref_dir + np.array([0.0, 0.0, 1e-5])
            bulge_dir = blended / float(np.linalg.norm(blended))
            bulge_m = (
                (float(fib.max_radial_bulge_mm) * 1e-3) * max(float(fib.bulge_gain), 0.0) * env
            )
            total_bulge += bulge_dir * bulge_m
            max_tens = max(max_tens, env)
        out_v[i] = pos + total_bulge
        out_t[i] = max(0.0, min(1.0, max_tens))
    return out_v, out_t


def test_tissue_zone_defaults_and_apparel_support_mirror_aether() -> None:
    """All 11 TissueZoneId defaults and bounds mirror aether::asset_ir::muscle_tissue_ir.h."""
    assert len(TissueZoneId) == 11
    assert int(TissueZoneId.kCheekLip) == 0
    assert int(TissueZoneId.kCreatureSoftMass) == 10

    for zone in TissueZoneId:
        spec = default_tissue_zone_spec(zone)
        assert spec.zone_id == zone
        assert 0.45 <= spec.poisson_ratio <= 0.49
        assert 2.0 <= spec.max_skin_slide_mm <= 8.0
        assert spec.volume_compliance > 0.0
        assert spec.deviatoric_compliance > 0.0

    breast = default_tissue_zone_spec(TissueZoneId.kBreastMammary)
    assert math.isclose(breast.thickness_mm, 55.0)
    assert math.isclose(breast.deviatoric_compliance, 0.0085)

    supported = apply_apparel_support(breast, ApparelSupportLevel.kMediumSupport)
    assert math.isclose(
        supported.deviatoric_compliance,
        breast.deviatoric_compliance
        / apparel_support_stiffness_scale(ApparelSupportLevel.kMediumSupport),
        rel_tol=1e-6,
    )
    assert math.isclose(
        supported.max_skin_slide_mm,
        breast.max_skin_slide_mm * apparel_support_travel_scale(ApparelSupportLevel.kMediumSupport),
        rel_tol=1e-6,
    )

    with pytest.raises(ValueError):
        TissueZoneSpec(zone_id=TissueZoneId.kThigh, poisson_ratio=0.52)
    with pytest.raises(ValueError):
        TissueZoneSpec(zone_id=TissueZoneId.kThigh, max_skin_slide_mm=1.0)
    with pytest.raises(ValueError):
        TissueZoneSpec(zone_id=TissueZoneId.kThigh, deviatoric_compliance=-0.001)


def test_neg_mr02_anatomical_bulge_ceilings_and_wire_roundtrip() -> None:
    """NEG-MR02 rejects overshoot across muscle groups; valid bundle round-trips wire JSON."""
    overshoot_cases = [
        ("biceps_brachii_l", 18.5),
        ("forearm_brachioradialis_r", 8.5),
        ("quadriceps_rectus_l", 23.0),
        ("sternocleidomastoid_l", 6.5),
    ]
    for name, bulge in overshoot_cases:
        with pytest.raises(ValueError, match="NEG-MR02"):
            MuscleFiberSpec(name=name, max_radial_bulge_mm=bulge)
        with pytest.raises(ContractValidationError) as exc_info:
            validate_muscle_fiber_envelope(name, bulge)
        assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR

    with pytest.raises(ValueError):
        MuscleSurfaceDetailSpec(vein_max_height_mm=MAX_VEIN_HEIGHT_MM + 0.1)
    with pytest.raises(ValueError):
        MuscleSurfaceDetailSpec(taut_roughness_delta=-0.20)
    with pytest.raises(ValueError):
        PoseSpaceRbfTargetSpec(name="bad_q", reference_quat_wxyz=(0.0, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        SecondarySpringBoneSpec(name="bad_dir", local_rest_dir=(0.0, 0.0, 0.0))

    bundle = MuscleTissueIRBundle(
        character_id="hero_01",
        tissue_zones=build_canonical_tissue_zones("athletic"),
        muscle_fibers=build_canonical_muscle_fibers("athletic"),
        rbf_targets=[
            PoseSpaceRbfTargetSpec(
                name="biceps_l_psd",
                driver_bone_index=11,
                target_index=0,
                reference_quat_wxyz=(0.7071, 0.0, 0.0, 0.7071),
                sparse_vertex_deltas_mm=[(4, 0.5, 0.2, 1.1)],
            )
        ],
        spring_bones=build_canonical_spring_bones("athletic"),
        surface_detail=MuscleSurfaceDetailSpec(
            vein_displacement_map="vein.png",
            vein_max_height_mm=0.85,
            sulcus_ao_map="sulcus.png",
            sulcus_strength=0.30,
            taut_roughness_delta=-0.08,
            sweat_coat_boost=0.18,
        ),
    )
    wire = bundle.to_aether_wire_dict()
    restored = MuscleTissueIRBundle.from_aether_wire_dict(wire)
    assert restored.character_id == "hero_01"
    assert len(restored.tissue_zones) == 11
    assert len(restored.muscle_fibers) == 32
    assert len(restored.rbf_targets) == 1
    assert restored.surface_detail is not None
    assert math.isclose(restored.surface_detail.vein_max_height_mm, 0.85)


def test_16_canonical_muscle_templates_bound_to_65_bone_humanoid_spec() -> None:
    """All 16 muscle group templates produce 32 valid bilateral fibers anchored to 65-bone rig."""
    assert len(CANONICAL_MUSCLE_GROUP_TEMPLATES) == 16
    assert len(ANATOMICAL_BULGE_CEILINGS_MM) == 16
    fibers = build_canonical_muscle_fibers("average")
    assert len(fibers) == 32
    n_bones = len(HUMANOID_SKELETON_SPEC)
    assert n_bones == 65
    for fib in fibers:
        assert 0 <= fib.driver_joint_index < n_bones
        assert fib.max_radial_bulge_mm <= ANATOMICAL_BULGE_CEILINGS_MM[fib.muscle_group]

    vasc = build_uv_vascular_band_mask(64, 64)
    sulc = build_uv_sulcus_band_mask(64, 64)
    assert vasc.shape == (64, 64) and sulc.shape == (64, 64)
    assert 0.0 < float(np.mean(vasc)) < 0.6
    assert 0.0 < float(np.mean(sulc)) < 0.8


def test_forward_kernel_matches_fulgur_slang_bit_equivalently() -> None:
    """Vectorized forward_kernel matches fulgur muscle_deform_pass.slang to < 1e-6 m."""
    rng = np.random.default_rng(42)
    verts = rng.uniform(low=[-0.06, -0.06, -0.06], high=[0.28, 0.08, 0.08], size=(256, 3))
    mask_w = rng.uniform(0.2, 1.0, size=(256,))
    fibers = [
        MuscleFiberSpec(
            name="biceps_brachii_l",
            origin_local=(0.0, 0.0, 0.01),
            insertion_local=(0.24, 0.0, 0.01),
            preferred_bulge_dir=(0.0, 0.35, 0.94),
            max_radial_bulge_mm=12.0,
            influence_radius_mm=70.0,
            bulge_gain=1.1,
            falloff_power=1.6,
        ),
        MuscleFiberSpec(
            name="triceps_brachii_l",
            origin_local=(0.0, 0.0, -0.02),
            insertion_local=(0.24, 0.0, -0.02),
            preferred_bulge_dir=(0.0, -0.35, -0.94),
            max_radial_bulge_mm=8.5,
            influence_radius_mm=65.0,
            bulge_gain=0.95,
            falloff_power=1.3,
        ),
    ]
    acts = [compute_fiber_activation(1.3, 0.15, 1.55), 0.45]
    vec_v, vec_t = deform_vertices_multi_fiber(
        verts,
        fibers,
        acts,
        mask_weights=mask_w,
        isovolumetric_compensation=False,
        dtype=np.float64,
    )
    ref_v, ref_t = _scalar_slang_reference(verts, fibers, acts, mask_w)
    assert float(np.max(np.abs(vec_v - ref_v))) < 1e-6
    assert float(np.max(np.abs(vec_t - ref_t))) < 1e-6

    # Legacy single-axis mode sanity check
    legacy = deform_vertices_legacy_single_axis(verts, contraction=0.3, radial_bulge_gain=1.0)
    assert legacy.shape == verts.shape
    assert np.all(np.isfinite(legacy))


def test_signed_volume_and_isovolumetric_compensation_neg_mr01() -> None:
    """Isovolumetric compensation enforces NEG-MR01 (<= 3.0% drift) while preserving belly bulge."""
    origin = (0.0, 0.0, 0.0)
    insertion = (0.26, 0.0, 0.0)
    radius = 0.055
    verts, faces = _make_closed_cylinder(origin, insertion, radius=radius)
    expected_vol = math.pi * radius * radius * 0.26
    measured_vol = compute_signed_mesh_volume(verts, faces)
    assert abs(measured_vol - expected_vol) / expected_vol < 0.03

    fiber = MuscleFiberSpec(
        name="biceps_brachii_l",
        origin_local=(0.02, 0.0, 0.02),
        insertion_local=(0.24, 0.0, 0.02),
        preferred_bulge_dir=(0.0, 0.0, 1.0),
        max_radial_bulge_mm=14.0,
        influence_radius_mm=90.0,
    )
    uncomp_v, _ = deform_vertices_multi_fiber(
        verts, [fiber], [1.0], isovolumetric_compensation=False, dtype=np.float64
    )
    uncomp_drift = compute_volume_drift_pct(verts, uncomp_v, faces)
    assert uncomp_drift > MAX_VOLUME_DRIFT_PCT

    iso_v, tens = deform_vertices_multi_fiber(
        verts,
        [fiber],
        [1.0],
        isovolumetric_compensation=True,
        faces=faces,
        dtype=np.float64,
    )
    iso_drift = compute_volume_drift_pct(verts, iso_v, faces)
    assert iso_drift <= MAX_VOLUME_DRIFT_PCT
    assert float(np.max(tens)) > 0.3


def test_muscle_deform_slang_formula_contract_matches_forward_kernel() -> None:
    """Verify forward_kernel.py numerically matches muscle_deform_pass.slang's exact formula (R290R-08)."""
    from pathlib import Path

    # Build a single fiber along X in [0.0, 0.2]m with influence radius 0.05m (50mm)
    fiber = MuscleFiberSpec(
        name="biceps_test",
        origin_local=(0.0, 0.0, 0.0),
        insertion_local=(0.2, 0.0, 0.0),
        influence_radius_mm=50.0,
        max_radial_bulge_mm=10.0,
        bulge_gain=1.25,
        falloff_power=1.5,
        preferred_bulge_dir=(0.0, 1.0, 0.0),
    )
    verts = np.array(
        [
            [0.10, 0.02, 0.00],  # mid-belly, inside (t=0.5, d=0.02)
            [0.05, 0.01, 0.01],  # quarter-belly, inside
            [0.00, 0.02, 0.00],  # tendon end (t=0.0 => sin(0)=0)
            [0.10, 0.08, 0.00],  # outside radius (d=0.08 >= 0.05)
        ],
        dtype=np.float64,
    )
    act = 0.75
    deformed, tension = deform_vertices_multi_fiber(
        verts, [fiber], [act], isovolumetric_compensation=False, dtype=np.float64
    )

    # Independent reference implementing muscle_deform_pass.slang lines 58-94 verbatim.
    # NOTE: forward_kernel.py mirrors the core fiber bulge (lines 58-88, dst.w tension);
    # the shader additionally adds subcutaneous vein relief (<= 1.2mm, lines 91-94).
    pi_slang = 3.14159265
    orig = np.array(fiber.origin_local, dtype=np.float64)
    ins = np.array(fiber.insertion_local, dtype=np.float64)
    seg = ins - orig
    seg_len_sq = float(np.dot(seg, seg))
    radius = max(fiber.influence_radius_mm * 1e-3, 1e-4)
    pref_raw = np.array(fiber.preferred_bulge_dir, dtype=np.float64) + np.array([0.0, 0.0, 1e-5])
    pref_dir = pref_raw / np.linalg.norm(pref_raw)

    ref_bulge_pos = np.copy(verts)
    ref_shader_pos = np.copy(verts)
    ref_tens = np.zeros(verts.shape[0], dtype=np.float64)
    for i, pos in enumerate(verts):
        t = float(np.clip(np.dot(pos - orig, seg) / seg_len_sq, 0.0, 1.0))
        radial = pos - (orig + seg * t)
        dist = float(np.linalg.norm(radial))
        if dist >= radius:
            continue
        belly_env = float(np.sin(pi_slang * t))
        u = float(np.clip(1.0 - dist / radius, 0.0, 1.0))
        falloff = float(u ** max(fiber.falloff_power, 0.25))
        env = belly_env * falloff * act
        radial_dir = (radial / dist) if dist > 1e-5 else pref_dir
        bdir_raw = (1.0 - 0.35) * radial_dir + 0.35 * pref_dir + np.array([0.0, 0.0, 1e-5])
        bulge_dir = bdir_raw / np.linalg.norm(bdir_raw)
        bulge_m = (fiber.max_radial_bulge_mm * 1e-3) * max(fiber.bulge_gain, 0.0) * env
        total_bulge = bulge_dir * bulge_m
        clamped_t = float(np.clip(env, 0.0, 1.0))
        vein_m = min(0.0012, 0.0012 * clamped_t * clamped_t)
        blen = float(np.linalg.norm(total_bulge))
        vein_dir = (total_bulge / blen) if blen > 1e-6 else np.array([0.0, 1.0, 0.0])
        ref_bulge_pos[i] = pos + total_bulge
        ref_shader_pos[i] = pos + total_bulge + vein_dir * vein_m
        ref_tens[i] = clamped_t

    np.testing.assert_allclose(deformed, ref_bulge_pos, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(tension, ref_tens, atol=1e-5, rtol=1e-5)
    # Bounded shader vein-relief delta (<= 1.2mm per RFC 0131 §3.3).
    assert float(np.max(np.linalg.norm(ref_shader_pos - deformed, axis=-1))) <= 0.0012 + 1e-9
    # Tendon end & outside vertices must remain untouched.
    np.testing.assert_allclose(deformed[2], verts[2], atol=1e-6)
    np.testing.assert_allclose(deformed[3], verts[3], atol=1e-6)

    # Secondary source contract check when sibling fulgur checkout exists.
    slang_path = (
        Path(__file__).resolve().parents[2]
        / "fulgur"
        / "engine"
        / "shader"
        / "shaders"
        / "muscle_deform_pass.slang"
    )
    if slang_path.is_file():
        text = slang_path.read_text(encoding="utf-8")
        assert "sin(kPi * t)" in text or "sin(3.14159265f * t)" in text
        assert "pow(u, max(fib.params.y, 0.25f))" in text
        assert "min(0.0012f, 0.0012f * clampedTension * clampedTension)" in text
