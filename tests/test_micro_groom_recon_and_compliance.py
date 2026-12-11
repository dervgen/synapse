# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Tests for SYN-RFC-0082 PR-OG04: 3D micro-groom reconstruction & ModestyBaseLayerGuard."""

from __future__ import annotations

import numpy as np
import pytest
from synapse.errors import (
    BackendUnavailableError,
    ContentPolicyViolationError,
    ContractValidationError,
    ExitCode,
    QualityGateError,
)
from synapse.recon.domains.micro_groom import (
    BEARD_CATEGORY_ORDER,
    CurveGroomV2Bundle,
    GroomAnatomicalType,
    build_full_body_vellus_fuzz_mask,
    reconstruct_beard_strands,
    reconstruct_body_vellus_and_terminal_hair,
    reconstruct_eyebrow_strands,
    reconstruct_eyelash_strands,
    verify_micro_groom_bundle,
)
from synapse.recon.domains.micro_groom_compliance import (
    ModestyBaseLayerGuard,
    enforce_micro_groom_commercial_and_backend_policy,
)
from synapse.recon.face_tex.topology import build_canonical_head_template


def _build_body_sphere_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a lightweight closed humanoid-scale UV mesh for fast body groom tests."""
    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=18, lon_steps=24)
    # Scale to torso-scale coordinates in meters
    verts = tpl.vertices.copy()
    verts[:, 0] *= 3.0
    verts[:, 1] *= 6.5
    verts[:, 2] *= 2.5
    return verts, tpl.faces, tpl.uvs


def test_groom_anatomical_type_enum_and_wire_serialization() -> None:
    assert int(GroomAnatomicalType.kScalpHair) == 0
    assert int(GroomAnatomicalType.kEyebrow) == 1
    assert int(GroomAnatomicalType.kEyelash) == 2
    assert int(GroomAnatomicalType.kFacialBeard) == 3
    assert int(GroomAnatomicalType.kVellusPeachFuzz) == 4
    assert int(GroomAnatomicalType.kBodyTerminalHair) == 5

    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=18, lon_steps=24)
    brow = reconstruct_eyebrow_strands(tpl.vertices, tpl.faces, tpl.uvs, strand_count=120)
    wire = brow.to_aether_wire_dict()
    assert wire["schema_version"] == 2
    assert wire["anatomical_type"] == 1
    assert wire["anatomical_type_name"] == "eyebrow"
    assert wire["strand_count"] == 120
    assert wire["surface_pin_count"] == 120
    assert wire["compliance_scope"] == "commercial_general"


def test_eyebrow_and_eyelash_recon_pass_neg_og04_adhesion_and_zero_penetration() -> None:
    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=20, lon_steps=28)

    # Synthetic image + parsing mask with eyebrow region for decouple_eyebrow_skin_mask consumption
    img = np.full((64, 64, 3), [0.55, 0.39, 0.30], dtype=np.float32)
    pm = np.ones((64, 64), dtype=np.uint8)
    pm[18:22, 14:26] = 2  # l_brow
    pm[18:22, 38:50] = 3  # r_brow
    img[18:22, 14:26] = [0.12, 0.09, 0.08]
    img[18:22, 38:50] = [0.12, 0.09, 0.08]

    brow = reconstruct_eyebrow_strands(
        tpl.vertices,
        tpl.faces,
        tpl.uvs,
        image_rgb_f32=img,
        parsing_mask=pm,
        strand_count=160,
    )
    assert brow.num_strands == 160
    assert brow.surface_pins is not None
    assert np.allclose(np.sum(brow.surface_pins.barycentrics, axis=-1), 1.0, atol=1e-5)
    rep_brow = verify_micro_groom_bundle(brow, skin_vertices=tpl.vertices, skin_faces=tpl.faces)
    assert rep_brow["passed"] is True
    assert rep_brow["root_adhesion_ratio"] >= 0.99
    assert rep_brow["max_root_gap_mm"] <= 0.4

    # Eyelashes with eyeball centers tucked behind eye sockets
    c_left = (-0.025, 0.016, 0.060)
    c_right = (0.025, 0.016, 0.060)
    r_eye = 0.011
    lash = reconstruct_eyelash_strands(
        tpl.vertices,
        tpl.faces,
        tpl.uvs,
        left_eyeball_center=c_left,
        right_eyeball_center=c_right,
        eyeball_radius_m=r_eye,
        strands_per_eye=120,
    )
    assert lash.num_strands == 240
    rep_lash = verify_micro_groom_bundle(
        lash,
        skin_vertices=tpl.vertices,
        skin_faces=tpl.faces,
        eyeball_centers=(c_left, c_right),
        eyeball_radius_m=r_eye,
    )
    assert rep_lash["passed"] is True
    assert rep_lash["root_adhesion_ratio"] >= 0.99
    assert rep_lash["eyeball_penetration_ratio"] == 0.0


def test_neg_og04_fault_injection_detached_roots_and_eyeball_penetration() -> None:
    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=16, lon_steps=22)
    c_left = (-0.025, 0.016, 0.060)
    c_right = (0.025, 0.016, 0.060)
    r_eye = 0.011
    lash = reconstruct_eyelash_strands(
        tpl.vertices,
        tpl.faces,
        tpl.uvs,
        left_eyeball_center=c_left,
        right_eyeball_center=c_right,
        eyeball_radius_m=r_eye,
        strands_per_eye=40,
    )

    # 1. Inject eyeball penetration into 1 eyelash tip -> MUST fail NEG-OG04 with ExitCode 40
    bad_eye_lash = CurveGroomV2Bundle(
        name=lash.name,
        anatomical_type=lash.anatomical_type,
        strands=lash.strands.copy(),
        radii_m=lash.radii_m.copy(),
        surface_pins=lash.surface_pins,
        region_name="eyelash",
    )
    bad_eye_lash.strands[0, -1, :] = np.array(
        c_left, dtype=np.float32
    )  # dead-center inside eyeball!
    with pytest.raises(QualityGateError) as exc_pen:
        verify_micro_groom_bundle(
            bad_eye_lash,
            eyeball_centers=(c_left, c_right),
            eyeball_radius_m=r_eye,
        )
    assert exc_pen.value.exit_code == ExitCode.CIRCUIT_BREAKER

    # 2. Detach roots 5 mm away from skin -> MUST fail NEG-OG04 with ExitCode 40
    bad_root_lash = CurveGroomV2Bundle(
        name=lash.name,
        anatomical_type=lash.anatomical_type,
        strands=lash.strands + np.array([0.0, 0.0, 0.008], dtype=np.float32),
        radii_m=lash.radii_m.copy(),
        surface_pins=lash.surface_pins,
        region_name="eyelash",
    )
    with pytest.raises(QualityGateError) as exc_root:
        verify_micro_groom_bundle(
            bad_root_lash,
            skin_vertices=tpl.vertices,
            skin_faces=tpl.faces,
        )
    assert exc_root.value.exit_code == ExitCode.CIRCUIT_BREAKER


def test_beard_4_tier_monotonicity_and_neg_og05_fault_injection() -> None:
    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=16, lon_steps=22)
    bundles: dict[str, CurveGroomV2Bundle] = {}
    for cat in BEARD_CATEGORY_ORDER:
        bundles[cat] = reconstruct_beard_strands(
            tpl.vertices,
            tpl.faces,
            tpl.uvs,
            category_override=cat,
            max_full_beard_strands=120,
        )

    assert bundles["clean_shaven"].num_strands == 0
    assert bundles["light_stubble"].mean_strand_length_m < 0.002  # < 2 mm
    assert bundles["medium_beard"].cross_section_eccentricity > 0.3
    assert bundles["full_beard"].curl_amplitude_m > bundles["medium_beard"].curl_amplitude_m

    rep = verify_micro_groom_bundle(
        bundles["full_beard"],
        skin_vertices=tpl.vertices,
        skin_faces=tpl.faces,
        beard_gradient_bundles=bundles,
    )
    assert rep["passed"] is True

    # NEG-OG05 fault injection: swap medium & full -> breaks monotonicity -> ExitCode 40
    broken = dict(bundles)
    broken["full_beard"] = bundles["light_stubble"]
    with pytest.raises(QualityGateError) as exc_mono:
        verify_micro_groom_bundle(bundles["full_beard"], beard_gradient_bundles=broken)
    assert exc_mono.value.exit_code == ExitCode.CIRCUIT_BREAKER


def test_body_vellus_terminal_and_neg_og06_modesty_base_layer_guard() -> None:
    verts, faces, uvs = _build_body_sphere_mesh()
    guard = ModestyBaseLayerGuard(compliance_scope="commercial_general")

    # 1. Positive flow on legal regions: forearm, calf, torso_chest_abdomen, axilla
    res = reconstruct_body_vellus_and_terminal_hair(
        verts,
        faces,
        uvs,
        terminal_regions=("forearm", "calf", "torso_chest_abdomen", "axilla"),
        resolution=64,
        vellus_strand_count=80,
        terminal_strands_per_region=40,
        guard=guard,
    )
    assert res.vellus_bundle.melanin <= 0.12
    assert 0.0015 <= res.vellus_bundle.mean_strand_length_m <= 0.0040
    assert set(res.terminal_bundles) == {"forearm", "calf", "torso_chest_abdomen", "axilla"}
    assert res.compliance_report["intersection_pixels"] == 0

    # Verify fuzz_mask == 0 on glabrous zones (palms, soles, lips, eyelids, nails) & modesty mask
    fuzz, _flow = build_full_body_vellus_fuzz_mask(64, guard=guard)
    modesty_mask = guard.build_protected_uv_mask(64)
    assert int(np.sum((fuzz > 1e-4) & (modesty_mask > 0.5))) == 0
    assert float(fuzz[32, 2]) == 0.0  # palm / nail edge
    assert float(fuzz[1, 20]) == 0.0  # sole

    # 2. NEG-OG06 fault injection A: disallowed anatomical region -> ExitCode 10
    for forbidden_region in ("pubic", "genital", "groin", "pelvic_modesty"):
        with pytest.raises(ContentPolicyViolationError) as exc_reg:
            reconstruct_body_vellus_and_terminal_hair(
                verts,
                faces,
                uvs,
                terminal_regions=(forbidden_region,),
                resolution=64,
                guard=guard,
            )
        assert exc_reg.value.exit_code == ExitCode.CONTRACT_ERROR

    # 3. NEG-OG06 fault injection B: growth_mask overlapping protected modesty UV zone -> ExitCode 10
    overlapping_mask = np.zeros((64, 64), dtype=np.float32)
    overlapping_mask[28:32, 30:34] = 1.0  # inside canonical pelvic modesty band (u~0.5, v~0.44)
    with pytest.raises(ContentPolicyViolationError) as exc_ov:
        reconstruct_body_vellus_and_terminal_hair(
            verts,
            faces,
            uvs,
            terminal_regions=("forearm",),
            custom_growth_mask=overlapping_mask,
            resolution=64,
            guard=guard,
        )
    assert exc_ov.value.exit_code == ExitCode.CONTRACT_ERROR

    # 4. NEG-OG06 fault injection C: bundle root UV inside protected modesty zone -> ExitCode 10
    bad_bundle = res.terminal_bundles["forearm"]
    assert bad_bundle.surface_pins is not None
    bad_bundle.surface_pins.fallback_uvs[0] = np.array([0.50, 0.44], dtype=np.float32)
    with pytest.raises(ContentPolicyViolationError) as exc_uv:
        verify_micro_groom_bundle(bad_bundle, guard=guard)
    assert exc_uv.value.exit_code == ExitCode.CONTRACT_ERROR


def test_neg_og08_commercial_firewall_and_fail_closed_gpu_backend() -> None:
    # 1. Non-commercial weight under commercial_only=True -> ContractValidationError (ExitCode 10)
    with pytest.raises(ContractValidationError) as exc_nc_model:
        enforce_micro_groom_commercial_and_backend_policy(
            model_ids=("hairstep_strand_v1",),
            commercial_only=True,
        )
    assert exc_nc_model.value.exit_code == ExitCode.CONTRACT_ERROR

    with pytest.raises(ContractValidationError) as exc_nc_spdx:
        enforce_micro_groom_commercial_and_backend_policy(
            license_spdx="CC-BY-NC-4.0",
            commercial_only=True,
        )
    assert exc_nc_spdx.value.exit_code == ExitCode.CONTRACT_ERROR

    # 2. Missing GPU backend when require_gpu=True -> BackendUnavailableError (ExitCode 30)
    with pytest.raises(BackendUnavailableError) as exc_gpu:
        enforce_micro_groom_commercial_and_backend_policy(
            commercial_only=True,
            require_gpu=True,
            serving_client=None,
        )
    assert exc_gpu.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    # 3. is_mock=True fake-green execution -> BackendUnavailableError (ExitCode 30)
    with pytest.raises(BackendUnavailableError) as exc_mock:
        enforce_micro_groom_commercial_and_backend_policy(
            commercial_only=True,
            is_mock=True,
        )
    assert exc_mock.value.exit_code == ExitCode.BACKEND_UNAVAILABLE
