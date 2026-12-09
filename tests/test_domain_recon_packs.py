"""Unit tests for unified AssetReconSpec, 5 DomainPacks, hard gates & Tier-0 L1 self-healing."""

from __future__ import annotations

import numpy as np
import pytest
from synapse.bench.domain_recon_bench import build_procedural_domain_context
from synapse.errors import ContractValidationError, ExitCode
from synapse.recon.domains import (
    AssetReconExecution,
    AssetReconSpec,
    DomainReconContext,
    MetricBoundsM,
    MetricConstraints,
    get_domain_pack,
    list_domain_packs,
    run_domain_recon_pipeline,
    validate_asset_recon_spec,
)


def test_builtin_domain_packs_registered() -> None:
    packs = list_domain_packs()
    ids = {str(p["domain_id"]) for p in packs}
    assert {"generic_rigid", "hair_groom", "apparel", "footwear", "jewelry"} <= ids
    for dom in ("generic_rigid", "hair_groom", "apparel", "footwear", "jewelry"):
        assert get_domain_pack(dom).domain_id == dom


def test_unknown_domain_and_non_commercial_spdx_fail_closed() -> None:
    with pytest.raises(ContractValidationError):
        get_domain_pack("nonexistent_domain")

    spec = AssetReconSpec(
        asset_id="bad_lic_01",
        domain="footwear",
        representation="part_assembly_glb",
        spdx_license="GPL-3.0-only",
        execution=AssetReconExecution(commercial_only=True),
    )
    with pytest.raises(ContractValidationError, match="NEG-RB01"):
        validate_asset_recon_spec(spec)


def test_domain_spec_validation_rejects_invalid_representation_or_policy() -> None:
    # Hair forbids watertight_mesh
    bad_hair = AssetReconSpec(
        asset_id="bad_hair",
        domain="hair_groom",
        representation="watertight_mesh",
    )
    with pytest.raises(ContractValidationError):
        validate_asset_recon_spec(bad_hair)

    # Apparel forbids strict watertight policy (NEG-RB06)
    bad_apparel = AssetReconSpec(
        asset_id="bad_apparel",
        domain="apparel",
        representation="open_shell_mesh",
        topology_policy="strict",
    )
    with pytest.raises(ContractValidationError):
        validate_asset_recon_spec(bad_apparel)

    # Footwear forbids non-physical 0.5m heel height
    bad_shoe = AssetReconSpec(
        asset_id="bad_shoe",
        domain="footwear",
        representation="part_assembly_glb",
        domain_params={"heel_height_m": 0.5},
    )
    with pytest.raises(ContractValidationError):
        validate_asset_recon_spec(bad_shoe)

    # Jewelry forbids non-physical inner diameter
    bad_jewelry = AssetReconSpec(
        asset_id="bad_jewelry",
        domain="jewelry",
        representation="part_assembly_glb",
        domain_params={"target_inner_diameter_mm": 0.2},
    )
    with pytest.raises(ContractValidationError):
        validate_asset_recon_spec(bad_jewelry)


def test_generic_rigid_clean_and_l1_bounds_repair() -> None:
    spec = AssetReconSpec(
        asset_id="rigid_sphere_01",
        domain="generic_rigid",
        representation="watertight_mesh",
        metric_constraints=MetricConstraints(
            target_bounds_m=MetricBoundsM(width=0.5, height=0.5, length=0.5),
            bounds_tolerance_pct=5.0,
        ),
    )
    ctx, _ = build_procedural_domain_context(spec)
    res_clean = run_domain_recon_pipeline(spec, ctx)
    assert res_clean.passed
    assert res_clean.triage == "L0_PASS"
    assert res_clean.exit_code == int(ExitCode.OK)

    # Scale mesh by 1.3x to trigger G-GR-05 and verify L1 auto-repair recovers it
    ctx_bad, _ = build_procedural_domain_context(spec)
    assert ctx_bad.mesh_vertices is not None
    ctx_bad.mesh_vertices = (ctx_bad.mesh_vertices * 1.3).astype(np.float32)
    res_rep = run_domain_recon_pipeline(spec, ctx_bad)
    assert not res_rep.initial_domain_report.passed
    assert "G-GR-05" in res_rep.initial_domain_report.failed_gate_ids
    assert res_rep.passed
    assert res_rep.triage == "L1_REPAIRED_PASS"
    assert len(res_rep.repair_history) >= 1


def test_hair_groom_clean_cards_and_l1_scalp_sdf_repair() -> None:
    # 1. Hair cards baking + orientation map extraction
    spec_cards = AssetReconSpec(
        asset_id="hair_cards_01",
        domain="hair_groom",
        representation="hair_cards",
        topology_policy="curve_bundle",
        wearable_slot="hair_scalp",
    )
    ctx_c, gt_c = build_procedural_domain_context(spec_cards)
    res_c = run_domain_recon_pipeline(spec_cards, ctx_c, gt_data=gt_c)
    assert res_c.passed
    assert res_c.triage == "L0_PASS"
    assert ctx_c.orientation_maps is not None and len(ctx_c.orientation_maps) == 1
    assert ctx_c.mesh_vertices is not None and len(ctx_c.mesh_vertices) > 0

    # 2. Degraded detached roots + skull penetration -> L1 repair fixes both
    spec_strands = AssetReconSpec(
        asset_id="hair_strands_degraded",
        domain="hair_groom",
        representation="strand_curves",
        topology_policy="curve_bundle",
        wearable_slot="hair_scalp",
    )
    ctx_d, gt_d = build_procedural_domain_context(spec_strands, inject_degradation=True)
    res_d = run_domain_recon_pipeline(spec_strands, ctx_d, gt_data=gt_d)
    assert not res_d.initial_domain_report.passed
    assert "G-HR-01" in res_d.initial_domain_report.failed_gate_ids
    assert "G-HR-02" in res_d.initial_domain_report.failed_gate_ids
    assert res_d.passed
    assert res_d.triage == "L1_REPAIRED_PASS"
    assert res_d.domain_report.metrics["root_adhesion_ratio"] >= 0.98
    assert res_d.domain_report.metrics["penetration_ratio"] <= 0.005

    # 3. Empty hair bundle routes to L2_MANUAL_REFINE (exit 40)
    empty_ctx = DomainReconContext(
        asset_id="hair_empty",
        views_rgba=[],
        camera_rig={},
        domain="hair_groom",
        representation="strand_curves",
    )
    res_empty = run_domain_recon_pipeline(spec_strands, empty_ctx, allow_procedural_fallback=True)
    assert not res_empty.passed
    assert res_empty.triage == "L2_MANUAL_REFINE"
    assert res_empty.exit_code == int(ExitCode.CIRCUIT_BREAKER)


def test_apparel_open_boundary_and_l1_deintersection_delight_repair() -> None:
    spec = AssetReconSpec(
        asset_id="apparel_jacket_01",
        domain="apparel",
        sub_category="biker_leather_jacket",
        representation="part_assembly_glb",
        topology_policy="open_surface_allowed",
        wearable_slot="outerwear",
        domain_params={
            "min_open_boundary_loops": 2,
            "require_rigid_hardware_separation": True,
            "max_penetration_mm": 1.0,
        },
    )
    ctx_ok, _ = build_procedural_domain_context(spec, inject_degradation=False)
    res_ok = run_domain_recon_pipeline(spec, ctx_ok)
    assert res_ok.passed
    assert res_ok.triage == "L0_PASS"
    assert res_ok.domain_report.metrics["open_boundary_loops"] >= 2.0

    # Degraded penetrating cloth + blown specular highlights -> L1 repairs both
    ctx_bad, _ = build_procedural_domain_context(spec, inject_degradation=True)
    res_rep = run_domain_recon_pipeline(spec, ctx_bad)
    assert not res_rep.initial_domain_report.passed
    assert "G-AP-02" in res_rep.initial_domain_report.failed_gate_ids
    assert "G-AP-05" in res_rep.initial_domain_report.failed_gate_ids
    assert res_rep.passed
    assert res_rep.triage == "L1_REPAIRED_PASS"
    assert res_rep.domain_report.metrics["max_penetration_mm"] <= 1.0


def test_footwear_mirror_ground_and_crystal_openpbr_l1_repair() -> None:
    spec = AssetReconSpec(
        asset_id="footwear_crystal_01",
        domain="footwear",
        sub_category="crystal_stiletto",
        representation="part_assembly_glb",
        topology_policy="manifold_with_cavity",
        wearable_slot="footwear_pair",
        domain_params={"symmetry_mode": "mirror_pair_x", "heel_height_m": 0.108, "min_parts": 3},
    )
    ctx_bad, _ = build_procedural_domain_context(spec, inject_degradation=True)
    res = run_domain_recon_pipeline(spec, ctx_bad)
    assert not res.initial_domain_report.passed
    assert "G-FW-01" in res.initial_domain_report.failed_gate_ids
    assert "G-FW-03" in res.initial_domain_report.failed_gate_ids
    assert res.passed
    assert res.triage == "L1_REPAIRED_PASS"
    assert res.domain_report.metrics["mirror_symmetry_err_mm"] <= 0.1
    assert res.domain_report.metrics["ground_coplanarity_err_mm"] <= 1.0


def test_jewelry_macro_genus_metric_scale_delight_and_optics_l1_repair() -> None:
    spec = AssetReconSpec(
        asset_id="jewelry_diamond_ring_01",
        domain="jewelry",
        sub_category="diamond_ring",
        representation="part_assembly_glb",
        topology_policy="strict",
        wearable_slot="finger_ring",
        domain_params={
            "target_inner_diameter_mm": 17.0,
            "min_expected_genus": 1,
            "has_precious_metal": True,
            "has_gemstones": True,
        },
    )
    ctx_bad, _ = build_procedural_domain_context(spec, inject_degradation=True)
    res = run_domain_recon_pipeline(spec, ctx_bad)
    assert not res.initial_domain_report.passed
    assert {"G-JW-02", "G-JW-03", "G-JW-04"} <= set(res.initial_domain_report.failed_gate_ids)
    assert res.passed
    assert res.triage == "L1_REPAIRED_PASS"
    assert res.domain_report.metrics["estimated_genus"] >= 1.0
    assert res.domain_report.metrics["scale_err_pct"] <= 3.0
    assert res.domain_report.metrics["roughness_variance"] >= 0.015
