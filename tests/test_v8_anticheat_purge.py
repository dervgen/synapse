# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""NEG-V8-03 anti-fake-green & anti-self-comparison regression tests (PLAN-M92-M96 PR-M92-03)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.couture.bench import GlbPartMesh, _check_mikk_tangent_continuity
from synapse.errors import BackendUnavailableError, ExitCode, NotImplementedStageError
from synapse.morph.controller import MorphRunResult
from synapse.morph.metrics_report import build_measured_metrics_payload
from synapse.morph.schemas import DualLevelFreezeSpec, ImageReference, MorphTargetSpec
from synapse.physics.skeleton_recovery import (
    Humanoid53SkeletonFitter,
    recover_hand_towel_grasp_pins,
)
from synapse.recon.delight import decompose_intrinsic
from synapse.recon.domains.apparel import ApparelPack
from synapse.recon.domains.base import AssetReconSpec, DomainReconContext, StrandCurveBundle
from synapse.recon.domains.footwear import FootwearPack
from synapse.recon.domains.geometry_ops import (
    apply_delight_soft_shoulder_repair,
    evaluate_pbr_delight_purity,
)
from synapse.recon.domains.hair_groom import HairGroomPack
from synapse.recon.domains.jewelry import JewelryPack
from synapse.recon.multiview import Hunyuan3DReconstructionAdapter, TrellisReconstructionAdapter


def test_neg_v8_03_morph_http_never_fabricates_unmeasured_metrics() -> None:
    """build_measured_metrics_payload emits None for unmeasured metrics (never fabricates 0.85/5/1.5)."""
    spec = MorphTargetSpec(
        task_id="unmeasured_probe",
        category="character_hand",
        base_asset_uri="/tmp/hand.glb",
        image_refs=(ImageReference(image_uri="/tmp/hand.png", view_hint="front"),),
    )
    run_res = MorphRunResult(
        task_id="unmeasured_probe",
        category="character_hand",
        resolved_base_uri="/tmp/hand.glb",
        selected_initial_route="M1-B",
        final_route="M1-B",
        license_lane="commercial",
        freeze_spec=DualLevelFreezeSpec(
            frozen_scope_paths=(),
            frozen_region_ids=(),
            max_frozen_vertex_disp_mm=0.05,
        ),
        iterations=(),
        final_gate_report=None,
        final_diff_report=None,
        diagnostic_hotspots=(),
        status="converged",
        exit_code=0,
        total_wall_clock_sec=0.1,
        rolled_back_to_base=False,
        committed_tx_group_id=None,
        conflict_warnings=(),
        message="ok",
    )
    metrics = build_measured_metrics_payload(
        spec=spec,
        run_res=run_res,
        renderer_backend="cpu_preview_rasterizer",
        output_glb_path=None,
    )
    assert metrics["measured"] is False
    assert metrics["ssim"] is None
    assert metrics["lpips"] is None
    assert metrics["microsurfaceTieredEntropyPassed"] is None
    assert metrics["hand"]["measured"] is False
    assert metrics["hand"]["digitCount"] is None
    assert metrics["hand"]["palmChiralityValid"] is None


def test_neg_v8_03_delight_uses_sh_irradiance_not_tautological_division() -> None:
    """decompose_intrinsic computes real SH relighting specular & delta_e (not rad/s*s == rad)."""
    h, w = 32, 32
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Normal hemisphere + sharp specular highlight spike that 2nd-order SH cannot represent
    nx = (xx - w / 2.0) / (w / 2.0)
    ny = (yy - h / 2.0) / (h / 2.0)
    nz = np.sqrt(np.clip(1.0 - 0.5 * (nx * nx + ny * ny), 0.1, 1.0))
    nrm = np.stack([nx, ny, nz], axis=-1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)

    rad = np.full((h, w, 3), 0.35, dtype=np.float32)
    rad[12:18, 12:18, :] = 0.95  # localized specular highlight
    res = decompose_intrinsic(rad, normal=nrm)
    assert float(np.max(res.specular)) > 1e-3, "Specular highlight was erased by tautology!"
    assert float(res.delta_e_residual) > 0.0, "SH relighting delta_e_residual collapsed to 0!"


def test_neg_v8_03_foundary_gen3d_adapters_fail_closed_instead_of_uv_sphere() -> None:
    """TrellisReconstructionAdapter / Hunyuan3DReconstructionAdapter fail closed (ExitCode 30) without client."""
    kf = np.zeros((2, 16, 16, 3), dtype=np.float32)
    for cls in (TrellisReconstructionAdapter, Hunyuan3DReconstructionAdapter):
        adp = cls(foundary_client=None)
        with pytest.raises(BackendUnavailableError) as exc_info:
            adp.reconstruct(kf)
        assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    # When a client IS provided, encoded keyframes MUST be transmitted in inputs
    seen_inputs: list[dict[str, Any]] = []

    class _MockClient:
        def infer(self, _svc: str, inputs: dict[str, Any]) -> dict[str, Any]:
            seen_inputs.append(inputs)
            return {
                "vertices": np.zeros((4, 3), dtype=np.float32),
                "faces": np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int32),
            }

    mesh = TrellisReconstructionAdapter(foundary_client=_MockClient()).reconstruct(kf)
    assert mesh.vertices.shape == (4, 3)
    assert "keyframes" in seen_inputs[0]
    assert seen_inputs[0]["keyframes"].get("__ndarray__") is True


def test_neg_v8_03_couture_rejects_missing_tangent_attribute() -> None:
    """_check_mikk_tangent_continuity fails honestly when TANGENT attribute is absent."""
    part_no_tan = GlbPartMesh(
        part_name="bodice",
        positions=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64),
        indices=np.array([[0, 1, 2]], dtype=np.int64),
        normals=np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float64),
        uvs=np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float64),
        tangents=None,
        material_name="silk",
        base_color_factor=(0.4, 0.3, 0.3, 1.0),
        metallic_factor=0.0,
        roughness_factor=0.5,
    )
    ok, _err, reasons = _check_mikk_tangent_continuity(part_no_tan)
    assert ok is False
    assert any("missing explicit MikkTSpace TANGENT" in r for r in reasons)


def test_neg_v8_03_physics_external_smplx_and_towel_grasp_refuse_fake_labels(
    tmp_path: Path,
) -> None:
    """fit_external_smplx and recover_hand_towel_grasp_pins never stamp external labels on procedural stubs."""
    fitter = Humanoid53SkeletonFitter(external_smplx_dir=str(tmp_path))
    verts = np.zeros((2, 16, 3), dtype=np.float32)
    with pytest.raises((BackendUnavailableError, NotImplementedStageError)):
        fitter.fit_external_smplx(verts)

    lh = np.array([[0.0, 1.0, 0.0], [0.1, 1.0, 0.0]], dtype=np.float64)
    rh = np.array([[0.3, 1.0, 0.0], [0.4, 1.0, 0.0]], dtype=np.float64)
    with pytest.raises(NotImplementedStageError) as exc_grasp:
        recover_hand_towel_grasp_pins(lh, rh, external_unidexgrasp_dir=str(tmp_path))
    assert exc_grasp.value.exit_code == ExitCode.NOT_IMPLEMENTED

    # Default procedural mode is transparently labeled and marks measured_slip=False
    proc = recover_hand_towel_grasp_pins(lh, rh)
    assert proc.grasp_model_source == "procedural_anatomical_pinch"
    assert proc.measured_slip is False


def test_neg_v8_03_domain_packs_close_missing_texture_proxy_and_clone_cheats() -> None:
    """Domain packs fail missing textures/proxies and refuse sin*cos noise or raw-mesh part cloning."""
    # 1. Missing albedo fails instead of returning 0.0 clipped / 0.025 roughness_variance
    purity_missing = evaluate_pbr_delight_purity(None, None)
    assert purity_missing["measured"] == 0.0
    assert purity_missing["clipped_white_ratio"] == 1.0
    assert purity_missing["roughness_variance"] == 0.0

    # 2. Flat albedo + flat roughness must NOT receive synthetic sin*cos noise
    flat_alb = np.full((16, 16, 3), 0.5, dtype=np.float32)
    flat_rough = np.full((16, 16), 0.4, dtype=np.float32)
    _, repaired_rough = apply_delight_soft_shoulder_repair(flat_alb, flat_rough)
    assert repaired_rough is not None
    assert float(np.var(repaired_rough)) < 1e-9

    # 3. Missing scalp/head proxy fails G-HR-01 and G-HR-02 (no auto-pass)
    hair_pack = HairGroomPack()
    spec_hair = AssetReconSpec(
        asset_id="h1",
        domain="hair_groom",
        representation="strand_curves",
        spdx_license="Apache-2.0",
    )
    strands = np.zeros((10, 4, 3), dtype=np.float32)
    strands[:, :, 1] = np.linspace(0.0, -0.1, 4)[None, :]
    strands[:, :, 0] = np.linspace(-0.05, 0.05, 10)[:, None]
    ctx_hair = DomainReconContext(
        asset_id="h1",
        views_rgba=[],
        camera_rig={},
        strand_curves=StrandCurveBundle(
            strands=strands,
            root_uvs=np.zeros((10, 2), dtype=np.float32),
        ),
    )
    hr_report = hair_pack.evaluate_domain_gates(ctx_hair, spec_hair)
    assert "G-HR-01" in hr_report.failed_gate_ids
    assert "G-HR-02" in hr_report.failed_gate_ids

    # 4. Missing body_proxy + missing albedo fails Apparel G-AP-02 and G-AP-05
    apparel_pack = ApparelPack()
    spec_ap = AssetReconSpec(
        asset_id="a1",
        domain="apparel",
        sub_category="sheer_organza",
        representation="open_shell_mesh",
        spdx_license="Apache-2.0",
    )
    v_quad = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    f_quad = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    ctx_ap = DomainReconContext(
        asset_id="a1", views_rgba=[], camera_rig={}, mesh_vertices=v_quad, mesh_faces=f_quad
    )
    ap_report = apparel_pack.evaluate_domain_gates(ctx_ap, spec_ap)
    assert "G-AP-02" in ap_report.failed_gate_ids
    assert "G-AP-05" in ap_report.failed_gate_ids

    # 5. Jewelry & Footwear L1 repair must NOT clone whole raw mesh into fake gemstone / crystal_vamp
    from synapse.recon.domains.base import RepairAction

    jw_pack = JewelryPack()
    spec_jw = AssetReconSpec(
        asset_id="j1",
        domain="jewelry",
        representation="part_assembly_glb",
        domain_params={"has_gemstones": True},
        spdx_license="Apache-2.0",
    )
    ctx_jw = DomainReconContext(
        asset_id="j1", views_rgba=[], camera_rig={}, mesh_vertices=v_quad, mesh_faces=f_quad
    )
    jw_pack.apply_l1_repair_actions(
        ctx_jw,
        spec_jw,
        [
            RepairAction(
                action_id="inject_jewelry_openpbr_optics",
                target_gate_id="G-JW-02",
                description="test",
            )
        ],
    )
    assert "faceted_gemstones" not in ctx_jw.parts_registry

    fw_pack = FootwearPack()
    spec_fw = AssetReconSpec(
        asset_id="f1",
        domain="footwear",
        sub_category="crystal_stiletto",
        representation="part_assembly_glb",
        spdx_license="Apache-2.0",
    )
    ctx_fw = DomainReconContext(
        asset_id="f1", views_rgba=[], camera_rig={}, mesh_vertices=v_quad, mesh_faces=f_quad
    )
    fw_pack.apply_l1_repair_actions(
        ctx_fw,
        spec_fw,
        [
            RepairAction(
                action_id="inject_footwear_openpbr_parts",
                target_gate_id="G-FW-04",
                description="test",
            )
        ],
    )
    assert "crystal_vamp" not in ctx_fw.parts_registry
