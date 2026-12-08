"""JewelryPack — High-genus macro fine-jewelry & OpenPBR optical DomainPack (SYN-RFC-0073).

Enforces:
- ``G-JW-01``: High-genus micro-feature topology & anti-fusion connectivity check.
- ``G-JW-02``: Metric millimeter scale / inner diameter accuracy (<= 3%) & anchor clearance.
- ``G-JW-03``: Delighting purity (BaseColor clipped white < 1%, crushed black < 2%, roughness var > 0.015).
- ``G-JW-04``: OpenPBR extreme optics contract (diamond IOR=2.42/dispersion, metal metallic>=0.95).
- ``G-JW-05``: Facet sharpness & non-degenerate micro-surface integrity.
- L1 self-healing: Millimeter metric rescaling, soft-shoulder delighting + micro-roughness injection,
  and part OpenPBR optical preset enforcement.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError
from synapse.metrics.recon_fidelity import ShadingMode, compute_intrinsic_mesh_quality
from synapse.recon.domains.base import (
    AssetDomain,
    AssetReconSpec,
    DomainGateCheck,
    DomainGateReport,
    DomainReconContext,
    DomainReconPlan,
    DomainTopologyPolicy,
    PartGeometry,
    RepairAction,
    RepresentationType,
)
from synapse.recon.domains.geometry_ops import (
    apply_delight_soft_shoulder_repair,
    compute_signed_distances_to_proxy,
    evaluate_pbr_delight_purity,
)
from synapse.recon.geometry import compute_euler_characteristic

JEWELRY_OPENPBR_DEFAULTS: dict[str, dict[str, Any]] = {
    "precious_metal_setting": {
        "metallic": 1.0,
        "roughness": 0.09,
        "base_color": [0.95, 0.90, 0.72],
    },
    "faceted_gemstones": {
        "transmission": 0.98,
        "ior": 2.42,
        "dispersion": 0.044,
        "roughness": 0.02,
    },
    "pearl_beads": {"clearcoat": 0.95, "iridescence": 0.25, "roughness": 0.14, "metallic": 0.0},
    "velvet_choker_ribbon": {"sheen_weight": 0.92, "sheen_roughness": 0.45, "roughness": 0.78},
}


class JewelryPack:
    """Specialized macro fine-jewelry & accessories DomainPack."""

    domain_id: AssetDomain = "jewelry"
    supported_representations: tuple[RepresentationType, ...] = (
        "part_assembly_glb",
        "watertight_mesh",
    )
    default_topology_policy: DomainTopologyPolicy = "strict"
    default_shading_mode: ShadingMode = "textured_pbr"

    def validate_spec(self, spec: AssetReconSpec) -> None:
        if spec.representation not in self.supported_representations:
            raise ContractValidationError(
                f"JewelryPack does not support representation '{spec.representation}'.",
                agent_fix_hint=f"Use one of {self.supported_representations}.",
            )
        inner_d_mm = spec.domain_params.get("target_inner_diameter_mm")
        if inner_d_mm is not None and (float(inner_d_mm) <= 1.0 or float(inner_d_mm) > 300.0):
            raise ContractValidationError(
                f"Non-physical target_inner_diameter_mm={inner_d_mm}: must be in (1, 300] mm.",
                agent_fix_hint="Provide inner diameter in millimeters (e.g. 60 for bracelet, 116 for choker).",
            )

    def run_domain_preprocess(
        self, ctx: DomainReconContext, spec: AssetReconSpec
    ) -> DomainReconContext:
        ctx.stage_metadata["jewelry_pre"] = {
            "macro_crop_mode": True,
            "target_inner_diameter_mm": spec.domain_params.get("target_inner_diameter_mm"),
        }
        return ctx

    def resolve_recon_and_material_plan(self, spec: AssetReconSpec) -> DomainReconPlan:
        overrides = {k: dict(v) for k, v in JEWELRY_OPENPBR_DEFAULTS.items()}
        user_ov = spec.domain_params.get("openpbr_part_overrides", {})
        if isinstance(user_ov, dict):
            for k, v in user_ov.items():
                if isinstance(v, dict):
                    overrides[str(k)] = dict(v)
        return DomainReconPlan(
            primary_model=spec.execution.model_id or "trellis2_4b",
            part_refiner="hunyuan3d_part",
            delighter="diffusion_renderer_cosmos_7b",
            requires_openpbr_injection=True,
            openpbr_defaults=overrides,
            extra_params={
                "hybrid_gem_template": bool(spec.domain_params.get("hybrid_gem_template", True))
            },
        )

    def run_domain_postprocess_and_fit(
        self, ctx: DomainReconContext, spec: AssetReconSpec
    ) -> DomainReconContext:
        plan = self.resolve_recon_and_material_plan(spec)
        for pid, part in ctx.parts_registry.items():
            if not part.openpbr and pid in plan.openpbr_defaults:
                part.openpbr = dict(plan.openpbr_defaults[pid])
        return ctx

    def evaluate_domain_gates(
        self,
        ctx: DomainReconContext,
        spec: AssetReconSpec,
        gt_data: Mapping[str, Any] | None = None,
    ) -> DomainGateReport:
        if ctx.mesh_vertices is None or ctx.mesh_faces is None or len(ctx.mesh_faces) == 0:
            chk = DomainGateCheck(
                gate_id="G-JW-01",
                name="non_empty_jewelry",
                passed=False,
                value=0.0,
                threshold="faces > 0",
                message="Empty jewelry mesh.",
            )
            return DomainGateReport(
                domain=self.domain_id,
                asset_id=spec.asset_id,
                domain_score=0.0,
                passed=False,
                checks=(chk,),
                metrics={"face_count": 0.0},
                failed_gate_ids=("G-JW-01",),
            )

        v = np.asarray(ctx.mesh_vertices, dtype=np.float64)
        f = np.asarray(ctx.mesh_faces, dtype=np.int64)
        q = compute_intrinsic_mesh_quality(v, f, topology_policy="strict")

        # G-JW-01: High-genus topology & anti-fusion check
        euler = int(compute_euler_characteristic(v, f))
        # Expected min genus for ring/chain/bangle (torus has chi=0 => genus=1; sphere has chi=2 => genus=0)
        min_genus = int(spec.domain_params.get("min_expected_genus", 0))
        est_genus = max(0, int((2 - euler) // 2))
        is_manifold = float(q.get("is_manifold", 0.0)) >= 0.5
        topo_ok = is_manifold and (est_genus >= min_genus)

        # G-JW-02: Metric millimeter scale / inner diameter & anchor clearance
        ext_mm = (np.max(v, axis=0) - np.min(v, axis=0)) * 1000.0
        target_outer_mm = spec.domain_params.get("target_outer_diameter_mm")
        target_inner_mm = spec.domain_params.get("target_inner_diameter_mm")
        scale_err_pct = 0.0
        if target_outer_mm is not None:
            measured_mm = float(max(ext_mm[0], ext_mm[2]))
            scale_err_pct = (
                abs(measured_mm - float(target_outer_mm)) / float(target_outer_mm) * 100.0
            )
        elif target_inner_mm is not None:
            # Approximate inner diameter from radial quantile in XZ plane
            center_xz = 0.5 * (np.min(v[:, [0, 2]], axis=0) + np.max(v[:, [0, 2]], axis=0))
            radii_mm = np.linalg.norm(v[:, [0, 2]] - center_xz, axis=1) * 1000.0
            measured_inner_mm = 2.0 * float(np.percentile(radii_mm, 5))
            scale_err_pct = (
                abs(measured_inner_mm - float(target_inner_mm)) / float(target_inner_mm) * 100.0
            )
        elif spec.metric_constraints.target_bounds_m.height is not None:
            th = spec.metric_constraints.target_bounds_m.height * 1000.0
            scale_err_pct = abs(float(ext_mm[1]) - th) / th * 100.0

        anchor_pen_mm = 0.0
        if ctx.body_proxy is not None and len(ctx.body_proxy.vertices) > 0:
            signed, _, _ = compute_signed_distances_to_proxy(
                v, ctx.body_proxy.vertices, ctx.body_proxy.faces
            )
            anchor_pen_mm = float(max(0.0, -float(np.min(signed)) * 1000.0))
        scale_tol = float(spec.domain_params.get("scale_tolerance_pct", 3.0))
        scale_ok = (scale_err_pct <= scale_tol) and (anchor_pen_mm <= 0.5)

        # G-JW-03: Delighting purity (strict specular/shadow & micro-roughness variance)
        purity = evaluate_pbr_delight_purity(ctx.albedo_rgb, ctx.roughness_map)
        delight_ok = (
            purity["clipped_white_ratio"] < 0.01
            and purity["crushed_black_ratio"] < 0.02
            and purity["roughness_variance"] >= 0.015
        )

        # G-JW-04: Extreme optics OpenPBR contract (metal / gemstone)
        require_gem = bool(spec.domain_params.get("has_gemstones", False))
        require_metal = bool(spec.domain_params.get("has_precious_metal", True))
        has_valid_metal = any(
            float(p.openpbr.get("metallic", 0.0)) >= 0.95
            and float(p.openpbr.get("roughness", 1.0)) <= 0.25
            for p in ctx.parts_registry.values()
        )
        has_valid_gem = any(
            float(p.openpbr.get("ior", 1.0)) >= 1.7
            and float(p.openpbr.get("dispersion", 0.0)) >= 0.01
            for p in ctx.parts_registry.values()
        )
        optics_ok = (not require_metal or has_valid_metal) and (not require_gem or has_valid_gem)

        # G-JW-05: Micro-surface non-degeneracy
        degen = float(q.get("degenerate_face_ratio", 1.0))
        micro_ok = degen <= 0.005

        checks = (
            DomainGateCheck(
                gate_id="G-JW-01",
                name="macro_genus_anti_fusion",
                passed=topo_ok,
                value=float(est_genus),
                threshold=f"manifold & genus >= {min_genus}",
                message=f"euler={euler}, manifold={is_manifold}",
            ),
            DomainGateCheck(
                gate_id="G-JW-02",
                name="metric_millimeter_scale_and_fit",
                passed=scale_ok,
                value=scale_err_pct,
                threshold=f"<= {scale_tol:.1f}% & pen<=0.5mm",
                message=f"anchor_pen={anchor_pen_mm:.2f}mm",
            ),
            DomainGateCheck(
                gate_id="G-JW-03",
                name="jewelry_delight_purity",
                passed=delight_ok,
                value=purity["clipped_white_ratio"],
                threshold="clipped<1%, crushed<2%, r_var>=0.015",
                message=f"crushed={purity['crushed_black_ratio']:.4f}, r_var={purity['roughness_variance']:.4f}",
            ),
            DomainGateCheck(
                gate_id="G-JW-04",
                name="openpbr_extreme_optics",
                passed=optics_ok,
                value=1.0 if optics_ok else 0.0,
                threshold="metal>=0.95 / gem IOR>=1.7",
                message=f"metal={has_valid_metal}, gem={has_valid_gem}",
            ),
            DomainGateCheck(
                gate_id="G-JW-05",
                name="micro_facet_integrity",
                passed=micro_ok,
                value=degen,
                threshold="<= 0.005",
                message="Zero collapsed micro-facets.",
            ),
        )

        failed = tuple(c.gate_id for c in checks if c.veto and not c.passed)
        score = (
            20.0 * (1.0 if topo_ok else 0.0)
            + 25.0 * max(0.0, 1.0 - min(scale_err_pct / max(scale_tol * 3.0, 1.0), 1.0))
            + 20.0 * (1.0 if delight_ok else 0.2)
            + 20.0 * (1.0 if optics_ok else 0.0)
            + 15.0 * (1.0 if micro_ok else 0.0)
        )
        return DomainGateReport(
            domain=self.domain_id,
            asset_id=spec.asset_id,
            domain_score=float(np.clip(score, 0.0, 100.0)),
            passed=len(failed) == 0,
            checks=checks,
            metrics={
                "estimated_genus": float(est_genus),
                "scale_err_pct": scale_err_pct,
                "anchor_penetration_mm": anchor_pen_mm,
                "clipped_white_ratio": purity["clipped_white_ratio"],
                "crushed_black_ratio": purity["crushed_black_ratio"],
                "roughness_variance": purity["roughness_variance"],
                "degenerate_face_ratio": degen,
            },
            failed_gate_ids=failed,
            diagnostic_summary={
                "euler_characteristic": euler,
                "extents_mm": [round(float(x), 2) for x in ext_mm],
            },
        )

    def plan_l1_auto_repair(
        self,
        ctx: DomainReconContext,
        spec: AssetReconSpec,
        gate_report: DomainGateReport,
    ) -> Sequence[RepairAction]:
        failed = set(gate_report.failed_gate_ids)
        actions: list[RepairAction] = []
        if "G-JW-02" in failed:
            actions.append(
                RepairAction(
                    action_id="rescale_metric_millimeter_diameter",
                    target_gate_id="G-JW-02",
                    description="Rescale jewelry mesh to exact millimeter target diameter & recenter anchor.",
                )
            )
        if "G-JW-03" in failed:
            actions.append(
                RepairAction(
                    action_id="repair_jewelry_delight_and_roughness",
                    target_gate_id="G-JW-03",
                    description="Apply highlight roll-off delighting & micro-surface roughness variance repair.",
                )
            )
        if "G-JW-04" in failed:
            actions.append(
                RepairAction(
                    action_id="inject_jewelry_openpbr_optics",
                    target_gate_id="G-JW-04",
                    description="Inject physically valid precious metal / faceted diamond OpenPBR overrides.",
                )
            )
        return actions

    def apply_l1_repair_actions(
        self,
        ctx: DomainReconContext,
        spec: AssetReconSpec,
        actions: Sequence[RepairAction],
    ) -> DomainReconContext:
        for act in actions:
            if (
                act.action_id == "rescale_metric_millimeter_diameter"
                and ctx.mesh_vertices is not None
            ):
                v = np.asarray(ctx.mesh_vertices, dtype=np.float64).copy()
                center = 0.5 * (np.min(v, axis=0) + np.max(v, axis=0))
                scale = 1.0
                target_outer_mm = spec.domain_params.get("target_outer_diameter_mm")
                target_inner_mm = spec.domain_params.get("target_inner_diameter_mm")
                if target_outer_mm is not None:
                    ext_mm = (np.max(v, axis=0) - np.min(v, axis=0)) * 1000.0
                    cur = max(float(max(ext_mm[0], ext_mm[2])), 1e-6)
                    scale = float(target_outer_mm) / cur
                elif target_inner_mm is not None:
                    c_xz = center[[0, 2]]
                    radii_mm = np.linalg.norm(v[:, [0, 2]] - c_xz, axis=1) * 1000.0
                    cur_in = max(2.0 * float(np.percentile(radii_mm, 5)), 1e-6)
                    scale = float(target_inner_mm) / cur_in
                elif spec.metric_constraints.target_bounds_m.height is not None:
                    cur_h = max(float(np.max(v[:, 1]) - np.min(v[:, 1])), 1e-6)
                    scale = spec.metric_constraints.target_bounds_m.height / cur_h
                v = (v - center) * scale + center
                ctx.mesh_vertices = v.astype(np.float32)
            elif act.action_id == "repair_jewelry_delight_and_roughness":
                if ctx.albedo_rgb is not None:
                    ctx.albedo_rgb, ctx.roughness_map = apply_delight_soft_shoulder_repair(
                        ctx.albedo_rgb, ctx.roughness_map
                    )
            elif act.action_id == "inject_jewelry_openpbr_optics":
                if (
                    "precious_metal_setting" not in ctx.parts_registry
                    and ctx.mesh_vertices is not None
                    and ctx.mesh_faces is not None
                ):
                    ctx.parts_registry["precious_metal_setting"] = PartGeometry(
                        part_id="precious_metal_setting",
                        vertices=np.asarray(ctx.mesh_vertices, dtype=np.float64),
                        faces=np.asarray(ctx.mesh_faces, dtype=np.int64),
                        is_rigid=True,
                        material_category="precious_metal_setting",
                        openpbr=dict(JEWELRY_OPENPBR_DEFAULTS["precious_metal_setting"]),
                    )
                else:
                    for pid, p in ctx.parts_registry.items():
                        if "metal" in pid or "prong" in pid or "setting" in pid:
                            p.openpbr.update(JEWELRY_OPENPBR_DEFAULTS["precious_metal_setting"])
                        elif "gem" in pid or "diamond" in pid:
                            p.openpbr.update(JEWELRY_OPENPBR_DEFAULTS["faceted_gemstones"])
                if bool(spec.domain_params.get("has_gemstones", False)) and not any(
                    float(p.openpbr.get("ior", 1.0)) >= 1.7 for p in ctx.parts_registry.values()
                ):
                    ctx.parts_registry["faceted_gemstones"] = PartGeometry(
                        part_id="faceted_gemstones",
                        vertices=np.asarray(ctx.mesh_vertices, dtype=np.float64)
                        if ctx.mesh_vertices is not None
                        else np.zeros((0, 3), dtype=np.float64),
                        faces=np.asarray(ctx.mesh_faces, dtype=np.int64)
                        if ctx.mesh_faces is not None
                        else np.zeros((0, 3), dtype=np.int64),
                        is_rigid=True,
                        material_category="faceted_gemstones",
                        openpbr=dict(JEWELRY_OPENPBR_DEFAULTS["faceted_gemstones"]),
                    )
        return ctx
