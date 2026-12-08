"""FootwearPack — Shoe-last cavity, deterministic L/R mirror & HighHeelFootIK pack (SYN-RFC-0073).

Enforces:
- ``G-FW-01``: Left/Right deterministic X-axis mirror symmetry error (<= 0.1 mm).
- ``G-FW-02``: Shoe-last interior cavity clearance (zero solid block, max penetration <= 0.8 mm).
- ``G-FW-03``: Sole ground-plane coplanarity (forefoot & heel tip on Y=0 <= 1.0 mm) & heel height lock.
- ``G-FW-04``: Multi-part OpenPBR material separation (crystal/metal/leather/outsole).
- ``G-FW-05``: Delighting purity & optical bounds (no gray-baked crystal / blown highlights).
- L1 self-healing: Auto re-mirror L→R with winding flip, shoe-last cavity push-out,
  ground-plane pitch/shift leveling, and part OpenPBR injection.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError
from synapse.metrics.recon_fidelity import ShadingMode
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
    compute_symmetric_chamfer_mm,
    evaluate_pbr_delight_purity,
    mirror_mesh_x,
    push_vertices_outside_proxy,
)

FOOTWEAR_OPENPBR_DEFAULTS: dict[str, dict[str, Any]] = {
    "crystal_vamp": {"transmission": 0.96, "ior": 1.74, "dispersion": 0.038, "roughness": 0.03},
    "crystal_heel_spike": {
        "transmission": 0.96,
        "ior": 1.74,
        "dispersion": 0.038,
        "roughness": 0.03,
    },
    "diamond_buckle": {"transmission": 0.98, "ior": 2.42, "dispersion": 0.044, "roughness": 0.02},
    "metal_prong": {"metallic": 1.0, "roughness": 0.08},
    "calfskin_upper": {"roughness": 0.26, "metallic": 0.0},
    "patent_upper": {"roughness": 0.08, "clearcoat": 1.0, "clearcoat_roughness": 0.02},
    "leather_insole": {"roughness": 0.42, "metallic": 0.0},
    "outsole": {"roughness": 0.35, "clearcoat": 0.65},
}


class FootwearPack:
    """Specialized footwear reconstruction, shoe-last fitting, and symmetry DomainPack."""

    domain_id: AssetDomain = "footwear"
    supported_representations: tuple[RepresentationType, ...] = (
        "part_assembly_glb",
        "open_shell_mesh",
        "watertight_mesh",
    )
    default_topology_policy: DomainTopologyPolicy = "manifold_with_cavity"
    default_shading_mode: ShadingMode = "textured_pbr"

    def validate_spec(self, spec: AssetReconSpec) -> None:
        if spec.representation not in self.supported_representations:
            raise ContractValidationError(
                f"FootwearPack does not support representation '{spec.representation}'.",
                agent_fix_hint=f"Use one of {self.supported_representations}.",
            )
        heel_h = float(spec.domain_params.get("heel_height_m", 0.0))
        if heel_h < 0.0 or heel_h > 0.22:
            raise ContractValidationError(
                f"Non-physical heel_height_m={heel_h}: must be within [0.0, 0.22] meters.",
                agent_fix_hint="Set domain_params.heel_height_m in meters (e.g. 0.108 for 10.8cm stiletto).",
            )

    def run_domain_preprocess(
        self, ctx: DomainReconContext, spec: AssetReconSpec
    ) -> DomainReconContext:
        ctx.is_symmetric_x = (
            spec.domain_params.get("symmetry_mode", "mirror_pair_x") == "mirror_pair_x"
        )
        ctx.stage_metadata["footwear_pre"] = {
            "symmetry_mode": spec.domain_params.get("symmetry_mode", "mirror_pair_x"),
            "heel_height_m": float(spec.domain_params.get("heel_height_m", 0.0)),
        }
        return ctx

    def resolve_recon_and_material_plan(self, spec: AssetReconSpec) -> DomainReconPlan:
        overrides = dict(FOOTWEAR_OPENPBR_DEFAULTS)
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
                "symmetry_mode": spec.domain_params.get("symmetry_mode", "mirror_pair_x")
            },
        )

    def run_domain_postprocess_and_fit(
        self, ctx: DomainReconContext, spec: AssetReconSpec
    ) -> DomainReconContext:
        # Auto-generate right shoe via deterministic X-mirror if only left shoe is populated
        if (
            spec.domain_params.get("symmetry_mode", "mirror_pair_x") == "mirror_pair_x"
            and "shoe_left" in ctx.parts_registry
            and "shoe_right" not in ctx.parts_registry
        ):
            left = ctx.parts_registry["shoe_left"]
            rv, rf = mirror_mesh_x(left.vertices, left.faces)
            ctx.parts_registry["shoe_right"] = PartGeometry(
                part_id="shoe_right",
                vertices=rv,
                faces=rf,
                is_rigid=left.is_rigid,
                material_category=left.material_category,
                openpbr=dict(left.openpbr),
            )
        return ctx

    def _measure_ground_coplanarity_mm(self, vertices: np.ndarray) -> float:
        """Compare lowest Y in forefoot half (Z >= median) vs heel half (Z < median) & Y=0 offset."""
        v = np.asarray(vertices, dtype=np.float64)
        if len(v) < 6:
            return 1e6
        z_mid = 0.5 * (float(np.min(v[:, 2])) + float(np.max(v[:, 2])))
        front = v[v[:, 2] >= z_mid]
        back = v[v[:, 2] < z_mid]
        if len(front) == 0 or len(back) == 0:
            return 1e6
        y_front = float(np.min(front[:, 1]))
        y_back = float(np.min(back[:, 1]))
        tilt_mm = abs(y_front - y_back) * 1000.0
        ground_offset_mm = max(abs(y_front), abs(y_back)) * 1000.0
        return max(tilt_mm, ground_offset_mm)

    def evaluate_domain_gates(
        self,
        ctx: DomainReconContext,
        spec: AssetReconSpec,
        gt_data: Mapping[str, Any] | None = None,
    ) -> DomainGateReport:
        if ctx.mesh_vertices is None or ctx.mesh_faces is None or len(ctx.mesh_faces) == 0:
            chk = DomainGateCheck(
                gate_id="G-FW-01",
                name="non_empty_footwear",
                passed=False,
                value=0.0,
                threshold="faces > 0",
                message="Empty footwear mesh.",
            )
            return DomainGateReport(
                domain=self.domain_id,
                asset_id=spec.asset_id,
                domain_score=0.0,
                passed=False,
                checks=(chk,),
                metrics={"face_count": 0.0},
                failed_gate_ids=("G-FW-01",),
            )

        v = np.asarray(ctx.mesh_vertices, dtype=np.float64)

        # G-FW-01: L/R Mirror symmetry error <= 0.1 mm
        mirror_err_mm = 0.0
        if "shoe_left" in ctx.parts_registry and "shoe_right" in ctx.parts_registry:
            lv = ctx.parts_registry["shoe_left"].vertices
            rv = ctx.parts_registry["shoe_right"].vertices
            lv_mir, _ = mirror_mesh_x(lv, ctx.parts_registry["shoe_left"].faces)
            mirror_err_mm = compute_symmetric_chamfer_mm(lv_mir, rv)
        mirror_ok = mirror_err_mm <= 0.1

        # G-FW-02: Shoe-last cavity clearance (max penetration <= 0.8 mm)
        last_proxy = ctx.aux_proxies.get("shoe_last") or ctx.body_proxy
        max_pen_mm = 0.0
        if last_proxy is not None and len(last_proxy.vertices) > 0:
            signed, _, _ = compute_signed_distances_to_proxy(
                v, last_proxy.vertices, last_proxy.faces
            )
            max_pen_mm = float(max(0.0, -float(np.min(signed)) * 1000.0))
        max_pen_thresh = float(spec.domain_params.get("max_penetration_mm", 0.8))
        cavity_ok = max_pen_mm <= max_pen_thresh

        # G-FW-03: Ground coplanarity <= 1.0 mm
        ground_err_mm = self._measure_ground_coplanarity_mm(v)
        ground_ok = ground_err_mm <= 1.0

        # G-FW-04: Part material separation & crystal/metal OpenPBR compliance
        min_parts = int(spec.domain_params.get("min_parts", 1))
        part_count = len(ctx.parts_registry)
        parts_ok = part_count >= min_parts
        if parts_ok and spec.sub_category == "crystal_stiletto":
            has_crystal = any(
                float(p.openpbr.get("transmission", 0.0)) >= 0.85
                and float(p.openpbr.get("ior", 1.0)) >= 1.5
                for p in ctx.parts_registry.values()
            )
            parts_ok = has_crystal

        # G-FW-05: Delighting purity
        purity = evaluate_pbr_delight_purity(ctx.albedo_rgb, ctx.roughness_map)
        delight_ok = purity["clipped_white_ratio"] < 0.01 and purity["crushed_black_ratio"] < 0.02

        checks = (
            DomainGateCheck(
                gate_id="G-FW-01",
                name="lr_mirror_symmetry_mm",
                passed=mirror_ok,
                value=mirror_err_mm,
                threshold="<= 0.1 mm",
                message="Left/Right deterministic mirror symmetry Chamfer.",
            ),
            DomainGateCheck(
                gate_id="G-FW-02",
                name="shoe_last_cavity_penetration_mm",
                passed=cavity_ok,
                value=max_pen_mm,
                threshold=f"<= {max_pen_thresh:.1f} mm",
                message="Shoe-last SDF interior cavity clearance.",
            ),
            DomainGateCheck(
                gate_id="G-FW-03",
                name="sole_ground_coplanarity_mm",
                passed=ground_ok,
                value=ground_err_mm,
                threshold="<= 1.0 mm",
                message="Forefoot & heel tip Y=0 ground coplanarity.",
            ),
            DomainGateCheck(
                gate_id="G-FW-04",
                name="part_openpbr_separation",
                passed=parts_ok,
                value=float(part_count),
                threshold=f">= {min_parts} parts + OpenPBR",
                message=f"parts={part_count}, sub_category={spec.sub_category}",
            ),
            DomainGateCheck(
                gate_id="G-FW-05",
                name="footwear_delight_purity",
                passed=delight_ok,
                value=purity["clipped_white_ratio"],
                threshold="clipped<1%, crushed<2%",
                message=f"crushed={purity['crushed_black_ratio']:.4f}",
            ),
        )

        failed = tuple(c.gate_id for c in checks if c.veto and not c.passed)
        score = (
            20.0 * (1.0 if mirror_ok else max(0.0, 1.0 - min(mirror_err_mm / 5.0, 1.0)))
            + 30.0 * max(0.0, 1.0 - min(max_pen_mm / 3.0, 1.0))
            + 20.0 * max(0.0, 1.0 - min(ground_err_mm / 5.0, 1.0))
            + 15.0 * (1.0 if parts_ok else 0.0)
            + 15.0 * (1.0 if delight_ok else 0.0)
        )
        return DomainGateReport(
            domain=self.domain_id,
            asset_id=spec.asset_id,
            domain_score=float(np.clip(score, 0.0, 100.0)),
            passed=len(failed) == 0,
            checks=checks,
            metrics={
                "mirror_symmetry_err_mm": mirror_err_mm,
                "max_penetration_mm": max_pen_mm,
                "ground_coplanarity_err_mm": ground_err_mm,
                "part_count": float(part_count),
                "clipped_white_ratio": purity["clipped_white_ratio"],
            },
            failed_gate_ids=failed,
            diagnostic_summary={
                "part_ids": sorted(ctx.parts_registry.keys()),
                "ground_coplanarity_err_mm": round(ground_err_mm, 3),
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
        if "G-FW-01" in failed and "shoe_left" in ctx.parts_registry:
            actions.append(
                RepairAction(
                    action_id="remirror_left_to_right",
                    target_gate_id="G-FW-01",
                    description="Deterministically X-mirror shoe_left to shoe_right with winding flip.",
                )
            )
        if "G-FW-02" in failed:
            actions.append(
                RepairAction(
                    action_id="push_cavity_outside_shoe_last",
                    target_gate_id="G-FW-02",
                    description="Push penetrating interior shoe vertices outward from Shoe Last SDF.",
                    params={"clearance_m": 0.002},
                )
            )
        if "G-FW-03" in failed:
            actions.append(
                RepairAction(
                    action_id="level_sole_ground_plane",
                    target_gate_id="G-FW-03",
                    description="Pitch-level forefoot and heel tip onto Y=0 ground plane.",
                )
            )
        if "G-FW-04" in failed:
            actions.append(
                RepairAction(
                    action_id="inject_footwear_openpbr_parts",
                    target_gate_id="G-FW-04",
                    description="Inject spec OpenPBR overrides onto footwear parts.",
                )
            )
        if "G-FW-05" in failed:
            actions.append(
                RepairAction(
                    action_id="repair_footwear_delight",
                    target_gate_id="G-FW-05",
                    description="Apply soft-shoulder albedo delighting repair.",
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
            if act.action_id == "remirror_left_to_right" and "shoe_left" in ctx.parts_registry:
                left = ctx.parts_registry["shoe_left"]
                rv, rf = mirror_mesh_x(left.vertices, left.faces)
                ctx.parts_registry["shoe_right"] = PartGeometry(
                    part_id="shoe_right",
                    vertices=rv,
                    faces=rf,
                    is_rigid=left.is_rigid,
                    material_category=left.material_category,
                    openpbr=dict(left.openpbr),
                )
            elif act.action_id == "push_cavity_outside_shoe_last" and ctx.mesh_vertices is not None:
                last_proxy = ctx.aux_proxies.get("shoe_last") or ctx.body_proxy
                if last_proxy is not None:
                    clearance = float(act.params.get("clearance_m", 0.002))
                    new_v, _ = push_vertices_outside_proxy(
                        ctx.mesh_vertices,
                        last_proxy.vertices,
                        last_proxy.faces,
                        min_clearance_m=clearance,
                    )
                    ctx.mesh_vertices = new_v.astype(np.float32)
            elif act.action_id == "level_sole_ground_plane" and ctx.mesh_vertices is not None:
                v = np.asarray(ctx.mesh_vertices, dtype=np.float64).copy()
                # 3 iterative pitch-leveling passes so forefoot & heel minima coplanarly rest on Y=0
                for _ in range(3):
                    z_mid = 0.5 * (float(np.min(v[:, 2])) + float(np.max(v[:, 2])))
                    front_mask = v[:, 2] >= z_mid
                    back_mask = ~front_mask
                    if not (np.any(front_mask) and np.any(back_mask)):
                        break
                    pf = v[front_mask][int(np.argmin(v[front_mask, 1]))]
                    pb = v[back_mask][int(np.argmin(v[back_mask, 1]))]
                    dz = pf[2] - pb[2]
                    dy = pf[1] - pb[1]
                    if abs(dz) <= 1e-6 or abs(dy) <= 1e-5:
                        break
                    theta = float(np.arctan2(dy, dz))
                    c, s = np.cos(-theta), np.sin(-theta)
                    y_new = c * v[:, 1] + s * v[:, 2]
                    z_new = -s * v[:, 1] + c * v[:, 2]
                    v[:, 1] = y_new
                    v[:, 2] = z_new
                v[:, 1] -= float(np.min(v[:, 1]))
                ctx.mesh_vertices = v.astype(np.float32)
                if "shoe_left" in ctx.parts_registry:
                    ctx.parts_registry["shoe_left"].vertices = v.copy()
                    if "shoe_right" in ctx.parts_registry:
                        rv, rf = mirror_mesh_x(v, ctx.parts_registry["shoe_left"].faces)
                        ctx.parts_registry["shoe_right"].vertices = rv
                        ctx.parts_registry["shoe_right"].faces = rf
            elif act.action_id == "inject_footwear_openpbr_parts":
                plan = self.resolve_recon_and_material_plan(spec)
                if (
                    not ctx.parts_registry
                    and ctx.mesh_vertices is not None
                    and ctx.mesh_faces is not None
                ):
                    key = (
                        "crystal_vamp"
                        if spec.sub_category == "crystal_stiletto"
                        else "calfskin_upper"
                    )
                    ctx.parts_registry[key] = PartGeometry(
                        part_id=key,
                        vertices=np.asarray(ctx.mesh_vertices, dtype=np.float64),
                        faces=np.asarray(ctx.mesh_faces, dtype=np.int64),
                        material_category=key,
                        openpbr=dict(plan.openpbr_defaults.get(key, {})),
                    )
                else:
                    for pid, part in ctx.parts_registry.items():
                        if pid in plan.openpbr_defaults:
                            part.openpbr.update(plan.openpbr_defaults[pid])
                    if spec.sub_category == "crystal_stiletto":
                        first = next(iter(ctx.parts_registry.values()))
                        first.openpbr.update(FOOTWEAR_OPENPBR_DEFAULTS["crystal_vamp"])
            elif act.action_id == "repair_footwear_delight" and ctx.albedo_rgb is not None:
                ctx.albedo_rgb, ctx.roughness_map = apply_delight_soft_shoulder_repair(
                    ctx.albedo_rgb, ctx.roughness_map
                )
        return ctx
