"""ApparelPack — Open thin-shell garment & rigid-hardware DomainPack (SYN-RFC-0073).

Enforces:
- ``G-AP-01``: Open boundary loop preservation (collar/cuffs/hem must NOT be sealed, NEG-RB06).
- ``G-AP-02``: Body proxy penetration depth (<= 1.0 mm, NEG-DM08).
- ``G-AP-03``: Rigid hardware (zippers/buttons/buckles) vs flexible fabric separation.
- ``G-AP-04``: Lightweight cloth gravity drape stability (zero vertex explosion / NaN).
- ``G-AP-05``: Fabric delighting purity & OpenPBR (silk sheen / thin-walled sheer organza).
- L1 self-healing: Body-proxy SDF de-intersection relaxation + delighting soft-shoulder repair.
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
    RepairAction,
    RepresentationType,
)
from synapse.recon.domains.geometry_ops import (
    apply_delight_soft_shoulder_repair,
    compute_signed_distances_to_proxy,
    evaluate_pbr_delight_purity,
    extract_open_boundary_loops,
    push_vertices_outside_proxy,
)

APPAREL_OPENPBR_PRESETS: dict[str, dict[str, Any]] = {
    "silk_evening_gown": {
        "anisotropy_strength": 0.65,
        "sheen_weight": 0.75,
        "roughness": 0.22,
        "metallic": 0.0,
    },
    "sheer_organza": {
        "thin_walled": True,
        "transmission": 0.82,
        "ior": 1.03,
        "sheen_weight": 0.90,
        "roughness": 0.12,
        "metallic": 0.0,
    },
    "biker_leather_jacket": {
        "roughness": 0.28,
        "clearcoat": 0.25,
        "metallic": 0.0,
    },
    "metal_hardware": {
        "metallic": 1.0,
        "roughness": 0.10,
    },
}


class ApparelPack:
    """Specialized thin-shell garment and multi-part apparel DomainPack."""

    domain_id: AssetDomain = "apparel"
    supported_representations: tuple[RepresentationType, ...] = (
        "open_shell_mesh",
        "part_assembly_glb",
    )
    default_topology_policy: DomainTopologyPolicy = "open_surface_allowed"
    default_shading_mode: ShadingMode = "textured_pbr"

    def validate_spec(self, spec: AssetReconSpec) -> None:
        if spec.representation not in self.supported_representations:
            raise ContractValidationError(
                f"ApparelPack requires representation in {self.supported_representations}, "
                f"got '{spec.representation}'.",
                agent_fix_hint="Use 'open_shell_mesh' or 'part_assembly_glb' for apparel.",
            )
        if spec.topology_policy == "strict":
            raise ContractValidationError(
                "ApparelPack forbids 'strict' watertight topology policy (would seal cuffs/collar/hem).",
                agent_fix_hint="Set topology_policy to 'open_surface_allowed' or 'thin_shell'.",
            )

    def run_domain_preprocess(
        self, ctx: DomainReconContext, spec: AssetReconSpec
    ) -> DomainReconContext:
        # Force NEG-RB06 open-surface protection on context
        ctx.topology_policy = "open_surface_allowed"
        ctx.stage_metadata["apparel_pre"] = {
            "open_surface_locked": True,
            "sub_category": spec.sub_category,
            "expected_open_loops": int(spec.domain_params.get("min_open_boundary_loops", 2)),
        }
        return ctx

    def resolve_recon_and_material_plan(self, spec: AssetReconSpec) -> DomainReconPlan:
        preset = dict(
            APPAREL_OPENPBR_PRESETS.get(
                spec.sub_category, APPAREL_OPENPBR_PRESETS["silk_evening_gown"]
            )
        )
        overrides: dict[str, dict[str, Any]] = {
            "primary_fabric_shell": preset,
            "hardware_metal": dict(APPAREL_OPENPBR_PRESETS["metal_hardware"]),
        }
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
        )

    def run_domain_postprocess_and_fit(
        self, ctx: DomainReconContext, spec: AssetReconSpec
    ) -> DomainReconContext:
        ctx.topology_policy = "open_surface_allowed"
        plan = self.resolve_recon_and_material_plan(spec)
        for pid, part in ctx.parts_registry.items():
            if not part.openpbr:
                if part.is_rigid and "hardware" in part.material_category.lower():
                    part.openpbr = dict(plan.openpbr_defaults["hardware_metal"])
                else:
                    part.openpbr = dict(
                        plan.openpbr_defaults.get(
                            pid, plan.openpbr_defaults["primary_fabric_shell"]
                        )
                    )
        return ctx

    def _run_lightweight_drape_stability(
        self, vertices: np.ndarray, faces: np.ndarray
    ) -> tuple[bool, float]:
        """Run a 10-step deterministic damped-spring gravity probe checking stability & zero explosion."""
        v = np.asarray(vertices, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int64)
        if len(v) == 0 or len(f) == 0:
            return False, 1e6
        if not np.all(np.isfinite(v)):
            return False, 1e6
        # Pin top 10% (shoulder/waistline) and verify spring edge stretch under small gravity step
        y_max = float(np.max(v[:, 1]))
        y_min = float(np.min(v[:, 1]))
        height = max(y_max - y_min, 1e-4)
        pinned = v[:, 1] >= (y_max - 0.12 * height)

        edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        edges = np.sort(edges, axis=1)
        edges = np.unique(edges, axis=0)
        rest_len = np.linalg.norm(v[edges[:, 1]] - v[edges[:, 0]], axis=1)
        valid_e = rest_len > 1e-7
        edges = edges[valid_e]
        rest_len = rest_len[valid_e]
        if len(edges) == 0:
            return False, 1e6

        # Compute per-vertex degree for unconditionally stable Jacobi PBD edge projection
        deg = np.zeros((len(v),), dtype=np.float64)
        np.add.at(deg, edges[:, 0], 1.0)
        np.add.at(deg, edges[:, 1], 1.0)
        deg = np.maximum(deg, 1.0)

        pos = v.copy()
        vel = np.zeros_like(pos)
        dt = 0.012
        g = np.array([0.0, -9.81, 0.0], dtype=np.float64)
        for _ in range(8):
            vel[~pinned] += g * dt
            vel *= 0.85
            pos[~pinned] += vel[~pinned] * dt
            # 3 degree-normalized Jacobi PBD distance projection iterations
            for _ in range(3):
                d = pos[edges[:, 1]] - pos[edges[:, 0]]
                cur = np.linalg.norm(d, axis=1)
                err = (cur - rest_len) / np.maximum(cur, 1e-8)
                corr = d * (0.5 * err[:, None])
                u_idx = edges[:, 0]
                w_idx = edges[:, 1]
                acc = np.zeros_like(pos)
                np.add.at(acc, u_idx, corr)
                np.add.at(acc, w_idx, -corr)
                pos[~pinned] += acc[~pinned] / deg[~pinned, None]

        final_len = np.linalg.norm(pos[edges[:, 1]] - pos[edges[:, 0]], axis=1)
        max_strain = float(np.percentile(np.abs(final_len - rest_len) / rest_len, 95))
        stable = bool(np.all(np.isfinite(pos)) and max_strain < 0.25)
        return stable, max_strain

    def evaluate_domain_gates(
        self,
        ctx: DomainReconContext,
        spec: AssetReconSpec,
        gt_data: Mapping[str, Any] | None = None,
    ) -> DomainGateReport:
        if ctx.mesh_vertices is None or ctx.mesh_faces is None or len(ctx.mesh_faces) == 0:
            chk = DomainGateCheck(
                gate_id="G-AP-01",
                name="non_empty_garment",
                passed=False,
                value=0.0,
                threshold="faces > 0",
                message="Empty garment mesh.",
            )
            return DomainGateReport(
                domain=self.domain_id,
                asset_id=spec.asset_id,
                domain_score=0.0,
                passed=False,
                checks=(chk,),
                metrics={"face_count": 0.0},
                failed_gate_ids=("G-AP-01",),
            )

        v = np.asarray(ctx.mesh_vertices, dtype=np.float64)
        f = np.asarray(ctx.mesh_faces, dtype=np.int64)

        # G-AP-01: Open boundary loops preserved (collar/cuffs/hem)
        loops = extract_open_boundary_loops(f)
        min_loops = int(spec.domain_params.get("min_open_boundary_loops", 2))
        open_ok = len(loops) >= min_loops

        # G-AP-02: Body proxy penetration depth <= 1.0 mm (never auto-pass when body_proxy is absent!)
        proxy_verified = ctx.body_proxy is not None and len(ctx.body_proxy.vertices) > 0
        if proxy_verified:
            assert ctx.body_proxy is not None
            signed, _, _ = compute_signed_distances_to_proxy(
                v, ctx.body_proxy.vertices, ctx.body_proxy.faces
            )
            pen_depth_mm = np.maximum(0.0, -signed) * 1000.0
            max_pen_mm = float(np.max(pen_depth_mm))
            pen_ratio = float(np.mean(pen_depth_mm > 0.2))
        else:
            max_pen_mm = float("inf")
            pen_ratio = 1.0
        max_allowed_pen = float(spec.domain_params.get("max_penetration_mm", 1.0))
        pen_ok = proxy_verified and max_pen_mm <= max_allowed_pen

        # G-AP-03: Rigid hardware vs flexible fabric separation
        require_hw = bool(spec.domain_params.get("require_rigid_hardware_separation", False))
        rigid_parts = [p for p in ctx.parts_registry.values() if p.is_rigid]
        flex_parts = [p for p in ctx.parts_registry.values() if not p.is_rigid]
        hw_ok = (len(rigid_parts) >= 1 and len(flex_parts) >= 1) if require_hw else True

        # G-AP-04: Lightweight cloth gravity stability
        drape_ok, strain_p95 = self._run_lightweight_drape_stability(v, f)

        # G-AP-05: Fabric delighting purity & thin-walled sheer contract (zero missing-texture auto-pass)
        purity = evaluate_pbr_delight_purity(ctx.albedo_rgb, ctx.roughness_map)
        sheer_ok = True
        if spec.sub_category == "sheer_organza":
            # Verify thin_walled=True is explicitly present in at least one segmented fabric part
            sheer_ok = bool(ctx.parts_registry) and any(
                bool(p.openpbr.get("thin_walled", False)) for p in ctx.parts_registry.values()
            )
        pbr_ok = (
            purity.get("measured", 0.0) >= 0.5
            and purity["clipped_white_ratio"] < 0.01
            and purity["crushed_black_ratio"] < 0.02
            and sheer_ok
        )

        checks = (
            DomainGateCheck(
                gate_id="G-AP-01",
                name="open_boundary_loops_preserved",
                passed=open_ok,
                value=float(len(loops)),
                threshold=f">= {min_loops} loops",
                message=f"Detected {len(loops)} open boundary loop(s) (NEG-RB06).",
            ),
            DomainGateCheck(
                gate_id="G-AP-02",
                name="body_proxy_penetration_mm",
                passed=pen_ok,
                value=max_pen_mm,
                threshold=f"<= {max_allowed_pen:.1f} mm",
                message=f"penetration_vertex_ratio={pen_ratio:.4f}",
            ),
            DomainGateCheck(
                gate_id="G-AP-03",
                name="rigid_hardware_separation",
                passed=hw_ok,
                value=float(len(rigid_parts)),
                threshold=">= 1 rigid + >= 1 flex" if require_hw else "optional",
                message=f"rigid={len(rigid_parts)}, flexible={len(flex_parts)}",
            ),
            DomainGateCheck(
                gate_id="G-AP-04",
                name="cloth_drape_stability",
                passed=drape_ok,
                value=strain_p95,
                threshold="p95_strain < 0.25",
                message="8-step damped PBD gravity stability check.",
            ),
            DomainGateCheck(
                gate_id="G-AP-05",
                name="fabric_delight_and_openpbr",
                passed=pbr_ok,
                value=purity["clipped_white_ratio"],
                threshold="clipped<1%, crushed<2%",
                message=f"crushed={purity['crushed_black_ratio']:.4f}, sheer_ok={sheer_ok}",
            ),
        )

        failed = tuple(c.gate_id for c in checks if c.veto and not c.passed)
        score = (
            25.0 * (1.0 if open_ok else 0.0)
            + 30.0 * max(0.0, 1.0 - min(max_pen_mm / max(max_allowed_pen * 3.0, 1.0), 1.0))
            + 15.0 * (1.0 if hw_ok else 0.0)
            + 15.0 * (1.0 if drape_ok else 0.0)
            + 15.0 * (1.0 if pbr_ok else 0.0)
        )
        return DomainGateReport(
            domain=self.domain_id,
            asset_id=spec.asset_id,
            domain_score=float(np.clip(score, 0.0, 100.0)),
            passed=len(failed) == 0,
            checks=checks,
            metrics={
                "open_boundary_loops": float(len(loops)),
                "max_penetration_mm": max_pen_mm,
                "penetration_ratio": pen_ratio,
                "drape_strain_p95": strain_p95,
                "clipped_white_ratio": purity["clipped_white_ratio"],
                "crushed_black_ratio": purity["crushed_black_ratio"],
            },
            failed_gate_ids=failed,
            diagnostic_summary={
                "open_boundary_loops": len(loops),
                "rigid_parts": len(rigid_parts),
                "flexible_parts": len(flex_parts),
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
        if "G-AP-02" in failed and ctx.body_proxy is not None:
            actions.append(
                RepairAction(
                    action_id="deintersect_cloth_from_body_proxy",
                    target_gate_id="G-AP-02",
                    description="Push penetrating garment vertices outward along Body Proxy SDF + clearance.",
                    params={"clearance_m": 0.0025},
                )
            )
        if "G-AP-05" in failed:
            actions.append(
                RepairAction(
                    action_id="repair_fabric_delight_and_sheer",
                    target_gate_id="G-AP-05",
                    description="Apply soft-shoulder highlight roll-off and enforce thin-walled sheer OpenPBR.",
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
                act.action_id == "deintersect_cloth_from_body_proxy"
                and ctx.mesh_vertices is not None
                and ctx.body_proxy is not None
            ):
                clearance = float(act.params.get("clearance_m", 0.0025))
                new_v, moved = push_vertices_outside_proxy(
                    ctx.mesh_vertices,
                    ctx.body_proxy.vertices,
                    ctx.body_proxy.faces,
                    min_clearance_m=clearance,
                )
                ctx.mesh_vertices = new_v.astype(np.float32)
                ctx.stage_metadata["apparel_deintersect_moved"] = moved
            elif act.action_id == "repair_fabric_delight_and_sheer":
                if ctx.albedo_rgb is not None:
                    ctx.albedo_rgb, ctx.roughness_map = apply_delight_soft_shoulder_repair(
                        ctx.albedo_rgb, ctx.roughness_map
                    )
                if spec.sub_category == "sheer_organza":
                    for part in ctx.parts_registry.values():
                        if not part.is_rigid:
                            part.openpbr.update(APPAREL_OPENPBR_PRESETS["sheer_organza"])
        return ctx
