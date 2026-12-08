"""GenericRigidPack — Baseline watertight rigid/sculpt mesh DomainPack (SYN-RFC-0071)."""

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
    RepairAction,
    RepresentationType,
)
from synapse.recon.postprocess_pipeline import run_postprocess_chain


class GenericRigidPack:
    """Default rigid / watertight mesh pack wrapping ReconBench-v1 contracts."""

    domain_id: AssetDomain = "generic_rigid"
    supported_representations: tuple[RepresentationType, ...] = (
        "watertight_mesh",
        "open_shell_mesh",
        "part_assembly_glb",
    )
    default_topology_policy: DomainTopologyPolicy = "strict"
    default_shading_mode: ShadingMode = "clay_matte"

    def validate_spec(self, spec: AssetReconSpec) -> None:
        if spec.representation not in self.supported_representations:
            raise ContractValidationError(
                f"GenericRigidPack does not support representation '{spec.representation}'.",
                agent_fix_hint=f"Use one of {self.supported_representations}.",
            )

    def run_domain_preprocess(
        self, ctx: DomainReconContext, spec: AssetReconSpec
    ) -> DomainReconContext:
        ctx.stage_metadata["generic_rigid_pre"] = {"policy": spec.topology_policy}
        return ctx

    def resolve_recon_and_material_plan(self, spec: AssetReconSpec) -> DomainReconPlan:
        return DomainReconPlan(
            primary_model=spec.execution.model_id or "trellis2",
            part_refiner=None,
            delighter=None,
            requires_openpbr_injection=False,
        )

    def run_domain_postprocess_and_fit(
        self, ctx: DomainReconContext, spec: AssetReconSpec
    ) -> DomainReconContext:
        if ctx.mesh_vertices is not None and ctx.mesh_faces is not None and len(ctx.mesh_faces) > 0:
            run_postprocess_chain(ctx, ["pca_canonicalize_ground"])
        return ctx

    def evaluate_domain_gates(
        self,
        ctx: DomainReconContext,
        spec: AssetReconSpec,
        gt_data: Mapping[str, Any] | None = None,
    ) -> DomainGateReport:
        if ctx.mesh_vertices is None or ctx.mesh_faces is None or len(ctx.mesh_faces) == 0:
            chk = DomainGateCheck(
                gate_id="G-GR-01",
                name="non_empty_mesh",
                passed=False,
                value=0.0,
                threshold="faces > 0",
                message="Empty reconstructed mesh.",
            )
            return DomainGateReport(
                domain=self.domain_id,
                asset_id=spec.asset_id,
                domain_score=0.0,
                passed=False,
                checks=(chk,),
                metrics={"face_count": 0.0},
                failed_gate_ids=("G-GR-01",),
            )

        v = np.asarray(ctx.mesh_vertices, dtype=np.float64)
        f = np.asarray(ctx.mesh_faces, dtype=np.int64)
        q = compute_intrinsic_mesh_quality(v, f, topology_policy=ctx.topology_policy)

        is_manifold = float(q.get("is_manifold", 0.0)) >= 0.5
        is_watertight = float(q.get("is_watertight", 0.0)) >= 0.5
        need_watertight = spec.topology_policy == "strict"
        degen = float(q.get("degenerate_face_ratio", 1.0))
        rough = float(q.get("surface_roughness_var", 1.0))

        checks = [
            DomainGateCheck(
                gate_id="G-GR-01",
                name="manifold_topology",
                passed=is_manifold,
                value=float(q.get("is_manifold", 0.0)),
                threshold="== 1.0",
                message="2-manifold check via @aether//geo / Oracle.",
            ),
            DomainGateCheck(
                gate_id="G-GR-02",
                name="watertight_or_open_policy",
                passed=(is_watertight if need_watertight else True),
                value=float(q.get("is_watertight", 0.0)),
                threshold="== 1.0" if need_watertight else "exempt (open_surface_allowed)",
                message="Watertight closure policy check.",
            ),
            DomainGateCheck(
                gate_id="G-GR-03",
                name="degenerate_face_ratio",
                passed=degen <= 0.01,
                value=degen,
                threshold="<= 0.01",
                message="Degenerate triangle ratio check.",
            ),
            DomainGateCheck(
                gate_id="G-GR-04",
                name="surface_roughness_var",
                passed=rough <= 0.35,
                value=rough,
                threshold="<= 0.35",
                message="Normal consistency / O-Voxel tear guard.",
            ),
        ]

        # Optional metric bounds check
        tb = spec.metric_constraints.target_bounds_m
        ext = np.max(v, axis=0) - np.min(v, axis=0)
        bounds_err_pct = 0.0
        target_dims = [d for d in (tb.width, tb.height, tb.length) if d is not None]
        if target_dims:
            errs: list[float] = []
            if tb.width is not None:
                errs.append(abs(float(ext[0]) - tb.width) / tb.width * 100.0)
            if tb.height is not None:
                errs.append(abs(float(ext[1]) - tb.height) / tb.height * 100.0)
            if tb.length is not None:
                errs.append(abs(float(ext[2]) - tb.length) / tb.length * 100.0)
            bounds_err_pct = max(errs)
            tol = spec.metric_constraints.bounds_tolerance_pct
            checks.append(
                DomainGateCheck(
                    gate_id="G-GR-05",
                    name="metric_bounds_tolerance",
                    passed=bounds_err_pct <= tol,
                    value=bounds_err_pct,
                    threshold=f"<= {tol:.1f}%",
                    message="Metric bounding box deviation.",
                )
            )

        failed = tuple(c.gate_id for c in checks if c.veto and not c.passed)
        passed_ratio = sum(1 for c in checks if c.passed) / max(len(checks), 1)
        score = 100.0 * (0.70 * passed_ratio + 0.30 * max(0.0, 1.0 - min(rough / 0.35, 1.0)))
        return DomainGateReport(
            domain=self.domain_id,
            asset_id=spec.asset_id,
            domain_score=float(np.clip(score, 0.0, 100.0)),
            passed=len(failed) == 0,
            checks=tuple(checks),
            metrics={
                "is_manifold": float(q.get("is_manifold", 0.0)),
                "is_watertight": float(q.get("is_watertight", 0.0)),
                "degenerate_face_ratio": degen,
                "surface_roughness_var": rough,
                "bounds_err_pct": bounds_err_pct,
            },
            failed_gate_ids=failed,
        )

    def plan_l1_auto_repair(
        self,
        ctx: DomainReconContext,
        spec: AssetReconSpec,
        gate_report: DomainGateReport,
    ) -> Sequence[RepairAction]:
        actions: list[RepairAction] = []
        failed = set(gate_report.failed_gate_ids)
        if failed & {"G-GR-01", "G-GR-03"}:
            actions.append(
                RepairAction(
                    action_id="sanitize_cull_shells",
                    target_gate_id="G-GR-01",
                    description="Run @aether//geo sanitize_cull_shells to repair non-manifold & degenerate faces.",
                )
            )
        if "G-GR-04" in failed:
            actions.append(
                RepairAction(
                    action_id="taubin_smooth_normals",
                    target_gate_id="G-GR-04",
                    description="Apply feature-preserving Taubin smoothing to reduce normal roughness tear.",
                )
            )
        if "G-GR-05" in failed:
            actions.append(
                RepairAction(
                    action_id="rescale_metric_bounds",
                    target_gate_id="G-GR-05",
                    description="Rescale mesh uniformly/anisotropically to target metric bounds.",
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
            if act.action_id == "sanitize_cull_shells":
                run_postprocess_chain(ctx, ["sanitize_cull_shells"])
            elif act.action_id == "taubin_smooth_normals":
                run_postprocess_chain(ctx, ["taubin_smooth"])
            elif act.action_id == "rescale_metric_bounds" and ctx.mesh_vertices is not None:
                v = np.asarray(ctx.mesh_vertices, dtype=np.float64)
                vmin = np.min(v, axis=0)
                vmax = np.max(v, axis=0)
                ext = np.maximum(vmax - vmin, 1e-8)
                center = 0.5 * (vmin + vmax)
                tb = spec.metric_constraints.target_bounds_m
                sx = (tb.width / ext[0]) if tb.width is not None else 1.0
                sy = (tb.height / ext[1]) if tb.height is not None else 1.0
                sz = (tb.length / ext[2]) if tb.length is not None else 1.0
                v_scaled = (v - center) * np.array([sx, sy, sz], dtype=np.float64) + center
                v_scaled[:, 1] -= float(np.min(v_scaled[:, 1]))
                ctx.mesh_vertices = v_scaled.astype(np.float32)
        return ctx
