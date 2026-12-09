"""FacePbrPack — DomainPack bridge connecting ``AssetDomain.face_pbr`` to ``synapse.recon.face_tex``."""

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


class FacePbrPack:
    """Thin DomainPack closing ``AssetDomain.face_pbr`` via ``synapse.recon.face_tex``."""

    domain_id: AssetDomain = "face_pbr"
    supported_representations: tuple[RepresentationType, ...] = (
        "uv_pbr_pack",
        "open_shell_mesh",
        "watertight_mesh",
    )
    default_topology_policy: DomainTopologyPolicy = "open_surface_allowed"
    default_shading_mode: ShadingMode = "textured_pbr"

    def validate_spec(self, spec: AssetReconSpec) -> None:
        if spec.representation not in self.supported_representations:
            raise ContractValidationError(
                f"FacePbrPack does not support representation '{spec.representation}'.",
                agent_fix_hint=f"Use one of {self.supported_representations}.",
            )

    def run_domain_preprocess(
        self, ctx: DomainReconContext, spec: AssetReconSpec
    ) -> DomainReconContext:
        ctx.stage_metadata["face_pbr_pre"] = {
            "pipeline_bridge": "synapse.recon.face_tex",
            "representation": spec.representation,
        }
        return ctx

    def resolve_recon_and_material_plan(self, spec: AssetReconSpec) -> DomainReconPlan:
        return DomainReconPlan(
            primary_model=spec.execution.model_id or "gnm_v3",
            part_refiner="face_tex_delight_pbr",
            delighter="face_delight_sh2_or_iclight",
            requires_openpbr_injection=True,
        )

    def run_domain_postprocess_and_fit(
        self, ctx: DomainReconContext, spec: AssetReconSpec
    ) -> DomainReconContext:
        ctx.stage_metadata["face_pbr_post"] = {"uv_space": "gnm_v3_or_canonical"}
        return ctx

    def evaluate_domain_gates(
        self,
        ctx: DomainReconContext,
        spec: AssetReconSpec,
        gt_data: Mapping[str, Any] | None = None,
    ) -> DomainGateReport:
        _ = gt_data
        has_maps = (
            bool(getattr(ctx, "texture_maps", None))
            or bool(ctx.stage_metadata.get("face_pbr_maps"))
            or (ctx.mesh_vertices is not None and len(np.asarray(ctx.mesh_vertices)) > 0)
        )
        checks = (
            DomainGateCheck(
                gate_id="G-FP-01",
                name="face_pbr_payload_present",
                passed=has_maps,
                value=1.0 if has_maps else 0.0,
                threshold="pbr_maps or head mesh present",
                message=(
                    "Face PBR pack or canonical head geometry present."
                    if has_maps
                    else "Missing face PBR maps and head mesh."
                ),
            ),
        )
        failed = tuple(c.gate_id for c in checks if not c.passed)
        return DomainGateReport(
            domain=self.domain_id,
            asset_id=spec.asset_id,
            domain_score=1.0 if has_maps else 0.0,
            passed=has_maps,
            checks=checks,
            failed_gate_ids=failed,
        )

    def plan_l1_auto_repair(
        self,
        ctx: DomainReconContext,
        spec: AssetReconSpec,
        gate_report: DomainGateReport,
    ) -> Sequence[RepairAction]:
        _ = (ctx, spec, gate_report)
        return ()

    def apply_l1_repair_actions(
        self,
        ctx: DomainReconContext,
        spec: AssetReconSpec,
        actions: Sequence[RepairAction],
    ) -> DomainReconContext:
        _ = (spec, actions)
        return ctx
