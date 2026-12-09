"""HairGroomPack — Strand-curve & Hair-Card 3D hair reconstruction DomainPack (SYN-RFC-0074).

Handles:
- 2D Gabor/Sobel structure-tensor orientation map extraction during Stage 1 preprocess.
- Dual representations: ``strand_curves`` (Alembic Groom curves) and ``hair_cards`` (ribbon cards).
- Scalp root adhesion (G-HR-01), head/hat SDF collision avoidance (G-HR-02),
  3D/2D orientation cosine consistency (G-HR-03), non-clump variance (G-HR-04),
  and Marschner OpenPBR optical validation (G-HR-05).
- Deterministic L1 self-healing: scalp root snapping, skull/hat SDF gradient push-out,
  stray flyaway clipping, and polyline curvature smoothing.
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
    bake_strands_to_hair_cards,
    compute_signed_distances_to_proxy,
    extract_hair_orientation_map,
)

DEFAULT_MARSCHNER_HAIR_PBR: dict[str, Any] = {
    "shader_model": "openpbr_hair_marschner",
    "melanin": 0.45,
    "melanin_redness": 0.18,
    "roughness_longitudinal": 0.24,
    "roughness_azimuthal": 0.35,
    "ior": 1.55,
    "secondary_highlight_shift_deg": -3.5,
}


class HairGroomPack:
    """Specialized hair/groom domain pack for strand curves and hair cards."""

    domain_id: AssetDomain = "hair_groom"
    supported_representations: tuple[RepresentationType, ...] = (
        "strand_curves",
        "hair_cards",
    )
    default_topology_policy: DomainTopologyPolicy = "curve_bundle"
    default_shading_mode: ShadingMode = "textured_pbr"

    def validate_spec(self, spec: AssetReconSpec) -> None:
        if spec.representation not in self.supported_representations:
            raise ContractValidationError(
                f"HairGroomPack requires representation in {self.supported_representations}, "
                f"got '{spec.representation}'.",
                agent_fix_hint="Set representation to 'strand_curves' or 'hair_cards' (never watertight_mesh).",
            )
        min_strands = int(spec.domain_params.get("min_guide_strands", 16))
        if min_strands < 4:
            raise ContractValidationError(
                f"Invalid min_guide_strands={min_strands}: must be >= 4.",
                agent_fix_hint="Set domain_params.min_guide_strands >= 4.",
            )

    def run_domain_preprocess(
        self, ctx: DomainReconContext, spec: AssetReconSpec
    ) -> DomainReconContext:
        orients: list[np.ndarray] = []
        mean_confs: list[float] = []
        for view in ctx.views_rgba:
            omap, conf = extract_hair_orientation_map(view)
            orients.append(omap)
            mean_confs.append(float(np.mean(conf)))
        ctx.orientation_maps = orients
        ctx.stage_metadata["hair_groom_pre"] = {
            "num_orientation_maps": len(orients),
            "mean_orientation_coherence": round(
                float(np.mean(mean_confs)) if mean_confs else 0.0, 5
            ),
        }
        return ctx

    def resolve_recon_and_material_plan(self, spec: AssetReconSpec) -> DomainReconPlan:
        hair_pbr = dict(DEFAULT_MARSCHNER_HAIR_PBR)
        user_pbr = spec.domain_params.get("openpbr_hair", {})
        if isinstance(user_pbr, dict):
            hair_pbr.update(user_pbr)
        return DomainReconPlan(
            primary_model=spec.execution.model_id or "hairstep_strand_v1",
            part_refiner=None,
            delighter=None,
            requires_openpbr_injection=True,
            openpbr_defaults={"hair_groom": hair_pbr},
            extra_params={
                "target_representation": spec.representation,
                "bake_cards": spec.representation == "hair_cards",
            },
        )

    def run_domain_postprocess_and_fit(
        self, ctx: DomainReconContext, spec: AssetReconSpec
    ) -> DomainReconContext:
        if ctx.strand_curves is not None:
            # Ensure Marschner OpenPBR metadata is attached
            if not ctx.strand_curves.openpbr_hair:
                plan = self.resolve_recon_and_material_plan(spec)
                ctx.strand_curves.openpbr_hair = dict(plan.openpbr_defaults["hair_groom"])
            # Bake ribbon cards if hair_cards representation is requested
            if spec.representation == "hair_cards" and (
                ctx.mesh_vertices is None or len(ctx.mesh_vertices) == 0
            ):
                card_w = float(spec.domain_params.get("card_width_m", 0.008))
                cv, cf = bake_strands_to_hair_cards(ctx.strand_curves.strands, card_width_m=card_w)
                ctx.mesh_vertices = cv
                ctx.mesh_faces = cf
        return ctx

    def evaluate_domain_gates(
        self,
        ctx: DomainReconContext,
        spec: AssetReconSpec,
        gt_data: Mapping[str, Any] | None = None,
    ) -> DomainGateReport:
        bundle = ctx.strand_curves
        if bundle is None or bundle.num_strands == 0 or bundle.points_per_strand < 2:
            chk = DomainGateCheck(
                gate_id="G-HR-01",
                name="strand_bundle_present",
                passed=False,
                value=0.0,
                threshold="num_strands > 0",
                message="HairGroomPack requires a populated StrandCurveBundle.",
            )
            return DomainGateReport(
                domain=self.domain_id,
                asset_id=spec.asset_id,
                domain_score=0.0,
                passed=False,
                checks=(chk,),
                metrics={"num_strands": 0.0},
                failed_gate_ids=("G-HR-01",),
            )

        strands = np.asarray(bundle.strands, dtype=np.float64)  # (N, P, 3)
        roots = strands[:, 0, :]
        body_pts = strands[:, 1:, :].reshape(-1, 3)

        # G-HR-01: Root-to-scalp adhesion (<= 1.0 mm >= 98%) — never auto-pass when scalp proxy is absent!
        scalp = ctx.aux_proxies.get("scalp") or ctx.body_proxy
        scalp_verified = scalp is not None and len(scalp.vertices) > 0
        if scalp_verified:
            assert scalp is not None
            signed_r, _, _ = compute_signed_distances_to_proxy(roots, scalp.vertices, scalp.faces)
            abs_gap_mm = np.abs(signed_r) * 1000.0
            root_adhesion_ratio = float(np.mean(abs_gap_mm <= 1.0))
            max_root_gap_mm = float(np.max(abs_gap_mm))
        else:
            root_adhesion_ratio = 0.0
            max_root_gap_mm = float("inf")

        # G-HR-02: Head/skull/hat penetration (< 0.5%) — never auto-pass when head proxy is absent!
        head_proxy = ctx.aux_proxies.get("head") or ctx.body_proxy
        head_verified = head_proxy is not None and len(head_proxy.vertices) > 0
        if head_verified:
            assert head_proxy is not None
            signed_b, _, _ = compute_signed_distances_to_proxy(
                body_pts, head_proxy.vertices, head_proxy.faces
            )
            # Tolerance -0.3mm for numerical discretization on proxy surface
            pen_mask = signed_b < -0.0003
            penetration_ratio = float(np.mean(pen_mask))
            max_pen_mm = float(max(0.0, -float(np.min(signed_b)) * 1000.0))
        else:
            penetration_ratio = 1.0
            max_pen_mm = float("inf")

        # Optional HatCrownSuppressionSDF check
        hat_proxy = ctx.aux_proxies.get("hat_crown")
        if hat_proxy is not None and len(hat_proxy.vertices) > 0:
            signed_h, _, _ = compute_signed_distances_to_proxy(
                body_pts, hat_proxy.vertices, hat_proxy.faces
            )
            hat_pen = float(np.mean(signed_h < -0.0003))
            penetration_ratio = max(penetration_ratio, hat_pen)

        # G-HR-03: 3D strand tangent smoothness / GT orientation cosine (>= 0.85)
        seg = strands[:, 1:, :] - strands[:, :-1, :]
        seg_len = np.linalg.norm(seg, axis=2, keepdims=True)
        seg_unit = seg / np.maximum(seg_len, 1e-9)
        if gt_data is not None and "gt_strands" in gt_data:
            gt_s = np.asarray(gt_data["gt_strands"], dtype=np.float64)
            if gt_s.shape == strands.shape:
                gt_seg = gt_s[:, 1:, :] - gt_s[:, :-1, :]
                gt_unit = gt_seg / np.maximum(np.linalg.norm(gt_seg, axis=2, keepdims=True), 1e-9)
                orient_cos = float(np.mean(np.abs(np.sum(seg_unit * gt_unit, axis=2))))
            else:
                # Internal consecutive-segment directional coherence
                orient_cos = (
                    float(np.mean(np.sum(seg_unit[:, :-1, :] * seg_unit[:, 1:, :], axis=2)))
                    if seg_unit.shape[1] >= 2
                    else 1.0
                )
        else:
            orient_cos = (
                float(np.mean(np.sum(seg_unit[:, :-1, :] * seg_unit[:, 1:, :], axis=2)))
                if seg_unit.shape[1] >= 2
                else 1.0
            )

        # G-HR-04: Non-clump strand length & spatial diversity check (anti clay-helmet)
        strand_lengths = np.sum(seg_len[..., 0], axis=1)
        mean_len = float(np.mean(strand_lengths))
        max_len = float(np.max(strand_lengths))
        flyaway_ratio = float(np.mean(strand_lengths > max(mean_len * 2.2, 0.05)))
        root_spread = float(np.std(roots))
        non_clump_ok = (mean_len >= 0.015) and (flyaway_ratio <= 0.02) and (root_spread > 0.005)

        # G-HR-05: Marschner OpenPBR hair optical parameter validity
        pbr = bundle.openpbr_hair
        ior_val = float(pbr.get("ior", 0.0))
        melanin = float(pbr.get("melanin", -1.0))
        pbr_ok = (1.45 <= ior_val <= 1.65) and (0.0 <= melanin <= 1.0)

        checks = (
            DomainGateCheck(
                gate_id="G-HR-01",
                name="root_to_scalp_adhesion",
                passed=scalp_verified and root_adhesion_ratio >= 0.98,
                value=root_adhesion_ratio,
                threshold=">= 0.98 (<= 1.0mm gap)",
                message=(
                    f"max_root_gap={max_root_gap_mm:.2f}mm"
                    if scalp_verified
                    else "unverified: missing scalp/body proxy mesh (NEG-V8-03)"
                ),
            ),
            DomainGateCheck(
                gate_id="G-HR-02",
                name="head_hat_penetration_ratio",
                passed=head_verified and penetration_ratio <= 0.005,
                value=penetration_ratio,
                threshold="<= 0.005 (0.5%)",
                message=(
                    f"max_penetration={max_pen_mm:.2f}mm"
                    if head_verified
                    else "unverified: missing head/body proxy mesh (NEG-V8-03)"
                ),
            ),
            DomainGateCheck(
                gate_id="G-HR-03",
                name="orientation_field_cosine",
                passed=orient_cos >= 0.85,
                value=orient_cos,
                threshold=">= 0.85",
                message="Strand tangent coherence / GT orientation cosine.",
            ),
            DomainGateCheck(
                gate_id="G-HR-04",
                name="strand_distribution_non_clump",
                passed=non_clump_ok,
                value=1.0 - flyaway_ratio,
                threshold="mean_len>=15mm, flyaway<=2%",
                message=f"mean_len={mean_len * 1000:.1f}mm, max_len={max_len * 1000:.1f}mm",
            ),
            DomainGateCheck(
                gate_id="G-HR-05",
                name="marschner_hair_openpbr",
                passed=pbr_ok,
                value=1.0 if pbr_ok else 0.0,
                threshold="ior in [1.45,1.65], melanin in [0,1]",
                message="Marschner hair optical contract check.",
            ),
        )

        failed = tuple(c.gate_id for c in checks if c.veto and not c.passed)
        score = (
            25.0 * min(root_adhesion_ratio / 0.98, 1.0)
            + 25.0 * max(0.0, 1.0 - min(penetration_ratio / 0.05, 1.0))
            + 25.0 * max(0.0, min(orient_cos, 1.0))
            + 15.0 * (1.0 if non_clump_ok else 0.2)
            + 10.0 * (1.0 if pbr_ok else 0.0)
        )
        return DomainGateReport(
            domain=self.domain_id,
            asset_id=spec.asset_id,
            domain_score=float(np.clip(score, 0.0, 100.0)),
            passed=len(failed) == 0,
            checks=checks,
            metrics={
                "num_strands": float(bundle.num_strands),
                "root_adhesion_ratio": root_adhesion_ratio,
                "max_root_gap_mm": max_root_gap_mm,
                "penetration_ratio": penetration_ratio,
                "max_penetration_mm": max_pen_mm,
                "orientation_cosine": orient_cos,
                "flyaway_ratio": flyaway_ratio,
            },
            failed_gate_ids=failed,
            diagnostic_summary={
                "representation": spec.representation,
                "num_strands": bundle.num_strands,
                "points_per_strand": bundle.points_per_strand,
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
        if "G-HR-01" in failed:
            actions.append(
                RepairAction(
                    action_id="snap_roots_to_scalp",
                    target_gate_id="G-HR-01",
                    description="Snap detached hair roots onto the scalp proxy surface with smooth falloff.",
                )
            )
        if "G-HR-02" in failed:
            actions.append(
                RepairAction(
                    action_id="push_strands_outside_head_sdf",
                    target_gate_id="G-HR-02",
                    description="Push penetrating hair strand points outward along head/hat proxy SDF normal.",
                    params={"clearance_m": 0.002},
                )
            )
        if failed & {"G-HR-03", "G-HR-04"}:
            actions.append(
                RepairAction(
                    action_id="smooth_and_clip_flyaway_strands",
                    target_gate_id="G-HR-03",
                    description="Laplacian-smooth kinky strand polylines and trim outlier flyaways.",
                )
            )
        if "G-HR-05" in failed:
            actions.append(
                RepairAction(
                    action_id="inject_marschner_hair_pbr",
                    target_gate_id="G-HR-05",
                    description="Inject physically valid Marschner OpenPBR hair parameters.",
                )
            )
        return actions

    def apply_l1_repair_actions(
        self,
        ctx: DomainReconContext,
        spec: AssetReconSpec,
        actions: Sequence[RepairAction],
    ) -> DomainReconContext:
        bundle = ctx.strand_curves
        if bundle is None:
            return ctx
        strands = np.asarray(bundle.strands, dtype=np.float64).copy()
        n_pts = strands.shape[1]

        for act in actions:
            if act.action_id == "snap_roots_to_scalp":
                scalp = ctx.aux_proxies.get("scalp") or ctx.body_proxy
                if scalp is not None and len(scalp.vertices) > 0:
                    _, closest, _ = compute_signed_distances_to_proxy(
                        strands[:, 0, :], scalp.vertices, scalp.faces
                    )
                    delta = closest - strands[:, 0, :]
                    # Smoothly decay root offset down the strand
                    falloff = np.linspace(1.0, 0.2, n_pts)[None, :, None]
                    strands = strands + delta[:, None, :] * falloff
                    # Re-project any body points pulled inside head proxy by root snap
                    head = ctx.aux_proxies.get("head") or scalp
                    body = strands[:, 1:, :].reshape(-1, 3)
                    signed_h, cl_h, on_h = compute_signed_distances_to_proxy(
                        body, head.vertices, head.faces
                    )
                    mask_h = signed_h < 0.002
                    if np.any(mask_h):
                        body[mask_h] = cl_h[mask_h] + on_h[mask_h] * 0.002
                        strands[:, 1:, :] = body.reshape(strands.shape[0], n_pts - 1, 3)
            elif act.action_id == "push_strands_outside_head_sdf":
                clearance = float(act.params.get("clearance_m", 0.002))
                for proxy_key in ("head", "hat_crown"):
                    proxy = ctx.aux_proxies.get(proxy_key) or (
                        ctx.body_proxy if proxy_key == "head" else None
                    )
                    if proxy is None or len(proxy.vertices) == 0:
                        continue
                    body = strands[:, 1:, :].reshape(-1, 3)
                    signed, closest, out_n = compute_signed_distances_to_proxy(
                        body, proxy.vertices, proxy.faces
                    )
                    mask = signed < clearance
                    if np.any(mask):
                        body[mask] = closest[mask] + out_n[mask] * clearance
                        strands[:, 1:, :] = body.reshape(strands.shape[0], n_pts - 1, 3)
            elif act.action_id == "smooth_and_clip_flyaway_strands":
                # 1. Clip outlier flyaway strand segments (> 1.8x median strand length)
                segs = strands[:, 1:, :] - strands[:, :-1, :]
                lens = np.sum(np.linalg.norm(segs, axis=2), axis=1)
                med = float(np.median(lens)) if len(lens) > 0 else 0.1
                max_allowed = max(med * 1.6, 0.04)
                for idx in range(len(strands)):
                    if lens[idx] > max_allowed and lens[idx] > 1e-9:
                        scale = max_allowed / lens[idx]
                        strands[idx] = (
                            strands[idx, 0:1, :] + (strands[idx] - strands[idx, 0:1, :]) * scale
                        )
                # 2. 3-pass polyline smoothing keeping root pinned
                for _ in range(3):
                    smoothed = strands.copy()
                    if n_pts >= 3:
                        smoothed[:, 1:-1, :] = (
                            0.25 * strands[:, :-2, :]
                            + 0.50 * strands[:, 1:-1, :]
                            + 0.25 * strands[:, 2:, :]
                        )
                        smoothed[:, -1, :] = 0.7 * strands[:, -1, :] + 0.3 * strands[:, -2, :]
                    strands = smoothed
            elif act.action_id == "inject_marschner_hair_pbr":
                bundle.openpbr_hair = dict(DEFAULT_MARSCHNER_HAIR_PBR)

        bundle.strands = strands
        if spec.representation == "hair_cards":
            card_w = float(spec.domain_params.get("card_width_m", 0.008))
            cv, cf = bake_strands_to_hair_cards(bundle.strands, card_width_m=card_w)
            ctx.mesh_vertices = cv
            ctx.mesh_faces = cf
        return ctx
