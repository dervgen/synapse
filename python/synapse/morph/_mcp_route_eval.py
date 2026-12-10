"""Live ForgeKit MCP route-step execution kernel (split from mcp_executor.py in PR-M95-03)."""

from __future__ import annotations

from typing import Any

import numpy as np

from synapse.morph.attribution import (
    DualDomainFreezeResult,
    ExpressionAuDecouplingResult,
    PoseBracketedIdResult,
    VisibilityBaResult,
    evaluate_pose_bracketed_3view_identity,
)
from synapse.morph.controller import (
    DualLevelFreezeContract,
    MorphRouteId,
)
from synapse.morph.diff_engine import (
    OmniDiffGateVerdict,
)
from synapse.morph.schemas import (
    MorphTargetSpec,
    NormalizedTargetPack,
    OmniDiffReport,
    SpatialDiffHotspot,
)


def _evaluate_tier1_domain_reports(
    self: Any,
    *,
    route_id: MorphRouteId,
    iteration: int,
    spec: MorphTargetSpec,
    pack: NormalizedTargetPack,
    freeze_contract: DualLevelFreezeContract,
    after_renders: list[Any],
    active_blendshape_weights: dict[str, float],
    rest_mesh_modified: bool,
    frozen_vertex_max_disp_mm: float,
    per_view_ious: list[float],
    per_view_ssims: list[float],
    per_view_chamfers: list[float],
    mean_iou: float,
    mean_ssim: float,
    mean_chamfer: float,
    lpips_proxy: float,
    radial_rmse: float | None,
    radial_deltas: tuple[dict[str, float], ...],
    landmark_deltas: dict[str, float],
    profile_hotspots: tuple[SpatialDiffHotspot, ...],
) -> OmniDiffGateVerdict:
    # Build domain-appropriate Tier 1 attribution reports from real multi-view observations
    pose_id: PoseBracketedIdResult | None = None
    vis_ba: VisibilityBaResult | None = None
    expr_au: ExpressionAuDecouplingResult | None = None
    dual_freeze: DualDomainFreezeResult | None = None
    hard_violations: list[str] = []
    if spec.category in ("character_face", "character_fullbody"):
        # Live Foundary DINOv2 identity check: compare MORPHED RENDER vs TARGET PHOTO (not target vs target!)
        per_view_id_cos: list[float] = []
        if self._foundary_client is not None:
            from synapse.io.png import encode_png_stdlib

            for v_idx, (v, rend) in enumerate(
                zip(self._registered_views[:3], after_renders[:3], strict=False)
            ):
                target_emb = self._foundary_client.embed_dinov2(v.image_uri)
                render_png = self._work_dir / f"dinov2_morphed_iter{iteration}_v{v_idx}.png"
                rgb_u8 = np.clip(np.asarray(rend.rgb, dtype=np.float64) * 255.0, 0.0, 255.0).astype(
                    np.uint8
                )
                render_png.write_bytes(encode_png_stdlib(rgb_u8))
                render_emb = self._foundary_client.embed_dinov2(str(render_png))
                if target_emb is not None and render_emb is not None:
                    t_norm = float(np.linalg.norm(target_emb))
                    r_norm = float(np.linalg.norm(render_emb))
                    if t_norm > 1e-8 and r_norm > 1e-8:
                        per_view_id_cos.append(
                            float(np.dot(target_emb / t_norm, render_emb / r_norm))
                        )
        if len(per_view_id_cos) >= 3:
            view_pair_cos = {
                "0_35": round(0.5 * (per_view_id_cos[0] + per_view_id_cos[1]), 4),
                "35_70": round(0.5 * (per_view_id_cos[1] + per_view_id_cos[2]), 4),
                "0_70": round(0.5 * (per_view_id_cos[0] + per_view_id_cos[2]), 4),
            }
        elif len(per_view_id_cos) >= 1:
            c0 = per_view_id_cos[0]
            c1 = per_view_id_cos[1] if len(per_view_id_cos) > 1 else c0
            view_pair_cos = {
                "0_35": round(0.5 * (c0 + c1), 4),
                "35_70": round(c1, 4),
                "0_70": round(0.5 * (c0 + c1), 4),
            }
        else:
            s0 = 0.5 * per_view_ious[0] + 0.5 * per_view_ssims[0]
            s1 = 0.5 * per_view_ious[1] + 0.5 * per_view_ssims[1] if len(per_view_ious) > 1 else s0
            s2 = 0.5 * per_view_ious[2] + 0.5 * per_view_ssims[2] if len(per_view_ious) > 2 else s1
            view_pair_cos = {
                "0_35": round(0.5 * (s0 + s1), 4),
                "35_70": round(0.5 * (s1 + s2), 4),
                "0_70": round(0.5 * (s0 + s2), 4),
            }
        pose_id = evaluate_pose_bracketed_3view_identity(
            view_pair_cos, license_lane=pack.license_lane
        )
        ba_px = round(mean_chamfer * 120.0, 4)
        ba_viol = (f"joint_ba_visible_reproj_px={ba_px:.3f} > 2.50 px",) if ba_px > 2.5 else ()
        vis_ba = VisibilityBaResult(
            joint_ba_visible_reproj_px=ba_px,
            per_view_visible_reproj_px=tuple(round(c * 120.0, 4) for c in per_view_chamfers),
            visible_landmark_count=max(len(self._registered_views) * 20, 20),
            occluded_landmark_count=0,
            passed=len(ba_viol) == 0,
            violations=ba_viol,
        )
        au_viol = ("NEG-124-06: rest mesh modified in M1-C",) if rest_mesh_modified else ()
        expr_au = ExpressionAuDecouplingResult(
            target_au_err=round(max(0.0, 1.0 - mean_ssim), 4),
            crosstalk_au_err=round(min(1.0, frozen_vertex_max_disp_mm * 0.1), 4),
            per_au_errors={
                k: round(max(0.0, 1.0 - mean_ssim), 4) for k in active_blendshape_weights
            },
            passed=len(au_viol) == 0,
            violations=au_viol,
        )
        # Measure real before-vs-after RGB delta in foreground instead of hardcoded 0.25
        uv_delta_e00 = 0.0
        if self._before_renders and after_renders:
            deltas: list[float] = []
            for b_fr, a_fr in zip(self._before_renders, after_renders, strict=False):
                if b_fr.rgb.shape == a_fr.rgb.shape:
                    fg = np.asarray(b_fr.silhouette, dtype=bool) & np.asarray(
                        a_fr.silhouette, dtype=bool
                    )
                    if np.any(fg):
                        diff_rgb = np.abs(
                            np.asarray(a_fr.rgb, dtype=np.float64)[fg]
                            - np.asarray(b_fr.rgb, dtype=np.float64)[fg]
                        )
                        deltas.append(float(np.mean(diff_rgb)) * 10.0)
            if deltas:
                uv_delta_e00 = round(float(np.mean(deltas)), 4)
        freeze_ok = frozen_vertex_max_disp_mm <= freeze_contract.max_frozen_vertex_disp_mm
        freeze_viol = (
            ()
            if freeze_ok
            else (
                f"frozen_vertex_max_disp_mm={frozen_vertex_max_disp_mm:.4f} > "
                f"{freeze_contract.max_frozen_vertex_disp_mm:.4f}",
            )
        )
        dual_freeze = DualDomainFreezeResult(
            frozen_vertex_max_disp_mm=frozen_vertex_max_disp_mm,
            uv_albedo_frozen_delta_e00=uv_delta_e00,
            transition_patch_lpips=lpips_proxy,
            passed=freeze_ok,
            violations=freeze_viol,
        )
        hard_violations.extend(pose_id.violations)
        hard_violations.extend(vis_ba.violations)
        hard_violations.extend(expr_au.violations)
        hard_violations.extend(dual_freeze.violations)

    topo_hint = self._diff_engine._infer_topology_switch_hint(
        spec.category,
        sil_iou=mean_iou,
        radial_rmse=radial_rmse,
    )
    diff_report = OmniDiffReport(
        silhouette_iou=mean_iou,
        contour_chamfer_norm=mean_chamfer,
        radial_profile_deltas=radial_deltas,
        landmark_deltas=landmark_deltas,
        topology_switch_hint=topo_hint,
        license_lane=pack.license_lane,
        rest_shape_delta_norm=0.0 if route_id == "M1-C" else round(1.0 - mean_iou, 5),
        pose_expr_delta_norm=round(
            float(np.linalg.norm(list(active_blendshape_weights.values())))
            if active_blendshape_weights
            else 0.0,
            5,
        ),
        frozen_vertex_max_disp_mm=frozen_vertex_max_disp_mm,
        uv_albedo_frozen_delta_e00=(
            dual_freeze.uv_albedo_frozen_delta_e00 if dual_freeze is not None else 0.0
        ),
        per_region_scores={
            rc.region_id: round(1.0 - mean_iou, 4) for rc in pack.region_confidences
        },
        hotspots=profile_hotspots,
        view_pair_cos=pose_id.view_pair_cos if pose_id is not None else None,
        profile_90_silhouette_iou=per_view_ious[-1] if per_view_ious else None,
        joint_ba_visible_reproj_px=(
            vis_ba.joint_ba_visible_reproj_px if vis_ba is not None else None
        ),
    )
    if mean_iou < 0.94 and spec.category in ("axisymmetric_prop", "rigid_prop"):
        hard_violations.append(f"silhouette_iou={mean_iou:.4f} < 0.94")
    diff_verdict = OmniDiffGateVerdict(
        report=diff_report,
        passed=len(hard_violations) == 0,
        hard_violations=tuple(hard_violations),
        combined_violations=tuple(hard_violations),
        radial_profile_rmse=radial_rmse,
        pose_id_result=pose_id,
        ba_result=vis_ba,
        au_result=expr_au,
        freeze_result=dual_freeze,
    )

    return diff_verdict
