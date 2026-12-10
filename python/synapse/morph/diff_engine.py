# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Phase 2 Unified Differential Engine (``OmniDiffEngine`` -> ``OmniDiffReport``).

Combines:
- Silhouette IoU (``synapse.metrics.fgpp_fidelity.silhouette_iou``) & normalized contour Chamfer
- Unbiased 1D radial profile ``r_true(y)`` and 5-landmark comparison (``G124-02/03``)
- State-disentangled Rest Shape vs Pose/Expression deltas (``NEG-124-06``)
- All 5 spatial attribution dimensions from :mod:`synapse.morph.attribution` (``R124-07``)
- ``FaceJevCritic`` non-overriding hard-gate verdict (``NEG-124-10``)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from synapse.inspect.face_jev_critic import FaceJevAuditReport, FaceJevCritic, FaceJevObservation
from synapse.metrics.fgpp_fidelity import silhouette_iou as silhouette_iou
from synapse.morph.attribution import (
    FACE_SEVEN_REGIONS,
    DualDomainFreezeResult,
    ExpressionAuDecouplingResult,
    FacialProportion3DResult,
    OcclusionAttributionResult,
    PoseBracketedIdResult,
    UvAlbedoAttributionResult,
    VisibilityBaResult,
    compute_feathered_occlusion_attribution,
    compute_uv_albedo_attribution,
    evaluate_3d_facial_proportions,
    evaluate_dual_domain_freeze_silence,
    evaluate_expression_au_decoupling,
    evaluate_face_jev_non_overriding_gate,
    evaluate_pose_bracketed_3view_identity,
)
from synapse.morph.revolve_calibrator import (
    RevolveCalibrationResult,
    assert_calibrated_revolve_input,
)
from synapse.morph.schemas import (
    AssetCategory,
    EvalLicenseLane,
    OmniDiffReport,
    SpatialDiffHotspot,
    TopologySwitchHint,
)

__all__ = [
    "OmniDiffEngine",
    "OmniDiffGateVerdict",
    "compare_radial_profiles",
    "compute_contour_chamfer_norm",
]


def _extract_contour_points(mask: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Extract 2D boundary coordinates ``(N, 2)`` (y, x) of a binary silhouette mask."""
    m = np.asarray(mask, dtype=bool)
    if not np.any(m):
        return np.zeros((0, 2), dtype=np.float64)
    padded = np.pad(m, 1, mode="constant", constant_values=False)
    interior = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    boundary = m & (~interior)
    ys, xs = np.nonzero(boundary)
    return np.stack([ys.astype(np.float64), xs.astype(np.float64)], axis=-1)


def compute_contour_chamfer_norm(
    pred_mask: NDArray[Any],
    ref_mask: NDArray[Any],
    *,
    max_points: int = 512,
) -> float:
    """Symmetric 2D contour Chamfer distance normalized by reference silhouette bbox diagonal."""
    pm = np.asarray(pred_mask, dtype=np.float64) > 0.5
    rm = np.asarray(ref_mask, dtype=np.float64) > 0.5
    if not np.any(pm) and not np.any(rm):
        return 0.0
    if not np.any(pm) or not np.any(rm):
        return 1.0

    pts_p = _extract_contour_points(pm)
    pts_r = _extract_contour_points(rm)
    if pts_p.shape[0] == 0 or pts_r.shape[0] == 0:
        return 1.0

    if pts_p.shape[0] > max_points:
        idx = np.linspace(0, pts_p.shape[0] - 1, max_points, dtype=np.int64)
        pts_p = pts_p[idx]
    if pts_r.shape[0] > max_points:
        idx = np.linspace(0, pts_r.shape[0] - 1, max_points, dtype=np.int64)
        pts_r = pts_r[idx]

    ys_r, xs_r = np.nonzero(rm)
    diag = math.hypot(
        float(ys_r.max() - ys_r.min() + 1),
        float(xs_r.max() - xs_r.min() + 1),
    )
    diag = max(diag, 1.0)

    # Pairwise Euclidean distance matrix (N_p, N_r)
    diff = pts_p[:, None, :] - pts_r[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=-1))
    d_p2r = float(np.mean(np.min(dists, axis=1)))
    d_r2p = float(np.mean(np.min(dists, axis=0)))
    return float(0.5 * (d_p2r + d_r2p) / diag)


def compare_radial_profiles(
    pred_y_norm: NDArray[np.float64],
    pred_r: NDArray[np.float64],
    ref_calibration: RevolveCalibrationResult,
    *,
    pred_landmarks: Mapping[str, float] | None = None,
    foreground_mask_provided: bool = True,
) -> tuple[float, tuple[dict[str, float], ...], dict[str, float], tuple[SpatialDiffHotspot, ...]]:
    """Compare predicted 1D axisymmetric profile against calibrated reference ``r_true(y)``.

    Enforces ``NEG-124-01`` via :func:`assert_calibrated_revolve_input`.
    Returns ``(radial_profile_rmse, radial_profile_deltas, landmark_deltas, hotspots)``.
    """
    assert_calibrated_revolve_input(
        ref_calibration,
        foreground_mask_provided=foreground_mask_provided,
    )
    ref_y = ref_calibration.profile_y_norm
    ref_r = ref_calibration.profile_r_true
    pred_r_aligned = np.interp(ref_y, pred_y_norm, pred_r)
    diff = pred_r_aligned - ref_r
    rmse = float(np.sqrt(np.mean(diff * diff)))

    # Emit 8 summary height-band deltas + full landmark deltas
    band_indices = np.linspace(0, ref_y.size - 1, min(8, ref_y.size), dtype=np.int64)
    deltas = tuple(
        {
            "y_norm": round(float(ref_y[i]), 4),
            "r_pred": round(float(pred_r_aligned[i]), 5),
            "r_ref": round(float(ref_r[i]), 5),
            "delta_r": round(float(diff[i]), 5),
        }
        for i in band_indices
    )

    lmk_deltas: dict[str, float] = {}
    if pred_landmarks is not None:
        for k, v_ref in ref_calibration.landmarks.items():
            v_pred = float(pred_landmarks.get(k, v_ref))
            lmk_deltas[k] = round(v_pred - float(v_ref), 4)
    else:
        for k in ref_calibration.landmarks:
            lmk_deltas[k] = 0.0

    hotspots: list[SpatialDiffHotspot] = []
    if rmse > 0.03:
        worst_idx = int(np.argmax(np.abs(diff)))
        worst_y = float(ref_y[worst_idx])
        region = "base" if worst_y < 0.15 else ("stem" if worst_y < 0.45 else "bowl")
        hotspots.append(
            SpatialDiffHotspot(
                region_id=region,
                severity=round(float(np.clip(rmse / 0.10, 0.0, 1.0)), 4),
                metric_name="profile_delta",
                value=round(rmse, 5),
                remediation_hint=(
                    f"Adjust profile_warp knot near y_norm={worst_y:.2f} "
                    f"(radial_profile_rmse={rmse:.4f} > 0.03)."
                ),
            )
        )

    return round(rmse, 5), deltas, lmk_deltas, tuple(hotspots)


@dataclass(frozen=True)
class OmniDiffGateVerdict:
    """Structured Phase 2 differential report plus combined hard-gate & FaceJevCritic verdict."""

    report: OmniDiffReport
    passed: bool
    hard_violations: tuple[str, ...]
    combined_violations: tuple[str, ...]
    radial_profile_rmse: float | None = None
    uv_result: UvAlbedoAttributionResult | None = None
    occlusion_result: OcclusionAttributionResult | None = None
    proportion_3d_result: FacialProportion3DResult | None = None
    pose_id_result: PoseBracketedIdResult | None = None
    ba_result: VisibilityBaResult | None = None
    au_result: ExpressionAuDecouplingResult | None = None
    freeze_result: DualDomainFreezeResult | None = None
    jev_report: FaceJevAuditReport | None = None


class OmniDiffEngine:
    """Unified Phase 2 differential & 5-dimensional spatial attribution engine."""

    @staticmethod
    def _infer_topology_switch_hint(
        category: AssetCategory,
        *,
        sil_iou: float,
        radial_rmse: float | None,
        is_faceted: bool = False,
    ) -> TopologySwitchHint:
        if category == "character_hair":
            return "groom_rebuild" if sil_iou < 0.80 else "homeomorphic_morph"
        if category == "axisymmetric_prop":
            if is_faceted:
                return "faceted_remodel"
            if (radial_rmse is not None and radial_rmse > 0.08) or sil_iou < 0.78:
                return "revolve_reprofile"
            return "homeomorphic_morph"
        return "homeomorphic_morph"

    def compute_report(
        self,
        *,
        category: AssetCategory,
        license_lane: EvalLicenseLane = "commercial",
        pred_silhouette: NDArray[Any] | None = None,
        ref_silhouette: NDArray[Any] | None = None,
        pred_profile_y_norm: NDArray[np.float64] | None = None,
        pred_profile_r: NDArray[np.float64] | None = None,
        pred_profile_landmarks: Mapping[str, float] | None = None,
        ref_calibration: RevolveCalibrationResult | None = None,
        is_faceted_target: bool = False,
        rest_shape_delta_norm: float = 0.0,
        pose_expr_delta_norm: float = 0.0,
        # Dimension 1: Canonical delit UV Albedo
        pred_albedo_uv: NDArray[Any] | None = None,
        ref_albedo_uv: NDArray[Any] | None = None,
        frozen_uv_mask: NDArray[Any] | None = None,
        visible_uv_mask: NDArray[Any] | None = None,
        uv_region_masks: Mapping[str, NDArray[Any]] | None = None,
        # Dimension 2: Feathered 7-region occlusion sensitivity
        pred_face_rgb: NDArray[Any] | None = None,
        ref_face_rgb: NDArray[Any] | None = None,
        face_region_masks: Mapping[str, NDArray[Any]] | None = None,
        mean_face_rgb: NDArray[Any] | None = None,
        face_visibility_mask: NDArray[Any] | None = None,
        # Dimension 3: 3D proportions & ±90° profile
        pred_landmarks_3d_mm: Mapping[str, Sequence[float]] | None = None,
        ref_landmarks_3d_mm: Mapping[str, Sequence[float]] | None = None,
        profile_90_pred_mask: NDArray[Any] | None = None,
        profile_90_ref_mask: NDArray[Any] | None = None,
        # Dimension 4: Pose-bracketed 3-view ID, visibility-weighted BA, AU & Dual Freeze
        view_pair_cos: Mapping[str, float] | None = None,
        ba_result: VisibilityBaResult | None = None,
        pred_aus: Mapping[str, float] | None = None,
        target_aus: Mapping[str, float] | None = None,
        target_au_names: Sequence[str] = (),
        pred_vertices_m: NDArray[Any] | None = None,
        ref_vertices_m: NDArray[Any] | None = None,
        frozen_vertex_mask: NDArray[Any] | None = None,
        pred_transition_rgb: NDArray[Any] | None = None,
        ref_transition_rgb: NDArray[Any] | None = None,
        is_expression_only_m1c: bool = False,
        # Dimension 5: FaceJevCritic non-overriding gate
        jev_report: FaceJevAuditReport | None = None,
        jev_observation: FaceJevObservation | None = None,
        jev_critic: FaceJevCritic | None = None,
    ) -> OmniDiffGateVerdict:
        """Run Phase 2 differential analysis and assemble :class:`OmniDiffGateVerdict`."""
        hard_violations: list[str] = []
        all_hotspots: list[SpatialDiffHotspot] = []

        # Silhouette IoU & contour Chamfer
        if pred_silhouette is not None and ref_silhouette is not None:
            sil_iou = float(
                silhouette_iou(
                    np.asarray(pred_silhouette, dtype=np.float64) > 0.5,
                    np.asarray(ref_silhouette, dtype=np.float64) > 0.5,
                )
            )
            chamfer = compute_contour_chamfer_norm(pred_silhouette, ref_silhouette)
            if category in ("axisymmetric_prop", "rigid_prop"):
                if sil_iou < 0.94:
                    hard_violations.append(f"silhouette_iou={sil_iou:.4f} < 0.94")
                if chamfer > 0.015:
                    hard_violations.append(f"contour_chamfer_norm={chamfer:.4f} > 0.015")
        else:
            sil_iou = 1.0
            chamfer = 0.0

        # Radial profile deltas (axisymmetric props)
        radial_rmse: float | None = None
        radial_deltas: tuple[dict[str, float], ...] = ()
        lmk_deltas: dict[str, float] = {}
        if pred_profile_y_norm is not None and pred_profile_r is not None:
            if ref_calibration is None:
                assert_calibrated_revolve_input(None, foreground_mask_provided=False)
            else:
                radial_rmse, radial_deltas, lmk_deltas, prof_hs = compare_radial_profiles(
                    pred_profile_y_norm,
                    pred_profile_r,
                    ref_calibration,
                    pred_landmarks=pred_profile_landmarks,
                    foreground_mask_provided=True,
                )
                all_hotspots.extend(prof_hs)
                if radial_rmse > 0.03:
                    hard_violations.append(f"radial_profile_rmse={radial_rmse:.4f} > 0.03")
                for k, delta in lmk_deltas.items():
                    if abs(delta) >= 0.03:
                        hard_violations.append(f"landmark_delta[{k}]={delta:+.4f} >= 0.03")

        # Dimension 1: Canonical delit UV Albedo ΔE00
        uv_res: UvAlbedoAttributionResult | None = None
        uv_frozen_de = 0.0
        if pred_albedo_uv is not None and ref_albedo_uv is not None:
            uv_res = compute_uv_albedo_attribution(
                pred_albedo_uv,
                ref_albedo_uv,
                frozen_uv_mask=frozen_uv_mask,
                visible_uv_mask=visible_uv_mask,
                uv_region_masks=uv_region_masks,
            )
            uv_frozen_de = uv_res.frozen_uv_delta_e00
            all_hotspots.extend(uv_res.hotspots)
            if not uv_res.frozen_gate_passed:
                hard_violations.append(f"uv_albedo_frozen_delta_e00={uv_frozen_de:.3f} > 1.50")

        # Dimension 2: Feathered area-normalized 7-region occlusion sensitivity
        occ_res: OcclusionAttributionResult | None = None
        per_region_scores: dict[str, float] = {r: 1.0 for r in FACE_SEVEN_REGIONS}
        if pred_face_rgb is not None and ref_face_rgb is not None:
            occ_res = compute_feathered_occlusion_attribution(
                pred_face_rgb,
                ref_face_rgb,
                region_masks=face_region_masks,
                mean_face_image=mean_face_rgb,
                visibility_mask=face_visibility_mask,
            )
            for reg, rscore in occ_res.region_scores.items():
                # Convert attribution lift into similarity proxy in [0, 1] (lower = worse region)
                per_region_scores[reg] = round(
                    float(np.clip(1.0 - max(0.0, rscore.score_attr), 0.0, 1.0)), 4
                )
            all_hotspots.extend(occ_res.hotspots)

        # Dimension 3: 3D skeletal/facial proportions & ±90° profile
        prop_res: FacialProportion3DResult | None = None
        prof_90_iou: float | None = None
        if pred_landmarks_3d_mm is not None and ref_landmarks_3d_mm is not None:
            prop_res = evaluate_3d_facial_proportions(
                pred_landmarks_3d_mm,
                ref_landmarks_3d_mm,
                profile_90_pred_mask=profile_90_pred_mask,
                profile_90_ref_mask=profile_90_ref_mask,
            )
            prof_90_iou = prop_res.profile_90_silhouette_iou
            all_hotspots.extend(prop_res.hotspots)
            hard_violations.extend(prop_res.violations)
        elif profile_90_pred_mask is not None and profile_90_ref_mask is not None:
            prof_90_iou = round(
                float(
                    silhouette_iou(
                        np.asarray(profile_90_pred_mask, dtype=np.float64) > 0.5,
                        np.asarray(profile_90_ref_mask, dtype=np.float64) > 0.5,
                    )
                ),
                4,
            )
            if prof_90_iou < 0.93:
                hard_violations.append(f"profile_90_silhouette_iou={prof_90_iou:.4f} < 0.93")

        # Dimension 4a: Pose-bracketed 3-view identity
        pose_id_res: PoseBracketedIdResult | None = None
        view_pair_out: dict[str, float] | None = None
        if view_pair_cos is not None:
            pose_id_res = evaluate_pose_bracketed_3view_identity(
                view_pair_cos,
                license_lane=license_lane,
            )
            view_pair_out = dict(pose_id_res.view_pair_cos)
            hard_violations.extend(pose_id_res.violations)

        # Dimension 4b: Visibility-weighted joint BA
        joint_ba_px: float | None = None
        if ba_result is not None:
            joint_ba_px = ba_result.joint_ba_visible_reproj_px
            hard_violations.extend(ba_result.violations)

        # Dimension 4c: Expression AU decoupling
        au_res: ExpressionAuDecouplingResult | None = None
        if pred_aus is not None and target_aus is not None:
            au_res = evaluate_expression_au_decoupling(pred_aus, target_aus, target_au_names)
            hard_violations.extend(au_res.violations)

        # Dimension 4d: Dual-domain freeze silence
        freeze_res: DualDomainFreezeResult | None = None
        frozen_max_disp = 0.0
        if (
            pred_vertices_m is not None
            and ref_vertices_m is not None
            and frozen_vertex_mask is not None
        ):
            freeze_res = evaluate_dual_domain_freeze_silence(
                pred_vertices_m,
                ref_vertices_m,
                frozen_vertex_mask,
                pred_albedo_uv=pred_albedo_uv,
                ref_albedo_uv=ref_albedo_uv,
                frozen_uv_mask=frozen_uv_mask,
                pred_transition_rgb=pred_transition_rgb,
                ref_transition_rgb=ref_transition_rgb,
                is_expression_only_m1c=is_expression_only_m1c,
            )
            frozen_max_disp = freeze_res.frozen_vertex_max_disp_mm
            uv_frozen_de = max(uv_frozen_de, freeze_res.uv_albedo_frozen_delta_e00)
            for v in freeze_res.violations:
                if v not in hard_violations:
                    hard_violations.append(v)

        # Sort hotspots by severity descending
        all_hotspots.sort(key=lambda h: h.severity, reverse=True)
        topo_hint = self._infer_topology_switch_hint(
            category,
            sil_iou=sil_iou,
            radial_rmse=radial_rmse,
            is_faceted=is_faceted_target,
        )

        report = OmniDiffReport(
            silhouette_iou=round(sil_iou, 4),
            contour_chamfer_norm=round(chamfer, 5),
            radial_profile_deltas=radial_deltas,
            landmark_deltas=lmk_deltas,
            topology_switch_hint=topo_hint,
            license_lane=license_lane,
            rest_shape_delta_norm=round(float(rest_shape_delta_norm), 5),
            pose_expr_delta_norm=round(float(pose_expr_delta_norm), 5),
            frozen_vertex_max_disp_mm=round(frozen_max_disp, 5),
            uv_albedo_frozen_delta_e00=round(uv_frozen_de, 4),
            per_region_scores=per_region_scores,
            hotspots=tuple(all_hotspots),
            view_pair_cos=view_pair_out,
            profile_90_silhouette_iou=prof_90_iou,
            joint_ba_visible_reproj_px=joint_ba_px,
        )

        # Dimension 5: FaceJevCritic non-overriding gate (NEG-124-10)
        final_passed, combined_violations, final_jev = evaluate_face_jev_non_overriding_gate(
            hard_violations,
            jev_report=jev_report,
            jev_observation=jev_observation,
            critic=jev_critic,
        )

        return OmniDiffGateVerdict(
            report=report,
            passed=final_passed,
            hard_violations=tuple(hard_violations),
            combined_violations=tuple(combined_violations),
            radial_profile_rmse=radial_rmse,
            uv_result=uv_res,
            occlusion_result=occ_res,
            proportion_3d_result=prop_res,
            pose_id_result=pose_id_res,
            ba_result=ba_result,
            au_result=au_res,
            freeze_result=freeze_res,
            jev_report=final_jev,
        )
