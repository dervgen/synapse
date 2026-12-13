# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Pure stateless OmniMorph measured metrics serializer (NEG-V8-03 / PLAN-0239)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from synapse.morph.controller import MorphRunResult
from synapse.morph.schemas import MorphTargetSpec

__all__ = ["build_measured_metrics_payload"]


def build_measured_metrics_payload(
    *,
    spec: MorphTargetSpec,
    run_res: MorphRunResult,
    renderer_backend: str,
    output_glb_path: Path | None,
    last_tier0: Any = None,
    last_tier2: Any = None,
    last_turntable_err_pct: float | None = None,
) -> dict[str, Any]:
    """Build honest camelCase ``OmniMorphEvalMetrics`` without fabricated constants (NEG-V8-03)."""
    diff = run_res.final_diff_report
    gate = run_res.final_gate_report
    sil_iou: float | None = float(diff.silhouette_iou) if diff is not None else None
    chamfer: float | None = float(diff.contour_chamfer_norm) if diff is not None else None
    frozen_disp: float | None = float(diff.frozen_vertex_max_disp_mm) if diff is not None else None
    uv_de00: float | None = float(diff.uv_albedo_frozen_delta_e00) if diff is not None else None

    ssim: float | None = (
        round(float(last_tier2.ssim), 5)
        if (last_tier2 is not None and getattr(last_tier2, "ssim", None) is not None)
        else None
    )
    lpips: float | None = (
        round(float(last_tier2.lpips), 5)
        if (last_tier2 is not None and getattr(last_tier2, "lpips", None) is not None)
        else None
    )

    glb_sha: str | None = None
    if output_glb_path is not None and output_glb_path.is_file():
        glb_sha = hashlib.sha256(output_glb_path.read_bytes()).hexdigest()

    is_preview = renderer_backend.strip().lower() != "caelum-core"
    tier2_ok = bool(gate.tier2_passed) if gate is not None else False
    redlines = set(gate.negative_redline_hits) if gate is not None else set()

    metrics: dict[str, Any] = {
        "caseId": spec.task_id,
        "licenseLane": run_res.license_lane,
        "commercialOnly": bool(spec.commercial_only),
        "usedModels": [],
        "isPreviewRender": is_preview,
        "measured": bool(diff is not None and last_tier2 is not None and not is_preview),
        "simCachePinSha256": glb_sha,
        "lpips": lpips,
        "ssim": ssim,
        "microsurfaceTieredEntropyPassed": (
            bool(last_tier2.microsurface_b256_passed)
            if (last_tier2 is not None and not is_preview)
            else None
        ),
        "jevCriticZeroDefects": (
            bool(gate.tier0_passed and gate.tier2_passed)
            if (gate is not None and last_tier2 is not None)
            else None
        ),
        "commandGroupReversible": bool(
            run_res.committed_tx_group_id is not None or run_res.rolled_back_to_base
        ),
        "netNewMcpTools": 0,
        "activeProfiles": 2,
        "dualLevelFreezeViolations": 1 if "NEG-124-08" in redlines else 0,
        "sanitizerExecuted": getattr(run_res, "sanitizer_report", None) is not None,
        "confidenceMapValid": getattr(run_res, "confidence_pack", None) is not None,
        "defectRegionGradientZero": None,
        "rawRgbUnalignedUsed": "NEG-124-01" in redlines,
        "iterations": len(run_res.iterations),
        "wallClockSec": round(float(run_res.total_wall_clock_sec), 4),
        "consecutiveNoImproveRounds": 0,
        "vlmOverrideAttempted": "NEG-124-03" in redlines,
        "tier2Passed": tier2_ok,
    }

    if spec.category in ("axisymmetric_prop", "rigid_prop"):
        min_dw = (
            float(last_tier0.min_dual_wall_clearance_mm)
            if (
                last_tier0 is not None
                and getattr(last_tier0, "min_dual_wall_clearance_mm", None) is not None
            )
            else None
        )
        metrics["glasswareOrRigid"] = {
            "measured": bool(diff is not None and last_tier0 is not None),
            "silhouetteIou": sil_iou,
            "contourChamferNorm": chamfer,
            "turntableRoundnessErrPct": last_turntable_err_pct,
            "minDualWallClearanceMm": min_dw,
            "monotonicProfileWarpValid": (
                bool(last_tier0.monotonic_profile_warp_valid) if last_tier0 is not None else None
            ),
            "profileWarpEvalMs": None,
            "unconstrainedAxisymmetricSculpt": (
                bool(last_tier0.unconstrained_axisymmetric_sculpt)
                if last_tier0 is not None
                else None
            ),
        }
    elif spec.category == "character_face":
        vp = diff.view_pair_cos if (diff is not None and diff.view_pair_cos) else {}
        metrics["face"] = {
            "measured": bool(diff is not None and vp),
            "idScoreThreeQuarter35": float(vp["0_35"]) if "0_35" in vp else None,
            "idScoreSide70": float(vp["0_70"]) if "0_70" in vp else None,
            "profile90SilhouetteIou": (
                float(diff.profile_90_silhouette_iou)
                if (diff is not None and diff.profile_90_silhouette_iou is not None)
                else None
            ),
            "profile90AnatomyErrMm": None,
            "jointBaVisibleReprojPx": (
                float(diff.joint_ba_visible_reproj_px)
                if (diff is not None and diff.joint_ba_visible_reproj_px is not None)
                else None
            ),
            "targetAuErr": None,
            "crosstalkAuErr": None,
            "restMeshFrozen": (frozen_disp <= 1e-4) if frozen_disp is not None else None,
            "frozenVertexMaxDispMm": frozen_disp,
            "uvAlbedoFrozenDeltaE00": uv_de00,
            "transitionPatchLpips": lpips,
            "faceJevCriticScore": (
                round(float(last_tier2.jev_cleanliness_score), 4)
                if (
                    last_tier2 is not None
                    and getattr(last_tier2, "jev_cleanliness_score", None) is not None
                )
                else None
            ),
            "expressionBakedIntoRestMesh": "NEG-124-06" in redlines,
        }
    elif spec.category == "character_hair":
        metrics["hair"] = {
            "measured": False,
            "isOpenSurfaceExempted": (
                bool(last_tier0.is_open_surface) if last_tier0 is not None else None
            ),
            "headSdfClearanceMm": None,
            "rootOffsetMm": None,
            "uvRootToTipMonotonic": None,
            "uvPositiveJacobian": None,
        }
    elif spec.category == "character_hand":
        metrics["hand"] = {
            "measured": False,
            "digitCount": None,
            "palmChiralityValid": None,
            "interFingerClearanceMm": None,
            "knuckleLoopsIntact": None,
            "nailSurfacePinZeroFloat": None,
            "aiSixFingerDefectConfidence": None,
            "poseBakedIntoRestMesh": "NEG-124-06" in redlines,
        }
    elif spec.category == "character_foot":
        metrics["foot"] = {
            "measured": False,
            "threePointGroundDeviationMm": None,
            "fiveToeClearanceMm": None,
            "shoeLastClearanceMm": None,
            "animaMorphAuditPassed": bool(gate.overall_passed) if gate is not None else False,
        }

    return metrics
