# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Pure domain loaders for RFC 0124 OmniMorph-Forge ``MorphTargetSpec`` JSON files.

Extracted from the CLI layer so Tier-2 pipeline stages (:mod:`synapse.pipeline.stages.workflow`)
and Tier-4 CLI handlers (:mod:`synapse.cli._morph`) can share spec parsing without upward
layer dependencies.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from synapse.morph.controller import (
    MAX_ITERATIONS_HARD_CAP,
    MAX_WALL_CLOCK_SEC_HARD_CAP,
    SimulatedForgeKitExecutor,
    SimulatedStepPlan,
    Tier0AnatomyReport,
    Tier2OpticalReport,
)
from synapse.morph.schemas import (
    EXIT_CONFLICT_OR_GATE_ABORT,
    EXIT_CONTRACT_OR_SPDX_VIOLATION,
    AssetCategory,
    DonorAssetMetadata,
    ImageInspectionSignal,
    ImageReference,
    IntentLayer,
    MeshInspectionSignal,
    ModelReference,
    MorphTargetSpec,
    OmniMorphExitError,
    SourceProvenance,
    TextDeltaConstraint,
    ViewHint,
)

__all__ = [
    "_build_executor_from_sim",
    "load_morph_spec_payload",
]

_VALID_CATEGORIES: frozenset[str] = frozenset(
    {
        "axisymmetric_prop",
        "rigid_prop",
        "character_face",
        "character_hand",
        "character_foot",
        "character_hair",
        "character_fullbody",
    }
)
_VALID_PROVENANCES: frozenset[str] = frozenset(
    {"studio_scan", "real_photo", "curated_asset", "ai_generated", "unknown"}
)
_VALID_VIEW_HINTS: frozenset[str] = frozenset(
    {"front", "three_quarter", "side_70", "profile_90", "top", "back", "auto"}
)
_VALID_INTENT_LAYERS: frozenset[str] = frozenset(
    {"auto", "rest_shape", "pose_expr", "appearance", "mixed"}
)


def _parse_step_plan(raw: dict[str, Any]) -> SimulatedStepPlan:
    tier0_raw = raw.get("tier0") or {}
    tier2_raw = raw.get("tier2") or {}
    return SimulatedStepPlan(
        silhouette_iou=float(raw.get("silhouette_iou", 0.97)),
        contour_chamfer_norm=float(raw.get("contour_chamfer_norm", 0.008)),
        radial_profile_rmse=(
            float(raw["radial_profile_rmse"])
            if raw.get("radial_profile_rmse") is not None
            else None
        ),
        topology_switch_hint=raw.get("topology_switch_hint", "homeomorphic_morph"),
        frozen_vertex_max_disp_mm=float(raw.get("frozen_vertex_max_disp_mm", 0.0)),
        uv_albedo_frozen_delta_e00=float(raw.get("uv_albedo_frozen_delta_e00", 0.35)),
        turntable_roundness_err_pct=(
            float(raw["turntable_roundness_err_pct"])
            if raw.get("turntable_roundness_err_pct") is not None
            else None
        ),
        rest_mesh_modified=bool(raw.get("rest_mesh_modified", False)),
        frozen_scope_violated=bool(raw.get("frozen_scope_violated", False)),
        frozen_scope_violation_path=str(raw.get("frozen_scope_violation_path", "")),
        raw_rgb_uncalibrated_bypass=bool(raw.get("raw_rgb_uncalibrated_bypass", False)),
        vlm_override_attempted=bool(raw.get("vlm_override_attempted", False)),
        tier0=Tier0AnatomyReport(
            is_manifold=bool(tier0_raw.get("is_manifold", True)),
            is_open_surface=bool(tier0_raw.get("is_open_surface", False)),
            min_dual_wall_clearance_mm=(
                float(tier0_raw["min_dual_wall_clearance_mm"])
                if tier0_raw.get("min_dual_wall_clearance_mm") is not None
                else None
            ),
            monotonic_profile_warp_valid=bool(tier0_raw.get("monotonic_profile_warp_valid", True)),
            unconstrained_axisymmetric_sculpt=bool(
                tier0_raw.get("unconstrained_axisymmetric_sculpt", False)
            ),
        ),
        tier2=Tier2OpticalReport(
            renderer_backend=str(tier2_raw.get("renderer_backend", "caelum-core")),
            sim_cache_pin_sha256=str(tier2_raw.get("sim_cache_pin_sha256", "a" * 64)),
            thin_walled=bool(tier2_raw.get("thin_walled", False)),
            medium_priority=int(tier2_raw.get("medium_priority", 20)),
            lpips=float(tier2_raw.get("lpips", 0.08)),
            ssim=float(tier2_raw.get("ssim", 0.92)),
            microsurface_b256_passed=bool(tier2_raw.get("microsurface_b256_passed", True)),
            jev_cleanliness_score=float(tier2_raw.get("jev_cleanliness_score", 0.95)),
        ),
    )


def load_morph_spec_payload(spec_path: Path) -> tuple[MorphTargetSpec, dict[str, Any]]:
    """Load and validate a ``MorphTargetSpec`` JSON file plus optional runtime options."""
    if not spec_path.is_file():
        raise OmniMorphExitError(
            f"Morph spec file not found: {spec_path}",
            exit_code=EXIT_CONFLICT_OR_GATE_ABORT,
            diagnostics={"spec_path": str(spec_path)},
            agent_fix_hint="Provide an existing --spec JSON file path.",
        )

    try:
        raw = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise OmniMorphExitError(
            f"Invalid JSON in morph spec {spec_path}: {exc}",
            exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
            diagnostics={"spec_path": str(spec_path)},
            agent_fix_hint="Fix JSON syntax in the --spec file.",
        ) from exc

    if not isinstance(raw, dict):
        raise OmniMorphExitError(
            "Morph spec JSON root must be an object.",
            exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
        )

    task_id = str(raw.get("task_id", "")).strip()
    category_raw = str(raw.get("category", "")).strip()
    if not task_id or category_raw not in _VALID_CATEGORIES:
        raise OmniMorphExitError(
            f"Morph spec requires valid 'task_id' and 'category' in {sorted(_VALID_CATEGORIES)}.",
            exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
            diagnostics={"task_id": task_id, "category": category_raw},
            agent_fix_hint="Set task_id and a valid RFC 0124 AssetCategory in spec JSON.",
        )

    model_refs: list[ModelReference] = []
    for m in raw.get("model_refs", []):
        prov = str(m.get("provenance", "unknown"))
        if prov not in _VALID_PROVENANCES:
            prov = "unknown"
        model_refs.append(
            ModelReference(
                mesh_uri=str(m["mesh_uri"]),
                provenance=cast(SourceProvenance, prov),
                trust_prior=float(m.get("trust_prior", 0.85)),
            )
        )

    image_refs: list[ImageReference] = []
    for im in raw.get("image_refs", []):
        vh = str(im.get("view_hint", "auto"))
        if vh not in _VALID_VIEW_HINTS:
            vh = "auto"
        prov = str(im.get("provenance", "unknown"))
        if prov not in _VALID_PROVENANCES:
            prov = "unknown"
        image_refs.append(
            ImageReference(
                image_uri=str(im["image_uri"]),
                view_hint=cast(ViewHint, vh),
                provenance=cast(SourceProvenance, prov),
                foreground_mask_uri=im.get("foreground_mask_uri"),
                trust_prior=float(im.get("trust_prior", 0.80)),
            )
        )

    tc_raw = raw.get("text_constraint")
    text_constraint: TextDeltaConstraint | None = None
    if isinstance(tc_raw, dict):
        ilayer = str(tc_raw.get("intent_layer", "auto"))
        if ilayer not in _VALID_INTENT_LAYERS:
            ilayer = "auto"
        text_constraint = TextDeltaConstraint(
            raw_prompt=str(tc_raw.get("raw_prompt", "")),
            target_regions=tuple(str(r) for r in tc_raw.get("target_regions", ())),
            frozen_regions=tuple(str(r) for r in tc_raw.get("frozen_regions", ())),
            intent_layer=cast(IntentLayer, ilayer),
        )

    spec = MorphTargetSpec(
        task_id=task_id,
        category=cast(AssetCategory, category_raw),
        base_asset_uri=raw.get("base_asset_uri"),
        model_refs=tuple(model_refs),
        image_refs=tuple(image_refs),
        text_constraint=text_constraint,
        commercial_only=bool(raw.get("commercial_only", True)),
    )

    donor_raw = raw.get("donor")
    donor: DonorAssetMetadata | None = None
    if isinstance(donor_raw, dict):
        donor = DonorAssetMetadata(
            donor_id=str(donor_raw["donor_id"]),
            uri=str(donor_raw["uri"]),
            license_id=str(donor_raw.get("license_id", "CC0-1.0")),
            cosine_similarity=float(donor_raw.get("cosine_similarity", 1.0)),
            research_only=bool(donor_raw.get("research_only", False)),
        )

    mesh_signals: dict[str, MeshInspectionSignal] = {}
    for uri, ms in (raw.get("mesh_signals") or {}).items():
        mesh_signals[str(uri)] = MeshInspectionSignal(
            mesh_uri=str(ms.get("mesh_uri", uri)),
            region_id=str(ms.get("region_id", "global")),
            connected_component_count=int(ms.get("connected_component_count", 1)),
            has_floating_components=bool(ms.get("has_floating_components", False)),
            is_manifold=bool(ms.get("is_manifold", True)),
            has_inner_wall=bool(ms.get("has_inner_wall", True)),
            min_dual_wall_clearance_mm=float(ms.get("min_dual_wall_clearance_mm", 2.0)),
            fused_digits_detected=bool(ms.get("fused_digits_detected", False)),
            digit_count=int(ms["digit_count"]) if ms.get("digit_count") is not None else None,
        )

    image_signals: dict[str, ImageInspectionSignal] = {}
    for uri, ims in (raw.get("image_signals") or {}).items():
        image_signals[str(uri)] = ImageInspectionSignal(
            image_uri=str(ims.get("image_uri", uri)),
            region_id=str(ims.get("region_id", "global")),
            detected_finger_count=(
                int(ims["detected_finger_count"])
                if ims.get("detected_finger_count") is not None
                else None
            ),
            palm_chirality_sign=(
                float(ims["palm_chirality_sign"])
                if ims.get("palm_chirality_sign") is not None
                else None
            ),
            expected_chirality_sign=(
                float(ims["expected_chirality_sign"])
                if ims.get("expected_chirality_sign") is not None
                else None
            ),
            multiview_ba_reproj_px=(
                float(ims["multiview_ba_reproj_px"])
                if ims.get("multiview_ba_reproj_px") is not None
                else None
            ),
            is_primary_view=bool(ims.get("is_primary_view", False)),
        )

    extras: dict[str, Any] = {
        "requested_models": tuple(str(m) for m in raw.get("requested_models", ())),
        "requested_uv_spaces": tuple(str(u) for u in raw.get("requested_uv_spaces", ())),
        "donor": donor,
        "mesh_signals": mesh_signals or None,
        "image_signals": image_signals or None,
        "multiview_ba_reproj_px": (
            float(raw["multiview_ba_reproj_px"])
            if raw.get("multiview_ba_reproj_px") is not None
            else None
        ),
        "primary_view_uri": raw.get("primary_view_uri"),
        "max_iterations": int(raw.get("max_iterations", MAX_ITERATIONS_HARD_CAP)),
        "max_wall_clock_sec": float(raw.get("max_wall_clock_sec", MAX_WALL_CLOCK_SEC_HARD_CAP)),
        "simulation": raw.get("simulation") if isinstance(raw.get("simulation"), dict) else {},
    }
    return spec, extras


def _build_executor_from_sim(sim: dict[str, Any]) -> SimulatedForgeKitExecutor:
    plans_raw = sim.get("step_plans") or []
    step_plans = tuple(_parse_step_plan(p) for p in plans_raw if isinstance(p, dict))
    return SimulatedForgeKitExecutor(
        step_plans=step_plans,
        backend_available=bool(sim.get("backend_available", True)),
        unavailable_service=str(sim.get("unavailable_service", "foundary:sam2")),
        raise_internal_error=bool(sim.get("raise_internal_error", False)),
    )
