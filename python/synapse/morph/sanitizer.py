# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Phase 0 ReferenceSanitizer: Dual-Track SPDX Gate, AI Defect Disinfection & Conflict Arbitration.

Implements:
- ``DESIGN-0124-01 §1.1 & §3`` (Commercial/Research dual-track SPDX, ConfidenceMap, AbortConflict)
- ``DESIGN-0124-03 §1.1 & §3`` (Text-to-DualLevelFreeze compiler, ExitCode 10/20)
- ``REVIEW-2026-12-08-RFC0124`` (``R124-04``, ``R124-12``)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from synapse.errors import ContractValidationError
from synapse.models.profiles import (
    FACE_TEX_MODEL_PROFILES,
    STUDIO_MODEL_PROFILES,
    ModelProfileV1,
    assert_commercial_compliance,
)
from synapse.morph.schemas import (
    EXIT_CONFLICT_OR_GATE_ABORT,
    EXIT_CONTRACT_OR_SPDX_VIOLATION,
    AssetCategory,
    DonorAssetMetadata,
    DualLevelFreezeSpec,
    EvalLicenseLane,
    ImageInspectionSignal,
    MeshInspectionSignal,
    MorphTargetSpec,
    NormalizedTargetPack,
    OmniMorphExitError,
    RegionConfidence,
    TextDeltaConstraint,
    UsableSignal,
)
from synapse.recon.donor_probe_router import (
    DonorCandidate,
    DonorRouteDecision,
    assert_donor_spdx_compliance,
    is_spdx_commercial_safe,
    route_donor_initialization,
)

__all__ = [
    "BA_CONFLICT_THRESHOLD_PX",
    "COMMERCIAL_SAFE_MODELS",
    "CONFLICT_PRIORITY_RANKS",
    "DEFAULT_MIN_DUAL_WALL_MM",
    "MEAN_CONFIDENCE_ABORT_THRESHOLD",
    "MORPH_MODEL_CATALOG",
    "REGION_ADJACENCY_GRAPH",
    "RESEARCH_ONLY_MODELS",
    "ConflictResolution",
    "ConflictSource",
    "ReferenceSanitizer",
    "arbitrate_conflicts",
    "check_morph_license_compliance",
    "compile_dual_level_freeze",
]

# R124-04 Commercial vs Research-Eval Dual-Track Model & UV Space Registry
COMMERCIAL_SAFE_MODELS: frozenset[str] = frozenset(
    {
        "sam2",
        "segformer_face_parsing",
        "human_parsing",
        "mediapipe_face_landmarker",
        "face_landmark_ba",
        "dinov2_embed",
        "qwen2.5-vl-7b",
        "qwen2.5-vl-72b",
        "dervgen_head_v1",
        "gnm_v3",
        "gnm_v3_head",
        "mpfb2_head",
    }
)

RESEARCH_ONLY_MODELS: frozenset[str] = frozenset(
    {
        "arcface_r100",
        "smirk",
        "smirk_flame_fit",
        "vhap",
        "vhap_flame_fit",
        "flame_2023",
        "hamer",
        "mano",
    }
)

# Machine-decidable AbortConflict thresholds (R124-12 / DESIGN-0124-01 §3.2)
MEAN_CONFIDENCE_ABORT_THRESHOLD: float = 0.35
BA_CONFLICT_THRESHOLD_PX: float = 8.0
DEFAULT_MIN_DUAL_WALL_MM: float = 1.2
FALLBACK_CONFIDENCE_FLOOR: float = 0.50

# Conflict arbitration priority (lower rank = higher priority, DESIGN-0124-01 §3.2)
ConflictSourceTier = Literal[
    "text_explicit_freeze_or_quant",
    "high_trust_3d_or_real_multiview",
    "single_photo_or_high_conf_image",
    "ai_coarse_mesh_or_global_adjective",
]

CONFLICT_PRIORITY_RANKS: dict[ConflictSourceTier, int] = {
    "text_explicit_freeze_or_quant": 1,
    "high_trust_3d_or_real_multiview": 2,
    "single_photo_or_high_conf_image": 3,
    "ai_coarse_mesh_or_global_adjective": 4,
}

# Topological adjacency graph for 1-2 ring smooth transition buffer detection
REGION_ADJACENCY_GRAPH: dict[str, frozenset[str]] = {
    "brows": frozenset({"forehead", "eyes", "nose"}),
    "eyes": frozenset({"brows", "nose", "cheeks", "forehead"}),
    "nose": frozenset({"brows", "eyes", "cheeks", "mouth", "nasolabial"}),
    "mouth": frozenset({"nose", "cheeks", "jawline", "nasolabial", "chin"}),
    "nasolabial": frozenset({"nose", "mouth", "cheeks"}),
    "jawline": frozenset({"mouth", "cheeks", "chin", "neck"}),
    "chin": frozenset({"mouth", "jawline", "neck"}),
    "cheeks": frozenset({"eyes", "nose", "mouth", "jawline", "nasolabial"}),
    "forehead": frozenset({"brows", "eyes", "hair.bangs", "hair.scalp"}),
    "hair.bangs": frozenset({"forehead", "brows", "hair.scalp"}),
    "hair.scalp": frozenset({"forehead", "hair.bangs"}),
    "left_hand.fingers": frozenset({"left_hand.palm", "left_hand.thumb"}),
    "right_hand.fingers": frozenset({"right_hand.palm", "right_hand.thumb"}),
    "foot.toes": frozenset({"foot.forefoot", "foot.arch"}),
    "foot.heel": frozenset({"foot.arch", "foot.ankle"}),
    "bowl": frozenset({"rim", "stem"}),
    "stem": frozenset({"bowl", "base"}),
    "base": frozenset({"stem"}),
    "rim": frozenset({"bowl"}),
}


def _make_morph_profile(
    model_id: str,
    *,
    family: str,
    license_id: str,
    commercial_allowed: bool,
) -> ModelProfileV1:
    return ModelProfileV1(
        model_id=model_id,
        family=family,
        display_name=model_id,
        model_repo=f"dervgen/{model_id}",
        input_modalities=("single_image", "multi_view"),
        nvme_gb=0.5,
        min_vram_gb=2.0,
        supports_offload=True,
        license_id=license_id,
        commercial_allowed=commercial_allowed,
        base_credits=1,
        outputs=("morph_signal",),
    )


def _build_morph_model_catalog() -> dict[str, ModelProfileV1]:
    catalog: dict[str, ModelProfileV1] = {
        **STUDIO_MODEL_PROFILES,
        **FACE_TEX_MODEL_PROFILES,
    }
    commercial_extras: dict[str, tuple[str, str]] = {
        "sam2": ("segmentation", "Apache-2.0"),
        "human_parsing": ("human_parsing", "Apache-2.0"),
        "face_landmark_ba": ("face_3dmm_fit", "Apache-2.0"),
        "dinov2_embed": ("identity_embed", "Apache-2.0"),
        "qwen2.5-vl-7b": ("vlm_critic", "Apache-2.0"),
        "qwen2.5-vl-72b": ("vlm_critic", "Apache-2.0"),
        "dervgen_head_v1": ("canonical_uv_space", "DERVGEN-INTERNAL"),
        "gnm_v3": ("canonical_uv_space", "Apache-2.0"),
        "mpfb2_head": ("canonical_uv_space", "CC0-1.0"),
    }
    for mid, (family, lic) in commercial_extras.items():
        if mid not in catalog:
            catalog[mid] = _make_morph_profile(
                mid, family=family, license_id=lic, commercial_allowed=True
            )

    research_extras: dict[str, tuple[str, str]] = {
        "smirk": ("face_3dmm_fit", "FLAME-NonCommercial"),
        "vhap": ("face_3dmm_fit", "FLAME-NonCommercial"),
        "flame_2023": ("canonical_uv_space", "FLAME-NonCommercial"),
        "hamer": ("hand_pose", "MANO-NonCommercial"),
        "mano": ("hand_topology", "MANO-NonCommercial"),
    }
    for mid, (family, lic) in research_extras.items():
        if mid not in catalog:
            catalog[mid] = _make_morph_profile(
                mid, family=family, license_id=lic, commercial_allowed=False
            )
    return catalog


MORPH_MODEL_CATALOG: dict[str, ModelProfileV1] = _build_morph_model_catalog()


def check_morph_license_compliance(
    requested_models: Sequence[str],
    *,
    commercial_only: bool = True,
    requested_uv_spaces: Sequence[str] = (),
    donor: DonorAssetMetadata | None = None,
) -> EvalLicenseLane:
    """Enforce RFC 0124 commercial/research dual-track SPDX compliance (R124-04 / NEG-FT01).

    Raises :class:`OmniMorphExitError` with ``EXIT_CONTRACT_OR_SPDX_VIOLATION`` (10)
    when ``commercial_only=True`` and any requested model, UV space, or donor template
    is non-commercial or unrecognized.
    """
    all_ids = [str(m).strip() for m in (*requested_models, *requested_uv_spaces) if str(m).strip()]

    if commercial_only:
        non_commercial_hits: list[str] = []
        for item in all_ids:
            if item in RESEARCH_ONLY_MODELS:
                non_commercial_hits.append(item)

        try:
            assert_commercial_compliance(
                all_ids,
                commercial_only=True,
                catalog=MORPH_MODEL_CATALOG,
            )
        except ContractValidationError as exc:
            raise OmniMorphExitError(
                str(exc),
                exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                diagnostics={
                    "commercial_only": True,
                    "requested_models": list(requested_models),
                    "requested_uv_spaces": list(requested_uv_spaces),
                    "research_only_hits": non_commercial_hits,
                    "allowed_commercial_models": sorted(COMMERCIAL_SAFE_MODELS),
                },
                agent_fix_hint=(
                    "Use commercial-safe models (e.g. dinov2_embed, mediapipe_face_landmarker, "
                    "face_landmark_ba, dervgen_head_v1) or set commercial_only=False for internal "
                    "research_eval benchmarks."
                ),
            ) from exc

        if donor is not None and (
            donor.research_only or not is_spdx_commercial_safe(donor.license_id)
        ):
            try:
                assert_donor_spdx_compliance(
                    "RESEARCH-ONLY" if donor.research_only else donor.license_id,
                    commercial_only=True,
                    donor_id=donor.donor_id,
                )
            except ContractValidationError as exc:
                raise OmniMorphExitError(
                    str(exc),
                    exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                    diagnostics={
                        "commercial_only": True,
                        "donor_id": donor.donor_id,
                        "donor_uri": donor.uri,
                        "donor_license_id": donor.license_id,
                        "donor_research_only": donor.research_only,
                    },
                    agent_fix_hint=(
                        "Select a CC0-1.0/Apache-2.0/MIT donor template with research_only=False."
                    ),
                ) from exc

        return "commercial"

    return "research_eval"


def _default_rest_scope_path(category: AssetCategory) -> str:
    """Return canonical RFC 6901 JSON Pointer for the rest-shape geometry of an asset category."""
    mapping: dict[AssetCategory, str] = {
        "character_face": "/meshes/head/rest_positions",
        "character_fullbody": "/meshes/head/rest_positions",
        "character_hand": "/meshes/hand/rest_positions",
        "character_foot": "/meshes/foot/rest_positions",
        "character_hair": "/meshes/hair/rest_positions",
        "axisymmetric_prop": "/meshes/prop/rest_positions",
        "rigid_prop": "/meshes/prop/rest_positions",
    }
    return mapping[category]


def _normalize_region_token(region: str) -> str:
    token = region.strip().lower()
    if "." in token:
        short = token.split(".")[-1]
        if token in REGION_ADJACENCY_GRAPH:
            return token
        if short in REGION_ADJACENCY_GRAPH:
            return short
    return token


def compile_dual_level_freeze(
    text_constraint: TextDeltaConstraint | None,
    *,
    category: AssetCategory,
) -> DualLevelFreezeSpec:
    """Compile TextDeltaConstraint into DualLevelFreezeContract (path locks + vertex mask locks).

    Enforces:
    - ``intent_layer == "pose_expr"`` locks rest-shape geometry (e.g. ``/meshes/head/rest_positions``)
      with ``max_frozen_vertex_disp_mm = 0.0`` (``NEG-124-06``).
    - ``intent_layer == "appearance"`` locks rest geometry and rig pose.
    - Explicit ``frozen_regions`` map to both vertex-mask ``frozen_region_ids`` and region scope paths.
    - Inserts 1-2 ring smooth transition buffer warnings whenever a ``target_region`` touches a
      ``frozen_region`` in :data:`REGION_ADJACENCY_GRAPH`.
    """
    if text_constraint is None:
        return DualLevelFreezeSpec(
            frozen_scope_paths=(),
            frozen_region_ids=(),
            transition_buffer_warnings=(),
            max_frozen_vertex_disp_mm=0.05,
        )

    scope_paths: list[str] = []
    frozen_ids: list[str] = []
    warnings: list[str] = []
    max_disp_mm = 0.05

    rest_path = _default_rest_scope_path(category)
    if text_constraint.intent_layer == "pose_expr":
        scope_paths.append(rest_path)
        if category == "character_fullbody":
            scope_paths.append("/meshes/body/rest_positions")
        max_disp_mm = 0.0
    elif text_constraint.intent_layer == "appearance":
        scope_paths.append(rest_path)
        scope_paths.append("/rig/pose")
        max_disp_mm = 0.0

    for reg in text_constraint.frozen_regions:
        cleaned = reg.strip()
        if not cleaned:
            continue
        if cleaned not in frozen_ids:
            frozen_ids.append(cleaned)
        reg_path = f"/regions/{cleaned.replace('.', '/')}/rest_positions"
        if reg_path not in scope_paths:
            scope_paths.append(reg_path)

    # Check direct collisions and 1-2 ring topological adjacency between target & frozen regions
    frozen_norm_map = {_normalize_region_token(r): r for r in frozen_ids}
    for target in text_constraint.target_regions:
        t_clean = target.strip()
        if not t_clean:
            continue
        t_norm = _normalize_region_token(t_clean)
        if t_norm in frozen_norm_map:
            warnings.append(
                f"direct_freeze_conflict: target_region={t_clean!r} overridden by explicit "
                f"frozen_region={frozen_norm_map[t_norm]!r} (Level 1 freeze wins)."
            )
            continue
        neighbors = REGION_ADJACENCY_GRAPH.get(t_norm, frozenset())
        for f_norm, f_orig in frozen_norm_map.items():
            if f_norm in neighbors or t_norm in REGION_ADJACENCY_GRAPH.get(f_norm, frozenset()):
                warnings.append(
                    f"smooth_transition_buffer(1-2 rings): target_region={t_clean!r} touches "
                    f"frozen_region={f_orig!r}; inserting Laplacian transition buffer."
                )

    return DualLevelFreezeSpec(
        frozen_scope_paths=tuple(scope_paths),
        frozen_region_ids=tuple(frozen_ids),
        transition_buffer_warnings=tuple(warnings),
        max_frozen_vertex_disp_mm=max_disp_mm,
    )


@dataclass(frozen=True)
class ConflictSource:
    """One competing directional/parametric directive participating in conflict arbitration."""

    source_id: str
    tier: ConflictSourceTier
    region_id: str
    directive: str
    confidence: float = 1.0


@dataclass(frozen=True)
class ConflictResolution:
    """Resolved winner and downgraded sources for a conflicted region."""

    region_id: str
    winner: ConflictSource
    overridden: tuple[ConflictSource, ...]
    warning: str


def arbitrate_conflicts(sources: Sequence[ConflictSource]) -> ConflictResolution:
    """Resolve conflicting multimodal directives using the strict RFC 0124 priority ladder.

    Priority:
    1. ``text_explicit_freeze_or_quant``
    2. ``high_trust_3d_or_real_multiview``
    3. ``single_photo_or_high_conf_image``
    4. ``ai_coarse_mesh_or_global_adjective``
    """
    if not sources:
        raise OmniMorphExitError(
            "Cannot arbitrate empty conflict source list.",
            exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
        )
    ranked = sorted(
        sources,
        key=lambda s: (CONFLICT_PRIORITY_RANKS[s.tier], -float(s.confidence), s.source_id),
    )
    winner = ranked[0]
    overridden = tuple(ranked[1:])
    if overridden:
        losers_str = ", ".join(f"{s.source_id}({s.tier})" for s in overridden)
        warning = (
            f"conflict_arbitrated[{winner.region_id}]: winner={winner.source_id}({winner.tier}) "
            f"overrode [{losers_str}]"
        )
    else:
        warning = ""
    return ConflictResolution(
        region_id=winner.region_id,
        winner=winner,
        overridden=overridden,
        warning=warning,
    )


class ReferenceSanitizer:
    """Phase 0 multimodal reference sanitizer, SPDX gate, and AbortConflict evaluator."""

    def __init__(
        self,
        *,
        mean_confidence_abort_threshold: float = MEAN_CONFIDENCE_ABORT_THRESHOLD,
        ba_conflict_threshold_px: float = BA_CONFLICT_THRESHOLD_PX,
        min_dual_wall_mm: float = DEFAULT_MIN_DUAL_WALL_MM,
    ) -> None:
        self.mean_confidence_abort_threshold = float(mean_confidence_abort_threshold)
        self.ba_conflict_threshold_px = float(ba_conflict_threshold_px)
        self.min_dual_wall_mm = float(min_dual_wall_mm)

    def resolve_donor(
        self,
        spec: MorphTargetSpec,
        candidates: Sequence[DonorCandidate],
        *,
        pipeline_model_ids: Sequence[str] = ("wan4_open", "trellis2"),
    ) -> DonorRouteDecision:
        """Delegate base-missing donor retrieval to ``synapse.recon.donor_probe_router``."""
        try:
            return route_donor_initialization(
                candidates,
                pipeline_model_ids=pipeline_model_ids,
                commercial_only=spec.commercial_only,
            )
        except ContractValidationError as exc:
            raise OmniMorphExitError(
                str(exc),
                exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                diagnostics={"task_id": spec.task_id, "commercial_only": spec.commercial_only},
                agent_fix_hint=exc.agent_fix_hint,
            ) from exc

    def sanitize(
        self,
        spec: MorphTargetSpec,
        *,
        requested_models: Sequence[str] = (),
        requested_uv_spaces: Sequence[str] = (),
        donor: DonorAssetMetadata | None = None,
        mesh_signals: Mapping[str, MeshInspectionSignal] | None = None,
        image_signals: Mapping[str, ImageInspectionSignal] | None = None,
        multiview_ba_reproj_px: float | None = None,
        primary_view_uri: str | None = None,
        raise_on_abort: bool = False,
    ) -> NormalizedTargetPack:
        """Sanitize multimodal references and emit :class:`NormalizedTargetPack`.

        Raises:
            OmniMorphExitError(10): Invalid/empty spec or commercial SPDX violation.
            OmniMorphExitError(20): Only if ``raise_on_abort=True`` and ``AbortConflict`` trips.
        """
        if not spec.model_refs and not spec.image_refs and spec.text_constraint is None:
            raise OmniMorphExitError(
                f"MorphTargetSpec {spec.task_id!r} must supply at least one reference "
                "(model_refs, image_refs, or text_constraint).",
                exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                diagnostics={"task_id": spec.task_id},
                agent_fix_hint="Provide at least one ModelReference, ImageReference, or TextDeltaConstraint.",
            )

        # 1. Commercial / Research Dual-Track SPDX Gate (ExitCode 10 on violation)
        effective_models = (
            tuple(requested_models) if requested_models else self._default_models_for_spec(spec)
        )
        license_lane = check_morph_license_compliance(
            effective_models,
            commercial_only=spec.commercial_only,
            requested_uv_spaces=requested_uv_spaces,
            donor=donor,
        )

        # 2. Resolve base asset URI
        if spec.base_asset_uri is not None:
            resolved_base_uri = spec.base_asset_uri
        elif donor is not None:
            resolved_base_uri = donor.uri
        else:
            resolved_base_uri = f"donor-pool://unresolved/{spec.category}"

        # 3. Text-to-DualLevelFreeze compilation
        freeze_spec = compile_dual_level_freeze(spec.text_constraint, category=spec.category)
        warnings: list[str] = list(freeze_spec.transition_buffer_warnings)

        # 4. Disinfect 3D model references & 2D image references -> ConfidenceMap
        region_confidences: list[RegionConfidence] = []
        camera_poses: list[dict[str, object]] = []
        sanitized_masks: list[str] = []
        extracted_envelope_uri: str | None = None

        m_sigs = mesh_signals or {}
        i_sigs = image_signals or {}

        for mref in spec.model_refs:
            sig = m_sigs.get(mref.mesh_uri)
            rc, env_uri, m_warns = self._sanitize_model_ref(spec.category, mref, sig)
            region_confidences.append(rc)
            warnings.extend(m_warns)
            if env_uri is not None and extracted_envelope_uri is None:
                extracted_envelope_uri = env_uri

        # Determine multi-view BA residual & primary-view override status
        effective_ba_px = multiview_ba_reproj_px
        has_primary_override = primary_view_uri is not None
        for iref in spec.image_refs:
            isig = i_sigs.get(iref.image_uri)
            if isig is not None:
                if isig.is_primary_view:
                    has_primary_override = True
                    if primary_view_uri is None:
                        primary_view_uri = iref.image_uri
                if effective_ba_px is None and isig.multiview_ba_reproj_px is not None:
                    effective_ba_px = float(isig.multiview_ba_reproj_px)

        ba_conflict = (
            effective_ba_px is not None and effective_ba_px > self.ba_conflict_threshold_px
        )
        if ba_conflict:
            warnings.append(
                f"multiview_ba_conflict: visible_ba_reproj_px={effective_ba_px:.2f} > "
                f"{self.ba_conflict_threshold_px:.1f} px (primary_override={has_primary_override})"
            )

        for iref in spec.image_refs:
            isig = i_sigs.get(iref.image_uri)
            is_primary = (primary_view_uri == iref.image_uri) or (
                isig is not None and isig.is_primary_view
            )
            rc, pose_dict, mask_uri, i_warns = self._sanitize_image_ref(
                iref,
                isig,
                ba_conflict=ba_conflict,
                is_primary_view=is_primary,
                has_primary_override=has_primary_override,
            )
            region_confidences.append(rc)
            warnings.extend(i_warns)
            camera_poses.append(pose_dict)
            if mask_uri is not None:
                sanitized_masks.append(mask_uri)

        # If text-only spec, populate nominal region confidence for requested target regions
        if not region_confidences and spec.text_constraint is not None:
            targets = spec.text_constraint.target_regions or ("global",)
            for tgt in targets:
                region_confidences.append(
                    RegionConfidence(
                        region_id=tgt,
                        confidence=0.80,
                        defect_flags=(),
                        usable_signal="full_surface",
                    )
                )

        # 5. Machine-decidable AbortConflict evaluation (R124-12 / ExitCode 20)
        abort_recommended, abort_reason = self._evaluate_abort_conflict(
            spec=spec,
            region_confidences=region_confidences,
            effective_ba_px=effective_ba_px,
            has_primary_override=has_primary_override,
        )

        pack = NormalizedTargetPack(
            task_id=spec.task_id,
            category=spec.category,
            license_lane=license_lane,
            resolved_base_uri=resolved_base_uri,
            canonical_camera_poses=tuple(camera_poses),
            sanitized_masks_uri=tuple(sanitized_masks),
            extracted_3d_envelope_uri=extracted_envelope_uri,
            region_confidences=tuple(region_confidences),
            frozen_scope_paths=freeze_spec.frozen_scope_paths,
            frozen_region_ids=freeze_spec.frozen_region_ids,
            conflict_warnings=tuple(warnings),
            abort_recommended=abort_recommended,
            abort_reason=abort_reason,
        )

        if abort_recommended and raise_on_abort:
            raise OmniMorphExitError(
                f"AbortConflict triggered for task {spec.task_id!r}: {abort_reason}",
                exit_code=EXIT_CONFLICT_OR_GATE_ABORT,
                diagnostics={
                    "task_id": spec.task_id,
                    "abort_reason": abort_reason,
                    "effective_ba_px": effective_ba_px,
                    "conflict_warnings": list(warnings),
                    "region_confidences": [
                        {
                            "region_id": r.region_id,
                            "confidence": r.confidence,
                            "defect_flags": list(r.defect_flags),
                            "usable_signal": r.usable_signal,
                        }
                        for r in region_confidences
                    ],
                },
                agent_fix_hint=(
                    "Provide consistent multi-view references, designate a primary_view_uri, "
                    "or replace corrupted AI-generated reference views before retrying."
                ),
            )

        return pack

    @staticmethod
    def _default_models_for_spec(spec: MorphTargetSpec) -> tuple[str, ...]:
        if spec.category == "character_face":
            return (
                "sam2",
                "segformer_face_parsing",
                "mediapipe_face_landmarker",
                "face_landmark_ba",
                "dinov2_embed",
                "dervgen_head_v1",
            )
        if spec.category in ("character_hand", "character_foot", "character_fullbody"):
            return ("sam2", "human_parsing", "dinov2_embed")
        if spec.category == "character_hair":
            return ("sam2", "human_parsing", "dinov2_embed")
        return ("sam2", "dinov2_embed")

    def _sanitize_model_ref(
        self,
        category: AssetCategory,
        mref: Any,
        sig: MeshInspectionSignal | None,
    ) -> tuple[RegionConfidence, str | None, list[str]]:
        base_conf = (
            min(float(mref.trust_prior), 0.45)
            if mref.provenance == "ai_generated"
            else float(mref.trust_prior)
        )
        base_conf = max(0.0, min(1.0, base_conf))
        flags: list[str] = []
        warns: list[str] = []
        usable: UsableSignal = "full_surface"
        region_id = sig.region_id if sig is not None else "global"
        envelope_uri: str | None = mref.mesh_uri

        if sig is not None:
            if sig.has_floating_components or sig.connected_component_count > 1:
                flags.append("floating_components_detected")
                base_conf *= 0.85
                warns.append(
                    f"model_ref={mref.mesh_uri}: ignored {max(1, sig.connected_component_count - 1)} "
                    "floating component(s) outside main connected body."
                )

            if not sig.is_manifold:
                flags.append("non_manifold_mesh")
                usable = "coarse_envelope_only"
                base_conf = min(base_conf, 0.40)

            if category == "axisymmetric_prop" and (
                not sig.has_inner_wall or sig.min_dual_wall_clearance_mm < self.min_dual_wall_mm
            ):
                flags.append("solidified_no_inner_wall")
                usable = "coarse_envelope_only"
                base_conf = min(base_conf, 0.45)
                warns.append(
                    f"model_ref={mref.mesh_uri}: glassware lacks valid inner wall "
                    f"(clearance={sig.min_dual_wall_clearance_mm:.2f} mm); downgraded to coarse_envelope_only."
                )

            if sig.fused_digits_detected:
                flags.append("fused_hands_detected")
                usable = "coarse_envelope_only"
                base_conf = min(base_conf, 0.35)
                warns.append(
                    f"model_ref={mref.mesh_uri}: fused digits detected; downgraded to coarse_envelope_only."
                )

            if sig.digit_count is not None and sig.digit_count != 5:
                flag = "extra_finger_detected" if sig.digit_count > 5 else "missing_finger_detected"
                flags.append(flag)
                base_conf = 0.0
                usable = "ignore"
                envelope_uri = None
                warns.append(
                    f"model_ref={mref.mesh_uri}: invalid digit_count={sig.digit_count} ({flag}); "
                    "forced confidence=0.0, usable_signal='ignore'."
                )

        if mref.provenance == "ai_generated" and usable == "full_surface":
            # AI coarse meshes default to coarse envelope unless explicitly verified studio scan
            usable = "coarse_envelope_only"

        rc = RegionConfidence(
            region_id=region_id,
            confidence=round(base_conf, 4),
            defect_flags=tuple(flags),
            usable_signal=usable,
        )
        return rc, envelope_uri, warns

    def _sanitize_image_ref(
        self,
        iref: Any,
        sig: ImageInspectionSignal | None,
        *,
        ba_conflict: bool,
        is_primary_view: bool,
        has_primary_override: bool,
    ) -> tuple[RegionConfidence, dict[str, object], str | None, list[str]]:
        base_conf = (
            min(float(iref.trust_prior), 0.50)
            if iref.provenance == "ai_generated"
            else float(iref.trust_prior)
        )
        base_conf = max(0.0, min(1.0, base_conf))
        flags: list[str] = []
        warns: list[str] = []
        usable: UsableSignal = "full_surface"
        region_id = sig.region_id if sig is not None else f"view.{iref.view_hint}"

        if sig is not None:
            # NEG-124-07: AI 6-finger / missing finger / flipped chirality disinfection
            if sig.detected_finger_count is not None and sig.detected_finger_count != 5:
                flag = (
                    "extra_finger_detected"
                    if sig.detected_finger_count > 5
                    else "missing_finger_detected"
                )
                flags.append(flag)
                base_conf = 0.0
                usable = "ignore"
                warns.append(
                    f"image_ref={iref.image_uri}: {flag} (count={sig.detected_finger_count}); "
                    "zero geometric gradient enforced."
                )

            if (
                sig.palm_chirality_sign is not None
                and sig.expected_chirality_sign is not None
                and (sig.palm_chirality_sign * sig.expected_chirality_sign) < 0.0
            ):
                flags.append("invalid_hand_chirality")
                base_conf = 0.0
                usable = "ignore"
                warns.append(
                    f"image_ref={iref.image_uri}: invalid_hand_chirality; "
                    "zero geometric gradient enforced."
                )

        if ba_conflict and usable != "ignore":
            flags.append("multiview_ba_conflict")
            if has_primary_override and not is_primary_view:
                base_conf = min(base_conf * 0.25, 0.30)
                usable = "contour_only"
            elif not has_primary_override:
                base_conf = min(base_conf * 0.40, 0.45)

        pose_dict: dict[str, object] = {
            "image_uri": iref.image_uri,
            "view_hint": iref.view_hint,
            "is_primary_view": is_primary_view,
        }
        if sig is not None and sig.camera_pose:
            pose_dict.update(sig.camera_pose)

        rc = RegionConfidence(
            region_id=region_id,
            confidence=round(base_conf, 4),
            defect_flags=tuple(flags),
            usable_signal=usable,
        )
        return rc, pose_dict, iref.foreground_mask_uri, warns

    def _evaluate_abort_conflict(
        self,
        *,
        spec: MorphTargetSpec,
        region_confidences: Sequence[RegionConfidence],
        effective_ba_px: float | None,
        has_primary_override: bool,
    ) -> tuple[bool, str]:
        reasons: list[str] = []

        # Criterion (c): Multi-view visibility-weighted BA residual > 8.0 px without primary override
        if (
            effective_ba_px is not None
            and effective_ba_px > self.ba_conflict_threshold_px
            and not has_primary_override
        ):
            reasons.append(
                f"multiview_ba_reproj_px={effective_ba_px:.2f} > {self.ba_conflict_threshold_px:.1f} px "
                "without primary view override"
            )

        # Criterion (a): Explicitly requested target_region has confidence == 0.0 with no fallback
        if spec.text_constraint is not None and spec.text_constraint.target_regions:
            by_region: dict[str, list[RegionConfidence]] = {}
            for rc in region_confidences:
                by_region.setdefault(rc.region_id, []).append(rc)
                by_region.setdefault(_normalize_region_token(rc.region_id), []).append(rc)

            global_fallbacks = [
                rc.confidence
                for rc in region_confidences
                if rc.region_id == "global"
                and rc.usable_signal != "ignore"
                and rc.confidence >= FALLBACK_CONFIDENCE_FLOOR
            ]

            for tgt in spec.text_constraint.target_regions:
                matches = by_region.get(tgt) or by_region.get(_normalize_region_token(tgt)) or []
                if matches:
                    max_conf = max(m.confidence for m in matches)
                    if max_conf <= 0.0 and not global_fallbacks:
                        reasons.append(
                            f"target_region={tgt!r} sanitized to confidence=0.0 with no high-confidence fallback"
                        )

        # Criterion (b): Mean effective confidence < 0.35
        if region_confidences:
            mean_conf = sum(rc.confidence for rc in region_confidences) / len(region_confidences)
            if mean_conf < self.mean_confidence_abort_threshold:
                reasons.append(
                    f"mean_effective_confidence={mean_conf:.3f} < {self.mean_confidence_abort_threshold:.2f}"
                )

        if reasons:
            return True, "; ".join(reasons)
        return False, ""
