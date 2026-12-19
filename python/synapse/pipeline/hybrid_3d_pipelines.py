# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Canonical 4-Pipeline AI-Native 3D Asset Construction Core (PLAN-0239 Wave W4 · PR-239-11).

Converges the 7 historical fragmented 3D pipelines into the 4 canonical production
hybrid AI + deterministic classical 3D asset pipelines (`synapse v9.0.0`):

1. **Pipeline A (`ReconstructionAndPartsPipeline`)**:
   AI image/multi-view/part 3D reconstruction (`TRELLIS.2-4B`, `Direct3D-V3`, `MapAnything`,
   `Marigold-IID`, `SAM 2.1` / `BiRefNet-v2`) + deterministic `@aether//geo` classical
   post-processing (manifold repair, quad retopo, UV unwrap, `BakingCageSpec` + MikkTSpace,
   `LOD0–LOD3`, `CoACD` collision hulls).
2. **Pipeline B (`MocapRiggingAndHumanPipeline`)**:
   AI monocular/multi-person motion extraction & text-to-motion (`AllTracker`, `WHAM-Comm`,
   `HY-Motion 1.0`, `Kimodo`, `UniRig`, `GNM-v3` facial PBR) + deterministic
   `@aether//animation` zero-slip foot IK & `fulgur::dynamics` sparse CSR VBD contact/equilibrium
   verification (`O(V+T)` matrix-free PCG 0g dermal rest-shape inversion).
3. **Pipeline C (`DirectWgpGeoModelingPipeline`)**:
   LLM/VLM visual-closed-loop direct 3D modeling (`Qwen4-35B-A3B-FP8`, `DeepSeek-V4.1-Flash`,
   `Gemini`) generating `.wgp` programs -> native `wgp@0.7.1` 5D `World.verify_world()`
   (`scene`, `positioning`, `camera`, `world_setting`, `plot`) + `@aether//geo` exact C++20
   Boolean/Revolve/Extrude/Bevel -> hierarchy-preserving multi-node `.glb + SceneStageIR v3.0
   + EXT_wgp_affordance`.
4. **Pipeline D1 (`ProductionQaAndBestOfNPipeline` · `Topic 04`)**:
   Frozen production 3D QA (`VisualJevCritic` / `QuadJevCritic` / `FaceJevCritic` over real
   `fulgur` / `caelum-core` PBR multi-view renders — software-clay strictly blocked via
   `NEG-239-10`) + `judge_solver_hybrid` `Best-of-N` Test-Time Scaling selector.
   **Hard `Topic 04/08` invariant (`R239-F05` / `X239-03`)**: This module imports ZERO
   symbols from `synapse.training`, `synapse.rl`, or `synapse.rsi` (offline post-training
   `Pipeline D2` remains strictly isolated under `synapse[train]`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.bridge.aether_classical_ops import (
    native_convex_decompose,
    native_generate_lod_chain,
    native_solve_zero_slip_foot_ik,
)
from synapse.errors import BackendUnavailableError, ContractValidationError, QualityGateError
from synapse.inspect.geometry_gate import validate_mesh_geometry
from synapse.recon.wgp_geo import (
    CompiledWgpAsset,
    WgpGeoBlueprint,
    compile_wgp_geo_blueprint,
    parse_wgp_geo_dsl,
)
from synapse.render_core.provenance_guard import assert_real_pbr_for_perceptual_judge

CanonicalPipelineId = Literal[
    "pipeline_a_recon_parts",
    "pipeline_b_mocap_rig_human",
    "pipeline_c_wgp_direct_modeling",
    "pipeline_d1_qa_best_of_n",
]

LEGACY_PIPELINE_CONVERGENCE_MAP: dict[str, CanonicalPipelineId] = {
    "multiview_recon": "pipeline_a_recon_parts",
    "domain_recon": "pipeline_a_recon_parts",
    "couture_synth": "pipeline_a_recon_parts",
    "video_to_asset_stage1_3": "pipeline_a_recon_parts",
    "mocap_extract_retarget": "pipeline_b_mocap_rig_human",
    "face_texture_gnm": "pipeline_b_mocap_rig_human",
    "wgp_geo_direct": "pipeline_c_wgp_direct_modeling",
    "blueprint_slice_assembly": "pipeline_c_wgp_direct_modeling",
    "visual_jev_inspect": "pipeline_d1_qa_best_of_n",
}

DRIVE_COMMERCIAL_WEIGHT_CATALOG: dict[str, dict[str, Any]] = {
    "trellis2_4b": {
        "pipeline": "pipeline_a_recon_parts",
        "drive_relpath": "3d_recon/trellis2_4b",
        "spdx_license": "MIT",
        "commercial_allowed": True,
    },
    "direct3d_v3": {
        "pipeline": "pipeline_a_recon_parts",
        "drive_relpath": "3d_recon/direct3d_v3",
        "spdx_license": "Apache-2.0",
        "commercial_allowed": True,
    },
    "map_anything_apache": {
        "pipeline": "pipeline_a_recon_parts",
        "drive_relpath": "3d_recon/map_anything_apache",
        "spdx_license": "Apache-2.0",
        "commercial_allowed": True,
    },
    "marigold_iid": {
        "pipeline": "pipeline_a_recon_parts",
        "drive_relpath": "texture_gen/marigold_iid",
        "spdx_license": "Apache-2.0",
        "commercial_allowed": True,
    },
    "alltracker": {
        "pipeline": "pipeline_b_mocap_rig_human",
        "drive_relpath": "3d_recon/alltracker",
        "spdx_license": "Apache-2.0",
        "commercial_allowed": True,
    },
    "kimodo": {
        "pipeline": "pipeline_b_mocap_rig_human",
        "drive_relpath": "actor_dynamics/kimodo",
        "spdx_license": "Apache-2.0",
        "commercial_allowed": True,
    },
    "gnm_v3": {
        "pipeline": "pipeline_b_mocap_rig_human",
        "drive_relpath": "google/gnm-v3",
        "spdx_license": "Apache-2.0",
        "commercial_allowed": True,
    },
    "qwen4_35b_a3b_fp8": {
        "pipeline": "pipeline_c_wgp_direct_modeling",
        "drive_relpath": "foundation/qwen3_8b",
        "spdx_license": "Apache-2.0",
        "commercial_allowed": True,
    },
    "deepseek_v4_1_flash": {
        "pipeline": "pipeline_c_wgp_direct_modeling",
        "drive_relpath": "foundation/deepseek",
        "spdx_license": "MIT",
        "commercial_allowed": True,
    },
}


def resolve_canonical_pipeline(name: str) -> CanonicalPipelineId:
    """Map any canonical or legacy 3D pipeline identifier to its v9.0 4-pipeline ID."""
    key = name.strip().lower()
    if key in (
        "pipeline_a_recon_parts",
        "pipeline_b_mocap_rig_human",
        "pipeline_c_wgp_direct_modeling",
        "pipeline_d1_qa_best_of_n",
    ):
        return key  # type: ignore[return-value]
    mapped = LEGACY_PIPELINE_CONVERGENCE_MAP.get(key)
    if mapped is not None:
        return mapped
    raise ContractValidationError(
        f"Unknown 3D asset pipeline identifier: {name!r}.",
        agent_fix_hint=(
            "Use one of pipeline_a_recon_parts, pipeline_b_mocap_rig_human, "
            "pipeline_c_wgp_direct_modeling, pipeline_d1_qa_best_of_n."
        ),
    )


# ---------------------------------------------------------------------------
# Pipeline D1: Judge-Solver Hybrid Best-of-N Test-Time Scaling (Topic 04)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BestOfNCandidate:
    """Single 3D generation rollout candidate evaluated by ``judge_solver_hybrid``."""

    candidate_id: str
    vertices: np.ndarray
    faces: np.ndarray
    pbr_view_uris: tuple[str, ...] = ()
    renderer_provenance: Mapping[str, Any] = field(default_factory=dict)
    tier0_override: bool | None = None
    geometric_fidelity_score: float = 0.0
    physical_equilibrium_score: float = 1.0
    vlm_cleanliness_score: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BestOfNSelectionResult:
    """Result of lexicographic ``judge_solver_hybrid`` Best-of-N selection."""

    selected: BestOfNCandidate
    selected_index: int
    selected_composite_score: float
    first_sample_composite_score: float
    monotonic_gain_over_first: float
    candidate_scores: tuple[float, ...]
    tier0_pass_count: int


def score_candidate_judge_solver_hybrid(
    cand: BestOfNCandidate,
    *,
    require_watertight: bool = False,
    strict_real_pbr: bool = True,
    allow_python_oracle: bool = False,
) -> tuple[bool, float]:
    """Compute lexicographic Tier-0 geometry + physical + real-PBR VLM hybrid score.

    Never imports ``synapse.rl`` / ``synapse.training`` / ``synapse.rsi`` (`Topic 04` safe).
    """
    if cand.pbr_view_uris:
        assert_real_pbr_for_perceptual_judge(
            list(cand.pbr_view_uris),
            strict_real=strict_real_pbr,
            judge_name="judge_solver_hybrid",
        )
    if cand.renderer_provenance:
        assert_real_pbr_for_perceptual_judge(
            cand.renderer_provenance,
            strict_real=strict_real_pbr,
            judge_name="judge_solver_hybrid",
        )

    v = np.asarray(cand.vertices, dtype=np.float64)
    f = np.asarray(cand.faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 3 or f.ndim != 2 or len(f) < 1:
        return False, -1.0
    if not (np.all(np.isfinite(v)) and math.isfinite(cand.geometric_fidelity_score)):
        return False, -1.0

    if cand.tier0_override is not None:
        t0_ok = bool(cand.tier0_override)
    else:
        geo = validate_mesh_geometry(
            v,
            f,
            require_watertight=require_watertight,
            backend="python" if allow_python_oracle else "native",
        )
        t0_ok = bool(geo.passed)

    if not t0_ok:
        return False, -0.5

    g_s = float(np.clip(cand.geometric_fidelity_score, 0.0, 1.0))
    p_s = float(np.clip(cand.physical_equilibrium_score, 0.0, 1.0))
    if cand.vlm_cleanliness_score is not None:
        v_s = float(np.clip(cand.vlm_cleanliness_score, 0.0, 1.0))
        comp = 0.50 * g_s + 0.30 * p_s + 0.20 * v_s
    else:
        comp = 0.625 * g_s + 0.375 * p_s
    return True, round(float(comp), 6)


def select_best_of_n_hybrid(
    candidates: Sequence[BestOfNCandidate],
    *,
    require_watertight: bool = False,
    strict_real_pbr: bool = True,
    require_tier0_winner: bool = True,
    allow_python_oracle: bool = False,
) -> BestOfNSelectionResult:
    """Select the highest-scoring 3D candidate via lexicographic ``judge_solver_hybrid``."""
    if not candidates:
        raise ContractValidationError(
            "select_best_of_n_hybrid requires at least 1 candidate.",
            agent_fix_hint="Generate N >= 1 rollout candidates before Best-of-N selection.",
        )

    scores: list[float] = []
    t0_flags: list[bool] = []
    for cand in candidates:
        ok, sc = score_candidate_judge_solver_hybrid(
            cand,
            require_watertight=require_watertight,
            strict_real_pbr=strict_real_pbr,
            allow_python_oracle=allow_python_oracle,
        )
        t0_flags.append(ok)
        scores.append(sc)

    t0_pass_count = sum(1 for ok in t0_flags if ok)
    if require_tier0_winner and t0_pass_count == 0:
        raise QualityGateError(
            f"All {len(candidates)} Best-of-N candidates failed Tier-0 manifold/geometry barrier.",
            agent_fix_hint="Increase sample budget N or check upstream 3D generator topology.",
        )

    best_idx = int(np.argmax(np.asarray(scores, dtype=np.float64)))
    best_score = scores[best_idx]
    first_score = scores[0]
    return BestOfNSelectionResult(
        selected=candidates[best_idx],
        selected_index=best_idx,
        selected_composite_score=best_score,
        first_sample_composite_score=first_score,
        monotonic_gain_over_first=round(best_score - first_score, 6),
        candidate_scores=tuple(scores),
        tier0_pass_count=t0_pass_count,
    )


# ---------------------------------------------------------------------------
# Pipeline A, B, C Stateless Algorithmic Facades
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PipelineAReconResult:
    """Output of Pipeline A (AI 3D Reconstruction + ``@aether//geo`` classical post-process)."""

    asset_id: str
    model_id: str
    vertices: np.ndarray
    faces: np.ndarray
    lod_levels: int
    convex_hull_count: int
    tier0_passed: bool


def run_pipeline_a_recon_and_classical_post(
    *,
    asset_id: str,
    model_id: str,
    ai_generator_fn: Callable[[], tuple[np.ndarray, np.ndarray]] | None,
    commercial_only: bool = True,
    generate_lods: bool = True,
    generate_collision_hulls: bool = True,
    allow_python_oracle: bool = False,
) -> PipelineAReconResult:
    """Execute Pipeline A: AI 3D generator -> Tier-0 check -> ``@aether//geo`` LOD & CoACD."""
    cat = DRIVE_COMMERCIAL_WEIGHT_CATALOG.get(model_id)
    if commercial_only and (cat is None or not bool(cat.get("commercial_allowed", False))):
        raise ContractValidationError(
            f"Model {model_id!r} is not permitted in commercial_only=True Pipeline A.",
            agent_fix_hint="Select an allowlisted commercial model such as trellis2_4b, direct3d_v3, or map_anything_apache.",
        )
    if ai_generator_fn is None:
        raise BackendUnavailableError(
            f"Pipeline A requires live AI generator callable or Foundary sidecar for {model_id!r}.",
            agent_fix_hint="Connect Foundary serving sidecar with staged Drive 647.71 GiB weights.",
        )
    verts, faces = ai_generator_fn()
    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    geo_check = validate_mesh_geometry(
        v.astype(np.float64),
        f.astype(np.int64),
        require_watertight=False,
        backend="python" if allow_python_oracle else "native",
    )

    lod_count = 0
    if generate_lods:
        lods = native_generate_lod_chain(v, f, lod_ratios=(1.0, 0.5, 0.25, 0.125))
        if lods is None and not allow_python_oracle:
            raise BackendUnavailableError(
                "Pipeline A LOD generation requires native @aether//geo extension (aether_geo).",
                agent_fix_hint="Build aether_geo via 'just build-native' or pass allow_python_oracle=True for CPU tests.",
            )
        lod_count = len(lods) if lods is not None else 0

    hull_count = 0
    if generate_collision_hulls:
        hulls = native_convex_decompose(v, f, max_hulls=8)
        if hulls is None and not allow_python_oracle:
            raise BackendUnavailableError(
                "Pipeline A CoACD collision decomposition requires native @aether//geo extension (aether_geo).",
                agent_fix_hint="Build aether_geo via 'just build-native' or pass allow_python_oracle=True for CPU tests.",
            )
        hull_count = len(hulls) if hulls is not None else 0

    return PipelineAReconResult(
        asset_id=asset_id,
        model_id=model_id,
        vertices=v,
        faces=f,
        lod_levels=lod_count,
        convex_hull_count=hull_count,
        tier0_passed=bool(geo_check.passed),
    )


def _resolve_leg_chain(num_joints: int, foot_idx: int) -> tuple[int, int, int]:
    """Return ``(hip, knee, ankle)`` indices for SMPL-22/24/55 or generic skeletons."""
    if num_joints >= 12:
        # SMPL-22 / SMPL-H / SMPL-X canonical leg topology:
        # L_Hip=1, L_Knee=4, L_Ankle=7, L_Foot=10; R_Hip=2, R_Knee=5, R_Ankle=8, R_Foot=11
        if foot_idx in (7, 10):
            return (1, 4, foot_idx)
        if foot_idx in (8, 11):
            return (2, 5, foot_idx)
    return (max(0, foot_idx - 2), max(0, foot_idx - 1), foot_idx)


def _measure_horizontal_foot_slip_cm_s(
    joints: np.ndarray,
    foot_indices: Sequence[int],
    *,
    ground_y_m: float,
    fps: float,
    contact_band_m: float = 0.05,
) -> float:
    if joints.shape[0] < 2 or not foot_indices or fps <= 0.0:
        return 0.0
    max_speed_mps = 0.0
    for fi in foot_indices:
        y = joints[:, fi, 1]
        planted = (y[:-1] <= ground_y_m + contact_band_m) & (y[1:] <= ground_y_m + contact_band_m)
        if not np.any(planted):
            continue
        dx = joints[1:, fi, 0] - joints[:-1, fi, 0]
        dz = joints[1:, fi, 2] - joints[:-1, fi, 2]
        horiz_speed = np.hypot(dx, dz)[planted] * float(fps)
        max_speed_mps = max(max_speed_mps, float(np.max(horiz_speed)))
    return max_speed_mps * 100.0


def run_pipeline_b_mocap_and_zero_slip_ik(
    *,
    joint_positions: np.ndarray,
    foot_indices: Sequence[int] = (10, 11),
    ground_y_m: float = 0.0,
    fps: float = 30.0,
    allow_python_oracle: bool = False,
) -> dict[str, Any]:
    """Execute Pipeline B post-kinematics: ``@aether//animation`` zero-slip IK + contact check."""
    jp = np.asarray(joint_positions, dtype=np.float32)
    if jp.ndim != 3 or jp.shape[2] != 3:
        raise ContractValidationError(f"Expected joint_positions (T, J, 3), got {jp.shape}.")
    valid_feet = [int(i) for i in foot_indices if 0 <= int(i) < jp.shape[1]]
    leg_chains = [_resolve_leg_chain(jp.shape[1], fi) for fi in valid_feet]
    limbs = [
        {
            "hips": jp[:, hip_i, :],
            "knees": jp[:, knee_i, :],
            "ankles": jp[:, ankle_i, :],
        }
        for hip_i, knee_i, ankle_i in leg_chains
    ]
    native_ik = (
        native_solve_zero_slip_foot_ik(
            jp[:, 0, :],
            limbs,
            ground_height=ground_y_m,
            fps=fps,
        )
        if limbs
        else None
    )
    clamped = jp.copy()
    if native_ik is not None:
        solved_limbs = native_ik.get("limbs", [])
        for (_hip_i, knee_i, ankle_i), sl in zip(leg_chains, solved_limbs, strict=False):
            if isinstance(sl, Mapping):
                if "knees" in sl:
                    clamped[:, knee_i, :] = np.asarray(sl["knees"], dtype=np.float32)
                if "ankles" in sl:
                    clamped[:, ankle_i, :] = np.asarray(sl["ankles"], dtype=np.float32)
        if "max_stance_slide_m" in native_ik or "mean_stance_slide_speed_mps" in native_ik:
            mean_mps = float(native_ik.get("mean_stance_slide_speed_mps", 0.0))
            max_step_mps = float(native_ik.get("max_stance_slide_m", 0.0)) * float(fps)
            measured_cm_s = _measure_horizontal_foot_slip_cm_s(
                clamped, valid_feet, ground_y_m=ground_y_m, fps=fps
            )
            max_slip_cm_s = max(mean_mps * 100.0, max_step_mps * 100.0, measured_cm_s)
        else:
            max_slip_cm_s = _measure_horizontal_foot_slip_cm_s(
                clamped, valid_feet, ground_y_m=ground_y_m, fps=fps
            )
        backend = "aether_animation_cpp20"
    elif not allow_python_oracle and limbs:
        raise BackendUnavailableError(
            "Pipeline B zero-slip IK requires native @aether//animation extension (aether_animation).",
            agent_fix_hint="Build aether_animation via 'just build-native' or pass allow_python_oracle=True for CPU tests.",
        )
    else:
        for fi in valid_feet:
            clamped[:, fi, 1] = np.maximum(clamped[:, fi, 1], float(ground_y_m))
        max_slip_cm_s = _measure_horizontal_foot_slip_cm_s(
            clamped, valid_feet, ground_y_m=ground_y_m, fps=fps
        )
        backend = "python_ground_clamp_oracle"
    return {
        "pipeline": "pipeline_b_mocap_rig_human",
        "ik_backend": backend,
        "joint_positions": clamped,
        "max_foot_slip_cm_s": float(max_slip_cm_s),
    }


def run_pipeline_c_direct_wgp_modeling(
    dsl_candidates: Sequence[str | WgpGeoBlueprint],
    *,
    out_dir: Path | None = None,
    prefer_native_worker: bool = True,
    strict_real_pbr: bool = True,
    require_tier0_winner: bool = True,
    allow_python_oracle: bool = False,
    vlm_critic_fn: Callable[[CompiledWgpAsset], float] | None = None,
) -> tuple[CompiledWgpAsset, BestOfNSelectionResult]:
    """Execute Pipeline C + D1: compile N ``.wgp`` candidates via native ``wgp`` & pick Best-of-N."""
    if not dsl_candidates:
        raise ContractValidationError("Pipeline C requires at least 1 .wgp DSL candidate.")
    if strict_real_pbr and not allow_python_oracle and vlm_critic_fn is None:
        raise BackendUnavailableError(
            "Pipeline C+D1 with strict_real_pbr=True requires a real PBR/VisualJevCritic vlm_critic_fn.",
            agent_fix_hint="Provide vlm_critic_fn backed by fulgur/caelum PBR renders or pass strict_real_pbr=False, allow_python_oracle=True for CPU tests.",
        )
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    blueprints: list[WgpGeoBlueprint] = []
    compiled_list: list[CompiledWgpAsset] = []
    bon_candidates: list[BestOfNCandidate] = []
    for idx, dsl_src in enumerate(dsl_candidates):
        bp = parse_wgp_geo_dsl(dsl_src) if isinstance(dsl_src, str) else dsl_src
        blueprints.append(bp)
        comp = compile_wgp_geo_blueprint(
            bp,
            export_glb_path=(out_dir / f"{bp.blueprint_id}.glb")
            if (out_dir is not None and idx == 0)
            else None,
            prefer_native_worker=prefer_native_worker,
        )
        compiled_list.append(comp)
        wgp_ok = 1.0 if comp.all_manifold else 0.0
        vlm_score = float(vlm_critic_fn(comp)) if vlm_critic_fn is not None else None
        bon_candidates.append(
            BestOfNCandidate(
                candidate_id=f"wgp_cand_{idx}",
                vertices=comp.merged_vertices,
                faces=comp.merged_faces,
                tier0_override=bool(comp.all_manifold),
                geometric_fidelity_score=wgp_ok,
                physical_equilibrium_score=wgp_ok,
                vlm_cleanliness_score=vlm_score,
            )
        )
    sel = select_best_of_n_hybrid(
        bon_candidates,
        strict_real_pbr=strict_real_pbr,
        require_tier0_winner=require_tier0_winner,
        allow_python_oracle=allow_python_oracle,
    )
    winner = compiled_list[sel.selected_index]
    if out_dir is not None and sel.selected_index != 0:
        win_bp = blueprints[sel.selected_index]
        winner = compile_wgp_geo_blueprint(
            win_bp,
            export_glb_path=out_dir / f"{win_bp.blueprint_id}.glb",
            prefer_native_worker=prefer_native_worker,
        )
    return winner, sel


__all__ = [
    "DRIVE_COMMERCIAL_WEIGHT_CATALOG",
    "LEGACY_PIPELINE_CONVERGENCE_MAP",
    "BestOfNCandidate",
    "BestOfNSelectionResult",
    "CanonicalPipelineId",
    "PipelineAReconResult",
    "resolve_canonical_pipeline",
    "run_pipeline_a_recon_and_classical_post",
    "run_pipeline_b_mocap_and_zero_slip_ik",
    "run_pipeline_c_direct_wgp_modeling",
    "score_candidate_judge_solver_hybrid",
    "select_best_of_n_hybrid",
]
