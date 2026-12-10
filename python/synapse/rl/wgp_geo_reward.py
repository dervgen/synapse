# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Commercial-Clean WGP-Geo Physical-Reward GRPO Flywheel & Monotonic Promotion Bridge.

Implements ``SYN-RFC-0078 PR-WG10`` (Tier 3 ``synapse.rl``, zero ``synapse.bench`` imports):
  - Hard-enforces commercial-only SPDX & anti-distillation firewall (``NEG-BP03`` / ``NEG-EV03``
    / ``NEG-HM01``) via ``synapse.models.spdx.assert_commercial_training_license`` before any
    parametric variation enters RL training.
  - Generates deterministic parametric ``WgpGeoBlueprint`` variations and exact orthographic
    visual targets for GRPO rollouts.
  - Computes zero-VLM-bias physical rewards (compile validity, manifoldness, 3D voxel IoU,
    surface ``F1@2mm``, multi-view ortho IoU, and structural part-graph F1) and bridges directly
    into ``synapse.rsi.promotion_gate.evaluate_monotonic_promotion``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError
from synapse.metrics.blueprint_fidelity import rasterize_mesh_ortho_mask
from synapse.metrics.roundtrip import sample_mesh_surface
from synapse.models.spdx import assert_commercial_training_license
from synapse.recon.blueprint._connectors import AssembledPartMesh
from synapse.recon.wgp_geo import (
    WgpGeoBlueprint,
    compile_wgp_geo_blueprint,
    verify_wgp_geo_blueprint,
)
from synapse.rl.schemas import RLRolloutSample
from synapse.rsi.promotion_gate import (
    BenchReport,
    BenchScenarioScore,
    PromotionResult,
    evaluate_monotonic_promotion,
)


@dataclass(frozen=True)
class CommercialWgpSeed:
    """Commercial-licensed WGP-Geo seed blueprint for parametric RL data generation."""

    seed_id: str
    spdx_license: str
    blueprint: WgpGeoBlueprint
    source_model_id: str | None = None


@dataclass(frozen=True)
class WgpGrpoTrainingPair:
    """One verified commercial parametric variation with exact compiled 3D GT & ortho views."""

    variant_id: str
    seed_id: str
    spdx_license: str
    gt_blueprint: WgpGeoBlueprint
    param_overrides: dict[str, float]
    gt_vertices: np.ndarray
    gt_faces: np.ndarray
    gt_parts: list[AssembledPartMesh]
    ortho_masks: dict[str, np.ndarray]
    bbox_min: np.ndarray
    bbox_max: np.ndarray


@dataclass(frozen=True)
class WgpGeoPhysicalReward:
    """Zero-VLM-bias physical GRPO reward breakdown for a predicted ``WgpGeoBlueprint``."""

    scenario_id: str
    compile_valid: bool
    all_manifold: bool
    voxel_iou_3d: float
    f1_at_2mm: float
    ortho_view_iou: float
    part_graph_f1: float
    total_reward: float
    error_reason: str = ""

    def to_rollout_sample(self, *, prompt: str = "", seed: int = 42) -> RLRolloutSample:
        return RLRolloutSample(
            sample_id=self.scenario_id,
            prompt=prompt,
            seed=seed,
            reward=self.total_reward,
            layer0_passed=self.compile_valid and self.all_manifold,
            metrics={
                "voxel_iou_3d": round(self.voxel_iou_3d, 6),
                "f1_at_2mm": round(self.f1_at_2mm, 6),
                "ortho_view_iou": round(self.ortho_view_iou, 6),
                "part_graph_f1": round(self.part_graph_f1, 6),
            },
            metadata={"error_reason": self.error_reason} if self.error_reason else {},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "compile_valid": self.compile_valid,
            "all_manifold": self.all_manifold,
            "voxel_iou_3d": round(self.voxel_iou_3d, 6),
            "f1_at_2mm": round(self.f1_at_2mm, 6),
            "ortho_view_iou": round(self.ortho_view_iou, 6),
            "part_graph_f1": round(self.part_graph_f1, 6),
            "total_reward": round(self.total_reward, 6),
            "error_reason": self.error_reason,
        }


def generate_commercial_parametric_variations(
    seed: CommercialWgpSeed,
    *,
    num_variants: int = 4,
    random_seed: int = 42,
    grid_size: int = 48,
    base_dir: Path | None = None,
) -> list[WgpGrpoTrainingPair]:
    """Generate commercial-clean parametric WGP-Geo variations after strict ``NEG-BP03`` gating."""
    assert_commercial_training_license(
        license_spdx=seed.spdx_license,
        source_model_id=seed.source_model_id,
        commercial_only=True,
        require_license_metadata=True,
        context=f"wgp_geo_grpo_flywheel:{seed.seed_id}",
    )

    rng = np.random.default_rng(random_seed)
    pairs: list[WgpGrpoTrainingPair] = []
    max_attempts = max(num_variants * 6, 12)
    attempt = 0

    while len(pairs) < num_variants and attempt < max_attempts:
        attempt += 1
        overrides: dict[str, float] = {}
        for p in seed.blueprint.params:
            lo = float(p.min_value) if p.min_value is not None else p.default_value * 0.8
            hi = float(p.max_value) if p.max_value is not None else p.default_value * 1.2
            overrides[p.name] = round(float(rng.uniform(lo, hi)), 5)

        try:
            verify_wgp_geo_blueprint(seed.blueprint, param_overrides=overrides)
        except ContractValidationError:
            continue

        updated_params = [
            p.model_copy(update={"default_value": overrides.get(p.name, p.default_value)})
            for p in seed.blueprint.params
        ]
        var_id = f"{seed.seed_id}_var_{len(pairs):03d}"
        var_bp = seed.blueprint.model_copy(
            update={"blueprint_id": var_id, "params": updated_params}
        )
        compiled = compile_wgp_geo_blueprint(var_bp, base_dir=base_dir)
        verts = compiled.merged_vertices.astype(np.float64)
        bmin = np.min(verts, axis=0)
        bmax = np.max(verts, axis=0)
        span = np.maximum(bmax - bmin, 1e-4)
        fmin = bmin - 0.35 * span
        fmax = bmax + 0.35 * span
        ortho = {
            vid: rasterize_mesh_ortho_mask(
                compiled.merged_vertices,
                compiled.merged_faces,
                view=vid,
                grid_size=grid_size,
                bbox_min=fmin,
                bbox_max=fmax,
            )
            for vid in ("front", "right", "top")
        }
        pairs.append(
            WgpGrpoTrainingPair(
                variant_id=var_id,
                seed_id=seed.seed_id,
                spdx_license=seed.spdx_license,
                gt_blueprint=var_bp,
                param_overrides=overrides,
                gt_vertices=compiled.merged_vertices,
                gt_faces=compiled.merged_faces,
                gt_parts=compiled.parts,
                ortho_masks=ortho,
                bbox_min=fmin,
                bbox_max=fmax,
            )
        )
    return pairs


def _voxel_occ(
    vertices: np.ndarray,
    faces: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    grid_res: int = 20,
) -> np.ndarray:
    occ = np.zeros((grid_res, grid_res, grid_res), dtype=bool)
    if len(vertices) == 0 or len(faces) == 0:
        return occ
    pts = sample_mesh_surface(vertices, faces, num_samples=900, seed=19)
    span = np.maximum(bmax - bmin, 1e-5)
    ijk = np.clip(
        np.rint(((pts - bmin[None, :]) / span[None, :]) * float(grid_res - 1)).astype(np.int64),
        0,
        grid_res - 1,
    )
    for dx, dy, dz in (
        (0, 0, 0),
        (1, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (0, -1, 0),
        (0, 0, 1),
        (0, 0, -1),
    ):
        occ[
            np.clip(ijk[:, 0] + dx, 0, grid_res - 1),
            np.clip(ijk[:, 1] + dy, 0, grid_res - 1),
            np.clip(ijk[:, 2] + dz, 0, grid_res - 1),
        ] = True
    return occ


def _surface_f1_at_tau(
    pred_v: np.ndarray,
    pred_f: np.ndarray,
    gt_v: np.ndarray,
    gt_f: np.ndarray,
    tau_m: float = 0.002,
) -> float:
    if len(pred_v) == 0 or len(pred_f) == 0 or len(gt_v) == 0 or len(gt_f) == 0:
        return 0.0
    p_pts = sample_mesh_surface(pred_v, pred_f, num_samples=640, seed=42)
    g_pts = sample_mesh_surface(gt_v, gt_f, num_samples=640, seed=42)
    diff = p_pts[:, None, :] - g_pts[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    prec = float(np.mean(np.min(dist, axis=1) <= tau_m))
    rec = float(np.mean(np.min(dist, axis=0) <= tau_m))
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-12 else 0.0


def _part_graph_f1_greedy(
    pred_parts: list[AssembledPartMesh],
    gt_parts: list[AssembledPartMesh],
    bmin: np.ndarray,
    bmax: np.ndarray,
    min_iou: float = 0.45,
) -> float:
    m, n = len(pred_parts), len(gt_parts)
    if m == 0 or n == 0:
        return 0.0
    p_occs = [_voxel_occ(p.vertices, p.faces, bmin, bmax) for p in pred_parts]
    g_occs = [_voxel_occ(g.vertices, g.faces, bmin, bmax) for g in gt_parts]
    edges: list[tuple[float, int, int]] = []
    for i in range(m):
        for j in range(n):
            uni = int(np.sum(p_occs[i] | g_occs[j]))
            iou = float(np.sum(p_occs[i] & g_occs[j])) / float(uni) if uni > 0 else 0.0
            if iou >= min_iou:
                edges.append((iou, i, j))
    edges.sort(reverse=True)
    used_p: set[int] = set()
    used_g: set[int] = set()
    matched = 0
    for _, i, j in edges:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            matched += 1
    prec = float(matched) / float(m)
    rec = float(matched) / float(n)
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-12 else 0.0


def compute_wgp_geo_physical_reward(
    pred_blueprint: WgpGeoBlueprint,
    gt_pair: WgpGrpoTrainingPair,
    *,
    base_dir: Path | None = None,
) -> WgpGeoPhysicalReward:
    """Compile ``pred_blueprint`` and compute deterministic physical GRPO reward in ``[-1, 1]``."""
    try:
        pred_comp = compile_wgp_geo_blueprint(pred_blueprint, base_dir=base_dir)
    except Exception as exc:
        return WgpGeoPhysicalReward(
            scenario_id=gt_pair.variant_id,
            compile_valid=False,
            all_manifold=False,
            voxel_iou_3d=0.0,
            f1_at_2mm=0.0,
            ortho_view_iou=0.0,
            part_graph_f1=0.0,
            total_reward=-1.0,
            error_reason=str(exc),
        )

    if not pred_comp.all_manifold or len(pred_comp.merged_faces) == 0:
        return WgpGeoPhysicalReward(
            scenario_id=gt_pair.variant_id,
            compile_valid=True,
            all_manifold=False,
            voxel_iou_3d=0.0,
            f1_at_2mm=0.0,
            ortho_view_iou=0.0,
            part_graph_f1=0.0,
            total_reward=-0.5,
            error_reason="non_manifold_or_empty_output",
        )

    p_occ = _voxel_occ(
        pred_comp.merged_vertices, pred_comp.merged_faces, gt_pair.bbox_min, gt_pair.bbox_max
    )
    g_occ = _voxel_occ(gt_pair.gt_vertices, gt_pair.gt_faces, gt_pair.bbox_min, gt_pair.bbox_max)
    uni3 = int(np.sum(p_occ | g_occ))
    voxel_iou = float(np.sum(p_occ & g_occ)) / float(uni3) if uni3 > 0 else 1.0

    f1_2mm = _surface_f1_at_tau(
        pred_comp.merged_vertices, pred_comp.merged_faces, gt_pair.gt_vertices, gt_pair.gt_faces
    )
    part_f1 = _part_graph_f1_greedy(
        pred_comp.parts, gt_pair.gt_parts, gt_pair.bbox_min, gt_pair.bbox_max
    )

    view_ious: list[float] = []
    for vid, tgt in gt_pair.ortho_masks.items():
        ren = rasterize_mesh_ortho_mask(
            pred_comp.merged_vertices,
            pred_comp.merged_faces,
            view=vid,
            grid_size=int(tgt.shape[0]),
            bbox_min=gt_pair.bbox_min,
            bbox_max=gt_pair.bbox_max,
        )
        u2 = int(np.sum(ren | tgt))
        view_ious.append(float(np.sum(ren & tgt)) / float(u2) if u2 > 0 else 1.0)
    ortho_iou = float(np.mean(view_ious)) if view_ious else 0.0

    total = float(
        np.clip(
            0.35 * f1_2mm + 0.25 * voxel_iou + 0.25 * part_f1 + 0.15 * ortho_iou,
            0.0,
            1.0,
        )
    )
    return WgpGeoPhysicalReward(
        scenario_id=gt_pair.variant_id,
        compile_valid=True,
        all_manifold=True,
        voxel_iou_3d=voxel_iou,
        f1_at_2mm=f1_2mm,
        ortho_view_iou=ortho_iou,
        part_graph_f1=part_f1,
        total_reward=total,
    )


def _rewards_to_bench_report(
    rewards: list[WgpGeoPhysicalReward],
    lora_sha256: str = "",
) -> BenchReport:
    scenarios: list[BenchScenarioScore] = []
    for r in rewards:
        # Preserve negative compile/manifold penalties monotonically into [0, 1]
        # (-1.0 compile fail -> 0.0; -0.5 non-manifold -> 0.25; 0.0 valid zero-overlap -> 0.5; +1.0 -> 1.0).
        norm_overall = float(np.clip(0.5 * (float(r.total_reward) + 1.0), 0.0, 1.0))
        scenarios.append(
            BenchScenarioScore(
                scenario_id=r.scenario_id,
                overall=norm_overall,
                geom=max(0.0, 0.5 * (r.f1_at_2mm + r.voxel_iou_3d)),
                temporal=max(0.0, r.part_graph_f1),
                style=max(0.0, r.ortho_view_iou),
                fgpp_fidelity=1.0 if (r.compile_valid and r.all_manifold) else 0.0,
            )
        )
    return BenchReport(
        overall_score=float(np.mean([s.overall for s in scenarios])) if scenarios else 0.0,
        geom_score=float(np.mean([s.geom for s in scenarios])) if scenarios else 0.0,
        temporal_score=float(np.mean([s.temporal for s in scenarios])) if scenarios else 0.0,
        style_score=float(np.mean([s.style for s in scenarios])) if scenarios else 0.0,
        fgpp_fidelity_score=float(np.mean([s.fgpp_fidelity for s in scenarios]))
        if scenarios
        else 0.0,
        scenarios=scenarios,
        lora_sha256=lora_sha256,
    )


def evaluate_wgp_grpo_promotion(
    baseline_rewards: list[WgpGeoPhysicalReward],
    candidate_rewards: list[WgpGeoPhysicalReward],
    *,
    epsilon_min: float = 0.01,
    noise_tolerance: float = 0.0,
    min_scenarios: int = 4,
    candidate_lora_sha256: str = "",
    raise_on_reject: bool = False,
) -> PromotionResult:
    """Gate GRPO LoRA promotion via ``synapse.rsi.promotion_gate.evaluate_monotonic_promotion``."""
    base_rep = _rewards_to_bench_report(baseline_rewards)
    cand_rep = _rewards_to_bench_report(candidate_rewards, lora_sha256=candidate_lora_sha256)
    return evaluate_monotonic_promotion(
        baseline=base_rep,
        candidate=cand_rep,
        epsilon_min=epsilon_min,
        noise_tolerance=noise_tolerance,
        min_scenarios=min_scenarios,
        raise_on_reject=raise_on_reject,
    )
