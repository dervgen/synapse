"""RFC 0105 (PLAN-0160 PR-160-12 / DESIGN-0105-03): Five-Track Commercial-Safe QLoRA Recipes.

Defines the orthogonal Tier-C QLoRA adapter recipes sharing `synapse.training.qlora`
(`NF4QuantizedTensor` + `QLoRALinear`) within single-GPU 16-24 GB budgets:
- Track A1 (`a1`): `TripoSG` / `TRELLIS` (MIT), <= 4k face native quad sequence (`r=32, alpha=64`)
- Track A2 (`a2`): `TRELLIS.2` (MIT), > 4k sparse-voxel `4-RoSy` + sizing field (`r=32, alpha=64`)
- Track B  (`b`):  `Qwen2.5-VL-7B` (Apache-2.0), OODA `CausalRationale` + `mesh_edit_quad_flow` (`r=32, alpha=64`)
- Track C-Jev (`c_jev`): `Qwen2.5-VL-7B` (Apache-2.0), `max_new_tokens=0` visual critic (`r=32, alpha=64`)
- Track R  (`r`):  `VAST-AI/UniRig` (MIT), joint-ring-aware auto-rig & skinning (`r=16, alpha=32`)
- Track U  (`u`):  `TRELLIS` Half-Edge Seam Head (MIT), `seam_edge_mask` Focal-BCE (`r=16, alpha=32`)

Mechanical safety gates:
- `NEG-105-01`: Strictly forbids non-commercial backbones (`MeshAnything V2`, `hunyuan3d`,
  `dust3r_sam2`, `composable_human`) in `Tier-C`.
- `NEG-105-07`: Enforces `>= 30%` Tier-C ground-truth anchor mix ratio prior to training.
- Zero top-level `torch` import for fast zero-GPU CI importability.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
    NotImplementedStageError,
)
from synapse.models.spdx import (
    assert_anti_distillation_policy,
    assert_asset_sidecar_training_allowed,
    assert_commercial_training_license,
    assert_sidecar_training_allowed,
)
from synapse.training.jev_calibrator import _softplus, sigmoid_stable
from synapse.training.jev_trainer import (
    FROZEN_VISION_PREFIXES,
    _export_lora_adapter_bundle,
    _inject_qlora_into_module,
)
from synapse.training.quad_corpus_ingestor import is_commercial_spdx

__all__ = [
    "MIN_GROUND_TRUTH_ANCHOR_RATIO",
    "QUADFORGE_TRACK_RECIPES",
    "TIER_C_FORBIDDEN_BASE_MODELS",
    "QuadForgeTrackId",
    "QuadForgeTrackRecipe",
    "QuadForgeTrackRunPlan",
    "QuadForgeTrackTrainResult",
    "QuadForgeTrackTrainer",
    "compute_focal_bce_seam_loss",
    "compute_four_rosy_loss",
    "get_quadforge_track_recipe",
    "validate_anchor_mix_ratio",
    "validate_track_commercial_safety",
]

QuadForgeTrackId = Literal["a1", "a2", "b", "c_jev", "r", "u"]

MIN_GROUND_TRUTH_ANCHOR_RATIO: float = 0.30

TIER_C_FORBIDDEN_BASE_MODELS: frozenset[str] = frozenset(
    {
        "meshanything_v2",
        "meshanything-v2",
        "meshanythingv2",
        "hunyuan3d",
        "hunyuan3d_part",
        "dust3r_sam2",
        "composable_human",
        "diffusion_renderer",
        "gvhmr_motion",
        "hairstep_strand_v1",
    }
)


class QuadForgeTrackRecipe(BaseModel):
    """Canonical QLoRA architecture and supervision specification for one QuadForge track."""

    track_id: QuadForgeTrackId
    display_name: str
    base_model_id: str
    base_model_license: str
    commercial_allowed: bool = True
    lora_rank: int = Field(..., ge=4, le=128)
    lora_alpha: int = Field(..., ge=4, le=256)
    qlora_block_size: int = Field(default=64, ge=16)
    target_modules: tuple[str, ...]
    input_representation: str
    supervision_objective: str
    max_faces_limit: int | None = None
    estimated_vram_gb: float = Field(..., gt=0.0, le=24.0)
    experimental: bool = True


QUADFORGE_TRACK_RECIPES: dict[QuadForgeTrackId, QuadForgeTrackRecipe] = {
    "a1": QuadForgeTrackRecipe(
        track_id="a1",
        display_name="Track A1: Native <=4k Quad Sequence",
        base_model_id="VAST-AI/TripoSG",
        base_model_license="MIT",
        lora_rank=32,
        lora_alpha=64,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        input_representation="local_sdf_pointcloud_le_4096_faces",
        supervision_objective="quad_polygon_sequence_ce_plus_edge_regularization",
        max_faces_limit=4096,
        estimated_vram_gb=14.5,
    ),
    "a2": QuadForgeTrackRecipe(
        track_id="a2",
        display_name="Track A2: Sparse-Voxel 4-RoSy & Sizing Field",
        base_model_id="microsoft/TRELLIS.2-large",
        base_model_license="MIT",
        lora_rank=32,
        lora_alpha=64,
        target_modules=(
            "sparse_attn.q_proj",
            "sparse_attn.k_proj",
            "sparse_attn.v_proj",
            "sparse_attn.o_proj",
            "rosy_head",
        ),
        input_representation="sparse_voxel_features_gt_4096_faces",
        supervision_objective="four_rosy_cosine_plus_sizing_l1_plus_joint_ring_bce",
        max_faces_limit=None,
        estimated_vram_gb=18.0,
    ),
    "b": QuadForgeTrackRecipe(
        track_id="b",
        display_name="Track B: VLM OODA Quad Topology Planner",
        base_model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        base_model_license="Apache-2.0",
        lora_rank=32,
        lora_alpha=64,
        target_modules=("visual.merger.mlp", "q_proj", "k_proj", "v_proj", "o_proj"),
        input_representation="4view_wireframe_heatmap_plus_quaddiag_json",
        supervision_objective="schema_v3_causal_rationale_sft_plus_undo_dpo",
        estimated_vram_gb=15.0,
    ),
    "c_jev": QuadForgeTrackRecipe(
        track_id="c_jev",
        display_name="Track C-Jev: 13-Probe Calibrated Visual Critic",
        base_model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        base_model_license="Apache-2.0",
        lora_rank=32,
        lora_alpha=64,
        target_modules=("visual.merger.mlp", "q_proj", "k_proj", "v_proj", "o_proj"),
        input_representation="jev_view_bundle_le_8_images",
        supervision_objective="stage_a_logits_bce_to_stage_b_margin_rank_plus_temp_calib",
        estimated_vram_gb=15.0,
    ),
    "r": QuadForgeTrackRecipe(
        track_id="r",
        display_name="Track R: Joint-Ring-Aware Auto-Rig & Skinning",
        base_model_id="VAST-AI/UniRig",
        base_model_license="MIT",
        lora_rank=16,
        lora_alpha=32,
        target_modules=(
            "joint_cross_attn.q_proj",
            "joint_cross_attn.k_proj",
            "joint_cross_attn.v_proj",
            "skin_head",
        ),
        input_representation="polymesh_ir_vertices_normals_joint_ring_mask",
        supervision_objective="hungarian_joint_l2_plus_skin_kl_plus_stress_jacobian",
        estimated_vram_gb=11.5,
    ),
    "u": QuadForgeTrackRecipe(
        track_id="u",
        display_name="Track U: Feature-Aware UV Seam Edge Predictor",
        base_model_id="microsoft/TRELLIS-image-large",
        base_model_license="MIT",
        lora_rank=16,
        lora_alpha=32,
        target_modules=(
            "halfedge_attn.q_proj",
            "halfedge_attn.k_proj",
            "halfedge_attn.v_proj",
            "seam_mlp",
        ),
        input_representation="halfedge_dihedral_dual_chord_boundary_lock_mask",
        supervision_objective="per_edge_seam_mask_focal_bce",
        estimated_vram_gb=10.5,
    ),
}


def get_quadforge_track_recipe(track_id: QuadForgeTrackId) -> QuadForgeTrackRecipe:
    """Return the canonical `QuadForgeTrackRecipe` for `track_id`."""
    return QUADFORGE_TRACK_RECIPES[track_id]


def validate_anchor_mix_ratio(
    *,
    anchor_count: int,
    synthetic_count: int,
    min_anchor_ratio: float = MIN_GROUND_TRUTH_ANCHOR_RATIO,
) -> float:
    """Enforce NEG-105-07: Tier-C ground-truth anchor mix ratio MUST be >= 30%."""
    if anchor_count < 0 or synthetic_count < 0:
        raise ContractValidationError("anchor_count and synthetic_count must be >= 0")
    total = anchor_count + synthetic_count
    if total == 0:
        raise ContractValidationError("Dataset batch cannot be empty (0 total samples)")
    ratio = anchor_count / float(total)
    if ratio < min_anchor_ratio - 1e-9:
        raise ContractValidationError(
            f"NEG-105-07 violation: Tier-C ground-truth anchor mix ratio {ratio:.3f} < "
            f"required floor {min_anchor_ratio:.2f} (anchor={anchor_count}, synthetic={synthetic_count})",
            agent_fix_hint=(
                "Increase Tier-C human-authored ground-truth anchor samples to >= 30% of the "
                "training mixture before starting QLoRA fine-tuning."
            ),
        )
    return round(ratio, 6)


_BATCH_SINGLE_PATH_KEYS: tuple[str, ...] = (
    "asset_path",
    "source_path",
    "image_path",
    "path",
    "file_path",
    "sidecar_meta_path",
)
_BATCH_MULTI_PATH_KEYS: tuple[str, ...] = (
    "asset_paths",
    "image_paths",
    "source_paths",
)


def _assert_training_sidecars_clean(
    *,
    context: str,
    sidecar_meta: Mapping[str, Any] | None = None,
    asset_path: Path | str | None = None,
    dataset_paths: Sequence[Path | str] = (),
    batches: Sequence[Mapping[str, Any]] = (),
) -> None:
    """Enforce sidecar anti-distillation checks (ExitCode 42) across metadata, paths, and batches."""
    if sidecar_meta is not None:
        assert_sidecar_training_allowed(sidecar_meta, context=context)
    if asset_path is not None:
        assert_asset_sidecar_training_allowed(asset_path, context=context)
    for ds_path in dataset_paths:
        assert_asset_sidecar_training_allowed(ds_path, context=context)

    for idx, item in enumerate(batches):
        item_ctx = f"{context}[batch={idx}]"
        assert_sidecar_training_allowed(item, context=item_ctx)
        for nested_key in ("sidecar_meta", "meta"):
            nested = item.get(nested_key)
            if isinstance(nested, Mapping):
                assert_sidecar_training_allowed(nested, context=item_ctx)
        lic_val = item.get("license_spdx")
        src_val = item.get("source_model_id") or item.get("source_provider")
        if (isinstance(lic_val, str) and lic_val.strip()) or (
            isinstance(src_val, str) and src_val.strip()
        ):
            assert_anti_distillation_policy(
                license_spdx=str(lic_val) if isinstance(lic_val, str) else None,
                source_model_id=str(src_val) if isinstance(src_val, str) else None,
                context=item_ctx,
            )
        for path_key in _BATCH_SINGLE_PATH_KEYS:
            raw_p = item.get(path_key)
            if isinstance(raw_p, (str, Path)) and str(raw_p).strip():
                assert_asset_sidecar_training_allowed(raw_p, context=item_ctx)
        for paths_key in _BATCH_MULTI_PATH_KEYS:
            raw_seq = item.get(paths_key)
            if isinstance(raw_seq, Sequence) and not isinstance(raw_seq, (str, bytes)):
                for sub_p in raw_seq:
                    if isinstance(sub_p, (str, Path)) and str(sub_p).strip():
                        assert_asset_sidecar_training_allowed(sub_p, context=item_ctx)


def validate_track_commercial_safety(
    recipe: QuadForgeTrackRecipe,
    *,
    target_tier: Literal["Tier-C", "Tier-R"] = "Tier-C",
    base_model_override: str | None = None,
    sidecar_meta: Mapping[str, Any] | None = None,
    asset_path: Path | str | None = None,
    dataset_paths: Sequence[Path | str] = (),
) -> None:
    """Enforce NEG-105-01 & anti-distillation: reject NC/anti-distillation models & sidecars."""
    model_name = (base_model_override or recipe.base_model_id).strip()
    ctx = f"QuadForgeTrack({recipe.track_id})"
    _assert_training_sidecars_clean(
        context=ctx,
        sidecar_meta=sidecar_meta,
        asset_path=asset_path,
        dataset_paths=dataset_paths,
    )
    assert_anti_distillation_policy(
        license_spdx=recipe.base_model_license,
        source_model_id=model_name,
        target_model_family=recipe.track_id,
        context=ctx,
        sidecar_meta=sidecar_meta,
        asset_path=asset_path,
    )
    norm = model_name.lower().replace(" ", "_")
    if target_tier == "Tier-C":
        if any(bad in norm for bad in TIER_C_FORBIDDEN_BASE_MODELS):
            raise ContractValidationError(
                f"NEG-105-01 violation: base model {model_name!r} is forbidden in commercial Tier-C "
                f"(track={recipe.track_id})",
                agent_fix_hint=(
                    "Use commercial-safe MIT/Apache-2.0 backbones (TripoSG, TRELLIS/TRELLIS.2, "
                    "Qwen2.5-VL, UniRig) for Tier-C; restrict MeshAnything V2 to Tier-R."
                ),
            )
        if not recipe.commercial_allowed or not is_commercial_spdx(recipe.base_model_license):
            raise ContractValidationError(
                f"NEG-105-01 violation: license {recipe.base_model_license!r} not in Tier-C allowlist"
            )
        assert_commercial_training_license(
            license_spdx=recipe.base_model_license,
            source_model_id=model_name,
            commercial_only=True,
            require_license_metadata=True,
            target_model_family=recipe.track_id,
            context=ctx,
            sidecar_meta=sidecar_meta,
            asset_path=asset_path,
        )


def compute_four_rosy_loss(
    pred_angles_rad: Sequence[float],
    gt_angles_rad: Sequence[float],
) -> float:
    """Compute 4-RoSy tangent-field loss `mean(1 - cos(4 * (pred - gt)))` (90-deg invariant)."""
    if len(pred_angles_rad) != len(gt_angles_rad) or not pred_angles_rad:
        raise ContractValidationError(
            "pred_angles_rad and gt_angles_rad must be non-empty and equal length"
        )
    total = 0.0
    for p, g in zip(pred_angles_rad, gt_angles_rad, strict=True):
        total += 1.0 - math.cos(4.0 * (float(p) - float(g)))
    return total / len(pred_angles_rad)


def compute_focal_bce_seam_loss(
    edge_logits: Sequence[float],
    edge_targets: Sequence[float],
    *,
    gamma: float = 2.0,
) -> float:
    """Compute Track-U per-edge UV seam mask Focal-BCE loss."""
    if len(edge_logits) != len(edge_targets) or not edge_logits:
        raise ContractValidationError(
            "edge_logits and edge_targets must be non-empty and equal length"
        )
    total = 0.0
    for z, y in zip(edge_logits, edge_targets, strict=True):
        zf = float(z)
        yf = max(0.0, min(1.0, float(y)))
        bce = _softplus(zf) - yf * zf
        p = sigmoid_stable(zf)
        pt = p if yf >= 0.5 else (1.0 - p)
        focal = ((1.0 - pt) ** gamma) * bce
        total += focal
    return total / len(edge_logits)


@dataclass(frozen=True)
class QuadForgeTrackRunPlan:
    """Validated execution plan ready for Colab / Foundary QLoRA launch."""

    recipe: QuadForgeTrackRecipe
    target_tier: Literal["Tier-C", "Tier-R"]
    resolved_base_model: str
    anchor_mix_ratio: float
    total_samples: int
    vram_budget_gb: float
    fits_vram_budget: bool


@dataclass(frozen=True)
class QuadForgeTrackTrainResult:
    """Structured outcome of real PyTorch QLoRA execution on a QuadForge track."""

    plan: QuadForgeTrackRunPlan
    injected_layers: int
    trainable_params: int
    step_losses: tuple[float, ...]
    adapter_weights_path: str | None = None
    adapter_config_path: str | None = None


class QuadForgeTrackTrainer:
    """Validates commercial safety, >=30% anchor mix, and executes QLoRA training across tracks."""

    def prepare_run_plan(
        self,
        track_id: QuadForgeTrackId,
        *,
        anchor_count: int,
        synthetic_count: int,
        target_tier: Literal["Tier-C", "Tier-R"] = "Tier-C",
        base_model_override: str | None = None,
        vram_budget_gb: float = 24.0,
        sidecar_meta: Mapping[str, Any] | None = None,
        asset_path: Path | str | None = None,
        dataset_paths: Sequence[Path | str] = (),
    ) -> QuadForgeTrackRunPlan:
        recipe = get_quadforge_track_recipe(track_id)
        validate_track_commercial_safety(
            recipe,
            target_tier=target_tier,
            base_model_override=base_model_override,
            sidecar_meta=sidecar_meta,
            asset_path=asset_path,
            dataset_paths=dataset_paths,
        )
        anchor_ratio = validate_anchor_mix_ratio(
            anchor_count=anchor_count,
            synthetic_count=synthetic_count,
        )
        resolved = base_model_override or recipe.base_model_id
        return QuadForgeTrackRunPlan(
            recipe=recipe,
            target_tier=target_tier,
            resolved_base_model=resolved,
            anchor_mix_ratio=anchor_ratio,
            total_samples=anchor_count + synthetic_count,
            vram_budget_gb=vram_budget_gb,
            fits_vram_budget=recipe.estimated_vram_gb <= vram_budget_gb,
        )

    def train_track_qlora(
        self,
        track_id: QuadForgeTrackId,
        module: Any,
        batches: Sequence[Mapping[str, Any]],
        *,
        anchor_count: int,
        synthetic_count: int,
        target_tier: Literal["Tier-C", "Tier-R"] = "Tier-C",
        base_model_override: str | None = None,
        vram_budget_gb: float = 24.0,
        steps: int = 3,
        lr: float = 1e-2,
        output_dir: Path | None = None,
        allow_experimental_linear_baseline: bool = False,
        sidecar_meta: Mapping[str, Any] | None = None,
        asset_path: Path | str | None = None,
        dataset_paths: Sequence[Path | str] = (),
    ) -> QuadForgeTrackTrainResult:
        """Gate via ``prepare_run_plan`` and run real PyTorch 4-bit ``QLoRALinear`` optimization."""
        plan = self.prepare_run_plan(
            track_id,
            anchor_count=anchor_count,
            synthetic_count=synthetic_count,
            target_tier=target_tier,
            base_model_override=base_model_override,
            vram_budget_gb=vram_budget_gb,
            sidecar_meta=sidecar_meta,
            asset_path=asset_path,
            dataset_paths=dataset_paths,
        )
        _assert_training_sidecars_clean(
            context=f"QuadForgeTrackTrainer.train_track_qlora({track_id})",
            sidecar_meta=sidecar_meta,
            asset_path=asset_path,
            dataset_paths=dataset_paths,
            batches=batches,
        )
        if not plan.fits_vram_budget:
            raise ContractValidationError(
                f"Track {track_id!r} requires {plan.recipe.estimated_vram_gb} GiB > "
                f"vram_budget_gb={vram_budget_gb} GiB."
            )
        if track_id not in ("a2", "u") and not allow_experimental_linear_baseline:
            raise NotImplementedStageError(
                f"QuadForge track {track_id!r} full 3D/VLM backbone fine-tuning is experimental "
                "and not wired for production (refusing to disguise generic mse_loss as production training).",
                agent_fix_hint=(
                    "Use track 'a2' (4-RoSy) or 'u' (Focal-BCE seam), or explicitly pass "
                    "allow_experimental_linear_baseline=True / --experimental-linear-baseline for offline prototyping."
                ),
            )
        if not batches:
            raise ContractValidationError("batches must be non-empty for train_track_qlora")

        try:
            import torch
            import torch.nn.functional as fn
        except ImportError as exc:
            raise BackendUnavailableError(
                "PyTorch is required for QuadForgeTrackTrainer.train_track_qlora",
                agent_fix_hint="Install synapse[gpu] or CPU PyTorch before running track training.",
            ) from exc

        if not isinstance(module, torch.nn.Module):
            raise ContractValidationError("module must be a torch.nn.Module")

        injected, _frozen_v = _inject_qlora_into_module(
            module,
            target_modules=plan.recipe.target_modules,
            frozen_prefixes=FROZEN_VISION_PREFIXES,
            freeze_vision=True,
            rank=plan.recipe.lora_rank,
            alpha=float(plan.recipe.lora_alpha),
            block_size=plan.recipe.qlora_block_size,
        )
        trainable = [p for p in module.parameters() if p.requires_grad]
        if injected == 0 or not trainable:
            raise ContractValidationError(
                f"No nn.Linear layers matched track {track_id!r} targets {plan.recipe.target_modules}"
            )

        opt = torch.optim.AdamW(trainable, lr=float(lr))
        module.train()
        step_losses: list[float] = []
        for _step in range(max(1, int(steps))):
            opt.zero_grad()
            losses = []
            for item in batches:
                pred = module(item["inputs"])
                tgt = torch.as_tensor(item["targets"], dtype=pred.dtype, device=pred.device)
                if track_id == "a2":
                    losses.append((1.0 - torch.cos(4.0 * (pred - tgt))).mean())
                elif track_id == "u":
                    bce = fn.binary_cross_entropy_with_logits(pred, tgt, reduction="none")
                    pt = torch.where(tgt >= 0.5, torch.sigmoid(pred), 1.0 - torch.sigmoid(pred))
                    losses.append((((1.0 - pt) ** 2.0) * bce).mean())
                else:
                    losses.append(fn.mse_loss(pred, tgt))
            total_loss: Any = torch.stack(losses).mean()
            total_loss.backward()
            opt.step()
            step_losses.append(round(float(total_loss.detach().item()), 6))

        weights_path: str | None = None
        config_path: str | None = None
        if output_dir is not None:
            w_path, c_path = _export_lora_adapter_bundle(
                module,
                Path(output_dir),
                model_id=plan.resolved_base_model,
                adapter_name=f"quadforge_{track_id}",
                lora_rank=plan.recipe.lora_rank,
                lora_alpha=plan.recipe.lora_alpha,
                target_modules=plan.recipe.target_modules,
            )
            weights_path = str(w_path)
            config_path = str(c_path)

        return QuadForgeTrackTrainResult(
            plan=plan,
            injected_layers=injected,
            trainable_params=sum(int(p.numel()) for p in trainable),
            step_losses=tuple(step_losses),
            adapter_weights_path=weights_path,
            adapter_config_path=config_path,
        )
