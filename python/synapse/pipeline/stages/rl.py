"""RFC-0039 stateless pipeline stage handlers for SYN-RFC-0070 RL workflows (M70)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.errors import AssetNotFoundError, BackendUnavailableError, ContractValidationError
from synapse.pipeline.bundle_worker import BundleManifest, register_stage


@register_stage("rl_reward_eval")
def handle_rl_reward_eval(manifest: BundleManifest) -> dict[str, Any]:
    """Evaluate 4-layer lexicographic reward on candidate outputs."""
    from synapse.rl.reward_model import CompositeRewardModel
    from synapse.rl.schemas import CompositeRewardConfig

    params = dict(manifest.params)
    candidate = params.get("candidate")
    if candidate is None and "candidate_json" in manifest.inputs:
        cand_path = Path(manifest.inputs["candidate_json"])
        if not cand_path.is_file():
            raise AssetNotFoundError(
                f"Candidate JSON not found: {cand_path}",
                agent_fix_hint="Provide an existing JSON file in manifest.inputs['candidate_json'].",
            )
        candidate = json.loads(cand_path.read_text(encoding="utf-8"))

    if not isinstance(candidate, dict):
        raise ContractValidationError(
            "rl_reward_eval requires 'candidate' dict in params or inputs['candidate_json'].",
            agent_fix_hint="Supply candidate telemetry dict in bundle_manifest.json params.",
        )

    mode_str = str(params.get("mode", "grpo_shaped"))
    mode_lit: Literal["hard_veto", "grpo_shaped"] = (
        "hard_veto" if mode_str == "hard_veto" else "grpo_shaped"
    )
    reference = params.get("reference")
    weights = params.get("weights")
    model = CompositeRewardModel(CompositeRewardConfig(mode=mode_lit))
    breakdown = model.evaluate(
        candidate,
        reference=reference if isinstance(reference, dict) else None,
        weights=weights if isinstance(weights, dict) else None,
    )

    out_path_str = manifest.outputs.get("reward_report")
    output_paths: dict[str, str] = {}
    if out_path_str:
        out_p = Path(out_path_str)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(breakdown.model_dump(), indent=2), encoding="utf-8")
        output_paths["reward_report"] = str(out_p)

    return {
        "output_paths": output_paths,
        "mode": mode_lit,
        "total_reward": float(breakdown.total_reward),
        "layer0_passed": bool(breakdown.layer0_passed),
        "breakdown": breakdown.model_dump(),
    }


@register_stage("rl_local_dpo_construct")
def handle_rl_local_dpo_construct(manifest: BundleManifest) -> dict[str, Any]:
    """Construct localized spatiotemporal DPO chosen/rejected/mask arrays."""
    from synapse.training.local_dpo import (
        LocalCorruptConfig,
        LocalDPOPairConstructor,
    )

    params = dict(manifest.params)
    strategy_raw = str(params.get("strategy", "procedural_artifact"))
    strategy_lit: Literal["model_inpaint", "procedural_artifact"] = (
        "model_inpaint" if strategy_raw == "model_inpaint" else "procedural_artifact"
    )
    seed = int(params.get("seed", 42))

    video_str = manifest.inputs.get("video", "")
    if video_str:
        v_path = Path(video_str)
        if not v_path.is_file():
            raise AssetNotFoundError(
                f"Input video .npy not found: {v_path}",
                agent_fix_hint="Provide an existing .npy array at manifest.inputs['video'].",
            )
        frames = np.load(str(v_path))
    else:
        num_frames = int(params.get("num_frames", 5))
        height = int(params.get("height", 32))
        width = int(params.get("width", 32))
        if num_frames < 1 or height < 8 or width < 8:
            raise ContractValidationError(
                f"Invalid synthetic dimensions ({num_frames}, {height}, {width}).",
                agent_fix_hint="Provide num_frames >= 1 and height, width >= 8.",
            )
        rng = np.random.default_rng(seed)
        frames = rng.integers(32, 224, size=(num_frames, height, width, 3), dtype=np.uint8)

    cfg = LocalCorruptConfig(
        strategy=strategy_lit,
        num_regions=int(params.get("num_regions", 2)),
    )
    constructor = LocalDPOPairConstructor(cfg, vace_adapter=None)
    pair = constructor.construct_pair(
        frames,
        prompt=str(params.get("prompt", "localized geometry refinement")),
        seed=seed,
    )

    out_dir = Path(manifest.outputs.get("pairs_dir", "output/local_dpo_pairs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "chosen.npy", pair.chosen_frames)
    np.save(out_dir / "rejected.npy", pair.rejected_frames)
    np.save(out_dir / "union_mask.npy", pair.union_mask)
    if pair.roi_masks:
        np.save(out_dir / "region_masks.npy", np.stack(pair.roi_masks, axis=0))

    return {
        "output_paths": {"pairs_dir": str(out_dir)},
        "sample_id": str(params.get("sample_id", "local_dpo_stage_0")),
        "strategy": strategy_lit,
        "roi_count": len(pair.roi_masks),
        "roi_coverage": round(float(pair.coverage_ratio), 6),
    }


@register_stage("rl_flow_grpo_train")
def handle_rl_flow_grpo_train(manifest: BundleManifest) -> dict[str, Any]:
    """Execute stateless online Flow-GRPO LoRA training stage."""
    import importlib

    try:
        importlib.import_module("torch")
    except ImportError as err:
        raise BackendUnavailableError(
            "PyTorch is required for rl_flow_grpo_train stage.",
            agent_fix_hint="Install torch via 'pip install torch'.",
        ) from err

    from synapse.rl.flow_grpo import FlowGRPOConfig, FlowGRPOTrainer
    from synapse.rl.hacking_detector import RewardHackingDetector
    from synapse.rl.reward_scheduler import SelfPacedRewardScheduler
    from synapse.training.backbone import resolve_target_modules, resolve_training_backbone
    from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer

    params = dict(manifest.params)
    category = str(params.get("category", "motion"))
    rank = int(params.get("rank", 4))
    steps = int(params.get("steps", 2))
    if steps < 1:
        raise ContractValidationError(
            f"rl_flow_grpo_train requires steps >= 1, got {steps}.",
            agent_fix_hint="Set params['steps'] >= 1.",
        )

    lora_cfg = LoRATrainConfig(
        category=category,  # type: ignore[arg-type]
        rank=rank,
        max_steps=steps,
        loss_mode="grpo",
    )
    grpo_cfg = FlowGRPOConfig(
        group_size=int(params.get("group_size", 2)),
        rollout_steps=int(params.get("rollout_steps", 2)),
        clip_eps=float(params.get("clip_eps", 0.2)),
        kl_coef=float(params.get("kl_coef", 0.01)),
        lr=float(params.get("lr", 5e-5)),
        seed=int(params.get("seed", 42)),
    )
    model, backbone_kind = resolve_training_backbone(
        base_model_path=params.get("base_model"),
        mock_backbone=bool(params.get("mock_backbone", False)),
    )

    trainer = StatelessLoRATrainer(lora_cfg)
    targets = resolve_target_modules(model, lora_cfg.category)
    trainer.inject_lora(model, targets)
    trainer.freeze_backbone(model)

    scheduler = SelfPacedRewardScheduler()
    hacking_guard = (
        RewardHackingDetector()
        if bool(params.get("enable_hacking_guard", True))
        else None
    )
    grpo = FlowGRPOTrainer(grpo_cfg, scheduler=scheduler, hacking_detector=hacking_guard)
    step_results = grpo.run_steps(model, steps=steps)
    skipped = sum(1 for r in step_results if r.skipped)
    last_res = step_results[-1]

    out_dir = Path(manifest.outputs.get("weights_dir", "output/rl_grpo_weights"))
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = trainer.export_checkpoint(model, out_dir / "adapter_model.safetensors")

    return {
        "output_paths": {"weights_dir": str(out_dir)},
        "weights_path": str(weights_path),
        "steps_completed": steps,
        "skipped_steps": skipped,
        "final_loss": float(last_res.loss),
        "mean_reward": float(last_res.mean_reward),
        "mean_kl": float(last_res.mean_kl),
        "curriculum_phase": scheduler.current_phase.value,
        "scheduler_weights": scheduler.get_weights(),
        "backbone_kind": backbone_kind,
    }


@register_stage("rl_pair_mine")
def handle_rl_pair_mine(manifest: BundleManifest) -> dict[str, Any]:
    """Mine multi-seed chosen-rejected preference pairs with Layer-0 safety floor."""
    from synapse.rl.data_mining import MultiSeedVariationMiner
    from synapse.rl.schemas import RLRolloutSample
    from synapse.rsi.pair_builder import PreferencePair

    params = dict(manifest.params)
    raw_groups = params.get("rollout_groups")
    if raw_groups is None and "groups_json" in manifest.inputs:
        g_path = Path(manifest.inputs["groups_json"])
        if not g_path.is_file():
            raise AssetNotFoundError(
                f"Rollout groups JSON not found: {g_path}",
                agent_fix_hint="Provide an existing JSON file at manifest.inputs['groups_json'].",
            )
        raw_groups = json.loads(g_path.read_text(encoding="utf-8"))

    if not isinstance(raw_groups, list) or not raw_groups:
        raise ContractValidationError(
            "rl_pair_mine requires non-empty 'rollout_groups' list.",
            agent_fix_hint="Supply list of rollout groups in params['rollout_groups'] or inputs['groups_json'].",
        )

    raw_golden = params.get("golden_pairs")
    if raw_golden is None and "golden_json" in manifest.inputs:
        golden_path = Path(manifest.inputs["golden_json"])
        if not golden_path.is_file():
            raise AssetNotFoundError(
                f"Golden anchor pairs JSON not found: {golden_path}",
                agent_fix_hint="Provide an existing JSON file at manifest.inputs['golden_json'].",
            )
        raw_golden = json.loads(golden_path.read_text(encoding="utf-8"))

    golden_pairs: list[PreferencePair] | None = None
    if raw_golden is not None:
        if not isinstance(raw_golden, list):
            raise ContractValidationError(
                "golden_pairs must be a list of PreferencePair dicts.",
                agent_fix_hint="Pass a JSON list matching PreferencePair schema.",
            )
        golden_pairs = [PreferencePair.model_validate(item) for item in raw_golden]

    parsed_groups = [
        [RLRolloutSample.model_validate(item) for item in grp]
        for grp in raw_groups
        if isinstance(grp, list)
    ]
    miner = MultiSeedVariationMiner(
        min_margin=float(params.get("min_margin", 0.05)),
        min_golden_ratio=float(params.get("min_golden_ratio", 0.20)),
    )
    records, rsi_pairs = miner.mine_pairs(
        parsed_groups,
        category=str(params.get("category", "motion")),
        golden_pairs=golden_pairs,
    )

    out_jsonl = manifest.outputs.get("pairs_jsonl")
    output_paths: dict[str, str] = {}
    if out_jsonl:
        p = Path(out_jsonl)
        p.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(r.model_dump(), default=str) for r in records]
        p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        output_paths["pairs_jsonl"] = str(p)

    return {
        "output_paths": output_paths,
        "mined_count": len(records),
        "total_pairs": len(rsi_pairs),
        "pairs": [r.model_dump() for r in records],
    }
