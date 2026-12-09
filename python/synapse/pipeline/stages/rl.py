"""RFC-0039 stateless pipeline stage handlers for SYN-RFC-0070 RL workflows (M70)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.pipeline.bundle_worker import BundleManifest, register_stage
from synapse.pipeline.sandbox import resolve_stage_output_path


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
    from synapse.training.local_dpo import run_local_dpo_construct_job

    params = dict(manifest.params)
    out_dir = resolve_stage_output_path(
        manifest,
        "pairs_dir",
        Path("output") / "local_dpo_pairs",
    )
    serving_url = params.get("serving_url") or params.get("vace_serving_url")
    model_path = (
        params.get("model_path")
        or params.get("vace_model_path")
        or manifest.inputs.get("vace_model")
    )
    res = run_local_dpo_construct_job(
        strategy=str(params.get("strategy", "procedural_artifact")),
        video_path=manifest.inputs.get("video", "") or params.get("video_path") or None,
        frames=params.get("frames"),
        num_frames=int(params.get("num_frames", 5)),
        height=int(params.get("height", 32)),
        width=int(params.get("width", 32)),
        num_regions=int(params.get("num_regions", 2)),
        seed=int(params.get("seed", 42)),
        prompt=str(params.get("prompt", "localized geometry refinement")),
        sample_id=str(params.get("sample_id", "local_dpo_stage_0")),
        output_dir=out_dir,
        vace_adapter=params.get("vace_adapter"),
        serving_url=str(serving_url) if serving_url is not None else None,
        model_path=model_path,
        defect_face_mask=params.get("defect_face_mask"),
        license_spdx=params.get("license_spdx"),
        source_model_id=params.get("source_model_id"),
        commercial_only=bool(params.get("commercial_only", True)),
        require_license_metadata=bool(params.get("require_license_metadata", False)),
    )
    return {
        "output_paths": {"pairs_dir": str(res["output_dir"])},
        "sample_id": res["sample_id"],
        "strategy": res["strategy"],
        "vace_backend": res.get("vace_backend"),
        "roi_count": res["roi_count"],
        "roi_coverage": res["roi_coverage"],
    }


@register_stage("rl_flow_grpo_train")
def handle_rl_flow_grpo_train(manifest: BundleManifest) -> dict[str, Any]:
    """Execute stateless online Flow-GRPO LoRA training stage."""
    from synapse.rl.flow_grpo import _normalize_latent_shape, run_flow_grpo_training

    params = dict(manifest.params)
    out_dir = resolve_stage_output_path(
        manifest,
        "weights_dir",
        Path("output") / "rl_grpo_weights",
    )
    latent_shape = _normalize_latent_shape(params.get("latent_shape"))
    candidate_builder = params.get("candidate_builder")
    reward_oracle = params.get("reward_oracle")
    allow_proxy_candidate = bool(params.get("allow_proxy_candidate", True))

    res = run_flow_grpo_training(
        category=str(params.get("category", "motion")),
        rank=int(params.get("rank", 4)),
        steps=int(params.get("steps", 2)),
        group_size=int(params.get("group_size", 2)),
        rollout_steps=int(params.get("rollout_steps", 2)),
        clip_eps=float(params.get("clip_eps", 0.2)),
        kl_coef=float(params.get("kl_coef", 0.01)),
        lr=float(params.get("lr", 5e-5)),
        seed=int(params.get("seed", 42)),
        base_model=params.get("base_model"),
        mock_backbone=bool(params.get("mock_backbone", False)),
        model_dim=int(params.get("model_dim", 64)),
        enable_hacking_guard=bool(params.get("enable_hacking_guard", True)),
        output_dir=out_dir,
        model=params.get("model"),
        backbone_kind=params.get("backbone_kind"),
        candidate_builder=candidate_builder,
        reward_oracle=reward_oracle,
        allow_proxy_candidate=allow_proxy_candidate,
        latent_shape=latent_shape,
        base_noise=params.get("base_noise"),
        condition_batch=params.get("condition_batch"),
        reference=params.get("reference"),
    )
    return {
        "output_paths": {"weights_dir": str(res["output_dir"])},
        "weights_path": res["weights_path"],
        "steps_completed": res["steps_completed"],
        "skipped_steps": res["skipped_steps"],
        "final_loss": res["final_loss"],
        "mean_reward": res["mean_reward"],
        "mean_kl": res["mean_kl"],
        "curriculum_phase": res["curriculum_phase"],
        "scheduler_weights": res["scheduler_weights"],
        "backbone_kind": res["backbone_kind"],
        "latent_shape": res.get("latent_shape"),
        "used_proxy_candidate": res.get("used_proxy_candidate"),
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
