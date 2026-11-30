"""RL subcommand handlers: train-grpo, mine-pairs, construct-local, eval-reward, schedule (SYN-RFC-0070 M70)."""

from __future__ import annotations

from typing import Literal, cast

from synapse.cli.common import (
    Any,
    AssetNotFoundError,
    BackendUnavailableError,
    ContractValidationError,
    ExitCode,
    Path,
    SynapseError,
    _run_with_json_mode,
    argparse,
    json,
    sys,
)


def _load_json_arg(raw_value: str | None, flag_name: str, *, required: bool = True) -> Any:
    """Parse an inline JSON string or existing ``.json`` file path; fail closed cleanly."""
    if raw_value is None or str(raw_value).strip() == "":
        if not required:
            return None
        raise ContractValidationError(
            f"Missing required argument {flag_name}.",
            agent_fix_hint=f"Pass a JSON string or path to a JSON file via {flag_name}.",
        )
    text = str(raw_value).strip()
    candidate_path = Path(text)
    if candidate_path.is_file():
        raw_text = candidate_path.read_text(encoding="utf-8")
        try:
            return json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ContractValidationError(
                f"Invalid JSON in file {candidate_path} ({flag_name}): {exc}",
                agent_fix_hint=f"Fix malformed JSON syntax inside {candidate_path}.",
            ) from exc

    # Fail closed with exit 20 if caller passed an explicit path-like .json target that does not exist
    if (
        not text.startswith("{")
        and not text.startswith("[")
        and (text.endswith(".json") or "/" in text or "\\" in text)
    ):
        raise AssetNotFoundError(
            f"Input file not found for {flag_name}: {text}",
            agent_fix_hint=f"Verify the file path passed to {flag_name} exists.",
        )

    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ContractValidationError(
            f"Invalid JSON passed to {flag_name}: {exc}",
            agent_fix_hint=f"Provide a valid JSON string or existing JSON file for {flag_name}.",
        ) from exc


def _cmd_rl_eval_reward(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate 4-layer CompositeRewardModel on candidate telemetry JSON."""
    from synapse.rl.reward_model import CompositeRewardModel
    from synapse.rl.schemas import CompositeRewardConfig

    candidate = _load_json_arg(getattr(args, "sample_json", None), "--sample-json", required=True)
    if not isinstance(candidate, dict):
        raise ContractValidationError(
            "--sample-json must decode to a JSON object.",
            agent_fix_hint="Pass a JSON object representing candidate metrics and outputs.",
        )
    reference = _load_json_arg(
        getattr(args, "reference_json", None), "--reference-json", required=False
    )
    if reference is not None and not isinstance(reference, dict):
        raise ContractValidationError(
            "--reference-json must decode to a JSON object.",
            agent_fix_hint="Pass a JSON object for --reference-json.",
        )
    weights_raw = _load_json_arg(getattr(args, "weights", None), "--weights", required=False)
    weights: dict[str, float] | None = None
    if weights_raw is not None:
        if not isinstance(weights_raw, dict):
            raise ContractValidationError(
                "--weights must decode to a JSON object of axis weights.",
                agent_fix_hint='Pass e.g. \'{"geom":0.3,"texture":0.25,"physics":0.25,"neural":0.2}\'.',
            )
        weights = {str(k): float(v) for k, v in weights_raw.items()}

    mode_str = str(getattr(args, "mode", "grpo_shaped"))
    mode_lit: Literal["hard_veto", "grpo_shaped"] = (
        "hard_veto" if mode_str == "hard_veto" else "grpo_shaped"
    )
    model = CompositeRewardModel(CompositeRewardConfig(mode=mode_lit))
    breakdown = model.evaluate(candidate, reference=reference, weights=weights)
    return {
        "mode": mode_lit,
        "breakdown": breakdown.model_dump(),
    }


def _cmd_rl_construct_local(args: argparse.Namespace) -> dict[str, Any]:
    """Construct spatial-localized DPO pairs from video arrays or procedural corruption."""
    import numpy as np

    from synapse.training.local_dpo import (
        LocalCorruptConfig,
        LocalDPOPairConstructor,
    )

    strategy_raw = str(getattr(args, "strategy", "procedural_artifact"))
    strategy_lit: Literal["model_inpaint", "procedural_artifact"] = (
        "model_inpaint" if strategy_raw == "model_inpaint" else "procedural_artifact"
    )
    video_arg = getattr(args, "video", None)
    if video_arg is not None:
        video_path = Path(video_arg)
        if not video_path.is_file():
            raise AssetNotFoundError(
                f"Input video .npy file not found: {video_path}",
                agent_fix_hint="Provide an existing .npy video tensor path via --video.",
            )
        frames = np.load(str(video_path))
    else:
        num_frames = int(getattr(args, "num_frames", 5))
        height = int(getattr(args, "height", 32))
        width = int(getattr(args, "width", 32))
        if num_frames < 1 or height < 8 or width < 8:
            raise ContractValidationError(
                f"Invalid video dimensions ({num_frames}, {height}, {width}).",
                agent_fix_hint="Pass num_frames >= 1 and height, width >= 8.",
            )
        rng = np.random.default_rng(int(getattr(args, "seed", 42)))
        frames = rng.integers(32, 224, size=(num_frames, height, width, 3), dtype=np.uint8)

    seed = int(getattr(args, "seed", 42))
    cfg = LocalCorruptConfig(
        strategy=strategy_lit,
        num_regions=int(getattr(args, "num_regions", 2)),
    )
    constructor = LocalDPOPairConstructor(cfg, vace_adapter=None)
    pair = constructor.construct_pair(
        frames,
        prompt=str(getattr(args, "prompt", "localized geometry refinement")),
        seed=seed,
    )

    output_dir_arg = getattr(args, "output", None)
    output_dir_str: str | None = None
    if output_dir_arg:
        out_dir = Path(output_dir_arg)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "chosen.npy", pair.chosen_frames)
        np.save(out_dir / "rejected.npy", pair.rejected_frames)
        np.save(out_dir / "union_mask.npy", pair.union_mask)
        if pair.roi_masks:
            np.save(out_dir / "region_masks.npy", np.stack(pair.roi_masks, axis=0))
        output_dir_str = str(out_dir)

    return {
        "sample_id": str(getattr(args, "sample_id", "local_dpo_0000")),
        "strategy": strategy_lit,
        "chosen_shape": list(pair.chosen_frames.shape),
        "rejected_shape": list(pair.rejected_frames.shape),
        "union_mask_shape": list(pair.union_mask.shape),
        "roi_count": len(pair.roi_masks),
        "roi_coverage": round(float(pair.coverage_ratio), 6),
        "output_dir": output_dir_str,
    }


def _cmd_rl_train_grpo(args: argparse.Namespace) -> dict[str, Any]:
    """Run decoupled 3-phase online Flow-GRPO LoRA training."""
    config_dict = _load_json_arg(getattr(args, "config", "{}"), "--config", required=False) or {}
    if not isinstance(config_dict, dict):
        raise ContractValidationError(
            "--config must be a JSON object.",
            agent_fix_hint='Pass e.g. \'{"category":"motion","rank":4,"group_size":2}\'.',
        )

    from synapse.rl.flow_grpo import FlowGRPOConfig, FlowGRPOTrainer
    from synapse.rl.hacking_detector import RewardHackingDetector
    from synapse.rl.reward_scheduler import SelfPacedRewardScheduler
    from synapse.training.backbone import (
        resolve_target_modules,
        resolve_training_backbone,
    )
    from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer

    category = str(config_dict.get("category", "motion"))
    rank = int(config_dict.get("rank", 4))
    raw_steps: Any = getattr(args, "steps", None)
    if raw_steps is None:
        raw_steps = config_dict.get("steps", 2)
    steps = int(2 if raw_steps is None else raw_steps)
    if steps < 1:
        raise ContractValidationError(
            f"--steps must be >= 1, got {steps}.",
            agent_fix_hint="Pass --steps >= 1.",
        )

    try:
        lora_cfg = LoRATrainConfig(
            category=category,  # type: ignore[arg-type]
            rank=rank,
            max_steps=steps,
            loss_mode="grpo",
        )
        grpo_cfg = FlowGRPOConfig(
            group_size=int(config_dict.get("group_size", 2)),
            rollout_steps=int(config_dict.get("rollout_steps", 2)),
            clip_eps=float(config_dict.get("clip_eps", 0.2)),
            kl_coef=float(config_dict.get("kl_coef", 0.01)),
            lr=float(config_dict.get("lr", 5e-5)),
            seed=int(config_dict.get("seed", 42)),
        )
    except Exception as exc:
        raise ContractValidationError(
            f"Invalid RL/LoRA training configuration: {exc}",
            agent_fix_hint="Fix --config fields to match LoRATrainConfig / FlowGRPOConfig.",
        ) from exc

    base_model = getattr(args, "base_model", None)
    use_mock = bool(getattr(args, "mock_backbone", False))
    model, backbone_kind = resolve_training_backbone(
        base_model_path=base_model,
        mock_backbone=use_mock,
    )

    try:
        import torch  # noqa: F401
    except ImportError as err:
        raise BackendUnavailableError(
            "PyTorch is required for 'synapse rl train-grpo'",
            agent_fix_hint="Install torch via 'pip install torch'.",
        ) from err

    trainer = StatelessLoRATrainer(lora_cfg)
    targets = resolve_target_modules(model, lora_cfg.category)
    trainer.inject_lora(model, targets)
    trainer.freeze_backbone(model)

    scheduler = SelfPacedRewardScheduler()
    hacking_guard = (
        RewardHackingDetector()
        if bool(config_dict.get("enable_hacking_guard", True))
        else None
    )
    grpo = FlowGRPOTrainer(grpo_cfg, scheduler=scheduler, hacking_detector=hacking_guard)
    step_results = grpo.run_steps(model, steps=steps)
    skipped = sum(1 for r in step_results if r.skipped)
    last_res = step_results[-1]

    out_dir = Path(getattr(args, "output", "output/rl_grpo"))
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = trainer.export_checkpoint(model, out_dir / "adapter_model.safetensors")

    return {
        "weights_path": str(weights_path),
        "steps_completed": steps,
        "skipped_steps": skipped,
        "final_loss": float(last_res.loss),
        "mean_reward": float(last_res.mean_reward),
        "mean_kl": float(last_res.mean_kl),
        "curriculum_phase": scheduler.current_phase.value,
        "scheduler_weights": scheduler.get_weights(),
        "backbone_kind": backbone_kind,
        "mock_backbone": backbone_kind == "mock",
    }


def _cmd_rl_mine_pairs(args: argparse.Namespace) -> dict[str, Any]:
    """Mine valid/invalid chosen-rejected preference pairs from multi-seed rollout groups."""
    from synapse.rl.data_mining import MultiSeedVariationMiner
    from synapse.rl.schemas import RLRolloutSample
    from synapse.rsi.pair_builder import PreferencePair

    raw_groups = _load_json_arg(getattr(args, "groups_json", None), "--groups-json", required=True)
    if not isinstance(raw_groups, list) or not raw_groups:
        raise ContractValidationError(
            "--groups-json must be a non-empty list of rollout groups.",
            agent_fix_hint="Pass a JSON list of rollout sample lists.",
        )

    parsed_groups: list[list[RLRolloutSample]] = []
    for grp in raw_groups:
        if not isinstance(grp, list):
            raise ContractValidationError(
                "Each element in --groups-json must be a list of rollout samples.",
                agent_fix_hint="Format rollout groups as [[{sample_id, prompt, reward, ...}, ...]].",
            )
        parsed_groups.append([RLRolloutSample.model_validate(item) for item in grp])

    golden_raw = _load_json_arg(getattr(args, "golden_json", None), "--golden-json", required=False)
    golden_pairs: list[PreferencePair] | None = None
    if golden_raw is not None:
        if not isinstance(golden_raw, list):
            raise ContractValidationError(
                "--golden-json must be a JSON list of PreferencePair objects.",
                agent_fix_hint="Provide a list of golden anchor pair objects.",
            )
        golden_pairs = [PreferencePair.model_validate(item) for item in golden_raw]

    miner = MultiSeedVariationMiner(
        min_margin=float(getattr(args, "min_margin", 0.05)),
        min_golden_ratio=float(getattr(args, "min_golden_ratio", 0.20)),
    )
    records, rsi_pairs = miner.mine_pairs(
        parsed_groups,
        category=str(getattr(args, "category", "motion")),
        golden_pairs=golden_pairs,
    )

    out_arg = getattr(args, "output", None)
    out_path_str: str | None = None
    if out_arg:
        out_path = Path(out_arg)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # PR-FIX-06: Merge mined records AND golden rsi_pairs into output JSONL
        all_pairs = list(records) + list(rsi_pairs)
        lines = [json.dumps(r.model_dump(), default=str) for r in all_pairs]
        out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        out_path_str = str(out_path)

    return {
        "mined_count": len(records),
        "golden_count": len(rsi_pairs),
        "total_pairs": len(records) + len(rsi_pairs),
        "pairs": [r.model_dump() for r in records],
        "golden_pairs": [r.model_dump() for r in rsi_pairs],
        "output_path": out_path_str,
    }


def _cmd_rl_schedule(args: argparse.Namespace) -> dict[str, Any]:
    """Run or inspect self-paced 4-axis reward curriculum weights."""
    from synapse.rl.reward_scheduler import SelfPacedRewardScheduler

    scheduler = SelfPacedRewardScheduler()
    state_in_arg = getattr(args, "state_in", None)
    if state_in_arg is not None:
        state_in_path = Path(state_in_arg)
        if not state_in_path.is_file():
            raise AssetNotFoundError(
                f"Scheduler state file not found: {state_in_path}",
                agent_fix_hint="Pass an existing scheduler state JSON or omit --state-in.",
            )
        state_dict = json.loads(state_in_path.read_text(encoding="utf-8"))
        scheduler.load_state_dict(state_dict)

    r5_boost = getattr(args, "r5_boost", None)
    if r5_boost is not None:
        scheduler.apply_r5_boost(multiplier=float(r5_boost))

    rates_raw = getattr(args, "pass_rates", None)
    pass_rates: list[float] = []
    if rates_raw is not None and str(rates_raw).strip() != "":
        rates_str = str(rates_raw).strip()
        if rates_str.startswith("[") or rates_str.endswith(".json"):
            decoded = _load_json_arg(rates_str, "--pass-rates", required=True)
            if not isinstance(decoded, list):
                raise ContractValidationError(
                    "--pass-rates JSON must be a list of floats in [0.0, 1.0].",
                    agent_fix_hint="Pass comma-separated floats like 0.5,0.8 or JSON [0.5, 0.8].",
                )
            pass_rates = [float(x) for x in decoded]
        else:
            try:
                pass_rates = [float(tok.strip()) for tok in rates_str.split(",") if tok.strip()]
            except ValueError as exc:
                raise ContractValidationError(
                    f"Invalid --pass-rates value: {exc}",
                    agent_fix_hint="Pass comma-separated floats in [0.0, 1.0], e.g. 0.6,0.85.",
                ) from exc

    step_start = int(getattr(args, "step_start", scheduler.step_count))
    history: list[dict[str, Any]] = []
    for idx, rate in enumerate(pass_rates):
        weights = scheduler.update(layer0_pass_rate=rate, step=step_start + idx)
        history.append(
            {
                "step": step_start + idx,
                "layer0_pass_rate": rate,
                "phase": scheduler.current_phase.value,
                "weights": weights,
            }
        )

    current_weights = scheduler.get_weights()
    state_out_arg = getattr(args, "state_out", None)
    if state_out_arg is not None:
        out_p = Path(state_out_arg)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(scheduler.state_dict(), indent=2),
            encoding="utf-8",
        )

    return {
        "phase": scheduler.current_phase.value,
        "weights": current_weights,
        "smoothed_pass_rate": round(scheduler.smoothed_pass_rate, 6),
        "step_count": scheduler.step_count,
        "history": history,
    }


def register_rl_subparser(
    subparsers: argparse._SubParsersAction,  # type: ignore[type-arg]
    json_parent: argparse.ArgumentParser | None = None,
) -> argparse.ArgumentParser:
    """Register the ``rl`` subcommand tree (5 subcommands)."""
    parents = [json_parent] if json_parent is not None else []
    rl_parser = subparsers.add_parser(
        "rl",
        help="RL-augmented LoRA reward, pair construction, Flow-GRPO & curriculum commands",
        parents=parents,
    )
    rl_sub = rl_parser.add_subparsers(dest="rl_command")

    eval_p = rl_sub.add_parser(
        "eval-reward",
        help="Evaluate 4-layer lexicographic CompositeRewardModel on a candidate JSON",
        parents=parents,
    )
    eval_p.add_argument("--sample-json", required=True, help="Candidate JSON string or path")
    eval_p.add_argument("--reference-json", default=None, help="Optional reference JSON/path")
    eval_p.add_argument("--weights", default=None, help="Optional 4-axis weight JSON/path")
    eval_p.add_argument(
        "--mode",
        choices=["hard_veto", "grpo_shaped"],
        default="grpo_shaped",
        help="Layer-0 aggregation mode (default: grpo_shaped)",
    )

    local_p = rl_sub.add_parser(
        "construct-local",
        help="Construct spatially localized DPO preference pair arrays",
        parents=parents,
    )
    local_p.add_argument(
        "--strategy",
        choices=["procedural_artifact", "procedural", "model_inpaint"],
        default="procedural_artifact",
        help="Corruption backend strategy (default: procedural_artifact)",
    )
    local_p.add_argument("--video", default=None, help="Optional input .npy video array")
    local_p.add_argument("--num-frames", type=int, default=5, help="Synthetic frame count")
    local_p.add_argument("--height", type=int, default=32, help="Synthetic height")
    local_p.add_argument("--width", type=int, default=32, help="Synthetic width")
    local_p.add_argument("--num-regions", type=int, default=2, help="Number of ROI regions")
    local_p.add_argument("--seed", type=int, default=42, help="Random seed")
    local_p.add_argument("--sample-id", default="local_dpo_0000", help="Output sample ID")
    local_p.add_argument("--prompt", default="localized geometry refinement", help="Prompt text")
    local_p.add_argument("--output", default=None, help="Optional output directory for .npy arrays")

    grpo_p = rl_sub.add_parser(
        "train-grpo",
        help="Run decoupled 3-phase Flow-GRPO online LoRA training",
        parents=parents,
    )
    grpo_p.add_argument("--config", default="{}", help="JSON config string or file path")
    grpo_p.add_argument("--steps", type=int, default=2, help="Number of GRPO optimization steps")
    grpo_p.add_argument("--base-model", default=None, help="Pretrained base DiT checkpoint path")
    grpo_p.add_argument(
        "--mock-backbone",
        action="store_true",
        default=False,
        help="Explicitly allow synthetic mock DiT backbone for CPU verification",
    )
    grpo_p.add_argument("--output", default="output/rl_grpo", help="Output weights directory")

    mine_p = rl_sub.add_parser(
        "mine-pairs",
        help="Mine valid/invalid chosen-rejected pairs from multi-seed rollout groups",
        parents=parents,
    )
    mine_p.add_argument("--groups-json", required=True, help="Rollout groups JSON string or path")
    mine_p.add_argument("--golden-json", default=None, help="Optional golden anchor pairs JSON/path")
    mine_p.add_argument("--category", default="motion", help="LoRA category")
    mine_p.add_argument("--min-margin", type=float, default=0.05, help="Minimum reward margin")
    mine_p.add_argument("--min-golden-ratio", type=float, default=0.20, help="Min R2 golden ratio")
    mine_p.add_argument("--output", default=None, help="Optional JSONL output file path")

    sched_p = rl_sub.add_parser(
        "schedule",
        help="Advance or inspect 4-axis self-paced reward curriculum scheduler",
        parents=parents,
    )
    sched_p.add_argument(
        "--pass-rates",
        default="",
        help="Comma-separated L0 pass rates or JSON list/file path",
    )
    sched_p.add_argument("--state-in", default=None, help="Optional input scheduler state JSON")
    sched_p.add_argument("--state-out", default=None, help="Optional output scheduler state JSON")
    sched_p.add_argument("--r5-boost", type=float, default=None, help="Optional R5 L0+L2 multiplier")
    sched_p.add_argument("--step-start", type=int, default=0, help="Starting step index")

    return cast(argparse.ArgumentParser, rl_parser)


def dispatch_rl(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: Any,
    rl_parser: argparse.ArgumentParser,
) -> int:
    """Dispatch ``synapse rl <sub-command>``."""
    rl_cmd = getattr(parsed, "rl_command", None)
    handlers = {
        "eval-reward": _cmd_rl_eval_reward,
        "construct-local": _cmd_rl_construct_local,
        "train-grpo": _cmd_rl_train_grpo,
        "mine-pairs": _cmd_rl_mine_pairs,
        "schedule": _cmd_rl_schedule,
    }
    handler = handlers.get(str(rl_cmd or ""))
    if handler is not None:
        return _run_with_json_mode(handler, parsed, json_mode, trace_ctx)

    if json_mode:
        err = SynapseError(
            "Missing rl sub-command (train-grpo|mine-pairs|construct-local|eval-reward|schedule)",
            ExitCode.CONTRACT_ERROR,
            "Use 'synapse rl <sub-command> --help'.",
        )
        json.dump(err.to_json_dict(trace_ctx.trace_id), sys.stdout, default=str)
        print()
        return int(err.exit_code)
    rl_parser.print_help()
    return int(ExitCode.CONTRACT_ERROR)
