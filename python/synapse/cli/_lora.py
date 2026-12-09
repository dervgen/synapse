"""LoRA subcommand handlers: prepare-data, train, eval, merge."""

from __future__ import annotations

from typing import cast

from synapse.cli.common import (
    Any,
    AssetNotFoundError,
    ContractValidationError,
    ExitCode,
    Path,
    QualityGateError,
    SynapseError,
    _run_with_json_mode,
    argparse,
    json,
    sys,
)

_PREP_SIDECAR_SUFFIXES: tuple[str, ...] = (
    ".fgpp.npy",
    ".fgpp_cond.npy",
    ".camera.npy",
    ".cameras.npy",
)


def _is_prep_video_npy(path: Path) -> bool:
    name_lower = path.name.lower()
    return name_lower.endswith(".npy") and not any(
        name_lower.endswith(suf) for suf in _PREP_SIDECAR_SUFFIXES
    )


def _cmd_lora_prepare_data(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Prepare training data for LoRA fine-tuning.

    Scans ``--input`` directory for video frame ``.npy`` files and optional
    caption ``.txt``, FGPP condition, and camera matrix sidecars, then
    pre-encodes them into WebDataset ``.tar`` shards in ``--output``.
    Defaults to real ``WanCausalVAEEncoder`` + ``UMT5TextEncoder`` (failing
    closed with ExitCode 30 when weights/deps are missing) unless
    ``--mock-encoder`` is explicitly supplied.
    """
    input_dir = Path(getattr(args, "input", "."))
    output_dir = Path(getattr(args, "output", "."))

    if not input_dir.is_dir():
        raise AssetNotFoundError(
            f"Input directory not found: {input_dir}",
            agent_fix_hint="Provide a valid --input directory containing .npy video frame files.",
        )

    raw_num_frames = getattr(args, "num_frames", None)
    target_num_frames: int | None = None
    if raw_num_frames is not None:
        target_num_frames = int(raw_num_frames)
        if target_num_frames < 1:
            raise ContractValidationError(
                f"--num-frames must be >= 1, got {target_num_frames}.",
                agent_fix_hint="Pass a positive integer to --num-frames.",
            )

    import numpy as np

    from synapse.training.feature_store import (
        FeatureStoreBuilder,
        LatentEncoderProtocol,
        LinearProjectionEncoder,
        LinearProjectionTextEncoder,
        TextEncoderProtocol,
        UMT5TextEncoder,
        WanCausalVAEEncoder,
        format_structured_caption,
    )

    sample_files = sorted(p for p in input_dir.glob("*.npy") if _is_prep_video_npy(p))
    if not sample_files:
        raise AssetNotFoundError(
            f"No .npy sample files found in {input_dir}",
            agent_fix_hint="Ensure --input contains .npy video frame files of shape (T, H, W, 3) uint8.",
        )

    use_mock_encoder = bool(getattr(args, "mock_encoder", False))
    enc: LatentEncoderProtocol
    txt_enc: TextEncoderProtocol
    if use_mock_encoder:
        enc = LinearProjectionEncoder()
        txt_enc = LinearProjectionTextEncoder()
        encoder_kind = "mock"
    else:
        base_model = getattr(args, "base_model", None)
        vae_path = getattr(args, "vae_model", None) or base_model
        t5_path = getattr(args, "text_encoder_model", None) or base_model
        wan_enc = WanCausalVAEEncoder(model_path=vae_path)
        t5_enc = UMT5TextEncoder(model_path=t5_path)
        wan_enc.ensure_loaded()
        t5_enc.ensure_loaded()
        enc = wan_enc
        txt_enc = t5_enc
        encoder_kind = "wan_vae_umt5"

    commercial_only = not bool(getattr(args, "allow_non_commercial", False))
    default_license_spdx = getattr(args, "license_spdx", None)
    default_source_model_id = getattr(args, "source_model_id", None)

    builder = FeatureStoreBuilder(enc, txt_enc, commercial_only=commercial_only)

    fgpp_dir_arg = getattr(args, "fgpp_dir", None)
    camera_dir_arg = getattr(args, "camera_dir", None)
    fgpp_dir_path = Path(fgpp_dir_arg) if fgpp_dir_arg else None
    camera_dir_path = Path(camera_dir_arg) if camera_dir_arg else None

    fgpp_cond_count = 0
    camera_matrices_count = 0

    for i, npy_path in enumerate(sample_files):
        video_frames = np.asarray(np.load(str(npy_path), allow_pickle=False))
        caption_path = npy_path.with_suffix(".txt")
        if caption_path.is_file():
            caption = caption_path.read_text(encoding="utf-8").strip()
        else:
            caption = format_structured_caption(
                trigger_token="sks",
                subject_desc=npy_path.stem,
                lighting_env="studio",
                camera_motion="static",
                art_style_tag="photorealistic",
            )

        fgpp_cond: np.ndarray | None = None
        for suf in (".fgpp_cond.npy", ".fgpp.npy"):
            cand = npy_path.with_name(f"{npy_path.stem}{suf}")
            if cand.is_file():
                fgpp_cond = np.asarray(np.load(str(cand), allow_pickle=False))
                break
        if fgpp_cond is None and fgpp_dir_path is not None:
            for cand_name in (f"{npy_path.stem}.npy", f"{npy_path.stem}.fgpp_cond.npy"):
                cand = fgpp_dir_path / cand_name
                if cand.is_file():
                    fgpp_cond = np.asarray(np.load(str(cand), allow_pickle=False))
                    break

        camera_matrices: np.ndarray | None = None
        for suf in (".camera.npy", ".cameras.npy"):
            cand = npy_path.with_name(f"{npy_path.stem}{suf}")
            if cand.is_file():
                camera_matrices = np.asarray(np.load(str(cand), allow_pickle=False))
                break
        if camera_matrices is None and camera_dir_path is not None:
            for cand_name in (f"{npy_path.stem}.npy", f"{npy_path.stem}.camera.npy"):
                cand = camera_dir_path / cand_name
                if cand.is_file():
                    camera_matrices = np.asarray(np.load(str(cand), allow_pickle=False))
                    break

        if target_num_frames is not None:
            if video_frames.ndim >= 1 and video_frames.shape[0] > target_num_frames:
                video_frames = video_frames[:target_num_frames]
            if fgpp_cond is not None and fgpp_cond.ndim == 4:
                if (
                    FeatureStoreBuilder._is_wan_control_layout(fgpp_cond)
                    and fgpp_cond.shape[1] > target_num_frames
                ):
                    fgpp_cond = fgpp_cond[:, :target_num_frames]
                elif fgpp_cond.shape[0] > target_num_frames:
                    fgpp_cond = fgpp_cond[:target_num_frames]
            if (
                camera_matrices is not None
                and camera_matrices.ndim == 3
                and camera_matrices.shape[0] > target_num_frames
            ):
                camera_matrices = camera_matrices[:target_num_frames]

        sample_spdx = default_license_spdx
        sample_source_model = default_source_model_id
        meta_path = npy_path.with_name(f"{npy_path.stem}.meta.json")
        if meta_path.is_file():
            meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta_obj, dict):
                if meta_obj.get("license_spdx") is not None:
                    sample_spdx = meta_obj["license_spdx"]
                if meta_obj.get("source_model_id") is not None:
                    sample_source_model = meta_obj["source_model_id"]

        if fgpp_cond is not None:
            fgpp_cond_count += 1
        if camera_matrices is not None:
            camera_matrices_count += 1

        builder.add_sample(
            sample_id=f"sample_{i:04d}",
            video_frames=video_frames,
            caption=caption,
            fgpp_cond=fgpp_cond,
            camera_matrices=camera_matrices,
            license_spdx=str(sample_spdx) if sample_spdx is not None else None,
            source_model_id=str(sample_source_model) if sample_source_model is not None else None,
        )

    shard_paths = builder.build_shards(output_dir)

    return {
        "shards": [str(p) for p in shard_paths],
        "total_samples": len(sample_files),
        "rejected_samples": builder.rejected_count,
        "encoder_kind": encoder_kind,
        "mock_encoder": use_mock_encoder,
        "num_frames": target_num_frames,
        "fgpp_cond_count": fgpp_cond_count,
        "camera_matrices_count": camera_matrices_count,
        "output_dir": str(output_dir),
    }


def _load_jev_items_from_path(
    dataset_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load JEV Stage-A/B training items and optional preference pairs from JSON or JSONL."""
    target_file: Path | None = None
    if dataset_path.is_file():
        target_file = dataset_path
    elif dataset_path.is_dir():
        for name in ("jev_train.json", "jev_train.jsonl", "train.json", "train.jsonl"):
            cand = dataset_path / name
            if cand.is_file():
                target_file = cand
                break
        if target_file is None:
            json_files = sorted(
                list(dataset_path.glob("*.json")) + list(dataset_path.glob("*.jsonl"))
            )
            if json_files:
                target_file = json_files[0]

    if target_file is None or not target_file.is_file():
        raise AssetNotFoundError(
            f"No JEV training dataset (.json/.jsonl) found at '{dataset_path}'.",
            agent_fix_hint=(
                "Provide --shards-dir pointing to a JSON/JSONL file (or directory containing "
                "jev_train.json), or pass --mock-backbone for CPU smoke training."
            ),
        )

    raw_text = target_file.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise ContractValidationError(
            f"JEV training dataset file '{target_file}' is empty.",
            agent_fix_hint="Populate the dataset file with at least one JevTrainBatchItem.",
        )

    if target_file.suffix.lower() == ".jsonl":
        items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        return items, []

    decoded = json.loads(raw_text)
    if isinstance(decoded, list):
        return decoded, []
    if isinstance(decoded, dict):
        items = decoded.get("train_items", [])
        pairs = decoded.get("preference_pairs", [])
        if not isinstance(items, list) or not isinstance(pairs, list):
            raise ContractValidationError(
                f"JEV dataset JSON '{target_file}' must have list 'train_items' and 'preference_pairs'.",
                agent_fix_hint="Format JSON as {'train_items': [...], 'preference_pairs': [...]}.",
            )
        return items, pairs
    raise ContractValidationError(
        f"Unsupported JEV dataset JSON structure in '{target_file}'.",
        agent_fix_hint="Provide a JSON list of training items or object with 'train_items'.",
    )


def _run_c_jev_track(args: argparse.Namespace) -> dict[str, Any]:
    """Instantiate and execute ``JevTwoStageTrainer`` for ``--track c_jev``."""
    from synapse.training._license_guard import assert_commercial_training_license
    from synapse.training.jev_trainer import (
        JevPreferenceBatchItem,
        JevTrainBatchItem,
        JevTrainConfig,
        JevTwoStageTrainer,
    )

    config_str = getattr(args, "config", "{}")
    try:
        config_dict = json.loads(config_str) if config_str else {}
    except json.JSONDecodeError as exc:
        raise ContractValidationError(
            f"Invalid JSON passed to --config for --track c_jev: {exc}",
            agent_fix_hint='Pass valid JSON, e.g. \'{"stage_a_epochs": 2, "stage_b_epochs": 2}\'.',
        ) from exc

    if not isinstance(config_dict, dict):
        raise ContractValidationError(
            "--config must be a JSON object for --track c_jev.",
            agent_fix_hint="Pass a JSON object string to --config.",
        )

    commercial_only = bool(config_dict.get("commercial_only", True))
    assert_commercial_training_license(
        license_spdx=config_dict.get("license_spdx"),
        source_model_id=config_dict.get("source_model_id"),
        commercial_only=commercial_only,
        require_license_metadata=False,
        context="cli.lora.train(track=c_jev)",
    )

    cfg_field_names = set(JevTrainConfig.model_fields.keys())
    jev_cfg_kwargs = {k: v for k, v in config_dict.items() if k in cfg_field_names}
    try:
        cfg = JevTrainConfig(**jev_cfg_kwargs)
    except Exception as exc:
        raise ContractValidationError(
            f"Invalid JevTrainConfig in --config: {exc}",
            agent_fix_hint="Check JevTrainConfig fields (stage_a_epochs, stage_b_epochs, lora_rank, etc.).",
        ) from exc

    raw_train_items: list[dict[str, Any]] = []
    raw_pref_pairs: list[dict[str, Any]] = []
    shards_dir_str = getattr(args, "shards_dir", None)
    use_mock_backbone = bool(getattr(args, "mock_backbone", False))

    if isinstance(config_dict.get("train_items"), list) and config_dict["train_items"]:
        raw_train_items = list(config_dict["train_items"])
        if isinstance(config_dict.get("preference_pairs"), list):
            raw_pref_pairs = list(config_dict["preference_pairs"])
    elif shards_dir_str:
        raw_train_items, raw_pref_pairs = _load_jev_items_from_path(Path(shards_dir_str))
    elif use_mock_backbone:
        raw_train_items = [
            {
                "sample_id": "jev_smoke_bad_0",
                "probe_id": "probe_topology",
                "features": [1.0, 0.8, 0.2, 0.9],
                "target_severity": 1.0,
                "anchor_ce_loss": 0.05,
                "license_spdx": "Apache-2.0",
            },
            {
                "sample_id": "jev_smoke_good_1",
                "probe_id": "probe_topology",
                "features": [-1.0, -0.7, -0.3, -0.8],
                "target_severity": 0.0,
                "anchor_ce_loss": 0.02,
                "license_spdx": "Apache-2.0",
            },
            {
                "sample_id": "jev_smoke_bad_2",
                "probe_id": "probe_silhouette",
                "features": [0.9, 0.6, 0.4, 0.7],
                "target_severity": 1.0,
                "anchor_ce_loss": 0.04,
                "license_spdx": "Apache-2.0",
            },
            {
                "sample_id": "jev_smoke_good_3",
                "probe_id": "probe_silhouette",
                "features": [-0.9, -0.6, -0.4, -0.7],
                "target_severity": 0.0,
                "anchor_ce_loss": 0.02,
                "license_spdx": "Apache-2.0",
            },
        ]
        raw_pref_pairs = [
            {
                "worse_features": [1.0, 0.8, 0.2, 0.9],
                "better_features": [-1.0, -0.7, -0.3, -0.8],
            }
        ]
    else:
        raise AssetNotFoundError(
            "Track 'c_jev' training requires --shards-dir (JEV dataset JSON/JSONL), "
            "'train_items' in --config, or explicit --mock-backbone for CPU smoke training.",
            agent_fix_hint=(
                "Provide --shards-dir <jev_train.json> or pass --mock-backbone to run "
                "JevTwoStageTrainer Stage A/B verification."
            ),
        )

    train_items: list[JevTrainBatchItem] = []
    for idx, raw_item in enumerate(raw_train_items):
        if not isinstance(raw_item, dict):
            raise ContractValidationError(
                f"JEV train_items[{idx}] must be a dict.",
                agent_fix_hint="Provide objects with sample_id, probe_id, features, target_severity.",
            )
        item_spdx = (
            raw_item.get("license_spdx")
            or raw_item.get("license_id")
            or config_dict.get("license_spdx")
        )
        item_src = (
            raw_item.get("source_model_id")
            or raw_item.get("provenance")
            or config_dict.get("source_model_id")
        )
        assert_commercial_training_license(
            license_spdx=item_spdx,
            source_model_id=item_src,
            commercial_only=commercial_only,
            require_license_metadata=bool(config_dict.get("require_license_metadata", False)),
            context=f"cli.lora.train(track=c_jev, item={idx})",
        )
        train_items.append(
            JevTrainBatchItem(
                sample_id=str(raw_item.get("sample_id", f"jev_{idx:04d}")),
                probe_id=str(raw_item.get("probe_id", "probe_default")),
                features=tuple(float(x) for x in raw_item.get("features", ())),
                target_severity=float(raw_item.get("target_severity", 0.0)),
                anchor_ce_loss=float(raw_item.get("anchor_ce_loss", 0.0)),
                provenance=str(item_src) if item_src is not None else None,
                license_id=str(item_spdx) if item_spdx is not None else None,
            )
        )

    pref_items: list[JevPreferenceBatchItem] = []
    for idx, raw_pair in enumerate(raw_pref_pairs):
        if not isinstance(raw_pair, dict):
            raise ContractValidationError(
                f"JEV preference_pairs[{idx}] must be a dict.",
                agent_fix_hint="Provide objects with worse_features and better_features.",
            )
        pref_items.append(
            JevPreferenceBatchItem(
                worse_features=tuple(float(x) for x in raw_pair.get("worse_features", ())),
                better_features=tuple(float(x) for x in raw_pair.get("better_features", ())),
            )
        )

    trainer = JevTwoStageTrainer(cfg)
    allow_linear = bool(getattr(args, "experimental_linear_baseline", False) or use_mock_backbone)
    train_res = trainer.train(
        train_items,
        pref_items,
        experimental_linear_baseline=allow_linear,
    )

    output_dir = Path(getattr(args, "output", "output/weights"))
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "jev_training_result.json"
    summary: dict[str, Any] = {
        "track": "c_jev",
        "model_id": train_res.model_id,
        "adapter_name": train_res.adapter_name,
        "lora_rank": train_res.lora_rank,
        "lora_alpha": train_res.lora_alpha,
        "max_new_tokens": train_res.max_new_tokens,
        "freeze_vision_tower": cfg.freeze_vision_tower,
        "target_modules": list(cfg.target_modules),
        "stage_a_losses": list(train_res.stage_a_losses),
        "stage_b_losses": list(train_res.stage_b_losses),
        "weights": list(train_res.weights),
        "bias": train_res.bias,
        "train_item_count": len(train_items),
        "preference_pair_count": len(pref_items),
        "mock_backbone": use_mock_backbone,
        "result_path": str(result_path),
        "output_dir": str(output_dir),
    }
    result_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def _cmd_lora_train(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run LoRA training from CLI config (or RFC 0105/0106 `--track` recipe)."""
    track = getattr(args, "track", None)
    if track == "c_jev":
        return _run_c_jev_track(args)
    if track is not None and str(track).strip() != "":
        from synapse.errors import NotImplementedStageError

        raise NotImplementedStageError(
            f"LoRA training track {track!r} is not implemented in CLI (only 'c_jev' is wired).",
            agent_fix_hint=(
                "Use '--track c_jev' for Jev VLM training or omit '--track' to pass a standard "
                "LoRA --config JSON."
            ),
        )

    from synapse.training.trainer import LoRATrainConfig

    config_str = getattr(args, "config", "{}")
    try:
        config_dict = json.loads(config_str)
    except json.JSONDecodeError as exc:
        raise ContractValidationError(
            f"Invalid JSON passed to --config: {exc}",
            agent_fix_hint=(
                "Pass a valid JSON object string to --config, e.g. "
                '\'{"category": "style", "rank": 8}\'.'
            ),
        ) from exc

    if not isinstance(config_dict, dict) or "category" not in config_dict:
        raise ContractValidationError(
            "LoRA train --config JSON must include explicit 'category'.",
            agent_fix_hint=(
                "Specify 'category' in --config (one of: style, "
                "identity, control, whitebox, motion)."
            ),
        )

    if bool(getattr(args, "auto_tune", False)):
        from synapse.training.bucketing import auto_tune_lora_config

        rec = auto_tune_lora_config(
            config_dict["category"],
            vram_gb=getattr(args, "vram_gb", None),
        )
        tuned = rec.to_config_dict()
        for key, val in tuned.items():
            config_dict.setdefault(key, val)
    if bool(getattr(args, "mask_aware", False)):
        config_dict["mask_aware"] = True
    if bool(getattr(args, "use_qlora", False)):
        config_dict["use_qlora"] = True
        config_dict.setdefault("quantization_bits", 4)

    cli_mode = getattr(args, "mode", None)
    if cli_mode is not None:
        mode_map = {
            "sft": "sft",
            "dpo": "dpo",
            "mdpo": "mdpo",
            "local-dpo": "local_dpo",
            "local_dpo": "local_dpo",
            "dense-dpo": "dense_dpo",
            "dense_dpo": "dense_dpo",
            "grpo": "grpo",
        }
        config_dict["loss_mode"] = mode_map.get(str(cli_mode), str(cli_mode))
    elif isinstance(config_dict.get("loss_mode"), str):
        config_dict["loss_mode"] = config_dict["loss_mode"].replace("-", "_")

    try:
        validated = LoRATrainConfig(**config_dict)
    except Exception as exc:
        raise ContractValidationError(
            f"LoRATrainConfig validation failed: {exc}",
            agent_fix_hint="Fix --config fields per LoRATrainConfig schema.",
        ) from exc

    # Production fail-closed guard: refuse to silently train a toy backbone unless
    # --base-model or explicit --mock-backbone is provided.
    base_model = getattr(args, "base_model", None)
    use_mock_backbone = bool(getattr(args, "mock_backbone", False))

    from synapse.training.backbone import (
        resolve_target_modules,
        resolve_training_backbone,
        run_lora_shard_training,
    )

    model, backbone_kind = resolve_training_backbone(
        base_model_path=base_model,
        mock_backbone=use_mock_backbone,
    )

    # Wire to StatelessLoRATrainer
    try:
        import torch
    except ImportError as err:
        from synapse.errors import BackendUnavailableError

        raise BackendUnavailableError(
            "PyTorch is required for 'synapse lora train'",
            agent_fix_hint="Install torch via 'pip install torch'.",
        ) from err

    from synapse.training.trainer import StatelessLoRATrainer

    # Read shards if provided
    shards_dir_str = getattr(args, "shards_dir", None)
    if backbone_kind == "real" and not shards_dir_str and validated.loss_mode != "grpo":
        raise AssetNotFoundError(
            "Real --base-model training requires --shards-dir with pre-encoded training shards.",
            agent_fix_hint="Run 'synapse lora prepare-data' first and pass --shards-dir <dir>.",
        )
    if shards_dir_str and not Path(shards_dir_str).is_dir():
        raise AssetNotFoundError(
            f"Shards directory not found: {shards_dir_str}",
            agent_fix_hint="Provide a valid --shards-dir created by 'synapse lora prepare-data'.",
        )

    output_dir = Path(getattr(args, "output", "output/weights"))
    output_dir.mkdir(parents=True, exist_ok=True)

    trainer = StatelessLoRATrainer(
        validated,
        commercial_only=bool(config_dict.get("commercial_only", True)),
        license_spdx=config_dict.get("license_spdx"),
        source_model_id=config_dict.get("source_model_id"),
    )

    explicit_targets = config_dict.get("target_modules")
    target_modules = resolve_target_modules(
        model,
        validated.category,
        explicit_targets=list(explicit_targets) if isinstance(explicit_targets, list) else None,
    )
    trainer.inject_lora(model, target_modules)
    trainer.freeze_backbone(model)

    steps_completed = 0
    skipped_steps = 0
    final_loss = 0.0

    if shards_dir_str and Path(shards_dir_str).is_dir() and validated.loss_mode != "grpo":
        shard_paths = sorted(Path(shards_dir_str).glob("shard-*.tar"))
        if not shard_paths:
            raise AssetNotFoundError(
                f"No shard-*.tar files found under {shards_dir_str}",
                agent_fix_hint="Run 'synapse lora prepare-data' first.",
            )
        steps_completed, final_loss = run_lora_shard_training(
            trainer, model, shard_paths, validated.max_steps
        )
        trainer.flush_gradients(model)
        weights_path = trainer.export_checkpoint(
            model,
            output_dir / "adapter_model.safetensors",
        )
    elif validated.loss_mode == "grpo":
        from synapse.rl.flow_grpo import run_flow_grpo_training

        grpo_out = run_flow_grpo_training(
            category=validated.category,
            rank=validated.rank,
            steps=validated.max_steps,
            group_size=max(2, int(config_dict.get("group_size", 2))),
            rollout_steps=max(2, int(config_dict.get("rollout_steps", 4))),
            clip_eps=float(config_dict.get("clip_eps", 0.2)),
            kl_coef=float(config_dict.get("kl_coef", 0.01)),
            lr=validated.lr_spatial,
            seed=int(config_dict.get("seed", 42)),
            enable_hacking_guard=bool(config_dict.get("enable_hacking_guard", True)),
            output_dir=output_dir,
            lora_config=validated,
            model=model,
            backbone_kind=backbone_kind,
            lora_trainer=trainer,
            allow_proxy_candidate=bool(config_dict.get("allow_proxy_candidate", False)),
        )
        steps_completed = int(grpo_out["steps_completed"])
        skipped_steps = int(grpo_out["skipped_steps"])
        final_loss = float(grpo_out["final_loss"])
        weights_path = Path(grpo_out["weights_path"])
    else:
        # Synthetic training loop when --mock-backbone is used without shards
        target_steps = min(validated.max_steps, 10)
        for step in range(target_steps):
            if validated.loss_mode == "sft":
                batch: dict[str, Any] = {
                    "latent": torch.randn(1, 64),
                    "noise": torch.randn(1, 64),
                }
            else:
                batch = {
                    "chosen": torch.randn(1, 64),
                    "rejected": torch.randn(1, 64),
                    "noise": torch.randn(1, 64),
                }
                if validated.loss_mode == "mdpo":
                    synth_mask = torch.zeros(1, 64)
                    synth_mask[:, :16] = 1.0  # 0.25 coverage inside R8 [0.01, 0.65]
                    batch["mask"] = synth_mask
                elif validated.loss_mode == "local_dpo":
                    r1 = torch.zeros(1, 64)
                    r1[:, :12] = 1.0
                    r2 = torch.zeros(1, 64)
                    r2[:, 12:24] = 1.0
                    batch["region_masks"] = [r1, r2]
                elif validated.loss_mode == "dense_dpo":
                    batch["segment_weights"] = torch.tensor([[1.0, 0.5, -1.0, 1.0]])
            result = trainer.train_step(model, batch, step)
            final_loss = result["loss"]
            steps_completed += 1
        trainer.flush_gradients(model)
        weights_path = trainer.export_checkpoint(
            model,
            output_dir / "adapter_model.safetensors",
        )

    return {
        "weights_path": str(weights_path),
        "steps_completed": steps_completed,
        "skipped_steps": skipped_steps,
        "final_loss": final_loss,
        "backbone_kind": backbone_kind,
        "mock_backbone": backbone_kind == "mock",
        "config": validated.model_dump(),
    }


def _cmd_lora_eval(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Evaluate a LoRA bundle against quality gates."""
    bundle_dir = Path(args.bundle)
    eval_path = bundle_dir / "evaluation_report.json"
    if not eval_path.is_file():
        raise AssetNotFoundError(
            f"evaluation_report.json not found in {bundle_dir}",
            agent_fix_hint=(
                "Run 'synapse lora train' first to create "
                "a complete bundle with evaluation_report.json."
            ),
        )

    report = json.loads(eval_path.read_text(encoding="utf-8"))
    passed = report.get("passed", False)
    waived = report.get("waived", False)

    if waived and not getattr(args, "allow_waived", False):
        raise QualityGateError(
            "LoRA bundle evaluation was waived (skip_bench=True); "
            "promotion rejected by fail-closed gate.",
            agent_fix_hint=(
                "Run full Synapse-Bench evaluation to populate "
                "bench_metrics before promoting LoRA weights."
            ),
        )

    if not passed:
        failures = report.get("failures", [])
        hint = report.get(
            "agent_fix_hint",
            "Review training hyperparameters.",
        )
        raise QualityGateError(
            "LoRA bundle failed quality gate: " + "; ".join(failures),
            agent_fix_hint=hint,
        )

    return {"passed": True, "waived": waived, "report": report}


def _cmd_lora_merge(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Merge one or more LoRA bundles via MultiLoRAManager orthogonal merge.

    Loads each bundle's ``adapter_model.safetensors``, validates manifests
    through ``MultiLoRAManager``, computes per-layer low-rank deltas, applies
    Gram-Schmidt orthogonalization across conflicting layers via
    ``MultiLoRAManager.orthogonalize_conflicting_loras``, factors merged
    deltas back into LoRA A/B weights via truncated SVD, and packages the
    merged bundle.
    """
    import hashlib
    import tempfile

    import numpy as np

    raw_bundles = args.bundle
    bundle_dirs = (
        [Path(b) for b in raw_bundles]
        if isinstance(raw_bundles, (list, tuple))
        else [Path(raw_bundles)]
    )
    output_dir = Path(args.output)
    raw_scales = getattr(args, "scales", None)
    if raw_scales:
        scales = [float(s) for s in raw_scales]
        if len(scales) != len(bundle_dirs):
            raise ContractValidationError(
                f"Number of --scales ({len(scales)}) must match --bundle count ({len(bundle_dirs)}).",
                agent_fix_hint="Supply one scale per --bundle or omit --scales.",
            )
    else:
        scales = [1.0] * len(bundle_dirs)

    from synapse.adapters.lora.manager import MultiLoRAManager
    from synapse.adapters.lora.manifest import LoRAManifest

    manifests_with_scales: list[tuple[LoRAManifest, float]] = []
    bundle_tensors: list[tuple[dict[str, np.ndarray], LoRAManifest, float]] = []

    try:
        from safetensors.numpy import load_file, save_file
    except ImportError as exc:
        from synapse.errors import BackendUnavailableError

        raise BackendUnavailableError(
            "safetensors is required for 'synapse lora merge'",
            agent_fix_hint="Install safetensors via 'pip install safetensors'.",
        ) from exc

    for bundle_dir, scale in zip(bundle_dirs, scales, strict=True):
        weights_path = bundle_dir / "adapter_model.safetensors"
        if not weights_path.is_file():
            raise AssetNotFoundError(
                f"adapter_model.safetensors not found in {bundle_dir}",
                agent_fix_hint="Ensure every --bundle directory contains trained LoRA weights.",
            )
        manifest_path = bundle_dir / "lora_manifest.json"
        if manifest_path.is_file():
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            category = manifest_data.get("category", "style")
            rank = int(manifest_data.get("rank", 8))
            alpha = float(manifest_data.get("alpha", 1.0))
            target_modules = manifest_data.get("target_modules")
        else:
            category = "style"
            rank = 8
            alpha = 1.0
            target_modules = None

        sha256 = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        manifest = LoRAManifest(
            name=bundle_dir.name or "lora_bundle",
            category=category,
            rank=rank,
            alpha=alpha,
            adapter_path=str(weights_path.relative_to(bundle_dir)),
            adapter_sha256=sha256,
            target_modules=target_modules
            or ["blocks.*.cross_attn.to_k", "blocks.*.cross_attn.to_v", "blocks.*.ffn.*"],
        )
        manifests_with_scales.append((manifest, scale))
        tensors = {
            k: np.asarray(v, dtype=np.float32) for k, v in load_file(str(weights_path)).items()
        }
        bundle_tensors.append((tensors, manifest, scale))

    manager = MultiLoRAManager(lora_bundles=manifests_with_scales)

    # Collect per-layer full deltas delta = scale * (alpha / rank) * (B @ A)
    layer_deltas: dict[str, list[np.ndarray]] = {}
    for tensors, manifest, scale in bundle_tensors:
        prefixes: set[str] = set()
        for k in tensors:
            if k.endswith(".lora_A.weight"):
                prefixes.add(k[: -len(".lora_A.weight")])
            elif k.endswith(".lora_A"):
                prefixes.add(k[: -len(".lora_A")])
        scaling = float(scale) * (float(manifest.alpha) / float(manifest.rank))
        for prefix in sorted(prefixes):
            mat_a = tensors.get(f"{prefix}.lora_A.weight")
            if mat_a is None:
                mat_a = tensors.get(f"{prefix}.lora_A")
            mat_b = tensors.get(f"{prefix}.lora_B.weight")
            if mat_b is None:
                mat_b = tensors.get(f"{prefix}.lora_B")
            if mat_a is None or mat_b is None:
                continue
            delta = (mat_b.astype(np.float64) @ mat_a.astype(np.float64)) * scaling
            layer_deltas.setdefault(prefix, []).append(delta)

    if not layer_deltas:
        raise ContractValidationError(
            "No valid LoRA A/B weight pairs found across provided bundles.",
            agent_fix_hint="Verify adapter_model.safetensors contains *.lora_A.weight and *.lora_B.weight keys.",
        )

    # Orthogonalize conflicting deltas across bundles and re-factor via truncated SVD
    merged_rank = max(m.rank for m, _ in manifests_with_scales)
    merged_alpha = float(merged_rank)
    merged_tensors: dict[str, np.ndarray] = {}
    orthogonalized_pairs = 0

    for prefix, deltas in layer_deltas.items():
        if len(deltas) >= 2:
            for i in range(len(deltas)):
                for j in range(i + 1, len(deltas)):
                    deltas[j] = manager.orthogonalize_conflicting_loras(deltas[i], deltas[j])
                    orthogonalized_pairs += 1
        combined = np.sum(deltas, axis=0)
        u, s, vt = np.linalg.svd(combined, full_matrices=False)
        r_eff = min(merged_rank, len(s))
        out_dim, in_dim = combined.shape
        mat_b_out = np.zeros((out_dim, merged_rank), dtype=np.float32)
        mat_a_out = np.zeros((merged_rank, in_dim), dtype=np.float32)
        sqrt_s = np.sqrt(np.maximum(s[:r_eff], 0.0))
        mat_b_out[:, :r_eff] = (u[:, :r_eff] * sqrt_s[None, :]).astype(np.float32)
        mat_a_out[:r_eff, :] = (sqrt_s[:, None] * vt[:r_eff, :]).astype(np.float32)
        merged_tensors[f"{prefix}.lora_A.weight"] = mat_a_out
        merged_tensors[f"{prefix}.lora_B.weight"] = mat_b_out

    primary_manifest = manifests_with_scales[0][0]
    merged_targets = sorted(layer_deltas.keys())

    from synapse.training.packager import package_and_gate_lora_bundle

    with tempfile.TemporaryDirectory() as tmpdir:
        merged_weights_tmp = Path(tmpdir) / "adapter_model.safetensors"
        save_file(merged_tensors, str(merged_weights_tmp))
        result = package_and_gate_lora_bundle(
            weights_path=merged_weights_tmp,
            output_dir=output_dir,
            category=primary_manifest.category,
            rank=merged_rank,
            alpha=merged_alpha,
            target_modules=merged_targets,
            skip_bench=True,
        )

    result["merge_method"] = "MultiLoRAManager.orthogonal"
    result["bundles_merged"] = len(bundle_dirs)
    result["orthogonalized_pairs"] = orthogonalized_pairs
    result["merged_layers"] = len(layer_deltas)

    return result


def register_lora_subparser(
    subparsers: argparse._SubParsersAction,  # type: ignore[type-arg]
    json_parent: argparse.ArgumentParser | None = None,
) -> argparse.ArgumentParser:
    """Register the ``lora`` subcommand tree."""
    parents = [json_parent] if json_parent is not None else []
    lora_parser = subparsers.add_parser(
        "lora",
        help="LoRA fine-tuning pipeline operations",
        parents=parents,
    )
    lora_sub = lora_parser.add_subparsers(dest="lora_command")

    lora_prep = lora_sub.add_parser(
        "prepare-data",
        help="Prepare training data for LoRA fine-tuning",
        parents=parents,
    )
    lora_prep.add_argument(
        "--input",
        default=".",
        help="Input data directory",
    )
    lora_prep.add_argument(
        "--output",
        default=".",
        help="Output directory for prepared data",
    )
    lora_prep.add_argument(
        "--vae-model",
        default=None,
        help="Local path to Wan 2.1 Causal VAE checkpoint (AutoencoderKLWan)",
    )
    lora_prep.add_argument(
        "--text-encoder-model",
        default=None,
        help="Local path to UMT5-XXL text encoder / tokenizer checkpoint",
    )
    lora_prep.add_argument(
        "--base-model",
        default=None,
        help="Shared local Wan 2.1 model directory containing vae/ and text_encoder/",
    )
    lora_prep.add_argument(
        "--mock-encoder",
        action="store_true",
        default=False,
        help="Explicitly allow deterministic LinearProjection mock encoders for CPU testing",
    )
    lora_prep.add_argument(
        "--num-frames",
        type=int,
        default=None,
        help="Optional max frame count per sample (trims video, FGPP, and camera arrays)",
    )
    lora_prep.add_argument(
        "--fgpp-dir",
        default=None,
        help="Optional directory of matching <stem>.npy FGPP condition tensors",
    )
    lora_prep.add_argument(
        "--camera-dir",
        default=None,
        help="Optional directory of matching <stem>.npy [T, 4, 4] camera matrices",
    )
    lora_prep.add_argument(
        "--license-spdx",
        default=None,
        help="Optional SPDX license tag validated by commercial license guard",
    )
    lora_prep.add_argument(
        "--source-model-id",
        default=None,
        help="Optional upstream source model ID validated by commercial license guard",
    )
    lora_prep.add_argument(
        "--allow-non-commercial",
        action="store_true",
        default=False,
        help="Opt out of strict commercial SPDX/model guard (research-only)",
    )

    lora_train = lora_sub.add_parser(
        "train",
        help="Run LoRA training from config",
        parents=parents,
    )
    lora_train.add_argument(
        "--config",
        default="{}",
        help="JSON training configuration string",
    )
    lora_train.add_argument(
        "--shards-dir",
        default=None,
        help="Directory containing pre-encoded .tar shards from prepare-data",
    )
    lora_train.add_argument(
        "--output",
        default="output/weights",
        help="Output directory for trained weights",
    )
    lora_train.add_argument(
        "--base-model",
        default=None,
        help="Path to pretrained base DiT model checkpoint",
    )
    lora_train.add_argument(
        "--mock-backbone",
        action="store_true",
        default=False,
        help="Explicitly allow synthetic 4-block mock DiT backbone for testing",
    )
    lora_train.add_argument(
        "--auto-tune",
        action="store_true",
        default=False,
        help="Auto-tune LoRA rank (32-64), LR schedule, and QLoRA from VRAM budget",
    )
    lora_train.add_argument(
        "--vram-gb",
        type=float,
        default=None,
        help="Override GPU VRAM budget in GiB for --auto-tune decisions",
    )
    lora_train.add_argument(
        "--mask-aware",
        action="store_true",
        default=False,
        help="Enable foreground mask-aware flow-matching loss weighting",
    )
    lora_train.add_argument(
        "--use-qlora",
        action="store_true",
        default=False,
        help="Enable 4-bit NF4 QLoRA frozen base weight quantization",
    )
    lora_train.add_argument(
        "--mode",
        choices=[
            "sft",
            "dpo",
            "mdpo",
            "local-dpo",
            "dense-dpo",
            "local_dpo",
            "dense_dpo",
            "grpo",
        ],
        default=None,
        help="Training objective mode (overrides --config loss_mode)",
    )
    lora_train.add_argument(
        "--track",
        choices=["a1", "a2", "b", "c_jev", "r", "u"],
        default=None,
        help="RFC 0105 / 0106 QuadForge & Visual-JEV QLoRA track selector",
    )
    lora_train.add_argument(
        "--experimental-linear-baseline",
        action="store_true",
        default=False,
        help="Explicit opt-in for experimental feature-space linear baseline tracks (offline prototyping only)",
    )

    lora_eval = lora_sub.add_parser(
        "eval",
        help="Evaluate a LoRA bundle against quality gates",
        parents=parents,
    )
    lora_eval.add_argument(
        "--bundle",
        required=True,
        help="Path to LoRA bundle directory",
    )
    lora_eval.add_argument(
        "--allow-waived",
        action="store_true",
        default=False,
        help="Allow waived quality gates to pass (exit 0 instead of 40)",
    )

    lora_merge = lora_sub.add_parser(
        "merge",
        help="Merge LoRA weights into base model",
        parents=parents,
    )
    lora_merge.add_argument(
        "--bundle",
        nargs="+",
        required=True,
        help="One or more paths to LoRA bundle directories",
    )
    lora_merge.add_argument(
        "--scales",
        nargs="+",
        type=float,
        default=None,
        help="Optional per-bundle merge scales matching --bundle count",
    )
    lora_merge.add_argument(
        "--output",
        required=True,
        help="Output directory for merged model",
    )
    return cast(argparse.ArgumentParser, lora_parser)


def dispatch_lora(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: Any,
    lora_parser: argparse.ArgumentParser,
) -> int:
    """Dispatch ``synapse lora <sub-command>``."""
    lora_cmd = getattr(parsed, "lora_command", None)
    if lora_cmd == "prepare-data":
        return _run_with_json_mode(
            _cmd_lora_prepare_data,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif lora_cmd == "train":
        return _run_with_json_mode(
            _cmd_lora_train,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif lora_cmd == "eval":
        return _run_with_json_mode(
            _cmd_lora_eval,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif lora_cmd == "merge":
        return _run_with_json_mode(
            _cmd_lora_merge,
            parsed,
            json_mode,
            trace_ctx,
        )
    else:
        if json_mode:
            err = SynapseError(
                "Missing lora sub-command (prepare-data|train|eval|merge)",
                ExitCode.CONTRACT_ERROR,
                "Use 'synapse lora <sub-command> --help'.",
            )
            json.dump(
                err.to_json_dict(trace_ctx.trace_id),
                sys.stdout,
                default=str,
            )
            print()
            return int(err.exit_code)
        lora_parser.print_help()
        return int(ExitCode.CONTRACT_ERROR)
