"""Training pipeline stage handlers (lora_preencode, lora_train, lora_package)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import (
    ContractValidationError,
    QualityGateError,
)
from synapse.pipeline.bundle_worker import (
    BundleManifest,
    register_stage,
)
from synapse.pipeline.sandbox import resolve_stage_output_path
from synapse.training.backbone import (
    resolve_target_modules,
    resolve_training_backbone,
    run_lora_shard_training,
)
from synapse.training.feature_store import (
    FeatureStoreBuilder,
    LinearProjectionEncoder,
    LinearProjectionTextEncoder,
    format_structured_caption,
)
from synapse.training.packager import package_and_gate_lora_bundle
from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer


@register_stage("lora_preencode")
def handle_lora_preencode(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Pre-encode FGPP + video frames into feature shards."""
    params = dict(manifest.params)
    int(params.get("num_frames", 17))

    output_dir = resolve_stage_output_path(
        manifest,
        "shards_dir",
        Path("output") / "shards",
    )

    # Load real dataset — no synthetic fallback
    dataset_dir_str = manifest.inputs.get("dataset_dir", "")
    if not dataset_dir_str or not Path(dataset_dir_str).is_dir():
        from synapse.errors import AssetNotFoundError

        raise AssetNotFoundError(
            f"Dataset directory not found: {dataset_dir_str!r}",
            agent_fix_hint=(
                "Provide manifest.inputs['dataset_dir'] pointing to "
                "a directory containing video frame .npy files and "
                "caption .txt files."
            ),
        )

    dataset_dir = Path(dataset_dir_str)
    enc = LinearProjectionEncoder()
    txt_enc = LinearProjectionTextEncoder()
    builder = FeatureStoreBuilder(enc, txt_enc)

    # Each .npy file in the dataset directory is a sample
    sample_files = sorted(dataset_dir.glob("*.npy"))
    if not sample_files:
        from synapse.errors import AssetNotFoundError

        raise AssetNotFoundError(
            f"No .npy sample files found in {dataset_dir}",
            agent_fix_hint=(
                "Ensure dataset_dir contains .npy video frame files of shape (T, H, W, 3) uint8."
            ),
        )

    for i, npy_path in enumerate(sample_files):
        video_frames = np.load(str(npy_path))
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
        builder.add_sample(
            sample_id=f"sample_{i:04d}",
            video_frames=video_frames,
            caption=caption,
        )

    # Fail-closed: 0 accepted samples → exit 40
    accepted = len(sample_files) - builder.rejected_count
    if accepted == 0:
        raise QualityGateError(
            f"All {len(sample_files)} samples rejected by ingestion gates; "
            "0 samples passed. Fail-closed (exit 40).",
            agent_fix_hint=(
                "Review input video quality, FGPP conditions, and camera matrices. "
                "At least one sample must pass all 5 ingestion gates."
            ),
        )

    builder.build_shards(output_dir)

    return {
        "output_paths": {
            "shards_dir": str(output_dir),
        },
        "accepted_samples": accepted,
        "rejected_samples": builder.rejected_count,
    }


@register_stage("lora_train")
def handle_lora_train(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Execute a LoRA training run from a job bundle manifest.

    Wires ``FeatureStoreBuilder`` shards → ``StatelessLoRATrainer`` →
    ``export_checkpoint``.  Requires PyTorch (exit 30 if missing).
    """
    params = dict(manifest.params)
    raw_cfg = params.get("train_config")
    if not isinstance(raw_cfg, dict) or "category" not in raw_cfg:
        raise ContractValidationError(
            "lora_train stage requires 'train_config' dict with "
            "explicit 'category' field in manifest.params.",
            agent_fix_hint=(
                "Provide train_config={'category': 'style', ...} in bundle_manifest.json params."
            ),
        )
    resolved_cfg = dict(raw_cfg)
    explicit_mode = params.get("mode")
    if explicit_mode is not None:
        resolved_cfg["loss_mode"] = str(explicit_mode).replace("-", "_")
    elif isinstance(resolved_cfg.get("loss_mode"), str):
        resolved_cfg["loss_mode"] = resolved_cfg["loss_mode"].replace("-", "_")
    if bool(params.get("auto_tune", False)):
        from synapse.training.bucketing import auto_tune_lora_config

        rec = auto_tune_lora_config(
            resolved_cfg["category"],
            vram_gb=params.get("vram_gb"),
        )
        for key, val in rec.to_config_dict().items():
            resolved_cfg.setdefault(key, val)
    try:
        config = LoRATrainConfig(**resolved_cfg)
    except Exception as exc:
        raise ContractValidationError(
            f"Invalid LoRATrainConfig in lora_train stage: {exc}",
            agent_fix_hint="Fix train_config fields per LoRATrainConfig schema.",
        ) from exc

    # Require shards directory for offline modes; optional for online grpo
    shards_dir_str = manifest.inputs.get("shards_dir", "")
    shard_paths: list[Path] = []
    if shards_dir_str:
        shards_dir = Path(shards_dir_str)
        if not shards_dir.is_dir():
            from synapse.errors import AssetNotFoundError

            raise AssetNotFoundError(
                f"Shards directory not found: {shards_dir_str!r}",
                agent_fix_hint=(
                    "Run lora_preencode stage first to create feature shards, "
                    "then set manifest.inputs['shards_dir']."
                ),
            )
        shard_paths = sorted(shards_dir.glob("shard-*.tar"))
        if not shard_paths:
            from synapse.errors import AssetNotFoundError

            raise AssetNotFoundError(
                f"No shard-*.tar files found in {shards_dir}",
                agent_fix_hint="Run lora_preencode to generate .tar shards first.",
            )
    elif config.loss_mode != "grpo":
        from synapse.errors import AssetNotFoundError

        raise AssetNotFoundError(
            f"Shards directory not found: {shards_dir_str!r}",
            agent_fix_hint=(
                "Run lora_preencode stage first to create feature shards, "
                "then set manifest.inputs['shards_dir']."
            ),
        )

    # Verify PyTorch availability before building DiT model
    import importlib

    try:
        importlib.import_module("torch")
    except ImportError as exc:
        from synapse.errors import BackendUnavailableError

        raise BackendUnavailableError(
            "PyTorch is required for lora_train stage",
            agent_fix_hint="Install torch via 'pip install torch'.",
        ) from exc

    target_modules = params.get("target_modules")
    model_dim = int(params.get("model_dim", 64))
    base_model_path = params.get("base_model")
    use_mock_backbone = bool(params.get("mock_backbone", False))

    model, backbone_kind = resolve_training_backbone(
        base_model_path=base_model_path,
        mock_backbone=use_mock_backbone,
        model_dim=model_dim,
    )
    resolved_targets = resolve_target_modules(
        model,
        config.category,
        explicit_targets=list(target_modules) if target_modules else None,
    )

    trainer = StatelessLoRATrainer(config)
    trainer.inject_lora(model, resolved_targets)
    trainer.freeze_backbone(model)
    trainer.enable_gradient_checkpointing(model)

    output_dir = resolve_stage_output_path(
        manifest,
        "weights_dir",
        Path("output") / "weights",
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    skipped_steps = 0
    if config.loss_mode == "grpo":
        from synapse.rl.flow_grpo import run_flow_grpo_training

        grpo_out = run_flow_grpo_training(
            category=config.category,
            rank=config.rank,
            steps=config.max_steps,
            group_size=max(2, int(params.get("group_size", 2))),
            rollout_steps=max(2, int(params.get("rollout_steps", 2))),
            clip_eps=float(params.get("clip_eps", 0.2)),
            kl_coef=float(params.get("kl_coef", 0.01)),
            lr=config.lr_spatial,
            seed=int(params.get("seed", 42)),
            enable_hacking_guard=bool(params.get("enable_hacking_guard", True)),
            output_dir=output_dir,
            lora_config=config,
            model=model,
            backbone_kind=backbone_kind,
            lora_trainer=trainer,
        )
        step = int(grpo_out["steps_completed"])
        skipped_steps = int(grpo_out["skipped_steps"])
        final_loss = float(grpo_out["final_loss"])
        weights_path = Path(grpo_out["weights_path"])
    else:
        # Training loop over shard data — cycle shards until config.max_steps is reached
        step, final_loss = run_lora_shard_training(trainer, model, shard_paths, config.max_steps)
        trainer.flush_gradients(model)
        weights_path = trainer.export_checkpoint(
            model,
            output_dir / "adapter_model.safetensors",
        )

    return {
        "output_paths": {"weights_dir": str(output_dir)},
        "steps_completed": step,
        "skipped_steps": skipped_steps,
        "final_loss": final_loss,
        "weights_path": str(weights_path),
        "backbone_kind": backbone_kind,
        "mock_backbone": backbone_kind == "mock",
    }


@register_stage("lora_package")
def handle_lora_package(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Package LoRA weights from a job bundle manifest."""
    params = dict(manifest.params)
    output_dir = resolve_stage_output_path(
        manifest,
        "bundle",
        Path("output") / "lora_bundle",
        param_keys=("output_dir",),
    )
    weights_path = Path(
        manifest.inputs.get("weights", params.get("weights_path", "adapter_model.safetensors")),
    )

    result = package_and_gate_lora_bundle(
        weights_path=weights_path,
        output_dir=output_dir,
        category=params.get("category", "style"),
        rank=params.get("rank", 8),
        alpha=params.get("alpha", 1.0),
        bench_metrics=params.get("bench_metrics"),
        skip_bench=bool(params.get("skip_bench", False)),
    )
    return {
        "output_paths": {
            "bundle": str(output_dir),
        },
        **result,
    }
