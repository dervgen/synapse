"""Training pipeline stage handlers (lora_preencode, lora_train, lora_package)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import (
    AssetNotFoundError,
    ContractValidationError,
    QualityGateError,
)
from synapse.pipeline.registry import (
    BundleManifest,
    register_stage,
)
from synapse.pipeline.sandbox import resolve_stage_output_path

_SIDECAR_NPY_SUFFIXES: tuple[str, ...] = (
    ".fgpp.npy",
    ".fgpp_cond.npy",
    ".camera.npy",
    ".cameras.npy",
)


def _is_video_sample_npy(path: Path) -> bool:
    name_lower = path.name.lower()
    return name_lower.endswith(".npy") and not any(
        name_lower.endswith(suf) for suf in _SIDECAR_NPY_SUFFIXES
    )


def _load_optional_sidecar_array(
    npy_path: Path,
    *,
    sidecar_suffixes: tuple[str, ...],
    explicit_source: str | Path | None = None,
    single_sample: bool = False,
) -> np.ndarray | None:
    stem = npy_path.stem
    for suf in sidecar_suffixes:
        cand = npy_path.with_name(f"{stem}{suf}")
        if cand.is_file():
            return np.asarray(np.load(str(cand), allow_pickle=False))

    if explicit_source is not None and str(explicit_source).strip():
        src_path = Path(explicit_source)
        if src_path.is_dir():
            for name in (f"{stem}.npy", *(f"{stem}{suf}" for suf in sidecar_suffixes)):
                cand = src_path / name
                if cand.is_file():
                    return np.asarray(np.load(str(cand), allow_pickle=False))
        elif src_path.is_file() and single_sample:
            return np.asarray(np.load(str(src_path), allow_pickle=False))
    return None


def _trim_temporal_sample(
    video_frames: np.ndarray,
    fgpp_cond: np.ndarray | None,
    camera_matrices: np.ndarray | None,
    num_frames: int | None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    if num_frames is None:
        return video_frames, fgpp_cond, camera_matrices
    if video_frames.ndim >= 1 and video_frames.shape[0] > num_frames:
        video_frames = video_frames[:num_frames]
    if fgpp_cond is not None and fgpp_cond.ndim == 4:
        from synapse.training.feature_store import FeatureStoreBuilder

        if (
            FeatureStoreBuilder._is_wan_control_layout(fgpp_cond)
            and fgpp_cond.shape[1] > num_frames
        ):
            fgpp_cond = fgpp_cond[:, :num_frames]
        elif fgpp_cond.shape[0] > num_frames:
            fgpp_cond = fgpp_cond[:num_frames]
    if (
        camera_matrices is not None
        and camera_matrices.ndim == 3
        and camera_matrices.shape[0] > num_frames
    ):
        camera_matrices = camera_matrices[:num_frames]
    return video_frames, fgpp_cond, camera_matrices


@register_stage("lora_preencode")
def handle_lora_preencode(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Pre-encode FGPP + video frames into feature shards.

    Defaults to real :class:`WanCausalVAEEncoder` + :class:`UMT5TextEncoder`
    (failing closed with ExitCode 30 when weights or GPU dependencies are
    absent) unless ``allow_mock_encoder=True`` is explicitly requested.
    """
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

    params = dict(manifest.params)
    raw_num_frames = params.get("num_frames")
    target_num_frames: int | None = None
    if raw_num_frames is not None:
        target_num_frames = int(raw_num_frames)
        if target_num_frames < 1:
            raise ContractValidationError(
                f"lora_preencode num_frames must be >= 1, got {target_num_frames}.",
                agent_fix_hint="Pass a positive integer for num_frames.",
            )

    output_dir = resolve_stage_output_path(
        manifest,
        "shards_dir",
        Path("output") / "shards",
    )

    # Load real dataset — no synthetic fallback
    dataset_dir_str = manifest.inputs.get("dataset_dir", "")
    if not dataset_dir_str or not Path(dataset_dir_str).is_dir():
        raise AssetNotFoundError(
            f"Dataset directory not found: {dataset_dir_str!r}",
            agent_fix_hint=(
                "Provide manifest.inputs['dataset_dir'] pointing to "
                "a directory containing video frame .npy files and "
                "caption .txt files."
            ),
        )

    dataset_dir = Path(dataset_dir_str)

    # Each non-sidecar .npy file in the dataset directory is a video sample
    sample_files = sorted(p for p in dataset_dir.glob("*.npy") if _is_video_sample_npy(p))
    if not sample_files:
        raise AssetNotFoundError(
            f"No .npy sample files found in {dataset_dir}",
            agent_fix_hint=(
                "Ensure dataset_dir contains .npy video frame files of shape (T, H, W, 3) uint8."
            ),
        )

    allow_mock_encoder = bool(params.get("allow_mock_encoder", params.get("mock_encoder", False)))
    enc: LatentEncoderProtocol
    txt_enc: TextEncoderProtocol
    if allow_mock_encoder:
        enc = LinearProjectionEncoder()
        txt_enc = LinearProjectionTextEncoder()
        encoder_kind = "mock"
    else:
        vae_path = (
            params.get("vae_model_path")
            or params.get("base_model")
            or manifest.inputs.get("vae_model")
            or manifest.inputs.get("base_model")
        )
        text_enc_path = (
            params.get("text_encoder_path")
            or params.get("t5_model_path")
            or params.get("base_model")
            or manifest.inputs.get("text_encoder_model")
            or manifest.inputs.get("base_model")
        )
        wan_enc = WanCausalVAEEncoder(
            model_path=vae_path,
            device=params.get("device"),
        )
        t5_enc = UMT5TextEncoder(
            model_path=text_enc_path,
            device=params.get("device"),
        )
        wan_enc.ensure_loaded()
        t5_enc.ensure_loaded()
        enc = wan_enc
        txt_enc = t5_enc
        encoder_kind = "wan_vae_umt5"

    commercial_only = bool(params.get("commercial_only", True))
    require_license_metadata = bool(params.get("require_license_metadata", False))
    default_license_spdx = params.get("license_spdx")
    default_source_model_id = params.get("source_model_id")

    builder = FeatureStoreBuilder(
        enc,
        txt_enc,
        commercial_only=commercial_only,
        require_license_metadata=require_license_metadata,
    )

    fgpp_source = manifest.inputs.get("fgpp_dir") or manifest.inputs.get("fgpp_cond")
    camera_source = manifest.inputs.get("camera_dir") or manifest.inputs.get("camera_matrices")
    inline_fgpp = params.get("fgpp_cond")
    inline_camera = params.get("camera_matrices")
    single_sample = len(sample_files) == 1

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

        fgpp_cond = _load_optional_sidecar_array(
            npy_path,
            sidecar_suffixes=(".fgpp_cond.npy", ".fgpp.npy"),
            explicit_source=fgpp_source,
            single_sample=single_sample,
        )
        if fgpp_cond is None and single_sample and inline_fgpp is not None:
            fgpp_cond = np.asarray(inline_fgpp)

        camera_matrices = _load_optional_sidecar_array(
            npy_path,
            sidecar_suffixes=(".camera.npy", ".cameras.npy"),
            explicit_source=camera_source,
            single_sample=single_sample,
        )
        if camera_matrices is None and single_sample and inline_camera is not None:
            camera_matrices = np.asarray(inline_camera)

        video_frames, fgpp_cond, camera_matrices = _trim_temporal_sample(
            video_frames,
            fgpp_cond,
            camera_matrices,
            target_num_frames,
        )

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
        "encoder_kind": encoder_kind,
        "mock_encoder": allow_mock_encoder,
        "num_frames": target_num_frames,
        "fgpp_cond_count": fgpp_cond_count,
        "camera_matrices_count": camera_matrices_count,
    }


@register_stage("lora_train")
def handle_lora_train(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Execute a LoRA training run from a job bundle manifest.

    Wires ``FeatureStoreBuilder`` shards → ``StatelessLoRATrainer`` →
    ``export_checkpoint``.  Requires PyTorch (exit 30 if missing).
    """
    from synapse.training.backbone import (
        resolve_target_modules,
        resolve_training_backbone,
        run_lora_shard_training,
    )
    from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer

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

    trainer = StatelessLoRATrainer(
        config,
        commercial_only=bool(params.get("commercial_only", True)),
        require_license_metadata=bool(params.get("require_license_metadata", False)),
        license_spdx=params.get("license_spdx"),
        source_model_id=params.get("source_model_id"),
    )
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
        from synapse.rl.flow_grpo import _normalize_latent_shape, run_flow_grpo_training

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
            candidate_builder=params.get("candidate_builder"),
            reward_oracle=params.get("reward_oracle"),
            allow_proxy_candidate=bool(params.get("allow_proxy_candidate", False)),
            latent_shape=_normalize_latent_shape(params.get("latent_shape")),
            condition_batch=params.get("condition_batch"),
            reference=params.get("reference"),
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
    from synapse.training.packager import package_and_gate_lora_bundle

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
