"""Unit tests for PR-RL03: Paired feature store shards, trainer modes, and manifest alignment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from synapse.adapters.lora.manifest import LoRAManifest
from synapse.errors import ContractValidationError
from synapse.training.backbone import (
    DIFFUSERS_WAN_CATEGORY_TARGETS,
    build_mock_dit_backbone,
    prepare_lora_training_batch,
    resolve_target_modules,
    run_lora_shard_training,
)
from synapse.training.feature_store import (
    FeatureStoreBuilder,
    LinearProjectionEncoder,
    LinearProjectionTextEncoder,
    iter_feature_shards,
)
from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer

torch = pytest.importorskip("torch")


def _sha256_zero() -> str:
    return "0" * 64


def test_lora_manifest_motion_accepts_diffusers_wan_attn1() -> None:
    targets = list(DIFFUSERS_WAN_CATEGORY_TARGETS["motion"])
    assert targets == ["blocks.*.attn1.*"]
    manifest = LoRAManifest(
        name="motion_test",
        category="motion",
        rank=4,
        alpha=1.0,
        target_modules=targets,
        adapter_path="adapter_model.safetensors",
        adapter_sha256=_sha256_zero(),
    )
    assert manifest.category == "motion"
    assert manifest.target_modules == ["blocks.*.attn1.*"]


def test_feature_store_paired_preference_shards_and_streaming(tmp_path: Path) -> None:
    lat_enc = LinearProjectionEncoder(latent_channels=16)
    txt_enc = LinearProjectionTextEncoder(embed_dim=32)

    chosen = np.full((4, 16, 16, 3), 200, dtype=np.uint8)
    rejected = np.full((4, 16, 16, 3), 100, dtype=np.uint8)
    mask = np.zeros((4, 16, 16), dtype=np.float32)
    mask[:, :8, :8] = 1.0  # 0.25 coverage
    reg_masks = np.stack([mask, np.roll(mask, shift=4, axis=2)], axis=0)
    seg_weights = np.array([1.0, -1.0, 0.5, 1.0], dtype=np.float32)

    # Buffered mode mixing paired preference and single SFT sample
    buf_dir = tmp_path / "buffered"
    builder = FeatureStoreBuilder(lat_enc, txt_enc)
    builder.add_sample("sft_001", chosen, "single caption")
    builder.add_preference_sample(
        "pref_001",
        chosen,
        rejected,
        "paired caption",
        mask=mask,
        region_masks=reg_masks,
        segment_weights=seg_weights,
    )
    # R8 violation (< 0.01) is rejected into rejected_count
    tiny_mask = np.zeros((10, 100, 100), dtype=np.float32)
    tiny_mask[0, 0, 0] = 1.0
    builder.add_preference_sample(
        "pref_bad_cov", chosen, rejected, "bad cov", mask=tiny_mask
    )
    assert builder.rejected_count == 1

    # Shape mismatch raises ContractValidationError
    with pytest.raises(ContractValidationError):
        builder.add_preference_sample("pref_bad_shape", chosen, rejected[:2], "bad")

    shards = builder.build_shards(buf_dir)
    assert len(shards) == 1
    loaded = list(iter_feature_shards(shards))
    assert len(loaded) == 2

    sft_rec = next(r for r in loaded if r["sample_id"] == "sft_001")
    assert set(sft_rec.keys()) == {"sample_id", "latent", "prompt", "fgpp_cond", "meta"}

    pref_rec = next(r for r in loaded if r["sample_id"] == "pref_001")
    assert pref_rec["sample_type"] == "preference"
    assert pref_rec["chosen"].shape == pref_rec["rejected"].shape
    assert pref_rec["chosen"].shape[0] == 16
    assert pref_rec["mask"].shape == (4, 16, 16)
    assert pref_rec["region_masks"].shape == (2, 4, 16, 16)
    assert np.allclose(pref_rec["segment_weights"], seg_weights)

    batch = prepare_lora_training_batch(pref_rec, torch)
    assert "chosen" in batch and "rejected" in batch
    assert batch["mask"].shape == (1, 4, 16, 16)
    assert len(batch["region_masks"]) == 2
    assert batch["segment_weights"].shape == (1, 4)

    # Streaming mode
    stream_dir = tmp_path / "streaming"
    s_builder = FeatureStoreBuilder(lat_enc, txt_enc, streaming=True, output_dir=stream_dir)
    s_builder.add_preference_sample("pref_stream", chosen, rejected, "stream", mask=mask)
    s_shards = s_builder.build_shards(stream_dir)
    s_builder.close()
    s_loaded = list(iter_feature_shards(s_shards))
    assert len(s_loaded) == 1
    assert s_loaded[0]["sample_id"] == "pref_stream"


@pytest.mark.parametrize("loss_mode", ["mdpo", "local_dpo", "dense_dpo"])
def test_trainer_offline_dpo_variants_step_and_r8_guard(
    tmp_path: Path,
    loss_mode: str,
) -> None:
    model = build_mock_dit_backbone(dim=64)
    cfg = LoRATrainConfig(
        category="motion",
        rank=4,
        max_steps=2,
        loss_mode=loss_mode,  # type: ignore[arg-type]
        dpo_beta=50.0,
        dpo_background_weight=0.05,
        mixed_precision="fp32",
    )
    trainer = StatelessLoRATrainer(cfg)
    targets = resolve_target_modules(model, "motion")
    trainer.inject_lora(model, targets)
    trainer.freeze_backbone(model)

    lat_enc = LinearProjectionEncoder(latent_channels=16)
    txt_enc = LinearProjectionTextEncoder(embed_dim=64)
    builder = FeatureStoreBuilder(lat_enc, txt_enc)
    chosen = np.full((4, 32, 32, 3), 200, dtype=np.uint8)
    rejected = np.full((4, 32, 32, 3), 90, dtype=np.uint8)
    mask = np.zeros((4, 32, 32), dtype=np.float32)
    mask[:, :16, :16] = 1.0
    reg = np.stack([mask, np.roll(mask, shift=8, axis=2)], axis=0)
    seg = np.array([1.0, -1.0, 0.5, 1.0], dtype=np.float32)
    builder.add_preference_sample(
        "p0", chosen, rejected, "motion", mask=mask, region_masks=reg, segment_weights=seg
    )
    shards = builder.build_shards(tmp_path / f"shards_{loss_mode}")

    steps, final_loss = run_lora_shard_training(trainer, model, shards, max_steps=2)
    assert steps == 2
    assert np.isfinite(final_loss) and final_loss > 0.0

    # Rule R8 enforcement for mdpo / local_dpo
    if loss_mode == "mdpo":
        bad_mask = torch.zeros(1, 64)
        bad_mask[:, 0] = 0.0
        with pytest.raises(ContractValidationError):
            trainer.train_step(
                model,
                {
                    "chosen": torch.randn(1, 64),
                    "rejected": torch.randn(1, 64),
                    "noise": torch.randn(1, 64),
                    "mask": bad_mask,
                },
                step=3,
            )
    elif loss_mode == "local_dpo":
        full_mask = torch.ones(1, 64)  # 1.0 > 0.65 R8 upper bound
        with pytest.raises(ContractValidationError):
            trainer.train_step(
                model,
                {
                    "chosen": torch.randn(1, 64),
                    "rejected": torch.randn(1, 64),
                    "noise": torch.randn(1, 64),
                    "region_masks": [full_mask],
                },
                step=3,
            )
