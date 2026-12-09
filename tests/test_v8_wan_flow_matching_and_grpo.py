"""Regression tests for PR-M94-02: Wan 2.1 Flow-Matching, LocalDPO B>1, QLoRA 8-bit, and fp16 Flow-GRPO."""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("torch")
import torch


class _MockDiffusersWanTransformer3D(torch.nn.Module):
    """Simulates Diffusers WanTransformer3DModel(hidden_states, timestep, encoder_hidden_states) in fp16."""

    def __init__(self, in_channels: int = 16, hidden_dim: int = 32) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(in_channels=in_channels)
        self.patch_embedding = torch.nn.Conv3d(in_channels, hidden_dim, kernel_size=1)
        self.to_q = torch.nn.Linear(hidden_dim, hidden_dim)
        self.txt_proj = torch.nn.Linear(hidden_dim, hidden_dim)
        self.proj_out = torch.nn.Conv3d(hidden_dim, in_channels, kernel_size=1)
        self.seen_timesteps: list[Any] = []

    def forward(
        self,
        hidden_states: Any,
        timestep: Any,
        encoder_hidden_states: Any,
        return_dict: bool = True,
    ) -> Any:
        self.seen_timesteps.append(timestep.detach().float().cpu().clone())
        h = self.patch_embedding(hidden_states)  # [B, D, T, H, W]
        b, d, t, hh, ww = h.shape
        tok = h.flatten(2).transpose(1, 2)  # [B, L, D]
        txt = self.txt_proj(encoder_hidden_states).mean(dim=1, keepdim=True)
        tok = tok + self.to_q(tok) + txt
        out = self.proj_out(tok.transpose(1, 2).reshape(b, d, t, hh, ww))
        if return_dict:
            return types.SimpleNamespace(sample=out)
        return (out,)


def test_wan_diffusers_flow_matching_convention_and_fgpp_gradient_fp16() -> None:
    """NEG-V8-06: fp16 WanTransformer3DModel SFT scales t in [0, 1000], uses v=eps-x0, and flows nonzero grad to fgpp_cond."""
    from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer

    torch.manual_seed(7)
    model = _MockDiffusersWanTransformer3D(in_channels=8, hidden_dim=16).half()
    cfg = LoRATrainConfig(
        category="control",
        rank=4,
        mixed_precision="fp16",
        flow_convention="wan_diffusers",
        timestep_scale=1000.0,
    )
    trainer = StatelessLoRATrainer(cfg)
    trainer.inject_lora(model, target_patterns=["to_q"])
    trainer.freeze_backbone(model)

    fgpp = torch.randn(1, 7, 5, 8, 8, dtype=torch.float32, requires_grad=True)
    batch: dict[str, Any] = {
        "latent": torch.randn(1, 8, 5, 8, 8, dtype=torch.float32),
        "noise": torch.randn(1, 8, 5, 8, 8, dtype=torch.float32),
        "t": torch.tensor([0.35], dtype=torch.float32),
        "encoder_hidden_states": torch.randn(1, 4, 16, dtype=torch.float32),
        "fgpp_cond": fgpp,
    }
    res = trainer.train_step(model, batch, step=0)
    assert np.isfinite(res["loss"])
    assert len(model.seen_timesteps) == 1
    assert float(model.seen_timesteps[0].item()) == pytest.approx(350.0, rel=1e-2)
    assert fgpp.grad is not None
    assert float(fgpp.grad.norm().item()) > 0.0, (
        "fgpp_cond gradient must be nonzero on Diffusers Wan!"
    )


def test_local_dpo_batch_gt_1_no_batch_collapse() -> None:
    """LocalDPO with B=2 computes per-sample softplus before batch mean (no Jensen batch collapse)."""
    from synapse.training.losses import DiffusionDPOLoss

    loss_fn = DiffusionDPOLoss(beta=5.0, background_weight=0.05)
    torch.manual_seed(11)
    v_tw = torch.randn(2, 4, 4, 4)
    v_tl = torch.randn(2, 4, 4, 4)
    v_rw = torch.randn(2, 4, 4, 4)
    v_rl = torch.randn(2, 4, 4, 4)
    tw = torch.randn(2, 4, 4, 4)
    tl = torch.randn(2, 4, 4, 4)
    r1 = torch.zeros(2, 1, 4, 4)
    r1[:, :, :2, :2] = 1.0
    r2 = torch.zeros(2, 1, 4, 4)
    r2[:, :, 2:, 2:] = 1.0

    batched = loss_fn(v_tw, v_tl, v_rw, v_rl, tw, tl, region_masks=[r1, r2])
    item0 = loss_fn(
        v_tw[0:1],
        v_tl[0:1],
        v_rw[0:1],
        v_rl[0:1],
        tw[0:1],
        tl[0:1],
        region_masks=[r1[0:1], r2[0:1]],
    )
    item1 = loss_fn(
        v_tw[1:2],
        v_tl[1:2],
        v_rw[1:2],
        v_rl[1:2],
        tw[1:2],
        tl[1:2],
        region_masks=[r1[1:2], r2[1:2]],
    )
    expected = 0.5 * (item0 + item1)
    assert float(batched.item()) == pytest.approx(float(expected.item()), rel=1e-5, abs=1e-6)


def test_auto_tune_precision_by_compute_capability_and_qlora_8bit_codebook_cache() -> None:
    """T4 SM7.5 selects fp16, L4/A100 SM8+ selects bf16; QLoRA 8-bit uses int8 + cached NF4 codebook."""
    from synapse.training.bucketing import auto_tune_lora_config
    from synapse.training.qlora import (
        _NF4_CODEBOOK_CACHE,
        create_qlora_linear,
        dequantize_nf4_blockwise,
        quantize_nf4_blockwise,
    )

    rec_t4 = auto_tune_lora_config("style", vram_gb=15.0, compute_capability=(7, 5))
    rec_l4 = auto_tune_lora_config("style", vram_gb=24.0, compute_capability=(8, 9))
    assert rec_t4.mixed_precision == "fp16"
    assert rec_l4.mixed_precision == "bf16"

    lin = torch.nn.Linear(64, 32)
    q8 = create_qlora_linear(lin, rank=4, alpha=4.0, quantization_bits=8, prefer_bitsandbytes=False)
    q4 = create_qlora_linear(lin, rank=4, alpha=4.0, quantization_bits=4, prefer_bitsandbytes=False)
    assert q8.qweight.dtype == torch.int8
    err8 = float((q8.dequantize_base_weight() - lin.weight.data).abs().mean().item())
    err4 = float((q4.dequantize_base_weight() - lin.weight.data).abs().mean().item())
    assert err8 < err4, f"8-bit error ({err8}) must be strictly smaller than 4-bit ({err4})"

    qt = quantize_nf4_blockwise(lin.weight.data)
    _ = dequantize_nf4_blockwise(qt)
    assert "cpu" in _NF4_CODEBOOK_CACHE


def test_streaming_bucketed_shard_training_batch_size_2(tmp_path: Path) -> None:
    """run_lora_shard_training streams batches via FrameBucketSampler with B=2."""
    from synapse.training.backbone import run_lora_shard_training
    from synapse.training.feature_store import (
        FeatureStoreBuilder,
        LinearProjectionEncoder,
        LinearProjectionTextEncoder,
    )
    from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer

    shards_dir = tmp_path / "shards"
    builder = FeatureStoreBuilder(LinearProjectionEncoder(), LinearProjectionTextEncoder())
    for i in range(4):
        frames = np.full((5, 16, 16, 3), 80 + i * 20, dtype=np.uint8)
        builder.add_sample(f"s_{i}", frames, f"prompt {i}")
    shard_paths = builder.build_shards(shards_dir)

    seen_batch_sizes: list[int] = []

    class _Simple5D(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(16, 16)

        def forward(self, x: Any, t: Any = None) -> Any:
            _ = t
            seen_batch_sizes.append(int(x.shape[0]))
            # x: [B, 16, T, H, W]
            y = self.proj(x.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
            return y

    model = _Simple5D()
    trainer = StatelessLoRATrainer(LoRATrainConfig(category="style", rank=4))
    trainer.inject_lora(model, target_patterns=["proj"])
    trainer.freeze_backbone(model)

    steps, final_loss = run_lora_shard_training(
        trainer, model, shard_paths, max_steps=2, batch_size=2, bucket_window_size=4
    )
    assert steps == 2
    assert np.isfinite(final_loss)
    assert any(bs == 2 for bs in seen_batch_sizes)


def test_flow_grpo_fp16_5d_and_real_wan_vae_decoded_candidate_builder() -> None:
    """NEG-V8-06: FlowGRPOTrainer runs on fp16 5D Wan model with WanVaeDecodedCandidateBuilder."""
    from synapse.rl.flow_grpo import (
        FlowGRPOConfig,
        FlowGRPOTrainer,
        WanVaeDecodedCandidateBuilder,
    )
    from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer

    torch.manual_seed(19)
    model = _MockDiffusersWanTransformer3D(in_channels=8, hidden_dim=16).half()
    lora_helper = StatelessLoRATrainer(LoRATrainConfig(category="control", rank=4))
    lora_helper.inject_lora(model, target_patterns=["to_q"])
    lora_helper.freeze_backbone(model)

    class _FakeAutoencoderKLWan(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(scaling_factor=1.0)
            self.dec = torch.nn.Conv3d(8, 3, kernel_size=1)

        def decode(self, z: Any) -> Any:
            return types.SimpleNamespace(sample=torch.tanh(self.dec(z)))

    vae = _FakeAutoencoderKLWan()
    builder = WanVaeDecodedCandidateBuilder(vae)

    grpo = FlowGRPOTrainer(
        FlowGRPOConfig(
            group_size=2,
            rollout_steps=3,
            sde_noise_level=0.4,
            allow_proxy_candidate=False,
        )
    )
    cond = {
        "encoder_hidden_states": torch.randn(1, 4, 16, dtype=torch.float32),
        "fgpp_cond": torch.randn(1, 7, 5, 8, 8, dtype=torch.float32),
    }
    # Verify default 5D latent shape inference (base_noise=None, latent_shape=None)
    results = grpo.run_steps(
        model,
        steps=1,
        condition_batch=cond,
        candidate_builder=builder,
    )
    assert len(results) == 1
    assert np.isfinite(results[0].loss)
    assert results[0].layer0_pass_rate > 0.0
