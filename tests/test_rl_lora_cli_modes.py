"""Unit tests for PR-RL04: CLI --mode flags and pipeline lora_train stage wiring."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from synapse.cli._lora import _cmd_lora_train, register_lora_subparser
from synapse.cli.common import get_json_parent_parser
from synapse.pipeline.manifest import BundleManifest
from synapse.pipeline.stages.training import handle_lora_train
from synapse.training.feature_store import (
    FeatureStoreBuilder,
    LinearProjectionEncoder,
    LinearProjectionTextEncoder,
)

torch = pytest.importorskip("torch")


def _make_paired_shards(shards_dir: Path) -> None:
    builder = FeatureStoreBuilder(
        LinearProjectionEncoder(latent_channels=16),
        LinearProjectionTextEncoder(embed_dim=64),
    )
    chosen = np.full((4, 32, 32, 3), 210, dtype=np.uint8)
    rejected = np.full((4, 32, 32, 3), 80, dtype=np.uint8)
    mask = np.zeros((4, 32, 32), dtype=np.float32)
    mask[:, :16, :16] = 1.0
    reg = np.stack([mask, np.roll(mask, shift=8, axis=2)], axis=0)
    seg = np.array([1.0, -1.0, 0.5, 1.0], dtype=np.float32)
    builder.add_preference_sample(
        "cli_pair_0",
        chosen,
        rejected,
        "test prompt",
        mask=mask,
        region_masks=reg,
        segment_weights=seg,
    )
    builder.build_shards(shards_dir)


def _build_lora_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser()
    sub = root.add_subparsers(dest="command")
    register_lora_subparser(sub, json_parent=get_json_parent_parser())
    return root


def test_lora_train_parser_mode_flags() -> None:
    parser = _build_lora_parser()
    for mode_arg in ["mdpo", "local-dpo", "dense-dpo"]:
        ns = parser.parse_args(
            ["lora", "train", "--config", '{"category":"style"}', "--mode", mode_arg]
        )
        assert isinstance(ns, argparse.Namespace)
        assert ns.mode == mode_arg


@pytest.mark.parametrize(
    ("cli_mode", "expected_loss_mode"),
    [
        ("mdpo", "mdpo"),
        ("local-dpo", "local_dpo"),
        ("dense-dpo", "dense_dpo"),
    ],
)
def test_cmd_lora_train_mode_precedence_and_execution(
    tmp_path: Path,
    cli_mode: str,
    expected_loss_mode: str,
) -> None:
    out_dir = tmp_path / f"out_{cli_mode}"
    parser = _build_lora_parser()
    # --mode must override config.loss_mode
    args = parser.parse_args(
        [
            "lora",
            "train",
            "--config",
            '{"category": "motion", "rank": 4, "max_steps": 2, "loss_mode": "sft", "mixed_precision": "fp32"}',
            "--mode",
            cli_mode,
            "--mock-backbone",
            "--output",
            str(out_dir),
        ]
    )

    try:
        import safetensors  # noqa: F401

        has_safetensors = True
    except ImportError:
        has_safetensors = False

    if has_safetensors:
        res = _cmd_lora_train(args)
    else:
        with mock.patch(
            "synapse.training.trainer.StatelessLoRATrainer.export_checkpoint",
            return_value=out_dir / "adapter_model.safetensors",
        ):
            res = _cmd_lora_train(args)

    assert res["steps_completed"] == 2
    assert res["config"]["loss_mode"] == expected_loss_mode
    assert res["mock_backbone"] is True


def test_pipeline_lora_train_stage_mode_wiring(tmp_path: Path) -> None:
    shards_dir = tmp_path / "shards"
    out_dir = tmp_path / "weights"
    _make_paired_shards(shards_dir)

    manifest = BundleManifest(
        job_id="m65-stage-test",
        stage="lora_train",
        inputs={"shards_dir": str(shards_dir)},
        outputs={"weights_dir": str(out_dir)},
        params={
            "mode": "local-dpo",
            "mock_backbone": True,
            "model_dim": 64,
            "train_config": {
                "category": "motion",
                "rank": 4,
                "max_steps": 2,
                "mixed_precision": "fp32",
            },
        },
    )

    try:
        import safetensors  # noqa: F401

        has_safetensors = True
    except ImportError:
        has_safetensors = False

    if has_safetensors:
        result = handle_lora_train(manifest)
    else:
        with mock.patch(
            "synapse.training.trainer.StatelessLoRATrainer.export_checkpoint",
            return_value=out_dir / "adapter_model.safetensors",
        ):
            result = handle_lora_train(manifest)

    assert result["steps_completed"] == 2
    assert np.isfinite(result["final_loss"])
