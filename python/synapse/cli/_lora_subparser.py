# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Argparse subparser builder for ``synapse lora``."""

from __future__ import annotations

from typing import cast

from synapse.cli.common import argparse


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
