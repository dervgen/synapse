# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""C-JEV preference track loader and runner for ``synapse lora``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from synapse.cli.common import (
    AssetNotFoundError,
    ContractValidationError,
    argparse,
)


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
    from synapse.models.spdx import assert_commercial_training_license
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
