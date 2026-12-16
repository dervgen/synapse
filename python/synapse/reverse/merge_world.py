"""Assemble WorldPackage, enforce schema/quote bounds, and detect visual-text conflicts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ._schema_validation import load_schema_validator
from .ingest_corpus import validate_evidence_record


def _load_package_validator(schema_dir: Path | None = None) -> Any:
    return load_schema_validator("wgp_world_package.schema.json", schema_dir)


def detect_visual_text_conflicts(
    entities: list[dict[str, Any]],
    visual_anchors: list[dict[str, Any]],
    *,
    text_appearance_by_target: dict[str, dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Compare text appearance claims against active VisualAnchors without silent overwrite."""
    conflicts: list[dict[str, str]] = []
    text_map = text_appearance_by_target or {}
    entity_lookup = {str(e.get("entity_id", "")): e for e in entities}

    for anchor in visual_anchors:
        target_id = str(anchor.get("target_id", ""))
        attrs = anchor.get("appearance_attributes") or {}
        claimed = dict(text_map.get(target_id, {}))
        ent = entity_lookup.get(target_id)
        if ent and not claimed and ent.get("origin_background"):
            claimed["summary"] = str(ent["origin_background"])

        for field_name in ("garment_layers", "signature_weapons", "silhouette"):
            if field_name not in claimed or field_name not in attrs:
                continue
            art_val = (
                ", ".join(attrs[field_name])
                if isinstance(attrs[field_name], list)
                else str(attrs[field_name])
            )
            txt_val = str(claimed[field_name])
            if (
                txt_val
                and art_val
                and txt_val.lower() not in art_val.lower()
                and art_val.lower() not in txt_val.lower()
            ):
                conflict = {
                    "code": "VISUAL_TEXT_MISMATCH",
                    "target_id": target_id,
                    "anchor_id": str(anchor.get("anchor_id", "")),
                    "field": field_name,
                    "art_value": art_val,
                    "text_value": txt_val,
                }
                conflicts.append(conflict)
                anchor.setdefault("visual_text_conflicts", []).append(
                    {
                        "code": "VISUAL_TEXT_MISMATCH",
                        "field": field_name,
                        "art_value": art_val,
                        "text_value": txt_val,
                    }
                )
    return conflicts


def validate_world_package(package: dict[str, Any], schema_dir: Path | None = None) -> None:
    """Validate WorldPackage against wgp_world_package.schema.json and INV-095-05 quote cap."""
    for ev in package.get("evidence", []):
        validate_evidence_record(ev)
    _load_package_validator(schema_dir).validate(package)


def merge_world_package(
    *,
    work_id: str,
    world: dict[str, Any],
    layer_1_substrate: dict[str, Any],
    layer_2_entities: list[dict[str, Any]],
    layer_3_ledger: dict[str, Any],
    layer_4_style: dict[str, Any],
    visual_anchors: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    source_stats: dict[str, Any],
    text_appearance_by_target: dict[str, dict[str, str]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Merge extracted layers into a validated WorldPackage and surface visual-text conflicts."""
    anchors_copy = json.loads(json.dumps(visual_anchors))
    conflicts = detect_visual_text_conflicts(
        layer_2_entities, anchors_copy, text_appearance_by_target=text_appearance_by_target
    )
    pkg: dict[str, Any] = {
        "package_version": "1.2.0",
        "work_id": work_id,
        "world": world,
        "layer_1_substrate": layer_1_substrate,
        "layer_2_entities": layer_2_entities,
        "layer_3_ledger": layer_3_ledger,
        "layer_4_style": layer_4_style,
        "visual_anchors": anchors_copy,
        "evidence": evidence,
        "source_stats": source_stats,
    }
    validate_world_package(pkg)
    return pkg, conflicts
