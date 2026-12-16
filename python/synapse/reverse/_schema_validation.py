# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Local schema validation & optional native-bridge loader for ``synapse.reverse`` (PLAN-0265).

Decouples ``synapse.reverse`` from requiring an installed ``wgp`` package at import time while
preserving strict JSON Schema Draft-07 validation whenever schema files are supplied via
``schema_dir`` or ``WGP_SCHEMA_DIR``, and providing deterministic stdlib structural validation
when operating standalone inside ``synapse``.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any

from jsonschema import Draft7Validator, ValidationError

# Minimal structural contracts used when external WGP JSON schema files are not installed.
_FALLBACK_REQUIRED_KEYS: dict[str, tuple[str, ...]] = {
    "wgp_world_package.schema.json": (
        "package_version",
        "work_id",
        "world",
        "layer_1_substrate",
        "layer_2_entities",
        "layer_3_ledger",
        "layer_4_style",
        "visual_anchors",
        "evidence",
        "source_stats",
    ),
    "wgp_book_structure.schema.json": (
        "structure_version",
        "work_id",
        "book_title",
        "ontology_7d",
        "volumes",
        "story_arcs",
        "macro_epochs",
        "versioned_rules",
        "zones",
        "entities",
        "concept_glossary",
        "foreshadow_threads",
        "numerical_invariants",
        "source_stats",
    ),
    "wgp_chapter_outline.schema.json": (
        "outline_version",
        "work_id",
        "total_chapters",
        "chapters",
    ),
    "wgp_cinematography.schema.json": (
        "shots",
        "transitions",
        "audio_beats",
    ),
}


class _FallbackStructuralValidator:
    """Lightweight structural validator used only when external WGP schema JSONs are absent."""

    def __init__(self, schema_name: str) -> None:
        self._schema_name = schema_name
        self._required = _FALLBACK_REQUIRED_KEYS.get(schema_name, ())

    def validate(self, instance: Any) -> None:
        if not isinstance(instance, dict):
            raise ValidationError(
                f"{self._schema_name}: expected JSON object, got {type(instance).__name__}"
            )
        missing = [key for key in self._required if key not in instance]
        if missing:
            raise ValidationError(
                f"{self._schema_name}: missing required keys: {', '.join(missing)}"
            )

    def iter_errors(self, instance: Any) -> list[ValidationError]:
        try:
            self.validate(instance)
        except ValidationError as exc:
            return [exc]
        return []


def resolve_default_schema_dir() -> Path | None:
    """Resolve an optional directory containing WGP JSON schemas without requiring ``wgp``."""
    env_dir = os.environ.get("WGP_SCHEMA_DIR", "").strip()
    if env_dir:
        candidate = Path(env_dir)
        if candidate.is_dir():
            return candidate
    local_dir = Path(__file__).resolve().parent / "schemas"
    if local_dir.is_dir():
        return local_dir
    return None


def load_schema_docs(
    schema_dir: Path | None = None,
    *,
    check_schemas: bool = False,
) -> dict[str, dict[str, Any]]:
    """Load all ``*.schema.json`` files from *schema_dir* keyed by basename, URI, and ``$id``."""
    dir_path = schema_dir if schema_dir is not None else resolve_default_schema_dir()
    if dir_path is None or not dir_path.is_dir():
        return {}
    docs: dict[str, dict[str, Any]] = {}
    for p in sorted(dir_path.glob("*.schema.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        if check_schemas:
            Draft7Validator.check_schema(doc)
        docs[p.name] = doc
        docs[p.resolve().as_uri()] = doc
        if "$id" in doc:
            docs[str(doc["$id"])] = doc
    return docs


def load_schema_validator(
    root_schema_name: str,
    schema_dir: Path | None = None,
    *,
    check_schemas: bool = False,
) -> Any:
    """Return a Draft-07 validator when schemas are present, or a structural fallback standalone.

    If an explicit *schema_dir* is provided and does not contain *root_schema_name*,
    raises :class:`FileNotFoundError` fail-closed.
    """
    docs = load_schema_docs(schema_dir, check_schemas=check_schemas)
    if root_schema_name not in docs:
        if schema_dir is not None:
            raise FileNotFoundError(f"Schema {root_schema_name!r} not found in {schema_dir}")
        return _FallbackStructuralValidator(root_schema_name)

    root = docs[root_schema_name]
    try:
        from referencing import Registry, Resource

        resources = [(key, Resource.from_contents(doc)) for key, doc in docs.items()]
        registry: Any = Registry().with_resources(resources)
        return Draft7Validator(root, registry=registry)
    except ImportError:
        return Draft7Validator(root)


def get_optional_native_bridge() -> Any:
    """Lazily import optional ``wgp.native_bridge`` when native C++ verification is requested."""
    try:
        return importlib.import_module("wgp.native_bridge")
    except ImportError as exc:
        raise RuntimeError(
            "Optional native bridge 'wgp.native_bridge' is not installed in this environment. "
            "Run with verify_native_axis=False or install dervgen-wgp for native C++ verification."
        ) from exc


__all__ = [
    "get_optional_native_bridge",
    "load_schema_docs",
    "load_schema_validator",
    "resolve_default_schema_dir",
]
