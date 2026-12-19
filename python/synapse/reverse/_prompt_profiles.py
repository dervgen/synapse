# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Tiered prompt profiles for RFC 0104 reverse-world extraction (PR-M106-01).

Separates concise flagship-model instructions from tightly constrained flash-model
JSON formatting templates so extraction stays deterministic across model tiers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PromptTier = Literal["flagship", "flash"]


@dataclass(frozen=True)
class ReversePromptProfile:
    """Prompt profile tuned for a model capability tier."""

    tier: PromptTier
    system_preamble: str
    json_contract_reminder: str
    max_entities_per_chunk: int
    require_explicit_schema_example: bool


FLAGSHIP_PROFILE = ReversePromptProfile(
    tier="flagship",
    system_preamble=(
        "You are a structured narrative-world reverse engineer. Extract canonical entities, "
        "state deltas, versioned rules, and scene beats faithfully grounded in the source text. "
        "Never invent facts absent from the chapter evidence."
    ),
    json_contract_reminder="Return strictly one valid UTF-8 JSON object with no markdown prose.",
    max_entities_per_chunk=64,
    require_explicit_schema_example=False,
)

FLASH_PROFILE = ReversePromptProfile(
    tier="flash",
    system_preamble=(
        "Extract ONLY verified facts from the provided chapter text into the exact JSON keys "
        "requested. Copy proper nouns verbatim. Omit uncertain inferences and leave unknown "
        "fields empty rather than guessing."
    ),
    json_contract_reminder=(
        "Output ONLY raw JSON starting with '{' and ending with '}'. "
        "Do NOT wrap in ``` fences, do NOT add commentary, and do NOT use trailing commas."
    ),
    max_entities_per_chunk=24,
    require_explicit_schema_example=True,
)

_FLASH_MARKERS: tuple[str, ...] = (
    "flash",
    "hydrogen",
    "mini",
    "haiku",
    "nano",
    "lite",
    "small",
    "7b",
    "8b",
)


def resolve_prompt_profile(model_name: str | None) -> ReversePromptProfile:
    """Select ``flash`` or ``flagship`` prompt profile from a model identifier."""
    low = (model_name or "").strip().lower()
    if any(marker in low for marker in _FLASH_MARKERS):
        return FLASH_PROFILE
    return FLAGSHIP_PROFILE


__all__ = [
    "FLAGSHIP_PROFILE",
    "FLASH_PROFILE",
    "PromptTier",
    "ReversePromptProfile",
    "resolve_prompt_profile",
]
