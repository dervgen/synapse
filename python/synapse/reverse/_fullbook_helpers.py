"""Shared prompts, entity normalization, and segment merging helpers for FullBookExtractor."""

from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path
from typing import Any

from .outline_contracts import _slug
from .state_machine import StateMachine

WORKING_MEMORY_TOKEN_BUDGET = 16_000
MAX_CHAPTER_SOURCE_CHARS = 18_000

_VALID_CATEGORIES = frozenset(
    {
        "title_rank",
        "faction",
        "organization",
        "power_system",
        "geography",
        "historical_era",
        "ritual_myth",
        "item_class",
        "currency_unit",
        "honorific_name",
        "concept",
    }
)

_VALID_STATE_OPS = frozenset(
    {
        "move_zone",
        "tier_change",
        "transfer_item",
        "destroy_item",
        "grant_quantity",
        "consume_quantity",
        "attach_slot",
        "detach_slot",
        "learn_secret",
        "forget_secret",
        "relation_shift",
        "status_change",
        "entity_death",
        "resurrect",
        "reveal_persona_link",
        "supersede_rule",
    }
)

_SYSTEM_PROMPT_CHAPTER = (
    "You are an expert literary narrative analyst performing structured reverse-world extraction.\n"
    "Extract ONLY factual events, causal triggers, state deltas, proper-noun concepts, and factual anchors "
    "explicitly grounded in the provided chapter.\n"
    "Keep summaries concise and anti-bloat (<= 35% of source length). Never copy paragraphs verbatim.\n"
    "NEVER rename or paraphrase proper nouns listed in KNOWN_CONCEPTS or newly observed proper titles/ranks/factions.\n"
    "For state_deltas: emit `entity_death` ONLY for permanent annihilation where the actor stops acting; "
    "if an actor sheds a mortal vessel/clone/avatar (`自爆肉身`/`元婴出窍`/`法身驻世`/`化身损毁`) while remaining active "
    "as soul/Dharmakaya/main body, use `status_change` or `tier_change` (or emit `resurrect` if literally killed then revived).\n"
    "In concept_updates and active_zones, faithfully record Oriental cultivation realms, sects/factions, artifacts, "
    "and cross-realm/sub-world transitions (`界域`/`位面`/`副本`).\n"
    "Output a single JSON object matching the requested schema keys."
)

_SYSTEM_PROMPT_ARC_FOLD = (
    "You synthesize high-level Volume and StoryArc structures from already extracted chapter summaries.\n"
    "Preserve canonical entity/zone/concept names accurately. Output a single JSON object."
)


def atomic_write_json(path: Path, data: Any) -> None:
    """Atomically persist JSON to disk using temporary file + os.replace."""

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    encoded = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    tmp_path.write_text(encoded, encoding="utf-8")
    os.replace(tmp_path, path)


def parse_chapter_range(spec: str | None) -> tuple[int, int] | None:
    """Parse CLI chapter range like '1-213' or '42'."""
    if not spec or not str(spec).strip():
        return None
    raw = str(spec).strip()
    m = re.fullmatch(r"(\d+)(?:\s*[-:]\s*(\d+))?", raw)
    if not m:
        raise ValueError(f"Invalid chapter range specification: {spec!r} (expected N or START-END)")
    start = max(1, int(m.group(1)))
    end = max(start, int(m.group(2))) if m.group(2) else start
    return (start, end)


def _default_ontology_7d() -> dict[str, str]:
    return {
        "era": "era:unspecified",
        "biome": "biome:unspecified",
        "worldview": "worldview:mystery_supernatural",
        "style": "style:literary_fiction",
        "role": "role:protagonist",
        "species": "species:human",
        "scale": "scale:campaign",
    }


def _default_style_genome(work_id: str, corpus_chapters: list[dict[str, Any]]) -> dict[str, Any]:
    all_text = "\n".join(
        str(ck.get("text", ""))
        for ch in corpus_chapters[:8]
        for ck in (ch.get("raw_scene_chunks") or [])
    )
    sentences = [s for s in re.split(r"[。！？.!?]+", all_text) if s.strip()]
    avg_len = (
        round(sum(len(s) for s in sentences) / max(1, len(sentences)), 2) if sentences else 24.0
    )
    dialogue_quotes = len(re.findall(r"[“\"「]", all_text))
    dial_ratio = (
        round(min(0.85, max(0.05, (dialogue_quotes * 18) / max(1, len(all_text)))), 3)
        if all_text
        else 0.25
    )
    return {
        "genome_version": "1.2.0",
        "work_id": work_id,
        "narrative_voice": "third_person_limited",
        "avg_sentence_len": max(6.0, avg_len),
        "dialogue_ratio": dial_ratio,
    }


_ENTITY_KIND_ALIASES: dict[str, str] = {
    "character": "character",
    "person": "character",
    "creature": "creature",
    "monster": "creature",
    "beast": "creature",
    "faction": "faction",
    "organization": "faction",
    "org": "faction",
    "item": "item_artifact",
    "artifact": "item_artifact",
    "item_artifact": "item_artifact",
    "ability": "item_artifact",
}


def _normalize_entity(raw: dict[str, Any], default_ch: int = 1) -> dict[str, Any]:
    raw_name = str(
        raw.get("canonical_name") or raw.get("name") or raw.get("entity_id") or "Character"
    ).strip()
    eid = str(raw.get("entity_id") or f"ent_{_slug(raw_name, 'ent')}").strip()
    kind = _ENTITY_KIND_ALIASES.get(
        str(raw.get("kind") or "character").strip().lower(), "character"
    )
    personas = []
    for idx, p in enumerate(raw.get("personas") or []):
        if isinstance(p, dict) and p.get("display_name"):
            personas.append(
                {
                    "persona_id": str(p.get("persona_id") or f"p_{eid}_{idx}"),
                    "display_name": str(p["display_name"]),
                    "known_by_default": bool(p.get("known_by_default", True)),
                }
            )
    if not personas:
        personas = [
            {"persona_id": f"p_{eid}_0", "display_name": raw_name, "known_by_default": True}
        ]
    tracks = []
    for gt in raw.get("growth_tracks") or []:
        if isinstance(gt, dict) and gt.get("track_id"):
            tracks.append(
                {
                    "track_id": str(gt["track_id"]),
                    "tiers": [str(t) for t in (gt.get("tiers") or [])],
                }
            )
    return {
        "entity_id": eid,
        "kind": kind,
        "multiplicity": "unique",
        "canonical_name": raw_name,
        "growth_tracks": tracks,
        "personas": personas,
    }


def _split_chapter_text_segments(
    chapter_text: str, max_chars: int = MAX_CHAPTER_SOURCE_CHARS
) -> list[str]:
    """Split oversized chapters along paragraph boundaries without truncating trailing text."""
    if len(chapter_text) <= max_chars:
        return [chapter_text]

    segments: list[str] = []
    buf: list[str] = []
    cur_len = 0
    for para in chapter_text.splitlines():
        p_len = len(para) + 1
        if p_len > max_chars:
            if buf:
                segments.append("\n".join(buf))
                buf = []
                cur_len = 0
            for pos in range(0, len(para), max_chars):
                segments.append(para[pos : pos + max_chars])
            continue
        if cur_len + p_len > max_chars and buf:
            segments.append("\n".join(buf))
            buf = [para]
            cur_len = p_len
        else:
            buf.append(para)
            cur_len += p_len
    if buf:
        segments.append("\n".join(buf))
    return segments or [chapter_text]


def _merge_segment_extractions(seg_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge multi-segment JSON extractions for long (>MAX_CHAPTER_SOURCE_CHARS) chapters."""
    if len(seg_outputs) == 1:
        return seg_outputs[0]

    merged: dict[str, Any] = {
        "pov_actor": next(
            (str(o.get("pov_actor")).strip() for o in seg_outputs if o.get("pov_actor")),
            "protagonist",
        ),
        "temporal_mode": next(
            (str(o.get("temporal_mode")).strip() for o in seg_outputs if o.get("temporal_mode")),
            "present",
        ),
        "chapter_goal": next(
            (str(o.get("chapter_goal")).strip() for o in seg_outputs if o.get("chapter_goal")), ""
        ),
        "core_conflict": next(
            (str(o.get("core_conflict")).strip() for o in seg_outputs if o.get("core_conflict")), ""
        ),
        "turning_point": next(
            (
                str(o.get("turning_point")).strip()
                for o in reversed(seg_outputs)
                if o.get("turning_point")
            ),
            "",
        ),
        "chapter_hook": next(
            (
                str(o.get("chapter_hook")).strip()
                for o in reversed(seg_outputs)
                if o.get("chapter_hook")
            ),
            "",
        ),
        "plot_summary": "；".join(
            str(o.get("plot_summary")).strip()
            for o in seg_outputs
            if str(o.get("plot_summary") or "").strip()
        ),
        "active_zones": [],
        "present_entities": [],
        "key_events": [],
        "state_deltas": [],
        "character_developments": [],
        "foreshadow_ops": [],
        "concept_updates": [],
        "factual_anchors": [],
        "new_entities": [],
    }
    list_keys = (
        "active_zones",
        "present_entities",
        "key_events",
        "state_deltas",
        "character_developments",
        "foreshadow_ops",
        "concept_updates",
        "factual_anchors",
        "new_entities",
    )
    for out in seg_outputs:
        for k in list_keys:
            val = out.get(k)
            if isinstance(val, list):
                merged[k].extend(val)
    return merged


def _coerce_actor_names(raw: Any) -> list[str]:
    """Normalize string, list, or stringified-list actor references into clean names."""
    items: list[str] = []
    if raw is None:
        return items
    if isinstance(raw, (list, tuple)):
        for elem in raw:
            items.extend(_coerce_actor_names(elem))
        return items

    text = str(raw).strip()
    if not text:
        return items
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple)):
                return _coerce_actor_names(parsed)
        except (ValueError, SyntaxError):
            text = text.strip("[]")
    for part in re.split(r"[;；,，、]+", text):
        cleaned = re.sub(r"^(?:末段转为|切换为|视角转为)", "", part).strip().strip("'\"")
        if cleaned:
            items.append(cleaned)
    return items


def _resolve_or_register_entity(
    state: dict[str, Any],
    sm: StateMachine,
    raw_ref: str,
    *,
    default_ch: int = 1,
) -> str:
    """Resolve existing entity by id, canonical_name, or persona display_name before registering."""
    ref = str(raw_ref or "").strip()
    if not ref:
        return "protagonist"
    if ref in state["entities"]:
        return ref
    for eid, ent in state["entities"].items():
        if ent.get("canonical_name") == ref:
            return str(eid)
        if any(p.get("display_name") == ref for p in (ent.get("personas") or [])):
            return str(eid)
    norm_ent = _normalize_entity({"canonical_name": ref}, default_ch=default_ch)
    eid_str = str(norm_ent["entity_id"])
    if eid_str not in state["entities"]:
        state["entities"][eid_str] = norm_ent
        sm.register_entity(norm_ent)
    return eid_str


def _infer_zone_scope(zone_id: str, volume_title: str, explicit_scope: str | None = None) -> str:
    if explicit_scope in ("primary_world", "subworld_instance", "upper_realm", "lower_realm"):
        return explicit_scope
    joined = f"{zone_id} {volume_title}"
    if any(
        k in joined for k in ("副本", "任务世界", "六道", "试炼", "幻境", "秘境", "芥子", "封神")
    ):
        return "subworld_instance"
    if any(k in joined for k in ("仙界", "仙域", "灵界", "天界", "神界", "飞升", "上界", "真仙")):
        return "upper_realm"
    return "primary_world"


def _infer_realm_tier(v_idx: int, volume_title: str, zones: list[str]) -> str:
    joined = f"{volume_title} {' '.join(zones)}"
    if any(k in joined for k in ("仙界", "仙域", "真仙", "彼岸", "道果")):
        return "upper_realm:immortal"
    if any(k in joined for k in ("灵界", "法身", "外景", "化神")):
        return "mid_realm:spirit"
    if any(k in joined for k in ("副本", "轮回", "六道", "试炼", "封神")):
        return "subworld_instance"
    return f"volume_{v_idx}"
