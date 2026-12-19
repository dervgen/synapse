"""RFC 0104 rolling full-book structure & chapter-outline extractor with <=16K working memory."""

from __future__ import annotations

import ast
import copy
import hashlib
import os
import re
from pathlib import Path
from typing import Any

from .genre_profiles import detect_genre_profiles, enrich_concept_entry
from .ingest_corpus import (
    ingest_corpus_file,
    make_evidence_quote,
    strip_embedded_postscript_commentary,
)
from .llm_backend import BackendError, ExtractorBackend
from .outline_contracts import (
    BOOK_STRUCTURE_VERSION,
    CHAPTER_OUTLINE_VERSION,
    _compact_chapter_outline_for_budget,
    _slug,
    _trunc,
    extract_concept_candidates,
    project_structure_and_outlines_to_world_package,
    validate_book_structure,
    validate_chapter_outline_book,
)
from .state_machine import StateMachine, _estimate_tokens
from .world_distiller import distill_world_setting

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
    import json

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


class FullBookExtractor:
    """Rolling full-book extractor with <=16K working memory, concept accumulation, and atomic checkpoints."""

    def __init__(
        self,
        backend: ExtractorBackend,
        *,
        work_id: str | None = None,
        book_title: str | None = None,
        checkpoint_every: int = 10,
        max_working_memory_tokens: int = WORKING_MEMORY_TOKEN_BUDGET,
        genre_profiles: list[str] | None = None,
    ) -> None:
        self.backend = backend
        self.work_id = work_id
        self.book_title = book_title
        self.checkpoint_every = max(1, int(checkpoint_every))
        self.max_working_memory_tokens = max(2048, int(max_working_memory_tokens))
        self.genre_profiles = list(genre_profiles) if genre_profiles else None

    def _make_initial_state(
        self,
        *,
        work_id: str,
        book_title: str,
        corpus_result: dict[str, Any],
    ) -> dict[str, Any]:
        chapters_raw = corpus_result.get("chapters") or []
        corpus_samples: list[list[Any]] = []
        if chapters_raw:
            step = max(1, len(chapters_raw) // 16)
            for pos in range(0, len(chapters_raw), step):
                ch_item = chapters_raw[pos]
                ch_txt = "\n".join(
                    str(ck.get("text", "")) for ck in (ch_item.get("raw_scene_chunks") or [])
                )[:1200]
                if ch_txt.strip():
                    corpus_samples.append([pos + 1, ch_txt])
                if len(corpus_samples) >= 16:
                    break
        sample_blob = "\n".join(txt for _c, txt in corpus_samples)
        detected_profiles = detect_genre_profiles(
            sample_blob, explicit_profiles=self.genre_profiles
        )
        return {
            "work_id": work_id,
            "book_title": book_title,
            "source_stats": copy.deepcopy(corpus_result["source_stats"]),
            "ontology_7d": _default_ontology_7d(),
            "genre_profiles": detected_profiles,
            "style_genome": _default_style_genome(work_id, corpus_result.get("chapters") or []),
            "macro_epochs": [
                {
                    "epoch_id": "ep_vol_1",
                    "label": "Initial Narrative Epoch",
                    "start_chapter": 1,
                    "end_chapter": max(
                        1, int(corpus_result["source_stats"].get("total_chapters", 1))
                    ),
                }
            ],
            "versioned_rules": [],
            "zones": {},
            "entities": {
                "protagonist": _normalize_entity(
                    {"entity_id": "protagonist", "kind": "character", "canonical_name": "主角"}
                )
            },
            "concept_glossary": {},
            "foreshadow_threads": {},
            "numerical_invariants": [],
            "evidence": [],
            "volumes": {},
            "chapters": {},
            "failed_chapters": {},
            "completed_chapters": [],
            "dead_entities": [],
            "_entity_activity": {},
            "_corpus_samples": corpus_samples,
        }

    def _restore_state_machine(self, state: dict[str, Any]) -> StateMachine:
        sm = StateMachine(snapshot_stride=25)
        for ent in (state.get("entities") or {}).values():
            sm.register_entity(ent)
        ordered = [
            state["chapters"][k] for k in sorted(state["chapters"].keys(), key=lambda x: int(x))
        ]
        for idx, ch in enumerate(ordered):
            if str(ch.get("temporal_mode", "present")) != "present":
                continue
            scene_stub = {
                "scene_id": f"replay_ch_{ch['chapter_index']}",
                "chronological_index": idx,
                "discourse_index": idx,
                "temporal_mode": "present",
                "chapter_ref": {"volume": ch["volume_index"], "chapter": ch["chapter_index"]},
                "zone_id": (ch.get("active_zones") or ["zone_main"])[0],
                "pov_actor": ch.get("pov_actor", "protagonist"),
                "state_deltas": ch.get("state_deltas") or [],
            }
            for sd in scene_stub["state_deltas"]:
                eid = str(sd.get("entity_id", ""))
                if eid and eid not in sm.entities:
                    sm.register_entity(_normalize_entity({"entity_id": eid, "canonical_name": eid}))
            sm.apply_scene(scene_stub)
        return sm

    def _build_working_memory(
        self,
        *,
        state: dict[str, Any],
        chapter_index: int,
        volume_index: int,
        volume_title: str,
        chapter_title: str,
        chapter_text: str,
        candidates: list[dict[str, str]],
    ) -> tuple[dict[str, Any], int]:
        """Build 4-layer bounded working memory guaranteed <= max_working_memory_tokens."""
        glossary: dict[str, dict[str, Any]] = state["concept_glossary"]
        cand_terms = {c["term"] for c in candidates}

        matched_ranked: list[tuple[tuple[int, int, int, int, int, str], dict[str, Any]]] = []
        for cid, entry in glossary.items():
            term = entry["canonical_term"]
            aliases = set(entry.get("aliases") or [])
            direct_hit = term in cand_terms or bool(aliases & cand_terms) or term in chapter_text
            is_pillar = entry["maturity_stage"] in ("core_pillar", "promoted_to_entity_or_rule")
            mentions = list(entry.get("mention_chapters") or [entry["first_seen_chapter"]])
            last_ch = int(mentions[-1])
            recent_hit = abs(chapter_index - last_ch) <= 30
            if direct_hit or is_pillar or recent_hit:
                matched_ranked.append(
                    (
                        (
                            0 if direct_hit else 1,
                            0 if recent_hit else 1,
                            -last_ch,
                            -len(mentions),
                            int(entry["first_seen_chapter"]),
                            cid,
                        ),
                        {
                            "concept_id": cid,
                            "canonical_term": term,
                            "category": entry["category"],
                            "canonical_group": entry.get("canonical_group", "lore_event"),
                            "sub_kind": entry.get("sub_kind", "general_concept"),
                            "maturity_stage": entry["maturity_stage"],
                            "current_definition": entry.get("current_definition", ""),
                            "recent_facts": list(entry.get("progressive_facts") or [])[-3:],
                        },
                    )
                )
        matched_ranked.sort(key=lambda item: item[0])
        matched_concepts = [card for _rank, card in matched_ranked[:24]]

        completed_nums = sorted(int(k) for k in state["chapters"] if int(k) < chapter_index)
        recent_chapters = [
            {
                "chapter_index": state["chapters"][str(num)]["chapter_index"],
                "chapter_title": state["chapters"][str(num)]["chapter_title"],
                "plot_summary": state["chapters"][str(num)]["plot_summary"],
                "chapter_hook": state["chapters"][str(num)].get("chapter_hook", ""),
            }
            for num in completed_nums[-2:]
        ]

        activity = state.get("_entity_activity") or {}

        def _entity_rank(ent: dict[str, Any]) -> tuple[int, int, int, int, str]:
            eid = str(ent["entity_id"])
            names = [str(ent.get("canonical_name") or "")] + [
                str(p.get("display_name") or "")
                for p in (ent.get("personas") or [])
                if isinstance(p, dict)
            ]
            in_text = any(nm and nm in chapter_text for nm in names)
            act = activity.get(eid) or {}
            last_ch = int(act.get("last_ch") or 0)
            same_vol = int(act.get("last_vol") or 0) == volume_index
            recent = same_vol or (last_ch > 0 and abs(chapter_index - last_ch) <= 30)
            count = int(act.get("count") or 0)
            return (
                0 if (in_text or eid == "protagonist") else 1,
                0 if recent else 1,
                -last_ch,
                -count,
                eid,
            )

        active_entities = [
            {
                "entity_id": ent["entity_id"],
                "canonical_name": ent["canonical_name"],
                "personas": [p["display_name"] for p in (ent.get("personas") or [])],
            }
            for ent in sorted(state["entities"].values(), key=_entity_rank)[:24]
        ]

        wm: dict[str, Any] = {
            "layer_a_macro_spine": {
                "book_title": state["book_title"],
                "genre_profiles": list(state.get("genre_profiles") or []),
                "volume_index": volume_index,
                "volume_title": volume_title,
                "ontology_7d": state["ontology_7d"],
                "active_rules": [r["rule_id"] for r in (state["versioned_rules"] or [])[:12]],
            },
            "layer_b_sliding_context": {
                "recent_chapters": recent_chapters,
                "active_entities": active_entities,
                "open_threads": [
                    {"thread_id": t["thread_id"], "description": t["description"][:100]}
                    for t in list(state["foreshadow_threads"].values())[:10]
                    if t.get("status") in ("planted", "reinforced", "open")
                ],
            },
            "layer_c_matched_concepts": matched_concepts,
            "layer_d_chapter_target": {
                "chapter_index": chapter_index,
                "chapter_title": chapter_title,
                "source_char_count": len(chapter_text),
                "detected_candidates": [c["term"] for c in candidates[:16]],
            },
        }

        # Iteratively shed secondary context if tokens exceed working memory cap.
        tokens = _estimate_tokens(wm)
        if tokens > self.max_working_memory_tokens:
            wm["layer_b_sliding_context"]["recent_chapters"] = recent_chapters[-1:]
            wm["layer_c_matched_concepts"] = matched_concepts[:10]
            wm["layer_b_sliding_context"]["active_entities"] = active_entities[:10]
            tokens = _estimate_tokens(wm)
        if tokens > self.max_working_memory_tokens:
            wm["layer_b_sliding_context"]["open_threads"] = []
            wm["layer_c_matched_concepts"] = [
                {"concept_id": c["concept_id"], "canonical_term": c["canonical_term"]}
                for c in matched_concepts[:8]
            ]
            tokens = _estimate_tokens(wm)
        return wm, tokens

    def _upsert_concept(
        self,
        state: dict[str, Any],
        *,
        term: str,
        category: str,
        chapter_num: int,
        fact: str,
        update_type: str = "seed",
        promoted_ref: str | None = None,
        canonical_group: str | None = None,
        sub_kind: str | None = None,
    ) -> str:
        clean_term = _trunc(term, 64)
        cid = f"concept_{_slug(clean_term, 'term')}"
        glossary = state["concept_glossary"]
        cat = category if category in _VALID_CATEGORIES else "concept"
        clean_fact = _trunc(fact or f"Ch.{chapter_num} mention", 160)
        profiles = state.get("genre_profiles") or ()

        if cid not in glossary:
            entry = {
                "concept_id": cid,
                "canonical_term": clean_term,
                "aliases": [],
                "category": cat,
                "first_seen_chapter": chapter_num,
                "mention_chapters": [chapter_num],
                "maturity_stage": "promoted_to_entity_or_rule" if promoted_ref else "seed_mention",
                "current_definition": _trunc(clean_fact, 240),
                "progressive_facts": [{"chapter": chapter_num, "fact": clean_fact}],
                "promoted_to_ref": promoted_ref,
                "evidence_ids": [],
            }
            if canonical_group:
                entry["canonical_group"] = canonical_group
            if sub_kind:
                entry["sub_kind"] = sub_kind
            enrich_concept_entry(entry, profiles)
            glossary[cid] = entry
            return cid

        entry = glossary[cid]
        if canonical_group and not entry.get("canonical_group"):
            entry["canonical_group"] = canonical_group
        if sub_kind and not entry.get("sub_kind"):
            entry["sub_kind"] = sub_kind
        enrich_concept_entry(entry, profiles)
        if chapter_num not in entry["mention_chapters"]:
            entry["mention_chapters"].append(chapter_num)
            entry["mention_chapters"].sort()

        if chapter_num < entry["first_seen_chapter"]:
            entry["first_seen_chapter"] = chapter_num

        if not any(
            pf["chapter"] == chapter_num and pf["fact"] == clean_fact
            for pf in entry["progressive_facts"]
        ):
            entry["progressive_facts"].append({"chapter": chapter_num, "fact": clean_fact})
            entry["progressive_facts"].sort(key=lambda pf: pf["chapter"])

        if len(clean_fact) > len(entry.get("current_definition", "")) * 0.6 or update_type in (
            "elaborate",
            "promote",
        ):
            entry["current_definition"] = _trunc(clean_fact, 240)

        if promoted_ref or update_type == "promote":
            entry["maturity_stage"] = "promoted_to_entity_or_rule"
            entry["promoted_to_ref"] = (
                promoted_ref
                or entry.get("promoted_to_ref")
                or f"entities:{_slug(clean_term, 'ent')}"
            )
        elif (update_type == "elaborate" and len(entry["mention_chapters"]) >= 3) or len(
            entry["mention_chapters"]
        ) >= 8:
            if entry["maturity_stage"] != "promoted_to_entity_or_rule":
                entry["maturity_stage"] = "core_pillar"
        elif (len(entry["mention_chapters"]) >= 2 or update_type == "elaborate") and entry[
            "maturity_stage"
        ] == "seed_mention":
            entry["maturity_stage"] = "partially_explained"

        return cid

    def _extract_single_chapter(
        self,
        *,
        state: dict[str, Any],
        sm: StateMachine,
        volume_index: int,
        volume_title: str,
        chapter_index: int,
        discourse_index: int,
        chapter_title: str,
        chapter_text: str,
        extraction_route: str,
    ) -> tuple[dict[str, Any], int]:
        narrative_text = strip_embedded_postscript_commentary(chapter_text)
        existing_terms = [
            t
            for entry in state["concept_glossary"].values()
            for t in ([entry["canonical_term"], *list(entry.get("aliases") or [])])
        ]
        candidates = extract_concept_candidates(
            narrative_text,
            existing_terms=existing_terms,
            genre_profiles=state.get("genre_profiles"),
        )
        wm, wm_tokens = self._build_working_memory(
            state=state,
            chapter_index=chapter_index,
            volume_index=volume_index,
            volume_title=volume_title,
            chapter_title=chapter_title,
            chapter_text=narrative_text,
            candidates=candidates,
        )

        # Split oversized chapters along paragraph boundaries cleanly (no silent truncation).
        segments = _split_chapter_text_segments(narrative_text, max_chars=MAX_CHAPTER_SOURCE_CHARS)
        import json

        seg_outputs: list[dict[str, Any]] = []
        prior_summary = ""
        for seg_idx, seg_text in enumerate(segments, start=1):
            seg_header = ""
            if len(segments) > 1:
                seg_header = (
                    f"SEGMENT: {seg_idx}/{len(segments)}\nPRIOR_SEGMENT_SUMMARY: {prior_summary}\n"
                )
            prompt = (
                f"CHAPTER_INDEX: {chapter_index}\n"
                f"VOLUME_INDEX: {volume_index} ({volume_title})\n"
                f"CHAPTER_TITLE: {chapter_title}\n"
                f"{seg_header}"
                f"WORKING_MEMORY_JSON:\n{json.dumps(wm, ensure_ascii=False)}\n\n"
                "REQUIRED_JSON_KEYS: chapter_goal, core_conflict, turning_point, chapter_hook, plot_summary, "
                "pov_actor (single primary character string), active_zones (list of strings), present_entities (list of character strings), "
                "key_events (list of {event_id, location_zone, participants, causal_trigger, summary, outcome}), "
                "state_deltas (list of {op: move_zone|tier_change|transfer_item|destroy_item|learn_secret|relation_shift|status_change|entity_death|resurrect|reveal_persona_link, entity_id, value, target_id, item_id, persona_a, persona_b}), "
                "character_developments (list of {entity_id, state_change, psychological_shift, epistemic_gain}), "
                "foreshadow_ops (list of {id, op: plant|reinforce|payoff|subvert, description}; use payoff/subvert ONLY for thread_id listed in WORKING_MEMORY open_threads or planted in this chapter), "
                "concept_updates (list of {canonical_term, category, update_type: seed|elaborate|apply|promote, fact}), "
                "factual_anchors (list of {term, value_or_note}), "
                "new_entities (list of {entity_id, canonical_name, kind: character|faction|creature|item_artifact, personas: [{persona_id, display_name, known_by_default}]}).\n\n"
                f"SOURCE_TEXT:\n{seg_text}"
            )
            seg_res = self.backend.generate_json(
                system_prompt=_SYSTEM_PROMPT_CHAPTER, user_prompt=prompt
            )
            seg_outputs.append(seg_res)
            if seg_res.get("plot_summary"):
                prior_summary = _trunc(str(seg_res["plot_summary"]), 240)
        raw_out = _merge_segment_extractions(seg_outputs)

        # Register newly surfaced entities first, deduplicating canonical names cleanly.
        for raw_ent in raw_out.get("new_entities") or []:
            if isinstance(raw_ent, dict):
                norm_ent = _normalize_entity(raw_ent, default_ch=chapter_index)
                existing_eid = next(
                    (
                        eid
                        for eid, ent in state["entities"].items()
                        if eid == norm_ent["entity_id"]
                        or ent.get("canonical_name") == norm_ent["canonical_name"]
                    ),
                    None,
                )
                if existing_eid is None:
                    state["entities"][norm_ent["entity_id"]] = norm_ent
                    sm.register_entity(norm_ent)

        pov_candidates = _coerce_actor_names(raw_out.get("pov_actor"))
        pov_actor = _resolve_or_register_entity(
            state,
            sm,
            pov_candidates[0] if pov_candidates else "protagonist",
            default_ch=chapter_index,
        )

        active_zones = [
            str(z).strip() for z in (raw_out.get("active_zones") or ["zone_main"]) if str(z).strip()
        ] or ["zone_main"]
        ep_id = f"ep_vol_{volume_index}"
        explicit_scope = str(raw_out.get("realm_scope") or "").strip() or None
        for zid in active_zones:
            z_entry = state["zones"].setdefault(
                zid,
                {
                    "zone_id": zid,
                    "label": zid,
                    "realm_scope": _infer_zone_scope(zid, volume_title, explicit_scope),
                    "epoch_ids": [],
                    "first_seen_chapter": chapter_index,
                    "last_seen_chapter": chapter_index,
                },
            )
            ep_list = z_entry.setdefault("epoch_ids", [])
            if ep_id not in ep_list:
                ep_list.append(ep_id)
            z_entry["first_seen_chapter"] = min(
                int(z_entry.get("first_seen_chapter", chapter_index)), chapter_index
            )
            z_entry["last_seen_chapter"] = max(
                int(z_entry.get("last_seen_chapter", chapter_index)), chapter_index
            )

        raw_present = _coerce_actor_names(raw_out.get("present_entities")) or [pov_actor]
        present_entities: list[str] = []
        for actor_ref in raw_present:
            resolved_id = _resolve_or_register_entity(
                state, sm, actor_ref, default_ch=chapter_index
            )
            if resolved_id not in present_entities:
                present_entities.append(resolved_id)
        for extra_pov in pov_candidates[1:]:
            resolved_extra = _resolve_or_register_entity(
                state, sm, extra_pov, default_ch=chapter_index
            )
            if resolved_extra not in present_entities:
                present_entities.append(resolved_extra)

        activity = state.setdefault("_entity_activity", {})
        for eid_seen in [pov_actor, *present_entities]:
            prev_act = activity.get(eid_seen) or {}
            activity[eid_seen] = {
                "last_ch": chapter_index,
                "last_vol": volume_index,
                "count": int(prev_act.get("count") or 0) + 1,
            }

        # Merge deterministic candidates + LLM concept_updates into concept_glossary.
        touched: list[dict[str, Any]] = []
        touched_seen: set[str] = set()
        llm_updates_by_term: dict[str, dict[str, Any]] = {}
        for cu in raw_out.get("concept_updates") or []:
            if isinstance(cu, dict) and cu.get("canonical_term"):
                llm_updates_by_term[str(cu["canonical_term"]).strip()] = cu

        llm_terms = set(llm_updates_by_term.keys())
        for cand in candidates:
            term = cand["term"]
            # If LLM extracted a clean proper-noun canonical suffix (e.g. "黑夜女神教会"),
            # suppress longer regex fragments ending with that exact suffix (e.g. "入黑夜女神教会").
            if any(term != lt and len(term) > len(lt) and term.endswith(lt) for lt in llm_terms):
                continue
            cu = llm_updates_by_term.pop(term, None)
            utype = str(
                (cu or {}).get("update_type")
                or (
                    "elaborate"
                    if f"concept_{_slug(term, 'term')}" in state["concept_glossary"]
                    else "seed"
                )
            )
            if utype not in ("seed", "elaborate", "apply", "promote"):
                utype = "elaborate"
            fact = str(
                (cu or {}).get("fact") or f"Ch.{chapter_index} 提及「{cand['surface_form']}」"
            )
            cid = self._upsert_concept(
                state,
                term=term,
                category=str((cu or {}).get("category") or cand["category"]),
                chapter_num=chapter_index,
                fact=fact,
                update_type=utype,
                promoted_ref=(cu or {}).get("promoted_to_ref"),
                canonical_group=cand.get("canonical_group"),
                sub_kind=cand.get("sub_kind"),
            )
            if cid not in touched_seen:
                touched_seen.add(cid)
                touched.append(
                    {
                        "concept_id": cid,
                        "canonical_term": state["concept_glossary"][cid]["canonical_term"],
                        "update_type": utype,
                        "note": _trunc(fact, 160),
                    }
                )

        for term, cu in llm_updates_by_term.items():
            utype = str(cu.get("update_type") or "seed")
            if utype not in ("seed", "elaborate", "apply", "promote"):
                utype = "seed"
            fact = str(cu.get("fact") or f"Ch.{chapter_index} concept mention")
            cid = self._upsert_concept(
                state,
                term=term,
                category=str(cu.get("category") or "concept"),
                chapter_num=chapter_index,
                fact=fact,
                update_type=utype,
                promoted_ref=cu.get("promoted_to_ref"),
            )
            if cid not in touched_seen:
                touched_seen.add(cid)
                touched.append(
                    {
                        "concept_id": cid,
                        "canonical_term": state["concept_glossary"][cid]["canonical_term"],
                        "update_type": utype,
                        "note": _trunc(fact, 160),
                    }
                )

        pov_display = str(
            (state["entities"].get(pov_actor) or {}).get("canonical_name") or pov_actor
        )
        key_events: list[dict[str, Any]] = []
        for idx, ev in enumerate(raw_out.get("key_events") or [], start=1):
            if not isinstance(ev, dict):
                continue
            parts = _coerce_actor_names(ev.get("participants")) or [pov_display]
            ev_obj: dict[str, Any] = {
                "event_id": str(ev.get("event_id") or f"ev_{chapter_index}_{idx}"),
                "location_zone": str(ev.get("location_zone") or active_zones[0]),
                "participants": parts,
                "summary": _trunc(str(ev.get("summary") or chapter_title), 160)
                or _trunc(chapter_title, 160),
            }
            if ev.get("causal_trigger"):
                ev_obj["causal_trigger"] = _trunc(str(ev["causal_trigger"]), 120)
            if ev.get("outcome"):
                ev_obj["outcome"] = _trunc(str(ev["outcome"]), 140)
            if ev.get("dialogue_key_points"):
                ev_obj["dialogue_key_points"] = [
                    _trunc(str(d), 120) for d in ev["dialogue_key_points"][:4]
                ]
            if ev.get("sensory_cues"):
                ev_obj["sensory_cues"] = [_trunc(str(s), 80) for s in ev["sensory_cues"][:3]]
            key_events.append(ev_obj)

        if not key_events:
            key_events = [
                {
                    "event_id": f"ev_{chapter_index}_1",
                    "location_zone": active_zones[0],
                    "participants": [pov_display],
                    "summary": _trunc(str(raw_out.get("plot_summary") or chapter_title), 160),
                }
            ]

        dead_set = set(state.get("dead_entities") or [])
        raw_deltas = [sd for sd in (raw_out.get("state_deltas") or []) if isinstance(sd, dict)]
        pre_resurrect_eids: set[str] = set()
        state_deltas: list[dict[str, Any]] = []
        # Lift explicit cross-chapter resurrect deltas ahead of same-chapter active deltas cleanly.
        for sd in raw_deltas:
            if str(sd.get("op") or "").strip() == "resurrect":
                raw_eid = str(sd.get("entity_id") or "").strip()
                eid = (
                    _resolve_or_register_entity(state, sm, raw_eid, default_ch=chapter_index)
                    if raw_eid
                    else ""
                )
                if eid and eid in dead_set:
                    dead_set.remove(eid)
                    pre_resurrect_eids.add(eid)
                    clean_res: dict[str, Any] = {"op": "resurrect", "entity_id": eid}
                    for opt_k in (
                        "target_id",
                        "item_id",
                        "slot_id",
                        "track_id",
                        "observer_id",
                        "persona_a",
                        "persona_b",
                        "rule_id",
                        "superseded_by",
                        "from",
                        "to",
                        "value",
                        "travel_mode",
                    ):
                        if sd.get(opt_k) is not None:
                            clean_res[opt_k] = str(sd[opt_k])
                    state_deltas.append(clean_res)

        for sd in raw_deltas:
            op = str(sd.get("op") or "").strip()
            raw_eid = str(sd.get("entity_id") or "").strip()
            eid = (
                _resolve_or_register_entity(state, sm, raw_eid, default_ch=chapter_index)
                if raw_eid
                else ""
            )
            if op == "resurrect" and eid in pre_resurrect_eids:
                continue
            if op in _VALID_STATE_OPS and eid and (op == "resurrect" or eid not in dead_set):
                clean_sd: dict[str, Any] = {"op": op, "entity_id": eid}
                for opt_k in (
                    "target_id",
                    "item_id",
                    "slot_id",
                    "track_id",
                    "observer_id",
                    "persona_a",
                    "persona_b",
                    "rule_id",
                    "superseded_by",
                    "from",
                    "to",
                    "value",
                    "travel_mode",
                ):
                    if sd.get(opt_k) is not None:
                        clean_sd[opt_k] = str(sd[opt_k])
                if sd.get("delta") is not None:
                    clean_sd["delta"] = float(sd["delta"])
                if op == "entity_death":
                    dead_set.add(eid)
                elif op == "resurrect" and eid in dead_set:
                    dead_set.remove(eid)
                state_deltas.append(clean_sd)
        state["dead_entities"] = sorted(dead_set)

        foreshadow_ops: list[dict[str, Any]] = []
        for fop in raw_out.get("foreshadow_ops") or []:
            if not isinstance(fop, dict) or not fop.get("id"):
                continue
            tid = str(fop["id"]).strip()
            op = str(fop.get("op") or "plant").strip()
            if op not in ("plant", "reinforce", "payoff", "subvert"):
                op = "plant"
            foreshadow_ops.append({"id": tid, "op": op})
            explicit_desc = str(
                fop.get("description") or fop.get("summary") or fop.get("note") or ""
            ).strip()
            fallback_desc = _trunc(
                explicit_desc or str(raw_out.get("chapter_hook") or key_events[0]["summary"]), 240
            )
            th = state["foreshadow_threads"].setdefault(
                tid,
                {
                    "thread_id": tid,
                    "description": fallback_desc,
                    "plant_chapter": chapter_index,
                    "reinforce_chapters": [],
                    "payoff_chapter": None,
                    "status": "open",
                },
            )
            if explicit_desc and th.get("description") in (
                "",
                _trunc(str(raw_out.get("chapter_hook") or key_events[0]["summary"]), 240),
            ):
                th["description"] = _trunc(explicit_desc, 240)
            if op == "plant":
                th["plant_chapter"] = min(th["plant_chapter"], chapter_index)
                if th["status"] == "open":
                    th["status"] = "planted"
            elif op == "reinforce":
                if chapter_index not in th["reinforce_chapters"]:
                    th["reinforce_chapters"].append(chapter_index)
                if th["status"] in ("open", "planted"):
                    th["status"] = "reinforced"
            elif op == "payoff":
                th["payoff_chapter"] = max(chapter_index, th["plant_chapter"])
                th["status"] = "paid_off"
            elif op == "subvert":
                th["payoff_chapter"] = max(chapter_index, th["plant_chapter"])
                th["status"] = "subverted"

        char_devs: list[dict[str, Any]] = []
        for dev in raw_out.get("character_developments") or []:
            if isinstance(dev, dict) and dev.get("entity_id") and dev.get("state_change"):
                item: dict[str, Any] = {
                    "entity_id": str(dev["entity_id"]),
                    "state_change": _trunc(str(dev["state_change"]), 160),
                }
                for opt_f in ("psychological_shift", "relationship_delta", "epistemic_gain"):
                    if dev.get(opt_f):
                        item[opt_f] = _trunc(str(dev[opt_f]), 160)
                char_devs.append(item)

        anchors: list[dict[str, Any]] = []
        seen_anchor_terms: set[str] = set()
        for anc in raw_out.get("factual_anchors") or []:
            if isinstance(anc, dict) and anc.get("term") and anc.get("value_or_note"):
                t = _trunc(str(anc["term"]), 64)
                if t not in seen_anchor_terms:
                    seen_anchor_terms.add(t)
                    anchors.append(
                        {"term": t, "value_or_note": _trunc(str(anc["value_or_note"]), 160)}
                    )
        # Only backfill deterministic candidate anchors when the backend returned none.
        if not anchors:
            for cand in candidates[:8]:
                if cand["term"] not in seen_anchor_terms:
                    seen_anchor_terms.add(cand["term"])
                    anchors.append(
                        {
                            "term": _trunc(cand["term"], 64),
                            "value_or_note": _trunc(f"Ch.{chapter_index}出现专有概念", 160),
                        }
                    )

        quote_sample = make_evidence_quote(chapter_text)
        ev_id = f"ev_ch_{chapter_index}"
        ev_rec = {
            "evidence_id": ev_id,
            "chapter": chapter_index,
            "para_start": 0,
            "para_end": 0,
            "quote": quote_sample,
        }
        if not any(e["evidence_id"] == ev_id for e in state["evidence"]):
            state["evidence"].append(ev_rec)

        temporal_mode = str(raw_out.get("temporal_mode") or "present")
        if temporal_mode not in ("present", "flashback", "dream_hypothetical", "unreliable_claim"):
            temporal_mode = "present"
        route = (
            extraction_route
            if extraction_route in ("full_extract", "compact_trace", "light_extract")
            else "full_extract"
        )

        ch_outline: dict[str, Any] = {
            "volume_index": volume_index,
            "chapter_index": chapter_index,
            "chapter_title": _trunc(chapter_title, 160) or f"Chapter {chapter_index}",
            "arc_id": f"arc_vol_{volume_index}",
            "discourse_index": discourse_index,
            "temporal_mode": temporal_mode,
            "pov_actor": pov_actor,
            "active_zones": active_zones,
            "present_entities": present_entities,
            "active_epoch_id": f"ep_vol_{volume_index}",
            "extraction_route": route,
            "chapter_goal": _trunc(str(raw_out.get("chapter_goal") or chapter_title), 160),
            "core_conflict": _trunc(str(raw_out.get("core_conflict") or "推动线索与冲突"), 160),
            "turning_point": _trunc(str(raw_out.get("turning_point") or ""), 160),
            "chapter_hook": _trunc(str(raw_out.get("chapter_hook") or ""), 160),
            "plot_summary": _trunc(
                str(raw_out.get("plot_summary") or key_events[0]["summary"]), 600
            ),
            "key_events": key_events,
            "state_deltas": state_deltas,
            "character_developments": char_devs,
            "foreshadow_ops": foreshadow_ops,
            "concepts_touched": touched,
            "factual_anchors": anchors[:12],
            "evidence_refs": [ev_rec],
            "source_char_count": max(1, len(chapter_text)),
            "outline_char_count": 1,
            "compression_ratio": 0.01,
        }
        ch_outline = _compact_chapter_outline_for_budget(ch_outline, max_ratio=0.34)

        if temporal_mode == "present" and state_deltas:
            sm.apply_scene(
                {
                    "scene_id": f"extract_ch_{chapter_index}",
                    "chronological_index": discourse_index,
                    "discourse_index": discourse_index,
                    "temporal_mode": "present",
                    "chapter_ref": {"volume": volume_index, "chapter": chapter_index},
                    "zone_id": active_zones[0],
                    "pov_actor": pov_actor,
                    "state_deltas": state_deltas,
                }
            )

        return ch_outline, wm_tokens

    def _finalize_outputs(
        self, state: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        ordered_chapters = [
            state["chapters"][k] for k in sorted(state["chapters"].keys(), key=lambda x: int(x))
        ]
        total_chapters = max(
            len(ordered_chapters),
            max((int(c["chapter_index"]) for c in ordered_chapters), default=1),
        )

        volumes_out: list[dict[str, Any]] = []
        story_arcs_out: list[dict[str, Any]] = []
        macro_epochs_out: list[dict[str, Any]] = []
        chapters_by_vol: dict[int, list[dict[str, Any]]] = {}
        for ch in ordered_chapters:
            chapters_by_vol.setdefault(int(ch["volume_index"]), []).append(ch)

        if not chapters_by_vol:
            chapters_by_vol[1] = []

        for v_idx in sorted(chapters_by_vol.keys()):
            v_chs = chapters_by_vol[v_idx]
            v_meta = state["volumes"].get(str(v_idx)) or {"title": f"Volume {v_idx}"}
            v_title_str = str(v_meta.get("title") or f"Volume {v_idx}")
            c_min = min((int(c["chapter_index"]) for c in v_chs), default=1)
            c_max = max((int(c["chapter_index"]) for c in v_chs), default=1)
            arc_id = f"arc_vol_{v_idx}"
            ep_id = f"ep_vol_{v_idx}"
            zones_seen: list[Any] = []
            ents_seen: list[Any] = []
            goals: list[Any] = []
            conflicts: list[Any] = []
            for c in v_chs:
                for z in c.get("active_zones") or []:
                    if z not in zones_seen:
                        zones_seen.append(z)
                for e in c.get("present_entities") or []:
                    if e not in ents_seen:
                        ents_seen.append(e)
                if len(goals) < 3 and c.get("chapter_goal"):
                    goals.append(c["chapter_goal"])
                if len(conflicts) < 3 and c.get("core_conflict"):
                    conflicts.append(c["core_conflict"])

            macro_epochs_out.append(
                {
                    "epoch_id": ep_id,
                    "label": _trunc(v_title_str, 80) or f"Volume {v_idx}",
                    "start_chapter": c_min,
                    "end_chapter": max(c_min, c_max),
                    "realm_tier": _infer_realm_tier(v_idx, v_title_str, zones_seen),
                }
            )
            volumes_out.append(
                {
                    "volume_index": v_idx,
                    "title": v_title_str,
                    "chapter_range": [c_min, c_max],
                    "dominant_epoch_id": ep_id,
                    "arc_ids": [arc_id],
                    "ending_state_summary": _trunc(
                        v_chs[-1]["plot_summary"] if v_chs else f"Volume {v_idx}", 400
                    ),
                }
            )
            story_arcs_out.append(
                {
                    "arc_id": arc_id,
                    "volume_index": v_idx,
                    "title": v_title_str,
                    "chapter_range": [c_min, c_max],
                    "arc_goal": _trunc(" / ".join(goals) or f"Volume {v_idx} Goal", 200),
                    "central_conflict": _trunc(
                        " / ".join(conflicts) or "Core narrative conflict", 240
                    ),
                    "climax_chapter": c_max,
                    "turning_points": [
                        _trunc(c["turning_point"], 160) for c in v_chs if c.get("turning_point")
                    ][:5],
                    "resolution_summary": _trunc(
                        v_chs[-1].get("plot_summary", f"Completed {c_min}..{c_max}")
                        if v_chs
                        else f"Completed {c_min}..{c_max}",
                        400,
                    ),
                    "key_zones": zones_seen[:20],
                    "key_entities": ents_seen[:20],
                    "payoff_thread_ids": [
                        t["thread_id"]
                        for t in state["foreshadow_threads"].values()
                        if t.get("status") == "paid_off"
                    ],
                }
            )

        glossary_list = sorted(
            state["concept_glossary"].values(),
            key=lambda c: (int(c["first_seen_chapter"]), str(c["concept_id"])),
        )
        book_structure: dict[str, Any] = {
            "structure_version": BOOK_STRUCTURE_VERSION,
            "work_id": state["work_id"],
            "book_title": state["book_title"],
            "ontology_7d": copy.deepcopy(state["ontology_7d"]),
            "genre_profiles": list(state.get("genre_profiles") or ["general_fiction"]),
            "growth_tracks": list(state.get("growth_tracks") or []),
            "style_genome": copy.deepcopy(state["style_genome"]),
            "world": {
                "wgp_version": "2.0.0",
                "world_id": f"w_{state['work_id']}",
                "world_name": state["book_title"],
            },
            "volumes": volumes_out,
            "story_arcs": story_arcs_out,
            "macro_epochs": macro_epochs_out
            or [
                {
                    "epoch_id": "ep_vol_1",
                    "label": "Full Book Epoch",
                    "start_chapter": 1,
                    "end_chapter": max(1, total_chapters),
                }
            ],
            "versioned_rules": copy.deepcopy(state["versioned_rules"]),
            "zones": sorted(state["zones"].values(), key=lambda z: str(z["zone_id"])),
            "entities": [
                copy.deepcopy(state["entities"][k]) for k in sorted(state["entities"].keys())
            ],
            "concept_glossary": glossary_list,
            "foreshadow_threads": [
                copy.deepcopy(state["foreshadow_threads"][k])
                for k in sorted(state["foreshadow_threads"].keys())
            ],
            "numerical_invariants": copy.deepcopy(state["numerical_invariants"]),
            "evidence": sorted(
                copy.deepcopy(state["evidence"]),
                key=lambda ev: (int(ev["chapter"]), str(ev["evidence_id"])),
            )[:200],
            "source_stats": copy.deepcopy(state["source_stats"]),
        }
        outline_book: dict[str, Any] = {
            "outline_version": CHAPTER_OUTLINE_VERSION,
            "work_id": state["work_id"],
            "total_chapters": max(1, total_chapters),
            "chapters": ordered_chapters,
        }
        samples = [
            (int(pair[0]), str(pair[1]))
            for pair in (state.get("_corpus_samples") or [])
            if isinstance(pair, (list, tuple)) and len(pair) >= 2
        ]
        distill_world_setting(book_structure, outline_book, corpus_samples=samples)
        validate_book_structure(book_structure)
        validate_chapter_outline_book(outline_book, book_structure=book_structure)
        world_package = project_structure_and_outlines_to_world_package(
            book_structure, outline_book
        )
        return book_structure, outline_book, world_package

    def extract_from_corpus(
        self,
        corpus_result: dict[str, Any],
        *,
        out_dir: Path | None = None,
        volume_filter: int | None = None,
        chapter_range: tuple[int, int] | None = None,
        max_chapters: int | None = None,
        resume: bool = False,
        retry_failed: bool = False,
        stop_after_chapter: int | None = None,
    ) -> dict[str, Any]:
        """Extract BookStructure + ChapterOutlineBook + WorldPackage across target chapters."""
        import json

        resolved_work_id = (
            self.work_id or f"work_{str(corpus_result['source_stats'].get('sha256', 'local'))[:12]}"
        )
        resolved_title = self.book_title or resolved_work_id

        checkpoint_path = (out_dir / "checkpoints" / "checkpoint.json") if out_dir else None
        if resume and checkpoint_path and checkpoint_path.is_file():
            state = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        else:
            state = self._make_initial_state(
                work_id=resolved_work_id,
                book_title=resolved_title,
                corpus_result=corpus_result,
            )

        sm = self._restore_state_machine(state)

        # Assign stable (volume_index, discourse_index, global_chapter_index).
        vol_key_to_idx: dict[int, int] = {}
        target_chapters: list[dict[str, Any]] = []
        for idx, raw_ch in enumerate(corpus_result.get("chapters") or []):
            raw_vol_num = int(raw_ch.get("volume") or 1)
            vol_title = str(
                raw_ch.get("volume_title") or raw_ch.get("volume") or f"第{raw_vol_num}卷"
            ).strip()
            if raw_vol_num not in vol_key_to_idx:
                vol_key_to_idx[raw_vol_num] = len(vol_key_to_idx) + 1
            v_idx = vol_key_to_idx[raw_vol_num]
            existing_vol = state["volumes"].get(str(v_idx)) or {}
            best_title = (
                vol_title
                if (raw_ch.get("volume_title") or not existing_vol.get("title"))
                else str(existing_vol["title"])
            )
            state["volumes"][str(v_idx)] = {"volume_index": v_idx, "title": best_title}

            # Global unique monotonic chapter index for ChapterOutlineBook contract.
            c_idx = idx + 1
            if volume_filter is not None and v_idx != volume_filter:
                continue
            if chapter_range is not None and not (chapter_range[0] <= c_idx <= chapter_range[1]):
                continue
            text = "\n".join(
                str(ck.get("text", "")) for ck in (raw_ch.get("raw_scene_chunks") or [])
            )
            if not text.strip():
                text = str(raw_ch.get("title") or f"Chapter {c_idx}")
            target_chapters.append(
                {
                    "volume_index": v_idx,
                    "volume_title": vol_title,
                    "chapter_index": c_idx,
                    "discourse_index": idx,
                    "chapter_title": str(raw_ch.get("title") or f"第{c_idx}章"),
                    "chapter_text": text,
                    "route": str(raw_ch.get("route") or "full_extract"),
                }
            )

        if max_chapters is not None:
            target_chapters = target_chapters[: max(0, int(max_chapters))]

        wm_peak = 0
        processed_count = 0
        for item in target_chapters:
            c_idx = item["chapter_index"]
            c_key = str(c_idx)
            if stop_after_chapter is not None and c_idx > stop_after_chapter:
                break

            already_done = c_key in state["chapters"]
            is_failed = c_key in state["failed_chapters"]
            if retry_failed:
                if not is_failed:
                    continue
            elif already_done or is_failed:
                continue

            try:
                ch_outline, wm_tokens = self._extract_single_chapter(
                    state=state,
                    sm=sm,
                    volume_index=item["volume_index"],
                    volume_title=item["volume_title"],
                    chapter_index=c_idx,
                    discourse_index=item["discourse_index"],
                    chapter_title=item["chapter_title"],
                    chapter_text=item["chapter_text"],
                    extraction_route=item["route"],
                )
                wm_peak = max(wm_peak, wm_tokens)
                state["chapters"][c_key] = ch_outline
                state["failed_chapters"].pop(c_key, None)
                if c_idx not in state["completed_chapters"]:
                    state["completed_chapters"].append(c_idx)
                    state["completed_chapters"].sort()
                processed_count += 1
            except (BackendError, ValueError) as exc:
                state["failed_chapters"][c_key] = {"chapter_index": c_idx, "error": str(exc)[:400]}
                if checkpoint_path:
                    atomic_write_json(checkpoint_path, state)
                continue

            if checkpoint_path and (processed_count % self.checkpoint_every == 0):
                atomic_write_json(checkpoint_path, state)

        if checkpoint_path:
            atomic_write_json(checkpoint_path, state)
        if out_dir:
            failed_file = out_dir / "failed_chapters.json"
            if state["failed_chapters"]:
                atomic_write_json(failed_file, state["failed_chapters"])
            elif failed_file.is_file():
                failed_file.unlink()

        book_structure, outline_book, world_package = self._finalize_outputs(state)

        bs_bytes = json.dumps(book_structure, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ob_bytes = json.dumps(outline_book, ensure_ascii=False, sort_keys=True).encode("utf-8")
        if out_dir:
            atomic_write_json(out_dir / "book_structure.json", book_structure)
            atomic_write_json(out_dir / "chapter_outlines.json", outline_book)
            atomic_write_json(out_dir / "world_package.json", world_package)

        return {
            "work_id": resolved_work_id,
            "processed_chapters": processed_count,
            "total_extracted_chapters": len(outline_book["chapters"]),
            "failed_chapters": dict(state["failed_chapters"]),
            "working_memory_peak_tokens": wm_peak,
            "concept_count": len(book_structure["concept_glossary"]),
            "book_structure_sha256": hashlib.sha256(bs_bytes).hexdigest(),
            "chapter_outlines_sha256": hashlib.sha256(ob_bytes).hexdigest(),
            "book_structure": book_structure,
            "chapter_outlines": outline_book,
            "world_package": world_package,
            "backend_stats": dict(self.backend.stats),
        }

    def extract_file(
        self,
        corpus_path: Path,
        *,
        out_dir: Path | None = None,
        volume_filter: int | None = None,
        chapter_range: tuple[int, int] | None = None,
        max_chapters: int | None = None,
        resume: bool = False,
        retry_failed: bool = False,
        stop_after_chapter: int | None = None,
    ) -> dict[str, Any]:
        """Ingest corpus file cleanly and execute full-book extraction."""
        corpus_result = ingest_corpus_file(corpus_path)
        if not self.book_title:
            self.book_title = corpus_path.stem
        return self.extract_from_corpus(
            corpus_result,
            out_dir=out_dir,
            volume_filter=volume_filter,
            chapter_range=chapter_range,
            max_chapters=max_chapters,
            resume=resume,
            retry_failed=retry_failed,
            stop_after_chapter=stop_after_chapter,
        )
