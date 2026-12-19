"""Single-chapter extraction pass and finalization helpers for FullBookExtractor."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

from ._fullbook_helpers import (
    _SYSTEM_PROMPT_CHAPTER,
    _VALID_STATE_OPS,
    MAX_CHAPTER_SOURCE_CHARS,
    _coerce_actor_names,
    _infer_realm_tier,
    _infer_zone_scope,
    _merge_segment_extractions,
    _normalize_entity,
    _resolve_or_register_entity,
    _split_chapter_text_segments,
)
from .ingest_corpus import make_evidence_quote, strip_embedded_postscript_commentary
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
from .state_machine import StateMachine
from .world_distiller import distill_world_setting

if TYPE_CHECKING:
    from .fullbook_extractor import FullBookExtractor


def run_single_chapter_extraction(
    self: FullBookExtractor,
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
        resolved_id = _resolve_or_register_entity(state, sm, actor_ref, default_ch=chapter_index)
        if resolved_id not in present_entities:
            present_entities.append(resolved_id)
    for extra_pov in pov_candidates[1:]:
        resolved_extra = _resolve_or_register_entity(state, sm, extra_pov, default_ch=chapter_index)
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
        fact = str((cu or {}).get("fact") or f"Ch.{chapter_index} 提及「{cand['surface_form']}」")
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

    pov_display = str((state["entities"].get(pov_actor) or {}).get("canonical_name") or pov_actor)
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
                anchors.append({"term": t, "value_or_note": _trunc(str(anc["value_or_note"]), 160)})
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
        "plot_summary": _trunc(str(raw_out.get("plot_summary") or key_events[0]["summary"]), 600),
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


def finalize_fullbook_outputs(
    self: FullBookExtractor, state: dict[str, Any]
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
                "central_conflict": _trunc(" / ".join(conflicts) or "Core narrative conflict", 240),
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
        "entities": [copy.deepcopy(state["entities"][k]) for k in sorted(state["entities"].keys())],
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
    world_package = project_structure_and_outlines_to_world_package(book_structure, outline_book)
    return book_structure, outline_book, world_package
