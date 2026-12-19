"""RFC 0104 bidirectional WorldPackage <-> BookStructure/ChapterOutlineBook bridge."""

from __future__ import annotations

import copy
from typing import Any

from ._outline_lexicon import (
    BOOK_STRUCTURE_VERSION,
    CHAPTER_OUTLINE_VERSION,
    _slug,
    _trunc,
)
from ._outline_validation import (
    _compact_chapter_outline_for_budget,
    extract_concept_candidates,
    validate_book_structure,
    validate_chapter_outline_book,
)
from .genre_profiles import (
    enrich_concept_entry,
)
from .ingest_corpus import make_evidence_quote
from .merge_world import merge_world_package, validate_world_package


def compile_world_package_to_structure_and_outlines(
    world_package: dict[str, Any],
    corpus_result: dict[str, Any] | None = None,
    *,
    book_title: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert an RFC 0095 WorldPackage into validated (BookStructure, ChapterOutlineBook)."""
    validate_world_package(world_package)

    work_id = str(world_package["work_id"])
    world_obj = world_package.get("world") or {}
    resolved_title = str(book_title or world_obj.get("world_name") or work_id)
    l1 = world_package["layer_1_substrate"]
    l2 = world_package.get("layer_2_entities") or []
    l3_scenes = sorted(
        list((world_package.get("layer_3_ledger") or {}).get("scenes") or []),
        key=lambda s: (int(s.get("discourse_index", 0)), int(s.get("chronological_index", 0))),
    )
    src_stats = copy.deepcopy(world_package["source_stats"])
    epochs = copy.deepcopy(l1.get("epochs") or [])
    rules = copy.deepcopy(l1.get("versioned_rules") or [])
    corpus_by_chapter: dict[int, dict[str, Any]] = {
        int(ch.get("chapter", 1)): ch for ch in ((corpus_result or {}).get("chapters") or [])
    }

    scenes_by_ch: dict[int, list[dict[str, Any]]] = {}
    for sc in l3_scenes:
        cref = sc.get("chapter_ref") or {}
        c_num = max(1, int(cref.get("chapter", 1)))
        scenes_by_ch.setdefault(c_num, []).append(sc)

    all_chapter_nums = sorted(set(scenes_by_ch.keys()) | set(corpus_by_chapter.keys()) | {1})
    total_chapters = max(
        int(src_stats.get("total_chapters", len(all_chapter_nums))), max(all_chapter_nums)
    )
    avg_src_chars = max(
        120, int(src_stats.get("total_chars", 1200)) // max(1, len(all_chapter_nums))
    )

    # Accumulate zones, foreshadow threads, and concept glossary from rules/tracks/scenes/corpus.
    seen_zones: dict[str, dict[str, Any]] = {}
    threads_map: dict[str, dict[str, Any]] = {}
    concept_map: dict[str, dict[str, Any]] = {}

    def _add_concept(
        term: str,
        *,
        category: str,
        chapter: int,
        fact: str,
        maturity: str = "seed_mention",
        promoted_ref: str | None = None,
    ) -> str:
        clean_term = _trunc(term, 64)
        cid = f"concept_{_slug(clean_term, 'term')}"
        if cid not in concept_map:
            entry = {
                "concept_id": cid,
                "canonical_term": clean_term,
                "aliases": [],
                "category": category
                if category
                in (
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
                )
                else "concept",
                "first_seen_chapter": chapter,
                "mention_chapters": [chapter],
                "maturity_stage": maturity,
                "current_definition": _trunc(fact, 240),
                "progressive_facts": [{"chapter": chapter, "fact": _trunc(fact, 160)}],
                "promoted_to_ref": promoted_ref,
                "evidence_ids": [],
            }
            enrich_concept_entry(entry)
            concept_map[cid] = entry
        else:
            entry = concept_map[cid]
            mention_chs = entry["mention_chapters"]
            assert isinstance(mention_chs, list)
            if chapter not in mention_chs:
                mention_chs.append(chapter)
                mention_chs.sort()
            first_seen = entry["first_seen_chapter"]
            assert isinstance(first_seen, int)
            prog_facts = entry["progressive_facts"]
            assert isinstance(prog_facts, list)
            if chapter >= first_seen:
                last_ch = int(prog_facts[-1]["chapter"]) if prog_facts else 0
                if chapter >= last_ch and not any(
                    pf["chapter"] == chapter and pf["fact"] == _trunc(fact, 160)
                    for pf in prog_facts
                ):
                    prog_facts.append({"chapter": chapter, "fact": _trunc(fact, 160)})
            if promoted_ref:
                entry["maturity_stage"] = "promoted_to_entity_or_rule"
                entry["promoted_to_ref"] = promoted_ref
            elif len(mention_chs) >= 2 and entry["maturity_stage"] == "seed_mention":
                entry["maturity_stage"] = "partially_explained"
        return cid

    for rule in rules:
        rid = str(rule["rule_id"])
        span = rule.get("effective_span") or {}
        r_ch = max(1, int(span.get("start_chapter", 1)))
        _add_concept(
            rid,
            category="power_system"
            if rule.get("category") in ("combat", "cultivation", "occult")
            else "concept",
            chapter=r_ch,
            fact=_trunc(str(rule.get("formal_expr", rid)), 150),
            maturity="promoted_to_entity_or_rule",
            promoted_ref=f"versioned_rules:{rid}",
        )

    for ent in l2:
        eid = str(ent["entity_id"])
        for gt in ent.get("growth_tracks") or []:
            tid = str(gt.get("track_id", ""))
            if tid:
                tiers = ", ".join(str(t) for t in (gt.get("tiers") or []))
                _add_concept(
                    tid,
                    category="power_system",
                    chapter=1,
                    fact=_trunc(f"{ent['canonical_name']} track {tid}: {tiers or tid}", 150),
                    maturity="promoted_to_entity_or_rule",
                    promoted_ref=f"entities:{eid}",
                )

    chapters_out: list[dict[str, Any]] = []
    volumes_acc: dict[int, dict[str, Any]] = {}
    ev_counter = 0

    for d_idx, c_num in enumerate(all_chapter_nums):
        ch_scenes = scenes_by_ch.get(c_num, [])
        c_corpus = corpus_by_chapter.get(c_num) or {}
        vol_idx = 1
        if ch_scenes:
            vol_idx = max(1, int((ch_scenes[0].get("chapter_ref") or {}).get("volume", 1)))
        raw_vol_title = str(c_corpus.get("volume") or f"Volume {vol_idx}")
        vol_info = volumes_acc.setdefault(
            vol_idx,
            {
                "volume_index": vol_idx,
                "title": raw_vol_title,
                "chapters": [],
                "zones": [],
                "entities": [],
                "goals": [],
                "conflicts": [],
            },
        )
        vol_info["chapters"].append(c_num)

        src_chars = max(1, int(c_corpus.get("char_count") or avg_src_chars))
        ch_title = str(c_corpus.get("title") or f"Chapter {c_num}")
        present_scenes = [
            sc for sc in ch_scenes if str(sc.get("temporal_mode", "present")) == "present"
        ]
        primary_scene = (
            present_scenes[0] if present_scenes else (ch_scenes[0] if ch_scenes else None)
        )
        temporal_mode = (
            str(primary_scene.get("temporal_mode", "present")) if primary_scene else "present"
        )
        pov_actor = (
            str(primary_scene.get("pov_actor", l2[0]["entity_id"] if l2 else "narrator"))
            if primary_scene
            else (str(l2[0]["entity_id"]) if l2 else "narrator")
        )

        active_zones: list[str] = []
        present_entities: list[str] = []
        key_events: list[dict[str, Any]] = []
        state_deltas: list[dict[str, Any]] = []
        foreshadow_ops: list[dict[str, Any]] = []
        concepts_touched: list[dict[str, Any]] = []
        factual_anchors: list[dict[str, Any]] = []
        touched_ids: set[str] = set()

        chunk_text = "\n".join(
            str(ck.get("text", "")) for ck in (c_corpus.get("raw_scene_chunks") or [])
        )
        for cand in extract_concept_candidates(chunk_text):
            cid = _add_concept(
                cand["term"],
                category=cand["category"],
                chapter=c_num,
                fact=f"Ch.{c_num} mention ({cand['surface_form']})",
            )
            if cid not in touched_ids:
                touched_ids.add(cid)
                concepts_touched.append(
                    {
                        "concept_id": cid,
                        "canonical_term": concept_map[cid]["canonical_term"],
                        "update_type": "seed"
                        if len(concept_map[cid]["mention_chapters"]) == 1
                        else "elaborate",
                    }
                )
            factual_anchors.append(
                {
                    "term": _trunc(cand["term"], 64),
                    "value_or_note": _trunc(f"Ch.{c_num} concept", 160),
                }
            )

        for sc in ch_scenes:
            zid = str(sc.get("zone_id") or "zone_default")
            if zid not in seen_zones:
                seen_zones[zid] = {"zone_id": zid, "label": zid}
            if zid not in active_zones:
                active_zones.append(zid)
            if zid not in vol_info["zones"]:
                vol_info["zones"].append(zid)

            sc_parts = [str(p) for p in (sc.get("participants") or [])] + [
                str(sc.get("pov_actor", ""))
            ]
            for p in sc_parts:
                if p and p not in present_entities:
                    present_entities.append(p)
                if p and p not in vol_info["entities"]:
                    vol_info["entities"].append(p)

            if sc.get("scene_goal"):
                vol_info["goals"].append(str(sc["scene_goal"]))
            if sc.get("obstacle"):
                vol_info["conflicts"].append(str(sc["obstacle"]))

            for beat in sc.get("beats") or []:
                ev_counter += 1
                action = str(beat.get("action") or "Scene action")
                b_parts = [str(p) for p in (beat.get("participants") or [pov_actor])]
                for p in b_parts:
                    if p not in present_entities:
                        present_entities.append(p)
                dialogue_pts = [
                    _trunc(
                        f"{d.get('speaker', '')}->{d.get('target', '')}: {d.get('intent', '')}", 120
                    )
                    for d in (beat.get("dialogue_intents") or [])
                ]
                ev_item: dict[str, Any] = {
                    "event_id": str(beat.get("beat_id") or f"ev_{c_num}_{ev_counter}"),
                    "location_zone": zid,
                    "participants": b_parts or [pov_actor],
                    "summary": _trunc(action, 160),
                }
                if dialogue_pts:
                    ev_item["dialogue_key_points"] = dialogue_pts
                cues = [str(c) for c in (beat.get("sensory_cues") or []) if str(c).strip()]
                if cues:
                    ev_item["sensory_cues"] = [_trunc(c, 80) for c in cues[:3]]
                key_events.append(ev_item)

                fop = beat.get("foreshadow_op")
                if isinstance(fop, dict) and fop.get("id"):
                    foreshadow_ops.append({"id": str(fop["id"]), "op": str(fop["op"])})
                    tid = str(fop["id"])
                    tentry = threads_map.setdefault(
                        tid,
                        {
                            "thread_id": tid,
                            "description": _trunc(action, 240),
                            "plant_chapter": c_num,
                            "reinforce_chapters": [],
                            "payoff_chapter": None,
                            "status": "open",
                        },
                    )
                    op = str(fop["op"])
                    if op == "plant":
                        tentry["plant_chapter"] = min(tentry["plant_chapter"], c_num)
                        if tentry["status"] == "open":
                            tentry["status"] = "planted"
                    elif op == "reinforce":
                        if c_num not in tentry["reinforce_chapters"]:
                            tentry["reinforce_chapters"].append(c_num)
                        if tentry["status"] in ("open", "planted"):
                            tentry["status"] = "reinforced"
                    elif op == "payoff":
                        tentry["payoff_chapter"] = max(c_num, tentry["plant_chapter"])
                        tentry["status"] = "paid_off"
                    elif op == "subvert":
                        tentry["payoff_chapter"] = max(c_num, tentry["plant_chapter"])
                        tentry["status"] = "subverted"

            sc_mode = str(sc.get("temporal_mode", "present"))
            for sd in sc.get("state_deltas") or []:
                anchor_term = str(
                    sd.get("item_id") or sd.get("rule_id") or sd.get("entity_id") or sd["op"]
                )
                anchor_note = _trunc(
                    f"{sd['op']}:{sd.get('to') or sd.get('value') or sd.get('persona_b') or sd['entity_id']}",
                    160,
                )
                if sc_mode == temporal_mode:
                    state_deltas.append(copy.deepcopy(sd))
                else:
                    anchor_note = _trunc(f"[{sc_mode}] {anchor_note}", 160)
                factual_anchors.append(
                    {"term": _trunc(anchor_term, 64), "value_or_note": anchor_note}
                )

        if not key_events:
            key_events = [
                {
                    "event_id": f"ev_{c_num}_1",
                    "location_zone": active_zones[0] if active_zones else "zone_default",
                    "participants": [pov_actor],
                    "summary": _trunc(f"Chapter {c_num}: {ch_title}", 160),
                }
            ]
        if not active_zones:
            active_zones = ["zone_default"]
            seen_zones.setdefault(
                "zone_default", {"zone_id": "zone_default", "label": "zone_default"}
            )
        if not present_entities:
            present_entities = [pov_actor]

        goals = [str(s.get("scene_goal")) for s in ch_scenes if s.get("scene_goal")]
        conflicts = [str(s.get("obstacle")) for s in ch_scenes if s.get("obstacle")]
        summary_text = "；".join(ev["summary"] for ev in key_events[:3]) or ch_title

        ch_outline: dict[str, Any] = {
            "volume_index": vol_idx,
            "chapter_index": c_num,
            "chapter_title": ch_title,
            "arc_id": f"arc_vol_{vol_idx}",
            "discourse_index": d_idx,
            "temporal_mode": temporal_mode
            if temporal_mode in ("present", "flashback", "dream_hypothetical", "unreliable_claim")
            else "present",
            "pov_actor": pov_actor,
            "active_zones": active_zones,
            "present_entities": present_entities,
            "active_epoch_id": str(epochs[0]["epoch_id"]) if epochs else "ep_default",
            "extraction_route": str(c_corpus.get("route") or "full_extract"),
            "chapter_goal": _trunc(" / ".join(goals) if goals else ch_title, 160),
            "core_conflict": _trunc(" / ".join(conflicts) if conflicts else "推进主线冲突", 160),
            "plot_summary": _trunc(summary_text, 600),
            "key_events": key_events,
            "state_deltas": state_deltas,
            "foreshadow_ops": foreshadow_ops,
            "concepts_touched": concepts_touched,
            "factual_anchors": factual_anchors[:8],
            "source_char_count": src_chars,
            "outline_char_count": 1,
            "compression_ratio": 0.01,
        }
        if ch_scenes and ch_scenes[0].get("charge"):
            ch_outline["climax_charge"] = copy.deepcopy(ch_scenes[0]["charge"])

        ch_outline = _compact_chapter_outline_for_budget(ch_outline)
        chapters_out.append(ch_outline)

    volumes_out: list[dict[str, Any]] = []
    story_arcs_out: list[dict[str, Any]] = []
    for v_idx in sorted(volumes_acc.keys()):
        vdata = volumes_acc[v_idx]
        c_min, c_max = min(vdata["chapters"]), max(vdata["chapters"])
        arc_id = f"arc_vol_{v_idx}"
        volumes_out.append(
            {
                "volume_index": v_idx,
                "title": vdata["title"],
                "chapter_range": [c_min, c_max],
                "dominant_epoch_id": str(epochs[0]["epoch_id"]) if epochs else "ep_default",
                "arc_ids": [arc_id],
                "ending_state_summary": _trunc(
                    f"Volume {v_idx} completes ch {c_min}..{c_max}.", 400
                ),
            }
        )
        story_arcs_out.append(
            {
                "arc_id": arc_id,
                "volume_index": v_idx,
                "title": vdata["title"],
                "chapter_range": [c_min, c_max],
                "arc_goal": _trunc(" / ".join(vdata["goals"][:2]) or vdata["title"], 200),
                "central_conflict": _trunc(
                    " / ".join(vdata["conflicts"][:2]) or "核心对抗与成长", 240
                ),
                "climax_chapter": c_max,
                "resolution_summary": _trunc(f"Covers chapters {c_min}-{c_max}.", 400),
                "key_zones": vdata["zones"],
                "key_entities": vdata["entities"],
                "payoff_thread_ids": [
                    tid for tid, t in threads_map.items() if t["status"] == "paid_off"
                ],
            }
        )

    numerical_invariants: list[dict[str, Any]] = []
    for idx, rule in enumerate(rules, start=1):
        numerical_invariants.append(
            {
                "invariant_id": f"inv_rule_{idx}",
                "domain": "power_tier",
                "canonical_statement": _trunc(
                    f"{rule['rule_id']}: {rule.get('formal_expr', '')}", 240
                ),
                "valid_span": copy.deepcopy(rule["effective_span"]),
                "evidence_ids": [],
            }
        )

    book_structure: dict[str, Any] = {
        "structure_version": BOOK_STRUCTURE_VERSION,
        "work_id": work_id,
        "book_title": resolved_title,
        "ontology_7d": copy.deepcopy(l1["ontology_7d"]),
        "style_genome": copy.deepcopy(world_package["layer_4_style"]),
        "world": copy.deepcopy(world_obj),
        "volumes": volumes_out,
        "story_arcs": story_arcs_out,
        "macro_epochs": epochs,
        "versioned_rules": rules,
        "zones": list(seen_zones.values()),
        "entities": copy.deepcopy(l2),
        "concept_glossary": sorted(
            concept_map.values(), key=lambda c: (c["first_seen_chapter"], c["concept_id"])
        ),
        "foreshadow_threads": sorted(
            threads_map.values(), key=lambda t: (t["plant_chapter"], t["thread_id"])
        ),
        "numerical_invariants": numerical_invariants,
        "evidence": [
            {**copy.deepcopy(ev), "quote": make_evidence_quote(str(ev.get("quote", "")))}
            for ev in (world_package.get("evidence") or [])
        ],
        "source_stats": src_stats,
    }

    outline_book: dict[str, Any] = {
        "outline_version": CHAPTER_OUTLINE_VERSION,
        "work_id": work_id,
        "total_chapters": total_chapters,
        "chapters": chapters_out,
    }

    validate_book_structure(book_structure)
    validate_chapter_outline_book(outline_book, book_structure=book_structure)
    return book_structure, outline_book


def project_structure_and_outlines_to_world_package(
    book_structure: dict[str, Any],
    outline_book: dict[str, Any],
    *,
    visual_anchors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Project (BookStructure, ChapterOutlineBook) back into a validated RFC 0095 WorldPackage."""
    validate_book_structure(book_structure)
    validate_chapter_outline_book(outline_book, book_structure=book_structure)

    work_id = str(book_structure["work_id"])
    world_obj = copy.deepcopy(
        book_structure.get("world")
        or {
            "wgp_version": "2.0.0",
            "world_id": f"w_{work_id}",
            "world_name": book_structure["book_title"],
        }
    )
    l1 = {
        "ontology_7d": copy.deepcopy(book_structure["ontology_7d"]),
        "epochs": copy.deepcopy(book_structure["macro_epochs"]),
        "versioned_rules": copy.deepcopy(book_structure.get("versioned_rules") or []),
    }
    l2 = copy.deepcopy(book_structure.get("entities") or [])
    l4 = copy.deepcopy(
        book_structure.get("style_genome")
        or {
            "genome_version": "1.2.0",
            "work_id": work_id,
            "narrative_voice": "third_person_limited",
            "avg_sentence_len": 24.0,
            "dialogue_ratio": 0.35,
        }
    )

    scenes: list[dict[str, Any]] = []
    ordered_chapters = sorted(
        outline_book.get("chapters") or [], key=lambda c: int(c["discourse_index"])
    )
    for chrono_counter, ch in enumerate(ordered_chapters):
        ch_num = int(ch["chapter_index"])
        vol_num = int(ch["volume_index"])
        zone_default = str((ch.get("active_zones") or ["zone_default"])[0])
        deltas = copy.deepcopy(ch.get("state_deltas") or [])
        fops = copy.deepcopy(ch.get("foreshadow_ops") or [])
        beats: list[dict[str, Any]] = []
        for idx, ev in enumerate(ch.get("key_events") or []):
            beat: dict[str, Any] = {
                "beat_id": str(ev["event_id"]),
                "participants": list(ev.get("participants") or [ch["pov_actor"]]),
                "action": _trunc(str(ev["summary"]), 120),
            }
            if idx < len(fops):
                beat["foreshadow_op"] = copy.deepcopy(fops[idx])
            if ev.get("sensory_cues"):
                beat["sensory_cues"] = list(ev["sensory_cues"])
            beats.append(beat)

        scene_entry: dict[str, Any] = {
            "scene_id": f"s_v{vol_num}_c{ch_num}_{chrono_counter}",
            "chronological_index": chrono_counter,
            "discourse_index": chrono_counter,
            "temporal_mode": ch["temporal_mode"],
            "chapter_ref": {"volume": vol_num, "chapter": ch_num},
            "zone_id": zone_default,
            "pov_actor": str(ch["pov_actor"]),
            "participants": list(ch.get("present_entities") or [ch["pov_actor"]]),
            "scene_goal": _trunc(ch["chapter_goal"], 200),
            "obstacle": _trunc(ch["core_conflict"], 200),
            "beats": beats,
            "state_deltas": deltas,
        }
        if ch.get("climax_charge"):
            scene_entry["charge"] = copy.deepcopy(ch["climax_charge"])
        scenes.append(scene_entry)

    l3 = {
        "ledger_version": "1.2.0",
        "snapshot_stride": 25,
        "scenes": scenes,
    }

    resolved_anchors = copy.deepcopy(visual_anchors)
    if resolved_anchors is None:
        max_ch = max(1, int(outline_book["total_chapters"]))
        target_id = (
            str(l2[0]["entity_id"])
            if l2
            else str(
                (book_structure.get("zones") or [{"zone_id": "zone_default"}])[0].get(
                    "zone_id", "zone_default"
                )
            )
        )
        subject_kind = "character" if l2 else "environment_zone"
        resolved_anchors = [
            {
                "anchor_id": f"va_{work_id}_default",
                "asset_uri": f"asset-vault://visual-anchors/{work_id}.json",
                "subject_kind": subject_kind,
                "target_id": target_id,
                "persona_id": None,
                "effective_span": {
                    "epoch_id": "epoch_01",
                    "start_chapter": 1,
                    "end_chapter": max_ch,
                    "superseded_by": None,
                },
                "canonical_priority": "text_first",
                "ontology_7d": copy.deepcopy(book_structure["ontology_7d"]),
                "appearance_attributes": {"key_motifs": [work_id]},
                "visual_text_conflicts": [],
            }
        ]

    evidence = [
        {**copy.deepcopy(ev), "quote": make_evidence_quote(str(ev.get("quote", "")))}
        for ev in (book_structure.get("evidence") or [])
    ]
    if not evidence:
        evidence = [
            {
                "evidence_id": f"ev_{work_id}_1",
                "chapter": 1,
                "para_start": 0,
                "para_end": 0,
                "quote": make_evidence_quote(book_structure["book_title"]),
            }
        ]

    pkg, _conflicts = merge_world_package(
        work_id=work_id,
        world=world_obj,
        layer_1_substrate=l1,
        layer_2_entities=l2,
        layer_3_ledger=l3,
        layer_4_style=l4,
        visual_anchors=resolved_anchors,
        evidence=evidence,
        source_stats=copy.deepcopy(book_structure["source_stats"]),
    )
    return pkg
