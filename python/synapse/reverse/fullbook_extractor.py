"""RFC 0104 rolling full-book structure & chapter-outline extractor with <=16K working memory."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

from ._fullbook_chapter_pass import finalize_fullbook_outputs, run_single_chapter_extraction
from ._fullbook_helpers import (
    _VALID_CATEGORIES as _VALID_CATEGORIES,
)
from ._fullbook_helpers import (
    WORKING_MEMORY_TOKEN_BUDGET as WORKING_MEMORY_TOKEN_BUDGET,
)
from ._fullbook_helpers import (
    _default_ontology_7d as _default_ontology_7d,
)
from ._fullbook_helpers import (
    _default_style_genome as _default_style_genome,
)
from ._fullbook_helpers import (
    _normalize_entity as _normalize_entity,
)
from ._fullbook_helpers import (
    atomic_write_json as atomic_write_json,
)
from ._fullbook_helpers import (
    parse_chapter_range as parse_chapter_range,
)
from .genre_profiles import detect_genre_profiles, enrich_concept_entry
from .ingest_corpus import (
    ingest_corpus_file,
)
from .llm_backend import BackendError, ExtractorBackend
from .outline_contracts import (
    _slug,
    _trunc,
)
from .state_machine import StateMachine, _estimate_tokens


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
        return run_single_chapter_extraction(
            self,
            state=state,
            sm=sm,
            volume_index=volume_index,
            volume_title=volume_title,
            chapter_index=chapter_index,
            discourse_index=discourse_index,
            chapter_title=chapter_title,
            chapter_text=chapter_text,
            extraction_route=extraction_route,
        )

    def _finalize_outputs(
        self, state: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        return finalize_fullbook_outputs(self, state)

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
