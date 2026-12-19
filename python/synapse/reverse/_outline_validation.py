"""RFC 0104 concept candidate extraction, budget compaction, and contract validation."""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ._outline_lexicon import (
    _ASCII_CONCEPT_RE,
    _BOUNDARY_PREFIX_WORDS,
    _KNOWN_CANONICAL_SUFFIXES,
    MAX_OUTLINE_COMPRESSION_RATIO,
    _clean_candidate_term,
    _is_clean_ascii_concept,
    _is_valid_candidate,
    _trunc,
)
from ._schema_validation import load_schema_validator
from .genre_profiles import (
    canonical_group_for_concept,
    classify_book_title_subkind,
    detect_genre_profiles,
    infer_sub_kind,
    is_clean_profile_candidate,
    profile_scoped_concept_rules,
)
from .ingest_corpus import validate_evidence_record


def extract_concept_candidates(
    text: str,
    existing_terms: Iterable[str] = (),
    *,
    genre_profiles: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically detect early proper-noun lore/title/organization concepts scoped by genre profiles."""
    if not text:
        return []

    explicit_list = [str(p) for p in genre_profiles] if genre_profiles is not None else None
    active_profiles = detect_genre_profiles(text, explicit_profiles=explicit_list)
    scoped_rules = profile_scoped_concept_rules(active_profiles)

    hits: list[tuple[int, dict[str, Any]]] = []
    seen_terms: set[str] = set()

    # 1. Exact/substring match for already accumulated glossary canonical terms & aliases.
    sorted_existing = sorted(
        {str(t).strip() for t in existing_terms if str(t).strip()}, key=len, reverse=True
    )
    for term in sorted_existing:
        pos = text.find(term)
        if pos >= 0 and term not in seen_terms:
            seen_terms.add(term)
            sk = infer_sub_kind("concept", term, active_profiles)
            cg = canonical_group_for_concept("concept", term, sk)
            hits.append(
                (
                    pos,
                    {
                        "term": term,
                        "category": "concept",
                        "surface_form": term,
                        "canonical_group": cg,
                        "sub_kind": sk,
                    },
                )
            )

    # 2. Genre-scoped pattern matching (skipping strict sub-spans of longer exact matches).
    occupied_spans: list[tuple[int, int]] = []
    for category, pattern in scoped_rules:
        for match in pattern.finditer(text):
            m_start, m_end = match.start(), match.end()
            if any(s_pos <= m_start and m_end <= e_pos for s_pos, e_pos in occupied_spans):
                continue
            if category in ("organization", "title_rank", "power_system", "geography"):
                for _ in range(2):
                    changed = False
                    for bw in _BOUNDARY_PREFIX_WORDS:
                        blen = len(bw)
                        win_lo = max(0, m_start - blen + 1)
                        for pos in range(win_lo, m_start + 1):
                            bw_end = pos + blen
                            if m_start < bw_end < m_end and text[pos:bw_end] == bw:
                                rem = text[bw_end:m_end].strip()
                                if any(
                                    rem.endswith(sfx) and len(rem) > len(sfx)
                                    for sfx in _KNOWN_CANONICAL_SUFFIXES
                                ):
                                    m_start = bw_end
                                    changed = True
                                    break
                        if changed:
                            break
                    if not changed:
                        break
            surface = text[m_start:m_end].strip()
            canonical = _clean_candidate_term(surface, category)
            if not _is_valid_candidate(canonical, category):
                continue
            if not is_clean_profile_candidate(canonical, category, active_profiles):
                continue

            resolved_cat = category
            if canonical.startswith("《") and canonical.endswith("》"):
                sub_kind = classify_book_title_subkind(canonical, active_profiles)
                if sub_kind is None or sub_kind == "meta_fiction":
                    continue
                if sub_kind in ("tech_blueprint", "cultivation_manual"):
                    resolved_cat = "item_class"
            else:
                sub_kind = infer_sub_kind(resolved_cat, canonical, active_profiles)

            canonical_group = canonical_group_for_concept(resolved_cat, canonical, sub_kind)
            occupied_spans.append((m_start, m_end))
            if canonical not in seen_terms:
                seen_terms.add(canonical)
                hits.append(
                    (
                        m_start,
                        {
                            "term": canonical,
                            "category": resolved_cat,
                            "surface_form": surface,
                            "canonical_group": canonical_group,
                            "sub_kind": sub_kind,
                        },
                    )
                )

    for match in _ASCII_CONCEPT_RE.finditer(text):
        surface = match.group(0).strip()
        if not _is_clean_ascii_concept(surface):
            continue
        if surface not in seen_terms and 3 <= len(surface) <= 64:
            seen_terms.add(surface)
            sk = infer_sub_kind("concept", surface, active_profiles)
            hits.append(
                (
                    match.start(),
                    {
                        "term": surface,
                        "category": "concept",
                        "surface_form": surface,
                        "canonical_group": canonical_group_for_concept("concept", surface, sk),
                        "sub_kind": sk,
                    },
                )
            )

    hits.sort(key=lambda item: (item[0], -len(item[1]["term"]), item[1]["term"]))
    return [entry for _pos, entry in hits]


def compute_outline_char_count(chapter_outline: dict[str, Any]) -> int:
    """Count visible outline prose chars (excluding JSON punctuation/metadata keys)."""
    total = 0
    for key in ("chapter_goal", "core_conflict", "turning_point", "chapter_hook", "plot_summary"):
        val = chapter_outline.get(key)
        if isinstance(val, str):
            total += len("".join(val.split()))

    for ev in chapter_outline.get("key_events") or []:
        if not isinstance(ev, dict):
            continue
        for field in ("causal_trigger", "summary", "outcome"):
            val = ev.get(field)
            if isinstance(val, str):
                total += len("".join(val.split()))
        for line in ev.get("dialogue_key_points") or []:
            if isinstance(line, str):
                total += len("".join(line.split()))
        for cue in ev.get("sensory_cues") or []:
            if isinstance(cue, str):
                total += len("".join(cue.split()))

    for dev in chapter_outline.get("character_developments") or []:
        if not isinstance(dev, dict):
            continue
        for field in (
            "state_change",
            "psychological_shift",
            "relationship_delta",
            "epistemic_gain",
        ):
            val = dev.get(field)
            if isinstance(val, str):
                total += len("".join(val.split()))

    for touch in chapter_outline.get("concepts_touched") or []:
        if not isinstance(touch, dict):
            continue
        for field in ("canonical_term", "note"):
            val = touch.get(field)
            if isinstance(val, str):
                total += len("".join(val.split()))

    for anchor in chapter_outline.get("factual_anchors") or []:
        if not isinstance(anchor, dict):
            continue
        for field in ("term", "value_or_note"):
            val = anchor.get(field)
            if isinstance(val, str):
                total += len("".join(val.split()))

    return max(1, total)


def validate_book_structure(
    structure: dict[str, Any],
    schema_dir: Path | None = None,
) -> None:
    """Validate BookStructure against Draft-07 schema and semantic invariants."""
    validator = load_schema_validator("wgp_book_structure.schema.json", schema_dir)
    validator.validate(structure)

    volume_indices: list[int] = []
    arc_refs_in_volumes: set[str] = set()
    for vol in structure["volumes"]:
        v_idx = int(vol["volume_index"])
        if v_idx in volume_indices:
            raise ValueError(f"Duplicate volume_index: {v_idx}")
        if volume_indices and v_idx <= volume_indices[-1]:
            raise ValueError(f"volume_index must be strictly increasing, got {v_idx}")
        volume_indices.append(v_idx)
        c_start, c_end = vol["chapter_range"]
        if c_start > c_end:
            raise ValueError(f"Volume {v_idx} chapter_range invalid: {c_start} > {c_end}")
        arc_refs_in_volumes.update(str(a) for a in vol.get("arc_ids", []))

    arc_ids: set[str] = set()
    volume_set = set(volume_indices)
    for arc in structure.get("story_arcs") or []:
        aid = str(arc["arc_id"])
        if aid in arc_ids:
            raise ValueError(f"Duplicate story arc_id: {aid}")
        arc_ids.add(aid)
        if int(arc["volume_index"]) not in volume_set:
            raise ValueError(
                f"StoryArc {aid} references unknown volume_index={arc['volume_index']}"
            )
        a_start, a_end = arc["chapter_range"]
        if a_start > a_end:
            raise ValueError(f"StoryArc {aid} chapter_range invalid: {a_start} > {a_end}")

    missing_arcs = arc_refs_in_volumes - arc_ids
    if missing_arcs:
        raise ValueError(f"Volumes reference missing arc_ids: {sorted(missing_arcs)}")

    seen_concepts: set[str] = set()
    for concept in structure.get("concept_glossary") or []:
        cid = str(concept["concept_id"])
        if cid in seen_concepts:
            raise ValueError(f"Duplicate concept_id: {cid}")
        seen_concepts.add(cid)
        first_seen = int(concept["first_seen_chapter"])
        prev_ch = 0
        for pf in concept.get("progressive_facts") or []:
            ch_num = int(pf["chapter"])
            if ch_num < first_seen:
                raise ValueError(
                    f"Concept {cid} has progressive_fact chapter={ch_num} < first_seen_chapter={first_seen}"
                )
            if ch_num < prev_ch:
                raise ValueError(
                    f"Concept {cid} progressive_facts chapters not monotonic: {prev_ch} -> {ch_num}"
                )
            prev_ch = ch_num
        if (
            concept["maturity_stage"] == "promoted_to_entity_or_rule"
            and not str(concept.get("promoted_to_ref") or "").strip()
        ):
            raise ValueError(
                f"Concept {cid} marked promoted_to_entity_or_rule without promoted_to_ref"
            )

    seen_threads: set[str] = set()
    for thread in structure.get("foreshadow_threads") or []:
        tid = str(thread["thread_id"])
        if tid in seen_threads:
            raise ValueError(f"Duplicate thread_id: {tid}")
        seen_threads.add(tid)
        payoff = thread.get("payoff_chapter")
        if payoff is not None and int(payoff) < int(thread["plant_chapter"]):
            raise ValueError(
                f"ForeshadowThread {tid} payoff_chapter {payoff} < plant_chapter {thread['plant_chapter']}"
            )

    for ev in structure.get("evidence") or []:
        validate_evidence_record(ev)


def validate_chapter_outline_book(
    outline_book: dict[str, Any],
    *,
    book_structure: dict[str, Any] | None = None,
    schema_dir: Path | None = None,
    max_compression_ratio: float = MAX_OUTLINE_COMPRESSION_RATIO,
) -> None:
    """Validate ChapterOutlineBook against Draft-07 schema, anti-bloat ratio, and optional BookStructure."""
    validator = load_schema_validator("wgp_chapter_outline.schema.json", schema_dir)
    validator.validate(outline_book)

    total_chapters = int(outline_book["total_chapters"])
    seen_chapters: set[int] = set()
    prev_discourse = -1

    valid_concept_ids: set[str] | None = None
    valid_volumes: set[int] | None = None
    if book_structure is not None:
        valid_concept_ids = {
            str(c["concept_id"]) for c in (book_structure.get("concept_glossary") or [])
        }
        valid_volumes = {int(v["volume_index"]) for v in (book_structure.get("volumes") or [])}

    for ch in outline_book.get("chapters") or []:
        c_idx = int(ch["chapter_index"])
        d_idx = int(ch["discourse_index"])
        if c_idx > total_chapters:
            raise ValueError(
                f"ChapterOutline chapter_index={c_idx} exceeds total_chapters={total_chapters}"
            )
        if c_idx in seen_chapters:
            raise ValueError(f"Duplicate chapter_index in outline book: {c_idx}")
        seen_chapters.add(c_idx)
        if d_idx <= prev_discourse:
            raise ValueError(
                f"discourse_index must strictly increase, got {d_idx} after {prev_discourse}"
            )
        prev_discourse = d_idx

        src_chars = int(ch["source_char_count"])
        measured_chars = compute_outline_char_count(ch)
        measured_ratio = measured_chars / max(1, src_chars)
        declared_ratio = float(ch.get("compression_ratio", measured_ratio))
        if declared_ratio > max_compression_ratio + 1e-6:
            raise ValueError(
                f"Chapter {c_idx} declared compression_ratio={declared_ratio:.4f} > {max_compression_ratio}"
            )
        if measured_ratio > max_compression_ratio + 1e-6:
            raise ValueError(
                f"Chapter {c_idx} prose bloat detected: measured compression_ratio={measured_ratio:.4f} "
                f"({measured_chars}/{src_chars}) > {max_compression_ratio}"
            )

        if valid_volumes is not None and int(ch["volume_index"]) not in valid_volumes:
            raise ValueError(
                f"Chapter {c_idx} references unknown volume_index={ch['volume_index']}"
            )
        if valid_concept_ids is not None:
            for touch in ch.get("concepts_touched") or []:
                cid = str(touch["concept_id"])
                if cid not in valid_concept_ids:
                    raise ValueError(f"Chapter {c_idx} touches unknown concept_id={cid}")

        for ev in ch.get("evidence_refs") or []:
            validate_evidence_record(ev)


def _compact_chapter_outline_for_budget(
    ch: dict[str, Any], max_ratio: float = 0.34
) -> dict[str, Any]:
    """Ensure a synthesized ChapterOutline fits cleanly within source_char_count * max_ratio."""
    out = copy.deepcopy(ch)
    src_chars = max(1, int(out["source_char_count"]))
    budget = max(4, math.floor(src_chars * max_ratio))
    if compute_outline_char_count(out) <= budget:
        chars = compute_outline_char_count(out)
        out["outline_char_count"] = chars
        out["compression_ratio"] = round(chars / src_chars, 4)
        return out

    # Stepwise shrink auxiliary metadata first without deleting narrative spine or multi-event coverage.
    for ev in out.get("key_events") or []:
        ev.pop("dialogue_key_points", None)
        ev.pop("sensory_cues", None)
    if compute_outline_char_count(out) > budget:
        for touch in out.get("concepts_touched") or []:
            touch.pop("note", None)
        for dev in out.get("character_developments") or []:
            dev.pop("psychological_shift", None)
            dev.pop("relationship_delta", None)
            dev.pop("epistemic_gain", None)
    if compute_outline_char_count(out) > budget:
        out["chapter_goal"] = _trunc(out["chapter_goal"], max(16, budget // 8))
        out["core_conflict"] = _trunc(out["core_conflict"], max(16, budget // 8))
        if out.get("turning_point"):
            out["turning_point"] = _trunc(out["turning_point"], max(16, budget // 10))
        if out.get("chapter_hook"):
            out["chapter_hook"] = _trunc(out["chapter_hook"], max(16, budget // 10))
        for dev in out.get("character_developments") or []:
            dev["state_change"] = _trunc(dev["state_change"], max(16, budget // 12))
    if compute_outline_char_count(out) > budget:
        out["plot_summary"] = _trunc(out["plot_summary"], max(32, int(budget * 0.36)))
        if len(out["key_events"]) > 2:
            out["key_events"] = out["key_events"][:2]
    if compute_outline_char_count(out) > budget:
        out["character_developments"] = []
        for ev in out.get("key_events") or []:
            ev["summary"] = _trunc(
                ev["summary"], max(24, budget // (3 * max(1, len(out["key_events"]))))
            )
            ev.pop("causal_trigger", None)
            ev.pop("outcome", None)
    if compute_outline_char_count(out) > budget and len(out.get("factual_anchors") or []) > 3:
        out["factual_anchors"] = out["factual_anchors"][:3]
    if compute_outline_char_count(out) > budget:
        for anchor in out.get("factual_anchors") or []:
            anchor["value_or_note"] = _trunc(anchor["value_or_note"], max(16, budget // 12))
            anchor["term"] = _trunc(anchor["term"], 24)
    if compute_outline_char_count(out) > budget:
        out["plot_summary"] = _trunc(out["plot_summary"], max(24, budget // 3))
        if len(out["key_events"]) > 1:
            out["key_events"] = [out["key_events"][0]]
        if out["key_events"]:
            out["key_events"][0]["summary"] = _trunc(
                out["key_events"][0]["summary"], max(24, budget // 4)
            )

    chars = compute_outline_char_count(out)
    # Only if an ultra-tiny test fixture had < 80 budget floor would measured > source * 0.35; clamp final string widths.
    hard_cap = max(1, math.floor(int(out["source_char_count"]) * max_ratio))
    if chars > hard_cap:
        out["concepts_touched"] = []
        out["character_developments"] = []
        out["turning_point"] = ""
        out["chapter_hook"] = ""
        out["chapter_goal"] = _trunc(out["chapter_goal"], 12)
        out["core_conflict"] = _trunc(out["core_conflict"], 12)
        out["plot_summary"] = _trunc(out["plot_summary"], max(4, hard_cap // 3))
        if out["key_events"]:
            out["key_events"] = [out["key_events"][0]]
            out["key_events"][0]["summary"] = _trunc(
                out["key_events"][0]["summary"], max(4, hard_cap // 3)
            )
        for anchor in out.get("factual_anchors") or []:
            anchor["value_or_note"] = _trunc(anchor["value_or_note"], 8)
            anchor["term"] = _trunc(anchor["term"], 8)
        chars = compute_outline_char_count(out)
        if chars > hard_cap:
            out["factual_anchors"] = []
            out["chapter_goal"] = ""
            out["core_conflict"] = ""
            half = max(1, (hard_cap - 1) // 2)
            out["plot_summary"] = _trunc(out["plot_summary"], half)
            if out["key_events"]:
                out["key_events"][0]["summary"] = _trunc(out["key_events"][0]["summary"], half)
            chars = compute_outline_char_count(out)

    out["outline_char_count"] = max(1, chars)
    out["compression_ratio"] = round(out["outline_char_count"] / src_chars, 4)
    return out
