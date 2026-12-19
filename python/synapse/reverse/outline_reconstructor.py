"""RFC 0104 spoiler-free 3-tier narrative reconstructor from BookStructure + ChapterOutlineBook."""

from __future__ import annotations

import bisect
import copy
import math
import re
from pathlib import Path
from typing import Any

from .fullbook_extractor import atomic_write_json
from .llm_backend import ExtractorBackend
from .outline_contracts import validate_book_structure, validate_chapter_outline_book
from .state_machine import StateMachine, _estimate_tokens

RECONSTRUCTION_TIERS = ("compact", "standard", "full")
TIER_CHAR_BUDGETS: dict[str, tuple[int, int]] = {
    "compact": (450, 900),
    "standard": (1000, 2000),
    "full": (2200, 3500),
}

_SYSTEM_PROMPT_RECONSTRUCT = (
    "You reconstruct fluent literary novel chapters faithfully from a structured outline.\n"
    "RULES:\n"
    "1. Preserve every canonical proper noun listed under CONCEPT verbatim (never paraphrase or rename them).\n"
    "2. Ground every factual anchor (names, sequences, amounts, clues, injuries, locations).\n"
    "3. STRICT SPOILER ISOLATION: Never mention concepts, persona reveals, or plot facts from chapters after this chapter.\n"
    "4. Respect the requested word/character budget for the active tier."
)

_SYSTEM_PROMPT_REPAIR = (
    "You minimally revise a reconstructed novel chapter so ALL required canonical proper-noun terms and "
    "factual anchors appear accurately verbatim without adding future spoilers or exceeding the tier budget."
)


def _norm_match(text: str) -> str:
    return re.sub(
        r"[\s《》「」『』“”\"'‘’、，。！？；：,.!?;:()（）\[\]【】—…·\-]+", "", str(text or "")
    ).lower()


_BOILERPLATE_MENTION_RE = re.compile(r"^Ch\.\d+\s*提及「[^」]+」$")
_BOILERPLATE_ANCHOR_RE = re.compile(r"^(?:Ch\.\d+\s*出现专有概念|第\d+章提及)$")
_NOTE_STOPCHARS = frozenset(
    "的了是在和与及或而也就都把被让从向对给于等之以其且并该此某即若将已名第章"
)


def _is_boilerplate_fact(fact: str) -> bool:
    return bool(_BOILERPLATE_MENTION_RE.match(str(fact or "").strip()))


def _build_future_term_sets(
    book_structure: dict[str, Any],
    target_chapter: int,
    forbidden_spoilers: list[str],
) -> tuple[set[str], set[str]]:
    """Return (known_norms_le_k, future_only_norms) for spoiler-safe world-setting projection."""
    known_norms: set[str] = set()
    future_norms: set[str] = set()
    for c in book_structure.get("concept_glossary") or []:
        if not isinstance(c, dict) or c.get("sub_kind") == "meta_fiction":
            continue
        fs = int(c.get("first_seen_chapter", 1))
        names = [str(c.get("canonical_term") or "")] + [str(a) for a in (c.get("aliases") or [])]
        for raw_n in names:
            nn = _norm_match(raw_n)
            if len(nn) < 2:
                continue
            if fs <= target_chapter:
                known_norms.add(nn)
            else:
                future_norms.add(nn)
    for sp in forbidden_spoilers:
        nn = _norm_match(str(sp or ""))
        if len(nn) >= 2 and nn not in known_norms:
            future_norms.add(nn)
    return known_norms, future_norms - known_norms


def _text_leaks_future_term(text: str, future_only_norms: set[str]) -> bool:
    nt = _norm_match(text)
    if not nt or not future_only_norms:
        return False
    return any(fn in nt for fn in future_only_norms)


def _tier_leaks_future_term(
    tier_text: str, known_norms: set[str], future_only_norms: set[str]
) -> bool:
    nt = _norm_match(tier_text)
    if len(nt) < 2:
        return False
    if nt in known_norms:
        return False
    return any(fn in nt or nt in fn for fn in future_only_norms)


def _select_active_world_settings(
    book_structure: dict[str, Any],
    target_chapter: int,
    forbidden_spoilers: list[str],
) -> dict[str, Any]:
    """Filter Layer-3 world settings (epoch, rules, invariants, growth_tracks) strictly up to target_chapter."""
    known_norms, future_only_norms = _build_future_term_sets(
        book_structure, target_chapter, forbidden_spoilers
    )
    genre_profiles = copy.deepcopy(list(book_structure.get("genre_profiles") or []))

    active_epoch: dict[str, Any] | None = None
    for ep in book_structure.get("macro_epochs") or []:
        if not isinstance(ep, dict):
            continue
        s_ch = int(ep.get("start_chapter", 1))
        e_ch_raw = ep.get("end_chapter")
        e_ch = int(e_ch_raw) if e_ch_raw is not None else target_chapter
        if s_ch <= target_chapter <= e_ch:
            active_epoch = copy.deepcopy(ep)
            break

    active_rules: list[dict[str, Any]] = []
    for rule in book_structure.get("versioned_rules") or []:
        if not isinstance(rule, dict):
            continue
        span = rule.get("effective_span") or {}
        s_ch = int(span.get("start_chapter", 1)) if isinstance(span, dict) else 1
        e_ch_raw = span.get("end_chapter") if isinstance(span, dict) else None
        rule_end_ch: int | None = int(e_ch_raw) if e_ch_raw is not None else None
        if target_chapter < s_ch or (rule_end_ch is not None and target_chapter > rule_end_ch):
            continue
        rule_copy = copy.deepcopy(rule)
        if (
            isinstance(rule_copy.get("effective_span"), dict)
            and rule_end_ch is not None
            and target_chapter < rule_end_ch
        ):
            rule_copy["effective_span"]["superseded_by"] = None

        expr = str(rule_copy.get("formal_expr", ""))
        pillar_marker = "主导世界法则与设定支柱: "
        if pillar_marker in expr:
            head, tail = expr.split(pillar_marker, 1)
            safe_items = [
                it.strip()
                for it in tail.split(",")
                if it.strip() and not _text_leaks_future_term(it, future_only_norms)
            ]
            if not safe_items:
                domain_fallback = [p for p in genre_profiles if p != "general_fiction"] or [
                    "general_fiction"
                ]
                safe_items = domain_fallback
            rule_copy["formal_expr"] = f"{head}{pillar_marker}{', '.join(safe_items)}"[:240]
        elif _text_leaks_future_term(expr, future_only_norms):
            continue
        active_rules.append(rule_copy)
        if len(active_rules) >= 8:
            break

    growth_tracks: list[dict[str, Any]] = []
    for tr in book_structure.get("growth_tracks") or []:
        if not isinstance(tr, dict):
            continue
        safe_tiers = [
            str(t)
            for t in (tr.get("tiers") or [])
            if str(t).strip()
            and not _tier_leaks_future_term(str(t), known_norms, future_only_norms)
        ]
        if safe_tiers:
            growth_tracks.append({"track_id": str(tr.get("track_id", "")), "tiers": safe_tiers})

    active_invariants: list[dict[str, Any]] = []
    for inv in book_structure.get("numerical_invariants") or []:
        if not isinstance(inv, dict):
            continue
        span = inv.get("valid_span")
        if isinstance(span, dict):
            s_ch = int(span.get("start_chapter", 1))
            e_ch_raw = span.get("end_chapter")
            if target_chapter < s_ch or (e_ch_raw is not None and target_chapter > int(e_ch_raw)):
                continue
        inv_copy = copy.deepcopy(inv)
        stmt = str(inv_copy.get("canonical_statement", ""))
        if stmt.startswith("体系阶梯 (") and ": " in stmt and " -> " in stmt:
            head, tail = stmt.split(": ", 1)
            safe_tiers = [
                t.strip()
                for t in tail.split(" -> ")
                if t.strip()
                and not _tier_leaks_future_term(t.strip(), known_norms, future_only_norms)
            ]
            if not safe_tiers:
                continue
            inv_copy["canonical_statement"] = f"{head}: {' -> '.join(safe_tiers)}"[:240]
        elif stmt.startswith("世界核心通货与资源计量体系: "):
            head, tail = stmt.split(": ", 1)
            safe_items = [
                t.strip()
                for t in tail.split(",")
                if t.strip() and not _text_leaks_future_term(t, future_only_norms)
            ]
            if not safe_items:
                continue
            inv_copy["canonical_statement"] = f"{head}: {', '.join(safe_items)}"[:240]
        elif _text_leaks_future_term(stmt, future_only_norms):
            continue
        active_invariants.append(inv_copy)
        if len(active_invariants) >= 8:
            break

    return {
        "genre_profiles": genre_profiles,
        "active_epoch": active_epoch,
        "active_rules": active_rules,
        "active_invariants": active_invariants,
        "growth_tracks": growth_tracks,
    }


def _filter_meta_fiction_concepts(
    book_structure: dict[str, Any],
    concepts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Remove sub_kind == 'meta_fiction' entries from reconstruction spoiler_free_concepts."""
    meta_ids: set[str] = set()
    meta_terms: set[str] = set()
    for c in book_structure.get("concept_glossary") or []:
        if isinstance(c, dict) and c.get("sub_kind") == "meta_fiction":
            if c.get("concept_id"):
                meta_ids.add(str(c["concept_id"]))
            if c.get("canonical_term"):
                meta_terms.add(str(c["canonical_term"]))
    if not meta_ids and not meta_terms:
        return concepts
    return [
        c
        for c in concepts
        if c.get("concept_id") not in meta_ids and c.get("canonical_term") not in meta_terms
    ]


def build_outline_reconstruction_context(
    book_structure: dict[str, Any],
    outline_book: dict[str, Any],
    target_chapter: int,
) -> dict[str, Any]:
    """Build strictly spoiler-free context (replay < k, concept facts <= k) for chapter k."""
    chapters = sorted(outline_book.get("chapters") or [], key=lambda c: int(c["chapter_index"]))
    by_ch = {int(c["chapter_index"]): c for c in chapters}
    if target_chapter not in by_ch:
        raise ValueError(f"Target chapter {target_chapter} not found in ChapterOutlineBook.")
    target_outline = copy.deepcopy(by_ch[target_chapter])

    # 1. Replay StateMachine strictly over chapters < target_chapter.
    sm = StateMachine(snapshot_stride=25)
    for ent in book_structure.get("entities") or []:
        sm.register_entity(ent)

    past_chapters = [ch for ch in chapters if int(ch["chapter_index"]) < target_chapter]
    for idx, ch in enumerate(past_chapters):
        if str(ch.get("temporal_mode", "present")) != "present":
            continue
        sm.apply_scene(
            {
                "scene_id": f"ctx_ch_{ch['chapter_index']}",
                "chronological_index": idx,
                "discourse_index": idx,
                "temporal_mode": "present",
                "chapter_ref": {"volume": ch["volume_index"], "chapter": ch["chapter_index"]},
                "zone_id": (ch.get("active_zones") or ["zone_main"])[0],
                "pov_actor": ch.get("pov_actor", "protagonist"),
                "state_deltas": ch.get("state_deltas") or [],
            }
        )

    # 2. Truncate ConceptGlossary progressive_facts strictly to chapter <= target_chapter.
    touched_terms = {
        str(t.get("canonical_term", "")) for t in (target_outline.get("concepts_touched") or [])
    }
    touched_ids = {
        str(t.get("concept_id", "")) for t in (target_outline.get("concepts_touched") or [])
    }
    target_text_blob = " ".join(
        [
            str(target_outline.get("chapter_goal", "")),
            str(target_outline.get("core_conflict", "")),
            str(target_outline.get("plot_summary", "")),
            " ".join(
                str(a.get("term", "")) + str(a.get("value_or_note", ""))
                for a in (target_outline.get("factual_anchors") or [])
            ),
        ]
    )

    known_before_or_at_k: set[str] = set()
    touched_concepts: list[dict[str, Any]] = []
    pillar_concepts: list[dict[str, Any]] = []
    future_only_concept_facts: list[str] = []

    for entry in book_structure.get("concept_glossary") or []:
        term = str(entry.get("canonical_term", ""))
        first_seen = int(entry.get("first_seen_chapter", 1))
        facts_le_k = [
            pf
            for pf in (entry.get("progressive_facts") or [])
            if int(pf["chapter"]) <= target_chapter
        ]
        facts_gt_k = [
            pf
            for pf in (entry.get("progressive_facts") or [])
            if int(pf["chapter"]) > target_chapter
        ]

        if first_seen <= target_chapter:
            if term:
                known_before_or_at_k.add(_norm_match(term))
            for f in facts_le_k:
                known_before_or_at_k.add(_norm_match(str(f["fact"])))
            for f in facts_gt_k:
                f_str = str(f["fact"]).strip()
                if (
                    f_str
                    and not _is_boilerplate_fact(f_str)
                    and _norm_match(f_str) not in _norm_match(target_text_blob)
                ):
                    future_only_concept_facts.append(f_str)

            is_touched = (
                entry.get("concept_id") in touched_ids
                or term in touched_terms
                or (term and term in target_text_blob)
            )
            is_pillar = entry.get("maturity_stage") in ("core_pillar", "promoted_to_entity_or_rule")
            if is_touched or is_pillar:
                non_bp = [
                    pf["fact"]
                    for pf in facts_le_k
                    if not _is_boilerplate_fact(str(pf.get("fact", "")))
                ]
                latest_def = (
                    non_bp[-1]
                    if non_bp
                    else (facts_le_k[-1]["fact"] if facts_le_k else f"Ch.{first_seen}初现专有概念")
                )
                card = {
                    "concept_id": entry["concept_id"],
                    "canonical_term": term,
                    "category": entry.get("category", "concept"),
                    "first_seen_chapter": first_seen,
                    "progressive_facts": facts_le_k[-3:],
                    "spoiler_free_definition": latest_def,
                    "_recency_dist": abs(
                        target_chapter
                        - (int(facts_le_k[-1]["chapter"]) if facts_le_k else first_seen)
                    ),
                }
                if is_touched:
                    touched_concepts.append(card)
                else:
                    pillar_concepts.append(card)
        else:
            if term:
                future_only_concept_facts.append(term)

    pillar_concepts.sort(
        key=lambda c: (c["_recency_dist"], c["first_seen_chapter"], c["concept_id"])
    )
    spoiler_free_concepts = []
    for c in (touched_concepts + pillar_concepts)[:24]:
        c_clean = dict(c)
        c_clean.pop("_recency_dist", None)
        spoiler_free_concepts.append(c_clean)

    # 3. Spoiler-free open foreshadow threads planted <= target_chapter.
    active_threads: list[dict[str, Any]] = []
    for th in book_structure.get("foreshadow_threads") or []:
        plant_ch = int(th.get("plant_chapter", 1))
        if plant_ch > target_chapter:
            continue
        payoff_ch = th.get("payoff_chapter")
        masked_status = (
            "paid_off" if (payoff_ch is not None and int(payoff_ch) <= target_chapter) else "open"
        )
        active_threads.append(
            {
                "thread_id": th["thread_id"],
                "description": th["description"],
                "status_as_of_chapter": masked_status,
            }
        )

    # 4. Compute forbidden future spoilers (> target_chapter) to prevent leakage.
    seen_so_far_blob = _norm_match(
        " ".join(str(c.get("plot_summary", "")) for c in [*past_chapters, target_outline])
        + " ".join(known_before_or_at_k)
    )
    forbidden_spoilers: list[str] = []
    for cand_spoiler in future_only_concept_facts:
        norm_s = _norm_match(cand_spoiler)
        if norm_s and norm_s not in seen_so_far_blob and cand_spoiler not in forbidden_spoilers:
            forbidden_spoilers.append(cand_spoiler)

    future_chapters = [ch for ch in chapters if int(ch["chapter_index"]) > target_chapter]
    for fch in future_chapters:
        for sd in fch.get("state_deltas") or []:
            if sd.get("op") == "learn_secret" and sd.get("value"):
                sec = str(sd["value"]).strip()
                if (
                    sec
                    and _norm_match(sec) not in seen_so_far_blob
                    and sec not in forbidden_spoilers
                ):
                    forbidden_spoilers.append(sec)

    recent_prev = past_chapters[-2:]
    prev_summary_items = [
        {
            "chapter_index": p["chapter_index"],
            "chapter_title": p["chapter_title"],
            "plot_summary": p["plot_summary"],
            "chapter_hook": p.get("chapter_hook", ""),
        }
        for p in recent_prev
    ]

    entity_snapshot = {
        eid: {
            "zone": st.get("zone", ""),
            "status": st.get("status", "alive"),
            "secrets": sorted(st.get("secrets", ())),
            "visible_personas": sorted(
                sm.visible_personas_for_observer(target_outline["pov_actor"], eid)
            ),
        }
        for eid, st in sm.entities.items()
    }

    vol_meta = next(
        (
            v
            for v in (book_structure.get("volumes") or [])
            if int(v["volume_index"]) == int(target_outline["volume_index"])
        ),
        None,
    )
    safe_concepts = _filter_meta_fiction_concepts(book_structure, spoiler_free_concepts[:24])
    clipped_forbidden = forbidden_spoilers[:24]
    world_extras = _select_active_world_settings(book_structure, target_chapter, clipped_forbidden)

    return {
        "work_id": book_structure["work_id"],
        "book_title": book_structure["book_title"],
        "ontology_7d": copy.deepcopy(book_structure["ontology_7d"]),
        "style_genome": copy.deepcopy(book_structure.get("style_genome")),
        "volume": copy.deepcopy(vol_meta),
        "target_chapter": target_chapter,
        "target_outline": target_outline,
        "previous_chapters": prev_summary_items,
        "entity_state_before_chapter": entity_snapshot,
        "spoiler_free_concepts": safe_concepts,
        "active_foreshadow_threads": active_threads[:12],
        "forbidden_spoilers": clipped_forbidden,
        **world_extras,
    }


class OutlineContextTracker:
    """Linear-time O(N) incremental builder equivalent to build_outline_reconstruction_context."""

    def __init__(self, book_structure: dict[str, Any], outline_book: dict[str, Any]) -> None:
        self.book_structure = book_structure
        self.outline_book = outline_book
        self.chapters = sorted(
            outline_book.get("chapters") or [], key=lambda c: int(c["chapter_index"])
        )
        self.by_ch: dict[int, dict[str, Any]] = {int(c["chapter_index"]): c for c in self.chapters}
        self.ch_indices: list[int] = [int(c["chapter_index"]) for c in self.chapters]
        self.vol_by_idx: dict[int, dict[str, Any]] = {
            int(v["volume_index"]): v for v in (book_structure.get("volumes") or [])
        }
        self._summary_norms: dict[int, str] = {
            int(c["chapter_index"]): _norm_match(str(c.get("plot_summary", "")))
            for c in self.chapters
        }
        self._concept_records: list[dict[str, Any]] = []
        self._fact_events_by_ch: dict[int, list[str]] = {}
        for entry in book_structure.get("concept_glossary") or []:
            term = str(entry.get("canonical_term", ""))
            first_seen = int(entry.get("first_seen_chapter", 1))
            nterm = _norm_match(term)
            if nterm:
                self._fact_events_by_ch.setdefault(first_seen, []).append(nterm)
            facts_pre: list[tuple[int, dict[str, Any], str, str]] = []
            for pf in entry.get("progressive_facts") or []:
                f_ch = int(pf["chapter"])
                f_str = str(pf["fact"]).strip()
                f_norm = _norm_match(f_str)
                facts_pre.append((f_ch, pf, f_str, f_norm))
                if f_norm and f_ch >= first_seen:
                    self._fact_events_by_ch.setdefault(f_ch, []).append(f_norm)
            self._concept_records.append(
                {
                    "entry": entry,
                    "concept_id": entry["concept_id"],
                    "term": term,
                    "norm_term": nterm,
                    "first_seen": first_seen,
                    "category": entry.get("category", "concept"),
                    "maturity_stage": entry.get("maturity_stage", "seed_mention"),
                    "facts": facts_pre,
                }
            )
        self._threads: list[tuple[int, int | None, dict[str, Any]]] = [
            (
                int(th.get("plant_chapter", 1)),
                (int(th["payoff_chapter"]) if th.get("payoff_chapter") is not None else None),
                th,
            )
            for th in (book_structure.get("foreshadow_threads") or [])
        ]
        self._learn_secret_deltas: list[tuple[int, str, str]] = []
        for ch in self.chapters:
            c_idx = int(ch["chapter_index"])
            for sd in ch.get("state_deltas") or []:
                if sd.get("op") == "learn_secret" and sd.get("value"):
                    sec = str(sd["value"]).strip()
                    nsec = _norm_match(sec)
                    if sec and nsec:
                        self._learn_secret_deltas.append((c_idx, sec, nsec))

        self._base_ontology = copy.deepcopy(book_structure["ontology_7d"])
        self._base_style = copy.deepcopy(book_structure.get("style_genome"))
        self._reset()

    def _reset(self) -> None:
        self._sm = StateMachine(snapshot_stride=25)
        for ent in self.book_structure.get("entities") or []:
            self._sm.register_entity(ent)
        self._sm_cursor = 0
        self._cum_past_summary_norm = ""
        self._known_norms: set[str] = set()
        self._known_norms_str = ""
        self._fact_unlock_sorted = sorted(self._fact_events_by_ch.items())
        self._fact_unlock_cursor = 0
        self._last_target = -1

    def _advance_to(self, target_chapter: int) -> None:
        if target_chapter < self._last_target:
            self._reset()
        self._last_target = target_chapter

        while self._sm_cursor < len(self.chapters):
            ch = self.chapters[self._sm_cursor]
            c_idx = int(ch["chapter_index"])
            if c_idx >= target_chapter:
                break
            if str(ch.get("temporal_mode", "present")) == "present":
                self._sm.apply_scene(
                    {
                        "scene_id": f"ctx_ch_{c_idx}",
                        "chronological_index": self._sm_cursor,
                        "discourse_index": self._sm_cursor,
                        "temporal_mode": "present",
                        "chapter_ref": {"volume": ch["volume_index"], "chapter": c_idx},
                        "zone_id": (ch.get("active_zones") or ["zone_main"])[0],
                        "pov_actor": ch.get("pov_actor", "protagonist"),
                        "state_deltas": ch.get("state_deltas") or [],
                    }
                )
            self._cum_past_summary_norm += self._summary_norms[c_idx]
            self._sm_cursor += 1

        while self._fact_unlock_cursor < len(self._fact_unlock_sorted):
            u_ch, norms = self._fact_unlock_sorted[self._fact_unlock_cursor]
            if u_ch > target_chapter:
                break
            for n in norms:
                if n not in self._known_norms:
                    self._known_norms.add(n)
                    self._known_norms_str += n
            self._fact_unlock_cursor += 1

    def context_for(self, target_chapter: int) -> dict[str, Any]:
        """Return strictly spoiler-free context for target_chapter in amortized O(1) time."""
        if target_chapter not in self.by_ch:
            raise ValueError(f"Target chapter {target_chapter} not found in ChapterOutlineBook.")
        self._advance_to(target_chapter)

        target_outline = copy.deepcopy(self.by_ch[target_chapter])
        touched = target_outline.get("concepts_touched") or []
        touched_terms = {str(t.get("canonical_term", "")) for t in touched}
        touched_ids = {str(t.get("concept_id", "")) for t in touched}
        target_text_blob = " ".join(
            [
                str(target_outline.get("chapter_goal", "")),
                str(target_outline.get("core_conflict", "")),
                str(target_outline.get("plot_summary", "")),
                " ".join(
                    str(a.get("term", "")) + str(a.get("value_or_note", ""))
                    for a in (target_outline.get("factual_anchors") or [])
                ),
            ]
        )
        norm_target_blob = _norm_match(target_text_blob)

        seen_so_far_blob = (
            self._cum_past_summary_norm
            + self._summary_norms[target_chapter]
            + self._known_norms_str
        )

        touched_concepts: list[dict[str, Any]] = []
        pillar_concepts: list[dict[str, Any]] = []
        forbidden_spoilers: list[str] = []
        forbidden_seen: set[str] = set()

        for rec in self._concept_records:
            first_seen = rec["first_seen"]
            term = rec["term"]
            if first_seen <= target_chapter:
                facts_le_k: list[dict[str, Any]] = []
                for f_ch, pf, f_str, f_norm in rec["facts"]:
                    if f_ch <= target_chapter:
                        facts_le_k.append(pf)
                    elif (
                        (
                            len(forbidden_spoilers) < 24
                            and f_str
                            and f_norm
                            and not _is_boilerplate_fact(f_str)
                            and f_norm not in norm_target_blob
                        )
                        and f_str not in forbidden_seen
                        and f_norm not in seen_so_far_blob
                    ):
                        forbidden_seen.add(f_str)
                        forbidden_spoilers.append(f_str)

                is_touched = (
                    rec["concept_id"] in touched_ids
                    or term in touched_terms
                    or (term and term in target_text_blob)
                )
                is_pillar = rec["maturity_stage"] in ("core_pillar", "promoted_to_entity_or_rule")
                if is_touched or is_pillar:
                    non_bp = [
                        pf["fact"]
                        for pf in facts_le_k
                        if not _is_boilerplate_fact(str(pf.get("fact", "")))
                    ]
                    latest_def = (
                        non_bp[-1]
                        if non_bp
                        else (
                            facts_le_k[-1]["fact"] if facts_le_k else f"Ch.{first_seen}初现专有概念"
                        )
                    )
                    card = {
                        "concept_id": rec["concept_id"],
                        "canonical_term": term,
                        "category": rec["category"],
                        "first_seen_chapter": first_seen,
                        "progressive_facts": facts_le_k[-3:],
                        "spoiler_free_definition": latest_def,
                        "_recency_dist": abs(
                            target_chapter
                            - (int(facts_le_k[-1]["chapter"]) if facts_le_k else first_seen)
                        ),
                    }
                    if is_touched:
                        touched_concepts.append(card)
                    else:
                        pillar_concepts.append(card)
            elif len(forbidden_spoilers) < 24 and term:
                nterm = rec["norm_term"]
                if term not in forbidden_seen and nterm and nterm not in seen_so_far_blob:
                    forbidden_seen.add(term)
                    forbidden_spoilers.append(term)

        pillar_concepts.sort(
            key=lambda c: (c["_recency_dist"], c["first_seen_chapter"], c["concept_id"])
        )
        spoiler_free_concepts = []
        for c in (touched_concepts + pillar_concepts)[:24]:
            c_clean = dict(c)
            c_clean.pop("_recency_dist", None)
            spoiler_free_concepts.append(c_clean)

        active_threads: list[dict[str, Any]] = []
        for plant_ch, payoff_ch, th in self._threads:
            if plant_ch > target_chapter:
                continue
            masked_status = (
                "paid_off" if (payoff_ch is not None and payoff_ch <= target_chapter) else "open"
            )
            active_threads.append(
                {
                    "thread_id": th["thread_id"],
                    "description": th["description"],
                    "status_as_of_chapter": masked_status,
                }
            )
            if len(active_threads) >= 12:
                break

        if len(forbidden_spoilers) < 24:
            pos = bisect.bisect_right(self._learn_secret_deltas, (target_chapter, "\uffff", ""))
            for _ch_idx, sec, nsec in self._learn_secret_deltas[pos:]:
                if sec not in forbidden_seen and nsec not in seen_so_far_blob:
                    forbidden_seen.add(sec)
                    forbidden_spoilers.append(sec)
                    if len(forbidden_spoilers) >= 24:
                        break

        past_end = self._sm_cursor
        recent_prev = self.chapters[max(0, past_end - 2) : past_end]
        prev_summary_items = [
            {
                "chapter_index": p["chapter_index"],
                "chapter_title": p["chapter_title"],
                "plot_summary": p["plot_summary"],
                "chapter_hook": p.get("chapter_hook", ""),
            }
            for p in recent_prev
        ]

        entity_snapshot = {
            eid: {
                "zone": st.get("zone", ""),
                "status": st.get("status", "alive"),
                "secrets": sorted(st.get("secrets", ())),
                "visible_personas": sorted(
                    self._sm.visible_personas_for_observer(target_outline["pov_actor"], eid)
                ),
            }
            for eid, st in self._sm.entities.items()
        }

        safe_concepts = _filter_meta_fiction_concepts(self.book_structure, spoiler_free_concepts)
        world_extras = _select_active_world_settings(
            self.book_structure, target_chapter, forbidden_spoilers
        )

        return {
            "work_id": self.book_structure["work_id"],
            "book_title": self.book_structure["book_title"],
            "ontology_7d": copy.deepcopy(self._base_ontology),
            "style_genome": copy.deepcopy(self._base_style),
            "volume": copy.deepcopy(self.vol_by_idx.get(int(target_outline["volume_index"]))),
            "target_chapter": target_chapter,
            "target_outline": target_outline,
            "previous_chapters": prev_summary_items,
            "entity_state_before_chapter": entity_snapshot,
            "spoiler_free_concepts": safe_concepts,
            "active_foreshadow_threads": active_threads,
            "forbidden_spoilers": forbidden_spoilers,
            **world_extras,
        }


def _note_facts_match_prose(note: str, norm_prose: str) -> bool:
    """Match descriptive factual anchor notes (multi-clause, quoted, or dense single-clause) when the term is a meta-heading."""
    clean_note = str(note or "").strip()
    if not clean_note or _BOILERPLATE_ANCHOR_RE.match(clean_note):
        return False

    # Strip boilerplate chapter prefixes like "第5章" before measuring multi-fact density.
    stripped_note = re.sub(r"(?:^|\s)第\d+章", "", clean_note).strip()
    norm_note = _norm_match(stripped_note)
    if len(norm_note) < 12:
        return False

    quoted = [
        _norm_match(q)
        for q in re.findall(r"[「『《]([^」』》]{2,32})[」』》]", stripped_note)
        if len(_norm_match(q)) >= 2
    ]
    if any(q not in norm_prose for q in quoted):
        return False

    clauses = [
        _norm_match(seg)
        for seg in re.split(r"[，,；;。、：:（）()「」『』《》/\-]+", stripped_note)
        if len(_norm_match(seg)) >= 2
    ]
    if not clauses and not quoted:
        return False

    prose_chars = set(norm_prose)
    note_content_chars = [c for c in norm_note if c not in _NOTE_STOPCHARS] or list(norm_note)
    if len(note_content_chars) < 10:
        return False
    overall_cov = sum(1 for c in note_content_chars if c in prose_chars) / len(note_content_chars)

    # Single unquoted descriptive sentence (no commas/quotes): enforce stricter char + bigram precision.
    if len(clauses) == 1 and not quoted:
        if len(note_content_chars) < 14 or overall_cov < 0.78:
            return False
        note_grams = [norm_note[i : i + 2] for i in range(len(norm_note) - 1)]
        if len(note_grams) < 6:
            return False
        gram_cov = sum(1 for g in note_grams if g in norm_prose) / len(note_grams)
        return gram_cov >= 0.45

    if overall_cov < 0.68:
        return False

    matched_clauses = 0
    for cl in clauses:
        if cl in norm_prose:
            matched_clauses += 1
            continue
        cl_chars = [c for c in cl if c not in _NOTE_STOPCHARS] or list(cl)
        if cl_chars and (sum(1 for c in cl_chars if c in prose_chars) / len(cl_chars)) >= 0.60:
            matched_clauses += 1
    req_clauses = 1 if (len(clauses) == 1 and quoted) else max(2, math.ceil(len(clauses) * 0.60))
    return matched_clauses >= req_clauses


def _anchor_matches_prose(term: str, note: str, norm_prose: str) -> bool:
    """Match atomic anchors strictly verbatim; allow composite keys or multi-clause factual notes when all facts appear."""
    nt = _norm_match(term)
    if not nt or nt in norm_prose:
        return True
    # Composite descriptor / possessive keys (e.g. "克莱恩的车票", "齐林格斯肖像"):
    parts = [
        p
        for p in re.split(r"的|之|与|和|至", re.sub(r"[\s]+", "", term))
        if len(_norm_match(p)) >= 2
    ]
    if len(parts) >= 2 and all(_norm_match(p) in norm_prose for p in parts):
        return True
    # Also split noun-noun descriptors >= 5 chars cleanly like "齐林格斯肖像" (4+2 -> "齐林格斯" + "肖像")
    if len(nt) >= 5:
        for split_idx in range(2, len(nt) - 1):
            left, right = nt[:split_idx], nt[split_idx:]
            if len(left) >= 2 and len(right) >= 2 and left in norm_prose and right in norm_prose:
                return True
    return _note_facts_match_prose(note, norm_prose)


def _find_missing_canonical_terms(prose: str, context: dict[str, Any]) -> list[tuple[str, str]]:
    """Return list of (term, note_or_definition) omitted or paraphrased in prose."""
    norm_prose = _norm_match(prose)
    outline = context["target_outline"]
    concept_terms_seen: set[str] = set()
    missing: list[tuple[str, str]] = []

    concepts_by_term = {
        c["canonical_term"]: c["spoiler_free_definition"]
        for c in context.get("spoiler_free_concepts") or []
    }
    for touch in outline.get("concepts_touched") or []:
        term = str(touch.get("canonical_term", "")).strip()
        if term and term not in concept_terms_seen:
            concept_terms_seen.add(term)
            nt = _norm_match(term)
            if nt and nt not in norm_prose:
                missing.append((term, concepts_by_term.get(term, str(touch.get("note", "")))))

    anchor_seen: set[str] = set(concept_terms_seen)
    for anchor in outline.get("factual_anchors") or []:
        term = str(anchor.get("term", "")).strip()
        note = str(anchor.get("value_or_note", ""))
        if term and term not in anchor_seen:
            anchor_seen.add(term)
            if not _anchor_matches_prose(term, note, norm_prose):
                missing.append((term, note))
    return missing


class OutlineReconstructor:
    """3-tier (compact/standard/full) spoiler-free literary chapter reconstructor."""

    def __init__(
        self,
        backend: ExtractorBackend,
        *,
        tier: str = "standard",
        enable_repair_pass: bool = True,
    ) -> None:
        if tier not in RECONSTRUCTION_TIERS:
            raise ValueError(f"Invalid tier {tier!r}; expected one of {RECONSTRUCTION_TIERS}")
        self.backend = backend
        self.default_tier = tier
        self.enable_repair_pass = bool(enable_repair_pass)

    def _build_prompt(
        self,
        *,
        context: dict[str, Any],
        tier: str,
        previous_tail: str = "",
    ) -> str:
        outline = context["target_outline"]
        min_chars, max_chars = TIER_CHAR_BUDGETS[tier]
        prev_hook = ""
        if context["previous_chapters"]:
            prev_hook = context["previous_chapters"][-1].get("chapter_hook", "") or ""

        lines: list[str] = [
            f"TIER: {tier}",
            f"TARGET_CHAR_RANGE: {min_chars}-{max_chars} characters",
            (
                f"CHINESE_WORD_BUDGET: 请使用流畅自然的中文小说叙事还原完整情节，"
                f"正文纯汉字长度（不含标点空白）务必控制在 {min_chars} 到 {max_chars} 字之间，切勿过度缩写。"
            ),
            f"BOOK_TITLE: {context['book_title']}",
            f"VOLUME: {(context.get('volume') or {}).get('title', '')}",
            f"CHAPTER_INDEX: {outline['chapter_index']}",
            f"CHAPTER_TITLE: {outline['chapter_title']}",
            f"TEMPORAL_MODE: {outline['temporal_mode']}",
            f"POV_ACTOR: {outline['pov_actor']}",
            f"CHAPTER_GOAL: {outline.get('chapter_goal', '')}",
            f"CORE_CONFLICT: {outline.get('core_conflict', '')}",
            f"TURNING_POINT: {outline.get('turning_point', '')}",
            f"CHAPTER_HOOK: {outline.get('chapter_hook', '')}",
            f"PREVIOUS_CHAPTER_HOOK: {prev_hook}",
            f"PLOT_SUMMARY: {outline.get('plot_summary', '')}",
        ]

        if previous_tail.strip():
            lines.append(f"PREVIOUS_PROSE_TAIL: {previous_tail.strip()[-220:]}")

        entity_snap = context.get("entity_state_before_chapter") or {}
        for ev in outline.get("key_events") or []:
            part_names: list[str] = []
            for p in ev.get("participants") or []:
                ps = str(p or "").strip()
                if not ps or ps == "protagonist":
                    continue
                st = entity_snap.get(ps) or {}
                vis = st.get("visible_personas") or []
                label = str(vis[0]).strip() if vis else ps
                if label and label not in part_names:
                    part_names.append(label)
            ev_parts = [f"[{ev.get('location_zone', '')}]"]
            if part_names:
                ev_parts.append("角色:" + ",".join(part_names[:4]))
            ev_parts.append(ev.get("summary", ""))
            if ev.get("causal_trigger"):
                ev_parts.append(f"起因:{ev['causal_trigger']}")
            if ev.get("outcome"):
                ev_parts.append(f"结果:{ev['outcome']}")
            lines.append("EVENT: " + " | ".join(p for p in ev_parts if p))
            for dl in ev.get("dialogue_key_points") or []:
                lines.append(f"DIALOGUE_CUE: {dl}")
            for cue in ev.get("sensory_cues") or []:
                lines.append(f"SENSORY_CUE: {cue}")

        for c in context.get("spoiler_free_concepts") or []:
            lines.append(f"CONCEPT: {c['canonical_term']}: {c['spoiler_free_definition']}")

        for anc in outline.get("factual_anchors") or []:
            lines.append(f"ANCHOR: {anc['term']}={anc['value_or_note']}")

        if tier == "full" and context.get("style_genome"):
            sg = context["style_genome"]
            lines.append(
                f"STYLE_GENOME: voice={sg.get('narrative_voice')}, "
                f"avg_sentence_len={sg.get('avg_sentence_len')}, dialogue_ratio={sg.get('dialogue_ratio')}"
            )

        if context.get("genre_profiles"):
            lines.append("GENRE_PROFILES: " + ", ".join(str(p) for p in context["genre_profiles"]))
        if context.get("active_epoch"):
            ep = context["active_epoch"]
            lines.append(
                f"ACTIVE_EPOCH: {ep.get('epoch_id', '')} ({ep.get('label', '')}, "
                f"ch {ep.get('start_chapter')}..{ep.get('end_chapter')}, tier={ep.get('realm_tier', '')})"
            )
        for r in (context.get("active_rules") or [])[:4]:
            lines.append(f"WORLD_RULE: [{r.get('category', '')}] {r.get('formal_expr', '')}")
        for inv in (context.get("active_invariants") or [])[:4]:
            lines.append(
                f"NUMERICAL_INVARIANT: [{inv.get('domain', '')}] {inv.get('canonical_statement', '')}"
            )
        for tr in (context.get("growth_tracks") or [])[:2]:
            tiers_str = " -> ".join(str(t) for t in (tr.get("tiers") or [])[:8])
            if tiers_str:
                lines.append(f"GROWTH_TRACK: {tr.get('track_id', '')}: {tiers_str}")

        if context.get("forbidden_spoilers"):
            lines.append(
                "FORBIDDEN_SPOILERS_DO_NOT_MENTION: "
                + ", ".join(context["forbidden_spoilers"][:12])
            )

        return "\n".join(lines)

    def reconstruct_chapter(
        self,
        book_structure: dict[str, Any],
        outline_book: dict[str, Any],
        *,
        target_chapter: int,
        tier: str | None = None,
        previous_tail: str = "",
        precomputed_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Reconstruct a single chapter using spoiler-free context (<= k) and optional repair pass."""
        active_tier = tier or self.default_tier
        if active_tier not in RECONSTRUCTION_TIERS:
            raise ValueError(
                f"Invalid tier {active_tier!r}; expected one of {RECONSTRUCTION_TIERS}"
            )

        context = (
            precomputed_context
            if precomputed_context is not None
            else build_outline_reconstruction_context(book_structure, outline_book, target_chapter)
        )
        prompt = self._build_prompt(context=context, tier=active_tier, previous_tail=previous_tail)
        prose = self.backend.generate_text(
            system_prompt=_SYSTEM_PROMPT_RECONSTRUCT,
            user_prompt=prompt,
            json_mode=False,
        ).strip()

        missing = _find_missing_canonical_terms(prose, context)
        repair_triggered = False
        if missing and self.enable_repair_pass:
            repair_triggered = True
            missing_desc = "\n".join(f"MISSING_ANCHOR: {t}={n}" for t, n in missing)
            repair_prompt = (
                f"TIER: {active_tier}\n"
                f"CHAPTER_TITLE: {context['target_outline']['chapter_title']}\n"
                f"{missing_desc}\n\n"
                f"DRAFT_PROSE:\n{prose}"
            )
            repaired = self.backend.generate_text(
                system_prompt=_SYSTEM_PROMPT_REPAIR,
                user_prompt=repair_prompt,
                json_mode=False,
            ).strip()
            if repaired:
                prose = repaired
            missing = _find_missing_canonical_terms(prose, context)

        clean_len = len("".join(prose.split()))
        return {
            "chapter_index": target_chapter,
            "volume_index": int(context["target_outline"]["volume_index"]),
            "chapter_title": context["target_outline"]["chapter_title"],
            "tier": active_tier,
            "prose": prose,
            "char_count": clean_len,
            "context_tokens": _estimate_tokens(context),
            "repair_triggered": repair_triggered,
            "missing_anchors_after_repair": [t for t, _n in missing],
            "spoiler_free_concepts_used": [
                c["canonical_term"] for c in context["spoiler_free_concepts"]
            ],
            "forbidden_spoilers_checked": list(context["forbidden_spoilers"]),
        }

    def reconstruct_range(
        self,
        book_structure: dict[str, Any],
        outline_book: dict[str, Any],
        *,
        out_dir: Path | None = None,
        tier: str | None = None,
        volume_filter: int | None = None,
        chapter_range: tuple[int, int] | None = None,
        max_chapters: int | None = None,
        resume: bool = False,
        checkpoint_every: int = 10,
    ) -> dict[str, Any]:
        """Reconstruct ordered chapters into per-chapter files and compiled novel Markdown."""
        import json

        validate_book_structure(book_structure)
        validate_chapter_outline_book(outline_book, book_structure=book_structure)
        active_tier = tier or self.default_tier
        stride = max(1, int(checkpoint_every))

        ordered = sorted(outline_book["chapters"], key=lambda c: int(c["discourse_index"]))
        selected = [
            ch
            for ch in ordered
            if (volume_filter is None or int(ch["volume_index"]) == volume_filter)
            and (
                chapter_range is None
                or (chapter_range[0] <= int(ch["chapter_index"]) <= chapter_range[1])
            )
        ]
        if max_chapters is not None:
            selected = selected[: max(0, int(max_chapters))]

        ckpt_path = (out_dir / "reconstruct_checkpoint.json") if out_dir else None
        results_by_ch: dict[str, dict[str, Any]] = {}
        if resume and ckpt_path and ckpt_path.is_file():
            saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
            results_by_ch = dict(saved.get("chapters") or {})
        if resume and out_dir:
            ch_dir_existing = out_dir / "reconstructed_chapters"
            if ch_dir_existing.is_dir():
                for ch in selected:
                    c_idx = int(ch["chapter_index"])
                    c_key = str(c_idx)
                    ch_file = ch_dir_existing / f"ch_{c_idx:04d}.txt"
                    if c_key not in results_by_ch and ch_file.is_file():
                        prose_txt = ch_file.read_text(encoding="utf-8").strip()
                        if prose_txt:
                            results_by_ch[c_key] = {
                                "chapter_index": c_idx,
                                "volume_index": int(ch["volume_index"]),
                                "chapter_title": ch["chapter_title"],
                                "tier": active_tier,
                                "prose": prose_txt,
                                "char_count": len("".join(prose_txt.split())),
                            }

        tracker = OutlineContextTracker(book_structure, outline_book)
        previous_tail = ""
        processed_new = 0
        try:
            for ch in selected:
                c_idx = int(ch["chapter_index"])
                c_key = str(c_idx)
                if c_key in results_by_ch:
                    previous_tail = str(results_by_ch[c_key].get("prose", ""))[-220:]
                    continue

                ctx = tracker.context_for(c_idx)
                rec = self.reconstruct_chapter(
                    book_structure,
                    outline_book,
                    target_chapter=c_idx,
                    tier=active_tier,
                    previous_tail=previous_tail,
                    precomputed_context=ctx,
                )
                results_by_ch[c_key] = rec
                previous_tail = rec["prose"][-220:]
                processed_new += 1

                if out_dir:
                    ch_dir = out_dir / "reconstructed_chapters"
                    ch_dir.mkdir(parents=True, exist_ok=True)
                    (ch_dir / f"ch_{c_idx:04d}.txt").write_text(
                        rec["prose"] + "\n", encoding="utf-8"
                    )
                    if processed_new % stride == 0 and ckpt_path:
                        atomic_write_json(
                            ckpt_path, {"tier": active_tier, "chapters": results_by_ch}
                        )
        finally:
            if out_dir and ckpt_path and (processed_new > 0 or not ckpt_path.is_file()):
                atomic_write_json(ckpt_path, {"tier": active_tier, "chapters": results_by_ch})

        ordered_recs = [
            results_by_ch[str(ch["chapter_index"])]
            for ch in selected
            if str(ch["chapter_index"]) in results_by_ch
        ]
        compiled_novel = "\n\n---\n\n".join(r["prose"] for r in ordered_recs) + (
            "\n" if ordered_recs else ""
        )
        if out_dir:
            (out_dir / "reconstructed_novel.md").write_text(compiled_novel, encoding="utf-8")

        return {
            "work_id": book_structure["work_id"],
            "tier": active_tier,
            "reconstructed_count": len(ordered_recs),
            "chapters": ordered_recs,
            "compiled_novel_md": compiled_novel,
            "backend_stats": dict(self.backend.stats),
        }
