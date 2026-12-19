"""Spoiler-free context assembly and future-term filtering for OutlineReconstructor."""

from __future__ import annotations

import copy
import re
from typing import Any

from .state_machine import StateMachine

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
