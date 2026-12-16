"""Anti-cheat compression & leak guards plus L_det / L_sem round-trip rebuild evaluation."""

from __future__ import annotations

import json
import re
import statistics
from collections.abc import Callable
from typing import Any

MAX_NGRAM_OVERLAP = 0.05
MAX_PROSE_RATIO = 0.35
MAX_BEAT_ACTION_CHARS = 120


class RebuildCheatError(ValueError):
    """Raised when CHEAT_CONTEXT_LEAK, CHEAT_PROSE_BLOAT, or judge isolation violation occurs."""


def _char_ngrams(text: str, n: int = 8) -> set[str]:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < n:
        return {compact} if compact else set()
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


def check_context_leak(
    context_slice: dict[str, Any] | str,
    orig_chapter_text: str,
    *,
    n: int = 8,
    max_overlap: float = MAX_NGRAM_OVERLAP,
    strict: bool = True,
) -> tuple[float, bool]:
    """Check 8-gram overlap between ContextSlice and original chapter (CHEAT_CONTEXT_LEAK)."""
    slice_text = (
        context_slice
        if isinstance(context_slice, str)
        else json.dumps(context_slice, ensure_ascii=False)
    )
    orig_grams = _char_ngrams(orig_chapter_text, n=n)
    slice_grams = _char_ngrams(slice_text, n=n)
    if not orig_grams:
        return 0.0, False
    overlap = len(orig_grams & slice_grams) / len(orig_grams)
    leaked = overlap > max_overlap
    if leaked and strict:
        raise RebuildCheatError(
            f"CHEAT_CONTEXT_LEAK: {n}-gram overlap {overlap:.4f} exceeds {max_overlap:.4f}"
        )
    return round(overlap, 4), leaked


def check_prose_bloat(
    chapter_scenes: list[dict[str, Any]],
    orig_chapter_text: str,
    *,
    max_ratio: float = MAX_PROSE_RATIO,
    max_action_chars: int = MAX_BEAT_ACTION_CHARS,
    strict: bool = True,
) -> tuple[float, list[str], bool]:
    """Enforce INV-095-13 compression bottleneck (CHEAT_PROSE_BLOAT)."""
    ir_chars = 0
    long_actions: list[str] = []
    for sc in chapter_scenes:
        ir_chars += len(str(sc.get("scene_goal", ""))) + len(str(sc.get("obstacle", "")))
        for beat in sc.get("beats", []):
            action = str(beat.get("action", ""))
            if len(action) > max_action_chars:
                long_actions.append(str(beat.get("beat_id", "?")))
            ir_chars += len(action) + len(str(beat.get("internal_monologue", "")))
            for di in beat.get("dialogue_intents", []):
                ir_chars += len(str(di.get("intent", ""))) + len(str(di.get("subtext", "")))

    orig_len = max(1, len(re.sub(r"\s+", "", orig_chapter_text)))
    ratio = ir_chars / orig_len
    bloated = (ratio > max_ratio) or bool(long_actions)
    if bloated and strict:
        raise RebuildCheatError(
            f"CHEAT_PROSE_BLOAT: prose_ratio={ratio:.4f} (max={max_ratio}), long_actions={long_actions}"
        )
    return round(ratio, 4), long_actions, bloated


def validate_judge_isolation(generator_family: str, judge_family: str) -> None:
    """Require L_sem judge model family to differ from the generator model family."""
    g = generator_family.strip().lower()
    j = judge_family.strip().lower()
    if not g or not j:
        raise RebuildCheatError("Both generator_family and judge_family must be non-empty")
    if g == j:
        raise RebuildCheatError(
            f"L_sem judge isolation violation: judge_family '{j}' must differ from generator_family '{g}'"
        )


def evaluate_rebuild(
    *,
    context_slice: dict[str, Any],
    orig_chapter_text: str,
    rebuilt_chapter_text: str,
    expected_beats: list[str],
    expected_visual_cues: list[str] | None = None,
    forbidden_spoilers: list[str] | None = None,
    expected_address_terms: list[str] | None = None,
    generator_family: str = "gemini",
    judge_family: str = "claude",
    judge_fn: Callable[[dict[str, Any]], dict[str, float]] | None = None,
    repeats: int = 3,
) -> dict[str, Any]:
    """Run L_det anti-cheat gates and isolated multi-repeat semantic/deterministic rebuild scoring."""
    validate_judge_isolation(generator_family, judge_family)
    overlap, leak_flag = check_context_leak(context_slice, orig_chapter_text, strict=False)
    target_scenes = context_slice.get("target_beats", [])
    prose_ratio, long_actions, bloat_flag = check_prose_bloat(
        target_scenes, orig_chapter_text, strict=False
    )

    cheat_flags: list[str] = []
    if leak_flag:
        cheat_flags.append("CHEAT_CONTEXT_LEAK")
    if bloat_flag:
        cheat_flags.append("CHEAT_PROSE_BLOAT")

    rebuilt_norm = rebuilt_chapter_text or ""
    spoiler_hits = [sp for sp in (forbidden_spoilers or []) if sp and sp in rebuilt_norm]
    state_parity_det = 1.0 if not spoiler_hits else 0.0

    addr_terms = expected_address_terms or []
    vis_cues = expected_visual_cues or []
    n_runs = max(1, int(repeats))

    if judge_fn is not None:
        eval_mode = "llm_judge_median"
        judge_payload = {
            "context_slice": context_slice,
            "orig_chapter_text": orig_chapter_text,
            "rebuilt_chapter_text": rebuilt_chapter_text,
            "expected_beats": list(expected_beats),
            "expected_visual_cues": list(vis_cues),
            "forbidden_spoilers": list(forbidden_spoilers or []),
            "expected_address_terms": list(addr_terms),
            "generator_family": generator_family,
            "judge_family": judge_family,
        }
        run_samples = [dict(judge_fn(judge_payload)) for _ in range(n_runs)]
        event_recall = float(
            statistics.median(float(s.get("event_recall", 0.0)) for s in run_samples)
        )
        judge_parity = float(
            statistics.median(
                float(s.get("state_epistemic_parity", state_parity_det)) for s in run_samples
            )
        )
        state_parity = min(state_parity_det, judge_parity)
        voice_fidelity = float(
            statistics.median(float(s.get("voice_fidelity", 0.0)) for s in run_samples)
        )
        visual_grounding = float(
            statistics.median(float(s.get("visual_grounding", 0.0)) for s in run_samples)
        )
    else:
        eval_mode = "deterministic_rubric"
        beat_hits = sum(1 for b in expected_beats if b and b in rebuilt_norm)
        event_recall = beat_hits / max(1, len(expected_beats))
        state_parity = state_parity_det
        addr_hits = sum(1 for t in addr_terms if t and t in rebuilt_norm)
        voice_fidelity = (addr_hits / len(addr_terms)) if addr_terms else 1.0
        vis_hits = sum(1 for v in vis_cues if v and v in rebuilt_norm)
        visual_grounding = (vis_hits / len(vis_cues)) if vis_cues else 1.0
        run_samples = []

    weighted = round(
        0.40 * event_recall + 0.30 * state_parity + 0.15 * voice_fidelity + 0.15 * visual_grounding,
        4,
    )
    passed = (
        not cheat_flags
        and event_recall >= 0.85
        and not spoiler_hits
        and state_parity >= 0.90
        and voice_fidelity >= 0.85
        and visual_grounding >= 0.90
    )
    return {
        "eval_mode": eval_mode,
        "repeats": n_runs if judge_fn is not None else 1,
        "l_det": {
            "ngram_overlap": overlap,
            "prose_ratio": prose_ratio,
            "long_actions": long_actions,
            "spoiler_hits": spoiler_hits,
            "cheat_flags": cheat_flags,
        },
        "l_sem": {
            "generator_family": generator_family,
            "judge_family": judge_family,
            "event_recall": round(event_recall, 4),
            "state_epistemic_parity": round(state_parity, 4),
            "voice_fidelity": round(voice_fidelity, 4),
            "visual_grounding": round(visual_grounding, 4),
            "weighted_score": weighted,
            "judge_samples": run_samples,
        },
        "cheat_flags": cheat_flags,
        "passed": passed,
    }


_OUTLINE_TIER_BUDGETS: dict[str, tuple[int, int]] = {
    "compact": (450, 900),
    "standard": (1000, 2000),
    "full": (2200, 3500),
}


def _norm_eval_token(text: str) -> str:
    return re.sub(
        r"[\s《》「」『』“”\"'‘’、，。！？；：,.!?;:()（）\[\]【】—…·\-]+", "", str(text or "")
    ).lower()


def _cjk_or_word_grams(text: str) -> set[str]:
    norm = _norm_eval_token(text)
    if not norm:
        return set()
    grams: set[str] = set()
    if len(norm) >= 2:
        for i in range(len(norm) - 1):
            grams.add(norm[i : i + 2])
    else:
        grams.add(norm)
    return grams


_EVAL_META_STOPCHARS = frozenset(
    "的了是在和与及或而也就都把被让从向对给于等之以其且并该此某即若将及已等名第部章节束"
)


def _participant_present(participant: str, norm_prose: str) -> bool:
    raw = str(participant or "").strip()
    if not raw or raw == "protagonist":
        return True
    base = re.split(r"[（(]", raw)[0].strip()
    for part in [base] + [seg.strip() for seg in base.split("·") if len(seg.strip()) >= 2]:
        np = _norm_eval_token(part)
        if np and np in norm_prose:
            return True
    return False


def _overlap_score(expected: str, haystack_grams: set[str], norm_haystack: str) -> float:
    norm_exp = _norm_eval_token(expected)
    if not norm_exp:
        return 1.0
    if norm_exp in norm_haystack:
        return 1.0
    exp_grams = _cjk_or_word_grams(norm_exp)
    bigram_score = (len(exp_grams & haystack_grams) / len(exp_grams)) if exp_grams else 0.0
    hay_chars = set(norm_haystack)
    exp_content_chars = {c for c in norm_exp if c not in _EVAL_META_STOPCHARS} or set(norm_exp)
    char_score = len(exp_content_chars & hay_chars) / len(exp_content_chars)
    return 0.90 * char_score + 0.10 * bigram_score


def evaluate_outline_rebuild(
    *,
    book_structure: dict[str, Any],
    outline_book: dict[str, Any],
    target_chapter: int,
    rebuilt_chapter_text: str,
    tier: str = "standard",
    orig_chapter_text: str | None = None,
    forbidden_spoilers: list[str] | None = None,
    generator_family: str = "offline",
    judge_family: str = "offline",
    judge_fn: Callable[[dict[str, Any], str], float] | None = None,
    enforce_tier_bounds: bool = True,
    precomputed_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate chapter prose reconstructed from outlines across 5 anti-cheat axes.

    Axes:
      1. FactualAnchorRecall (>= 0.95) & CanonicalConceptRecall (>= 0.95, rejects paraphrase)
      2. CausalEventCoverage (>= 0.80)
      3. HookContinuity (>= 0.80)
      4. SpoilerFreeScore (== 1.0; strictly rejects any future-chapter leakage)
      5. TierLengthCompliance (compact/standard/full budget adherence)
    """
    from .outline_reconstructor import _anchor_matches_prose, build_outline_reconstruction_context

    if tier not in _OUTLINE_TIER_BUDGETS:
        raise ValueError(f"Unsupported tier {tier!r}")
    ctx = (
        precomputed_context
        if precomputed_context is not None
        else build_outline_reconstruction_context(book_structure, outline_book, target_chapter)
    )
    target_outline = ctx["target_outline"]

    norm_rebuilt = _norm_eval_token(rebuilt_chapter_text)
    rebuilt_grams = _cjk_or_word_grams(rebuilt_chapter_text)

    # 1. FactualAnchorRecall & CanonicalConceptRecall (strict verbatim canonical concept match)
    anchors = list(target_outline.get("factual_anchors") or [])
    matched_anchors = 0
    missing_anchors: list[str] = []
    for anc in anchors:
        term = str(anc.get("term", "")).strip()
        note = str(anc.get("value_or_note", ""))
        if _anchor_matches_prose(term, note, norm_rebuilt):
            matched_anchors += 1
        else:
            missing_anchors.append(term)
    factual_anchor_recall = matched_anchors / max(1, len(anchors)) if anchors else 1.0

    concepts_expected = list(target_outline.get("concepts_touched") or [])
    matched_concepts = 0
    missing_concepts: list[str] = []
    for touch in concepts_expected:
        cterm = str(touch.get("canonical_term", "")).strip()
        nct = _norm_eval_token(cterm)
        if not nct or nct in norm_rebuilt:
            matched_concepts += 1
        else:
            missing_concepts.append(cterm)
    canonical_concept_recall = (
        matched_concepts / max(1, len(concepts_expected)) if concepts_expected else 1.0
    )

    # 2. CausalEventCoverage
    entity_aliases: dict[str, list[str]] = {}
    for ent in book_structure.get("entities") or []:
        eid = str(ent.get("entity_id") or "")
        names = [str(ent.get("canonical_name") or "")] + [
            str(p.get("display_name") or "")
            for p in (ent.get("personas") or [])
            if isinstance(p, dict)
        ]
        clean_names = [n.strip() for n in names if n.strip()]
        if eid and clean_names:
            entity_aliases[eid] = clean_names

    events = list(target_outline.get("key_events") or [])
    ev_scores: list[float] = []
    for ev in events:
        snippets = [str(ev.get("summary", ""))]
        if ev.get("causal_trigger"):
            snippets.append(str(ev["causal_trigger"]))
        if ev.get("outcome"):
            snippets.append(str(ev["outcome"]))
        best = max(
            (_overlap_score(s, rebuilt_grams, norm_rebuilt) for s in snippets if s), default=1.0
        )
        part_hits = sum(
            1
            for p in (ev.get("participants") or [])
            if _participant_present(str(p), norm_rebuilt)
            or any(
                _participant_present(alias, norm_rebuilt)
                for alias in entity_aliases.get(str(p), ())
            )
        )
        part_ratio = part_hits / max(1, len(ev.get("participants") or []))
        ev_scores.append(min(1.0, 0.75 * best + 0.25 * part_ratio))
    causal_event_coverage = sum(ev_scores) / max(1, len(ev_scores)) if ev_scores else 1.0

    # 3. HookContinuity
    hook_signals = [
        str(target_outline.get("chapter_goal") or ""),
        str(target_outline.get("turning_point") or ""),
        str(target_outline.get("chapter_hook") or ""),
        str(target_outline.get("plot_summary") or ""),
    ]
    if ctx["previous_chapters"]:
        prev_hook = str(ctx["previous_chapters"][-1].get("chapter_hook") or "")
        if prev_hook:
            hook_signals.append(prev_hook)
    non_empty_hooks = [s for s in hook_signals if _norm_eval_token(s)]
    hook_scores = [_overlap_score(s, rebuilt_grams, norm_rebuilt) for s in non_empty_hooks]
    hook_continuity = max(hook_scores) if hook_scores else 1.0
    if len(hook_scores) >= 2:
        hook_continuity = round(sum(sorted(hook_scores, reverse=True)[:2]) / 2.0, 4)

    # 4. SpoilerFreeScore (strict == 1.0)
    combined_forbidden: list[str] = []
    for s in list(ctx.get("forbidden_spoilers") or []) + list(forbidden_spoilers or []):
        clean_s = str(s).strip()
        if clean_s and clean_s not in combined_forbidden:
            combined_forbidden.append(clean_s)

    leaked_spoilers: list[str] = []
    for sp in combined_forbidden:
        nsp = _norm_eval_token(sp)
        if nsp and nsp in norm_rebuilt:
            leaked_spoilers.append(sp)
    spoiler_free_score = (
        1.0
        if not leaked_spoilers
        else max(0.0, 1.0 - len(leaked_spoilers) / max(1, len(combined_forbidden)))
    )

    # 5. TierLengthCompliance
    clean_chars = len("".join(rebuilt_chapter_text.split()))
    min_c, max_c = _OUTLINE_TIER_BUDGETS[tier]
    upper_bound = max_c * 2 if tier == "full" else int(max_c * 1.2)
    lower_bound = int(min_c * 0.85)
    tier_compliant = (clean_chars >= lower_bound) and (clean_chars <= upper_bound)

    cheat_flags: list[str] = []
    if leaked_spoilers:
        cheat_flags.append("FUTURE_SPOILER_LEAK")
    if missing_concepts:
        cheat_flags.append("CONCEPT_PARAPHRASE_OR_DROP")
    if orig_chapter_text:
        sanitized_outline = {
            k: v
            for k, v in target_outline.items()
            if k
            not in ("evidence_refs", "source_char_count", "outline_char_count", "compression_ratio")
        }
        overlap, leaked = check_context_leak(sanitized_outline, orig_chapter_text, strict=False)
        if leaked:
            cheat_flags.append(f"CONTEXT_LEAK:{overlap:.4f}")

    judge_score: float | None = None
    if judge_fn is not None:
        validate_judge_isolation(generator_family, judge_family)
        judge_score = float(judge_fn(ctx, rebuilt_chapter_text))

    passed = (
        factual_anchor_recall >= 0.95
        and canonical_concept_recall >= 0.95
        and causal_event_coverage >= 0.80
        and hook_continuity >= 0.80
        and spoiler_free_score == 1.0
        and (tier_compliant or not enforce_tier_bounds)
        and "FUTURE_SPOILER_LEAK" not in cheat_flags
        and "CONCEPT_PARAPHRASE_OR_DROP" not in cheat_flags
        and not any(f.startswith("CONTEXT_LEAK") for f in cheat_flags)
    )

    return {
        "chapter_index": target_chapter,
        "tier": tier,
        "char_count": clean_chars,
        "tier_budget": [min_c, max_c],
        "tier_length_compliant": tier_compliant,
        "factual_anchor_recall": round(factual_anchor_recall, 4),
        "canonical_concept_recall": round(canonical_concept_recall, 4),
        "causal_event_coverage": round(causal_event_coverage, 4),
        "hook_continuity": round(hook_continuity, 4),
        "spoiler_free_score": round(spoiler_free_score, 4),
        "missing_anchors": missing_anchors,
        "missing_concepts": missing_concepts,
        "leaked_spoilers": leaked_spoilers,
        "judge_score": judge_score,
        "cheat_flags": cheat_flags,
        "passed": passed,
    }
