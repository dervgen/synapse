"""RFC 0104 structural contracts, concept glossary extraction, and bidirectional WorldPackage bridge."""

from __future__ import annotations

from ._outline_bridge import (
    compile_world_package_to_structure_and_outlines,
    project_structure_and_outlines_to_world_package,
)
from ._outline_lexicon import (
    _ASCII_CASUAL_WORDS,
    _BOUNDARY_PREFIX_WORDS,
    _GENERIC_BARE_TAILS,
    _GENERIC_PHRASE_EXACT,
    _KNOWN_CANONICAL_SUFFIXES,
    _RITUAL_CLAUSE_PREFIXES,
    _RITUAL_PUNCT_RE,
    _STOP_PREFIXES,
    _VERBOSE_VERB_SUBSTRINGS,
    BOOK_STRUCTURE_VERSION,
    CHAPTER_OUTLINE_VERSION,
    MAX_OUTLINE_COMPRESSION_RATIO,
    _clean_candidate_term,
    _is_clean_ascii_concept,
    _is_valid_candidate,
    _slug,
    _trunc,
)
from ._outline_validation import (
    _compact_chapter_outline_for_budget,
    compute_outline_char_count,
    extract_concept_candidates,
    validate_book_structure,
    validate_chapter_outline_book,
)

__all__ = [
    "BOOK_STRUCTURE_VERSION",
    "CHAPTER_OUTLINE_VERSION",
    "MAX_OUTLINE_COMPRESSION_RATIO",
    "_ASCII_CASUAL_WORDS",
    "_BOUNDARY_PREFIX_WORDS",
    "_GENERIC_BARE_TAILS",
    "_GENERIC_PHRASE_EXACT",
    "_KNOWN_CANONICAL_SUFFIXES",
    "_RITUAL_CLAUSE_PREFIXES",
    "_RITUAL_PUNCT_RE",
    "_STOP_PREFIXES",
    "_VERBOSE_VERB_SUBSTRINGS",
    "_clean_candidate_term",
    "_compact_chapter_outline_for_budget",
    "_is_clean_ascii_concept",
    "_is_valid_candidate",
    "_slug",
    "_trunc",
    "compile_world_package_to_structure_and_outlines",
    "compute_outline_char_count",
    "extract_concept_candidates",
    "project_structure_and_outlines_to_world_package",
    "validate_book_structure",
    "validate_chapter_outline_book",
]
