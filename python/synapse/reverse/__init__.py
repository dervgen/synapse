"""RFC 0095 v1.2 deterministic reverse-world ingestion, state machine, eval, and projectors."""

from __future__ import annotations

from typing import Any

from ._prompt_profiles import (
    FLAGSHIP_PROFILE,
    FLASH_PROFILE,
    ReversePromptProfile,
    resolve_prompt_profile,
)
from .fullbook_extractor import (
    WORKING_MEMORY_TOKEN_BUDGET,
    FullBookExtractor,
    atomic_write_json,
    parse_chapter_range,
)
from .genre_profiles import (
    GENRE_PROFILE_IDS,
    canonical_group_for_concept,
    classify_book_title_subkind,
    detect_genre_profiles,
    enrich_concept_entry,
    profile_scoped_concept_rules,
)
from .ingest_art import build_visual_anchor, ingest_art_directory, inspect_image_metadata
from .ingest_corpus import (
    CorpusEncodingError,
    EvidenceBoundError,
    chunk_chapters_and_scenes,
    clean_ad_lines,
    decode_bytes_strict,
    ingest_corpus_file,
    score_chapter_density,
    validate_evidence_record,
)
from .ingest_script import parse_fountain_to_scenes, parse_script_json_to_scenes
from .llm_backend import (
    AI_GATEWAY_TOKEN_ENV,
    AI_GATEWAY_URL_ENV,
    BackendConfigError,
    BackendError,
    BackendRateLimitError,
    BackendResponseError,
    ExtractorBackend,
    GeminiHttpBackend,
    ModelConfig,
    OfflineScaffoldBackend,
    OpenAICompatibleBackend,
    create_backend,
    extract_json_object,
)
from .merge_world import detect_visual_text_conflicts, merge_world_package, validate_world_package
from .outline_contracts import (
    BOOK_STRUCTURE_VERSION,
    CHAPTER_OUTLINE_VERSION,
    MAX_OUTLINE_COMPRESSION_RATIO,
    compile_world_package_to_structure_and_outlines,
    compute_outline_char_count,
    extract_concept_candidates,
    project_structure_and_outlines_to_world_package,
    validate_book_structure,
    validate_chapter_outline_book,
)
from .outline_reconstructor import (
    RECONSTRUCTION_TIERS,
    TIER_CHAR_BUDGETS,
    OutlineContextTracker,
    OutlineReconstructor,
    build_outline_reconstruction_context,
)
from .projectors import (
    compile_fountain,
    compile_storyboard,
    export_asset_vault_records,
    export_staging_svg,
    lint_jump_cuts,
    render_audit_report_md,
    render_book_structure_md,
    render_chapter_outlines_md,
    render_world_bible_md,
    validate_fountain_roundtrip,
)
from .rebuild_eval import (
    RebuildCheatError,
    check_context_leak,
    check_prose_bloat,
    evaluate_outline_rebuild,
    evaluate_rebuild,
    validate_judge_isolation,
)
from .state_machine import (
    EntityResolutionDecision,
    StateMachine,
    build_context_slice,
)
from .world_distiller import distill_world_setting

__all__ = [
    "AI_GATEWAY_TOKEN_ENV",
    "AI_GATEWAY_URL_ENV",
    "BOOK_STRUCTURE_VERSION",
    "CHAPTER_OUTLINE_VERSION",
    "FLAGSHIP_PROFILE",
    "FLASH_PROFILE",
    "GENRE_PROFILE_IDS",
    "MAX_OUTLINE_COMPRESSION_RATIO",
    "RECONSTRUCTION_TIERS",
    "TIER_CHAR_BUDGETS",
    "WORKING_MEMORY_TOKEN_BUDGET",
    "BackendConfigError",
    "BackendError",
    "BackendRateLimitError",
    "BackendResponseError",
    "CopyrightIsolationError",
    "CorpusEncodingError",
    "EntityResolutionDecision",
    "EvidenceBoundError",
    "ExtractorBackend",
    "FullBookExtractor",
    "GeminiHttpBackend",
    "ModelConfig",
    "OfflineScaffoldBackend",
    "OpenAICompatibleBackend",
    "OutlineContextTracker",
    "OutlineReconstructor",
    "RebuildCheatError",
    "ReversePromptProfile",
    "StateMachine",
    "atomic_write_json",
    "build_context_slice",
    "build_outline_reconstruction_context",
    "build_visual_anchor",
    "canonical_group_for_concept",
    "check_context_leak",
    "check_prose_bloat",
    "chunk_chapters_and_scenes",
    "classify_book_title_subkind",
    "clean_ad_lines",
    "compile_fountain",
    "compile_storyboard",
    "compile_world_package_to_structure_and_outlines",
    "compute_outline_char_count",
    "create_backend",
    "decode_bytes_strict",
    "detect_genre_profiles",
    "detect_visual_text_conflicts",
    "distill_world_setting",
    "enrich_concept_entry",
    "evaluate_outline_rebuild",
    "evaluate_rebuild",
    "export_asset_vault_records",
    "export_staging_svg",
    "extract_concept_candidates",
    "extract_json_object",
    "ingest_art_directory",
    "ingest_corpus_file",
    "inspect_image_metadata",
    "lint_jump_cuts",
    "merge_world_package",
    "parse_chapter_range",
    "parse_fountain_to_scenes",
    "parse_script_json_to_scenes",
    "profile_scoped_concept_rules",
    "project_structure_and_outlines_to_world_package",
    "render_audit_report_md",
    "render_book_structure_md",
    "render_chapter_outlines_md",
    "render_world_bible_md",
    "resolve_prompt_profile",
    "run_tier0_suite",
    "scan_git_fixtures_for_copyright",
    "score_chapter_density",
    "validate_book_structure",
    "validate_chapter_outline_book",
    "validate_evidence_record",
    "validate_fountain_roundtrip",
    "validate_judge_isolation",
    "validate_world_package",
]


def __getattr__(name: str) -> Any:
    if name in {
        "CopyrightIsolationError",
        "run_tier0_suite",
        "scan_git_fixtures_for_copyright",
    }:
        from . import bench

        return getattr(bench, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
