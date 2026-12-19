# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""CLI handlers for ``synapse reverse <extract|distill|bench>`` (PR-M106-01)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from synapse.cli.common import (
    AssetNotFoundError,
    BackendUnavailableError,
    ContractValidationError,
    TraceContext,
    _run_with_json_mode,
)
from synapse.reverse._prompt_profiles import resolve_prompt_profile
from synapse.reverse.bench import CopyrightIsolationError, run_tier0_suite
from synapse.reverse.fullbook_extractor import (
    FullBookExtractor,
    atomic_write_json,
    parse_chapter_range,
)
from synapse.reverse.llm_backend import (
    AI_GATEWAY_URL_ENV,
    BackendConfigError,
    BackendError,
    ModelConfig,
    create_backend,
)
from synapse.reverse.world_distiller import distill_world_setting

REVERSE_OUTLINE_SCHEMA_VERSION = "synapse.reverse_outline.v1"


def run_reverse_extract(
    *,
    corpus_path: Path,
    output_dir: Path,
    provider: str = "offline",
    model: str = "default",
    api_key_env: str | None = None,
    base_url: str | None = None,
    timeout_s: float = 90.0,
    work_id: str | None = None,
    book_title: str | None = None,
    chapters: str | None = None,
    max_chapters: int | None = None,
) -> dict[str, Any]:
    """Execute deterministic/LLM reverse-world extraction and emit a v1 bundle."""
    if not corpus_path.is_file():
        raise AssetNotFoundError(
            f"Corpus file not found: {corpus_path}",
            agent_fix_hint="Pass '--corpus <path>' pointing to an existing .txt/.md/.epub/.fountain file.",
        )

    try:
        cfg = ModelConfig(
            provider=provider,
            model=model,
            api_key_env=api_key_env,
            base_url=base_url,
            timeout_s=timeout_s,
        )
        backend = create_backend(cfg)
    except BackendConfigError as exc:
        raise ContractValidationError(
            str(exc),
            agent_fix_hint=(
                f"Use '--provider offline' for local extraction or configure "
                f"{AI_GATEWAY_URL_ENV} with '--provider openai_compatible'."
            ),
        ) from exc

    try:
        chapter_range = parse_chapter_range(chapters) if chapters else None
    except Exception as exc:
        raise ContractValidationError(
            f"Invalid --chapters range {chapters!r}: {exc}",
            agent_fix_hint="Provide a 1-based chapter index or range, e.g. '--chapters 1-10'.",
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_work_id = work_id or corpus_path.stem
    try:
        extractor = FullBookExtractor(
            backend,
            work_id=resolved_work_id,
            book_title=book_title or corpus_path.stem,
        )
        extractor.extract_file(
            corpus_path,
            out_dir=output_dir,
            chapter_range=chapter_range,
            max_chapters=max_chapters,
        )
    except FileNotFoundError as exc:
        raise AssetNotFoundError(
            f"Corpus file not found: {corpus_path}",
            agent_fix_hint="Verify the corpus path exists and is readable.",
        ) from exc
    except BackendConfigError as exc:
        raise ContractValidationError(
            str(exc),
            agent_fix_hint=(
                f"Configure required API key env var or {AI_GATEWAY_URL_ENV}, "
                "or run with '--provider offline'."
            ),
        ) from exc
    except BackendError as exc:
        raise BackendUnavailableError(
            f"Reverse extraction backend failed: {exc}",
            agent_fix_hint=(
                f"Verify {AI_GATEWAY_URL_ENV} / network connectivity or retry with '--provider offline'."
            ),
        ) from exc
    except Exception as exc:
        raise ContractValidationError(
            f"Failed to ingest corpus '{corpus_path}': {exc}",
            agent_fix_hint="Ensure the corpus is valid UTF-8 text (.txt/.md/.fountain/.epub).",
        ) from exc

    profile = resolve_prompt_profile(model)
    bundle_path = output_dir / "reverse_outline_bundle.json"
    structure_path = output_dir / "book_structure.json"
    outlines_path = output_dir / "chapter_outlines.json"
    book_structure = json.loads(structure_path.read_text(encoding="utf-8"))
    chapter_outlines = json.loads(outlines_path.read_text(encoding="utf-8"))

    bundle: dict[str, Any] = {
        "schema_version": REVERSE_OUTLINE_SCHEMA_VERSION,
        "work_id": str(book_structure.get("work_id") or resolved_work_id),
        "provider": provider,
        "model": model,
        "prompt_profile_tier": profile.tier,
        "provenance_tier": "Tier-S" if provider.lower() in ("offline", "mock") else "Tier-C",
        "book_structure": book_structure,
        "chapter_outlines": chapter_outlines,
        "artifacts": {
            "book_structure": str(structure_path),
            "chapter_outlines": str(outlines_path),
            "bundle_json": str(bundle_path),
        },
    }
    atomic_write_json(bundle_path, bundle)
    return bundle


def _cmd_reverse_extract(args: argparse.Namespace) -> dict[str, Any]:
    return run_reverse_extract(
        corpus_path=Path(str(args.corpus)),
        output_dir=Path(str(args.out)),
        provider=str(args.provider),
        model=str(args.model),
        api_key_env=args.api_key_env,
        base_url=args.base_url,
        timeout_s=float(args.timeout_s),
        work_id=args.work_id,
        book_title=args.book_title,
        chapters=args.chapters,
        max_chapters=args.max_chapters,
    )


def _cmd_reverse_distill(args: argparse.Namespace) -> dict[str, Any]:
    struct_path = Path(str(args.structure))
    if not struct_path.is_file():
        raise AssetNotFoundError(
            f"Book structure JSON not found: {struct_path}",
            agent_fix_hint="Run 'synapse reverse extract' first or pass a valid '--structure <path>'.",
        )
    try:
        book_structure = json.loads(struct_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ContractValidationError(
            f"Invalid JSON in '{struct_path}': {exc}",
            agent_fix_hint="Provide a valid UTF-8 JSON file conforming to BookStructure.",
        ) from exc

    outline_book: dict[str, Any] | None = None
    if args.outlines:
        out_p = Path(str(args.outlines))
        if not out_p.is_file():
            raise AssetNotFoundError(
                f"Chapter outlines JSON not found: {out_p}",
                agent_fix_hint="Pass an existing '--outlines <path>' or omit the flag.",
            )
        try:
            outline_book = json.loads(out_p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ContractValidationError(
                f"Invalid JSON in '{out_p}': {exc}",
                agent_fix_hint="Provide a valid UTF-8 JSON file conforming to ChapterOutlineBook.",
            ) from exc

    distilled = distill_world_setting(book_structure, outline_book)
    dest = Path(str(args.out))
    atomic_write_json(dest, distilled)
    return {
        "schema_version": REVERSE_OUTLINE_SCHEMA_VERSION,
        "output_path": str(dest),
        "genre_profiles": distilled.get("genre_profiles", []),
        "ontology_7d": distilled.get("ontology_7d", {}),
    }


def _cmd_reverse_bench(args: argparse.Namespace) -> dict[str, Any]:
    fixtures_dir = Path(str(args.fixtures_dir))
    if not fixtures_dir.exists():
        raise AssetNotFoundError(
            f"Reverse bench fixtures directory not found: {fixtures_dir}",
            agent_fix_hint="Pass '--fixtures-dir tests/fixtures/reverse_world' from the repo root.",
        )
    try:
        return run_tier0_suite(fixtures_dir, strict=bool(args.strict))
    except CopyrightIsolationError as exc:
        raise ContractValidationError(
            str(exc),
            agent_fix_hint="Remove copyrighted excerpts or oversized files from Git fixtures.",
        ) from exc


def register_reverse_subparser(
    subparsers: argparse._SubParsersAction,  # type: ignore[type-arg]
    json_parent: argparse.ArgumentParser | None = None,
) -> argparse.ArgumentParser:
    """Register ``synapse reverse <extract|distill|bench>``."""
    parents = [json_parent] if json_parent is not None else []
    parser = subparsers.add_parser(
        "reverse",
        help="RFC 0104 reverse-world extraction, distillation, and benchmark commands",
        parents=parents,
    )
    sub = parser.add_subparsers(dest="reverse_command")

    ext = sub.add_parser(
        "extract", help="Extract BookStructure and ChapterOutlineBook", parents=parents
    )
    ext.add_argument("--corpus", required=True, help="Input corpus file path")
    ext.add_argument("--out", required=True, help="Output directory")
    ext.add_argument("--provider", default="offline", help="offline|openai_compatible|gemini|...")
    ext.add_argument("--model", default="default", help="Model name")
    ext.add_argument("--api-key-env", default=None, help="Env var holding API key")
    ext.add_argument("--base-url", default=None, help="Optional AI Gateway / REST base URL")
    ext.add_argument("--timeout-s", type=float, default=90.0, help="HTTP timeout seconds")
    ext.add_argument("--work-id", default=None, help="Explicit work_id override")
    ext.add_argument("--book-title", default=None, help="Explicit book title override")
    ext.add_argument("--chapters", default=None, help="1-based chapter range, e.g. '1-10'")
    ext.add_argument("--max-chapters", type=int, default=None, help="Max chapters to process")

    distill = sub.add_parser(
        "distill", help="Distill world-setting ontology and rules", parents=parents
    )
    distill.add_argument("--structure", required=True, help="Input book_structure.json path")
    distill.add_argument("--outlines", default=None, help="Optional chapter_outlines.json path")
    distill.add_argument("--out", required=True, help="Output distilled JSON path")

    bench = sub.add_parser(
        "bench", help="Run WGP-Reverse-Bench Tier-0 fixture suite", parents=parents
    )
    bench.add_argument(
        "--fixtures-dir",
        default="tests/fixtures/reverse_world",
        help="Path to reverse_world synthetic fixtures",
    )
    bench.add_argument("--strict", action="store_true", help="Fail if no synth_* fixtures exist")

    return parser  # type: ignore[no-any-return]


def dispatch_reverse(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: TraceContext,
    reverse_parser: argparse.ArgumentParser,
) -> int:
    """Dispatch ``synapse reverse`` subcommands."""
    sub_cmd = getattr(parsed, "reverse_command", None)
    if sub_cmd == "extract":
        return _run_with_json_mode(_cmd_reverse_extract, parsed, json_mode, trace_ctx)
    if sub_cmd == "distill":
        return _run_with_json_mode(_cmd_reverse_distill, parsed, json_mode, trace_ctx)
    if sub_cmd == "bench":
        return _run_with_json_mode(_cmd_reverse_bench, parsed, json_mode, trace_ctx)
    reverse_parser.print_help()
    return 0


__all__ = [
    "REVERSE_OUTLINE_SCHEMA_VERSION",
    "dispatch_reverse",
    "register_reverse_subparser",
    "run_reverse_extract",
]
