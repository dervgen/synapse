"""CLI entrypoint for RFC 0104 full-book extraction, reconstruction, eval, and export."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .fullbook_extractor import FullBookExtractor, atomic_write_json, parse_chapter_range
from .ingest_corpus import ingest_corpus_file
from .llm_backend import ExtractorBackend, ModelConfig, create_backend
from .outline_contracts import (
    project_structure_and_outlines_to_world_package,
    validate_book_structure,
    validate_chapter_outline_book,
)
from .outline_reconstructor import RECONSTRUCTION_TIERS, OutlineContextTracker, OutlineReconstructor
from .projectors import (
    export_asset_vault_records,
    render_book_structure_md,
    render_chapter_outlines_md,
    render_world_bible_md,
)
from .rebuild_eval import evaluate_outline_rebuild
from .world_distiller import distill_world_setting


def _add_backend_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--provider",
        default="offline",
        help="LLM backend provider: offline|openai|deepseek|foundry|vllm|gemini|claude|codex",
    )
    p.add_argument("--model", default="default", help="Model name or CLI model alias.")
    p.add_argument(
        "--api-key-env", default=None, help="Environment variable holding the provider API key."
    )
    p.add_argument(
        "--base-url", default=None, help="Custom OpenAI-compatible or Gemini REST base URL."
    )
    p.add_argument("--timeout-s", type=float, default=90.0, help="Per-request timeout seconds.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m synapse.reverse.fullbook",
        description="RFC 0104 full-book structure extraction, chapter outline, reconstruction, and eval CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ext = sub.add_parser(
        "extract", help="Extract BookStructure and ChapterOutlineBook from a novel file."
    )
    ext.add_argument(
        "--corpus", required=True, type=Path, help="Input novel path (.txt/.md/.epub/.fountain)."
    )
    ext.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory for checkpoints and JSON artifacts.",
    )
    _add_backend_flags(ext)
    ext.add_argument("--work-id", default=None, help="Explicit work_id override.")
    ext.add_argument("--book-title", default=None, help="Explicit book title override.")
    ext.add_argument(
        "--volume",
        type=int,
        default=None,
        help="Filter extraction to specific 1-based volume index.",
    )
    ext.add_argument("--chapters", default=None, help="Filter chapter range, e.g. '1-213' or '42'.")
    ext.add_argument(
        "--max-chapters", type=int, default=None, help="Optional cap on chapters processed."
    )
    ext.add_argument(
        "--checkpoint-every", type=int, default=10, help="Checkpoint cadence in chapters."
    )
    ext.add_argument(
        "--genre-profile",
        action="append",
        default=None,
        help="Optional genre profile override (repeatable): western_occult|kingdom_magitech|scifi_cosmic|infinite_flow|xianxia_cultivation.",
    )
    ext.add_argument(
        "--resume", action="store_true", help="Resume from existing checkpoints/checkpoint.json."
    )
    ext.add_argument(
        "--retry-failed", action="store_true", help="Retry previously failed chapters only."
    )

    rec = sub.add_parser(
        "reconstruct", help="Reconstruct chapters or volumes from structure + outlines only."
    )
    rec.add_argument("--structure", required=True, type=Path, help="Path to book_structure.json.")
    rec.add_argument("--outlines", required=True, type=Path, help="Path to chapter_outlines.json.")
    rec.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory for reconstructed chapters and novel.",
    )
    _add_backend_flags(rec)
    rec.add_argument(
        "--tier", default="standard", choices=list(RECONSTRUCTION_TIERS), help="Detail tier."
    )
    rec.add_argument(
        "--volume", type=int, default=None, help="Filter reconstruction to specific volume index."
    )
    rec.add_argument("--chapters", default=None, help="Chapter range, e.g. '1-10' or '5'.")
    rec.add_argument(
        "--max-chapters", type=int, default=None, help="Optional cap on chapters reconstructed."
    )
    rec.add_argument(
        "--resume", action="store_true", help="Resume from reconstruct_checkpoint.json."
    )
    rec.add_argument(
        "--no-repair", action="store_true", help="Disable canonical concept/anchor repair pass."
    )

    ev = sub.add_parser(
        "eval", help="Evaluate reconstructed chapter(s) against BookStructure + ChapterOutlineBook."
    )
    ev.add_argument("--structure", required=True, type=Path, help="Path to book_structure.json.")
    ev.add_argument("--outlines", required=True, type=Path, help="Path to chapter_outlines.json.")
    ev.add_argument(
        "--rebuilt-dir",
        required=True,
        type=Path,
        help="Directory holding reconstructed_chapters/ch_XXXX.txt.",
    )
    ev.add_argument(
        "--tier",
        default="standard",
        choices=list(RECONSTRUCTION_TIERS),
        help="Expected length tier.",
    )
    ev.add_argument("--chapters", default=None, help="Chapter range to evaluate, e.g. '1-10'.")
    ev.add_argument(
        "--enforce-tier-bounds",
        action="store_true",
        help="Fail if char length is outside tier band.",
    )
    ev.add_argument(
        "--out", type=Path, default=None, help="Optional output path for JSON eval report."
    )

    exp = sub.add_parser(
        "export", help="Export Markdown docs, WorldPackage, and Asset-Vault descriptors."
    )
    exp.add_argument("--structure", required=True, type=Path, help="Path to book_structure.json.")
    exp.add_argument("--outlines", required=True, type=Path, help="Path to chapter_outlines.json.")
    exp.add_argument("--out", required=True, type=Path, help="Output directory for exported files.")

    dis = sub.add_parser(
        "distill",
        help="Run bottom-up world-setting distillation on extracted BookStructure + Outlines.",
    )
    dis.add_argument(
        "--structure", required=True, type=Path, help="Path to existing book_structure.json."
    )
    dis.add_argument(
        "--outlines", type=Path, default=None, help="Optional path to chapter_outlines.json."
    )
    dis.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="Optional raw/cleaned novel corpus for numerical invariant extraction.",
    )
    dis.add_argument(
        "--out", required=True, type=Path, help="Output directory for distilled JSON/WorldPackage."
    )

    return parser


def _backend_from_args(args: argparse.Namespace) -> ExtractorBackend:
    cfg = ModelConfig(
        provider=args.provider,
        model=args.model,
        api_key_env=args.api_key_env,
        base_url=args.base_url,
        timeout_s=args.timeout_s,
    )
    return create_backend(cfg)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "extract":
        backend = _backend_from_args(args)
        extractor = FullBookExtractor(
            backend,
            work_id=args.work_id,
            book_title=args.book_title,
            checkpoint_every=args.checkpoint_every,
            genre_profiles=args.genre_profile,
        )
        ch_range = parse_chapter_range(args.chapters)
        report = extractor.extract_file(
            args.corpus,
            out_dir=args.out,
            volume_filter=args.volume,
            chapter_range=ch_range,
            max_chapters=args.max_chapters,
            resume=args.resume,
            retry_failed=args.retry_failed,
        )
        summary = {
            "work_id": report["work_id"],
            "processed_chapters": report["processed_chapters"],
            "total_extracted_chapters": report["total_extracted_chapters"],
            "failed_chapters": report["failed_chapters"],
            "working_memory_peak_tokens": report["working_memory_peak_tokens"],
            "concept_count": report["concept_count"],
            "book_structure_sha256": report["book_structure_sha256"],
            "chapter_outlines_sha256": report["chapter_outlines_sha256"],
            "out_dir": str(args.out),
        }
        sys.stdout.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        return 1 if report["failed_chapters"] else 0

    if args.command == "reconstruct":
        bs = json.loads(args.structure.read_text(encoding="utf-8"))
        ob = json.loads(args.outlines.read_text(encoding="utf-8"))
        backend = _backend_from_args(args)
        reconstructor = OutlineReconstructor(
            backend, tier=args.tier, enable_repair_pass=not args.no_repair
        )
        ch_range = parse_chapter_range(args.chapters)
        rep = reconstructor.reconstruct_range(
            bs,
            ob,
            out_dir=args.out,
            tier=args.tier,
            volume_filter=args.volume,
            chapter_range=ch_range,
            max_chapters=args.max_chapters,
            resume=args.resume,
        )
        summary = {
            "work_id": rep["work_id"],
            "tier": rep["tier"],
            "reconstructed_count": rep["reconstructed_count"],
            "out_dir": str(args.out),
            "backend_stats": rep["backend_stats"],
        }
        sys.stdout.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        return 0

    if args.command == "eval":
        bs = json.loads(args.structure.read_text(encoding="utf-8"))
        ob = json.loads(args.outlines.read_text(encoding="utf-8"))
        validate_book_structure(bs)
        validate_chapter_outline_book(ob, book_structure=bs)
        ch_range = parse_chapter_range(args.chapters)
        ch_dir = args.rebuilt_dir / "reconstructed_chapters"
        if not ch_dir.is_dir():
            ch_dir = args.rebuilt_dir

        results = []
        tracker = OutlineContextTracker(bs, ob)
        for ch in sorted(ob["chapters"], key=lambda c: int(c["chapter_index"])):
            c_idx = int(ch["chapter_index"])
            if ch_range is not None and not (ch_range[0] <= c_idx <= ch_range[1]):
                continue
            cand_file = ch_dir / f"ch_{c_idx:04d}.txt"
            if not cand_file.is_file():
                continue
            rebuilt_text = cand_file.read_text(encoding="utf-8")
            results.append(
                evaluate_outline_rebuild(
                    book_structure=bs,
                    outline_book=ob,
                    target_chapter=c_idx,
                    rebuilt_chapter_text=rebuilt_text,
                    tier=args.tier,
                    enforce_tier_bounds=args.enforce_tier_bounds,
                    precomputed_context=tracker.context_for(c_idx),
                )
            )
        passed_all = bool(results) and all(r["passed"] for r in results)

        def avg(key: str) -> float:
            return round(sum(r[key] for r in results) / max(1, len(results)), 4) if results else 0.0

        report = {
            "evaluated_chapters": len(results),
            "passed": passed_all,
            "avg_factual_anchor_recall": avg("factual_anchor_recall"),
            "avg_canonical_concept_recall": avg("canonical_concept_recall"),
            "avg_causal_event_coverage": avg("causal_event_coverage"),
            "avg_hook_continuity": avg("hook_continuity"),
            "min_spoiler_free_score": min((r["spoiler_free_score"] for r in results), default=0.0),
            "chapters": results,
        }
        if args.out:
            atomic_write_json(args.out, report)
        sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        return 0 if passed_all else 1

    if args.command == "export":
        bs = json.loads(args.structure.read_text(encoding="utf-8"))
        ob = json.loads(args.outlines.read_text(encoding="utf-8"))
        wp = project_structure_and_outlines_to_world_package(bs, ob)
        vault_recs = export_asset_vault_records(wp, book_structure=bs, outline_book=ob)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "book_structure.md").write_text(render_book_structure_md(bs), encoding="utf-8")
        (args.out / "chapter_outlines.md").write_text(
            render_chapter_outlines_md(ob), encoding="utf-8"
        )
        (args.out / "world_bible.md").write_text(render_world_bible_md(wp), encoding="utf-8")
        atomic_write_json(args.out / "world_package.json", wp)
        atomic_write_json(args.out / "asset_vault_records.json", vault_recs)
        sys.stdout.write(
            json.dumps(
                {"exported": True, "out_dir": str(args.out), "chapters": len(ob["chapters"])},
                ensure_ascii=False,
            )
            + "\n"
        )
        return 0

    if args.command == "distill":
        bs = json.loads(args.structure.read_text(encoding="utf-8"))
        ob = json.loads(args.outlines.read_text(encoding="utf-8")) if args.outlines else None
        corpus_samples: list[tuple[int, str]] | None = None
        if args.corpus is not None:
            ing = ingest_corpus_file(args.corpus)
            raw_chs = ing.get("chapters") or []
            corpus_samples = []
            step = max(1, len(raw_chs) // 16) if raw_chs else 1
            for pos in range(0, len(raw_chs), step):
                txt = "\n".join(
                    str(ck.get("text", "")) for ck in (raw_chs[pos].get("raw_scene_chunks") or [])
                )[:1200]
                if txt.strip():
                    corpus_samples.append((pos + 1, txt))
                if len(corpus_samples) >= 16:
                    break
        distill_world_setting(bs, ob, corpus_samples=corpus_samples)
        validate_book_structure(bs)
        args.out.mkdir(parents=True, exist_ok=True)
        atomic_write_json(args.out / "book_structure.json", bs)
        if ob is not None:
            validate_chapter_outline_book(ob, book_structure=bs)
            atomic_write_json(args.out / "chapter_outlines.json", ob)
            wp = project_structure_and_outlines_to_world_package(bs, ob)
            atomic_write_json(args.out / "world_package.json", wp)
        (args.out / "book_structure.md").write_text(render_book_structure_md(bs), encoding="utf-8")
        sys.stdout.write(
            json.dumps(
                {
                    "distilled": True,
                    "work_id": bs.get("work_id"),
                    "genre_profiles": bs.get("genre_profiles", []),
                    "ontology_7d": bs.get("ontology_7d", {}),
                    "growth_tracks": len(bs.get("growth_tracks") or []),
                    "versioned_rules": len(bs.get("versioned_rules") or []),
                    "numerical_invariants": len(bs.get("numerical_invariants") or []),
                    "macro_epochs": len(bs.get("macro_epochs") or []),
                    "out_dir": str(args.out),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
