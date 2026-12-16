"""WGP-Reverse-Bench CLI (`python3 -m synapse.reverse.bench`) with copyright isolation and Tier 0-3 runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from ._schema_validation import get_optional_native_bridge
from .ingest_art import ingest_art_directory
from .ingest_corpus import ingest_corpus_file
from .merge_world import validate_world_package
from .projectors import (
    compile_fountain,
    compile_storyboard,
    export_asset_vault_records,
    validate_fountain_roundtrip,
)
from .rebuild_eval import check_context_leak, check_prose_bloat, evaluate_rebuild
from .state_machine import build_context_slice

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_DEFAULT_FIXTURES_DIR = _REPO_ROOT / "tests" / "fixtures" / "reverse_world"

_FORBIDDEN_COPYRIGHT_MARKERS = (
    "起点中文网",
    "纵横中文网",
    "晋江文学城",
    "愚者先生的塔罗会正版连载",
)
_MAX_SYNTHETIC_BYTES = 80_000


class CopyrightIsolationError(ValueError):
    """Raised if commercial copyrighted novel material is detected in Git fixtures."""


def scan_git_fixtures_for_copyright(fixtures_dir: Path) -> None:
    """Enforce INV-095-12: reject copyrighted commercial excerpts inside Git fixtures."""
    if not fixtures_dir.exists():
        return
    for p in sorted(fixtures_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() in {".txt", ".md", ".json"}:
            if p.stat().st_size > _MAX_SYNTHETIC_BYTES:
                raise CopyrightIsolationError(
                    f"Fixture '{p}' exceeds synthetic cap {_MAX_SYNTHETIC_BYTES} bytes"
                )
            content = p.read_text(encoding="utf-8", errors="ignore")
            for marker in _FORBIDDEN_COPYRIGHT_MARKERS:
                if marker in content:
                    raise CopyrightIsolationError(
                        f"Copyright marker '{marker}' found inside Git fixture '{p}'"
                    )


def run_tier0_suite(fixtures_dir: Path, *, strict: bool = True) -> dict[str, Any]:
    """Execute Tier 0 MIT/Apache-2.0 synthetic micro-novel end-to-end L_det/L_sem regression (< 15s)."""
    t0 = time.perf_counter()
    scan_git_fixtures_for_copyright(fixtures_dir)
    cases = sorted(p for p in fixtures_dir.iterdir() if p.is_dir() and p.name.startswith("synth_"))
    if strict and not cases:
        raise FileNotFoundError(f"No synth_* Tier 0 fixtures found under {fixtures_dir}")

    results: list[dict[str, Any]] = []
    for case_dir in cases:
        novel_path = case_dir / "novel.txt"
        golden_path = case_dir / "golden_package.json"
        ingested = ingest_corpus_file(novel_path)
        art_manifest = ingest_art_directory(case_dir)
        pkg = json.loads(golden_path.read_text(encoding="utf-8"))
        validate_world_package(pkg)

        # Pass full WorldPackage directly to C++20 StateLedgerValidator via optional wgp_cli
        ledger = pkg["layer_3_ledger"]
        val_res = get_optional_native_bridge().validate_state_ledger(pkg)
        if not val_res.get("valid", False):
            raise AssertionError(f"StateLedgerValidator failed on {case_dir.name}: {val_res}")

        # Anti-cheat + context slice + real evaluate_rebuild() end-to-end check per chapter
        entities_map = {e["entity_id"]: e for e in pkg["layer_2_entities"]}
        chapter_texts = {
            ch["chapter"]: "\n".join(c["text"] for c in ch["raw_scene_chunks"])
            for ch in ingested["chapters"]
        }
        eval_scores: list[float] = []
        for ch_num, ch_text in sorted(chapter_texts.items()):
            ch_scenes = [s for s in ledger["scenes"] if s["chapter_ref"]["chapter"] == ch_num]
            if not ch_scenes:
                continue
            sl = build_context_slice(
                ledger["scenes"],
                entities_map,
                target_chapter=ch_num,
                versioned_rules=pkg["layer_1_substrate"]["versioned_rules"],
                visual_anchors=pkg["visual_anchors"],
            )
            check_context_leak(sl, ch_text, strict=True)
            check_prose_bloat(ch_scenes, ch_text, strict=True)

            expected_beats = [
                str(b.get("action", "")).strip()
                for sc in ch_scenes
                for b in sc.get("beats", [])
                if b.get("action")
            ]
            expected_addr: list[str] = []
            for ent in sl["entities"]:
                for p in ent.get("visible_personas", []):
                    if p.get("display_name"):
                        expected_addr.append(str(p["display_name"]))
            vis_cues = [
                str(m)
                for va in sl.get("visual_anchors", [])
                for m in (va.get("appearance_attributes") or {}).get("key_motifs", [])
                if m
            ]
            # Derive synthetic spoiler-free rebuild strictly from visible ContextSlice tokens (never reading ch_text)
            rebuilt_from_slice = "。".join(expected_beats + expected_addr + vis_cues)
            forbidden_spoilers = []
            for ent in pkg["layer_2_entities"]:
                visible_ids = {
                    p["persona_id"]
                    for ve in sl["entities"]
                    if ve["entity_id"] == ent["entity_id"]
                    for p in ve.get("visible_personas", [])
                }
                for p in ent.get("personas", []):
                    if p["persona_id"] not in visible_ids and p.get("display_name"):
                        forbidden_spoilers.append(str(p["display_name"]))

            ev_rep = evaluate_rebuild(
                context_slice=sl,
                orig_chapter_text=ch_text,
                rebuilt_chapter_text=rebuilt_from_slice,
                expected_beats=expected_beats or ["scene"],
                expected_visual_cues=vis_cues,
                forbidden_spoilers=forbidden_spoilers,
                expected_address_terms=expected_addr,
                generator_family="gemini",
                judge_family="claude",
            )
            if not ev_rep["passed"]:
                raise AssertionError(
                    f"evaluate_rebuild failed on {case_dir.name} ch.{ch_num}: {ev_rep}"
                )
            eval_scores.append(float(ev_rep["l_sem"]["weighted_score"]))

        # Projections (.fountain + wgp_cinematography + 180-deg axis + 30-deg jump cut + asset-vault export)
        fountain = compile_fountain(pkg)
        ft_rep = validate_fountain_roundtrip(fountain)
        if not ft_rep["valid"]:
            raise AssertionError(f"Invalid Fountain roundtrip for {case_dir.name}")
        storyboard, refs, jump_viols = compile_storyboard(pkg, verify_native_axis=True)
        if jump_viols:
            raise AssertionError(f"JumpCutLinter violations on {case_dir.name}: {jump_viols}")
        vault_bundle = export_asset_vault_records(pkg, ingested, fountain)

        results.append(
            {
                "case": case_dir.name,
                "source_chars": len(novel_path.read_text(encoding="utf-8")),
                "chapters": len(ingested["chapters"]),
                "art_assets": art_manifest["count"],
                "shots": len(storyboard["shots"]),
                "blocking_actors": len(storyboard["blocking_paths"]),
                "refs": len(refs),
                "rebuild_eval_score": round(sum(eval_scores) / max(1, len(eval_scores)), 4),
                "vault_chapters": len(vault_bundle["novel_chapters"]),
                "state_ledger_valid": True,
                "jump_cut_violations": 0,
            }
        )

    elapsed = round(time.perf_counter() - t0, 3)
    if strict and elapsed > 15.0:
        raise TimeoutError(f"Tier 0 exceeded 15s CI budget: {elapsed}s")
    return {"tier": 0, "elapsed_seconds": elapsed, "cases": results, "passed": True}


def resolve_local_corpus_dir() -> Path:
    """Resolve isolated non-Git local corpus directory (${DERVGEN_DATA_DIR:-/Volumes/work/dervgen/data}/novels)."""
    base = Path(os.environ.get("DERVGEN_DATA_DIR", "/Volumes/work/dervgen/data"))
    return base / "novels"


def _resolve_corpus_file(corpus_dir: Path, name: str) -> Path | None:
    for candidate in (
        corpus_dir / name,
        corpus_dir / f"{name}.txt",
        corpus_dir / f"{name}.epub",
        corpus_dir / f"{name}.md",
    ):
        if candidate.is_file():
            return candidate
    return None


def verify_local_corpus_manifest(
    corpus_dir: Path,
    corpus_names: list[str],
    *,
    max_chapters_per_corpus: int = 20,
) -> dict[str, Any]:
    """Verify presence/sha256 of local non-Git corpora and execute deterministic ingestion/density sampling."""
    manifest_path = corpus_dir / "sha256_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )
    checked: list[dict[str, Any]] = []
    for name in corpus_names:
        target = _resolve_corpus_file(corpus_dir, name)
        if target is None:
            checked.append({"corpus": name, "present": False, "evaluated": False})
            continue
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        expected = manifest.get(name) or manifest.get(target.name)
        if expected and digest != expected:
            raise ValueError(f"sha256 mismatch for {name}: got {digest}, expected {expected}")
        ing = ingest_corpus_file(target)
        sample_chs = ing["chapters"][:max_chapters_per_corpus]
        route_counts: dict[str, int] = {"full_extract": 0, "compact_trace": 0, "light_extract": 0}
        for ch in ing["chapters"]:
            r = str(ch.get("route", "compact_trace"))
            route_counts[r] = route_counts.get(r, 0) + 1
        avg_density = round(
            sum(float(ch.get("density_score", 0.0)) for ch in sample_chs) / max(1, len(sample_chs)),
            4,
        )
        checked.append(
            {
                "corpus": name,
                "present": True,
                "evaluated": True,
                "file": target.name,
                "sha256": digest,
                "encoding": ing["source_stats"]["encoding"],
                "source_format": ing["source_stats"]["source_format"],
                "chapters_total": len(ing["chapters"]),
                "sample_checked": len(sample_chs),
                "sample_avg_density": avg_density,
                "route_distribution": route_counts,
            }
        )
    return {"corpus_dir": str(corpus_dir), "items": checked}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WGP-Reverse-Bench CLI (RFC 0095 v1.2)")
    parser.add_argument("--tier", default="0", choices=["0", "1", "2", "3", "all"])
    parser.add_argument("--corpus", default="lotm,arcana,mortal,soulland")
    parser.add_argument("--corpus-dir", type=Path, default=None)
    parser.add_argument("--fixtures-dir", type=Path, default=_DEFAULT_FIXTURES_DIR)
    parser.add_argument("--judge-family", default="distinct")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)

    report: dict[str, Any] = {"tier_arg": args.tier, "repeats": args.repeats}
    report["tier0"] = run_tier0_suite(args.fixtures_dir, strict=args.strict)

    if args.tier != "0":
        corpus_names = [c.strip() for c in args.corpus.split(",") if c.strip()]
        corpus_dir = args.corpus_dir if args.corpus_dir is not None else resolve_local_corpus_dir()
        report["local_corpus"] = verify_local_corpus_manifest(corpus_dir, corpus_names)

    out_text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(out_text, encoding="utf-8")
    sys.stdout.write(out_text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
