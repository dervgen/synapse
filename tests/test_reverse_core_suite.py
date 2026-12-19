# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests covering core ``synapse.reverse`` modules."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path
from typing import Any

import pytest
from synapse.reverse import (
    CopyrightIsolationError,
    EvidenceBoundError,
    RebuildCheatError,
    StateMachine,
    build_context_slice,
    build_visual_anchor,
    check_context_leak,
    check_prose_bloat,
    chunk_chapters_and_scenes,
    clean_ad_lines,
    compile_fountain,
    compute_outline_char_count,
    decode_bytes_strict,
    detect_visual_text_conflicts,
    distill_world_setting,
    extract_concept_candidates,
    ingest_art_directory,
    ingest_corpus_file,
    inspect_image_metadata,
    lint_jump_cuts,
    merge_world_package,
    parse_fountain_to_scenes,
    parse_script_json_to_scenes,
    render_world_bible_md,
    scan_git_fixtures_for_copyright,
    validate_book_structure,
    validate_chapter_outline_book,
    validate_evidence_record,
    validate_fountain_roundtrip,
    validate_judge_isolation,
)
from synapse.reverse.ingest_corpus import make_evidence_quote


def _minimal_png_bytes(
    width: int = 8, height: int = 8, rgb: tuple[int, int, int] = (20, 80, 140)
) -> bytes:
    """Create a valid minimal RGB PNG purely via stdlib."""

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    row = b"\x00" + bytes(rgb) * width
    raw = row * height
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def _sample_world_package() -> dict[str, Any]:
    return {
        "package_version": "1.2.0",
        "work_id": "synth_test_01",
        "world": {
            "scene_topology": {
                "zones": [
                    {"id": "zone_courtyard", "zone_type": "outdoor"},
                    {"id": "zone_study", "zone_type": "indoor"},
                ]
            }
        },
        "layer_1_substrate": {"versioned_rules": []},
        "layer_2_entities": [
            {
                "entity_id": "ent_lin",
                "canonical_name": "林岚",
                "kind": "character",
                "multiplicity": "unique",
                "aliases": ["阿岚"],
                "personas": [
                    {"persona_id": "p_lin_pub", "display_name": "林岚", "known_by_default": True},
                    {
                        "persona_id": "p_lin_hid",
                        "display_name": "夜行客",
                        "known_by_default": False,
                    },
                ],
            }
        ],
        "layer_3_ledger": {
            "scenes": [
                {
                    "scene_id": "sc_0001",
                    "chronological_index": 0,
                    "discourse_index": 0,
                    "temporal_mode": "present",
                    "chapter_ref": {"volume": 1, "chapter": 1},
                    "zone_id": "zone_courtyard",
                    "pov_actor": "ent_lin",
                    "beats": [
                        {
                            "beat_id": "b1",
                            "participants": ["ent_lin"],
                            "action": "林岚推开青铜门。",
                            "internal_monologue": "今晚必须找到账册。",
                            "dialogue_intents": [
                                {"speaker": "ent_lin", "target": "scene", "intent": "确认庭院无人"}
                            ],
                        }
                    ],
                    "state_deltas": [],
                }
            ]
        },
        "layer_4_style": {"tone": "noir"},
        "visual_anchors": [],
        "evidence": [],
        "source_stats": {"chapter_count": 1},
    }


def test_ingest_corpus_decode_clean_chunk_and_evidence(tmp_path: Path) -> None:
    text, encoding = decode_bytes_strict("第一章 初遇\n\n林岚走进庭院。\n".encode())
    assert encoding.lower().startswith("utf-8")
    assert "第一章" in text

    cleaned, removed = clean_ad_lines("正文内容。\n求推荐票 求收藏！\n第二行正文。")
    assert "正文内容" in cleaned
    assert isinstance(removed, list)

    chapters = chunk_chapters_and_scenes(
        "第一章 启程\n\n林岚推开木门，雨水打在石阶上。\n\n第二章 暗巷\n\n她沿着灯影前进。"
    )
    assert len(chapters) >= 2

    quote = make_evidence_quote("a" * 200)
    assert len(quote) <= 120
    validate_evidence_record({"quote": quote, "source": "ch1"})
    with pytest.raises(EvidenceBoundError):
        validate_evidence_record({"quote": "x" * 200, "source": "ch1"})

    novel = tmp_path / "novel.txt"
    novel.write_text("第一章 起风\n\n青灯摇曳，门外传来脚步声。\n", encoding="utf-8")
    ingested = ingest_corpus_file(novel)
    assert ingested["chapters"]


def test_ingest_script_fountain_and_json(tmp_path: Path) -> None:
    fountain = "\n".join(
        [
            "INT. STUDY - NIGHT",
            "",
            "LIN",
            "Keep the lantern low.",
            "",
            "CUT TO:",
            "EXT. COURTYARD - DAWN",
            "Rain clears over the stone wall.",
        ]
    )
    scenes = parse_fountain_to_scenes(fountain)
    assert len(scenes) == 2
    assert scenes[0]["env_clock"] == "NIGHT"
    assert scenes[0]["beats"][0]["dialogue_intents"][0]["speaker"] == "LIN"

    script_json = tmp_path / "script.json"
    script_json.write_text(
        json.dumps(
            {"nodes": [{"id": "n1", "speaker": "Lin", "text": "Open the gate.", "zone_id": "z1"}]}
        ),
        encoding="utf-8",
    )
    parsed = parse_script_json_to_scenes(script_json)
    assert len(parsed) == 1
    assert parsed[0]["scene_id"] == "n1"
    assert parsed[0]["beats"][0]["dialogue_intents"]


def test_ingest_art_png_metadata_and_visual_anchor(tmp_path: Path) -> None:
    img_path = tmp_path / "char_lin_portrait.png"
    img_path.write_bytes(_minimal_png_bytes(width=16, height=24))
    meta = inspect_image_metadata(img_path)
    assert meta["format"] == "png"
    assert meta["width"] == 16 and meta["height"] == 24
    assert meta["subject_guess"] == "character"
    assert "luma_mean" in meta

    manifest = ingest_art_directory(tmp_path)
    assert manifest["count"] == 1

    anchor = build_visual_anchor(
        "va_01",
        str(img_path),
        "character",
        "ent_lin",
        {"world_genre": "wuxia"},
        {"garment_layers": ["dark cloak"]},
        effective_span=(1, 10),
    )
    assert anchor["effective_span"]["start_chapter"] == 1
    assert anchor["effective_span"]["end_chapter"] == 10


def test_state_machine_disambiguation_isolation_and_checkpoint(tmp_path: Path) -> None:
    sm = StateMachine(snapshot_stride=1)
    pkg = _sample_world_package()
    ent = pkg["layer_2_entities"][0]
    sm.register_entity(ent, initial_zone="zone_courtyard")

    assert sm.resolve_mention("阿岚").decision == "SAME_PERSONA"
    assert sm.resolve_mention("夜行客").decision == "SAME_ENTITY_DIFFERENT_PERSONA"
    assert sm.resolve_mention("陌生剑客").decision == "DISTINCT_ENTITY"

    # Present scene mutates live state; flashback must NOT leak into live state.
    sm.apply_scene(
        {
            "scene_id": "sc_1",
            "chronological_index": 0,
            "temporal_mode": "present",
            "chapter_ref": {"volume": 1, "chapter": 1},
            "state_deltas": [
                {"op": "move_zone", "entity_id": "ent_lin", "value": "zone_study"},
                {"op": "transfer_item", "item_id": "jade_key", "target_id": "ent_lin"},
            ],
        }
    )
    sm.apply_scene(
        {
            "scene_id": "sc_fb",
            "chronological_index": 1,
            "temporal_mode": "flashback",
            "chapter_ref": {"volume": 1, "chapter": 1},
            "state_deltas": [{"op": "entity_death", "entity_id": "ent_lin"}],
        }
    )
    assert sm._entity_zones["ent_lin"] == "zone_study"
    assert sm._entity_alive["ent_lin"] is True
    assert sm.visible_personas_for_observer("ent_other", "ent_lin") == ["p_lin_pub"]

    ckpt = tmp_path / "sm_ckpt.json"
    sm.save_checkpoint(ckpt, last_chapter=1)
    restored, last_ch = StateMachine.load_checkpoint(ckpt)
    assert last_ch == 1
    assert restored._entity_zones["ent_lin"] == "zone_study"
    assert restored._unique_owners["jade_key"] == "ent_lin"

    sl = build_context_slice(
        sm.scenes,
        sm.entities,
        target_chapter=1,
        versioned_rules=[],
        visual_anchors=[],
    )
    assert "entities" in sl


def test_merge_world_conflicts_and_distill_world_setting() -> None:
    pkg = _sample_world_package()
    anchor = build_visual_anchor(
        "va_lin",
        "lin.png",
        "character",
        "ent_lin",
        {"world_genre": "noir"},
        {"garment_layers": ["crimson silk robe"]},
    )
    conflicts = detect_visual_text_conflicts(
        pkg["layer_2_entities"],
        [anchor],
        text_appearance_by_target={"ent_lin": {"garment_layers": "ash grey cotton coat"}},
    )
    assert len(conflicts) == 1
    assert conflicts[0]["code"] == "VISUAL_TEXT_MISMATCH"

    merged, merged_conflicts = merge_world_package(
        work_id="synth_test_01",
        world=pkg["world"],
        layer_1_substrate=pkg["layer_1_substrate"],
        layer_2_entities=pkg["layer_2_entities"],
        layer_3_ledger=pkg["layer_3_ledger"],
        layer_4_style=pkg["layer_4_style"],
        visual_anchors=[anchor],
        evidence=[],
        source_stats={"chapter_count": 1},
        text_appearance_by_target={"ent_lin": {"garment_layers": "ash grey cotton coat"}},
    )
    assert merged["work_id"] == "synth_test_01"
    assert len(merged_conflicts) == 1

    book_structure: dict[str, Any] = {
        "structure_version": "1.0.0",
        "work_id": "synth_test_01",
        "book_title": "Test Tale",
        "ontology_7d": {},
        "volumes": [{"volume_index": 1, "title": "V1", "chapter_range": [1, 1], "arc_ids": []}],
        "story_arcs": [],
        "macro_epochs": [],
        "versioned_rules": [],
        "zones": [{"id": "zone_courtyard", "name": "庭院"}],
        "entities": pkg["layer_2_entities"],
        "concept_glossary": [
            {
                "concept_id": "c_xuantie",
                "canonical_term": "玄铁令",
                "first_seen_chapter": 1,
                "maturity_stage": "mentioned",
                "count": 3,
            }
        ],
        "foreshadow_threads": [],
        "numerical_invariants": [],
        "source_stats": {"chapter_count": 1},
    }
    validate_book_structure(book_structure)
    distilled = distill_world_setting(book_structure)
    assert "ontology_7d" in distilled
    assert "genre_profiles" in distilled

    outline_book = {
        "outline_version": "1.0.0",
        "work_id": "synth_test_01",
        "total_chapters": 1,
        "chapters": [
            {
                "chapter_index": 1,
                "discourse_index": 1,
                "volume_index": 1,
                "source_char_count": 1000,
                "summary": "林岚进入庭院查探账册。",
            }
        ],
    }
    validate_chapter_outline_book(outline_book)
    assert compute_outline_char_count(outline_book["chapters"][0]) > 0
    assert isinstance(extract_concept_candidates("林岚持玄铁令走过青石庭院。"), list)


def test_projectors_fountain_jump_cuts_and_markdown() -> None:
    pkg = _sample_world_package()
    fountain = compile_fountain(pkg)
    rt = validate_fountain_roundtrip(fountain)
    assert rt["valid"] is True
    assert rt["scene_count"] == 1
    assert "EXTERIORIZED" in fountain

    warnings = lint_jump_cuts(
        [
            {
                "shot_id": "s1",
                "camera_pos": {"x": 0.0, "y": 1.6, "z": 5.0},
                "look_at": {"x": 0.0, "y": 1.6, "z": 0.0},
                "focal_length_mm": 50.0,
            },
            {
                "shot_id": "s2",
                "camera_pos": {"x": 0.2, "y": 1.6, "z": 5.0},
                "look_at": {"x": 0.0, "y": 1.6, "z": 0.0},
                "focal_length_mm": 50.0,
            },
        ]
    )
    assert isinstance(warnings, list)
    bible_md = render_world_bible_md(pkg)
    assert "synth_test_01" in bible_md


def test_rebuild_eval_guards_and_copyright_scanner(tmp_path: Path) -> None:
    validate_judge_isolation("gemini", "claude")
    with pytest.raises(RebuildCheatError):
        validate_judge_isolation("gemini", "gemini")

    orig = "林岚推开青铜大门走进幽暗庭院，风声掠过屋檐，石阶上落满湿叶。"
    overlap, leaked = check_context_leak({"note": "无关摘要"}, orig, strict=True)
    assert not leaked and overlap == 0.0
    with pytest.raises(RebuildCheatError):
        check_context_leak(orig, orig, strict=True)

    ratio, long_actions, bloated = check_prose_bloat(
        [{"beats": [{"beat_id": "b1", "action": "推门"}]}], orig, strict=True
    )
    assert not bloated and long_actions == [] and ratio < 1.0

    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    (clean_dir / "sample.txt").write_text("Synthetic short text for testing.", encoding="utf-8")
    scan_git_fixtures_for_copyright(clean_dir)

    big_dir = tmp_path / "big"
    big_dir.mkdir()
    (big_dir / "oversize.txt").write_text("a" * 85_000, encoding="utf-8")
    with pytest.raises(CopyrightIsolationError):
        scan_git_fixtures_for_copyright(big_dir)
