"""L4 deterministic media projectors: .fountain screenplay, wgp_cinematography + storyboard_refs.json, SVG & markdown."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from ._schema_validation import get_optional_native_bridge, load_schema_validator

_OUTDOOR_ZONE_TYPES = {"outdoor", "courtyard", "rooftop", "exterior"}
_VAULT_SETTING_CATEGORIES = {
    "cosmology",
    "magic_rule",
    "tech_rule",
    "social_law",
    "geography",
    "faction",
}


def _load_cinema_validator(schema_dir: Path | None = None) -> Any:
    return load_schema_validator("wgp_cinematography.schema.json", schema_dir)


def _exteriorize_monologue(mono: str, pov_actor: str) -> str:
    """Translate internal monologue into non-repetitive, visually stageable action beats."""
    actor = pov_actor or "角色"
    if any(k in mono for k in ("疑", "猜", "试", "假", "伪", "隐")):
        return f"{actor}目光微敛，指腹无声摩挲袖口暗纹后才缓缓抬眼。"
    if any(k in mono for k in ("誓", "决", "必", "破", "战", "守", "冲")):
        return f"{actor}沉肩踏前半步，握紧随身器物并压低重心蓄势。"
    if any(k in mono for k in ("秘", "雾", "律", "忆", "阵", "纹")):
        return f"{actor}停顿半息，目光扫过环境地标与阵纹节点，确认无虞。"
    return f"{actor}略作停顿调匀呼吸，随即将视线转向目标并稳住身姿。"


def _infer_slug_prefix_and_time(
    zone_id: str,
    zone_types: dict[str, str],
    env_clocks: dict[str, str],
) -> tuple[str, str]:
    ztype = zone_types.get(zone_id, "indoor").lower()
    prefix = "EXT." if ztype in _OUTDOOR_ZONE_TYPES else "INT."
    hint = env_clocks.get(zone_id, "").lower()
    if any(k in hint for k in ("day", "noon", "morning", "sun")):
        tod = "DAY"
    elif any(k in hint for k in ("dusk", "twilight", "evening", "sunset", "gold")):
        tod = "DUSK"
    elif "dawn" in hint:
        tod = "DAWN"
    else:
        tod = "NIGHT"
    return prefix, tod


def compile_fountain(
    world_package: dict[str, Any],
    *,
    order: str = "discourse",
) -> str:
    """Compile WorldPackage L3 scenes into standard .fountain with exteriorized inner monologue."""
    scenes = list((world_package.get("layer_3_ledger") or {}).get("scenes", []))
    key = "discourse_index" if order == "discourse" else "chronological_index"
    scenes.sort(key=lambda s: int(s.get(key, 0)))

    entity_names = {
        str(e["entity_id"]): str(e.get("canonical_name", e["entity_id"])).upper()
        for e in world_package.get("layer_2_entities", [])
    }
    zones = ((world_package.get("world") or {}).get("scene_topology") or {}).get("zones", [])
    zone_types = {
        str(z["id"]): str(z.get("zone_type", "indoor"))
        for z in zones
        if isinstance(z, dict) and "id" in z
    }
    env_clocks = {}
    for va in world_package.get("visual_anchors", []):
        if va.get("subject_kind") == "environment_zone":
            app = va.get("appearance_attributes") or {}
            hint = " ".join(
                str(x)
                for x in (
                    va.get("env_clock", ""),
                    app.get("env_clock", ""),
                    va.get("lighting_palette", ""),
                    app.get("lighting_mood", ""),
                )
                if x
            ).strip()
            env_clocks[str(va.get("target_id", ""))] = hint

    blocks: list[str] = [
        f"Title: {world_package.get('work_id', 'Untitled')}",
        "Credit: Compiled by WGP Reverse",
        "",
    ]
    for sc in scenes:
        raw_zone = str(sc.get("zone_id", "UNKNOWN"))
        zone_label = raw_zone.replace("zone_", "").replace("_", " ").upper()
        prefix, tod = _infer_slug_prefix_and_time(raw_zone, zone_types, env_clocks)
        blocks.append(f"{prefix} {zone_label} - {tod}")
        blocks.append("")
        pov_name = entity_names.get(str(sc.get("pov_actor", "")), str(sc.get("pov_actor", "角色")))
        for beat in sc.get("beats", []):
            action = str(beat.get("action", "")).strip()
            mono = str(beat.get("internal_monologue", "")).strip()
            if action:
                blocks.append(action)
                blocks.append("")
            if mono:
                blocks.append(f"/* [EXTERIORIZED] {mono} */")
                blocks.append(_exteriorize_monologue(mono, pov_name))
                blocks.append("")
            for di in beat.get("dialogue_intents", []):
                spk = entity_names.get(
                    str(di.get("speaker", "")), str(di.get("speaker", "CHARACTER")).upper()
                )
                intent = str(di.get("intent", "")).strip()
                subtext = str(di.get("subtext", "")).strip()
                blocks.append(spk)
                if subtext:
                    blocks.append(f"({subtext})")
                blocks.append(intent or "……")
                blocks.append("")
    return "\n".join(blocks).rstrip() + "\n"


def validate_fountain_roundtrip(fountain_text: str) -> dict[str, Any]:
    """Parse compiled .fountain text to verify structural round-trip validity."""
    headings: list[str] = []
    dialogue_blocks = 0
    lines = fountain_text.splitlines()
    for i, raw in enumerate(lines):
        s = raw.strip()
        if s.startswith(("INT.", "EXT.", "INT./EXT.")):
            headings.append(s)
        elif (
            s
            and s == s.upper()
            and not s.startswith(("/*", "TITLE:", "CREDIT:"))
            and i + 1 < len(lines)
            and lines[i + 1].strip()
        ):
            dialogue_blocks += 1
    valid = bool(headings)
    return {"valid": valid, "scene_count": len(headings), "dialogue_blocks": dialogue_blocks}


def _azimuth_deg(cam_pos: dict[str, float], look_at: dict[str, float]) -> float:
    dx = cam_pos["x"] - look_at["x"]
    dz = cam_pos["z"] - look_at["z"]
    return math.degrees(math.atan2(dz, dx)) % 360.0


def _angle_diff_deg(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return 360.0 - d if d > 180.0 else d


def lint_jump_cuts(
    shots: list[dict[str, Any]],
    *,
    min_angle_deg: float = 30.0,
    min_focal_ratio: float = 1.5,
) -> list[dict[str, Any]]:
    """Python mirror of C++20 wgp::editing::JumpCutLinter::lint (30-degree / 1.5x focal ratio)."""
    violations: list[dict[str, Any]] = []
    for i in range(len(shots) - 1):
        a = shots[i]
        b = shots[i + 1]
        if not a.get("primary_subject") or a.get("primary_subject") != b.get("primary_subject"):
            continue
        if a.get("is_neutral_establishing") or b.get("is_neutral_establishing"):
            continue
        pos_a = a.get("camera_position") or {"x": 0.0, "y": 1.6, "z": 4.0}
        pos_b = b.get("camera_position") or {"x": 0.0, "y": 1.6, "z": 4.0}
        tgt_a = a.get("look_at_target") or {"x": 0.0, "y": 1.4, "z": 0.0}
        tgt_b = b.get("look_at_target") or {"x": 0.0, "y": 1.4, "z": 0.0}
        ang_diff = _angle_diff_deg(_azimuth_deg(pos_a, tgt_a), _azimuth_deg(pos_b, tgt_b))
        f1 = float((a.get("optics") or {}).get("focal_length_mm", 50.0))
        f2 = float((b.get("optics") or {}).get("focal_length_mm", 50.0))
        focal_ratio = max(f1 / max(1.0, f2), f2 / max(1.0, f1))
        if ang_diff < min_angle_deg and focal_ratio < min_focal_ratio:
            violations.append(
                {
                    "from_shot_id": a["id"],
                    "to_shot_id": b["id"],
                    "angle_diff_deg": round(ang_diff, 2),
                    "focal_ratio": round(focal_ratio, 2),
                }
            )
    return violations


def compile_storyboard(
    world_package: dict[str, Any],
    *,
    fps: int = 24,
    verify_native_axis: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Compile WorldPackage into strict wgp_cinematography JSON + sidecar storyboard_refs.json."""
    scenes = sorted(
        list((world_package.get("layer_3_ledger") or {}).get("scenes", [])),
        key=lambda s: int(s.get("chronological_index", 0)),
    )
    anchor_by_target: dict[str, list[str]] = {}
    for va in world_package.get("visual_anchors", []):
        anchor_by_target.setdefault(str(va.get("target_id", "")), []).append(str(va["anchor_id"]))

    ontology_7d = (world_package.get("layer_1_substrate") or {}).get("ontology_7d", {})
    shots: list[dict[str, Any]] = []
    audio_beats: list[dict[str, Any]] = []
    blocking_actors: dict[str, list[dict[str, Any]]] = {}
    actor_slots: dict[str, int] = {}
    refs: dict[str, Any] = {}
    t_cursor = 0.0
    frame_cursor = 0

    for sc in scenes:
        sc_id = str(sc["scene_id"])
        zone_id = str(sc.get("zone_id", ""))
        beats = sc.get("beats", [])
        # Opening neutral WideEstablishing shot per scene
        est_id = f"{sc_id}_sh00"
        est_dur = 3.0
        est_frames = est_dur * fps
        shots.append(
            {
                "id": est_id,
                "camera_name": "cam_establishing",
                "start_seconds": round(t_cursor, 3),
                "duration_seconds": est_dur,
                "start_time": {"frame": frame_cursor, "rate": fps},
                "duration_time": {"frame": int(est_frames), "rate": fps},
                "primary_subject": sc.get("pov_actor", "scene"),
                "framing": "WideEstablishing",
                "composition": "RuleOfThirdsTopLeft",
                "camera_position": {"x": 0.0, "y": 2.4, "z": 8.0},
                "look_at_target": {"x": 0.0, "y": 1.4, "z": 0.0},
                "optics": {
                    "focal_length_mm": 28.0,
                    "aperture_f_stop": 4.0,
                    "focus_distance_meters": 8.0,
                },
                "is_neutral_establishing": True,
            }
        )
        refs[est_id] = {
            "beat_id": f"{sc_id}_establishing",
            "visual_anchor_ids": anchor_by_target.get(zone_id, []),
            "ontology_7d": ontology_7d,
            "estimated_layout": True,
        }
        t_cursor += est_dur
        frame_cursor += int(est_frames)

        charge = sc.get("charge") or {}
        charge_delta = abs(int(charge.get("out", 0)) - int(charge.get("in", 0)))
        for b_idx, beat in enumerate(beats, start=1):
            parts = beat.get("participants") or [sc.get("pov_actor", "actor")]
            subj = str(parts[0])
            sec = str(parts[1]) if len(parts) > 1 else ""
            di_list = beat.get("dialogue_intents") or []
            if di_list:
                total_chars = sum(len(str(d.get("intent", ""))) for d in di_list)
                dur = round(min(12.0, max(2.0, 1.2 + total_chars / 4.5)), 2)
                framing = "OverTheShoulder" if sec else "MediumShot"
            elif charge_delta >= 2:
                dur = 2.5
                framing = "CloseUp"
            else:
                dur = 3.0
                framing = "MediumShot"

            # Sweep 30..150 deg in positive-Z half-space so consecutive beats always step 40 deg (>= 30 deg)
            # without crossing the 180-degree axis (cam_z >= 1.0 > 0) or folding atan2 angles back.
            az_cycle = (30.0, 70.0, 110.0, 150.0, 110.0, 70.0)
            az_deg = az_cycle[(b_idx - 1) % len(az_cycle)]
            rad = math.radians(az_deg)
            dist = 3.5 if framing != "CloseUp" else 2.0
            cam_x = round(dist * math.cos(rad), 3)
            cam_z = round(dist * math.sin(rad), 3)
            focal = 50.0 if framing != "CloseUp" else 85.0

            sh_id = f"{sc_id}_sh{b_idx:02d}"
            dur_frames = round(dur * fps)
            shot_obj: dict[str, Any] = {
                "id": sh_id,
                "camera_name": f"cam_{b_idx}",
                "start_seconds": round(t_cursor, 3),
                "duration_seconds": dur,
                "start_time": {"frame": frame_cursor, "rate": fps},
                "duration_time": {"frame": dur_frames, "rate": fps},
                "primary_subject": subj,
                "framing": framing,
                "composition": "GoldenRatio" if framing == "CloseUp" else "RuleOfThirdsTopRight",
                "camera_position": {"x": cam_x, "y": 1.6, "z": cam_z},
                "look_at_target": {"x": 0.0, "y": 1.5, "z": 0.0},
                "optics": {
                    "focal_length_mm": focal,
                    "aperture_f_stop": 2.8,
                    "focus_distance_meters": dist,
                },
                "is_neutral_establishing": False,
            }
            if sec:
                shot_obj["secondary_subject"] = sec
                shot_obj["gaze_target"] = sec
                shot_obj["lock_eye_line"] = True
            shots.append(shot_obj)
            refs[sh_id] = {
                "beat_id": str(beat.get("beat_id", f"{sc_id}_b{b_idx:02d}")),
                "visual_anchor_ids": anchor_by_target.get(subj, [])
                + anchor_by_target.get(zone_id, []),
                "ontology_7d": ontology_7d,
                "estimated_layout": True,
            }
            audio_beats.append(
                {
                    "timestamp_seconds": round(t_cursor, 3),
                    "timestamp": {"frame": frame_cursor, "rate": fps},
                    "beat_index": len(audio_beats),
                    "intensity": 0.8 if charge_delta >= 2 else 0.5,
                    "cue_tag": str((beat.get("foreshadow_op") or {}).get("id", "beat_cue")),
                }
            )
            for p_idx, actor_id in enumerate(parts):
                actor_str = str(actor_id)
                if not actor_str:
                    continue
                gait = "walk" if p_idx == 0 else ("run" if charge_delta >= 2 else "idle")
                slot = actor_slots.setdefault(actor_str, len(actor_slots))
                # Persistent separated X lanes with zero Z-drift keep the actor axis horizontal (ldz == 0)
                # and guarantee no dynamic_subject_crossover across scenes or beats.
                lane_x = round((slot - 1.5) * 1.6 + ((b_idx - 1) % 3) * 0.2, 3)
                lane_z = 0.0
                blocking_actors.setdefault(actor_str, []).append(
                    {
                        "time_seconds": round(t_cursor, 3),
                        "rational_time": {"frame": frame_cursor, "rate": fps},
                        "position": {"x": lane_x, "y": 0.0, "z": lane_z},
                        "gait": gait,
                    }
                )
            t_cursor += dur
            frame_cursor += dur_frames

    transitions = [
        {
            "from_shot_id": shots[i]["id"],
            "to_shot_id": shots[i + 1]["id"],
            "type": "HardCut",
            "duration_seconds": 0.0,
        }
        for i in range(len(shots) - 1)
    ]

    storyboard: dict[str, Any] = {
        "wgp_version": "2.1.0",
        "total_duration": round(t_cursor, 3),
        "shots": shots,
        "transitions": transitions,
        "audio_beats": audio_beats,
        "blocking_paths": [
            {"actor_id": aid, "avoid_obstacles": True, "waypoints": wps}
            for aid, wps in sorted(blocking_actors.items())
        ],
        "director_sketches": [
            {
                "id": "sketch_estimated_note",
                "scope": "world_plan",
                "strokes": [
                    {
                        "kind": "frustum_note",
                        "points": [[0.0, 0.0], [1.0, 1.0]],
                        "label": "[estimated_layout]",
                    }
                ],
            }
        ],
    }

    _load_cinema_validator().validate(storyboard)
    jump_violations = lint_jump_cuts(shots)

    if verify_native_axis:
        nb = get_optional_native_bridge()
        axis_rep = nb.verify_axis_over_time({"cinematography": storyboard})
        if not axis_rep.get("passed", False):
            raise RuntimeError(f"180-degree axis violation detected: {axis_rep}")
        if shots:
            stage_rep = nb.export_staging_diagram(
                {"cinematography": storyboard, "world_name": world_package.get("work_id", "world")},
                mode="layout_blocking",
                fmt="svg",
            )
            if not str(stage_rep.get("content", stage_rep.get("svg", ""))):
                raise RuntimeError(f"Native staging diagram export failed: {stage_rep}")

    return storyboard, refs, jump_violations


def export_asset_vault_records(
    world_package: dict[str, Any],
    corpus_result: dict[str, Any] | None = None,
    fountain_text: str | None = None,
    *,
    order: str = "discourse",
    book_structure: dict[str, Any] | None = None,
    outline_book: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Project WorldPackage + optional corpus/fountain into asset-vault RFC 0095 schema payloads."""
    work_id = str(world_package.get("work_id", "untitled_work"))
    l1 = world_package.get("layer_1_substrate") or {}
    l2 = world_package.get("layer_2_entities") or []
    l3_scenes = (world_package.get("layer_3_ledger") or {}).get("scenes") or []
    evidence = world_package.get("evidence") or []
    epochs = l1.get("epochs") or []
    default_epoch_id = str(epochs[0]["epoch_id"]) if epochs else "epoch_01"

    pkg_digest = hashlib.sha256(
        json.dumps(world_package, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    wp_record: dict[str, Any] = {
        "schema_version": 1,
        "package_version": str(world_package.get("package_version", "1.2.0")),
        "work_id": work_id,
        "ontology_7d": dict(l1.get("ontology_7d") or {}),
        "epoch_ids": [str(ep["epoch_id"]) for ep in epochs] or [default_epoch_id],
        "entity_count": len(l2),
        "scene_count": len(l3_scenes),
        "evidence_count": len(evidence),
        "sha256": pkg_digest,
    }

    world_settings: list[dict[str, Any]] = []
    for vr in l1.get("versioned_rules") or []:
        span = vr.get("effective_span") or {}
        cat = str(vr.get("category", "magic_rule"))
        if cat not in _VAULT_SETTING_CATEGORIES:
            cat = "magic_rule"
        ws: dict[str, Any] = {
            "schema_version": 1,
            "work_id": work_id,
            "setting_id": str(vr["rule_id"]),
            "category": cat,
            "effective_epoch_id": str(span.get("epoch_id") or default_epoch_id),
            "start_chapter": max(1, int(span.get("start_chapter", 1))),
            "end_chapter": max(1, int(span.get("end_chapter", 1))),
            "formal_expr": str(vr.get("formal_expr", "")),
        }
        if l1.get("ontology_7d"):
            ws["ontology_7d"] = dict(l1["ontology_7d"])
        ev_ids = vr.get("evidence_ids")
        if ev_ids:
            ws["evidence_ids"] = list(ev_ids)
        world_settings.append(ws)

    character_profiles: list[dict[str, Any]] = []
    for ent in l2:
        personas_out: list[dict[str, Any]] = []
        for ps in ent.get("personas") or []:
            disp = str(ps.get("display_name") or ps.get("alias_name") or ps["persona_id"])
            p_rec: dict[str, Any] = {
                "persona_id": str(ps["persona_id"]),
                "alias_name": str(ps.get("alias_name") or disp),
                "display_name": disp,
            }
            if "known_by_default" in ps:
                p_rec["known_by_default"] = bool(ps["known_by_default"])
            if ps.get("impersonating_entity_id"):
                p_rec["impersonating_entity_id"] = str(ps["impersonating_entity_id"])
            if ps.get("role_tags"):
                p_rec["role_tags"] = [str(t) for t in ps["role_tags"] if str(t)]
            personas_out.append(p_rec)
        character_profiles.append(
            {
                "schema_version": 1,
                "work_id": work_id,
                "entity_id": str(ent["entity_id"]),
                "canonical_name": str(ent.get("canonical_name", ent["entity_id"])),
                "multiplicity": str(ent.get("multiplicity", "unique")),
                "personas": personas_out,
                "growth_tracks": [
                    str(gt.get("track_id", gt)) if isinstance(gt, dict) else str(gt)
                    for gt in (ent.get("growth_tracks") or [])
                    if (isinstance(gt, dict) and gt.get("track_id")) or isinstance(gt, str)
                ],
                "slots": [
                    {"slot_id": str(sl["slot_id"]), "capacity": int(sl.get("capacity", 1))}
                    for sl in (ent.get("slots") or [])
                ],
                "visual_anchor_refs": [
                    str(va.get("anchor_id", va)) if isinstance(va, dict) else str(va)
                    for va in (ent.get("visual_anchors") or [])
                    if (isinstance(va, dict) and va.get("anchor_id")) or isinstance(va, str)
                ],
            }
        )

    valid_enc = {"UTF-8", "UTF-8-SIG", "UTF-16", "GB18030"}
    source_stats = (corpus_result or {}).get("source_stats") or {}
    raw_enc = str(
        (corpus_result or {}).get("encoding")
        or source_stats.get("encoding")
        or (world_package.get("source_stats") or {}).get("encoding", "UTF-8")
    ).upper()
    norm_enc = raw_enc if raw_enc in valid_enc else "UTF-8"
    novel_chapters: list[dict[str, Any]] = []
    for ch in (corpus_result or {}).get("chapters") or []:
        text_joined = "\n".join(str(c.get("text", "")) for c in (ch.get("raw_scene_chunks") or []))
        ch_rec: dict[str, Any] = {
            "schema_version": 1,
            "work_id": work_id,
            "chapter_index": max(1, int(ch.get("chapter", 1))),
            "chapter_title": str(ch.get("title") or f"Chapter {ch.get('chapter', 1)}"),
            "encoding": norm_enc,
            "char_count": max(1, int(ch.get("char_count", len(text_joined) or 1))),
            "density_score": round(float(ch.get("density_score", 0.5)), 4),
            "extraction_route": str(ch.get("route", "full_extract")),
            "sha256": hashlib.sha256(text_joined.encode("utf-8")).hexdigest(),
        }
        if ch.get("volume"):
            ch_rec["volume_title"] = str(ch["volume"])
        novel_chapters.append(ch_rec)

    compiled_ft = (
        fountain_text if fountain_text is not None else compile_fountain(world_package, order=order)
    )
    ft_rep = validate_fountain_roundtrip(compiled_ft)
    dialogue_blocks = sum(
        len(sc.get("dialogue_intents") or []) for s in l3_scenes for sc in (s.get("beats") or [])
    )
    screenplay_record = {
        "schema_version": 1,
        "work_id": work_id,
        "order": order if order in ("discourse", "chronological") else "discourse",
        "scene_count": max(1, len(l3_scenes)),
        "dialogue_blocks": dialogue_blocks,
        "roundtrip_valid": bool(ft_rep.get("valid", False)),
        "fountain_sha256": hashlib.sha256(compiled_ft.encode("utf-8")).hexdigest(),
    }

    out: dict[str, Any] = {
        "world_package": wp_record,
        "world_settings": world_settings,
        "character_profiles": character_profiles,
        "novel_chapters": novel_chapters,
        "screenplay_fountain": screenplay_record,
    }
    if book_structure is not None:
        bs_bytes = json.dumps(book_structure, ensure_ascii=False, sort_keys=True).encode("utf-8")
        out["book_structure"] = {
            "schema_version": 1,
            "work_id": str(book_structure.get("work_id", work_id)),
            "book_title": str(book_structure.get("book_title", work_id)),
            "ontology_7d": dict(book_structure.get("ontology_7d") or l1.get("ontology_7d") or {}),
            "volume_count": len(book_structure.get("volumes") or []),
            "arc_count": len(book_structure.get("story_arcs") or []),
            "concept_count": len(book_structure.get("concept_glossary") or []),
            "foreshadow_count": len(book_structure.get("foreshadow_threads") or []),
            "sha256": hashlib.sha256(bs_bytes).hexdigest(),
        }
    if outline_book is not None:
        outlines_list: list[dict[str, Any]] = []
        for ch in outline_book.get("chapters") or []:
            ch_bytes = json.dumps(ch, ensure_ascii=False, sort_keys=True).encode("utf-8")
            outlines_list.append(
                {
                    "schema_version": 1,
                    "work_id": str(outline_book.get("work_id", work_id)),
                    "volume_index": max(1, int(ch.get("volume_index", 1))),
                    "chapter_index": max(1, int(ch.get("chapter_index", 1))),
                    "chapter_title": str(
                        ch.get("chapter_title") or f"Chapter {ch.get('chapter_index', 1)}"
                    ),
                    "discourse_index": max(0, int(ch.get("discourse_index", 0))),
                    "temporal_mode": str(ch.get("temporal_mode", "present")),
                    "pov_actor": str(ch.get("pov_actor", "narrator")),
                    "compression_ratio": round(float(ch.get("compression_ratio", 0.0)), 4),
                    "factual_anchor_count": len(ch.get("factual_anchors") or []),
                    "sha256": hashlib.sha256(ch_bytes).hexdigest(),
                }
            )
        out["chapter_outlines"] = outlines_list
    return out


def export_staging_svg(world_package: dict[str, Any], storyboard: dict[str, Any]) -> str:
    """Export top-down staging SVG via optional native C++ wgp_cli bridge."""
    nb = get_optional_native_bridge()
    res = nb.export_staging_diagram(
        {"cinematography": storyboard, "world_name": world_package.get("work_id", "world")},
        mode="layout_blocking",
        fmt="svg",
    )
    return str(res.get("content", res.get("svg", "")))


def render_world_bible_md(world_package: dict[str, Any]) -> str:
    """Render concise human-readable World Bible summary."""
    l1 = world_package.get("layer_1_substrate") or {}
    lines = [
        f"# World Bible: {world_package.get('work_id', 'unknown')}",
        "",
        "## L1 Ontology & Rules",
        f"- 7D: `{json.dumps(l1.get('ontology_7d', {}), ensure_ascii=False)}`",
        f"- Epochs: {len(l1.get('epochs', []))}",
        f"- Rules: {len(l1.get('versioned_rules', []))}",
    ]
    for vr in l1.get("versioned_rules", []):
        span = vr.get("effective_span") or {}
        sup = f" -> `{span['superseded_by']}`" if span.get("superseded_by") else ""
        lines.append(
            f"  - `{vr.get('rule_id')}` [{vr.get('category')}] Ch.{span.get('start_chapter', 1)}..{span.get('end_chapter', 1)}{sup}: {vr.get('formal_expr', '')}"
        )
    lines.extend(["", "## L2 Growable Entities"])
    for e in world_package.get("layer_2_entities", []):
        tracks = ", ".join(
            str(gt.get("track_id")) for gt in (e.get("growth_tracks") or []) if isinstance(gt, dict)
        )
        tr_note = f" | tracks={tracks}" if tracks else ""
        lines.append(
            f"- `{e['entity_id']}` ({e['kind']}, {e['multiplicity']}): {e['canonical_name']}{tr_note}"
        )
    return "\n".join(lines) + "\n"


def render_audit_report_md(
    world_package: dict[str, Any],
    conflicts: list[dict[str, str]],
    violations: list[dict[str, Any]],
) -> str:
    """Render audit_report.md summarizing visual-text conflicts and ledger diagnostics."""
    lines = [
        f"# Audit Report: {world_package.get('work_id', 'unknown')}",
        "",
        f"- Visual-Text Conflicts: `{len(conflicts)}`",
        f"- StateLedger Violations: `{len(violations)}`",
        "",
    ]
    for c in conflicts:
        lines.append(
            f"- [{c.get('code', 'VISUAL_TEXT_MISMATCH')}] `{c.get('target_id')}` field `{c.get('field')}`: art=`{c.get('art_value')}` vs text=`{c.get('text_value')}`"
        )
    for v in violations:
        lines.append(
            f"- [{v.get('code')}] scene=`{v.get('scene_id')}` entity=`{v.get('entity_id')}`: {v.get('message')}"
        )
    return "\n".join(lines) + "\n"


def render_book_structure_md(book_structure: dict[str, Any]) -> str:
    """Render BookStructure to human-readable Markdown covering volumes, arcs, and concept glossary."""
    onto = book_structure.get("ontology_7d") or {}
    lines: list[str] = [
        f"# Book Structure: {book_structure.get('book_title', book_structure.get('work_id', 'unknown'))}",
        "",
        f"- Work ID: `{book_structure.get('work_id', '')}`",
        f"- Genre Profiles: `{', '.join(book_structure.get('genre_profiles') or ['auto'])}`",
        f"- Total Chapters: `{book_structure.get('source_stats', {}).get('total_chapters', 0)}`",
        f"- Ontology 7D: `{onto.get('era')}` | `{onto.get('biome')}` | `{onto.get('worldview')}` | `{onto.get('style')}`",
        "",
        "## Distilled World Setting (Growth Tracks, Rules & Invariants)",
        "",
    ]
    for gt in book_structure.get("growth_tracks") or []:
        lines.append(
            f"- GrowthTrack `{gt.get('track_id')}`: {' -> '.join(str(t) for t in (gt.get('tiers') or []))}"
        )
    for vr in book_structure.get("versioned_rules") or []:
        span = vr.get("effective_span") or {}
        sup = f" -> `{span['superseded_by']}`" if span.get("superseded_by") else ""
        lines.append(
            f"- Rule `{vr.get('rule_id')}` [{vr.get('category')}] (Ch.{span.get('start_chapter', 1)}..{span.get('end_chapter', 1)}{sup}): {vr.get('formal_expr', '')}"
        )
    for inv in book_structure.get("numerical_invariants") or []:
        lines.append(
            f"- Invariant `{inv.get('invariant_id')}` [{inv.get('domain')}]: {inv.get('canonical_statement', '')}"
        )
    lines.extend(["", "## Volumes & Story Arcs", ""])
    arcs_by_id = {str(a.get("arc_id")): a for a in (book_structure.get("story_arcs") or [])}
    for vol in book_structure.get("volumes") or []:
        c_range = vol.get("chapter_range") or [1, 1]
        lines.append(
            f"### Volume {vol.get('volume_index')}: {vol.get('title')} (Ch {c_range[0]}..{c_range[1]})"
        )
        for aid in vol.get("arc_ids") or []:
            arc = arcs_by_id.get(str(aid))
            if arc:
                ar = arc.get("chapter_range") or [1, 1]
                lines.append(
                    f"- Arc `{aid}` ({ar[0]}..{ar[1]}): {arc.get('arc_goal', '')} | Conflict: {arc.get('central_conflict', '')}"
                )
        lines.append("")

    from .genre_profiles import CANONICAL_GROUPS, canonical_group_for_concept

    glossary = book_structure.get("concept_glossary") or []
    lines.extend(["## Proper-Noun Concept Glossary", ""])
    if not glossary:
        lines.append("- (empty)")
    else:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for c in glossary:
            if not isinstance(c, dict):
                continue
            bucket = str(c.get("canonical_group") or "").strip() or canonical_group_for_concept(
                str(c.get("category", "")),
                str(c.get("canonical_term", "")),
                str(c.get("sub_kind") or ""),
            )
            grouped.setdefault(bucket, []).append(c)

        ordered_buckets = [b for b in CANONICAL_GROUPS if b in grouped] + [
            b for b in grouped if b not in CANONICAL_GROUPS
        ]
        for bucket in ordered_buckets:
            items = grouped[bucket]
            lines.extend([f"### Group: {bucket} ({len(items)})", ""])
            for c in items:
                facts = "; ".join(
                    f"Ch.{pf.get('chapter')}: {pf.get('fact')}"
                    for pf in (c.get("progressive_facts") or [])
                )
                group_tag = f", {bucket}/{c.get('sub_kind', 'general')}"
                lines.append(
                    f"- **{c.get('canonical_term')}** (`{c.get('concept_id')}`, {c.get('category')}{group_tag}, "
                    f"{c.get('maturity_stage')}, first Ch.{c.get('first_seen_chapter')}): {facts}"
                )
            lines.append("")

    lines.extend(["", "## Entities & Foreshadow Threads", ""])
    for ent in book_structure.get("entities") or []:
        lines.append(
            f"- Entity `{ent.get('entity_id')}`: {ent.get('canonical_name')} ({ent.get('kind')})"
        )
    for th in book_structure.get("foreshadow_threads") or []:
        lines.append(
            f"- Thread `{th.get('thread_id')}` [{th.get('status')}] Ch.{th.get('plant_chapter')} -> {th.get('payoff_chapter')}: {th.get('description')}"
        )
    return "\n".join(lines) + "\n"


def render_chapter_outlines_md(outline_book: dict[str, Any]) -> str:
    """Render ChapterOutlineBook to Markdown ordered by discourse_index."""
    lines: list[str] = [
        f"# Chapter Outlines: {outline_book.get('work_id', 'unknown')}",
        "",
        f"- Total Chapters: `{outline_book.get('total_chapters', len(outline_book.get('chapters') or []))}`",
        "",
    ]
    chapters = sorted(
        outline_book.get("chapters") or [], key=lambda c: int(c.get("discourse_index", 0))
    )
    for ch in chapters:
        lines.append(
            f"## Ch.{ch.get('chapter_index')} (Vol {ch.get('volume_index')}): {ch.get('chapter_title')} "
            f"[{ch.get('temporal_mode')}, ratio={ch.get('compression_ratio')}]"
        )
        lines.append(
            f"- POV: `{ch.get('pov_actor')}` | Zones: {', '.join(ch.get('active_zones') or [])}"
        )
        lines.append(
            f"- Goal: {ch.get('chapter_goal', '')} | Conflict: {ch.get('core_conflict', '')}"
        )
        lines.append(f"- Plot: {ch.get('plot_summary', '')}")
        if ch.get("concepts_touched"):
            touched = ", ".join(
                f"{t.get('canonical_term')}({t.get('update_type')})" for t in ch["concepts_touched"]
            )
            lines.append(f"- Concepts: {touched}")
        if ch.get("factual_anchors"):
            anchors = "; ".join(
                f"{a.get('term')}={a.get('value_or_note')}" for a in ch["factual_anchors"]
            )
            lines.append(f"- Anchors: {anchors}")
        lines.append("")
    return "\n".join(lines) + "\n"
