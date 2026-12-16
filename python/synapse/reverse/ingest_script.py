"""Deterministic screenplay (.fountain) and branching script AST ingestion."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_HEADING_RE = re.compile(
    r"^\s*((?:INT|EXT|INT\./EXT|I/E)\.[^-\n]+?)(?:\s*-\s*(.+))?\s*$", re.IGNORECASE
)
_TRANSITION_RE = re.compile(r"^\s*(?:[A-Z ]+TO:|FADE (?:IN|OUT)\.?|CUT TO:)\s*$")
_SPEAKER_RE = re.compile(r"^\s*@?([A-Z][A-Z0-9_ .-]{1,32}|[\u4e00-\u9fff]{1,12})\s*$")


def parse_fountain_to_scenes(text: str) -> list[dict[str, Any]]:
    """Parse a Fountain screenplay into initial SceneEntry skeletons."""
    scenes: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    speaker: str | None = None
    beat_idx = 0

    def ensure_scene(zone: str, env_clock: str) -> dict[str, Any]:
        nonlocal beat_idx
        beat_idx = 0
        idx = len(scenes)
        sc = {
            "scene_id": f"sc_{idx + 1:04d}",
            "chronological_index": idx,
            "discourse_index": idx,
            "temporal_mode": "present",
            "chapter_ref": {"volume": 1, "chapter": idx + 1},
            "zone_id": zone,
            "env_clock": env_clock,
            "pov_actor": "narrator",
            "beats": [],
            "state_deltas": [],
        }
        scenes.append(sc)
        return sc

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            speaker = None
            continue
        mh = _HEADING_RE.match(line)
        if mh:
            zone = mh.group(1).strip()
            env_clock = (mh.group(2) or "DAY").strip()
            cur = ensure_scene(zone, env_clock)
            speaker = None
            continue
        if cur is None:
            cur = ensure_scene("INT. UNKNOWN", "DAY")
        if _TRANSITION_RE.match(line):
            continue
        if line.startswith("(") and line.endswith(")"):
            continue
        ms = _SPEAKER_RE.match(line)
        if ms and not line.endswith(("。", ".", "!", "！", "?", "？")):
            speaker = ms.group(1).strip()
            if cur["pov_actor"] == "narrator":
                cur["pov_actor"] = speaker
            continue
        beat_idx += 1
        if speaker:
            cur["beats"].append(
                {
                    "beat_id": f"{cur['scene_id']}_b{beat_idx:02d}",
                    "participants": [speaker],
                    "action": f"{speaker}发言"[:120],
                    "dialogue_intents": [
                        {"speaker": speaker, "target": "scene", "intent": line[:160]}
                    ],
                }
            )
        else:
            cur["beats"].append(
                {
                    "beat_id": f"{cur['scene_id']}_b{beat_idx:02d}",
                    "participants": [cur["pov_actor"]],
                    "action": line[:120],
                }
            )
    return scenes


def parse_script_json_to_scenes(path: Path) -> list[dict[str, Any]]:
    """Parse a structured dialogue-tree JSON script into SceneEntry skeletons."""
    data = json.loads(path.read_text(encoding="utf-8"))
    nodes = data.get("nodes", data if isinstance(data, list) else [])
    scenes: list[dict[str, Any]] = []
    for idx, node in enumerate(nodes):
        if not isinstance(node, dict):
            continue
        speaker = str(node.get("speaker", "narrator"))
        line = str(node.get("text", node.get("action", "")))[:120] or "场景动作"
        scenes.append(
            {
                "scene_id": str(node.get("id", f"sc_{idx + 1:04d}")),
                "chronological_index": idx,
                "discourse_index": idx,
                "temporal_mode": "present",
                "chapter_ref": {"volume": 1, "chapter": idx + 1},
                "zone_id": str(node.get("zone_id", "zone_default")),
                "pov_actor": speaker,
                "beats": [
                    {
                        "beat_id": f"b_{idx + 1:04d}",
                        "participants": [speaker],
                        "action": line,
                        "dialogue_intents": (
                            [
                                {
                                    "speaker": speaker,
                                    "target": str(node.get("target", "scene")),
                                    "intent": line[:160],
                                }
                            ]
                            if node.get("text")
                            else []
                        ),
                    }
                ],
                "state_deltas": [],
            }
        )
    return scenes
