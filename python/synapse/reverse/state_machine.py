"""Temporal-isolated stateful extraction ledger, 4-way entity linker, and <=16K ContextSlice builder."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

MAX_CONTEXT_SLICE_TOKENS = 16000
DEFAULT_SNAPSHOT_STRIDE = 25


@dataclass(frozen=True)
class EntityResolutionDecision:
    """Four-way entity disambiguation outcome logged to entity_resolution_log.jsonl."""

    mention: str
    decision: str  # SAME_PERSONA | SAME_ENTITY_DIFFERENT_PERSONA | DISTINCT_ENTITY_IMPERSONATION | DISTINCT_ENTITY
    entity_id: str
    persona_id: str | None = None
    impersonating_entity_id: str | None = None
    confidence: float = 1.0


class StateMachine:
    """Rolling StateLedger with stride=25 snapshots, temporal_mode isolation, and checkpointing."""

    def __init__(self, snapshot_stride: int = DEFAULT_SNAPSHOT_STRIDE) -> None:
        self.snapshot_stride = max(1, int(snapshot_stride))
        self.entities: dict[str, dict[str, Any]] = {}
        self.scenes: list[dict[str, Any]] = []
        self.snapshots: list[dict[str, Any]] = []
        self.resolution_log: list[dict[str, Any]] = []
        self.retcon_overrides: list[dict[str, Any]] = []

        # Live present-time state
        self._entity_zones: dict[str, str] = {}
        self._entity_alive: dict[str, bool] = {}
        self._unique_owners: dict[str, str | None] = {}
        self._destroyed_items: set[str] = set()
        self._fungible_stocks: dict[str, dict[str, float]] = {}
        self._slot_attachments: dict[str, dict[str, list[str]]] = {}
        self._known_secrets: dict[str, set[str]] = {}
        self._observer_persona_links: dict[str, dict[str, list[set[str]]]] = {}
        self._active_foreshadows: dict[str, dict[str, Any]] = {}

    def register_entity(self, entity: dict[str, Any], initial_zone: str = "") -> None:
        eid = str(entity["entity_id"])
        self.entities[eid] = copy.deepcopy(entity)
        self._entity_alive.setdefault(eid, True)
        if initial_zone:
            self._entity_zones[eid] = initial_zone

    def resolve_mention(
        self,
        mention: str,
        *,
        candidate_persona_id: str | None = None,
        impersonating_entity_id: str | None = None,
        context_entity_id: str | None = None,
    ) -> EntityResolutionDecision:
        """4-way entity disambiguation preventing sibling over-merge and persona collapse."""
        if impersonating_entity_id and context_entity_id:
            dec = EntityResolutionDecision(
                mention=mention,
                decision="DISTINCT_ENTITY_IMPERSONATION",
                entity_id=context_entity_id,
                persona_id=candidate_persona_id,
                impersonating_entity_id=impersonating_entity_id,
                confidence=0.95,
            )
            self.resolution_log.append(dec.__dict__)
            return dec

        for eid, ent in self.entities.items():
            for ps in ent.get("personas", []):
                if (
                    ps.get("display_name") == mention
                    or ps.get("persona_id") == candidate_persona_id
                ):
                    same_default = bool(ps.get("known_by_default", True)) and ps.get(
                        "display_name"
                    ) == ent.get("canonical_name")
                    dec = EntityResolutionDecision(
                        mention=mention,
                        decision="SAME_PERSONA"
                        if same_default
                        else "SAME_ENTITY_DIFFERENT_PERSONA",
                        entity_id=eid,
                        persona_id=ps.get("persona_id"),
                        impersonating_entity_id=ps.get("impersonating_entity_id"),
                        confidence=0.98,
                    )
                    self.resolution_log.append(dec.__dict__)
                    return dec

            if mention == ent.get("canonical_name") or mention in ent.get("aliases", []):
                dec = EntityResolutionDecision(
                    mention=mention,
                    decision="SAME_PERSONA",
                    entity_id=eid,
                    persona_id=(ent.get("personas") or [{}])[0].get("persona_id"),
                    confidence=0.95,
                )
                self.resolution_log.append(dec.__dict__)
                return dec

        # High fuzzy similarity without shared alias is NOT blindly merged for short CN names.
        for eid, ent in self.entities.items():
            ratio = SequenceMatcher(None, mention, ent.get("canonical_name", "")).ratio()
            if len(mention) >= 4 and ratio >= 0.88:
                dec = EntityResolutionDecision(
                    mention=mention,
                    decision="SAME_PERSONA",
                    entity_id=eid,
                    confidence=round(ratio, 3),
                )
                self.resolution_log.append(dec.__dict__)
                return dec

        new_id = context_entity_id or f"entity_{len(self.entities) + 1:04d}"
        dec = EntityResolutionDecision(
            mention=mention,
            decision="DISTINCT_ENTITY",
            entity_id=new_id,
            confidence=0.9,
        )
        self.resolution_log.append(dec.__dict__)
        return dec

    def _link_observer_personas(
        self, observer_id: str, entity_id: str, persona_a: str, persona_b: str
    ) -> None:
        if not (observer_id and entity_id and persona_a and persona_b):
            return
        groups = self._observer_persona_links.setdefault(observer_id, {}).setdefault(entity_id, [])
        merged_group = {persona_a, persona_b}
        remaining: list[set[str]] = []
        for g in groups:
            if g & merged_group:
                merged_group |= g
            else:
                remaining.append(g)
        remaining.append(merged_group)
        self._observer_persona_links[observer_id][entity_id] = remaining

    def visible_personas_for_observer(self, observer_id: str, entity_id: str) -> list[str]:
        """Return persona IDs visible to observer_id without leaking unlinked hidden personas."""
        ent = self.entities.get(entity_id, {})
        all_personas = ent.get("personas", [])
        if observer_id == entity_id:
            return [p["persona_id"] for p in all_personas]
        linked_groups = self._observer_persona_links.get(observer_id, {}).get(entity_id, [])
        visible: set[str] = {
            p["persona_id"] for p in all_personas if p.get("known_by_default", True)
        }
        for g in linked_groups:
            if g & visible:
                visible |= g
        return sorted(visible)

    def _apply_present_delta(self, d: dict[str, Any]) -> None:
        op = d.get("op", "")
        eid = str(d.get("entity_id", ""))
        if op == "move_zone":
            self._entity_zones[eid] = str(d.get("value", ""))
        elif op == "transfer_item":
            item = str(d.get("item_id") or eid)
            if item not in self._destroyed_items:
                self._unique_owners[item] = str(d.get("target_id") or d.get("value") or "")
        elif op == "destroy_item":
            item = str(d.get("item_id") or eid)
            self._destroyed_items.add(item)
            self._unique_owners.pop(item, None)
        elif op == "grant_quantity":
            item = str(d.get("item_id") or d.get("value") or "")
            stocks = self._fungible_stocks.setdefault(eid, {})
            stocks[item] = stocks.get(item, 0.0) + float(d.get("delta", 0.0))
        elif op == "consume_quantity":
            item = str(d.get("item_id") or d.get("value") or "")
            stocks = self._fungible_stocks.setdefault(eid, {})
            stocks[item] = max(0.0, stocks.get(item, 0.0) - float(d.get("delta", 0.0)))
        elif op == "attach_slot":
            slot_id = str(d.get("slot_id", ""))
            item = str(d.get("item_id") or d.get("value") or "")
            self._slot_attachments.setdefault(eid, {}).setdefault(slot_id, []).append(item)
        elif op == "detach_slot":
            slot_id = str(d.get("slot_id", ""))
            item = str(d.get("item_id") or d.get("value") or "")
            attached = self._slot_attachments.get(eid, {}).get(slot_id, [])
            if item in attached:
                attached.remove(item)
        elif op == "learn_secret":
            self._known_secrets.setdefault(eid, set()).add(str(d.get("value", "")))
        elif op == "forget_secret":
            self._known_secrets.get(eid, set()).discard(str(d.get("value", "")))
        elif op == "entity_death":
            self._entity_alive[eid] = False
        elif op == "resurrect":
            self._entity_alive[eid] = True
        elif op == "reveal_persona_link":
            obs = str(d.get("observer_id") or d.get("target_id") or "")
            self._link_observer_personas(
                obs, eid, str(d.get("persona_a", "")), str(d.get("persona_b", ""))
            )

    def _materialize_snapshot(self, chronological_index: int) -> dict[str, Any]:
        return {
            "chronological_index": chronological_index,
            "entity_zones": dict(self._entity_zones),
            "entity_alive": dict(self._entity_alive),
            "unique_item_owners": dict(self._unique_owners),
            "fungible_stocks": {k: dict(v) for k, v in self._fungible_stocks.items()},
            "slot_attachments": {
                ek: {sk: list(sv) for sk, sv in sv_map.items()}
                for ek, sv_map in self._slot_attachments.items()
            },
        }

    def apply_scene(self, scene: dict[str, Any]) -> None:
        """Append a SceneEntry and advance StateLedger only when temporal_mode == 'present'."""
        sc_copy = copy.deepcopy(scene)
        self.scenes.append(sc_copy)
        tm = sc_copy.get("temporal_mode", "present")
        if tm != "present":
            return

        for beat in sc_copy.get("beats", []):
            fs = beat.get("foreshadow_op")
            if isinstance(fs, dict) and fs.get("id"):
                fid = str(fs["id"])
                if fs.get("op") == "payoff":
                    self._active_foreshadows.pop(fid, None)
                else:
                    self._active_foreshadows[fid] = dict(fs)

        for delta in sc_copy.get("state_deltas", []):
            self._apply_present_delta(delta)

        chrono = int(sc_copy.get("chronological_index", len(self.scenes) - 1))
        if (chrono + 1) % self.snapshot_stride == 0:
            self.snapshots.append(self._materialize_snapshot(chrono))

    def save_checkpoint(self, path: Path, last_chapter: int) -> None:
        """Persist resumable chapter checkpoint JSON."""
        payload = {
            "last_chapter": last_chapter,
            "snapshot_stride": self.snapshot_stride,
            "entities": self.entities,
            "scenes": self.scenes,
            "snapshots": self.snapshots,
            "resolution_log": self.resolution_log,
            "retcon_overrides": self.retcon_overrides,
            "live_state": {
                "entity_zones": self._entity_zones,
                "entity_alive": self._entity_alive,
                "unique_owners": self._unique_owners,
                "destroyed_items": sorted(self._destroyed_items),
                "fungible_stocks": self._fungible_stocks,
                "slot_attachments": self._slot_attachments,
                "known_secrets": {k: sorted(v) for k, v in self._known_secrets.items()},
                "observer_persona_links": {
                    obs: {ent: [sorted(g) for g in groups] for ent, groups in ent_map.items()}
                    for obs, ent_map in self._observer_persona_links.items()
                },
                "active_foreshadows": self._active_foreshadows,
            },
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load_checkpoint(cls, path: Path) -> tuple[StateMachine, int]:
        """Restore StateMachine and resume chapter index from checkpoint JSON."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        sm = cls(snapshot_stride=int(raw.get("snapshot_stride", DEFAULT_SNAPSHOT_STRIDE)))
        sm.entities = raw.get("entities", {})
        sm.scenes = raw.get("scenes", [])
        sm.snapshots = raw.get("snapshots", [])
        sm.resolution_log = raw.get("resolution_log", [])
        sm.retcon_overrides = raw.get("retcon_overrides", [])
        live = raw.get("live_state", {})
        sm._entity_zones = live.get("entity_zones", {})
        sm._entity_alive = live.get("entity_alive", {})
        sm._unique_owners = live.get("unique_owners", {})
        sm._destroyed_items = set(live.get("destroyed_items", []))
        sm._fungible_stocks = live.get("fungible_stocks", {})
        sm._slot_attachments = live.get("slot_attachments", {})
        sm._known_secrets = {k: set(v) for k, v in live.get("known_secrets", {}).items()}
        sm._observer_persona_links = {
            obs: {ent: [set(g) for g in groups] for ent, groups in ent_map.items()}
            for obs, ent_map in live.get("observer_persona_links", {}).items()
        }
        sm._active_foreshadows = live.get("active_foreshadows", {})
        return sm, int(raw.get("last_chapter", 0))


def _estimate_tokens(obj: Any) -> int:
    serialized = json.dumps(obj, ensure_ascii=False)
    return max(1, len(serialized) // 2)


def build_context_slice(
    scenes: list[dict[str, Any]],
    entities: dict[str, dict[str, Any]],
    *,
    target_chapter: int,
    versioned_rules: list[dict[str, Any]] | None = None,
    visual_anchors: list[dict[str, Any]] | None = None,
    snapshot_stride: int = DEFAULT_SNAPSHOT_STRIDE,
    max_tokens: int = MAX_CONTEXT_SLICE_TOKENS,
) -> dict[str, Any]:
    """Build spoiler-free ContextSlice(k) strictly truncated at t < start_chrono and <= 16K tokens."""
    ordered = sorted(scenes, key=lambda s: int(s.get("chronological_index", 0)))
    target_scenes = [
        s for s in ordered if int((s.get("chapter_ref") or {}).get("chapter", 1)) == target_chapter
    ]
    if not target_scenes:
        raise ValueError(f"No scenes found for target_chapter={target_chapter}")

    start_chrono = min(int(s.get("chronological_index", 0)) for s in target_scenes)
    sm = StateMachine(snapshot_stride=snapshot_stride)
    for _eid, ent in entities.items():
        sm.register_entity(ent)

    for sc in ordered:
        if int(sc.get("chronological_index", 0)) >= start_chrono:
            break
        sm.apply_scene(sc)

    pov_actor = str(target_scenes[0].get("pov_actor", "narrator"))
    relevant_ids: set[str] = {pov_actor}
    relevant_zones: set[str] = set()
    for sc in target_scenes:
        relevant_zones.add(str(sc.get("zone_id", "")))
        for b in sc.get("beats", []):
            relevant_ids.update(str(p) for p in b.get("participants", []))
        for d in sc.get("state_deltas", []):
            if d.get("entity_id"):
                relevant_ids.add(str(d["entity_id"]))
            if d.get("target_id"):
                relevant_ids.add(str(d["target_id"]))
            if d.get("item_id"):
                relevant_ids.add(str(d["item_id"]))

    entity_slices: list[dict[str, Any]] = []
    for eid in sorted(relevant_ids):
        if eid not in sm.entities:
            continue
        ent = sm.entities[eid]
        visible_persona_ids = sm.visible_personas_for_observer(pov_actor, eid)
        filtered_personas = [
            p for p in ent.get("personas", []) if p.get("persona_id") in visible_persona_ids
        ]
        entity_slices.append(
            {
                "entity_id": eid,
                "canonical_name": ent.get("canonical_name"),
                "kind": ent.get("kind"),
                "multiplicity": ent.get("multiplicity", "unique"),
                "visible_personas": filtered_personas,
                "voice_profile": ent.get("voice_profile", {}),
                "state_before": {
                    "alive": sm._entity_alive.get(eid, True),
                    "zone_id": sm._entity_zones.get(eid, ""),
                    "fungible_stocks": sm._fungible_stocks.get(eid, {}),
                    "slot_attachments": sm._slot_attachments.get(eid, {}),
                    "known_secrets": sorted(sm._known_secrets.get(eid, set()))
                    if eid == pov_actor
                    else [],
                },
            }
        )

    active_rules = [
        r
        for r in (versioned_rules or [])
        if int((r.get("effective_span") or {}).get("start_chapter", 1))
        <= target_chapter
        <= int((r.get("effective_span") or {}).get("end_chapter", 999999))
    ]

    def _anchor_in_chapter(va: dict[str, Any], chapter: int) -> bool:
        span = va.get("effective_span")
        if isinstance(span, dict):
            start_ch = int(span.get("start_chapter", 1))
            end_ch = int(span.get("end_chapter", 999999))
            return start_ch <= chapter <= end_ch
        if isinstance(span, (list, tuple)) and len(span) == 2:
            return int(span[0]) <= chapter <= int(span[1])
        return False

    active_anchors = [
        va
        for va in (visual_anchors or [])
        if (va.get("target_id") in relevant_ids or va.get("target_id") in relevant_zones)
        and _anchor_in_chapter(va, target_chapter)
    ]

    ctx: dict[str, Any] = {
        "target_chapter": target_chapter,
        "truncated_before_chronological_index": start_chrono,
        "pov_actor": pov_actor,
        "zones": sorted(z for z in relevant_zones if z),
        "active_rules": active_rules,
        "entities": entity_slices,
        "active_foreshadows": list(sm._active_foreshadows.values()),
        "visual_anchors": active_anchors,
        "target_beats": [
            {
                "scene_id": s.get("scene_id"),
                "temporal_mode": s.get("temporal_mode", "present"),
                "scene_goal": s.get("scene_goal", ""),
                "obstacle": s.get("obstacle", ""),
                "charge": s.get("charge"),
                "beats": s.get("beats", []),
            }
            for s in target_scenes
        ],
    }

    # Relevance trim if estimated tokens exceed hard 16K budget.
    if _estimate_tokens(ctx) > max_tokens and len(ctx["active_foreshadows"]) > 8:
        ctx["active_foreshadows"] = ctx["active_foreshadows"][:8]
    if _estimate_tokens(ctx) > max_tokens and len(ctx["active_rules"]) > 12:
        ctx["active_rules"] = ctx["active_rules"][:12]
    if _estimate_tokens(ctx) > max_tokens:
        # Drop non-essential background fields while keeping target_beats & entities intact.
        for es in ctx["entities"]:
            es.pop("voice_profile", None)
    return ctx
