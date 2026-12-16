"""Bottom-up world-setting distillation layer (RFC 0104 v1.1 Stage D).

Synthesizes Ontology 7D profiles, ordered GrowthTracks, VersionedRules (with
effective_span/superseded_by), NumericalInvariants, and soft/hard MacroEpochs
from normalized 5-bucket story knowledge bases without overwriting curated fixtures.
"""

from __future__ import annotations

import copy
import re
from typing import Any

from .genre_profiles import detect_genre_profiles, enrich_concept_entry

_DEFAULT_ONTOLOGY_PLACEHOLDERS = {
    "era": {"era:unspecified"},
    "biome": {"biome:unspecified"},
    "worldview": {"worldview:unspecified", "worldview:mystery_supernatural"},
    "style": {"style:unspecified", "style:literary_fiction"},
    "role": {"role:unspecified", "role:protagonist"},
    "species": {"species:unspecified"},
    "scale": {"scale:unspecified", "scale:campaign"},
}

_CANONICAL_TIER_ORDERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "occult_sequence",
        ("序列9", "序列8", "序列7", "序列6", "序列5", "序列4", "序列3", "序列2", "序列1", "序列0"),
    ),
    (
        "xianxia_realms",
        (
            "炼气",
            "练气",
            "筑基",
            "结丹",
            "假丹",
            "金丹",
            "元婴",
            "化神",
            "炼虚",
            "合体",
            "大乘",
            "渡劫",
            "真仙",
            "金仙",
            "太乙",
            "大罗",
        ),
    ),
    (
        "martial_dao_realms",
        ("开窍", "蓄气", "半步外景", "外景", "法身", "造化", "传说", "彼岸", "道果"),
    ),
    (
        "magitech_tiers",
        ("觉醒", "真女巫", "超凡之上"),
    ),
    (
        "wuxia_ranks",
        ("九品", "八品", "七品", "六品", "五品", "四品", "三品", "二品", "一品", "宗师", "大宗师"),
    ),
    (
        "xuezhong_realms",
        ("金刚境", "指玄境", "天象境", "陆地神仙"),
    ),
)

_CURRENCY_RATIO_RE = re.compile(
    r"1\s*(金镑|苏勒|银镑)\s*(?:兑换|等于|合|=|约)?\s*(\d+)\s*(苏勒|便士)"
)
_RATIO_ANCHOR_RE = re.compile(
    r"(\d+|一|二|十|百|千|万)[^，。\n]{0,10}(?:=|等于|折合|枚|块|发|斤|吨|倍|级|序列|阶段)"
)
_FACT_SPAM_RE = re.compile(r"^Ch\.\d+\s*(?:提及|mention\b)")


def _compact_progressive_facts(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate repetitive Ch.X mention placeholders while preserving monotonic milestones."""
    if len(facts) <= 3:
        return facts
    kept: list[dict[str, Any]] = []
    seen_semantic: set[str] = set()
    for idx, item in enumerate(facts):
        if not isinstance(item, dict) or "chapter" not in item or "fact" not in item:
            continue
        fact_txt = str(item["fact"]).strip()
        is_spam = bool(_FACT_SPAM_RE.match(fact_txt))
        if idx == 0 or idx == len(facts) - 1 or not is_spam:
            norm = re.sub(r"^Ch\.\d+\s*", "", fact_txt)
            if is_spam or norm not in seen_semantic:
                if not is_spam:
                    seen_semantic.add(norm)
                kept.append({"chapter": int(item["chapter"]), "fact": fact_txt[:160]})
    if not kept and facts:
        first = facts[0]
        kept = [{"chapter": int(first["chapter"]), "fact": str(first["fact"])[:160]}]
    kept.sort(key=lambda pf: int(pf["chapter"]))
    return kept


def _infer_genre_profiles_from_structure(
    book_structure: dict[str, Any],
    outline_book: dict[str, Any] | None,
    corpus_samples: list[tuple[int, str]] | None,
) -> list[str]:
    existing = [str(p) for p in (book_structure.get("genre_profiles") or []) if str(p).strip()]
    if existing:
        return existing
    chunks: list[str] = []
    if corpus_samples:
        chunks.extend(txt for _ch, txt in corpus_samples[:24])
    for c in book_structure.get("concept_glossary") or []:
        chunks.append(str(c.get("canonical_term", "")))
        if c.get("current_definition"):
            chunks.append(str(c["current_definition"]))
    for z in book_structure.get("zones") or []:
        chunks.append(str(z.get("canonical_name") or z.get("label") or z.get("zone_id") or ""))
    if outline_book:
        for ch in (outline_book.get("chapters") or [])[:40]:
            chunks.append(str(ch.get("chapter_title", "")))
            chunks.append(str(ch.get("plot_summary", "")))
            for anc in ch.get("factual_anchors") or []:
                chunks.append(f"{anc.get('term', '')} {anc.get('value_or_note', '')}")
    return detect_genre_profiles("\n".join(chunks))


def _infer_ontology_7d(
    existing_onto: dict[str, str],
    profiles: list[str],
    book_structure: dict[str, Any],
) -> dict[str, str]:
    """Infer ARCH-ONTO-0001 7D labels without overwriting explicit non-default ontology values."""
    onto = dict(existing_onto or {})
    is_curated = (
        onto.get("era", "era:unspecified") not in _DEFAULT_ONTOLOGY_PLACEHOLDERS["era"]
        and onto.get("biome", "biome:unspecified") not in _DEFAULT_ONTOLOGY_PLACEHOLDERS["biome"]
    )
    if is_curated:
        return onto

    profile_set = set(profiles)
    title_text = str(book_structure.get("book_title") or "")
    terms_text = " ".join(
        str(c.get("canonical_term", ""))
        for c in (book_structure.get("concept_glossary") or [])[:200]
    )
    zones_text = " ".join(
        str(z.get("canonical_name") or z.get("zone_id") or "")
        for z in (book_structure.get("zones") or [])[:80]
    )
    combined = f"{title_text} {terms_text} {zones_text}"

    # Default multi-genre selection prioritized by dominant world architecture.
    inferred = {
        "era": "era:classical",
        "biome": "biome:mixed_world",
        "worldview": "worldview:speculative_fiction",
        "style": "style:literary_fiction",
        "role": "role:protagonist",
        "species": "species:human",
        "scale": "scale:campaign",
    }
    if "infinite_flow" in profile_set and "xianxia_cultivation" in profile_set:
        inferred.update(
            {
                "era": "era:multiverse_infinite",
                "biome": "biome:mythic_subworlds",
                "worldview": "worldview:oriental_dao_dungeon",
                "style": "style:eastern_wuxia_myth",
                "role": "role:reincarnator_martial_daoist",
                "scale": "scale:planar_multiverse",
            }
        )
    elif "xianxia_cultivation" in profile_set:
        inferred.update(
            {
                "era": "era:classical",
                "biome": "biome:mountain_sect_realms",
                "worldview": "worldview:xianxia_cultivation",
                "style": "style:eastern_xianxia",
                "role": "role:cultivator",
                "scale": "scale:planar_ascension",
            }
        )
    elif "wuxia_historical" in profile_set:
        has_scifi_ruin = "scifi_cosmic" in profile_set or (
            any(k in combined for k in ("神庙", "核", "辐射", "博物馆", "实验室"))
            and ("内库" in combined or "监察院" in combined or "大宗师" in combined)
        )
        if has_scifi_ruin:
            inferred.update(
                {
                    "era": "era:dynastic_post_apocalyptic",
                    "biome": "biome:imperial_capital_and_jianghu",
                    "worldview": "worldview:wuxia_and_scifi_ruin",
                    "style": "style:jianghu_court_intrigue",
                    "role": "role:court_strategist_martials",
                    "scale": "scale:kingdom_and_jianghu",
                }
            )
        else:
            inferred.update(
                {
                    "era": "era:imperial_historical",
                    "biome": "biome:imperial_capital_and_jianghu",
                    "worldview": "worldview:wuxia_historical",
                    "style": "style:jianghu_dynastic_epic",
                    "role": "role:martial_heir_wanderer",
                    "scale": "scale:kingdom_and_jianghu",
                }
            )
    elif "scifi_cosmic" in profile_set:
        has_magic_hybrid = "kingdom_magitech" in profile_set or any(
            k in combined
            for k in (
                "魔法",
                "魔导",
                "魔网",
                "魔石",
                "女巫",
                "神孽",
                "法术",
                "德鲁伊",
                "灵界",
                "幽影界",
            )
        )
        if has_magic_hybrid:
            inferred.update(
                {
                    "era": "era:far_future",
                    "biome": "biome:orbital_and_frontier_worlds",
                    "worldview": "worldview:scifi_fantasy_hybrid",
                    "style": "style:cosmic_rational",
                    "role": "role:commander_explorer",
                    "scale": "scale:planetary_epic",
                }
            )
        else:
            inferred.update(
                {
                    "era": "era:far_future",
                    "biome": "biome:galactic_worlds_and_space",
                    "worldview": "worldview:scifi_space_opera",
                    "style": "style:hard_scifi_rational",
                    "role": "role:galactic_strategist",
                    "scale": "scale:galactic_epic",
                }
            )
    elif "kingdom_magitech" in profile_set:
        inferred.update(
            {
                "era": "era:industrial_transition",
                "biome": "biome:kingdom_frontier_cities",
                "worldview": "worldview:magitech_hybrid",
                "style": "style:industrial_fantasy",
                "role": "role:lord_engineer",
                "scale": "scale:kingdom_warfare",
            }
        )
    elif "western_occult" in profile_set:
        inferred.update(
            {
                "era": "era:industrial",
                "biome": "biome:urban_fog_ports",
                "worldview": "worldview:mystery_occult",
                "style": "style:victorian_gothic",
                "role": "role:beyonder_investigator",
                "scale": "scale:campaign",
            }
        )
    elif "urban_modern" in profile_set:
        is_retro_late_20c = any(
            k in combined for k in ("1990", "198", "199", "九十年代", "八十年代", "冷战", "苏联")
        )
        inferred.update(
            {
                "era": "era:retro_late_20c" if is_retro_late_20c else "era:modern_contemporary",
                "biome": "biome:metropolitan_city",
                "worldview": "worldview:modern_urban_realism",
                "style": "style:urban_career_drama",
                "role": "role:industry_creator",
                "scale": "scale:industry_and_society",
            }
        )

    # Biome texture specialization from actual zones/terms.
    if inferred["biome"] in ("biome:mixed_world", "biome:urban_fog_ports"):
        if combined.count("海") >= 4 and combined.count("城") < combined.count("海"):
            inferred["biome"] = "biome:maritime_archipelago"
        elif any(k in combined for k in ("城堡", "市政厅", "城镇", "工坊", "港口")):
            inferred["biome"] = "biome:urban_industrial"

    for dim, val in inferred.items():
        if onto.get(dim, f"{dim}:unspecified") in _DEFAULT_ONTOLOGY_PLACEHOLDERS.get(dim, set()):
            onto[dim] = val
    return onto


def _infer_zone_scope_mode(name: str, realm_scope: str) -> str:
    if any(k in name for k in ("梦境", "沙箱", "意识")):
        return "dream_layer"
    if any(k in name for k in ("任务", "副本", "轮回")):
        return "subworld_instance"
    if realm_scope == "upper_realm" or any(k in name for k in ("仙域", "仙界", "灵界", "苍穹")):
        return "planar_tier"
    return "primary"


def _distill_macro_epochs_and_zones(
    book_structure: dict[str, Any],
    outline_book: dict[str, Any] | None,
    profiles: list[str],
) -> None:
    volumes = book_structure.get("volumes") or []
    total_chapters = int((book_structure.get("source_stats") or {}).get("total_chapters") or 1)
    if outline_book and outline_book.get("chapters"):
        max_ch = max(int(c.get("chapter_index", 1)) for c in outline_book["chapters"])
        total_chapters = max(total_chapters, max_ch)

    epochs = list(book_structure.get("macro_epochs") or [])
    # Split single-volume long novels into soft saga phases anchored around real transitions.
    if len(volumes) <= 1 and len(epochs) <= 1 and total_chapters >= 60:
        anchor_chapters: list[int] = []
        if outline_book and outline_book.get("chapters"):
            seen_zones: set[str] = set()
            chapters_sorted = sorted(
                outline_book["chapters"], key=lambda c: int(c.get("chapter_index", 1))
            )
            window_new_zones: dict[int, int] = {}
            for ch in chapters_sorted:
                c_idx = int(ch.get("chapter_index", 1))
                for z in ch.get("active_zones") or []:
                    if z not in seen_zones and z != "zone_main":
                        seen_zones.add(z)
                        bucket = max(1, (c_idx // 50) * 50)
                        window_new_zones[bucket] = window_new_zones.get(bucket, 0) + 1
            for cand_c in (total_chapters // 3, (2 * total_chapters) // 3):
                # Snap to nearest 50-chapter transition spike if nearby.
                best = cand_c
                best_score = -1
                for b_ch, cnt in window_new_zones.items():
                    if (
                        abs(b_ch - cand_c) <= max(60, total_chapters // 8)
                        and b_ch > 20
                        and b_ch < total_chapters - 20
                    ) and cnt > best_score:
                        best_score = cnt
                        best = b_ch
                anchor_chapters.append(max(2, min(total_chapters - 2, best)))
        else:
            anchor_chapters = [max(2, total_chapters // 3), max(3, (2 * total_chapters) // 3)]

        splits = sorted({1, *anchor_chapters})
        phase_labels = (
            "初局立足与体系觉醒",
            "势力扩张与规则跃迁",
            "高阶终局与世界重构",
        )
        realm_tiers = ("mortal_origin", "kingdom_expansion", "apex_world_law")
        if "scifi_cosmic" in profiles and "wuxia_historical" not in profiles:
            realm_tiers = ("planetary_sandbox", "continental_industrial", "cosmic_truth")
        elif "xianxia_cultivation" in profiles:
            realm_tiers = ("mortal_realm", "nascent_apex", "upper_ascension")
        elif "wuxia_historical" in profiles:
            realm_tiers = ("jianghu_entry", "court_and_sect_intrigue", "grandmaster_zenith")
        elif "urban_modern" in profiles:
            realm_tiers = ("indie_startup", "industry_expansion", "media_empire")

        new_epochs: list[dict[str, Any]] = []
        for idx, start_ch in enumerate(splits):
            end_ch = (splits[idx + 1] - 1) if idx + 1 < len(splits) else total_chapters
            if end_ch < start_ch:
                end_ch = start_ch
            new_epochs.append(
                {
                    "epoch_id": f"ep_phase_{idx + 1}",
                    "label": phase_labels[min(idx, len(phase_labels) - 1)],
                    "start_chapter": start_ch,
                    "end_chapter": end_ch,
                    "realm_tier": realm_tiers[min(idx, len(realm_tiers) - 1)],
                }
            )
        if new_epochs:
            epochs = new_epochs
            book_structure["macro_epochs"] = epochs
            if outline_book and outline_book.get("chapters"):
                for ch in outline_book["chapters"]:
                    c_idx = int(ch.get("chapter_index", 1))
                    for ep in epochs:
                        if int(ep["start_chapter"]) <= c_idx <= int(ep["end_chapter"]):
                            ch["active_epoch_id"] = ep["epoch_id"]
                            break

    zones = book_structure.get("zones") or []
    for z in zones:
        if not isinstance(z, dict):
            continue
        name = str(z.get("canonical_name") or z.get("label") or z.get("zone_id") or "")
        realm_scope = str(z.get("realm_scope") or "primary")
        z.setdefault("scope_mode", _infer_zone_scope_mode(name, realm_scope))
        if not z.get("epoch_ids") and epochs:
            span = z.get("chapter_span") or [
                int(epochs[0]["start_chapter"]),
                int(epochs[-1]["end_chapter"]),
            ]
            z_start, z_end = int(span[0]), int(span[-1])
            matched = [
                str(ep["epoch_id"])
                for ep in epochs
                if not (z_end < int(ep["start_chapter"]) or z_start > int(ep["end_chapter"]))
            ]
            z["epoch_ids"] = matched or [str(epochs[0]["epoch_id"])]


def _distill_growth_tracks(
    book_structure: dict[str, Any],
    outline_book: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    existing_tracks = list(book_structure.get("growth_tracks") or [])
    if existing_tracks:
        return existing_tracks

    tier_terms: list[tuple[int, str]] = []
    for c in book_structure.get("concept_glossary") or []:
        if c.get("category") == "power_system" or c.get("canonical_group") == "power_tier":
            term = str(c.get("canonical_term", "")).strip()
            if term:
                tier_terms.append((int(c.get("first_seen_chapter", 1)), term))

    delta_tiers: list[tuple[int, str]] = []
    if outline_book:
        for ch in outline_book.get("chapters") or []:
            c_idx = int(ch.get("chapter_index", 1))
            for sd in ch.get("state_deltas") or []:
                if sd.get("op") == "tier_change" and sd.get("value"):
                    delta_tiers.append((c_idx, str(sd["value"]).strip()))

    all_terms = [t for _ch, t in sorted(tier_terms + delta_tiers, key=lambda x: x[0])]
    tracks: list[dict[str, Any]] = []
    used_terms: set[str] = set()

    for track_id, canonical_seq in _CANONICAL_TIER_ORDERS:
        matched: list[str] = []
        for stem in canonical_seq:
            hits = [t for t in all_terms if stem in t]
            if hits:
                # Pick concise representative (shortest clean form matching stem)
                rep = min(hits, key=lambda x: (len(x), x))
                if rep not in matched:
                    matched.append(rep)
                used_terms.update(hits)
        if matched and (track_id not in ("wuxia_ranks", "xuezhong_realms") or len(matched) >= 2):
            tracks.append({"track_id": track_id, "tiers": matched})

    # Add single-digit Sequence N / 序列X track fallback if observed cleanly.
    seq_hits = sorted(
        {t for t in all_terms if re.fullmatch(r"(?:序列|Sequence\s+)\d", t)},
        key=lambda t: int(re.search(r"\d", t).group(0)),  # type: ignore[union-attr]
        reverse=True,
    )
    if seq_hits and not any(tr["track_id"] == "occult_sequence" for tr in tracks):
        tracks.append({"track_id": "occult_sequence", "tiers": seq_hits})
        used_terms.update(seq_hits)

    # Fallback domain mechanic track from top unmapped power_system terms.
    leftover: list[str] = []
    for t in all_terms:
        if t not in used_terms and t not in leftover and len(t) <= 16:
            leftover.append(t)
        if len(leftover) >= 8:
            break
    if not tracks and len(leftover) >= 2:
        tracks.append({"track_id": "world_power_system", "tiers": leftover})

    # Also mirror primary track onto main protagonist if it currently lacks growth_tracks.
    entities = book_structure.get("entities") or []
    if tracks and entities and not (entities[0].get("growth_tracks")):
        entities[0].setdefault("growth_tracks", [])
        entities[0]["growth_tracks"].append(copy.deepcopy(tracks[0]))

    return tracks


_SYNTHETIC_ANCHOR_NOTE_RE = re.compile(
    r"^(?:Ch\.\d+(?:\s*(?:出现(?:专有概念)?|提及|初现|登场|mention\w*|concept\w*))?…*|第\d+章\s*(?:提及|出现|初现).*|…+)$"
)
_QUANT_INVARIANT_CLAUSE_RE = re.compile(
    r"([^，。；\n!?！？]{0,20}\d+(?:\.\d+)?\s*(?:枚|块|个|斤|两|贯|克|升|米|公里|光年|吨|毫米|马力|匹|瓦|千瓦|马赫|美元|美分|金镑|苏勒|便士|灵石|魔石|善功|信用点)[^，。；\n!?！？]{0,12}(?:=|等于|折合|兑换|换算|相当于|上限|极限)[^，。；\n!?！？]{1,20}"
    r"|(?:射程|初速|排量|功率|续航|载重|口径|输出|上限|换算|兑换|汇率)[^，。；\n!?！？]{0,12}\d+(?:\.\d+)?[^，。；\n!?！？]{1,16})"
)


def _is_synthetic_anchor_note(note: str) -> bool:
    clean = note.strip()
    if not clean or _SYNTHETIC_ANCHOR_NOTE_RE.match(clean):
        return True
    return (
        clean.startswith(("Ch.", "ch."))
        and ("…" in clean or "出现" in clean or "提及" in clean)
        and len(clean) <= 32
    )


def _distill_numerical_invariants(
    book_structure: dict[str, Any],
    outline_book: dict[str, Any] | None,
    corpus_samples: list[tuple[int, str]] | None,
) -> list[dict[str, Any]]:
    existing = list(book_structure.get("numerical_invariants") or [])
    if existing:
        return existing

    invariants: list[dict[str, Any]] = []
    seen_stmt: set[str] = set()

    def _add_inv(domain: str, stmt: str, span: dict[str, Any] | None = None) -> None:
        clean = " ".join(stmt.split()).strip()[:240]
        if not clean or clean in seen_stmt:
            return
        seen_stmt.add(clean)
        rec: dict[str, Any] = {
            "invariant_id": f"inv_{domain}_{len(invariants) + 1}",
            "domain": domain,
            "canonical_statement": clean,
        }
        if span:
            rec["valid_span"] = span
        invariants.append(rec)

    # 1. Currency & resource unit invariants from concept glossary & samples.
    currency_terms = [
        str(c["canonical_term"])
        for c in (book_structure.get("concept_glossary") or [])
        if c.get("category") == "currency_unit" or c.get("canonical_group") == "resource_unit"
    ]
    sample_blob = "\n".join(txt for _ch, txt in (corpus_samples or []))
    for m in _CURRENCY_RATIO_RE.finditer(sample_blob):
        _add_inv("currency", f"货币换算不变量: 1{m.group(1)} = {m.group(2)}{m.group(3)}")
    if currency_terms:
        _add_inv(
            "currency",
            f"世界核心通货与资源计量体系: {', '.join(dict.fromkeys(currency_terms[:6]))}",
        )

    # 2. Power-tier ladder invariant.
    for tr in book_structure.get("growth_tracks") or []:
        tiers = [str(t) for t in (tr.get("tiers") or [])]
        if tiers:
            _add_inv("power_tier", f"体系阶梯 ({tr['track_id']}): {' -> '.join(tiers[:10])}")

    # 3. Quantitative factual anchors from chapter outlines (excluding synthetic Ch.N/compacted placeholders).
    if outline_book:
        for ch in outline_book.get("chapters") or []:
            if len(invariants) >= 12:
                break
            for anc in ch.get("factual_anchors") or []:
                note = str(anc.get("value_or_note", "")).strip()
                term = str(anc.get("term", "")).strip()
                if _is_synthetic_anchor_note(note):
                    continue
                if any(ch_d.isdigit() for ch_d in f"{term}{note}") or _RATIO_ANCHOR_RE.search(note):
                    _add_inv(
                        "artifact" if "炮" in term or "石" in term or "药" in term else "other",
                        f"{term}: {note}",
                    )
                    if len(invariants) >= 12:
                        break

    # 4. Bounded quantitative ratio/scale clauses directly grounded in corpus samples.
    if sample_blob and len(invariants) < 8:
        extra_hits = 0
        for m in _QUANT_INVARIANT_CLAUSE_RE.finditer(sample_blob):
            clause = " ".join(m.group(1).split()).strip("，,；;。：: ")[:80]
            if len(clause) < 6:
                continue
            domain = (
                "currency"
                if any(k in clause for k in ("金镑", "苏勒", "便士", "银", "灵石", "善功", "魔石"))
                else "other"
            )
            before = len(invariants)
            _add_inv(domain, clause)
            if len(invariants) > before:
                extra_hits += 1
            if extra_hits >= 4 or len(invariants) >= 12:
                break

    return invariants


def _distill_versioned_rules(
    book_structure: dict[str, Any],
    profiles: list[str],
) -> list[dict[str, Any]]:
    existing = list(book_structure.get("versioned_rules") or [])
    if existing:
        return existing

    epochs = book_structure.get("macro_epochs") or [
        {"epoch_id": "ep_vol_1", "label": "全书基线", "start_chapter": 1, "end_chapter": 1}
    ]
    glossary = book_structure.get("concept_glossary") or []
    worldview = str((book_structure.get("ontology_7d") or {}).get("worldview") or "")
    if worldview == "worldview:scifi_space_opera" or (
        "wuxia_historical" not in profiles
        and any(p in profiles for p in ("scifi_cosmic", "kingdom_magitech"))
        and any(
            c.get("sub_kind") in ("tech_blueprint", "tech_hardware", "world_doctrine")
            for c in glossary
        )
    ):
        rule_category = "tech_rule"
    elif "urban_modern" in profiles or (
        "wuxia_historical" in profiles and "xianxia_cultivation" not in profiles
    ):
        rule_category = "social_law"
    else:
        rule_category = "magic_rule"
    rules: list[dict[str, Any]] = []
    for idx, ep in enumerate(epochs):
        ep_id = str(ep.get("epoch_id", f"ep_{idx + 1}"))
        s_ch = max(1, int(ep.get("start_chapter", 1)))
        e_ch = max(s_ch, int(ep.get("end_chapter", s_ch)))
        tier_label = str(ep.get("realm_tier") or "baseline")

        # Collect concepts emerging or active within this epoch slice.
        local_terms: list[str] = []
        for c in glossary:
            if c.get("sub_kind") == "meta_fiction":
                continue
            fs = int(c.get("first_seen_chapter", 1))
            mentions = c.get("mention_chapters") or [fs]
            active_in_epoch = (
                (s_ch <= fs <= e_ch)
                or any(s_ch <= int(m) <= e_ch for m in mentions)
                or (idx == 0 and fs <= s_ch)
            )
            if active_in_epoch and c.get("canonical_group") in (
                "power_tier",
                "artifact_doc",
                "lore_event",
                "resource_unit",
                "actor_faction",
                "spatial_scope",
            ):
                local_terms.append(str(c["canonical_term"]))
            if len(local_terms) >= 6:
                break

        superseded_by = f"rule_epoch_{idx + 2}" if idx + 1 < len(epochs) else None
        domain_tags = [p for p in profiles if p != "general_fiction"] or ["general_fiction"]
        summary_terms = ", ".join(local_terms) if local_terms else ", ".join(domain_tags)
        formal_expr = (
            f"[{ep.get('label', ep_id)} | tier={tier_label}] 主导世界法则与设定支柱: {summary_terms}"
        )[:240]
        rules.append(
            {
                "rule_id": f"rule_epoch_{idx + 1}",
                "category": rule_category,
                "formal_expr": formal_expr,
                "effective_span": {
                    "epoch_id": ep_id,
                    "start_chapter": s_ch,
                    "end_chapter": e_ch,
                    "superseded_by": superseded_by,
                },
            }
        )
    return rules


def _promote_core_factions(book_structure: dict[str, Any]) -> None:
    """Link core faction concepts cleanly to entities(kind='faction') without breaking schema."""
    entities = list(book_structure.get("entities") or [])
    by_name = {str(e.get("canonical_name", "")): str(e.get("entity_id", "")) for e in entities}
    seen_eids = {str(e.get("entity_id", "")) for e in entities}

    promoted_count = 0
    for c in book_structure.get("concept_glossary") or []:
        term = str(c.get("canonical_term", "")).strip()
        if not term or len(term) > 16:
            continue
        if c.get("category") not in ("organization", "faction"):
            continue
        if c.get("maturity_stage") not in (
            "core_pillar",
            "partially_explained",
            "promoted_to_entity_or_rule",
        ):
            continue
        if term in by_name:
            c["promoted_to_ref"] = f"entities:{by_name[term]}"
            c["maturity_stage"] = "promoted_to_entity_or_rule"
            continue
        if promoted_count >= 12 or c.get("maturity_stage") != "core_pillar":
            continue
        if not term.endswith(
            (
                "教会",
                "教廷",
                "联合会",
                "共助会",
                "议会",
                "协会",
                "学派",
                "军团",
                "宗门",
                "仙宗",
                "剑宗",
                "魔宗",
                "商会",
                "会",
            )
        ):
            continue
        slug_hex = "".join(f"{ord(ch):04x}" for ch in term[:6])
        eid = f"faction_{slug_hex}"
        if eid not in seen_eids:
            seen_eids.add(eid)
            entities.append(
                {
                    "entity_id": eid,
                    "kind": "faction",
                    "multiplicity": "unique",
                    "canonical_name": term,
                    "growth_tracks": [],
                    "slots": [],
                    "personas": [
                        {
                            "persona_id": f"{eid}_default",
                            "display_name": term,
                            "known_by_default": True,
                        }
                    ],
                }
            )
            by_name[term] = eid
            promoted_count += 1
        c["promoted_to_ref"] = f"entities:{by_name[term]}"
        c["maturity_stage"] = "promoted_to_entity_or_rule"

    book_structure["entities"] = entities


def distill_world_setting(
    book_structure: dict[str, Any],
    outline_book: dict[str, Any] | None = None,
    *,
    corpus_samples: list[tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Bottom-up compiler elevating story KB concepts/deltas into structured World Settings.

    Enriches ontology_7d, genre_profiles, macro_epochs, zones, growth_tracks,
    versioned_rules, and numerical_invariants while preserving curated values.
    """
    profiles = _infer_genre_profiles_from_structure(book_structure, outline_book, corpus_samples)
    book_structure["genre_profiles"] = profiles

    for c in book_structure.get("concept_glossary") or []:
        if isinstance(c, dict):
            if c.get("progressive_facts"):
                c["progressive_facts"] = _compact_progressive_facts(list(c["progressive_facts"]))
            enrich_concept_entry(c, profiles)

    _promote_core_factions(book_structure)
    book_structure["ontology_7d"] = _infer_ontology_7d(
        book_structure.get("ontology_7d") or {},
        profiles,
        book_structure,
    )
    _distill_macro_epochs_and_zones(book_structure, outline_book, profiles)
    book_structure["growth_tracks"] = _distill_growth_tracks(book_structure, outline_book)
    book_structure["numerical_invariants"] = _distill_numerical_invariants(
        book_structure, outline_book, corpus_samples
    )
    book_structure["versioned_rules"] = _distill_versioned_rules(book_structure, profiles)
    return book_structure
