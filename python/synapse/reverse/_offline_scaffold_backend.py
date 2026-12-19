"""Deterministic offline scaffold backend for RFC 0104 unit tests and dry-runs."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from typing import Any

from ._llm_core import ExtractorBackend, ModelConfig
from .outline_contracts import extract_concept_candidates


class OfflineScaffoldBackend(ExtractorBackend):
    """Deterministic zero-network scaffold backend for offline tests, demos, and custom handlers."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        handler_fn: Callable[[str, str, bool], str] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(config, sleep_fn=sleep_fn)
        self._handler_fn = handler_fn

    def _call_text(self, *, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        if self._handler_fn is not None:
            return str(self._handler_fn(system_prompt, user_prompt, json_mode))

        if not json_mode:
            if "DRAFT_PROSE:" in user_prompt and "MISSING_ANCHOR:" in user_prompt:
                draft = user_prompt.split("DRAFT_PROSE:", 1)[1].strip()
                missing = re.findall(r"MISSING_ANCHOR:\s*([^=\n]+)=([^\n]*)", user_prompt)
                patch = "；".join(
                    f"{k.strip()}（{v.strip()}）" if v.strip() else k.strip() for k, v in missing
                )
                return f"{draft}\n\n补充纪要：本节核实并明确记录了{patch}。"

            # Prose reconstruction scaffold honoring outline markers and tier budget cleanly.
            def _grab(label: str, default: str = "") -> str:
                m = re.search(rf"^{label}:\s*(.*)$", user_prompt, flags=re.MULTILINE)
                return m.group(1).strip() if m else default

            title = _grab("CHAPTER_TITLE", "第X章")
            goal = _grab("CHAPTER_GOAL")
            conflict = _grab("CORE_CONFLICT")
            turning = _grab("TURNING_POINT")
            hook = _grab("CHAPTER_HOOK")
            plot_sum = _grab("PLOT_SUMMARY")
            anchors = re.findall(r"^ANCHOR:\s*([^=\n]+)=([^\n]*)", user_prompt, flags=re.MULTILINE)
            events = re.findall(r"^EVENT:\s*(.+)$", user_prompt, flags=re.MULTILINE)
            concepts = re.findall(
                r"^CONCEPT:\s*([^:\n]+):\s*(.*)$", user_prompt, flags=re.MULTILINE
            )

            target_len = 1250
            if "TIER: full" in user_prompt:
                target_len = 2450
            elif "TIER: compact" in user_prompt:
                target_len = 560

            paragraphs: list[str] = [f"# {title}"]
            if plot_sum or goal or conflict:
                lead = "。".join(
                    p
                    for p in (
                        plot_sum,
                        f"当前目标在于{goal}" if goal else "",
                        f"核心阻力为{conflict}" if conflict else "",
                    )
                    if p
                )
                paragraphs.append(lead + "。")
            if events:
                ev_text = "。".join(ev.strip() for ev in events)
                paragraphs.append(f"情节推进中，{ev_text}。")
            if anchors:
                anc_text = "；".join(
                    f"{k.strip()}（{v.strip()}）" if v.strip() else k.strip() for k, v in anchors
                )
                paragraphs.append(f"关键线索与事态锚点明确指向：{anc_text}。")
            if concepts:
                c_text = "；".join(
                    f"{t.strip()}——{d.strip()}" if d.strip() else t.strip() for t, d in concepts
                )
                paragraphs.append(f"围绕局势浮现的专有概念包括：{c_text}。")
            if turning or hook:
                end_line = "。".join(
                    p
                    for p in (
                        f"局势转折在于{turning}" if turning else "",
                        f"章末留下悬念：{hook}" if hook else "",
                    )
                    if p
                )
                paragraphs.append(end_line + "。")

            # Expand atmospheric / psychological prose smoothly until tier minimum character band is met.
            elaboration_pool = (
                "四周灯影与风声随时间推移愈发沉凝，人物在压抑气氛中反复权衡既有证词、器物痕迹与彼此言行间的微妙落差，逐一排查巷道阴影与暗门角落里的细微异常，丝毫不敢放过任何违和之处。",
                "对话表面维持着谨慎克制与试探，但每一句问询与停顿背后都暗藏立场博弈；双方既要借机确认关键情报与来历，又必须严守尚未揭开的隐秘底牌与真正动机。",
                "环境里的寒意、潮气与微弱声响交织出紧绷节奏，视线从衣襟徽记延伸至案头卷宗与残存印痕，沉沉雾霭仿佛随时会吞没街角石阶，将前期铺垫的因果链条逐步收紧。",
                "在暂时告一段落的余波之中，主角把当晚核对的专有名词、人物反应、时间差与隐秘线索依次写入随身手记，反复推演各种可能走向，深知更大的暗流正顺着既有脉络缓缓成形。",
                "夜色深处传来的动静仍未平息，远方传来的低沉回响令空气愈发凝重；每一条尚未闭合的伏笔都在提醒局中之人，看似平常的线索交汇往往正是下一轮风波开启的前奏。",
            )
            idx = 0
            while len("".join("".join(paragraphs).split())) < target_len and idx < 60:
                base_tone = elaboration_pool[idx % len(elaboration_pool)]
                if concepts and idx % 2 == 0:
                    c_term = concepts[idx % len(concepts)][0].strip()
                    paragraphs.append(f"关于「{c_term}」的脉络在此时更显沉重：{base_tone}")
                else:
                    paragraphs.append(base_tone)
                idx += 1

            return "\n\n".join(paragraphs)

        # Structured JSON extraction scaffold for offline pipeline verification.
        ch_match = re.search(r"CHAPTER_INDEX:\s*(\d+)", user_prompt)
        ch_num = int(ch_match.group(1)) if ch_match else 1
        title_match = re.search(r"CHAPTER_TITLE:\s*(.+)", user_prompt)
        ch_title = title_match.group(1).strip() if title_match else f"Chapter {ch_num}"
        wm_profiles: list[str] | None = None
        wm_entities: list[dict[str, Any]] = []
        if "WORKING_MEMORY_JSON:\n" in user_prompt and "\n\nREQUIRED_JSON_KEYS:" in user_prompt:
            try:
                wm_raw = user_prompt.split("WORKING_MEMORY_JSON:\n", 1)[1].split(
                    "\n\nREQUIRED_JSON_KEYS:", 1
                )[0]
                wm_obj = json.loads(wm_raw)
                wm_profiles = (wm_obj.get("layer_a_macro_spine") or {}).get(
                    "genre_profiles"
                ) or None
                wm_entities = list(
                    (wm_obj.get("layer_b_sliding_context") or {}).get("active_entities") or []
                )
            except Exception:
                wm_profiles = None
                wm_entities = []

        src_marker = user_prompt.split("SOURCE_TEXT:", 1)[-1]
        cands = extract_concept_candidates(src_marker, genre_profiles=wm_profiles)
        digest = hashlib.sha256(src_marker[:200].encode("utf-8")).hexdigest()[:8]
        first_sentence = next(
            (ln.strip() for ln in src_marker.splitlines() if ln.strip()), ch_title
        )[:100]

        # Lightweight deterministic actor/zone extraction for transliterated (·) cast and sci-fi places.
        known_hits: list[tuple[int, str]] = []
        known_names: set[str] = set()
        for ent in wm_entities:
            cname = str(ent.get("canonical_name") or "").strip()
            if not cname or cname == "主角":
                continue
            known_names.add(cname)
            aliases = [cname] + [
                str(a).strip() for a in (ent.get("personas") or []) if str(a).strip()
            ]
            cnt = sum(src_marker.count(al) for al in dict.fromkeys(aliases) if len(al) >= 2)
            if cnt > 0:
                known_hits.append((cnt, cname))

        new_entities_out: list[dict[str, Any]] = []
        translit_counts: dict[str, int] = {}
        _title_or_verb_tail = re.compile(
            r"(?:上尉|中尉|少尉|中士|上士|大校|上校|少校|准将|将军|元帅|博士|教授|市长|议员|大帝|皇帝|总长|大使|发言者|先生|女士|小姐|阁下|陛下|"
            r"告诉我|告诉|回答|点头|摇摇头|点点头|笑道|问道|说道|喊道|叹道|喃喃|[的是了说问答笑哭叹喊叫作着过一])+$"
        )
        _role_or_clause_head = re.compile(
            r"^(?:全名|名叫|名叫做|外号|绰号|号称|自称|好友|朋友|青年|少年|中年|老年|学生|代表|律师|数学家|心理史学家|历史学家|"
            r"博士|教授|市长|议员|大帝|皇帝|总长|大使|将军|上尉|中士|亲爱的|若非|假如|假使|不是|正是|就是|便是|则有|还是|却是|"
            r"只有|也是|里的|中的|来的|人的|人是|来找|找过|受到|由于|"
            r"[的是了在和与及或也就都把被让从向对给为叫找想做跟问看说请连同那这其我你他她它而自受因])+"
        )
        _name_cjk = r"(?:(?![与和跟同及对向给被把让由的是在说问答笑哭叹喊叫了着过去来看见找拿我你他她它这那又也还将曾正刚已向并亦且于乃为得])[\u4e00-\u9fff])"
        _translit_re = re.compile(rf"((?:[A-Za-z]{{1,2}}·)?{_name_cjk}{{1,5}}·{_name_cjk}{{1,6}})")
        for m in _translit_re.finditer(src_marker):
            raw_n = m.group(1)
            raw_n = _title_or_verb_tail.sub("", raw_n)
            raw_n = _role_or_clause_head.sub("", raw_n)
            raw_n = _title_or_verb_tail.sub("", raw_n)
            if "·" not in raw_n or any(ch in raw_n for ch in "第章节篇卷"):
                continue
            if raw_n.endswith(("号", "星", "区", "市", "界", "报", "集")):
                continue
            parts = [p for p in raw_n.split("·") if p]
            if (
                len(parts) < 2
                or not (1 <= len(parts[0]) <= 4 and 1 <= len(parts[-1]) <= 5)
                or len(raw_n) > 10
            ):
                continue
            # Collapse variant onto an already-known canonical transliterated name when suffix matches cleanly.
            matched_known = next(
                (
                    kn
                    for kn in known_names
                    if "·" in kn and (kn.endswith(raw_n) or raw_n.endswith(kn))
                ),
                None,
            )
            canonical_candidate = matched_known or raw_n
            translit_counts[canonical_candidate] = translit_counts.get(canonical_candidate, 0) + 1

        for cname, cnt in sorted(translit_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if cnt < 2 and src_marker.count(cname.split("·")[-1]) < 3:
                continue
            if cname not in known_names and len(new_entities_out) < 4:
                eid_hex = hashlib.sha256(cname.encode("utf-8")).hexdigest()[:8]
                eid = f"char_{eid_hex}"
                surname = cname.split("·")[-1]
                personas = [
                    {"persona_id": f"{eid}_full", "display_name": cname, "known_by_default": True}
                ]
                if len(surname) >= 2:
                    personas.append(
                        {
                            "persona_id": f"{eid}_short",
                            "display_name": surname,
                            "known_by_default": True,
                        }
                    )
                new_entities_out.append(
                    {
                        "entity_id": eid,
                        "canonical_name": cname,
                        "kind": "character",
                        "personas": personas,
                    }
                )
                known_names.add(cname)
                known_hits.append((max(cnt, src_marker.count(surname)), cname))

        # Fallback: extract recurring sentence-initial Chinese dialog speakers for domestic genres.
        if len(known_hits) < 3 and len(new_entities_out) < 4:
            cn_speaker_counts: dict[str, int] = {}
            _cn_non_names = frozenset(
                {
                    "不知",
                    "如果",
                    "没有",
                    "不要",
                    "可以",
                    "应该",
                    "所以",
                    "但是",
                    "不过",
                    "然而",
                    "虽然",
                    "只是",
                    "还是",
                    "或者",
                    "因为",
                    "于是",
                    "接着",
                    "随后",
                    "然后",
                    "此时",
                    "此刻",
                    "这时",
                    "那时",
                    "这里",
                    "那里",
                    "大家",
                    "众人",
                    "人们",
                    "旁人",
                    "别人",
                    "自己",
                    "彼此",
                    "互相",
                    "他们",
                    "她们",
                    "它们",
                    "我们",
                    "你们",
                    "这个",
                    "那个",
                    "这些",
                    "那些",
                    "这样",
                    "那样",
                    "这么",
                    "那么",
                    "怎么",
                    "什么",
                    "老人",
                    "老者",
                    "老头",
                    "老妇",
                    "青年",
                    "少年",
                    "少女",
                    "女子",
                    "男子",
                    "小孩",
                    "孩子",
                    "姑娘",
                    "小姐",
                    "公子",
                    "少爷",
                    "老爷",
                    "夫人",
                    "太太",
                    "先生",
                    "女士",
                    "皇帝",
                    "陛下",
                    "太后",
                    "皇后",
                    "皇子",
                    "王爷",
                    "世子",
                    "将军",
                    "大人",
                    "太监",
                    "侍卫",
                    "丫鬟",
                    "下人",
                    "伙计",
                    "掌柜",
                    "老板",
                    "医生",
                    "警察",
                    "老师",
                    "教授",
                    "学生",
                    "记者",
                    "律师",
                    "队长",
                    "长官",
                    "士兵",
                    "战士",
                    "声音",
                    "脸上",
                    "心中",
                    "心里",
                    "眼神",
                    "目光",
                    "眉头",
                    "嘴角",
                    "双手",
                    "身体",
                    "回头",
                    "转身",
                    "起身",
                    "站起",
                    "坐下",
                    "抬头",
                    "低头",
                    "微微",
                    "轻轻",
                    "缓缓",
                    "冷冷",
                    "淡淡",
                    "沉默",
                    "半晌",
                    "片刻",
                    "一声",
                    "那人",
                    "这人",
                    "某人",
                    "来人",
                    "行人",
                    "妇人",
                    "老僧",
                    "白衣人",
                    "黑衣人",
                    "青衣人",
                    "中年人",
                    "年轻人",
                    "老年人",
                    "老爷子",
                    "谢谢",
                    "不用",
                    "不错",
                    "没错",
                    "好吧",
                }
            )
            _cn_bad_chars = frozenset(
                "的了是在和与及或都把被让从向对给为叫找说问答笑叹哭喊摇点皱低高冷苦轻重突忽慢快直还也就才已正将曾要能会敢想看听知觉第不没无有头"
            )
            _cn_speaker_re = re.compile(
                r"(?:^|[。！？\n”」])\s*([\u4e00-\u9fff]{2,3})(?:说道|问道|笑道|叹道|答道|沉声道|轻声道|摇摇头|点点头|冷笑道|淡淡道)"
            )
            concept_terms = {str(c.get("term", "")) for c in cands}
            for sm in _cn_speaker_re.finditer(src_marker):
                cand_name = sm.group(1)
                if (
                    cand_name in _cn_non_names
                    or cand_name in concept_terms
                    or cand_name.endswith(("人", "声", "僧", "师兄", "师弟", "师姐", "师妹"))
                    or any(ch in _cn_bad_chars for ch in cand_name)
                ):
                    continue
                cn_speaker_counts[cand_name] = cn_speaker_counts.get(cand_name, 0) + 1
            for cname, cnt in sorted(cn_speaker_counts.items(), key=lambda kv: (-kv[1], kv[0])):
                if cnt < 2 and src_marker.count(cname) < 2:
                    continue
                if cname not in known_names and len(new_entities_out) < 4:
                    eid_hex = hashlib.sha256(cname.encode("utf-8")).hexdigest()[:8]
                    eid = f"char_{eid_hex}"
                    new_entities_out.append(
                        {
                            "entity_id": eid,
                            "canonical_name": cname,
                            "kind": "character",
                            "personas": [
                                {
                                    "persona_id": f"{eid}_full",
                                    "display_name": cname,
                                    "known_by_default": True,
                                }
                            ],
                        }
                    )
                    known_names.add(cname)
                    known_hits.append((max(cnt, src_marker.count(cname)), cname))

        known_hits.sort(key=lambda it: (-it[0], it[1]))
        ordered_actors = [nm for _c, nm in dict.fromkeys((cnt, nm) for cnt, nm in known_hits) if nm]
        # Deduplicate while preserving frequency order
        actor_list: list[str] = []
        for nm in ordered_actors:
            if nm not in actor_list:
                actor_list.append(nm)
        pov_actor = actor_list[0] if actor_list else "protagonist"
        present_entities = actor_list[:6] if actor_list else ["protagonist"]

        geo_terms = [
            c["term"]
            for c in cands
            if c.get("category") == "geography" and len(c.get("term", "")) <= 12
        ]
        active_zones = list(dict.fromkeys(geo_terms[:4])) or ["zone_main"]

        payload = {
            "chapter_goal": f"推进{ch_title[:30]}核心行动",
            "core_conflict": "线索调查与未知阻力交锋",
            "turning_point": f"第{ch_num}章获得关键线索({digest})",
            "chapter_hook": "幕后因果仍未彻底揭晓",
            "plot_summary": f"本节聚焦{ch_title[:24]}：{first_sentence[:60]}",
            "pov_actor": pov_actor,
            "active_zones": active_zones,
            "present_entities": present_entities,
            "key_events": [
                {
                    "event_id": f"ev_{ch_num}_1",
                    "location_zone": active_zones[0],
                    "participants": present_entities[:4],
                    "summary": f"{first_sentence[:60]}",
                }
            ],
            "state_deltas": [],
            "character_developments": [],
            "foreshadow_ops": [],
            "concept_updates": [
                {
                    "canonical_term": c["term"],
                    "category": c["category"],
                    "update_type": "seed",
                    "fact": f"Ch.{ch_num}提及{c['surface_form']}",
                }
                for c in cands[:8]
            ],
            "factual_anchors": [
                {"term": c["term"], "value_or_note": f"Ch.{ch_num}出现"} for c in cands[:6]
            ],
            "new_entities": new_entities_out,
        }
        return json.dumps(payload, ensure_ascii=False)
