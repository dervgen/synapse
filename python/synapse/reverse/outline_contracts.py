"""RFC 0104 structural contracts, concept glossary extraction, and bidirectional WorldPackage bridge."""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ._schema_validation import load_schema_validator
from .genre_profiles import (
    GENRE_PROFILE_IDS,
    canonical_group_for_concept,
    classify_book_title_subkind,
    detect_genre_profiles,
    enrich_concept_entry,
    infer_sub_kind,
    is_clean_profile_candidate,
    profile_scoped_concept_rules,
)
from .ingest_corpus import make_evidence_quote, validate_evidence_record
from .merge_world import merge_world_package, validate_world_package

BOOK_STRUCTURE_VERSION = "1.0.0"
CHAPTER_OUTLINE_VERSION = "1.0.0"
MAX_OUTLINE_COMPRESSION_RATIO = 0.35

_STOP_PREFIXES = (
    "这",
    "那",
    "某",
    "每",
    "各",
    "本",
    "其",
    "该",
    "谁",
    "什",
    "怎",
    "很",
    "可",
    "能",
    "想",
    "看",
    "说",
    "是",
    "有",
    "无",
    "在",
    "到",
    "为",
    "被",
    "让",
    "和",
    "与",
    "从",
    "向",
    "对",
    "把",
    "个",
    "位",
    "名",
    "只",
    "他",
    "她",
    "它",
    "我",
    "你",
    "您",
    "们",
    "求",
    "寻",
    "觅",
    "买",
    "学",
    "修",
    "当",
    "做",
    "成",
    "以",
    "仅",
    "半",
    "照",
    "入",
    "样",
    "表",
    "条",
    "靠",
    "用",
    "替",
    "帮",
    "怕",
    "像",
    "较",
    "并",
    "却",
    "虽",
    "连",
    "才",
    "刚",
    "还",
    "更",
    "最",
    "接",
    "然",
    "方",
    "己",
    "低",
    "任何",
    "根据",
    "关于",
    "由于",
    "按照",
    "结合",
    "胸口",
    "手里",
    "心中",
    "眼前",
    "身边",
    "已经",
    "正在",
    "即将",
    "居然",
    "竟然",
    "原来",
    "因此",
    "所以",
    "既然",
    "即使",
    "哪怕",
    "无论",
    "不管",
    "只要",
    "除非",
    "或许",
    "也许",
    "大概",
    "可能",
    "肯定",
    "必须",
    "务必",
    "直接",
    "立刻",
    "马上",
    "继续",
    "开始",
    "准备",
    "尝试",
    "决定",
    "想要",
    "希望",
    "打算",
    "建议",
    "要求",
    "命令",
    "请示",
    "知道",
    "觉得",
    "以为",
    "代表",
    "象征",
    "举行",
    "进行",
    "直至",
    "直到",
    "降低",
    "提升",
    "自己",
    "大家",
    "别人",
    "某些",
    "其它",
    "其他",
    "整个",
    "所有",
    "各种",
    "原本",
    "当初",
    "目前",
    "如今",
)

_NUMERAL_CLASSIFIER_RE = re.compile(
    r"^(?:[一二三四五六七八九十百千两\d]+|几|诸|多|数)(?:位|名|个|尊|座|条|件|页|张|份|本)"
)
_STOP_CONNECTOR_CHARS = frozenset("的是了在和与及或而也就都把被让从向对给于等之著着")
_CLAUSE_PREFIX_PEEL_RE = re.compile(
    r"^(?:们?[去来到入回]|[过得者间话且乃]|"
    r"\w?[对着将把给从向]|因此|所以|由于|于是|而且|并且|"
    r"根据|关于|任何以?|比如|例如|如果|没有|毕竟|通过|经过|借助|来自|出自|得知|过来|"
    r"原本|当初|如今|目前|第一次|身穿|穿着|逃出|回到|带来|招入|交给|破坏|举行|进行|准备|感受|"
    r"怀疑|讨厌|厌恶|攻击|监视|危害|汇报|支援|开办|请示|代表|梦见|直至|直到|降低|提升|"
    r"(?:支持|或者|推销|维护|维持|佩戴|皈依|号称|主持|"
    r"参拜|祭拜|跪拜|叩拜|拜|见过|参见|斩出|现出|化出|凝出|真正|假冒|伪造|飞升|涉足|打破|突破|"
    r"踏入|晋升|跻身|自身|背后|体内|面前|余子童则|人家斗?|使有阵|觊觎自身|颇受|若大|天下|"
    r"十大|一些|部分|中等|若干|"
    r"(?:[一二三四五六七八九十百千万两\d]+|几|诸|多|数)(?:位|名|个|座|条|场|份|大)))"
)
_BOUNDARY_PREFIX_WORDS: tuple[str, ...] = (
    "管理员",
    "管理者",
    "统治者",
    "领导者",
    "创立者",
    "背叛者",
    "者",
    "们",
    "支持",
    "或者",
    "推销",
    "来自",
    "出自",
    "通过",
    "经过",
    "而且",
    "对话",
    "时间",
    "夜间",
    "期间",
    "就得",
    "他们",
    "你们",
    "我们",
    "她们",
    "它们",
    "自己",
    "关于",
    "因此",
    "不仅",
    "只是",
    "甚至",
    "获得",
    "得到",
    "借助",
    "维持",
    "维护",
    "佩戴",
    "皈依",
    "号称",
    "主持",
    "应该",
    "认为",
    "依靠",
    "依托",
    "抵御",
    "无法",
    "建立",
)
_GENERIC_PHRASE_EXACT = frozenset(
    {
        "主持仪式",
        "借助仪式",
        "完成仪式",
        "祈祷仪式",
        "篝火仪式",
        "黑暗仪式",
        "探索途径",
        "对话途径",
        "认知途径",
        "隐秘途径",
        "某种途径",
        "一条途径",
        "单一途径",
        "维持军团",
        "维持前线军团",
        "维护教会",
        "地区教会",
        "上一级教会",
        "新教会",
        "旧教会",
        "核心教派",
        "为黑夜教会",
        "大宗门",
        "十大宗门",
        "一些宗门",
        "部分宗门",
        "中等宗门",
        "若干宗门",
        "几个宗门",
        "踏入宗师",
        "晋升宗师",
        "见过天尊",
        "掌教天尊",
        "养邪神",
        "邪魔邪神",
        "客卿长老",
        "结丹期长老",
        "金丹期长老",
        "元婴期长老",
        "筑基期长老",
        "炼气期长老",
        "人家斗法相",
        "使有阵法相",
        "人家一个教派",
        "自身法相",
        "背后法相",
        "功法相",
        "身法相",
        "效法相",
        "出苏孟天尊",
        "正元始天尊",
    }
)
_KNOWN_CANONICAL_SUFFIXES = (
    "教会",
    "教廷",
    "学派",
    "教派",
    "兄弟会",
    "隐修会",
    "联合会",
    "共助会",
    "协会",
    "骑士团",
    "海盗团",
    "军团",
    "宗门",
    "仙宗",
    "剑宗",
    "魔宗",
    "神宗",
    "剑派",
    "道门",
    "魔门",
    "仙门",
    "神宫",
    "魔宫",
    "宝殿",
    "圣地",
    "古族",
    "世家",
    "学院",
    "议会",
    "商会",
    "大帝",
    "亲王",
    "教皇",
    "枢机",
    "真君",
    "法相",
    "宗师",
    "天尊",
    "仙域",
    "仙界",
    "灵界",
    "秘境",
    "洞天",
    "途径",
    "魔药",
    "仪式",
    "星系",
    "星域",
    "大区",
    "委员会",
    "科学院",
)

_CONCEPT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = profile_scoped_concept_rules(
    GENRE_PROFILE_IDS
)

_VERBOSE_VERB_SUBSTRINGS = (
    "追查",
    "调查",
    "发现",
    "看到",
    "看见",
    "听到",
    "听见",
    "遇到",
    "谈论",
    "打听",
    "寻找",
    "找到",
    "成为",
    "变成",
    "担任",
    "杀死",
    "离开",
    "前往",
    "返回",
    "至于",
    "次于",
    "考虑",
    "怀疑",
    "公开",
    "擅长",
    "这份",
    "那种",
    "哪个",
    "这个",
    "这种",
    "什么",
    "其他",
    "其它",
    "整个",
    "所有",
    "地址",
    "感受",
    "服用",
    "服食",
    "配制",
    "消化",
    "购买",
    "如果",
    "没有",
    "毕竟",
    "加上",
    "尽管",
    "遭到",
    "因为",
    "难道",
    "面对",
    "作为",
    "如今",
    "驱逐",
    "不过",
    "关于",
    "根据",
    "任何",
    "清剿",
    "加入",
    "卖给",
    "除了",
    "反对",
    "军转化",
    "讨厌",
    "厌恶",
    "攻击",
    "监视",
    "危害",
    "汇报",
    "支援",
    "开办",
    "请示",
    "知道",
    "代表",
    "举行",
    "进行",
    "准备",
    "破坏",
    "出卖",
    "愿意",
    "引起",
    "造成",
    "梦见",
    "体内",
    "胸口",
    "高序列",
    "邪教",
    "前些年",
    "第一次",
    "曾经",
    "需要",
    "躲避",
    "阻碍",
    "掌握",
    "调制",
    "露出",
    "领取",
    "尾随",
    "见到",
    "介绍",
    "自称",
    "读过",
    "捐赠",
    "打起来",
    "一间",
    "何一",
    "单靠",
    "只有",
    "已经有",
    "狗腿子",
    "暗中",
    "留意",
    "留心",
    "注意",
    "提防",
    "防备",
    "忌惮",
    "追杀",
    "按照",
    "去找",
    "欣赏",
    "特定",
    "不少",
    "布置",
    "某种",
    "单一",
    "一场",
    "两份",
    "一条",
)

_ASCII_CONCEPT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:Sequence\s+\d+|[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})(?![A-Za-z0-9_])"
)
_ASCII_PROFANITY_TOKENS = frozenset(
    {"fuck", "fucking", "shit", "damn", "bitch", "asshole", "bastard", "crap", "hell"}
)
_ASCII_CASUAL_WORDS = frozenset(
    {
        "oh",
        "ah",
        "uh",
        "um",
        "hey",
        "hi",
        "hello",
        "yes",
        "no",
        "ok",
        "okay",
        "please",
        "thank",
        "thanks",
        "sorry",
        "excuse",
        "feel",
        "felt",
        "it",
        "you",
        "your",
        "me",
        "my",
        "we",
        "our",
        "they",
        "what",
        "why",
        "how",
        "who",
        "when",
        "where",
        "do",
        "does",
        "did",
        "can",
        "will",
        "would",
        "could",
        "should",
        "have",
        "has",
        "had",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "get",
        "got",
        "go",
        "going",
        "come",
        "came",
        "make",
        "made",
        "want",
        "wanted",
        "need",
        "know",
        "think",
        "look",
        "see",
        "love",
        "hate",
        "good",
        "bad",
        "very",
        "so",
        "too",
        "most",
        "much",
        "more",
        "just",
        "now",
        "here",
        "there",
        "this",
        "that",
    }
)


def _is_clean_ascii_concept(surface: str) -> bool:
    words = [w.lower() for w in surface.split() if w]
    if not words:
        return False
    if any(w in _ASCII_PROFANITY_TOKENS for w in words):
        return False
    if words[0] == "sequence":
        return True
    return not (len(words) <= 3 and all(w in _ASCII_CASUAL_WORDS for w in words))


def _trunc(text: str, max_len: int) -> str:
    clean = " ".join(str(text or "").split()).strip()
    if len(clean) <= max_len:
        return clean
    if max_len <= 1:
        return clean[:max_len]
    return clean[: max_len - 1] + "…"


def _slug(value: str, fallback: str = "item") -> str:
    ascii_part = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    if ascii_part:
        return ascii_part[:40]
    hex_hash = "".join(f"{ord(ch):04x}" for ch in value[:6])
    return f"{fallback}_{hex_hash or '0'}"


_GENERIC_BARE_TAILS = frozenset(
    {
        "序列",
        "教会",
        "教廷",
        "商会",
        "骑士团",
        "海盗团",
        "军团",
        "学院",
        "协会",
        "宗门",
        "议会",
        "教派",
        "兄弟会",
        "隐修会",
        "将军",
        "王者",
        "大帝",
        "教皇",
        "枢机",
        "执事",
        "宗师",
        "长老",
        "真君",
        "天尊",
        "法相",
        "道门",
        "世家",
        "正神",
        "邪神",
        "学派",
        "魔药",
        "途径",
        "仪式",
    }
)
_RITUAL_PUNCT_RE = re.compile(r"[，,。！？!?：:；;]")
_RITUAL_CLAUSE_PREFIXES = (
    "这是",
    "那",
    "一个",
    "两个",
    "为何",
    "为什么",
    "如何",
    "怎么",
    "当",
    "若",
    "关于",
    "其实",
)


def _clean_candidate_term(surface: str, category: str) -> str:
    term = surface.strip()
    if category == "title_rank":
        # Strip classifier constructions like "七位海盗将军" -> "海盗将军",
        # while keeping compound proper titles like "七海盗将军" / "四海盗王者" intact.
        term = _NUMERAL_CLASSIFIER_RE.sub("", term).strip()
    if category in ("organization", "title_rank", "power_system", "geography"):
        for _ in range(3):
            peeled = _CLAUSE_PREFIX_PEEL_RE.sub("", term).strip()
            if (
                peeled == term
                and term.startswith("自")
                and not term.startswith(("自然", "自由", "自主", "自发", "自我"))
            ):
                peeled = term[1:].strip()
            if not peeled or peeled == term:
                break
            # Only peel when the remainder still has an intact stem/known compound.
            if any(
                peeled.endswith(sfx) and len(peeled) >= len(sfx)
                for sfx in _KNOWN_CANONICAL_SUFFIXES
            ):
                term = peeled
            else:
                break
    return term


def _is_valid_candidate(term: str, category: str) -> bool:
    if len(term) < 2 or len(term) > 64:
        return False
    if term in _GENERIC_BARE_TAILS or term in _GENERIC_PHRASE_EXACT:
        return False
    if category == "ritual_myth" and term.startswith("《") and term.endswith("》"):
        inner = term[1:-1].strip()
        if len(inner) < 2 or len(inner) > 14:
            return False
        if _RITUAL_PUNCT_RE.search(inner) or inner.startswith(_RITUAL_CLAUSE_PREFIXES):
            return False
        return not any(m in inner for m in ("被", "因", "引咎", "带你", "这是", "什么"))
    if any(ch in _STOP_CONNECTOR_CHARS for ch in term[:1]):
        return False
    if term.startswith(_STOP_PREFIXES):
        return False
    if (
        any(v in term for v in _VERBOSE_VERB_SUBSTRINGS)
        or "无法相" in term
        or "效法相" in term
        or term.startswith(("维持", "维护", "佩戴", "皈依", "号称", "主持", "借助"))
    ):
        return False
    if term.startswith(
        (
            "太大",
            "太小",
            "太多",
            "太少",
            "太强",
            "太弱",
            "太高",
            "太低",
            "太远",
            "太近",
            "太好",
            "太坏",
            "太难",
            "太易",
            "真正",
            "真假",
            "真好",
            "真坏",
            "真大",
            "真小",
            "真是",
            "所谓",
            "期待",
            "打破",
            "突破",
            "直指",
            "涉足",
            "害怕",
        )
    ):
        return False
    if category in ("organization", "title_rank", "geography") and term.startswith(
        (
            "几位",
            "几个",
            "一些",
            "部分",
            "中等",
            "若干",
            "踏入",
            "晋升",
            "见过",
            "掌教",
            "自身",
            "背后",
            "体内",
            "面前",
            "天下",
        )
    ):
        return False
    # Reject trailing punctuation or generic pronouns/prepositions/verb clauses inside non-book-title concepts.
    if not (term.startswith("《") and term.endswith("》")):
        if any(
            p in term
            for p in "的了是在和与及或把被让从向对给于比着这那哪每各您你我他她它己“”‘’「」『』《》、（）()【】"
        ):
            return False
        if "都" in term and not re.search(r"(?:[首京帝神王陪天]都|都城)", term):
            return False
        if (
            len(term) <= 4
            and term.endswith(("教会", "教皇", "魔药", "仪式"))
            and term[0] in "抗备应"
        ):
            return False
        if "同样将" in term or "一位" in term or "一间" in term or "大帝对" in term:
            return False
    return not (
        category == "power_system"
        and term.endswith(("魔药", "途径", "仪式"))
        and any(c in term[:-2] for c in "将用喝拿到吃行备应")
    )


def extract_concept_candidates(
    text: str,
    existing_terms: Iterable[str] = (),
    *,
    genre_profiles: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically detect early proper-noun lore/title/organization concepts scoped by genre profiles."""
    if not text:
        return []

    explicit_list = [str(p) for p in genre_profiles] if genre_profiles is not None else None
    active_profiles = detect_genre_profiles(text, explicit_profiles=explicit_list)
    scoped_rules = profile_scoped_concept_rules(active_profiles)

    hits: list[tuple[int, dict[str, Any]]] = []
    seen_terms: set[str] = set()

    # 1. Exact/substring match for already accumulated glossary canonical terms & aliases.
    sorted_existing = sorted(
        {str(t).strip() for t in existing_terms if str(t).strip()}, key=len, reverse=True
    )
    for term in sorted_existing:
        pos = text.find(term)
        if pos >= 0 and term not in seen_terms:
            seen_terms.add(term)
            sk = infer_sub_kind("concept", term, active_profiles)
            cg = canonical_group_for_concept("concept", term, sk)
            hits.append(
                (
                    pos,
                    {
                        "term": term,
                        "category": "concept",
                        "surface_form": term,
                        "canonical_group": cg,
                        "sub_kind": sk,
                    },
                )
            )

    # 2. Genre-scoped pattern matching (skipping strict sub-spans of longer exact matches).
    occupied_spans: list[tuple[int, int]] = []
    for category, pattern in scoped_rules:
        for match in pattern.finditer(text):
            m_start, m_end = match.start(), match.end()
            if any(s_pos <= m_start and m_end <= e_pos for s_pos, e_pos in occupied_spans):
                continue
            if category in ("organization", "title_rank", "power_system", "geography"):
                for _ in range(2):
                    changed = False
                    for bw in _BOUNDARY_PREFIX_WORDS:
                        blen = len(bw)
                        win_lo = max(0, m_start - blen + 1)
                        for pos in range(win_lo, m_start + 1):
                            bw_end = pos + blen
                            if m_start < bw_end < m_end and text[pos:bw_end] == bw:
                                rem = text[bw_end:m_end].strip()
                                if any(
                                    rem.endswith(sfx) and len(rem) > len(sfx)
                                    for sfx in _KNOWN_CANONICAL_SUFFIXES
                                ):
                                    m_start = bw_end
                                    changed = True
                                    break
                        if changed:
                            break
                    if not changed:
                        break
            surface = text[m_start:m_end].strip()
            canonical = _clean_candidate_term(surface, category)
            if not _is_valid_candidate(canonical, category):
                continue
            if not is_clean_profile_candidate(canonical, category, active_profiles):
                continue

            resolved_cat = category
            if canonical.startswith("《") and canonical.endswith("》"):
                sub_kind = classify_book_title_subkind(canonical, active_profiles)
                if sub_kind is None or sub_kind == "meta_fiction":
                    continue
                if sub_kind in ("tech_blueprint", "cultivation_manual"):
                    resolved_cat = "item_class"
            else:
                sub_kind = infer_sub_kind(resolved_cat, canonical, active_profiles)

            canonical_group = canonical_group_for_concept(resolved_cat, canonical, sub_kind)
            occupied_spans.append((m_start, m_end))
            if canonical not in seen_terms:
                seen_terms.add(canonical)
                hits.append(
                    (
                        m_start,
                        {
                            "term": canonical,
                            "category": resolved_cat,
                            "surface_form": surface,
                            "canonical_group": canonical_group,
                            "sub_kind": sub_kind,
                        },
                    )
                )

    for match in _ASCII_CONCEPT_RE.finditer(text):
        surface = match.group(0).strip()
        if not _is_clean_ascii_concept(surface):
            continue
        if surface not in seen_terms and 3 <= len(surface) <= 64:
            seen_terms.add(surface)
            sk = infer_sub_kind("concept", surface, active_profiles)
            hits.append(
                (
                    match.start(),
                    {
                        "term": surface,
                        "category": "concept",
                        "surface_form": surface,
                        "canonical_group": canonical_group_for_concept("concept", surface, sk),
                        "sub_kind": sk,
                    },
                )
            )

    hits.sort(key=lambda item: (item[0], -len(item[1]["term"]), item[1]["term"]))
    return [entry for _pos, entry in hits]


def compute_outline_char_count(chapter_outline: dict[str, Any]) -> int:
    """Count visible outline prose chars (excluding JSON punctuation/metadata keys)."""
    total = 0
    for key in ("chapter_goal", "core_conflict", "turning_point", "chapter_hook", "plot_summary"):
        val = chapter_outline.get(key)
        if isinstance(val, str):
            total += len("".join(val.split()))

    for ev in chapter_outline.get("key_events") or []:
        if not isinstance(ev, dict):
            continue
        for field in ("causal_trigger", "summary", "outcome"):
            val = ev.get(field)
            if isinstance(val, str):
                total += len("".join(val.split()))
        for line in ev.get("dialogue_key_points") or []:
            if isinstance(line, str):
                total += len("".join(line.split()))
        for cue in ev.get("sensory_cues") or []:
            if isinstance(cue, str):
                total += len("".join(cue.split()))

    for dev in chapter_outline.get("character_developments") or []:
        if not isinstance(dev, dict):
            continue
        for field in (
            "state_change",
            "psychological_shift",
            "relationship_delta",
            "epistemic_gain",
        ):
            val = dev.get(field)
            if isinstance(val, str):
                total += len("".join(val.split()))

    for touch in chapter_outline.get("concepts_touched") or []:
        if not isinstance(touch, dict):
            continue
        for field in ("canonical_term", "note"):
            val = touch.get(field)
            if isinstance(val, str):
                total += len("".join(val.split()))

    for anchor in chapter_outline.get("factual_anchors") or []:
        if not isinstance(anchor, dict):
            continue
        for field in ("term", "value_or_note"):
            val = anchor.get(field)
            if isinstance(val, str):
                total += len("".join(val.split()))

    return max(1, total)


def validate_book_structure(
    structure: dict[str, Any],
    schema_dir: Path | None = None,
) -> None:
    """Validate BookStructure against Draft-07 schema and semantic invariants."""
    validator = load_schema_validator("wgp_book_structure.schema.json", schema_dir)
    validator.validate(structure)

    volume_indices: list[int] = []
    arc_refs_in_volumes: set[str] = set()
    for vol in structure["volumes"]:
        v_idx = int(vol["volume_index"])
        if v_idx in volume_indices:
            raise ValueError(f"Duplicate volume_index: {v_idx}")
        if volume_indices and v_idx <= volume_indices[-1]:
            raise ValueError(f"volume_index must be strictly increasing, got {v_idx}")
        volume_indices.append(v_idx)
        c_start, c_end = vol["chapter_range"]
        if c_start > c_end:
            raise ValueError(f"Volume {v_idx} chapter_range invalid: {c_start} > {c_end}")
        arc_refs_in_volumes.update(str(a) for a in vol.get("arc_ids", []))

    arc_ids: set[str] = set()
    volume_set = set(volume_indices)
    for arc in structure.get("story_arcs") or []:
        aid = str(arc["arc_id"])
        if aid in arc_ids:
            raise ValueError(f"Duplicate story arc_id: {aid}")
        arc_ids.add(aid)
        if int(arc["volume_index"]) not in volume_set:
            raise ValueError(
                f"StoryArc {aid} references unknown volume_index={arc['volume_index']}"
            )
        a_start, a_end = arc["chapter_range"]
        if a_start > a_end:
            raise ValueError(f"StoryArc {aid} chapter_range invalid: {a_start} > {a_end}")

    missing_arcs = arc_refs_in_volumes - arc_ids
    if missing_arcs:
        raise ValueError(f"Volumes reference missing arc_ids: {sorted(missing_arcs)}")

    seen_concepts: set[str] = set()
    for concept in structure.get("concept_glossary") or []:
        cid = str(concept["concept_id"])
        if cid in seen_concepts:
            raise ValueError(f"Duplicate concept_id: {cid}")
        seen_concepts.add(cid)
        first_seen = int(concept["first_seen_chapter"])
        prev_ch = 0
        for pf in concept.get("progressive_facts") or []:
            ch_num = int(pf["chapter"])
            if ch_num < first_seen:
                raise ValueError(
                    f"Concept {cid} has progressive_fact chapter={ch_num} < first_seen_chapter={first_seen}"
                )
            if ch_num < prev_ch:
                raise ValueError(
                    f"Concept {cid} progressive_facts chapters not monotonic: {prev_ch} -> {ch_num}"
                )
            prev_ch = ch_num
        if (
            concept["maturity_stage"] == "promoted_to_entity_or_rule"
            and not str(concept.get("promoted_to_ref") or "").strip()
        ):
            raise ValueError(
                f"Concept {cid} marked promoted_to_entity_or_rule without promoted_to_ref"
            )

    seen_threads: set[str] = set()
    for thread in structure.get("foreshadow_threads") or []:
        tid = str(thread["thread_id"])
        if tid in seen_threads:
            raise ValueError(f"Duplicate thread_id: {tid}")
        seen_threads.add(tid)
        payoff = thread.get("payoff_chapter")
        if payoff is not None and int(payoff) < int(thread["plant_chapter"]):
            raise ValueError(
                f"ForeshadowThread {tid} payoff_chapter {payoff} < plant_chapter {thread['plant_chapter']}"
            )

    for ev in structure.get("evidence") or []:
        validate_evidence_record(ev)


def validate_chapter_outline_book(
    outline_book: dict[str, Any],
    *,
    book_structure: dict[str, Any] | None = None,
    schema_dir: Path | None = None,
    max_compression_ratio: float = MAX_OUTLINE_COMPRESSION_RATIO,
) -> None:
    """Validate ChapterOutlineBook against Draft-07 schema, anti-bloat ratio, and optional BookStructure."""
    validator = load_schema_validator("wgp_chapter_outline.schema.json", schema_dir)
    validator.validate(outline_book)

    total_chapters = int(outline_book["total_chapters"])
    seen_chapters: set[int] = set()
    prev_discourse = -1

    valid_concept_ids: set[str] | None = None
    valid_volumes: set[int] | None = None
    if book_structure is not None:
        valid_concept_ids = {
            str(c["concept_id"]) for c in (book_structure.get("concept_glossary") or [])
        }
        valid_volumes = {int(v["volume_index"]) for v in (book_structure.get("volumes") or [])}

    for ch in outline_book.get("chapters") or []:
        c_idx = int(ch["chapter_index"])
        d_idx = int(ch["discourse_index"])
        if c_idx > total_chapters:
            raise ValueError(
                f"ChapterOutline chapter_index={c_idx} exceeds total_chapters={total_chapters}"
            )
        if c_idx in seen_chapters:
            raise ValueError(f"Duplicate chapter_index in outline book: {c_idx}")
        seen_chapters.add(c_idx)
        if d_idx <= prev_discourse:
            raise ValueError(
                f"discourse_index must strictly increase, got {d_idx} after {prev_discourse}"
            )
        prev_discourse = d_idx

        src_chars = int(ch["source_char_count"])
        measured_chars = compute_outline_char_count(ch)
        measured_ratio = measured_chars / max(1, src_chars)
        declared_ratio = float(ch.get("compression_ratio", measured_ratio))
        if declared_ratio > max_compression_ratio + 1e-6:
            raise ValueError(
                f"Chapter {c_idx} declared compression_ratio={declared_ratio:.4f} > {max_compression_ratio}"
            )
        if measured_ratio > max_compression_ratio + 1e-6:
            raise ValueError(
                f"Chapter {c_idx} prose bloat detected: measured compression_ratio={measured_ratio:.4f} "
                f"({measured_chars}/{src_chars}) > {max_compression_ratio}"
            )

        if valid_volumes is not None and int(ch["volume_index"]) not in valid_volumes:
            raise ValueError(
                f"Chapter {c_idx} references unknown volume_index={ch['volume_index']}"
            )
        if valid_concept_ids is not None:
            for touch in ch.get("concepts_touched") or []:
                cid = str(touch["concept_id"])
                if cid not in valid_concept_ids:
                    raise ValueError(f"Chapter {c_idx} touches unknown concept_id={cid}")

        for ev in ch.get("evidence_refs") or []:
            validate_evidence_record(ev)


def _compact_chapter_outline_for_budget(
    ch: dict[str, Any], max_ratio: float = 0.34
) -> dict[str, Any]:
    """Ensure a synthesized ChapterOutline fits cleanly within source_char_count * max_ratio."""
    out = copy.deepcopy(ch)
    src_chars = max(1, int(out["source_char_count"]))
    budget = max(4, math.floor(src_chars * max_ratio))
    if compute_outline_char_count(out) <= budget:
        chars = compute_outline_char_count(out)
        out["outline_char_count"] = chars
        out["compression_ratio"] = round(chars / src_chars, 4)
        return out

    # Stepwise shrink auxiliary metadata first without deleting narrative spine or multi-event coverage.
    for ev in out.get("key_events") or []:
        ev.pop("dialogue_key_points", None)
        ev.pop("sensory_cues", None)
    if compute_outline_char_count(out) > budget:
        for touch in out.get("concepts_touched") or []:
            touch.pop("note", None)
        for dev in out.get("character_developments") or []:
            dev.pop("psychological_shift", None)
            dev.pop("relationship_delta", None)
            dev.pop("epistemic_gain", None)
    if compute_outline_char_count(out) > budget:
        out["chapter_goal"] = _trunc(out["chapter_goal"], max(16, budget // 8))
        out["core_conflict"] = _trunc(out["core_conflict"], max(16, budget // 8))
        if out.get("turning_point"):
            out["turning_point"] = _trunc(out["turning_point"], max(16, budget // 10))
        if out.get("chapter_hook"):
            out["chapter_hook"] = _trunc(out["chapter_hook"], max(16, budget // 10))
        for dev in out.get("character_developments") or []:
            dev["state_change"] = _trunc(dev["state_change"], max(16, budget // 12))
    if compute_outline_char_count(out) > budget:
        out["plot_summary"] = _trunc(out["plot_summary"], max(32, int(budget * 0.36)))
        if len(out["key_events"]) > 2:
            out["key_events"] = out["key_events"][:2]
    if compute_outline_char_count(out) > budget:
        out["character_developments"] = []
        for ev in out.get("key_events") or []:
            ev["summary"] = _trunc(
                ev["summary"], max(24, budget // (3 * max(1, len(out["key_events"]))))
            )
            ev.pop("causal_trigger", None)
            ev.pop("outcome", None)
    if compute_outline_char_count(out) > budget and len(out.get("factual_anchors") or []) > 3:
        out["factual_anchors"] = out["factual_anchors"][:3]
    if compute_outline_char_count(out) > budget:
        for anchor in out.get("factual_anchors") or []:
            anchor["value_or_note"] = _trunc(anchor["value_or_note"], max(16, budget // 12))
            anchor["term"] = _trunc(anchor["term"], 24)
    if compute_outline_char_count(out) > budget:
        out["plot_summary"] = _trunc(out["plot_summary"], max(24, budget // 3))
        if len(out["key_events"]) > 1:
            out["key_events"] = [out["key_events"][0]]
        if out["key_events"]:
            out["key_events"][0]["summary"] = _trunc(
                out["key_events"][0]["summary"], max(24, budget // 4)
            )

    chars = compute_outline_char_count(out)
    # Only if an ultra-tiny test fixture had < 80 budget floor would measured > source * 0.35; clamp final string widths.
    hard_cap = max(1, math.floor(int(out["source_char_count"]) * max_ratio))
    if chars > hard_cap:
        out["concepts_touched"] = []
        out["character_developments"] = []
        out["turning_point"] = ""
        out["chapter_hook"] = ""
        out["chapter_goal"] = _trunc(out["chapter_goal"], 12)
        out["core_conflict"] = _trunc(out["core_conflict"], 12)
        out["plot_summary"] = _trunc(out["plot_summary"], max(4, hard_cap // 3))
        if out["key_events"]:
            out["key_events"] = [out["key_events"][0]]
            out["key_events"][0]["summary"] = _trunc(
                out["key_events"][0]["summary"], max(4, hard_cap // 3)
            )
        for anchor in out.get("factual_anchors") or []:
            anchor["value_or_note"] = _trunc(anchor["value_or_note"], 8)
            anchor["term"] = _trunc(anchor["term"], 8)
        chars = compute_outline_char_count(out)
        if chars > hard_cap:
            out["factual_anchors"] = []
            out["chapter_goal"] = ""
            out["core_conflict"] = ""
            half = max(1, (hard_cap - 1) // 2)
            out["plot_summary"] = _trunc(out["plot_summary"], half)
            if out["key_events"]:
                out["key_events"][0]["summary"] = _trunc(out["key_events"][0]["summary"], half)
            chars = compute_outline_char_count(out)

    out["outline_char_count"] = max(1, chars)
    out["compression_ratio"] = round(out["outline_char_count"] / src_chars, 4)
    return out


def compile_world_package_to_structure_and_outlines(
    world_package: dict[str, Any],
    corpus_result: dict[str, Any] | None = None,
    *,
    book_title: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert an RFC 0095 WorldPackage into validated (BookStructure, ChapterOutlineBook)."""
    validate_world_package(world_package)

    work_id = str(world_package["work_id"])
    world_obj = world_package.get("world") or {}
    resolved_title = str(book_title or world_obj.get("world_name") or work_id)
    l1 = world_package["layer_1_substrate"]
    l2 = world_package.get("layer_2_entities") or []
    l3_scenes = sorted(
        list((world_package.get("layer_3_ledger") or {}).get("scenes") or []),
        key=lambda s: (int(s.get("discourse_index", 0)), int(s.get("chronological_index", 0))),
    )
    src_stats = copy.deepcopy(world_package["source_stats"])
    epochs = copy.deepcopy(l1.get("epochs") or [])
    rules = copy.deepcopy(l1.get("versioned_rules") or [])
    corpus_by_chapter: dict[int, dict[str, Any]] = {
        int(ch.get("chapter", 1)): ch for ch in ((corpus_result or {}).get("chapters") or [])
    }

    scenes_by_ch: dict[int, list[dict[str, Any]]] = {}
    for sc in l3_scenes:
        cref = sc.get("chapter_ref") or {}
        c_num = max(1, int(cref.get("chapter", 1)))
        scenes_by_ch.setdefault(c_num, []).append(sc)

    all_chapter_nums = sorted(set(scenes_by_ch.keys()) | set(corpus_by_chapter.keys()) | {1})
    total_chapters = max(
        int(src_stats.get("total_chapters", len(all_chapter_nums))), max(all_chapter_nums)
    )
    avg_src_chars = max(
        120, int(src_stats.get("total_chars", 1200)) // max(1, len(all_chapter_nums))
    )

    # Accumulate zones, foreshadow threads, and concept glossary from rules/tracks/scenes/corpus.
    seen_zones: dict[str, dict[str, Any]] = {}
    threads_map: dict[str, dict[str, Any]] = {}
    concept_map: dict[str, dict[str, Any]] = {}

    def _add_concept(
        term: str,
        *,
        category: str,
        chapter: int,
        fact: str,
        maturity: str = "seed_mention",
        promoted_ref: str | None = None,
    ) -> str:
        clean_term = _trunc(term, 64)
        cid = f"concept_{_slug(clean_term, 'term')}"
        if cid not in concept_map:
            entry = {
                "concept_id": cid,
                "canonical_term": clean_term,
                "aliases": [],
                "category": category
                if category
                in (
                    "title_rank",
                    "faction",
                    "organization",
                    "power_system",
                    "geography",
                    "historical_era",
                    "ritual_myth",
                    "item_class",
                    "currency_unit",
                    "honorific_name",
                    "concept",
                )
                else "concept",
                "first_seen_chapter": chapter,
                "mention_chapters": [chapter],
                "maturity_stage": maturity,
                "current_definition": _trunc(fact, 240),
                "progressive_facts": [{"chapter": chapter, "fact": _trunc(fact, 160)}],
                "promoted_to_ref": promoted_ref,
                "evidence_ids": [],
            }
            enrich_concept_entry(entry)
            concept_map[cid] = entry
        else:
            entry = concept_map[cid]
            mention_chs = entry["mention_chapters"]
            assert isinstance(mention_chs, list)
            if chapter not in mention_chs:
                mention_chs.append(chapter)
                mention_chs.sort()
            first_seen = entry["first_seen_chapter"]
            assert isinstance(first_seen, int)
            prog_facts = entry["progressive_facts"]
            assert isinstance(prog_facts, list)
            if chapter >= first_seen:
                last_ch = int(prog_facts[-1]["chapter"]) if prog_facts else 0
                if chapter >= last_ch and not any(
                    pf["chapter"] == chapter and pf["fact"] == _trunc(fact, 160)
                    for pf in prog_facts
                ):
                    prog_facts.append({"chapter": chapter, "fact": _trunc(fact, 160)})
            if promoted_ref:
                entry["maturity_stage"] = "promoted_to_entity_or_rule"
                entry["promoted_to_ref"] = promoted_ref
            elif len(mention_chs) >= 2 and entry["maturity_stage"] == "seed_mention":
                entry["maturity_stage"] = "partially_explained"
        return cid

    for rule in rules:
        rid = str(rule["rule_id"])
        span = rule.get("effective_span") or {}
        r_ch = max(1, int(span.get("start_chapter", 1)))
        _add_concept(
            rid,
            category="power_system"
            if rule.get("category") in ("combat", "cultivation", "occult")
            else "concept",
            chapter=r_ch,
            fact=_trunc(str(rule.get("formal_expr", rid)), 150),
            maturity="promoted_to_entity_or_rule",
            promoted_ref=f"versioned_rules:{rid}",
        )

    for ent in l2:
        eid = str(ent["entity_id"])
        for gt in ent.get("growth_tracks") or []:
            tid = str(gt.get("track_id", ""))
            if tid:
                tiers = ", ".join(str(t) for t in (gt.get("tiers") or []))
                _add_concept(
                    tid,
                    category="power_system",
                    chapter=1,
                    fact=_trunc(f"{ent['canonical_name']} track {tid}: {tiers or tid}", 150),
                    maturity="promoted_to_entity_or_rule",
                    promoted_ref=f"entities:{eid}",
                )

    chapters_out: list[dict[str, Any]] = []
    volumes_acc: dict[int, dict[str, Any]] = {}
    ev_counter = 0

    for d_idx, c_num in enumerate(all_chapter_nums):
        ch_scenes = scenes_by_ch.get(c_num, [])
        c_corpus = corpus_by_chapter.get(c_num) or {}
        vol_idx = 1
        if ch_scenes:
            vol_idx = max(1, int((ch_scenes[0].get("chapter_ref") or {}).get("volume", 1)))
        raw_vol_title = str(c_corpus.get("volume") or f"Volume {vol_idx}")
        vol_info = volumes_acc.setdefault(
            vol_idx,
            {
                "volume_index": vol_idx,
                "title": raw_vol_title,
                "chapters": [],
                "zones": [],
                "entities": [],
                "goals": [],
                "conflicts": [],
            },
        )
        vol_info["chapters"].append(c_num)

        src_chars = max(1, int(c_corpus.get("char_count") or avg_src_chars))
        ch_title = str(c_corpus.get("title") or f"Chapter {c_num}")
        present_scenes = [
            sc for sc in ch_scenes if str(sc.get("temporal_mode", "present")) == "present"
        ]
        primary_scene = (
            present_scenes[0] if present_scenes else (ch_scenes[0] if ch_scenes else None)
        )
        temporal_mode = (
            str(primary_scene.get("temporal_mode", "present")) if primary_scene else "present"
        )
        pov_actor = (
            str(primary_scene.get("pov_actor", l2[0]["entity_id"] if l2 else "narrator"))
            if primary_scene
            else (str(l2[0]["entity_id"]) if l2 else "narrator")
        )

        active_zones: list[str] = []
        present_entities: list[str] = []
        key_events: list[dict[str, Any]] = []
        state_deltas: list[dict[str, Any]] = []
        foreshadow_ops: list[dict[str, Any]] = []
        concepts_touched: list[dict[str, Any]] = []
        factual_anchors: list[dict[str, Any]] = []
        touched_ids: set[str] = set()

        chunk_text = "\n".join(
            str(ck.get("text", "")) for ck in (c_corpus.get("raw_scene_chunks") or [])
        )
        for cand in extract_concept_candidates(chunk_text):
            cid = _add_concept(
                cand["term"],
                category=cand["category"],
                chapter=c_num,
                fact=f"Ch.{c_num} mention ({cand['surface_form']})",
            )
            if cid not in touched_ids:
                touched_ids.add(cid)
                concepts_touched.append(
                    {
                        "concept_id": cid,
                        "canonical_term": concept_map[cid]["canonical_term"],
                        "update_type": "seed"
                        if len(concept_map[cid]["mention_chapters"]) == 1
                        else "elaborate",
                    }
                )
            factual_anchors.append(
                {
                    "term": _trunc(cand["term"], 64),
                    "value_or_note": _trunc(f"Ch.{c_num} concept", 160),
                }
            )

        for sc in ch_scenes:
            zid = str(sc.get("zone_id") or "zone_default")
            if zid not in seen_zones:
                seen_zones[zid] = {"zone_id": zid, "label": zid}
            if zid not in active_zones:
                active_zones.append(zid)
            if zid not in vol_info["zones"]:
                vol_info["zones"].append(zid)

            sc_parts = [str(p) for p in (sc.get("participants") or [])] + [
                str(sc.get("pov_actor", ""))
            ]
            for p in sc_parts:
                if p and p not in present_entities:
                    present_entities.append(p)
                if p and p not in vol_info["entities"]:
                    vol_info["entities"].append(p)

            if sc.get("scene_goal"):
                vol_info["goals"].append(str(sc["scene_goal"]))
            if sc.get("obstacle"):
                vol_info["conflicts"].append(str(sc["obstacle"]))

            for beat in sc.get("beats") or []:
                ev_counter += 1
                action = str(beat.get("action") or "Scene action")
                b_parts = [str(p) for p in (beat.get("participants") or [pov_actor])]
                for p in b_parts:
                    if p not in present_entities:
                        present_entities.append(p)
                dialogue_pts = [
                    _trunc(
                        f"{d.get('speaker', '')}->{d.get('target', '')}: {d.get('intent', '')}", 120
                    )
                    for d in (beat.get("dialogue_intents") or [])
                ]
                ev_item: dict[str, Any] = {
                    "event_id": str(beat.get("beat_id") or f"ev_{c_num}_{ev_counter}"),
                    "location_zone": zid,
                    "participants": b_parts or [pov_actor],
                    "summary": _trunc(action, 160),
                }
                if dialogue_pts:
                    ev_item["dialogue_key_points"] = dialogue_pts
                cues = [str(c) for c in (beat.get("sensory_cues") or []) if str(c).strip()]
                if cues:
                    ev_item["sensory_cues"] = [_trunc(c, 80) for c in cues[:3]]
                key_events.append(ev_item)

                fop = beat.get("foreshadow_op")
                if isinstance(fop, dict) and fop.get("id"):
                    foreshadow_ops.append({"id": str(fop["id"]), "op": str(fop["op"])})
                    tid = str(fop["id"])
                    tentry = threads_map.setdefault(
                        tid,
                        {
                            "thread_id": tid,
                            "description": _trunc(action, 240),
                            "plant_chapter": c_num,
                            "reinforce_chapters": [],
                            "payoff_chapter": None,
                            "status": "open",
                        },
                    )
                    op = str(fop["op"])
                    if op == "plant":
                        tentry["plant_chapter"] = min(tentry["plant_chapter"], c_num)
                        if tentry["status"] == "open":
                            tentry["status"] = "planted"
                    elif op == "reinforce":
                        if c_num not in tentry["reinforce_chapters"]:
                            tentry["reinforce_chapters"].append(c_num)
                        if tentry["status"] in ("open", "planted"):
                            tentry["status"] = "reinforced"
                    elif op == "payoff":
                        tentry["payoff_chapter"] = max(c_num, tentry["plant_chapter"])
                        tentry["status"] = "paid_off"
                    elif op == "subvert":
                        tentry["payoff_chapter"] = max(c_num, tentry["plant_chapter"])
                        tentry["status"] = "subverted"

            sc_mode = str(sc.get("temporal_mode", "present"))
            for sd in sc.get("state_deltas") or []:
                anchor_term = str(
                    sd.get("item_id") or sd.get("rule_id") or sd.get("entity_id") or sd["op"]
                )
                anchor_note = _trunc(
                    f"{sd['op']}:{sd.get('to') or sd.get('value') or sd.get('persona_b') or sd['entity_id']}",
                    160,
                )
                if sc_mode == temporal_mode:
                    state_deltas.append(copy.deepcopy(sd))
                else:
                    anchor_note = _trunc(f"[{sc_mode}] {anchor_note}", 160)
                factual_anchors.append(
                    {"term": _trunc(anchor_term, 64), "value_or_note": anchor_note}
                )

        if not key_events:
            key_events = [
                {
                    "event_id": f"ev_{c_num}_1",
                    "location_zone": active_zones[0] if active_zones else "zone_default",
                    "participants": [pov_actor],
                    "summary": _trunc(f"Chapter {c_num}: {ch_title}", 160),
                }
            ]
        if not active_zones:
            active_zones = ["zone_default"]
            seen_zones.setdefault(
                "zone_default", {"zone_id": "zone_default", "label": "zone_default"}
            )
        if not present_entities:
            present_entities = [pov_actor]

        goals = [str(s.get("scene_goal")) for s in ch_scenes if s.get("scene_goal")]
        conflicts = [str(s.get("obstacle")) for s in ch_scenes if s.get("obstacle")]
        summary_text = "；".join(ev["summary"] for ev in key_events[:3]) or ch_title

        ch_outline: dict[str, Any] = {
            "volume_index": vol_idx,
            "chapter_index": c_num,
            "chapter_title": ch_title,
            "arc_id": f"arc_vol_{vol_idx}",
            "discourse_index": d_idx,
            "temporal_mode": temporal_mode
            if temporal_mode in ("present", "flashback", "dream_hypothetical", "unreliable_claim")
            else "present",
            "pov_actor": pov_actor,
            "active_zones": active_zones,
            "present_entities": present_entities,
            "active_epoch_id": str(epochs[0]["epoch_id"]) if epochs else "ep_default",
            "extraction_route": str(c_corpus.get("route") or "full_extract"),
            "chapter_goal": _trunc(" / ".join(goals) if goals else ch_title, 160),
            "core_conflict": _trunc(" / ".join(conflicts) if conflicts else "推进主线冲突", 160),
            "plot_summary": _trunc(summary_text, 600),
            "key_events": key_events,
            "state_deltas": state_deltas,
            "foreshadow_ops": foreshadow_ops,
            "concepts_touched": concepts_touched,
            "factual_anchors": factual_anchors[:8],
            "source_char_count": src_chars,
            "outline_char_count": 1,
            "compression_ratio": 0.01,
        }
        if ch_scenes and ch_scenes[0].get("charge"):
            ch_outline["climax_charge"] = copy.deepcopy(ch_scenes[0]["charge"])

        ch_outline = _compact_chapter_outline_for_budget(ch_outline)
        chapters_out.append(ch_outline)

    volumes_out: list[dict[str, Any]] = []
    story_arcs_out: list[dict[str, Any]] = []
    for v_idx in sorted(volumes_acc.keys()):
        vdata = volumes_acc[v_idx]
        c_min, c_max = min(vdata["chapters"]), max(vdata["chapters"])
        arc_id = f"arc_vol_{v_idx}"
        volumes_out.append(
            {
                "volume_index": v_idx,
                "title": vdata["title"],
                "chapter_range": [c_min, c_max],
                "dominant_epoch_id": str(epochs[0]["epoch_id"]) if epochs else "ep_default",
                "arc_ids": [arc_id],
                "ending_state_summary": _trunc(
                    f"Volume {v_idx} completes ch {c_min}..{c_max}.", 400
                ),
            }
        )
        story_arcs_out.append(
            {
                "arc_id": arc_id,
                "volume_index": v_idx,
                "title": vdata["title"],
                "chapter_range": [c_min, c_max],
                "arc_goal": _trunc(" / ".join(vdata["goals"][:2]) or vdata["title"], 200),
                "central_conflict": _trunc(
                    " / ".join(vdata["conflicts"][:2]) or "核心对抗与成长", 240
                ),
                "climax_chapter": c_max,
                "resolution_summary": _trunc(f"Covers chapters {c_min}-{c_max}.", 400),
                "key_zones": vdata["zones"],
                "key_entities": vdata["entities"],
                "payoff_thread_ids": [
                    tid for tid, t in threads_map.items() if t["status"] == "paid_off"
                ],
            }
        )

    numerical_invariants: list[dict[str, Any]] = []
    for idx, rule in enumerate(rules, start=1):
        numerical_invariants.append(
            {
                "invariant_id": f"inv_rule_{idx}",
                "domain": "power_tier",
                "canonical_statement": _trunc(
                    f"{rule['rule_id']}: {rule.get('formal_expr', '')}", 240
                ),
                "valid_span": copy.deepcopy(rule["effective_span"]),
                "evidence_ids": [],
            }
        )

    book_structure: dict[str, Any] = {
        "structure_version": BOOK_STRUCTURE_VERSION,
        "work_id": work_id,
        "book_title": resolved_title,
        "ontology_7d": copy.deepcopy(l1["ontology_7d"]),
        "style_genome": copy.deepcopy(world_package["layer_4_style"]),
        "world": copy.deepcopy(world_obj),
        "volumes": volumes_out,
        "story_arcs": story_arcs_out,
        "macro_epochs": epochs,
        "versioned_rules": rules,
        "zones": list(seen_zones.values()),
        "entities": copy.deepcopy(l2),
        "concept_glossary": sorted(
            concept_map.values(), key=lambda c: (c["first_seen_chapter"], c["concept_id"])
        ),
        "foreshadow_threads": sorted(
            threads_map.values(), key=lambda t: (t["plant_chapter"], t["thread_id"])
        ),
        "numerical_invariants": numerical_invariants,
        "evidence": [
            {**copy.deepcopy(ev), "quote": make_evidence_quote(str(ev.get("quote", "")))}
            for ev in (world_package.get("evidence") or [])
        ],
        "source_stats": src_stats,
    }

    outline_book: dict[str, Any] = {
        "outline_version": CHAPTER_OUTLINE_VERSION,
        "work_id": work_id,
        "total_chapters": total_chapters,
        "chapters": chapters_out,
    }

    validate_book_structure(book_structure)
    validate_chapter_outline_book(outline_book, book_structure=book_structure)
    return book_structure, outline_book


def project_structure_and_outlines_to_world_package(
    book_structure: dict[str, Any],
    outline_book: dict[str, Any],
    *,
    visual_anchors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Project (BookStructure, ChapterOutlineBook) back into a validated RFC 0095 WorldPackage."""
    validate_book_structure(book_structure)
    validate_chapter_outline_book(outline_book, book_structure=book_structure)

    work_id = str(book_structure["work_id"])
    world_obj = copy.deepcopy(
        book_structure.get("world")
        or {
            "wgp_version": "2.0.0",
            "world_id": f"w_{work_id}",
            "world_name": book_structure["book_title"],
        }
    )
    l1 = {
        "ontology_7d": copy.deepcopy(book_structure["ontology_7d"]),
        "epochs": copy.deepcopy(book_structure["macro_epochs"]),
        "versioned_rules": copy.deepcopy(book_structure.get("versioned_rules") or []),
    }
    l2 = copy.deepcopy(book_structure.get("entities") or [])
    l4 = copy.deepcopy(
        book_structure.get("style_genome")
        or {
            "genome_version": "1.2.0",
            "work_id": work_id,
            "narrative_voice": "third_person_limited",
            "avg_sentence_len": 24.0,
            "dialogue_ratio": 0.35,
        }
    )

    scenes: list[dict[str, Any]] = []
    ordered_chapters = sorted(
        outline_book.get("chapters") or [], key=lambda c: int(c["discourse_index"])
    )
    for chrono_counter, ch in enumerate(ordered_chapters):
        ch_num = int(ch["chapter_index"])
        vol_num = int(ch["volume_index"])
        zone_default = str((ch.get("active_zones") or ["zone_default"])[0])
        deltas = copy.deepcopy(ch.get("state_deltas") or [])
        fops = copy.deepcopy(ch.get("foreshadow_ops") or [])
        beats: list[dict[str, Any]] = []
        for idx, ev in enumerate(ch.get("key_events") or []):
            beat: dict[str, Any] = {
                "beat_id": str(ev["event_id"]),
                "participants": list(ev.get("participants") or [ch["pov_actor"]]),
                "action": _trunc(str(ev["summary"]), 120),
            }
            if idx < len(fops):
                beat["foreshadow_op"] = copy.deepcopy(fops[idx])
            if ev.get("sensory_cues"):
                beat["sensory_cues"] = list(ev["sensory_cues"])
            beats.append(beat)

        scene_entry: dict[str, Any] = {
            "scene_id": f"s_v{vol_num}_c{ch_num}_{chrono_counter}",
            "chronological_index": chrono_counter,
            "discourse_index": chrono_counter,
            "temporal_mode": ch["temporal_mode"],
            "chapter_ref": {"volume": vol_num, "chapter": ch_num},
            "zone_id": zone_default,
            "pov_actor": str(ch["pov_actor"]),
            "participants": list(ch.get("present_entities") or [ch["pov_actor"]]),
            "scene_goal": _trunc(ch["chapter_goal"], 200),
            "obstacle": _trunc(ch["core_conflict"], 200),
            "beats": beats,
            "state_deltas": deltas,
        }
        if ch.get("climax_charge"):
            scene_entry["charge"] = copy.deepcopy(ch["climax_charge"])
        scenes.append(scene_entry)

    l3 = {
        "ledger_version": "1.2.0",
        "snapshot_stride": 25,
        "scenes": scenes,
    }

    resolved_anchors = copy.deepcopy(visual_anchors)
    if resolved_anchors is None:
        max_ch = max(1, int(outline_book["total_chapters"]))
        target_id = (
            str(l2[0]["entity_id"])
            if l2
            else str(
                (book_structure.get("zones") or [{"zone_id": "zone_default"}])[0].get(
                    "zone_id", "zone_default"
                )
            )
        )
        subject_kind = "character" if l2 else "environment_zone"
        resolved_anchors = [
            {
                "anchor_id": f"va_{work_id}_default",
                "asset_uri": f"asset-vault://visual-anchors/{work_id}.json",
                "subject_kind": subject_kind,
                "target_id": target_id,
                "persona_id": None,
                "effective_span": {
                    "epoch_id": "epoch_01",
                    "start_chapter": 1,
                    "end_chapter": max_ch,
                    "superseded_by": None,
                },
                "canonical_priority": "text_first",
                "ontology_7d": copy.deepcopy(book_structure["ontology_7d"]),
                "appearance_attributes": {"key_motifs": [work_id]},
                "visual_text_conflicts": [],
            }
        ]

    evidence = [
        {**copy.deepcopy(ev), "quote": make_evidence_quote(str(ev.get("quote", "")))}
        for ev in (book_structure.get("evidence") or [])
    ]
    if not evidence:
        evidence = [
            {
                "evidence_id": f"ev_{work_id}_1",
                "chapter": 1,
                "para_start": 0,
                "para_end": 0,
                "quote": make_evidence_quote(book_structure["book_title"]),
            }
        ]

    pkg, _conflicts = merge_world_package(
        work_id=work_id,
        world=world_obj,
        layer_1_substrate=l1,
        layer_2_entities=l2,
        layer_3_ledger=l3,
        layer_4_style=l4,
        visual_anchors=resolved_anchors,
        evidence=evidence,
        source_stats=copy.deepcopy(book_structure["source_stats"]),
    )
    return pkg
