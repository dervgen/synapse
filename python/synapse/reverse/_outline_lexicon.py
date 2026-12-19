"""RFC 0104 structural contract constants and concept-term filtering lexicon."""

from __future__ import annotations

import re

from .genre_profiles import GENRE_PROFILE_IDS, profile_scoped_concept_rules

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
