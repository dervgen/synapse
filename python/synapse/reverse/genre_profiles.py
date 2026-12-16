"""Multi-genre lexicon routing, morpho-syntax guards, and 5-bucket taxonomy normalization."""

from __future__ import annotations

import re
from collections.abc import Sequence

GENRE_PROFILE_IDS: tuple[str, ...] = (
    "western_occult",
    "kingdom_magitech",
    "scifi_cosmic",
    "infinite_flow",
    "xianxia_cultivation",
    "wuxia_historical",
    "urban_modern",
    "general_fiction",
)

CANONICAL_GROUPS: tuple[str, ...] = (
    "power_tier",
    "role_rank",
    "artifact_doc",
    "resource_unit",
    "lore_event",
    "era_anchor",
    "actor_faction",
    "spatial_scope",
)

_GENRE_SIGNAL_PATTERNS: dict[str, tuple[re.Pattern[str], int, int]] = {
    # (pattern, short_text_min_hits, full_book_min_hits)
    "western_occult": (
        re.compile(
            r"序列[一二三四五六七八九十\d]+|封印物\s*[0-9]+-[0-9]{1,4}|非凡特性|魔药|值夜者|代罚者|塔罗会|"
            r"罗塞尔|金镑|苏勒|便士|第[一二三四五]纪"
        ),
        1,
        4,
    ),
    "kingdom_magitech": (
        re.compile(
            r"女巫联合会|女巫共助会|神罚(?:军|女巫)|魔石|蒸汽机|共助会|炼金(?:师)?协会|"
            r"边陲镇|无冬城|灰堡|醒神|觉醒女巫|神意之战"
        ),
        1,
        4,
    ),
    "scifi_cosmic": (
        re.compile(
            r"星域|星舰|太空(?:舰队|船|艇|站)|星际(?:航行|战争|贸易)?|工作母机|一号沙箱|叙事者|主脑|终端|矩阵|轨道|跃迁|光年|"
            r"母星屏障|魔网终端|尘世黎明号|银河帝国|第一基地|第二基地|心理史学|谢顿计划|银河百科全书|"
            r"超空间|端点星|川陀|盖娅星系|正子脑|机器人(?:三大定律|第零定律|学)?|曲速|全息|"
            r"机甲|光脑|激光(?:炮|枪)|脉冲(?:炮|武器)|恒星(?:系)?|首都星|移民星|星系|宇航员"
        ),
        1,
        3,
    ),
    "wuxia_historical": (
        re.compile(
            r"江湖|武林|朝堂|大宗师|宗师|真气|内力|轻功|锦衣卫|皇城|世子|王爷|陛下|丞相|"
            r"金刚境|指玄境|天象境|陆地神仙|[九八七六五四三二一]品(?:高手|境|境界)"
        ),
        1,
        8,
    ),
    "urban_modern": (
        re.compile(
            r"唱片(?:公司|业)|专辑|好莱坞|格莱美|公告牌|Billboard|NBA|美元|美刀|美分|华尔街|"
            r"经纪人|电影节|录音室|票房|演唱会|出租车"
        ),
        1,
        6,
    ),
    "infinite_flow": (
        re.compile(r"六道轮回|六道|轮回者|善功|支线剧情|任务世界|副本世界|主神空间|主神广场"),
        1,
        2,
    ),
    "xianxia_cultivation": (
        re.compile(
            r"(?:炼气|练气|筑基|结丹|金丹|元婴|化神|炼虚|合体|大乘|渡劫)(?:期|境|阶|层|修士|老祖|大能|初期|中期|后期|巅峰|圆满)|"
            r"真仙|金仙|大罗|开窍|蓄气|外景(?:期|境|巅峰)|法身(?:境|级|期)|"
            r"道果雏形|(?<![暗说想问心])道果(?![然自])|彼岸(?:境|之境|大能)|元始天尊|玄黄天尊|仙域|灵界|修仙界|灵石|魔宗|仙宗|剑宗"
        ),
        1,
        5,
    ),
}

_STEM_CHAR = r"(?![拜祭斩出用拿持以效见养则是了在和与及或都把被让从向对给于比着这那哪每各您你我他她它己跟儿些则乃但忘请待觊颇回到送交带来去入进走冒引搞讳亏扯记怪保飘荡偏僻响彻怕招])[\u4e00-\u9fff]"
_STEM_2_4 = rf"(?:{_STEM_CHAR}){{2,4}}"
_STEM_2_5 = rf"(?:{_STEM_CHAR}){{2,5}}"
_STEM_2_3 = rf"(?:{_STEM_CHAR}){{2,3}}"
_RITUAL_STEM_CHAR = r"(?![拜祭斩出用拿持以效见养则是了在和与及或都把被让从向对给于比着这那哪每各您你我他她它己如某坏行备瓶])[\u4e00-\u9fff]"
_RITUAL_STEM_2_3 = rf"(?:{_RITUAL_STEM_CHAR}){{2,3}}"

_XIANXIA_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "power_system",
        re.compile(
            r"(?:炼气|练气|筑基|结丹|假丹|金丹|元婴|化神|炼虚|合体|大乘|真仙|金仙|天仙|玄仙|大罗|开窍|蓄气|半步外景)"
            r"(?:(?:期|境|阶|层)(?:初期|中期|后期|巅峰|圆满|大圆满)?|(?:初期|中期|后期|巅峰|圆满|大圆满))"
            r"|外景(?:期|境|初期|中期|后期|巅峰|圆满|大圆满|高手|宗师)"
            r"|法身(?:境|级|期|巅峰|圆满|大能)"
            r"|道果(?:雏形)|(?<![暗说想问心])道果(?![然自])"
            r"|彼岸(?:境|之境|大能|强者)|心魔劫|飞升之?劫"
        ),
    ),
    (
        "geography",
        re.compile(
            r"[\u4e00-\u9fff]{2,4}(?:仙域|圣域|魔域|秘境|(?<!别有)洞天|魔渊)"
            r"|封神世界|修仙界|仙界|灵界|魔界|冥界"
        ),
    ),
    (
        "organization",
        re.compile(
            rf"{_STEM_2_4}"
            r"(?:宗门|仙宗|剑宗|魔宗|神宗|剑派|(?<![一二三四五六七八九十两几另这那])道门|魔门|仙门|神宫|魔宫|宝殿|圣地|古族|世家)"
        ),
    ),
)

_INFINITE_FLOW_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "geography",
        re.compile(r"[\u4e00-\u9fff]{2,3}(?:任务|副本)世界|主神空间|六道空间"),
    ),
    (
        "currency_unit",
        re.compile(r"善功|轮回点|奖励点"),
    ),
)

_SCIFI_COSMIC_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "item_class",
        re.compile(
            rf"工作母机|魔网终端|符文制图机|魔能引擎|正子脑|时间穹窿|心灵探测仪|反重力|重力引擎|重力发生器|核能护盾|力场护盾|"
            rf"光脑|激光炮|脉冲步枪|动力装甲|单兵装甲|"
            rf"(?:武装|军用|制式|标准)?机甲|"
            rf"(?:{_STEM_2_4}(?:母机|终端|矩阵|沙箱))|"
            r"(?:魔能|蒸汽|重力|聚变|核能|曲速|离子|光速)引擎|"
            r"(?:星际|太空|主力|无畏|驱逐|护卫|巡洋|宇宙)战舰|太空(?:艇|舰)"
        ),
    ),
    (
        "power_system",
        re.compile(r"心灵网络|叙事者神经网络|神经网络|超空间跃迁|心灵感应|盖娅意识"),
    ),
    (
        "concept",
        re.compile(r"心理史学|谢顿计划|百科全书计划|机器人三大定律|机器人第零定律"),
    ),
    (
        "geography",
        re.compile(
            rf"一号沙箱|苍穹站|幽影界|誓约石环|阻断墙|首都星|移民星|边境星|东林大区|西林大区|"
            rf"第一银河帝国|第二银河帝国|第一基地|第二基地|新川陀|端点星|川陀|盖娅星系|奥罗拉|索拉利|康普隆|"
            rf"{_STEM_2_4}(?:星域|星系)"
        ),
    ),
    (
        "organization",
        re.compile(
            rf"百科全书基金会|独立行商协会|行商公会|发言者评议会|执行评议会|基地议会|端点星议会|银河帝国|联邦|宪章局|"
            rf"{_STEM_2_4}科学院"
        ),
    ),
    (
        "historical_era",
        re.compile(r"基地纪元|银河纪元|大断层"),
    ),
    (
        "currency_unit",
        re.compile(r"信用点|克雷迪"),
    ),
)

_WUXIA_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "power_system",
        re.compile(
            r"[九八七六五四三二一]品(?:高手|境|境界|武夫|强者)|(?<![第个位名])大宗师|"
            r"金刚境|指玄境|天象境|陆地神仙|半步武圣|(?:先天|后天|霸道|天一道|紫薇)真气"
        ),
    ),
    (
        "title_rank",
        re.compile(
            r"(?:[\u4e00-\u9fff]{1,2}(?:郡王|王))世子|(?:[礼吏户兵刑工])部尚书|千牛龙武将军|四大宗师|"
            r"(?<![\u4e00-\u9fff])(?:王爷|侯爷|国公|统领|提督|阁老|世子)"
        ),
    ),
    (
        "organization",
        re.compile(rf"{_STEM_2_4}(?:镖局|山庄|王府|武盟|剑庐)|朝廷|皇室|监察院|东宫|锦衣卫|六扇门"),
    ),
    (
        "geography",
        re.compile(rf"{_STEM_2_3}皇城|关外|关中|漠北|西域|南诏|皇城"),
    ),
    (
        "currency_unit",
        re.compile(r"(?:银票|金票|宝钞|纹银)"),
    ),
)

_URBAN_MODERN_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "organization",
        re.compile(
            rf"{_STEM_2_4}(?:(?:唱片|影业|娱乐|制作|发行|传媒|投资|律师|会计|咨询|经纪|科技|汽车|航空|银行)公司|"
            rf"(?:音乐|电影|电视|传媒|娱乐|实业|商业)集团|工作室|电影厂)"
            rf"|{_STEM_2_5}电视台"
        ),
    ),
    (
        "concept",
        re.compile(r"格莱美(?:奖)?|奥斯卡(?:奖)?|公告牌|Billboard|白金销量|金唱片"),
    ),
    (
        "currency_unit",
        re.compile(r"(?:美元|美刀|美分|英镑|港币|日元)"),
    ),
)

_MAGITECH_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "organization",
        re.compile(r"女巫联合会|联合会|女巫共助会|共助会|神罚军|神罚女巫|炼金协会|第一军"),
    ),
    (
        "power_system",
        re.compile(r"超凡之上|觉醒仪式"),
    ),
)

_OCCULT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "title_rank",
        re.compile(r"海盗将军|海盗王者|福生玄黄天尊|玄黄天尊"),
    ),
    (
        "power_system",
        re.compile(
            r"序列[零一二三四五六七八九十](?![零一二三四五六七八九十])|序列\d(?!\d)|Sequence\s+\d+|"
            r"转化仪式|晋升仪式|转运仪式|非凡特性|封印物\s*[0-9]+-[0-9]{1,4}"
        ),
    ),
    (
        "power_system",
        re.compile(
            rf"(?!(?:官方|正规|黑市|其他|不同|各种|最佳|直接|常规|合法|正常|唯一|常见|重要|一切))(?:{_RITUAL_STEM_2_3})(?:途径|魔药)"
        ),
    ),
    (
        "power_system",
        re.compile(
            rf"(?!(?:就职|宣誓|颁奖|授勋|结婚|婚礼|订婚|葬礼|毕业|开学|开业|开张|剪彩|签字|签约|动工|奠基|下水|启动|交接|告别|追悼|入职|拜堂|成年|升旗)){_RITUAL_STEM_2_3}仪式"
        ),
    ),
    (
        "organization",
        re.compile(
            rf"{_STEM_2_4}(?:教会(?![了他她它你我的过着用这那什哪])|教廷|隐修会)"
            r"|黑夜女神教会|风暴之主教会|机械之神教会|永恒烈阳教会|赫尔梅斯教会"
            r"|炼金师协会|武道家协会|云霄学派|玫瑰学派|空骑士学院"
            r"|值夜者|代罚者|机械之心|塔罗会|极光会|心理学炼金会|心理炼金会|密修会|灵教团|血牙会|六道轮回之主"
        ),
    ),
)

_COMMON_STRUCTURAL_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ritual_myth",
        re.compile(r"《[^《》\n]{1,32}》"),
    ),
    (
        "title_rank",
        re.compile(
            r"(?:[二三四五六七八九十百千两]+(?:位|大|名)?)"
            r"(?:海盗将军|海盗王者|[\u4e00-\u9fff]{1,4}(?:将军|王者|大帝(?!国)|教皇|枢机|执事|序列|正神|邪神|教会|学派))"
        ),
    ),
    (
        "title_rank",
        re.compile(
            rf"{_STEM_2_4}"
            r"(?:大帝(?!国)|亲王|教皇|枢机|真君|法相(?![信比象当关同连公于互配得反抵救护帮争合引随成击制对])|(?<![第个位名])宗师(?![兄弟姐妹侄徒伯叔姑母父祖孙辈])|天尊)"
        ),
    ),
    (
        "organization",
        re.compile(
            rf"{_STEM_2_4}"
            r"(?:教会(?![了他她它你我的过着用这那什哪怎么如何])|教廷|学派|教派|兄弟会|隐修会|协会|骑士团|海盗团|军团|学院|评议会|议会|商会|基金会|科学院)"
            rf"|{_STEM_2_5}委员会"
        ),
    ),
    (
        "power_system",
        re.compile(r"(?:转运|晋升|转化|觉醒|通灵|献祭|降临|祭祀|召唤|契约|净化)仪式"),
    ),
    (
        "historical_era",
        re.compile(
            r"第[一二三四五六七八九十百\d]+纪元?|[一二三四五六七八九十]{1,2}纪元|第[一二三四五六七八九十]+王朝|神意之战"
        ),
    ),
    (
        "currency_unit",
        re.compile(r"(?:金镑|苏勒|便士|银镑|灵石|魔石)"),
    ),
)

# Morpho-syntax guards blocking verb/clause/ellipsis noise glued onto noun suffixes.
_MORPH_BAD_CHARS = frozenset("…·，,。！？!?：:；;“”‘’「」『』《》、（）()【】则乃但些儿忘请待觊颇")
_NEGATIVE_PREFIX_RE = re.compile(
    r"^(?:不(?!朽|灭|死|夜|败|老|凡|净|尽|动)|没|别有|里面|上一级|今天|一连串|任何|根据|关于|虽然|如果|不过|无论|即使|只是|竟然|竟然连|连|共有)"
)
_CLAUSE_PREFIX_AGENT_RE = re.compile(r"^[者们却虽既便刚还仍才而并或仅且较极最么]")
_DANGEROUS_BARE_XIANXIA = frozenset(
    {
        "筑基",
        "结丹",
        "金丹",
        "元婴",
        "化神",
        "炼虚",
        "合体",
        "大乘",
        "渡劫",
        "洞天",
        "道果",
        "法身",
        "外景",
        "里面别有洞天",
        "别有洞天",
    }
)

_BOOK_TECH_RE = re.compile(
    r"化学|物理|数学|蒸汽|机械|工程|安全|分配法|法案|教育法|简史|历史|年代|参考资料|魔网技术|元素论|圣言|炼金之门|概论|手册|法典"
)
_BOOK_MANUAL_RE = re.compile(
    r"(?:诀|决|经|功|拳|剑|掌|刀|指|残本|秘典|心经|戒律|十二小咒|符法|咒诀|咒决|大战法)(?:大全|基础|残篇)?$"
)
_BOOK_SCRIPTURE_RE = re.compile(r"启示录|日记|圣言|福音|风暴之书|手札|密录")
_BOOK_META_FICTION_RE = re.compile(
    r"灰姑娘|寻情记|致蔷薇|重生|舌尖上|童年|心理疾病|大侦探|腹黑录|杀戮之主|群兽争霸|午夜鸡鸣|狼心奇缘"
)


def _sample_corpus_for_detection(text: str) -> str:
    if len(text) <= 180_000:
        return text
    chunk = 30_000
    n = len(text)
    offsets = (0, n // 4, n // 2, (3 * n) // 4, max(0, n - chunk))
    return "\n".join(text[off : off + chunk] for off in offsets)


def detect_genre_profiles(
    text: str,
    explicit_profiles: Sequence[str] | None = None,
) -> list[str]:
    """Detect weighted multi-label genre profiles for profile-scoped extraction."""
    if explicit_profiles:
        valid = [p for p in explicit_profiles if p in GENRE_PROFILE_IDS]
        if valid:
            if "general_fiction" not in valid:
                valid.append("general_fiction")
            return valid

    sample = _sample_corpus_for_detection(text or "")
    is_short = len(sample) < 8_000
    scored: list[tuple[int, str]] = []
    for pid, (pat, min_short, min_full) in _GENRE_SIGNAL_PATTERNS.items():
        hits = pat.findall(sample)
        threshold = min_short if is_short else min_full
        if len(hits) >= threshold:
            # Prefer specific domain density
            unique_hits = len(set(hits))
            if is_short or unique_hits >= max(2, threshold // 2):
                scored.append((len(hits) * 2 + unique_hits * 3, pid))

    scored.sort(key=lambda item: (-item[0], item[1]))
    profiles = [pid for _score, pid in scored]
    if "general_fiction" not in profiles:
        profiles.append("general_fiction")
    return profiles


def profile_scoped_concept_rules(
    active_profiles: Sequence[str],
) -> tuple[tuple[str, re.Pattern[str]], ...]:
    """Return ordered concept regex rules restricted to the active genre profiles."""
    active = set(active_profiles or ("general_fiction",))
    rules: list[tuple[str, re.Pattern[str]]] = []
    if "western_occult" in active:
        rules.extend(_OCCULT_RULES)
    if "kingdom_magitech" in active:
        rules.extend(_MAGITECH_RULES)
    if "scifi_cosmic" in active:
        rules.extend(_SCIFI_COSMIC_RULES)
    if "infinite_flow" in active:
        rules.extend(_INFINITE_FLOW_RULES)
    if "xianxia_cultivation" in active:
        rules.extend(_XIANXIA_RULES)
    if "wuxia_historical" in active:
        rules.extend(_WUXIA_RULES)
    if "urban_modern" in active:
        rules.extend(_URBAN_MODERN_RULES)
    rules.extend(_COMMON_STRUCTURAL_RULES)
    # Deduplicate rule objects while preserving declaration priority.
    seen_ids: set[int] = set()
    unique_rules: list[tuple[str, re.Pattern[str]]] = []
    for cat, pat in rules:
        pid = id(pat)
        if pid not in seen_ids:
            seen_ids.add(pid)
            unique_rules.append((cat, pat))
    return tuple(unique_rules)


def classify_book_title_subkind(
    raw_title: str,
    active_profiles: Sequence[str] = ("general_fiction",),
) -> str | None:
    """Classify `《...》` surfaces into semantic artifact_doc sub_kinds (or None if noisy sentence)."""
    if not (raw_title.startswith("《") and raw_title.endswith("》")):
        return None
    inner = raw_title[1:-1].strip()
    if len(inner) < 2 or len(inner) > 16:
        return None
    if _BOOK_META_FICTION_RE.search(inner):
        return "meta_fiction"
    if _BOOK_SCRIPTURE_RE.search(inner):
        return "scripture"
    if _BOOK_MANUAL_RE.search(inner):
        return "cultivation_manual"
    if _BOOK_TECH_RE.search(inner):
        return "tech_blueprint"
    if "xianxia_cultivation" in active_profiles and inner.endswith(("录", "谱", "图", "典", "阵")):
        return "cultivation_manual"
    return "lore_doc"


_NUMERAL_CLASSIFIER_PREFIX_RE = re.compile(
    r"^(?:[满全共有仅约近超由给在从]?[一二三四五六七八九十百千万两几多数每该这那另某任][^\u4e00-\u9fff]{0,1}(?:位|名|个|种|艘|条|座|道|批|群|声|次|回|场|套|台|架|部|枚|块)|[场次届艘名位种套台]\S)"
)
_CLAUSE_STEM_SUBSTRINGS = (
    "假如",
    "假使",
    "若非",
    "即使",
    "虽然",
    "既然",
    "据说",
    "偶尔",
    "恐怕",
    "或许",
    "似乎",
    "仿佛",
    "绝不",
    "不会",
    "不能",
    "无法",
    "应该",
    "必须",
    "时候",
    "此时",
    "之前",
    "之后",
    "期间",
    "下来",
    "自由",
    "亲吻",
    "强迫",
    "禀告",
    "扶助",
    "认为",
    "试探",
    "一下",
    "远离",
    "同意",
    "图谋",
    "行刺",
    "改变",
    "万岁",
    "晓得",
    "进入",
    "取得",
    "包括",
    "带来",
    "会有",
    "太多",
    "少许",
    "双双",
    "会令",
    "不知",
    "赢得",
    "承认",
    "指望",
    "谄媚",
    "头上",
    "理由",
    "超越",
    "认识",
    "早晚",
    "领教",
    "受到",
    "转交",
    "明显",
    "直斥",
    "打到",
    "称作",
    "称为",
    "迈入",
    "晋入",
    "踏入",
    "距离",
    "仰地",
    "功夫",
    "工夫",
    "说服",
    "费介",
    "坏联邦",
    "下联邦",
    "国唱片",
    "版商",
    "个大宗师",
    "一个",
    "一家",
    "几家",
    "几个",
    "本地",
    "大唱片",
    "初时",
    "堂堂",
    "年前",
    "记得",
    "扯上",
    "问暖",
    "保护",
    "解释",
    "全名",
    "难怪",
    "招呼",
    "男子",
    "女子",
    "线电",
    "加哥",
    "害死",
    "终成",
    "垂死地",
    "几近",
    "谓小",
    "境界即",
    "结果",
)
_BAD_STEM_TAIL_CHARS = frozenset(
    "为连令使讨吻扶禀括进了着于对向给被把让由转到出在有来入直离距等得即谓地"
)
_ORDINAL_CLASSIFIER_PREFIX_RE = re.compile(r"^第[一二三四五六七八九十百\d]+[位名个种家]")


def is_clean_profile_candidate(
    term: str,
    category: str,
    active_profiles: Sequence[str],
) -> bool:
    """Enforce morpho-syntax guards and genre-profile isolation on normalized terms."""
    if not term:
        return False
    is_book = term.startswith("《") and term.endswith("》")
    if is_book:
        return "…" not in term and "..." not in term

    if any(ch in _MORPH_BAD_CHARS for ch in term):
        return False
    if "..." in term or "……" in term:
        return False

    if "xianxia_cultivation" not in active_profiles and term in _DANGEROUS_BARE_XIANXIA:
        return False
    if term in _DANGEROUS_BARE_XIANXIA:
        return False

    if category in ("organization", "title_rank", "geography", "power_system", "item_class"):
        if _CLAUSE_PREFIX_AGENT_RE.match(term) or _NEGATIVE_PREFIX_RE.match(term):
            return False
        if _ORDINAL_CLASSIFIER_PREFIX_RE.match(term):
            return False
        if not term.startswith("第") and _NUMERAL_CLASSIFIER_PREFIX_RE.match(term):
            return False
        if (
            category == "title_rank"
            and term.startswith(("外", "内", "里", "旁", "令", "使", "让", "叫"))
            and term.endswith(("大帝", "教皇", "亲王", "枢机"))
        ):
            return False
        if any(sub in term for sub in _CLAUSE_STEM_SUBSTRINGS):
            return False
        if any(
            sub in term
            for sub in (
                "喜欢",
                "拉拢",
                "败坏",
                "撬动",
                "请教",
                "期待",
                "上一级",
                "别有",
                "里面",
                "大部分",
                "大多数",
                "无法相",
            )
        ):
            return False
        for sfx in (
            "教会",
            "教皇",
            "亲王",
            "大帝",
            "枢机",
            "教派",
            "协会",
            "评议会",
            "议会",
            "基金会",
            "科学院",
            "学院",
            "委员会",
            "宗门",
            "宗师",
            "大宗师",
            "法相",
            "洞天",
            "仙域",
            "战舰",
            "引擎",
            "仪式",
            "公司",
            "集团",
            "世子",
            "王爷",
            "将军",
            "统领",
            "镖局",
            "山庄",
            "星域",
            "星系",
        ):
            if term.endswith(sfx) and len(term) > len(sfx):
                stem = term[: -len(sfx)]
                if (
                    sfx == "教会"
                    and not any(
                        p in active_profiles
                        for p in ("western_occult", "kingdom_magitech", "infinite_flow")
                    )
                    and stem[-1] not in "方神圣灵日月星光夜晨风海正真教城国主堂会"
                ):
                    return False
                if (
                    stem[-1] in _BAD_STEM_TAIL_CHARS
                    or stem.startswith(("第", "法", "已", "将", "刚", "曾", "仍"))
                    or stem.endswith(
                        ("跟", "斗", "过", "去", "完", "好", "出来", "回来", "进来", "看来")
                    )
                ) and not (stem.startswith("第") and sfx in ("基地", "军", "师")):
                    return False

    return not (
        category == "geography"
        and "洞天" in term
        and term.startswith(("别有", "另有", "内有", "里面"))
    )


def infer_sub_kind(category: str, term: str, active_profiles: Sequence[str] = ()) -> str:
    """Determine normalized fine-grained sub_kind tag for cross-genre KB indexing."""
    if term.startswith("《") and term.endswith("》"):
        sk = classify_book_title_subkind(term, active_profiles)
        if sk:
            return sk
    if category == "currency_unit":
        return (
            "merit_point"
            if term in ("善功", "轮回点", "奖励点")
            else ("energy_fuel" if term in ("灵石", "魔石") else "currency")
        )
    if category == "power_system":
        if "序列" in term or "Sequence" in term or "魔药" in term or "途径" in term:
            return "potion_sequence"
        if any(
            k in term
            for k in (
                "炼气",
                "筑基",
                "结丹",
                "金丹",
                "元婴",
                "化神",
                "炼虚",
                "合体",
                "大乘",
                "外景",
                "法身",
                "道果",
                "彼岸",
            )
        ):
            return "realm_stage"
        if any(k in term for k in ("网络", "沙箱", "矩阵")):
            return "tech_augmentation"
        return "power_mechanic"
    if category in ("organization", "faction"):
        return "faction_org"
    if category == "geography":
        return "planar_or_region"
    if category == "historical_era":
        return "cosmic_or_historical_era"
    if category == "item_class":
        return (
            "tech_hardware"
            if any(k in term for k in ("母机", "终端", "引擎", "矩阵", "霰弹"))
            else "weapon_relic"
        )
    if category == "title_rank":
        return (
            "clerical_or_noble"
            if any(k in term for k in ("教皇", "大帝", "亲王", "枢机"))
            else "order_title"
        )
    if category == "ritual_myth":
        return "ritual_lore"
    if category == "concept" and any(k in term for k in ("史学", "计划", "定律", "法则")):
        return "world_doctrine"
    return "general_concept"


_CATEGORY_TO_CANONICAL_GROUP: dict[str, str] = {
    "power_system": "power_tier",
    "title_rank": "role_rank",
    "honorific_name": "role_rank",
    "item_class": "artifact_doc",
    "currency_unit": "resource_unit",
    "ritual_myth": "lore_event",
    "historical_era": "era_anchor",
    "organization": "actor_faction",
    "faction": "actor_faction",
    "geography": "spatial_scope",
    "concept": "lore_event",
}


def canonical_group_for_concept(
    category: str,
    canonical_term: str,
    sub_kind: str = "",
) -> str:
    """Map legacy 11-category values into the clean 6+2 orthogonal cross-genre KB taxonomy."""
    if canonical_term.startswith("《") and canonical_term.endswith("》"):
        return "artifact_doc"
    if sub_kind in (
        "tech_blueprint",
        "cultivation_manual",
        "scripture",
        "weapon_relic",
        "meta_fiction",
        "lore_doc",
        "tech_hardware",
    ):
        return "artifact_doc"
    return _CATEGORY_TO_CANONICAL_GROUP.get(category, "lore_event")


def enrich_concept_entry(
    entry: dict[str, object],
    active_profiles: Sequence[str] = (),
) -> dict[str, object]:
    """Attach canonical_group, sub_kind, and genre_tags to a ConceptEntry dict in place."""
    cat = str(entry.get("category", "concept"))
    term = str(entry.get("canonical_term", ""))
    sub_kind = str(entry.get("sub_kind") or infer_sub_kind(cat, term, active_profiles))
    group = str(entry.get("canonical_group") or canonical_group_for_concept(cat, term, sub_kind))
    entry["sub_kind"] = sub_kind[:48]
    entry["canonical_group"] = group
    if active_profiles and not entry.get("genre_tags"):
        entry["genre_tags"] = [str(p)[:48] for p in active_profiles if p != "general_fiction"][
            :4
        ] or ["general_fiction"]
    return entry
