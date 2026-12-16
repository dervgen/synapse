"""Deterministic multi-encoding corpus ingestion, ad cleaning, chunking, and density routing."""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

MAX_EVIDENCE_QUOTE_LEN = 120
DENSITY_FULL_EXTRACT_THRESHOLD = 0.38

_COMBINED_VOL_CH_RE = re.compile(
    r"^\s*(第?([零一二三四五六七八九十百千万两0-9]+)([卷部篇]))"
    r"(?:[\s\u3000:：·—-]+([^\n，,。！？!?；：]{1,24}?))?"
    r"[\s\u3000:：·—-]+"
    r"((第?[零一二三四五六七八九十百千万两白0-9]+[章节回节])(?:$|[\s\u3000:：·—-]*[^\n。]*)|"
    r"(?:Chapter|CHAPTER)\s+(\d+)[\s.:：-]*(.*))\s*$"
)
_CHAPTER_RE = re.compile(
    r"^\s*(?:(第[零一二三四五六七八九十百千万两0-9]+[卷部篇])(?:$|[\s:：·—-]+([^\n。！？]*))|"
    r"(第[零一二三四五六七八九十百千万两0-9]+[章节回节])(?:$|[\s:：·—-]+([^\n。]*))|"
    r"(?:Chapter|CHAPTER)\s+(\d+)[\s.:：-]*(.*)|"
    r"((?:末|终)\s*章)(?:$|[\s:：·—-]+([^\n。]*)))\s*$"
)
_POSTSCRIPT_RE = re.compile(r"^(?:完本感言(?:[（(][上中下0-9]+[）)])?|后记|尾声)$")
_SIDE_STORY_VOL_RE = re.compile(r"^番外篇?$")
_SIDE_STORY_CH_RE = re.compile(r"^番外[零一二三四五六七八九十百0-9]+(?:$|[\s:：·—-]+.*)")
_SIDE_STORY_SUB_RE = re.compile(r"^.{2,24}[（(][一二三四五六七八九十0-9]+[）)]$")
_MAX_HEADER_LINE_LEN = 48
_MAX_COMBINED_HEADER_LINE_LEN = 72
_VOLUME_SKIP_TITLE_RE = re.compile(r"(?:总结|感言|后记|大纲)$")
_EMBEDDED_POSTSCRIPT_LINE_RE = re.compile(
    r"^\s*(?:第[零一二三四五六七八九十百0-9]+[卷部篇](?:总结|感言|后记)|完本感言|作者的话)\s*$"
)


def strip_embedded_postscript_commentary(chapter_text: str) -> str:
    """Strip trailing author-afterword/volume-summary blocks embedded at the end of a chapter."""
    if not chapter_text:
        return ""
    lines = chapter_text.splitlines()
    for idx in range(1, len(lines)):
        if _EMBEDDED_POSTSCRIPT_LINE_RE.match(lines[idx]):
            # Guard against false positives in tiny headers by requiring substantial narrative prose before the marker.
            trimmed = "\n".join(lines[:idx]).strip()
            if len(trimmed) >= 120:
                return trimmed
    return chapter_text


def _parse_cn_or_int(token: str) -> int | None:
    raw = str(token or "").strip()
    if not raw:
        return None
    if raw.isdigit():
        return int(raw)
    digits = {
        "零": 0,
        "〇": 0,
        "一": 1,
        "二": 2,
        "两": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
    }
    if len(raw) >= 2 and all(ch in digits for ch in raw):
        return int("".join(str(digits[ch]) for ch in raw))
    units = {"十": 10, "百": 100, "千": 1000, "万": 10000}
    total = 0
    sec = 0
    num = 0
    matched = False
    for ch in raw:
        if ch in digits:
            num = digits[ch]
            matched = True
        elif ch in units:
            matched = True
            u = units[ch]
            if u == 10000:
                sec = (sec + num) * u
                total += sec
                sec = 0
            else:
                if num == 0 and u == 10:
                    num = 1
                sec += num * u
            num = 0
        else:
            return None
    return (total + sec + num) if matched else None


_SCENE_BREAK_RE = re.compile(r"^\s*(?:\*{3,}|-{3,}|={3,}|……+)\s*$")
_AD_LINE_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|求推荐票|求月票|求订阅|点击收藏|手机阅读|笔趣阁|"
    r"您的内容正在手动输入整理中|请稍候刷新页面查看内容|获取最快最新小说|"
    r"(?:支持|阅读)正版|正版(?:订阅|首发|阅读)|(?:抵制|打击|举报|拒绝)盗版|盗版(?:网站|章节|链接|阅读|txt|小说|必究)|"
    r"^\s*(?:ps|PS|作者的话)[:：.]\s*.*(?:求|感谢|打赏|月票|推荐|订阅|加更|请假|单章|群号|微信|公众号|测试文本|无外部引用|起点|拉.*票))",
    re.IGNORECASE,
)
_RULE_ITEM_TRIGGER_RE = re.compile(
    r"(?:突破|晋升|序列|魔药|扮演|魂环|魂骨|武魂|筑基|结丹|元婴|法宝|丹药|符箓|灵石|公理|奥术|秘法|法则|禁忌|"
    r"心理史学|超空间|正子脑|机器人|星舰|曲速|跃迁|光年|银河|力场|全息)"
)
_NUMERIC_CHAPTER_RE = re.compile(
    r"^\s*0?(\d{1,3})\s+([^\d\s\"“「『《，,。！？；：()（）\n][^\n\"“「『《，,。！？；：()（）]{1,27})\s*$"
)
_BARE_SECTION_NUM_RE = re.compile(r"^\s*(\d{1,2})\s*$")
_NON_CHAPTER_UNIT_PREFIX_RE = re.compile(
    r"^(?:年|月|日|天|小时|时|分|秒|号|岁|米|厘米|毫米|公里|千米|克|千克|公斤|吨|个|位|名|次|回|章|节|遍|种|张|件|条|句|艘|块|倍|万|亿|千|百)"
)
_ENTITY_HINT_RE = re.compile(r"[“「『《][^”」』》]{1,12}[”」』》]")


class CorpusEncodingError(ValueError):
    """Raised when input bytes cannot be decoded cleanly without replacement/drop."""


class EvidenceBoundError(ValueError):
    """Raised when an evidence quote exceeds INV-095-05's 120-character hard bound."""


def decode_bytes_strict(raw: bytes) -> tuple[str, str]:
    """Decode bytes strictly across UTF-8-SIG, UTF-8, UTF-16, and GB18030 without errors='ignore'."""
    if not raw:
        return "", "utf-8"

    candidates: list[str] = []
    if raw.startswith(b"\xef\xbb\xbf"):
        candidates.append("utf-8-sig")
    elif raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        candidates.append("utf-16")
    else:
        if b"\x00" in raw[:64]:
            candidates.extend(["utf-16-le", "utf-16-be"])
        candidates.extend(["utf-8", "gb18030"])

    seen: set[str] = set()
    for enc in candidates:
        if enc in seen:
            continue
        seen.add(enc)
        try:
            text = raw.decode(enc, errors="strict")
        except UnicodeDecodeError:
            continue
        if "\ufffd" in text:
            continue
        # Reject UTF-16 mis-decodes that turn ASCII/CJK into mostly CJK compatibility garbage.
        if (
            enc.startswith("utf-16")
            and not raw.startswith((b"\xff\xfe", b"\xfe\xff"))
            and b"\x00" not in raw[:64]
        ):
            continue
        return text, enc
    raise CorpusEncodingError("Unable to decode input cleanly under UTF-8-SIG/UTF-8/UTF-16/GB18030")


def _extract_epub_text(path: Path) -> str:
    """Extract chapter text from an .epub archive using pure Python stdlib."""
    chunks: list[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        html_names = sorted(
            n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm"))
        )
        for name in html_names:
            raw_html = zf.read(name)
            txt, _ = decode_bytes_strict(raw_html)
            try:
                root = ET.fromstring(txt)
                extracted = "\n".join(t.strip() for t in root.itertext() if t.strip())
            except ET.ParseError:
                extracted = re.sub(r"<[^>]+>", " ", txt)
            if extracted:
                chunks.append(extracted)
    return "\n\n".join(chunks)


def clean_ad_lines(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Remove web-novel advertisement/watermark lines and record an audit log."""
    cleaned: list[str] = []
    audit: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if stripped and _AD_LINE_RE.search(stripped) and len(stripped) <= 120:
            audit.append({"line": line_no, "removed": stripped})
            continue
        cleaned.append(raw_line)
    return "\n".join(cleaned), audit


def score_chapter_density(
    chapter_text: str, known_vocab: set[str] | None = None
) -> tuple[float, str]:
    """Compute chapter information density score and route to full_extract vs compact_trace."""
    if not chapter_text.strip():
        return 0.0, "compact_trace"
    vocab = known_vocab if known_vocab is not None else set()
    lines = [ln.strip() for ln in chapter_text.splitlines() if ln.strip()]
    dialogue_lines = sum(1 for ln in lines if "“" in ln or '"' in ln or "「" in ln)
    dialogue_ratio = dialogue_lines / max(1, len(lines))

    candidates = _ENTITY_HINT_RE.findall(chapter_text)
    new_entities = sum(1 for c in candidates if c not in vocab)
    vocab.update(candidates)
    new_entity_rate = min(1.0, new_entities / max(1.0, len(chapter_text) / 300.0))

    rule_hits = len(_RULE_ITEM_TRIGGER_RE.findall(chapter_text))
    rule_item_delta_density = min(1.0, rule_hits / max(1.0, len(chapter_text) / 250.0))

    score = round(
        0.45 * new_entity_rate + 0.35 * rule_item_delta_density + 0.20 * dialogue_ratio, 4
    )
    route = "full_extract" if score >= DENSITY_FULL_EXTRACT_THRESHOLD else "compact_trace"
    return score, route


def _parse_volume_sig(vol_token: str) -> tuple[str, int | None, str]:
    raw = str(vol_token or "").strip()
    m = re.match(r"^第?([零一二三四五六七八九十百千万两0-9]+)([卷部篇])$", raw)
    if m:
        num = _parse_cn_or_int(m.group(1))
        return (m.group(2), num, "" if num is not None else raw)
    return ("", None, raw)


def _match_header(
    raw_line: str,
    *,
    in_side_story: bool = False,
    allow_numeric: bool = False,
    bare_section_expected: int | None = None,
) -> tuple[str, re.Match[str] | None]:
    stripped = raw_line.strip()
    if not stripped or len(stripped) > _MAX_COMBINED_HEADER_LINE_LEN:
        return "", None
    mc = _COMBINED_VOL_CH_RE.match(raw_line)
    if mc is not None and not _VOLUME_SKIP_TITLE_RE.search((mc.group(4) or "").strip()):
        return "combined_vol_ch", mc
    if len(stripped) > _MAX_HEADER_LINE_LEN:
        return "", None
    m = _CHAPTER_RE.match(raw_line)
    if m is not None:
        if m.group(1):
            if _VOLUME_SKIP_TITLE_RE.search((m.group(2) or "").strip()):
                return "", None
            return "volume", m
        return "chapter", m
    if allow_numeric:
        mn = _NUMERIC_CHAPTER_RE.match(raw_line)
        if mn is not None:
            tpart = mn.group(2).strip()
            if not _NON_CHAPTER_UNIT_PREFIX_RE.match(tpart) and not tpart.endswith(
                ("。", "！", "？", "，", "”", "；", "：")
            ):
                return "numeric_chapter", mn
    if bare_section_expected is not None:
        mb = _BARE_SECTION_NUM_RE.match(raw_line)
        if mb is not None and int(mb.group(1)) == bare_section_expected:
            return "bare_section", mb
    # Non-indented postscripts & side stories cleanly split out from climax chapters.
    if not raw_line.startswith(("\u3000", "  ", "\t")):
        if _SIDE_STORY_VOL_RE.match(stripped):
            return "side_volume", None
        if _SIDE_STORY_CH_RE.match(stripped):
            return "side_chapter", None
        if _POSTSCRIPT_RE.match(stripped):
            return "postscript", None
        if in_side_story and _SIDE_STORY_SUB_RE.match(stripped):
            return "chapter", None
    return "", None


def _extract_chapter_num(m: re.Match[str] | None, *, combined: bool = False) -> int | None:
    if m is None:
        return None
    if combined:
        if m.group(6):
            core = re.sub(r"^第|[章节回节]$", "", m.group(6)).replace("白", "百")
            return _parse_cn_or_int(core)
        if m.group(8) and m.group(8).isdigit():
            return int(m.group(8))
        return None
    if m.group(3):
        core = re.sub(r"^第|[章节回节]$", "", m.group(3)).replace("白", "百")
        return _parse_cn_or_int(core)
    if m.group(5) and m.group(5).isdigit():
        return int(m.group(5))
    return None


def chunk_chapters_and_scenes(text: str) -> list[dict[str, Any]]:
    """Split cleaned text into volume/chapter structures and raw_scene_chunks."""
    chapters: list[dict[str, Any]] = []
    current_volume = 1
    current_volume_title = ""
    current_chapter_num = 0
    last_raw_ch_num = 0
    current_title = "Prologue"
    current_lines: list[str] = []
    seen_vocab: set[str] = set()
    has_named_volume = False
    just_opened_volume = False
    bare_numeric_mode = False
    in_side_story = False
    current_volume_sig: tuple[str, int | None, str] | None = None

    def flush_chapter() -> None:
        if not current_lines and current_chapter_num == 0:
            return
        body = "\n".join(current_lines).strip()
        if not body:
            return
        ch_idx = len(chapters) + 1
        paragraphs = [p.strip() for p in body.splitlines() if p.strip()]
        scene_chunks: list[dict[str, Any]] = []
        p_start = 0
        buf: list[str] = []
        for idx, p in enumerate(paragraphs):
            if _SCENE_BREAK_RE.match(p):
                if buf:
                    scene_chunks.append(
                        {
                            "chapter_id": ch_idx,
                            "para_start": p_start,
                            "para_end": idx,
                            "text": "\n".join(buf),
                        }
                    )
                    buf = []
                p_start = idx + 1
            else:
                buf.append(p)
        if buf:
            scene_chunks.append(
                {
                    "chapter_id": ch_idx,
                    "para_start": p_start,
                    "para_end": len(paragraphs),
                    "text": "\n".join(buf),
                }
            )
        if not scene_chunks:
            return
        density, route = score_chapter_density(body, seen_vocab)
        ch_entry: dict[str, Any] = {
            "volume": current_volume,
            "chapter": ch_idx,
            "title": current_title,
            "density_score": density,
            "route": route,
            "char_count": len(body),
            "raw_scene_chunks": scene_chunks,
        }
        if current_volume_title:
            ch_entry["volume_title"] = current_volume_title
        chapters.append(ch_entry)

    for raw_line in text.splitlines():
        expected_bare: int | None = None
        if has_named_volume:
            if just_opened_volume:
                expected_bare = 1
            elif bare_numeric_mode:
                expected_bare = last_raw_ch_num + 1
        kind, m = _match_header(
            raw_line,
            in_side_story=in_side_story,
            allow_numeric=has_named_volume or last_raw_ch_num > 0,
            bare_section_expected=expected_bare,
        )
        if kind:
            if kind == "volume":
                flush_chapter()
                current_lines = []
                bare_numeric_mode = False
                vol_sig = _parse_volume_sig(m.group(1) if m else "")
                if (has_named_volume or current_chapter_num > 0) and vol_sig == current_volume_sig:
                    # Same volume header repeated without an explicit clean chapter token (e.g. OCR corrupted number)
                    just_opened_volume = False
                    current_chapter_num += 1
                    current_title = raw_line.strip()
                    continue
                if (has_named_volume or current_chapter_num > 0) and vol_sig != current_volume_sig:
                    current_volume += 1
                current_volume_sig = vol_sig
                current_volume_title = raw_line.strip()
                has_named_volume = True
                just_opened_volume = True
                in_side_story = False
                last_raw_ch_num = 0
                current_title = raw_line.strip()
                continue
            if kind == "combined_vol_ch":
                flush_chapter()
                current_lines = []
                vol_sig = _parse_volume_sig(m.group(1) if m else "")
                vol_sub = (m.group(4) or "").strip() if m else ""
                combined_vtitle = (
                    f"{m.group(1)} {vol_sub}".strip()
                    if (m and vol_sub)
                    else (m.group(1) if m else "")
                )
                vol_bumped_here = False
                if vol_sig != current_volume_sig:
                    if has_named_volume or current_chapter_num > 0:
                        current_volume += 1
                        vol_bumped_here = True
                    current_volume_sig = vol_sig
                    current_volume_title = combined_vtitle or current_volume_title
                    has_named_volume = True
                    in_side_story = False
                    last_raw_ch_num = 0
                elif vol_sub and (
                    not current_volume_title or len(combined_vtitle) > len(current_volume_title)
                ):
                    current_volume_title = combined_vtitle
                raw_num = _extract_chapter_num(m, combined=True)
                if (
                    raw_num == 1
                    and last_raw_ch_num >= 5
                    and not vol_bumped_here
                    and not just_opened_volume
                ):
                    current_volume += 1
                    current_volume_sig = vol_sig
                just_opened_volume = False
                if raw_num is not None:
                    last_raw_ch_num = raw_num
                current_chapter_num += 1
                current_title = raw_line.strip()
                continue
            if kind == "side_volume":
                flush_chapter()
                current_lines = []
                if has_named_volume or current_chapter_num > 0:
                    current_volume += 1
                current_volume_sig = None
                current_volume_title = raw_line.strip()
                has_named_volume = True
                just_opened_volume = True
                in_side_story = True
                last_raw_ch_num = 0
                current_title = raw_line.strip()
                continue
            if kind == "side_chapter":
                flush_chapter()
                current_lines = []
                if not in_side_story:
                    if has_named_volume or current_chapter_num > 0:
                        current_volume += 1
                    current_volume_sig = None
                    current_volume_title = "番外"
                    has_named_volume = True
                    in_side_story = True
                    last_raw_ch_num = 0
                just_opened_volume = False
                current_chapter_num += 1
                current_title = raw_line.strip()
                continue
            if kind == "postscript":
                flush_chapter()
                current_lines = []
                just_opened_volume = False
                current_chapter_num += 1
                current_title = raw_line.strip()
                continue

            if kind == "bare_section" and m is not None:
                raw_num = int(m.group(1))
                flush_chapter()
                current_lines = []
                bare_numeric_mode = True
                just_opened_volume = False
                last_raw_ch_num = raw_num
                current_chapter_num += 1
                sec_prefix = (
                    current_volume_title.split()[0]
                    if current_volume_title
                    else f"Vol {current_volume}"
                )
                current_title = f"{sec_prefix}·{m.group(1).strip()}"
                continue

            # Regular numbered chapter header (detect implicit Vol boundary if chapter resets back to 1)
            bare_numeric_mode = False
            raw_num = (
                int(m.group(1))
                if (kind == "numeric_chapter" and m is not None)
                else _extract_chapter_num(m)
            )
            flush_chapter()
            current_lines = []
            if raw_num == 1 and last_raw_ch_num >= 5 and not just_opened_volume:
                current_volume += 1
                current_volume_sig = None
                current_volume_title = ""
                has_named_volume = True
                in_side_story = False
            just_opened_volume = False
            if raw_num is not None:
                last_raw_ch_num = raw_num
            current_chapter_num += 1
            current_title = raw_line.strip()
            continue
        current_lines.append(raw_line)

    flush_chapter()
    if not chapters and text.strip():
        paragraphs = [p.strip() for p in text.splitlines() if p.strip()]
        density, route = score_chapter_density(text, seen_vocab)
        chapters.append(
            {
                "volume": 1,
                "chapter": 1,
                "title": "Chapter 1",
                "density_score": density,
                "route": route,
                "char_count": len(text.strip()),
                "raw_scene_chunks": [
                    {
                        "chapter_id": 1,
                        "para_start": 0,
                        "para_end": len(paragraphs),
                        "text": "\n".join(paragraphs),
                    }
                ],
            }
        )
    return chapters


def make_evidence_quote(text: str, max_len: int = MAX_EVIDENCE_QUOTE_LEN) -> str:
    """Create a bounded <= 120-char excerpt preserving start and end context."""
    compact = " ".join(text.split())
    if len(compact) <= max_len:
        return compact
    head = (max_len - 3) // 2
    tail = max_len - 3 - head
    return f"{compact[:head]}...{compact[-tail:]}"


def validate_evidence_record(rec: dict[str, Any]) -> None:
    """Enforce INV-095-05 hard bound len(quote) <= 120."""
    quote = str(rec.get("quote", ""))
    if len(quote) > MAX_EVIDENCE_QUOTE_LEN:
        raise EvidenceBoundError(
            f"Evidence '{rec.get('evidence_id', '?')}' quote length {len(quote)} exceeds {MAX_EVIDENCE_QUOTE_LEN}"
        )


def ingest_corpus_file(path: Path) -> dict[str, Any]:
    """Ingest .txt/.md/.epub/.fountain into cleaned chapters, density routes, and source stats."""
    suffix = path.suffix.lower()
    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if suffix == ".epub":
        text = _extract_epub_text(path)
        encoding = "epub-utf-8"
        fmt = "epub"
    else:
        text, encoding = decode_bytes_strict(raw_bytes)
        fmt = suffix.lstrip(".") if suffix in {".txt", ".md", ".fountain"} else "txt"

    cleaned_text, ad_audit = clean_ad_lines(text)
    chapters = chunk_chapters_and_scenes(cleaned_text)
    return {
        "source_stats": {
            "source_format": fmt,
            "encoding": encoding,
            "total_chapters": max(1, len(chapters)),
            "total_chars": max(1, len(cleaned_text)),
            "sha256": sha256,
        },
        "ad_audit": ad_audit,
        "chapters": chapters,
    }
