"""Pure-stdlib concept-art image clustering and versioned VisualAnchor builders."""

from __future__ import annotations

import struct
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

from synapse.bridge.http_security import bounded_zlib_decompress
from synapse.io.png import PNG_MAGIC
from synapse.render_core.color_eotf import srgb_u8_rec709_luminance_scalar

_ENV_HINTS = ("scene", "env", "bg", "landscape", "city", "forest", "palace", "场景", "风景", "背景")
_CHAR_HINTS = ("char", "portrait", "sheet", "hero", "立绘", "人设", "三视图", "角色")


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _extract_png_palette_and_luma(
    data: bytes, max_colors: int = 5
) -> tuple[list[str], float | None]:
    """Decode RGB/RGBA PNG IDAT chunks via pure stdlib zlib to extract quantized palette + mean luma."""
    if not data.startswith(PNG_MAGIC):
        return [], None
    pos = 8
    width = 0
    height = 0
    bit_depth = 0
    color_type = -1
    idat_parts: list[bytes] = []

    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk_start = pos + 8
        chunk_end = chunk_start + length
        if chunk_end + 4 > len(data):
            break
        chunk = data[chunk_start:chunk_end]
        if ctype == b"IHDR" and len(chunk) >= 13:
            width, height, bit_depth, color_type = struct.unpack(">IIBB", chunk[:10])
        elif ctype == b"IDAT":
            idat_parts.append(chunk)
        elif ctype == b"IEND":
            break
        pos = chunk_end + 4

    if not idat_parts or bit_depth != 8 or color_type not in (2, 6) or width <= 0 or height <= 0:
        return [], None
    if width * height > 2_000_000:
        return [], None

    bpp = 3 if color_type == 2 else 4
    stride = width * bpp
    expected_len = height * (1 + stride)
    try:
        raw = bounded_zlib_decompress(b"".join(idat_parts), max_bytes=expected_len)
    except (zlib.error, ValueError):
        return [], None
    if len(raw) != expected_len:
        return [], None

    counts: Counter[tuple[int, int, int]] = Counter()
    luma_sum = 0.0
    sample_count = 0
    row_step = max(1, height // 64)
    col_step = max(1, width // 64)
    prev_row = bytearray(stride)

    for y in range(height):
        row_offset = y * (1 + stride)
        ftype = raw[row_offset]
        scanline = bytearray(raw[row_offset + 1 : row_offset + 1 + stride])
        if ftype == 1:
            for i in range(bpp, stride):
                scanline[i] = (scanline[i] + scanline[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                scanline[i] = (scanline[i] + prev_row[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = scanline[i - bpp] if i >= bpp else 0
                scanline[i] = (scanline[i] + ((left + prev_row[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = scanline[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                up_left = prev_row[i - bpp] if i >= bpp else 0
                scanline[i] = (scanline[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        elif ftype != 0:
            return [], None

        if y % row_step == 0:
            for x in range(0, width, col_step):
                p = x * bpp
                r, g, b = scanline[p], scanline[p + 1], scanline[p + 2]
                alpha = scanline[p + 3] if bpp == 4 else 255
                if alpha < 16:
                    continue
                qr = min(255, (r // 16) * 16 + 8)
                qg = min(255, (g // 16) * 16 + 8)
                qb = min(255, (b // 16) * 16 + 8)
                counts[(qr, qg, qb)] += 1
                luma_sum += srgb_u8_rec709_luminance_scalar(r, g, b)
                sample_count += 1
        prev_row = scanline

    if sample_count == 0:
        return [], None
    palette = [f"#{r:02x}{g:02x}{b:02x}" for (r, g, b), _ in counts.most_common(max_colors)]
    return palette, round(luma_sum / sample_count, 4)


def inspect_image_metadata(path: Path) -> dict[str, Any]:
    """Read PNG/JPEG dimensions and PNG pixel palette purely via stdlib header/IDAT parsing."""
    data = path.read_bytes()
    width, height = 0, 0
    fmt = path.suffix.lower().lstrip(".")
    palette_hex: list[str] = []
    luma_mean: float | None = None

    if data.startswith(PNG_MAGIC) and len(data) >= 24:
        width, height = struct.unpack(">II", data[16:24])
        fmt = "png"
        palette_hex, luma_mean = _extract_png_palette_and_luma(data)
    elif data.startswith(b"\xff\xd8"):
        fmt = "jpeg"
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                break
            marker = data[i + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                height, width = struct.unpack(">HH", data[i + 5 : i + 9])
                break
            if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
                i += 2
                continue
            seg_len = struct.unpack(">H", data[i + 2 : i + 4])[0]
            i += 2 + seg_len

    aspect = round(width / height, 3) if height > 0 else 1.0
    stem_lower = path.stem.lower()
    if any(h in stem_lower for h in _ENV_HINTS) or aspect >= 1.35:
        subject_guess = "environment_zone"
    elif any(h in stem_lower for h in _CHAR_HINTS) or aspect <= 0.9:
        subject_guess = "character"
    else:
        subject_guess = "item_artifact"

    out: dict[str, Any] = {
        "asset_uri": str(path),
        "filename": path.name,
        "format": fmt,
        "width": width,
        "height": height,
        "aspect_ratio": aspect,
        "subject_guess": subject_guess,
    }
    if palette_hex:
        out["palette_hex"] = palette_hex
    if luma_mean is not None:
        out["luma_mean"] = luma_mean
    return out


def ingest_art_directory(art_dir: Path) -> dict[str, Any]:
    """Scan an image directory and emit art_manifest.json structure."""
    items: list[dict[str, Any]] = []
    if art_dir.is_dir():
        for p in sorted(art_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                items.append(inspect_image_metadata(p))
    return {"art_dir": str(art_dir), "count": len(items), "assets": items}


def build_visual_anchor(
    anchor_id: str,
    asset_uri: str,
    subject_kind: str,
    target_id: str,
    ontology_7d: dict[str, str],
    appearance_attributes: dict[str, Any],
    *,
    persona_id: str | None = None,
    effective_span: dict[str, Any] | tuple[int, int] = (1, 9999),
    epoch_id: str = "epoch_01",
    canonical_priority: str = "art_first",
    env_clock: str | None = None,
) -> dict[str, Any]:
    """Construct a schema-compliant versioned VisualAnchor entry."""
    if isinstance(effective_span, dict):
        span_obj: dict[str, Any] = {
            "epoch_id": str(effective_span.get("epoch_id") or epoch_id),
            "start_chapter": int(effective_span["start_chapter"]),
            "end_chapter": int(effective_span["end_chapter"]),
            "superseded_by": effective_span.get("superseded_by"),
        }
    else:
        span_obj = {
            "epoch_id": str(epoch_id),
            "start_chapter": int(effective_span[0]),
            "end_chapter": int(effective_span[1]),
            "superseded_by": None,
        }
    anchor: dict[str, Any] = {
        "anchor_id": anchor_id,
        "asset_uri": asset_uri,
        "subject_kind": subject_kind,
        "target_id": target_id,
        "persona_id": persona_id,
        "effective_span": span_obj,
        "canonical_priority": canonical_priority,
        "ontology_7d": dict(ontology_7d),
        "appearance_attributes": dict(appearance_attributes),
        "visual_text_conflicts": [],
    }
    if env_clock is not None:
        anchor["env_clock"] = env_clock
    return anchor
