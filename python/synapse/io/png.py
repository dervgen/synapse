"""Pure-stdlib strict PNG encoder & 5-filter decoder (SYN-RFC-0076 / F-06 split).

Extracted from :mod:`synapse.bench.web_data_ingest` to keep both modules strictly
within the ``<= 600`` LOC budget while preserving zero Pillow/cv2 core dependency.
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from synapse.errors import AssetNotFoundError, ContractValidationError

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

RESOLUTION_TIER_MIN_PX: dict[str, int] = {
    "2k": 1536,
    "4k": 3072,
}


_MAX_TEXT_CHUNK_DECOMPRESS_BYTES = 65_536

_PROVENANCE_CHUNK_TYPES: frozenset[bytes] = frozenset({b"eXIf", b"c2pa", b"jumb"})

_PROVENANCE_TEXT_TOKENS: tuple[str, ...] = (
    "c2pa",
    "synthid",
    "trainedalgorithmicmedia",
    "digitalsourcetype",
    "digital_source_type",
    "gemini",
    "nano banana",
    "xml:com.adobe.xmp",
)


@dataclass(frozen=True)
class DecodedPngImage:
    """Strictly verified PNG metadata and decoded uint8/uint16 pixel array."""

    width: int
    height: int
    bit_depth: int
    color_type: int
    pixels: np.ndarray  # [H, W, 3|4] uint8 (16-bit scaled to uint8 for perceptual metrics)
    sha256: str
    ancillary_chunks: tuple[str, ...] = ()
    text_chunks: dict[str, str] = field(default_factory=dict)
    has_exif: bool = False
    has_c2pa_or_provenance_hint: bool = False


def _bounded_zlib_inflate(
    payload: bytes, max_bytes: int = _MAX_TEXT_CHUNK_DECOMPRESS_BYTES
) -> bytes:
    """Safely inflate compressed PNG text chunks under an explicit memory cap."""
    decomp = zlib.decompressobj()
    out = decomp.decompress(payload, max_bytes + 1)
    if len(out) > max_bytes or decomp.unconsumed_tail:
        return out[:max_bytes]
    return out + decomp.flush()


def _parse_ancillary_text_chunk(chunk_type: bytes, chunk_data: bytes) -> tuple[str, str] | None:
    """Best-effort parser for PNG ``tEXt``, ``zTXt``, and ``iTXt`` metadata chunks."""
    if chunk_type == b"tEXt":
        sep = chunk_data.find(b"\x00")
        if sep <= 0:
            return None
        key = chunk_data[:sep].decode("latin-1", errors="replace").strip()
        val = chunk_data[sep + 1 :].decode("latin-1", errors="replace")
        return (key, val) if key else None
    if chunk_type == b"zTXt":
        sep = chunk_data.find(b"\x00")
        if sep <= 0 or sep + 2 > len(chunk_data):
            return None
        key = chunk_data[:sep].decode("latin-1", errors="replace").strip()
        comp_method = chunk_data[sep + 1]
        if comp_method != 0:
            return None
        try:
            raw_val = _bounded_zlib_inflate(chunk_data[sep + 2 :])
        except zlib.error:
            return None
        return (key, raw_val.decode("latin-1", errors="replace")) if key else None
    if chunk_type == b"iTXt":
        sep = chunk_data.find(b"\x00")
        if sep <= 0 or sep + 3 > len(chunk_data):
            return None
        key = chunk_data[:sep].decode("latin-1", errors="replace").strip()
        comp_flag = chunk_data[sep + 1]
        comp_method = chunk_data[sep + 2]
        rest = chunk_data[sep + 3 :]
        lang_sep = rest.find(b"\x00")
        if lang_sep < 0:
            return None
        rest = rest[lang_sep + 1 :]
        trans_sep = rest.find(b"\x00")
        if trans_sep < 0:
            return None
        text_bytes = rest[trans_sep + 1 :]
        if comp_flag == 1:
            if comp_method != 0:
                return None
            try:
                text_bytes = _bounded_zlib_inflate(text_bytes)
            except zlib.error:
                return None
        return (key, text_bytes.decode("utf-8", errors="replace")) if key else None
    return None


def _has_provenance_signal(
    seen_types: set[bytes],
    text_chunks: Mapping[str, str],
) -> bool:
    if seen_types & _PROVENANCE_CHUNK_TYPES:
        return True
    for key, val in text_chunks.items():
        haystack = f"{key} {val[:256]}".lower()
        if any(tok in haystack for tok in _PROVENANCE_TEXT_TOKENS):
            return True
    return False


def encode_png_stdlib(
    image: np.ndarray,
    *,
    text_chunks: Mapping[str, str] | None = None,
) -> bytes:
    """Encode an ``[H, W]`` (gray), ``[H, W, 3]`` (RGB), or ``[H, W, 4]`` (RGBA) uint8 array as valid PNG bytes."""
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim == 2:
        h, w = arr.shape
        color_type = 0
        row_arr = arr
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        h, w = arr.shape[:2]
        color_type = 0
        row_arr = arr[:, :, 0]
    elif arr.ndim == 3 and arr.shape[-1] in (3, 4):
        h, w, ch = arr.shape
        color_type = 2 if ch == 3 else 6
        row_arr = arr
    else:
        raise ContractValidationError(
            f"encode_png_stdlib expects [H, W] or [H, W, 1|3|4] uint8 array, got {arr.shape}.",
            agent_fix_hint="Pass a grayscale, RGB, or RGBA uint8 array.",
        )

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        raw = ctype + data
        return struct.pack(">I", len(data)) + raw + struct.pack(">I", zlib.crc32(raw) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    extra_chunks = b""
    if text_chunks:
        for k, v in sorted(text_chunks.items()):
            key_b = str(k).encode("latin-1", errors="ignore")[:79]
            if not key_b:
                continue
            val_b = str(v).encode("latin-1", errors="replace")
            extra_chunks += _chunk(b"tEXt", key_b + b"\x00" + val_b)
    rows = [b"\x00" + row_arr[y].tobytes() for y in range(h)]
    compressed = zlib.compress(b"".join(rows), level=6)
    return (
        PNG_MAGIC
        + _chunk(b"IHDR", ihdr)
        + extra_chunks
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )


def write_png_stdlib(path: str | Path, image: np.ndarray) -> Path:
    """Encode *image* via :func:`encode_png_stdlib` and write it to *path*."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(encode_png_stdlib(image))
    return dest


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


def _unfilter_scanlines(
    raw_bytes: bytes,
    *,
    width: int,
    height: int,
    bpp: int,
    stride: int,
) -> bytearray:
    """Reconstruct raw pixel bytes across all 5 standard PNG row filter types."""
    expected_len = height * (1 + stride)
    if len(raw_bytes) < expected_len:
        raise ContractValidationError(
            f"Truncated PNG IDAT payload: got {len(raw_bytes)} bytes, expected {expected_len}.",
            agent_fix_hint="Re-export the PNG file completely without truncation.",
        )
    out = bytearray(height * stride)
    pos = 0
    for y in range(height):
        ftype = raw_bytes[pos]
        pos += 1
        row_in = raw_bytes[pos : pos + stride]
        pos += stride
        row_out_start = y * stride
        prev_out_start = (y - 1) * stride

        if ftype == 0:  # None
            out[row_out_start : row_out_start + stride] = row_in
        elif ftype == 1:  # Sub
            for x in range(stride):
                left = out[row_out_start + x - bpp] if x >= bpp else 0
                out[row_out_start + x] = (row_in[x] + left) & 0xFF
        elif ftype == 2:  # Up
            if y == 0:
                out[row_out_start : row_out_start + stride] = row_in
            else:
                for x in range(stride):
                    out[row_out_start + x] = (row_in[x] + out[prev_out_start + x]) & 0xFF
        elif ftype == 3:  # Average
            for x in range(stride):
                left = out[row_out_start + x - bpp] if x >= bpp else 0
                up = out[prev_out_start + x] if y > 0 else 0
                out[row_out_start + x] = (row_in[x] + ((left + up) >> 1)) & 0xFF
        elif ftype == 4:  # Paeth
            for x in range(stride):
                left = out[row_out_start + x - bpp] if x >= bpp else 0
                up = out[prev_out_start + x] if y > 0 else 0
                up_left = out[prev_out_start + x - bpp] if (y > 0 and x >= bpp) else 0
                out[row_out_start + x] = (row_in[x] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise ContractValidationError(
                f"Unsupported PNG row filter type {ftype} at row {y}.",
                agent_fix_hint="Export standard non-corrupted PNG (filter types 0..4).",
            )
    return out


def decode_png_strict(
    path: Path,
    *,
    resolution_tier: Literal["2k", "4k"] | None = None,
    enforce_min_resolution: bool = True,
    force_stdlib: bool = False,
    allow_grayscale: bool = False,
) -> DecodedPngImage:
    """Strictly verify and decode an 8/16-bit RGB/RGBA (or optional grayscale) PNG without Pillow/cv2.

    Always checks the 8-byte PNG magic signature, chunk CRC32 checksums, ``IHDR``
    fields (``bit_depth in {8, 16}``, ``color_type in {2, 6}`` or ``{0, 2, 6}`` when
    ``allow_grayscale=True``, ``interlace == 0``), and resolution tier threshold.
    """
    png_path = Path(path)
    if not png_path.is_file():
        raise AssetNotFoundError(
            f"PNG image file not found: {png_path}",
            agent_fix_hint="Verify paired_files paths in sample_meta.json exist on disk.",
        )

    raw = png_path.read_bytes()
    sha256_hex = hashlib.sha256(raw).hexdigest()
    if len(raw) < 33 or raw[:8] != PNG_MAGIC:
        raise ContractValidationError(
            f"Invalid PNG magic header in '{png_path.name}' (possibly renamed JPEG/WebP).",
            agent_fix_hint="Download native lossless PNG (not renamed JPEG/WebP) from AI Studio.",
        )

    pos = 8
    ihdr_parsed: tuple[int, int, int, int, int, int, int] | None = None
    idat_chunks: list[bytes] = []
    ancillary_order: list[str] = []
    ancillary_seen_bytes: set[bytes] = set()
    text_chunks: dict[str, str] = {}
    seen_iend = False

    while pos + 8 <= len(raw):
        chunk_len, chunk_type = struct.unpack(">I4s", raw[pos : pos + 8])
        pos += 8
        if pos + chunk_len + 4 > len(raw):
            raise ContractValidationError(
                f"Truncated PNG chunk {chunk_type!r} in '{png_path.name}'.",
                agent_fix_hint="Re-download the PNG file; chunk data is truncated.",
            )
        chunk_data = raw[pos : pos + chunk_len]
        pos += chunk_len
        (crc_expected,) = struct.unpack(">I", raw[pos : pos + 4])
        pos += 4
        crc_actual = zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
        if crc_actual != crc_expected:
            raise ContractValidationError(
                f"PNG CRC mismatch in chunk {chunk_type!r} of '{png_path.name}'.",
                agent_fix_hint="Re-export uncorrupted PNG file.",
            )

        if chunk_type == b"IHDR":
            if chunk_len != 13:
                raise ContractValidationError(
                    f"Malformed IHDR chunk length ({chunk_len}) in '{png_path.name}'.",
                    agent_fix_hint="Export a valid standard PNG image.",
                )
            ihdr_parsed = struct.unpack(">IIBBBBB", chunk_data)
        elif chunk_type == b"IDAT":
            idat_chunks.append(chunk_data)
        elif chunk_type == b"IEND":
            seen_iend = True
            break
        else:
            ctype_name = chunk_type.decode("ascii", errors="replace")
            if chunk_type not in ancillary_seen_bytes:
                ancillary_seen_bytes.add(chunk_type)
                ancillary_order.append(ctype_name)
            if chunk_type in (b"tEXt", b"zTXt", b"iTXt"):
                parsed_kv = _parse_ancillary_text_chunk(chunk_type, chunk_data)
                if parsed_kv is not None:
                    text_chunks[parsed_kv[0]] = parsed_kv[1]

    if ihdr_parsed is None or not seen_iend or not idat_chunks:
        raise ContractValidationError(
            f"Incomplete PNG structure in '{png_path.name}' (missing IHDR/IDAT/IEND).",
            agent_fix_hint="Re-export a complete PNG file.",
        )

    width, height, bit_depth, color_type, compression, filter_method, interlace = ihdr_parsed
    if width <= 0 or height <= 0:
        raise ContractValidationError(
            f"Invalid PNG dimensions {width}x{height} in '{png_path.name}'.",
            agent_fix_hint="Export non-empty PNG dimensions.",
        )
    if bit_depth not in (8, 16):
        raise ContractValidationError(
            f"Unsupported PNG bit_depth={bit_depth} in '{png_path.name}' (expected 8 or 16).",
            agent_fix_hint="Export 8-bit or 16-bit RGB/RGBA PNG.",
        )
    allowed_color_types = (0, 2, 6) if allow_grayscale else (2, 6)
    if color_type not in allowed_color_types:
        expected_desc = "0=Gray, 2=RGB, or 6=RGBA" if allow_grayscale else "2=RGB or 6=RGBA"
        raise ContractValidationError(
            f"Unsupported PNG color_type={color_type} in '{png_path.name}' (expected {expected_desc}).",
            agent_fix_hint=f"Export {expected_desc} PNG.",
        )
    if compression != 0 or filter_method != 0 or interlace != 0:
        raise ContractValidationError(
            f"Unsupported PNG encoding flags (interlace={interlace}) in '{png_path.name}'.",
            agent_fix_hint="Export non-interlaced standard PNG.",
        )

    if enforce_min_resolution and resolution_tier is not None:
        min_req = RESOLUTION_TIER_MIN_PX[resolution_tier]
        if min(width, height) < min_req:
            raise ContractValidationError(
                f"NEG-WEB03 resolution failure in '{png_path.name}': {width}x{height} < "
                f"{min_req}px required for tier '{resolution_tier}'.",
                agent_fix_hint=(
                    f"Download native {resolution_tier.upper()} PNG (min side >= {min_req}px) "
                    "instead of a chat preview thumbnail."
                ),
            )

    channels = 1 if color_type == 0 else (3 if color_type == 2 else 4)
    pixels: np.ndarray | None = None
    if not force_stdlib:
        try:
            import io

            from PIL import Image  # type: ignore[import-not-found,unused-ignore]

            with Image.open(io.BytesIO(raw)) as pil_img:
                if channels == 1:
                    pixels = np.asarray(pil_img.convert("L"), dtype=np.uint8)[:, :, None]
                else:
                    mode = "RGBA" if channels == 4 else "RGB"
                    pixels = np.asarray(pil_img.convert(mode), dtype=np.uint8)
        except Exception:
            pixels = None

    if pixels is None:
        bytes_per_sample = bit_depth // 8
        bpp = channels * bytes_per_sample
        stride = width * bpp
        max_inflated = (stride + 1) * height + 4096
        try:
            decomp = zlib.decompressobj()
            decompressed = decomp.decompress(b"".join(idat_chunks), max_inflated + 1)
            if len(decompressed) > max_inflated or decomp.unconsumed_tail:
                raise ContractValidationError(
                    f"PNG '{png_path.name}' inflated payload exceeds expected bound ({max_inflated} bytes).",
                    agent_fix_hint="Reject malformed or zip-bomb PNG streams.",
                )
            decompressed += decomp.flush()
        except zlib.error as exc:
            raise ContractValidationError(
                f"Corrupt zlib stream in PNG '{png_path.name}': {exc}",
                agent_fix_hint="Re-download or re-export uncorrupted PNG.",
            ) from exc
        unfiltered = _unfilter_scanlines(
            decompressed,
            width=width,
            height=height,
            bpp=bpp,
            stride=stride,
        )
        if bit_depth == 8:
            pixels = np.frombuffer(unfiltered, dtype=np.uint8).reshape(height, width, channels)
        else:
            u16 = np.frombuffer(unfiltered, dtype=">u2").reshape(height, width, channels)
            pixels = (u16 >> 8).astype(np.uint8)

    return DecodedPngImage(
        width=width,
        height=height,
        bit_depth=bit_depth,
        color_type=color_type,
        pixels=pixels,
        sha256=sha256_hex,
        ancillary_chunks=tuple(ancillary_order),
        text_chunks=text_chunks,
        has_exif=b"eXIf" in ancillary_seen_bytes,
        has_c2pa_or_provenance_hint=_has_provenance_signal(ancillary_seen_bytes, text_chunks),
    )


__all__ = [
    "PNG_MAGIC",
    "RESOLUTION_TIER_MIN_PX",
    "DecodedPngImage",
    "decode_png_strict",
    "encode_png_stdlib",
]
