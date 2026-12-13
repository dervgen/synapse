# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""EXIF-safe PNG loading, Lanczos-3 resampling, and NB3 aspect-ratio quantization helpers.

Internal helper module shared by :mod:`synapse.adapters.scene_layer_nb3_bridge`
to keep the main bridge module compact and strictly below the 800-LOC cap.
"""

from __future__ import annotations

import io
import math
import struct
import tempfile
from pathlib import Path

import numpy as np

from synapse.adapters.nano_banana3 import _ensure_rgba_u8
from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.io.png import PNG_MAGIC, decode_png_strict

NB3_STANDARD_ASPECT_RATIOS: tuple[tuple[str, float], ...] = (
    ("1:1", 1.0),
    ("16:9", 16.0 / 9.0),
    ("9:16", 9.0 / 16.0),
    ("4:3", 4.0 / 3.0),
    ("3:4", 3.0 / 4.0),
    ("3:2", 3.0 / 2.0),
    ("2:3", 2.0 / 3.0),
    ("5:4", 5.0 / 4.0),
    ("4:5", 4.0 / 5.0),
    ("21:9", 21.0 / 9.0),
)


def quantize_nb3_aspect_ratio(width: int, height: int) -> str:
    """Quantize arbitrary pixel dimensions to the nearest valid NB3 standard aspect ratio preset."""
    ratio = float(max(1, width)) / float(max(1, height))
    best_label, _ = min(
        NB3_STANDARD_ASPECT_RATIOS,
        key=lambda item: abs(math.log(ratio) - math.log(item[1])),
    )
    return best_label


def _extract_png_exif_chunk(raw_png: bytes, label: str) -> bytes:
    """Extract the raw ``eXIf`` chunk payload from a validated PNG byte stream."""
    if len(raw_png) < 33 or raw_png[:8] != PNG_MAGIC:
        raise ContractValidationError(
            f"Invalid PNG header while reading EXIF chunk from '{label}'.",
            agent_fix_hint="Provide a valid lossless PNG file.",
        )
    pos = 8
    while pos + 8 <= len(raw_png):
        chunk_len, chunk_type = struct.unpack(">I4s", raw_png[pos : pos + 8])
        pos += 8
        if pos + chunk_len + 4 > len(raw_png):
            break
        payload = raw_png[pos : pos + chunk_len]
        pos += chunk_len + 4
        if chunk_type == b"eXIf":
            return payload
        if chunk_type == b"IEND":
            break
    raise ContractValidationError(
        f"PNG '{label}' reported an eXIf chunk but payload could not be extracted.",
        agent_fix_hint="Re-export a valid lossless PNG with uncorrupted EXIF metadata.",
    )


def _parse_tiff_exif_orientation(exif_bytes: bytes, label: str) -> int:
    """Parse TIFF EXIF Orientation tag (``0x0112``, values 1..8); fail closed on corrupt EXIF."""
    data = exif_bytes[6:] if exif_bytes.startswith(b"Exif\x00\x00") else exif_bytes
    if len(data) < 8:
        raise ContractValidationError(
            f"Corrupt/truncated EXIF header in PNG '{label}' ({len(data)} bytes).",
            agent_fix_hint="Re-export PNG with valid EXIF orientation metadata or strip eXIf.",
        )
    endian_tag = data[:2]
    if endian_tag == b"II":
        endian = "<"
    elif endian_tag == b"MM":
        endian = ">"
    else:
        raise ContractValidationError(
            f"Invalid EXIF TIFF byte order {endian_tag!r} in PNG '{label}'.",
            agent_fix_hint="Re-export PNG with standard TIFF II/MM EXIF header.",
        )
    (magic, ifd0_offset) = struct.unpack_from(f"{endian}HI", data, 2)
    if magic != 42:
        raise ContractValidationError(
            f"Invalid EXIF TIFF magic {magic} in PNG '{label}' (expected 42).",
            agent_fix_hint="Re-export PNG with valid EXIF metadata.",
        )
    if ifd0_offset + 2 > len(data):
        raise ContractValidationError(
            f"EXIF IFD0 offset {ifd0_offset} out of bounds in PNG '{label}'.",
            agent_fix_hint="Re-export PNG with valid EXIF IFD0 table.",
        )
    (entry_count,) = struct.unpack_from(f"{endian}H", data, ifd0_offset)
    table_end = ifd0_offset + 2 + entry_count * 12
    if table_end > len(data):
        raise ContractValidationError(
            f"EXIF IFD0 entry table truncated in PNG '{label}'.",
            agent_fix_hint="Re-export PNG with complete EXIF IFD0 entries.",
        )
    for idx in range(entry_count):
        base = ifd0_offset + 2 + idx * 12
        tag, field_type, count = struct.unpack_from(f"{endian}HHI", data, base)
        if tag == 0x0112:
            if field_type != 3 or count < 1:
                raise ContractValidationError(
                    f"Malformed EXIF Orientation tag in PNG '{label}' "
                    f"(type={field_type}, count={count}).",
                    agent_fix_hint="Store EXIF Orientation as a valid SHORT (1..8).",
                )
            (orientation,) = struct.unpack_from(f"{endian}H", data, base + 8)
            if orientation < 1 or orientation > 8:
                raise ContractValidationError(
                    f"Out-of-range EXIF Orientation={orientation} in PNG '{label}' (expected 1..8).",
                    agent_fix_hint="Normalize EXIF Orientation to 1..8 before invoking NB3.",
                )
            return int(orientation)
    return 1


def _apply_exif_orientation_array(arr: np.ndarray, orientation: int) -> np.ndarray:
    """Apply standard EXIF orientation 1..8 deterministically to an ``[H, W, C]`` array."""
    if orientation == 1:
        return arr
    if orientation == 2:
        return np.ascontiguousarray(np.fliplr(arr))
    if orientation == 3:
        return np.ascontiguousarray(np.rot90(arr, 2))
    if orientation == 4:
        return np.ascontiguousarray(np.flipud(arr))
    if orientation == 5:
        return np.ascontiguousarray(np.swapaxes(arr, 0, 1))
    if orientation == 6:
        return np.ascontiguousarray(np.rot90(arr, -1))
    if orientation == 7:
        return np.ascontiguousarray(np.flipud(np.fliplr(np.swapaxes(arr, 0, 1))))
    if orientation == 8:
        return np.ascontiguousarray(np.rot90(arr, 1))
    raise ContractValidationError(
        f"Unsupported EXIF Orientation={orientation} (expected 1..8).",
        agent_fix_hint="Normalize EXIF Orientation to 1..8.",
    )


def _load_exif_normalized_png(
    path: Path,
    *,
    role_label: str,
    allow_grayscale: bool,
    as_rgba: bool,
) -> np.ndarray:
    """Strictly verify PNG and apply EXIF orientation symmetrically with zero silent error swallow."""
    if not path.is_file():
        raise AssetNotFoundError(
            f"{role_label} PNG not found: {path}",
            agent_fix_hint=f"Provide an existing lossless PNG path for {role_label}.",
        )
    decoded = decode_png_strict(
        path,
        enforce_min_resolution=False,
        allow_grayscale=allow_grayscale,
    )
    if decoded.has_exif:
        raw_bytes = path.read_bytes()
        try:
            from PIL import Image, ImageOps  # type: ignore[import-not-found,unused-ignore]
        except ImportError:
            exif_payload = _extract_png_exif_chunk(raw_bytes, path.name)
            orientation = _parse_tiff_exif_orientation(exif_payload, path.name)
            pixels = _ensure_rgba_u8(decoded.pixels) if as_rgba else decoded.pixels[..., :1]
            return _apply_exif_orientation_array(pixels, orientation)

        try:
            with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                transposed = ImageOps.exif_transpose(pil_img)
                if as_rgba:
                    return np.asarray(transposed.convert("RGBA"), dtype=np.uint8)
                if transposed.mode in ("L", "1"):
                    return np.asarray(transposed.convert("L"), dtype=np.uint8)[:, :, None]
                return np.asarray(transposed.convert("RGBA"), dtype=np.uint8)[..., :1]
        except Exception as exc:
            raise ContractValidationError(
                f"Failed to EXIF-transpose {role_label} PNG '{path.name}': {exc}",
                agent_fix_hint="Re-export a valid lossless PNG with uncorrupted EXIF metadata.",
            ) from exc

    if as_rgba:
        return _ensure_rgba_u8(decoded.pixels)
    return decoded.pixels[..., :1].astype(np.uint8, copy=False)


def load_exif_normalized_rgba(path: Path) -> np.ndarray:
    """Strictly verify PNG and return an EXIF-oriented ``[H, W, 4]`` uint8 RGBA array."""
    return _load_exif_normalized_png(
        path,
        role_label="Target layer",
        allow_grayscale=False,
        as_rgba=True,
    )


def load_exif_normalized_mask(path: Path) -> np.ndarray:
    """Strictly verify mask PNG and return an EXIF-oriented ``[H, W, 1]`` uint8 mask array."""
    return _load_exif_normalized_png(
        path,
        role_label="Cryptomatte mask",
        allow_grayscale=True,
        as_rgba=False,
    )


def decode_png_bytes_to_rgba(png_bytes: bytes) -> np.ndarray:
    """Decode lossless PNG bytes strictly and promote to ``[H, W, 4]`` uint8 RGBA."""
    with tempfile.TemporaryDirectory(prefix="synapse_scene_nb3_dec_") as tmpdir:
        tmp_path = Path(tmpdir) / "image.png"
        tmp_path.write_bytes(png_bytes)
        dec = decode_png_strict(tmp_path, enforce_min_resolution=False)
    return _ensure_rgba_u8(dec.pixels)


def _lanczos3_resample_axis(
    arr: np.ndarray,
    dst_len: int,
    *,
    axis: int,
) -> np.ndarray:
    """Fast banded 1D Lanczos-3 resampling along ``axis`` (0=height, 1=width) in O(N * taps)."""
    src_len = arr.shape[axis]
    if src_len == dst_len:
        return arr
    a = 3.0
    scale = float(src_len) / float(dst_len)
    filter_scale = max(1.0, scale)
    radius = math.ceil(a * filter_scale)
    centers = (np.arange(dst_len, dtype=np.float64) + 0.5) * scale - 0.5
    base_idx = np.floor(centers).astype(np.int64)
    offsets = np.arange(-radius, radius + 1, dtype=np.int64)  # [T]
    tap_coords = base_idx[:, None] + offsets[None, :]  # [dst_len, T]
    dist = (tap_coords.astype(np.float64) - centers[:, None]) / filter_scale
    valid = (np.abs(dist) < a) & (tap_coords >= 0) & (tap_coords < src_len)
    weights = np.where(valid, np.sinc(dist) * np.sinc(dist / a), 0.0)
    row_sums = np.sum(weights, axis=1, keepdims=True)
    safe_sums = np.where(np.abs(row_sums) > 1e-12, row_sums, 1.0)
    weights = weights / safe_sums
    clamped_idx = np.clip(tap_coords, 0, src_len - 1)

    if axis == 0:
        out = np.zeros((dst_len, arr.shape[1], arr.shape[2]), dtype=np.float64)
        for t in range(offsets.shape[0]):
            w_t = weights[:, t][:, None, None]
            out += arr[clamped_idx[:, t], :, :] * w_t
        return out
    out = np.zeros((arr.shape[0], dst_len, arr.shape[2]), dtype=np.float64)
    for t in range(offsets.shape[0]):
        w_t = weights[:, t][None, :, None]
        out += arr[:, clamped_idx[:, t], :] * w_t
    return out


def resize_rgba_lanczos(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Resize an RGBA uint8 array with ``PIL.Image.Resampling.LANCZOS`` (or pure-NumPy Lanczos-3)."""
    rgba = _ensure_rgba_u8(arr)
    src_h, src_w = rgba.shape[:2]
    if (src_h, src_w) == (target_h, target_w):
        return rgba
    try:
        from PIL import Image  # type: ignore[import-not-found,unused-ignore]

        pil_img = Image.fromarray(rgba, mode="RGBA")
        resized = pil_img.resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
        return np.asarray(resized, dtype=np.uint8)
    except ImportError:
        img_f = rgba.astype(np.float64)
        tmp = _lanczos3_resample_axis(img_f, target_h, axis=0)
        out = _lanczos3_resample_axis(tmp, target_w, axis=1)
        return np.clip(np.round(out), 0.0, 255.0).astype(np.uint8)


def resize_mask_nearest(mask_bool: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Deterministic nearest-neighbor resize strictly for binary boolean Cryptomatte masks."""
    src_h, src_w = mask_bool.shape[:2]
    if (src_h, src_w) == (target_h, target_w):
        return mask_bool
    y_idx = np.clip(
        np.floor((np.arange(target_h, dtype=np.float64) + 0.5) * (src_h / target_h)).astype(
            np.int64
        ),
        0,
        src_h - 1,
    )
    x_idx = np.clip(
        np.floor((np.arange(target_w, dtype=np.float64) + 0.5) * (src_w / target_w)).astype(
            np.int64
        ),
        0,
        src_w - 1,
    )
    return np.asarray(mask_bool[np.ix_(y_idx, x_idx)], dtype=bool)


def alpha_composite_back_to_front(layers_rgba: list[np.ndarray]) -> np.ndarray:
    """Alpha-composite depth-ordered ``[H, W, 4]`` RGBA layers back-to-front (Porter-Duff Over)."""
    h, w = layers_rgba[0].shape[:2]
    acc_rgb = np.zeros((h, w, 3), dtype=np.float64)
    acc_a = np.zeros((h, w, 1), dtype=np.float64)
    for layer in layers_rgba:
        aligned = resize_rgba_lanczos(layer, h, w) if layer.shape[:2] != (h, w) else layer
        src_rgb = aligned[..., :3].astype(np.float64) / 255.0
        src_a = aligned[..., 3:4].astype(np.float64) / 255.0
        inv_src_a = 1.0 - src_a
        out_a = src_a + acc_a * inv_src_a
        numer = src_rgb * src_a + acc_rgb * acc_a * inv_src_a
        acc_rgb = np.where(out_a > 1e-8, numer / np.maximum(out_a, 1e-8), 0.0)
        acc_a = out_a
    out_rgba = np.concatenate(
        [
            np.clip(np.round(acc_rgb * 255.0), 0, 255),
            np.clip(np.round(acc_a * 255.0), 0, 255),
        ],
        axis=-1,
    )
    return out_rgba.astype(np.uint8)
