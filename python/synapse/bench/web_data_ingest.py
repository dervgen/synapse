"""Nano Banana 3 / Web synthetic evaluation asset ingestion &体检 gate (SYN-RFC-0076 / PR-EV06A).

Tier-3 ``synapse.bench`` module (zero imports from ``synapse.training``,
``synapse.rsi``, or ``synapse.rl``) enforcing:
- ``NEG-WEB01``: Hard ban on routing ``ai_generated_web`` into ``track_b_real_capture``
  or marking ``training_allowed=True`` (ExitCode 10).
- ``NEG-WEB03``: Pure-stdlib PNG magic/CRC/IHDR/5-filter decoder (zero Pillow/cv2
  core dependency) with resolution tier gate (``2k >= 1536``, ``4k >= 3072``) and
  zero-false-positive fake-Alpha checkerboard detector (0% FP on solid ``#808080``
  / ``#181818`` studio backdrops).
- ``NEG-WEB04`` / ``NEG-EV04``: Dual-space ``image_perceptual_2d`` ``SimHash64``
  decontamination (`dist < 6` raises ``RewardHackingError``, ExitCode 60).
"""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError, field_validator

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.models.decontam import (
    DecontamLock,
    DecontamLockEntry,
    assert_no_decontam_collision,
    compute_image_simhash64,
    load_decontam_lock,
    save_decontam_lock,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
WEB_NB3_LOCK_BENCHMARK = "web-nb3-v1"

RESOLUTION_TIER_MIN_PX: dict[str, int] = {
    "2k": 1536,
    "4k": 3072,
}

FORBIDDEN_TARGET_BENCHMARKS: frozenset[str] = frozenset(
    {
        "track_b_real_capture",
        "face_tex_track_b_real_capture",
        "real_capture_track_b",
    }
)


class WebSynthSampleV1(BaseModel):
    """Canonical Sidecar contract for Web-generated evaluation assets (``web_synth_sample.v1``)."""

    schema_version: Literal["web_synth_sample.v1"] = "web_synth_sample.v1"
    sample_id: str = Field(..., min_length=1)
    target_benchmark: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    source_provenance: Literal["ai_generated_web"] = "ai_generated_web"
    generator_model: str = Field(default="nano_banana_3_web", min_length=1)
    generator_ui: str = Field(default="google_ai_studio_web", min_length=1)
    is_synthetic_web: Literal[True] = True
    eval_allowed: Literal[True] = True
    training_allowed: Literal[False] = False
    commercial_eval_allowed: bool = True
    resolution_tier: Literal["2k", "4k"] = "2k"
    has_alpha: bool = False
    holdout_protocol: str = Field(default="cross_light_pair_and_holdout_cv_15deg", min_length=1)
    paired_files: dict[str, str] = Field(..., min_length=1)

    @field_validator("target_benchmark")
    @classmethod
    def _reject_real_capture_spoof(cls, value: str) -> str:
        norm = value.strip().lower()
        if norm in FORBIDDEN_TARGET_BENCHMARKS or "track_b_real" in norm:
            raise ValueError(
                f"NEG-WEB01 violation: ai_generated_web sample cannot target {value!r}."
            )
        return value.strip()


@dataclass(frozen=True)
class DecodedPngImage:
    """Strictly verified PNG metadata and decoded uint8/uint16 pixel array."""

    width: int
    height: int
    bit_depth: int
    color_type: int
    pixels: np.ndarray  # [H, W, 3|4] uint8 (16-bit scaled to uint8 for perceptual metrics)
    sha256: str


@dataclass(frozen=True)
class CheckerboardCheckResult:
    """Structured result of fake-Alpha checkerboard inspection."""

    passed: bool
    reason: str
    transparent_ratio: float
    checkerboard_block_px: int | None = None
    checkerboard_score: float = 0.0


def encode_png_stdlib(image: np.ndarray) -> bytes:
    """Encode an ``[H, W, 3]`` (RGB) or ``[H, W, 4]`` (RGBA) uint8 array as valid PNG bytes."""
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ContractValidationError(
            f"encode_png_stdlib expects [H, W, 3|4] uint8 array, got {arr.shape}.",
            agent_fix_hint="Pass an RGB or RGBA uint8 array.",
        )
    h, w, ch = arr.shape
    color_type = 2 if ch == 3 else 6

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        raw = ctype + data
        return struct.pack(">I", len(data)) + raw + struct.pack(">I", zlib.crc32(raw) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    rows = [b"\x00" + arr[y].tobytes() for y in range(h)]
    compressed = zlib.compress(b"".join(rows), level=6)
    return PNG_MAGIC + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", compressed) + _chunk(b"IEND", b"")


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
) -> DecodedPngImage:
    """Strictly verify and decode an 8/16-bit RGB/RGBA PNG without requiring Pillow/cv2.

    Always checks the 8-byte PNG magic signature, chunk CRC32 checksums, ``IHDR``
    fields (``bit_depth in {8, 16}``, ``color_type in {2, 6}``, ``interlace == 0``),
    and resolution tier threshold before returning pixel data.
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
    if color_type not in (2, 6):
        raise ContractValidationError(
            f"Unsupported PNG color_type={color_type} in '{png_path.name}' (expected 2=RGB or 6=RGBA).",
            agent_fix_hint="Export RGB (color_type=2) or RGBA (color_type=6) PNG.",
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

    channels = 3 if color_type == 2 else 4
    pixels: np.ndarray | None = None
    if not force_stdlib:
        try:
            import io

            from PIL import Image  # type: ignore[import-not-found,unused-ignore]

            with Image.open(io.BytesIO(raw)) as pil_img:
                mode = "RGBA" if channels == 4 else "RGB"
                pixels = np.asarray(pil_img.convert(mode), dtype=np.uint8)
        except Exception:
            pixels = None

    if pixels is None:
        try:
            decompressed = zlib.decompress(b"".join(idat_chunks))
        except zlib.error as exc:
            raise ContractValidationError(
                f"Corrupt zlib stream in PNG '{png_path.name}': {exc}",
                agent_fix_hint="Re-download or re-export uncorrupted PNG.",
            ) from exc
        bytes_per_sample = bit_depth // 8
        bpp = channels * bytes_per_sample
        stride = width * bpp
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
    )


def _detect_periodic_grey_checkerboard(rgb_u8: np.ndarray) -> tuple[bool, int | None, float]:
    """Detect periodic low-saturation dual-grey checkerboard in the outer 8% border band."""
    h, w, _ = rgb_u8.shape
    border = max(8, round(min(h, w) * 0.08))
    rgb = rgb_u8.astype(np.int16)
    sat = np.max(rgb, axis=-1) - np.min(rgb, axis=-1)
    lum = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float64)

    # Extract top & bottom outer strips (avoid touching centered foreground)
    strips_sat = [sat[:border, :], sat[max(0, h - border) :, :]]
    strips_lum = [lum[:border, :], lum[max(0, h - border) :, :]]

    best_score = 0.0
    best_block: int | None = None
    for block in (4, 8, 12, 16, 24, 32):
        if w < 3 * block:
            continue
        hits = 0
        total = 0
        for s_strip, l_strip in zip(strips_sat, strips_lum, strict=True):
            low_sat = s_strip <= 14
            if l_strip.shape[1] < 2 * block + 1:
                continue
            valid = low_sat[:, : -2 * block] & low_sat[:, block:-block] & low_sat[:, 2 * block :]
            total += int(low_sat[:, : -2 * block].size)
            if not np.any(valid):
                continue
            diff_b = np.abs(l_strip[:, : -2 * block] - l_strip[:, block:-block])
            diff_2b = np.abs(l_strip[:, : -2 * block] - l_strip[:, 2 * block :])
            match = valid & (diff_b >= 20.0) & (diff_2b <= 6.0)
            hits += int(np.sum(match))
        if total > 0:
            score = float(hits) / float(total)
            if score > best_score:
                best_score = score
                best_block = block

    return (best_score >= 0.45), best_block, round(best_score, 4)


def detect_fake_alpha_checkerboard(
    rgba_or_rgb: np.ndarray,
    *,
    require_alpha: bool,
) -> CheckerboardCheckResult:
    """Zero-FP fake-Alpha checkerboard guard (RV-469-10 / NEG-WEB03).

    - When ``require_alpha=False`` (e.g. solid ``#808080`` / ``#181818`` studio backdrops),
      passes unconditionally with 0% false positives.
    - When ``require_alpha=True``, verifies true RGBA alpha channel with >= 5% transparent
      background pixels AND rejects periodic dual-grey checkerboard screenshot artifacts
      with ``ContractValidationError (ExitCode 10)``.
    """
    arr = np.asarray(rgba_or_rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ContractValidationError(
            f"Expected [H, W, 3|4] uint8 image for checkerboard check, got {arr.shape}.",
            agent_fix_hint="Pass decoded RGB or RGBA uint8 pixel array.",
        )
    if not require_alpha:
        return CheckerboardCheckResult(
            passed=True,
            reason="alpha_not_required_studio_backdrop",
            transparent_ratio=0.0,
        )

    is_cb, cb_block, cb_score = _detect_periodic_grey_checkerboard(arr[..., :3])
    if is_cb:
        raise ContractValidationError(
            f"NEG-WEB03 fake alpha checkerboard detected (block={cb_block}px, score={cb_score:.2f}).",
            agent_fix_hint=(
                "Export a real RGBA PNG with native transparent alpha channel instead of a "
                "baked grey-and-white checkerboard screenshot."
            ),
            details={"block_px": cb_block, "checkerboard_score": cb_score},
        )

    if arr.shape[-1] != 4:
        raise ContractValidationError(
            "NEG-WEB03 alpha required (has_alpha=True), but PNG has only 3 RGB channels.",
            agent_fix_hint="Export RGBA PNG (color_type=6) with true transparent alpha.",
        )

    alpha = arr[..., 3]
    trans_ratio = float(np.mean(alpha < 16))
    if int(np.min(alpha)) >= 250 or trans_ratio < 0.05:
        raise ContractValidationError(
            f"NEG-WEB03 RGBA image has no meaningful transparent background "
            f"(min_alpha={int(np.min(alpha))}, transparent_ratio={trans_ratio:.4f} < 0.05).",
            agent_fix_hint="Ensure background pixels are genuinely transparent (alpha == 0).",
            details={"min_alpha": int(np.min(alpha)), "transparent_ratio": trans_ratio},
        )

    return CheckerboardCheckResult(
        passed=True,
        reason="native_rgba_verified",
        transparent_ratio=round(trans_ratio, 6),
        checkerboard_block_px=cb_block,
        checkerboard_score=cb_score,
    )


def ingest_web_eval_staging(
    staging_dir: Path,
    *,
    lock_path: Path | None = None,
    out_manifest: Path | None = None,
    write_lock: bool = False,
    enforce_min_resolution: bool = True,
    force_stdlib_png: bool = False,
) -> dict[str, Any]:
    """Audit and ingest a staged Nano Banana 3 Web evaluation batch."""
    root = Path(staging_dir)
    if not root.is_dir():
        raise AssetNotFoundError(
            f"Staging directory not found: {root}",
            agent_fix_hint="Provide an existing staging directory containing sample_meta.json files.",
        )

    meta_files = sorted(root.rglob("sample_meta.json"))
    if not meta_files:
        raise AssetNotFoundError(
            f"No sample_meta.json sidecar files found under {root}.",
            agent_fix_hint="Place web_synth_sample.v1 sample_meta.json files under staging_dir.",
        )

    lock: DecontamLock | None = None
    if lock_path is not None:
        lp = Path(lock_path)
        if not lp.is_file():
            raise AssetNotFoundError(
                f"Decontamination lock file not found: {lp}",
                agent_fix_hint="Pass a valid decontam_simhash.lock.json path.",
            )
        lock = load_decontam_lock(lp)

    ingested_samples: list[dict[str, Any]] = []
    new_lock_entries: list[DecontamLockEntry] = []

    for meta_path in meta_files:
        try:
            raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ContractValidationError(
                f"Failed to parse sidecar JSON '{meta_path}': {exc}",
                agent_fix_hint="Fix JSON syntax in sample_meta.json.",
            ) from exc

        try:
            sample = WebSynthSampleV1.model_validate(raw_meta)
        except ValidationError as exc:
            raise ContractValidationError(
                f"Invalid web_synth_sample.v1 sidecar '{meta_path}': {exc}",
                agent_fix_hint=(
                    "Ensure source_provenance='ai_generated_web', is_synthetic_web=true, "
                    "eval_allowed=true, training_allowed=false, and target_benchmark != track_b_real_capture."
                ),
            ) from exc

        file_records: dict[str, dict[str, Any]] = {}
        for role, rel_name in sorted(sample.paired_files.items()):
            img_path = meta_path.parent / rel_name
            decoded = decode_png_strict(
                img_path,
                resolution_tier=sample.resolution_tier,
                enforce_min_resolution=enforce_min_resolution,
                force_stdlib=force_stdlib_png,
            )
            cb_res = detect_fake_alpha_checkerboard(
                decoded.pixels,
                require_alpha=sample.has_alpha,
            )
            simhash64 = compute_image_simhash64(decoded.pixels)
            task_key = f"{sample.sample_id}:{role}"

            if lock is not None:
                assert_no_decontam_collision(
                    lock,
                    simhash64=simhash64,
                    sha256=decoded.sha256,
                    hash_space="image_perceptual_2d",
                    candidate_id=task_key,
                )

            file_records[role] = {
                "relpath": str(img_path.relative_to(root)).replace("\\", "/"),
                "width": decoded.width,
                "height": decoded.height,
                "color_type": decoded.color_type,
                "sha256": decoded.sha256,
                "simhash64": simhash64,
                "hash_space": "image_perceptual_2d",
                "transparent_ratio": cb_res.transparent_ratio,
            }
            new_lock_entries.append(
                DecontamLockEntry(
                    benchmark=WEB_NB3_LOCK_BENCHMARK,
                    task_id=task_key,
                    sha256=decoded.sha256,
                    geometry_simhash64=simhash64,
                    hash_space="image_perceptual_2d",
                )
            )

        ingested_samples.append(
            {
                **sample.model_dump(),
                "files": file_records,
            }
        )

    if write_lock and lock is not None and lock_path is not None:
        if WEB_NB3_LOCK_BENCHMARK not in lock.locked_benchmarks:
            lock.locked_benchmarks.append(WEB_NB3_LOCK_BENCHMARK)
        existing_keys = {(e.benchmark, e.task_id) for e in lock.entries}
        for entry in new_lock_entries:
            if (entry.benchmark, entry.task_id) not in existing_keys:
                lock.entries.append(entry)
                existing_keys.add((entry.benchmark, entry.task_id))
        save_decontam_lock(lock, Path(lock_path))

    manifest_payload: dict[str, Any] = {
        "schema_version": "web_eval_manifest.v1",
        "staging_dir": str(root),
        "sample_count": len(ingested_samples),
        "training_allowed": False,
        "eval_allowed": True,
        "samples": ingested_samples,
    }
    if out_manifest is not None:
        out_p = Path(out_manifest)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "status": "ok",
        "exit_code": 0,
        "sample_count": len(ingested_samples),
        "file_count": len(new_lock_entries),
        "training_allowed": False,
        "out_manifest": str(out_manifest) if out_manifest is not None else None,
        "lock_updated": bool(write_lock and lock is not None),
        "manifest": manifest_payload,
    }


__all__ = [
    "FORBIDDEN_TARGET_BENCHMARKS",
    "PNG_MAGIC",
    "RESOLUTION_TIER_MIN_PX",
    "WEB_NB3_LOCK_BENCHMARK",
    "CheckerboardCheckResult",
    "DecodedPngImage",
    "WebSynthSampleV1",
    "decode_png_strict",
    "detect_fake_alpha_checkerboard",
    "encode_png_stdlib",
    "ingest_web_eval_staging",
]
