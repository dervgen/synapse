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

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError, field_validator

from synapse.bench._web_ingest_guards import (
    AlphaHaloCheckResult,
    TileableSeamCheckResult,
    check_alpha_halo_bleed,
    check_tileable_seam_continuity,
    compute_unmasked_drift_delta_e00,
)
from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.io.png import (
    PNG_MAGIC,
    RESOLUTION_TIER_MIN_PX,
    DecodedPngImage,
    decode_png_strict,
    encode_png_stdlib,
)
from synapse.models.decontam import (
    DecontamLock,
    DecontamLockEntry,
    assert_no_decontam_collision,
    compute_image_simhash64,
    load_decontam_lock,
    save_decontam_lock,
)

WEB_NB3_LOCK_BENCHMARK = "web-nb3-v1"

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
    expected_clean: bool = True
    mask_relpath: str | None = None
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
class CheckerboardCheckResult:
    """Structured result of fake-Alpha checkerboard inspection."""

    passed: bool
    reason: str
    transparent_ratio: float
    checkerboard_block_px: int | None = None
    checkerboard_score: float = 0.0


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

        is_tileable_sample = (
            "tileable" in sample.category.lower() or "tileable" in sample.target_benchmark.lower()
        )
        file_records: dict[str, dict[str, Any]] = {}
        decoded_by_role: dict[str, DecodedPngImage] = {}
        for role, rel_name in sorted(sample.paired_files.items()):
            img_path = meta_path.parent / rel_name
            decoded = decode_png_strict(
                img_path,
                resolution_tier=sample.resolution_tier,
                enforce_min_resolution=enforce_min_resolution,
                force_stdlib=force_stdlib_png,
                allow_grayscale=(role == "mask"),
            )
            decoded_by_role[role] = decoded
            cb_res = detect_fake_alpha_checkerboard(
                decoded.pixels,
                require_alpha=(sample.has_alpha and role != "mask"),
            )
            halo_res: AlphaHaloCheckResult | None = None
            if sample.has_alpha and role != "mask" and decoded.pixels.shape[-1] == 4:
                halo_res = check_alpha_halo_bleed(
                    decoded.pixels,
                    fail_on_violation=sample.expected_clean,
                )
            seam_res: TileableSeamCheckResult | None = None
            if is_tileable_sample and role != "mask":
                seam_res = check_tileable_seam_continuity(
                    decoded.pixels,
                    fail_on_violation=sample.expected_clean,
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

            rec_entry: dict[str, Any] = {
                "relpath": str(img_path.relative_to(root)).replace("\\", "/"),
                "width": decoded.width,
                "height": decoded.height,
                "color_type": decoded.color_type,
                "sha256": decoded.sha256,
                "simhash64": simhash64,
                "hash_space": "image_perceptual_2d",
                "transparent_ratio": cb_res.transparent_ratio,
                "provenance_chunks": {
                    "ancillary_chunks": list(decoded.ancillary_chunks),
                    "has_exif": decoded.has_exif,
                    "has_c2pa_or_provenance_hint": decoded.has_c2pa_or_provenance_hint,
                    "text_keys": sorted(decoded.text_chunks.keys()),
                },
            }
            if halo_res is not None:
                rec_entry["alpha_halo"] = halo_res.to_dict()
            if seam_res is not None:
                rec_entry["tileable_seam"] = seam_res.to_dict()
            file_records[role] = rec_entry
            new_lock_entries.append(
                DecontamLockEntry(
                    benchmark=WEB_NB3_LOCK_BENCHMARK,
                    task_id=task_key,
                    sha256=decoded.sha256,
                    geometry_simhash64=simhash64,
                    hash_space="image_perceptual_2d",
                )
            )

        mask_audit: dict[str, Any] | None = None
        if sample.mask_relpath:
            mask_path = (meta_path.parent / sample.mask_relpath).resolve()
            if not mask_path.is_relative_to(meta_path.parent.resolve()):
                raise ContractValidationError(
                    f"mask_relpath '{sample.mask_relpath}' escapes sample directory '{meta_path.parent}'.",
                    agent_fix_hint="Use a relative path inside the sample directory without '..'.",
                )
            mask_dec = decode_png_strict(
                mask_path,
                enforce_min_resolution=False,
                force_stdlib=force_stdlib_png,
                allow_grayscale=True,
            )
            for role, ref_dec in decoded_by_role.items():
                if (mask_dec.width, mask_dec.height) != (ref_dec.width, ref_dec.height):
                    raise ContractValidationError(
                        f"NB3-FIX-01 mask dimension mismatch for '{sample.sample_id}': "
                        f"mask {mask_dec.width}x{mask_dec.height} != "
                        f"'{role}' {ref_dec.width}x{ref_dec.height}.",
                        agent_fix_hint=(
                            "Hard-mask lossless PNG must match EXIF-oriented base_image dimensions."
                        ),
                    )
            mask_channel = mask_dec.pixels[..., 0]
            thresh = 127.0 if (mask_channel.size > 0 and float(np.max(mask_channel)) > 1.5) else 0.5
            edit_ratio = round(float(np.mean(mask_channel > thresh)), 6)
            mask_audit = {
                "relpath": str(mask_path.relative_to(root.resolve())).replace("\\", "/"),
                "width": mask_dec.width,
                "height": mask_dec.height,
                "color_type": mask_dec.color_type,
                "sha256": mask_dec.sha256,
                "edit_pixel_ratio": edit_ratio,
            }
            if "clean_ref" in decoded_by_role and "defect_sample" in decoded_by_role:
                drift_de, _ = compute_unmasked_drift_delta_e00(
                    decoded_by_role["clean_ref"].pixels,
                    decoded_by_role["defect_sample"].pixels,
                    mask_dec.pixels,
                )
                mask_audit["unmasked_drift_delta_e00"] = drift_de

        sample_entry: dict[str, Any] = {
            **sample.model_dump(),
            "files": file_records,
        }
        if mask_audit is not None:
            sample_entry["mask_audit"] = mask_audit
        ingested_samples.append(sample_entry)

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
    "AlphaHaloCheckResult",
    "CheckerboardCheckResult",
    "DecodedPngImage",
    "TileableSeamCheckResult",
    "WebSynthSampleV1",
    "check_alpha_halo_bleed",
    "check_tileable_seam_continuity",
    "decode_png_strict",
    "detect_fake_alpha_checkerboard",
    "encode_png_stdlib",
    "ingest_web_eval_staging",
]
