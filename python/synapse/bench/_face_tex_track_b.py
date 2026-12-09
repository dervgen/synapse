"""FaceTexBench-v2 2D ablation engine (Model Lane x R0..R5), Track B Holdout-CV & NEG-FT09 (Phase E2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from synapse.bench._face_tex_manifest import (
    FaceTexBenchAssetV2,
    StageRecipeSpec,
    _align_pack_to_target_template,
)
from synapse.bench._face_tex_stage_runner import (
    _load_real_capture_image_linear,
    _run_stage_configured_reconstruction,
)
from synapse.bench.face_tex_bench import (
    _sha256_file,
    _validate_safe_relpath,
)
from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.metrics.face_texture import (
    compute_light_flip_invariance,
)
from synapse.recon.face_tex.ingest import FrameHint
from synapse.recon.face_tex.schemas import (
    FaceInputModality,
    FaceTexRecipe,
)
from synapse.style.aces_color import srgb_to_linear


def _load_real_capture_video_frames(
    resolved_paths: list[Path],
    target_size: int,
    *,
    max_frames: int = 10,
) -> list[np.ndarray]:
    """Load Holdout-CV orbit frames from staged `.mp4`/video or multi-image capture files."""
    video_exts = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
    image_exts = {".png", ".jpg", ".jpeg", ".webp", ".npy"}

    image_paths = [
        p for p in resolved_paths if p.suffix.lower() in image_exts and "mask" not in p.stem.lower()
    ]
    if len(image_paths) >= 3:
        return [_load_real_capture_image_linear(p, target_size) for p in image_paths[:max_frames]]

    for p in resolved_paths:
        if p.suffix.lower() in video_exts:
            # Check optional sibling extracted frames directory first, else decode video via synapse.recon.io
            frames_dir = p.parent / "frames"
            if frames_dir.is_dir():
                dir_imgs = sorted(
                    f
                    for f in frames_dir.iterdir()
                    if f.is_file() and f.suffix.lower() in image_exts
                )
                if len(dir_imgs) >= 3:
                    return [
                        _load_real_capture_image_linear(f, target_size)
                        for f in dir_imgs[:max_frames]
                    ]
            from synapse.recon.io import load_video_frames

            decoded, _meta = load_video_frames(
                p, max_frames=max_frames, target_size=(target_size, target_size)
            )
            out: list[np.ndarray] = []
            for frame in decoded:
                f_arr = np.asarray(frame)
                if f_arr.dtype == np.uint8:
                    lin = np.asarray(
                        srgb_to_linear(f_arr[..., :3].astype(np.float32) / 255.0),
                        dtype=np.float32,
                    )
                else:
                    lin = np.clip(f_arr[..., :3].astype(np.float32), 0.0, 1.0)
                out.append(lin)
            return out

    raise AssetNotFoundError(
        f"No decodable Holdout-CV video or >=3 image frames found in {resolved_paths}.",
        agent_fix_hint="Stage a valid .mp4 orbit video or >=3 multi-view PNG frames under data_dir.",
    )


def _resolve_verified_track_b_files(
    asset: FaceTexBenchAssetV2,
    data_dir: Path | str | None,
) -> tuple[list[Path] | None, list[str]]:
    """Verify staged Track B capture files & SHA-256 checksums without mutating disk."""
    if data_dir is None or not str(data_dir).strip():
        return None, [
            f"Track B asset '{asset.asset_id}' requires real capture files via --data-dir "
            "(data_dir is None)."
        ]
    root = Path(data_dir)
    if not root.is_dir():
        return None, [f"Track B data_dir does not exist or is not a directory: {root}"]
    if not asset.capture_relpaths:
        return None, [f"Track B asset '{asset.asset_id}' declares zero capture_relpaths."]

    resolved: list[Path] = []
    issues: list[str] = []
    for rel in asset.capture_relpaths:
        safe_rel = _validate_safe_relpath(rel, asset.asset_id)
        full = root / safe_rel
        if not full.is_file():
            issues.append(f"Missing Track B capture file for '{asset.asset_id}': {full}")
            continue
        if full.stat().st_size == 0:
            issues.append(f"Empty (0-byte) Track B capture file for '{asset.asset_id}': {full}")
            continue
        expected_sha = asset.capture_sha256s.get(rel, "").strip().lower()
        if expected_sha:
            actual_sha = _sha256_file(full)
            if actual_sha != expected_sha:
                issues.append(
                    f"SHA-256 mismatch for Track B capture '{asset.asset_id}' ({rel}): "
                    f"expected {expected_sha[:12]}, got {actual_sha[:12]}"
                )
                continue
        resolved.append(full)

    if issues:
        return None, issues
    return resolved, []


def _compute_b2_cross_view_albedo_consistency(
    train_imgs: list[np.ndarray],
    train_hints: list[FrameHint],
    *,
    template: Any,
    uv_valid_mask: np.ndarray,
    stage_spec: StageRecipeSpec,
    model_lane: FaceTexRecipe,
    uv_resolution: int,
    commercial_only: bool,
    serving_client: Any,
    gnm_weights_path: str | None,
) -> float:
    """Measure real cross-view / cross-frame albedo consistency across disjoint orbit halves.

    Replaces the former hardcoded ``light_flip_de = 1.5`` constant in ``tier_b2_holdout_video``
    with a genuine head-turn illumination-change consistency ΔE00 between the left-facing and
    right-facing halves of the training orbit.
    """
    if len(train_imgs) < 2:
        raise ContractValidationError(
            "Track B2 cross-view albedo consistency requires at least 2 training frames.",
            agent_fix_hint="Provide a head-turn orbit video with >= 4 frames so >= 2 training frames remain after holdout split.",
        )
    mid = max(1, len(train_imgs) // 2)
    half_a_imgs, half_a_hints = train_imgs[:mid], train_hints[:mid]
    half_b_imgs, half_b_hints = train_imgs[mid:], train_hints[mid:]
    mod_a: FaceInputModality = "single_image" if len(half_a_imgs) == 1 else "video"
    mod_b: FaceInputModality = "single_image" if len(half_b_imgs) == 1 else "video"

    pack_a, _, vis_a = _run_stage_configured_reconstruction(
        half_a_imgs,
        half_a_hints,
        stage_spec=stage_spec,
        model_lane=model_lane,
        modality=mod_a,
        uv_resolution=uv_resolution,
        commercial_only=commercial_only,
        serving_client=serving_client,
        gnm_weights_path=gnm_weights_path,
    )
    pack_b, _, vis_b = _run_stage_configured_reconstruction(
        half_b_imgs,
        half_b_hints,
        stage_spec=stage_spec,
        model_lane=model_lane,
        modality=mod_b,
        uv_resolution=uv_resolution,
        commercial_only=commercial_only,
        serving_client=serving_client,
        gnm_weights_path=gnm_weights_path,
    )
    pack_a, vis_a = _align_pack_to_target_template(
        pack_a, vis_a, template, gnm_weights_path=gnm_weights_path
    )
    pack_b, vis_b = _align_pack_to_target_template(
        pack_b, vis_b, template, gnm_weights_path=gnm_weights_path
    )
    overlap_vis = (vis_a > 0.20) & (vis_b > 0.20) & uv_valid_mask
    if not np.any(overlap_vis):
        overlap_vis = uv_valid_mask
    return compute_light_flip_invariance(pack_a.albedo, pack_b.albedo, skin_mask=overlap_vis)
