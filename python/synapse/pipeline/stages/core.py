"""Core built-in JobBundle stage handlers (FGPP validate, neural video, style, composite)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from synapse.pipeline.bundle_worker import BundleManifest, register_stage
from synapse.pipeline.sandbox import resolve_stage_output_path
from synapse.pipeline.stages._core_io import (
    _align_frames_to_style_profile,
    _build_neural_adapter,
    _load_caelum_aov,
    _load_fgpp_composite_channels,
    _load_mask_sequence,
    _load_png_frames,
    _load_style_profile,
    _radiance_frames_to_srgb_u8,
)


@register_stage("fgpp_validate")
def handle_fgpp_validate(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Validate an FGPP sequence directory.

    Expects ``manifest.inputs["fgpp_dir"]`` to point to a directory
    containing ``metadata.json``.

    Returns:
        Dict with ``valid``, ``schema_version``, ``num_frames``, and
        ``output_paths`` (empty for a read-only validation stage).
    """
    from synapse.errors import AssetNotFoundError, ContractValidationError
    from synapse.fgpp.frame import FGPPSequence
    from synapse.fgpp.io import import_fgpp
    from synapse.fgpp.schema import FGPP_NUM_CHANNELS, FGPP_SCHEMA_VERSION

    fgpp_dir = Path(manifest.inputs.get("fgpp_dir", ""))
    if not fgpp_dir.is_dir():
        raise AssetNotFoundError(
            f"FGPP directory does not exist: {fgpp_dir}",
            agent_fix_hint=(
                f"Ensure '{fgpp_dir}' exists and contains "
                "metadata.json produced by fulgur or synapse-bench."
            ),
        )

    meta_path = fgpp_dir / "metadata.json"
    if not meta_path.is_file():
        raise AssetNotFoundError(
            f"metadata.json not found in {fgpp_dir}",
            agent_fix_hint=(f"Run the FGPP exporter to generate metadata.json in '{fgpp_dir}'."),
        )

    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    schema_ver = raw.get("schema_version", "")
    if schema_ver != FGPP_SCHEMA_VERSION:
        raise ContractValidationError(
            f"Schema version mismatch: expected '{FGPP_SCHEMA_VERSION}', got '{schema_ver}'",
            agent_fix_hint=(
                "Re-export with a compatible FGPP producer "
                f"(expected schema '{FGPP_SCHEMA_VERSION}')."
            ),
        )

    # Full metadata & camera matrix validation via FGPPSequence.load_metadata()
    meta_seq = FGPPSequence.load_metadata(fgpp_dir)
    for frame in meta_seq.frames:
        vm = np.asarray(frame.camera.view_matrix, dtype=np.float64)
        if vm.shape != (4, 4) or not np.all(np.isfinite(vm)):
            raise ContractValidationError(
                f"Frame {frame.frame_index} has invalid/non-finite view_matrix.",
                agent_fix_hint="Export finite 4x4 column-major camera view matrices in metadata.json.",
            )
        rot = vm[:3, :3]
        det = float(np.linalg.det(rot))
        if abs(det - 1.0) > 1e-2:
            raise ContractValidationError(
                f"Frame {frame.frame_index} view_matrix rotation determinant {det:.4f} != +1.0.",
                agent_fix_hint="Ensure right-handed orthonormal rotation matrices in FGPP metadata.",
            )

    params = dict(manifest.params)
    require_all_15 = bool(params.get("require_all_15_channels", False))
    exr_files = sorted(fgpp_dir.glob("*.exr"))
    channels_validated = 0
    exr_validated = False
    if exr_files or bool(params.get("require_exr", False)):
        loaded_seq = import_fgpp(fgpp_dir, lazy=False, allow_missing_optional=not require_all_15)
        frames_iter = list(loaded_seq.frames) if hasattr(loaded_seq, "frames") else list(loaded_seq)
        for frame in frames_iter:
            present = frame.available_channels()
            channels_validated = max(channels_validated, len(present))
            if require_all_15 and len(present) < FGPP_NUM_CHANNELS:
                raise ContractValidationError(
                    f"Frame {frame.frame_index} has {len(present)}/{FGPP_NUM_CHANNELS} FGPP channels.",
                    agent_fix_hint="Export all 15 FGPP v1.0 scalar channels (34 B/px) in OpenEXR.",
                )
            for attr_name in (
                "depth",
                "world_normal",
                "motion_vector",
                "base_color",
                "roughness",
                "metallic",
                "direct_radiance",
            ):
                arr = getattr(frame, attr_name, None)
                if arr is not None:
                    a_np = np.asarray(arr)
                    if np.issubdtype(a_np.dtype, np.floating) and not np.all(np.isfinite(a_np)):
                        raise ContractValidationError(
                            f"Frame {frame.frame_index} channel '{attr_name}' contains NaN/Inf.",
                            agent_fix_hint="Sanitize non-finite pixels before FGPP EXR export.",
                        )
        exr_validated = True

    num_frames = int(raw.get("num_frames", raw.get("total_frames", meta_seq.num_frames)))
    return {
        "valid": True,
        "schema_version": schema_ver,
        "num_frames": num_frames,
        "exr_validated": exr_validated,
        "channels_validated": channels_validated,
        "output_paths": {},
    }


@register_stage("neural_video_generate")
def handle_neural_video_generate(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Generate video frames using a neural adapter with OOM protection.

    OOM fallback logic:

    1. Estimate peak VRAM via ``MemoryForecaster.estimate_dit_peak_gb``.
    2. Compute ratio R = estimated / free_vram_gb.
    3. If 0.80 < R <= 1.05: inject ``spatial_tile="2x2"``.
    4. If R > 1.05: switch to ``window_frames=49``.
    5. If still over hard limit: reject with exit_code 30.

    Returns:
        Dict with ``output_paths``, ``fallback_level``, and
        ``reanchor_requests``.
    """
    from synapse.adapters.base import (
        VideoGenerationConfig,
        VideoResult,
    )
    from synapse.telemetry import MemoryForecaster

    params = dict(manifest.params)
    budget = manifest.hardware_budget

    num_frames = int(params.get("num_frames", 97))
    height = int(params.get("height", 512))
    width = int(params.get("width", 512))
    raw_adapter = params.get("adapter")
    if raw_adapter is None or str(raw_adapter).strip() == "":
        has_real_backend = any(
            bool(str(params.get(k) or "").strip())
            for k in ("serving_url", "endpoint_url", "model_path", "wan_model_path")
        )
        if not has_real_backend:
            from synapse.errors import BackendUnavailableError

            raise BackendUnavailableError(
                "neural_video_generate requires an explicit backend (params.serving_url, "
                "params.model_path, or explicit params.adapter='mock' for offline testing).",
                agent_fix_hint=(
                    "Configure params.serving_url / params.model_path for real generation, "
                    "or explicitly set params.adapter='mock' for offline testing."
                ),
            )
        adapter_name = "wan"
    else:
        adapter_name = str(raw_adapter).strip()
    default_variant = "wan2.1_1.3b" if adapter_name == "mock" else "wan2.1_14b"
    model_variant = str(params.get("model_variant") or default_variant)

    forecast = MemoryForecaster.estimate_dit_peak_gb(
        num_frames=num_frames,
        height=height,
        width=width,
        model_variant=model_variant,
    )

    fallback_level: str | None = None
    ratio = forecast.peak_gb / max(budget.free_vram_gb, 0.01)

    if ratio > 1.05:
        short_window = min(num_frames, 49)
        params["window_frames"] = short_window
        fallback_level = "LEVEL_2_CAUSAL_SHORT_WINDOW_49F"

        forecast2 = MemoryForecaster.estimate_dit_peak_gb(
            num_frames=short_window,
            height=height,
            width=width,
            model_variant=model_variant,
        )
        ratio2 = forecast2.peak_gb / max(budget.free_vram_gb, 0.01)
        if ratio2 > 1.05:
            from synapse.errors import BackendUnavailableError

            raise BackendUnavailableError(
                f"Estimated peak VRAM {forecast2.peak_gb:.1f} GiB "
                f"exceeds budget {budget.free_vram_gb:.1f} GiB "
                "even after fallback to 49-frame window",
                agent_fix_hint=(
                    "Increase hardware_budget.free_vram_gb or reduce resolution/frame count."
                ),
            )
    elif ratio > 0.80:
        params["spatial_tile"] = "2x2"
        fallback_level = "LEVEL_1_SPATIAL_TILE_2X2"

    adapter = _build_neural_adapter(
        adapter_name,
        params,
        traceparent=manifest.traceparent,
    )

    gen_cfg = VideoGenerationConfig(
        seed=int(params.get("seed", 42)),
        fps=float(params.get("fps", 24.0)),
        width=width,
        height=height,
        num_frames=num_frames,
        extra={
            k: v
            for k, v in params.items()
            if k
            not in {
                "num_frames",
                "height",
                "width",
                "model_variant",
                "adapter",
                "seed",
                "fps",
            }
        },
    )

    fgpp_dir_str = manifest.inputs.get("fgpp_dir", "")
    if not fgpp_dir_str or not Path(fgpp_dir_str).is_dir():
        from synapse.errors import AssetNotFoundError

        raise AssetNotFoundError(
            f"FGPP directory not found: {fgpp_dir_str!r}",
            agent_fix_hint=(
                "Provide manifest.inputs['fgpp_dir'] pointing to a "
                "valid FGPP directory with metadata.json and EXR frames."
            ),
        )

    from synapse.fgpp import import_fgpp

    fgpp_result = import_fgpp(fgpp_dir_str, lazy=False)
    assert not isinstance(fgpp_result, Iterator)
    fgpp_seq = fgpp_result
    if not fgpp_seq.frames:
        from synapse.errors import AssetNotFoundError

        raise AssetNotFoundError(
            f"No EXR frames found in FGPP directory: {fgpp_dir_str!r}",
            agent_fix_hint=(
                "Ensure the FGPP directory contains frame_*.exr files alongside metadata.json."
            ),
        )
    conditions = adapter.prepare_conditions(fgpp_seq, gen_cfg)
    if params.get("prompt") and not conditions.text_prompt:
        conditions.text_prompt = str(params["prompt"])
    if params.get("negative_prompt") and not conditions.negative_prompt:
        conditions.negative_prompt = str(params["negative_prompt"])

    result: VideoResult = adapter.generate(
        conditions=conditions,
        config=gen_cfg,
    )

    out_p = resolve_stage_output_path(
        manifest,
        "video",
        Path("output") / "video.npy",
        fallback_keys=("result_video",),
    )
    if out_p.suffix != ".npy":
        out_p = out_p.with_suffix(out_p.suffix + ".npy")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "wb") as f:
        np.save(f, result.frames_srgb_u8)

    output_paths: dict[str, str] = {"video": str(out_p)}
    raw_reanchor = (
        result.metadata.get("reanchor_requests") if isinstance(result.metadata, dict) else None
    )
    reanchor: list[dict[str, Any]] | None = None
    if isinstance(raw_reanchor, list):
        reanchor = [dict(r) for r in raw_reanchor if isinstance(r, dict)]

    return {
        "output_paths": output_paths,
        "fallback_level": fallback_level,
        "reanchor_requests": reanchor,
    }


@register_stage("style_extract_and_map")
def handle_style_extract_and_map(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Run style extraction and mapping pipeline.

    Expects ``manifest.inputs["frames_dir"]`` and/or
    ``manifest.inputs["fgpp_dir"]`` (or ``params["fgpp_dir"]``) to be set.
    When ``fgpp_dir`` is provided, loads the FGPP sequence via ``import_fgpp``
    and runs intrinsic lighting recovery (``extract_style_fgpp_intrinsic``).

    Returns:
        Dict with ``output_paths`` to the style profile YAML and ``extraction_mode``.
    """
    from synapse.errors import AssetNotFoundError
    from synapse.style import (
        extract_style_fgpp_intrinsic,
        extract_style_optical,
        save_style_profile_yaml,
    )

    params = dict(manifest.params)
    num_frames = int(params.get("num_frames", 8))
    strict = bool(params.get("strict", True))
    frames_dir_str = str(manifest.inputs.get("frames_dir", "") or "")
    fgpp_dir_str = str(manifest.inputs.get("fgpp_dir") or params.get("fgpp_dir") or "")

    if fgpp_dir_str:
        fgpp_dir = Path(fgpp_dir_str)
        if not fgpp_dir.is_dir():
            raise AssetNotFoundError(
                f"FGPP directory does not exist: {fgpp_dir}",
                agent_fix_hint=(
                    f"Ensure '{fgpp_dir}' exists and contains metadata.json and FGPP EXR frames."
                ),
            )

        from synapse.fgpp import import_fgpp

        fgpp_result = import_fgpp(fgpp_dir_str, lazy=False)
        assert not isinstance(fgpp_result, Iterator)
        fgpp_seq = fgpp_result
        if not fgpp_seq.frames:
            raise AssetNotFoundError(
                f"No FGPP frames found in directory: {fgpp_dir}",
                agent_fix_hint="Ensure fgpp_dir contains frame_*.exr files alongside metadata.json.",
            )

        if frames_dir_str:
            frames_dir = Path(frames_dir_str)
            if not frames_dir.is_dir():
                raise AssetNotFoundError(
                    f"Frames directory does not exist: {frames_dir}",
                    agent_fix_hint=(
                        "Provide manifest.inputs['frames_dir'] pointing to a "
                        "directory containing .png frame files."
                    ),
                )
            frames_srgb = _load_png_frames(frames_dir, num_frames, dir_label="frames_dir")
        else:
            frames_srgb = _radiance_frames_to_srgb_u8(
                fgpp_seq.frames[:num_frames],
                strict=strict,
            )

        descriptor = extract_style_fgpp_intrinsic(frames_srgb, fgpp_seq)
        extraction_mode = "fgpp_intrinsic"
    else:
        frames_dir = Path(frames_dir_str)
        if not frames_dir_str or not frames_dir.is_dir():
            raise AssetNotFoundError(
                f"Frames directory does not exist: {frames_dir}",
                agent_fix_hint=(
                    "Provide manifest.inputs['frames_dir'] pointing to a "
                    "directory containing .png frame files, or manifest.inputs['fgpp_dir']."
                ),
            )

        frames_srgb = _load_png_frames(frames_dir, num_frames, dir_label="frames_dir")
        descriptor = extract_style_optical(frames_srgb)
        extraction_mode = "optical"

    out_p = resolve_stage_output_path(
        manifest,
        "style_profile",
        Path("output") / "style_profile.yaml",
    )
    out_p.parent.mkdir(parents=True, exist_ok=True)

    saved_path = save_style_profile_yaml(descriptor, out_p)

    return {
        "output_paths": {"style_profile": str(saved_path)},
        "extraction_mode": extraction_mode,
    }


@register_stage("surgical_composite")
def handle_surgical_composite(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Run surgical compositing pipeline with explicit masks, FGPP, Caelum AOV, and StyleProfile.

    Expects ``manifest.inputs["rendered_dir"]`` and ``manifest.inputs["neural_dir"]``
    plus at least one mask source (``masks``, ``sam2_mask``, or ``fgpp_dir`` with
    ``cryptomatte_id``) unless ``params["allow_frame_diff_fallback"] is True`` (NEG-M88-02).

    Returns:
        Dict with ``output_paths`` to the composited output and wiring diagnostics.
    """
    from synapse.composite import (
        composite_optical_increments,
        composite_surgical_sequence,
        generate_surgical_mask_sequence,
    )
    from synapse.errors import AssetNotFoundError, ContractValidationError

    params = dict(manifest.params)
    num_frames = int(params.get("num_frames", 4))

    rendered_dir_str = manifest.inputs.get("rendered_dir", "")
    neural_dir_str = manifest.inputs.get("neural_dir", "")

    if not rendered_dir_str or not Path(rendered_dir_str).is_dir():
        raise AssetNotFoundError(
            f"Rendered frames directory not found: {rendered_dir_str!r}",
            agent_fix_hint=(
                "Provide manifest.inputs['rendered_dir'] pointing to "
                "a directory containing rendered .png frame files."
            ),
        )

    if not neural_dir_str or not Path(neural_dir_str).is_dir():
        raise AssetNotFoundError(
            f"Neural frames directory not found: {neural_dir_str!r}",
            agent_fix_hint=(
                "Provide manifest.inputs['neural_dir'] pointing to "
                "a directory containing neural .png frame files."
            ),
        )

    rendered_frames = _load_png_frames(Path(rendered_dir_str), num_frames, dir_label="rendered_dir")
    neural_frames = _load_png_frames(Path(neural_dir_str), num_frames, dir_label="neural_dir")

    t_len = min(rendered_frames.shape[0], neural_frames.shape[0])
    rendered_frames = rendered_frames[:t_len]
    neural_frames = neural_frames[:t_len]

    if rendered_frames.shape[1:3] != neural_frames.shape[1:3]:
        raise ContractValidationError(
            f"Spatial resolution mismatch: rendered_dir={rendered_frames.shape[1:3]} "
            f"vs neural_dir={neural_frames.shape[1:3]}.",
            agent_fix_hint="Ensure rendered_dir and neural_dir frames have identical HxW resolution.",
        )

    height, width = int(rendered_frames.shape[1]), int(rendered_frames.shape[2])

    style_profile_str = str(
        manifest.inputs.get("style_profile") or params.get("style_profile") or ""
    )
    used_style_profile = False
    aligned_rendered_frames = rendered_frames
    if style_profile_str:
        style_cfg = _load_style_profile(Path(style_profile_str))
        aligned_rendered_frames = _align_frames_to_style_profile(rendered_frames, style_cfg)
        used_style_profile = True

    fgpp_dir_str = str(manifest.inputs.get("fgpp_dir") or params.get("fgpp_dir") or "")
    cryptomatte_ids: np.ndarray | None = None
    motion_vectors: np.ndarray | None = None
    fgpp_radiance: np.ndarray | None = None
    used_fgpp = False
    if fgpp_dir_str:
        cryptomatte_ids, motion_vectors, fgpp_radiance = _load_fgpp_composite_channels(
            fgpp_dir_str, t_len, height, width
        )
        used_fgpp = True

    mask_input_str = str(manifest.inputs.get("masks", "") or "")
    masks_3d_arr: np.ndarray | None = (
        _load_mask_sequence(Path(mask_input_str), t_len, height, width, label="masks")
        if mask_input_str
        else None
    )

    sam2_mask_str = str(manifest.inputs.get("sam2_mask") or params.get("sam2_mask") or "")
    sam2_mask_arr: np.ndarray | None = (
        _load_mask_sequence(Path(sam2_mask_str), t_len, height, width, label="sam2_mask")
        if sam2_mask_str
        else None
    )

    r_base = int(params.get("r_base", 8))
    feather_width = float(params.get("feather_width", 6.0))
    raw_target_ids = params.get("target_instance_ids")
    target_instance_ids: set[int] | None = (
        {int(x) for x in raw_target_ids} if isinstance(raw_target_ids, (list, tuple, set)) else None
    )

    has_explicit_mask = (
        masks_3d_arr is not None or sam2_mask_arr is not None or cryptomatte_ids is not None
    )
    if not has_explicit_mask:
        if params.get("allow_frame_diff_fallback") is True:
            diff = np.abs(
                aligned_rendered_frames.astype(np.float32) - neural_frames.astype(np.float32)
            )
            diff_masks = diff.mean(axis=-1) > 10.0
            surgical_masks, _ = generate_surgical_mask_sequence(
                neural_frames,
                diff_masks,
                motion_vectors=motion_vectors,
                r_base=r_base,
                feather_width=feather_width,
            )
        else:
            raise AssetNotFoundError(
                "surgical_composite requires at least one explicit mask source "
                "(masks, sam2_mask, or fgpp_dir with cryptomatte_id); refusing silent diff fallback.",
                agent_fix_hint=(
                    "Provide manifest.inputs['sam2_mask'], manifest.inputs['masks'], or "
                    "manifest.inputs['fgpp_dir'] with Cryptomatte.ID, or set "
                    "params['allow_frame_diff_fallback'] = True explicitly."
                ),
            )
    else:
        if masks_3d_arr is not None:
            masks_3d_bool = masks_3d_arr > 0.5
        elif cryptomatte_ids is not None:
            masks_3d_bool = (
                np.isin(cryptomatte_ids, list(target_instance_ids))
                if target_instance_ids
                else (cryptomatte_ids > 0)
            )
        else:
            masks_3d_bool = np.zeros((t_len, height, width), dtype=bool)

        masks_sam2_bool = (sam2_mask_arr > 0.5) if sam2_mask_arr is not None else None
        surgical_masks, _ = generate_surgical_mask_sequence(
            neural_frames,
            masks_3d_bool,
            masks_sam2_old=masks_sam2_bool,
            cryptomatte_ids=cryptomatte_ids,
            motion_vectors=motion_vectors,
            target_instance_ids=target_instance_ids,
            r_base=r_base,
            feather_width=feather_width,
        )

    composited = composite_surgical_sequence(
        neural_frames,
        aligned_rendered_frames,
        surgical_masks,
        motion_vectors=motion_vectors,
    )

    caelum_aov_str = str(manifest.inputs.get("caelum_aov") or params.get("caelum_aov") or "")
    used_caelum_aov = False
    if caelum_aov_str:
        contact_shadow_map, caustics_map = _load_caelum_aov(
            Path(caelum_aov_str), t_len, height, width
        )
        if contact_shadow_map is not None or caustics_map is not None:
            crypto_for_aov = (
                cryptomatte_ids
                if cryptomatte_ids is not None
                else (surgical_masks > 0.5).astype(np.uint32)
            )
            rad_for_aov = (
                fgpp_radiance
                if fgpp_radiance is not None and fgpp_radiance.shape == (t_len, height, width, 3)
                else np.zeros((t_len, height, width, 3), dtype=np.float32)
            )
            composited = composite_optical_increments(
                composited,
                rad_for_aov,
                crypto_for_aov,
                contact_shadow_map=contact_shadow_map,
                caustics_map=caustics_map,
                guided_filter_r=int(params.get("guided_filter_r", 4)),
            )
            used_caelum_aov = True

    out_p = resolve_stage_output_path(
        manifest,
        "composited",
        Path("output") / "composited.npy",
    )
    if out_p.suffix != ".npy":
        out_p = out_p.with_suffix(out_p.suffix + ".npy")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "wb") as f:
        np.save(f, composited)

    return {
        "output_paths": {"composited": str(out_p)},
        "used_sam2_mask": sam2_mask_arr is not None,
        "used_fgpp": used_fgpp,
        "used_caelum_aov": used_caelum_aov,
        "used_style_profile": used_style_profile,
    }
