# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Stateless bidirectional 3D Scene-Layer <-> Nano Banana 3 bridge (RFC 0146 / DESIGN-0146-03).

Implements ``PR-241-06``:
- Forward 3D -> NB3 -> 3D localized editing using exact 3D Cryptomatte binary masks,
  EXIF-normalized RGBA preservation, bit-exact ``np.where`` unmasked pixel locking
  (``max_abs_diff == 0``, ``unmasked_drift_delta_e00 == 0.0`` / ``G241-08`` & ``NEG-241-08``),
  optional ``4K``/``8K`` upscale + re-mask, ``ProjectiveDecalLayerIR`` / UV patch emission,
  and mandatory ``.meta.json`` anti-distillation sidecars.
- Reverse 2D concept image -> NB3 ``layer_decomposition`` -> pinhole-calibrated ``2.5D``
  depth-ordered multi-plane matte cards manifest with optional pluggable ``settler_fn``
  foreground 3D promotion hook (decoupled from ``HeadlessSceneSettler`` per ``R241-F14``).
- Fail-closed compliance guards:
  * ``NEG-241-07a`` (``ExitCode 42``): rejects ``training_allowed=True`` unconditionally.
  * ``NEG-241-07b`` (``ExitCode 43``): rejects unanchored 2D ``hard_mask_recomposite_2d``
    edits on multi-frame moving-camera shots.
  * ``NEG-241-08`` (``ExitCode 10``): fails closed before writing to disk if unmasked
    pixels exhibit any non-zero drift.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.adapters._nb3_image_ops import (
    NB3_STANDARD_ASPECT_RATIOS,
    alpha_composite_back_to_front,
    decode_png_bytes_to_rgba,
    load_exif_normalized_mask,
    load_exif_normalized_rgba,
    quantize_nb3_aspect_ratio,
    resize_mask_nearest,
    resize_rgba_lanczos,
)
from synapse.adapters.nano_banana3 import (
    NB3_DEFENSIVE_HARD_MASK_MAX_PX,
    NB3_HARD_MASK_THRESHOLD,
    NB3_MIN_2K_PX,
    NB3_MODEL_ID,
    NanoBanana3Adapter,
    NB3ReferenceImage,
    NB3RequestSpec,
    _compute_unmasked_drift_de00,
)
from synapse.errors import (
    AntiDistillationViolationError,
    AssetNotFoundError,
    ContractValidationError,
    UnanchoredMovingCameraEditError,
)
from synapse.io.png import encode_png_stdlib

EditMode = Literal[
    "hard_mask_recomposite_2d",
    "camera_reproject_decal_3d",
    "uv_bake_patch_3d",
    "multiplane_2_5d_blocking",
]

SettlerFn = Callable[[dict[str, Any]], dict[str, Any]]

_VALID_EDIT_MODES: frozenset[str] = frozenset(
    {
        "hard_mask_recomposite_2d",
        "camera_reproject_decal_3d",
        "uv_bake_patch_3d",
        "multiplane_2_5d_blocking",
    }
)

_IDENTITY_MAT4_COL_MAJOR: tuple[float, ...] = (
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
)

_MOVING_CAMERA_HINT = (
    "Use camera_reproject_decal_3d or uv_bake_patch_3d for moving-camera shots "
    "to guarantee temporal consistency"
)

_DEFAULT_MULTIPLANE_PROMPT = (
    "Decompose scene into depth-ordered RGBA layers without re-centering, zooming, or cropping."
)


@dataclass(frozen=True)
class SceneLayerNb3Request:
    """Request contract for 3D scene-layer <-> Nano Banana 3 bridge (DESIGN-0146-03 §2.2)."""

    stack_id: str
    edit_mode: EditMode
    prompt: str
    target_layer_rgba_path: str
    cryptomatte_mask_png_path: str | None = None
    camera_view_proj: tuple[float, ...] | None = None
    camera_is_moving: bool = False
    frame_count: int = 1
    output_resolution: Literal["2K", "4K", "8K"] = "4K"
    commercial_allowed: bool = True
    training_allowed: bool = False
    output_dir: str | None = None
    target_prim_ids: tuple[str, ...] = ()
    ref_camera_pos_ws: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ref_depth_exr_uri: str = ""
    depth_bias_m: float = 0.005
    grazing_cos_inner: float = 0.50
    grazing_cos_outer: float = 0.1736
    grazing_angle_fade_cos: float = 0.1736
    blend_opacity: float = 1.0
    camera_view_proj_ref: str = ""
    enforce_visible_pixel_lock: bool = True
    enable_upscale: bool = True
    layer_depths_m: tuple[float, ...] = ()
    camera_fov_y_deg: float = 39.6
    promote_foreground_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class SceneLayerNb3Result:
    """Output contract returned by :class:`SceneLayerNb3Bridge` (DESIGN-0146-03 §2.2)."""

    edited_rgba_png_path: str
    unmasked_drift_delta_e00: float
    projective_decal_ir_json: str | None
    multiplane_cards_manifest_json: str | None
    gpu_slots_allocated: int = 0
    training_allowed: bool = False
    sidecar_meta_path: str = ""
    max_abs_unmasked_diff: int = 0
    upscale_applied: bool = False
    promoted_foreground_results: tuple[dict[str, Any], ...] = ()


def _sanitize_slug(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw.strip()).strip("._")
    return cleaned or "scene_layer"


def _compute_aspect_ratio_str(width: int, height: int) -> str:
    return quantize_nb3_aspect_ratio(width, height)


def verify_unmasked_zero_drift(
    orig_rgba: np.ndarray,
    candidate_rgba: np.ndarray,
    mask_bool: np.ndarray,
) -> tuple[int, float]:
    """Assert bit-exact zero unmasked drift (``max_abs_diff == 0`` & ``ΔE00 == 0.0``, NEG-241-08).

    Returns ``(max_abs_diff, unmasked_drift_delta_e00)`` when verified clean, or raises
    :class:`ContractValidationError` fail-closed before any artifact is written to disk.
    """
    if orig_rgba.shape != candidate_rgba.shape:
        raise ContractValidationError(
            f"NEG-241-08 shape mismatch: orig={orig_rgba.shape} != edited={candidate_rgba.shape}.",
            agent_fix_hint="Ensure edited RGBA dimensions and channel count match the base layer.",
        )
    if mask_bool.shape != orig_rgba.shape[:2]:
        raise ContractValidationError(
            f"NEG-241-08 mask shape mismatch: mask={mask_bool.shape} != image={orig_rgba.shape[:2]}.",
            agent_fix_hint="Align 3D Cryptomatte binary mask shape with the base RGBA layer.",
        )

    unmasked = ~mask_bool
    if not np.any(unmasked):
        return 0, 0.0

    orig_unmasked = orig_rgba[unmasked].astype(np.int16)
    cand_unmasked = candidate_rgba[unmasked].astype(np.int16)
    max_abs_diff = int(np.max(np.abs(cand_unmasked - orig_unmasked)))
    drift_de00 = _compute_unmasked_drift_de00(orig_rgba, candidate_rgba, unmasked)

    if max_abs_diff != 0 or drift_de00 != 0.0:
        raise ContractValidationError(
            f"NEG-241-08 unmasked pixel drift detected: max_abs_diff={max_abs_diff}, "
            f"unmasked_drift_delta_e00={drift_de00:.6f} (must be strictly 0 / 0.0).",
            agent_fix_hint=(
                "Enable enforce_visible_pixel_lock=True so np.where(mask > 127, edited, orig) "
                "hard-locks all unmasked RGBA pixels before disk export."
            ),
            details={
                "max_abs_diff": max_abs_diff,
                "unmasked_drift_delta_e00": drift_de00,
                "rule": "NEG-241-08",
            },
        )
    return max_abs_diff, drift_de00


def _write_sidecar_meta(
    artifact_path: Path,
    *,
    stack_id: str,
    edit_mode: str,
    commercial_allowed: bool,
    unmasked_drift_delta_e00: float,
    max_abs_unmasked_diff: int,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write mandatory ``.meta.json`` anti-distillation sidecar alongside *artifact_path*."""
    sidecar_path = Path(f"{artifact_path}.meta.json")
    artifact_sha256 = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "stack_id": stack_id,
        "edit_mode": edit_mode,
        "source_provider": NB3_MODEL_ID,
        "execution_plane": "cloud_http",
        "gpu_slots_allocated": 0,
        "commercial_allowed": bool(commercial_allowed),
        "training_allowed": False,
        "unmasked_drift_delta_e00": float(unmasked_drift_delta_e00),
        "max_abs_unmasked_diff": int(max_abs_unmasked_diff),
        "anti_distillation_rule": "NEG-241-07a/NEG-EV03/NEG-BP03",
        "artifact_sha256": artifact_sha256,
    }
    if extra:
        payload.update(extra)
    sidecar_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return sidecar_path


class SceneLayerNb3Bridge:
    """Stateless 3D Scene-Layer <-> Nano Banana 3 bidirectional bridge (DESIGN-0146-03)."""

    def __init__(
        self,
        adapter: NanoBanana3Adapter | None = None,
        settler_fn: SettlerFn | None = None,
    ) -> None:
        self._adapter = adapter or NanoBanana3Adapter()
        self._settler_fn = settler_fn

    def execute(self, req: SceneLayerNb3Request) -> SceneLayerNb3Result:
        """Validate compliance guards and run either forward 3D layer edit or reverse 2.5D blocking."""
        # Guard 1 (NEG-241-07a): Unconditional anti-distillation lock (ExitCode 42)
        if req.training_allowed:
            raise AntiDistillationViolationError(
                f"NEG-241-07a violation: stack '{req.stack_id}' requested training_allowed=True "
                f"for closed API provider '{NB3_MODEL_ID}'.",
                details={
                    "stack_id": req.stack_id,
                    "source_provider": NB3_MODEL_ID,
                    "training_allowed": True,
                    "rule": "NEG-241-07a",
                },
            )

        if req.edit_mode not in _VALID_EDIT_MODES:
            raise ContractValidationError(
                f"Unsupported edit_mode={req.edit_mode!r}; expected one of {sorted(_VALID_EDIT_MODES)}.",
                agent_fix_hint="Choose a valid EditMode literal from SceneLayerNb3Bridge.",
            )

        if req.frame_count < 1:
            raise ContractValidationError(
                f"frame_count must be >= 1, got {req.frame_count}.",
                agent_fix_hint="Set frame_count to a positive integer.",
            )

        # Guard 2 (NEG-241-07b): Block unanchored 2D frame edits on moving-camera shots (ExitCode 43)
        if (
            req.frame_count > 1
            and req.camera_is_moving
            and req.edit_mode == "hard_mask_recomposite_2d"
        ):
            raise UnanchoredMovingCameraEditError(
                f"NEG-241-07b violation: stack '{req.stack_id}' requested unanchored 2D "
                f"hard_mask_recomposite_2d across {req.frame_count} moving-camera frames.",
                agent_fix_hint=_MOVING_CAMERA_HINT,
                details={
                    "stack_id": req.stack_id,
                    "edit_mode": req.edit_mode,
                    "frame_count": req.frame_count,
                    "camera_is_moving": req.camera_is_moving,
                    "rule": "NEG-241-07b",
                },
            )

        # Guard 2b (R241R-23): Moving-camera 3D decal/UV reprojection MUST supply camera_view_proj (ExitCode 43)
        if (
            req.camera_is_moving
            and req.edit_mode in ("camera_reproject_decal_3d", "uv_bake_patch_3d")
            and req.camera_view_proj is None
        ):
            raise UnanchoredMovingCameraEditError(
                f"NEG-241-07b violation: stack '{req.stack_id}' requested moving-camera "
                f"{req.edit_mode} without a valid 16-float camera_view_proj matrix.",
                agent_fix_hint=(
                    "Provide an explicit 16-float column-major camera_view_proj matrix for "
                    "moving-camera camera_reproject_decal_3d or uv_bake_patch_3d edits."
                ),
                details={
                    "stack_id": req.stack_id,
                    "edit_mode": req.edit_mode,
                    "camera_is_moving": req.camera_is_moving,
                    "camera_view_proj": None,
                    "rule": "NEG-241-07b",
                },
            )

        if req.camera_view_proj is not None and (
            len(req.camera_view_proj) != 16
            or not all(math.isfinite(float(v)) for v in req.camera_view_proj)
        ):
            raise ContractValidationError(
                "camera_view_proj must contain exactly 16 finite floats (column-major 4x4 matrix).",
                agent_fix_hint="Pass a 16-float column-major View-Projection matrix or None.",
            )

        if req.edit_mode == "multiplane_2_5d_blocking":
            return self._execute_reverse_multiplane(req)
        return self._execute_forward_layer_edit(req)

    def _resolve_output_dir(self, req: SceneLayerNb3Request) -> Path:
        out_dir = (
            Path(req.output_dir)
            if req.output_dir is not None
            else Path(req.target_layer_rgba_path).parent
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def _execute_forward_layer_edit(self, req: SceneLayerNb3Request) -> SceneLayerNb3Result:
        if not req.cryptomatte_mask_png_path:
            raise ContractValidationError(
                f"Forward edit_mode={req.edit_mode!r} requires cryptomatte_mask_png_path.",
                agent_fix_hint="Export an exact 3D Cryptomatte binary mask PNG aligned to target_layer_rgba_path.",
            )

        target_path = Path(req.target_layer_rgba_path)
        mask_path = Path(req.cryptomatte_mask_png_path)
        if not mask_path.is_file():
            raise AssetNotFoundError(
                f"Cryptomatte mask PNG not found: {mask_path}",
                agent_fix_hint="Verify cryptomatte_mask_png_path exists on disk.",
            )

        orig_rgba = load_exif_normalized_rgba(target_path)
        mask_u8 = load_exif_normalized_mask(mask_path)

        orig_h, orig_w = orig_rgba.shape[:2]
        mask_h, mask_w = mask_u8.shape[:2]
        if (mask_h, mask_w) != (orig_h, orig_w):
            raise ContractValidationError(
                f"3D Cryptomatte mask dimensions {mask_w}x{mask_h} != "
                f"target_layer_rgba dimensions {orig_w}x{orig_h}.",
                agent_fix_hint="Export Cryptomatte mask at the exact EXIF-normalized base layer resolution.",
            )

        orig_mask_bool = mask_u8[..., 0] > NB3_HARD_MASK_THRESHOLD

        # Defensive <= 2K scaling for NB3 hard_mask contract (NB3-FIX-01)
        work_rgba = orig_rgba
        work_mask_bool = orig_mask_bool
        if max(orig_h, orig_w) > NB3_DEFENSIVE_HARD_MASK_MAX_PX:
            scale = NB3_DEFENSIVE_HARD_MASK_MAX_PX / float(max(orig_h, orig_w))
            work_h = max(1, round(orig_h * scale))
            work_w = max(1, round(orig_w * scale))
            work_rgba = resize_rgba_lanczos(orig_rgba, work_h, work_w)
            work_mask_bool = resize_mask_nearest(orig_mask_bool, work_h, work_w)

        work_mask_u8 = np.where(work_mask_bool, 255, 0).astype(np.uint8)
        base_png_bytes = encode_png_stdlib(work_rgba)
        mask_png_bytes = encode_png_stdlib(work_mask_u8)
        aspect_ratio = _compute_aspect_ratio_str(work_rgba.shape[1], work_rgba.shape[0])

        hm_art = self._adapter.invoke(
            NB3RequestSpec(
                task_mode="hard_mask",
                prompt=req.prompt,
                references=(
                    NB3ReferenceImage(png_bytes=base_png_bytes, reference_type="base_image"),
                    NB3ReferenceImage(png_bytes=mask_png_bytes, reference_type="mask"),
                ),
                image_size="2K",
                aspect_ratio=aspect_ratio,
                mime_type="image/png",
                enforce_visible_pixel_lock=req.enforce_visible_pixel_lock,
            )
        )
        if not hm_art.images_png:
            raise ContractValidationError(
                "NB3 hard_mask response returned zero PNG images.",
                agent_fix_hint="Inspect NB3 transport/response payload and retry hard_mask invocation.",
            )

        edited_rgba = decode_png_bytes_to_rgba(hm_art.images_png[0])
        if edited_rgba.shape[:2] != work_rgba.shape[:2]:
            raise ContractValidationError(
                f"NB3 hard_mask output shape {edited_rgba.shape[:2]} != input shape {work_rgba.shape[:2]}.",
                agent_fix_hint="Ensure NB3 hard_mask preserves exact base_image pixel dimensions.",
            )

        if req.enforce_visible_pixel_lock:
            edited_rgba = np.where(work_mask_bool[..., None], edited_rgba, work_rgba).astype(
                np.uint8
            )

        # NEG-241-08: Fail closed BEFORE writing to disk if any unmasked pixel drifted
        max_abs_diff, drift_de00 = verify_unmasked_zero_drift(
            work_rgba,
            edited_rgba,
            work_mask_bool,
        )

        # Optional 4K/8K upscale + exact re-mask lock
        upscale_applied = False
        final_rgba = edited_rgba
        if req.enable_upscale and req.output_resolution in ("4K", "8K"):
            cur_png = encode_png_stdlib(final_rgba)
            cur_h, cur_w = final_rgba.shape[:2]

            if req.output_resolution == "8K" and max(cur_h, cur_w) < NB3_MIN_2K_PX:
                # Honor NB3-FIX-04 (1K -> 8K jump forbidden): step through 4K first
                step4k_art = self._adapter.invoke(
                    NB3RequestSpec(
                        task_mode="upscale",
                        prompt="",
                        aspect_ratio=None,
                        image_size="4K",
                        references=(NB3ReferenceImage(png_bytes=cur_png),),
                    )
                )
                if not step4k_art.images_png:
                    raise ContractValidationError("NB3 intermediate 4K upscale returned no images.")
                cur_png = step4k_art.images_png[0]

            up_art = self._adapter.invoke(
                NB3RequestSpec(
                    task_mode="upscale",
                    prompt="",
                    aspect_ratio=None,
                    image_size=req.output_resolution,
                    references=(NB3ReferenceImage(png_bytes=cur_png),),
                )
            )
            if not up_art.images_png:
                raise ContractValidationError(
                    f"NB3 upscale ({req.output_resolution}) response returned zero PNG images.",
                    agent_fix_hint="Retry upscale invocation or inspect NB3 transport output.",
                )
            upscaled_rgba = decode_png_bytes_to_rgba(up_art.images_png[0])
            up_h, up_w = upscaled_rgba.shape[:2]
            ref_orig_up = (
                orig_rgba
                if (orig_h, orig_w) == (up_h, up_w)
                else resize_rgba_lanczos(orig_rgba, up_h, up_w)
            )
            ref_mask_up = (
                orig_mask_bool
                if (orig_h, orig_w) == (up_h, up_w)
                else resize_mask_nearest(orig_mask_bool, up_h, up_w)
            )
            if req.enforce_visible_pixel_lock:
                upscaled_rgba = np.where(ref_mask_up[..., None], upscaled_rgba, ref_orig_up).astype(
                    np.uint8
                )
            max_abs_diff, drift_de00 = verify_unmasked_zero_drift(
                ref_orig_up,
                upscaled_rgba,
                ref_mask_up,
            )
            final_rgba = upscaled_rgba
            upscale_applied = True
        elif final_rgba.shape[:2] != (orig_h, orig_w):
            # > 2K source with enable_upscale=False (or 2K target): composite masked edit back onto
            # full original resolution canvas so unmasked high-res pixels are never degraded.
            edited_full = resize_rgba_lanczos(edited_rgba, orig_h, orig_w)
            if req.enforce_visible_pixel_lock:
                final_rgba = np.where(orig_mask_bool[..., None], edited_full, orig_rgba).astype(
                    np.uint8
                )
            else:
                final_rgba = edited_full
            max_abs_diff, drift_de00 = verify_unmasked_zero_drift(
                orig_rgba,
                final_rgba,
                orig_mask_bool,
            )

        out_dir = self._resolve_output_dir(req)
        slug = _sanitize_slug(req.stack_id)
        out_png_path = out_dir / f"{slug}_nb3_edited.png"
        out_png_path.write_bytes(encode_png_stdlib(final_rgba))

        sidecar_path = _write_sidecar_meta(
            out_png_path,
            stack_id=req.stack_id,
            edit_mode=req.edit_mode,
            commercial_allowed=req.commercial_allowed,
            unmasked_drift_delta_e00=drift_de00,
            max_abs_unmasked_diff=max_abs_diff,
            extra={
                "output_resolution": req.output_resolution,
                "upscale_applied": upscale_applied,
                "width": int(final_rgba.shape[1]),
                "height": int(final_rgba.shape[0]),
                "channels": int(final_rgba.shape[2]),
            },
        )

        decal_json: str | None = None
        if req.edit_mode in ("camera_reproject_decal_3d", "uv_bake_patch_3d"):
            if req.camera_is_moving and req.camera_view_proj is None:
                raise UnanchoredMovingCameraEditError(
                    f"NEG-241-07b violation: moving-camera {req.edit_mode} requires camera_view_proj.",
                    details={"stack_id": req.stack_id, "edit_mode": req.edit_mode},
                )
            view_proj = list(
                req.camera_view_proj
                if req.camera_view_proj is not None
                else _IDENTITY_MAT4_COL_MAJOR
            )
            decal_ir: dict[str, Any] = {
                "schema_version": "1.0.0",
                "decal_id": f"decal_{slug}",
                "projection_mode": req.edit_mode,
                "target_prim_ids": list(req.target_prim_ids) or [f"/World/{slug}"],
                "camera_view_proj_ref": req.camera_view_proj_ref
                or f"camera://{slug}/ref_view_proj",
                "ref_view_proj_col_major": view_proj,
                "ref_camera_pos_ws": [float(c) for c in req.ref_camera_pos_ws],
                "projected_rgba_tex_uri": str(out_png_path),
                "ref_depth_exr_uri": req.ref_depth_exr_uri,
                "depth_bias_m": float(req.depth_bias_m),
                "grazing_cos_inner": float(req.grazing_cos_inner),
                "grazing_cos_outer": float(req.grazing_cos_outer),
                "grazing_angle_fade_cos": float(req.grazing_angle_fade_cos),
                "blend_opacity": float(req.blend_opacity),
                "commercial_allowed": bool(req.commercial_allowed),
                "training_allowed": False,
                "source_provider": NB3_MODEL_ID,
                "gpu_slots_allocated": 0,
            }
            decal_json = json.dumps(decal_ir, sort_keys=True)

        return SceneLayerNb3Result(
            edited_rgba_png_path=str(out_png_path),
            unmasked_drift_delta_e00=drift_de00,
            projective_decal_ir_json=decal_json,
            multiplane_cards_manifest_json=None,
            gpu_slots_allocated=0,
            training_allowed=False,
            sidecar_meta_path=str(sidecar_path),
            max_abs_unmasked_diff=max_abs_diff,
            upscale_applied=upscale_applied,
        )

    def _execute_reverse_multiplane(self, req: SceneLayerNb3Request) -> SceneLayerNb3Result:
        source_path = Path(req.target_layer_rgba_path)
        source_rgba = load_exif_normalized_rgba(source_path)
        src_h, src_w = source_rgba.shape[:2]
        aspect_float = float(src_w) / float(max(1, src_h))
        aspect_ratio = _compute_aspect_ratio_str(src_w, src_h)
        source_png_bytes = encode_png_stdlib(source_rgba)

        if not (0.0 < req.camera_fov_y_deg < 180.0):
            raise ContractValidationError(
                f"camera_fov_y_deg must be in (0, 180), got {req.camera_fov_y_deg}.",
                agent_fix_hint="Provide a valid pinhole vertical FOV in degrees (e.g. 39.6).",
            )

        ld_art = self._adapter.invoke(
            NB3RequestSpec(
                task_mode="layer_decomposition",
                prompt=req.prompt or _DEFAULT_MULTIPLANE_PROMPT,
                references=(
                    NB3ReferenceImage(png_bytes=source_png_bytes, reference_type="reference"),
                ),
                image_size=req.output_resolution,
                aspect_ratio=aspect_ratio,
                background="auto",
                mime_type="image/png",
                thinking_level="high",
            )
        )
        if not ld_art.images_png:
            raise ContractValidationError(
                "NB3 layer_decomposition response returned zero RGBA layer PNGs.",
                agent_fix_hint="Ensure NB3 layer_decomposition emits >= 1 RGBA layer PNG.",
            )

        n_layers = len(ld_art.images_png)
        invalid_promote_indices = [
            idx for idx in req.promote_foreground_indices if idx < 0 or idx >= n_layers
        ]
        if invalid_promote_indices:
            raise ContractValidationError(
                f"promote_foreground_indices contains out-of-bounds indices "
                f"{invalid_promote_indices} for {n_layers} decomposed layers "
                f"(valid range: 0..{n_layers - 1}).",
                agent_fix_hint=(
                    f"Provide promote_foreground_indices strictly within [0, {n_layers - 1}]."
                ),
                details={
                    "invalid_indices": invalid_promote_indices,
                    "n_layers": n_layers,
                },
            )
        if req.layer_depths_m:
            if len(req.layer_depths_m) != n_layers:
                raise ContractValidationError(
                    f"layer_depths_m length ({len(req.layer_depths_m)}) != decomposed layers ({n_layers}).",
                    agent_fix_hint="Match layer_depths_m count to the decomposed RGBA layer count or leave empty.",
                )
            raw_depths = [float(z) for z in req.layer_depths_m]
            if any(not math.isfinite(z) or z <= 0.0 for z in raw_depths):
                raise ContractValidationError(
                    "All layer_depths_m entries must be finite positive distances in meters.",
                    agent_fix_hint="Provide positive depth distances in [2.0, 2000.0] meters.",
                )
        elif n_layers == 1:
            raw_depths = [50.0]
        else:
            # Deterministic far-to-near log-spaced depths in [4.0 m, 200.0 m]
            raw_depths = [
                round(float(z), 4) for z in np.geomspace(200.0, 4.0, num=n_layers, dtype=np.float64)
            ]

        # Pair layers with depths and sort far-to-near (largest z_distance_m = Layer 0 background)
        decoded_layers = [decode_png_bytes_to_rgba(b) for b in ld_art.images_png]
        ordered_pairs = sorted(
            enumerate(zip(decoded_layers, raw_depths, strict=True)),
            key=lambda item: item[1][1],
            reverse=True,
        )

        out_dir = self._resolve_output_dir(req)
        slug = _sanitize_slug(req.stack_id)
        tan_half_fov = math.tan(math.radians(req.camera_fov_y_deg) * 0.5)
        promote_set = set(req.promote_foreground_indices)

        manifest_layers: list[dict[str, Any]] = []
        ordered_rgba_arrays: list[np.ndarray] = []
        promoted_results: list[dict[str, Any]] = []

        for ordered_idx, (_orig_idx, (layer_rgba, z_m)) in enumerate(ordered_pairs):
            ordered_rgba_arrays.append(layer_rgba)
            layer_png_path = out_dir / f"{slug}_layer_{ordered_idx:02d}.png"
            layer_png_path.write_bytes(encode_png_stdlib(layer_rgba))

            world_h = round(2.0 * z_m * tan_half_fov, 6)
            world_w = round(aspect_float * world_h, 6)
            is_promoted = (ordered_idx in promote_set) and (self._settler_fn is not None)
            keep_as_matte_card = not is_promoted

            layer_sidecar = _write_sidecar_meta(
                layer_png_path,
                stack_id=req.stack_id,
                edit_mode=req.edit_mode,
                commercial_allowed=req.commercial_allowed,
                unmasked_drift_delta_e00=0.0,
                max_abs_unmasked_diff=0,
                extra={
                    "layer_index": ordered_idx,
                    "z_distance_m": z_m,
                    "keep_as_matte_card": keep_as_matte_card,
                },
            )

            card_entry: dict[str, Any] = {
                "layer_index": ordered_idx,
                "layer_id": f"{slug}_layer_{ordered_idx:02d}",
                "rgba_png_path": str(layer_png_path),
                "sidecar_meta_path": str(layer_sidecar),
                "z_distance_m": z_m,
                "world_width_m": world_w,
                "world_height_m": world_h,
                "keep_as_matte_card": keep_as_matte_card,
                "commercial_allowed": bool(req.commercial_allowed),
                "training_allowed": False,
            }

            if is_promoted and self._settler_fn is not None:
                settled = self._settler_fn(dict(card_entry))
                card_entry["settled_placement"] = settled
                promoted_results.append(settled)

            manifest_layers.append(card_entry)

        composite_rgba = alpha_composite_back_to_front(ordered_rgba_arrays)
        composite_png_path = out_dir / f"{slug}_multiplane_composite.png"
        composite_png_path.write_bytes(encode_png_stdlib(composite_rgba))
        composite_sidecar = _write_sidecar_meta(
            composite_png_path,
            stack_id=req.stack_id,
            edit_mode=req.edit_mode,
            commercial_allowed=req.commercial_allowed,
            unmasked_drift_delta_e00=0.0,
            max_abs_unmasked_diff=0,
            extra={"layer_count": len(manifest_layers)},
        )

        manifest: dict[str, Any] = {
            "schema_version": "1.0.0",
            "stack_id": req.stack_id,
            "source_provider": NB3_MODEL_ID,
            "execution_plane": "cloud_http",
            "gpu_slots_allocated": 0,
            "commercial_allowed": bool(req.commercial_allowed),
            "training_allowed": False,
            "camera_fov_y_deg": float(req.camera_fov_y_deg),
            "aspect_ratio": round(aspect_float, 6),
            "depth_order": "far_to_near",
            "layers": manifest_layers,
        }
        manifest_json = json.dumps(manifest, sort_keys=True)

        return SceneLayerNb3Result(
            edited_rgba_png_path=str(composite_png_path),
            unmasked_drift_delta_e00=0.0,
            projective_decal_ir_json=None,
            multiplane_cards_manifest_json=manifest_json,
            gpu_slots_allocated=0,
            training_allowed=False,
            sidecar_meta_path=str(composite_sidecar),
            max_abs_unmasked_diff=0,
            upscale_applied=False,
            promoted_foreground_results=tuple(promoted_results),
        )


__all__ = [
    "NB3_STANDARD_ASPECT_RATIOS",
    "EditMode",
    "SceneLayerNb3Bridge",
    "SceneLayerNb3Request",
    "SceneLayerNb3Result",
    "SettlerFn",
    "quantize_nb3_aspect_ratio",
    "verify_unmasked_zero_drift",
]
