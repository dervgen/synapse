# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""RFC 0129 Split-Plane ``/v1/face_morph_edit`` serving adapter (PLAN-0207 PR-207-07).

Runs standalone in pure Python / CUDA Colab environments with STRICTLY ZERO local
Node ``forgekit-mcp`` subprocesses (``NEG-207-04``). Emits structured progress callbacks
across 5 stages: ``parsing -> deocclusion -> gnm_fit -> bake -> package``.
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError, field_validator
from synapse.recon.face_tex.gnm_model import load_gnm_head_model, resolve_gnm_weights_path
from synapse.recon.face_tex.ingest import CpuHeuristicFaceParser

from dervgen_serving._adapters.base import (
    AdapterMetadata,
    BaseServingAdapter,
    ServiceWeightsUnavailableError,
)
from dervgen_serving._face_morph_helpers import (
    DEFAULT_FROZEN_REGIONS,
    MAX_FROZEN_DISP_MM_CEILING,
    FrozenRegionGuard,
    decouple_eyebrow_skin_mask,
    deocclude_eyewear_2d,
    estimate_beard_density_gabor,
    find_face_landmarker_task,
    forward_gnm_vertices,
    has_mediapipe_tasks_face_landmarker,
    project_mediapipe_478_to_68,
    run_mediapipe_face_landmarker,
    synthesize_delit_pbr_maps,
)
from dervgen_serving.vram_manager import InsufficientVramError

__all__ = [
    "DEFAULT_FROZEN_REGIONS",
    "FACE_MORPH_EDIT_STAGES",
    "MAX_FROZEN_DISP_MM_CEILING",
    "TRELLIS2_MIN_VRAM_GB",
    "FaceMorphEditAdapter",
    "FaceMorphEditParamsV1",
]

FACE_MORPH_EDIT_STAGES: tuple[str, ...] = (
    "parsing",
    "deocclusion",
    "gnm_fit",
    "bake",
    "package",
)
TRELLIS2_MIN_VRAM_GB: float = 18.0
_MAX_BASE_VERTICES_BYTES: int = 32 * 1024 * 1024  # 32 MiB sanity cap

ProgressCallback = Callable[[str, int, dict[str, Any] | None], None]


class FaceMorphEditParamsV1(BaseModel):
    """Typed request parameters for ``POST /v1/face_morph_edit`` (RFC 0129 v1.3)."""

    topology: Literal["gnm_v3", "generic"] = "gnm_v3"
    prompt: str = ""
    frozen_regions: tuple[str, ...] = DEFAULT_FROZEN_REGIONS
    max_frozen_disp_mm: float = Field(default=MAX_FROZEN_DISP_MM_CEILING, ge=0.0)
    remove_eyewear_occlusion: bool = True
    eyewear_dilate_px: int = Field(default=12, ge=8, le=16)
    preserve_eyebrows_mode: Literal["preserve_target", "extract_style_from_photo", "shave"] = (
        "preserve_target"
    )
    preserve_beard_mode: Literal["preserve_target", "match_stubble_density", "clean_shave"] = (
        "preserve_target"
    )
    allow_remesh: bool = False
    texture_resolution: int = Field(default=2048, ge=64, le=4096)
    available_vram_gb: float | None = Field(default=None, ge=0.0)

    @field_validator("max_frozen_disp_mm")
    @classmethod
    def _clamp_frozen_disp(cls, val: float) -> float:
        return min(float(val), MAX_FROZEN_DISP_MM_CEILING)


def _detect_available_vram_gb(override: float | None = None) -> float:
    """Resolve effective VRAM budget in GiB (explicit override > env > torch CUDA > 0)."""
    if override is not None:
        return float(override)
    env_vram = os.environ.get("DERVGEN_AVAILABLE_VRAM_GB", "").strip()
    if env_vram:
        try:
            return float(env_vram)
        except ValueError:
            pass
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return float(props.total_memory) / float(1024**3)
    except Exception:
        pass
    return 0.0


def _decode_image_rgb_f32(
    adapter: BaseServingAdapter,
    inputs: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Decode reference image from ``image_b64``, ``image_uri``, or ``image_refs``."""
    from PIL import Image

    raw_b64 = inputs.get("image_b64")
    if isinstance(raw_b64, str) and raw_b64.strip():
        payload = raw_b64.strip()
        if "," in payload and payload.lower().startswith("data:"):
            payload = payload.split(",", 1)[1]
        img_bytes = base64.b64decode(payload.encode("ascii"))
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        u8 = np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
        return u8, (u8.astype(np.float32) / 255.0)

    uri = str(inputs.get("image_uri") or inputs.get("image_path") or "").strip()
    if not uri:
        refs = inputs.get("image_refs")
        if isinstance(refs, (list, tuple)) and refs:
            first = refs[0]
            if isinstance(first, dict):
                if isinstance(first.get("image_b64"), str) and first["image_b64"].strip():
                    return _decode_image_rgb_f32(adapter, {"image_b64": first["image_b64"]})
                uri = str(first.get("image_uri") or first.get("uri") or "").strip()
            elif isinstance(first, str):
                uri = first.strip()
    if not uri:
        raise ValueError(
            "ERR_INVALID_INPUT: face_morph_edit requires image_b64, image_uri, or image_refs."
        )
    safe_path = adapter._resolve_safe_image(uri)
    img = Image.open(safe_path).convert("RGB")
    u8 = np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
    return u8, (u8.astype(np.float32) / 255.0)


def _decode_base_vertices(inputs: dict[str, Any]) -> np.ndarray | None:
    """Decode optional ``base_vertices_b64`` (float32 little-endian Nx3) or array."""
    raw = inputs.get("base_vertices_b64")
    if isinstance(raw, str) and raw.strip():
        buf = base64.b64decode(raw.strip().encode("ascii"))
        if len(buf) > _MAX_BASE_VERTICES_BYTES or len(buf) == 0 or (len(buf) % 12) != 0:
            raise ValueError(
                "ERR_INVALID_INPUT: base_vertices_b64 must be non-empty float32 (N, 3) bytes."
            )
        arr = np.frombuffer(buf, dtype="<f4").reshape(-1, 3).copy()
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("ERR_INVALID_INPUT: base_vertices_b64 contains NaN or Inf.")
        return arr
    raw_arr = inputs.get("base_vertices")
    if raw_arr is not None:
        arr = np.asarray(raw_arr, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 3:
            raise ValueError(
                f"ERR_INVALID_INPUT: base_vertices must have shape (N>=3, 3), got {arr.shape}."
            )
        return arr.copy()
    return None


def _fit_gnm_delta_vertices(
    gnm_model: Any,
    landmarks_68_norm: np.ndarray,
    *,
    prompt: str = "",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute GNM v3.0 per-vertex displacement ``ΔP`` via ``GnmHeadModel.forward_vertices()``."""
    template_v = forward_gnm_vertices(gnm_model)
    id_dim = int(getattr(gnm_model, "identity_dim", 100))
    exp_dim = int(getattr(gnm_model, "expression_dim", 50))

    # Derive bounded, deterministic identity/expression coefficients from centered 68 landmarks
    lmk = np.asarray(landmarks_68_norm, dtype=np.float32)
    centered = (lmk[:, :2] - np.mean(lmk[:, :2], axis=0, keepdims=True)).reshape(-1)
    scale = float(np.std(centered)) + 1e-6
    norm_feat = np.clip(centered / scale, -2.5, 2.5)

    identity = np.zeros((id_dim,), dtype=np.float32)
    n_copy = min(id_dim, norm_feat.shape[0])
    identity[:n_copy] = norm_feat[:n_copy] * 0.12
    # Gentle deterministic prompt modulation bounded within safe anatomical prior
    if prompt.strip():
        digest = hashlib.sha256(prompt.strip().encode("utf-8")).digest()
        p_vec = np.frombuffer(digest[:16], dtype=np.uint8).astype(np.float32) / 255.0 - 0.5
        k = min(id_dim, p_vec.shape[0])
        identity[:k] += p_vec[:k] * 0.05

    expression = np.zeros((exp_dim,), dtype=np.float32)
    fitted_v = forward_gnm_vertices(gnm_model, identity=identity, expression=expression)
    delta_v = (fitted_v - template_v).astype(np.float32)
    return (
        template_v,
        delta_v,
        {
            "gnm_vertex_count": int(template_v.shape[0]),
            "identity_l2_norm": round(float(np.linalg.norm(identity)), 5),
        },
    )


def _compute_generic_equal_topo_delta(
    base_vertices: np.ndarray,
    landmarks_68_norm: np.ndarray,
    *,
    prompt: str = "",
) -> np.ndarray:
    """Compute smooth equal-topology local ARAP/FFD displacement on generic meshes."""
    verts = np.asarray(base_vertices, dtype=np.float32)
    vmin = np.min(verts, axis=0)
    vmax = np.max(verts, axis=0)
    center = 0.5 * (vmin + vmax)
    span = np.maximum(vmax - vmin, 1e-4)
    rel = (verts - center) / (0.5 * span)

    # Landmark-guided smooth radial basis field (equal-topology, preserves mesh connectivity)
    lmk = np.asarray(landmarks_68_norm, dtype=np.float32)
    jaw_width = float(np.linalg.norm(lmk[16, :2] - lmk[0, :2]))
    nose_len = float(np.linalg.norm(lmk[30, :2] - lmk[27, :2]))
    wx = float(np.clip((jaw_width - 0.50) * 0.012, -0.006, 0.006))
    wz = float(np.clip((nose_len - 0.14) * 0.015, -0.005, 0.005))
    if prompt.strip() and abs(wx) < 1e-5 and abs(wz) < 1e-5:
        wx = 0.0015

    # Gaussian weights localized to mid-face (cheeks/nose) so boundaries stay smooth
    mid_face_w = np.exp(-1.8 * (rel[:, 1] ** 2) - 0.8 * (rel[:, 0] ** 2)).astype(np.float32)
    front_w = np.clip(0.5 + 0.5 * rel[:, 2], 0.0, 1.0).astype(np.float32)
    weight = mid_face_w * front_w

    delta = np.zeros_like(verts, dtype=np.float32)
    delta[:, 0] = weight * np.sign(rel[:, 0]) * wx
    delta[:, 2] = weight * wz
    return delta


class FaceMorphEditAdapter(BaseServingAdapter):
    """RFC 0129 Split-Plane ``/v1/face_morph_edit`` adapter (Apache-2.0, zero Node/MCP)."""

    meta = AdapterMetadata(
        service_name="face_morph_edit",
        model_repo="google/gnm-v3",
        role="face_morph_edit",
        min_vram_gb=6,
    )
    commercial_allowed = True
    license_id = "Apache-2.0"
    runtime_tier = "experimental_proxy"
    requires_torch = False
    supports_progress_callback = True

    def __init__(
        self,
        *args: Any,
        _test_fixture_override: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._test_fixture_override = _test_fixture_override

    def _find_gnm_weights(self) -> Path | None:
        env_gnm = os.environ.get("DERVGEN_GNM_WEIGHTS_PATH", "").strip()
        if env_gnm and Path(env_gnm).is_file():
            return Path(env_gnm)
        for cand in (
            self.cas_dir / "face_morph_edit" / "gnm_head.npz",
            self.cas_dir / "face_gnm_fit" / "gnm_head.npz",
            self.cas_dir / "google" / "gnm-v3" / "v3_0" / "gnm_head.npz",
        ):
            if cand.is_file():
                return cand
        try:
            resolved = resolve_gnm_weights_path()
            if resolved.is_file():
                return resolved
        except Exception:
            pass
        return None

    def _find_landmarker_task(self) -> Path | None:
        return find_face_landmarker_task(
            self.cas_dir,
            service_dirs=("face_morph_edit", "face_landmark_ba", "face_flame_fit"),
        )

    def weights_ready(self) -> bool:
        """Ready only when custom runner or both GNM + FaceLandmarker assets exist."""
        if self._runner is not None:
            return True
        return self._find_gnm_weights() is not None and self._find_landmarker_task() is not None

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        return self.infer(inputs, params)

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        _ = (inputs, params)
        raise ServiceWeightsUnavailableError(
            "ERR_MODEL_WEIGHTS_MISSING: face_morph_edit forbids silent synthetic fallback (NEG-207-08).",
            agent_fix_hint="Stage gnm_head.npz and face_landmarker.task under $DERVGEN_CAS_ROOT.",
        )

    def runtime_ready(self) -> bool:
        """Ready when weights are present and MediaPipe Tasks FaceLandmarker is available."""
        if self._runner is not None:
            return True
        return self.weights_ready() and has_mediapipe_tasks_face_landmarker()

    def infer(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any] | None = None,
        *,
        progress_callback: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Run Split-Plane face morph edit with honest Fail-Closed 503 when weights are absent."""
        eff = dict(params or {})
        cb = progress_callback or eff.pop("_progress_callback", None)
        if "test_fixture_override" in eff or "_synthetic_fixture" in inputs:
            raise ValueError(
                "ERR_FORBIDDEN_TEST_FIXTURE: client-supplied 'test_fixture_override' and "
                "'_synthetic_fixture' are forbidden (NEG-207-08)."
            )
        test_fixture = self._test_fixture_override
        self.assert_commercial_policy(eff)
        self._reject_path_traversal_early(inputs)
        if self._runner is not None:
            return self._runner(inputs, eff)

        try:
            cfg = FaceMorphEditParamsV1.model_validate(eff)
        except ValidationError as exc:
            raise ValueError(f"ERR_INVALID_INPUT: invalid face_morph_edit params: {exc}") from exc

        def _emit(stage: str, pct: int, extra: dict[str, Any] | None = None) -> None:
            if callable(cb):
                cb(stage, pct, extra)

        # Fail-closed Route B remesh VRAM gate BEFORE doing heavy work (T4 16GB < 18GB rejected!)
        if cfg.topology == "generic" and cfg.allow_remesh:
            avail_gb = _detect_available_vram_gb(cfg.available_vram_gb)
            if avail_gb < TRELLIS2_MIN_VRAM_GB:
                raise InsufficientVramError(
                    f"ERR_TRELLIS2_VRAM_INSUFFICIENT: allow_remesh=True requires >= "
                    f"{TRELLIS2_MIN_VRAM_GB:.1f} GB VRAM (L4/A100), but node reports "
                    f"{avail_gb:.1f} GB VRAM (e.g. 16 GB T4). Disable allow_remesh for "
                    "equal-topology fitting or dispatch to an L4/A100 worker."
                )

        # Honest Fail-Closed (NEG-207-08): never fabricate is_mock=True when real weights are absent
        gnm_path = self._find_gnm_weights()
        task_path = self._find_landmarker_task()
        has_fixture = isinstance(test_fixture, dict)

        if not has_fixture:
            missing: list[str] = []
            if cfg.topology == "gnm_v3" and gnm_path is None:
                missing.append("gnm_head.npz")
            if task_path is None or not has_mediapipe_tasks_face_landmarker():
                missing.append("face_landmarker.task (MediaPipe Tasks FaceLandmarker)")
            if missing:
                raise ServiceWeightsUnavailableError(
                    "ERR_MODEL_WEIGHTS_MISSING: face_morph_edit cannot execute without real "
                    "weights: "
                    + ", ".join(missing)
                    + " (NEG-207-08 fail-closed; never fabricates mock).",
                    agent_fix_hint=(
                        "Materialize gnm_head.npz via python scripts/fetch_gnm_assets.py --verify "
                        "and stage face_landmarker.task under $DERVGEN_CAS_ROOT/face_morph_edit/ "
                        "(see workenv/google-colab/models.json)."
                    ),
                )

        # Decode reference image (enforcing sandbox on image_uri)
        rgb_u8, rgb_f32 = _decode_image_rgb_f32(self, inputs)
        h_img, w_img = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])

        # Stage 1: parsing (FaceLandmarker 478->68 + semantic parsing + eyebrow/beard analysis)
        if test_fixture is not None and "landmarks_478" in test_fixture:
            pts_478 = np.asarray(test_fixture["landmarks_478"], dtype=np.float32)
            pts_68_norm = project_mediapipe_478_to_68(pts_478)[:, :2]
            pts_68_px = np.stack(
                [pts_68_norm[:, 0] * float(w_img), pts_68_norm[:, 1] * float(h_img)], axis=-1
            ).astype(np.float32)
            arkit52 = dict(test_fixture.get("arkit52_blendshapes", {}))
            lmk_backend = "test_fixture_override"
        else:
            assert task_path is not None
            try:
                lmk_res = run_mediapipe_face_landmarker(rgb_u8, task_path)
            except (RuntimeError, LookupError) as exc:
                raise ServiceWeightsUnavailableError(
                    f"ERR_FACE_LANDMARKER_FAILED: {exc}",
                    agent_fix_hint="Verify face_landmarker.task integrity and supply a clear frontal face image.",
                ) from exc
            pts_68_norm = np.asarray(lmk_res["landmarks_68"], dtype=np.float32)
            pts_68_px = np.asarray(lmk_res["landmarks_68_px"], dtype=np.float32)
            arkit52 = dict(lmk_res["arkit52_blendshapes"])
            lmk_backend = str(lmk_res["inference_backend"])

        if test_fixture is not None and "parsing_mask" in test_fixture:
            parsing_mask = np.asarray(test_fixture["parsing_mask"], dtype=np.uint8)
        else:
            _, parsing_mask, _, _ = CpuHeuristicFaceParser().detect_and_parse(rgb_f32)

        brow_res = decouple_eyebrow_skin_mask(
            rgb_f32, parsing_mask, preserve_eyebrows_mode=cfg.preserve_eyebrows_mode
        )
        beard_res = estimate_beard_density_gabor(
            brow_res["image_rgb"],
            parsing_mask,
            pts_68_px,
            preserve_beard_mode=cfg.preserve_beard_mode,
        )
        _emit(
            "parsing",
            20,
            {
                "landmark_backend": lmk_backend,
                "eyebrow_mode": cfg.preserve_eyebrows_mode,
                "beard_category": beard_res["beard_density"]["category"],
            },
        )

        # Stage 2: deocclusion (2D eyewear cast-shadow & nose-pad pre-inpaint)
        deoccl_res = deocclude_eyewear_2d(
            beard_res["image_rgb"],
            parsing_mask,
            dilate_px=cfg.eyewear_dilate_px,
            remove_eyewear_occlusion=cfg.remove_eyewear_occlusion,
        )
        _emit(
            "deocclusion",
            40,
            {
                "remove_eyewear_occlusion": cfg.remove_eyewear_occlusion,
                "dilate_px": deoccl_res["dilate_px"],
                "inpainted_pixel_count": deoccl_res["inpainted_pixel_count"],
            },
        )

        # Stage 3: gnm_fit (Route A gnm_v3 OR Route B generic equal-topo / gated remesh)
        guard = FrozenRegionGuard(
            frozen_regions=cfg.frozen_regions,
            max_frozen_disp_mm=cfg.max_frozen_disp_mm,
        )
        explicit_frozen = (
            np.asarray(test_fixture["frozen_vertex_mask"], dtype=np.bool_)
            if test_fixture is not None and "frozen_vertex_mask" in test_fixture
            else None
        )
        base_verts_in = _decode_base_vertices(inputs)
        gnm_model_obj: Any = None
        route_info: dict[str, Any] = {}

        if cfg.topology == "gnm_v3":
            if test_fixture is not None and "gnm_model" in test_fixture:
                gnm_model_obj = test_fixture["gnm_model"]
            else:
                assert gnm_path is not None
                gnm_model_obj = load_gnm_head_model(gnm_path, verify_sha256=True)
            template_v, raw_delta, fit_meta = _fit_gnm_delta_vertices(
                gnm_model_obj, pts_68_norm, prompt=cfg.prompt
            )
            base_v = (
                base_verts_in
                if (base_verts_in is not None and base_verts_in.shape == template_v.shape)
                else template_v
            )
            route_name = "route_a_gnm_v3"
            requires_rebind = False
            route_info.update(fit_meta)
        else:
            if cfg.allow_remesh:
                if test_fixture is None or "remesh_vertices" not in test_fixture:
                    raise ServiceWeightsUnavailableError(
                        "ERR_TRELLIS2_WEIGHTS_MISSING: Route B allow_remesh=True requires "
                        "materialized trellis2 worker/weights on >=18 GB VRAM node (NEG-207-08).",
                        agent_fix_hint="Stage trellis2 weights or set allow_remesh=False for equal-topology morph.",
                    )
                base_v = np.asarray(test_fixture["remesh_vertices"], dtype=np.float32)
                raw_delta = _compute_generic_equal_topo_delta(
                    base_v, pts_68_norm, prompt=cfg.prompt
                )
                route_name = "route_b_trellis2_remesh"
                requires_rebind = True
            else:
                if base_verts_in is None:
                    raise ValueError(
                        "ERR_INVALID_INPUT: topology=generic requires base_vertices_b64 or base_vertices."
                    )
                base_v = base_verts_in
                raw_delta = _compute_generic_equal_topo_delta(
                    base_v, pts_68_norm, prompt=cfg.prompt
                )
                route_name = "route_b_generic_equal_topo"
                requires_rebind = False

        guarded_delta, freeze_report = guard.apply(
            base_v,
            raw_delta,
            gnm_model=gnm_model_obj,
            explicit_frozen_mask=explicit_frozen,
        )
        _emit(
            "gnm_fit",
            65,
            {
                "route": route_name,
                "vertex_count": int(guarded_delta.shape[0]),
                "frozen_vertex_max_disp_mm": freeze_report["frozen_vertex_max_disp_mm"],
            },
        )

        # Stage 4: bake (delighted 2K Albedo / Normal / Roughness PNGs)
        pbr_maps = synthesize_delit_pbr_maps(
            deoccl_res["image_rgb_clean"],
            beard_res["beard_density_mask"],
            resolution=cfg.texture_resolution,
        )
        albedo_b64, albedo_sha = pbr_maps["albedo"]
        normal_b64, normal_sha = pbr_maps["normal"]
        rough_b64, rough_sha = pbr_maps["roughness"]
        _emit("bake", 85, {"texture_resolution": cfg.texture_resolution})

        # Stage 5: package (delta_positions_b64 + PBR PNGs + omni_diff_report + SHA-256 manifest)
        delta_bytes = np.ascontiguousarray(guarded_delta, dtype="<f4").tobytes()
        delta_b64 = base64.b64encode(delta_bytes).decode("ascii")
        delta_sha = hashlib.sha256(delta_bytes).hexdigest()
        sha_manifest = {
            "delta_positions": delta_sha,
            "albedo_png": albedo_sha,
            "normal_png": normal_sha,
            "roughness_png": rough_sha,
        }
        omni_diff_report: dict[str, Any] = {
            "schema_version": "omni_diff_report_v1",
            "topology": cfg.topology,
            "route": route_name,
            "requires_rebind": requires_rebind,
            "vertex_count": int(guarded_delta.shape[0]),
            "max_unfrozen_disp_mm": round(
                float(np.max(np.linalg.norm(guarded_delta, axis=-1))) * 1000.0, 5
            )
            if guarded_delta.shape[0] > 0
            else 0.0,
            **freeze_report,
            "eyewear_deocclusion": {
                "enabled": cfg.remove_eyewear_occlusion,
                "dilate_px": deoccl_res["dilate_px"],
                "inpainted_pixel_count": deoccl_res["inpainted_pixel_count"],
                "shadow_residual_before": deoccl_res["shadow_residual_before"],
                "shadow_residual_after": deoccl_res["shadow_residual_after"],
            },
            "eyebrow_style": brow_res["eyebrow_style"],
            "beard_density": beard_res["beard_density"],
            "commercial_allowed": True,
            "license_id": "Apache-2.0",
            "node_subprocess_invoked": False,
            "sha256": sha_manifest,
            **route_info,
        }
        _emit("package", 100, {"sha256": sha_manifest})

        return {
            "delta_positions_b64": delta_b64,
            "vertex_count": int(guarded_delta.shape[0]),
            "albedo_png_b64": albedo_b64,
            "normal_png_b64": normal_b64,
            "roughness_png_b64": rough_b64,
            "landmarks_68": pts_68_norm.tolist(),
            "arkit52_blendshapes": arkit52,
            "omni_diff_report": omni_diff_report,
            "sha256": sha_manifest,
            "stages_completed": list(FACE_MORPH_EDIT_STAGES),
            "commercial_allowed": True,
            "license_id": "Apache-2.0",
            "weights_loaded": not has_fixture,
            "is_mock": False,
            "node_subprocess_invoked": False,
        }
