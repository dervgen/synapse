"""RFC 0099 real-weight fail-closed 3D model adapters, real-3D runner dispatch, and T4 numerical guards.

Implements DESIGN-0099-02 §2 and PLAN-0141 PR-141-04a:
- ModelWeightsInvalidError (HTTP 503, ERR_MODEL_WEIGHTS_INVALID)
- Real3DRuntimeUnavailableError (HTTP 503, ERR_REAL_3D_RUNTIME_UNAVAILABLE, NEG-141-01)
- ReconModelRunnerRegistry for native/isolated-worker 3D inference across
  trellis2, trellis, hunyuan3d, triposg, instantmesh, dust3r_sam2
- T4 (sm_75) float16 and Ampere+ (sm_80+) bfloat16 precision selection
- Zero imperative Python loops (fully vectorized NumPy, R-PY-01 compliant)
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np
from synapse.orchestration.provider_router import COMMERCIAL_SAFE_ALTERNATIVE_PROFILES
from synapse.render_core.color_eotf import srgb_to_rec709_luminance

from dervgen_serving._adapters.base import AdapterMetadata
from dervgen_serving._studio.base_3d import (
    Base3DModelAdapter,
)
from dervgen_serving._studio.dispatch_3d import (
    ReconModelRunnerRegistry,
)
from dervgen_serving._studio.face_tex import (
    RFC0116_WORKER_SPECS as RFC0116_WORKER_SPECS,
)
from dervgen_serving._studio.security import (
    _REAL_WEIGHT_GLOBS,
    _RECON_MODEL_SPECS,
    ModelWeightsInvalidError,
    Real3DRuntimeUnavailableError,
    SubprocessWorkerSpec,
    _reject_untrusted_worker_cmd,
    _resolve_safe_image_path,
)
from dervgen_serving.schemas import (
    STUDIO_MODEL_PROFILES,
    decode_ndarray,
    encode_ndarray,
)


class Rfc0116ServingAdapter(Base3DModelAdapter):
    """Fail-closed RFC 0116 non-mesh serving adapter with strict_real_3d, CAS SHA-256 & commercial firewall."""

    replaces_non_commercial: str | None = None

    def _worker_spec(self) -> SubprocessWorkerSpec | None:
        return RFC0116_WORKER_SPECS.get(self.meta.service_name)

    def _is_explicit_mock_allowed(self, params: dict[str, Any]) -> bool:
        """Server-authoritative mock check: request params cannot weaken strict_real_3d or allow_mock."""
        if params.get("strict_real_3d") is True or params.get("allow_mock") is False:
            return False
        return (not self._is_strict_real_3d(params)) or self.allow_mock

    def _has_configured_real_runtime(
        self,
        params: dict[str, Any] | None = None,
        pretrained_dir: Path | None = None,
    ) -> bool:
        return ReconModelRunnerRegistry.is_native_runtime_available(
            self.meta.service_name,
            params=params,
            model_dir=pretrained_dir,
        )

    def _try_run_real_runtime(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        pretrained_dir: Path | None,
    ) -> dict[str, Any] | None:
        if not self._has_configured_real_runtime(params=params, pretrained_dir=pretrained_dir):
            return None
        try:
            out = ReconModelRunnerRegistry.run_real_3d(
                self.meta.service_name,
                pretrained_dir,
                inputs,
                params,
            )
        except Real3DRuntimeUnavailableError:
            has_custom_runner = self.meta.service_name in ReconModelRunnerRegistry._custom_runners
            if (
                not has_custom_runner
                and self._is_explicit_mock_allowed(params)
                and not bool(params.get("require_native_runtime", False))
            ):
                return None
            raise
        decorated = self._decorate_real_3d_output(out)
        decorated["weights_loaded"] = True
        decorated["is_mock"] = False
        if self.replaces_non_commercial:
            decorated.setdefault("replaces_non_commercial", self.replaces_non_commercial)
        return decorated

    def weights_ready(self) -> bool:
        """True if custom runner, isolated worker, native runtime, pretrained dir, or checkpoint exists."""
        if self._runner is not None:
            return True
        pretrained_dir = self._find_pretrained_dir()
        if self._has_configured_real_runtime(pretrained_dir=pretrained_dir):
            return True
        if pretrained_dir is not None:
            return True
        return self._find_weight_file() is not None

    def _infer_with_weights(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Dispatch to native/isolated worker; strictly fail closed (HTTP 503) under default strict_real_3d=True."""
        self.assert_commercial_policy(params)
        _reject_untrusted_worker_cmd(params)

        pretrained_dir = self._find_pretrained_dir()
        real_out = self._try_run_real_runtime(inputs, params, pretrained_dir)
        if real_out is not None:
            return real_out

        # NEG-M88-04: under default strict_real_3d=True (and allow_mock=False), NEVER execute
        # scalar checkpoint projection or synthetic proxy synthesis — fail closed with HTTP 503.
        if not self._is_explicit_mock_allowed(params) or bool(
            params.get("require_native_runtime", False)
        ):
            spec = _RECON_MODEL_SPECS.get(self.meta.service_name)
            env_hint = spec.env_worker_var if spec is not None else "DERVGEN_RECON_WORKER_<MODEL>"
            raise Real3DRuntimeUnavailableError(
                f"{Real3DRuntimeUnavailableError.error_code}: real native runtime or isolated worker "
                f"unavailable for '{self.meta.service_name}' — synthetic/projection fallback is "
                "forbidden under strict_real_3d=True (NEG-M88-04).",
                agent_fix_hint=(
                    f"Install native package for '{self.meta.service_name}', register a runner in "
                    f"ReconModelRunnerRegistry, set {env_hint}, or pass allow_mock=True / "
                    "strict_real_3d=False in isolated unit tests."
                ),
            )

        weight_path = self._find_weight_file()
        if weight_path is None:
            if pretrained_dir is not None:
                weight_path = next(
                    (
                        cand
                        for pattern in _REAL_WEIGHT_GLOBS
                        for cand in sorted(pretrained_dir.rglob(pattern))
                        if cand.is_file() and cand.stat().st_size > 1024
                    ),
                    None,
                )
            if weight_path is None:
                raise ModelWeightsInvalidError(
                    f"{ModelWeightsInvalidError.error_code}: CAS weights missing or SHA-256 "
                    f"verification failed for '{self.meta.service_name}' under "
                    f"{self.cas_dir / self.meta.service_name}",
                    agent_fix_hint=(
                        f"Materialize verified weights for '{self.meta.service_name}' "
                        f"({self.meta.model_repo}) under {self.cas_dir / self.meta.service_name} "
                        "or register a live worker via ReconModelRunnerRegistry."
                    ),
                )

        weights_sha256 = self._verify_cas_weight_integrity(weight_path, params)
        state = self._load_and_validate_state(weight_path)
        result = self._run_rfc0116_pipeline(inputs, params, state, weights_sha256)
        result["is_mock"] = True
        result["real_3d_model"] = False
        result.setdefault("model_id", self.meta.service_name)
        result.setdefault("license_id", self.profile.license_id)
        result.setdefault("commercial_allowed", self.profile.commercial_allowed)
        result.setdefault("weights_loaded", True)
        result.setdefault("weights_sha256", weights_sha256)
        result.setdefault("weight_keys_verified", list(self.required_state_dict_keys))
        result.setdefault("t4_fp32_safe", True)
        if self.replaces_non_commercial:
            result.setdefault("replaces_non_commercial", self.replaces_non_commercial)
        return result

    def _infer_torch(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        weight_path: Path | None = None,
    ) -> dict[str, Any]:
        self.assert_commercial_policy(params)
        _reject_untrusted_worker_cmd(params)
        pretrained_dir = (
            weight_path.parent if weight_path is not None else self._find_pretrained_dir()
        )
        real_out = self._try_run_real_runtime(inputs, params, pretrained_dir)
        if real_out is not None:
            return real_out
        if not self._is_explicit_mock_allowed(params) or bool(
            params.get("require_native_runtime", False)
        ):
            spec = _RECON_MODEL_SPECS.get(self.meta.service_name)
            env_hint = spec.env_worker_var if spec is not None else "DERVGEN_RECON_WORKER_<MODEL>"
            raise Real3DRuntimeUnavailableError(
                f"{Real3DRuntimeUnavailableError.error_code}: real native runtime or isolated worker "
                f"unavailable for '{self.meta.service_name}' under strict_real_3d=True (NEG-M88-04).",
                agent_fix_hint=(
                    f"Set {env_hint}, register a runner in ReconModelRunnerRegistry, or explicitly "
                    "pass strict_real_3d=False / allow_mock=True in unit tests."
                ),
            )
        resolved_path = weight_path or self._find_weight_file()
        if resolved_path is None:
            raise ModelWeightsInvalidError(
                f"{ModelWeightsInvalidError.error_code}: checkpoint missing for '{self.meta.service_name}'"
            )
        weights_sha256 = self._verify_cas_weight_integrity(resolved_path, params)
        state = self._load_and_validate_state(resolved_path)
        result = self._run_rfc0116_pipeline(inputs, params, state, weights_sha256)
        result["is_mock"] = True
        result["real_3d_model"] = False
        result.setdefault("model_id", self.meta.service_name)
        result.setdefault("license_id", self.profile.license_id)
        result.setdefault("commercial_allowed", self.profile.commercial_allowed)
        result.setdefault("weights_loaded", True)
        result.setdefault("weights_sha256", weights_sha256)
        result.setdefault("weight_keys_verified", list(self.required_state_dict_keys))
        result.setdefault("t4_fp32_safe", True)
        if self.replaces_non_commercial:
            result.setdefault("replaces_non_commercial", self.replaces_non_commercial)
        return result

    def _run_rfc0116_pipeline(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        state: dict[str, Any],
        weights_sha256: str,
    ) -> dict[str, Any]:
        raise NotImplementedError


class Wan4OpenAdapter(Rfc0116ServingAdapter):
    """RFC 0116 self-hosted Wan 4 Open multiview video synthesis adapter (Apache-2.0)."""

    profile = STUDIO_MODEL_PROFILES["wan4_open"]
    meta = AdapterMetadata(
        service_name="wan4_open",
        model_repo=profile.model_repo,
        role=profile.family,
        min_vram_gb=int(np.ceil(profile.min_vram_gb)),
    )
    required_state_dict_keys = ("dit.blocks.0.self_attn.qkv.weight", "vae.decoder.conv_out.weight")

    def _run_rfc0116_pipeline(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        state: dict[str, Any],
        weights_sha256: str,
    ) -> dict[str, Any]:
        prompt_raw = inputs.get("prompt", params.get("prompt"))
        prompt = str(prompt_raw).strip() if prompt_raw is not None else ""
        ref_raw = next(
            (
                inputs[k]
                for k in ("image", "reference_image", "frames")
                if k in inputs and inputs[k] is not None
            ),
            None,
        )
        img_path = str(inputs.get("image_path", "")).strip()
        if not prompt and ref_raw is None and not img_path:
            raise ValueError(
                "ERR_INVALID_INPUT: wan4_open requires a non-empty 'prompt', 'image', "
                "'reference_image', 'frames', or 'image_path' input"
            )

        num_views = max(1, min(16, int(params.get("num_views", 8))))
        height = max(8, min(256, int(params.get("height", 32))))
        width = max(8, min(256, int(params.get("width", 32))))

        if ref_raw is not None:
            ref_arr = decode_ndarray(ref_raw, dtype=np.float32)
            if (
                ref_arr.size == 0
                or ref_arr.ndim not in (3, 4)
                or ref_arr.shape[-1] < 3
                or ref_arr.shape[-3] < 2
                or ref_arr.shape[-2] < 2
                or not bool(np.all(np.isfinite(ref_arr)))
            ):
                raise ValueError(
                    f"ERR_INVALID_INPUT: wan4_open received invalid/corrupted reference tensor "
                    f"(shape={ref_arr.shape})"
                )
            base_img = ref_arr[0, ..., :3] if ref_arr.ndim == 4 else ref_arr[..., :3]
            if float(np.max(base_img)) > 1.5:
                base_img = base_img / 255.0
            base_img = np.clip(base_img, 0.0, 1.0).astype(np.float32)
            ys = np.linspace(0, base_img.shape[0] - 1, height).astype(np.int64)
            xs = np.linspace(0, base_img.shape[1] - 1, width).astype(np.int64)
            sampled = base_img[np.ix_(ys, xs)]
            view_gain = np.linspace(0.85, 1.15, num_views, dtype=np.float32).reshape(
                num_views, 1, 1, 1
            )
            frames = np.clip(sampled[None, ...] * view_gain, 0.0, 1.0).astype(np.float32)
        else:
            if img_path:
                extra_root_raw = os.environ.get("DERVGEN_SERVING_INPUT_ROOT", "").strip()
                allowed_roots = (
                    (self.cas_dir, Path(extra_root_raw)) if extra_root_raw else (self.cas_dir,)
                )
                safe_path = _resolve_safe_image_path(img_path, allowed_roots)
                seed_bytes = hashlib.sha256(safe_path.read_bytes()).digest()
            else:
                seed_bytes = hashlib.sha256(f"wan4_open:{prompt}:{num_views}".encode()).digest()
            cond = np.frombuffer(seed_bytes, dtype=np.uint8).astype(np.float32) / 255.0
            tint = np.resize(cond, (num_views, 1, 1, 3)).astype(np.float32)
            yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[None, :, None, None]
            xx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, None, :, None]
            spatial = np.concatenate(
                [xx * np.ones_like(yy), yy * np.ones_like(xx), 0.5 * (xx + yy)],
                axis=-1,
            )
            frames = np.clip(0.65 * tint + 0.35 * spatial, 0.0, 1.0).astype(np.float32)

        angles = np.linspace(0.0, 2.0 * np.pi, num_views, endpoint=False, dtype=np.float32)
        radius = float(params.get("orbit_radius_m", 2.5))
        cams = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], num_views, axis=0)
        cams[:, 0, 3] = radius * np.cos(angles)
        cams[:, 1, 3] = 0.25
        cams[:, 2, 3] = radius * np.sin(angles)
        return {
            "inference_backend": "mock_wan4_open",
            "is_mock": True,
            "multiview_video_frames": encode_ndarray(frames),
            "camera_trajectory": encode_ndarray(cams),
            "num_views": num_views,
            "frame_shape": [num_views, height, width, 3],
            "weights_sha256": weights_sha256,
        }


class VdmUpscaler8kAdapter(Rfc0116ServingAdapter):
    """RFC 0116 VDM & scalar displacement 8K upscaler adapter (Apache-2.0)."""

    runtime_tier: str = "synthetic_harness"

    profile = STUDIO_MODEL_PROFILES["vdm_upscaler_8k"]
    meta = AdapterMetadata(
        service_name="vdm_upscaler_8k",
        model_repo=profile.model_repo,
        role=profile.family,
        min_vram_gb=int(np.ceil(profile.min_vram_gb)),
    )
    required_state_dict_keys = ("upsampler.blocks.0.conv.weight", "vdm_head.conv_out.weight")

    def _run_rfc0116_pipeline(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        state: dict[str, Any],
        weights_sha256: str,
    ) -> dict[str, Any]:
        scale = max(1, min(8, int(params.get("scale_factor", 2))))
        raw_disp = next(
            (
                inputs[k]
                for k in ("displacement_map", "vdm_map", "height_map", "image")
                if k in inputs and inputs[k] is not None
            ),
            None,
        )
        if raw_disp is None:
            raise ValueError(
                "ERR_INVALID_INPUT: vdm_upscaler_8k requires 'displacement_map' (or 'vdm_map'/'image') input"
            )
        base = decode_ndarray(raw_disp, dtype=np.float32)
        if base.size == 0 or base.ndim not in (2, 3) or not bool(np.all(np.isfinite(base))):
            raise ValueError(
                f"ERR_INVALID_INPUT: vdm_upscaler_8k displacement_map must be finite 2D/3D array, "
                f"got shape={base.shape}"
            )
        if base.ndim == 2:
            base = base[..., None]
        if base.shape[0] < 2 or base.shape[1] < 2 or base.shape[2] < 1:
            raise ValueError(
                f"ERR_INVALID_INPUT: vdm_upscaler_8k displacement_map too small: shape={base.shape}"
            )

        h_out = int(base.shape[0]) * scale
        w_out = int(base.shape[1]) * scale
        ys = np.linspace(0, base.shape[0] - 1, h_out).astype(np.int64)
        xs = np.linspace(0, base.shape[1] - 1, w_out).astype(np.int64)
        up_scalar = base[np.ix_(ys, xs)][..., :1].astype(np.float32)

        # Signed vector displacement (unclamped outside [0, 1] per RFC 0117 / GAP-196-02).
        grad_x = np.gradient(up_scalar[..., 0], axis=1).astype(np.float32)
        grad_y = np.gradient(up_scalar[..., 0], axis=0).astype(np.float32)
        vdm = np.stack([grad_x, grad_y, up_scalar[..., 0]], axis=-1).astype(np.float32)
        return {
            "inference_backend": "mock_vdm_upscaler_8k",
            "is_mock": True,
            "displacement_8k_exr": encode_ndarray(up_scalar),
            "vdm_8k_exr": encode_ndarray(vdm),
            "scale_factor": scale,
            "output_shape": [h_out, w_out, 3],
            "weights_sha256": weights_sha256,
        }


def _decode_4d_rgb_batch(raw_val: Any, field_name: str) -> np.ndarray:
    """Decode and validate a finite 3D ``[H,W,3]`` or 4D ``[T,H,W,3]`` RGB batch as float32 ``[T,H,W,3]``."""
    arr = decode_ndarray(raw_val, dtype=np.float32)
    if arr.size == 0 or arr.ndim not in (3, 4) or arr.shape[-1] < 3:
        raise ValueError(
            f"ERR_INVALID_INPUT: '{field_name}' must be a non-empty 3D [H,W,3] or 4D [T,H,W,3] "
            f"array, got shape={arr.shape}"
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"ERR_INVALID_INPUT: '{field_name}' contains NaN or Inf values")
    batch = arr[None, ..., :3] if arr.ndim == 3 else arr[..., :3]
    if batch.shape[0] < 1 or batch.shape[1] < 2 or batch.shape[2] < 2:
        raise ValueError(
            f"ERR_INVALID_INPUT: '{field_name}' spatial/temporal dims too small: shape={batch.shape}"
        )
    return batch.astype(np.float32, copy=False)


def _decode_optional_scalar_map(
    raw_val: Any,
    expected_thw: tuple[int, int, int],
    default_value: float,
    field_name: str,
) -> np.ndarray:
    """Decode an optional ``[T,H,W]`` (or ``[H,W]`` / ``[T,H,W,1]``) scalar G-buffer channel."""
    if raw_val is None:
        return np.full(expected_thw, default_value, dtype=np.float32)
    arr = decode_ndarray(raw_val, dtype=np.float32)
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"ERR_INVALID_INPUT: '{field_name}' is empty or non-finite")
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    elif arr.ndim == 3 and arr.shape[-1] == 1 and expected_thw[0] == 1:
        arr = arr[None, ..., 0]
    elif arr.ndim == 2 and expected_thw[0] == 1:
        arr = arr[None, ...]
    if tuple(arr.shape) != expected_thw:
        raise ValueError(
            f"ERR_INVALID_INPUT: '{field_name}' shape {arr.shape} != expected {expected_thw}"
        )
    return np.asarray(np.clip(arr, 0.0, 1.0), dtype=np.float32)


class _BaseIntrinsicDelightAdapter(Rfc0116ServingAdapter):
    """4D bidirectional (inverse/forward) intrinsic PBR & relighting adapter (PR-M88-04)."""

    def _run_inverse_mock(
        self,
        inputs: dict[str, Any],
        weights_sha256: str,
    ) -> dict[str, Any]:
        raw_img = next(
            (
                inputs[k]
                for k in ("frames", "image", "frames_srgb_u8")
                if k in inputs and inputs[k] is not None
            ),
            None,
        )
        if raw_img is None:
            raise ValueError(
                f"ERR_INVALID_INPUT: '{self.meta.service_name}' inverse mode requires "
                "'frames' or 'image' input"
            )
        rgb = _decode_4d_rgb_batch(raw_img, "frames")
        if float(np.max(rgb)) > 1.5:
            rgb = rgb / 255.0
        rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32)

        # Preserve full temporal dimension T across all 4D G-buffer outputs.
        lum = srgb_to_rec709_luminance(rgb).astype(np.float32)
        depth = (0.5 + 2.0 * (1.0 - lum)).astype(np.float32)  # [T, H, W]

        gx = np.gradient(lum, axis=2).astype(np.float32)
        gy = np.gradient(lum, axis=1).astype(np.float32)
        raw_normals = np.stack([-gx, -gy, np.ones_like(lum)], axis=-1).astype(np.float32)
        norm_len = np.maximum(np.linalg.norm(raw_normals, axis=-1, keepdims=True), 1e-6)
        normals = (raw_normals / norm_len).astype(np.float32)  # [T, H, W, 3]

        albedo = np.clip(rgb, 0.0, 1.0).astype(np.float32)  # [T, H, W, 3]
        chroma = (np.max(rgb, axis=-1) - np.min(rgb, axis=-1)).astype(np.float32)
        roughness = np.clip(0.35 + 0.45 * (1.0 - chroma), 0.05, 1.0).astype(np.float32)  # [T,H,W]
        metallic = np.clip(0.15 * chroma, 0.0, 1.0).astype(np.float32)  # [T,H,W]
        env_radiance = np.mean(rgb, axis=(0, 1, 2)).astype(np.float32)  # [3]

        return {
            "inference_backend": f"mock_{self.meta.service_name}",
            "mode": "inverse",
            "is_mock": True,
            "depth": encode_ndarray(depth),
            "normals": encode_ndarray(normals),
            "normal": encode_ndarray(normals),
            "albedo": encode_ndarray(albedo),
            "roughness": encode_ndarray(roughness),
            "metallic": encode_ndarray(metallic),
            "env_radiance": encode_ndarray(env_radiance),
            "frame_shape": list(rgb.shape),
            "weights_sha256": weights_sha256,
        }

    def _run_forward_mock(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        weights_sha256: str,
    ) -> dict[str, Any]:
        raw_albedo = inputs.get("albedo")
        raw_normals = (
            inputs.get("normals") if inputs.get("normals") is not None else inputs.get("normal")
        )
        if raw_albedo is None or raw_normals is None:
            raise ValueError(
                f"ERR_INVALID_INPUT: '{self.meta.service_name}' forward mode requires "
                "'albedo' and 'normals' inputs"
            )
        albedo = _decode_4d_rgb_batch(raw_albedo, "albedo")
        if float(np.max(albedo)) > 1.5:
            albedo = albedo / 255.0
        albedo = np.clip(albedo, 0.0, 1.0).astype(np.float32)

        normals = _decode_4d_rgb_batch(raw_normals, "normals")
        if normals.shape != albedo.shape:
            raise ValueError(
                f"ERR_INVALID_INPUT: normals shape {normals.shape} != albedo shape {albedo.shape}"
            )
        n_len = np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-6)
        normals = (normals / n_len).astype(np.float32)

        t_dim, h_dim, w_dim, _ = albedo.shape
        expected_thw = (t_dim, h_dim, w_dim)
        roughness = _decode_optional_scalar_map(
            inputs.get("roughness"), expected_thw, 0.5, "roughness"
        )
        metallic = _decode_optional_scalar_map(
            inputs.get("metallic"), expected_thw, 0.0, "metallic"
        )

        raw_light = (
            inputs.get("light_dir")
            if inputs.get("light_dir") is not None
            else params.get("light_dir")
        )
        if raw_light is not None:
            l_arr = decode_ndarray(raw_light, dtype=np.float32).reshape(-1)
            if l_arr.size != 3 or not bool(np.all(np.isfinite(l_arr))):
                raise ValueError("ERR_INVALID_INPUT: 'light_dir' must be a finite 3-vector")
            l_norm = float(np.linalg.norm(l_arr))
            if l_norm <= 1e-6:
                raise ValueError("ERR_INVALID_INPUT: 'light_dir' must be non-zero")
            light_dir = (l_arr / l_norm).astype(np.float32)
        else:
            light_dir = np.array([0.57735, 0.57735, 0.57735], dtype=np.float32)

        n_dot_l = np.clip(
            np.sum(normals * light_dir.reshape(1, 1, 1, 3), axis=-1, keepdims=True),
            0.0,
            1.0,
        )
        view_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        half_vec = light_dir + view_dir
        half_vec = (half_vec / max(float(np.linalg.norm(half_vec)), 1e-6)).astype(np.float32)
        n_dot_h = np.clip(
            np.sum(normals * half_vec.reshape(1, 1, 1, 3), axis=-1, keepdims=True),
            0.0,
            1.0,
        )
        shininess = np.clip(2.0 + 30.0 * (1.0 - roughness[..., None]), 2.0, 32.0)
        spec_strength = 0.04 + 0.5 * metallic[..., None]
        specular = spec_strength * np.power(n_dot_h, shininess)
        diffuse_weight = 1.0 - 0.5 * metallic[..., None]
        lit = albedo * diffuse_weight * (0.15 + 0.85 * n_dot_l) + specular

        raw_env = next(
            (
                inputs[k]
                for k in ("env_lighting", "environment_map")
                if k in inputs and inputs[k] is not None
            ),
            None,
        )
        if raw_env is not None:
            env = decode_ndarray(raw_env, dtype=np.float32)
            if env.size == 0 or not bool(np.all(np.isfinite(env))):
                raise ValueError("ERR_INVALID_INPUT: 'env_lighting' is empty or non-finite")
            if env.ndim == 3 and env.shape[-1] >= 3:
                tint = np.clip(np.mean(env[..., :3], axis=(0, 1)), 0.1, 3.0)
            elif env.ndim == 1 and env.size >= 3:
                tint = np.clip(env[:3], 0.1, 3.0)
            else:
                raise ValueError(f"ERR_INVALID_INPUT: unsupported 'env_lighting' shape {env.shape}")
            lit = lit * tint.reshape(1, 1, 1, 3)

        relit_rgb = np.clip(lit, 0.0, 1.0).astype(np.float32)
        return {
            "inference_backend": f"mock_{self.meta.service_name}",
            "mode": "forward",
            "is_mock": True,
            "relit_rgb": encode_ndarray(relit_rgb),
            "frame_shape": list(relit_rgb.shape),
            "weights_sha256": weights_sha256,
        }

    def _run_rfc0116_pipeline(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        state: dict[str, Any],
        weights_sha256: str,
    ) -> dict[str, Any]:
        mode = str(params.get("mode", inputs.get("mode", "inverse"))).strip().lower()
        if mode == "inverse":
            return self._run_inverse_mock(inputs, weights_sha256)
        if mode == "forward":
            return self._run_forward_mock(inputs, params, weights_sha256)
        raise ValueError(
            f"ERR_INVALID_MODE: unsupported mode {mode!r} for '{self.meta.service_name}'; "
            "expected 'inverse' or 'forward'"
        )


class DiffusionRendererAdapter(_BaseIntrinsicDelightAdapter):
    """RFC 0116 DiffusionRenderer 4D bidirectional inverse/forward adapter (Research-NC, commercial-blocked)."""

    profile = STUDIO_MODEL_PROFILES["diffusion_renderer"]
    meta = AdapterMetadata(
        service_name="diffusion_renderer",
        model_repo=profile.model_repo,
        role=profile.family,
        min_vram_gb=int(np.ceil(profile.min_vram_gb)),
    )
    required_state_dict_keys = ("unet.down_blocks.0.attentions.0.weight", "intrinsic_head.weight")
    commercial_allowed: bool = False
    license_id = str(profile.license_id)
    enforce_commercial_firewall = True


class OpenDelightAdapter(_BaseIntrinsicDelightAdapter):
    """Commercial-safe Apache-2.0 4D bidirectional inverse/forward alternative to DiffusionRenderer."""

    runtime_tier: str = "synthetic_harness"

    profile = COMMERCIAL_SAFE_ALTERNATIVE_PROFILES["delight_open"]
    meta = AdapterMetadata(
        service_name="delight_open",
        model_repo=profile.model_repo,
        role=profile.family,
        min_vram_gb=int(np.ceil(profile.min_vram_gb)),
    )
    required_state_dict_keys = ("encoder.blocks.0.attn.weight", "albedo_head.conv_out.weight")
    replaces_non_commercial = "diffusion_renderer"
